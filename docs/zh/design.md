# 设计

## 组成

```
客户端（Recall 等扩展、命令行）
   │ /run/onekvm-npu.sock（npu_protocol_v1.h）
onekvm-npud（systemd socket 按需激活，空闲 30 s 退出）
   │ dlopen：onekvm_npu_backend_query(ONEKVM_NPU_BACKEND_ABI_V1)
后端 .so（/usr/lib/onekvm-npu/backends/）：cvi │ cpu │ mock
```

| 设计点 | 说明 |
| --- | --- |
| 按需激活 | `onekvm-npu.socket` 常驻监听；第一次连接时 systemd 启动 `onekvm-npu.service`，守护进程从 fd 3 接管 socket。空闲 `--idle` 秒（默认 30）无连接即退出，模型与加速器连续内存随进程释放，下次连接再启动 |
| 后端选择 | 扫描后端目录：名称不含 `cpu` 的加速器后端按字母序尝试 `open`，都失败才用 CPU 后端；`--backend` 可指定 |
| 模型 | `MODELS/<id>/model.<格式>`，格式取后端 `model_format`；`id` 只允许 `[a-z0-9_-]`；首次请求加载并常驻 |
| 模型文件 | 加载时以私有映射读取模型文件，守护进程内不再复制一份；后端写到的页面才会复制 |
| 内存不足 | 加载时后端返回 `-ENOMEM`，先卸载最久未用的其他模型再试；被卸载的模型保留张量描述（交文件的保留描述符），下次执行时重新加载 |
| 加速器内存上限 | `--options` 传给后端；rknpu 后端的 `max_device_memory=N[K\|M]` 限制全部已加载模型合计占用的设备内存，超出时在分配前返回 `-ENOMEM`，由上一行轮换。PicoKVM 视频与 NPU 共用约 88 MiB 连续内存池，设为 `40M`：检测、识别模型一次只驻留一个，1080p60 视频始终有缓冲区 |
| 调度 | 单线程逐个处理请求；同时到达的连接在 listen 队列等待，不会并发占用设备 |
| 取消与超时 | 执行时另起线程监视客户端连接，断开即调用后端 `cancel()`；每个请求有截止时间（请求值与 `--timeout` 取小，默认 30 s） |
| 权限 | socket 0660，属组 `onekvm-npu`（本包创建）；root 与声明 `npu` 权限的扩展（扩展宿主为其加入该组）可连接。客户端不能让守护进程按路径打开文件：模型按 ID 从模型目录加载，或由客户端交出已打开的文件 |
| 上传模型 | `/data/onekvm/npu-models/<id>/model.<格式>`（tmpfiles 建为 2770 root:onekvm-npu），优先于 `/usr/share/onekvm-npu/models` 的同 ID 模型；声明 `npu-models` 权限的扩展可写（Recall 供管理员上传）。按 ID 目录逐级 `O_NOFOLLOW` 打开，只读普通文件，上限 256 MiB。守护进程以 root 运行、由厂商运行库解析模型，因此上传等同于以 root 解析该文件，只能上传可信模型 |

## 后端 ABI 约定

见 `include/onekvm/npu_backend_v1.h`。纯 C；结构体带 `struct_size` 只追加；错误返回负 errno，不终止进程；同一模型的调用不并发，`cancel()` 可跨线程。后端只负责加载与执行，前后处理由调用者实现。

| 后端 | 运行时 | 取消 | 内存 |
| --- | --- | --- | --- |
| `cvi` | cviruntime（cv181x） | 不能中断单次前向，取消后丢弃结果 | ION：经补丁优先使用 onekvm-lazy-cma 的 `lazy-cma` 堆，否则 carveout |
| `rknpu` | 自有 `.rkpu` regcmd 程序＋`onekvm_rknpu` 驱动 | SUBMIT 不能中断，取消后丢弃结果 | 驱动 `CREATE_BO` 的连续内存（无 IOMMU，32 位 DMA） |
| `cpu` | ONNX Runtime C API | `RunOptionsSetTerminate` | 进程堆 |
| `mock` | 无 | 支持 | 无 |

## 模型转换

`tools/convert-cvi.sh` 在 `sophgo/tpuc_dev` 容器里用 TPU-MLIR 1.30.2 转换固定尺寸 ONNX（`tests/fix_shape.py` 固定输入输出尺寸并生成 FP32 参考输入输出）。CPU 后端直接使用同一 ONNX，因此两个后端可逐值对比。

## NanoKVM PCIe 实测（SG2002，2026-11-06）

安装 `onekvm-npu`、`onekvm-npu-backend-cvi`、`cviruntime`、`cvikernel`、`onekvm-kernel-module-npu`（`soph_tpu.ko` 与 `onekvm-device-nanokvm-npu.service`，CVI 后端在 NanoKVM 上依赖它）。`tests/device-test.sh`，模型为 PP-OCR 识别（1×3×48×320）与检测（1×3×192×320），BF16。

| 项目 | 结果 |
| --- | --- |
| 按需激活 | 测试前 `soph_tpu` 未加载、守护进程未运行；首个请求拉起服务并加载驱动 |
| 识别 | 首次加载 619 ms，单次 77.7 ms；与 CPU FP32 参考 argmax 一致率 100% |
| 检测 | 首次加载 133 ms，单次 36 ms；0.3 阈值二值化一致率 99.95% |
| 设备内存 | 两个模型加载后 lazy-cma 在用约 16.3 MB；空闲 30 s 退出后回到视频空闲水平 |
| 退出后再请求 | 激活、加载、推理合计 1.66 s |

与 1080p60 H.264 播放并发（检测、识别命令行请求背靠背连续执行 45 s，共 130 次）：

| 条件 | 视频 FPS | CPU 占用 | 检测 | 识别 |
| --- | --- | --- | --- | --- |
| 仅视频 | 60 | 45% | — | — |
| 视频 + 连续推理 | 57–60 | 88% | 55–65 ms | 119–144 ms |

连续推理是最坏情况（每次请求都新建客户端进程并复制 1 MB 输出）；实际 OCR 按需触发，不会长时间占满。

## 调用者自带模型

运行时只提供驱动、守护进程和后端，不带模型。调用者有两种方式：

| 方式 | 做法 |
| --- | --- |
| 交文件（推荐） | `ONEKVM_NPU_OP_LOAD`：随请求头用 `SCM_RIGHTS` 传一个已打开的模型文件，守护进程经描述符读取，名字只在本连接有效；同一文件（设备号、inode、大小、修改时间）在各连接间共用一份，最多 16 个 |
| 按 ID | 模型放在守护进程的模型目录或上传目录（`npu-models` 权限），按 ID 引用 |

文字识别（OCR）的前后处理与模型属于 Recall（`onekvm-extension-recall/ocr/`，程序 `onekvm-recall-ocr`），原 `tasks/ocr/` 的实测记录见下。

NanoKVM PCIe 实测（1080p，320×192 原分辨率分块 56 块，BF16）：

| 输入 | 实采画面（3 行）总耗时 | 11 行评测图总耗时 | 评测图 CER（去空白） |
| --- | --- | --- | --- |
| JPEG + 浮点输入检测模型 | 5.17 s | 9.53 s | 16.9%（5.8%） |
| NV21 + NV21 输入检测模型 | 2.93 s | 7.36 s | 16.2%（5.6%） |

检测 TPU 时间两者都约 2.0 s；NV21 省掉 JPEG 解码与 CPU 逐像素预处理，每块输入 737 KB 浮点降为 92 KB。主机 CPU 后端（FP32）同图 CER 15.5%（4.8%）。

整图检测在 NanoKVM PCIe 上不可行：1920×1088 输入需一次约 100 MB 连续内存，分配失败且 cviruntime 分配失败时直接 abort；1024×576 分 4 块每块约 500 ms，总检测时间与小块相同，占用约 51 MB，且出现过分配失败。

## AX630C（`ax` 后端）

开源驱动在 osdrv-ax620e `kernel/npu`，设备树节点由 `tools/ax630c_npu_dtb.py` 在打包启动 DTB 时加入；硬件行为按实测整理，不含厂商代码。驱动只负责上电、连续缓冲、OCM 映射和启动程序（vNPU0 的两个队列，完成中断 SPI 38、错误中断 SPI 42）。

`.axmodel` 是 ONNX 容器，NPU 程序是 FlatBuffers 初始值（如 `npu_0_b1_data`），参数是另一个初始值（`npu_0_params`）。后端在载入时把程序（u64 命令数组）、参数、DDR 环形缓冲和每个输入输出放进连续缓冲；每次运行在 OCM 开头写地址表（第 rtv 项 = 物理地址 >> 5），把两段 128 字节队列描述（OCM 参数，硬件运行时会改写）拷回 OCM，再启动。只接受整个模型都在 NPU 上的 axmodel。

NanoKVM Pro Desk 实测：MobileNetV2（Pulsar2 1.8）输出与厂商运行时逐字节一致，100 次运行全部一致；单次运行含拷贝 1.29 ms（厂商工具 1.09 ms）。
