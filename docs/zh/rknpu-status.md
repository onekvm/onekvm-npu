# rknpu 后端状态（RV1106 / PicoKVM）

开源路线：内核 `onekvm_rknpu` 驱动（类 rocket 的句柄式 UAPI）＋本仓库的编译器与后端，不使用厂商运行库与模型格式。

## 组件

| 组件 | 位置 | 状态 |
| --- | --- | --- |
| UAPI 副本 | `include/onekvm/uapi/onekvm_rknpu.h` | 与内核 `onekvm_rknpu` UAPI 版本 2 一致（含 SUBMIT 调试输出），随内核同步 |
| 设备接口 | `backends/rknpu/device.h`；ioctl 只在 `device_kernel.cpp` | 设备上可加载模型、提交并取回结果 |
| 运行时与后端 | `runtime.cpp`、`rknpu_backend.cpp` → `onekvm-npu-rknpu.so` | 多段模型：NPU 段与 CPU 段（布局转换、卷积、池化、Add、Concat、Reshape、Softmax 及 16 位算子）交替执行；MERGE16 →（LUT16）→ CONVERT 链按行融合 |
| 16 位 CPU 核 | `cpu_ops16.*`；`rknpu-ops16-simd` | 标量代码为定义；add16、requant16、mul16、merge16 有 NEON 路径，设备上与标量逐位一致（65001 例） |
| 浮点 CPU 核 | `cpu_opsf.*`；`rknpu-opsf` | LayerNorm、Linear、多头注意力、Swish、CTC 最佳类等；`-ffp-contract=off`、固定求和顺序、自带 `exp_f32`，x86 与 PicoKVM 校验和相同 |
| 模型格式 | `rkpu_format.*`，[说明](rknpu-model-format.md) | 往返、截断、随机破坏测试 |
| 整数参考 | `reference.*`、`cpu_ops.*` | TFLite 参考核逐位一致（手算＋随机用例）；NPU 模型含五种舍入 |
| TFLite 前端 | `tools/rknpu-compile/tflite.cpp`、`graph*.cpp` | 手写 flatbuffer 读取（越界、截断、随机破坏测试）；mobilenet_v1 每个激活与 TFLite 解释器一致 |
| 图编译 | `graph_compile.cpp`、`rknpu-graph`，[说明](rknpu-graph.md) | 整图 → 多段 `.rkpu`；`expect`/`compare` 做逐层核对 |
| 设备运行 | `tools/rknpu-run/` | 计时、重复一致性、DMA 计数、逐张量导出 |
| 编译器 | `tools/rknpu-compile/`，[说明](rknpu-compiler.md) | 单卷积（含 depthwise、多任务切分）；QDQ ONNX（int16 激活、逐通道 int16 权重）经 `rknpu-graph` 编成 16 位多段模型 |
| 模拟器 | `tools/rknpu-compile/emulator.*` | 只凭寄存器值执行卷积，检查 PC 尾部与链、DMA 是否落在 job 的 BO 内 |
| 假设备 | `tests/rknpu_fake_device.cpp`（LD_PRELOAD） | 按 UAPI 规则检查 ioctl，转给模拟器 |
| 扫描 | `tools/rknpu-sweep/`，[说明](rknpu-sweep.md) | 设备上 `o2` 全族 222 例通过（各 1000 次）；`extra` 支持的 17 例通过 |
| 驱动检查 | `tools/rknpu-o1/`（C，只依赖 UAPI 头） | 假设备与设备均通过 |
| 寄存器工具 | `tools/rknpu-regs/`（`/dev/mem`，仅调试） | 读、写、逐位探测；写前把 PC 切到 slave 模式 |

## rknpu-o1（O1）

| 子命令 | 检查 |
| --- | --- |
| `query` | 打印 QUERY 全部字段；版本寄存器都为 0 或 UAPI 版本不符即失败 |
| `bo-loop N` | 依次 4 KiB/64 KiB/1 MiB/8 MiB：CREATE_BO、mmap、PREP_BO（1 s 截止）、写入并读回、FINI_BO、销毁；打印前后 CmaFree 与差值（只告警不判失败） |
| `export-import` | 导出 dma-buf（O_CLOEXEC），在另一个描述符导入；DMA 地址相同，双向写入可见 |
| `timeout N` | 4 条零命令的任务（无操作使能）提交 N 次，每次须 ETIMEDOUT 且完成数为 0，打印调试字段；之后 BO 不再忙、版本寄存器不变；新开描述符仍可分配与查询 |

退出码 0 全部符合预期，1 有失败步骤（stderr 以 `FAIL` 开头），2 用法错误。`make rknpu-tools` 生成 `build/rknpu-o1`，`make install-rknpu-tools` 把三个工具装到 `$(PREFIX)/bin`。

`make test` 包含 `rknpu-test`：单元测试（含整图编译在模拟器上逐张量核对）、图前端单元测试、模拟器全族扫描、假设备 conformance。模拟器只证明编译器、重定位和布局转换彼此一致，不证明真实 NPU 的行为。

## 不支持时

后端对不能执行的模型返回 `-ENOTSUP`（PC 参数与驱动不符、非 32 位 DMA、未知 CPU 算子），守护进程据此回退 CPU 后端。编译器对不能映射的卷积退出码 3。

## RV1106 卷积路径（`soc_rv1106()`）

设备实测得到的映射，细节见 [编译器说明](rknpu-compiler.md)：

| 项 | 做法 |
| --- | --- |
| 数据装载 | 特征模式装载在 RV1106 上打乱像素；先用图像模式任务把输入行原样拷进 CBUF，计算任务复用（`DATA_REUSE`），CSC 行距、面距另行设置 |
| 输入布局 | 通道 ≤ 16 时 C2 = 16，否则 C2 = 32；行按 64 字节对齐；`same` 填充的边框存进输入张量，硬件只做 valid 卷积，CNA 填充值写 0 |
| 输出映射 | CMAC 每个原子只送 16 个核里的第 0/4/8/12 个：实核 r 放到硬件核 16(r/4) + 4(r%4)，输出为每 4 个核一个面的 C2 = 4 布局 |
| 权重 | 每个任务最多装载 32 KiB；按核组分段，先跑一个只装权重的小任务，计算任务再复用权重（`WEIGHT_REUSE`） |
| depthwise | 每 32 个存储通道一个分片，按块对角权重当作稠密卷积执行 |
| 偏置与零点 | DPU 的 BS/BN/EW 任一阶段启用时输出全 0，故旁路 BS：权重减零点后写入权重（超出 int8 的残差放在输入通道的副本里），偏置与输入零点修正放进常量输入通道，由乘加阵列算完整的整数卷积；`OUT_CVT` 做缩放、移位与输出零点 |
| 舍入 | `OUT_CVT` 为 half-even（`tie*` 用例） |
| DMA 计数 | 16 字节为单位；读 = 输入装载 + 偏置读取 + regcmd 取指，权重 = 权重装载，写 = 全部 DPU 写出 |
| 16 位 | 计算任务的 CNA/CORE/DPU/RDMA 精度字段写 1（int16），通道寄存器按元素计、权重大小按字节计；每个 32 字节面位置放 16 个 int16 通道，权重同样排列；图像模式装载照常按字节拷贝。累加器 32 位，超出 2^31 出错。DPU 写不出 16 位结果：`OUT_PRECISION` 1 写饱和到 int16 后的低字节，0 写饱和到 int8 的值；故每个计算任务跑两遍（移位相差 7），CPU 合并。偏置用值为 16384 与 1 的常量通道，depthwise 分片为 16 通道 |

不支持（编译器返回 `-ENOTSUP`，后端回退 CPU）：输出零点高于 −128 的 ReLU（需 BS）；需要 `CLIP_TRUNCATE` 的大累加；单任务 32 KiB 放不下一个核组（存储通道按 32 取整后 × 核面积 × 16 超过 32 KiB，如 3×3 核超过 224 个存储通道、7×7 核超过 32 个；副本通道数随权重而变，同一形状可能因权重不同而不支持）。

## 设备结果（O2 通过）

16 位卷积（`tests/rknpu-i16/`：1×1、64 通道多面、3×3 same、步长 2、零点 −16000、depthwise 3×3/5×5、多带）在 PicoKVM 上两遍输出都逐字节等于 `conv_npu16()`，重复 3 次一致；`tests/rknpu-i16-test.sh` 在模拟器上跑同一组，设备上设 `RKNPU_DEVICE=1`。

| 测试 | 结果 |
| --- | --- |
| `rknpu-sweep --family o2 --repeat 1000` | 222 例全部逐字节等于整数参考，1000 次结果一致，每次 DMA 计数等于预期；舍入 half-even |
| `rknpu-sweep --family extra --repeat 10` | 支持的 17 例全部通过（非方形、奇数通道、i8、5×5、7×7 步长 2、64×64 与 96×96 多带、128×128 步长 2、depthwise 32 与 64 通道）；1 例不支持（输出零点 3 的 i8 ReLU） |

## mobilenet_v1_1.0_224_quant（O3）

`rknpu-graph compile` 后 28 个卷积全部在 NPU（3209 个任务），AvgPool、Reshape、Softmax 在 CPU；设备内存 29.4 MB（权重 23.4 MB）。

| 测试 | 结果 |
| --- | --- |
| 逐层（`--keep-tensors`，tabby） | 设备导出的 61 个张量（覆盖全部 32 个激活）逐字节等于 NPU 整数模型；主机模拟器同样一致 |
| 10 张图（复用缓冲区的模型） | 输出逐字节等于 NPU 整数模型，每张重复 10 次一致；DMA 计数等于各层预期之和（读 797534、权重 1699648、写 455333，16 字节单位） |
| 分类 | 10 张图的前 5 类别与顺序都与 CPU（TFLite 参考核）相同；期望类别都在前 5（8 张第 1，koala、pizza 第 2，CPU 上同样第 2） |
| CPU 路径（`--cpu`） | 输出逐字节等于 TFLite 参考核（设备上 3 张图） |

性能（设备上同一模型、同一输入 tabby，每轮先预热 1 次再计 10 次，A/B 交错 3 轮）：

| 指标 | 初版运行时 | 当前运行时 | 变化 |
| --- | --- | --- | --- |
| 单次推理墙钟（各轮平均） | 548 / 545 / 541 ms | 248 / 254 / 243 ms | −296 ms（−54%） |
| NPU 硬件时间（驱动报告） | 103–107 ms | 101–108 ms | 测量误差内 |
| 输出 | 逐字节一致 | 逐字节一致 | — |

加载时只为 regcmd 缓冲区保留主机副本，加载完成后释放文件的 DATA 副本：`rknpu-run` 与守护进程的峰值 RSS 均从约 85 MB 降到约 60 MB（加载期间仍同时持有文件与解析后的 DATA），守护进程运行后常驻 RSS 约 4.5 MB；推理耗时与输出不变。

资源（当前运行时，tabby，加载＋预热＋20 次）：

| 指标 | 实测 |
| --- | --- |
| lazy-cma 峰值 | 28.3 MiB（`/sys/devices/platform/onekvm-lazy-cma/stats` 的 `peak_in_use_bytes`），无回退、无失败；卸载后归零 |
| CPU | 墙钟 6.6 s 内 user 约 2.1 s、sys 1.5 s，约占单核 55% |
| 峰值 RSS | 约 60 MB |

权重布局放大使设备内存（28.3 MiB）远大于模型权重（约 4.2 M 参数）；与 1080p 推流同时运行时 CMA（48 MiB）可能不够，未测。

同一二进制把所有算子放在 CPU（`--cpu`，未优化的参考核）时约 5.9 s/次。当前每次推理中 NPU 段约 112 ms，CPU 段约 123 ms：读设备内存 36 ms（5.1 MB，写合并映射）、写设备内存 10 ms、重排 78 ms、CPU 算子 2 ms。

## PP-OCRv4 检测（O4）

`onnx_prepare.py` → `onnx_quantize.py`（int16 QDQ）→ `rknpu-graph compile`，输入 320×192：155 个算子，44 个卷积在 NPU（每个两遍），20 个 SE 卷积与其余逐元素算子在 CPU；89 段、3995 个任务（depthwise 按批切分后；之前 4425 个），设备内存 24.8 MB，主机内存 7.9 MB，`rknpu-run` 峰值 RSS 约 64 MB。

| 测试 | 结果 |
| --- | --- |
| 模拟器（`--keep-tensors`） | 全部张量逐字节等于整数参考 |
| PicoKVM | 输出逐字节等于整数参考（245760 字节 0 差异），重复 5 次一致；融合开、关两种运行方式结果相同 |
| 1080p 11 行样张（主机，检测走 rknpu 后端＋假设备，识别为 CPU 浮点） | CER 0.0%，11 行，0 行被拆分（忽略空格） |

单块耗时（PicoKVM，同一模型与输入，加载后连跑 5 次；毫秒，平均（最小））：

| 运行时 | 单块墙钟 | NPU 段 | CPU 段 |
| --- | --- | --- | --- |
| 初版（逐元素标量） | 698（686） | 约 160（硬件） | — |
| MERGE16 直接读 NPU 布局 | 667（634） | 176 | 456 |
| NEON 核（add16 96→29、mul16 35→16、requant16 14→5） | 599（581） | 192 | 436 |
| 按行打包直写设备缓冲区＋融合（当前） | 423（413） | 173 | 240 |
| 当前，关闭融合（`--no-fuse`） | 476（441） | 173 | 267 |

depthwise 按批切分后（3995 个任务）：435.7（420.7），NPU 段硬件 157 ms，输出不变。

当前每块 CPU 段：读设备内存 39 ms（7.6 MB，写合并映射，memcpy 约 195 MB/s；NEON 16 字节读实测慢 4 倍）、写设备内存与打包 78 ms（14.9 MB）、其余算子 122 ms（融合链 18 条 74 ms、未融合 merge16 55 ms、add16 28 ms、lut16 17 ms、mul16 16 ms）。

## PP-OCRv4 识别（O5）

```sh
python3 tools/rknpu-compile/onnx_prepare.py rec.onnx rec-prep.onnx
python3 tools/rknpu-compile/onnx_quantize.py rec-prep.onnx rec-q16.onnx --images lines.npy
rknpu-graph compile rec-q16.onnx -o rec.rkpu --mean 0.5,0.5,0.5 --std 0.5,0.5,0.5 --ctc-best
```

输入 48×320，107 个算子：MobileNetV1-Enhance 主干 33 个卷积在 NPU（19 个普通、14 个 depthwise，各两遍）；6 个卷积在 CPU（4 个小卷积、2 个权重装不下一个任务的 1×3 卷积，`CONV16`）；SVTR 颈部的 LayerNorm、Linear、多头注意力、Swish 与输出处的 CTC 最佳类为 CPU 浮点算子。67 段、7143 个任务，设备内存 36.2 MB（权重 25.6 MB），主机内存 5.9 MB，`rknpu-run` 峰值 RSS 约 94 MB。

| 测试 | 结果 |
| --- | --- |
| 模拟器（`--keep-tensors`） | 142 个张量全部逐字节等于参考 |
| PicoKVM | 3 条输入的两个输出（每步最大概率、类别）逐字节等于参考，重复 10 次一致 |
| 浮点核（`rknpu-opsf`） | 对照 double 参考；`exp_f32` 实测最大误差 1 ulp；x86 与 PicoKVM 校验和相同 |
| 参考与 ONNX Runtime | 10 条样本行共 400 步的类别与 ORT int16 QDQ 模型、浮点模型都相同 |
| 1080p 11 行样张（主机，检测、识别都走 rknpu 后端＋假设备） | CER 0.41%（忽略空格，相对 CPU 浮点基准的原文），11 行，0 行被拆分；2 处字符错误 |

单行耗时（PicoKVM，同一输入加载后连跑 10 次；毫秒，平均（最小））：

| 版本 | 单行墙钟 | NPU 段硬件 |
| --- | --- | --- |
| depthwise 留在 CPU（输入行装不下 CBUF） | 1172（1140） | 188 |
| depthwise 按批切分进 NPU（当前） | 760（738） | 285 |

当前每行 CPU 段约 430 ms：读设备内存 58 ms（11.4 MB）、写设备内存 179 ms（17.2 MB）、计算 193 ms。按算子：融合链 27 条 226 ms（含读写）、CONV16 77 ms（6 个）、Linear 61 ms（8 个）、MERGE16 17 ms、多头注意力 10 ms，其余各不到 8 ms。

## Recall 集成（O6）

检测、识别模型由 Recall 的 `onekvm-recall-models` 包装到 `models/rv1106/`（xz 压缩，安装时解开）。PicoKVM 上 Recall 依赖 `onekvm-extension-npu-runtime`；`onekvm-npu.service` 的 drop-in 在启动前加载 `onekvm_rknpu`，以 `Nice=19` 运行，并传 `--options max_device_memory=40M`。

| 测试（PicoKVM） | 结果 |
| --- | --- |
| 端到端 | 被控机 Firefox 打开 kernel.org，H.265 观看中录 25 s，停止后空闲分析：1 张截图、77 个文本框，页面标题、导航、版本号与日期可读（如 `The Linux Kernel Archives`、`Latest Release`、`7.3.5`、`2026-11-17`）；单张 1080p 126.6 s |
| 单张耗时（`onekvm-recall-ocr`，同一截图） | 检测 56 块 23.3 s（416 ms/块），识别 116 窗 85.6 s（738 ms/窗），共 109.9 s |
| 空闲退出 | 分析结束约 23 s 后 npud 退出；lazy-cma 在用 36.2 MB → 0，MemAvailable 85 → 170 MB |
| 无设备内存上限时 | 无人观看时 npud 装入两个模型（61 MB），之后观看者接入：编码器 3 MB 输出缓冲申请失败，kmpp 在 `mpp_enc_alloc_output_from_bufpool` 后空指针 oops，视频 0 帧直到重启。加 40M 上限后同一场景正常（下表第 2 行） |
| 推流中手动识别 | 第二次重复时，识别模型第二次加载处 rkcif 报 `rkcif_check_buffer_update_pingpong ... state 2` 和 videobuf2 WARNING，之后采集只剩 30 fps，直到断流 |

1080p60 H.264 WebSocket（跳过开流 4 s；增加延迟 = 到达时刻 − 采集时间戳，再减去最小值；毫秒）：

| 场景 | 时长 | fps | 每秒最少帧 | >50 ms 间隔 | 最大间隔 | 增加延迟 p99／最大 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线（无分析） | 116 s | 59.98 | 58 | 1 | 51 | 10.2／22.6 |
| 自动分析中接入观看（≤3 s 内暂停） | 115 s | 59.94 | 58 | 0 | 42 | 9.9／21.0 |
| 只跑检测（模型已驻留，npud `Nice=19`） | 76 s | 59.63 | 54 | 5 | 70 | 18.0／46.8 |
| 手动识别：加载、换模型 | 12 s | 50.29 | 33 | 25 | 205 | 101.6／199.0 |
| 手动识别：检测阶段 | 44 s | 55.37 | 43 | 37 | 108 | 41.1／76.7 |
| 手动识别：识别阶段 | 91 s | 58.97 | 54 | 10 | 67 | 20.4／41.6 |

推流中加载识别模型时的调度跟踪：CMA 单次分配都在 10 ms 内；kswapd 连续运行 14–21 ms，`Nice=19` 的推理进程在内核里时，视频线程唤醒后要等 20–33 ms；rkcif 帧 tasklet 最长间隔 67 ms。

NPU 与 CPU（PicoKVM，同一整数模型，`rknpu-graph compile --cpu` 得到全 CPU 版本，输出逐字节相同；CPU 段是未做 NEON 的参考核）：

| 模型 | NPU 墙钟（平均／最小） | CPU 墙钟 | 倍数 | 设备内存 | 主机内存（NPU／CPU） |
| --- | --- | --- | --- | --- | --- |
| 检测 320×192 一块 | 451／430 ms | 2677 ms | 5.9× | 24.8 MB | 7.9／9.3 MB |
| 识别 48×320 一窗 | 792／766 ms | 5658 ms | 7.1× | 36.2 MB | 5.9／10.0 MB |
| 1080p 一帧（56 块＋116 窗） | 109.9 s（实测） | 约 806 s（估算） | 约 7.3× | — | — |

## 后续

1. 性能：
   - 层间重排仍在 CPU；可改为 NPU 直接写下一层的输入布局，或设备缓冲区改用可缓存映射。
   - 分组路径每 16 个核只有 4 个产出有效输出；depthwise 的块对角权重使权重读取放大，每次推理权重 DMA 约 27 MB，设备内存也随之放大。
   - 16 位模型：读 NPU 输出受写合并映射限制（每块约 39 ms），可缓存映射需要改 lazy-cma 供给方；add16 可在乘数不超过 2^15 时走 32 位路径（需改导入器选乘数）。
2. PicoKVM 上的 Recall：
   - 没有视频解码硬件，截图靠 Recall 自带的 FFmpeg 软件解码（Recall `e5cf4c2` 起，H.264 与 H.265）：识别文字同时进行时，1080p 关键帧 H.264 约 0.2 s、H.265 约 0.6 s。
   - `/data` 在 524 MB 根分区，Recall 录制要求剩余 512 MiB，默认无法录制（测试时临时把数据目录绑定到存储分区）。
   - 推流中手动识别会劣化视频（上表）；默认设置下自动分析在有人观看时暂停。改善要靠内核侧：内存回收、PREEMPT_NONE 下的唤醒延迟、rkcif 乒乓状态出错后不恢复、kmpp 分配失败不检查。
   - 识别引擎启动时同时打开两个模型；在 40M 上限下首张截图多加载 2 次。
3. 识别模型的 CPU 段占一半以上：CONV16（2 个权重装不下一个任务的 1×3 卷积）可在累加不溢出时走 32 位 NEON；Linear 走 NEON 需先确认 flush-to-zero 不改变结果；depthwise 展开使写设备内存达 17 MB/行。
