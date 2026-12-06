# onekvm-npu

OneKVM 统一 NPU 运行时：一个按需启动的推理守护进程，加上每个厂商一个后端。设计与分层见 `docs/zh/design.md`。

| 路径 | 内容 |
| --- | --- |
| `include/onekvm/npu_backend_v1.h` | 后端 C ABI：加载模型、张量描述、执行（截止时间）、取消、统计 |
| `include/onekvm/npu_protocol_v1.h` | 守护进程 socket 协议（`/run/onekvm-npu.sock`） |
| `src/npud.cpp` | `onekvm-npud`：systemd socket 按需激活；先选能打开的加速器后端，否则用 CPU 后端；模型按需加载并常驻（模型文件映射读取，不复制），加速器内存不足或超过后端上限时卸载最久未用的模型、下次执行再加载，空闲 30 s 后退出并释放；客户端断开即取消其请求 |
| `include/onekvm/npu_client.hpp` | C++ 客户端（头文件） |
| `src/npu_cli.cpp` | `onekvm-npu info｜describe｜load｜run`：命令行客户端；`run` 的模型可以是文件路径 |
| `backends/ax/` | AX630C（NanoKVM Pro）：开源驱动 `onekvm_ax630c_npu`（osdrv-ax620e `kernel/npu`），解析 Pulsar2 `.axmodel`（单个 NPU 子图），不用厂商库；编译需 `AXNPU_INC`（默认 `../osdrv-ax620e/include/uapi`） |
| `backends/rknpu/` | RV1106（PicoKVM）：开源驱动 `onekvm_rknpu`，执行 `rknpu-compile` 生成的 `.rkpu`（regcmd 程序），不用厂商库；UAPI 副本在 `include/onekvm/uapi/`；状态与未知项见 `docs/zh/rknpu-status.md` |
| `backends/cvi/` | SG2002（NanoKVM）：cviruntime，内存来自 onekvm-lazy-cma 的 ION 堆（cviruntime 补丁在 onekvm-distro） |
| `backends/cpu/` | ONNX Runtime：参考输出与无加速器设备 |
| `backends/mock/` | 测试后端 |
| `tests/ax_fake_device.c` | 主机上代替 `/dev/onekvm-ax-npu` 的 LD_PRELOAD 库，检查 ax 后端写入 OCM 的内容 |
| `tests/rknpu_fake_device.cpp` | 主机上代替 `/dev/onekvm-rknpu` 的 LD_PRELOAD 库，检查 ioctl 与 regcmd，由寄存器模拟器执行卷积 |
| `tests/` | 后端一致性测试（任意后端 `.so`＋模型＋参考输入输出）、守护进程与取消测试 |
| `tools/convert-cvi.sh` | 在 `sophgo/tpuc_dev` 容器中用 TPU-MLIR 把固定尺寸 ONNX 转成 cv181x `.cvimodel` |
| `tools/rknpu-compile/` | 量化单卷积（JSON）→ `.rkpu`，寄存器编程移植自 Mesa rocket（MIT），见 `docs/zh/rknpu-compiler.md` |
| `tools/rknpu-o1/` | `rknpu-o1`：驱动检查（O1）：QUERY、BO 分配循环与 CmaFree、dma-buf 导出导入、SUBMIT 超时与复位恢复 |
| `tools/rknpu-sweep/` | 卷积族扫描（O2）：逐字节对比整数参考并判定 NPU 舍入，见 `docs/zh/rknpu-sweep.md` |
| `systemd/` | `onekvm-npu.socket`、`onekvm-npu.service` |

运行时不带模型：调用者用 `ONEKVM_NPU_OP_LOAD` 交出已打开的模型文件（`npu_client.hpp` 的 `load()`、`onekvm-npu load FILE`），或把模型放进模型目录 `/usr/share/onekvm-npu/models/<id>/model.<格式>`、上传目录 `/data/onekvm/npu-models` 按 ID 引用（格式由后端决定：`cvimodel`、`axmodel`、`rkpu`、`onnx`）。文字识别（OCR）在 Recall（`onekvm-recall-ocr`，模型包 `onekvm-recall-models`）。

插件市场包“NPU 运行时”（扩展 ID `npu-runtime`，`extension/`，配方在 onekvm-distro）只带清单和健康检查，安装时带上本包和机型后端；不进系统镜像。NPU 内核模块由当前 MMF 树构建，锁定的 MMF 版本还没有这个包，所以配方不把它写成依赖。NanoKVM 上 Recall 依赖这个运行时包。

主机测试：`make test`（mock 后端；rknpu 单元测试、模拟器扫描与假设备一致性测试，也可单独 `make rknpu-test`）；CPU 后端需 ONNX Runtime 发布包，`make cpu ORT=<目录>`，再用 `build/conformance build/onekvm-npu-cpu.so MODEL IN -- EXPECTED` 与 `tests/daemon-test.sh`。设备包只经 `onekvm-distro` 构建。

许可证：本仓库默认 MIT（`LICENSE`）；转写自 TensorFlow Lite／gemmlowp 的 5 个文件为 Apache-2.0，移植自 Mesa rocket 的文件保留原 MIT 声明，内核驱动接口头文件为 GPL-2.0 WITH Linux-syscall-note，清单见 `NOTICE`，每个源文件以 SPDX 标注。厂商运行时按各自条款。
