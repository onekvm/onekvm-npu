# rknpu-compile

主机工具：把一个量化 conv2d 编译成 `.rkpu`（格式见 [rknpu-model-format.md](rknpu-model-format.md)），并可生成参考输入输出供设备测试。整个 TFLite 图用 [rknpu-graph](rknpu-graph.md)，它对每个卷积调用同一个编译器。寄存器编程移植自 Mesa rocket（MIT，`tools/rknpu-compile/compiler.cpp` 文件头列出出处与改动），RK3588 常量改为按 SoC 的参数表。

```sh
make rknpu-tools
build/rknpu-compile tools/rknpu-compile/examples/conv1x1-16.json -o conv.rkpu \
    --random-input 3 --write-input conv.in --expect conv.out
build/conformance build/onekvm-npu-rknpu.so conv.rkpu conv.in -- conv.out 0
```

## 输入

JSON（示例在 `tools/rknpu-compile/examples/`）：

| 字段 | 说明 |
| --- | --- |
| `name` | 模型名 |
| `dtype` | `u8`（默认）、`i8` 或 `i16`；按张量统一的 per-tensor 量化。`i16` 见下文“16 位卷积” |
| `input` | `height`、`width`、`channels`、`scale`、`zero_point` |
| `weights` | `kernel`（`[h, w]` 或整数）、`scale`、`zero_point`；数据三选一：`data`（OHWI 整数列表，depthwise 为 1HWC）、`file`（原始字节，相对 JSON 所在目录）、`random`（种子） |
| `bias` | 可选；`data`（int32 列表）、`file`（`out_c` 个 int32）或 `random`；缺省为 0 |
| `output` | `channels`（depthwise 时等于输入通道）、`scale`、`zero_point` |
| `depthwise` | `true` 为逐通道卷积（倍数 1） |
| `stride` | `[h, w]` 或整数 |
| `padding` | `"valid"`、`"same"`（TFLite 规则）或 `[top, left, bottom, right]` |
| `activation` | `none`、`relu`、`relu6`、`relu_n1_to_1` |

QDQ ONNX 输入尚未实现。

## 选项

| 选项 | 说明 |
| --- | --- |
| `-o FILE` | 输出 `.rkpu` |
| `--soc rv1106\|rk3588` | 目标参数（默认 rv1106） |
| `--set NAME=VALUE` | 覆盖一个 SoC 参数，可重复 |
| `--soc-params` | 列出参数、取值与依据，以及该 SoC 未确认的参数 |
| `--input FILE` / `--random-input SEED` | 参考输出用的 NHWC 输入 |
| `--write-input FILE` | 保存所用输入 |
| `--expect FILE` | NPU 整数模型的输出（设备应逐字节一致）；`i16` 为第一遍的低字节 |
| `--expect-hi FILE` | `i16`：第二遍的输出 |
| `--expect-tflite FILE` | TFLite 参考输出 |
| `--round MODE` | `--expect` 采用的舍入：`half-even`（默认，RV1106 实测）、`half-up`、`half-away`、`trunc`、`floor` |
| `--dump` | 打印说明、逐条 regcmd（寄存器名与值）和重定位 |

退出码：0 成功；1 输入无效；2 用法错误；3 合法卷积但生成器还不支持（`-ENOTSUP`，调用者应改走 CPU）。

## 生成规则

- 单卷积模型为单个 NPU 段；输入过大时按 Mesa 规则沿 H 切成多个任务，经 PC 链（`PC_BASE_ADDRESS` + `PC_REGISTER_AMOUNTS`）串联，一次 SUBMIT 执行。
- 每个任务的 regcmd 以 4 条尾部命令结束：链地址（单任务为 0）、链长度、`0x0041…`、`0x0081…` 操作使能。
- 权重按 `pack_weights()` 排为 NPU 布局；u8 转 int8，补齐通道填权重零点。偏置折入 `−x_zp × Σ(w − w_zp)`，再按 `CLIP_TRUNCATE` 缩放。
- 重新量化：`OUT_CVT_SCALE`/`SHIFT` 来自 TFLite 乘数；默认沿用 Mesa 的有效数字 +1，与 TFLite 最多差 1；`requant_nearest=1` 改为最近值。
- 激活：下界等于输出零点的 ReLU 用硬件 ReLU；只靠 int8 饱和即可表达的激活不需额外处理；其余返回不支持。
- 16 位卷积（`i16`，只有 RV1106 分组路径）：激活与权重为 int16（小端），输入取值 [−16384, 16383]，权重零点 0，输出零点为 128 的倍数，不带激活（由合并两遍输出的 CPU 算子做）。DPU 不能写 16 位结果，每个计算任务执行两遍，复用 CBUF 中的数据与权重：第一遍写 `r + int8(zp mod 256)` 先饱和到 int16 再取低字节（`r` 为半偶舍入后的 `acc × scale >> shift`），第二遍把移位加 7、偏移为 `zp / 128` 的结果饱和到 int8，写进第二个输出缓冲区。高字节未饱和时 CPU 可由两遍精确还原 `e = r + zp`；饱和时还原为 16256 或 −16384。参考实现 `conv_npu16()`。要求每个输出通道 `16384 × Σ|w| + |bias − x_zp × Σw| < 2^31`，否则返回不支持。
- 不支持（退出码 3）：输入单通道（Mesa 另有路径，未移植）、宽或高超过 2047、核大于 31、步长大于 7、上/左填充超过 15、通道超过 8192、Mesa 切分规则无法覆盖的形状。

### RV1106 分组路径（`rv1106_grouped=1`，RV1106 默认）

- 任务顺序：每个输入带先用图像模式任务把输入行（每次至多 `load_rows` 个 32 字节行）拷进 CBUF 的高位数据组；每个核组段先跑一个 4 像素的权重预装任务（输出写暂存区），再跑复用数据与权重的计算任务。每个任务至多装载 `weight_task_bytes`（32 KiB）权重。
- 输入：C2 = 16（通道 ≤ 16）或 32，行按 64 字节对齐；`input_border=1` 时边框存入张量（`origin`），硬件做 valid 卷积，CNA 填充值写 0。
- 输出：实核 r 放在硬件核 16(r/4) + 4(r%4)，每 4 个实核一个输出面（C2 = 4），输出行宽补到每带像素数为 4 的倍数。
- `fold_bias=1`：旁路 BS。权重写 `w − w_zp`，超出 int8 的部分拆到该输入通道的副本；`bias − x_zp × Σ(w − w_zp)` 拆成常量通道（每个抽头 127 × 权重，余数放在值为 1 的通道）。额外通道写入模型的通道来源表，运行时打包输入时填入。`OUT_CVT` 只做缩放、移位与输出零点，所以输出零点高于 −128 的 ReLU 与需要 `CLIP_TRUNCATE` 的累加返回不支持。
- depthwise：按 4 通道一组把输入通道切成分片，每片存储通道（实通道、副本、常量）不超过 32，占一个输入面；每片按块对角权重作稠密卷积（计算任务的数据基址指向该面），所以 depthwise 走与稠密卷积相同的硬件路径。
- 编译器给出每次执行的 DMA 计数预期（`rknpu-sweep` 比对）。

## SoC 参数

`rknpu-compile --soc-params --soc rv1106` 打印完整表。依据分四类：`known`（GPL 厂商驱动）、`doc`（公开文档的对齐规则）、`mesa`（沿用 RK3588 的 Mesa 值）、`guess`（未确认）。RV1106 已知：PC 前端与 RK3588 相同、取数拍 2 条命令、TASK_CON 任务号 16 位、单核、32 位 DMA、int8 卷积输出通道对齐 16、depthwise 对齐 32、无 FP16。其余参数见 [rknpu-status.md](rknpu-status.md)，由设备扫描确认后再改默认值。
