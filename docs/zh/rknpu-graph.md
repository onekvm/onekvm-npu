# rknpu-graph 与 rknpu-run：整图编译与逐层验证

`rknpu-graph`（主机）读取 TFLite 模型或 QDQ ONNX 模型（16 位图），按参考核逐位计算，并把整图编译成多段 `.rkpu`；`rknpu-run`（设备或主机模拟器）执行 `.rkpu`，检查重复运行一致，报告耗时与 DMA 计数，并可导出每个张量。两者配合完成逐层逐字节验证。

## 用法

```sh
# 主机：查看、参考运行、编译
rknpu-graph info mobilenet_v1_1.0_224_quant.tflite
rknpu-graph ref  mobilenet_v1_1.0_224_quant.tflite tabby.bin --dump ref/
rknpu-graph compile mobilenet_v1_1.0_224_quant.tflite -o mb.rkpu
rknpu-graph compile mobilenet_v1_1.0_224_quant.tflite -o mb-keep.rkpu --keep-tensors

# 设备：运行、计时、导出
rknpu-run mb.rkpu tabby.bin --repeat 10 --expect tabby.expect --times
rknpu-run mb-keep.rkpu tabby.bin --dump dump/

# 主机：逐张量对比设备导出与 NPU 整数模型
rknpu-graph compare mobilenet_v1_1.0_224_quant.tflite tabby.bin --keep-tensors --against dump/
```

输入文件是原始 NHWC 字节，每个图输入一个文件。

| 子命令 | 作用 |
| --- | --- |
| `info` | 每个算子、张量形状与量化一行 |
| `ref` | TFLite 参考核逐位计算；打印 `[1,N]` 输出的前 5；`--dump DIR` 写出每个激活 |
| `compile` | 生成 `.rkpu`，打印每个算子在 NPU 还是 CPU、任务数、权重字节、DMA 预期 |
| `expect` | 同 `ref`，但 NPU 上的卷积换成 NPU 整数模型（设备应逐字节一致的值） |
| `compare` | 读取 `rknpu-run --dump` 目录，逐张量与 `expect` 的值比较 |

编译选项（`compile`、`expect`、`compare` 须一致）：`--cpu` 全部在 CPU；`--keep-tensors` 不复用激活缓冲区，导出能看到每一层；`--cpu-op N` 把第 N 个算子留在 CPU；`--ctc-best` 见下文。

`rknpu-run` 选项：`--emulate` 用主机模拟器；`--repeat N` 运行 N 次，输出或 DMA 计数与第一次不同即失败；`--out PREFIX` 写出输出；`--expect FILE` 与输出比较（可重复，依次对应各输出）；`--dump DIR` 写出每个 8 位张量与 `manifest.txt`；`--times` 打印每段耗时及 CPU 时间去向（读设备内存、写设备内存、重排、CPU 算子）。

退出码：0 成功；1 错误或不一致；2 用法错误；3 模型不支持（`rknpu-graph`）。

## QDQ ONNX（16 位图）

```sh
# 主机：浮点改写、int16 量化（需 onnx、onnxruntime、numpy）、编译
python3 tools/rknpu-compile/onnx_prepare.py det.onnx det-prep.onnx
python3 tools/rknpu-compile/onnx_quantize.py det-prep.onnx det-q16.onnx --images tiles.npy
rknpu-graph compile det-q16.onnx -o det.rkpu
```

- `onnx_prepare.py` 只做等价的浮点改写：常量节点转初始值、Conv 后的标量仿射与 BN 折进卷积、`x+3 → Clip(0,6) → ×x → /6` 合成 HardSwish、核与步长都为 2 的 ConvTranspose 改成 1×1 卷积加 DepthToSpace（CRD）。
- `onnx_quantize.py` 用 ONNX Runtime 静态量化（MinMax、int16 激活、逐通道 int16 权重），再把激活改成 15 位范围（两遍输出能还原的 [−16319, 16191]）、零点取 128 的倍数，并把被量化吸收的 ReLU 还原为显式 Relu。HardSwish 之后的标量 Mul/Add 与输出 Sigmoid 保持浮点，由导入器变成查表。`--images` 为 uint8 `[N,H,W,C]` 校准图，通道顺序与模型输入相同。
- 导入（`onnx_import.cpp`）：图输入变为 U8 NHWC，`NORMALIZE` 查表完成 `(x/255 − mean)/std`（`--mean`、`--std`，默认 PaddleOCR 的值）；逐通道权重改为每张量 int16，每个输出通道 `Σ|w|` 不超过 65000 步，保证 NPU 32 位累加不溢出；反量化与下一次量化之间的逐元素浮点链（Relu、HardSwish、HardSigmoid、Sigmoid、Clip、标量四则）变成一张 32768 项的表，以图输出结束的链用浮点表；只做截断的表并入前面的卷积或 Add。
- 支持的算子：Conv（group 1 或 depthwise）、两个激活的 Add 与 Mul（Mul 的一方为 `[1,C,1,1]`）、GlobalAveragePool、Resize（nearest、asymmetric、整数倍）、DepthToSpace（CRD）、Concat（通道）及上述逐元素链。
- 16 位卷积在 NPU 上跑两遍输出，`MERGE16` 合并；只有 1 个像素的 1×1 卷积（SE 块）留在 CPU（`CONV16`，与 NPU 结果逐位相同）。`--cpu` 编译的模型与 NPU 模型逐字节一致。
- 识别模型（PP-OCRv4 rec）：`onnx_prepare.py` 另做常量折叠、把展开的 LayerNorm 合成 LayerNormalization、把同一投影切出 q/k/v 的自注意力合成 `com.microsoft.MultiHeadAttention`、把输出前的 `(1,T,K)×(K,N)` MatMul 改成 1×1 卷积；`onnx_quantize.py` 让非 4 维的节点（SVTR 颈部与输出 Softmax）保持浮点。导入器把 Transpose、Reshape、Squeeze、Unsqueeze、Flatten、Slice 当作视图（不搬数据），浮点部分变成 CPU 浮点算子（LAYERNORM、LINEAR、MHA、SWISH、ADD_F32，进出处为 QUANT16 与查表），AveragePool 为 AVGPOOL16。
- `--ctc-best`：图输出处的 Softmax 不输出整张概率，改为每步的最大概率与类别下标两个 F32 输出（`CTC_BEST16`），供 CTC 贪心解码。
- depthwise 卷积展开成块对角的多组权重；装不下 CBUF 时按连续几组一批（每批占满数据区）切分，仍放不下的单组按行带切分。

## 编译规则

- `check_graph` 先按 TFLite 各算子的接受规则检查整图。
- 卷积、depthwise、全连接逐个交给单卷积编译器；能映射的成为一个 NPU 段，不能映射的（`-ENOTSUP`）留在 CPU（`CPU_CONV`，TFLite 参考算法）。全连接在 CPU 上的参考算法与卷积不同，暂不支持留在 CPU；逐通道量化暂不支持。
- 池化、Add（不广播）、Concat、Reshape、Softmax 为 CPU 算子，与 `rknpu-graph ref` 共用 `cpu_ops`。
- 层间由 `CPU_CONVERT` 把上一卷积的输出布局（C2 = 4）转成下一卷积的输入布局（边框、副本与常量通道）或 NHWC。图输入只喂给一个 NPU 卷积时直接打包进该卷积的输入张量。
- 默认按生命周期复用激活缓冲区（NPU 与主机分别复用；带初始内容的缓冲区不复用）。

## 一致性层次

| 比较 | 依据 |
| --- | --- |
| `ref` 与 TFLite 解释器 | 参考核（`BUILTIN_REF`）下每个激活逐字节一致；优化核在个别图上的 logits 层相差 1（输出与前 5 不变） |
| `--cpu` 编译的模型与 `ref` | 逐字节一致（同一份整数代码） |
| NPU 编译的模型与 `expect` | 逐字节一致；NPU 的 `OUT_CVT` 舍入与 TFLite 的定点乘法不同，所以 NPU 层与 TFLite 可差 1 |
