# rknpu 模型格式（.rkpu）

`rknpu-compile`（单个卷积）与 `rknpu-graph compile`（整个 TFLite 图）生成、`backends/rknpu` 加载的模型文件，扩展名 `.rkpu`（后端 `model_format` 为 `rkpu`）。格式自有，与厂商 `.rknn` 无关。定义见 `backends/rknpu/rkpu_format.h`，解析与校验见 `rkpu_format.cpp`。

## 总体

小端；文件 = 文件头 + 节表 + 各节（8 字节对齐）。每类节最多一个。表项大小写在节表中，读取方只读自己认识的前缀，新字段只能追加在表项末尾。

| 文件头字段（64 B） | 说明 |
| --- | --- |
| `magic` | `OKRKNPU\0` |
| `version` | 1；更大的版本返回 `-ENOTSUP` |
| `header_size`、`section_count`、`section_entry_size`、`section_table_offset`、`file_size` | 结构与边界 |
| `soc` | 1 = RV1106，2 = RK3588 |
| `pc_data_amount_scale`、`pc_task_number_bits` | 生成时的 PC 参数；须与驱动 QUERY 一致，否则加载返回 `-ENOTSUP` |
| `dma_address_bits` | 只支持 32 |
| `regcmd_align` | regcmd 起始对齐（字节） |

## 节

| 类型 | 节 | 表项 | 内容 |
| --- | --- | --- | --- |
| 1 | BOS | 48 B | 缓冲区：种类（REGCMD / WEIGHTS / BIASES / TENSOR / HOST）、大小、对齐、初始内容在 DATA 中的位置；HOST 为运行时分配的主机内存，只给 CPU 算子用，不能出现在任务、重定位或 NPU 段的 BO 列表里 |
| 2 | TENSORS | 216 B | 名称、输入/输出/内部、序号、dtype（U8/I8/I16；F32 只用于 NHWC；内部 NHWC 常量可为 I32）、NHWC 维度、scale、zero_point、所在 BO 与偏移、布局参数 |
| 3 | TASKS | 24 B | 一个 PC 任务：regcmd BO、偏移、命令数（含尾部 4 条）、`int_mask` |
| 4 | RELOCS | 32 B | 重定位，见下 |
| 5 | SEGMENTS | 32 B | 执行段，按表中顺序执行：NPU 段 = 连续任务 + BO 列表（先输入后输出），对应一次 SUBMIT；CPU 段 = 连续的 CPU 算子 |
| 6 | BO_LISTS | 4 B | 段引用的 BO 序号 |
| 7 | CPU_OPS | 64 B | CPU 算子：种类、参数在 CPU_ARGS 中的位置与个数、10 个 int32 参数，见“CPU 算子” |
| 8 | DATA | — | BO 初始内容（regcmd 模板、权重、偏置） |
| 9 | NOTES | — | 文本：编译参数、量化、任务切分、SoC 参数 |
| 10 | CHANNEL_MAP | 4 B | NC1HWC2 张量各存储通道的来源，见“张量布局” |
| 11 | CPU_ARGS | 4 B | CPU 算子的张量序号：先输入后输出 |

## 张量布局

张量有两种布局。`FMT_NHWC`（2）放在 HOST 缓冲区：按 dtype 紧凑存放的 NHWC 字节（u8 不异或，I32 小端），`size` 等于元素数 × 元素大小，布局字段（`c2`、`surfaces`、行距、面距、`pad_value`、`origin`、通道来源表）全为 0；带初始内容的内部 NHWC 张量是常量（CPU 卷积的权重与偏置），只有它们的第一维可以不为 1。

`FMT_NC1HWC2`（1）放在 TENSOR 缓冲区，为 NPU 侧布局，每个原子 `c2` 个通道（RK3588 与 RV1106 输入为 16，RV1106 分组路径的输出为 4）：第 `c1` 个面起于 `c1 × surface_stride`，第 `y` 行起于面内 `y × line_stride`，第 `x` 列起于行内 `x × c2 × 元素字节数`。紧凑存放时 `line_stride = W × c2 × 元素字节数`、`surface_stride = H × line_stride`；行距、面距可以更大。元素为 int8（u8 张量按位异或 `0x80` 存放）或小端 int16；I16 张量的 `pad_value` 与常量为 16 位。

张量可以带存储边框：`origin = pad_left << 16 | pad_top` 表示元素 (0, 0) 存在第 `pad_top` 行、第 `pad_left` 列，存储区须容纳 `H + pad_top` 行、`W + pad_left` 列。存储区里不对应任何元素的字节（补齐通道、边框行列、行尾与面尾）都填 `pad_value`。后端在每次执行前后完成 NHWC 与该布局的转换，对外描述始终是 NHWC。

张量可以用通道来源表决定每个存储通道的内容：`chan_map_count` 为 0 时元素通道 `c` 存为存储通道 `c`；否则存储通道 `i`（`i < chan_map_count`）按 CHANNEL_MAP 第 `chan_map_first + i` 项填写，其余存储通道填 `pad_value`。表项为元素通道号（小于 `C`）时在元素区复制该通道（u8 同样异或），边框填 `pad_value`；带 `0x80000000` 时为常量，低 8 位是 int8 值（I16 张量为低 16 位的 int16 值），填在每个存储位置（含边框，不做 u8 异或）；`0x40000000` 表示整个通道填 `pad_value`。每个元素通道至少出现一次，读回张量时取第一次出现的位置。RV1106 分组路径用它放权重零点越出 int8 的残差（复制通道）、偏置与输入零点修正（常量通道），depthwise 按 32 通道分片时每片的通道也由它排列。`chan_map_count` 不得超过 `surfaces × c2`。

## CPU 算子

除 `CONVERT` 外，算子的张量都是 `FMT_NHWC`、batch 为 1 的 8 位激活。参数下标：0 步长 H、1 步长 W、2–5 上/左/下/右填充、6–7 窗口 H/W、8 激活（0 无、1 ReLU、2 ReLU6、3 ReLU_N1_TO_1）、9 depthwise；`CONCAT` 的 0 为轴、`SOFTMAX` 的 0 为 beta 的 float 位。

| 种类 | 输入 → 输出 | 说明 |
| --- | --- | --- |
| 1 CONVERT | 1 → 1 | 维度、dtype、量化相同，布局任意：NPU 输出布局 → 下一层输入布局（边框、通道来源表），或与 NHWC 互转 |
| 2 CONV | 输入、权重、偏置（`0xffffffff` 为无）→ 1 | TFLite 卷积/depthwise；权重 OHWI（depthwise 1HWC）、偏置 I32 `[1,1,1,out_c]` |
| 3 AVG_POOL、4 MAX_POOL | 1 → 1 | 输入输出量化相同；填充小于窗口 |
| 5 ADD | 2 → 1 | 三者维度相同（不广播） |
| 6 CONCAT | n → 1 | 沿 NHWC 轴 1–3 |
| 7 RESHAPE | 1 → 1 | 元素数、dtype、量化相同 |
| 8 SOFTMAX | 1 → 1 | 沿通道维 |

整数算法与 TFLite 参考核逐位一致（`backends/rknpu/reference.*`、`cpu_ops.*`），与主机参考共用同一份代码。

16 位图（`cpu_ops16.*`）的算子：张量为 I16 NHWC（另注者除外），零点取自张量。参数：0 `M0`、1 `M1` 为乘数（≥ 0），2 `K` 为共同移位（0–62），实数比值约为 `M / 2^K`；8 `CLAMP` 为 `uint16(lo) | hi << 16`（−16384 ≤ lo ≤ hi ≤ 16383）；`CONV16` 另用 0–5 步长与填充、6 `OUT_CVT` scale（1–65535）、7 shift（0–60）、9 depthwise。

| 种类 | 输入 → 输出 | 说明 |
| --- | --- | --- |
| 9 MERGE16 | lo、hi → 1 | 16 位 NPU 卷积的两遍 I8 输出（同一布局）合并成 I16 NHWC，再按 `CLAMP` 截断 |
| 10 CONV16 | 输入、权重（I16 OHWI，depthwise 1HWC）、偏置（I32 或无）→ 1 | 与 NPU 结果逐位相同的 16 位卷积（小卷积留在 CPU）；输出零点为 128 的倍数 |
| 11 NORMALIZE | U8、表（I16，C × 256）→ 1 | 输入像素逐通道查表 |
| 12 LUT16 | 1、表（I16 或 F32，32768 项）→ 1 | 输出 dtype 同表 |
| 13 ADD16 | 2 → 1 | 维度相同；`M0`、`M1`、`K`、`CLAMP` |
| 14 MUL16 | x `[1,H,W,C]`、s `[1,1,1,C]` → 1 | `M0`、`K` |
| 15 GAP16 | `[1,H,W,C]` → `[1,1,1,C]` | 全局平均；`M0` 含 1/(H·W) |
| 16 RESIZE16 | 1 → 1 | 最近邻，整数倍数取自维度；量化相同 |
| 17 D2S16 | 1 → 1 | DepthToSpace CRD，块 `P_BLOCK`（下标 0）；量化相同 |
| 18 REQUANT16 | 1 → 1 | 维度相同；`M0`、`K` |
| 19 CONCAT16 | n → 1 | 沿通道；量化都与输出相同 |

浮点与混合算子（`cpu_opsf.*`，识别模型的序列部分）：F32 张量为 `[1,1,R,C]`（另注者除外），按行存放、每行 C 个数。浮点参数存 float 位：0 `EPS`、0 `HEADS`、1 `SCALE`。核用 `-ffp-contract=off` 编译、固定求和顺序、自带 `exp_f32`（结果低于 FLT_MIN 时取 0），x86 与 ARM 结果逐位相同。

| 种类 | 输入 → 输出 | 说明 |
| --- | --- | --- |
| 20 AVGPOOL16 | I16 `[1,H,W,C]` → `[1,OH,OW,C]` | 无填充；0–1 步长、6–7 窗口，乘数 8 `M`、移位 9 `K`（含 1/(kh·kw)） |
| 21 QUANT16 | F32 → I16 | 元素数相同；按输出的量化取整（就近偶数）并截断到 15 位范围 |
| 22 LAYERNORM | x、gamma、beta（F32 `[C]`）→ F32 | 沿最后一维；`EPS` |
| 23 LINEAR | x `[1,1,R,K]`、w（F32 `[1,1,N,K]`）、偏置（F32 `[N]` 或无）→ `[1,1,R,N]` | |
| 24 MHA | qkv `[1,1,T,3D]` → `[1,1,T,D]` | 多头自注意力，q/k/v 依次排列；`HEADS` 整除 D，`SCALE` 乘在点积上 |
| 25 SWISH | F32 → F32 | x · sigmoid(x) |
| 26 ADD_F32 | 2 → 1 | 维度相同 |
| 27 CTC_BEST16 | I16 `[1,H,W,C]`、表（F32，32768 项）→ prob、index（F32 `[1,H,W,1]`） | 每行 softmax 的最大概率与首个最大下标；表为 `exp(−d·scale)` |

## 重定位

`RELOC_REGCMD_VALUE`：把 `bo` 中 `offset` 处的 64 位命令的值字段（bit 16..47）设为 `target_bo` 的 DMA 地址 + `addend` 的低 32 位。模板中该字段必须为 0，`offset` 8 字节对齐且位于初始内容内。地址寄存器（输入、权重、偏置、输出、下一任务 regcmd）都以重定位表示，模型本身与加载地址无关。

## 加载

1. 解析并校验（见下），核对 PC 参数与驱动 QUERY。
2. 每个 BO 调用一次 `CREATE_BO`，检查地址对齐且在 32 位范围内。
3. 在 regcmd 缓冲区的主机副本上应用重定位，结果超出 4 GiB 即拒绝；其余缓冲区直接从 DATA 复制初始内容，然后 `FINI_BO`。
   HOST 缓冲区在主机内存分配并复制初始内容。加载完成后释放 DATA 的副本。
4. 每个 NPU 段生成一个 job（任务＋输入/输出 BO 句柄）。

执行时先把输入转换进各输入张量，再按顺序执行各段：NPU 段一次 SUBMIT，CPU 段依次执行算子；CPU 读写设备缓冲区前后做 `PREP_BO`/`FINI_BO`。设备映射是写合并的，读回时先整块复制到缓存内存再重排。

## 校验

`parse()` 与 `validate()` 拒绝（`-EINVAL`）：越界或重叠的节、重复的节、截断的文件；超过 64 MiB 的 BO；张量不在 BO 内、布局与缓冲区种类不符、维度不是 1×H×W×C（NHWC 常量除外）、输入输出不是 U8/I8/I16/F32、F32 张量用 NPU 布局、序号不连续；任务 regcmd 取数范围（按 PC 拍数取整）越界、`PC_DATA_AMOUNT` 超过 16 位、`int_mask` 为 0 或超出 bit 16；任务数超过 `2^pc_task_number_bits − 1`；重定位未对齐、越界或模板非零；通道来源表项越出 CHANNEL_MAP、源通道不小于 `C`、常量带多余位或未定义的标志、表长超出存储通道数、缺少某个元素通道；HOST 缓冲区出现在任务、重定位或 NPU 段里，任务属于 CPU 段；CPU 算子的参数越出 CPU_ARGS、张量序号越界、维度或量化不符合上表、步长与窗口为 0、输出写到输入张量。合法但本实现不能运行的文件返回 `-ENOTSUP`：新版本、非 32 位 DMA、未知的 CPU 算子种类。
