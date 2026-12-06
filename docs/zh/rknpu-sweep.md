# rknpu-sweep：O2 卷积扫描

在 NPU（`/dev/onekvm-rknpu`）或主机模拟器上运行一组单卷积模型，逐字节与整数参考比较，用于门槛 O2 和确定未知参数。

```sh
build/rknpu-sweep --emulate --family all --repeat 2   # 主机：自洽检查（make test 已包含）
rknpu-sweep --family o2 --repeat 1000 --save-dir /tmp/sweep   # 设备
```

## 用例

| 族 | 内容 |
| --- | --- |
| `o2`（默认） | Cin {16, 32, 64} × Cout {16, 32} × 核 {1, 3} × 步长 {1, 2} × H=W {8, 16, 31} × ReLU 开/关 × valid/same（1×1 不重复 same），共 216 个，最简单的 `k1x1-s1-h8w8-c16o16-valid-u8` 在前；另加 6 个舍入用例 `tie*` |
| `extra` | 非方形、奇数通道（3/5/24 入，5/17/33 出）、i8、depthwise、5×5 与 7×7、需多任务切分的大输入 |
| `all` | 两者 |

`tie*` 用例：乘数恰为 2^−k（关闭 Mesa +1）、数据只在零点 ±3 内，大量结果落在正中间，五种舍入给出不同字节。随机数据几乎碰不到正中间，只靠它分不清舍入方式。

## 每个用例

1. 编译（不支持的形状记为 unsupported，不算失败）、加载、随机输入执行。
2. 用同一输入再跑 `--repeat − 1` 次，结果须完全相同。
3. 对五种舍入分别计算整数参考，记下逐字节相同的模式；同时给出与 TFLite 的差异个数和最大差。
4. 驱动提供时打印 `INT_RAW_STATUS`、`TASK_STATUS` 与三个 DMA 计数（原始值，16 字节为单位），并与编译器的预期比较（RV1106 分组路径）：读计数 = 输入装载 + 偏置读取 + regcmd 取指，权重计数 = 权重装载，写计数 = 全部 DPU 写出（含暂存区）。每次执行都比较。
5. 没有任何模式匹配时，按 `--save-dir` 保存输入、输出、half-up 参考和模型。
6. 给了 `--save-dir` 时，执行前把输出张量填成 0xa5。执行失败也保存原始输出 `output-raw`、half-up 参考和模型，从中可看出 NPU 写了多少、写了什么。加 `--capture-repeats` 时，每次执行都保存原始输出 `iter-N.raw` 和结果 `iter-N.output`，重复执行前交替填 0x5a、0xa5，并在 stderr 打印每次的中断与 DMA 计数；结果不一致时不提前停止。
7. 定位数据通路时可用固定数据代替随机数据（只支持 `k1x1-s1-h8w8-c16o16-valid-u8`）：`--input-pattern tag|const:值|onehot:像素,通道` 按（像素、通道）给输入编码，`--weight-pattern identity|distinct|zero|const:值` 用单位、互不相同、全零或常数权重（常数按 u8 逻辑值给），偏置为 0；`--tag-digit` 选择 tag 编码的哪一位。
8. 诊断用的 `--set` 开关默认不生效，只在 `--soc-params` 里显示被改动的项：`cna_cvt_control`、`cna_cvt_coeff` 改 CNA 输入转换；`input_tail_fill`、`weight_tail_fill` 把输入或权重 BO 尾部填成指定字节；`dpu_rdma_pointer`、`dpu_rdma_format_bits`、`dpu_rdma_explicit_enable` 改 DPU_RDMA 的 bank、格式位和启动方式。

## 通过条件

全部支持的用例：执行成功、结果确定、在同一种舍入下逐字节一致，有预期时 DMA 计数每次都相等。汇总行给出对所有用例都成立的舍入；退出码 0 即通过。RV1106 实测舍入为 half-even（`tie*` 用例）。

## 设备上的顺序

1. 先跑 `--filter k1x1-s1-h8w8-c16o16-valid-u8 --repeat 1`。失败时看 `INT_RAW_STATUS`、超时与 DMA 计数，按 [rknpu-status.md](rknpu-status.md) 的未知项用 `--set` 调整（如 `pc_chain`、`feature_grains_base`、`cbuf_banks`），不要改默认值。
2. Cin 16 只有一个面；Cin 32/64 的用例检验输入面距的单位假设。
3. `tie*` 确定 `OUT_CVT` 舍入（RV1106：half-even，已是模拟器与 `rknpu-compile --expect` 的默认）。
4. 全族通过后再跑 `extra`，并用 `--repeat 1000` 看稳定性。

NPU 没有 IOMMU，错误的 regcmd 可写任意物理内存：只在测试设备上运行，先在模拟器上跑通同样的参数。
