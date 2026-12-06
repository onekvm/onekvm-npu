// SPDX-License-Identifier: MIT
// Per-SoC constants of the regcmd generator.
//
// Mesa rocket hard-codes RK3588 values; here every one is a parameter.
// Each parameter carries its evidence for RV1106: "known" (vendor GPL
// driver), "doc" (toolkit2 alignment tables), "mesa" (RK3588 value taken
// unchanged, may differ on RV1106) or "guess". `rknpu-compile --soc-params`
// prints the table; --set NAME=VALUE overrides one for device sweeps.
#ifndef ONEKVM_RKNPU_SOC_H
#define ONEKVM_RKNPU_SOC_H

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rknpu {

struct SocParams {
    std::string name;
    uint32_t soc = 0;   // rkpu::Soc

    // PC front end.
    uint32_t pc_data_amount_scale = 2;   // commands per PC data beat
    uint32_t pc_task_number_bits = 12;   // TASK_CON task-number width
    uint32_t dma_address_bits = 32;
    uint32_t regcmd_align = 64;          // regcmd start alignment (bytes)
    uint32_t pc_chain = 1;               // write next-task address/amount in the tail
    uint32_t pc_chain_amount_align = 2;  // in-stream amount rounding
    uint32_t op_enable_mask = 0x1d;      // CNA | CORE | DPU | DPU_RDMA
    uint32_t int_mask = 0x300;           // DPU_0 | DPU_1 completion

    // Compute blocks.
    uint32_t cbuf_banks = 12;
    uint32_t cbuf_bank_size = 32768;
    uint32_t cbuf_entries_per_bank = 256;
    uint32_t feature_atomic = 16;        // channels per feature atom (C2)
    uint32_t weight_atomic = 32;         // kernels per weight group
    uint32_t weight_channel_group = 32;  // input channels per weight group
    uint32_t output_align = 32;          // conv output channel alignment
    uint32_t depthwise_align = 64;       // depthwise channel alignment
    uint32_t atomic_k = 16;              // bytes per pixel in a feature line
    uint32_t split_input_banks = 7;      // input banks when weights do not fit
    uint32_t weights_extra_bank = 1;     // Mesa adds one weight bank
    uint32_t feature_grains_base = 50;   // CONV_CON2 FEATURE_GRAINS = base + sy + 1
    uint32_t data_burst_len = 15;
    uint32_t dma_beat_size = 0;          // CNA DMA_CON0 feature/weight beat size, log2 bytes (0: not written)
    uint32_t acc_bits = 32;              // accumulator width before CLIP_TRUNCATE
    uint32_t mesa_shape_quirks = 1;      // Mesa's per-shape fixes (40x40x40 data entries)
    uint32_t requant_nearest = 0;        // 0: Mesa scale (+1), 1: round to nearest
    uint32_t bo_tail_slack = 256;        // bytes after each DMA footprint

    // DPU write-back (O2 bring-up switches).
    static constexpr uint32_t kAuto = 0xffffffffu;
    uint32_t bs_ow_size_e = kAuto;       // BS_OW_CFG SIZE_E; auto = channel alignment / 16 - 1
    uint32_t bs_ow_od_bypass = 0;        // BS_OW_CFG OD_BYPASS
    uint32_t dpu_output_mode = 2;        // FEATURE_MODE_CFG OUTPUT_MODE
    uint32_t dpu_pingpong = 1;           // DPU/DPU_RDMA S_POINTER ping-pong enables
    uint32_t mesa_undocumented = 1;      // Mesa's writes to CORE 0x3030 and DPU 0x40c4
    uint32_t cna_core_pointer = 0;       // also program CNA/CORE S_POINTER like the DPU
    uint32_t bs_from_rdma = 1;           // BS adds the bias read by DPU_RDMA; 0 bypasses BS
    uint32_t dpu_surface_add = kAuto;    // DPU SURFACE_ADD; auto = surfaces per row
    uint32_t dpu_data_format = 0;        // raw DPU DATA_FORMAT word
    uint32_t dpu_wdma_size_c = 0;        // WDMA_SIZE_0 SIZE_C_WDMA
    uint32_t bs_alu_algo = 2;            // BS_CFG ALU_ALGO
    uint32_t bs_mul_bypass = 1;          // BS_CFG MUL_BYPASS
    uint32_t bs_alu_operand = 0;         // BS_ALU_CFG immediate operand
    uint32_t brdma_cube_channel = kAuto; // DPU_RDMA cube CHANNEL field; auto = output channels - 1
    uint32_t dpu_rdma_burst = kAuto;     // DPU_RDMA burst length; auto = data_burst_len
    uint32_t dpu_rdma_comb_use = 0;      // DPU_RDMA FEATURE_MODE_CFG COMB_USE
    uint32_t brdma_data_use = 1;         // DPU_RDMA BRDMA_CFG BRDMA_DATA_USE
    uint32_t bs_inline_zero = 0;         // with bs_from_rdma=0: run BS with a zero immediate addend
    uint32_t dpu_out_cvt_scale = kAuto;  // DPU OUT_CVT_SCALE; auto = requantization scale
    uint32_t cna_output_atomics = kAuto; // CNA DATAOUT_ATOMICS; auto = output pixels
    uint32_t cna_input_line_stride = kAuto;     // CNA DMA_CON1 line stride
    uint32_t cna_input_surface_stride = kAuto;  // CNA DMA_CON2 surface stride
    uint32_t cna_cvt_control = kAuto;    // CNA CVT_CON0 word; auto = signed, type 1, bypass
    uint32_t cna_cvt_coeff = kAuto;      // CNA CVT_CON1..4 word; auto = scale 1, offset 0
    uint32_t input_tail_fill = kAuto;    // raw byte after the input footprint; auto = zero BO
    uint32_t weight_tail_fill = kAuto;   // raw byte after the weight payload; auto = zero BO
    uint32_t output_bo_extra = 0;        // debug: bytes allocated after the output tensor
    uint32_t dpu_rdma_pointer = kAuto;   // DPU_RDMA S_POINTER word; auto = same as the DPU
    uint32_t dpu_rdma_format_bits = 0;   // extra DPU_RDMA FEATURE_MODE_CFG bits (flying, precisions)
    uint32_t dpu_rdma_explicit_enable = 0; // write DPU_RDMA OPERATION_ENABLE before the PC tail
    uint32_t dpu_dst_surf_stride = kAuto; // override DPU DST_SURF_STRIDE field, before bit shift
    uint32_t dpu_surf_len = 0;           // DPU FEATURE_MODE_CFG SURF_LEN field
    uint32_t cna_data_entries = kAuto;  // override CNA DATA_ENTRIES
    uint32_t bs_alu_bypass = 0;          // BS_CFG ALU_BYPASS bit
    uint32_t bs_mul_cfg = 0;             // BS_MUL_CFG word
    uint32_t cna_clk_gate = 0;           // disable the CSC and CBUF clock gates
    // RV1106 CBUF placement: CNA 0x1048 holds the data base in 32-byte units
    // (reset 0x44 = 0x880). The CDMA always writes weights from 0, and the
    // CSC reads data and weights in parallel, so they must sit in different
    // 32 KiB banks. 1: emit 0x1048 with the data in the top input banks.
    uint32_t cbuf_data_base_reg = 0;
    // RV1106-only CNA words keep the last written value across jobs; 1 writes
    // them to 0 (their reset value) in every task.
    uint32_t rv1106_cna_words = 0;
    // RV1106 conv path (1): the CMAC feeds the CORE one 4-kernel beat per
    // atomic (lane j = kernel 4j of each 16-kernel group), so real kernel r
    // goes to HW kernel 16(r/4) + 4(r%4) and the output is NC1HWC2 with
    // C2 = 4, one DPU surface per group. CDMA feature-mode data loads are
    // scrambled, so image-mode tasks copy the input into the CBUF first and
    // the compute tasks reuse it (CSC row stride 0x103c[31:16], plane
    // stride CBUF_CON1[31:16]). 0: Mesa's RK3588 programming.
    uint32_t rv1106_grouped = 0;
    // 32-byte rows per image-mode load task (DMA_HEIGHT and the task's
    // DATAIN_WIDTH = 2 * rows must stay within their fields).
    uint32_t load_rows = 512;
    // Zero kernel groups placed in front of every grouped compute task: without
    // the weight preload the first group's outputs are unreliable on RV1106,
    // so the DPU writes it into the surface before the task's real groups.
    uint32_t grouped_lead_groups = 0;
    // Most weight bytes one task may load (0: the weight banks); the RV1106
    // CDMA stops after 32 KiB of weights.
    uint32_t weight_task_bytes = 0;
    // The RV1106 CSC does not wait for the task's weight load: with few
    // atomics per kernel group it reads groups the CDMA has not written yet.
    // 1: a task that only loads the weights (4-pixel compute into scratch)
    // runs before every compute task that would load them; 2: the whole
    // compute task runs twice; 0: off.
    uint32_t grouped_weight_preload = 0;
    // Grouped path: store the padding border in the input tensor and run a
    // valid convolution (CNA padding reads only padding on that path).
    uint32_t input_border = 0;
    // Grouped path without the DPU BS stage (any active BS/BN/EW stage writes
    // zeros on RV1106): the weight zero point goes into the stored weights
    // (residuals outside int8 in copies of input channels) and the bias and
    // input zero point correction into constant input channels; BS bypassed.
    uint32_t fold_bias = 0;

    // Raw register writes for device sweeps (--set reg:0xADDR=VALUE). Each
    // replaces the value of every compute-block write to ADDR, or is appended
    // before the PC tail when the compiler does not write ADDR.
    std::vector<std::pair<uint32_t, uint32_t>> reg_overrides;
    // --set regaddr:0xADDR=OFFSET: write ADDR with the output buffer's DMA
    // address + OFFSET (relocated), for probing words that may be addresses
    // without pointing the NPU outside its own buffers.
    std::vector<std::pair<uint32_t, uint32_t>> reg_addr_overrides;
};

SocParams soc_rk3588();
SocParams soc_rv1106();
// "rv1106" or "rk3588"; false if unknown.
bool soc_by_name(const std::string &name, SocParams *p);

// NAME=VALUE (decimal or 0x hex). Returns an error message or "".
std::string soc_set(SocParams &p, const std::string &assignment);

// One line per parameter: name, value, evidence for this SoC.
std::string soc_describe(const SocParams &p);

// Names of parameters whose value for this SoC is not established.
std::string soc_unknowns(const SocParams &p);

}  // namespace rknpu

#endif
