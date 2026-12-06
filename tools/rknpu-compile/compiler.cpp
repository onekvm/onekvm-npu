/*
 * Single-convolution regcmd generator for the Rockchip NPU.
 *
 * Ported from Mesa src/gallium/drivers/rocket (rkt_task.c, rkt_coefs.c,
 * rkt_regcmd.c, rkt_ml.c at 0e9e1086):
 *   Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 *   SPDX-License-Identifier: MIT
 * Changes for OneKVM (same licence): RK3588 constants become SocParams;
 * NHWC height/width are kept apart (Mesa feeds the tensor's height into
 * DATAIN_WIDTH, which is the same only for square tensors); u8 and i8
 * tensors; addresses become relocations; the Add/Cin=1 paths and the
 * weight-scale table that picks CLIP_TRUNCATE are left out (truncation is
 * derived from the accumulator bound); hardware ReLU for non-zero output
 * zero points; tiling is checked against the convolution it must produce.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to permit
 * persons to whom the Software is furnished to do so, subject to the
 * following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#include "compiler.h"

#include "rknpu_registers.h"

#include <onekvm/npu_backend_v1.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <sstream>

namespace rknpu {

namespace {

using rknpu_ref::ConvSpec;

unsigned div_up(unsigned a, unsigned b) { return (a + b - 1) / b; }
unsigned align_up(unsigned a, unsigned b) { return div_up(a, b) * b; }
uint64_t align64(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

int fail(std::string *err, int rc, const std::string &why)
{
    if (err)
        *err = why;
    return rc;
}

// One convolution in the NPU's int8 domain (rkt_operation).
struct Op {
    bool depthwise = false;
    bool i16 = false;                 // 16-bit activations and weights (two output passes)
    bool reuse_weights_cbuf = false;
    bool hw_relu = false;
    unsigned truncate_bits = 0;
    unsigned pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
    unsigned stride_x = 1, stride_y = 1;
    unsigned in_w = 0, in_h = 0, in_c = 0;
    int32_t in_zp = 0;
    float in_scale = 0;
    unsigned out_w = 0, out_h = 0, out_c = 0;
    int32_t out_zp = 0;
    float out_scale = 0;
    unsigned k_w = 0, k_h = 0;
    int32_t w_zp = 0;
    float w_scale = 0;
};

// One hardware task: a band of input rows (split_task).
struct Task {
    int top_slice = 0, bottom_slice = 0;
    unsigned num_overlap_slices = 0, num_retain_slices = 0, convolutions = 0;
    unsigned pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
    unsigned stride_x = 1, stride_y = 1;
    unsigned in_w = 0, in_h = 0, in_c = 0, in_c_real = 0;
    int32_t in_zp = 0;
    unsigned in_data_entries = 0;
    int32_t in_line_stride = 0, in_surface_stride = 0;
    uint32_t in_offset = 0;
    unsigned out_w = 0, out_h = 0, out_c = 0, out_c_real = 0;
    int32_t out_zp = 0;
    int32_t out_surface_stride = 0;
    uint32_t out_offset = 0;
    unsigned w_w = 0, w_h = 0, w_kernels = 0;
    int32_t w_zp = 0;
    unsigned input_banks = 0, weights_banks = 0;
    unsigned atomic_count = 0, surfaces_per_row = 0;

    // RV1106 grouped path (SocParams::rv1106_grouped).
    bool grouped = false;
    bool load = false;               // image-mode load of load_rows 32-byte rows
    bool data_reuse = false, weight_reuse = false;
    unsigned load_rows = 0;
    uint32_t data_base = 0;          // CNA 0x1048, 32-byte units
    uint32_t row_stride = 0;         // CNA 0x103c[31:16], 32-byte units
    uint32_t plane_stride = 0;       // CBUF_CON1[31:16], 32-byte units
    unsigned dpu_lines = 0;          // 16-byte output lines per group surface
    uint32_t w_offset = 0, b_offset = 0;

    // 16-bit compute (CNA/CORE/DPU/RDMA precision 1). The DPU cannot write
    // 16-bit results, so each compute task runs twice: out_prec 1 writes the
    // low byte of the rounded value, out_prec 0 the value at shift + 7
    // saturated to int8, into a second output buffer (out_bo).
    bool i16 = false;
    unsigned out_prec = 0;
    uint32_t out_bo = 0;             // CBO_OUTPUT or CBO_OUTPUT_HI
    uint32_t cvt_shift = 0;
    int32_t cvt_offset = 0;
};

unsigned elem_bytes(const Task &t) { return t.i16 ? 2 : 1; }

unsigned entry_size(const SocParams &soc) { return soc.cbuf_bank_size / soc.cbuf_entries_per_bank; }

// CBUF entries one input row needs.
unsigned entries_per_slice(const Op &op, const SocParams &soc)
{
    const unsigned atomics_per_entry = entry_size(soc) / soc.feature_atomic;
    const unsigned total_c_atomics = div_up(op.in_c, soc.feature_atomic);
    const unsigned last_c_atomics = total_c_atomics % atomics_per_entry;
    const unsigned int_c_entries = (total_c_atomics / atomics_per_entry) * op.in_w;
    const unsigned frac_c_entries = last_c_atomics == 3
                                        ? op.in_w
                                        : div_up(last_c_atomics * op.in_w, atomics_per_entry);
    return int_c_entries + frac_c_entries;
}

unsigned input_banks(const Op &op, const SocParams &soc)
{
    return div_up(entries_per_slice(op, soc) * op.in_h, soc.cbuf_entries_per_bank);
}

unsigned weights_banks(const Op &op, const SocParams &soc)
{
    unsigned bytes = op.k_w * op.k_h * op.in_c;
    if (!op.depthwise)
        bytes *= op.out_c;
    const unsigned entries = div_up(bytes, entry_size(soc));
    return div_up(entries, soc.cbuf_entries_per_bank) + soc.weights_extra_bank;
}

unsigned line_stride(unsigned width, const SocParams &soc) { return width * soc.atomic_k; }

unsigned out_channels_aligned(const Op &op, const SocParams &soc)
{
    const unsigned a = op.depthwise ? soc.depthwise_align : soc.output_align;
    return align_up(std::max(op.out_c, a), a);
}

void fill_task(const Op &op, const SocParams &soc, Task &t)
{
    const unsigned fa = soc.feature_atomic;
    t.stride_x = op.stride_x;
    t.stride_y = op.stride_y;
    t.in_w = op.in_w;
    t.in_h = op.in_h;
    t.in_c = align_up(std::max(op.in_c, fa), fa);
    t.in_c_real = op.in_c;
    t.in_zp = op.in_zp;
    t.out_w = op.out_w;
    t.out_h = op.out_h;
    t.out_c_real = op.out_c;
    t.out_c = out_channels_aligned(op, soc);
    t.out_zp = op.out_zp;

    // Mesa: line stride in 4-byte units, surface stride = line * (H/4 - 1).
    t.in_line_stride = int32_t(line_stride(op.in_w, soc) / 4);
    t.in_surface_stride = int32_t(int64_t(t.in_line_stride) * op.in_h / 4 - t.in_line_stride);
    t.out_surface_stride = int32_t(line_stride(op.out_w, soc) * op.out_h / fa);

    if (soc.mesa_shape_quirks && t.in_w == 40 && t.in_c_real == 40)
        t.in_data_entries = 40;
    else   // Mesa: DIV_ROUND_UP(W * 2 * C1, 8) with 128-byte entries
        t.in_data_entries = div_up(t.in_w * div_up(t.in_c_real, fa) * fa, entry_size(soc) / 2);

    t.w_w = op.k_w;
    t.w_h = op.k_h;
    t.w_zp = op.w_zp;
    t.w_kernels = op.depthwise ? 1 : align_up(op.out_c, 2);
    t.surfaces_per_row =
        op.out_w * op.out_h * (op.depthwise ? soc.depthwise_align : soc.output_align) / fa;
}

int split_tasks(Op &op, const SocParams &soc, std::vector<Task> &tasks, std::string *err)
{
    const unsigned banks = soc.cbuf_banks;
    const unsigned eps = entries_per_slice(op, soc);
    const unsigned in_req = input_banks(op, soc);
    const unsigned w_req = weights_banks(op, soc);
    unsigned avail_w = w_req;
    unsigned avail_in = w_req < banks ? banks - w_req : 0;

    if (w_req + 1 < banks) {
        op.reuse_weights_cbuf = true;   // full weights, partial input
    } else {
        op.reuse_weights_cbuf = false;  // partial weights, partial input
        if (soc.split_input_banks >= banks)
            return fail(err, -ENOTSUP, "split_input_banks >= cbuf_banks");
        avail_in = soc.split_input_banks;
        avail_w = banks - avail_in;
    }

    if (in_req <= avail_in) {
        Task t;
        fill_task(op, soc, t);
        t.input_banks = in_req;
        t.weights_banks = banks - in_req;
        t.pad_top = op.pad_top;
        t.pad_bottom = op.pad_bottom;
        t.pad_left = op.pad_left;
        t.pad_right = op.pad_right;
        t.top_slice = 0;
        t.bottom_slice = int(op.in_h) - 1;
        t.atomic_count = t.out_w * t.out_h;
        tasks.push_back(t);
        return 0;
    }

    const int available_slices = int(soc.cbuf_entries_per_bank * avail_in / eps);
    if (available_slices < int(op.k_h + op.stride_y))
        return fail(err, -ENOTSUP, "input rows do not fit the convolution buffer");
    const int kh = int(op.k_h), sy = int(op.stride_y), in_h = int(op.in_h);

    Task first;
    fill_task(op, soc, first);
    first.input_banks = avail_in;
    first.weights_banks = avail_w;
    first.top_slice = 0;
    first.bottom_slice = available_slices - 1;
    first.pad_top = op.pad_top;
    first.pad_left = op.pad_left;
    first.pad_right = op.pad_right;
    tasks.push_back(first);

    for (int slice = kh - int(op.pad_top) - 1; slice < in_h;) {
        const Task &prev = tasks.back();
        while (slice <= prev.bottom_slice)
            slice += sy;
        if (slice > prev.bottom_slice)
            slice -= sy;
        Task t;
        fill_task(op, soc, t);
        t.top_slice = std::min(slice, prev.bottom_slice) - (kh - 1) + sy;
        t.bottom_slice = t.top_slice + available_slices - 1;
        t.pad_left = op.pad_left;
        t.pad_right = op.pad_right;
        if (t.bottom_slice >= in_h - 1) {
            t.bottom_slice = in_h - 1;
            t.pad_bottom = op.pad_bottom;
            tasks.push_back(t);
            break;
        }
        slice = t.top_slice + kh - 1;
        tasks.push_back(t);
    }

    const Task &last = tasks.back();
    if (last.top_slice >= in_h || last.bottom_slice >= in_h + int(op.pad_bottom))
        tasks.pop_back();

    for (size_t i = 1; i < tasks.size(); i++) {
        Task &prev = tasks[i - 1], &cur = tasks[i];
        if (prev.bottom_slice >= cur.top_slice) {
            cur.num_overlap_slices = unsigned(prev.bottom_slice - cur.top_slice + 1);
            prev.num_retain_slices = cur.num_overlap_slices;
        }
    }

    unsigned out_rows = 0;
    for (Task &t : tasks) {
        for (int slice = t.top_slice + kh - 1 - int(t.pad_top);
             slice <= t.bottom_slice + int(t.pad_bottom); slice += sy)
            t.convolutions++;
        t.bottom_slice = std::min(t.bottom_slice, in_h - 1);
        if (t.top_slice < 0 || t.bottom_slice < t.top_slice)
            return fail(err, -ENOTSUP, "tiling produced an empty band");
        t.in_h = unsigned(t.bottom_slice - t.top_slice + 1);
        t.out_w = (t.in_w + t.pad_left + t.pad_right - op.k_w) / op.stride_x + 1;
        t.out_h = (t.in_h + t.pad_top + t.pad_bottom - op.k_h) / op.stride_y + 1;
        t.atomic_count = t.out_w * t.out_h;
        t.in_offset = line_stride(op.in_w, soc) * unsigned(t.top_slice);
        t.out_offset = line_stride(op.out_w, soc) * out_rows;
        t.input_banks = avail_in;
        t.weights_banks = avail_w;
        out_rows += t.out_h;
    }

    // Each band must start where its first output row reads and the bands
    // must produce every output row once (Mesa's split is only tested on
    // RK3588 models; refuse anything that would compute a different conv).
    unsigned row = 0;
    for (size_t i = 0; i < tasks.size(); i++) {
        const Task &t = tasks[i];
        const int need = int(row) * sy - (i ? int(op.pad_top) : 0);
        if (i && t.top_slice != need)
            return fail(err, -ENOTSUP, "tiling does not line up with the output rows");
        row += t.out_h;
    }
    if (row != op.out_h)
        return fail(err, -ENOTSUP, "tiling does not cover the output");
    return 0;
}

// RV1106 CNA words outside the RK3588 register map (probed on hardware):
// 0x1048 = CBUF data base in 32-byte units (bits 31:16 move the CSC weight
// reads, but the CDMA weight load then fails, so they stay 0); the others
// reset to 0 and 0x108c adds an offset to the result, so they are cleared.
constexpr uint32_t kRegCnaCbufDataBase = 0x1048;
// 0x103c[31:16]: CSC data row stride in 32-byte units (reset 0: every row
// reads row 0 again); [15:0] showed no effect.
constexpr uint32_t kRegCnaCsc103c = 0x103c;
constexpr uint32_t kRv1106CnaWords[] = {0x101c, 0x103c, 0x106c, 0x108c, 0x1090, 0x1094, 0x1188, 0x118c};

// Block target of a register offset. The generated table lists only the
// RK3588 registers, so other words of a block (RV1106-only CNA words written
// through --set reg:) fall back to the block's target instead of 0.
uint32_t reg_target(uint32_t reg)
{
    if (const uint32_t t = rknpu_reg_target(reg))
        return t;
    switch (reg >> 12) {
    case 0x0: return PC;
    case 0x1: return CNA;
    case 0x3: return CORE;
    case 0x4: return DPU;
    case 0x5: return DPU_RDMA;
    case 0x6: return PPU;
    case 0x7: return PPU_RDMA;
    default: return 0;
    }
}

struct Regs {
    struct Addr {
        size_t index;
        uint32_t bo;
        uint64_t addend;
    };
    std::vector<uint64_t> v;
    std::vector<Addr> addrs;

    void raw(uint32_t target, uint32_t reg, uint32_t value)
    {
        v.push_back(uint64_t(target) << 48 | uint64_t(value) << 16 | reg);
    }
    void emit(uint32_t reg, uint32_t value) { raw(reg_target(reg) + 1, reg, value); }
    void addr(uint32_t reg, uint32_t bo, uint64_t addend)
    {
        addrs.push_back({v.size(), bo, addend});
        emit(reg, 0);
    }
};

uint32_t pad_value_reg(const Op &op)
{
    uint32_t pad = uint32_t(op.in_zp);
    // Mesa (blob-matched): 3x3+ kernels with input zero point 0 (u8) and the
    // depthwise zero point 0x8b use the byte repeated in 16 bits.
    if (std::max(op.k_w, op.k_h) >= 3 && op.in_zp == -128)
        pad = 0xffff8080u;
    if (op.depthwise && op.in_zp == 0x0b)
        pad = 0x0b0b;
    return pad;
}

void fill_regcmd(const Op &op, const std::vector<Task> &tasks, unsigned n,
                 const rknpu_ref::NpuRequant &rq, const SocParams &soc, Regs &r)
{
    const Task &t = tasks[n];
    const uint32_t burst = soc.data_burst_len;

    uint32_t con0 = CNA_CBUF_CON0_WEIGHT_BANK(t.weights_banks) | CNA_CBUF_CON0_DATA_BANK(t.input_banks);
    if (t.grouped)
        con0 |= CNA_CBUF_CON0_DATA_REUSE(t.data_reuse) | CNA_CBUF_CON0_WEIGHT_REUSE(t.weight_reuse);
    else if (n > 0 && op.reuse_weights_cbuf)
        con0 |= CNA_CBUF_CON0_WEIGHT_REUSE(1);
    r.emit(REG_CNA_CBUF_CON0, con0);
    r.emit(REG_CNA_DCOMP_REGNUM, 0);
    r.emit(REG_CNA_DCOMP_CTRL, 0);

    // Image mode (ARGB_IN 7) makes the CDMA copy DRAM rows linearly into
    // the CBUF; RV1106 feature-mode data loads scatter the pixels.
    uint32_t con1 = t.load ? CNA_CONV_CON1_ARGB_IN(7) : op.depthwise ? CNA_CONV_CON1_CONV_MODE(3) : 0;
    if (t.i16)
        con1 |= CNA_CONV_CON1_IN_PRECISION(1) | CNA_CONV_CON1_PROC_PRECISION(1);
    r.emit(REG_CNA_CONV_CON1, con1);
    const uint32_t pp = soc.dpu_pingpong ? 1 : 0;
    if (soc.cna_core_pointer) {
        r.emit(REG_CNA_S_POINTER, CNA_S_POINTER_POINTER_PP_MODE(pp) |
                                      CNA_S_POINTER_EXECUTER_PP_EN(pp) |
                                      CNA_S_POINTER_POINTER_PP_EN(pp));
        r.emit(REG_CORE_S_POINTER, CORE_S_POINTER_POINTER_PP_MODE(pp) |
                                       CORE_S_POINTER_EXECUTER_PP_EN(pp) |
                                       CORE_S_POINTER_POINTER_PP_EN(pp));
    }
    r.emit(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(pp) | DPU_S_POINTER_EXECUTER_PP_EN(pp) |
                                  DPU_S_POINTER_POINTER_PP_EN(pp));
    r.emit(REG_DPU_RDMA_RDMA_S_POINTER, soc.dpu_rdma_pointer != SocParams::kAuto ? soc.dpu_rdma_pointer :
                                            DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(pp) |
                                            DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(pp) |
                                            DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(pp));
    r.emit(REG_CNA_CONV_CON1, con1);
    r.emit(REG_CNA_CONV_CON2, CNA_CONV_CON2_FEATURE_GRAINS(soc.feature_grains_base + t.stride_y + 1));
    r.emit(REG_CNA_CONV_CON3,
           CNA_CONV_CON3_CONV_X_STRIDE(t.stride_x) | CNA_CONV_CON3_CONV_Y_STRIDE(t.stride_y));
    r.emit(REG_CNA_DATA_SIZE0, CNA_DATA_SIZE0_DATAIN_WIDTH(t.in_w) | CNA_DATA_SIZE0_DATAIN_HEIGHT(t.in_h));
    r.emit(REG_CNA_DATA_SIZE1, CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL(t.in_c_real - 1) |
                                   CNA_DATA_SIZE1_DATAIN_CHANNEL(t.in_c));
    r.emit(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(t.out_w));
    const uint32_t atomics = soc.cna_output_atomics == SocParams::kAuto ?
                                t.atomic_count : soc.cna_output_atomics;
    r.emit(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(atomics));
    // Weight sizes are bytes; channel counts are elements.
    r.emit(REG_CNA_WEIGHT_SIZE0, t.w_w * t.w_h * t.in_c * elem_bytes(t) * t.w_kernels);
    r.emit(REG_CNA_WEIGHT_SIZE1, t.w_w * t.w_h * t.in_c * elem_bytes(t));
    r.emit(REG_CNA_WEIGHT_SIZE2, CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(t.w_w) |
                                     CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(t.w_h) |
                                     CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(t.w_kernels));
    r.emit(REG_CNA_CBUF_CON0, con0);
    const uint32_t data_entries = t.load ? 1 : soc.cna_data_entries == SocParams::kAuto ?
                                      t.in_data_entries : soc.cna_data_entries;
    r.emit(REG_CNA_CBUF_CON1, CNA_CBUF_CON1_DATA_ENTRIES(data_entries) | t.plane_stride << 16);
    if (t.grouped) {
        r.emit(kRegCnaCbufDataBase, t.data_base);
    } else if (soc.cbuf_data_base_reg) {
        // Weights fill the low banks from 0; the input slice takes the top
        // banks, so the two never share a bank.
        const uint32_t data_bank = soc.cbuf_banks - t.input_banks;
        r.emit(kRegCnaCbufDataBase, data_bank * soc.cbuf_bank_size / 32);
    }
    if (soc.rv1106_cna_words || t.grouped)
        for (const uint32_t reg : kRv1106CnaWords)
            r.emit(reg, reg == kRegCnaCsc103c ? t.row_stride << 16 : 0);
    if (soc.cna_clk_gate)
        r.emit(REG_CNA_CLK_GATE, CNA_CLK_GATE_CSC_DISABLE_CLKGATE(1) |
                                     CNA_CLK_GATE_CBUF_CS_DISABLE_CLKGATE(1));
    const uint32_t cna_cvt_control = CNA_CVT_CON0_DATA_SIGN(1) | CNA_CVT_CON0_CVT_TYPE(1) |
                                     CNA_CVT_CON0_CVT_BYPASS(1);
    r.emit(REG_CNA_CVT_CON0, soc.cna_cvt_control == SocParams::kAuto ?
                               cna_cvt_control : soc.cna_cvt_control);
    for (uint32_t reg = REG_CNA_CVT_CON1; reg <= REG_CNA_CVT_CON4; reg += 4)
        r.emit(reg, soc.cna_cvt_coeff == SocParams::kAuto ?
                        CNA_CVT_CON1_CVT_SCALE0(1) : soc.cna_cvt_coeff);
    r.emit(REG_CNA_FC_CON0, 0);
    r.emit(REG_CNA_FC_CON1, 0);
    r.emit(REG_CNA_PAD_CON0, CNA_PAD_CON0_PAD_LEFT(t.pad_left) | CNA_PAD_CON0_PAD_TOP(t.pad_top));
    r.addr(REG_CNA_FEATURE_DATA_ADDR, CBO_INPUT, t.in_offset);
    r.emit(REG_CNA_FC_CON2, 0);
    r.emit(REG_CNA_DMA_CON0, CNA_DMA_CON0_WEIGHT_BEAT_SIZE(soc.dma_beat_size) |
                                 CNA_DMA_CON0_WEIGHT_BURST_LEN(burst) |
                                 CNA_DMA_CON0_DATA_BEAT_SIZE(soc.dma_beat_size) |
                                 CNA_DMA_CON0_DATA_BURST_LEN(burst));
    const uint32_t input_line_stride = soc.cna_input_line_stride == SocParams::kAuto ?
                                           uint32_t(t.in_line_stride) : soc.cna_input_line_stride;
    const uint32_t input_surface_stride = soc.cna_input_surface_stride == SocParams::kAuto ?
                                              uint32_t(t.in_surface_stride) : soc.cna_input_surface_stride;
    // Image-mode load: rows of two 16-byte beats, 32 bytes apart.
    r.emit(REG_CNA_DMA_CON1, CNA_DMA_CON1_LINE_STRIDE(t.load ? 8 : input_line_stride));
    r.emit(REG_CNA_DMA_CON2, CNA_DMA_CON2_SURF_STRIDE(input_surface_stride));
    r.emit(REG_CNA_FC_DATA_SIZE0, t.load ? CNA_FC_DATA_SIZE0_DMA_WIDTH(2) | CNA_FC_DATA_SIZE0_DMA_HEIGHT(t.load_rows)
                                         : CNA_FC_DATA_SIZE0_DMA_WIDTH(t.grouped ? t.in_w : op.in_w) |
                                               CNA_FC_DATA_SIZE0_DMA_HEIGHT(t.in_h));
    r.emit(REG_CNA_FC_DATA_SIZE1, CNA_FC_DATA_SIZE1_DMA_CHANNEL(t.in_c));
    r.emit(REG_CNA_DCOMP_CTRL, 0);
    r.emit(REG_CNA_DCOMP_REGNUM, 0);
    r.addr(REG_CNA_DCOMP_ADDR0, CBO_WEIGHTS, t.w_offset);
    for (uint32_t reg = REG_CNA_DCOMP_AMOUNT0; reg <= REG_CNA_DCOMP_AMOUNT15; reg += 4)
        r.emit(reg, 0);
    r.emit(REG_CNA_CVT_CON5, 0);
    r.emit(REG_CNA_PAD_CON1, pad_value_reg(op));

    uint32_t misc = CORE_MISC_CFG_QD_EN(1);
    if (op.depthwise)
        misc |= CORE_MISC_CFG_DW_EN(1);
    if (t.i16)
        misc |= CORE_MISC_CFG_PROC_PRECISION(1);
    r.emit(REG_CORE_MISC_CFG, misc);
    r.emit(REG_CORE_DATAOUT_SIZE_0, CORE_DATAOUT_SIZE_0_DATAOUT_HEIGHT(t.out_h - 1) |
                                        CORE_DATAOUT_SIZE_0_DATAOUT_WIDTH(t.out_w - 1));
    r.emit(REG_CORE_DATAOUT_SIZE_1, CORE_DATAOUT_SIZE_1_DATAOUT_CHANNEL(t.out_c - 1));
    r.emit(REG_CORE_CLIP_TRUNCATE, CORE_CLIP_TRUNCATE_CLIP_TRUNCATE(op.truncate_bits));
    if (soc.mesa_undocumented)
        r.raw(CORE + 1, 0x3030, 0);   // undocumented, Mesa writes 0

    uint32_t feat = DPU_FEATURE_MODE_CFG_BURST_LEN(burst) |
                    DPU_FEATURE_MODE_CFG_OUTPUT_MODE(soc.dpu_output_mode) |
                    DPU_FEATURE_MODE_CFG_SURF_LEN(soc.dpu_surf_len);
    if (op.depthwise)
        feat |= DPU_FEATURE_MODE_CFG_CONV_MODE(3);
    r.emit(REG_DPU_FEATURE_MODE_CFG, feat);
    r.emit(REG_DPU_DATA_FORMAT, !t.i16 ? soc.dpu_data_format
                                        : soc.dpu_data_format | DPU_DATA_FORMAT_OUT_PRECISION(t.out_prec) |
                                              DPU_DATA_FORMAT_IN_PRECISION(1) | DPU_DATA_FORMAT_PROC_PRECISION(1));
    r.emit(REG_DPU_OFFSET_PEND, 0);
    r.addr(REG_DPU_DST_BASE_ADDR, t.i16 ? t.out_bo : uint32_t(CBO_OUTPUT), t.out_offset);
    const uint32_t dst_stride = soc.dpu_dst_surf_stride == SocParams::kAuto ?
                                     uint32_t(t.out_surface_stride) : soc.dpu_dst_surf_stride;
    r.emit(REG_DPU_DST_SURF_STRIDE, DPU_DST_SURF_STRIDE_DST_SURF_STRIDE(dst_stride));
    // Grouped: the DPU packs 4 CORE beats (4 pixels x 4 kernels) into a
    // 16-byte line, so each group is a surface of out_w * out_h / 4 lines
    // with 16 "channels" (DPU channel 16g + b = real kernel 4g + b % 4).
    const uint32_t cube_w = t.grouped ? t.dpu_lines : t.out_w, cube_h = t.grouped ? 1 : t.out_h;
    r.emit(REG_DPU_DATA_CUBE_WIDTH, DPU_DATA_CUBE_WIDTH_WIDTH(cube_w - 1));
    r.emit(REG_DPU_DATA_CUBE_HEIGHT, DPU_DATA_CUBE_HEIGHT_HEIGHT(cube_h - 1));
    r.emit(REG_DPU_DATA_CUBE_NOTCH_ADDR, 0);
    r.emit(REG_DPU_DATA_CUBE_CHANNEL, DPU_DATA_CUBE_CHANNEL_ORIG_CHANNEL(t.out_c_real - 1) |
                                          DPU_DATA_CUBE_CHANNEL_CHANNEL(t.out_c - 1));
    const uint32_t bs_rdma = soc.bs_from_rdma ? 1 : 0;
    r.emit(REG_DPU_BS_CFG, DPU_BS_CFG_BS_BYPASS(!bs_rdma && !soc.bs_inline_zero) |
                               DPU_BS_CFG_BS_ALU_ALGO(soc.bs_alu_algo) | DPU_BS_CFG_BS_ALU_SRC(bs_rdma) |
                               DPU_BS_CFG_BS_RELU_BYPASS(op.hw_relu ? 0 : 1) |
                               DPU_BS_CFG_BS_MUL_BYPASS(soc.bs_mul_bypass) |
                               DPU_BS_CFG_BS_ALU_BYPASS(soc.bs_alu_bypass));
    r.emit(REG_DPU_BS_ALU_CFG, DPU_BS_ALU_CFG_BS_ALU_OPERAND(soc.bs_alu_operand));
    r.emit(REG_DPU_BS_MUL_CFG, soc.bs_mul_cfg);
    r.emit(REG_DPU_BS_RELUX_CMP_VALUE, 0);
    // Mesa's 1 (conv) and 3 (depthwise) match RK3588 output alignment 32/64 as
    // align / 16 - 1; RV1106 aligns to 16/32.
    const uint32_t e = soc.bs_ow_size_e != SocParams::kAuto
                           ? soc.bs_ow_size_e
                           : (op.depthwise ? soc.depthwise_align : soc.output_align) / 16 - 1;
    r.emit(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(e) | DPU_BS_OW_CFG_SIZE_E_1(e) |
                                  DPU_BS_OW_CFG_SIZE_E_0(e) |
                                  DPU_BS_OW_CFG_OD_BYPASS(soc.bs_ow_od_bypass));
    r.emit(REG_DPU_BS_OW_OP, DPU_BS_OW_OP_OW_OP(uint32_t(-t.w_zp)));
    r.emit(REG_DPU_WDMA_SIZE_0, DPU_WDMA_SIZE_0_CHANNEL_WDMA(t.out_c - 1) |
                                  DPU_WDMA_SIZE_0_SIZE_C_WDMA(soc.dpu_wdma_size_c));
    r.emit(REG_DPU_WDMA_SIZE_1,
           DPU_WDMA_SIZE_1_HEIGHT_WDMA(cube_h - 1) | DPU_WDMA_SIZE_1_WIDTH_WDMA(cube_w - 1));
    r.emit(REG_DPU_BN_CFG, DPU_BN_CFG_BN_RELU_BYPASS(1) | DPU_BN_CFG_BN_MUL_BYPASS(1) |
                               DPU_BN_CFG_BN_ALU_BYPASS(1) | DPU_BN_CFG_BN_BYPASS(1));
    r.emit(REG_DPU_BN_ALU_CFG, 0);
    r.emit(REG_DPU_BN_MUL_CFG, 0);
    r.emit(REG_DPU_BN_RELUX_CMP_VALUE, 0);
    r.emit(REG_DPU_EW_CFG, DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) |
                               DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_BYPASS(1) |
                               DPU_EW_CFG_EW_BYPASS(1));
    r.emit(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
    r.emit(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
    r.emit(REG_DPU_EW_RELUX_CMP_VALUE, 0);
    r.emit(REG_DPU_OUT_CVT_OFFSET, uint32_t(t.i16 ? t.cvt_offset : rq.out_offset));
    const uint32_t cvt_scale = soc.dpu_out_cvt_scale == SocParams::kAuto ?
                                  rq.scale : soc.dpu_out_cvt_scale;
    r.emit(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(cvt_scale));
    r.emit(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(t.i16 ? t.cvt_shift : rq.shift));
    for (uint32_t reg = REG_DPU_EW_OP_VALUE_0; reg <= REG_DPU_EW_OP_VALUE_7; reg += 4)
        r.emit(reg, 0);
    const uint32_t surface_add = soc.dpu_surface_add == SocParams::kAuto ?
                                     t.surfaces_per_row : soc.dpu_surface_add;
    r.emit(REG_DPU_SURFACE_ADD, DPU_SURFACE_ADD_SURF_ADD(surface_add));
    if (soc.mesa_undocumented)
        r.raw(DPU + 1, 0x40c4, 0);   // undocumented, Mesa writes 0
    for (uint32_t reg = REG_DPU_LUT_ACCESS_CFG; reg <= REG_DPU_LUT_LO_SLOPE_SHIFT; reg += 4)
        r.emit(reg, 0);
    r.emit(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH, DPU_RDMA_RDMA_DATA_CUBE_WIDTH_WIDTH(cube_w - 1));
    r.emit(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, DPU_RDMA_RDMA_DATA_CUBE_HEIGHT_HEIGHT(cube_h - 1));
    const uint32_t brdma_channel = soc.brdma_cube_channel == SocParams::kAuto ?
                                       t.out_c - 1 : soc.brdma_cube_channel;
    r.emit(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL,
           DPU_RDMA_RDMA_DATA_CUBE_CHANNEL_CHANNEL(brdma_channel));
    r.emit(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, 0);
    r.emit(REG_DPU_RDMA_RDMA_BRDMA_CFG, DPU_RDMA_RDMA_BRDMA_CFG_BRDMA_DATA_USE(soc.brdma_data_use));
    r.addr(REG_DPU_RDMA_RDMA_BS_BASE_ADDR, CBO_BIASES, t.b_offset);
    r.emit(REG_DPU_RDMA_RDMA_NRDMA_CFG, 0);
    r.emit(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, 0);
    r.emit(REG_DPU_RDMA_RDMA_ERDMA_CFG, DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DISABLE(1));
    r.emit(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
    r.emit(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
    const uint32_t rdma_burst = soc.dpu_rdma_burst == SocParams::kAuto ?
                                    burst : soc.dpu_rdma_burst;
    uint32_t rdma_feat = DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(rdma_burst) |
                         DPU_RDMA_RDMA_FEATURE_MODE_CFG_COMB_USE(soc.dpu_rdma_comb_use) |
                         DPU_RDMA_RDMA_FEATURE_MODE_CFG_MRDMA_DISABLE(1) | soc.dpu_rdma_format_bits;
    if (op.depthwise)
        rdma_feat |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_CONV_MODE(3);
    if (t.i16)
        rdma_feat |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_IN_PRECISION(1) | DPU_RDMA_RDMA_FEATURE_MODE_CFG_PROC_PRECISION(1);
    r.emit(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, rdma_feat);
    r.emit(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, 0);
    r.emit(REG_DPU_RDMA_RDMA_SURF_NOTCH, 0);
    r.emit(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
    r.emit(REG_DPU_RDMA_RDMA_WEIGHT, DPU_RDMA_RDMA_WEIGHT_E_WEIGHT(1) | DPU_RDMA_RDMA_WEIGHT_N_WEIGHT(1) |
                                         DPU_RDMA_RDMA_WEIGHT_B_WEIGHT(1) |
                                         DPU_RDMA_RDMA_WEIGHT_M_WEIGHT(1));
    r.emit(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, 0);

    if (soc.dpu_rdma_explicit_enable)
        r.emit(REG_DPU_RDMA_RDMA_OPERATION_ENABLE, 1);

    for (const auto &ov : soc.reg_overrides) {
        bool found = false;
        for (size_t i = 0; i < r.v.size(); i++) {
            if ((r.v[i] & 0xffff) != ov.first || (r.v[i] >> 48) == 0)
                continue;
            r.v[i] = (r.v[i] & 0xffff00000000ffffull) | uint64_t(ov.second) << 16;
            r.addrs.erase(std::remove_if(r.addrs.begin(), r.addrs.end(),
                                         [i](const Regs::Addr &a) { return a.index == i; }),
                          r.addrs.end());
            found = true;
        }
        if (!found)
            r.emit(ov.first, ov.second);
    }
    for (const auto &ov : soc.reg_addr_overrides)
        r.addr(ov.first, CBO_OUTPUT, ov.second);

    // PC tail (4 commands): next regcmd address and amount (patched when
    // tasks are chained), then the two commands the TRM requires.
    if (tasks.size() == 1)
        r.v.push_back(0);
    else
        r.emit(REG_PC_BASE_ADDRESS, 0);
    r.emit(REG_PC_REGISTER_AMOUNTS, 0);
    r.v.push_back(0x0041000000000000ull);   // TRM: before op_en
    r.raw(0x81, REG_PC_OPERATION_ENABLE, soc.op_enable_mask);
}

int requantization(const Op &op, const SocParams &soc, rknpu_ref::NpuRequant &rq, std::string *err)
{
    const float conv_scale = (op.in_scale * op.w_scale) / op.out_scale;
    if (!std::isnormal(conv_scale) || conv_scale < 0)
        return fail(err, -EINVAL, "input * weight / output scale is not a positive normal float");
    int64_t scale, shift;
    if (soc.requant_nearest) {
        int ex;
        const double f = std::frexp(double(conv_scale), &ex);
        scale = std::llround(f * 32768.0);
        shift = 15 - ex;
        if (scale == 32768) {
            scale = 16384;
            shift--;
        }
    } else {
        // Mesa (after QNNPACK's requantization): 14 mantissa bits plus the
        // implicit one, rounded up by adding one.
        uint32_t bits;
        std::memcpy(&bits, &conv_scale, 4);
        shift = 141 - int64_t(bits >> 23);
        scale = ((bits >> 9) & 0x7fff) + 1;
        if (scale < (1 << 14))
            scale |= 1 << 14;
    }
    shift -= op.truncate_bits;
    if (shift < 0 || shift > 0xfff || scale > 0xffff)
        return fail(err, -ENOTSUP, "requantisation scale out of the OUT_CVT range");
    rq.scale = uint32_t(scale);
    rq.shift = uint32_t(shift);
    rq.truncate_bits = op.truncate_bits;
    rq.out_offset = op.out_zp;
    rq.relu = op.hw_relu;
    return 0;
}

int32_t to_int8_domain(const ConvSpec &s, int32_t v) { return s.is_signed ? v : v - 128; }

}  // namespace

int conv_requant(float in_scale, float w_scale, float out_scale, const SocParams &soc, uint32_t *scale,
                 uint32_t *shift, std::string *err)
{
    Op op;
    op.in_scale = in_scale;
    op.w_scale = w_scale;
    op.out_scale = out_scale;
    rknpu_ref::NpuRequant rq;
    if (int rc = requantization(op, soc, rq, err))
        return rc;
    *scale = rq.scale;
    *shift = rq.shift;
    return 0;
}

namespace {

rkpu::TensorEntry tensor_entry(const char *name, uint32_t io, const ConvSpec &s, unsigned h,
                               unsigned w, unsigned c, unsigned c_aligned, const rknpu_ref::Quant &q,
                               uint32_t bo, const SocParams &soc, int32_t pad)
{
    rkpu::TensorEntry t{};
    std::snprintf(t.name, sizeof(t.name), "%s", name);
    t.io = io;
    t.io_index = 0;
    t.dtype = s.i16 ? ONEKVM_NPU_DTYPE_I16 : s.is_signed ? ONEKVM_NPU_DTYPE_I8 : ONEKVM_NPU_DTYPE_U8;
    t.ndim = 4;
    t.dims[0] = 1;
    t.dims[1] = h;
    t.dims[2] = w;
    t.dims[3] = c;
    t.scale = q.scale;
    t.zero_point = q.zero_point;
    t.bo = bo;
    t.format = rkpu::FMT_NC1HWC2;
    t.c2 = soc.feature_atomic;
    t.surfaces = c_aligned / soc.feature_atomic;
    t.line_stride = uint64_t(w) * soc.feature_atomic;
    t.surface_stride = t.line_stride * h;
    t.size = t.surface_stride * t.surfaces;
    t.pad_value = pad;
    return t;
}

std::string spec_text(const ConvSpec &s)
{
    char b[512];
    std::snprintf(b, sizeof(b),
                  "%s %s in %dx%dx%d out %dx%dx%d k %dx%d stride %dx%d pad t%d l%d b%d r%d "
                  "act %s\nscales in %.9g/%d w %.9g/%d out %.9g/%d\n",
                  s.depthwise ? "depthwise" : "conv", s.i16 ? "i16" : s.is_signed ? "i8" : "u8", s.in_h, s.in_w,
                  s.in_c, s.out_h(), s.out_w(), s.out_c, s.k_h, s.k_w, s.stride_h, s.stride_w,
                  s.pad_top, s.pad_left, s.pad_bottom, s.pad_right,
                  rknpu_ref::activation_name(s.act), double(s.input.scale), s.input.zero_point,
                  double(s.weights.scale), s.weights.zero_point, double(s.output.scale),
                  s.output.zero_point);
    return b;
}

// ------------------------------------------------- RV1106 grouped path
//
// Measured on RV1106 (local-docs/o2/exp.log): the CMAC feeds the CORE one
// 16-byte beat (4 x int32) per atomic, lane j = kernel 4j of the 16-kernel
// group, and the DPU packs 4 beats into a 16-byte line. A real kernel r is
// therefore placed at HW kernel 16(r/4) + 4(r%4) and the output stream is
// [group][pixel][4 kernels]. CDMA feature-mode data loads scatter pixels,
// so image-mode tasks copy the input rows into the CBUF first; the compute
// tasks reuse that data and read rows and 32-channel planes through the
// CSC strides. Data and weights sit in different 32 KiB banks.

constexpr unsigned kPlaneChannels = 32;   // CSC channels per data plane

// Compute unit: output groups [g0, g1) from the stored input planes
// [plane0, plane0 + planes). A dense conv is one unit over every plane; a
// depthwise conv one unit per slice (block-diagonal weights).
struct Unit {
    unsigned plane0 = 0, planes = 0, g0 = 0, g1 = 0;
};

// Kernel range: the groups one compute task computes, after `lead` zero
// groups; weights and biases of the ranges are stored one after another.
struct Range {
    unsigned unit = 0, g0 = 0, g1 = 0;
    uint64_t w_offset = 0, b_offset = 0;
};

struct Grouped {
    unsigned c_al = 0, c2 = 0, planes = 0;   // input channels, bytes per position, planes
    unsigned cpp = 0;                        // channels per position of a plane
    unsigned in_line = 0;                    // input row bytes (multiple of 64)
    uint64_t in_plane = 0;                   // input plane bytes in DRAM
    unsigned groups = 0;                     // HW kernel groups of 16 (4 real kernels each)
    unsigned out_wp = 0;                     // output row width including padding columns
    uint64_t out_surface = 0;                // output bytes per group
    unsigned lead = 0;                       // zero groups in front of each compute task
    std::vector<Unit> units;
    std::vector<Range> ranges;
    uint64_t weight_bytes = 0, bias_count = 0;   // all ranges
    uint64_t out_base = 0;                   // output tensor offset in the output BO
    uint64_t scratch_offset = 0, scratch_bytes = 0;   // load tasks' DPU output (output BO)

    uint64_t group_bytes(const Unit &u, unsigned taps) const { return uint64_t(16) * taps * u.planes * c2; }
};

void grouped_strides(Task &t, const SocParams &soc)
{
    // DMA_CON1/2 as Mesa derives them; the compute tasks never load data,
    // and the load tasks use their own line stride.
    t.in_line_stride = int32_t(line_stride(t.in_w, soc) / 4);
    t.in_surface_stride = int32_t(int64_t(t.in_line_stride) * t.in_h / 4 - t.in_line_stride);
    t.in_data_entries = div_up(t.in_w * t.in_c * elem_bytes(t), entry_size(soc) / 2);
}

// units: empty for a dense conv (one unit over every plane).
// rq16: requantisation of a 16-bit conv (op.i16), whose compute tasks run
// twice (Task::i16).
int plan_grouped(const Op &op, const SocParams &soc, Grouped &g, std::vector<Task> &tasks, std::string *err,
                 const std::vector<Unit> &units = {}, const rknpu_ref::NpuRequant *rq16 = nullptr)
{
    if (op.depthwise)
        return fail(err, -ENOTSUP, "depthwise on the RV1106 grouped path needs the fold (block-diagonal slices)");
    if (soc.load_rows < 2 || soc.load_rows % 2 || soc.load_rows > 1022)
        return fail(err, -EINVAL, "load_rows must be even, 2..1022");
    const uint64_t bank = soc.cbuf_bank_size;
    if (op.i16 && !rq16)
        return fail(err, -EINVAL, "16-bit conv without its requantisation");
    // A plane position is 32 bytes: 32 int8 or 16 int16 channels (int8 inputs
    // of up to 16 channels use 16-byte positions).
    g.c_al = op.i16 ? align_up(op.in_c, 16) : op.in_c <= 16 ? 16 : align_up(op.in_c, kPlaneChannels);
    g.c2 = op.i16 ? 32 : g.c_al == 16 ? 16 : kPlaneChannels;
    g.cpp = op.i16 ? 16 : g.c2;
    g.planes = g.c_al / g.cpp;
    // 64-byte rows keep every load an even number of 32-byte rows.
    g.in_line = align_up(op.in_w * g.c2, 64);
    g.in_plane = uint64_t(g.in_line) * op.in_h;
    g.groups = div_up(op.out_c, 4);
    // 4 pixels per DPU line: pad the output rows so that every band holds a
    // multiple of 4 pixels; band heights then step by `step`.
    g.out_wp = align_up(op.out_w, op.out_h % 4 == 0 ? 1 : op.out_h % 2 == 0 ? 2 : 4);
    const unsigned step = 4 / std::gcd(g.out_wp, 4u);
    g.out_surface = uint64_t(g.out_wp) * op.out_h * 4;
    const unsigned taps = op.k_w * op.k_h;
    g.units = units.empty() ? std::vector<Unit>{{0, g.planes, 0, g.groups}} : units;
    uint64_t max_group = 0;
    for (const Unit &u : g.units) {
        if (!u.planes || u.plane0 + u.planes > g.planes || u.g0 >= u.g1 || u.g1 > g.groups)
            return fail(err, -EINVAL, "compute unit outside the input planes or output groups");
        max_group = std::max(max_group, g.group_bytes(u, taps));
    }
    // A compute task writes its lead groups into the surfaces just before its
    // real groups: the output tensor starts after `lead` surfaces and the
    // kernel ranges run from the last one down, so each lead write lands
    // before the lower range writes the real data there.
    g.lead = soc.grouped_lead_groups;
    g.out_base = g.out_surface * g.lead;
    g.scratch_offset = align64(g.out_base + g.out_surface * g.groups, 64);
    g.scratch_bytes = uint64_t(soc.load_rows) * 8;   // grown below for weight preloads
    if (g.out_wp > 2047 || uint64_t(g.out_wp) * op.out_h / 4 > 8192)
        return fail(err, -ENOTSUP, "output larger than the DPU cube fields");

    // Data in the top banks, weights from 0. Units run in batches of
    // consecutive units whose planes sit in the data banks together (all of
    // them when everything fits); a batch whose rows do not fit runs in
    // bands of output rows.
    struct Batch {
        unsigned u0, u1, p0, p1, band_out;
    };
    std::vector<Batch> batches;
    const uint64_t in_bytes = g.in_plane * g.planes;
    unsigned data_banks = unsigned((in_bytes + bank - 1) / bank);
    auto band_rows = [&](uint64_t area, unsigned planes, unsigned *band_out) {
        const uint64_t rows_in = area / (uint64_t(g.in_line) * planes);
        if (rows_in < op.k_h)
            return false;
        *band_out = std::min(op.out_h, unsigned((rows_in - op.k_h) / op.stride_y + 1) / step * step);
        return *band_out > 0;
    };
    if (data_banks < soc.cbuf_banks && (soc.cbuf_banks - data_banks) * bank >= max_group) {
        batches.push_back({0, unsigned(g.units.size()), 0, g.planes, op.out_h});
    } else if (g.units.size() == 1) {
        data_banks = soc.split_input_banks;
        if (!data_banks || data_banks >= soc.cbuf_banks)
            return fail(err, -EINVAL, "split_input_banks outside 1..cbuf_banks-1");
        unsigned band_out;
        if (!band_rows(data_banks * bank, g.planes, &band_out))
            return fail(err, -ENOTSUP, "input rows do not fit the convolution buffer");
        batches.push_back({0, 1, 0, g.planes, band_out});
    } else {
        // Block-diagonal units (folded depthwise): small weights, so one
        // weight bank and the rest for data.
        if (max_group * (g.lead + 1) > bank)
            return fail(err, -ENOTSUP, "one kernel group does not fit the weights of a task");
        data_banks = soc.cbuf_banks - 1;
        const uint64_t area = uint64_t(data_banks) * bank;
        for (unsigned u = 0; u < g.units.size();) {
            const unsigned p0 = g.units[u].plane0;
            unsigned u1 = u, p1 = p0;
            while (u1 < g.units.size() && g.units[u1].plane0 == p1 &&
                   uint64_t(p1 - p0 + g.units[u1].planes) * g.in_plane <= area)
                p1 += g.units[u1++].planes;
            unsigned band_out = op.out_h;
            if (u1 == u) {
                p1 = p0 + g.units[u].planes;
                u1 = u + 1;
                if (!band_rows(area, p1 - p0, &band_out))
                    return fail(err, -ENOTSUP, "input rows do not fit the convolution buffer");
            }
            batches.push_back({u, u1, p0, p1, band_out});
            u = u1;
        }
    }
    uint64_t w_area = (soc.cbuf_banks - data_banks) * bank;
    if (soc.weight_task_bytes)
        w_area = std::min<uint64_t>(w_area, soc.weight_task_bytes);
    // Kernel ranges: as many groups of a unit as the task's weights hold.
    g.ranges.clear();
    g.weight_bytes = g.bias_count = 0;
    unsigned most = 0;
    for (unsigned ui = 0; ui < g.units.size(); ui++) {
        const Unit &u = g.units[ui];
        const uint64_t gb = g.group_bytes(u, taps);
        if (w_area < gb * (g.lead + 1))
            return fail(err, -ENOTSUP, "one kernel group does not fit the weights of a task");
        const unsigned per_task = unsigned(std::min<uint64_t>(u.g1 - u.g0, w_area / gb - g.lead));
        for (unsigned q = u.g0; q < u.g1; q += per_task) {
            Range r;
            r.unit = ui;
            r.g0 = q;
            r.g1 = std::min(u.g1, q + per_task);
            r.w_offset = g.weight_bytes;
            r.b_offset = g.bias_count * 4;
            g.weight_bytes += gb * (g.lead + r.g1 - r.g0);
            g.bias_count += uint64_t(16) * (g.lead + r.g1 - r.g0);
            most = std::max(most, g.lead + r.g1 - r.g0);
            g.ranges.push_back(r);
        }
    }
    if (soc.grouped_weight_preload > 2)
        return fail(err, -EINVAL, "grouped_weight_preload must be 0, 1 or 2");
    g.scratch_bytes = std::max<uint64_t>(g.scratch_bytes, uint64_t(most) * 16);
    const uint32_t base = uint32_t((soc.cbuf_banks - data_banks) * bank / 32);

    auto common = [&](Task &t) {
        t.grouped = true;
        t.input_banks = data_banks;
        t.weights_banks = soc.cbuf_banks - data_banks;
        t.in_zp = op.in_zp;
        t.out_zp = op.out_zp;
        t.w_zp = op.w_zp;
        t.data_reuse = false;
        t.weight_reuse = false;
        t.i16 = op.i16;
        t.out_bo = CBO_OUTPUT;
    };
    // Batches from the last: a task's lead groups land in surfaces that a
    // lower range (later) overwrites.
    for (size_t bi = batches.size(); bi-- > 0;) {
        const Batch &bt = batches[bi];
        std::vector<size_t> batch_ranges;
        for (size_t kr = g.ranges.size(); kr-- > 0;)
            if (g.ranges[kr].unit >= bt.u0 && g.ranges[kr].unit < bt.u1)
                batch_ranges.push_back(kr);
        const unsigned band_out = bt.band_out;
        for (unsigned o0 = 0, band = 0; o0 < op.out_h; o0 += band_out, band++) {
            const unsigned o1 = std::min(op.out_h, o0 + band_out);
            const int top = int(o0 * op.stride_y) - int(op.pad_top);
            const int first = std::max(top, 0);
            const int last = std::min(int(op.in_h) - 1,
                                      int((o1 - 1) * op.stride_y) - int(op.pad_top) + int(op.k_h) - 1);
            if (last < first)
                return fail(err, -ENOTSUP, "a band reads no input row");
            const unsigned rows = unsigned(last - first + 1);
            const uint64_t band_plane = uint64_t(rows) * g.in_line;
            // Image-mode loads: each plane's band rows are contiguous in DRAM.
            for (unsigned s = bt.p0; s < bt.p1; s++) {
                const uint64_t total = band_plane / 32;
                for (uint64_t r0 = 0; r0 < total; r0 += soc.load_rows) {
                    const unsigned n = unsigned(std::min<uint64_t>(soc.load_rows, total - r0));
                    Task t;
                    common(t);
                    t.load = true;
                    t.i16 = false;   // a byte copy whatever the data type
                    t.weight_reuse = true;
                    t.load_rows = n;
                    t.top_slice = first;
                    t.bottom_slice = last;
                    // Its own compute is a 1x1 16->16 pass over the loaded bytes
                    // (2 pixels per row); the result goes to the scratch area.
                    t.in_w = t.out_w = t.atomic_count = 2 * n;
                    t.in_h = t.out_h = 1;
                    t.in_c = t.in_c_real = 16;
                    t.out_c = t.out_c_real = 16;
                    t.w_w = t.w_h = 1;
                    t.w_kernels = 16;
                    t.dpu_lines = n / 2;
                    t.in_offset = uint32_t(s * g.in_plane + uint64_t(first) * g.in_line + r0 * 32);
                    t.data_base = base + uint32_t((s - bt.p0) * band_plane / 32 + r0);
                    t.out_offset = uint32_t(g.scratch_offset);
                    t.out_surface_stride = int32_t(t.dpu_lines);
                    t.surfaces_per_row = t.dpu_lines;
                    grouped_strides(t, soc);
                    tasks.push_back(t);
                }
            }
            for (size_t kr : batch_ranges) {
                const Range &rg = g.ranges[kr];
                const Unit &u = g.units[rg.unit];
                const unsigned g0 = rg.g0, g1 = rg.g1;
                const unsigned hw_groups = g.lead + g1 - g0;
                Task t;
                common(t);
                t.data_reuse = true;
                t.weight_reuse = batch_ranges.size() == 1 && band > 0;
                t.top_slice = first;
                t.bottom_slice = last;
                t.stride_x = op.stride_x;
                t.stride_y = op.stride_y;
                t.pad_top = unsigned(first - top);
                t.pad_left = op.pad_left;
                t.in_w = op.in_w;
                t.in_h = rows;
                t.in_c = u.planes * g.cpp;
                t.in_c_real = u.planes == g.planes ? op.in_c : t.in_c;
                t.out_w = g.out_wp;
                t.out_h = o1 - o0;
                t.out_c = t.out_c_real = 16 * hw_groups;
                t.atomic_count = t.out_w * t.out_h;
                t.dpu_lines = t.atomic_count / 4;
                t.w_w = op.k_w;
                t.w_h = op.k_h;
                t.w_kernels = 16 * hw_groups;
                t.w_offset = uint32_t(rg.w_offset);
                t.b_offset = uint32_t(rg.b_offset);
                t.in_offset = uint32_t(uint64_t(first) * g.in_line);
                t.out_offset = uint32_t(g.out_base + (uint64_t(g0) - g.lead) * g.out_surface +
                                        uint64_t(o0) * g.out_wp * 4);
                t.out_surface_stride = int32_t(g.out_surface / 16);
                t.surfaces_per_row = unsigned(g.out_surface / 16);
                t.row_stride = g.in_line / 32;
                t.plane_stride = uint32_t(band_plane / 32);
                t.data_base = base + uint32_t((u.plane0 - bt.p0) * band_plane / 32);
                grouped_strides(t, soc);
                if (soc.grouped_weight_preload && !t.weight_reuse) {
                    Task p = t;
                    if (soc.grouped_weight_preload == 1) {
                        // One DPU line per group into the scratch area.
                        p.out_w = 4;
                        p.out_h = 1;
                        p.atomic_count = 4;
                        p.dpu_lines = 1;
                        p.out_offset = uint32_t(g.scratch_offset);
                        p.out_surface_stride = 1;
                        p.surfaces_per_row = 1;
                    }
                    tasks.push_back(p);
                    t.weight_reuse = true;
                }
                if (!op.i16) {
                    tasks.push_back(t);
                    continue;
                }
                // Low byte of e = rhe(acc * scale >> shift) + zp: the offset only
                // matters modulo 256 (zp is a multiple of 128).
                t.out_prec = 1;
                t.cvt_shift = rq16->shift;
                t.cvt_offset = int32_t(int8_t(uint8_t(rq16->out_offset & 0xff)));
                tasks.push_back(t);
                // Same data and weights; e / 128 saturated to int8.
                Task h = t;
                h.data_reuse = h.weight_reuse = true;
                h.out_prec = 0;
                h.out_bo = CBO_OUTPUT_HI;
                h.cvt_shift = rq16->shift + 7;
                h.cvt_offset = rq16->out_offset / 128;
                tasks.push_back(h);
            }
        }
    }
    return 0;
}

// Weights for the grouped path, per range: `lead` zero groups, then the
// range's groups as [plane][ky][kx][16 HW kernels][plane channels] over the
// unit's planes; HW kernel 4j of group q holds real kernel 4q + j, the other
// HW kernels are zero. wm holds the weights (int8 or int16 values, `elem`
// bytes stored little-endian) as [real kernel][tap][c_al stored channels].
std::vector<uint8_t> pack_weights_grouped(const std::vector<int32_t> &wm, unsigned cout, unsigned taps,
                                          const Grouped &gr, unsigned elem)
{
    const unsigned c_al = gr.c_al, c2 = gr.cpp;
    std::vector<uint8_t> out;
    out.reserve(size_t(gr.weight_bytes));
    for (const Range &rg : gr.ranges) {
        const Unit &u = gr.units[rg.unit];
        out.insert(out.end(), size_t(gr.lead) * gr.group_bytes(u, taps), 0);
        for (unsigned q = rg.g0; q < rg.g1; q++)
            for (unsigned p = 0; p < u.planes; p++)
                for (unsigned tap = 0; tap < taps; tap++)
                    for (unsigned k2 = 0; k2 < 16; k2++)
                        for (unsigned ic2 = 0; ic2 < c2; ic2++) {
                            const unsigned r = 4 * q + k2 / 4, ic = (u.plane0 + p) * c2 + ic2;
                            int32_t v = 0;
                            if (k2 % 4 == 0 && r < cout)
                                v = wm[(size_t(r) * taps + tap) * c_al + ic];
                            out.push_back(uint8_t(v));
                            if (elem == 2)
                                out.push_back(uint8_t(v >> 8));
                        }
    }
    return out;
}

// SocParams::fold_bias: the MAC array computes the whole integer conv
//   sum (x8 - zx8) * W + bias = sum x8 * W + B,  W = w - zw,  B = bias - zx8 * sum W
// (x8, zx8 in the int8 domain; border taps read zx8 and cancel). W in
// [-255, 255] is split into int8 pieces: the first in the input channel,
// the rest in copies of it. B = 127 Q + R goes into constant channels: Q
// over the taps of channels holding 127, R on one tap of a channel holding 1.
// 16-bit convs (FoldLimits kFold16): W fits int16 (no copies), the large
// constant is 16384 and depthwise slices are 16-channel planes.
struct FoldLimits {
    int64_t wmin, wmax;   // one stored weight
    int64_t cval;         // the large constant
    unsigned plane;       // channels per CSC plane
};
constexpr FoldLimits kFold8{-128, 127, 127, kPlaneChannels};
constexpr FoldLimits kFold16{-32768, 32767, 16384, 16};

struct Fold {
    unsigned channels = 0;          // stored channels in use
    std::vector<uint32_t> map;      // SEC_CHANNEL_MAP entries (empty: element channels only)
    std::vector<int32_t> w;         // [kernel][tap][channels], int8 or int16 values
    unsigned copies = 0, constants = 0;
    // Depthwise slices: channels [c0, c1) in the plane at `base`.
    struct Slice {
        unsigned c0, c1, base, const_first, ka;
        bool rem;
    };
    std::vector<Slice> w_slots;
    std::vector<unsigned> at, copy_at;   // depthwise: stored position of channel c and its first copy
};

// Weight i of a conv (int16 little-endian for 16-bit convs) minus its zero point.
int64_t weight_at(const ConvSpec &s, const uint8_t *w, size_t i)
{
    if (s.i16)
        return int16_t(uint16_t(w[2 * i] | w[2 * i + 1] << 8));
    return rknpu_ref::value(s, w[i]) - s.weights.zero_point;
}

// The constant channel entry of value v (int8 or int16 tensors).
uint32_t chan_const(int64_t v) { return rkpu::kChanConst | (uint32_t(v) & 0xffffu); }

Fold fold_conv(const ConvSpec &s, const uint8_t *w, const int32_t *bias, const FoldLimits &L)
{
    const unsigned cin = unsigned(s.in_c), cout = unsigned(s.out_c), taps = unsigned(s.k_h * s.k_w);
    const int64_t x_zp8 = to_int8_domain(s, s.input.zero_point);
    auto W = [&](unsigned oc, unsigned tap, unsigned ic) -> int64_t {
        return weight_at(s, w, (size_t(oc) * taps + tap) * cin + ic);
    };
    auto clampw = [&](int64_t v) { return std::min(std::max(v, L.wmin), L.wmax); };
    auto pieces = [&](int64_t v) {
        unsigned n = 1;
        for (v -= clampw(v); v; v -= clampw(v))
            n++;
        return n;
    };
    std::vector<unsigned> copies(cin, 0), first_copy(cin, 0);
    for (unsigned oc = 0; oc < cout; oc++)
        for (unsigned tap = 0; tap < taps; tap++)
            for (unsigned ic = 0; ic < cin; ic++)
                copies[ic] = std::max(copies[ic], pieces(W(oc, tap, ic)) - 1);
    Fold f;
    for (unsigned ic = 0; ic < cin; ic++)
        f.map.push_back(ic);
    unsigned ch = cin;
    for (unsigned ic = 0; ic < cin; ic++) {
        first_copy[ic] = ch;
        for (unsigned j = 0; j < copies[ic]; j++)
            f.map.push_back(ic);
        ch += copies[ic];
        f.copies += copies[ic];
    }
    std::vector<int64_t> q(cout), rem(cout);
    int64_t q_max = 0;
    bool any_rem = false;
    for (unsigned oc = 0; oc < cout; oc++) {
        int64_t sum = 0;
        for (unsigned tap = 0; tap < taps; tap++)
            for (unsigned ic = 0; ic < cin; ic++)
                sum += W(oc, tap, ic);
        const int64_t b = int64_t(bias[oc]) - x_zp8 * sum;
        q[oc] = b / L.cval;
        rem[oc] = b - L.cval * q[oc];
        q_max = std::max(q_max, std::abs(q[oc]));
        any_rem |= rem[oc] != 0;
    }
    const unsigned k_a = unsigned((q_max + L.wmax * taps - 1) / (L.wmax * taps));
    const unsigned const_first = ch;
    for (unsigned a = 0; a < k_a; a++)
        f.map.push_back(chan_const(L.cval));
    if (any_rem)
        f.map.push_back(chan_const(1));
    f.constants = k_a + (any_rem ? 1 : 0);
    f.channels = ch + f.constants;
    if (f.channels == cin)
        f.map.clear();

    const unsigned n = f.channels;
    f.w.assign(size_t(cout) * taps * n, 0);
    for (unsigned oc = 0; oc < cout; oc++) {
        int32_t *k = f.w.data() + size_t(oc) * taps * n;
        for (unsigned tap = 0; tap < taps; tap++)
            for (unsigned ic = 0; ic < cin; ic++) {
                int64_t v = W(oc, tap, ic);
                k[tap * n + ic] = int32_t(clampw(v));
                v -= clampw(v);
                for (unsigned j = 0; v; j++) {
                    k[tap * n + first_copy[ic] + j] = int32_t(clampw(v));
                    v -= clampw(v);
                }
            }
        int64_t left = q[oc];
        for (unsigned a = 0; a < k_a; a++)
            for (unsigned tap = 0; tap < taps; tap++) {
                const int64_t v = std::min(std::max(left, -L.wmax), L.wmax);
                k[tap * n + const_first + a] = int32_t(v);
                left -= v;
            }
        if (any_rem)
            k[const_first + k_a] = int32_t(rem[oc]);
    }
    return f;
}

// Depthwise conv as dense convs with block-diagonal weights: the input is
// stored as slices, one 32-channel plane each, holding a run of element
// channels (whole output groups of 4), the copies they need and the slice's
// constant channels; kernel c weights only its own channel, its copies and
// the slice constants. One compute unit per slice.
int fold_depthwise(const ConvSpec &s, const uint8_t *w, const int32_t *bias, const FoldLimits &L, Fold &f,
                   std::vector<Unit> &units, std::string *err)
{
    const unsigned C = unsigned(s.in_c), taps = unsigned(s.k_h * s.k_w);
    const int64_t x_zp8 = to_int8_domain(s, s.input.zero_point);
    auto W = [&](unsigned c, unsigned tap) -> int64_t { return weight_at(s, w, size_t(tap) * C + c); };
    auto clampw = [&](int64_t v) { return std::min(std::max(v, L.wmin), L.wmax); };
    const unsigned P = L.plane;
    std::vector<unsigned> copies(C, 0), k_a(C, 0);
    std::vector<int64_t> q(C), rem(C);
    for (unsigned c = 0; c < C; c++) {
        int64_t sum = 0;
        for (unsigned tap = 0; tap < taps; tap++) {
            int64_t v = W(c, tap);
            sum += v;
            unsigned n = 0;
            for (v -= clampw(v); v; v -= clampw(v))
                n++;
            copies[c] = std::max(copies[c], n);
        }
        const int64_t b = int64_t(bias[c]) - x_zp8 * sum;
        q[c] = b / L.cval;
        rem[c] = b - L.cval * q[c];
        k_a[c] = unsigned((std::abs(q[c]) + L.wmax * taps - 1) / (L.wmax * taps));
    }
    f = Fold{};
    units.clear();
    for (unsigned c0 = 0; c0 < C;) {
        // Grow the slice by output groups while its channels fit a plane.
        unsigned c1 = c0, ka = 0;
        bool r1 = false;
        for (unsigned n = std::min(C, c0 + 4); n > c1; n = std::min(C, n + 4)) {
            unsigned u = 0, a = 0;
            bool r = false;
            for (unsigned c = c0; c < n; c++) {
                u += 1 + copies[c];
                a = std::max(a, k_a[c]);
                r |= rem[c] != 0;
            }
            if (u + a + (r ? 1 : 0) > P)
                break;
            c1 = n;
            ka = a;
            r1 = r;
        }
        if (c1 == c0)
            return fail(err, -ENOTSUP, "depthwise: one output group needs more stored channels than a plane");
        // Plane layout: the slice's channels, their copies, the constants.
        const unsigned base = unsigned(units.size()) * P;
        std::vector<uint32_t> plane(P, rkpu::kChanPad);
        unsigned pos = 0;
        for (unsigned c = c0; c < c1; c++) {
            f.at.push_back(base + pos);
            plane[pos++] = c;
        }
        for (unsigned c = c0; c < c1; c++) {
            f.copy_at.push_back(base + pos);
            for (unsigned j = 0; j < copies[c]; j++)
                plane[pos++] = c;
            f.copies += copies[c];
        }
        const unsigned const_first = base + pos;
        for (unsigned a = 0; a < ka; a++)
            plane[pos++] = chan_const(L.cval);
        if (r1)
            plane[pos++] = chan_const(1);
        f.constants += ka + (r1 ? 1 : 0);
        f.map.insert(f.map.end(), plane.begin(), plane.end());
        f.channels = base + P;
        f.w_slots.push_back({c0, c1, base, const_first, ka, r1});
        units.push_back({unsigned(units.size()), 1, c0 / 4, div_up(c1, 4)});
        c0 = c1;
    }
    // Weights over all stored channels.
    const unsigned n = f.channels;
    f.w.assign(size_t(C) * taps * n, 0);
    for (const auto &sl : f.w_slots)
        for (unsigned c = sl.c0; c < sl.c1; c++) {
            int32_t *k = f.w.data() + size_t(c) * taps * n;
            for (unsigned tap = 0; tap < taps; tap++) {
                int64_t v = W(c, tap);
                k[tap * n + f.at[c]] = int32_t(clampw(v));
                v -= clampw(v);
                for (unsigned j = 0; v; j++) {
                    k[tap * n + f.copy_at[c] + j] = int32_t(clampw(v));
                    v -= clampw(v);
                }
            }
            int64_t left = q[c];
            for (unsigned a = 0; a < sl.ka; a++)
                for (unsigned tap = 0; tap < taps; tap++) {
                    const int64_t v = std::min(std::max(left, -L.wmax), L.wmax);
                    k[tap * n + sl.const_first + a] = int32_t(v);
                    left -= v;
                }
            if (sl.rem)
                k[sl.const_first + sl.ka] = int32_t(rem[c]);
        }
    return 0;
}

void set_layout(rkpu::TensorEntry &t, unsigned c2, unsigned surfaces, uint64_t line, uint64_t surface)
{
    t.c2 = c2;
    t.surfaces = surfaces;
    t.line_stride = line;
    t.surface_stride = surface;
    t.size = surface * surfaces;
}

}  // namespace

uint32_t chain_amount(uint32_t count, const SocParams &soc)
{
    const uint32_t body = count > 4 ? count - 4 : 0;
    return align_up(body / soc.pc_data_amount_scale, soc.pc_chain_amount_align);
}

std::vector<uint8_t> pack_weights(const ConvSpec &s, const uint8_t *w, const SocParams &soc)
{
    const unsigned fa = soc.feature_atomic, wa = soc.weight_atomic;
    const unsigned cin = unsigned(s.in_c), cout = unsigned(s.out_c);
    const unsigned cin_al = align_up(std::max(cin, fa), fa);
    const unsigned kernels = s.depthwise ? 1 : align_up(cout, 2);
    const unsigned group = s.depthwise ? soc.depthwise_align : soc.weight_channel_group;
    const unsigned ic1_n = div_up(cin_al, group), ic2_n = std::min(cin_al, group);
    const int32_t w_zp8 = to_int8_domain(s, s.weights.zero_point);
    const int flip = s.is_signed ? 0 : 128;
    std::vector<uint8_t> out;
    out.reserve(size_t(kernels) * s.k_h * s.k_w * cin_al);
    for (unsigned oc1 = 0; oc1 < div_up(kernels, wa); oc1++)
        for (unsigned ic1 = 0; ic1 < ic1_n; ic1++)
            for (int ky = 0; ky < s.k_h; ky++)
                for (int kx = 0; kx < s.k_w; kx++)
                    for (unsigned oc2 = 0; oc2 < std::min(kernels, wa); oc2++) {
                        const unsigned oc = oc1 * wa + oc2;
                        if (oc >= kernels)
                            continue;
                        for (unsigned ic2 = 0; ic2 < ic2_n; ic2++) {
                            const unsigned ic = ic1 * group + ic2;
                            if (ic >= cin_al)
                                continue;
                            int32_t v;
                            if (oc >= cout)
                                v = 0;
                            else if (ic >= cin)
                                v = w_zp8;
                            else if (s.depthwise)
                                v = int32_t(w[(size_t(ky) * s.k_w + kx) * cin + ic]) - flip;
                            else
                                v = int32_t(w[((size_t(oc) * s.k_h + ky) * s.k_w + kx) * cin + ic]) - flip;
                            out.push_back(uint8_t(int8_t(v)));
                        }
                    }
    return out;
}

int compile_conv(const ConvModel &m, const SocParams &soc, CompileOutput &out, std::string *err)
{
    if ((soc.input_tail_fill != SocParams::kAuto && soc.input_tail_fill > 255) ||
        (soc.weight_tail_fill != SocParams::kAuto && soc.weight_tail_fill > 255) ||
        (soc.dpu_rdma_format_bits & ~0x380e1u))
        return fail(err, -EINVAL, "invalid BO tail byte or RDMA format bits");
    const ConvSpec &s = m.spec;
    const std::string bad = rknpu_ref::check(s);
    if (!bad.empty())
        return fail(err, -EINVAL, bad);
    if (m.weights.size() != s.weights_size() * s.elem_size())
        return fail(err, -EINVAL, "weights size does not match the shape");
    if (!m.bias.empty() && m.bias.size() != size_t(s.out_c))
        return fail(err, -EINVAL, "bias size does not match out_c");
    if (!soc.feature_atomic || !soc.weight_atomic || !soc.cbuf_banks || !soc.cbuf_entries_per_bank ||
        soc.cbuf_bank_size % soc.cbuf_entries_per_bank || !soc.pc_data_amount_scale ||
        !soc.pc_chain_amount_align || !soc.output_align || !soc.depthwise_align ||
        !soc.weight_channel_group || entry_size(soc) < soc.feature_atomic || entry_size(soc) < 2 ||
        soc.atomic_k % 4 || soc.regcmd_align < 16 || (soc.regcmd_align & (soc.regcmd_align - 1)) ||
        soc.acc_bits < 16 || soc.acc_bits > 48 || soc.pc_data_amount_scale > 8)
        return fail(err, -EINVAL, "inconsistent SoC parameters");

    // Hardware field limits.
    if (s.in_c < 2)
        return fail(err, -ENOTSUP, "single-channel input needs Mesa's separate path (not ported)");
    if (s.in_w > 2047 || s.in_h > 2047 || s.out_w() > 2047 || s.k_w > 31 || s.k_h > 31 ||
        s.stride_w > 7 || s.stride_h > 7 || s.pad_left > 15 || s.pad_top > 15 || s.in_c > 8192 ||
        s.out_c > 8192)
        return fail(err, -ENOTSUP, "shape exceeds register fields");

    if (s.i16 && !(soc.rv1106_grouped && soc.fold_bias && soc.input_border))
        return fail(err, -ENOTSUP, "16-bit convs need the RV1106 grouped path with the folded bias");
    Op op;
    op.depthwise = s.depthwise;
    op.i16 = s.i16;
    op.pad_top = unsigned(s.pad_top);
    op.pad_bottom = unsigned(s.pad_bottom);
    op.pad_left = unsigned(s.pad_left);
    op.pad_right = unsigned(s.pad_right);
    op.stride_x = unsigned(s.stride_w);
    op.stride_y = unsigned(s.stride_h);
    op.in_w = unsigned(s.in_w);
    op.in_h = unsigned(s.in_h);
    op.in_c = unsigned(s.in_c);
    op.in_zp = to_int8_domain(s, s.input.zero_point);
    op.in_scale = s.input.scale;
    op.out_w = unsigned(s.out_w());
    op.out_h = unsigned(s.out_h());
    op.out_c = unsigned(s.out_c);
    op.out_zp = to_int8_domain(s, s.output.zero_point);
    op.out_scale = s.output.scale;
    op.k_w = unsigned(s.k_w);
    op.k_h = unsigned(s.k_h);
    op.w_zp = to_int8_domain(s, s.weights.zero_point);
    op.w_scale = s.weights.scale;

    // Fused activation: saturation gives [-128, 127]; a higher lower bound
    // is the output zero point (ReLU), done by the DPU BS ReLU.
    int32_t lo, hi;
    rknpu_ref::activation_range(s, &lo, &hi);
    lo = to_int8_domain(s, lo);
    hi = to_int8_domain(s, hi);
    if (!s.i16 && hi < 127)
        return fail(err, -ENOTSUP, "upper activation bound below saturation (needs RELUX, not done)");
    if (!s.i16 && lo > -128) {
        if (lo != op.out_zp)
            return fail(err, -ENOTSUP, "lower activation bound other than the zero point");
        op.hw_relu = true;
    }

    // CLIP_TRUNCATE: keep the accumulator inside acc_bits.
    const std::vector<int32_t> bias0 = m.bias.empty() ? std::vector<int32_t>(s.out_c, 0) : m.bias;
    if (s.i16) {
        // The folded conv adds x * W over every stored channel (|x| <= 16384,
        // border taps hold the zero point) and B = bias - zx * sum W through
        // the constant channels; every partial sum must stay inside 32 bits.
        const int taps = s.k_h * s.k_w, per = s.depthwise ? 1 : s.in_c;
        for (int oc = 0; oc < s.out_c; oc++) {
            int64_t sum = 0, abs_sum = 0;
            for (int k = 0; k < taps; k++)
                for (int ic = 0; ic < per; ic++) {
                    const size_t i = s.depthwise ? size_t(k) * s.in_c + oc : (size_t(oc) * taps + k) * s.in_c + ic;
                    const int64_t v = weight_at(s, m.weights.data(), i);
                    sum += v;
                    abs_sum += std::abs(v);
                }
            const int64_t b = int64_t(bias0[oc]) - int64_t(s.input.zero_point) * sum;
            if (16384 * abs_sum + std::abs(b) >= (int64_t(1) << 31))
                return fail(err, -ENOTSUP, "16-bit conv: weights too large for the 32-bit accumulator "
                                           "(16384 * sum |w| + |bias - zx * sum w| >= 2^31)");
        }
    } else {
        const std::vector<int32_t> b0 = rknpu_ref::npu_bias(s, m.weights.data(), bias0.data(), 0);
        int64_t bound = 0;
        for (int oc = 0; oc < s.out_c; oc++) {
            int64_t sum = 0;
            const int taps = s.k_h * s.k_w;
            for (int k = 0; k < taps; k++)
                for (int ic = 0; ic < (s.depthwise ? 1 : s.in_c); ic++) {
                    const size_t i = s.depthwise ? size_t(k) * s.in_c + oc
                                                 : (size_t(oc) * taps + k) * s.in_c + ic;
                    sum += std::abs(rknpu_ref::value(s, m.weights[i]) - s.weights.zero_point);
                }
            bound = std::max(bound, 128 * sum + std::abs(int64_t(b0[oc])));
        }
        while (op.truncate_bits < 16 &&
               (bound >> op.truncate_bits) >= (int64_t(1) << (soc.acc_bits - 1)))
            op.truncate_bits++;
    }

    rknpu_ref::NpuRequant rq;
    int rc = requantization(op, soc, rq, err);
    if (rc)
        return rc;

    std::vector<Task> tasks;
    std::vector<uint8_t> weights;
    std::vector<int32_t> biases;
    rkpu::TensorEntry in_t, out_t, out_hi;
    uint64_t out_footprint = 0;
    const std::vector<int32_t> b_npu =
        s.i16 ? std::vector<int32_t>(s.out_c, 0) : rknpu_ref::npu_bias(s, m.weights.data(), bias0.data(), op.truncate_bits);
    Grouped g;
    Op hw_op = op;   // what the hardware is programmed for
    SocParams hw_soc = soc;
    const bool fold = soc.rv1106_grouped && soc.fold_bias;
    Fold f;
    if (soc.rv1106_grouped) {
        if (soc.input_border) {
            hw_op.in_h += op.pad_top + op.pad_bottom;
            hw_op.in_w += op.pad_left + op.pad_right;
            hw_op.pad_top = hw_op.pad_bottom = hw_op.pad_left = hw_op.pad_right = 0;
            // No hardware padding left; a nonzero CNA pad value (PAD_CON1)
            // delays the RV1106 grouped output by one pixel.
            hw_op.in_zp = 0;
        }
        std::vector<Unit> units;
        if (fold) {
            if (op.hw_relu)
                return fail(err, -ENOTSUP, "ReLU above -128 needs the DPU BS stage (not working on RV1106)");
            if (op.truncate_bits)
                return fail(err, -ENOTSUP, "accumulator truncation with the folded bias (not done)");
            const FoldLimits &L = s.i16 ? kFold16 : kFold8;
            if (s.depthwise) {
                if ((rc = fold_depthwise(s, m.weights.data(), bias0.data(), L, f, units, err)))
                    return rc;
                hw_op.depthwise = false;   // block-diagonal dense slices
            } else {
                f = fold_conv(s, m.weights.data(), bias0.data(), L);
            }
            hw_op.in_c = f.channels;
            hw_op.w_zp = 0;
            hw_soc.bs_from_rdma = 0;
            hw_soc.bs_inline_zero = 0;
        }
        if ((rc = plan_grouped(hw_op, soc, g, tasks, err, units, s.i16 ? &rq : nullptr)))
            return rc;
        const unsigned taps = op.k_h * op.k_w;
        std::vector<int32_t> wm(size_t(op.out_c) * taps * g.c_al);
        const int flip = s.is_signed ? 0 : 128;
        for (unsigned r = 0; r < op.out_c; r++)
            for (unsigned tap = 0; tap < taps; tap++)
                for (unsigned c = 0; c < g.c_al; c++) {
                    int32_t &v = wm[(size_t(r) * taps + tap) * g.c_al + c];
                    if (fold)
                        v = c < f.channels ? f.w[(size_t(r) * taps + tap) * f.channels + c] : 0;
                    else   // BS_OW_OP subtracts the weight zero point from every weight
                        v = int8_t(c < op.in_c ? int32_t(m.weights[(size_t(r) * taps + tap) * op.in_c + c]) - flip
                                               : op.w_zp);
                }
        weights = pack_weights_grouped(wm, op.out_c, taps, g, unsigned(s.elem_size()));
        // DPU channel 16h + b of HW group h (after the lead groups) is real
        // kernel 4q + b % 4, q the range's real group.
        biases.assign(size_t(g.bias_count), 0);
        for (const Range &rg : g.ranges)
            for (unsigned q = rg.g0; q < rg.g1 && !fold; q++)
                for (unsigned b = 0; b < 16; b++) {
                    const unsigned real = 4 * q + b % 4;
                    if (real < op.out_c)
                        biases[rg.b_offset / 4 + (g.lead + q - rg.g0) * 16 + b] = b_npu[real];
                }
        in_t = tensor_entry("input", rkpu::IO_INPUT, s, op.in_h, op.in_w, op.in_c, g.c_al, s.input, CBO_INPUT,
                            soc, op.in_zp);
        set_layout(in_t, g.cpp, g.planes, g.in_line, g.in_plane);
        if (soc.input_border)
            in_t.origin = op.pad_left << 16 | op.pad_top;
        in_t.chan_map_count = uint32_t(f.map.size());
        out_t = tensor_entry("output", rkpu::IO_OUTPUT, s, op.out_h, op.out_w, op.out_c, 4 * g.groups, s.output,
                             CBO_OUTPUT, soc, 0);
        set_layout(out_t, 4, g.groups, uint64_t(g.out_wp) * 4, g.out_surface);
        out_t.offset = g.out_base;
        if (s.i16) {
            // The two passes as raw int8 tensors: low bytes and e / 128.
            out_t.dtype = ONEKVM_NPU_DTYPE_I8;
            out_t.zero_point = 0;
            std::snprintf(out_t.name, sizeof(out_t.name), "output_lo");
            out_hi = out_t;
            std::snprintf(out_hi.name, sizeof(out_hi.name), "output_hi");
            out_hi.io_index = 1;
            out_hi.bo = CBO_OUTPUT_HI;
            out_hi.scale = s.output.scale * 128;
        }
        out_footprint = g.scratch_offset + g.scratch_bytes;
    } else {
        if ((rc = split_tasks(op, soc, tasks, err)))
            return rc;
        weights = pack_weights(s, m.weights.data(), soc);
        const unsigned out_c_al = out_channels_aligned(op, soc);
        const unsigned in_c_al = align_up(std::max(op.in_c, soc.feature_atomic), soc.feature_atomic);
        biases.assign(out_c_al, 0);
        std::copy(b_npu.begin(), b_npu.end(), biases.begin());
        in_t = tensor_entry("input", rkpu::IO_INPUT, s, op.in_h, op.in_w, op.in_c, in_c_al, s.input, CBO_INPUT,
                            soc, op.in_zp);
        out_t = tensor_entry("output", rkpu::IO_OUTPUT, s, op.out_h, op.out_w, op.out_c, out_c_al, s.output,
                             CBO_OUTPUT, soc, 0);
        out_footprint = out_t.size;
    }
    const uint64_t max_tasks = (1ull << soc.pc_task_number_bits) - 1;
    if (tasks.size() > max_tasks)
        return fail(err, -ENOTSUP, "too many tasks for TASK_CON");

    // Register commands, one buffer per task.
    std::vector<Regs> regs(tasks.size());
    for (unsigned i = 0; i < tasks.size(); i++)
        fill_regcmd(hw_op, tasks, i, rq, hw_soc, regs[i]);

    rkpu::Model &md = out.model;
    md = rkpu::Model{};
    md.soc = soc.soc;
    md.pc_data_amount_scale = soc.pc_data_amount_scale;
    md.pc_task_number_bits = soc.pc_task_number_bits;
    md.dma_address_bits = soc.dma_address_bits;
    md.regcmd_align = soc.regcmd_align;

    std::vector<uint64_t> task_offset(tasks.size());
    uint64_t regcmd_bytes = 0;
    for (size_t i = 0; i < tasks.size(); i++) {
        task_offset[i] = regcmd_bytes;
        regcmd_bytes += align64(regs[i].v.size() * 8, soc.regcmd_align);
    }
    std::vector<uint8_t> regcmd(regcmd_bytes, 0);
    for (size_t i = 0; i < tasks.size(); i++) {
        Regs &r = regs[i];
        const size_t n = r.v.size();
        if (soc.pc_chain && i + 1 < tasks.size()) {
            r.addrs.push_back({n - 4, CBO_REGCMD, task_offset[i + 1]});
            r.v[n - 3] |= uint64_t(chain_amount(uint32_t(regs[i + 1].v.size()), soc)) << 16;
        }
        std::memcpy(regcmd.data() + task_offset[i], r.v.data(), n * 8);
        for (const auto &a : r.addrs)
            md.relocs.push_back({rkpu::RELOC_REGCMD_VALUE, CBO_REGCMD, task_offset[i] + a.index * 8,
                                 a.bo, 0, a.addend});
        md.tasks.push_back({0, CBO_REGCMD, uint32_t(task_offset[i]), uint32_t(n), soc.int_mask, 0});
    }

    const uint64_t slack = soc.bo_tail_slack;
    auto add_bo = [&](uint32_t kind, const void *init, uint64_t init_size, uint64_t footprint,
                      uint32_t align, uint32_t tail = SocParams::kAuto) {
        rkpu::BoEntry b{};
        b.kind = kind;
        b.align = align;
        b.size = align64(std::max(footprint, init_size) + slack, 64);
        b.init_offset = md.data.size();
        b.init_size = init_size;
        const uint8_t *p = static_cast<const uint8_t *>(init);
        if (init_size)
            md.data.insert(md.data.end(), p, p + init_size);
        if (tail != SocParams::kAuto) {
            const uint64_t start = std::max(footprint, init_size);
            md.data.insert(md.data.end(), start - init_size, 0);
            md.data.insert(md.data.end(), b.size - start, uint8_t(tail));
            b.init_size = b.size;
        }
        while (md.data.size() % 8)
            md.data.push_back(0);
        md.bos.push_back(b);
    };
    add_bo(rkpu::BO_REGCMD, regcmd.data(), regcmd.size(), 0, soc.regcmd_align);
    add_bo(rkpu::BO_WEIGHTS, weights.data(), weights.size(), 0, 64, soc.weight_tail_fill);
    add_bo(rkpu::BO_BIASES, biases.data(), biases.size() * 4, 0, 64);
    add_bo(rkpu::BO_TENSOR, nullptr, 0, in_t.size, 64, soc.input_tail_fill);
    add_bo(rkpu::BO_TENSOR, nullptr, 0, out_footprint + soc.output_bo_extra, 64);
    if (s.i16)
        add_bo(rkpu::BO_TENSOR, nullptr, 0, out_footprint + soc.output_bo_extra, 64);
    md.bos[CBO_REGCMD].size = regcmd.size();   // the fetch never passes the 64-byte padding
    md.tensors = {in_t, out_t};
    md.segments.push_back({rkpu::SEG_NPU, 0, uint32_t(tasks.size()), 0, 3, 1, {0, 0}});
    md.bo_lists = {CBO_INPUT, CBO_WEIGHTS, CBO_BIASES, CBO_OUTPUT};
    if (s.i16) {
        md.tensors.push_back(out_hi);
        md.segments.back().out_count = 2;
        md.bo_lists.push_back(CBO_OUTPUT_HI);
    }
    md.chan_map = f.map;

    out.requant = rq;
    out.tasks.clear();
    for (size_t i = 0; i < tasks.size(); i++) {
        const Task &t = tasks[i];
        TaskInfo ti;
        ti.top_slice = unsigned(t.top_slice);
        ti.bottom_slice = unsigned(t.bottom_slice);
        ti.in_h = t.in_h;
        ti.out_h = t.out_h;
        ti.out_w = t.out_w;
        ti.input_banks = t.input_banks;
        ti.weights_banks = t.weights_banks;
        ti.regcmd_count = uint32_t(regs[i].v.size());
        ti.input_offset = t.in_offset;
        ti.output_offset = t.out_offset;
        out.tasks.push_back(ti);
    }
    if (soc.rv1106_grouped) {
        // What the DMA counters should see: every load, weight fetch, bias
        // read, regcmd fetch and DPU write of every task (scratch writes
        // included). Measured on RV1106: the counters count 16-byte units,
        // bias and regcmd reads go to the read counter.
        out.input_bytes = out.weight_bytes = out.bias_bytes = out.output_bytes = out.regcmd_bytes = 0;
        for (size_t i = 0; i < tasks.size(); i++) {
            const Task &t = tasks[i];
            out.input_bytes += t.load ? uint64_t(t.load_rows) * 32 : 0;
            if (!t.weight_reuse)
                out.weight_bytes += uint64_t(t.w_kernels) * t.w_w * t.w_h * t.in_c * elem_bytes(t);
            out.bias_bytes += uint64_t(t.out_c) * 4;
            out.output_bytes += uint64_t(t.dpu_lines) * 16 * (t.out_c / 16);
            out.regcmd_bytes += rkpu::fetch_bytes(uint32_t(regs[i].v.size()), soc.pc_data_amount_scale);
        }
        out.dma_read = uint32_t((out.input_bytes + out.bias_bytes + out.regcmd_bytes) / 16);
        out.dma_weight = uint32_t(out.weight_bytes / 16);
        out.dma_write = uint32_t(out.output_bytes / 16);
    } else {
        out.input_bytes = in_t.size;
        out.weight_bytes = weights.size();
        out.bias_bytes = biases.size() * 4;
        out.output_bytes = out_t.size;
    }

    std::ostringstream notes;
    notes << (soc.rv1106_grouped ? "rknpu-compile 1 (RV1106 grouped conv programming)\nmodel "
                                 : "rknpu-compile 1 (Mesa rocket conv programming)\nmodel ")
          << m.name << '\n'
          << spec_text(s) << "soc " << soc.name << '\n'
          << "requant scale " << rq.scale << " shift " << rq.shift << " truncate " << rq.truncate_bits
          << " offset " << rq.out_offset << " relu " << rq.relu << '\n'
          << "tasks " << tasks.size() << " reuse_weights " << op.reuse_weights_cbuf << '\n';
    for (size_t i = 0; i < out.tasks.size(); i++) {
        const TaskInfo &ti = out.tasks[i];
        notes << "task " << i << (tasks[i].load ? " load" : "") << " rows " << ti.top_slice << '-'
              << ti.bottom_slice << " out " << ti.out_h << 'x' << ti.out_w << " banks in " << ti.input_banks
              << " w " << ti.weights_banks << " regcmd " << ti.regcmd_count << '\n';
    }
    if (soc.rv1106_grouped)
        notes << "grouped: input c2 " << g.c2 << " planes " << g.planes << " line " << g.in_line << " groups "
              << g.groups << " (+" << g.lead << " lead per task) in " << g.ranges.size() << " ranges over "
              << g.units.size() << " units, out width " << g.out_wp << '\n';
    if (s.i16)
        notes << "16-bit: two output passes (low byte, shift + 7 saturated)\n";
    if (fold)
        notes << "folded bias: input channels " << f.channels << " (" << op.in_c << " + " << f.copies
              << " copies + " << f.constants << " constants), BS bypassed\n";
    notes << "soc parameters:\n" << soc_describe(soc);
    md.notes = notes.str();
    out.summary = spec_text(s);

    std::string verr;
    if ((rc = rkpu::validate(md, &verr)))
        return fail(err, rc, "generated model invalid: " + verr);
    return 0;
}

std::string dump_regcmd(const uint64_t *cmds, size_t count)
{
    std::ostringstream o;
    char line[160];
    for (size_t i = 0; i < count; i++) {
        const uint64_t c = cmds[i];
        const uint32_t target = uint32_t(c >> 48), reg = uint32_t(c & 0xffff);
        const uint32_t value = uint32_t((c >> 16) & 0xffffffffu);
        const char *name = rknpu_reg_name(reg);
        if (!c)
            std::snprintf(line, sizeof(line), "%4zu  0x%016" PRIx64 "  (nop)\n", i, c);
        else if (target == 0x41 || target == 0x81)
            std::snprintf(line, sizeof(line), "%4zu  0x%016" PRIx64 "  pc %s 0x%04x = 0x%08x\n", i, c,
                          target == 0x41 ? "pre-op" : "op_en", reg, value);
        else
            std::snprintf(line, sizeof(line), "%4zu  0x%016" PRIx64 "  %-36s = 0x%08x (%u)\n", i, c,
                          name ? name : "?", value, value);
        o << line;
    }
    return o.str();
}

}  // namespace rknpu
