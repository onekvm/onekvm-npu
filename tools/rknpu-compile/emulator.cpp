// SPDX-License-Identifier: MIT
#include "emulator.h"

#include "compiler.h"
#include "rknpu_registers.h"
#include "rkpu_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace rknpu {

namespace {

uint32_t domain_of(uint32_t reg)
{
    switch (reg >> 12) {
    case 0x0: return PC;
    case 0x1: return CNA;
    case 0x3: return CORE;
    case 0x4: return DPU;
    case 0x5: return DPU_RDMA;
    case 0x6: return PPU;
    case 0x7: return PPU_RDMA;
    case 0x8: return DDMA;
    case 0x9: return SDMA;
    case 0xf: return GLOBAL;
    default: return 0;
    }
}

uint32_t value_of(uint64_t c) { return uint32_t((c >> 16) & 0xffffffffu); }

std::string hex(uint64_t v)
{
    char b[24];
    std::snprintf(b, sizeof(b), "0x%llx", static_cast<unsigned long long>(v));
    return b;
}

#define FIELD(regs, reg, field) (((regs).at(REG_##reg) & reg##_##field##__MASK) >> reg##_##field##__SHIFT)

int32_t sext(uint32_t v, unsigned bits)
{
    const uint32_t m = 1u << (bits - 1);
    v &= (bits == 32) ? 0xffffffffu : ((1u << bits) - 1);
    return int32_t((v ^ m) - m);
}

}  // namespace

std::string check_regcmd(const uint64_t *cmds, uint32_t count, TailInfo *tail)
{
    if (count < 5)
        return "regcmd shorter than the PC tail";
    for (uint32_t i = 0; i < count; i++) {
        const uint64_t c = cmds[i];
        const uint32_t target = uint32_t(c >> 48), reg = uint32_t(c & 0xffff);
        const std::string at = "command " + std::to_string(i) + " (" + hex(c) + ")";
        if (i == count - 1) {
            if (target != 0x81 || reg != REG_PC_OPERATION_ENABLE || !value_of(c))
                return at + ": last command must be the 0x81 operation enable";
        } else if (i == count - 2) {
            if (c != 0x0041000000000000ull)
                return at + ": expected 0x0041000000000000 before operation enable";
        } else if (i == count - 3) {
            if (target != PC + 1 || reg != REG_PC_REGISTER_AMOUNTS)
                return at + ": expected PC_REGISTER_AMOUNTS";
            if (tail)
                tail->next_amount = value_of(c);
        } else if (i == count - 4) {
            if (c && (target != PC + 1 || reg != REG_PC_BASE_ADDRESS))
                return at + ": expected PC_BASE_ADDRESS or 0";
            if (tail) {
                tail->chained = c != 0;
                tail->next_address = value_of(c);
            }
        } else {
            const uint32_t dom = domain_of(reg);
            if (!dom || dom == PC || target != dom + 1)
                return at + ": target does not match the register's block";
        }
    }
    return {};
}

namespace {

class Regs {
public:
    std::map<uint32_t, uint32_t> v;
    std::string missing;
    uint32_t at(uint32_t reg) const
    {
        const auto it = v.find(reg);
        return it == v.end() ? 0 : it->second;
    }
};

const uint32_t kRequired[] = {
    REG_CNA_CONV_CON1, REG_CNA_CONV_CON3, REG_CNA_DATA_SIZE0, REG_CNA_DATA_SIZE1, REG_CNA_DATA_SIZE2,
    REG_CNA_DATA_SIZE3, REG_CNA_WEIGHT_SIZE0, REG_CNA_WEIGHT_SIZE1, REG_CNA_WEIGHT_SIZE2,
    REG_CNA_PAD_CON0, REG_CNA_FEATURE_DATA_ADDR, REG_CNA_DMA_CON1, REG_CNA_DMA_CON2,
    REG_CNA_FC_DATA_SIZE0, REG_CNA_FC_DATA_SIZE1, REG_CNA_DCOMP_ADDR0, REG_CNA_PAD_CON1,
    REG_CORE_MISC_CFG, REG_CORE_DATAOUT_SIZE_0, REG_CORE_DATAOUT_SIZE_1, REG_CORE_CLIP_TRUNCATE,
    REG_DPU_FEATURE_MODE_CFG, REG_DPU_DST_BASE_ADDR, REG_DPU_DST_SURF_STRIDE, REG_DPU_DATA_CUBE_WIDTH,
    REG_DPU_DATA_CUBE_HEIGHT, REG_DPU_DATA_CUBE_CHANNEL, REG_DPU_BS_CFG, REG_DPU_BS_OW_OP,
    REG_DPU_WDMA_SIZE_0, REG_DPU_WDMA_SIZE_1, REG_DPU_OUT_CVT_OFFSET, REG_DPU_OUT_CVT_SCALE,
    REG_DPU_OUT_CVT_SHIFT, REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH, REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT,
    REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, REG_DPU_RDMA_RDMA_BS_BASE_ADDR,
    REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG,
};

// RV1106 grouped path, as measured on the device (local-docs/o2/exp.log):
// CBUF data base CNA 0x1048 (32-byte units), CSC row stride 0x103c[31:16]
// and plane stride CBUF_CON1[31:16] (32-byte units, 16 or 32 bytes per
// position), weights always at CBUF 0, one 4-kernel beat per atomic (lane j
// = HW kernel 16g + 4j) and the DPU packing 4 beats per 16-byte line.
constexpr uint32_t kCbufDataBase = 0x1048, kCscRowStride = 0x103c;
constexpr uint32_t kRv1106Words[] = {0x101c, 0x103c, 0x106c, 0x108c, 0x1090, 0x1094, 0x1188, 0x118c};

std::string emulate_grouped(const Regs &r, DmaSpace &dma, const EmuOptions &o, EmuCounters *counters,
                            std::vector<uint8_t> &cbuf)
{
    const SocParams &soc = o.soc;
    const uint64_t bank = soc.cbuf_bank_size, cbuf_size = uint64_t(soc.cbuf_banks) * bank;
    if (cbuf.size() != cbuf_size)
        return "no CBUF model for the grouped path";
    if (!r.v.count(kCbufDataBase))
        return "CBUF data base (0x1048) not programmed";
    for (uint32_t reg : kRv1106Words)
        if (!r.v.count(reg))
            return "RV1106-only CNA word " + hex(reg) + " not programmed (it keeps the last job's value)";
    if (r.at(kCbufDataBase) >> 16)
        return "0x1048 bits 31:16 set (moves the weight reads, CDMA weight loads fail)";
    if (FIELD(r.v, CORE_MISC_CFG, DW_EN) || FIELD(r.v, CNA_CONV_CON1, CONV_MODE))
        return "depthwise is not modelled on the grouped path";
    const uint32_t con0 = r.at(REG_CNA_CBUF_CON0);
    const bool data_reuse = con0 & CNA_CBUF_CON0_DATA_REUSE__MASK;
    const bool weight_reuse = con0 & CNA_CBUF_CON0_WEIGHT_REUSE__MASK;
    if (!FIELD(r.v, CNA_CBUF_CON0, DATA_BANK))
        return "CBUF_CON0 data bank 0";
    const uint32_t argb = FIELD(r.v, CNA_CONV_CON1, ARGB_IN);
    const uint64_t base = uint64_t(r.at(kCbufDataBase)) * 32;
    // 16-bit compute (measured on RV1106, local-docs/i16): every block's
    // precision fields say int16; the DPU then writes either the low byte
    // of the rounded result saturated to int16 (OUT_PRECISION 1) or the
    // result saturated to int8 (0).
    const uint32_t prec[] = {
        FIELD(r.v, CNA_CONV_CON1, IN_PRECISION), FIELD(r.v, CNA_CONV_CON1, PROC_PRECISION),
        FIELD(r.v, CORE_MISC_CFG, PROC_PRECISION), FIELD(r.v, DPU_DATA_FORMAT, IN_PRECISION),
        FIELD(r.v, DPU_DATA_FORMAT, PROC_PRECISION), FIELD(r.v, DPU_RDMA_RDMA_FEATURE_MODE_CFG, IN_PRECISION),
        FIELD(r.v, DPU_RDMA_RDMA_FEATURE_MODE_CFG, PROC_PRECISION)};
    const bool i16 = prec[0] == 1;
    for (uint32_t p : prec)
        if (p != (i16 ? 1u : 0u))
            return "CNA/CORE/DPU/RDMA precision fields disagree (int8 and int16 only)";
    const uint32_t out_prec = FIELD(r.v, DPU_DATA_FORMAT, OUT_PRECISION);
    if (out_prec > (i16 ? 1u : 0u))
        return "DPU OUT_PRECISION " + std::to_string(out_prec) + " not modelled";
    const uint32_t es = i16 ? 2 : 1;

    const uint32_t Wo = FIELD(r.v, CORE_DATAOUT_SIZE_0, DATAOUT_WIDTH) + 1;
    const uint32_t Ho = FIELD(r.v, CORE_DATAOUT_SIZE_0, DATAOUT_HEIGHT) + 1;
    const uint32_t Co = FIELD(r.v, CORE_DATAOUT_SIZE_1, DATAOUT_CHANNEL) + 1;
    if (Co % 16)
        return "CORE channels not whole 16-kernel groups";
    if ((uint64_t(Wo) * Ho) % 4)
        return "output pixels not a multiple of 4 (the DPU packs 4 per line)";
    const uint32_t G = Co / 16, lines = Wo * Ho / 4;
    if (FIELD(r.v, DPU_DATA_CUBE_WIDTH, WIDTH) + 1 != lines || FIELD(r.v, DPU_DATA_CUBE_HEIGHT, HEIGHT) != 0 ||
        FIELD(r.v, DPU_DATA_CUBE_CHANNEL, CHANNEL) + 1 != Co ||
        FIELD(r.v, DPU_DATA_CUBE_CHANNEL, ORIG_CHANNEL) + 1 != Co ||
        FIELD(r.v, DPU_WDMA_SIZE_0, CHANNEL_WDMA) + 1 != Co ||
        FIELD(r.v, DPU_WDMA_SIZE_1, WIDTH_WDMA) + 1 != lines || FIELD(r.v, DPU_WDMA_SIZE_1, HEIGHT_WDMA) != 0 ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_WIDTH, WIDTH) + 1 != lines ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, HEIGHT) != 0 ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, CHANNEL) + 1 != Co ||
        FIELD(r.v, CNA_DATA_SIZE2, DATAOUT_WIDTH) != Wo ||
        FIELD(r.v, CNA_DATA_SIZE3, DATAOUT_ATOMICS) != Wo * Ho ||
        FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_KERNELS) != Co)
        return "CNA/CORE/DPU/WDMA/RDMA disagree on the grouped output (lines " + std::to_string(lines) + ")";
    const uint64_t surf = uint64_t(FIELD(r.v, DPU_DST_SURF_STRIDE, DST_SURF_STRIDE)) * 16;
    if (surf < uint64_t(lines) * 16 || FIELD(r.v, DPU_SURFACE_ADD, SURF_ADD) * 16 != surf)
        return "group surface stride smaller than a group or SURFACE_ADD differs";
    const uint64_t out_len = uint64_t(G - 1) * surf + uint64_t(lines) * 16;
    const uint32_t out_addr = r.at(REG_DPU_DST_BASE_ADDR), b_addr = r.at(REG_DPU_RDMA_RDMA_BS_BASE_ADDR);
    uint8_t *out = dma.map(out_addr, out_len, true);
    uint8_t *bs = dma.map(b_addr, uint64_t(Co) * 4, false);
    if (!out)
        return "output DMA [" + hex(out_addr) + ", +" + hex(out_len) + ") outside the job's output buffers";
    if (!bs)
        return "bias DMA [" + hex(b_addr) + ", +" + hex(uint64_t(Co) * 4) + ") outside the job's buffers";
    if (counters) {
        counters->data_read += uint64_t(Co) * 4;   // BRDMA bias read
        counters->data_write += uint64_t(G) * lines * 16;
    }

    if (argb == 7) {
        // Image-mode load: rows of 32 bytes copied linearly to the data base.
        if (i16)
            return "image-mode load with 16-bit precision (loads are byte copies)";
        if (data_reuse || !weight_reuse)
            return "an image-mode load must load data only (CBUF_CON0 weight reuse)";
        if (FIELD(r.v, CNA_FC_DATA_SIZE0, DMA_WIDTH) != 2 || FIELD(r.v, CNA_DMA_CON1, LINE_STRIDE) != 8)
            return "image-mode load is not two 16-byte beats per 32-byte row";
        const uint64_t bytes = uint64_t(FIELD(r.v, CNA_FC_DATA_SIZE0, DMA_HEIGHT)) * 32;
        if (!bytes || base + bytes > cbuf_size)
            return "image-mode load past the end of the CBUF";
        const uint32_t in_addr = r.at(REG_CNA_FEATURE_DATA_ADDR);
        const uint8_t *in = dma.map(in_addr, bytes, false);
        if (!in)
            return "input DMA [" + hex(in_addr) + ", +" + hex(bytes) + ") outside the job's buffers";
        std::memcpy(cbuf.data() + base, in, bytes);
        if (counters)
            counters->data_read += bytes;
        // Its own compute result is junk.
        for (uint32_t g = 0; g < G; g++)
            std::memset(out + g * surf, 0xa5, size_t(lines) * 16);
        return {};
    }
    if (argb)
        return "unexpected ARGB_IN " + std::to_string(argb);
    if (!data_reuse)
        return "feature-mode data load (scatters pixels on RV1106; load with an image-mode task)";

    const uint32_t W = FIELD(r.v, CNA_DATA_SIZE0, DATAIN_WIDTH), H = FIELD(r.v, CNA_DATA_SIZE0, DATAIN_HEIGHT);
    const uint32_t C = FIELD(r.v, CNA_DATA_SIZE1, DATAIN_CHANNEL);
    const uint32_t KW = FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_WIDTH), KH = FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_HEIGHT);
    if (!W || !H || (i16 ? (!C || C % 16) : (C != 16 && (!C || C % 32))))
        return "grouped input must have 16 or a multiple of 32 int8 channels, or a multiple of 16 int16 channels";
    if (FIELD(r.v, CNA_FC_DATA_SIZE1, DMA_CHANNEL) != C)
        return "FC_DATA_SIZE1 channels differ from DATA_SIZE1";
    const uint32_t w_bytes = r.at(REG_CNA_WEIGHT_SIZE0);
    if (!KW || !KH || r.at(REG_CNA_WEIGHT_SIZE1) != KW * KH * C * es || w_bytes != KW * KH * C * es * Co)
        return "WEIGHT_SIZE0/1 disagree with the kernel shape";
    if (w_bytes > uint64_t(base / bank) * bank)
        return "weights and data share a CBUF bank (the CSC reads collide)";
    if (!weight_reuse) {
        const uint32_t w_addr = r.at(REG_CNA_DCOMP_ADDR0);
        const uint8_t *wt = dma.map(w_addr, w_bytes, false);
        if (!wt)
            return "weight DMA [" + hex(w_addr) + ", +" + hex(w_bytes) + ") outside the job's buffers";
        std::memcpy(cbuf.data(), wt, w_bytes);
        if (counters)
            counters->weight_read += w_bytes;
    }
    // Channels per plane position (32 bytes; 16 bytes for 16 int8 channels).
    const uint32_t c2 = i16 ? 16 : C == 16 ? 16 : 32;
    const uint64_t row = uint64_t(r.at(kCscRowStride) >> 16) * 32;
    const uint64_t plane = uint64_t(r.at(REG_CNA_CBUF_CON1) >> 16) * 32;
    if (row < uint64_t(W) * c2 * es || (C > c2 && plane < H * row))
        return "CSC row/plane stride smaller than the data";
    if (base + uint64_t(C / c2 - 1) * plane + H * row > cbuf_size)
        return "input data past the end of the CBUF";
    const uint32_t sx = FIELD(r.v, CNA_CONV_CON3, CONV_X_STRIDE), sy = FIELD(r.v, CNA_CONV_CON3, CONV_Y_STRIDE);
    if (!sx || !sy)
        return "zero stride";
    const int pad_left = int(FIELD(r.v, CNA_PAD_CON0, PAD_LEFT)), pad_top = int(FIELD(r.v, CNA_PAD_CON0, PAD_TOP));
    const int32_t pad_value = i16 ? int16_t(r.at(REG_CNA_PAD_CON1) & 0xffff) : int8_t(r.at(REG_CNA_PAD_CON1) & 0xff);
    const int32_t ow = int16_t(r.at(REG_DPU_BS_OW_OP) & 0xffff);
    // A bypassed BS stage adds no bias and does no ReLU.
    const bool bs_on = !(r.at(REG_DPU_BS_CFG) & DPU_BS_CFG_BS_BYPASS__MASK);
    const bool relu = bs_on && !(r.at(REG_DPU_BS_CFG) & DPU_BS_CFG_BS_RELU_BYPASS__MASK);
    const uint32_t scale = FIELD(r.v, DPU_OUT_CVT_SCALE, OUT_CVT_SCALE);
    const uint32_t shift = FIELD(r.v, DPU_OUT_CVT_SHIFT, OUT_CVT_SHIFT);
    const int32_t offset = int32_t(r.at(REG_DPU_OUT_CVT_OFFSET));
    const uint32_t trunc = FIELD(r.v, CORE_CLIP_TRUNCATE, CLIP_TRUNCATE);
    const uint8_t *data = cbuf.data() + base;
    auto elem = [&](const uint8_t *p) -> int32_t {
        return i16 ? int32_t(int16_t(uint16_t(p[0] | p[1] << 8))) : int32_t(int8_t(p[0]));
    };
    auto x_at = [&](int y, int x, uint32_t ic) -> int32_t {
        if (y < 0 || x < 0 || y >= int(H) || x >= int(W))
            return pad_value;
        return elem(data + (ic / c2) * plane + uint64_t(y) * row + (uint64_t(x) * c2 + ic % c2) * es);
    };
    // Weights: [group][plane][ky][kx][16 kernels][channels] (32 int8 or 16
    // int16 channels per plane).
    const uint32_t pc = i16 ? 16 : soc.weight_channel_group;
    auto w_at = [&](uint32_t k, uint32_t ky, uint32_t kx, uint32_t ic) -> int32_t {
        const uint32_t c1 = ic / pc, cin = std::min(pc, C - c1 * pc);
        return elem(cbuf.data() + (uint64_t(k / 16) * 16 * KH * KW * C + uint64_t(c1) * 16 * KH * KW * pc +
                                   (uint64_t(ky * KW + kx) * 16 + k % 16) * cin + ic % pc) * es);
    };
    for (uint32_t g = 0; g < G; g++)
        for (uint32_t p = 0; p < Wo * Ho; p++)
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t oy = p / Wo, ox = p % Wo, k = 16 * g + 4 * j;
                int64_t acc = 0;
                for (uint32_t ky = 0; ky < KH; ky++)
                    for (uint32_t kx = 0; kx < KW; kx++) {
                        const int y = int(oy * sy + ky) - pad_top, x = int(ox * sx + kx) - pad_left;
                        for (uint32_t ic = 0; ic < C; ic++)
                            acc += int64_t(x_at(y, x, ic)) * (w_at(k, ky, kx, ic) + ow);
                    }
                // The DPU sees 16 channels per line: channel 16g + 4 (p % 4) + j.
                int32_t bias = 0;
                if (bs_on)
                    std::memcpy(&bias, bs + 4 * (16 * g + 4 * (p % 4) + j), 4);
                int64_t v = rknpu_ref::round_shift(acc, trunc, o.truncate_round) + bias;
                if (relu && v < 0)
                    v = 0;
                int64_t q = rknpu_ref::round_shift(v * int64_t(scale), shift, o.round) + offset;
                if (out_prec == 1) {   // low byte of the value saturated to int16
                    q = std::min<int64_t>(std::max<int64_t>(q, -32768), 32767);
                    out[g * surf + uint64_t(p) * 4 + j] = uint8_t(q & 0xff);
                    continue;
                }
                q = std::min<int64_t>(std::max<int64_t>(q, -128), 127);
                out[g * surf + uint64_t(p) * 4 + j] = uint8_t(int8_t(q));
            }
    return {};
}

}  // namespace

std::string emulate_task(const uint64_t *cmds, uint32_t count, DmaSpace &dma, const EmuOptions &o,
                         EmuCounters *counters, std::vector<uint8_t> *cbuf)
{
    std::string err = check_regcmd(cmds, count, nullptr);
    if (!err.empty())
        return err;
    Regs r;
    for (uint32_t i = 0; i + 4 < count; i++)
        r.v[uint32_t(cmds[i] & 0xffff)] = value_of(cmds[i]);
    for (uint32_t reg : kRequired)
        if (!r.v.count(reg))
            return std::string("register not programmed: ") + rknpu_reg_name(reg);
    if (o.soc.rv1106_grouped) {
        std::vector<uint8_t> none;
        return emulate_grouped(r, dma, o, counters, cbuf ? *cbuf : none);
    }

    const SocParams &soc = o.soc;
    const uint32_t c2 = soc.feature_atomic;
    const bool dw = FIELD(r.v, CORE_MISC_CFG, DW_EN) != 0;
    const uint32_t mode = dw ? 3 : 0;
    if (FIELD(r.v, CNA_CONV_CON1, CONV_MODE) != mode || FIELD(r.v, DPU_FEATURE_MODE_CFG, CONV_MODE) != mode ||
        FIELD(r.v, DPU_RDMA_RDMA_FEATURE_MODE_CFG, CONV_MODE) != mode)
        return "CNA/CORE/DPU disagree on depthwise mode";

    const uint32_t W = FIELD(r.v, CNA_DATA_SIZE0, DATAIN_WIDTH), H = FIELD(r.v, CNA_DATA_SIZE0, DATAIN_HEIGHT);
    const uint32_t C = FIELD(r.v, CNA_DATA_SIZE1, DATAIN_CHANNEL);
    const uint32_t C_real = FIELD(r.v, CNA_DATA_SIZE1, DATAIN_CHANNEL_REAL) + 1;
    const uint32_t Wo = FIELD(r.v, CORE_DATAOUT_SIZE_0, DATAOUT_WIDTH) + 1;
    const uint32_t Ho = FIELD(r.v, CORE_DATAOUT_SIZE_0, DATAOUT_HEIGHT) + 1;
    const uint32_t Co = FIELD(r.v, CORE_DATAOUT_SIZE_1, DATAOUT_CHANNEL) + 1;
    const uint32_t Co_real = FIELD(r.v, DPU_DATA_CUBE_CHANNEL, ORIG_CHANNEL) + 1;
    if (!W || !H || !C || C % c2 || C_real > C)
        return "bad input cube";
    if (FIELD(r.v, CNA_FC_DATA_SIZE1, DMA_CHANNEL) != C || FIELD(r.v, CNA_FC_DATA_SIZE0, DMA_HEIGHT) != H ||
        FIELD(r.v, CNA_FC_DATA_SIZE0, DMA_WIDTH) != W)
        return "CNA DMA size differs from the input cube";
    if (FIELD(r.v, DPU_DATA_CUBE_WIDTH, WIDTH) + 1 != Wo || FIELD(r.v, DPU_DATA_CUBE_HEIGHT, HEIGHT) + 1 != Ho ||
        FIELD(r.v, DPU_DATA_CUBE_CHANNEL, CHANNEL) + 1 != Co ||
        FIELD(r.v, DPU_WDMA_SIZE_0, CHANNEL_WDMA) + 1 != Co ||
        FIELD(r.v, DPU_WDMA_SIZE_1, WIDTH_WDMA) + 1 != Wo || FIELD(r.v, DPU_WDMA_SIZE_1, HEIGHT_WDMA) + 1 != Ho ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_WIDTH, WIDTH) + 1 != Wo ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_HEIGHT, HEIGHT) + 1 != Ho ||
        FIELD(r.v, DPU_RDMA_RDMA_DATA_CUBE_CHANNEL, CHANNEL) + 1 != Co ||
        FIELD(r.v, CNA_DATA_SIZE2, DATAOUT_WIDTH) != Wo ||
        FIELD(r.v, CNA_DATA_SIZE3, DATAOUT_ATOMICS) != Wo * Ho)
        return "CORE/DPU/WDMA/RDMA disagree on the output cube";
    if (Co_real > Co || (dw && Co_real != C_real))
        return "bad output channels";

    const uint32_t KW = FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_WIDTH), KH = FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_HEIGHT);
    const uint32_t K = FIELD(r.v, CNA_WEIGHT_SIZE2, WEIGHT_KERNELS);
    const uint32_t w_bytes = r.at(REG_CNA_WEIGHT_SIZE0), w_per_kernel = r.at(REG_CNA_WEIGHT_SIZE1);
    if (!KW || !KH || !K || (dw && K != 1) || (!dw && K < Co_real))
        return "bad kernel shape";
    if (w_per_kernel != KW * KH * C || w_bytes != w_per_kernel * K)
        return "WEIGHT_SIZE0/1 disagree with the kernel shape";
    const uint32_t sx = FIELD(r.v, CNA_CONV_CON3, CONV_X_STRIDE), sy = FIELD(r.v, CNA_CONV_CON3, CONV_Y_STRIDE);
    if (!sx || !sy)
        return "zero stride";
    const int pad_left = int(FIELD(r.v, CNA_PAD_CON0, PAD_LEFT)), pad_top = int(FIELD(r.v, CNA_PAD_CON0, PAD_TOP));
    if (int64_t(Wo - 1) * sx >= int64_t(W) + pad_left + KW || int64_t(Ho - 1) * sy >= int64_t(H) + pad_top + KH)
        return "output cube reads past the padded input";
    const int8_t pad_value = int8_t(r.at(REG_CNA_PAD_CON1) & 0xff);

    // Stride units as read from Mesa's encoding (not confirmed by a TRM):
    // input LINE_STRIDE counts 4 bytes (W*16/4); input SURF_STRIDE + LINE_STRIDE
    // is the surface in 16-byte atoms (Mesa programs W*(H-4) and 4*W);
    // DST_SURF_STRIDE is the output surface in atoms (W*H).
    const uint32_t line_reg = FIELD(r.v, CNA_DMA_CON1, LINE_STRIDE);
    const int32_t surf_reg = sext(FIELD(r.v, CNA_DMA_CON2, SURF_STRIDE), 28);
    const int64_t line = int64_t(line_reg) * 4, surf = (int64_t(surf_reg) + line_reg) * c2;
    if (line < int64_t(W) * c2 || surf < int64_t(H) * line)
        return "input strides smaller than the cube (line " + std::to_string(line) + ", surface " +
               std::to_string(surf) + ")";
    const uint64_t out_surf = uint64_t(FIELD(r.v, DPU_DST_SURF_STRIDE, DST_SURF_STRIDE)) * c2;
    if (out_surf < uint64_t(Wo) * Ho * c2)
        return "output surface stride smaller than the cube";

    const uint32_t in_addr = r.at(REG_CNA_FEATURE_DATA_ADDR), w_addr = r.at(REG_CNA_DCOMP_ADDR0);
    const uint32_t b_addr = r.at(REG_DPU_RDMA_RDMA_BS_BASE_ADDR), out_addr = r.at(REG_DPU_DST_BASE_ADDR);
    const uint64_t in_len = uint64_t(C / c2 - 1) * surf + uint64_t(H) * line;
    const uint32_t out_c1 = (Co + c2 - 1) / c2;
    const uint64_t out_len = uint64_t(out_c1 - 1) * out_surf + uint64_t(Wo) * Ho * c2;
    uint8_t *in = dma.map(in_addr, in_len, false);
    uint8_t *wt = dma.map(w_addr, w_bytes, false);
    uint8_t *bs = dma.map(b_addr, uint64_t(Co) * 4, false);
    uint8_t *out = dma.map(out_addr, out_len, true);
    if (!in)
        return "input DMA [" + hex(in_addr) + ", +" + hex(in_len) + ") outside the job's buffers";
    if (!wt)
        return "weight DMA [" + hex(w_addr) + ", +" + hex(w_bytes) + ") outside the job's buffers";
    if (!bs)
        return "bias DMA [" + hex(b_addr) + ", +" + hex(uint64_t(Co) * 4) + ") outside the job's buffers";
    if (!out)
        return "output DMA [" + hex(out_addr) + ", +" + hex(out_len) + ") outside the job's output buffers";
    if (counters) {
        counters->data_read += uint64_t(C / c2) * H * line + uint64_t(Co) * 4;
        counters->weight_read += w_bytes;
        counters->data_write += out_len;
    }

    const int32_t ow = int16_t(r.at(REG_DPU_BS_OW_OP) & 0xffff);
    // A bypassed BS stage adds no bias and does no ReLU.
    const bool bs_on = !(r.at(REG_DPU_BS_CFG) & DPU_BS_CFG_BS_BYPASS__MASK);
    const bool relu = bs_on && !(r.at(REG_DPU_BS_CFG) & DPU_BS_CFG_BS_RELU_BYPASS__MASK);
    const uint32_t scale = FIELD(r.v, DPU_OUT_CVT_SCALE, OUT_CVT_SCALE);
    const uint32_t shift = FIELD(r.v, DPU_OUT_CVT_SHIFT, OUT_CVT_SHIFT);
    const int32_t offset = int32_t(r.at(REG_DPU_OUT_CVT_OFFSET));
    const uint32_t trunc = FIELD(r.v, CORE_CLIP_TRUNCATE, CLIP_TRUNCATE);

    // Packed weight offset, derived from the group structure rather than
    // from the packing loop.
    const uint32_t wa = soc.weight_atomic;
    const uint32_t group = dw ? soc.depthwise_align : soc.weight_channel_group;
    auto w_off = [&](uint32_t k, uint32_t ky, uint32_t kx, uint32_t ic) -> uint64_t {
        const uint32_t k1 = k / wa, k2 = k % wa, kin = std::min(wa, K - k1 * wa);
        const uint32_t c1 = ic / group, cg2 = ic % group, cin = std::min(group, C - c1 * group);
        return uint64_t(k1) * wa * KH * KW * C + uint64_t(c1) * kin * KH * KW * group +
               (uint64_t(ky * KW + kx) * kin + k2) * cin + cg2;
    };
    auto x_at = [&](int y, int x, uint32_t ic) -> int32_t {
        if (y < 0 || x < 0 || y >= int(H) || x >= int(W))
            return pad_value;
        return int8_t(in[(ic / c2) * surf + y * line + int64_t(x) * c2 + ic % c2]);
    };

    for (uint32_t oy = 0; oy < Ho; oy++)
        for (uint32_t ox = 0; ox < Wo; ox++)
            for (uint32_t oc = 0; oc < Co_real; oc++) {
                int64_t acc = 0;
                for (uint32_t ky = 0; ky < KH; ky++)
                    for (uint32_t kx = 0; kx < KW; kx++) {
                        const int y = int(oy * sy + ky) - pad_top, x = int(ox * sx + kx) - pad_left;
                        if (dw) {
                            acc += int64_t(x_at(y, x, oc)) * (int8_t(wt[w_off(0, ky, kx, oc)]) + ow);
                            continue;
                        }
                        for (uint32_t ic = 0; ic < C; ic++)
                            acc += int64_t(x_at(y, x, ic)) * (int8_t(wt[w_off(oc, ky, kx, ic)]) + ow);
                    }
                int32_t bias = 0;
                if (bs_on)
                    std::memcpy(&bias, bs + 4 * oc, 4);
                int64_t v = rknpu_ref::round_shift(acc, trunc, o.truncate_round) + bias;
                if (relu && v < 0)
                    v = 0;
                int64_t q = rknpu_ref::round_shift(v * int64_t(scale), shift, o.round) + offset;
                q = std::min<int64_t>(std::max<int64_t>(q, -128), 127);
                out[(oc / c2) * out_surf + (uint64_t(oy) * Wo + ox) * c2 + oc % c2] = uint8_t(int8_t(q));
            }
    return {};
}

// ---------------------------------------------------------------- device

EmuDevice::EmuDevice(const EmuOptions &o) : opt_(o), next_dma_(o.dma_base)
{
    info_.hw_version = 0xe3ad;   // made up: emulator
    info_.uapi_version = 1;
    info_.pc_task_number_bits = o.soc.pc_task_number_bits;
    info_.pc_data_amount_scale = o.soc.pc_data_amount_scale;
    info_.regcmd_align = 16;
    info_.max_bo_size = 64ull << 20;
}

EmuDevice::~EmuDevice() = default;


int EmuDevice::reject(int rc, const std::string &why)
{
    error_ = why;
    return rc;
}

int EmuDevice::create_bo(uint64_t size, Bo &bo)
{
    if (!size || size > info_.max_bo_size)
        return reject(-EINVAL, "create_bo: bad size");
    const uint64_t rounded = (size + 4095) & ~uint64_t(4095);
    if (next_dma_ + rounded > 0xffffffffull)
        return reject(-ENOMEM, "create_bo: out of 32-bit space");
    void *p = std::aligned_alloc(4096, size_t(rounded));
    if (!p)
        return -ENOMEM;
    std::memset(p, 0, size_t(rounded));
    std::shared_ptr<uint8_t> mem(static_cast<uint8_t *>(p), [](uint8_t *q) { std::free(q); });
    bo.handle = next_handle_++;
    bo.dma = next_dma_;
    bo.size = rounded;
    bo.map = static_cast<uint8_t *>(p);
    next_dma_ += rounded + 0x10000;   // gap: a footprint overrun hits no buffer
    bos_[bo.handle] = bo;
    mem_[bo.handle] = std::move(mem);
    return 0;
}

std::shared_ptr<uint8_t> EmuDevice::memory(uint32_t handle) const
{
    const auto it = mem_.find(handle);
    return it == mem_.end() ? nullptr : it->second;
}

int EmuDevice::import_bo(const Bo &src, std::shared_ptr<uint8_t> mem, Bo &bo)
{
    if (!mem || mem.get() != src.map)
        return reject(-EINVAL, "import_bo: no memory");
    bo = src;
    bo.handle = next_handle_++;
    bos_[bo.handle] = bo;
    mem_[bo.handle] = std::move(mem);
    return 0;
}

void EmuDevice::destroy_bo(Bo &bo)
{
    bos_.erase(bo.handle);
    mem_.erase(bo.handle);   // freed with its last handle
    bo = Bo{};
}

bool EmuDevice::lookup(uint32_t handle, Bo &bo) const
{
    const auto it = bos_.find(handle);
    if (it == bos_.end())
        return false;
    bo = it->second;
    return true;
}

int EmuDevice::prep_bo(const Bo &bo, uint64_t)
{
    return bos_.count(bo.handle) ? 0 : reject(-ENOENT, "prep_bo: bad handle");
}

int EmuDevice::fini_bo(const Bo &bo)
{
    return bos_.count(bo.handle) ? 0 : reject(-ENOENT, "fini_bo: bad handle");
}

uint8_t *EmuDevice::map(uint64_t addr, uint64_t len, bool write)
{
    auto inside = [&](uint32_t handle) -> uint8_t * {
        const auto it = bos_.find(handle);
        if (it == bos_.end())
            return nullptr;
        const Bo &b = it->second;
        if (addr >= b.dma && len <= b.size && addr - b.dma <= b.size - len)
            return b.map + (addr - b.dma);
        return nullptr;
    };
    if (!job_) {
        for (auto &kv : bos_)
            if (uint8_t *p = inside(kv.first))
                return p;
        return nullptr;
    }
    for (uint32_t k = 0; k < job_->out_count; k++)
        if (uint8_t *p = inside(job_->out_handles[k]))
            return p;
    if (!write)
        for (uint32_t k = 0; k < job_->in_count; k++)
            if (uint8_t *p = inside(job_->in_handles[k]))
                return p;
    return nullptr;
}

int EmuDevice::submit(const Job *jobs, uint32_t count, uint64_t, SubmitStats &st)
{
    st = SubmitStats{};
    error_.clear();
    last_regcmds_.clear();
    submits_++;
    const uint32_t scale = info_.pc_data_amount_scale;
    if (!count || count > 64)
        return reject(-EINVAL, "job count");
    // Driver-side checks first, for every job.
    for (uint32_t j = 0; j < count; j++) {
        const Job &job = jobs[j];
        if (!job.task_count || job.task_count > 4096 || job.in_count > 256 || job.out_count > 256)
            return reject(-EINVAL, "job sizes");
        if (job.task_count > (1ull << info_.pc_task_number_bits) - 1)
            return reject(-EINVAL, "more tasks than TASK_CON counts");
        for (uint32_t k = 0; k < job.in_count + job.out_count; k++) {
            const uint32_t h = k < job.in_count ? job.in_handles[k] : job.out_handles[k - job.in_count];
            if (!bos_.count(h))
                return reject(-ENOENT, "job names an unknown buffer");
        }
        for (uint32_t t = 0; t < job.task_count; t++) {
            const Task &task = job.tasks[t];
            Bo b;
            if (!lookup(task.regcmd_handle, b))
                return reject(-ENOENT, "task regcmd handle");
            const uint64_t fetch = rkpu::fetch_bytes(task.regcmd_count, scale);
            if (task.regcmd_offset % 16 || !task.regcmd_count || task.regcmd_offset > b.size ||
                fetch > b.size - task.regcmd_offset)
                return reject(-EINVAL, "task regcmd range");
            if (fetch / 8 / scale - 1 > 0xffff)
                return reject(-EINVAL, "PC_DATA_AMOUNT overflow");
            if (!task.int_mask || task.int_mask > 0x1ffff)
                return reject(-EINVAL, "int_mask");
        }
    }
    for (uint32_t j = 0; j < count; j++) {
        const Job &job = jobs[j];
        EmuCounters ctr;   // the driver clears the counters before each job
        // The CBUF keeps whatever the last job left; a model must load what
        // it reads, so start each job from junk.
        cbuf_.assign(size_t(opt_.soc.cbuf_banks) * opt_.soc.cbuf_bank_size, 0x5a);
        uint32_t done = 0;
        for (uint32_t t = 0; t < job.task_count; t++) {
            const Task &task = job.tasks[t];
            Bo b;
            lookup(task.regcmd_handle, b);
            const uint64_t *cmds = reinterpret_cast<const uint64_t *>(b.map + task.regcmd_offset);
            last_regcmds_.emplace_back(cmds, cmds + task.regcmd_count);
            const std::string what = "job " + std::to_string(j) + " task " + std::to_string(t) + ": ";
            // Without the operation enable no block starts: no interrupt.
            const uint64_t last = cmds[task.regcmd_count - 1];
            if ((last >> 48) != 0x81 || (last & 0xffff) != REG_PC_OPERATION_ENABLE) {
                st.debug_valid = true;
                st.int_raw_status = 0;
                st.task_status = 0;
                st.dma_data_read = uint32_t(ctr.data_read / 16);
                st.dma_weight_read = uint32_t(ctr.weight_read / 16);
                st.dma_data_write = uint32_t(ctr.data_write / 16);
                return reject(-ETIMEDOUT, what + "no operation enable, the NPU never signals completion");
            }
            // Commands fetched to fill the last beat must be harmless.
            const uint64_t fetched = rkpu::fetch_bytes(task.regcmd_count, scale) / 8;
            for (uint64_t k = task.regcmd_count; k < fetched; k++)
                if (cmds[k])
                    return reject(-EIO, what + "non-zero command in the beat padding");
            TailInfo tail;
            std::string e = check_regcmd(cmds, task.regcmd_count, &tail);
            if (!e.empty())
                return reject(-EIO, what + e);
            if (tail.next_address) {
                if (t + 1 >= job.task_count)
                    return reject(-EIO, what + "last task chains to another regcmd");
                const Task &next = job.tasks[t + 1];
                Bo nb;
                lookup(next.regcmd_handle, nb);
                if (tail.next_address != nb.dma + next.regcmd_offset)
                    return reject(-EIO, what + "PC_BASE_ADDRESS does not point at the next task");
                if (tail.next_amount != chain_amount(next.regcmd_count, opt_.soc))
                    return reject(-EIO, what + "PC_REGISTER_AMOUNTS does not match the next task");
            } else if (tail.next_amount) {
                return reject(-EIO, what + "amount without a next address");
            }
            ctr.data_read += rkpu::fetch_bytes(task.regcmd_count, scale);   // the PC's regcmd fetch
            job_ = &job;
            e = emulate_task(cmds, task.regcmd_count, *this, opt_, &ctr, &cbuf_);
            job_ = nullptr;
            if (!e.empty())
                return reject(-EIO, what + e);
            st.completed_tasks++;
            done++;
            st.int_raw_status = task.int_mask;
            st.task_status = done & ((1u << info_.pc_task_number_bits) - 1);
        }
        st.completed_jobs++;
        st.debug_valid = true;
        st.dma_data_read = uint32_t(ctr.data_read / 16);   // 16-byte units, as RV1106 counts
        st.dma_weight_read = uint32_t(ctr.weight_read / 16);
        st.dma_data_write = uint32_t(ctr.data_write / 16);
    }
    st.hw_time_ns = 1000ull * st.completed_tasks;
    return 0;
}

}  // namespace rknpu
