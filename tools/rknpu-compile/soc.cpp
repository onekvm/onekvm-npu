// SPDX-License-Identifier: MIT
#include "soc.h"

#include "rkpu_format.h"

#include <cstdlib>
#include <sstream>

namespace rknpu {

namespace {

struct Param {
    const char *name;
    uint32_t SocParams::*field;
    const char *rk3588;   // evidence on RK3588
    const char *rv1106;   // evidence on RV1106
    const char *what;
    bool optional = false;
};

// Evidence: known = vendor GPL driver config, doc = toolkit2 guide,
// mesa = RK3588 value used by Mesa rocket, probe = measured on the device
// (CBUF contents after a load), guess = not established.
const Param kParams[] = {
    {"pc_data_amount_scale", &SocParams::pc_data_amount_scale, "known", "known",
     "commands per PC data beat (rknpu_drv.c)"},
    {"pc_task_number_bits", &SocParams::pc_task_number_bits, "known", "known",
     "TASK_CON task-number width (rknpu_drv.c)"},
    {"dma_address_bits", &SocParams::dma_address_bits, "known", "known", "NPU DMA address width"},
    {"regcmd_align", &SocParams::regcmd_align, "mesa", "mesa", "regcmd start alignment, bytes"},
    {"pc_chain", &SocParams::pc_chain, "mesa", "guess",
     "write the next task's address and amount into the tail"},
    {"pc_chain_amount_align", &SocParams::pc_chain_amount_align, "mesa", "guess",
     "rounding of the in-stream amount"},
    {"op_enable_mask", &SocParams::op_enable_mask, "mesa", "mesa", "blocks enabled by the final command"},
    {"int_mask", &SocParams::int_mask, "mesa", "mesa", "completion interrupt bits"},
    {"cbuf_banks", &SocParams::cbuf_banks, "mesa", "probe", "convolution buffer banks"},
    {"cbuf_bank_size", &SocParams::cbuf_bank_size, "mesa", "probe", "bytes per CBUF bank"},
    {"cbuf_entries_per_bank", &SocParams::cbuf_entries_per_bank, "mesa", "guess", "entries per CBUF bank"},
    {"feature_atomic", &SocParams::feature_atomic, "mesa", "guess", "channels per feature atom (C2)"},
    {"weight_atomic", &SocParams::weight_atomic, "mesa", "doc",
     "kernels per weight group (RV1106 output alignment 16)"},
    {"weight_channel_group", &SocParams::weight_channel_group, "mesa", "doc",
     "input channels per weight group (input alignment 32)"},
    {"output_align", &SocParams::output_align, "doc", "doc", "conv output channel alignment"},
    {"depthwise_align", &SocParams::depthwise_align, "doc", "doc", "depthwise channel alignment"},
    {"atomic_k", &SocParams::atomic_k, "mesa", "guess", "bytes per pixel in a feature line"},
    {"split_input_banks", &SocParams::split_input_banks, "mesa", "guess",
     "input banks when weights do not fit"},
    {"weights_extra_bank", &SocParams::weights_extra_bank, "mesa", "guess", "extra weight bank"},
    {"feature_grains_base", &SocParams::feature_grains_base, "mesa", "guess",
     "FEATURE_GRAINS = base + stride_y + 1"},
    {"data_burst_len", &SocParams::data_burst_len, "mesa", "guess", "CNA/DPU DMA burst length"},
    {"dma_beat_size", &SocParams::dma_beat_size, "mesa", "probe",
     "CNA DMA_CON0 feature and weight beat size, log2 bytes"},
    {"acc_bits", &SocParams::acc_bits, "guess", "guess", "accumulator width before CLIP_TRUNCATE"},
    {"mesa_shape_quirks", &SocParams::mesa_shape_quirks, "mesa", "guess", "Mesa per-shape fixes"},
    {"requant_nearest", &SocParams::requant_nearest, "mesa", "guess",
     "0: Mesa OUT_CVT_SCALE (+1), 1: nearest"},
    {"bo_tail_slack", &SocParams::bo_tail_slack, "guess", "guess", "spare bytes after DMA footprints"},
    {"bs_ow_size_e", &SocParams::bs_ow_size_e, "mesa", "guess",
     "BS_OW_CFG SIZE_E (4294967295 = channel alignment / 16 - 1)"},
    {"bs_ow_od_bypass", &SocParams::bs_ow_od_bypass, "mesa", "guess", "BS_OW_CFG OD_BYPASS"},
    {"dpu_output_mode", &SocParams::dpu_output_mode, "mesa", "guess", "DPU FEATURE_MODE_CFG OUTPUT_MODE"},
    {"dpu_pingpong", &SocParams::dpu_pingpong, "mesa", "guess", "DPU/DPU_RDMA S_POINTER ping-pong"},
    {"mesa_undocumented", &SocParams::mesa_undocumented, "mesa", "guess",
     "write 0 to CORE 0x3030 and DPU 0x40c4"},
    {"cna_core_pointer", &SocParams::cna_core_pointer, "guess", "guess",
     "program CNA/CORE S_POINTER with the DPU ping-pong setting"},
    {"bs_from_rdma", &SocParams::bs_from_rdma, "mesa", "mesa",
     "1: BS adds the DPU_RDMA bias, 0: bypass BS (changes results)"},
    {"dpu_surface_add", &SocParams::dpu_surface_add, "mesa", "guess", "override DPU SURF_ADD"},
    {"dpu_data_format", &SocParams::dpu_data_format, "mesa", "guess", "DPU DATA_FORMAT word"},
    {"dpu_wdma_size_c", &SocParams::dpu_wdma_size_c, "mesa", "guess", "DPU SIZE_C_WDMA"},
    {"bs_alu_algo", &SocParams::bs_alu_algo, "mesa", "guess", "BS ALU_ALGO encoding"},
    {"bs_mul_bypass", &SocParams::bs_mul_bypass, "mesa", "guess", "BS MUL_BYPASS"},
    {"bs_alu_operand", &SocParams::bs_alu_operand, "mesa", "guess", "BS ALU immediate operand"},
    {"brdma_cube_channel", &SocParams::brdma_cube_channel, "mesa", "guess", "RDMA cube CHANNEL override (encoded)"},
    {"dpu_rdma_burst", &SocParams::dpu_rdma_burst, "mesa", "guess", "DPU RDMA burst override"},
    {"dpu_rdma_comb_use", &SocParams::dpu_rdma_comb_use, "mesa", "guess", "DPU RDMA COMB_USE override"},
    {"brdma_data_use", &SocParams::brdma_data_use, "mesa", "guess", "BRDMA_DATA_USE field"},
    {"bs_inline_zero", &SocParams::bs_inline_zero, "guess", "guess",
     "enable BS with zero immediate addend when bs_from_rdma=0"},
    {"dpu_out_cvt_scale", &SocParams::dpu_out_cvt_scale, "mesa", "guess", "override DPU OUT_CVT_SCALE"},
    {"cna_output_atomics", &SocParams::cna_output_atomics, "mesa", "guess", "override CNA DATAOUT_ATOMICS"},
    {"cna_input_line_stride", &SocParams::cna_input_line_stride, "mesa", "guess", "override CNA LINE_STRIDE"},
    {"cna_input_surface_stride", &SocParams::cna_input_surface_stride, "mesa", "guess", "override CNA SURF_STRIDE"},
    {"cna_cvt_control", &SocParams::cna_cvt_control, "guess", "guess", "CNA CVT_CON0 word override", true},
    {"cna_cvt_coeff", &SocParams::cna_cvt_coeff, "guess", "guess", "common CNA CVT_CON1..4 word override", true},
    {"input_tail_fill", &SocParams::input_tail_fill, "guess", "guess", "raw byte for input BO tail", true},
    {"weight_tail_fill", &SocParams::weight_tail_fill, "guess", "guess", "raw byte for weights BO tail", true},
    {"output_bo_extra", &SocParams::output_bo_extra, "guess", "guess", "debug bytes after the output tensor", true},
    {"dpu_rdma_pointer", &SocParams::dpu_rdma_pointer, "guess", "guess", "RDMA S_POINTER word override", true},
    {"dpu_rdma_format_bits", &SocParams::dpu_rdma_format_bits, "guess", "guess", "RDMA flying and precision field bits", true},
    {"dpu_rdma_explicit_enable", &SocParams::dpu_rdma_explicit_enable, "guess", "guess", "write RDMA OP_EN before the PC tail", true},
    {"dpu_dst_surf_stride", &SocParams::dpu_dst_surf_stride, "guess", "guess", "override DPU DST_SURF_STRIDE field, before bit shift", true},
    {"dpu_surf_len", &SocParams::dpu_surf_len, "guess", "guess", "DPU FEATURE_MODE_CFG SURF_LEN field", true},
    {"cna_data_entries", &SocParams::cna_data_entries, "guess", "guess", "override CNA DATA_ENTRIES", true},
    {"bs_alu_bypass", &SocParams::bs_alu_bypass, "guess", "guess", "BS_CFG ALU_BYPASS bit", true},
    {"bs_mul_cfg", &SocParams::bs_mul_cfg, "guess", "guess", "BS_MUL_CFG word", true},
    {"cna_clk_gate", &SocParams::cna_clk_gate, "guess", "guess",
     "disable the CSC and CBUF clock gates (CNA_CLK_GATE)"},
    {"cbuf_data_base_reg", &SocParams::cbuf_data_base_reg, "n/a", "probe",
     "write the CBUF data base (CNA 0x1048) above the weight banks"},
    {"rv1106_cna_words", &SocParams::rv1106_cna_words, "n/a", "probe",
     "reset the RV1106-only CNA words in every task"},
    {"rv1106_grouped", &SocParams::rv1106_grouped, "n/a", "probe",
     "image-mode loads, 4 kernels per 16-kernel group, C2 = 4 output"},
    {"load_rows", &SocParams::load_rows, "n/a", "probe", "32-byte rows per image-mode load task"},
    {"grouped_lead_groups", &SocParams::grouped_lead_groups, "n/a", "probe",
     "zero kernel groups in front of every grouped compute task"},
    {"weight_task_bytes", &SocParams::weight_task_bytes, "n/a", "probe",
     "most weight bytes one task loads (0: weight banks)"},
    {"grouped_weight_preload", &SocParams::grouped_weight_preload, "n/a", "probe",
     "weight load before each compute task: 1 small task, 2 whole task twice"},
    {"input_border", &SocParams::input_border, "n/a", "probe",
     "store the padding border in the input tensor (grouped path)"},
    {"fold_bias", &SocParams::fold_bias, "n/a", "probe",
     "bias and zero points through extra input channels, BS bypassed (grouped path)"},
};

}  // namespace

SocParams soc_rk3588()
{
    SocParams p;
    p.name = "rk3588";
    p.soc = rkpu::SOC_RK3588;
    return p;
}

SocParams soc_rv1106()
{
    SocParams p = soc_rk3588();
    p.name = "rv1106";
    p.soc = rkpu::SOC_RV1106;
    p.pc_task_number_bits = 16;
    // toolkit2 02 guide, table 5-1..5-3: RV1106 int8 conv output channels
    // align to 16 and depthwise to 32 (RK3588: 32 and 64).
    p.weight_atomic = 16;
    p.output_align = 16;
    p.depthwise_align = 32;
    // Reset 0 makes the CDMA fetch one byte per beat, so the CBUF gets one
    // byte per 16-byte line; 4 fills whole lines (NPU_CBUF dumps).
    p.dma_beat_size = 4;
    // NPU_CBUF is 256 KiB; data/weight bank separation is 32 KiB (CBUF_CON0
    // reset 0x44 = 4 + 4 banks).
    p.cbuf_banks = 8;
    p.split_input_banks = 4;
    p.cbuf_data_base_reg = 1;
    p.rv1106_cna_words = 1;
    p.rv1106_grouped = 1;
    // A zero lead group per compute task was needed before the weight
    // preload; with grouped_weight_preload = 1 the o2 family passes without.
    p.grouped_lead_groups = 0;
    p.weight_task_bytes = 32768;
    p.grouped_weight_preload = 1;
    p.input_border = 1;
    p.fold_bias = 1;
    return p;
}

bool soc_by_name(const std::string &name, SocParams *p)
{
    if (name == "rv1106")
        *p = soc_rv1106();
    else if (name == "rk3588")
        *p = soc_rk3588();
    else
        return false;
    return true;
}

std::string soc_set(SocParams &p, const std::string &assignment)
{
    const size_t eq = assignment.find('=');
    if (eq == std::string::npos)
        return "expected NAME=VALUE: " + assignment;
    const std::string name = assignment.substr(0, eq), value = assignment.substr(eq + 1);
    const bool is_addr = name.rfind("regaddr:", 0) == 0;
    if (is_addr || name.rfind("reg:", 0) == 0) {
        char *end = nullptr, *vend = nullptr;
        const std::string a = name.substr(is_addr ? 8 : 4);
        const unsigned long long addr = std::strtoull(a.c_str(), &end, 0);
        const unsigned long long v = std::strtoull(value.c_str(), &vend, 0);
        if (a.empty() || *end || addr < 0x1000 || addr > 0xffff || (addr & 3))
            return "bad register address: " + a;
        if (value.empty() || value[0] == '-' || *vend || v > 0xffffffffull)
            return "bad value for " + name + ": " + value;
        if (is_addr)
            p.reg_addr_overrides.emplace_back(uint32_t(addr), uint32_t(v));
        else
            p.reg_overrides.emplace_back(uint32_t(addr), uint32_t(v));
        return {};
    }
    for (const Param &k : kParams) {
        if (name != k.name)
            continue;
        char *end = nullptr;
        // unsigned long is 32 bits on ARM; parse wide so the range check means something.
        const unsigned long long v = std::strtoull(value.c_str(), &end, 0);
        if (value.empty() || value[0] == '-' || *end || v > 0xffffffffull)
            return "bad value for " + name + ": " + value;
        p.*(k.field) = uint32_t(v);
        return {};
    }
    return "unknown SoC parameter: " + name;
}

std::string soc_describe(const SocParams &p)
{
    std::ostringstream o;
    const SocParams defaults;
    const bool rv = p.soc == rkpu::SOC_RV1106;
    for (const Param &k : kParams) {
        if (k.optional && p.*(k.field) == defaults.*(k.field))
            continue;
        o << k.name << '=' << p.*(k.field) << "  [" << (rv ? k.rv1106 : k.rk3588) << "] " << k.what
          << '\n';
    }
    for (const auto &ov : p.reg_overrides)
        o << "reg:0x" << std::hex << ov.first << "=0x" << ov.second << std::dec
          << "  [override] raw register write\n";
    for (const auto &ov : p.reg_addr_overrides)
        o << "regaddr:0x" << std::hex << ov.first << "=0x" << ov.second << std::dec
          << "  [override] output buffer address + offset\n";
    return o.str();
}

std::string soc_unknowns(const SocParams &p)
{
    std::string out;
    const bool rv = p.soc == rkpu::SOC_RV1106;
    for (const Param &k : kParams) {
        const std::string ev = rv ? k.rv1106 : k.rk3588;
        if (ev == "guess" || (rv && ev == "mesa"))
            out += std::string(out.empty() ? "" : " ") + k.name;
    }
    return out;
}

}  // namespace rknpu
