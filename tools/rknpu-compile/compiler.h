// SPDX-License-Identifier: MIT
// Single quantised conv2d -> .rkpu model (regcmd templates, packed weights
// and biases, tensor placement, relocations).
#ifndef ONEKVM_RKNPU_COMPILER_H
#define ONEKVM_RKNPU_COMPILER_H

#include "reference.h"
#include "rkpu_format.h"
#include "soc.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rknpu {

// BO indices in compiled single-conv models.
// CBO_OUTPUT_HI: second output pass of 16-bit convolutions (ConvSpec::i16).
enum ConvBo : uint32_t {
    CBO_REGCMD = 0, CBO_WEIGHTS = 1, CBO_BIASES = 2, CBO_INPUT = 3, CBO_OUTPUT = 4, CBO_OUTPUT_HI = 5
};

struct ConvModel {
    std::string name = "conv";
    rknpu_ref::ConvSpec spec;
    std::vector<uint8_t> weights;  // OHWI (conv) or 1HWC (depthwise), spec dtype
    std::vector<int32_t> bias;     // out_c entries; empty = zeros
};

struct TaskInfo {
    unsigned top_slice = 0, bottom_slice = 0;
    unsigned in_h = 0, out_h = 0, out_w = 0;
    unsigned input_banks = 0, weights_banks = 0;
    unsigned regcmd_count = 0;
    uint64_t input_offset = 0, output_offset = 0;
};

struct CompileOutput {
    rkpu::Model model;
    rknpu_ref::NpuRequant requant;
    std::vector<TaskInfo> tasks;
    // Bytes the NPU should move for one run (DMA counter comparison).
    uint64_t input_bytes = 0, weight_bytes = 0, bias_bytes = 0, output_bytes = 0, regcmd_bytes = 0;
    // Expected raw DMA counters of one run in 16-byte units (RV1106 grouped
    // path; 0: no expectation): read = input loads + bias reads + regcmd
    // fetch, weight = weight loads, write = every DPU write.
    uint32_t dma_read = 0, dma_weight = 0, dma_write = 0;
    std::string summary;
};

// 0, -EINVAL (bad spec) or -ENOTSUP (valid conv the generator cannot map
// yet); err explains.
int compile_conv(const ConvModel &m, const SocParams &soc, CompileOutput &out, std::string *err);

// The OUT_CVT scale and shift compile_conv programs for a convolution
// with these scales (no accumulator truncation). 0, -EINVAL or -ENOTSUP.
int conv_requant(float in_scale, float w_scale, float out_scale, const SocParams &soc, uint32_t *scale,
                 uint32_t *shift, std::string *err);

// Weight packing, exposed for tests.
std::vector<uint8_t> pack_weights(const rknpu_ref::ConvSpec &s, const uint8_t *w, const SocParams &soc);

// Human-readable listing of a regcmd buffer.
std::string dump_regcmd(const uint64_t *cmds, size_t count);

// In-stream PC_REGISTER_AMOUNTS value for a task of `count` commands.
uint32_t chain_amount(uint32_t count, const SocParams &soc);

}  // namespace rknpu

#endif
