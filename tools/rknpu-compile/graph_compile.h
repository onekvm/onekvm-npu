// SPDX-License-Identifier: MIT
// Graph -> multi-segment .rkpu model. Every convolution the NPU path can map
// becomes one NPU segment (compile_conv); the rest runs as CPU operators.
// Between layers, CPU_CONVERT operators move activations from one
// convolution's output layout to the next one's input layout (border,
// channel map) or to plain NHWC for CPU operators.
#ifndef ONEKVM_RKNPU_GRAPH_COMPILE_H
#define ONEKVM_RKNPU_GRAPH_COMPILE_H

#include "compiler.h"
#include "graph.h"

#include <string>
#include <vector>

namespace rknpu {

struct GraphCompileOptions {
    SocParams soc = soc_rv1106();
    bool npu = true;               // false: every operator on the CPU
    std::vector<int> force_cpu;    // graph op indices kept on the CPU
    bool share_memory = true;      // reuse activation buffers whose lifetimes do not overlap
    // 16-bit 1x1 convs on at most this many input pixels stay on the CPU.
    int cpu16_pixels = 1;
};

struct GraphLayer {
    bool npu = false;
    std::string why;                    // why a convolution stayed on the CPU
    rknpu_ref::NpuRequant requant;
    uint32_t tasks = 0;
    uint64_t weight_bo_bytes = 0;
    uint32_t dma_read = 0, dma_weight = 0, dma_write = 0;
};

struct GraphCompileOutput {
    rkpu::Model model;
    std::vector<GraphLayer> layers;     // one per graph op
    // Graph tensor -> model tensor holding its value after a run (-1:
    // constant or not kept). Without share_memory every activation keeps
    // its value.
    std::vector<int> tensor_map;
    uint64_t device_bytes = 0, host_bytes = 0, weight_bytes = 0;
    uint32_t dma_read = 0, dma_weight = 0, dma_write = 0;   // per run, all NPU segments
    std::string summary;
};

int compile_graph(const Graph &g, const GraphCompileOptions &o, GraphCompileOutput &out, std::string *err);

// What the device must produce byte for byte: the TFLite reference with
// every NPU convolution replaced by the NPU integer model (conv_npu,
// half-even OUT_CVT rounding).
int run_expected(const Graph &g, const GraphCompileOutput &c, const std::vector<std::vector<uint8_t>> &inputs,
                 std::vector<std::vector<uint8_t>> &values, std::string *err);

}  // namespace rknpu

#endif
