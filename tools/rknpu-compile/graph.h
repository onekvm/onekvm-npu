// SPDX-License-Identifier: MIT
// Quantised model graph: what the front ends (TFLite) produce and what the
// rknpu graph compiler and the CPU reference consume.
//
// Tensors are batch 1. Activations are NHWC ([1, H, W, C]) or 2-D ([1, C],
// fully connected); u8 or i8 with one scale and zero point. Constant
// tensors hold their bytes: conv weights OHWI, depthwise 1HWC (multiplier
// 1), fully connected [out, in], biases int32 little-endian.
//
// 16-bit graphs (the ONNX importer): activations are i16 in the 15-bit
// domain of cpu_ops16.h, or f32 [1, 1, R, C] (R row-major vectors of C)
// in the float parts; the graph input is u8 (Normalize) and outputs may
// be f32. Every operator carries its parameters, and the kernels of
// cpu_ops16.h / cpu_opsf.h give the same bits everywhere, so the reference
// and the compiled model agree exactly; graph16.cpp documents each kind.
#ifndef ONEKVM_RKNPU_GRAPH_H
#define ONEKVM_RKNPU_GRAPH_H

#include "cpu_ops16.h"
#include "reference.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rknpu {

enum class GType { U8, I8, I32, I16, F32 };

struct GTensor {
    std::string name;
    std::vector<int> shape;
    GType type = GType::U8;
    rknpu_ref::Quant q;               // per-tensor quantisation
    std::vector<float> channel_scale; // per-channel weights (O4); empty: per-tensor
    std::vector<uint8_t> data;        // constant contents; empty: activation

    bool is_const() const { return !data.empty(); }
    size_t elements() const;
};

enum class GOpKind {
    Conv, DepthwiseConv, FullyConnected, AvgPool, MaxPool, Add, Concat, Reshape, Softmax,
    // 16-bit graphs only
    Normalize, Lut, Mul, GlobalAvgPool, Resize, DepthToSpace, Requant,
    // 16-bit graphs: float and mixed operators (cpu_opsf.h)
    Quantize, LayerNorm, Linear, Attention, Swish, CtcBest,
};

struct GOp {
    GOpKind kind = GOpKind::Conv;
    std::vector<int> in, out;   // tensor indices; conv/fc: {input, weights, bias (-1: none)}
    int stride_h = 1, stride_w = 1;
    int pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;   // explicit (front end resolves SAME)
    int filter_h = 1, filter_w = 1;   // pooling window
    rknpu_ref::Activation act = rknpu_ref::Activation::None;
    int axis = 3;                     // concat (NHWC axis)
    float beta = 1.0f;                // softmax
    // 16-bit graphs
    int32_t clamp_lo = rknpu_ref::kQ16Min, clamp_hi = rknpu_ref::kQ16Max;   // Conv, Add
    uint32_t cvt_scale = 0, cvt_shift = 0;   // Conv: NPU OUT_CVT scale and shift (conv16)
    std::vector<rknpu_ref::Mult16> mult;     // Add: a, b; Mul, GlobalAvgPool, Requant: one
    int factor_h = 1, factor_w = 1;          // Resize: integer factors; DepthToSpace: block (factor_h)
    float eps = 0;                           // LayerNorm
    int heads = 0;                           // Attention
    float scale = 0;                         // Attention: score scale
};

struct Graph {
    std::vector<GTensor> tensors;
    std::vector<GOp> ops;             // topological order
    std::vector<int> inputs, outputs;
};

const char *op_name(GOpKind k);
const char *type_name(GType t);
size_t type_size(GType t);

// Shapes, types, quantisation and order of every op, as the kernels and
// TFLite require them. 0, -EINVAL (inconsistent) or -ENOTSUP (valid but
// not supported); err explains. load_tflite and run_reference call it.
int check_graph(const Graph &g, std::string *err);

// TFLite flatbuffer (schema v3) -> Graph. Supported operators: CONV_2D,
// DEPTHWISE_CONV_2D (multiplier 1), FULLY_CONNECTED, AVERAGE_POOL_2D,
// MAX_POOL_2D, ADD, CONCATENATION, RESHAPE, SQUEEZE (as Reshape), SOFTMAX.
// Returns 0, -EINVAL (malformed) or -ENOTSUP (operator or option not
// supported); err explains.
int load_tflite(const uint8_t *data, size_t size, Graph &g, std::string *err);
int load_tflite_file(const std::string &path, Graph &g, std::string *err);

// Runs the graph with TFLite-exact integer kernels. inputs: one byte vector
// per graph input; values gets one byte vector per tensor (activations
// filled, constants left empty).
int run_reference(const Graph &g, const std::vector<std::vector<uint8_t>> &inputs,
                  std::vector<std::vector<uint8_t>> &values, std::string *err);

// Called for every Conv / DepthwiseConv / FullyConnected op (op = index in
// g.ops) with the op's ConvSpec (conv_spec), input bytes, weight bytes and
// bias (nullptr when none); returns true when it wrote `out` itself, false
// to run the reference kernel.
using ConvHook = std::function<bool(size_t op, const rknpu_ref::ConvSpec &s, const uint8_t *in,
                                    const uint8_t *w, const int32_t *bias, uint8_t *out)>;
int run_reference(const Graph &g, const std::vector<std::vector<uint8_t>> &inputs,
                  std::vector<std::vector<uint8_t>> &values, std::string *err, const ConvHook &hook);

// 16-bit operators (graph16.cpp): whether an op belongs to a 16-bit graph
// (a 16-bit-only kind or an i16 / f32 tensor), its checks (check_graph
// calls them after the index checks) and its reference (run_reference;
// conv16 is the NPU's own result, so no ConvHook is needed).
bool is_op16(const Graph &g, const GOp &op);
int check_op16(const Graph &g, const GOp &op, size_t index, std::string *err);
int run_op16(const Graph &g, const GOp &op, std::vector<std::vector<uint8_t>> &values, std::string *err);

// The Conv16 parameters of a 16-bit Conv/DepthwiseConv op (after check_graph).
rknpu_ref::Conv16 conv16_params(const Graph &g, const GOp &op);

// The ConvSpec of a Conv/DepthwiseConv/FullyConnected op (FC as a 1x1 conv
// on a 1x1 image); false when the op is not one of those.
bool conv_spec(const Graph &g, const GOp &op, rknpu_ref::ConvSpec &s);

}  // namespace rknpu

#endif
