// SPDX-License-Identifier: MIT
// QDQ ONNX (onnx_quantize.py output) -> 16-bit Graph.
//
// The model takes one float NCHW input fed through QuantizeLinear; the graph
// input becomes u8 NHWC and a Normalize op computes
// quantise((x / 255 - mean[c]) / std[c]). Activations are int16 QDQ pairs;
// Conv weights are per-channel int16 and become per-tensor int16 with the
// sum of |w| per output channel bounded so the NPU's 32-bit accumulator
// cannot overflow. Float elementwise chains between a dequantised tensor and
// the next QuantizeLinear (Relu, HardSwish, HardSigmoid, Sigmoid, Clip and
// scalar Mul/Add/Sub/Div) become one Lut; a chain that ends in a graph
// output becomes a Lut with a float table. A Lut that only clamps folds into
// the Conv or Add before it.
//
// Operators: Conv (group 1 or depthwise), Add and Mul of two activations
// (Mul: one of them [1, C, 1, 1]), GlobalAveragePool, AveragePool (no
// padding), Resize (nearest, asymmetric, integer factors), DepthToSpace
// (CRD), Concat (channels) and the elementwise chains above (also two
// chains of the same tensor combined, as x * sigmoid(x)).
//
// Reshape, Squeeze, Unsqueeze, Flatten, Transpose and Slice (step 1) are
// views: they move no data, so the elements must stay in an order the next
// operator accepts. Float parts (onnx_quantize.py leaves transformer blocks
// unquantised) run on the CPU in f32: LayerNormalization (last axis),
// MatMul with constant weights (+ constant bias Add), com.microsoft
// MultiHeadAttention on three slices of one packed projection,
// x * Sigmoid(x) and Add of two float values; a QuantizeLinear brings the
// values back to int16. With ctc_best, a Softmax over the last axis that is
// a graph output becomes two outputs, each step's probability and class
// index (name ending "_argmax"), as CTC decoders need.

#ifndef ONEKVM_RKNPU_ONNX_IMPORT_H
#define ONEKVM_RKNPU_ONNX_IMPORT_H

#include "graph.h"
#include "soc.h"

#include <string>
#include <vector>

namespace rknpu {

struct OnnxImportOptions {
    // u8 input: channel c of the model input is (x / 255 - mean[c]) / std[c].
    std::vector<double> mean{0.485, 0.456, 0.406}, std{0.229, 0.224, 0.225};
    // Conv weights: sum |w| per output channel at most this many int16 steps
    // (16384 * l1_bound + |bias| must stay below 2^31).
    double l1_bound = 65000;
    SocParams soc = soc_rv1106();   // OUT_CVT encoding of the convolutions
    bool ctc_best = false;          // final Softmax -> best class and probability
};

// 0, -EINVAL (malformed), -ENOTSUP (operator or pattern not supported) or
// the reader's errors; err explains.
int load_onnx(const std::string &path, const OnnxImportOptions &o, Graph &g, std::string *err);

}  // namespace rknpu

#endif
