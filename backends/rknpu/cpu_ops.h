// SPDX-License-Identifier: Apache-2.0
// Portions Copyright The TensorFlow Authors and The Gemmlowp Authors.
// Modified for OneKVM by OneKVM contributors; see NOTICE.
// Integer CPU kernels for the operators the NPU does not run (pooling, add,
// concatenation, softmax), shared by the graph reference and the runtime's
// CPU segments so both stay byte-identical.
//
// Each kernel transcribes the TFLite reference kernel for uint8 / int8
// per-tensor tensors (TensorFlow Lite, Apache-2.0): reference_ops /
// reference_integer_ops AveragePool, MaxPool, Add (left shift 20),
// ConcatenationWithScaling and the gemmlowp fixed-point Softmax, with the
// parameters computed as the kernels' Prepare() does.
//
// Tensors are NHWC, batch 1, one byte per element (u8, or i8 when
// is_signed). Callers check shapes and parameters (rknpu::check_graph);
// the kernels assume them valid.
#ifndef ONEKVM_RKNPU_CPU_OPS_H
#define ONEKVM_RKNPU_CPU_OPS_H

#include "reference.h"

#include <cstddef>
#include <cstdint>

namespace rknpu_ref {

struct PoolParams {
    int filter_h = 1, filter_w = 1;
    int stride_h = 1, stride_w = 1;
    int pad_top = 0, pad_left = 0;   // bottom/right follow from the output size
    Activation act = Activation::None;
};

// in/out share quantisation q (TFLite requirement); q sets the activation
// range. Every window must overlap the input.
void avg_pool(bool is_signed, const Quant &q, int in_h, int in_w, int c, const PoolParams &p, int out_h,
              int out_w, const uint8_t *in, uint8_t *out);
void max_pool(bool is_signed, const Quant &q, int in_h, int in_w, int c, const PoolParams &p, int out_h,
              int out_w, const uint8_t *in, uint8_t *out);

// TFLite requires 2 * max(a, b) / (2^20 * o) < 1.
bool add_supported(const Quant &a, const Quant &b, const Quant &o);
// Elementwise, same shapes (no broadcast), n elements.
void add(bool is_signed, const Quant &a, const Quant &b, const Quant &o, Activation act, size_t n,
         const uint8_t *x, const uint8_t *y, uint8_t *z);

// Concatenation along NHWC axis 1..3 (0 works as well); inputs
// [1, h_i, w_i, c_i] with quantisation in_q[i]. Inputs quantised like the
// output are copied, others requantised (TFLite's uint8 path; TFLite
// rejects requantising int8, here it is clamped to [-128, 127]).
void concat(bool is_signed, uint32_t count, const uint8_t *const *in, const int (*dims)[4], const Quant *in_q,
            int axis, const Quant &o, uint8_t *out);

// TFLite needs beta * scale * 2^26 > 1 (PreprocessSoftmaxScaling).
bool softmax_supported(const Quant &in, float beta);
// rows x depth, softmax over the last dimension. The output is in steps of
// 1/256 from the type's minimum whatever o says (TFLite requires
// 1/256, zero point -128 for i8 and does not look at u8).
void softmax(bool is_signed, const Quant &in, const Quant &o, float beta, size_t rows, size_t depth,
             const uint8_t *x, uint8_t *y);

}  // namespace rknpu_ref

#endif
