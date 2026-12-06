// SPDX-License-Identifier: MIT
// CPU kernels of the float and mixed operators in 16-bit graphs (the
// transformer parts of text recognisers). Like cpu_ops16.h, they define
// what the graph reference and the runtime compute: the same code runs in
// both, and it gives the same bits on every target because
//   - every float operation is a single IEEE binary32 operation in a fixed
//     order (the file is built with -ffp-contract=off, no reassociation),
//   - exp is exp_f32 below, not the C library's,
//   - results never pass through subnormal numbers on purpose (exp_f32
//     returns 0 below FLT_MIN), so flush-to-zero units agree.
// Sums run in index order starting from 0.0f unless stated otherwise.
//
// Float tensors are row-major; "rows x c" means rows consecutive vectors of
// c floats. Callers validate shapes; buffers do not overlap.
#ifndef ONEKVM_RKNPU_CPU_OPSF_H
#define ONEKVM_RKNPU_CPU_OPSF_H

#include "cpu_ops16.h"

#include <cstddef>
#include <cstdint>

namespace rknpu_ref {

// e^x within 2 ulp for normal results: x <= -87.33654f (result below
// FLT_MIN) gives 0, x > 88.72283f gives +inf, NaN gives NaN.
// n = nearbyint(x * log2(e)), r = x - n * ln2 (two-part constant),
// degree-7 Taylor polynomial of e^r in Horner form, times 2^n.
float exp_f32(float x);

// 1 / (1 + exp_f32(-x)).
float sigmoid_f32(float x);

// Average pool without padding over [1, h, w, c] -> [1, oh, ow, c],
// oh = (h - kh) / sh + 1, ow = (w - kw) / sw + 1; the caller folds
// 1 / (kh * kw) into M:
//   out[oy][ox][ch] = sat16(zz + mul_shift(sum (x - zx), M))
// over the kh x kw window at (oy * sh, ox * sw), the sum exact in int64.
void avg_pool16(int h, int w, int c, int kh, int kw, int sh, int sw, const int16_t *x, int32_t zx, Mult16 M,
                int32_t zz, int16_t *out);

// ONNX QuantizeLinear to the 15-bit domain:
//   out[i] = clamp(nearbyint(x[i] / scale) + zp, kQ16Min, kQ16Max),
// the division in float; NaN gives zp. scale > 0, zp in [-32768, 32767].
void quant16_f32(size_t n, const float *x, float scale, int32_t zp, int16_t *out);

// Layer normalisation of each of rows x c vectors (ONNX
// LayerNormalization over the last axis):
//   mean = sum(x) / c, var = sum((x - mean)^2) / c,
//   inv = 1 / sqrt(var + eps), out = (x - mean) * inv * gamma + beta
// (sqrt correctly rounded; each product and sum rounded in that order).
void layernorm_f32(size_t rows, int c, const float *x, const float *gamma, const float *beta, float eps, float *out);

// out[r][j] = (sum_i x[r][i] * w[j][i]) + bias[j], i < k, j < n; w is
// n x k (each output's weights contiguous); bias may be nullptr (no add).
void linear_f32(size_t rows, int k, int n, const float *x, const float *w, const float *bias, float *out);

// out[i] = x[i] * sigmoid_f32(x[i]).
void swish_f32(size_t n, const float *x, float *out);

// out[i] = a[i] + b[i].
void add_f32(size_t n, const float *a, const float *b, float *out);

// Multi-head self-attention on packed projections: qkv is t x (3 * d),
// row u holding q (columns [0, d)), k ([d, 2d)) and v ([2d, 3d)) of step u;
// d = heads * dh. For head h, step i (columns h * dh .. h * dh + dh - 1):
//   s[j] = (sum_e q[i][e] * k[j][e]) * scale,  m = max_j s[j],
//   e[j] = exp_f32(s[j] - m),  sum = sum_j e[j],  p[j] = e[j] / sum,
//   out[i][h * dh + e] = sum_j p[j] * v[j][h * dh + e].
// scratch holds t floats.
void mha_f32(int t, int heads, int dh, const float *qkv, float scale, float *out, float *scratch);

// Best class of each softmax row of a 16-bit tensor (rows x c, one
// quantisation with scale s) for CTC decoding. For each row, q_max is the
// largest value and arg its first index; with table[d] = exp(-d * s)
// (32768 entries, d = min(q_max - q, 32767)):
//   prob[r] = 1 / sum_j table[q_max - x[r][j]],  index[r] = arg.
void ctc_best16(size_t rows, int c, const int16_t *x, const float *table, float *prob, float *index);

}  // namespace rknpu_ref

#endif
