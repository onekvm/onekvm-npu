// SPDX-License-Identifier: Apache-2.0
// Portions Copyright The TensorFlow Authors and The Gemmlowp Authors.
// Modified for OneKVM by OneKVM contributors; see NOTICE.
// Integer reference for quantised conv2d.
//
// conv_tflite() follows the TFLite reference kernels bit for bit
// (reference_ops::Conv / DepthwiseConv for uint8, reference_integer_ops for
// int8 per-tensor): int32 accumulation of (x - x_zp) * (w - w_zp) + bias,
// QuantizeMultiplier on double(float(s_in * s_w)) / s_out for uint8 and on
// double(s_in) * double(s_w) / s_out for int8 (TFLite's per-channel path),
// MultiplyByQuantizedMultiplier (SaturatingRoundingDoublingHighMul then
// RoundingDivideByPOT), output zero point, clamp to the fused activation.
//
// conv_npu() models what the NPU is programmed to do (Mesa rocket semantics,
// see docs/zh/rknpu-status.md): the same exact accumulator, an optional
// CLIP_TRUNCATE right shift, the bias added after it, optional hardware
// ReLU, then out = sat(round(acc * scale >> shift) + zp) with the 15-bit
// scale and the shift the compiler wrote. The rounding of both shifts is not
// known for RV1106 yet; it is a parameter so the device sweep can find it.
//
// Tensors are NHWC (batch 1); weights OHWI for conv, 1HWC for depthwise;
// u8 or i8 bytes as stored by the caller.
#ifndef ONEKVM_RKNPU_REFERENCE_H
#define ONEKVM_RKNPU_REFERENCE_H

#include <cstdint>
#include <string>
#include <vector>

namespace rknpu_ref {

enum class Activation { None, Relu, Relu6, ReluN1To1 };
enum class Round { HalfUp, HalfAway, HalfEven, Trunc, Floor };

struct Quant {
    float scale = 0;
    int32_t zero_point = 0;
};

struct ConvSpec {
    bool is_signed = false;   // i8 tensors (TFLite int8) instead of u8
    // 16-bit activations (RV1106 grouped path, conv_npu16): input and output
    // int16 in [-16384, 16383], little-endian; weights int16 with zero point
    // 0; output zero point a multiple of 128; is_signed set, act None (the
    // CPU applies activations when it merges the two output passes).
    bool i16 = false;
    int in_h = 0, in_w = 0, in_c = 0;
    int out_c = 0;            // == in_c for depthwise (multiplier 1)
    int k_h = 1, k_w = 1;
    int stride_h = 1, stride_w = 1;
    int pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
    bool depthwise = false;
    Quant input, weights, output;
    Activation act = Activation::None;

    int out_h() const { return (in_h + pad_top + pad_bottom - k_h) / stride_h + 1; }
    int out_w() const { return (in_w + pad_left + pad_right - k_w) / stride_w + 1; }
    size_t input_size() const { return size_t(in_h) * in_w * in_c; }
    size_t output_size() const { return size_t(out_h()) * out_w() * out_c; }
    size_t weights_size() const { return size_t(depthwise ? 1 : out_c) * k_h * k_w * in_c; }
    size_t elem_size() const { return i16 ? 2 : 1; }   // bytes per activation and weight
    int qmin() const { return i16 ? -16384 : is_signed ? -128 : 0; }
    int qmax() const { return i16 ? 16383 : is_signed ? 127 : 255; }
};

// Checks shapes and parameters; empty string when usable.
std::string check(const ConvSpec &s);

// TFLite fixed-point helpers.
void quantize_multiplier(double m, int32_t *quantized, int *shift);
int32_t saturating_rounding_doubling_high_mul(int32_t a, int32_t b);
int32_t rounding_divide_by_pot(int32_t x, int exponent);
int32_t multiply_by_quantized_multiplier(int32_t x, int32_t quantized, int shift);
// Effective multiplier as TFLite computes it for conv.
double conv_multiplier(const ConvSpec &s);
void activation_range(const ConvSpec &s, int32_t *lo, int32_t *hi);

// Value of byte b in the tensor's domain.
inline int32_t value(const ConvSpec &s, uint8_t b) { return s.is_signed ? int32_t(int8_t(b)) : int32_t(b); }

// Exact accumulator for one output element, bias included.
int64_t accumulator(const ConvSpec &s, const uint8_t *in, const uint8_t *w, const int32_t *bias,
                    int oy, int ox, int oc);

void conv_tflite(const ConvSpec &s, const uint8_t *in, const uint8_t *w, const int32_t *bias,
                 uint8_t *out);

// NPU programming of one convolution, in the int8 domain the NPU uses.
struct NpuRequant {
    uint32_t scale = 0;          // OUT_CVT_SCALE
    uint32_t shift = 0;          // OUT_CVT_SHIFT
    uint32_t truncate_bits = 0;  // CORE CLIP_TRUNCATE
    int32_t out_offset = 0;      // OUT_CVT_OFFSET: output zero point, int8 domain
    bool relu = false;           // DPU BS ReLU enabled
};

// Weight zero-point correction the compiler folds into the bias:
// hw_bias[oc] = (bias[oc] - x_zp8 * sum(w - w_zp)) / 2^truncate_bits,
// x_zp8 the input zero point in the int8 domain (C division, as Mesa).
std::vector<int32_t> npu_bias(const ConvSpec &s, const uint8_t *w, const int32_t *bias,
                              unsigned truncate_bits);

int64_t round_shift(int64_t v, unsigned shift, Round mode);

void conv_npu(const ConvSpec &s, const NpuRequant &rq, Round round, Round truncate_round,
              const uint8_t *in, const uint8_t *w, const int32_t *bias, uint8_t *out);

// conv_npu16: 16-bit convolution as the RV1106 NPU computes it in two
// passes over the exact accumulator acc = bias + sum (x - x_zp) * w:
//   lo = low byte of sat16(r + int8(zp mod 256)),  r = round_half_even(acc * scale / 2^shift)
//   hi = sat8(round_half_even(acc * scale / 2^(shift + 7)) + zp / 128)
// (rq.out_offset = zp, sat16 to [-32768, 32767]). Where hi is not
// saturated, lo is the low byte of e = r + zp and the CPU rebuilds e from
// (lo, hi) (merge16 in cpu_ops16.h). Outputs NHWC, one byte per element each.
void conv_npu16(const ConvSpec &s, const NpuRequant &rq, const uint8_t *in, const uint8_t *w,
                const int32_t *bias, uint8_t *lo, uint8_t *hi);

const char *round_name(Round r);
bool parse_round(const std::string &name, Round *r);
const char *activation_name(Activation a);
bool parse_activation(const std::string &name, Activation *a);

}  // namespace rknpu_ref

#endif
