// SPDX-License-Identifier: Apache-2.0
// Portions Copyright The TensorFlow Authors and The Gemmlowp Authors.
// Modified for OneKVM by OneKVM contributors; see NOTICE.
// See cpu_ops.h. Transcribed from TensorFlow Lite (Apache-2.0):
// kernels/internal/reference/{pooling,add,concatenation,softmax}.h,
// reference/integer_ops/{pooling,add}.h, kernels/{pooling,add,activations}.cc
// and quantization_util.cc, and gemmlowp fixedpoint/fixedpoint.h
// (Apache-2.0) for the softmax exp() and reciprocal.
#include "cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace rknpu_ref {

namespace {

void act_range(bool is_signed, const Quant &q, Activation act, int32_t *lo, int32_t *hi)
{
    ConvSpec s;
    s.is_signed = is_signed;
    s.output = q;
    s.act = act;
    activation_range(s, lo, hi);
}

int32_t load(bool is_signed, uint8_t b) { return is_signed ? int32_t(int8_t(b)) : int32_t(b); }
uint8_t store(bool is_signed, int32_t v) { return is_signed ? uint8_t(int8_t(v)) : uint8_t(v); }

// gemmlowp's int32 Add/Sub wrap in practice; do it without undefined behaviour.
int32_t wadd(int32_t a, int32_t b) { return int32_t(uint32_t(a) + uint32_t(b)); }
int32_t wsub(int32_t a, int32_t b) { return int32_t(uint32_t(a) - uint32_t(b)); }
int32_t wshl(int32_t a, int s) { return int32_t(uint32_t(a) << s); }

int32_t mul(int32_t a, int32_t b) { return saturating_rounding_doubling_high_mul(a, b); }
int32_t rdiv(int32_t x, int e) { return rounding_divide_by_pot(x, e); }

// SaturatingRoundingMultiplyByPOT<e>, e > 0.
int32_t sat_shl(int32_t x, int e)
{
    const int32_t threshold = int32_t((1u << (31 - e)) - 1);
    if (x > threshold)
        return std::numeric_limits<int32_t>::max();
    if (x < -threshold)
        return std::numeric_limits<int32_t>::min();
    return wshl(x, e);
}

// gemmlowp exp_on_interval_between_negative_one_quarter_and_0_excl, Q0.31.
int32_t exp_quarter(int32_t a)
{
    const int32_t constant_term = 1895147668;     // exp(-1/8)
    const int32_t constant_1_over_3 = 715827883;
    const int32_t x = wadd(a, 1 << 28);           // a + 1/8
    const int32_t x2 = mul(x, x);
    const int32_t x3 = mul(x2, x);
    const int32_t x4 = mul(x2, x2);
    const int32_t x4_over_4 = rdiv(x4, 2);
    const int32_t poly = rdiv(wadd(mul(wadd(x4_over_4, x3), constant_1_over_3), x2), 1);
    return wadd(constant_term, mul(constant_term, wadd(x, poly)));
}

// gemmlowp exp_on_negative_values for Q5.26 input, Q0.31 result.
int32_t exp_negative(int32_t a)
{
    const int32_t one_quarter = 1 << 24;
    const int32_t a_mod_quarter_minus_one_quarter = wsub(a & (one_quarter - 1), one_quarter);
    int32_t result = exp_quarter(sat_shl(a_mod_quarter_minus_one_quarter, 5));
    const int32_t remainder = wsub(a_mod_quarter_minus_one_quarter, a);
    static const struct {
        int bit;
        int32_t multiplier;   // exp(-2^(bit - 26))
    } barrel[] = {{24, 1672461947}, {25, 1302514674}, {26, 790015084}, {27, 290630308},
                  {28, 39332535},   {29, 720401},     {30, 242}};
    for (const auto &b : barrel)
        if (remainder & (int32_t(1) << b.bit))
            result = mul(result, b.multiplier);
    return a == 0 ? std::numeric_limits<int32_t>::max() : result;
}

// gemmlowp one_over_one_plus_x_for_x_in_0_1, Q0.31 in and out.
int32_t one_over_one_plus_x(int32_t a)
{
    const int64_t sum = int64_t(a) + std::numeric_limits<int32_t>::max();
    const int32_t half_denominator = int32_t((sum + (sum >= 0 ? 1 : -1)) / 2);   // RoundingHalfSum
    const int32_t constant_48_over_17 = 1515870810;                               // Q2.29
    const int32_t constant_neg_32_over_17 = -1010580540;
    int32_t x = wadd(constant_48_over_17, mul(half_denominator, constant_neg_32_over_17));
    for (int i = 0; i < 3; i++) {
        const int32_t one_minus_half_denominator_times_x = wsub(1 << 29, mul(half_denominator, x));
        x = wadd(x, sat_shl(mul(x, one_minus_half_denominator_times_x), 2));
    }
    return sat_shl(x, 1);
}

// tflite::GetReciprocal for a Q12.19 sum.
int32_t reciprocal(int32_t x, int *num_bits_over_unit)
{
    const int headroom_plus_one = x ? __builtin_clz(uint32_t(x)) : 32;
    *num_bits_over_unit = 12 - headroom_plus_one;
    const uint32_t shifted = headroom_plus_one < 32 ? uint32_t(x) << headroom_plus_one : 0;
    return one_over_one_plus_x(int32_t(shifted - (1u << 31)));
}

// The uint8 requantisation of ConcatenationWithScaling, in float, with the
// product rounded before the add.
int32_t concat_requant(float x, float scale, float bias)
{
    volatile float product = x * scale;
    return static_cast<int32_t>(std::round(product + bias));
}

}  // namespace

void avg_pool(bool is_signed, const Quant &q, int in_h, int in_w, int c, const PoolParams &p, int out_h,
              int out_w, const uint8_t *in, uint8_t *out)
{
    int32_t lo, hi;
    act_range(is_signed, q, p.act, &lo, &hi);
    for (int oy = 0; oy < out_h; oy++)
        for (int ox = 0; ox < out_w; ox++) {
            const int y0 = oy * p.stride_h - p.pad_top, x0 = ox * p.stride_w - p.pad_left;
            const int fy0 = std::max(0, -y0), fy1 = std::min(p.filter_h, in_h - y0);
            const int fx0 = std::max(0, -x0), fx1 = std::min(p.filter_w, in_w - x0);
            const int count = std::max(fy1 - fy0, 0) * std::max(fx1 - fx0, 0);
            uint8_t *o = out + (size_t(oy) * out_w + ox) * c;
            for (int ch = 0; ch < c; ch++) {
                int32_t acc = 0;
                for (int fy = fy0; fy < fy1; fy++)
                    for (int fx = fx0; fx < fx1; fx++)
                        acc += load(is_signed, in[(size_t(y0 + fy) * in_w + (x0 + fx)) * c + ch]);
                if (count) {
                    // uint8 rounds half up, int8 half away from zero.
                    if (!is_signed || acc > 0)
                        acc = (acc + count / 2) / count;
                    else
                        acc = (acc - count / 2) / count;
                }
                o[ch] = store(is_signed, std::min(std::max(acc, lo), hi));
            }
        }
}

void max_pool(bool is_signed, const Quant &q, int in_h, int in_w, int c, const PoolParams &p, int out_h,
              int out_w, const uint8_t *in, uint8_t *out)
{
    int32_t lo, hi;
    act_range(is_signed, q, p.act, &lo, &hi);
    for (int oy = 0; oy < out_h; oy++)
        for (int ox = 0; ox < out_w; ox++) {
            const int y0 = oy * p.stride_h - p.pad_top, x0 = ox * p.stride_w - p.pad_left;
            const int fy0 = std::max(0, -y0), fy1 = std::min(p.filter_h, in_h - y0);
            const int fx0 = std::max(0, -x0), fx1 = std::min(p.filter_w, in_w - x0);
            uint8_t *o = out + (size_t(oy) * out_w + ox) * c;
            for (int ch = 0; ch < c; ch++) {
                int32_t m = is_signed ? -128 : 0;
                for (int fy = fy0; fy < fy1; fy++)
                    for (int fx = fx0; fx < fx1; fx++)
                        m = std::max(m, load(is_signed, in[(size_t(y0 + fy) * in_w + (x0 + fx)) * c + ch]));
                o[ch] = store(is_signed, std::min(std::max(m, lo), hi));
            }
        }
}

namespace {

struct AddParams {
    int32_t m1, m2, mo;
    int s1, s2, so;
};

// add.cc Prepare for 8-bit tensors.
AddParams add_params(const Quant &a, const Quant &b, const Quant &o)
{
    const int left_shift = 20;
    const double twice_max_input_scale = 2 * std::max(a.scale, b.scale);
    const double real_input1_multiplier = a.scale / twice_max_input_scale;
    const double real_input2_multiplier = b.scale / twice_max_input_scale;
    const double real_output_multiplier = twice_max_input_scale / ((1 << left_shift) * o.scale);
    AddParams p;
    quantize_multiplier(real_input1_multiplier, &p.m1, &p.s1);
    quantize_multiplier(real_input2_multiplier, &p.m2, &p.s2);
    quantize_multiplier(real_output_multiplier, &p.mo, &p.so);
    return p;
}

}  // namespace

bool add_supported(const Quant &a, const Quant &b, const Quant &o)
{
    if (!(a.scale > 0) || !(b.scale > 0) || !(o.scale > 0) || !std::isfinite(a.scale) || !std::isfinite(b.scale) ||
        !std::isfinite(o.scale))
        return false;
    const double twice_max_input_scale = 2 * std::max(a.scale, b.scale);
    return twice_max_input_scale / ((1 << 20) * o.scale) < 1.0;
}

void add(bool is_signed, const Quant &a, const Quant &b, const Quant &o, Activation act, size_t n,
         const uint8_t *x, const uint8_t *y, uint8_t *z)
{
    const AddParams p = add_params(a, b, o);
    int32_t lo, hi;
    act_range(is_signed, o, act, &lo, &hi);
    for (size_t i = 0; i < n; i++) {
        // |value - zero point| <= 255, so the shift by 20 fits.
        const int32_t v1 = (load(is_signed, x[i]) - a.zero_point) * (1 << 20);
        const int32_t v2 = (load(is_signed, y[i]) - b.zero_point) * (1 << 20);
        const int32_t sum = wadd(multiply_by_quantized_multiplier(v1, p.m1, p.s1),
                                 multiply_by_quantized_multiplier(v2, p.m2, p.s2));
        const int32_t v = multiply_by_quantized_multiplier(sum, p.mo, p.so) + o.zero_point;
        z[i] = store(is_signed, std::min(std::max(v, lo), hi));
    }
}

void concat(bool is_signed, uint32_t count, const uint8_t *const *in, const int (*dims)[4], const Quant *in_q,
            int axis, const Quant &o, uint8_t *out)
{
    if (!count)
        return;
    size_t outer = 1, inner = 1;
    for (int d = 0; d < axis; d++)
        outer *= size_t(dims[0][d]);
    for (int d = axis + 1; d < 4; d++)
        inner *= size_t(dims[0][d]);
    const int32_t qmin = is_signed ? -128 : 0, qmax = is_signed ? 127 : 255;
    const float inverse_output_scale = 1.f / o.scale;
    uint8_t *dst = out;
    for (size_t k = 0; k < outer; k++)
        for (uint32_t i = 0; i < count; i++) {
            const size_t n = size_t(dims[i][axis]) * inner;
            const uint8_t *src = in[i] + k * n;
            if (in_q[i].zero_point == o.zero_point && in_q[i].scale == o.scale) {
                std::memcpy(dst, src, n);
            } else {
                const float scale = in_q[i].scale * inverse_output_scale;
                const float bias = -in_q[i].zero_point * scale;
                for (size_t j = 0; j < n; j++) {
                    const int32_t v = concat_requant(float(load(is_signed, src[j])), scale, bias) + o.zero_point;
                    dst[j] = store(is_signed, std::max(std::min(v, qmax), qmin));
                }
            }
            dst += n;
        }
}

namespace {

struct SoftmaxParams {
    int32_t multiplier = 0;
    int left_shift = 0;
    int diff_min = 0;
};

// activations.cc SoftmaxPrepare (reference kernel): PreprocessSoftmaxScaling
// and CalculateInputRadius with 5 integer bits for the scaled difference.
bool softmax_params(const Quant &in, float beta, SoftmaxParams *p)
{
    const int kScaledDiffIntegerBits = 5;
    const double max_real_multiplier = (1ll << 31) - 1.0;
    const double real = std::min<double>(static_cast<double>(beta) * static_cast<double>(in.scale) *
                                             (1 << (31 - kScaledDiffIntegerBits)),
                                         max_real_multiplier);
    if (!(real > 1.0))
        return false;
    quantize_multiplier(real, &p->multiplier, &p->left_shift);
    if (p->left_shift < 0 || p->left_shift > 31)
        return false;
    const double max_input_rescaled = 1.0 * ((1 << kScaledDiffIntegerBits) - 1) *
                                      (1ll << (31 - kScaledDiffIntegerBits)) / (1ll << p->left_shift);
    p->diff_min = -static_cast<int>(std::floor(max_input_rescaled));
    return true;
}

}  // namespace

bool softmax_supported(const Quant &in, float beta)
{
    SoftmaxParams p;
    return std::isfinite(beta) && std::isfinite(in.scale) && softmax_params(in, beta, &p);
}

void softmax(bool is_signed, const Quant &in, const Quant &, float beta, size_t rows, size_t depth,
             const uint8_t *x, uint8_t *y)
{
    const int32_t qmin = is_signed ? -128 : 0, qmax = is_signed ? 127 : 255;
    SoftmaxParams p;
    if (!softmax_supported(in, beta)) {
        std::memset(y, store(is_signed, qmin), rows * depth);
        return;
    }
    softmax_params(in, beta, &p);
    // MultiplyByQuantizedMultiplierGreaterThanOne: diff * 2^left_shift fits
    // because diff >= diff_min.
    auto scaled_diff = [&](int32_t diff) { return mul(wshl(diff, p.left_shift), p.multiplier); };
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *xr = x + r * depth;
        uint8_t *yr = y + r * depth;
        int32_t max_in_row = qmin;
        for (size_t c = 0; c < depth; c++)
            max_in_row = std::max(max_in_row, load(is_signed, xr[c]));
        int32_t sum_of_exps = 0;   // Q12.19
        for (size_t c = 0; c < depth; c++) {
            const int32_t diff = load(is_signed, xr[c]) - max_in_row;
            if (diff >= p.diff_min)
                sum_of_exps = wadd(sum_of_exps, rdiv(exp_negative(scaled_diff(diff)), 12));
        }
        int num_bits_over_unit;
        const int32_t shifted_scale = reciprocal(sum_of_exps, &num_bits_over_unit);
        const int exponent = num_bits_over_unit + 31 - 8;
        for (size_t c = 0; c < depth; c++) {
            const int32_t diff = load(is_signed, xr[c]) - max_in_row;
            int32_t v = qmin;
            // TFLite stops on an exponent outside [0, 31] (a sum of 512 or
            // more); every output is below 1/256 then.
            if (diff >= p.diff_min && exponent >= 0 && exponent <= 31) {
                const int32_t unsat = rdiv(mul(shifted_scale, exp_negative(scaled_diff(diff))), exponent);
                v = std::max(std::min(wadd(unsat, qmin), qmax), qmin);
            }
            yr[c] = store(is_signed, v);
        }
    }
}

}  // namespace rknpu_ref
