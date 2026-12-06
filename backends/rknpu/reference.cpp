// SPDX-License-Identifier: MIT
#include "reference.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rknpu_ref {

std::string check(const ConvSpec &s)
{
    if (s.in_h < 1 || s.in_w < 1 || s.in_c < 1 || s.out_c < 1 || s.k_h < 1 || s.k_w < 1 ||
        s.stride_h < 1 || s.stride_w < 1)
        return "sizes must be positive";
    if (s.pad_top < 0 || s.pad_left < 0 || s.pad_bottom < 0 || s.pad_right < 0)
        return "negative padding";
    if (s.in_h + s.pad_top + s.pad_bottom < s.k_h || s.in_w + s.pad_left + s.pad_right < s.k_w)
        return "kernel larger than padded input";
    if (s.depthwise && s.out_c != s.in_c)
        return "depthwise needs out_c == in_c";
    if (s.i16) {
        if (!s.is_signed || s.weights.zero_point != 0 || s.output.zero_point % 128 || s.act != Activation::None)
            return "i16 needs signed tensors, weight zero point 0, output zero point a multiple of 128, "
                   "no activation";
    }
    for (const Quant *q : {&s.input, &s.weights, &s.output}) {
        if (!(q->scale > 0) || !std::isfinite(q->scale))
            return "scales must be positive";
        if (q->zero_point < s.qmin() || q->zero_point > s.qmax())
            return "zero point out of range";
    }
    return {};
}

void quantize_multiplier(double m, int32_t *quantized, int *shift)
{
    if (m == 0.) {
        *quantized = 0;
        *shift = 0;
        return;
    }
    const double q = std::frexp(m, shift);
    int64_t q_fixed = static_cast<int64_t>(std::round(q * (1ll << 31)));
    if (q_fixed == (1ll << 31)) {
        q_fixed /= 2;
        ++*shift;
    }
    if (*shift < -31) {
        *shift = 0;
        q_fixed = 0;
    }
    *quantized = static_cast<int32_t>(q_fixed);
}

int32_t saturating_rounding_doubling_high_mul(int32_t a, int32_t b)
{
    const bool overflow = a == b && a == std::numeric_limits<int32_t>::min();
    const int64_t ab = int64_t(a) * int64_t(b);
    const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    const int32_t high = static_cast<int32_t>((ab + nudge) / (1ll << 31));
    return overflow ? std::numeric_limits<int32_t>::max() : high;
}

int32_t rounding_divide_by_pot(int32_t x, int exponent)
{
    const int32_t mask = int32_t((1ll << exponent) - 1);
    const int32_t remainder = x & mask;
    const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

int32_t multiply_by_quantized_multiplier(int32_t x, int32_t quantized, int shift)
{
    const int left = shift > 0 ? shift : 0;
    const int right = shift > 0 ? 0 : -shift;
    // TFLite multiplies in int32; wrap the same way instead of overflowing.
    const int32_t shifted = static_cast<int32_t>(static_cast<uint32_t>(x) << left);
    return rounding_divide_by_pot(saturating_rounding_doubling_high_mul(shifted, quantized), right);
}

double conv_multiplier(const ConvSpec &s)
{
    // int8 conv runs TFLite's per-channel path, whose product is in double;
    // uint8 uses GetQuantizedConvolutionMultipler's float product.
    const double product = s.is_signed ? static_cast<double>(s.input.scale) * static_cast<double>(s.weights.scale)
                                       : static_cast<double>(s.input.scale * s.weights.scale);
    return product / static_cast<double>(s.output.scale);
}

void activation_range(const ConvSpec &s, int32_t *lo, int32_t *hi)
{
    const float scale = s.output.scale;
    const int32_t zp = s.output.zero_point;
    auto quantize = [&](float f) { return zp + static_cast<int32_t>(std::round(f / scale)); };
    *lo = s.qmin();
    *hi = s.qmax();
    switch (s.act) {
    case Activation::None: break;
    case Activation::Relu: *lo = std::max(*lo, quantize(0.0f)); break;
    case Activation::Relu6:
        *lo = std::max(*lo, quantize(0.0f));
        *hi = std::min(*hi, quantize(6.0f));
        break;
    case Activation::ReluN1To1:
        *lo = std::max(*lo, quantize(-1.0f));
        *hi = std::min(*hi, quantize(1.0f));
        break;
    }
}

namespace {

size_t in_index(const ConvSpec &s, int y, int x, int c) { return (size_t(y) * s.in_w + x) * s.in_c + c; }

size_t w_index(const ConvSpec &s, int oc, int ky, int kx, int ic)
{
    return s.depthwise ? (size_t(ky) * s.k_w + kx) * s.in_c + oc
                       : ((size_t(oc) * s.k_h + ky) * s.k_w + kx) * s.in_c + ic;
}

// Element i of an activation or weight buffer (int16 little-endian for i16).
int32_t load(const ConvSpec &s, const uint8_t *p, size_t i)
{
    if (s.i16)
        return int16_t(uint16_t(p[2 * i] | p[2 * i + 1] << 8));
    return value(s, p[i]);
}

uint8_t store(const ConvSpec &s, int32_t v)
{
    return s.is_signed ? uint8_t(int8_t(v)) : uint8_t(v);
}

// Floor division by 2^shift.
int64_t floor_shift(int64_t v, unsigned shift)
{
    if (shift >= 63)
        return v < 0 ? -1 : 0;
    const int64_t d = int64_t(1) << shift;
    int64_t q = v / d;
    if ((v % d) != 0 && v < 0)
        q--;
    return q;
}

}  // namespace

int64_t accumulator(const ConvSpec &s, const uint8_t *in, const uint8_t *w, const int32_t *bias,
                    int oy, int ox, int oc)
{
    int64_t acc = 0;
    for (int ky = 0; ky < s.k_h; ky++) {
        const int iy = oy * s.stride_h - s.pad_top + ky;
        if (iy < 0 || iy >= s.in_h)
            continue;
        for (int kx = 0; kx < s.k_w; kx++) {
            const int ix = ox * s.stride_w - s.pad_left + kx;
            if (ix < 0 || ix >= s.in_w)
                continue;
            if (s.depthwise) {
                acc += int64_t(load(s, in, in_index(s, iy, ix, oc)) - s.input.zero_point) *
                       (load(s, w, w_index(s, oc, ky, kx, 0)) - s.weights.zero_point);
                continue;
            }
            for (int ic = 0; ic < s.in_c; ic++)
                acc += int64_t(load(s, in, in_index(s, iy, ix, ic)) - s.input.zero_point) *
                       (load(s, w, w_index(s, oc, ky, kx, ic)) - s.weights.zero_point);
        }
    }
    return acc + (bias ? bias[oc] : 0);
}

void conv_tflite(const ConvSpec &s, const uint8_t *in, const uint8_t *w, const int32_t *bias,
                 uint8_t *out)
{
    int32_t mult;
    int shift;
    quantize_multiplier(conv_multiplier(s), &mult, &shift);
    int32_t lo, hi;
    activation_range(s, &lo, &hi);
    const int oh = s.out_h(), ow = s.out_w();
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int oc = 0; oc < s.out_c; oc++) {
                // TFLite accumulates in int32.
                const int32_t acc = static_cast<int32_t>(accumulator(s, in, w, bias, oy, ox, oc));
                int32_t v = multiply_by_quantized_multiplier(acc, mult, shift) + s.output.zero_point;
                v = std::min(std::max(v, lo), hi);
                out[(size_t(oy) * ow + ox) * s.out_c + oc] = store(s, v);
            }
}

std::vector<int32_t> npu_bias(const ConvSpec &s, const uint8_t *w, const int32_t *bias,
                              unsigned truncate_bits)
{
    const int32_t x_zp8 = s.is_signed ? s.input.zero_point : s.input.zero_point - 128;
    std::vector<int32_t> out(s.out_c);
    for (int oc = 0; oc < s.out_c; oc++) {
        int64_t sum = 0;
        for (int ky = 0; ky < s.k_h; ky++)
            for (int kx = 0; kx < s.k_w; kx++) {
                if (s.depthwise) {
                    sum += value(s, w[w_index(s, oc, ky, kx, 0)]) - s.weights.zero_point;
                    continue;
                }
                for (int ic = 0; ic < s.in_c; ic++)
                    sum += value(s, w[w_index(s, oc, ky, kx, ic)]) - s.weights.zero_point;
            }
        const int64_t b = int64_t(bias ? bias[oc] : 0) - int64_t(x_zp8) * sum;
        out[oc] = static_cast<int32_t>(b / (int64_t(1) << truncate_bits));
    }
    return out;
}

int64_t round_shift(int64_t v, unsigned shift, Round mode)
{
    if (!shift)
        return v;
    if (shift >= 62)
        return mode == Round::Floor && v < 0 ? -1 : 0;
    const int64_t half = int64_t(1) << (shift - 1);
    switch (mode) {
    case Round::HalfUp: return floor_shift(v + half, shift);
    case Round::HalfAway: {
        const int64_t m = (v < 0 ? -v : v) + half;
        const int64_t q = floor_shift(m, shift);
        return v < 0 ? -q : q;
    }
    case Round::HalfEven: {
        const int64_t q = floor_shift(v, shift);
        const int64_t r = v - q * (int64_t(1) << shift);
        if (r > half || (r == half && (q & 1)))
            return q + 1;
        return q;
    }
    case Round::Trunc: {
        const int64_t q = floor_shift(v < 0 ? -v : v, shift);
        return v < 0 ? -q : q;
    }
    case Round::Floor: return floor_shift(v, shift);
    }
    return 0;
}

void conv_npu(const ConvSpec &s, const NpuRequant &rq, Round round, Round truncate_round,
              const uint8_t *in, const uint8_t *w, const int32_t *bias, uint8_t *out)
{
    const std::vector<int32_t> hw_bias = npu_bias(s, w, bias, rq.truncate_bits);
    const int32_t x_zp8 = s.is_signed ? s.input.zero_point : s.input.zero_point - 128;
    const int oh = s.out_h(), ow = s.out_w();
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int oc = 0; oc < s.out_c; oc++) {
                // The MAC array sums x8 * (w - w_zp) over every tap, padding
                // taps reading x_zp8; the bias carries -x_zp8 * sum(w - w_zp).
                const int64_t exact = accumulator(s, in, w, nullptr, oy, ox, oc);
                int64_t w_sum = 0;
                for (int ky = 0; ky < s.k_h; ky++)
                    for (int kx = 0; kx < s.k_w; kx++) {
                        if (s.depthwise) {
                            w_sum += value(s, w[w_index(s, oc, ky, kx, 0)]) - s.weights.zero_point;
                            continue;
                        }
                        for (int ic = 0; ic < s.in_c; ic++)
                            w_sum += value(s, w[w_index(s, oc, ky, kx, ic)]) - s.weights.zero_point;
                    }
                const int64_t core = exact + int64_t(x_zp8) * w_sum;
                int64_t v = round_shift(core, rq.truncate_bits, truncate_round) + hw_bias[oc];
                if (rq.relu && v < 0)
                    v = 0;
                int64_t o = round_shift(v * int64_t(rq.scale), rq.shift, round) + rq.out_offset;
                o = std::min<int64_t>(std::max<int64_t>(o, -128), 127);
                const int32_t q = s.is_signed ? int32_t(o) : int32_t(o) + 128;
                out[(size_t(oy) * ow + ox) * s.out_c + oc] = store(s, q);
            }
}

void conv_npu16(const ConvSpec &s, const NpuRequant &rq, const uint8_t *in, const uint8_t *w,
                const int32_t *bias, uint8_t *lo, uint8_t *hi)
{
    const int oh = s.out_h(), ow = s.out_w();
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int oc = 0; oc < s.out_c; oc++) {
                const int64_t acc = accumulator(s, in, w, bias, oy, ox, oc) * int64_t(rq.scale);
                // The low pass adds zp modulo 256 (as int8) and saturates to
                // int16 before taking the low byte (measured); it only
                // saturates where the high pass does.
                const int64_t e = round_shift(acc, rq.shift, Round::HalfEven) +
                                  int8_t(uint8_t(rq.out_offset & 0xff));
                const int64_t h = round_shift(acc, rq.shift + 7, Round::HalfEven) + rq.out_offset / 128;
                const size_t i = (size_t(oy) * ow + ox) * s.out_c + oc;
                lo[i] = uint8_t(std::min<int64_t>(std::max<int64_t>(e, -32768), 32767) & 0xff);
                hi[i] = uint8_t(int8_t(std::min<int64_t>(std::max<int64_t>(h, -128), 127)));
            }
}

const char *round_name(Round r)
{
    switch (r) {
    case Round::HalfUp: return "half-up";
    case Round::HalfAway: return "half-away";
    case Round::HalfEven: return "half-even";
    case Round::Trunc: return "trunc";
    case Round::Floor: return "floor";
    }
    return "?";
}

bool parse_round(const std::string &name, Round *r)
{
    for (Round m : {Round::HalfUp, Round::HalfAway, Round::HalfEven, Round::Trunc, Round::Floor})
        if (name == round_name(m)) {
            *r = m;
            return true;
        }
    return false;
}

const char *activation_name(Activation a)
{
    switch (a) {
    case Activation::None: return "none";
    case Activation::Relu: return "relu";
    case Activation::Relu6: return "relu6";
    case Activation::ReluN1To1: return "relu_n1_to_1";
    }
    return "?";
}

bool parse_activation(const std::string &name, Activation *a)
{
    for (Activation m : {Activation::None, Activation::Relu, Activation::Relu6, Activation::ReluN1To1})
        if (name == activation_name(m)) {
            *a = m;
            return true;
        }
    return false;
}

}  // namespace rknpu_ref
