// SPDX-License-Identifier: MIT
// Integer CPU kernels for models with 16-bit activations. They define, bit
// for bit, what the CPU operators of an int16 model compute; the graph
// reference and the runtime's CPU segments both call them.
//
// Number format: activations are int16 in the 15-bit domain
// [kQ16Min, kQ16Max]; tensor zero points are multiples of 128 (relied on
// only by npu16_value / conv16). Tensors are NHWC, batch 1, contiguous.
// A real multiplier is a Mult16 {m, k}, real ~ m / 2^k.
//
// Notation used below:
//   rhe(x, k)  round half to even of x / 2^k, exact for any integer x
//              (both signs; rhe(-x, k) == -rhe(x, k)); rhe(x, 0) == x.
//   clamp(v, lo, hi) = min(max(v, lo), hi).
//   p          pixel index h * W + w; [p][ch] is element p * C + ch.
//
// The kernels compute in exact integer arithmetic (no floating point except
// in mult16 / mult16_pair and lut16_f32's table), so the results do not
// depend on the compiler, the target or the vectorisation.
//
// Callers validate shapes and parameters; the kernels assume them valid.
// Common preconditions unless stated otherwise: every zero point is in
// [-32768, 32767] (so |x - zp| <= 65535 for any int16 x), every Mult16 has
// 0 <= k <= 62 and any int32 m (mult16 / mult16_pair give 0 <= m < 2^31),
// counts and dimensions are >= 0 and buffers do not overlap.
#ifndef ONEKVM_RKNPU_CPU_OPS16_H
#define ONEKVM_RKNPU_CPU_OPS16_H

#include <cstddef>
#include <cstdint>

namespace rknpu_ref {

constexpr int32_t kQ16Min = -16384, kQ16Max = 16383;

struct Mult16 {
    int32_t m = 0;
    int k = 0;   // real ~ m / 2^k
};

// real == 0 (also -0.0): {0, 0}. real > 0: frexp(real) = f * 2^e with f in
// [0.5, 1); m = llround(f * 2^31), k = 31 - e; if m == 2^31 then m = 2^30,
// k -= 1. Then if k > 62: m = llround(real * 2^62), k = 62 (m may be small
// or 0). Returns false, leaving *out unchanged, if real < 0, real is not
// finite or k < 0 (real >= 2^31 - 0.5).
bool mult16(double real, Mult16 *out);

// Two multipliers with a common k: k (and that m) as mult16 gives for
// max(ra, rb); the other m = llround(r * 2^k), so it is <= the first. Fails
// like mult16 if either value is invalid or k < 0; outputs unchanged then.
bool mult16_pair(double ra, double rb, Mult16 *a, Mult16 *b);

// rhe(v * M.m, M.k), exact. Any int64 v, any int32 m, any k >= 0 (the
// kernels below need k <= 62); results of magnitude above 2^62 saturate to
// +-2^62 (only possible when |v * m| > 2^(62 + k)), so zz + mul_shift(...)
// never overflows.
int64_t mul_shift(int64_t v, Mult16 M);

// clamp(v, kQ16Min, kQ16Max).
inline int16_t sat16(int64_t v)
{
    return int16_t(v < kQ16Min ? kQ16Min : v > kQ16Max ? kQ16Max : v);
}

// out[i] = sat16(zz + mul_shift(x[i] - zx, M)), i < n.
void requant16(size_t n, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out);

// Elementwise add, same shapes (no broadcast). Requires Ma.k == Mb.k == k
// (mult16_pair) and kQ16Min <= lo <= hi <= kQ16Max (activation clamp):
//   out[i] = clamp(zz + rhe((a[i] - za) * Ma.m + (b[i] - zb) * Mb.m, k), lo, hi).
// zz is any int32.
void add16(size_t n, const int16_t *a, int32_t za, Mult16 Ma, const int16_t *b, int32_t zb, Mult16 Mb,
           int32_t zz, int32_t lo, int32_t hi, int16_t *out);

// Multiply by a [1, 1, 1, c] tensor s broadcast over the pixels:
//   out[p][ch] = sat16(zz + mul_shift((x[p][ch] - zx) * (s[ch] - zs), M)).
void mul16_channel(size_t pixels, int c, const int16_t *x, int32_t zx, const int16_t *s, int32_t zs, Mult16 M,
                   int32_t zz, int16_t *out);

// Global average pool, [1, h, w, c] -> [1, 1, 1, c]; the caller folds
// 1 / (h * w) into M:
//   out[ch] = sat16(zz + mul_shift(sum_p (x[p][ch] - zx), M)),
// the sum exact in int64.
void global_avg_pool16(int h, int w, int c, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out);

// Table lookup over the 15-bit domain; table has 32768 entries:
//   out[i] = table[clamp(x[i], kQ16Min, kQ16Max) - kQ16Min].
void lut16(size_t n, const int16_t *x, const int16_t *table, int16_t *out);
// The same with a float table and float output (e.g. dequantised outputs).
void lut16_f32(size_t n, const int16_t *x, const float *table, float *out);

// Per-channel u8 input conversion; tables holds c x 256 entries:
//   out[p][ch] = tables[ch * 256 + x[p][ch]].
void normalize_u8(size_t pixels, int c, const uint8_t *x, const int16_t *tables, int16_t *out);

// Nearest-neighbour upscaling by integer factors fh, fw >= 1; out is
// (ih * fh) x (iw * fw) x c:  out[y][x][ch] = in[y / fh][x / fw][ch].
void resize_nearest16(int ih, int iw, int c, int fh, int fw, const int16_t *x, int16_t *out);

// ONNX DepthToSpace, mode CRD, block b >= 1, c a multiple of b * b; out is
// (h * b) x (w * b) x (c / (b * b)):
//   out[y * b + i][x * b + j][ch] = in[y][x][ch * b * b + i * b + j].
void depth_to_space16(int h, int w, int c, int b, const int16_t *x, int16_t *out);

// Concatenation along the channel axis of count inputs [1, H, W, in_c[i]]
// with the same pixels; out_c == sum in_c[i]. Input i lands in output
// channels [sum_{j<i} in_c[j], ... + in_c[i]); it is copied unchanged when
// identity[i], otherwise requantised as requant16 with (zx[i], M[i], zz):
//   out = sat16(zz + mul_shift(x - zx[i], M[i])).
void concat16_channels(size_t pixels, uint32_t count, const int16_t *const *inputs, const int *in_c,
                       const int32_t *zx, const Mult16 *M, const bool *identity, int32_t zz, int out_c,
                       int16_t *out);

// NPU int16 convolution, modelled exactly as the hardware computes it.
struct Conv16 {
    int in_h = 0, in_w = 0, in_c = 0, out_c = 0;
    int k_h = 1, k_w = 1, stride_h = 1, stride_w = 1;
    int pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
    bool depthwise = false;          // out_c == in_c, weights 1HWC
    int32_t in_zp = 0, out_zp = 0;   // out_zp a multiple of 128
    uint32_t scale = 0, shift = 0;   // OUT_CVT: scale <= 65535, shift <= 60
    int32_t out_min = kQ16Min, out_max = kQ16Max;   // activation clamp

    int out_h() const { return (in_h + pad_top + pad_bottom - k_h) / stride_h + 1; }
    int out_w() const { return (in_w + pad_left + pad_right - k_w) / stride_w + 1; }
};

// The value the NPU's two int8 output passes encode for accumulator acc:
//   e  = rhe(acc * scale, shift) + out_zp
//   hb = rhe(acc * scale, shift + 7) + out_zp / 128
//   value = 16256 if hb >= 127, -16384 if hb <= -128, else e.
// The NPU writes the low byte of e and sat8(hb); merge16 rebuilds value.
// Unsaturated values satisfy |e - 128 * hb| <= 64, so they lie in
// [-16320, 16192]. Any int64 acc, scale < 2^32, shift <= 120, out_zp a
// multiple of 128.
int16_t npu16_value(int64_t acc, uint32_t scale, uint32_t shift, int32_t out_zp);

// out[oy][ox][oc] = clamp(npu16_value(acc, scale, shift, out_zp), out_min, out_max),
//   acc = bias[oc] + sum (in[iy][ix][ic] - in_zp) * w[...]   (int64, exact)
// over taps iy = oy * stride_h - pad_top + ky, ix = ox * stride_w - pad_left + kx
// inside the image (taps in the padding contribute 0) and over ic = 0..in_c-1
// with w[((oc * k_h + ky) * k_w + kx) * in_c + ic] (OHWI); depthwise: only
// ic == oc, w[(ky * k_w + kx) * in_c + oc] (1HWC). bias may be nullptr (0).
// Output out_h() x out_w() x out_c; requires out_h(), out_w() >= 1,
// strides >= 1 and in_zp in [-32768, 32767].
void conv16(const Conv16 &p, const int16_t *in, const int16_t *w, const int32_t *bias, int16_t *out);

// Rebuilds a value from the NPU's two int8 passes (lo = low byte of e,
// hi = sat8(hb)); with b = hi:
//   b == 127  -> 16256
//   b == -128 -> -16384
//   otherwise -> 128 * b + ((((uint8_t)lo - 128 * b + 128) & 255) - 128),
// the value congruent to lo mod 256 in [128 * b - 128, 128 * b + 127].
// merge16((int8_t)(e & 255), sat8(hb)) == npu16_value(acc, ...) for every acc.
inline int16_t merge16(int8_t lo, int8_t hi)
{
    const int32_t b = hi;
    const int32_t v = 128 * b + (((int32_t(uint8_t(lo)) - 128 * b + 128) & 255) - 128);
    return int16_t(b == 127 ? 16256 : b == -128 ? -16384 : v);
}
// out[i] = clamp(merge16(lo[i], hi[i]), out_min, out_max), out_min <= out_max.
void merge16_n(size_t n, const int8_t *lo, const int8_t *hi, int32_t out_min, int32_t out_max, int16_t *out);
// merge16_n over runs: run r merges n values from lo and hi + r * src_stride
// into out + r * dst_stride (strides in elements).
void merge16_runs(size_t runs, size_t n, const int8_t *lo, const int8_t *hi, size_t src_stride, int32_t out_min,
                  int32_t out_max, int16_t *out, size_t dst_stride);

// True when the kernels below have SIMD paths in this build (ARM NEON).
bool ops16_simd();

// Scalar code of the kernels that have SIMD paths. The SIMD paths give the
// same results; tests/rknpu_ops16_simd.cpp checks that on the target.
namespace scalar {
void requant16(size_t n, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out);
void add16(size_t n, const int16_t *a, int32_t za, Mult16 Ma, const int16_t *b, int32_t zb, Mult16 Mb,
           int32_t zz, int32_t lo, int32_t hi, int16_t *out);
void mul16_channel(size_t pixels, int c, const int16_t *x, int32_t zx, const int16_t *s, int32_t zs, Mult16 M,
                   int32_t zz, int16_t *out);
void merge16_n(size_t n, const int8_t *lo, const int8_t *hi, int32_t out_min, int32_t out_max, int16_t *out);
}  // namespace scalar

}  // namespace rknpu_ref

#endif
