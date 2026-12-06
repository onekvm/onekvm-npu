// SPDX-License-Identifier: MIT
// See cpu_ops16.h. Plain integer code: no __int128 (the runtime is built for
// 32-bit ARM), right shifts of negative values are arithmetic (GCC, Clang).
#include "cpu_ops16.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rknpu_ref {

namespace {

constexpr uint64_t kSatMag = uint64_t(1) << 62;

// rhe(a * b, k) for a <= 2^63, b < 2^32, any k; magnitudes above 2^62 give
// 2^62. The product is held in two words, P = p1 * 2^64 + p0 < 2^96.
uint64_t rhe_mul_mag(uint64_t a, uint32_t b, unsigned k)
{
    const uint64_t lo = (a & 0xffffffffu) * b;
    const uint64_t mid = (a >> 32) * b;
    const uint64_t p0 = lo + (mid << 32);
    const uint64_t p1 = (mid >> 32) + (p0 < lo ? 1 : 0);
    if (k == 0)
        return p1 || p0 > kSatMag ? kSatMag : p0;
    if (k >= 128)
        return 0;
    // q = floor(P / 2^k); guard = bit k - 1 of P; sticky = any bit below it.
    uint64_t q, q_hi;
    bool guard, sticky;
    if (k < 64) {
        q = (p0 >> k) | (p1 << (64 - k));
        q_hi = p1 >> k;
        guard = (p0 >> (k - 1)) & 1;
        sticky = (p0 & ((uint64_t(1) << (k - 1)) - 1)) != 0;
    } else {
        q = p1 >> (k - 64);
        q_hi = 0;
        if (k == 64) {
            guard = p0 >> 63;
            sticky = (p0 & ~(uint64_t(1) << 63)) != 0;
        } else {
            guard = (p1 >> (k - 65)) & 1;
            sticky = p0 != 0 || (p1 & ((uint64_t(1) << (k - 65)) - 1)) != 0;
        }
    }
    if (q_hi || q > kSatMag)
        return kSatMag;
    q += guard && (sticky || (q & 1));
    return std::min(q, kSatMag);
}

// rhe(v * (neg ? -mag : mag), k), saturated to +-2^62. Half-even rounding
// is symmetric, so the magnitude is rounded and the sign applied after.
int64_t rhe_mul(int64_t v, bool neg, uint32_t mag, unsigned k)
{
    const uint64_t a = v < 0 ? 0 - uint64_t(v) : uint64_t(v);
    const int64_t q = int64_t(rhe_mul_mag(a, mag, k));
    return (v < 0) != neg ? -q : q;
}

// rhe(x, k) for any int64 x and 0 <= k <= 62, branch-free:
// q = floor(x / 2^k), r = x - q * 2^k in [0, 2^k), round up when r > half
// or r == half and q is odd. For k == 0, half = 1 > r = 0.
struct Rhe {
    int k;
    int64_t mask, half;
    explicit Rhe(int k_) : k(k_), mask((int64_t(1) << k_) - 1), half(k_ ? int64_t(1) << (k_ - 1) : 1) {}
    int64_t operator()(int64_t x) const
    {
        const int64_t q = x >> k;
        const int64_t r = x & mask;
        return q + (int64_t(r > half) | (int64_t(r == half) & q & 1));
    }
};

// zz + v clamped to the 15-bit domain, without overflow for any int64 v.
struct Sat16Offset {
    int64_t lo, hi;
    int32_t zz;
    explicit Sat16Offset(int32_t zz_) : lo(int64_t(kQ16Min) - zz_), hi(int64_t(kQ16Max) - zz_), zz(zz_) {}
    int16_t operator()(int64_t v) const { return int16_t((v < lo ? lo : v > hi ? hi : v) + zz); }
};

inline int32_t merge_value(int8_t lo, int8_t hi)
{
    const int32_t b = hi;
    const int32_t v = 128 * b + (((int32_t(uint8_t(lo)) - 128 * b + 128) & 255) - 128);
    return b == 127 ? 16256 : b == -128 ? -16384 : v;
}

}  // namespace

bool mult16(double real, Mult16 *out)
{
    if (!std::isfinite(real) || real < 0)
        return false;
    if (real == 0) {
        *out = Mult16{0, 0};
        return true;
    }
    int e;
    const double f = std::frexp(real, &e);
    long long m = std::llround(std::ldexp(f, 31));
    int k = 31 - e;
    if (m == (1ll << 31)) {
        m = 1ll << 30;
        k -= 1;
    }
    if (k > 62) {
        m = std::llround(std::ldexp(real, 62));
        k = 62;
    }
    if (k < 0)
        return false;
    *out = Mult16{int32_t(m), k};
    return true;
}

bool mult16_pair(double ra, double rb, Mult16 *a, Mult16 *b)
{
    Mult16 ma, mb;
    if (!mult16(ra, &ma) || !mult16(rb, &mb))
        return false;
    const bool a_larger = ra >= rb;
    const Mult16 larger = a_larger ? ma : mb;
    const Mult16 other{int32_t(std::llround(std::ldexp(a_larger ? rb : ra, larger.k))), larger.k};
    *a = a_larger ? larger : other;
    *b = a_larger ? other : larger;
    return true;
}

int64_t mul_shift(int64_t v, Mult16 M)
{
    const uint32_t mag = M.m < 0 ? 0u - uint32_t(M.m) : uint32_t(M.m);
    return rhe_mul(v, M.m < 0, mag, unsigned(M.k));
}

namespace scalar {

// |x - zx| <= 65535 and |m| <= 2^31: the product stays below 2^47.
void requant16(size_t n, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out)
{
    const Rhe rhe(M.k);
    const Sat16Offset sat(zz);
    const int64_t m = M.m;
    for (size_t i = 0; i < n; i++)
        out[i] = sat(rhe((int32_t(x[i]) - zx) * m));
}

// Each product is below 2^47 in magnitude, the sum below 2^48.
void add16(size_t n, const int16_t *a, int32_t za, Mult16 Ma, const int16_t *b, int32_t zb, Mult16 Mb,
           int32_t zz, int32_t lo, int32_t hi, int16_t *out)
{
    const Rhe rhe(Ma.k);
    const int64_t ma = Ma.m, mb = Mb.m;
    for (size_t i = 0; i < n; i++) {
        const int64_t v = zz + rhe((int32_t(a[i]) - za) * ma + (int32_t(b[i]) - zb) * mb);
        out[i] = int16_t(v < lo ? lo : v > hi ? hi : v);
    }
}

// |(x - zx) * (s - zs)| <= 65535^2 and |m| <= 2^31: below 2^63 - 2^47.
void mul16_channel(size_t pixels, int c, const int16_t *x, int32_t zx, const int16_t *s, int32_t zs, Mult16 M,
                   int32_t zz, int16_t *out)
{
    const Rhe rhe(M.k);
    const Sat16Offset sat(zz);
    for (size_t p = 0; p < pixels; p++) {
        const int16_t *xp = x + p * size_t(c);
        int16_t *op = out + p * size_t(c);
        for (int ch = 0; ch < c; ch++) {
            const int64_t ds = int64_t(int32_t(s[ch]) - zs) * M.m;   // |ds| <= 65535 * 2^31
            op[ch] = sat(rhe((int32_t(xp[ch]) - zx) * ds));
        }
    }
}

}  // namespace scalar

void global_avg_pool16(int h, int w, int c, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out)
{
    const size_t pixels = size_t(h) * size_t(w);
    // Channels in blocks so the pixel loop runs over contiguous memory.
    constexpr int kBlock = 64;
    int64_t sum[kBlock];
    for (int c0 = 0; c0 < c; c0 += kBlock) {
        const int nc = std::min(kBlock, c - c0);
        for (int j = 0; j < nc; j++)
            sum[j] = 0;
        for (size_t p = 0; p < pixels; p++) {
            const int16_t *xp = x + p * size_t(c) + c0;
            for (int j = 0; j < nc; j++)
                sum[j] += xp[j];
        }
        for (int j = 0; j < nc; j++)
            out[c0 + j] = sat16(zz + mul_shift(sum[j] - int64_t(pixels) * zx, M));
    }
}

void lut16(size_t n, const int16_t *x, const int16_t *table, int16_t *out)
{
    for (size_t i = 0; i < n; i++) {
        const int32_t v = x[i];
        out[i] = table[(v < kQ16Min ? kQ16Min : v > kQ16Max ? kQ16Max : v) - kQ16Min];
    }
}

void lut16_f32(size_t n, const int16_t *x, const float *table, float *out)
{
    for (size_t i = 0; i < n; i++) {
        const int32_t v = x[i];
        out[i] = table[(v < kQ16Min ? kQ16Min : v > kQ16Max ? kQ16Max : v) - kQ16Min];
    }
}

void normalize_u8(size_t pixels, int c, const uint8_t *x, const int16_t *tables, int16_t *out)
{
    for (size_t p = 0; p < pixels; p++) {
        const uint8_t *xp = x + p * size_t(c);
        int16_t *op = out + p * size_t(c);
        for (int ch = 0; ch < c; ch++)
            op[ch] = tables[ch * 256 + xp[ch]];
    }
}

void resize_nearest16(int ih, int iw, int c, int fh, int fw, const int16_t *x, int16_t *out)
{
    const size_t pixel = size_t(c) * sizeof(int16_t);
    const size_t out_row = size_t(iw) * size_t(fw) * size_t(c);
    if (!out_row)
        return;
    for (int y = 0; y < ih; y++) {
        const int16_t *src = x + size_t(y) * size_t(iw) * size_t(c);
        int16_t *row = out + size_t(y) * size_t(fh) * out_row;
        int16_t *d = row;
        for (int ix = 0; ix < iw; ix++)
            for (int j = 0; j < fw; j++, d += c)
                std::memcpy(d, src + size_t(ix) * size_t(c), pixel);
        for (int i = 1; i < fh; i++)
            std::memcpy(row + size_t(i) * out_row, row, out_row * sizeof(int16_t));
    }
}

void depth_to_space16(int h, int w, int c, int b, const int16_t *x, int16_t *out)
{
    const size_t bb = size_t(b) * size_t(b), oc = size_t(c) / bb, ow = size_t(w) * size_t(b);
    for (int y = 0; y < h; y++)
        for (int i = 0; i < b; i++)
            for (int ix = 0; ix < w; ix++)
                for (int j = 0; j < b; j++) {
                    const size_t pix = size_t(y) * size_t(w) + size_t(ix);
                    const int16_t *s = x + pix * size_t(c) + size_t(i * b + j);
                    int16_t *d = out + (size_t(y * b + i) * ow + size_t(ix * b + j)) * oc;
                    for (size_t ch = 0; ch < oc; ch++)
                        d[ch] = s[ch * bb];
                }
}

void concat16_channels(size_t pixels, uint32_t count, const int16_t *const *inputs, const int *in_c,
                       const int32_t *zx, const Mult16 *M, const bool *identity, int32_t zz, int out_c,
                       int16_t *out)
{
    size_t offset = 0;
    for (uint32_t i = 0; i < count; i++) {
        const size_t ci = size_t(in_c[i]);
        if (!ci)
            continue;   // nothing to copy (and the pointer may be null)
        for (size_t p = 0; p < pixels; p++) {
            const int16_t *src = inputs[i] + p * ci;
            int16_t *dst = out + p * size_t(out_c) + offset;
            if (identity[i])
                std::memcpy(dst, src, ci * sizeof(int16_t));
            else
                requant16(ci, src, zx[i], M[i], zz, dst);
        }
        offset += ci;
    }
}

int16_t npu16_value(int64_t acc, uint32_t scale, uint32_t shift, int32_t out_zp)
{
    // hb first: e only fits when hb does not saturate.
    const int64_t hb = rhe_mul(acc, false, scale, shift + 7) + out_zp / 128;
    if (hb >= 127)
        return 16256;
    if (hb <= -128)
        return -16384;
    return int16_t(rhe_mul(acc, false, scale, shift) + out_zp);
}

// |x - in_zp| <= 65535 and |w| <= 32768: each product fits in int32.
void conv16(const Conv16 &p, const int16_t *in, const int16_t *w, const int32_t *bias, int16_t *out)
{
    const int oh = p.out_h(), ow = p.out_w();
    const int32_t zp = p.in_zp;
    const size_t ic_n = size_t(p.in_c), tap_n = size_t(p.k_h) * size_t(p.k_w) * ic_n;
    auto pixel = [&](int iy, int ix) { return in + (size_t(iy) * size_t(p.in_w) + size_t(ix)) * ic_n; };
    auto store = [&](int16_t *o, int oc, int64_t a) {
        const int32_t v = npu16_value(a, p.scale, p.shift, p.out_zp);
        o[oc] = int16_t(v < p.out_min ? p.out_min : v > p.out_max ? p.out_max : v);
    };
    std::vector<int64_t> acc(p.depthwise ? ic_n : 0);
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++) {
            // Taps [ky0, ky1) x [kx0, kx1) fall inside the image.
            const int y0 = oy * p.stride_h - p.pad_top, x0 = ox * p.stride_w - p.pad_left;
            const int ky0 = std::max(0, -y0), ky1 = std::min(p.k_h, p.in_h - y0);
            const int kx0 = std::max(0, -x0), kx1 = std::min(p.k_w, p.in_w - x0);
            int16_t *o = out + (size_t(oy) * size_t(ow) + size_t(ox)) * size_t(p.out_c);
            if (p.depthwise) {
                for (size_t ch = 0; ch < ic_n; ch++)
                    acc[ch] = bias ? bias[ch] : 0;
                for (int ky = ky0; ky < ky1; ky++)
                    for (int kx = kx0; kx < kx1; kx++) {
                        const int16_t *src = pixel(y0 + ky, x0 + kx);
                        const int16_t *wt = w + (size_t(ky) * size_t(p.k_w) + size_t(kx)) * ic_n;
                        for (size_t ch = 0; ch < ic_n; ch++)
                            acc[ch] += (int32_t(src[ch]) - zp) * int32_t(wt[ch]);
                    }
                for (int oc = 0; oc < p.out_c; oc++)
                    store(o, oc, acc[size_t(oc)]);
                continue;
            }
            for (int oc = 0; oc < p.out_c; oc++) {
                const int16_t *wo = w + size_t(oc) * tap_n;
                int64_t a = bias ? bias[oc] : 0;
                for (int ky = ky0; ky < ky1; ky++)
                    for (int kx = kx0; kx < kx1; kx++) {
                        const int16_t *src = pixel(y0 + ky, x0 + kx);
                        const int16_t *wt = wo + (size_t(ky) * size_t(p.k_w) + size_t(kx)) * ic_n;
                        int64_t dot = 0;
                        for (size_t ic = 0; ic < ic_n; ic++)
                            dot += (int32_t(src[ic]) - zp) * int32_t(wt[ic]);
                        a += dot;
                    }
                store(o, oc, a);
            }
        }
}


void scalar::merge16_n(size_t n, const int8_t *lo, const int8_t *hi, int32_t out_min, int32_t out_max,
                       int16_t *out)
{
    for (size_t i = 0; i < n; i++) {
        const int32_t v = merge_value(lo[i], hi[i]);
        out[i] = int16_t(v < out_min ? out_min : v > out_max ? out_max : v);
    }
}

// SIMD paths. Same arithmetic as the scalar code: products and sums in
// int64 lanes (|v| < 2^63, see the scalar comments), rhe(v, k) as
// q + ((r + 2^(k-1) - 1 + (q & 1)) >> k) with q = v >> k, r = v - q * 2^k,
// which cannot overflow; the int64 result is narrowed with saturation to
// int32, clamped to [lo - zz, hi - zz] and zz added. Each wrapper falls back
// to the scalar code where a parameter is outside what the lanes hold.
#if defined(__ARM_NEON)
namespace {

struct RheV {
    int64x2_t sh, mask, hm1, pm;
    explicit RheV(int k)
        : sh(vdupq_n_s64(-k)), mask(vdupq_n_s64((int64_t(1) << k) - 1)),
          hm1(vdupq_n_s64(k ? (int64_t(1) << (k - 1)) - 1 : 0)), pm(vdupq_n_s64(k ? 1 : 0))
    {
    }
    int64x2_t operator()(int64x2_t v) const
    {
        const int64x2_t q = vshlq_s64(v, sh);
        const int64x2_t t = vaddq_s64(vaddq_s64(vandq_s64(v, mask), hm1), vandq_s64(q, pm));
        return vaddq_s64(q, vshlq_s64(t, sh));
    }
};

// zz + clamp(sat32(v), lo - zz, hi - zz) for the four lanes of v0, v1.
struct FinishV {
    int32x4_t mn, mx, zz;
    FinishV(int32_t lo, int32_t hi, int32_t zz_) : mn(vdupq_n_s32(lo - zz_)), mx(vdupq_n_s32(hi - zz_)), zz(vdupq_n_s32(zz_)) {}
    int16x4_t operator()(int64x2_t v0, int64x2_t v1) const
    {
        const int32x4_t v = vminq_s32(vmaxq_s32(vcombine_s32(vqmovn_s64(v0), vqmovn_s64(v1)), mn), mx);
        return vmovn_s32(vaddq_s32(v, zz));
    }
};

// lo - zz and hi - zz fit int32 and the clamped values fit int16 after zz.
bool finish_ok(int32_t lo, int32_t hi, int32_t zz)
{
    return lo >= -32768 && hi <= 32767 && lo <= hi && zz >= -(1 << 30) && zz <= (1 << 30);
}

inline int32x4_t widen_sub(int16x4_t x, int32x4_t z) { return vsubq_s32(vmovl_s16(x), z); }

inline int16x8_t merge8(int8x8_t lo, int8x8_t hi, int16x8_t mn, int16x8_t mx)
{
    const int16x8_t b = vmovl_s8(hi);
    const int16x8_t l = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_s8(lo)));
    const int16x8_t b128 = vshlq_n_s16(b, 7);
    const int16x8_t t = vsubq_s16(vandq_s16(vaddq_s16(vsubq_s16(l, b128), vdupq_n_s16(128)), vdupq_n_s16(255)),
                                  vdupq_n_s16(128));
    int16x8_t v = vaddq_s16(b128, t);
    v = vbslq_s16(vceqq_s16(b, vdupq_n_s16(127)), vdupq_n_s16(16256), v);
    v = vbslq_s16(vceqq_s16(b, vdupq_n_s16(-128)), vdupq_n_s16(-16384), v);
    return vminq_s16(vmaxq_s16(v, mn), mx);
}

}  // namespace

bool ops16_simd() { return true; }

void requant16(size_t n, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out)
{
    if (!finish_ok(kQ16Min, kQ16Max, zz))
        return scalar::requant16(n, x, zx, M, zz, out);
    const RheV rhe(M.k);
    const FinishV fin(kQ16Min, kQ16Max, zz);
    const int32x4_t z = vdupq_n_s32(zx);
    const int32x2_t m = vdup_n_s32(M.m);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const int16x8_t v = vld1q_s16(x + i);
        const int32x4_t d0 = widen_sub(vget_low_s16(v), z), d1 = widen_sub(vget_high_s16(v), z);
        const int16x4_t o0 = fin(rhe(vmull_s32(vget_low_s32(d0), m)), rhe(vmull_s32(vget_high_s32(d0), m)));
        const int16x4_t o1 = fin(rhe(vmull_s32(vget_low_s32(d1), m)), rhe(vmull_s32(vget_high_s32(d1), m)));
        vst1q_s16(out + i, vcombine_s16(o0, o1));
    }
    scalar::requant16(n - i, x + i, zx, M, zz, out + i);
}

void add16(size_t n, const int16_t *a, int32_t za, Mult16 Ma, const int16_t *b, int32_t zb, Mult16 Mb, int32_t zz,
           int32_t lo, int32_t hi, int16_t *out)
{
    if (!finish_ok(lo, hi, zz))
        return scalar::add16(n, a, za, Ma, b, zb, Mb, zz, lo, hi, out);
    const RheV rhe(Ma.k);
    const FinishV fin(lo, hi, zz);
    const int32x4_t zav = vdupq_n_s32(za), zbv = vdupq_n_s32(zb);
    const int32x2_t ma = vdup_n_s32(Ma.m), mb = vdup_n_s32(Mb.m);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const int16x8_t av = vld1q_s16(a + i), bv = vld1q_s16(b + i);
        const int32x4_t a0 = widen_sub(vget_low_s16(av), zav), a1 = widen_sub(vget_high_s16(av), zav);
        const int32x4_t b0 = widen_sub(vget_low_s16(bv), zbv), b1 = widen_sub(vget_high_s16(bv), zbv);
        const int64x2_t v0 = vmlal_s32(vmull_s32(vget_low_s32(a0), ma), vget_low_s32(b0), mb);
        const int64x2_t v1 = vmlal_s32(vmull_s32(vget_high_s32(a0), ma), vget_high_s32(b0), mb);
        const int64x2_t v2 = vmlal_s32(vmull_s32(vget_low_s32(a1), ma), vget_low_s32(b1), mb);
        const int64x2_t v3 = vmlal_s32(vmull_s32(vget_high_s32(a1), ma), vget_high_s32(b1), mb);
        vst1q_s16(out + i, vcombine_s16(fin(rhe(v0), rhe(v1)), fin(rhe(v2), rhe(v3))));
    }
    scalar::add16(n - i, a + i, za, Ma, b + i, zb, Mb, zz, lo, hi, out + i);
}

// (x - zx) * ds with ds = (s - zs) * m split as dh * 2^16 + dl, dl in
// [0, 2^16): |x - zx| <= 65535 and |dh| < 2^31, so both products fit an
// int64 lane, and (x - zx) * dh * 2^16 = (x - zx) * ds - (x - zx) * dl
// stays below 2^63 like the scalar product.
void mul16_channel(size_t pixels, int c, const int16_t *x, int32_t zx, const int16_t *s, int32_t zs, Mult16 M,
                   int32_t zz, int16_t *out)
{
    const int c4 = c & ~3;
    if (!finish_ok(kQ16Min, kQ16Max, zz) || c4 == 0)
        return scalar::mul16_channel(pixels, c, x, zx, s, zs, M, zz, out);
    std::vector<int32_t> dh(static_cast<size_t>(c4)), dl(static_cast<size_t>(c4));
    for (int ch = 0; ch < c4; ch++) {
        const int64_t ds = int64_t(int32_t(s[ch]) - zs) * M.m;
        dh[size_t(ch)] = int32_t(ds >> 16);
        dl[size_t(ch)] = int32_t(ds & 0xffff);
    }
    const RheV rhe(M.k);
    const FinishV fin(kQ16Min, kQ16Max, zz);
    const Rhe r(M.k);   // channels past the last multiple of 4
    const Sat16Offset sat(zz);
    const int32x4_t z = vdupq_n_s32(zx);
    for (size_t p = 0; p < pixels; p++) {
        const int16_t *xp = x + p * size_t(c);
        int16_t *op = out + p * size_t(c);
        for (int ch = 0; ch < c4; ch += 4) {
            const int32x4_t d = widen_sub(vld1_s16(xp + ch), z);
            const int32x4_t h = vld1q_s32(dh.data() + ch), l = vld1q_s32(dl.data() + ch);
            const int64x2_t v0 = vaddq_s64(vshlq_n_s64(vmull_s32(vget_low_s32(d), vget_low_s32(h)), 16),
                                           vmull_s32(vget_low_s32(d), vget_low_s32(l)));
            const int64x2_t v1 = vaddq_s64(vshlq_n_s64(vmull_s32(vget_high_s32(d), vget_high_s32(h)), 16),
                                           vmull_s32(vget_high_s32(d), vget_high_s32(l)));
            vst1_s16(op + ch, fin(rhe(v0), rhe(v1)));
        }
        for (int ch = c4; ch < c; ch++)
            op[ch] = sat(r((int32_t(xp[ch]) - zx) * (int64_t(int32_t(s[ch]) - zs) * M.m)));
    }
}

void merge16_n(size_t n, const int8_t *lo, const int8_t *hi, int32_t out_min, int32_t out_max, int16_t *out)
{
    merge16_runs(1, n, lo, hi, 0, out_min, out_max, out, 0);
}

void merge16_runs(size_t runs, size_t n, const int8_t *lo, const int8_t *hi, size_t src_stride, int32_t out_min,
                  int32_t out_max, int16_t *out, size_t dst_stride)
{
    const size_t n8 = n & ~size_t(7);
    const bool clamp16 = out_min >= -32768 && out_max <= 32767, simd = clamp16 && n8;
    const int16x8_t mn = vdupq_n_s16(int16_t(clamp16 ? out_min : 0)), mx = vdupq_n_s16(int16_t(clamp16 ? out_max : 0));
    size_t r = 0;
    if (clamp16 && n == 4 && src_stride == 4)   // runs of 4 back to back: two per vector
        for (; r + 2 <= runs; r += 2, lo += 8, hi += 8, out += 2 * dst_stride) {
            const int16x8_t v = merge8(vld1_s8(lo), vld1_s8(hi), mn, mx);
            vst1_s16(out, vget_low_s16(v));
            vst1_s16(out + dst_stride, vget_high_s16(v));
        }
    for (; r < runs; r++, lo += src_stride, hi += src_stride, out += dst_stride) {
        size_t i = 0;
        if (simd)
            for (; i < n8; i += 8)
                vst1q_s16(out + i, merge8(vld1_s8(lo + i), vld1_s8(hi + i), mn, mx));
        scalar::merge16_n(n - i, lo + i, hi + i, out_min, out_max, out + i);
    }
}
#else
bool ops16_simd() { return false; }

void requant16(size_t n, const int16_t *x, int32_t zx, Mult16 M, int32_t zz, int16_t *out)
{
    scalar::requant16(n, x, zx, M, zz, out);
}

void add16(size_t n, const int16_t *a, int32_t za, Mult16 Ma, const int16_t *b, int32_t zb, Mult16 Mb, int32_t zz,
           int32_t lo, int32_t hi, int16_t *out)
{
    scalar::add16(n, a, za, Ma, b, zb, Mb, zz, lo, hi, out);
}

void mul16_channel(size_t pixels, int c, const int16_t *x, int32_t zx, const int16_t *s, int32_t zs, Mult16 M,
                   int32_t zz, int16_t *out)
{
    scalar::mul16_channel(pixels, c, x, zx, s, zs, M, zz, out);
}

void merge16_n(size_t n, const int8_t *lo, const int8_t *hi, int32_t out_min, int32_t out_max, int16_t *out)
{
    scalar::merge16_n(n, lo, hi, out_min, out_max, out);
}

void merge16_runs(size_t runs, size_t n, const int8_t *lo, const int8_t *hi, size_t src_stride, int32_t out_min,
                  int32_t out_max, int16_t *out, size_t dst_stride)
{
    for (size_t r = 0; r < runs; r++, lo += src_stride, hi += src_stride, out += dst_stride)
        scalar::merge16_n(n, lo, hi, out_min, out_max, out);
}
#endif

}  // namespace rknpu_ref
