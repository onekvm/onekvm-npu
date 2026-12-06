// SPDX-License-Identifier: MIT
// Host tests of the int16 CPU kernels (cpu_ops16.h). Every kernel is
// checked against an independent implementation written here: rounding by
// integer division and remainder (128-bit where needed) instead of masks
// and guard bits, mult16 by searching the largest usable k instead of
// frexp, layouts by scattering inputs instead of gathering outputs, conv16
// on a copy of the image padded with the zero point instead of bounds
// checks. Shapes and parameters are random with fixed seeds, plus edge
// cases: rounding ties of both signs, saturation at both ends, k = 0 and
// k = 62, zero multipliers, zero points +-16384, 1x1 images, padding on
// every side, stride 2, depthwise. merge16 is checked exhaustively over
// every (e, hb) pair an accumulator can produce.
#include "cpu_ops16.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef __SIZEOF_INT128__
#error "the reference in this test needs __int128 (host only)"
#endif

using namespace rknpu_ref;
typedef __int128 i128;

static int g_fail = 0, g_checks = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        g_checks++;                                                                    \
        if (!(cond)) {                                                                 \
            g_fail++;                                                                  \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                              \
    } while (0)
#define CHECK_EQ(a, b)                                                                         \
    do {                                                                                       \
        g_checks++;                                                                            \
        const long long va_ = (long long)(a), vb_ = (long long)(b);                            \
        if (va_ != vb_) {                                                                      \
            g_fail++;                                                                          \
            std::fprintf(stderr, "%s:%d: %s == %lld, expected %s == %lld\n", __FILE__, __LINE__, #a, \
                         va_, #b, vb_);                                                        \
        }                                                                                      \
    } while (0)

// A loop of comparisons counts as one check; the first mismatches are
// printed with up to three context values.
class Compare {
public:
    Compare(const char *what, int line) : what_(what), line_(line) {}
    ~Compare()
    {
        g_checks++;
        if (bad_) {
            g_fail++;
            std::fprintf(stderr, "%s:%d: %s: %lld of %lld results differ\n", __FILE__, line_, what_, bad_,
                         n_);
        }
    }
    bool operator()(long long got, long long want, long long c0 = 0, long long c1 = 0, long long c2 = 0)
    {
        n_++;
        if (got == want)
            return true;
        if (bad_++ < 5)
            std::fprintf(stderr, "%s:%d: %s: got %lld, expected %lld (%lld, %lld, %lld)\n", __FILE__, line_,
                         what_, got, want, c0, c1, c2);
        return false;
    }
    long long count() const { return n_; }

private:
    const char *what_;
    int line_;
    long long n_ = 0, bad_ = 0;
};
#define COMPARE(var, what) Compare var(what, __LINE__)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint32_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
    uint64_t next64() { return uint64_t(next()) << 32 | next(); }
    int32_t range(int32_t lo, int32_t hi) { return lo + int32_t(next() % uint32_t(hi - lo + 1)); }
    // Uniform in (-2^bits, 2^bits), bits <= 63.
    int64_t bits(int bits)
    {
        const uint64_t mag = bits ? next64() >> (64 - bits) : 0;
        return next() & 1 ? -int64_t(mag) : int64_t(mag);
    }
};

}  // namespace

// ------------------------------------------------------------ reference

// Round half to even of x / 2^k by division: floor quotient and remainder,
// then compare twice the remainder with the divisor. k <= 125, |x| < 2^125.
static i128 ref_rhe(i128 x, int k)
{
    if (k == 0)
        return x;
    if (k < 62 && x >= INT64_MIN / 2 && x <= INT64_MAX / 2) {   // the same in int64, faster
        const int64_t d = int64_t(1) << k, v = int64_t(x);
        int64_t q = v / d, r = v % d;
        if (r < 0) {
            q -= 1;
            r += d;
        }
        if (2 * r > d || (2 * r == d && q % 2 != 0))
            q += 1;
        return q;
    }
    const i128 d = i128(1) << k;
    i128 q = x / d, r = x % d;
    if (r < 0) {
        q -= 1;
        r += d;
    }
    if (2 * r > d || (2 * r == d && q % 2 != 0))
        q += 1;
    return q;
}

static int64_t ref_mul_shift(int64_t v, Mult16 M)
{
    const i128 q = ref_rhe(i128(v) * M.m, M.k), lim = i128(1) << 62;
    return int64_t(q > lim ? lim : q < -lim ? -lim : q);
}

static int16_t ref_sat16(i128 v) { return int16_t(v < -16384 ? -16384 : v > 16383 ? 16383 : v); }
static int32_t ref_clamp(i128 v, int32_t lo, int32_t hi) { return int32_t(v < lo ? lo : v > hi ? hi : v); }
static int8_t ref_sat8(i128 v) { return int8_t(v < -128 ? -128 : v > 127 ? 127 : v); }
static int8_t low_byte(i128 v) { return int8_t(uint8_t(uint64_t(v) & 0xff)); }

static int16_t ref_requant(int32_t x, int32_t zx, Mult16 M, int32_t zz)
{
    return ref_sat16(zz + ref_rhe(i128(x - zx) * M.m, M.k));
}

// mult16: the largest k <= 62 for which m = llround(real * 2^k) < 2^31.
static bool ref_mult16(double real, Mult16 *out)
{
    if (!(real >= 0) || std::isinf(real))
        return false;
    if (real == 0) {
        *out = {0, 0};
        return true;
    }
    for (int k = 62; k >= 0; k--) {
        const double v = std::ldexp(real, k);
        if (v < 2147483647.5) {   // llround(v) < 2^31
            *out = {int32_t(std::llround(v)), k};
            return true;
        }
    }
    return false;
}

// The NPU's two passes for acc, and the value they stand for.
struct NpuPasses {
    i128 e, hb;
    int16_t value;
};

static NpuPasses ref_npu16(int64_t acc, uint32_t scale, uint32_t shift, int32_t zp)
{
    const i128 p = i128(acc) * scale;
    NpuPasses r;
    r.e = ref_rhe(p, int(shift)) + zp;
    r.hb = ref_rhe(p, int(shift) + 7) + zp / 128;
    r.value = r.hb >= 127 ? 16256 : r.hb <= -128 ? -16384 : int16_t(r.e);
    return r;
}

// ------------------------------------------------------------ random data

static int16_t random_act(Rng &r)
{
    switch (r.next() % 16) {
    case 0: return kQ16Min;
    case 1: return kQ16Max;
    case 2: return int16_t(r.next());   // any int16, also outside the domain
    default: return int16_t(r.range(kQ16Min, kQ16Max));
    }
}

static std::vector<int16_t> random_acts(Rng &r, size_t n)
{
    std::vector<int16_t> v(n);
    for (auto &x : v)
        x = random_act(r);
    return v;
}

static int32_t random_zp(Rng &r)
{
    switch (r.next() % 8) {
    case 0: return -16384;
    case 1: return 16384;
    case 2: return 0;
    case 3: return r.next() % 2 ? -32768 : 32767;   // the ends of the precondition
    default: return 128 * r.range(-128, 128);
    }
}

// An accumulator that lands near the output range for (scale, shift), or
// anywhere in int64.
static int64_t random_acc(Rng &r, uint32_t scale, uint32_t shift, bool near)
{
    if (!near)
        return r.bits(r.range(0, 63));
    const int scale_bits = 64 - __builtin_clzll(uint64_t(scale) | 1);
    return r.bits(std::max(0, std::min(63, int(shift) + 15 - scale_bits + r.range(-2, 2))));
}

static Mult16 random_mult(Rng &r)
{
    Mult16 m;
    switch (r.next() % 10) {
    case 0: return {0, 0};
    case 1: return {0, r.range(0, 62)};
    case 2: return {int32_t(r.next() & 0x7fffffff), 0};                // k = 0
    case 3: mult16(std::ldexp(1 + r.next() % 4096 / 4096.0, -32 - r.range(0, 30)), &m); return m;   // k = 62
    case 4: return {r.range(1, 7), r.range(1, 3)};                      // many ties
    default: mult16(std::ldexp(1 + r.next() % 1000000 / 1e6, r.range(-24, 6)), &m); return m;
    }
}

// ------------------------------------------------------------ tests

static void test_mult16()
{
    Mult16 m;
    CHECK(mult16(0.5, &m));
    CHECK_EQ(m.m, 1 << 30);
    CHECK_EQ(m.k, 31);
    CHECK(mult16(1.0, &m));
    CHECK_EQ(m.m, 1 << 30);
    CHECK_EQ(m.k, 30);
    CHECK(mult16(0.75, &m));
    CHECK_EQ(m.m, 3 << 29);
    CHECK_EQ(m.k, 31);
    // f * 2^31 rounds up to 2^31: m = 2^30 with one bit less of shift.
    CHECK(mult16(1 - std::ldexp(1, -40), &m));
    CHECK_EQ(m.m, 1 << 30);
    CHECK_EQ(m.k, 30);
    // k = 0 at the top of the range; 2^31 - 0.5 rounds to 2^31 at k = -1.
    CHECK(mult16(std::ldexp(1, 30), &m));
    CHECK_EQ(m.m, 1 << 30);
    CHECK_EQ(m.k, 0);
    CHECK(mult16(std::nextafter(2147483647.5, 0), &m));
    CHECK_EQ(m.m, INT32_MAX);
    CHECK_EQ(m.k, 0);
    m = {7, 9};
    CHECK(!mult16(2147483647.5, &m));
    CHECK(!mult16(1e300, &m));
    CHECK(!mult16(-0.25, &m));
    CHECK(!mult16(NAN, &m));
    CHECK(!mult16(INFINITY, &m));
    CHECK_EQ(m.m, 7);   // unchanged on failure
    CHECK_EQ(m.k, 9);
    CHECK(mult16(-0.0, &m));
    CHECK_EQ(m.m, 0);
    CHECK_EQ(m.k, 0);
    // Below 2^-32 k stays 62 and m shrinks: 2^-40 -> 2^22, 2^-63 -> 0.5 -> 1
    // (llround), 2^-64 -> 0.
    CHECK(mult16(std::ldexp(1, -40), &m));
    CHECK_EQ(m.m, 1 << 22);
    CHECK_EQ(m.k, 62);
    CHECK(mult16(std::ldexp(1, -32), &m));
    CHECK_EQ(m.m, 1 << 30);
    CHECK_EQ(m.k, 62);
    CHECK(mult16(std::ldexp(1, -63), &m));
    CHECK_EQ(m.m, 1);
    CHECK_EQ(m.k, 62);
    CHECK(mult16(std::ldexp(1, -64), &m));
    CHECK_EQ(m.m, 0);
    CHECK_EQ(m.k, 62);
    CHECK(mult16(4.9e-324, &m));
    CHECK_EQ(m.m, 0);
    CHECK_EQ(m.k, 62);

    Rng r(1601);
    COMPARE(single, "mult16 vs search");
    COMPARE(pair, "mult16_pair vs search");
    for (int i = 0; i < 200000; i++) {
        double v;
        switch (i % 4) {
        case 0: v = std::ldexp(double(r.next64() >> 11) / 9007199254740992.0, r.range(-90, 34)); break;
        case 1: v = std::ldexp(1, r.range(-90, 34)); break;
        case 2:   // around the rounding of f * 2^31 to 2^31
            v = double((uint64_t(1) << 31) - r.range(0, 3)) - 0.5 * r.range(0, 2);
            v = std::ldexp(v, r.range(-80, 0));
            break;
        default: v = double(r.next()) / (r.next() | 1); break;
        }
        Mult16 got{-1, -1}, want{-1, -1};
        const bool ok = mult16(v, &got), ok_ref = ref_mult16(v, &want);
        single(ok, ok_ref, i);
        if (ok && ok_ref) {
            single(got.m, want.m, i);
            single(got.k, want.k, i);
        }

        const double w = i % 7 == 0 ? v : i % 7 == 1 ? 0.0 : v * (r.next() % 3000) / 1000.0;
        Mult16 a{-1, -1}, b{-1, -1}, big;
        const bool okp = mult16_pair(v, w, &a, &b);
        const bool okp_ref = ref_mult16(v, &big) && ref_mult16(w, &big) && ref_mult16(std::max(v, w), &big);
        pair(okp, okp_ref, i);
        if (okp && okp_ref) {
            pair(a.k, big.k, i);
            pair(b.k, big.k, i);
            pair(a.m, std::llround(std::ldexp(v, big.k)), i);
            pair(b.m, std::llround(std::ldexp(w, big.k)), i);
            pair(std::max(a.m, b.m), big.m, i);
        }
    }
    Mult16 a, b;
    CHECK(mult16_pair(0, 0, &a, &b));
    CHECK(a.m == 0 && a.k == 0 && b.m == 0 && b.k == 0);
    CHECK(mult16_pair(0.25, 0.75, &a, &b));
    CHECK(a.m == 1 << 29 && b.m == 3 << 29 && a.k == 31 && b.k == 31);
    CHECK(!mult16_pair(0.25, -1, &a, &b));
    CHECK(!mult16_pair(NAN, 0.5, &a, &b));
    CHECK(!mult16_pair(0.5, 3e9, &a, &b));
}

static void test_mul_shift()
{
    // Ties go to the even neighbour, symmetrically for negative values.
    CHECK_EQ(mul_shift(1, {1, 1}), 0);
    CHECK_EQ(mul_shift(3, {1, 1}), 2);
    CHECK_EQ(mul_shift(5, {1, 1}), 2);
    CHECK_EQ(mul_shift(7, {1, 1}), 4);
    CHECK_EQ(mul_shift(-1, {1, 1}), 0);
    CHECK_EQ(mul_shift(-3, {1, 1}), -2);
    CHECK_EQ(mul_shift(-5, {1, 1}), -2);
    CHECK_EQ(mul_shift(-7, {1, 1}), -4);
    CHECK_EQ(mul_shift(-7, {1, 2}), -2);   // -1.75
    CHECK_EQ(mul_shift(-5, {1, 2}), -1);   // -1.25
    CHECK_EQ(mul_shift(6, {1, 2}), 2);     // 1.5
    CHECK_EQ(mul_shift(10, {1, 2}), 2);    // 2.5
    CHECK_EQ(mul_shift(-6, {1, 2}), -2);
    CHECK_EQ(mul_shift(-10, {1, 2}), -2);
    // k = 0, negative multiplier, zero multiplier.
    CHECK_EQ(mul_shift(12345, {-7, 0}), -86415);
    CHECK_EQ(mul_shift(123456789, {0, 5}), 0);
    // k = 62: 2^61 = 0.5 -> 0, 3 * 2^61 = 1.5 -> 2, 5 * 2^61 = 2.5 -> 2.
    CHECK_EQ(mul_shift(int64_t(1) << 31, {1 << 30, 62}), 0);
    CHECK_EQ(mul_shift(int64_t(3) << 31, {1 << 30, 62}), 2);
    CHECK_EQ(mul_shift(-(int64_t(3) << 31), {1 << 30, 62}), -2);
    CHECK_EQ(mul_shift(int64_t(5) << 31, {1 << 30, 62}), 2);
    CHECK_EQ(mul_shift((int64_t(1) << 31) + 1, {1 << 30, 62}), 1);
    CHECK_EQ(mul_shift(int64_t(1) << 32, {1 << 30, 62}), 1);
    // Beyond +-2^62 the result saturates; exactly 2^62 does not.
    CHECK_EQ(mul_shift(INT64_MAX, {INT32_MAX, 0}), int64_t(1) << 62);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 0}), int64_t(1) << 62);
    CHECK_EQ(mul_shift(INT64_MIN, {1, 0}), -(int64_t(1) << 62));
    CHECK_EQ(mul_shift(INT64_MIN, {1, 1}), -(int64_t(1) << 62));
    CHECK_EQ(mul_shift(INT64_MIN, {1, 2}), -(int64_t(1) << 61));
    CHECK_EQ(mul_shift(INT64_MAX, {INT32_MIN, 31}), -(int64_t(1) << 62));
    CHECK_EQ(mul_shift(INT64_MAX, {INT32_MAX, 100}), 0);
    // |v * m| <= 2^94: 2^94 / 2^94 = 1, / 2^95 = 0.5 -> 0, / 2^93 = 2; larger k give 0.
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 93}), 2);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 94}), 1);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 95}), 0);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MAX, 94}), -1);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 127}), 0);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 128}), 0);
    CHECK_EQ(mul_shift(INT64_MIN, {INT32_MIN, 1000}), 0);

    CHECK_EQ(sat16(-16385), -16384);
    CHECK_EQ(sat16(16384), 16383);
    CHECK_EQ(sat16(INT64_MIN), -16384);
    CHECK_EQ(sat16(INT64_MAX), 16383);
    CHECK_EQ(sat16(-77), -77);

    Rng r(1602);
    COMPARE(cmp, "mul_shift vs 128-bit division");
    for (int i = 0; i < 2000000; i++) {
        const int64_t v = r.bits(r.range(0, 63));
        const int32_t m = int32_t(r.bits(r.range(0, 31)));
        const int k = i % 3 == 0 ? r.range(0, 62) : i % 3 == 1 ? r.range(0, 125) : r.range(25, 40);
        cmp(mul_shift(v, {m, k}), ref_mul_shift(v, {m, k}), v, m, k);
    }
    // Exact ties at every k: v * m = (2j + 1) * 2^(k - 1), j + 1/2 -> even.
    COMPARE(ties, "mul_shift ties");
    for (int k = 1; k <= 62; k++)
        for (int j = -4; j <= 3; j++) {
            const int64_t odd = 2 * j + 1, v = k == 1 ? odd : odd * (int64_t(1) << (k - 2));
            ties(mul_shift(v, {k == 1 ? 1 : 2, k}), j % 2 == 0 ? j : j + 1, j, k);
        }
}

static void test_requant16()
{
    // Hand cases: 0.5 with ties, saturation at both ends, zero points +-16384.
    const int16_t x[] = {1, 3, -1, -3, 5, -5, 16383, -16384, -32768, 32767};
    int16_t out[10];
    requant16(10, x, 0, {1, 1}, 0, out);
    const int16_t half[] = {0, 2, 0, -2, 2, -2, 8192, -8192, -16384, 16383};
    for (int i = 0; i < 10; i++)
        CHECK_EQ(out[i], half[i]);
    Mult16 one;
    mult16(1.0, &one);
    requant16(10, x, -16384, one, 0, out);   // x + 16384
    CHECK_EQ(out[6], 16383);                 // 32767 saturates
    CHECK_EQ(out[7], 0);
    CHECK_EQ(out[8], -16384);
    requant16(10, x, 16384, one, -128, out);   // x - 16384 - 128
    CHECK_EQ(out[6], -129);
    CHECK_EQ(out[7], -16384);
    CHECK_EQ(out[9], 16255);
    requant16(10, x, 0, {0, 0}, 77, out);   // zero multiplier: the output zero point
    for (int i = 0; i < 10; i++)
        CHECK_EQ(out[i], 77);
    requant16(10, x, 0, {INT32_MAX, 0}, 0, out);   // k = 0, everything saturates
    CHECK_EQ(out[0], 16383);
    CHECK_EQ(out[2], -16384);

    Rng r(1603);
    COMPARE(cmp, "requant16");
    for (int t = 0; t < 3000; t++) {
        const size_t n = r.range(0, 300);
        const std::vector<int16_t> in = random_acts(r, n);
        const int32_t zx = random_zp(r), zz = random_zp(r);
        const Mult16 M = random_mult(r);
        std::vector<int16_t> got(n + 1, 0x5a5a);
        requant16(n, in.data(), zx, M, zz, got.data());
        for (size_t i = 0; i < n; i++) {
            cmp(got[i], ref_requant(in[i], zx, M, zz), t, in[i], M.k);
            cmp(got[i], sat16(zz + mul_shift(in[i] - zx, M)), t, i);
        }
        cmp(got[n], 0x5a5a, t);   // nothing written past n
    }
}

static void test_add16()
{
    // 0.5 * a + 0.5 * b with ties of both signs, and the activation clamp.
    const int16_t a[] = {1, 1, -1, -1, 3, 16383, -16384, 100};
    const int16_t b[] = {0, 2, 0, -2, 0, 16383, -16384, 100};
    int16_t out[8];
    add16(8, a, 0, {1, 1}, b, 0, {1, 1}, 0, kQ16Min, kQ16Max, out);
    const int16_t want[] = {0, 2, 0, -2, 2, 16383, -16384, 100};
    for (int i = 0; i < 8; i++)
        CHECK_EQ(out[i], want[i]);
    add16(8, a, 0, {1, 0}, b, 0, {1, 0}, 0, 0, 150, out);   // a + b, clamped to [0, 150]
    CHECK_EQ(out[1], 3);
    CHECK_EQ(out[3], 0);
    CHECK_EQ(out[5], 150);
    CHECK_EQ(out[7], 150);
    add16(8, a, 16384, {1, 0}, b, -16384, {1, 0}, -128, kQ16Min, kQ16Max, out);
    CHECK_EQ(out[0], 1 - 16384 + 16384 - 128);
    CHECK_EQ(out[6], -16384);

    Rng r(1604);
    COMPARE(cmp, "add16");
    for (int t = 0; t < 3000; t++) {
        const size_t n = r.range(0, 200);
        const std::vector<int16_t> x = random_acts(r, n), y = random_acts(r, n);
        const int32_t za = random_zp(r), zb = random_zp(r), zz = random_zp(r);
        Mult16 Ma, Mb;
        switch (t % 5) {
        case 0: Ma = Mb = {r.range(0, 3), r.range(0, 2)}; break;                     // ties, k = 0
        case 1:   // k = 62
            mult16_pair(std::ldexp(r.range(1, 99), -45), std::ldexp(r.range(1, 99), -46), &Ma, &Mb);
            break;
        case 2: Ma = {int32_t(r.next() & 0x7fffffff), 0}; Mb = {int32_t(r.next() & 0x7fffffff), 0}; break;
        default: {
            const double ra = std::ldexp(1 + r.next() % 1000 / 1000.0, r.range(-6, 2));
            const double rb = r.next() % 8 ? std::ldexp(1 + r.next() % 1000 / 1000.0, r.range(-6, 2)) : 0.0;
            mult16_pair(ra, rb, &Ma, &Mb);
        }
        }
        int32_t lo = kQ16Min, hi = kQ16Max;
        if (t % 3 == 0) {
            lo = r.range(kQ16Min, kQ16Max);
            hi = r.range(lo, kQ16Max);
        }
        std::vector<int16_t> got(n);
        add16(n, x.data(), za, Ma, y.data(), zb, Mb, zz, lo, hi, got.data());
        for (size_t i = 0; i < n; i++) {
            const i128 s = i128(x[i] - za) * Ma.m + i128(y[i] - zb) * Mb.m;
            cmp(got[i], ref_clamp(zz + ref_rhe(s, Ma.k), lo, hi), t, i, Ma.k);
        }
    }
}

static void test_mul16_channel()
{
    // The largest products: |x - zx| = |s - zs| = 65535 and m = 2^31 - 1.
    const int16_t x[] = {-32768, 32767, 0, 1};
    const int16_t s[] = {-32768, -32768, 32767, 32767};
    int16_t out[4];
    mul16_channel(1, 4, x, 32767, s, 32767, {INT32_MAX, 0}, 0, out);
    CHECK_EQ(out[0], 16383);
    CHECK_EQ(out[1], 0);
    CHECK_EQ(out[2], 0);
    CHECK_EQ(out[3], 0);
    mul16_channel(1, 4, x, -32768, s, 32767, {INT32_MAX, 0}, 0, out);
    CHECK_EQ(out[0], 0);
    CHECK_EQ(out[1], -16384);
    // 3 * 1 / 2 = 1.5 -> 2, -1.5 -> -2, 2.5 -> 2.
    const int16_t x2[] = {3, -3, 5, 5};
    const int16_t s2[] = {1, 1, 1, 0};
    mul16_channel(1, 4, x2, 0, s2, 0, {1, 1}, 0, out);
    CHECK_EQ(out[0], 2);
    CHECK_EQ(out[1], -2);
    CHECK_EQ(out[2], 2);
    CHECK_EQ(out[3], 0);

    Rng r(1605);
    COMPARE(cmp, "mul16_channel");
    for (int t = 0; t < 2000; t++) {
        const size_t pixels = r.range(1, 40);
        const int c = r.range(1, 24);
        const std::vector<int16_t> in = random_acts(r, pixels * c), sc = random_acts(r, c);
        const int32_t zx = random_zp(r), zs = random_zp(r), zz = random_zp(r);
        const Mult16 M = t % 2 ? random_mult(r) : Mult16{int32_t(r.next() & 0x7fffffff), r.range(20, 40)};
        std::vector<int16_t> got(pixels * c);
        mul16_channel(pixels, c, in.data(), zx, sc.data(), zs, M, zz, got.data());
        for (size_t p = 0; p < pixels; p++)
            for (int ch = 0; ch < c; ch++) {
                const i128 v = i128(in[p * c + ch] - zx) * (sc[ch] - zs) * M.m;
                cmp(got[p * c + ch], ref_sat16(zz + ref_rhe(v, M.k)), t, int(p), ch);
            }
    }
}

static void test_global_avg_pool16()
{
    // 1x1: requantisation of the single pixel.
    const int16_t one[] = {5, -5, 3};
    int16_t out[3];
    global_avg_pool16(1, 1, 3, one, 0, {1, 1}, 0, out);
    CHECK_EQ(out[0], 2);
    CHECK_EQ(out[1], -2);
    CHECK_EQ(out[2], 2);
    // 2x2 of {1, 2, 3, 4} - 0 with 1/4: 2.5 -> 2; zero point 1: 6/4 = 1.5 -> 2.
    const int16_t four[] = {1, 2, 3, 4};
    global_avg_pool16(2, 2, 1, four, 0, {1, 2}, 0, out);
    CHECK_EQ(out[0], 2);
    global_avg_pool16(2, 2, 1, four, 1, {1, 2}, 0, out);
    CHECK_EQ(out[0], 2);

    Rng r(1606);
    COMPARE(cmp, "global_avg_pool16");
    for (int t = 0; t < 600; t++) {
        // Large images make the sum exceed 2^32 (|x - zx| up to 65535).
        const int h = t % 50 == 0 ? r.range(200, 300) : r.range(1, 12);
        const int w = t % 50 == 0 ? r.range(200, 300) : r.range(1, 12);
        const int c = t % 50 == 0 ? r.range(1, 3) : r.range(1, 150);
        std::vector<int16_t> in(size_t(h) * w * c);
        const int16_t fill = int16_t(r.next());
        for (auto &v : in)
            v = t % 10 == 0 ? fill : random_act(r);
        const int32_t zx = random_zp(r), zz = random_zp(r);
        Mult16 M;
        if (t % 4 == 0)
            M = random_mult(r);
        else
            mult16((0.25 + r.next() % 1000 / 500.0) / (double(h) * w), &M);
        std::vector<int16_t> got(c);
        global_avg_pool16(h, w, c, in.data(), zx, M, zz, got.data());
        for (int ch = 0; ch < c; ch++) {
            i128 sum = 0;
            for (int p = 0; p < h * w; p++)
                sum += in[size_t(p) * c + ch] - zx;
            cmp(got[ch], ref_sat16(zz + ref_rhe(sum * M.m, M.k)), t, ch, int64_t(sum));
        }
    }
}

static void test_lut16()
{
    // Every int16 input; values outside the domain use the end entries.
    Rng r(1607);
    std::vector<int16_t> table(32768);
    std::vector<float> ftable(32768);
    for (size_t i = 0; i < table.size(); i++) {
        table[i] = int16_t(r.next());
        ftable[i] = float(int32_t(r.next())) / 1024.f;
    }
    std::vector<int16_t> x(65536);
    for (size_t i = 0; i < x.size(); i++)
        x[i] = int16_t(int32_t(i) - 32768);
    std::vector<int16_t> got(x.size());
    std::vector<float> fgot(x.size());
    lut16(x.size(), x.data(), table.data(), got.data());
    lut16_f32(x.size(), x.data(), ftable.data(), fgot.data());
    COMPARE(cmp, "lut16");
    COMPARE(fcmp, "lut16_f32 (bits)");
    for (size_t i = 0; i < x.size(); i++) {
        const int v = x[i], idx = v < -16384 ? 0 : v > 16383 ? 32767 : v + 16384;
        cmp(got[i], table[idx], v);
        uint32_t a, b;
        std::memcpy(&a, &fgot[i], 4);
        std::memcpy(&b, &ftable[idx], 4);
        fcmp(a, b, v);
    }
    CHECK_EQ(got[0], table[0]);
    CHECK_EQ(got[65535], table[32767]);
    CHECK_EQ(got[32768 - 16384], table[0]);
    CHECK_EQ(got[32768 + 16383], table[32767]);
}

static void test_normalize_u8()
{
    Rng r(1608);
    COMPARE(cmp, "normalize_u8");
    for (int t = 0; t < 200; t++) {
        const int c = r.range(1, 5);
        const size_t pixels = t == 0 ? 256 : r.range(1, 300);
        std::vector<int16_t> tables(size_t(c) * 256);
        for (auto &v : tables)
            v = int16_t(r.next());
        std::vector<uint8_t> x(pixels * c);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = t == 0 ? uint8_t(i / c) : uint8_t(r.next());   // t == 0: every byte in every channel
        std::vector<int16_t> got(x.size());
        normalize_u8(pixels, c, x.data(), tables.data(), got.data());
        for (size_t i = 0; i < x.size(); i++)
            cmp(got[i], tables[(i % c) * 256 + x[i]], t, i);
    }
}

static void test_resize_nearest16()
{
    Rng r(1609);
    COMPARE(cmp, "resize_nearest16");
    for (int t = 0; t < 400; t++) {
        const int ih = r.range(1, 7), iw = r.range(1, 7), c = r.range(1, 6);
        const int fh = t == 0 ? 1 : r.range(1, 4), fw = t == 0 ? 1 : r.range(1, 4);
        const std::vector<int16_t> in = random_acts(r, size_t(ih) * iw * c);
        const int oh = ih * fh, ow = iw * fw;
        // Scatter each input pixel to its fh x fw block.
        std::vector<int16_t> want(size_t(oh) * ow * c, 0x7777), got(want.size(), 0x5555);
        for (int y = 0; y < ih; y++)
            for (int x = 0; x < iw; x++)
                for (int i = 0; i < fh; i++)
                    for (int j = 0; j < fw; j++)
                        for (int ch = 0; ch < c; ch++)
                            want[((size_t(y) * fh + i) * ow + size_t(x) * fw + j) * c + ch] =
                                in[(size_t(y) * iw + x) * c + ch];
        resize_nearest16(ih, iw, c, fh, fw, in.data(), got.data());
        for (size_t i = 0; i < want.size(); i++)
            cmp(got[i], want[i], t, i);
    }
}

static void test_depth_to_space16()
{
    // b = 2, one pixel, 2 output channels: in channel ch * 4 + i * 2 + j.
    const int16_t px[] = {0, 1, 2, 3, 10, 11, 12, 13};
    int16_t out[8];
    depth_to_space16(1, 1, 8, 2, px, out);
    const int16_t want8[] = {0, 10, 1, 11, 2, 12, 3, 13};   // [i][j][ch]
    for (int i = 0; i < 8; i++)
        CHECK_EQ(out[i], want8[i]);

    Rng r(1610);
    COMPARE(cmp, "depth_to_space16");
    for (int t = 0; t < 400; t++) {
        const int h = r.range(1, 6), w = r.range(1, 6), b = r.range(1, 4), oc = r.range(1, 5);
        const int c = oc * b * b;
        const std::vector<int16_t> in = random_acts(r, size_t(h) * w * c);
        // Scatter: input channel cc goes to channel cc / b^2, offset (i, j).
        std::vector<int16_t> want(in.size(), 0x7777), got(in.size(), 0x5555);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int cc = 0; cc < c; cc++) {
                    const int ch = cc / (b * b), i = cc % (b * b) / b, j = cc % b;
                    want[((size_t(y) * b + i) * (w * b) + size_t(x) * b + j) * oc + ch] =
                        in[(size_t(y) * w + x) * c + cc];
                }
        depth_to_space16(h, w, c, b, in.data(), got.data());
        for (size_t i = 0; i < want.size(); i++)
            cmp(got[i], want[i], t, i);
    }
}

static void test_concat16()
{
    Rng r(1611);
    COMPARE(cmp, "concat16_channels");
    for (int t = 0; t < 1000; t++) {
        const uint32_t count = r.range(1, 5);
        const size_t pixels = r.range(1, 30);
        std::vector<std::vector<int16_t>> data(count);
        std::vector<const int16_t *> ptr(count);
        std::vector<int> in_c(count);
        std::vector<int32_t> zx(count);
        std::vector<Mult16> M(count);
        bool identity[5];
        int out_c = 0;
        for (uint32_t i = 0; i < count; i++) {
            in_c[i] = r.range(t % 7 == 0 ? 0 : 1, 9);
            data[i] = random_acts(r, pixels * in_c[i]);
            ptr[i] = data[i].data();
            zx[i] = random_zp(r);
            M[i] = random_mult(r);
            identity[i] = r.next() % 3 == 0;
            out_c += in_c[i];
        }
        const int32_t zz = random_zp(r);
        std::vector<int16_t> want(pixels * out_c, 0x7777), got(want.size() + 1, 0x5555);
        int base = 0;
        for (uint32_t i = 0; i < count; i++) {
            for (size_t p = 0; p < pixels; p++)
                for (int ch = 0; ch < in_c[i]; ch++) {
                    const int16_t v = data[i][p * in_c[i] + ch];
                    want[p * out_c + base + ch] = identity[i] ? v : ref_requant(v, zx[i], M[i], zz);
                }
            base += in_c[i];
        }
        concat16_channels(pixels, count, ptr.data(), in_c.data(), zx.data(), M.data(), identity, zz, out_c,
                          got.data());
        for (size_t i = 0; i < want.size(); i++)
            cmp(got[i], want[i], t, i);
        cmp(got[want.size()], 0x5555, t);
    }
}

static void test_npu16_value()
{
    // Unsaturated values reach 16192 and -16320; hb = 127 or -128 saturates.
    CHECK_EQ(npu16_value(100, 1, 0, 0), 100);
    CHECK_EQ(npu16_value(16191, 1, 0, 0), 16191);
    CHECK_EQ(npu16_value(16192, 1, 0, 0), 16192);    // hb = 126.5 -> 126
    CHECK_EQ(npu16_value(16193, 1, 0, 0), 16256);    // hb -> 127
    CHECK_EQ(npu16_value(-16319, 1, 0, 0), -16319);
    CHECK_EQ(npu16_value(-16320, 1, 0, 0), -16384);  // hb = -127.5 -> -128
    CHECK_EQ(npu16_value(310, 1, 1, 0), 155);
    CHECK_EQ(npu16_value(311, 1, 1, 0), 156);        // 155.5 -> 156
    CHECK_EQ(npu16_value(313, 1, 1, 0), 156);        // 156.5 -> 156
    CHECK_EQ(npu16_value(-313, 1, 1, 0), -156);
    CHECK_EQ(npu16_value(0, 0, 0, -128), -128);
    CHECK_EQ(npu16_value(0, 0, 0, 16384), 16256);    // zero point 16384: hb = 128
    CHECK_EQ(npu16_value(-64, 1, 0, 16384), 16256);  // hb = rhe(-0.5) + 128 = 128
    CHECK_EQ(npu16_value(-65, 1, 0, 16384), 16256);  // hb = -1 + 128 = 127
    CHECK_EQ(npu16_value(-191, 1, 0, 16384), 16256);
    CHECK_EQ(npu16_value(-192, 1, 0, 16384), 16192);  // hb = rhe(-1.5) + 128 = 126
    CHECK_EQ(npu16_value(-200, 1, 0, 16384), 16184);
    CHECK_EQ(npu16_value(-16384, 1, 0, -16384), -16384);
    CHECK_EQ(npu16_value(16384, 1, 0, -16384), 0);
    CHECK_EQ(npu16_value(32576, 1, 0, -16384), 16192);  // hb = rhe(254.5) - 128 = 126
    CHECK_EQ(npu16_value(32767, 1, 0, -16384), 16256);
    CHECK_EQ(npu16_value(INT64_MAX, 65535, 0, 0), 16256);
    CHECK_EQ(npu16_value(INT64_MIN, 65535, 60, 0), -16384);
    CHECK_EQ(npu16_value(INT64_MIN, 65535, 120, 0), 0);

    Rng r(1612);
    COMPARE(cmp, "npu16_value");
    for (int i = 0; i < 1000000; i++) {
        const uint32_t scale = i % 4 ? r.range(0, 65535) : 65535 - r.range(0, 2);
        const uint32_t shift = r.range(0, 60);
        const int32_t zp = 128 * r.range(-200, 200);
        const int64_t acc = random_acc(r, scale, shift, i % 3);
        cmp(npu16_value(acc, scale, shift, zp), ref_npu16(acc, scale, shift, zp).value, acc, scale, shift);
    }
}

static void test_merge16()
{
    // Every byte pair against "the value = lo mod 256 nearest 128 * hi".
    {
        COMPARE(cmp, "merge16 all byte pairs");
        std::vector<int8_t> lo(65536), hi(65536);
        std::vector<int16_t> bulk(65536);
        for (int h = -128; h < 128; h++)
            for (int l = -128; l < 128; l++) {
                int want;
                if (h == 127)
                    want = 16256;
                else if (h == -128)
                    want = -16384;
                else {
                    const int base = 128 * h - 128;
                    want = base + (((l - base) % 256) + 256) % 256;
                }
                cmp(merge16(int8_t(l), int8_t(h)), want, l, h);
                lo[size_t(h + 128) * 256 + size_t(l + 128)] = int8_t(l);
                hi[size_t(h + 128) * 256 + size_t(l + 128)] = int8_t(h);
            }
        merge16_n(65536, lo.data(), hi.data(), kQ16Min, kQ16Max, bulk.data());
        for (size_t i = 0; i < 65536; i++)
            cmp(bulk[i], merge16(lo[i], hi[i]), int64_t(i));
        merge16_n(65536, lo.data(), hi.data(), -100, 300, bulk.data());
        for (size_t i = 0; i < 65536; i++)
            cmp(bulk[i], ref_clamp(merge16(lo[i], hi[i]), -100, 300), int64_t(i));
    }

    // Every (e, hb) pair an accumulator can produce has |e - 128 hb| <= 64
    // (both are roundings of the same y = acc * scale / 2^shift); for all
    // such pairs and every zero point the two passes rebuild the value.
    {
        COMPARE(cmp, "merge16 of reachable (e, hb)");
        for (int z = -128; z <= 128; z++)
            for (int hcore = -140 - z; hcore <= 140 - z; hcore++)
                for (int d = -64; d <= 64; d++) {
                    const int e = 128 * hcore + d + 128 * z, hb = hcore + z;
                    const int want = hb >= 127 ? 16256 : hb <= -128 ? -16384 : e;
                    cmp(merge16(low_byte(e), ref_sat8(hb)), want, z, hcore, d);
                }
    }

    // The same from real accumulators: every zero point, scale 1, shift 1
    // (y = acc / 2 hits every tie of both roundings) over all values of hb
    // from -131 to 130; both passes as the reference computes them.
    {
        COMPARE(cmp, "merge16 == npu16_value, every zero point");
        bool seen[129] = {};
        long long bad_d = 0;
        for (int z = -128; z <= 128; z++) {
            const int32_t zp = 128 * z;
            for (int64_t acc = 256 * (-131 - z); acc <= 256 * (130 - z); acc++) {
                const NpuPasses ps = ref_npu16(acc, 1, 1, zp);
                const int16_t v = npu16_value(acc, 1, 1, zp);
                cmp(v, ps.value, acc, zp);
                cmp(merge16(low_byte(ps.e), ref_sat8(ps.hb)), v, acc, zp);
                if (ps.hb > -128 && ps.hb < 127) {
                    const int d = int(ps.e - 128 * ps.hb);
                    if (d < -64 || d > 64)
                        bad_d++;
                    else
                        seen[d + 64] = true;
                }
            }
        }
        CHECK_EQ(bad_d, 0);
        int missing = 0;
        for (bool s : seen)
            missing += !s;
        CHECK_EQ(missing, 0);   // every offset e - 128 hb in [-64, 64] occurs
    }

    // Other scales and shifts, a few zero points; then random wide ones.
    {
        COMPARE(cmp, "merge16 == npu16_value, sweeps");
        const struct {
            uint32_t scale, shift;
        } cfg[] = {{1, 0}, {1, 2}, {1, 7}, {3, 2}, {5, 3}, {65535, 20}, {255, 9}};
        const int32_t zps[] = {-16384, -128, 0, 128, 16384};
        for (const auto &c : cfg)
            for (int32_t zp : zps) {
                // acc * scale / 2^shift over [-(140 + |z|) * 128, (140 + |z|) * 128].
                const double lim = (140.0 + std::abs(zp / 128)) * 128 * std::ldexp(1, c.shift) / c.scale;
                const int64_t n = int64_t(lim) + 1, step = n > 3000000 ? n / 3000000 + 1 : 1;
                for (int64_t acc = -n; acc <= n; acc += (acc % 997 == 0 ? 1 : step)) {
                    const NpuPasses ps = ref_npu16(acc, c.scale, c.shift, zp);
                    const int16_t v = npu16_value(acc, c.scale, c.shift, zp);
                    cmp(v, ps.value, acc, c.scale, c.shift);
                    cmp(merge16(low_byte(ps.e), ref_sat8(ps.hb)), v, acc, zp);
                }
            }
        Rng r(1613);
        for (int i = 0; i < 1000000; i++) {
            const uint32_t scale = r.range(0, 65535), shift = r.range(0, 60);
            const int32_t zp = 128 * r.range(-128, 128);
            const int64_t acc = random_acc(r, scale, shift, i % 2);
            const NpuPasses ps = ref_npu16(acc, scale, shift, zp);
            cmp(merge16(low_byte(ps.e), ref_sat8(ps.hb)), npu16_value(acc, scale, shift, zp), acc, scale,
                shift);
        }
    }
}

// conv16 on a copy of the image padded with in_zp: padding taps then add
// (in_zp - in_zp) * w = 0 without any bounds check.
static std::vector<int64_t> ref_conv16_acc(const Conv16 &p, const int16_t *in, const int16_t *w,
                                           const int32_t *bias)
{
    const int ph = p.in_h + p.pad_top + p.pad_bottom, pw = p.in_w + p.pad_left + p.pad_right;
    std::vector<int32_t> padded(size_t(ph) * pw * p.in_c, p.in_zp);
    for (int y = 0; y < p.in_h; y++)
        for (int x = 0; x < p.in_w; x++)
            for (int c = 0; c < p.in_c; c++)
                padded[((size_t(y) + p.pad_top) * pw + x + p.pad_left) * p.in_c + c] =
                    in[(size_t(y) * p.in_w + x) * p.in_c + c];
    const int oh = (ph - p.k_h) / p.stride_h + 1, ow = (pw - p.k_w) / p.stride_w + 1;
    std::vector<int64_t> acc(size_t(oh) * ow * p.out_c);
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int oc = 0; oc < p.out_c; oc++) {
                i128 a = bias ? bias[oc] : 0;
                for (int ky = 0; ky < p.k_h; ky++)
                    for (int kx = 0; kx < p.k_w; kx++)
                        for (int ic = 0; ic < p.in_c; ic++) {
                            if (p.depthwise && ic != oc)
                                continue;
                            const size_t iy = size_t(oy) * p.stride_h + ky, ix = size_t(ox) * p.stride_w + kx;
                            const int32_t xv = padded[(iy * pw + ix) * p.in_c + ic];
                            const size_t tap = size_t(ky) * p.k_w + kx;
                            const size_t wi = p.depthwise ? tap * p.in_c + oc
                                                          : (size_t(oc) * p.k_h * p.k_w + tap) * p.in_c + ic;
                            a += i128(xv - p.in_zp) * w[wi];
                        }
                acc[(size_t(oy) * ow + ox) * p.out_c + oc] = int64_t(a);
            }
    return acc;
}

static void test_conv16()
{
    // 1x1 image, 1x1 kernel: (100 - 0) * 3 + 10 = 310, / 2 = 155.
    {
        Conv16 p;
        p.in_h = p.in_w = p.in_c = p.out_c = 1;
        p.scale = 1;
        p.shift = 1;
        const int16_t in = 100, w = 3;
        const int32_t bias = 10;
        int16_t out = 0;
        conv16(p, &in, &w, &bias, &out);
        CHECK_EQ(out, 155);
        p.out_max = 100;
        conv16(p, &in, &w, &bias, &out);
        CHECK_EQ(out, 100);
        p.in_zp = 16384;   // (100 - 16384) * 3 + 10 = -48842 -> -24421 saturates
        p.out_max = kQ16Max;
        conv16(p, &in, &w, &bias, &out);
        CHECK_EQ(out, -16384);
        conv16(p, &in, &w, nullptr, &out);
        CHECK_EQ(out, -16384);
    }
    // 3x3 kernel on a 1x1 image with padding 1: only the centre tap counts.
    {
        Conv16 p;
        p.in_h = p.in_w = p.in_c = p.out_c = 1;
        p.k_h = p.k_w = 3;
        p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = 1;
        p.in_zp = -128;
        p.scale = 1;
        const int16_t in = 2;
        const int16_t w[9] = {1000, 1000, 1000, 1000, 7, 1000, 1000, 1000, 1000};
        int16_t out = 0;
        conv16(p, &in, w, nullptr, &out);
        CHECK_EQ(out, (2 + 128) * 7);
    }

    Rng r(1614);
    COMPARE(cmp, "conv16");
    COMPARE(merged, "conv16 == merge16_n of the two passes");
    for (int t = 0; t < 1500; t++) {
        Conv16 p;
        const bool tiny = t % 10 == 0;   // 1x1 images
        p.in_h = tiny ? 1 : r.range(1, 9);
        p.in_w = tiny ? 1 : r.range(1, 9);
        p.in_c = r.range(1, t % 5 == 0 ? 40 : 8);
        p.depthwise = t % 3 == 0;
        p.out_c = p.depthwise ? p.in_c : r.range(1, 8);
        p.k_h = r.range(1, 4);
        p.k_w = t % 4 ? p.k_h : r.range(1, 4);
        p.stride_h = r.range(1, 2);
        p.stride_w = t % 4 ? p.stride_h : r.range(1, 3);
        p.pad_top = r.range(0, p.k_h);
        p.pad_bottom = r.range(0, p.k_h);
        p.pad_left = r.range(0, p.k_w);
        p.pad_right = r.range(0, p.k_w);
        // Keep at least one output row and column.
        while (p.in_h + p.pad_top + p.pad_bottom < p.k_h)
            p.pad_bottom++;
        while (p.in_w + p.pad_left + p.pad_right < p.k_w)
            p.pad_right++;
        p.in_zp = random_zp(r);
        p.out_zp = t % 7 == 0 ? (r.next() % 2 ? 16384 : -16384) : 128 * r.range(-100, 100);
        p.scale = t % 11 == 0 ? 0 : t % 13 == 0 ? 65535 : r.range(1, 65535);
        if (t % 4 == 0) {
            p.out_min = r.range(kQ16Min, 0);
            p.out_max = r.range(0, kQ16Max);
        }
        const std::vector<int16_t> in = random_acts(r, size_t(p.in_h) * p.in_w * p.in_c);
        std::vector<int16_t> w(size_t(p.depthwise ? 1 : p.out_c) * p.k_h * p.k_w * p.in_c);
        for (auto &v : w)
            v = t % 9 == 0 ? int16_t(r.next() % 2 ? -32768 : 32767) : int16_t(r.next());
        std::vector<int32_t> bias(p.out_c);
        for (auto &v : bias)
            v = t % 6 == 0 ? int32_t(r.next()) : r.range(-(1 << 20), 1 << 20);
        const int32_t *bias_ptr = t % 5 == 1 ? nullptr : bias.data();

        const std::vector<int64_t> acc = ref_conv16_acc(p, in.data(), w.data(), bias_ptr);
        // A shift that maps the largest accumulator near the output range.
        uint64_t max_mag = 1;
        for (int64_t a : acc)
            max_mag = std::max<uint64_t>(max_mag, a < 0 ? 0 - uint64_t(a) : uint64_t(a));
        const int bits = 64 - __builtin_clzll(max_mag) + (32 - __builtin_clz(p.scale | 1));
        p.shift = t % 17 == 0 ? 0 : uint32_t(std::max(0, std::min(60, bits - 14 + r.range(-2, 1))));

        CHECK_EQ(int64_t(acc.size()), int64_t(p.out_h()) * p.out_w() * p.out_c);
        std::vector<int16_t> got(acc.size() + 1, 0x5555);
        conv16(p, in.data(), w.data(), bias_ptr, got.data());
        std::vector<int8_t> lo(acc.size()), hi(acc.size());
        for (size_t i = 0; i < acc.size(); i++) {
            const NpuPasses ps = ref_npu16(acc[i], p.scale, p.shift, p.out_zp);
            cmp(got[i], ref_clamp(ps.value, p.out_min, p.out_max), t, int64_t(i), acc[i]);
            lo[i] = low_byte(ps.e);
            hi[i] = ref_sat8(ps.hb);
        }
        cmp(got[acc.size()], 0x5555, t);
        std::vector<int16_t> m(acc.size());
        merge16_n(acc.size(), lo.data(), hi.data(), p.out_min, p.out_max, m.data());
        for (size_t i = 0; i < acc.size(); i++)
            merged(m[i], got[i], t, int64_t(i));
    }
}

int main()
{
    test_mult16();
    test_mul_shift();
    test_requant16();
    test_add16();
    test_mul16_channel();
    test_global_avg_pool16();
    test_lut16();
    test_normalize_u8();
    test_resize_nearest16();
    test_depth_to_space16();
    test_concat16();
    test_npu16_value();
    test_merge16();
    test_conv16();
    std::printf("rknpu-ops16-unit: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
