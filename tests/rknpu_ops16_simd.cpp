// SPDX-License-Identifier: MIT
// The SIMD paths of cpu_ops16 against their scalar code, on random and edge
// parameters (any int32 m, 0 <= k <= 62, zero points over the int16 range,
// zz and clamps inside and outside what the SIMD paths take, lengths that
// leave tails). Builds anywhere; only meaningful where ops16_simd() is true
// (ARM NEON), elsewhere both sides are the same code.
#include "cpu_ops16.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using namespace rknpu_ref;

namespace {

int g_fail = 0;
long g_cases = 0;

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    int64_t range(int64_t lo, int64_t hi) { return lo + int64_t(next() % uint64_t(hi - lo + 1)); }
    bool chance(int in) { return next() % uint64_t(in) == 0; }
};

int16_t random_i16(Rng &r)
{
    switch (r.next() % 4) {
    case 0:
        return int16_t(r.range(-32768, 32767));
    case 1:
        return int16_t(r.chance(2) ? r.range(-32768, -32760) : r.range(32760, 32767));
    default:
        return int16_t(r.range(kQ16Min, kQ16Max));
    }
}

int32_t random_zp(Rng &r)
{
    switch (r.next() % 3) {
    case 0:
        return int32_t(128 * r.range(-128, 127));
    case 1:
        return r.chance(2) ? -32768 : 32767;
    default:
        return int32_t(r.range(-32768, 32767));
    }
}

int32_t random_m(Rng &r)
{
    switch (r.next() % 5) {
    case 0:
        return r.chance(2) ? INT32_MAX : INT32_MIN;
    case 1:
        return int32_t(r.range(-8, 8));
    case 2:
        return int32_t(r.range(1 << 30, INT32_MAX));
    default:
        return int32_t(int64_t(r.next() & 0xffffffffu) - (int64_t(1) << 31));
    }
}

int random_k(Rng &r) { return r.chance(4) ? int(r.range(0, 3)) : int(r.range(0, 62)); }

int32_t random_zz(Rng &r)
{
    switch (r.next() % 4) {
    case 0:
        return int32_t(int64_t(r.next() & 0xffffffffu) - (int64_t(1) << 31));   // often past the SIMD range
    case 1:
        return r.chance(2) ? (1 << 30) : -(1 << 30);
    default:
        return int32_t(128 * r.range(-128, 127));
    }
}

size_t random_n(Rng &r) { return r.chance(8) ? size_t(r.range(200, 2000)) : size_t(r.range(0, 40)); }

std::vector<int16_t> random_acts(Rng &r, size_t n)
{
    std::vector<int16_t> v(n);
    for (auto &x : v)
        x = random_i16(r);
    return v;
}

void check(const char *what, const std::vector<int16_t> &got, const std::vector<int16_t> &want, long c)
{
    g_cases++;
    if (got == want)
        return;
    for (size_t i = 0; i < got.size(); i++)
        if (got[i] != want[i]) {
            if (g_fail++ < 20)
                std::printf("FAIL %s case %ld: element %zu got %d want %d\n", what, c, i, got[i], want[i]);
            return;
        }
}

void test_requant16(Rng &r, int cases)
{
    for (int c = 0; c < cases; c++) {
        const size_t n = random_n(r);
        const auto x = random_acts(r, n);
        const int32_t zx = random_zp(r), zz = random_zz(r);
        const Mult16 M{random_m(r), random_k(r)};
        std::vector<int16_t> got(n), want(n);
        requant16(n, x.data(), zx, M, zz, got.data());
        scalar::requant16(n, x.data(), zx, M, zz, want.data());
        check("requant16", got, want, c);
    }
}

void test_add16(Rng &r, int cases)
{
    for (int c = 0; c < cases; c++) {
        const size_t n = random_n(r);
        const auto a = random_acts(r, n), b = random_acts(r, n);
        const int32_t za = random_zp(r), zb = random_zp(r), zz = random_zz(r);
        const int k = random_k(r);
        const Mult16 Ma{random_m(r), k}, Mb{random_m(r), k};
        int32_t lo = int32_t(r.range(kQ16Min, kQ16Max)), hi = int32_t(r.range(kQ16Min, kQ16Max));
        if (lo > hi)
            std::swap(lo, hi);
        if (r.chance(3)) {
            lo = kQ16Min;
            hi = kQ16Max;
        }
        std::vector<int16_t> got(n), want(n);
        add16(n, a.data(), za, Ma, b.data(), zb, Mb, zz, lo, hi, got.data());
        scalar::add16(n, a.data(), za, Ma, b.data(), zb, Mb, zz, lo, hi, want.data());
        check("add16", got, want, c);
    }
}

void test_mul16_channel(Rng &r, int cases)
{
    for (int c = 0; c < cases; c++) {
        const size_t pixels = size_t(r.range(0, 6));
        const int ch = int(r.chance(4) ? r.range(64, 300) : r.range(1, 21));
        const auto x = random_acts(r, pixels * size_t(ch)), s = random_acts(r, size_t(ch));
        const int32_t zx = random_zp(r), zs = random_zp(r), zz = random_zz(r);
        const Mult16 M{random_m(r), random_k(r)};
        std::vector<int16_t> got(x.size()), want(x.size());
        mul16_channel(pixels, ch, x.data(), zx, s.data(), zs, M, zz, got.data());
        scalar::mul16_channel(pixels, ch, x.data(), zx, s.data(), zs, M, zz, want.data());
        check("mul16_channel", got, want, c);
    }
}

void test_merge16(Rng &r, int cases)
{
    // Every byte pair, full clamp range.
    {
        std::vector<int8_t> lo(65536), hi(65536);
        for (size_t i = 0; i < 65536; i++) {
            lo[i] = int8_t(i & 255);
            hi[i] = int8_t(i >> 8);
        }
        std::vector<int16_t> got(65536), want(65536);
        merge16_n(65536, lo.data(), hi.data(), kQ16Min, kQ16Max, got.data());
        scalar::merge16_n(65536, lo.data(), hi.data(), kQ16Min, kQ16Max, want.data());
        check("merge16_n all pairs", got, want, 0);
    }
    for (int c = 0; c < cases; c++) {
        const size_t runs = size_t(r.range(0, 5)), n = random_n(r) % 70;
        const size_t ss = n + size_t(r.range(0, 9)), ds = n + size_t(r.range(0, 9));
        std::vector<int8_t> lo(runs * ss + 1), hi(runs * ss + 1);
        for (size_t i = 0; i < lo.size(); i++) {
            lo[i] = int8_t(r.next());
            hi[i] = r.chance(4) ? (r.chance(2) ? int8_t(127) : int8_t(-128)) : int8_t(r.next());
        }
        int32_t mn = int32_t(r.range(-40000, 40000)), mx = int32_t(r.range(-40000, 40000));
        if (mn > mx)
            std::swap(mn, mx);
        if (r.chance(3)) {
            mn = kQ16Min;
            mx = kQ16Max;
        }
        std::vector<int16_t> got(runs * ds + 1, 7), want(runs * ds + 1, 7);
        merge16_runs(runs, n, lo.data(), hi.data(), ss, mn, mx, got.data(), ds);
        for (size_t k = 0; k < runs; k++)
            scalar::merge16_n(n, lo.data() + k * ss, hi.data() + k * ss, mn, mx, want.data() + k * ds);
        check("merge16_runs", got, want, c);
    }
}

}  // namespace

int main(int argc, char **argv)
{
    const int cases = argc > 1 ? std::atoi(argv[1]) : 20000;
    Rng r;
    test_requant16(r, cases);
    test_add16(r, cases);
    test_mul16_channel(r, cases / 4);
    test_merge16(r, cases);
    std::printf("rknpu-ops16-simd: %s, %ld cases, %d failed (%s)\n", g_fail ? "FAIL" : "ok", g_cases, g_fail,
                ops16_simd() ? "SIMD" : "scalar build");
    return g_fail ? 1 : 0;
}
