// SPDX-License-Identifier: MIT
// The float kernels of cpu_opsf.h: accuracy against double-precision
// references, and a checksum of their output bits on fixed inputs that must
// be the same on every target (the graph reference on the build host and
// the runtime on the device have to agree bit for bit). Run it on the
// device too.
#include "cpu_opsf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rknpu_ref;

namespace {

int g_fail = 0;

void fail(const char *what, double got, double want, long at)
{
    if (g_fail++ < 20)
        std::printf("FAIL %s at %ld: got %.9g want %.9g\n", what, at, got, want);
}

struct Rng {
    uint64_t s = 0x2545f4914f6cdd1dull;
    uint64_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() >> 40) / float(1 << 24); }
};

// Distance in representable floats.
int64_t ulps(float a, float b)
{
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0)
        ia = int32_t(0x80000000u - uint32_t(ia));
    if (ib < 0)
        ib = int32_t(0x80000000u - uint32_t(ib));
    const int64_t d = int64_t(ia) - int64_t(ib);
    return d < 0 ? -d : d;
}

void test_exp()
{
    int64_t worst = 0;
    long n = 0;
    for (float x = -87.3f; x <= 88.7f; x += 0.000731f, n++) {
        const float got = exp_f32(x), want = float(std::exp(double(x)));
        const int64_t u = ulps(got, want);
        worst = std::max(worst, u);
        if (u > 2)
            fail("exp_f32", got, want, n);
    }
    if (exp_f32(-87.34f) != 0.0f || exp_f32(-1000.0f) != 0.0f || !std::isinf(exp_f32(89.0f)) ||
        !std::isnan(exp_f32(NAN)) || exp_f32(0.0f) != 1.0f)
        fail("exp_f32 limits", 0, 0, 0);
    std::printf("exp_f32: %ld points, worst %lld ulp\n", n, (long long)worst);
}

void test_kernels()
{
    Rng r;
    // layernorm
    {
        const int rows = 7, c = 120;
        std::vector<float> x(rows * c), g(c), b(c), y(rows * c);
        for (auto &v : x)
            v = r.uniform(-30, 50);
        for (int i = 0; i < c; i++) {
            g[size_t(i)] = r.uniform(-2, 2);
            b[size_t(i)] = r.uniform(-1, 1);
        }
        layernorm_f32(rows, c, x.data(), g.data(), b.data(), 1e-5f, y.data());
        for (int k = 0; k < rows; k++) {
            double m = 0, v = 0;
            for (int i = 0; i < c; i++)
                m += x[size_t(k * c + i)];
            m /= c;
            for (int i = 0; i < c; i++)
                v += (x[size_t(k * c + i)] - m) * (x[size_t(k * c + i)] - m);
            v /= c;
            for (int i = 0; i < c; i++) {
                const double want = (x[size_t(k * c + i)] - m) / std::sqrt(v + 1e-5) * g[size_t(i)] + b[size_t(i)];
                if (std::abs(y[size_t(k * c + i)] - want) > 1e-4 * (1 + std::abs(want)))
                    fail("layernorm_f32", y[size_t(k * c + i)], want, k * c + i);
            }
        }
    }
    // linear (n not a multiple of 4 to cover the tail)
    {
        const int rows = 5, k = 37, n = 11;
        std::vector<float> x(rows * k), w(n * k), b(n), y(rows * n);
        for (auto &v : x)
            v = r.uniform(-3, 3);
        for (auto &v : w)
            v = r.uniform(-1, 1);
        for (auto &v : b)
            v = r.uniform(-1, 1);
        linear_f32(rows, k, n, x.data(), w.data(), b.data(), y.data());
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < n; j++) {
                double want = b[size_t(j)];
                for (int e = 0; e < k; e++)
                    want += double(x[size_t(i * k + e)]) * w[size_t(j * k + e)];
                if (std::abs(y[size_t(i * n + j)] - want) > 1e-4)
                    fail("linear_f32", y[size_t(i * n + j)], want, i * n + j);
            }
        linear_f32(1, k, n, x.data(), w.data(), nullptr, y.data());
        for (int j = 0; j < n; j++) {
            double want = 0;
            for (int e = 0; e < k; e++)
                want += double(x[size_t(e)]) * w[size_t(j * k + e)];
            if (std::abs(y[size_t(j)] - want) > 1e-4)
                fail("linear_f32 no bias", y[size_t(j)], want, j);
        }
    }
    // attention
    {
        const int t = 9, heads = 3, dh = 5, d = heads * dh;
        std::vector<float> qkv(size_t(t) * 3 * d), y(size_t(t) * d), scratch(static_cast<size_t>(t));
        for (auto &v : qkv)
            v = r.uniform(-2, 2);
        const float scale = 0.4472136f;
        mha_f32(t, heads, dh, qkv.data(), scale, y.data(), scratch.data());
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < t; i++) {
                std::vector<double> s(static_cast<size_t>(t));
                double m = -1e300, sum = 0;
                for (int j = 0; j < t; j++) {
                    double a = 0;
                    for (int e = 0; e < dh; e++)
                        a += double(qkv[size_t(i * 3 * d + h * dh + e)]) * qkv[size_t(j * 3 * d + d + h * dh + e)];
                    s[size_t(j)] = a * scale;
                    m = std::max(m, s[size_t(j)]);
                }
                for (int j = 0; j < t; j++)
                    sum += s[size_t(j)] = std::exp(s[size_t(j)] - m);
                for (int e = 0; e < dh; e++) {
                    double want = 0;
                    for (int j = 0; j < t; j++)
                        want += s[size_t(j)] / sum * qkv[size_t(j * 3 * d + 2 * d + h * dh + e)];
                    const float got = y[size_t(i * d + h * dh + e)];
                    if (std::abs(got - want) > 1e-5)
                        fail("mha_f32", got, want, i * d + h * dh + e);
                }
            }
    }
    // swish, add, quant16
    {
        const size_t n = 1000;
        std::vector<float> x(n), b(n), y(n);
        for (size_t i = 0; i < n; i++) {
            x[i] = r.uniform(-100, 100);
            b[i] = r.uniform(-1, 1);
        }
        swish_f32(n, x.data(), y.data());
        for (size_t i = 0; i < n; i++) {
            const double want = x[i] / (1 + std::exp(-double(x[i])));
            if (std::abs(y[i] - want) > 1e-6 * (1 + std::abs(want)))
                fail("swish_f32", y[i], want, long(i));
        }
        add_f32(n, x.data(), b.data(), y.data());
        for (size_t i = 0; i < n; i++)
            if (y[i] != x[i] + b[i])
                fail("add_f32", y[i], x[i] + b[i], long(i));
        std::vector<int16_t> q(n);
        const float s = 0.0071f;
        quant16_f32(n, x.data(), s, -384, q.data());
        for (size_t i = 0; i < n; i++) {
            const double v = std::nearbyint(double(x[i] / s)) - 384;
            const double want = std::min<double>(std::max<double>(v, kQ16Min), kQ16Max);
            if (q[i] != want)
                fail("quant16_f32", q[i], want, long(i));
        }
        const float special[] = {NAN, INFINITY, -INFINITY, 1e30f, -1e30f};
        int16_t sq[5];
        quant16_f32(5, special, s, 128, sq);
        if (sq[0] != 128 || sq[1] != kQ16Max || sq[2] != kQ16Min || sq[3] != kQ16Max || sq[4] != kQ16Min)
            fail("quant16_f32 special", sq[0], 128, 0);
    }
    // ctc_best16
    {
        const int rows = 4, c = 300;
        const float s = 0.002f;
        std::vector<float> table(32768), prob(rows), index(rows);
        for (size_t d = 0; d < table.size(); d++)
            table[d] = float(std::exp(-double(d) * s));
        std::vector<int16_t> x(size_t(rows) * c);
        for (auto &v : x)
            v = int16_t(int(r.next() % 32768) - 16384);
        x[size_t(2 * c + 17)] = kQ16Max;   // ties: first index wins
        x[size_t(2 * c + 40)] = kQ16Max;
        ctc_best16(rows, c, x.data(), table.data(), prob.data(), index.data());
        for (int k = 0; k < rows; k++) {
            int arg = 0;
            for (int j = 1; j < c; j++)
                if (x[size_t(k * c + j)] > x[size_t(k * c + arg)])
                    arg = j;
            double sum = 0;
            for (int j = 0; j < c; j++)
                sum += std::exp((x[size_t(k * c + j)] - x[size_t(k * c + arg)]) * double(s));
            if (index[size_t(k)] != float(arg) || std::abs(prob[size_t(k)] - 1 / sum) > 1e-5)
                fail("ctc_best16", prob[size_t(k)], 1 / sum, k);
        }
    }
    // avg_pool16 against a plain int64 sum
    {
        const int h = 6, w = 9, c = 5, kh = 3, kw = 2, sh = 3, sw = 2;
        std::vector<int16_t> x(size_t(h) * w * c), y(size_t(2) * 4 * c);
        for (auto &v : x)
            v = int16_t(int(r.next() % 32768) - 16384);
        const Mult16 M{1431655765, 33};   // ~1/6
        avg_pool16(h, w, c, kh, kw, sh, sw, x.data(), -256, M, 128, y.data());
        for (int oy = 0; oy < 2; oy++)
            for (int ox = 0; ox < 4; ox++)
                for (int ch = 0; ch < c; ch++) {
                    int64_t s = 0;
                    for (int ky = 0; ky < kh; ky++)
                        for (int kx = 0; kx < kw; kx++)
                            s += x[size_t(((oy * sh + ky) * w + ox * sw + kx) * c + ch)] + 256;
                    const int16_t want = sat16(128 + mul_shift(s, M));
                    const int16_t got = y[size_t((oy * 4 + ox) * c + ch)];
                    if (got != want)
                        fail("avg_pool16", got, want, (oy * 4 + ox) * c + ch);
                }
    }
}

uint64_t fnv(uint64_t h, const void *p, size_t n)
{
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// Every float kernel on fixed inputs; the hash of all output bits.
uint64_t checksum()
{
    Rng r;
    uint64_t h = 0xcbf29ce484222325ull;
    const int t = 40, d = 120, heads = 8;
    std::vector<float> x(size_t(t) * d), g(d), b(d), y(size_t(t) * d), qkv(size_t(t) * 3 * d), w(size_t(3 * d) * d),
        bias(3 * d), scratch(t);
    for (auto &v : x)
        v = r.uniform(-8, 8);
    for (int i = 0; i < d; i++) {
        g[size_t(i)] = r.uniform(0.5f, 1.5f);
        b[size_t(i)] = r.uniform(-0.5f, 0.5f);
    }
    for (auto &v : w)
        v = r.uniform(-0.3f, 0.3f);
    for (auto &v : bias)
        v = r.uniform(-0.2f, 0.2f);
    layernorm_f32(size_t(t), d, x.data(), g.data(), b.data(), 1e-5f, y.data());
    h = fnv(h, y.data(), y.size() * 4);
    linear_f32(size_t(t), d, 3 * d, y.data(), w.data(), bias.data(), qkv.data());
    h = fnv(h, qkv.data(), qkv.size() * 4);
    mha_f32(t, heads, d / heads, qkv.data(), 0.2581989f, y.data(), scratch.data());
    h = fnv(h, y.data(), y.size() * 4);
    swish_f32(y.size(), y.data(), x.data());
    h = fnv(h, x.data(), x.size() * 4);
    std::vector<float> z(y.size());
    add_f32(x.size(), x.data(), y.data(), z.data());
    h = fnv(h, z.data(), z.size() * 4);
    y = z;
    std::vector<int16_t> q(y.size());
    quant16_f32(y.size(), y.data(), 0.0009f, -128, q.data());
    h = fnv(h, q.data(), q.size() * 2);
    std::vector<float> table(32768), prob(t), index(t);
    for (size_t k = 0; k < table.size(); k++)
        table[k] = exp_f32(-float(k) * 0.0009f);
    h = fnv(h, table.data(), table.size() * 4);
    ctc_best16(size_t(t), d, q.data(), table.data(), prob.data(), index.data());
    h = fnv(h, prob.data(), prob.size() * 4);
    h = fnv(h, index.data(), index.size() * 4);
    for (float v = -90.0f; v < 90.0f; v += 0.01f) {
        const float e = exp_f32(v), s = sigmoid_f32(v);
        h = fnv(h, &e, 4);
        h = fnv(h, &s, 4);
    }
    return h;
}

}  // namespace

int main()
{
    test_exp();
    test_kernels();
    // From the x86-64 build; any target must print the same.
    const uint64_t kGolden = 0xa0c3191eaf273126ull;
    const uint64_t h = checksum();
    if (h != kGolden) {
        std::printf("FAIL checksum %016llx, expected %016llx\n", (unsigned long long)h, (unsigned long long)kGolden);
        g_fail++;
    }
    std::printf("rknpu-opsf: %s, %d failed, checksum %016llx\n", g_fail ? "FAIL" : "ok", g_fail,
                (unsigned long long)h);
    return g_fail ? 1 : 0;
}
