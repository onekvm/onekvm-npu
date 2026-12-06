// SPDX-License-Identifier: MIT
// Build with -ffp-contract=off (see cpu_opsf.h).
#include "cpu_opsf.h"

#include <cmath>
#include <cstring>

namespace rknpu_ref {

float exp_f32(float x)
{
    if (x != x)
        return x;
    if (x <= -87.33654f)
        return 0.0f;
    if (x > 88.72283f)
        return INFINITY;
    const float n = std::nearbyint(x * 1.44269504088896341f);
    // ln2 = kHi + kLo; kHi has 16 significant bits, so n * kHi is exact.
    const float kHi = 0.693145751953125f, kLo = 1.42860682030941723e-06f;
    const float r = (x - n * kHi) - n * kLo;
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    // p * 2^n, n in [-126, 128]: two exact steps keep 2^n representable.
    const int e = int(n);
    const int e1 = e / 2, e2 = e - e1;
    return std::ldexp(std::ldexp(p, e1), e2);
}

float sigmoid_f32(float x) { return 1.0f / (1.0f + exp_f32(-x)); }

void avg_pool16(int h, int w, int c, int kh, int kw, int sh, int sw, const int16_t *x, int32_t zx, Mult16 M,
                int32_t zz, int16_t *out)
{
    const int oh = (h - kh) / sh + 1, ow = (w - kw) / sw + 1;
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int ch = 0; ch < c; ch++) {
                int64_t s = 0;
                for (int ky = 0; ky < kh; ky++)
                    for (int kx = 0; kx < kw; kx++)
                        s += x[(size_t(oy * sh + ky) * size_t(w) + size_t(ox * sw + kx)) * size_t(c) + size_t(ch)] - zx;
                *out++ = sat16(zz + mul_shift(s, M));
            }
}

void quant16_f32(size_t n, const float *x, float scale, int32_t zp, int16_t *out)
{
    for (size_t i = 0; i < n; i++) {
        const float q = std::nearbyint(x[i] / scale);
        if (q != q) {
            out[i] = sat16(zp);
            continue;
        }
        // Clamp first so the conversion is defined.
        const float lo = float(kQ16Min - zp), hi = float(kQ16Max - zp);
        out[i] = int16_t(int32_t(q < lo ? lo : q > hi ? hi : q) + zp);
    }
}

void layernorm_f32(size_t rows, int c, const float *x, const float *gamma, const float *beta, float eps, float *out)
{
    const float fc = float(c);
    for (size_t r = 0; r < rows; r++, x += c, out += c) {
        float s = 0.0f;
        for (int i = 0; i < c; i++)
            s += x[i];
        const float mean = s / fc;
        float v = 0.0f;
        for (int i = 0; i < c; i++) {
            const float d = x[i] - mean;
            v += d * d;
        }
        const float inv = 1.0f / std::sqrt(v / fc + eps);
        for (int i = 0; i < c; i++)
            out[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
    }
}

void linear_f32(size_t rows, int k, int n, const float *x, const float *w, const float *bias, float *out)
{
    const size_t K = size_t(k);
    for (size_t r = 0; r < rows; r++, x += k, out += n) {
        int j = 0;
        // Four outputs at a time share the loads of x; each sum keeps its order.
        for (; j + 4 <= n; j += 4) {
            const float *w0 = w + size_t(j) * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (size_t i = 0; i < K; i++) {
                const float v = x[i];
                a0 += v * w0[i];
                a1 += v * w1[i];
                a2 += v * w2[i];
                a3 += v * w3[i];
            }
            if (bias) {
                a0 += bias[j];
                a1 += bias[j + 1];
                a2 += bias[j + 2];
                a3 += bias[j + 3];
            }
            out[j] = a0;
            out[j + 1] = a1;
            out[j + 2] = a2;
            out[j + 3] = a3;
        }
        for (; j < n; j++) {
            const float *wj = w + size_t(j) * K;
            float a = 0.0f;
            for (size_t i = 0; i < K; i++)
                a += x[i] * wj[i];
            if (bias)
                a += bias[j];
            out[j] = a;
        }
    }
}

void swish_f32(size_t n, const float *x, float *out)
{
    for (size_t i = 0; i < n; i++)
        out[i] = x[i] * sigmoid_f32(x[i]);
}

void add_f32(size_t n, const float *a, const float *b, float *out)
{
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] + b[i];
}

void mha_f32(int t, int heads, int dh, const float *qkv, float scale, float *out, float *scratch)
{
    const size_t d = size_t(heads) * size_t(dh), row = 3 * d;
    for (int h = 0; h < heads; h++) {
        const size_t c0 = size_t(h) * size_t(dh);
        for (int i = 0; i < t; i++) {
            const float *q = qkv + size_t(i) * row + c0;
            float m = -INFINITY;
            for (int j = 0; j < t; j++) {
                const float *kj = qkv + size_t(j) * row + d + c0;
                float s = 0.0f;
                for (int e = 0; e < dh; e++)
                    s += q[e] * kj[e];
                s = s * scale;
                scratch[j] = s;
                if (s > m)
                    m = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < t; j++) {
                scratch[j] = exp_f32(scratch[j] - m);
                sum += scratch[j];
            }
            for (int j = 0; j < t; j++)
                scratch[j] = scratch[j] / sum;
            float *o = out + size_t(i) * d + c0;
            for (int e = 0; e < dh; e++) {
                float a = 0.0f;
                for (int j = 0; j < t; j++)
                    a += scratch[j] * qkv[size_t(j) * row + 2 * d + c0 + size_t(e)];
                o[e] = a;
            }
        }
    }
}

void ctc_best16(size_t rows, int c, const int16_t *x, const float *table, float *prob, float *index)
{
    for (size_t r = 0; r < rows; r++, x += c) {
        int arg = 0;
        int32_t best = x[0];
        for (int j = 1; j < c; j++)
            if (x[j] > best) {
                best = x[j];
                arg = j;
            }
        float sum = 0.0f;
        for (int j = 0; j < c; j++) {
            const int32_t d = best - x[j];
            sum += table[d > 32767 ? 32767 : d];
        }
        prob[r] = 1.0f / sum;
        index[r] = float(arg);
    }
}

}  // namespace rknpu_ref
