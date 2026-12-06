// SPDX-License-Identifier: MIT
// Host tests of the rknpu tool chain: integer reference, weight packing,
// model format, compiler output rules (regcmd tail, amounts, alignment,
// relocations, DMA bounds) and compile -> load -> emulate -> compare.
#include "compiler.h"
#include "emulator.h"
#include "graph_compile.h"
#include "rknpu_registers.h"
#include "rkpu_format.h"
#include "runtime.h"
#include "spec.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace rknpu;
using rknpu_ref::ConvSpec;
using rknpu_ref::Round;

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

static ConvSpec make_spec(int h, int w, int cin, int cout, int k, int stride, bool same, bool is_signed = false,
                          rknpu_ref::Activation act = rknpu_ref::Activation::None, bool dw = false)
{
    ConvSpec s;
    s.is_signed = is_signed;
    s.in_h = h;
    s.in_w = w;
    s.in_c = cin;
    s.out_c = dw ? cin : cout;
    s.k_h = s.k_w = k;
    s.stride_h = s.stride_w = stride;
    s.depthwise = dw;
    s.input = {0.02f, is_signed ? -3 : 125};
    s.weights = {0.005f, is_signed ? 0 : 131};
    s.output = {0.06f, is_signed ? 5 : 120};
    s.act = act;
    if (same)
        same_padding(s);
    return s;
}

// ------------------------------------------------------------ reference

// Straight transcription of TFLite's integer conv (reference_ops) for
// cross-checking indexing; multiplier helpers are the ones under test.
static void naive_conv(const ConvSpec &s, const uint8_t *in, const uint8_t *w, const int32_t *bias, uint8_t *out)
{
    int32_t qm;
    int shift;
    rknpu_ref::quantize_multiplier(rknpu_ref::conv_multiplier(s), &qm, &shift);
    int32_t lo, hi;
    rknpu_ref::activation_range(s, &lo, &hi);
    for (int oy = 0; oy < s.out_h(); oy++)
        for (int ox = 0; ox < s.out_w(); ox++)
            for (int oc = 0; oc < s.out_c; oc++) {
                int32_t acc = 0;
                for (int ky = 0; ky < s.k_h; ky++)
                    for (int kx = 0; kx < s.k_w; kx++) {
                        const int y = oy * s.stride_h - s.pad_top + ky, x = ox * s.stride_w - s.pad_left + kx;
                        if (y < 0 || x < 0 || y >= s.in_h || x >= s.in_w)
                            continue;
                        for (int ic = 0; ic < s.in_c; ic++) {
                            if (s.depthwise && ic != oc)
                                continue;
                            const size_t wi = s.depthwise ? (size_t(ky) * s.k_w + kx) * s.in_c + ic
                                                          : ((size_t(oc) * s.k_h + ky) * s.k_w + kx) * s.in_c + ic;
                            acc += (rknpu_ref::value(s, w[wi]) - s.weights.zero_point) *
                                   (rknpu_ref::value(s, in[(size_t(y) * s.in_w + x) * s.in_c + ic]) -
                                    s.input.zero_point);
                        }
                    }
                acc += bias[oc];
                acc = rknpu_ref::multiply_by_quantized_multiplier(acc, qm, shift) + s.output.zero_point;
                acc = std::min(std::max(acc, lo), hi);
                out[(size_t(oy) * s.out_w() + ox) * s.out_c + oc] = uint8_t(acc);
            }
}

static void test_fixed_point()
{
    int32_t q;
    int sh;
    rknpu_ref::quantize_multiplier(0.5, &q, &sh);
    CHECK_EQ(q, 1 << 30);
    CHECK_EQ(sh, 0);
    rknpu_ref::quantize_multiplier(1.0, &q, &sh);
    CHECK_EQ(q, 1 << 30);
    CHECK_EQ(sh, 1);
    rknpu_ref::quantize_multiplier(0.25, &q, &sh);
    CHECK_EQ(q, 1 << 30);
    CHECK_EQ(sh, -1);
    rknpu_ref::quantize_multiplier(0.75, &q, &sh);
    CHECK_EQ(q, 1610612736);
    CHECK_EQ(sh, 0);

    // SRDHM: a*b/2^31 rounded with gemmlowp's nudge (+ties up for positive,
    // toward zero for negative); INT32_MIN^2 saturates.
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(3, 1 << 30), 2);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(-3, 1 << 30), -1);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(1, 1 << 30), 1);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(-1, 1 << 30), 0);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(-5, 1 << 30), -2);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(INT32_MIN, INT32_MIN), INT32_MAX);
    CHECK_EQ(rknpu_ref::saturating_rounding_doubling_high_mul(1 << 30, 1 << 30), 1 << 29);

    // RoundingDivideByPOT: ties away from zero.
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(5, 1), 3);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(-5, 1), -3);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(-3, 1), -2);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(6, 2), 2);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(-6, 2), -2);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(-7, 2), -2);
    CHECK_EQ(rknpu_ref::rounding_divide_by_pot(7, 0), 7);

    // 1000 * 0.75 = 750. 0.375 = 0.75 * 2^-1 rounds twice, as TFLite does:
    // 1001 * 0.75 = 750.75 -> 751, / 2 = 375.5 -> 376 (not 375);
    // -1001: -750.75 -> -751, -375.5 -> -376.
    rknpu_ref::quantize_multiplier(0.75, &q, &sh);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(1000, q, sh), 750);
    rknpu_ref::quantize_multiplier(0.375, &q, &sh);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(1001, q, sh), 376);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(-1001, q, sh), -376);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(1000, q, sh), 375);
    // 3 * 0.375 = 1.125 -> 1; 4 * 0.375 = 1.5 -> 2; -4 * 0.375 = -1.5 -> -2.
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(4, q, sh), 2);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(-4, q, sh), -2);
    CHECK_EQ(rknpu_ref::multiply_by_quantized_multiplier(3, q, sh), 1);

    // NPU rounding modes.
    CHECK_EQ(rknpu_ref::round_shift(5, 1, Round::HalfUp), 3);
    CHECK_EQ(rknpu_ref::round_shift(-5, 1, Round::HalfUp), -2);
    CHECK_EQ(rknpu_ref::round_shift(-5, 1, Round::HalfAway), -3);
    CHECK_EQ(rknpu_ref::round_shift(5, 1, Round::HalfEven), 2);
    CHECK_EQ(rknpu_ref::round_shift(7, 1, Round::HalfEven), 4);
    CHECK_EQ(rknpu_ref::round_shift(-5, 1, Round::Trunc), -2);
    CHECK_EQ(rknpu_ref::round_shift(-5, 1, Round::Floor), -3);
    CHECK_EQ(rknpu_ref::round_shift(-5, 0, Round::Floor), -5);
}

static void test_activation_range()
{
    ConvSpec s = make_spec(4, 4, 4, 4, 1, 1, false);
    s.output = {0.05f, 100};
    int32_t lo, hi;
    s.act = rknpu_ref::Activation::None;
    rknpu_ref::activation_range(s, &lo, &hi);
    CHECK_EQ(lo, 0);
    CHECK_EQ(hi, 255);
    s.act = rknpu_ref::Activation::Relu;
    rknpu_ref::activation_range(s, &lo, &hi);
    CHECK_EQ(lo, 100);
    CHECK_EQ(hi, 255);
    s.act = rknpu_ref::Activation::Relu6;   // 6 / 0.05 = 120
    rknpu_ref::activation_range(s, &lo, &hi);
    CHECK_EQ(lo, 100);
    CHECK_EQ(hi, 220);
    s.act = rknpu_ref::Activation::ReluN1To1;   // +-20
    rknpu_ref::activation_range(s, &lo, &hi);
    CHECK_EQ(lo, 80);
    CHECK_EQ(hi, 120);
    s.is_signed = true;
    s.output = {0.05f, -100};
    s.act = rknpu_ref::Activation::Relu6;
    rknpu_ref::activation_range(s, &lo, &hi);
    CHECK_EQ(lo, -100);
    CHECK_EQ(hi, 20);
}

static void test_hand_conv()
{
    // 3x3x1 input, 2x2 kernel, one output channel. Multiplier exactly 0.5
    // (scales 1, 0.5, 1). x - 128 = [2 -2 0; 3 -3 1; 0 0 0],
    // w - 128 = [1 2; -1 0].
    ConvSpec s;
    s.in_h = s.in_w = 3;
    s.in_c = 1;
    s.out_c = 1;
    s.k_h = s.k_w = 2;
    s.input = {1.f, 128};
    s.weights = {0.5f, 128};
    s.output = {1.f, 100};
    CHECK(rknpu_ref::check(s).empty());
    const uint8_t in[9] = {130, 126, 128, 131, 125, 129, 128, 128, 128};
    const uint8_t w[4] = {129, 130, 127, 128};
    uint8_t out[4];
    // Accumulators with bias 1: -4, 2, -2, 0 -> -2, 1, -1, 0.
    int32_t bias = 1;
    rknpu_ref::conv_tflite(s, in, w, &bias, out);
    CHECK_EQ(out[0], 98);
    CHECK_EQ(out[1], 101);
    CHECK_EQ(out[2], 99);
    CHECK_EQ(out[3], 100);
    // Bias 0: -5, 1, -3, -1 -> ties: -2.5 -> -2, 0.5 -> 1, -1.5 -> -1, -0.5 -> 0.
    bias = 0;
    rknpu_ref::conv_tflite(s, in, w, &bias, out);
    CHECK_EQ(out[0], 98);
    CHECK_EQ(out[1], 101);
    CHECK_EQ(out[2], 99);
    CHECK_EQ(out[3], 100);
    // SAME padding (pad bottom/right 1): padded taps contribute nothing.
    s.pad_bottom = s.pad_right = 1;
    uint8_t out9[9];
    bias = 0;
    rknpu_ref::conv_tflite(s, in, w, &bias, out9);
    // (2,2): only x[2][2]-128 = 0 -> 0; (0,2): 0*1 + 1*(-1) = -1 -> 0 (tie toward zero);
    // (2,0): 0; (1,2): 1*1 + 0 = 1 -> 0.5 -> 1.
    CHECK_EQ(out9[8], 100);
    CHECK_EQ(out9[2], 100);
    CHECK_EQ(out9[6], 100);
    CHECK_EQ(out9[5], 101);
    // Clamp: big positive accumulator saturates at 255.
    s.pad_bottom = s.pad_right = 0;
    bias = 1000;
    rknpu_ref::conv_tflite(s, in, w, &bias, out);
    CHECK_EQ(out[0], 255);
    bias = -1000;
    rknpu_ref::conv_tflite(s, in, w, &bias, out);
    CHECK_EQ(out[0], 0);
}

static void test_random_reference()
{
    struct Case {
        int h, w, cin, cout, k, stride;
        bool same, is_signed, dw;
        rknpu_ref::Activation act;
    } cases[] = {
        {5, 7, 3, 4, 3, 1, true, false, false, rknpu_ref::Activation::None},
        {8, 8, 16, 16, 1, 1, false, true, false, rknpu_ref::Activation::Relu},
        {9, 6, 5, 7, 3, 2, true, false, false, rknpu_ref::Activation::Relu6},
        {6, 6, 8, 8, 3, 1, true, true, true, rknpu_ref::Activation::ReluN1To1},
        {7, 5, 4, 2, 5, 3, false, false, false, rknpu_ref::Activation::None},
    };
    for (int i = 0; i < int(sizeof(cases) / sizeof(cases[0])); i++) {
        const Case &c = cases[i];
        ConvModel m;
        m.spec = make_spec(c.h, c.w, c.cin, c.cout, c.k, c.stride, c.same, c.is_signed, c.act, c.dw);
        CHECK(rknpu_ref::check(m.spec).empty());
        random_coefficients(m, 100 + i);
        const auto in = random_input(m.spec, 200 + i);
        std::vector<uint8_t> a(m.spec.output_size()), b(a.size());
        rknpu_ref::conv_tflite(m.spec, in.data(), m.weights.data(), m.bias.data(), a.data());
        naive_conv(m.spec, in.data(), m.weights.data(), m.bias.data(), b.data());
        CHECK(a == b);
        // The NPU model with a nearest requant and half-away rounding stays
        // within one step of TFLite.
        rknpu_ref::NpuRequant rq;
        SocParams soc = soc_rv1106();
        soc.requant_nearest = 1;
        CompileOutput co;
        std::string err;
        if (m.spec.in_c >= 2 && compile_conv(m, soc, co, &err) == 0) {
            std::vector<uint8_t> n(a.size());
            rknpu_ref::conv_npu(m.spec, co.requant, Round::HalfAway, Round::HalfAway, in.data(), m.weights.data(),
                                m.bias.data(), n.data());
            int worst = 0;
            for (size_t k = 0; k < a.size(); k++)
                worst = std::max(worst, std::abs(int(a[k]) - int(n[k])));
            CHECK(worst <= 1);
        }
    }
}

// --------------------------------------------------------- weight packing

static void test_pack_weights()
{
    const SocParams soc = soc_rv1106();
    struct Case {
        int cin, cout, k;
        bool dw;
    } cases[] = {{16, 16, 1, false}, {3, 5, 3, false}, {40, 48, 3, false}, {64, 33, 1, false},
                 {32, 32, 3, true},  {20, 20, 3, true}, {70, 17, 2, false}};
    for (const Case &c : cases) {
        ConvModel m;
        m.spec = make_spec(8, 8, c.cin, c.cout, c.k, 1, true, false, rknpu_ref::Activation::None, c.dw);
        random_coefficients(m, uint64_t(c.cin * 131 + c.cout));
        const auto packed = pack_weights(m.spec, m.weights.data(), soc);
        const uint32_t C = (uint32_t(c.cin) + 15) / 16 * 16;
        const uint32_t K = c.dw ? 1 : (uint32_t(m.spec.out_c) + 1) / 2 * 2;
        const uint32_t KK = uint32_t(c.k) * uint32_t(c.k);
        CHECK_EQ(packed.size(), size_t(K) * KK * C);
        // Independent index: kernel groups of weight_atomic, input channel
        // groups of weight_channel_group (depthwise: depthwise_align).
        const uint32_t wa = soc.weight_atomic, g = c.dw ? soc.depthwise_align : soc.weight_channel_group;
        const int32_t wzp8 = m.spec.weights.zero_point - 128;
        bool ok = true;
        for (uint32_t k = 0; k < K; k++)
            for (uint32_t ky = 0; ky < uint32_t(c.k); ky++)
                for (uint32_t kx = 0; kx < uint32_t(c.k); kx++)
                    for (uint32_t ic = 0; ic < C; ic++) {
                        const uint32_t k1 = k / wa, k2 = k % wa, kin = std::min(wa, K - k1 * wa);
                        const uint32_t c1 = ic / g, c2 = ic % g, cin = std::min(g, C - c1 * g);
                        const size_t off = size_t(k1) * wa * KK * C + size_t(c1) * kin * KK * g +
                                           (size_t(ky * c.k + kx) * kin + k2) * cin + c2;
                        int32_t want;
                        if (k >= uint32_t(m.spec.out_c))
                            want = 0;
                        else if (ic >= uint32_t(c.cin))
                            want = wzp8;
                        else if (c.dw)
                            want = int32_t(m.weights[(size_t(ky) * c.k + kx) * c.cin + ic]) - 128;
                        else
                            want = int32_t(m.weights[((size_t(k) * c.k + ky) * c.k + kx) * c.cin + ic]) - 128;
                        if (off >= packed.size() || int8_t(packed[off]) != want)
                            ok = false;
                    }
        CHECK(ok);
    }
}

// ------------------------------------------------------------ compiling

static bool compile(const ConvModel &m, CompileOutput &out, const SocParams &soc = soc_rv1106())
{
    std::string err;
    const int rc = compile_conv(m, soc, out, &err);
    if (rc)
        std::fprintf(stderr, "compile %s: %s\n", m.spec.depthwise ? "dw" : "conv", err.c_str());
    return rc == 0;
}

static ConvModel random_model(const ConvSpec &s, uint64_t seed)
{
    ConvModel m;
    m.spec = s;
    random_coefficients(m, seed);
    return m;
}

static const uint64_t *task_cmds(const rkpu::Model &md, uint32_t t)
{
    const rkpu::TaskEntry &e = md.tasks[t];
    return reinterpret_cast<const uint64_t *>(md.data.data() + md.bos[e.regcmd_bo].init_offset + e.regcmd_offset);
}

// PC rules for RV1106: tail layout, fetch/amount, chain, alignment.
static void check_pc_rules(const rkpu::Model &md, const SocParams &soc)
{
    CHECK_EQ(md.pc_data_amount_scale, 2);
    CHECK_EQ(md.pc_task_number_bits, 16);
    CHECK(md.tasks.size() <= 0xffff);
    for (uint32_t t = 0; t < md.tasks.size(); t++) {
        const rkpu::TaskEntry &e = md.tasks[t];
        const uint64_t *c = task_cmds(md, t);
        const uint32_t n = e.regcmd_count;
        CHECK_EQ(e.regcmd_offset % soc.regcmd_align, 0);
        CHECK_EQ(e.int_mask, 0x300);
        // Kernel PC_DATA_AMOUNT: beats of two commands, minus one, 16 bits.
        const uint64_t fetch = rkpu::fetch_bytes(n, 2);
        CHECK_EQ(fetch, uint64_t((n + 1) / 2) * 16);
        CHECK((n + 1) / 2 - 1 <= 0xffff);
        const rkpu::BoEntry &rb = md.bos[e.regcmd_bo];
        CHECK(e.regcmd_offset + fetch <= rb.init_size);
        if (n % 2)
            CHECK_EQ(c[n], 0);   // the beat padding fetched after the tail
        CHECK(check_regcmd(c, n, nullptr).empty());
        CHECK_EQ(c[n - 1], 0x00810000001d0008ull);
        CHECK_EQ(c[n - 2], 0x0041000000000000ull);
        const bool last = t + 1 == md.tasks.size();
        if (last) {
            // Mesa: a raw zero for a single task, PC_BASE_ADDRESS = 0 otherwise.
            CHECK_EQ(c[n - 4], md.tasks.size() == 1 ? 0 : (uint64_t(PC + 1) << 48) | REG_PC_BASE_ADDRESS);
            CHECK_EQ(c[n - 3], (uint64_t(PC + 1) << 48) | REG_PC_REGISTER_AMOUNTS);
        } else {
            const uint32_t nn = md.tasks[t + 1].regcmd_count;
            // Mesa's in-stream amount: (commands before the tail) / 2,
            // rounded up to even.
            const uint32_t amount = ((nn - 4) / 2 + 1) / 2 * 2;
            CHECK_EQ(c[n - 3], (uint64_t(PC + 1) << 48) | (uint64_t(amount) << 16) | REG_PC_REGISTER_AMOUNTS);
            CHECK_EQ(c[n - 4], (uint64_t(PC + 1) << 48) | REG_PC_BASE_ADDRESS);   // template, relocated
            bool found = false;
            for (const auto &r : md.relocs)
                if (r.bo == e.regcmd_bo && r.offset == e.regcmd_offset + uint64_t(n - 4) * 8)
                    found = r.target_bo == md.tasks[t + 1].regcmd_bo && r.addend == md.tasks[t + 1].regcmd_offset;
            CHECK(found);
        }
    }
}

static void test_compile_rules()
{
    const SocParams soc = soc_rv1106();
    // Task and layout structure without the extra channels of fold_bias.
    SocParams nf = soc;
    nf.fold_bias = 0;
    // Small conv: one image-mode load task, a weight preload task, then the
    // compute task (Mesa's programming: a single task).
    {
        CompileOutput co;
        CHECK(compile(random_model(make_spec(8, 8, 16, 16, 1, 1, false), 1), co));
        CHECK_EQ(co.model.tasks.size(), 3);
        check_pc_rules(co.model, soc);
        CHECK_EQ(co.model.relocs.size(), 14);
        CHECK(rkpu::validate(co.model, nullptr) == 0);
        SocParams no_preload = soc;
        no_preload.grouped_weight_preload = 0;
        CHECK(compile(random_model(make_spec(8, 8, 16, 16, 1, 1, false), 1), co, no_preload));
        CHECK_EQ(co.model.tasks.size(), 2);
        CHECK_EQ(co.model.relocs.size(), 9);
        SocParams mesa = soc;
        mesa.rv1106_grouped = 0;
        CHECK(compile(random_model(make_spec(8, 8, 16, 16, 1, 1, false), 1), co, mesa));
        CHECK_EQ(co.model.tasks.size(), 1);
        check_pc_rules(co.model, mesa);
        CHECK_EQ(co.model.relocs.size(), 4);
    }
    // Grouped layout: input rows padded to 64 bytes, C2 = 4 output with
    // one surface per 4 kernels, output rows padded to whole DPU lines.
    {
        CompileOutput co;
        CHECK(compile(random_model(make_spec(31, 31, 40, 17, 3, 2, false), 8), co, nf));
        const rkpu::TensorEntry &in = co.model.tensors[0], &out = co.model.tensors[1];
        CHECK_EQ(in.c2, 32);
        CHECK_EQ(in.surfaces, 2);
        CHECK_EQ(in.line_stride, 1024);
        CHECK_EQ(out.c2, 4);
        CHECK_EQ(out.surfaces, 5);
        CHECK_EQ(out.line_stride, 64);   // 15 columns padded to 16
        CHECK_EQ(out.surface_stride, 16 * 15 * 4);
        CHECK_EQ(out.offset, 0);   // no lead groups by default
        SocParams lead = nf;
        lead.grouped_lead_groups = 1;
        CHECK(compile(random_model(make_spec(31, 31, 40, 17, 3, 2, false), 8), co, lead));
        CHECK_EQ(co.model.tensors[1].offset, co.model.tensors[1].surface_stride);   // one lead group first
    }
    // Kernel ranges: at most 32 KiB of weights per task including the lead
    // group (8 groups of 4608 bytes -> 6 + 2), ranges in reverse order; each
    // range is a preload task and a compute task after the load task.
    {
        CompileOutput co;
        CHECK(compile(random_model(make_spec(8, 8, 32, 32, 3, 1, true), 9), co, nf));
        CHECK_EQ(co.model.tasks.size(), 5);
        check_pc_rules(co.model, soc);
        SocParams one = nf;
        one.weight_task_bytes = 0;
        CHECK(compile(random_model(make_spec(8, 8, 32, 32, 3, 1, true), 9), co, one));
        CHECK_EQ(co.model.tasks.size(), 3);
    }
    // Stored border: same padding is kept in the input tensor (stride 2 pads
    // only bottom and right), the hardware runs a valid conv.
    {
        CompileOutput co;
        CHECK(compile(random_model(make_spec(8, 8, 16, 16, 3, 1, true), 3), co));
        CHECK_EQ(co.model.tasks.size() > 0, true);
        CHECK_EQ(co.model.tensors[0].origin, (1u << 16) | 1u);
        CHECK(co.model.tensors[0].line_stride >= 10u * co.model.tensors[0].c2);
        CHECK(compile(random_model(make_spec(16, 16, 16, 16, 3, 2, true), 3), co));
        CHECK_EQ(co.model.tensors[0].origin, 0u);
        CHECK(co.model.tensors[0].line_stride >= 17u * co.model.tensors[0].c2);
        CHECK_EQ(co.model.tensors[1].origin, 0u);
    }
    // Large input: split into several chained tasks.
    {
        CompileOutput co;
        CHECK(compile(random_model(make_spec(96, 96, 32, 32, 3, 1, true), 2), co));
        CHECK(co.model.tasks.size() > 1);
        check_pc_rules(co.model, soc);
        CHECK_EQ(co.model.relocs.size(), 5 * co.model.tasks.size() - 1);
    }
    // Unsupported -> -ENOTSUP, invalid -> -EINVAL.
    {
        CompileOutput co;
        std::string err;
        ConvModel m = random_model(make_spec(8, 8, 1, 16, 3, 1, true), 3);
        CHECK_EQ(compile_conv(m, soc, co, &err), -ENOTSUP);
        m = random_model(make_spec(8, 8, 16, 16, 3, 1, true), 3);
        m.spec.stride_h = m.spec.stride_w = 9;
        CHECK_EQ(compile_conv(m, soc, co, &err), -ENOTSUP);
        m = random_model(make_spec(8, 8, 16, 16, 3, 1, true), 3);
        m.weights.pop_back();
        CHECK_EQ(compile_conv(m, soc, co, &err), -EINVAL);
        SocParams bad = soc;
        bad.dma_address_bits = 40;
        m = random_model(make_spec(8, 8, 16, 16, 3, 1, true), 3);
        CHECK(compile_conv(m, bad, co, &err) != 0);
    }
}

// --------------------------------------------------------------- format

static void test_format()
{
    CompileOutput co;
    CHECK(compile(random_model(make_spec(16, 16, 32, 16, 3, 1, true), 4), co));
    const std::vector<uint8_t> bytes = rkpu::serialize(co.model);
    rkpu::Model m;
    std::string err;
    CHECK_EQ(rkpu::parse(bytes.data(), bytes.size(), m, &err), 0);
    CHECK(rkpu::serialize(m) == bytes);
    CHECK_EQ(m.tensors.size(), 2);
    CHECK_EQ(m.segments.size(), 1);

    // Every truncation is rejected, none crashes.
    int bad_prefix = 0;
    for (size_t n = 0; n < bytes.size(); n++)
        if (rkpu::parse(bytes.data(), n, m, nullptr) != 0)
            bad_prefix++;
    CHECK_EQ(bad_prefix, bytes.size());
    // Random corruption must not crash; accepted files must validate.
    Rng r(9);
    for (int i = 0; i < 3000; i++) {
        std::vector<uint8_t> b = bytes;
        for (int k = 0; k < 1 + i % 4; k++)
            b[r.next() % b.size()] ^= uint8_t(1u << (r.next() % 8));
        if (rkpu::parse(b.data(), b.size(), m, nullptr) == 0)
            CHECK_EQ(rkpu::validate(m, nullptr), 0);
    }

    auto expect = [&](int want, const std::function<void(rkpu::Model &)> &mut) {
        rkpu::Model x = co.model;
        mut(x);
        CHECK_EQ(rkpu::validate(x, nullptr), want);
        const auto b = rkpu::serialize(x);
        CHECK_EQ(rkpu::parse(b.data(), b.size(), m, nullptr), want);
    };
    expect(-EINVAL, [](rkpu::Model &x) { x.relocs[0].offset += 4; });
    expect(-EINVAL, [](rkpu::Model &x) { x.relocs[0].offset = x.bos[0].init_size; });
    expect(-EINVAL, [](rkpu::Model &x) { x.relocs[0].target_bo = 99; });
    expect(-EINVAL, [](rkpu::Model &x) {
        x.data[x.bos[0].init_offset + x.relocs[0].offset + 3] = 1;   // template value not zero
    });
    expect(-EINVAL, [](rkpu::Model &x) { x.tasks[0].regcmd_count += 1000; });
    expect(-EINVAL, [](rkpu::Model &x) { x.tasks[0].int_mask = 0; });
    expect(-EINVAL, [](rkpu::Model &x) { x.tensors[0].offset = x.bos[x.tensors[0].bo].size; });
    expect(-EINVAL, [](rkpu::Model &x) { x.tensors[1].io_index = 3; });
    expect(-EINVAL, [](rkpu::Model &x) { x.tensors[1].origin = 1000; });         // output border past the plane
    expect(-EINVAL, [](rkpu::Model &x) { x.tensors[0].origin = 1000u << 16; });    // border past the row
    expect(-EINVAL, [](rkpu::Model &x) { x.tensors[0].origin = 1000; });           // border past the plane
    expect(-EINVAL, [](rkpu::Model &x) {   // map on an output
        x.chan_map = {rkpu::kChanConst | 1};
        x.tensors[1].chan_map_first = 0;
        x.tensors[1].chan_map_count = 1;
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // past the section
        x.tensors[0].chan_map_first = uint32_t(x.chan_map.size());
        x.tensors[0].chan_map_count = 1;
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // source channel out of range
        x.chan_map = {uint32_t(x.tensors[0].dims[3])};
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = 1;
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // constant with stray bits
        x.chan_map = {rkpu::kChanConst | 0x100};
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = 1;
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // more channels than stored
        const rkpu::TensorEntry &t = x.tensors[0];
        x.chan_map.assign(t.surfaces * t.c2 + 1, 0);
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = uint32_t(x.chan_map.size());
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // pad marker with stray bits
        x.chan_map = {rkpu::kChanPad | 1};
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = 1;
    });
    expect(0, [](rkpu::Model &x) {
        const rkpu::TensorEntry &t = x.tensors[0];
        x.chan_map.assign(t.surfaces * t.c2, rkpu::kChanConst | 0xff);
        x.chan_map[0] = rkpu::kChanPad;
        for (uint32_t c = 0; c < t.dims[3]; c++)
            x.chan_map[1 + c] = uint32_t(t.dims[3]) - 1 - c;
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = uint32_t(x.chan_map.size());
    });
    expect(-EINVAL, [](rkpu::Model &x) {   // element channel 0 missing
        const rkpu::TensorEntry &t = x.tensors[0];
        x.chan_map.assign(t.surfaces * t.c2, rkpu::kChanConst | 0xff);
        for (uint32_t c = 1; c < t.dims[3]; c++)
            x.chan_map[c] = c;
        x.tensors[0].chan_map_first = 0;
        x.tensors[0].chan_map_count = uint32_t(x.chan_map.size());
    });
    expect(-EINVAL, [](rkpu::Model &x) { x.pc_task_number_bits = 13; });
    expect(-EINVAL, [](rkpu::Model &x) { x.bos[1].size = 65u << 20; });
    expect(-ENOTSUP, [](rkpu::Model &x) { x.dma_address_bits = 40; });
    expect(-EINVAL, [](rkpu::Model &x) { x.segments[0].kind = rkpu::SEG_CPU; });   // tasks of a CPU segment

    std::vector<uint8_t> b = bytes;
    b[0] ^= 1;
    CHECK_EQ(rkpu::parse(b.data(), b.size(), m, nullptr), -EINVAL);
    b = bytes;
    b[8] = 2;   // newer format version
    CHECK_EQ(rkpu::parse(b.data(), b.size(), m, nullptr), -ENOTSUP);
}

// ------------------------------------------------- load, relocate, run

static int run_on_emu(const ConvModel &m, const CompileOutput &co, EmuDevice &dev, uint64_t seed,
                      std::vector<uint8_t> *got_out = nullptr, std::unique_ptr<LoadedModel> *keep = nullptr)
{
    const auto bytes = rkpu::serialize(co.model);
    std::unique_ptr<LoadedModel> lm;
    std::string err;
    int rc = LoadedModel::load(dev, bytes.data(), bytes.size(), lm, &err);
    if (rc) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return rc;
    }
    const auto in = random_input(m.spec, seed);
    std::vector<uint8_t> got(m.spec.output_size(), 0xa5), want(got.size());
    onekvm_npu_buffer_v1 ib{sizeof(onekvm_npu_buffer_v1), const_cast<uint8_t *>(in.data()), in.size()},
        ob{sizeof(onekvm_npu_buffer_v1), got.data(), got.size()};
    rc = lm->run(&ib, 1, &ob, 1, 0);
    if (rc) {
        std::fprintf(stderr, "run: %d %s\n", rc, dev.last_error().c_str());
        return rc;
    }
    const std::vector<int32_t> bias = m.bias.empty() ? std::vector<int32_t>(m.spec.out_c, 0) : m.bias;
    rknpu_ref::conv_npu(m.spec, co.requant, dev.options().round, dev.options().truncate_round, in.data(),
                        m.weights.data(), bias.data(), want.data());
    if (got_out)
        *got_out = got;
    if (keep)
        *keep = std::move(lm);
    if (got != want) {
        size_t bad = 0, first = 0;
        for (size_t k = 0; k < got.size(); k++)
            if (got[k] != want[k] && !bad++)
                first = k;
        std::fprintf(stderr, "emulated output differs in %zu of %zu bytes (first %zu: %u vs %u)\n", bad, got.size(),
                     first, got[first], want[first]);
        return -EIO;
    }
    return 0;
}

// Channel map: copies of input channels inside the element area (pad
// value in the border), constants everywhere, pad markers and channels past
// the map hold the pad value.
static void test_channel_map()
{
    rkpu::TensorEntry t{};
    t.dtype = ONEKVM_NPU_DTYPE_U8;
    t.dims[0] = 1;
    t.dims[1] = 2;
    t.dims[2] = 3;
    t.dims[3] = 3;
    t.c2 = 4;
    t.surfaces = 2;
    t.origin = 1u << 16 | 1u;    // one border column on the left, one row on top
    t.line_stride = 5 * 4;        // 3 + 1 columns used, one spare
    t.surface_stride = 4 * t.line_stride;   // 2 + 1 rows used, one spare
    t.size = t.surface_stride * 2;
    t.pad_value = -7;
    t.chan_map_count = 7;
    const uint32_t map[7] = {0, 1, 2, 2, rkpu::kChanConst | 127, rkpu::kChanConst | 0x81, rkpu::kChanPad};
    std::vector<uint8_t> nhwc(2 * 3 * 3), npu(t.size, 0xee);
    for (size_t i = 0; i < nhwc.size(); i++)
        nhwc[i] = uint8_t(100 + i);
    pack_tensor(t, map, nhwc.data(), npu.data());
    bool ok = true;
    for (uint32_t ch = 0; ch < 8; ch++)
        for (uint32_t y = 0; y < 4; y++)
            for (uint32_t x = 0; x < 5; x++) {
                const uint8_t got = npu[(ch / 4) * t.surface_stride + y * t.line_stride + x * 4 + ch % 4];
                const bool inside = y >= 1 && y < 3 && x >= 1 && x < 4;
                const size_t e = ((y - 1) * 3 + (x - 1)) * 3;
                int want = -7;
                if (ch < 3)
                    want = inside ? int8_t(nhwc[e + ch] ^ 0x80) : -7;
                else if (ch == 3)
                    want = inside ? int8_t(nhwc[e + 2] ^ 0x80) : -7;
                else if (ch == 4)
                    want = 127;
                else if (ch == 5)
                    want = -127;
                if (int8_t(got) != want)
                    ok = false;
            }
    CHECK(ok);
}

// fold_bias: zero-point and bias terms go through the MAC array.
static void test_fold()
{
    const SocParams soc = soc_rv1106();
    // Zero points 128 and no bias: nothing to fold.
    {
        ConvModel m = random_model(make_spec(8, 8, 16, 16, 3, 1, true), 11);
        m.spec.input.zero_point = m.spec.weights.zero_point = 128;
        std::fill(m.bias.begin(), m.bias.end(), 0);
        CompileOutput co;
        CHECK(compile(m, co));
        CHECK(co.model.chan_map.empty());
        CHECK_EQ(co.model.tensors[0].chan_map_count, 0);
        EmuDevice dev;
        CHECK_EQ(run_on_emu(m, co, dev, 12), 0);
    }
    // Weight zero point 129: w = 0 gives -129, a copy of that channel holds
    // the -1; channels 1 and 3 need one. Bias and -zx8 * sum W go into
    // constant channels (127 per tap, remainder on a 1 channel).
    {
        ConvModel m = random_model(make_spec(6, 6, 8, 4, 1, 1, false), 13);
        m.spec.input.zero_point = 126;
        m.spec.weights.zero_point = 129;
        for (auto &w : m.weights)
            w = uint8_t(std::max(1, int(w)));
        m.weights[0 * 8 + 1] = 0;
        m.weights[2 * 8 + 3] = 0;
        m.weights[3 * 8 + 5] = 255;   // 126: no copy
        m.bias = {30000, -30000, 127, 0};
        CompileOutput co;
        CHECK(compile(m, co));
        const std::vector<uint32_t> &map = co.model.chan_map;
        CHECK(map.size() >= 11);
        if (map.size() >= 11) {
            CHECK_EQ(map[0], 0u);
            CHECK_EQ(map[7], 7u);
            CHECK_EQ(map[8], 1u);
            CHECK_EQ(map[9], 3u);
            CHECK(map[10] & rkpu::kChanConst);
        }
        CHECK_EQ(co.model.tensors[0].chan_map_count, map.size());
        CHECK(co.model.notes.find("folded bias") != std::string::npos);
        // Stored border, no hardware padding: CNA pad value 0 in every task.
        for (uint32_t t = 0; t < co.model.tasks.size(); t++) {
            const uint64_t *c = task_cmds(co.model, t);
            for (uint32_t i = 0; i + 4 < co.model.tasks[t].regcmd_count; i++)
                if ((c[i] & 0xffff) == REG_CNA_PAD_CON1)
                    CHECK_EQ((c[i] >> 16) & 0xffffffffu, 0u);
        }
        EmuDevice dev;
        CHECK_EQ(run_on_emu(m, co, dev, 14), 0);
    }
    // Whole range of W (zero point 0 and 255: W from -255 to 255) and large
    // biases, 3x3 same padding: every output byte matches the integer model.
    for (int zw : {0, 255}) {
        ConvModel m = random_model(make_spec(9, 7, 20, 12, 3, 1, true), 15 + zw);
        m.spec.weights.zero_point = zw;
        for (size_t i = 0; i < m.weights.size(); i++)
            m.weights[i] = uint8_t(i % 3 == 0 ? 255 - zw : m.weights[i]);
        for (size_t i = 0; i < m.bias.size(); i++)
            m.bias[i] = int32_t(i % 2 ? 400000 : -400000);
        CompileOutput co;
        CHECK(compile(m, co));
        EmuDevice dev;
        CHECK_EQ(run_on_emu(m, co, dev, 16), 0);
    }
    // Not folded: ReLU above -128, depthwise.
    {
        CompileOutput co;
        std::string err;
        const ConvModel relu = random_model(make_spec(8, 8, 16, 16, 1, 1, false, false, rknpu_ref::Activation::Relu), 17);
        CHECK_EQ(compile_conv(relu, soc, co, &err), -ENOTSUP);
    }
}

static void test_relocations()
{
    const ConvModel m = random_model(make_spec(96, 96, 32, 32, 3, 1, true), 5);
    CompileOutput co;
    CHECK(compile(m, co));
    EmuDevice dev;
    std::unique_ptr<LoadedModel> lm;
    CHECK_EQ(run_on_emu(m, co, dev, 6, nullptr, &lm), 0);
    if (!lm)
        return;
    const rkpu::Model &md = co.model;
    const std::vector<Bo> &bos = lm->bos();
    const Bo &rb = bos[CBO_REGCMD];
    // Every relocated command: value = target DMA + addend, other bits kept.
    std::vector<bool> patched(md.bos[CBO_REGCMD].init_size / 8, false);
    for (const auto &r : md.relocs) {
        uint64_t now, tmpl;
        std::memcpy(&now, rb.map + r.offset, 8);
        std::memcpy(&tmpl, md.data.data() + md.bos[CBO_REGCMD].init_offset + r.offset, 8);
        CHECK_EQ((now >> 16) & 0xffffffffu, bos[r.target_bo].dma + r.addend);
        CHECK_EQ(now & ~(0xffffffffull << 16), tmpl & ~(0xffffffffull << 16));
        patched[r.offset / 8] = true;
    }
    // Everything else is the template, byte for byte.
    bool same = true;
    for (size_t k = 0; k < patched.size(); k++)
        if (!patched[k] && std::memcmp(rb.map + k * 8, md.data.data() + md.bos[CBO_REGCMD].init_offset + k * 8, 8))
            same = false;
    CHECK(same);
    // Address registers point into the expected buffers.
    for (uint32_t t = 0; t < md.tasks.size(); t++) {
        const uint64_t *c = reinterpret_cast<const uint64_t *>(rb.map + md.tasks[t].regcmd_offset);
        for (uint32_t i = 0; i + 4 < md.tasks[t].regcmd_count; i++) {
            const uint32_t reg = uint32_t(c[i] & 0xffff), v = uint32_t(c[i] >> 16);
            int want = -1;
            if (reg == REG_CNA_FEATURE_DATA_ADDR)
                want = CBO_INPUT;
            else if (reg == REG_CNA_DCOMP_ADDR0)
                want = CBO_WEIGHTS;
            else if (reg == REG_DPU_DST_BASE_ADDR)
                want = CBO_OUTPUT;
            else if (reg == REG_DPU_RDMA_RDMA_BS_BASE_ADDR)
                want = CBO_BIASES;
            if (want >= 0)
                CHECK(v >= bos[want].dma && v < bos[want].dma + md.bos[want].size);
        }
    }
    // The BO handle lists of the job: inputs and outputs as the model says.
    CHECK_EQ(md.segments[0].in_count, 3);
    CHECK_EQ(md.segments[0].out_count, 1);
    CHECK_EQ(md.bo_lists[md.segments[0].bo_list + 3], CBO_OUTPUT);
}

static void test_bounds_detection()
{
    // Every task writes more than a page (the emulator rounds BOs to pages).
    const ConvModel m = random_model(make_spec(32, 32, 32, 32, 3, 1, true), 7);
    CompileOutput co;
    CHECK(compile(m, co));
    {
        // Output written past the end of the output buffer.
        CompileOutput bad = co;
        for (auto &r : bad.model.relocs)
            if (r.target_bo == CBO_OUTPUT)
                r.addend = bad.model.bos[CBO_OUTPUT].size - 64;
        CHECK_EQ(rkpu::validate(bad.model, nullptr), 0);
        EmuDevice dev;
        CHECK(run_on_emu(m, bad, dev, 1) != 0);
        CHECK(dev.last_error().find("output DMA") != std::string::npos);
    }
    {
        // A relocation aimed at the wrong place moves the read out of bounds.
        CompileOutput bad = co;
        for (auto &r : bad.model.relocs)
            if (r.target_bo == CBO_INPUT)
                r.addend = bad.model.bos[CBO_INPUT].size - 64;
        EmuDevice dev;
        CHECK(run_on_emu(m, bad, dev, 1) != 0);
    }
    {
        // Output listed as an input buffer (input and output swapped in the
        // job's lists): the write must be refused.
        CompileOutput bad = co;
        auto &l = bad.model.bo_lists;
        const auto &s = bad.model.segments[0];
        std::swap(l[s.bo_list], l[s.bo_list + s.in_count]);
        EmuDevice dev;
        CHECK(run_on_emu(m, bad, dev, 1) != 0);
        CHECK(dev.last_error().find("output buffers") != std::string::npos);
    }
    {
        // Driver reports other PC parameters: model refused with -ENOTSUP.
        SocParams other = soc_rv1106();
        other.pc_task_number_bits = 12;
        EmuOptions o;
        o.soc = other;
        EmuDevice dev(o);
        CHECK_EQ(run_on_emu(m, co, dev, 1), -ENOTSUP);
    }
}

static void test_end_to_end()
{
    struct Case {
        int h, w, cin, cout, k, stride;
        bool same, is_signed, dw;
        rknpu_ref::Activation act;
    } cases[] = {
        {8, 8, 16, 16, 1, 1, false, false, false, rknpu_ref::Activation::None},
        {8, 8, 16, 32, 3, 1, true, false, false, rknpu_ref::Activation::Relu},
        {16, 16, 32, 16, 3, 2, true, false, false, rknpu_ref::Activation::None},
        {31, 31, 64, 32, 3, 1, false, false, false, rknpu_ref::Activation::None},
        {16, 16, 3, 16, 3, 1, true, false, false, rknpu_ref::Activation::None},
        {12, 20, 24, 20, 3, 1, true, false, false, rknpu_ref::Activation::None},
        {8, 8, 16, 16, 1, 1, false, true, false, rknpu_ref::Activation::None},
        {16, 16, 32, 32, 3, 1, true, true, false, rknpu_ref::Activation::Relu},
        {96, 96, 64, 32, 3, 1, true, false, false, rknpu_ref::Activation::None},
        {16, 16, 32, 32, 3, 1, true, false, true, rknpu_ref::Activation::None},
        // Grouped path: weights in several kernel-group ranges, bands with
        // stride 2, odd output rows.
        {12, 12, 256, 72, 3, 1, true, false, false, rknpu_ref::Activation::None},
        {128, 128, 32, 16, 3, 2, true, false, false, rknpu_ref::Activation::Relu},
        {31, 31, 40, 17, 3, 2, false, true, false, rknpu_ref::Activation::None},
        {7, 7, 64, 8, 1, 1, false, false, false, rknpu_ref::Activation::None},
    };
    int idx = 0;
    for (const Case &c : cases) {
        const ConvModel m =
            random_model(make_spec(c.h, c.w, c.cin, c.cout, c.k, c.stride, c.same, c.is_signed, c.act, c.dw), 50 + idx);
        CompileOutput co;
        std::string err;
        const int rc = compile_conv(m, soc_rv1106(), co, &err);
        if (rc == -ENOTSUP) {
            std::printf("  e2e case %d: not supported (%s)\n", idx, err.c_str());
            idx++;
            continue;
        }
        CHECK_EQ(rc, 0);
        if (rc) {
            std::fprintf(stderr, "  e2e case %d: %s\n", idx, err.c_str());
            idx++;
            continue;
        }
        check_pc_rules(co.model, soc_rv1106());
        EmuDevice dev;
        const int r = run_on_emu(m, co, dev, 70 + idx);
        if (r)
            std::fprintf(stderr, "  e2e case %d failed\n", idx);
        CHECK_EQ(r, 0);
        idx++;
    }
}

// ------------------------------------------------------- whole graphs

// conv 3x3 -> depthwise s2 -> two 1x1 branches -> add -> concat with one
// branch -> avgpool -> 1x1 logits -> reshape -> softmax.
static Graph small_graph(uint64_t seed)
{
    Rng r(seed);
    Graph g;
    auto act = [&](const char *name, std::vector<int> shape, float scale, int zp) {
        GTensor t;
        t.name = name;
        t.shape = shape;
        t.q = {scale, zp};
        g.tensors.push_back(t);
        return int(g.tensors.size() - 1);
    };
    auto weights = [&](std::vector<int> shape, float scale) {
        GTensor t;
        t.name = "w" + std::to_string(g.tensors.size());
        t.shape = shape;
        t.q = {scale, int(r.next() % 256)};
        size_t n = 1;
        for (int d : shape)
            n *= size_t(d);
        t.data.resize(n);
        for (auto &v : t.data)
            v = uint8_t(r.next());
        g.tensors.push_back(t);
        return int(g.tensors.size() - 1);
    };
    auto bias = [&](int n, float scale) {
        GTensor t;
        t.name = "b" + std::to_string(g.tensors.size());
        t.shape = {n};
        t.type = GType::I32;
        t.q = {scale, 0};
        t.data.resize(size_t(n) * 4);
        for (int i = 0; i < n; i++) {
            const int32_t v = int32_t(r.next() % 4001) - 2000;
            std::memcpy(&t.data[size_t(i) * 4], &v, 4);
        }
        g.tensors.push_back(t);
        return int(g.tensors.size() - 1);
    };
    auto conv = [&](GOpKind kind, int in, int w, int b, int out, int stride, int pad,
                    rknpu_ref::Activation a = rknpu_ref::Activation::None) {
        GOp op;
        op.kind = kind;
        op.in = {in, w, b};
        op.out = {out};
        op.stride_h = op.stride_w = stride;
        op.pad_top = op.pad_left = op.pad_bottom = op.pad_right = pad;
        op.act = a;
        g.ops.push_back(op);
    };
    const int x = act("input", {1, 16, 16, 8}, 0.02f, 128);
    const int c1 = act("conv1", {1, 16, 16, 16}, 6.0f / 255, 0);
    conv(GOpKind::Conv, x, weights({16, 3, 3, 8}, 0.01f), bias(16, 0.0002f), c1, 1, 1, rknpu_ref::Activation::Relu6);
    const int d1 = act("dw1", {1, 8, 8, 16}, 0.05f, 120);
    // SAME with stride 2 on 16: TFLite pads 0 top/left, 1 bottom/right.
    conv(GOpKind::DepthwiseConv, c1, weights({1, 3, 3, 16}, 0.02f), bias(16, 6.0f / 255 * 0.02f), d1, 2, 0);
    g.ops.back().pad_bottom = g.ops.back().pad_right = 1;
    const int a1 = act("pw_a", {1, 8, 8, 16}, 0.08f, 110);
    conv(GOpKind::Conv, d1, weights({16, 1, 1, 16}, 0.01f), bias(16, 0.0005f), a1, 1, 0);
    const int b1 = act("pw_b", {1, 8, 8, 16}, 0.06f, 140);
    conv(GOpKind::Conv, d1, weights({16, 1, 1, 16}, 0.012f), -1, b1, 1, 0);
    const int s1 = act("add", {1, 8, 8, 16}, 0.1f, 125);
    {
        GOp op;
        op.kind = GOpKind::Add;
        op.in = {a1, b1};
        op.out = {s1};
        g.ops.push_back(op);
    }
    const int cat = act("concat", {1, 8, 8, 32}, 0.1f, 125);
    {
        GOp op;
        op.kind = GOpKind::Concat;
        op.in = {s1, a1};
        op.out = {cat};
        op.axis = 3;
        g.ops.push_back(op);
    }
    const int pool = act("pool", {1, 1, 1, 32}, 0.1f, 125);
    {
        GOp op;
        op.kind = GOpKind::AvgPool;
        op.in = {cat};
        op.out = {pool};
        op.filter_h = op.filter_w = 8;
        op.stride_h = op.stride_w = 8;
        g.ops.push_back(op);
    }
    const int logits = act("logits", {1, 1, 1, 10}, 0.15f, 130);
    conv(GOpKind::Conv, pool, weights({10, 1, 1, 32}, 0.01f), bias(10, 0.001f), logits, 1, 0);
    const int flat = act("flat", {1, 10}, 0.15f, 130);
    {
        GOp op;
        op.kind = GOpKind::Reshape;
        op.in = {logits};
        op.out = {flat};
        g.ops.push_back(op);
    }
    const int prob = act("prob", {1, 10}, 1.0f / 256, 0);
    {
        GOp op;
        op.kind = GOpKind::Softmax;
        op.in = {flat};
        op.out = {prob};
        g.ops.push_back(op);
    }
    g.inputs = {x};
    g.outputs = {prob};
    return g;
}

static void test_graph()
{
    for (uint64_t seed = 1; seed <= 3; seed++) {
        const Graph g = small_graph(seed);
        std::vector<uint8_t> in(16 * 16 * 8);
        Rng r(seed * 77);
        for (auto &v : in)
            v = uint8_t(r.next());
        std::vector<std::vector<uint8_t>> ref;
        std::string err;
        CHECK_EQ(run_reference(g, {in}, ref, &err), 0);
        for (int mode = 0; mode < 3; mode++) {
            GraphCompileOptions o;
            o.npu = mode != 0;            // 0: all CPU (must equal the TFLite reference)
            o.share_memory = mode == 2;   // 1: every tensor kept for the per-tensor check
            GraphCompileOutput co;
            const int rc = compile_graph(g, o, co, &err);
            CHECK_EQ(rc, 0);
            if (rc) {
                std::fprintf(stderr, "compile_graph: %s\n", err.c_str());
                continue;
            }
            if (mode) {
                uint32_t npu = 0;
                for (const auto &L : co.layers)
                    npu += L.npu;
                CHECK_EQ(npu, 5u);
            }
            std::vector<std::vector<uint8_t>> want;
            CHECK_EQ(run_expected(g, co, {in}, want, &err), 0);
            if (!mode)
                CHECK(want == ref);
            const auto bytes = rkpu::serialize(co.model);
            EmuDevice dev;
            std::unique_ptr<LoadedModel> lm;
            if (LoadedModel::load(dev, bytes.data(), bytes.size(), lm, &err)) {
                std::fprintf(stderr, "load: %s\n", err.c_str());
                CHECK(false);
                continue;
            }
            std::vector<uint8_t> got(10, 0xa5);
            onekvm_npu_buffer_v1 ib{sizeof(onekvm_npu_buffer_v1), in.data(), in.size()},
                ob{sizeof(onekvm_npu_buffer_v1), got.data(), got.size()};
            const int run_rc = lm->run(&ib, 1, &ob, 1, 0);
            CHECK_EQ(run_rc, 0);
            if (run_rc)
                std::fprintf(stderr, "run: %s\n", dev.last_error().c_str());
            CHECK(got == want[g.outputs[0]]);
            if (mode != 1)
                continue;
            // Every activation, through each tensor of the model it lives in.
            for (size_t t = 0; t < g.tensors.size(); t++) {
                if (g.tensors[t].is_const())
                    continue;
                CHECK(co.tensor_map[t] >= 0);
                for (uint32_t k = 0; k < co.model.tensors.size(); k++) {
                    const std::string name = co.model.tensors[k].name;
                    const std::string tag = "t" + std::to_string(t);
                    if (name.compare(0, tag.size(), tag) || (name[tag.size()] != ' ' && name[tag.size()] != '@'))
                        continue;
                    std::vector<uint8_t> v(want[t].size());
                    CHECK_EQ(lm->read_tensor(k, v.data()), 0);
                    if (v != want[t]) {
                        std::fprintf(stderr, "seed %llu: model tensor %u (%s) differs\n", (unsigned long long)seed, k,
                                     name.c_str());
                        CHECK(false);
                    }
                }
            }
        }
    }
}

// 16-bit graph with every 16-bit kind: normalize -> conv 3x3 s2 (ReLU
// clamp) -> depthwise -> lut -> squeeze-excite (gap, small CPU conv, lut,
// mul) -> two 1x1 convs -> add -> resize -> conv -> depth-to-space ->
// conv s2; requant + concat -> conv 3x3; add -> float lut output.
static Graph small_graph16(uint64_t seed)
{
    Rng r(seed);
    Graph g;
    auto act = [&](const char *name, std::vector<int> shape, float scale, int zp) {
        GTensor t;
        t.name = name;
        t.shape = shape;
        t.type = GType::I16;
        t.q = {scale, zp};
        g.tensors.push_back(t);
        return int(g.tensors.size() - 1);
    };
    auto constant = [&](const std::string &name, std::vector<int> shape, GType type, const void *p, size_t n,
                        float scale = 0) {
        GTensor t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        t.q = {scale, 0};
        t.data.assign(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(p) + n);
        g.tensors.push_back(t);
        return int(g.tensors.size() - 1);
    };
    auto op = [&](GOpKind k, std::vector<int> in, int out) -> GOp & {
        GOp o;
        o.kind = k;
        o.in = in;
        o.out = {out};
        g.ops.push_back(o);
        return g.ops.back();
    };
    // Weights with sum |w| <= 2000 * taps, bias within the fold limits.
    auto conv = [&](GOpKind k, int x, int y, int kh, int stride, int pad, bool relu = false) {
        const GTensor &xt = g.tensors[size_t(x)], &yt = g.tensors[size_t(y)];
        const int ic = xt.shape[3], oc = yt.shape[3], per = k == GOpKind::DepthwiseConv ? 1 : ic;
        const int lim = 30000 / (kh * kh * per) + 1;
        std::vector<int16_t> w(size_t(k == GOpKind::DepthwiseConv ? 1 : oc) * kh * kh * ic);
        for (auto &v : w)
            v = int16_t(int(r.next() % uint64_t(2 * lim + 1)) - lim);
        std::vector<int32_t> b(static_cast<size_t>(oc));
        for (auto &v : b)
            v = int32_t(r.next() % 2000001) - 1000000;
        const float sw = 1.0f / 4096;
        const int wt = constant("w" + std::to_string(g.tensors.size()),
                                {k == GOpKind::DepthwiseConv ? 1 : oc, kh, kh, ic}, GType::I16, w.data(), w.size() * 2, sw);
        const int bt = constant("b" + std::to_string(g.tensors.size()), {oc}, GType::I32, b.data(), b.size() * 4,
                                xt.q.scale * sw);
        GOp &o = op(k, {x, wt, bt}, y);
        o.stride_h = o.stride_w = stride;
        o.pad_top = o.pad_left = o.pad_bottom = o.pad_right = pad;
        if (relu)
            o.clamp_lo = yt.q.zero_point;
        CHECK_EQ(conv_requant(xt.q.scale, sw, yt.q.scale, soc_rv1106(), &o.cvt_scale, &o.cvt_shift, nullptr), 0);
    };
    auto table16 = [&](const char *name, int x, double s_out, int z_out, double (*f)(double)) {
        const GTensor &xt = g.tensors[size_t(x)];
        std::vector<int16_t> t(32768);
        for (int q = rknpu_ref::kQ16Min; q <= rknpu_ref::kQ16Max; q++) {
            const double v = std::nearbyint(f((q - xt.q.zero_point) * double(xt.q.scale)) / s_out) + z_out;
            t[size_t(q - rknpu_ref::kQ16Min)] = int16_t(std::min(16383.0, std::max(-16384.0, v)));
        }
        return constant(name, {1, 1, 1, 32768}, GType::I16, t.data(), t.size() * 2);
    };
    auto mult = [](double real) {
        rknpu_ref::Mult16 m;
        rknpu_ref::mult16(real, &m);
        return m;
    };
    GTensor in;
    in.name = "input";
    in.shape = {1, 12, 20, 3};
    in.type = GType::U8;
    in.q = {1, 0};
    g.tensors.push_back(in);
    const int x = 0;
    std::vector<int16_t> norm(3 * 256);
    for (int c = 0; c < 3; c++)
        for (int v = 0; v < 256; v++)
            norm[size_t(c) * 256 + v] = int16_t(std::lround(((v / 255.0 - 0.45) / 0.225) * 4000));
    const int x16 = act("x16", {1, 12, 20, 3}, 1.0f / 4000, 0);
    op(GOpKind::Normalize, {x, constant("norm", {1, 1, 3, 256}, GType::I16, norm.data(), norm.size() * 2)}, x16);
    const int c1 = act("c1", {1, 6, 10, 16}, 0.002f, -1280);
    conv(GOpKind::Conv, x16, c1, 3, 2, 1, true);
    const int d1 = act("d1", {1, 6, 10, 16}, 0.004f, 256);
    conv(GOpKind::DepthwiseConv, c1, d1, 3, 1, 1);
    const int h1 = act("h1", {1, 6, 10, 16}, 0.003f, -128);
    op(GOpKind::Lut, {d1, table16("hswish", d1, 0.003, -128, [](double v) {
           return v * std::max(0.0, std::min(1.0, v / 6 + 0.5));
       })}, h1);
    const int g1 = act("g1", {1, 1, 1, 16}, 0.002f, 64);
    op(GOpKind::GlobalAvgPool, {h1}, g1).mult = {mult(0.003 / (0.002 * 60))};
    const int s1 = act("s1", {1, 1, 1, 16}, 0.004f, 0);
    conv(GOpKind::Conv, g1, s1, 1, 1, 0);
    const int s2 = act("s2", {1, 1, 1, 16}, 1.0f / 16000, -8000);
    op(GOpKind::Lut, {s1, table16("hsig", s1, 1.0 / 16000, -8000, [](double v) {
           return std::max(0.0, std::min(1.0, v / 6 + 0.5));
       })}, s2);
    const int m1 = act("m1", {1, 6, 10, 16}, 0.0025f, 100);
    op(GOpKind::Mul, {h1, s2}, m1).mult = {mult(0.003 / 16000 / 0.0025)};
    const int p1 = act("p1", {1, 6, 10, 8}, 0.004f, 0), p2 = act("p2", {1, 6, 10, 8}, 0.005f, 128);
    conv(GOpKind::Conv, m1, p1, 1, 1, 0);
    conv(GOpKind::Conv, m1, p2, 1, 1, 0);
    const int a1 = act("a1", {1, 6, 10, 8}, 0.006f, -300);
    {
        rknpu_ref::Mult16 ma, mb;
        rknpu_ref::mult16_pair(0.004 / 0.006, 0.005 / 0.006, &ma, &mb);
        GOp &o = op(GOpKind::Add, {p1, p2}, a1);
        o.mult = {ma, mb};
        o.clamp_lo = -300;
    }
    const int r1 = act("r1", {1, 12, 20, 8}, 0.006f, -300);
    GOp &rs = op(GOpKind::Resize, {a1}, r1);
    rs.factor_h = rs.factor_w = 2;
    const int q1 = act("q1", {1, 12, 20, 16}, 0.005f, 0);
    conv(GOpKind::Conv, r1, q1, 1, 1, 0);
    const int q2 = act("q2", {1, 24, 40, 4}, 0.005f, 0);
    op(GOpKind::DepthToSpace, {q1}, q2).factor_h = 2;
    const int o2 = act("o2", {1, 12, 20, 4}, 0.01f, 0);
    conv(GOpKind::Conv, q2, o2, 3, 2, 1);
    const int rq = act("rq", {1, 12, 20, 8}, 0.005f, 0);
    op(GOpKind::Requant, {r1}, rq).mult = {mult(0.006 / 0.005)};
    const int cat = act("cat", {1, 12, 20, 24}, 0.005f, 0);
    op(GOpKind::Concat, {rq, q1}, cat).axis = 3;
    const int o1 = act("o1", {1, 12, 20, 4}, 0.01f, -256);
    conv(GOpKind::Conv, cat, o1, 3, 1, 1);
    const int sum = act("sum", {1, 12, 20, 4}, 0.012f, 0);
    {
        rknpu_ref::Mult16 ma, mb;
        rknpu_ref::mult16_pair(0.01 / 0.012, 0.01 / 0.012, &ma, &mb);
        op(GOpKind::Add, {o1, o2}, sum).mult = {ma, mb};
    }
    std::vector<float> sig(32768);
    for (int q = rknpu_ref::kQ16Min; q <= rknpu_ref::kQ16Max; q++)
        sig[size_t(q - rknpu_ref::kQ16Min)] = float(1 / (1 + std::exp(-q * 0.012)));
    GTensor out;
    out.name = "prob";
    out.shape = {1, 12, 20, 4};
    out.type = GType::F32;
    out.q = {1, 0};
    g.tensors.push_back(out);
    const int prob = int(g.tensors.size() - 1);
    op(GOpKind::Lut, {sum, constant("sigmoid", {1, 1, 1, 32768}, GType::F32, sig.data(), sig.size() * 4)}, prob);
    g.inputs = {x};
    g.outputs = {prob};
    return g;
}

static void test_graph16()
{
    for (uint64_t seed = 1; seed <= 3; seed++) {
        const Graph g = small_graph16(seed);
        std::string err;
        const int crc = check_graph(g, &err);
        CHECK_EQ(crc, 0);
        if (crc) {
            std::fprintf(stderr, "check_graph: %s\n", err.c_str());
            return;
        }
        std::vector<uint8_t> in(12 * 20 * 3);
        Rng r(seed * 31);
        for (auto &v : in)
            v = uint8_t(r.next());
        std::vector<std::vector<uint8_t>> ref;
        CHECK_EQ(run_reference(g, {in}, ref, &err), 0);
        const std::vector<uint8_t> &want = ref[size_t(g.outputs[0])];
        CHECK_EQ(want.size(), size_t(12 * 20 * 4 * 4));
        for (int mode = 0; mode < 3; mode++) {
            GraphCompileOptions o;
            o.npu = mode != 0;
            o.share_memory = mode == 2;
            GraphCompileOutput co;
            const int rc = compile_graph(g, o, co, &err);
            CHECK_EQ(rc, 0);
            if (rc) {
                std::fprintf(stderr, "compile_graph (16-bit): %s\n", err.c_str());
                continue;
            }
            if (mode) {
                uint32_t npu = 0;
                for (const auto &L : co.layers)
                    npu += L.npu;
                CHECK_EQ(npu, 7u);   // all eight convs but the squeeze-excite one
                if (npu != 7)
                    for (size_t i = 0; i < co.layers.size(); i++)
                        if (!co.layers[i].why.empty())
                            std::fprintf(stderr, "op %zu: %s\n", i, co.layers[i].why.c_str());
            }
            const auto bytes = rkpu::serialize(co.model);
            EmuDevice dev;
            std::unique_ptr<LoadedModel> lm;
            if (LoadedModel::load(dev, bytes.data(), bytes.size(), lm, &err)) {
                std::fprintf(stderr, "load (16-bit): %s\n", err.c_str());
                CHECK(false);
                continue;
            }
            // Mode 1 compares every tensor: no fused chains, which skip
            // the host tensors in between.
            if (mode)
                CHECK(lm->fused_chains() > 0);
            lm->set_fusion(mode != 1);
            std::vector<uint8_t> got(want.size(), 0xa5);
            onekvm_npu_buffer_v1 ib{sizeof(onekvm_npu_buffer_v1), in.data(), in.size()},
                ob{sizeof(onekvm_npu_buffer_v1), got.data(), got.size()};
            const int run_rc = lm->run(&ib, 1, &ob, 1, 0);
            CHECK_EQ(run_rc, 0);
            if (run_rc)
                std::fprintf(stderr, "run (16-bit): %s\n", dev.last_error().c_str());
            CHECK(got == want);
            if (mode != 1)
                continue;
            for (size_t t = 0; t < g.tensors.size(); t++) {
                if (g.tensors[t].is_const())
                    continue;
                CHECK(co.tensor_map[t] >= 0);
                for (uint32_t k = 0; k < co.model.tensors.size(); k++) {
                    const std::string name = co.model.tensors[k].name;
                    const std::string tag = "t" + std::to_string(t);
                    if (name.compare(0, tag.size(), tag) || (name[tag.size()] != ' ' && name[tag.size()] != '@') ||
                        !name.compare(tag.size(), 3, "@lo") || !name.compare(tag.size(), 3, "@hi"))
                        continue;
                    std::vector<uint8_t> v(ref[t].size());
                    CHECK_EQ(lm->read_tensor(k, v.data()), 0);
                    if (v != ref[t]) {
                        std::fprintf(stderr, "seed %llu: 16-bit model tensor %u (%s) differs\n",
                                     (unsigned long long)seed, k, name.c_str());
                        CHECK(false);
                    }
                }
            }
        }
    }
}

int main()
{
    test_fixed_point();
    test_activation_range();
    test_hand_conv();
    test_random_reference();
    test_pack_weights();
    test_compile_rules();
    test_format();
    test_channel_map();
    test_fold();
    test_relocations();
    test_bounds_detection();
    test_end_to_end();
    test_graph();
    test_graph16();
    std::printf("rknpu-unit: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
