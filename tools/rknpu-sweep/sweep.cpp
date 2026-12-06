// SPDX-License-Identifier: MIT
// rknpu-sweep: runs families of single-conv models on the NPU (or the
// emulator) and compares every output byte with the integer reference
// under each candidate requant rounding mode. Gate O2 passes when every
// supported case matches byte for byte under one common mode, repeats are
// identical, and no run fails. See docs/zh/rknpu-sweep.md.
#include "compiler.h"
#include "emulator.h"
#include "runtime.h"
#include "spec.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rknpu;
using rknpu_ref::Activation;
using rknpu_ref::ConvSpec;
using rknpu_ref::Round;

namespace {

const Round kModes[] = {Round::HalfUp, Round::HalfAway, Round::HalfEven, Round::Trunc, Round::Floor};
constexpr int kModeCount = int(sizeof(kModes) / sizeof(kModes[0]));

struct Case {
    std::string name;
    ConvSpec spec;
    int amp = 0;        // data within zero point +- amp (0: full range)
    int nearest = -1;   // requant_nearest override
};

ConvSpec base(int h, int w, int cin, int cout, int k, int stride, bool same, bool relu, bool is_signed, bool dw)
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
    // Scales put the requant multiplier around 2^-8..2^-6 so the outputs
    // spread over the whole range for random data.
    s.input = {0.0235f, is_signed ? -2 : 126};
    s.weights = {0.0041f, is_signed ? 0 : 129};
    s.output = {0.11f, is_signed ? 3 : (relu ? 0 : 118)};
    s.act = relu ? Activation::Relu : Activation::None;
    if (same)
        same_padding(s);
    return s;
}

std::string name_of(const ConvSpec &s)
{
    char b[160];
    std::snprintf(b, sizeof(b), "%s%dx%d-s%d-h%dw%d-c%do%d-%s%s-%s", s.depthwise ? "dw" : "k", s.k_h, s.k_w,
                  s.stride_h, s.in_h, s.in_w, s.in_c, s.out_c,
                  (s.pad_top | s.pad_left | s.pad_bottom | s.pad_right) ? "same" : "valid",
                  s.act == Activation::Relu ? "-relu" : "", s.is_signed ? "i8" : "u8");
    return b;
}

void add(std::vector<Case> &v, const ConvSpec &s, int amp = 0, int nearest = -1, const char *prefix = "")
{
    const std::string name = prefix + name_of(s);
    for (const Case &c : v)
        if (c.name == name)
            return;
    v.push_back({name, s, amp, nearest});
}

// Rounding ties: an exact 2^-k multiplier (nearest requant, no Mesa +1)
// and small data put many results exactly halfway, so the rounding modes
// give different bytes. Without these the modes are indistinguishable.
void add_ties(std::vector<Case> &v)
{
    for (int k : {1, 2, 3})
        for (bool is_signed : {false, true}) {
            ConvSpec s = base(16, 16, 32, 16, 3, 1, true, false, is_signed, false);
            s.input = {0.5f, is_signed ? 0 : 128};
            s.weights = {0.25f, is_signed ? 0 : 128};
            s.output = {0.125f * float(1 << k), is_signed ? 0 : 128};
            char prefix[16];
            std::snprintf(prefix, sizeof(prefix), "tie%d-", k);
            add(v, s, 3, 1, prefix);
        }
}

// Gate O2: Cin {16,32,64} x Cout {16,32} x k {1,3} x stride {1,2} x
// H=W {8,16,31} x relu x valid/same, simplest first (1x1 16->16 8x8).
std::vector<Case> family_o2()
{
    std::vector<Case> v;
    for (int k : {1, 3})
        for (int hw : {8, 16, 31})
            for (int stride : {1, 2})
                for (int cin : {16, 32, 64})
                    for (int cout : {16, 32})
                        for (bool same : {false, true})
                            for (bool relu : {false, true}) {
                                if (k == 1 && same)
                                    continue;   // same as valid
                                add(v, base(hw, hw, cin, cout, k, stride, same, relu, false, false));
                            }
    add_ties(v);
    return v;
}

// Beyond O2: shapes that exercise the unknowns (non-square, odd channels,
// int8, depthwise, larger kernels, multi-task tiling).
std::vector<Case> family_extra()
{
    std::vector<Case> v;
    add(v, base(8, 16, 16, 16, 1, 1, false, false, false, false));
    add(v, base(16, 8, 16, 16, 3, 1, true, false, false, false));
    add(v, base(12, 20, 32, 16, 3, 2, true, false, false, false));
    for (int cin : {3, 5, 24})
        add(v, base(16, 16, cin, 16, 3, 1, true, false, false, false));
    for (int cout : {5, 17, 33})
        add(v, base(16, 16, 32, cout, 3, 1, true, false, false, false));
    add(v, base(16, 16, 32, 32, 3, 1, true, false, true, false));
    add(v, base(16, 16, 32, 32, 1, 1, false, true, true, false));
    for (int c : {32, 64})
        add(v, base(16, 16, c, c, 3, 1, true, false, false, true));
    add(v, base(16, 16, 16, 16, 5, 1, true, false, false, false));
    add(v, base(20, 20, 16, 16, 7, 2, true, false, false, false));
    add(v, base(64, 64, 64, 32, 3, 1, true, false, false, false));
    add(v, base(96, 96, 64, 32, 3, 1, true, false, false, false));
    add(v, base(128, 128, 32, 16, 3, 2, true, true, false, false));
    return v;
}

// Hardware probes: flat (H = 1) and short shapes for the RV1106 address-term
// experiments; not part of any gate.
std::vector<Case> family_probe()
{
    std::vector<Case> v;
    for (int w : {16, 32, 64, 128, 256})
        for (int cout : {16, 32, 64})
            add(v, base(1, w, 16, cout, 1, 1, false, false, false, false));
    for (int h : {2, 4})
        add(v, base(h, 8, 16, 32, 1, 1, false, false, false, false));
    for (int cin : {32, 64, 128, 256})
        for (int cout : {16, 32, 64, 128})
            add(v, base(1, 64, cin, cout, 1, 1, false, false, false, false));
    add(v, base(1, 16, 64, 64, 1, 1, false, false, false, false));
    add(v, base(1, 128, 64, 64, 1, 1, false, false, false, false));
    // A C = 32n 1x1 conv as a 1 x n kernel with x stride n over 32-channel slices.
    for (int n : {2, 3, 4, 5, 9})
        for (int cout : {32, 64}) {
            ConvSpec s = base(1, 64 * n, 32, cout, 1, 1, false, false, false, false);
            s.k_w = s.stride_w = n;
            add(v, s);
        }
    return v;
}

struct Options {
    std::string device = RKNPU_DEVICE_PATH;
    bool emulate = false;
    std::string family = "o2";
    std::string filter;
    int repeat = 100;
    uint64_t seed = 1;
    bool list = false, quiet = false;
    std::string save_dir;
    bool capture_repeats = false;
    bool zero_bias = false;  // debug: all biases 0 (bring-up without the bias RDMA)
    bool direct = false;     // debug: replay the regcmd by CPU writes, see direct_run()
    std::string input_pattern = "random";
    std::string weight_pattern = "random";
    int input_const = -1;
    int weight_const = -1;
    int tag_digit = 0;
    int hot_pixel = -1;
    int hot_channel = -1;
    // file:PATH patterns: raw bytes in tensor order, missing bytes are 128.
    std::vector<uint8_t> input_file, weight_file;
    bool input_from_file = false, weight_from_file = false;
    SocParams soc = soc_rv1106();
    EmuOptions emu;
};

bool parse_index(const std::string &text, int &value)
{
    const char *end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc() && result.ptr == end && value >= 0;
}

bool fixture_mode(const Options &o)
{
    return o.input_pattern != "random" || o.weight_pattern != "random";
}

struct Result {
    bool supported = false, ok_run = false, deterministic = true;
    bool dma_ok = true;       // DMA counters equal the compiler's expectation in every run
    uint32_t mode_mask = 0;   // modes matching every byte
    size_t tflite_diff = 0;
    int tflite_max = 0;
    std::string error;
};

bool save(const Options &o, const Case &c, const char *what, const std::vector<uint8_t> &v)
{
    if (o.save_dir.empty())
        return true;
    mkdir(o.save_dir.c_str(), 0755);
    return write_file(o.save_dir + "/" + c.name + "." + what, v.data(), v.size());
}

// With --save-dir: the output tensors' raw BO bytes, pre-filled with kRawFill,
// are saved when a run fails, so a timed-out run shows what the NPU wrote.
constexpr uint8_t kRawFill = 0xa5;

void raw_outputs(Device &dev, const LoadedModel &lm, std::vector<uint8_t> *read, uint8_t fill = kRawFill)
{
    for (const rkpu::TensorEntry &t : lm.file().tensors) {
        if (t.io != rkpu::IO_OUTPUT)
            continue;
        const Bo &b = lm.bos()[t.bo];
        if (dev.prep_bo(b, 0))
            continue;
        // The whole BO from the tensor on, so writes past the tensor (output_bo_extra) show up.
        const uint64_t end = std::max<uint64_t>(t.offset + t.size, b.size);
        if (read)
            read->insert(read->end(), b.map + t.offset, b.map + end);
        else
            std::memset(b.map + t.offset, fill, size_t(end - t.offset));
        dev.fini_bo(b);
    }
}

// --direct (debug, needs /dev/mem): after the normal run, put the PC in slave
// mode, write every block register of the loaded (relocated) regcmd from the
// CPU and start CNA, CORE, DPU and DPU_RDMA through their OPERATION_ENABLE
// words, without the PC fetch. The interrupt mask is cleared meanwhile so the
// driver sees no interrupt; completion (any bit of the task's interrupt mask,
// as the driver waits) is polled in INT_RAW_STATUS. Saves the raw output as
// "direct.raw".
void direct_run(const Options &o, Device &dev, const Case &c, const LoadedModel &lm)
{
    constexpr uint32_t kBase = 0xff660000u, kSize = 0x10000u;
    const int mem = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
    if (mem < 0) {
        std::fprintf(stderr, "%s direct: open /dev/mem: %s\n", c.name.c_str(), std::strerror(errno));
        return;
    }
    void *p = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, mem, kBase);
    close(mem);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "%s direct: mmap: %s\n", c.name.c_str(), std::strerror(errno));
        return;
    }
    volatile uint32_t *regs = static_cast<volatile uint32_t *>(p);
    auto wr = [regs](uint32_t off, uint32_t v) { regs[off / 4] = v; };
    auto rd = [regs](uint32_t off) { return regs[off / 4]; };
    raw_outputs(dev, lm, nullptr);
    wr(0x10, 1);                       // PC slave mode: CPU writes reach the blocks
    const uint32_t mask = rd(0x20);
    wr(0x20, 0);
    wr(0x24, 0x1ffff);
    uint32_t raw = 0;
    bool done = true;
    for (const rkpu::TaskEntry &t : lm.file().tasks) {
        const Bo &b = lm.bos()[t.regcmd_bo];
        if (dev.prep_bo(b, 0))
            break;
        const uint8_t *cmd = b.map + t.regcmd_offset;
        uint32_t writes = 0;
        for (uint32_t i = 0; i < t.regcmd_count; i++) {
            uint64_t q;
            std::memcpy(&q, cmd + 8 * i, 8);
            const uint32_t target = uint32_t(q >> 48), reg = uint32_t(q & 0xffff);
            // Skip padding, PC commands and the blocks that must not be touched.
            if (!target || target == 0x41 || target == 0x81 || reg < 0x1000 || (reg & 3) ||
                (reg >= 0x2000 && reg < 0x3000) || reg >= 0x6000)
                continue;
            wr(reg, uint32_t(q >> 16));
            writes++;
        }
        dev.fini_bo(b);
        for (uint32_t off : {0x5008u, 0x4008u, 0x3008u, 0x1008u})
            wr(off, 1);
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        const uint64_t until = uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec) + 1000000000ull;
        for (;;) {
            raw = rd(0x2c);
            if (raw & t.int_mask)
                break;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            if (uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec) > until) {
                done = false;
                break;
            }
            usleep(50);
        }
        std::fprintf(stderr, "%s direct: %u writes, int_raw %#x want %#x%s dma rd %u wt %u wr %u\n",
                     c.name.c_str(), writes, raw, t.int_mask, done ? "" : " TIMEOUT", rd(0x8038),
                     rd(0x803c), rd(0x8034));
        wr(0x24, 0x1ffff);
        if (!done)
            break;
    }
    wr(0x20, mask);
    munmap(p, kSize);
    std::vector<uint8_t> out;
    raw_outputs(dev, lm, &out);
    save(o, c, "direct.raw", out);
}

Result run_case(const Options &o, Device &dev, const Case &c, uint64_t seed)
{
    Result r;
    ConvModel m;
    m.name = c.name;
    m.spec = c.spec;
    random_coefficients(m, seed);
    std::vector<uint8_t> in = random_input(m.spec, seed + 1);
    if (c.amp) {
        Rng r(seed + 2);
        auto near = [&](int zp) { return uint8_t(std::min(m.spec.qmax(), std::max(m.spec.qmin(), zp + r.range(-c.amp, c.amp)))); };
        for (auto &w : m.weights)
            w = near(m.spec.weights.zero_point);
        for (auto &b : m.bias)
            b = r.range(-2 * c.amp, 2 * c.amp);
        for (auto &x : in)
            x = near(m.spec.input.zero_point);
    }
    if (o.zero_bias)
        std::fill(m.bias.begin(), m.bias.end(), 0);
    SocParams soc = o.soc;
    if (c.nearest >= 0)
        soc.requant_nearest = uint32_t(c.nearest);
    if (fixture_mode(o)) {
        m.spec.input = {1.0f, 128};
        m.spec.weights = {1.0f, 128};
        m.spec.output = {1.0f, 128};
        soc.requant_nearest = 1;  // exactly 1.0 with truncate zero
        std::fill(m.bias.begin(), m.bias.end(), 0);
        if (o.input_from_file) {
            std::fill(in.begin(), in.end(), 128);
            std::copy_n(o.input_file.begin(), std::min(in.size(), o.input_file.size()), in.begin());
        } else if (o.input_const >= 0) {
            std::fill(in.begin(), in.end(), uint8_t(o.input_const));
        } else if (o.input_pattern == "tag") {
            for (size_t i = 0; i < in.size(); i++)
                in[i] = uint8_t(56 + 48 * ((i >> (2 * o.tag_digit)) & 3));
        } else if (o.input_pattern == "atom") {
            // Channel 0 of each 16-byte input atom (NHWC order) holds byte
            // --tag-digit of the atom index; every other byte is zero.
            std::fill(in.begin(), in.end(), 128);
            for (size_t i = 0; i < in.size(); i += 16)
                in[i] = uint8_t((i / 16) >> (8 * o.tag_digit));
        } else if (o.hot_pixel >= 0) {
            std::fill(in.begin(), in.end(), 128);
            const size_t at = size_t(o.hot_pixel) * size_t(m.spec.in_c) + size_t(o.hot_channel);
            if (at < in.size() && o.hot_channel < m.spec.in_c)
                in[at] = 129;
        }
        if (o.weight_from_file) {
            std::fill(m.weights.begin(), m.weights.end(), 128);
            std::copy_n(o.weight_file.begin(), std::min(m.weights.size(), o.weight_file.size()), m.weights.begin());
        } else if (o.weight_const >= 0) {
            std::fill(m.weights.begin(), m.weights.end(), uint8_t(o.weight_const));
        } else if (o.weight_pattern == "atom") {
            // Channel 0 of each 16-byte weight atom (OHWI order) holds byte
            // --tag-digit of 1024 + the atom index; every other byte is zero.
            std::fill(m.weights.begin(), m.weights.end(), 128);
            for (size_t i = 0; i < m.weights.size(); i += 16)
                m.weights[i] = uint8_t((1024 + i / 16) >> (8 * o.tag_digit));
        } else if (o.weight_pattern != "random") {
            // Kernel-major OHWI weights: identity puts 1 at input channel
            // oc % Cin of every tap, distinct fills kernel oc with 1 + oc.
            std::fill(m.weights.begin(), m.weights.end(), 128);
            const size_t per_kernel = m.weights.size() / size_t(m.spec.out_c);
            for (int oc = 0; oc < m.spec.out_c; oc++) {
                uint8_t *k = m.weights.data() + size_t(oc) * per_kernel;
                if (o.weight_pattern == "identity") {
                    for (size_t t = 0; t < per_kernel; t += size_t(m.spec.in_c))
                        k[t + size_t(oc % m.spec.in_c)] = 129;
                } else {
                    std::fill_n(k, per_kernel, uint8_t(129 + oc % 127));
                }
            }
        }
    }
    CompileOutput co;
    std::string err;
    int rc = compile_conv(m, soc, co, &err);
    if (rc) {
        r.error = (rc == -ENOTSUP ? "unsupported: " : "compile: ") + err;
        return r;
    }
    r.supported = true;
    const auto file = rkpu::serialize(co.model);
    if (fixture_mode(o)) {
        save(o, c, "input", in);
        save(o, c, "rkpu", file);
        std::vector<uint8_t> expected(m.spec.output_size());
        rknpu_ref::conv_npu(m.spec, co.requant, Round::HalfUp, Round::HalfUp,
                            in.data(), m.weights.data(), m.bias.data(), expected.data());
        save(o, c, "expect-half-up", expected);
    }
    std::unique_ptr<LoadedModel> lm;
    rc = LoadedModel::load(dev, file.data(), file.size(), lm, &err);
    if (rc) {
        r.error = "load: " + err + " (" + std::strerror(-rc) + ")";
        return r;
    }
    std::vector<uint8_t> out(m.spec.output_size()), again(out.size());
    const uint32_t bs = sizeof(onekvm_npu_buffer_v1);
    onekvm_npu_buffer_v1 ib{bs, const_cast<uint8_t *>(in.data()), in.size()}, ob{bs, out.data(), out.size()},
        ob2{bs, again.data(), again.size()};
    SubmitStats st;
    if (!o.save_dir.empty())
        raw_outputs(dev, *lm, nullptr);
    rc = lm->run(&ib, 1, &ob, 1, monotonic_ns() + 5000000000ull, &st);
    // Raw DMA counters against the compiler's expectation (when it has one).
    auto dma_matches = [&](const SubmitStats &x) {
        return !x.debug_valid || !co.dma_read ||
               (x.dma_data_read == co.dma_read && x.dma_weight_read == co.dma_weight &&
                x.dma_data_write == co.dma_write);
    };
    char info[256] = "";
    if (st.debug_valid)
        std::snprintf(info, sizeof(info), " int_raw 0x%x task_status %u dma rd %u wt %u wr %u (expect %u/%u/%u) hw %lluus",
                      st.int_raw_status, st.task_status, st.dma_data_read, st.dma_weight_read, st.dma_data_write,
                      co.dma_read, co.dma_weight, co.dma_write, static_cast<unsigned long long>(st.hw_time_ns / 1000));
    r.dma_ok = dma_matches(st);
    if (rc) {
        r.error = std::string("run: ") + std::strerror(-rc) + info;
        if (!o.save_dir.empty()) {
            std::vector<uint8_t> raw;
            raw_outputs(dev, *lm, &raw);
            save(o, c, "output-raw", raw);
            save(o, c, "rkpu", file);
            std::vector<uint8_t> want(out.size());
            rknpu_ref::conv_npu(m.spec, co.requant, kModes[0], Round::HalfUp, in.data(), m.weights.data(),
                                m.bias.data(), want.data());
            save(o, c, "expect-half-up", want);
        }
        if (o.emulate)
            if (auto *e = dynamic_cast<EmuDevice *>(&dev))
                r.error += " " + e->last_error();
        return r;
    }
    if (o.capture_repeats) {
        std::vector<uint8_t> raw;
        raw_outputs(dev, *lm, &raw);
        save(o, c, "iter-0.raw", raw);
        save(o, c, "iter-0.output", out);
    }
    r.ok_run = true;
    r.error = info;
    for (int k = 1; k < o.repeat; k++) {
        std::fill(again.begin(), again.end(), uint8_t(k));
        if (o.capture_repeats)
            raw_outputs(dev, *lm, nullptr, k % 2 ? 0x5a : kRawFill);
        SubmitStats repeat_stats;
        const int repeat_rc = lm->run(&ib, 1, &ob2, 1, monotonic_ns() + 5000000000ull, &repeat_stats);
        if (!repeat_rc && !dma_matches(repeat_stats))
            r.dma_ok = false;
        if (o.capture_repeats) {
            const std::string stem = "iter-" + std::to_string(k);
            std::vector<uint8_t> raw;
            raw_outputs(dev, *lm, &raw);
            save(o, c, (stem + ".raw").c_str(), raw);
            if (!repeat_rc)
                save(o, c, (stem + ".output").c_str(), again);
            std::fprintf(stderr, "%s %s rc %d debug %d raw %#x rd %u wt %u wr %u\n",
                         c.name.c_str(), stem.c_str(), repeat_rc, repeat_stats.debug_valid,
                         repeat_stats.int_raw_status, repeat_stats.dma_data_read,
                         repeat_stats.dma_weight_read, repeat_stats.dma_data_write);
        }
        if (repeat_rc || again != out) {
            r.deterministic = false;
            if (!o.capture_repeats)
                break;
        }
    }

    if (o.direct && !o.emulate)
        direct_run(o, dev, c, *lm);

    const std::vector<int32_t> &bias = m.bias;
    std::vector<uint8_t> want(out.size());
    for (int k = 0; k < kModeCount; k++) {
        rknpu_ref::conv_npu(m.spec, co.requant, kModes[k], Round::HalfUp, in.data(), m.weights.data(), bias.data(),
                            want.data());
        if (want == out)
            r.mode_mask |= 1u << k;
        else if (k == 0)
            save(o, c, "expect-half-up", want);
    }
    rknpu_ref::conv_tflite(m.spec, in.data(), m.weights.data(), bias.data(), want.data());
    for (size_t k = 0; k < out.size(); k++) {
        const int d = std::abs(rknpu_ref::value(m.spec, out[k]) - rknpu_ref::value(m.spec, want[k]));
        r.tflite_diff += d != 0;
        r.tflite_max = std::max(r.tflite_max, d);
    }
    if (!r.mode_mask) {
        save(o, c, "input", in);
        save(o, c, "output", out);
        save(o, c, "rkpu", file);
    }
    return r;
}

std::string modes(uint32_t mask)
{
    std::string s;
    for (int k = 0; k < kModeCount; k++)
        if (mask & (1u << k))
            s += std::string(s.empty() ? "" : ",") + rknpu_ref::round_name(kModes[k]);
    return s.empty() ? "none" : s;
}

int usage()
{
    std::fprintf(stderr,
                 "usage: rknpu-sweep [--device PATH | --emulate] [--family o2|extra|all|probe]\n"
                 "                   [--filter TEXT] [--repeat N] [--seed N] [--save-dir DIR]\n"
                 "                   [--input-pattern random|tag|atom|const:V|onehot:PIXEL,CHANNEL|file:PATH] [--tag-digit 0..4]\n"
                 "                   [--weight-pattern random|identity|distinct|atom|zero|const:V|file:PATH]\n"
                 "                   [--soc SOC] [--set NAME=VALUE...] [--emu-round MODE] [--list] [--quiet] [--capture-repeats] [--zero-bias] [--direct]\n");
    return 2;
}

}  // namespace

int main(int argc, char **argv)
{
    Options o;
    std::vector<std::string> sets;
    std::string soc_name = "rv1106";
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "--device" && (v = next())) o.device = v;
        else if (a == "--emulate") o.emulate = true;
        else if (a == "--family" && (v = next())) o.family = v;
        else if (a == "--filter" && (v = next())) o.filter = v;
        else if (a == "--repeat" && (v = next())) o.repeat = std::max(1, std::atoi(v));
        else if (a == "--seed" && (v = next())) o.seed = std::strtoull(v, nullptr, 0);
        else if (a == "--save-dir" && (v = next())) o.save_dir = v;
        else if (a == "--soc" && (v = next())) soc_name = v;
        else if (a == "--set" && (v = next())) sets.push_back(v);
        else if (a == "--emu-round" && (v = next())) {
            if (!rknpu_ref::parse_round(v, &o.emu.round))
                return usage();
        } else if (a == "--list") o.list = true;
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--input-pattern" && (v = next())) o.input_pattern = v;
        else if (a == "--weight-pattern" && (v = next())) o.weight_pattern = v;
        else if (a == "--tag-digit" && (v = next())) {
            if (!parse_index(v, o.tag_digit) || o.tag_digit > 4)
                return usage();
        }
        else if (a == "--capture-repeats") o.capture_repeats = true;
        else if (a == "--zero-bias") o.zero_bias = true;
        else if (a == "--direct") o.direct = true;
        else return usage();
    }
    if (o.input_pattern.rfind("file:", 0) == 0) {
        if (!read_file(o.input_pattern.substr(5), o.input_file))
            return usage();
        o.input_from_file = true;
    } else if (o.input_pattern.rfind("const:", 0) == 0) {
        if (!parse_index(o.input_pattern.substr(6), o.input_const) || o.input_const > 255)
            return usage();
    } else if (o.input_pattern.rfind("onehot:", 0) == 0) {
        const std::string coords = o.input_pattern.substr(7);
        const size_t comma = coords.find(',');
        if (comma == std::string::npos || !parse_index(coords.substr(0, comma), o.hot_pixel) ||
            !parse_index(coords.substr(comma + 1), o.hot_channel) ||
            o.hot_pixel >= 65536 || o.hot_channel >= 8192)
            return usage();
    } else if (o.input_pattern != "random" && o.input_pattern != "tag" && o.input_pattern != "atom") {
        return usage();
    }
    if (o.weight_pattern.rfind("file:", 0) == 0) {
        if (!read_file(o.weight_pattern.substr(5), o.weight_file))
            return usage();
        o.weight_from_file = true;
    } else if (o.weight_pattern.rfind("const:", 0) == 0) {
        if (!parse_index(o.weight_pattern.substr(6), o.weight_const) || o.weight_const > 255)
            return usage();
    } else if (o.weight_pattern == "zero") {
        o.weight_const = 128;
    } else if (o.weight_pattern != "random" && o.weight_pattern != "identity" &&
        o.weight_pattern != "distinct" && o.weight_pattern != "atom")
        return usage();
    if (o.capture_repeats && o.save_dir.empty())
        return usage();
    if (!soc_by_name(soc_name, &o.soc))
        return usage();
    for (const auto &s : sets) {
        const std::string e = soc_set(o.soc, s);
        if (!e.empty()) {
            std::fprintf(stderr, "%s\n", e.c_str());
            return 2;
        }
    }
    o.emu.soc = o.soc;

    std::vector<Case> cases;
    if (o.family == "o2" || o.family == "all")
        cases = family_o2();
    if (o.family == "extra" || o.family == "all")
        for (const Case &c : family_extra())
            add(cases, c.spec);
    if (o.family == "probe")
        for (const Case &c : family_probe())
            add(cases, c.spec);
    if (cases.empty())
        return usage();
    if (!o.filter.empty()) {
        // Substring match; a case named exactly TEXT selects only that case.
        const bool exact = std::any_of(cases.begin(), cases.end(), [&](const Case &c) { return c.name == o.filter; });
        cases.erase(std::remove_if(cases.begin(), cases.end(),
                                   [&](const Case &c) {
                                       return exact ? c.name != o.filter : c.name.find(o.filter) == std::string::npos;
                                   }),
                    cases.end());
    }
    if (fixture_mode(o) && (cases.size() != 1 || cases.front().spec.depthwise)) {
        std::fprintf(stderr, "fixtures require a --filter that selects one non-depthwise case\n");
        return 2;
    }
    if (o.list) {
        for (const Case &c : cases)
            std::printf("%s\n", c.name.c_str());
        return 0;
    }

    std::unique_ptr<Device> dev;
    if (o.emulate) {
        dev.reset(new EmuDevice(o.emu));
    } else {
        const int rc = open_kernel_device(o.device.c_str(), dev);
        if (rc) {
            std::fprintf(stderr, "%s: %s\n", o.device.c_str(), std::strerror(-rc));
            return 1;
        }
        const DeviceInfo &di = dev->info();
        std::printf("device hw 0x%x/%u drv %u uapi %u aclk %u Hz task bits %u amount scale %u\n", di.hw_version,
                    di.hw_version_num, di.drv_version, di.uapi_version, di.aclk_rate_hz, di.pc_task_number_bits,
                    di.pc_data_amount_scale);
    }

    uint32_t common = (1u << kModeCount) - 1;
    int supported = 0, failed = 0, unsupported = 0, nondet = 0, dma_bad = 0;
    for (size_t i = 0; i < cases.size(); i++) {
        const Case &c = cases[i];
        const Result r = run_case(o, *dev, c, o.seed * 1000 + i);
        if (!r.supported) {
            unsupported++;
            if (!o.quiet)
                std::printf("%-44s %s\n", c.name.c_str(), r.error.c_str());
            continue;
        }
        supported++;
        if (!r.ok_run) {
            failed++;
            common = 0;
            std::printf("%-44s FAIL %s\n", c.name.c_str(), r.error.c_str());
            continue;
        }
        nondet += !r.deterministic;
        dma_bad += !r.dma_ok;
        common &= r.mode_mask;
        const bool bad = !r.mode_mask || !r.deterministic || !r.dma_ok;
        if (bad)
            failed++;
        if (!o.quiet || bad)
            std::printf("%-44s %s match %s, tflite diff %zu (max %d)%s%s%s\n", c.name.c_str(), bad ? "FAIL" : "ok",
                        modes(r.mode_mask).c_str(), r.tflite_diff, r.tflite_max,
                        r.deterministic ? "" : ", NOT deterministic", r.dma_ok ? "" : ", DMA counters differ",
                        r.error.c_str());
    }
    std::printf("cases %zu: supported %d, failed %d, not deterministic %d, DMA counters differ %d, unsupported %d; "
                "rounding matching all: %s\n",
                cases.size(), supported, failed, nondet, dma_bad, unsupported, modes(common).c_str());
    return failed || !common ? 1 : 0;
}
