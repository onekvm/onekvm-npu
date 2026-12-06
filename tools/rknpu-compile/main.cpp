// SPDX-License-Identifier: MIT
// rknpu-compile: single quantised conv2d (JSON spec) -> .rkpu model, plus
// reference inputs/outputs for device tests. See docs/zh/rknpu-compiler.md.
#include "compiler.h"
#include "spec.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace rknpu;

static int usage()
{
    std::fprintf(stderr,
                 "usage: rknpu-compile SPEC.json -o MODEL.rkpu [options]\n"
                 "       rknpu-compile --soc-params [--soc SOC] [--set NAME=VALUE...]\n"
                 "options:\n"
                 "  --soc rv1106|rk3588     target parameters (default rv1106)\n"
                 "  --set NAME=VALUE        override a SoC parameter (repeatable)\n"
                 "  --input FILE            NHWC input for the reference outputs\n"
                 "  --random-input SEED     ... or random input, written with --write-input\n"
                 "  --write-input FILE      save the input used\n"
                 "  --expect FILE           NPU-model reference output (device must match; i16: low bytes)\n"
                 "  --expect-hi FILE        i16: reference of the second output (e / 128 saturated)\n"
                 "  --expect-tflite FILE    TFLite reference output\n"
                 "  --round MODE            NPU-model rounding: half-even (default, RV1106), half-up,\n"
                 "                          half-away, trunc, floor\n"
                 "  --dump                  print notes and the regcmd listing\n");
    return 2;
}

int main(int argc, char **argv)
{
    std::string spec_path, out_path, input_path, write_input, expect, expect_hi, expect_tflite, soc_name = "rv1106";
    std::vector<std::string> sets;
    long random_seed = -1;
    bool dump = false, params = false;
    rknpu_ref::Round round = rknpu_ref::Round::HalfEven;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "-o" && (v = next())) out_path = v;
        else if (a == "--soc" && (v = next())) soc_name = v;
        else if (a == "--set" && (v = next())) sets.push_back(v);
        else if (a == "--input" && (v = next())) input_path = v;
        else if (a == "--random-input" && (v = next())) random_seed = std::strtol(v, nullptr, 0);
        else if (a == "--write-input" && (v = next())) write_input = v;
        else if (a == "--expect" && (v = next())) expect = v;
        else if (a == "--expect-hi" && (v = next())) expect_hi = v;
        else if (a == "--expect-tflite" && (v = next())) expect_tflite = v;
        else if (a == "--round" && (v = next())) {
            if (!rknpu_ref::parse_round(v, &round))
                return usage();
        } else if (a == "--dump") dump = true;
        else if (a == "--soc-params") params = true;
        else if (a[0] != '-' && spec_path.empty()) spec_path = a;
        else return usage();
    }

    SocParams soc;
    if (!soc_by_name(soc_name, &soc)) {
        std::fprintf(stderr, "unknown SoC %s\n", soc_name.c_str());
        return 2;
    }
    for (const auto &s : sets) {
        const std::string e = soc_set(soc, s);
        if (!e.empty()) {
            std::fprintf(stderr, "%s\n", e.c_str());
            return 2;
        }
    }
    if (params) {
        std::fputs(soc_describe(soc).c_str(), stdout);
        std::printf("not established for %s: %s\n", soc.name.c_str(), soc_unknowns(soc).c_str());
        return 0;
    }
    if (spec_path.empty() || out_path.empty())
        return usage();

    ConvModel m;
    std::string err = load_spec_file(spec_path, m);
    if (!err.empty()) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    CompileOutput out;
    int rc = compile_conv(m, soc, out, &err);
    if (rc) {
        std::fprintf(stderr, "%s: %s (%s)\n", spec_path.c_str(), err.c_str(),
                     rc == -ENOTSUP ? "not supported" : "invalid");
        return rc == -ENOTSUP ? 3 : 1;
    }
    const std::vector<uint8_t> file = rkpu::serialize(out.model);
    if (!write_file(out_path, file.data(), file.size())) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }

    std::vector<uint8_t> input;
    if (!input_path.empty()) {
        if (!read_file(input_path, input) || input.size() != m.spec.input_size() * m.spec.elem_size()) {
            std::fprintf(stderr, "input must hold %zu bytes\n", m.spec.input_size() * m.spec.elem_size());
            return 1;
        }
    } else if (random_seed >= 0) {
        input = random_input(m.spec, uint64_t(random_seed));
    }
    if (!write_input.empty() && !input.empty() && !write_file(write_input, input.data(), input.size()))
        return 1;
    const std::vector<int32_t> bias = m.bias.empty() ? std::vector<int32_t>(m.spec.out_c, 0) : m.bias;
    if (!expect.empty() || !expect_hi.empty() || !expect_tflite.empty()) {
        if (input.empty()) {
            std::fprintf(stderr, "--expect needs --input or --random-input\n");
            return 2;
        }
        std::vector<uint8_t> o(m.spec.output_size());
        if (m.spec.i16) {
            std::vector<uint8_t> hi(m.spec.output_size());
            rknpu_ref::conv_npu16(m.spec, out.requant, input.data(), m.weights.data(), bias.data(), o.data(),
                                  hi.data());
            if ((!expect.empty() && !write_file(expect, o.data(), o.size())) ||
                (!expect_hi.empty() && !write_file(expect_hi, hi.data(), hi.size())))
                return 1;
            if (!expect_tflite.empty()) {
                std::fprintf(stderr, "--expect-tflite: no TFLite reference for i16\n");
                return 2;
            }
        } else if (!expect.empty()) {
            rknpu_ref::conv_npu(m.spec, out.requant, round, rknpu_ref::Round::HalfUp, input.data(),
                                m.weights.data(), bias.data(), o.data());
            if (!write_file(expect, o.data(), o.size()))
                return 1;
        }
        if (!expect_tflite.empty()) {
            rknpu_ref::conv_tflite(m.spec, input.data(), m.weights.data(), bias.data(), o.data());
            if (!write_file(expect_tflite, o.data(), o.size()))
                return 1;
        }
    }

    std::printf("%s: %s, %zu task(s), %zu bytes\n", out_path.c_str(), out.summary.substr(0, out.summary.find('\n')).c_str(),
                out.tasks.size(), file.size());
    if (dump) {
        std::fputs(out.model.notes.c_str(), stdout);
        const rkpu::Model &md = out.model;
        const rkpu::BoEntry &rb = md.bos[CBO_REGCMD];
        for (size_t t = 0; t < md.tasks.size(); t++) {
            std::printf("--- task %zu: offset %u, %u commands\n", t, md.tasks[t].regcmd_offset,
                        md.tasks[t].regcmd_count);
            std::vector<uint64_t> cmds(md.tasks[t].regcmd_count);
            std::memcpy(cmds.data(), md.data.data() + rb.init_offset + md.tasks[t].regcmd_offset,
                        cmds.size() * 8);
            std::fputs(dump_regcmd(cmds.data(), cmds.size()).c_str(), stdout);
        }
        for (const auto &r : md.relocs)
            std::printf("reloc regcmd+%llu -> bo %u + %llu\n", static_cast<unsigned long long>(r.offset),
                        r.target_bo, static_cast<unsigned long long>(r.addend));
    }
    return 0;
}
