// SPDX-License-Identifier: MIT
// rknpu-graph: inspect a TFLite model as the rknpu graph compiler sees it,
// run it through the bit-exact CPU reference, compile it to a .rkpu model
// and check a device run (rknpu-run --dump) against the NPU integer model.
#include "graph.h"
#include "graph_compile.h"
#include "onnx_import.h"

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace rknpu;

static int usage()
{
    std::fprintf(stderr,
                 "usage: rknpu-graph info MODEL\n"
                 "       rknpu-graph ref MODEL.tflite IN.bin... [--dump DIR]\n"
                 "       rknpu-graph compile MODEL.tflite -o OUT.rkpu [COMPILE OPTIONS]\n"
                 "       rknpu-graph expect MODEL.tflite IN.bin... [--dump DIR] [COMPILE OPTIONS]\n"
                 "       rknpu-graph compare MODEL.tflite IN.bin... --against DIR [COMPILE OPTIONS]\n"
                 "ref runs the TFLite reference kernels on one raw input file per graph input\n"
                 "(NHWC bytes) and prints the top 5 of each [1,N] output; --dump writes\n"
                 "DIR/t<index>.bin for every activation and DIR/manifest.txt.\n"
                 "compile writes a .rkpu model: convolutions the NPU can map run on the NPU,\n"
                 "the rest on the CPU. expect is ref with the NPU integer model for those\n"
                 "convolutions (what the device must produce). compare checks every tensor of\n"
                 "an rknpu-run --dump directory against it.\n"
                 "compile options: --cpu (no NPU), --keep-tensors (no buffer reuse, so a dump\n"
                 "shows every layer), --cpu-op N (keep graph op N on the CPU; repeatable)\n"
                 "MODEL is a TFLite file or a QDQ ONNX file (*.onnx, from onnx_quantize.py: a\n"
                 "16-bit graph with a u8 NHWC input); ONNX options: --mean M0,M1,.. and\n"
                 "--std S0,S1,.. (per input channel, defaults 0.485,0.456,0.406 and\n"
                 "0.229,0.224,0.225: the model sees (x / 255 - mean) / std); --ctc-best: a\n"
                 "final Softmax becomes per-step probability and class index outputs\n"
                 "exit: 0 ok, 1 error or mismatch, 2 usage, 3 not supported\n");
    return 2;
}

static std::string shape_str(const std::vector<int> &s, char sep = ',')
{
    std::string r;
    for (size_t i = 0; i < s.size(); i++)
        r += (i ? std::string(1, sep) : "") + std::to_string(s[i]);
    return r.empty() ? "scalar" : r;
}

static std::string list(const std::vector<int> &v)
{
    std::string r = "[";
    for (size_t i = 0; i < v.size(); i++)
        r += (i ? "," : "") + std::to_string(v[i]);
    return r + "]";
}

static std::string clean_name(std::string s)
{
    for (char &c : s)
        if (c == ' ' || c == '\t' || c == '\n')
            c = '_';
    return s.empty() ? "-" : s;
}

static void print_info(const Graph &g)
{
    std::printf("%zu tensors, %zu ops, inputs %s, outputs %s\n", g.tensors.size(), g.ops.size(),
                list(g.inputs).c_str(), list(g.outputs).c_str());
    for (size_t i = 0; i < g.tensors.size(); i++) {
        const GTensor &t = g.tensors[i];
        std::printf("t%zu %s [%s] %s scale=%.9g zp=%d%s", i, clean_name(t.name).c_str(), shape_str(t.shape).c_str(),
                    type_name(t.type), double(t.q.scale), t.q.zero_point, t.is_const() ? " const" : "");
        if (!t.channel_scale.empty())
            std::printf(" per-channel(%zu)", t.channel_scale.size());
        std::printf("\n");
    }
    for (size_t i = 0; i < g.ops.size(); i++) {
        const GOp &op = g.ops[i];
        std::printf("op%zu %s in=%s out=%s", i, op_name(op.kind), list(op.in).c_str(), list(op.out).c_str());
        switch (op.kind) {
        case GOpKind::Conv:
        case GOpKind::DepthwiseConv: {
            const GTensor &w = g.tensors[size_t(op.in[1])];
            std::printf(" kernel=%dx%d stride=%d,%d pad=%d,%d,%d,%d", w.shape[1], w.shape[2], op.stride_h,
                        op.stride_w, op.pad_top, op.pad_left, op.pad_bottom, op.pad_right);
            if (w.type == GType::I16)
                std::printf(" cvt=%u>>%u clamp=%d,%d", op.cvt_scale, op.cvt_shift, op.clamp_lo, op.clamp_hi);
            break;
        }
        case GOpKind::AvgPool:
        case GOpKind::MaxPool:
            std::printf(" filter=%dx%d stride=%d,%d pad=%d,%d,%d,%d", op.filter_h, op.filter_w, op.stride_h,
                        op.stride_w, op.pad_top, op.pad_left, op.pad_bottom, op.pad_right);
            break;
        case GOpKind::Concat: std::printf(" axis=%d", op.axis); break;
        case GOpKind::Resize: std::printf(" factor=%d,%d", op.factor_h, op.factor_w); break;
        case GOpKind::DepthToSpace: std::printf(" block=%d", op.factor_h); break;
        case GOpKind::Softmax: std::printf(" beta=%g", double(op.beta)); break;
        default: break;
        }
        if (op.act != rknpu_ref::Activation::None)
            std::printf(" act=%s", rknpu_ref::activation_name(op.act));
        std::printf("\n");
    }
}

static bool read_bytes(const std::string &path, std::vector<uint8_t> &out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return !f.bad();
}

static bool write_bytes(const std::string &path, const std::vector<uint8_t> &data)
{
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    return std::fclose(f) == 0 && ok;
}

static void print_top5(const Graph &g, size_t index, const std::vector<uint8_t> &v)
{
    const int t = g.outputs[index];
    const GTensor &x = g.tensors[size_t(t)];
    std::printf("output %zu: t%d %s [%s] %s\n", index, t, clean_name(x.name).c_str(), shape_str(x.shape).c_str(),
                type_name(x.type));
    if (x.shape.empty() || x.elements() != size_t(x.shape.back()))
        return;
    std::vector<size_t> order(v.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = i;
    auto val = [&](size_t i) { return x.type == GType::I8 ? int(int8_t(v[i])) : int(v[i]); };
    const size_t k = std::min<size_t>(5, order.size());
    std::partial_sort(order.begin(), order.begin() + long(k), order.end(), [&](size_t a, size_t b) {
        return val(a) != val(b) ? val(a) > val(b) : a < b;
    });
    for (size_t i = 0; i < k; i++)
        std::printf("  %zu: index %zu value %d (%.6f)\n", i + 1, order[i], val(order[i]),
                    double((val(order[i]) - x.q.zero_point) * x.q.scale));
}

int main(int argc, char **argv)
{
    if (argc < 3)
        return usage();
    const std::string cmd = argv[1], model = argv[2];
    std::vector<std::string> inputs;
    std::string dump, out_path, against;
    GraphCompileOptions copt;
    OnnxImportOptions iopt;
    auto parse_list = [](const char *s, std::vector<double> &v) {
        v.clear();
        char *end = nullptr;
        for (const char *p = s;; p = end + 1) {
            v.push_back(std::strtod(p, &end));
            if (end == p)
                return false;
            if (*end != ',')
                return *end == 0;
        }
    };
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc)
            dump = argv[++i];
        else if (a == "-o" && i + 1 < argc)
            out_path = argv[++i];
        else if (a == "--against" && i + 1 < argc)
            against = argv[++i];
        else if (a == "--cpu")
            copt.npu = false;
        else if (a == "--keep-tensors")
            copt.share_memory = false;
        else if (a == "--cpu-op" && i + 1 < argc)
            copt.force_cpu.push_back(std::atoi(argv[++i]));
        else if (a == "--mean" && i + 1 < argc) {
            if (!parse_list(argv[++i], iopt.mean))
                return usage();
        } else if (a == "--std" && i + 1 < argc) {
            if (!parse_list(argv[++i], iopt.std))
                return usage();
        } else if (a == "--ctc-best") {
            iopt.ctc_best = true;
        }
        else if (a.size() > 1 && a[0] == '-')
            return usage();
        else
            inputs.push_back(a);
    }
    if (cmd != "info" && cmd != "ref" && cmd != "compile" && cmd != "expect" && cmd != "compare")
        return usage();
    if ((cmd == "info" || cmd == "compile") && (!inputs.empty() || !dump.empty()))
        return usage();
    if ((cmd == "compile") != !out_path.empty() || (cmd == "compare") != !against.empty())
        return usage();

    Graph g;
    std::string err;
    const bool onnx = model.size() > 5 && model.compare(model.size() - 5, 5, ".onnx") == 0;
    int rc = onnx ? load_onnx(model, iopt, g, &err) : load_tflite_file(model, g, &err);
    if (rc) {
        std::fprintf(stderr, "%s: %s (%s)\n", model.c_str(), err.c_str(),
                     rc == -ENOTSUP ? "not supported" : "invalid");
        return rc == -ENOTSUP ? 3 : 1;
    }
    if (cmd == "info") {
        print_info(g);
        return 0;
    }
    GraphCompileOutput co;
    if (cmd == "compile" || cmd == "expect" || cmd == "compare") {
        rc = compile_graph(g, copt, co, &err);
        if (rc) {
            std::fprintf(stderr, "compile: %s\n", err.c_str());
            return rc == -ENOTSUP ? 3 : 1;
        }
    }
    if (cmd == "compile") {
        std::fputs(co.summary.c_str(), stdout);
        if (!write_bytes(out_path, rkpu::serialize(co.model))) {
            std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
            return 1;
        }
        return 0;
    }

    if (inputs.size() != g.inputs.size()) {
        std::fprintf(stderr, "model has %zu inputs, %zu files given\n", g.inputs.size(), inputs.size());
        return 2;
    }
    std::vector<std::vector<uint8_t>> in(inputs.size());
    for (size_t i = 0; i < inputs.size(); i++)
        if (!read_bytes(inputs[i], in[i])) {
            std::fprintf(stderr, "cannot read %s\n", inputs[i].c_str());
            return 1;
        }
    std::vector<std::vector<uint8_t>> values;
    rc = cmd == "ref" ? run_reference(g, in, values, &err) : run_expected(g, co, in, values, &err);
    if (rc) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return rc == -ENOTSUP ? 3 : 1;
    }
    for (size_t i = 0; i < g.outputs.size(); i++)
        print_top5(g, i, values[size_t(g.outputs[i])]);
    if (cmd == "compare") {
        // rknpu-run manifest: "index d0 d1 d2 d3 name", tensor names "t<graph index>[@...] ...".
        std::vector<uint8_t> text;
        if (!read_bytes(against + "/manifest.txt", text)) {
            std::fprintf(stderr, "cannot read %s/manifest.txt\n", against.c_str());
            return 1;
        }
        const std::string all(text.begin(), text.end());
        size_t compared = 0, differ = 0;
        std::vector<bool> covered(g.tensors.size());
        for (size_t at = 0; at < all.size();) {
            size_t end = all.find('\n', at);
            if (end == std::string::npos)
                end = all.size();
            const std::string line = all.substr(at, end - at);
            at = end + 1;
            unsigned idx = 0, gt = 0;
            long long d[4];
            char name[128] = {};
            if (std::sscanf(line.c_str(), "%u %lld %lld %lld %lld %127[^\n]", &idx, &d[0], &d[1], &d[2], &d[3],
                            name) != 6 ||
                std::sscanf(name, "t%u", &gt) != 1 || gt >= g.tensors.size() || values[gt].empty())
                continue;
            // The raw output passes of 16-bit convolutions hold no graph value.
            if (std::strstr(name, "@lo ") || std::strstr(name, "@hi "))
                continue;
            std::vector<uint8_t> got;
            if (!read_bytes(against + "/m" + std::to_string(idx) + ".bin", got)) {
                std::fprintf(stderr, "cannot read %s/m%u.bin\n", against.c_str(), idx);
                return 1;
            }
            compared++;
            covered[gt] = true;
            const std::vector<uint8_t> &want = values[gt];
            if (got == want)
                continue;
            differ++;
            size_t n = 0, first = want.size();
            for (size_t i = 0; i < std::min(got.size(), want.size()); i++)
                if (got[i] != want[i]) {
                    n++;
                    first = std::min(first, i);
                }
            std::printf("DIFF %s: %zu of %zu bytes differ, first at %zu%s\n", name, n, want.size(), first,
                        got.size() != want.size() ? " (size differs)" : "");
        }
        size_t activations = 0, seen = 0;
        for (size_t t = 0; t < g.tensors.size(); t++)
            if (!g.tensors[t].is_const()) {
                activations++;
                seen += covered[t];
            }
        std::printf("compared %zu tensors: %zu equal, %zu differ; activations covered %zu of %zu\n", compared,
                    compared - differ, differ, seen, activations);
        return differ || !compared ? 1 : 0;
    }

    if (!dump.empty()) {
        if (mkdir(dump.c_str(), 0755) != 0 && errno != EEXIST) {
            std::fprintf(stderr, "cannot create %s: %s\n", dump.c_str(), std::strerror(errno));
            return 1;
        }
        std::string manifest;
        for (size_t t = 0; t < g.tensors.size(); t++) {
            const GTensor &x = g.tensors[t];
            if (x.is_const())
                continue;
            if (!write_bytes(dump + "/t" + std::to_string(t) + ".bin", values[t])) {
                std::fprintf(stderr, "cannot write %s/t%zu.bin\n", dump.c_str(), t);
                return 1;
            }
            char line[64];
            std::snprintf(line, sizeof line, " %s %.9g %d\n", type_name(x.type), double(x.q.scale), x.q.zero_point);
            manifest += std::to_string(t) + " " + clean_name(x.name) + " " + shape_str(x.shape, 'x') + line;
        }
        if (!write_bytes(dump + "/manifest.txt", std::vector<uint8_t>(manifest.begin(), manifest.end()))) {
            std::fprintf(stderr, "cannot write %s/manifest.txt\n", dump.c_str());
            return 1;
        }
    }
    return 0;
}
