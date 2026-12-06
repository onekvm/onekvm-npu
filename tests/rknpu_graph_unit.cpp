// SPDX-License-Identifier: MIT
// Host tests of the graph front end and CPU reference: the TFLite reader
// (structure, SAME/VALID padding, opcode fields, rejection of truncated or
// corrupted files without crashing), the graph checks, and the integer
// kernels on hand-computed cases.
#include "cpu_ops.h"
#include "graph.h"
#include "spec.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace rknpu;
using rknpu_ref::Activation;
using rknpu_ref::Quant;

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

// ------------------------------------------------------------ flatbuffer writer

// Tables are written before what they point to, so every offset points
// forward; nothing follows the last referenced byte.
struct Node {
    enum Kind { Table, Scalars, Tables, String } kind = Table;
    std::map<int, std::vector<uint8_t>> scalars;   // table: slot -> little-endian bytes
    std::map<int, std::shared_ptr<Node>> refs;     // table: slot -> child
    std::vector<uint8_t> raw;                      // scalar vector / string bytes
    uint32_t count = 0, elem = 1;
    std::vector<std::shared_ptr<Node>> elems;      // table vector
};
using N = std::shared_ptr<Node>;

static N table() { return std::make_shared<Node>(); }

template <class T> static void set(const N &t, int slot, T v)
{
    std::vector<uint8_t> b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    t->scalars[slot] = b;
}

static void ref(const N &t, int slot, const N &child) { t->refs[slot] = child; }

template <class T> static N vec(const std::vector<T> &v)
{
    N n = table();
    n->kind = Node::Scalars;
    n->count = uint32_t(v.size());
    n->elem = sizeof(T);
    n->raw.resize(v.size() * sizeof(T));
    if (!v.empty())
        std::memcpy(n->raw.data(), v.data(), n->raw.size());
    return n;
}

static N tables(const std::vector<N> &v)
{
    N n = table();
    n->kind = Node::Tables;
    n->elems = v;
    return n;
}

static N str(const std::string &s)
{
    N n = table();
    n->kind = Node::String;
    n->raw.assign(s.begin(), s.end());
    return n;
}

struct Writer {
    std::vector<uint8_t> out;

    void pad(size_t align, size_t extra = 0)
    {
        while ((out.size() + extra) % align)
            out.push_back(0);
    }
    void put32(uint32_t v)
    {
        for (int i = 0; i < 4; i++)
            out.push_back(uint8_t(v >> (8 * i)));
    }
    void put16(uint32_t v)
    {
        out.push_back(uint8_t(v));
        out.push_back(uint8_t(v >> 8));
    }
    void patch(size_t at, size_t target)
    {
        const uint32_t v = uint32_t(target - at);
        for (int i = 0; i < 4; i++)
            out[at + size_t(i)] = uint8_t(v >> (8 * i));
    }

    size_t emit(const N &n)
    {
        switch (n->kind) {
        case Node::Scalars: {
            pad(std::max<size_t>(4, n->elem), 4);
            const size_t pos = out.size();
            put32(n->count);
            out.insert(out.end(), n->raw.begin(), n->raw.end());
            return pos;
        }
        case Node::String: {
            pad(4);
            const size_t pos = out.size();
            put32(uint32_t(n->raw.size()));
            out.insert(out.end(), n->raw.begin(), n->raw.end());
            out.push_back(0);
            return pos;
        }
        case Node::Tables: {
            pad(4);
            const size_t pos = out.size();
            put32(uint32_t(n->elems.size()));
            out.resize(out.size() + 4 * n->elems.size());
            for (size_t i = 0; i < n->elems.size(); i++)
                patch(pos + 4 + 4 * i, emit(n->elems[i]));
            return pos;
        }
        case Node::Table: break;
        }
        int slots = 0;
        std::map<int, size_t> size;
        for (const auto &s : n->scalars) {
            slots = std::max(slots, s.first + 1);
            size[s.first] = s.second.size();
        }
        for (const auto &r : n->refs) {
            slots = std::max(slots, r.first + 1);
            size[r.first] = 4;
        }
        std::map<int, size_t> off;
        size_t o = 4;
        for (size_t want : {8, 4, 2, 1})
            for (const auto &f : size)
                if (f.second == want) {
                    o = (o + want - 1) / want * want;
                    off[f.first] = o;
                    o += want;
                }
        const size_t osize = (o + 3) / 4 * 4;
        pad(2);
        const size_t vt = out.size();
        put16(uint32_t(4 + 2 * slots));
        put16(uint32_t(osize));
        for (int s = 0; s < slots; s++)
            put16(off.count(s) ? uint32_t(off[s]) : 0);
        pad(8);
        const size_t t = out.size();
        put32(uint32_t(t - vt));
        out.resize(t + osize);
        for (const auto &s : n->scalars)
            std::memcpy(&out[t + off[s.first]], s.second.data(), s.second.size());
        for (const auto &r : n->refs)
            patch(t + off[r.first], emit(r.second));
        return t;
    }
};

static std::vector<uint8_t> finish(const N &root, const char *ident = "TFL3")
{
    Writer w;
    w.put32(0);
    for (int i = 0; i < 4; i++)
        w.out.push_back(uint8_t(ident[i]));
    w.patch(0, w.emit(root));
    return w.out;
}

// ------------------------------------------------------------ TFLite models

enum { kU8 = 3, kI8 = 9, kI32 = 2, kF32 = 0 };
enum { kAdd = 0, kAvg = 1, kConcat = 2, kConv = 3, kDw = 4, kFc = 9, kMax = 17, kReshape = 22, kSoftmax = 25,
       kMul = 18 };
enum { kSame = 0, kValid = 1 };

struct TfModel {
    struct T {
        std::string name;
        std::vector<int32_t> shape;
        int type = kU8;
        std::vector<float> scale;
        std::vector<int64_t> zp;
        int qdim = 0;
        std::vector<uint8_t> data;
    };
    struct Op {
        int code;
        std::vector<int32_t> in, out;
        int opt_type = 0;
        N opt;
    };
    std::vector<T> tensors;
    std::vector<Op> ops;
    std::vector<int32_t> inputs, outputs;
    uint32_t version = 3;
    bool deprecated_only = false;
    std::map<int, int> builtin_override;   // code -> builtin_code written

    int tensor(const std::string &name, std::vector<int32_t> shape, int type, float scale, int64_t zp,
               std::vector<uint8_t> data = {})
    {
        T t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        if (scale != 0) {
            t.scale = {scale};
            t.zp = {zp};
        }
        t.data = data;
        tensors.push_back(t);
        return int(tensors.size() - 1);
    }

    std::vector<uint8_t> build() const
    {
        std::vector<int> codes;
        for (const Op &o : ops)
            if (std::find(codes.begin(), codes.end(), o.code) == codes.end())
                codes.push_back(o.code);
        std::vector<N> opcodes, buffers{table()}, ts, os;
        for (int c : codes) {
            N oc = table();
            set<int8_t>(oc, 0, int8_t(std::min(c, 127)));
            if (!deprecated_only)
                set<int32_t>(oc, 3, builtin_override.count(c) ? builtin_override.at(c) : c);
            opcodes.push_back(oc);
        }
        for (const T &t : tensors) {
            N tt = table();
            ref(tt, 0, vec(t.shape));
            set<uint8_t>(tt, 1, uint8_t(t.type));
            ref(tt, 3, str(t.name));
            if (!t.data.empty()) {
                N b = table();
                ref(b, 0, vec(t.data));
                buffers.push_back(b);
                set<uint32_t>(tt, 2, uint32_t(buffers.size() - 1));
            }
            if (!t.scale.empty()) {
                N q = table();
                ref(q, 2, vec(t.scale));
                ref(q, 3, vec(t.zp));
                set<int32_t>(q, 6, t.qdim);
                ref(tt, 4, q);
            }
            ts.push_back(tt);
        }
        for (const Op &o : ops) {
            N ot = table();
            set<uint32_t>(ot, 0, uint32_t(std::find(codes.begin(), codes.end(), o.code) - codes.begin()));
            ref(ot, 1, vec(o.in));
            ref(ot, 2, vec(o.out));
            if (o.opt) {
                set<uint8_t>(ot, 3, uint8_t(o.opt_type));
                ref(ot, 4, o.opt);
            }
            os.push_back(ot);
        }
        N sg = table();
        ref(sg, 0, tables(ts));
        ref(sg, 1, vec(inputs));
        ref(sg, 2, vec(outputs));
        ref(sg, 3, tables(os));
        N m = table();
        set<uint32_t>(m, 0, version);
        ref(m, 1, tables(opcodes));
        ref(m, 2, tables({sg}));
        ref(m, 4, tables(buffers));
        return finish(m);
    }
};

static N conv_opt(int padding, int sw, int sh, int act, int dil = 1)
{
    N o = table();
    set<uint8_t>(o, 0, uint8_t(padding));
    set<int32_t>(o, 1, sw);
    set<int32_t>(o, 2, sh);
    set<uint8_t>(o, 3, uint8_t(act));
    set<int32_t>(o, 4, dil);
    set<int32_t>(o, 5, dil);
    return o;
}

static N dw_opt(int padding, int sw, int sh, int act)
{
    N o = table();
    set<uint8_t>(o, 0, uint8_t(padding));
    set<int32_t>(o, 1, sw);
    set<int32_t>(o, 2, sh);
    set<int32_t>(o, 3, 1);
    set<uint8_t>(o, 4, uint8_t(act));
    return o;
}

static N pool_opt(int padding, int sw, int sh, int fw, int fh, int act)
{
    N o = table();
    set<uint8_t>(o, 0, uint8_t(padding));
    set<int32_t>(o, 1, sw);
    set<int32_t>(o, 2, sh);
    set<int32_t>(o, 3, fw);
    set<int32_t>(o, 4, fh);
    set<uint8_t>(o, 5, uint8_t(act));
    return o;
}

static std::vector<uint8_t> bytes(size_t n, uint64_t seed)
{
    Rng r(seed);
    std::vector<uint8_t> v(n);
    for (auto &x : v)
        x = uint8_t(r.next());
    return v;
}

static std::vector<uint8_t> i32_bytes(const std::vector<int32_t> &v)
{
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// conv SAME/2 -> depthwise -> avg pool VALID + max pool SAME -> add ->
// concat (requantising) -> reshape -> fully connected -> softmax, u8.
static TfModel test_model()
{
    TfModel m;
    const int x = m.tensor("input", {1, 7, 8, 2}, kU8, 0.05f, 128);
    const int w1 = m.tensor("w1", {4, 3, 3, 2}, kU8, 0.02f, 120, bytes(72, 1));
    const int b1 = m.tensor("b1", {4}, kI32, 0.05f * 0.02f, 0, i32_bytes({100, -200, 300, 0}));
    const int c1 = m.tensor("conv", {1, 4, 4, 4}, kU8, 0.1f, 100);
    const int w2 = m.tensor("w2", {1, 3, 3, 4}, kU8, 0.03f, 110, bytes(36, 2));
    const int b2 = m.tensor("b2", {4}, kI32, 0.1f * 0.03f, 0, i32_bytes({5, 6, 7, 8}));
    const int d = m.tensor("dw", {1, 4, 4, 4}, kU8, 0.08f, 90);
    const int ap = m.tensor("avg", {1, 2, 2, 4}, kU8, 0.08f, 90);
    const int mp = m.tensor("max", {1, 2, 2, 4}, kU8, 0.1f, 100);
    const int sum = m.tensor("add", {1, 2, 2, 4}, kU8, 0.15f, 95);
    const int cat = m.tensor("concat", {1, 2, 2, 8}, kU8, 0.12f, 100);
    const int shp = m.tensor("shape", {2}, kI32, 0, 0, i32_bytes({1, 32}));
    const int flat = m.tensor("flat", {1, 32}, kU8, 0.12f, 100);
    const int w3 = m.tensor("w3", {5, 32}, kU8, 0.01f, 128, bytes(160, 3));
    const int b3 = m.tensor("b3", {5}, kI32, 0.12f * 0.01f, 0, i32_bytes({1, 2, 3, 4, 5}));
    const int fc = m.tensor("fc", {1, 5}, kU8, 0.2f, 120);
    const int sm = m.tensor("prob", {1, 5}, kU8, 1.f / 256, 0);
    N cat_opt = table();
    set<int32_t>(cat_opt, 0, -1);
    N reshape_opt = table();
    ref(reshape_opt, 0, vec(std::vector<int32_t>{1, 32}));
    N fc_opt = table();
    set<uint8_t>(fc_opt, 0, 0);
    N sm_opt = table();
    set<float>(sm_opt, 0, 1.0f);
    m.ops = {{kConv, {x, w1, b1}, {c1}, 1, conv_opt(kSame, 2, 2, 3)},
             {kDw, {c1, w2, b2}, {d}, 2, dw_opt(kSame, 1, 1, 1)},
             {kAvg, {d}, {ap}, 5, pool_opt(kValid, 2, 2, 2, 2, 0)},
             {kMax, {c1}, {mp}, 5, pool_opt(kSame, 2, 2, 3, 3, 0)},
             {kAdd, {ap, mp}, {sum}, 0, nullptr},
             {kConcat, {sum, ap}, {cat}, 10, cat_opt},
             {kReshape, {cat, shp}, {flat}, 17, reshape_opt},
             {kFc, {flat, w3, b3}, {fc}, 8, fc_opt},
             {kSoftmax, {fc}, {sm}, 9, sm_opt}};
    m.inputs = {x};
    m.outputs = {sm};
    return m;
}

// ------------------------------------------------------------ loader

static void test_loader()
{
    const TfModel tm = test_model();
    const std::vector<uint8_t> file = tm.build();
    Graph g;
    std::string err;
    CHECK_EQ(load_tflite(file.data(), file.size(), g, &err), 0);
    if (!err.empty())
        std::fprintf(stderr, "load: %s\n", err.c_str());
    CHECK_EQ(g.tensors.size(), tm.tensors.size());
    CHECK_EQ(g.ops.size(), 9);
    if (g.ops.size() != 9)
        return;
    CHECK(g.tensors[0].name == "input");
    CHECK(g.tensors[1].is_const() && !g.tensors[0].is_const());
    CHECK_EQ(g.tensors[2].type == GType::I32, 1);
    CHECK_EQ(g.tensors[1].q.zero_point, 120);
    CHECK(g.tensors[1].q.scale == 0.02f);
    const GOp &conv = g.ops[0];
    CHECK(conv.kind == GOpKind::Conv && conv.act == Activation::Relu6);
    // SAME, stride 2: H 7 -> 4 (total pad 2), W 8 -> 4 (total pad 1, after).
    CHECK_EQ(conv.pad_top, 1);
    CHECK_EQ(conv.pad_bottom, 1);
    CHECK_EQ(conv.pad_left, 0);
    CHECK_EQ(conv.pad_right, 1);
    CHECK(g.ops[1].kind == GOpKind::DepthwiseConv && g.ops[1].act == Activation::Relu);
    CHECK_EQ(g.ops[1].pad_top + g.ops[1].pad_bottom + g.ops[1].pad_left + g.ops[1].pad_right, 4);
    CHECK(g.ops[2].kind == GOpKind::AvgPool && g.ops[2].pad_bottom == 0 && g.ops[2].filter_h == 2);
    CHECK(g.ops[3].kind == GOpKind::MaxPool);
    CHECK_EQ(g.ops[3].pad_top, 0);
    CHECK_EQ(g.ops[3].pad_bottom, 1);
    CHECK(g.ops[4].kind == GOpKind::Add && g.ops[4].act == Activation::None);
    CHECK(g.ops[5].kind == GOpKind::Concat);
    CHECK_EQ(g.ops[5].axis, 3);   // -1 resolved
    CHECK(g.ops[6].kind == GOpKind::Reshape);
    CHECK_EQ(g.ops[6].in.size(), 1);
    CHECK(g.ops[7].kind == GOpKind::FullyConnected && g.ops[7].in.size() == 3);
    CHECK(g.ops[8].kind == GOpKind::Softmax && g.ops[8].beta == 1.0f);

    rknpu_ref::ConvSpec s;
    CHECK(conv_spec(g, g.ops[7], s));
    CHECK(s.in_h == 1 && s.in_w == 1 && s.in_c == 32 && s.out_c == 5 && s.k_h == 1 && !s.depthwise);
    CHECK(conv_spec(g, g.ops[1], s));
    CHECK(s.depthwise && s.in_c == 4 && s.out_c == 4 && s.k_h == 3 && s.out_h() == 4);
    CHECK(!conv_spec(g, g.ops[2], s));

    // Runs, and the softmax output is a distribution.
    std::vector<std::vector<uint8_t>> values;
    CHECK_EQ(run_reference(g, {bytes(112, 7)}, values, &err), 0);
    CHECK_EQ(values.size(), g.tensors.size());
    int total = 0;
    for (uint8_t v : values[16])
        total += v;
    CHECK(total >= 250 && total <= 260);
    CHECK(values[1].empty());   // constants are not copied
    CHECK(values[12] == values[10]);   // reshape copies
    CHECK_EQ(run_reference(g, {bytes(111, 7)}, values, nullptr), -EINVAL);
    CHECK_EQ(run_reference(g, {}, values, nullptr), -EINVAL);

    // The hook replaces convolutions; the rest runs on its output.
    std::vector<size_t> seen;
    auto hook = [&](size_t op, const rknpu_ref::ConvSpec &cs, const uint8_t *, const uint8_t *w,
                    const int32_t *bias, uint8_t *out) {
        seen.push_back(op);
        CHECK(w != nullptr && bias != nullptr);
        if (op != 0)
            return false;
        std::memset(out, 7, cs.output_size());
        return true;
    };
    CHECK_EQ(run_reference(g, {bytes(112, 7)}, values, &err, hook), 0);
    CHECK(seen == std::vector<size_t>({0, 1, 7}));
    CHECK(values[3] == std::vector<uint8_t>(64, 7));

    // Old models only fill deprecated_builtin_code.
    TfModel old = tm;
    old.deprecated_only = true;
    const std::vector<uint8_t> oldf = old.build();
    Graph g2;
    CHECK_EQ(load_tflite(oldf.data(), oldf.size(), g2, nullptr), 0);
    CHECK_EQ(g2.ops.size(), 9);

    auto expect = [&](int want, const TfModel &mm, const char *what) {
        const std::vector<uint8_t> f = mm.build();
        Graph gg;
        std::string e;
        const int rc = load_tflite(f.data(), f.size(), gg, &e);
        CHECK_EQ(rc, want);
        if (rc != want)
            std::fprintf(stderr, "  case %s: %s\n", what, e.c_str());
        CHECK(rc == 0 || !e.empty());
    };
    {
        TfModel x = tm;   // an extended builtin code above 127 (deprecated field 127)
        x.ops[4].code = 150;
        x.builtin_override[150] = 150;
        expect(-ENOTSUP, x, "builtin 150");
    }
    { TfModel x = tm; x.ops[4].code = kMul; expect(-ENOTSUP, x, "MUL"); }
    { TfModel x = tm; x.version = 2; expect(-ENOTSUP, x, "version 2"); }
    { TfModel x = tm; x.tensors[16].type = kF32; expect(-ENOTSUP, x, "float tensor"); }
    { TfModel x = tm; x.ops[0].opt = conv_opt(kSame, 2, 2, 4); expect(-ENOTSUP, x, "tanh"); }
    { TfModel x = tm; x.ops[0].opt = conv_opt(kSame, 2, 2, 0, 2); expect(-ENOTSUP, x, "dilation"); }
    { TfModel x = tm; x.ops[0].opt = conv_opt(kValid, 2, 2, 0); expect(-EINVAL, x, "VALID shape"); }
    { TfModel x = tm; x.ops[0].opt = conv_opt(kSame, 0, 2, 0); expect(-EINVAL, x, "stride 0"); }
    { TfModel x = tm; x.ops[0].opt_type = 5; expect(-EINVAL, x, "wrong options"); }
    { TfModel x = tm; x.tensors[3].shape = {1, 4, 4, 5}; expect(-EINVAL, x, "conv output shape"); }
    { TfModel x = tm; x.tensors[1].data.pop_back(); expect(-EINVAL, x, "short weights"); }
    { TfModel x = tm; x.ops[1].in[0] = 6; expect(-EINVAL, x, "read before write"); }
    { TfModel x = tm; x.ops[4].in[1] = 40; expect(-EINVAL, x, "index out of range"); }
    { TfModel x = tm; x.tensors[2].scale = {0.5f}; expect(-EINVAL, x, "bias scale"); }
    { TfModel x = tm; x.tensors[0].shape = {1, 7, 0, 2}; expect(-EINVAL, x, "empty input"); }
    {
        TfModel x = tm;   // int8 tensors cannot be concatenated with different quantisation
        for (auto &t : x.tensors)
            if (t.type == kU8) {
                t.type = kI8;
                t.zp[0] -= 128;
            }
        x.tensors[1].zp = {0};
        x.tensors[4].zp = {0};
        expect(-ENOTSUP, x, "i8 concat requant");
    }
    {
        TfModel x = tm;   // per-channel weights on a u8 conv
        x.tensors[1].scale = {0.02f, 0.03f, 0.02f, 0.01f};
        x.tensors[1].zp = {0, 0, 0, 0};
        expect(-ENOTSUP, x, "u8 per-channel");
    }
    {
        // not a TFLite file
        std::vector<uint8_t> f = file;
        f[4] = 'X';
        CHECK_EQ(load_tflite(f.data(), f.size(), g2, nullptr), -EINVAL);
        CHECK_EQ(load_tflite(nullptr, 0, g2, nullptr), -EINVAL);
    }
}

// Every truncation fails; random and systematic corruption never crashes,
// and whatever is accepted passes check_graph and runs.
static void test_fuzz()
{
    const std::vector<uint8_t> file = test_model().build();
    Graph g;
    int bad_prefix = 0;
    for (size_t n = 0; n < file.size(); n++)
        if (load_tflite(file.data(), n, g, nullptr) != 0)
            bad_prefix++;
    CHECK_EQ(bad_prefix, file.size());

    int accepted = 0;
    auto try_one = [&](const std::vector<uint8_t> &b) {
        Graph x;
        std::string err;
        const int rc = load_tflite(b.data(), b.size(), x, &err);
        CHECK(rc == 0 || rc == -EINVAL || rc == -ENOTSUP);
        if (rc != 0)
            return;
        accepted++;
        CHECK_EQ(check_graph(x, nullptr), 0);
        size_t total = 0;
        for (const GTensor &t : x.tensors)
            total += t.is_const() ? 0 : t.elements();
        if (total > (1u << 20))
            return;
        std::vector<std::vector<uint8_t>> in, values;
        for (int t : x.inputs)
            in.push_back(bytes(x.tensors[size_t(t)].elements(), 5));
        CHECK_EQ(run_reference(x, in, values, nullptr), 0);
    };
    for (size_t i = 0; i < file.size(); i++)
        for (uint8_t v : {uint8_t(0), uint8_t(0xff), uint8_t(file[i] ^ 0x80), uint8_t(file[i] + 1)}) {
            std::vector<uint8_t> b = file;
            b[i] = v;
            try_one(b);
        }
    Rng r(11);
    for (int i = 0; i < 4000; i++) {
        std::vector<uint8_t> b = file;
        for (int k = 0; k < 1 + i % 4; k++)
            b[r.next() % b.size()] ^= uint8_t(1u << (r.next() % 8));
        try_one(b);
    }
    CHECK(accepted > 0);   // padding and names change without harm
}

// ------------------------------------------------------------ kernels

static uint8_t s8(int v) { return uint8_t(int8_t(v)); }

static void test_avg_pool()
{
    // 3x3, filter 2x2, stride 2, SAME: pad bottom/right 1; padding is not
    // counted and halves round up (u8) or away from zero (i8).
    rknpu_ref::PoolParams p;
    p.filter_h = p.filter_w = 2;
    p.stride_h = p.stride_w = 2;
    const uint8_t in[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    uint8_t out[4];
    rknpu_ref::avg_pool(false, {0.1f, 0}, 3, 3, 1, p, 2, 2, in, out);
    CHECK_EQ(out[0], 3);    // 12 / 4
    CHECK_EQ(out[1], 5);    // 9 / 2 = 4.5
    CHECK_EQ(out[2], 8);    // 15 / 2 = 7.5
    CHECK_EQ(out[3], 9);
    const uint8_t ins[9] = {s8(-1), s8(-2), s8(-3), s8(-4), s8(-5), s8(-6), s8(-7), s8(-8), s8(-9)};
    rknpu_ref::avg_pool(true, {0.1f, 0}, 3, 3, 1, p, 2, 2, ins, out);
    CHECK_EQ(int8_t(out[0]), -3);
    CHECK_EQ(int8_t(out[1]), -5);   // -4.5
    CHECK_EQ(int8_t(out[2]), -8);   // -7.5
    CHECK_EQ(int8_t(out[3]), -9);
    // ReLU6 clamps in the output's quantisation: 6 / 0.5 + 10 = 22.
    p.act = Activation::Relu6;
    const uint8_t big[9] = {40, 40, 40, 40, 2, 40, 40, 40, 40};
    rknpu_ref::avg_pool(false, {0.5f, 10}, 3, 3, 1, p, 2, 2, big, out);
    CHECK_EQ(out[0], 22);
    // Two channels stay apart; 3x3 window with 1 pixel of padding on top/left.
    rknpu_ref::PoolParams q;
    q.filter_h = q.filter_w = 3;
    q.pad_top = q.pad_left = 1;
    const uint8_t two[8] = {10, 100, 20, 200, 30, 0, 41, 1};   // 2x2x2
    uint8_t o2[8];
    rknpu_ref::avg_pool(false, {0.1f, 0}, 2, 2, 2, q, 2, 2, two, o2);
    CHECK_EQ(o2[0], 25);   // (10+20+30+41)/4 = 25.25
    CHECK_EQ(o2[1], 75);   // (100+200+0+1)/4 = 75.25
}

static void test_max_pool()
{
    rknpu_ref::PoolParams p;
    p.filter_h = p.filter_w = 3;
    p.stride_h = p.stride_w = 2;
    p.pad_top = p.pad_left = 1;
    const uint8_t in[16] = {s8(-100), s8(-90), s8(-80), s8(-70), s8(-60), s8(-50), s8(-40), s8(-30),
                            s8(-20),  s8(-10), s8(-5),  s8(-1),  s8(-128), s8(-128), s8(-128), s8(-128)};
    uint8_t out[4];
    rknpu_ref::max_pool(true, {0.1f, -20}, 4, 4, 1, p, 2, 2, in, out);
    CHECK_EQ(int8_t(out[0]), -50);   // padding is not a value
    CHECK_EQ(int8_t(out[1]), -30);
    CHECK_EQ(int8_t(out[2]), -10);
    CHECK_EQ(int8_t(out[3]), -1);
    p.act = Activation::Relu;        // ReLU: at least the zero point
    rknpu_ref::max_pool(true, {0.1f, -20}, 4, 4, 1, p, 2, 2, in, out);
    CHECK_EQ(int8_t(out[0]), -20);
    CHECK_EQ(int8_t(out[3]), -1);
}

static void test_add()
{
    // a: 0.5 / 10, b: 0.25 / 20, out: 1.0 / 5. Exact sums, and halves round
    // away from zero.
    const Quant a{0.5f, 10}, b{0.25f, 20}, o{1.0f, 5};
    CHECK(rknpu_ref::add_supported(a, b, o));
    CHECK(!rknpu_ref::add_supported(a, b, {1e-7f, 0}));
    const uint8_t x[5] = {14, 11, 9, 255, 0};
    const uint8_t y[5] = {28, 20, 20, 255, 0};
    uint8_t z[5];
    rknpu_ref::add(false, a, b, o, Activation::None, 5, x, y, z);
    CHECK_EQ(z[0], 9);     // 2 + 2
    CHECK_EQ(z[1], 6);     // 0.5 -> 1
    CHECK_EQ(z[2], 4);     // -0.5 -> -1
    CHECK_EQ(z[3], 186);   // 122.5 + 58.75 = 181.25
    CHECK_EQ(z[4], 0);     // -5 - 5 = -10, clamped
    rknpu_ref::add(false, a, b, o, Activation::ReluN1To1, 5, x, y, z);
    CHECK_EQ(z[0], 6);     // clamped to 1.0
    CHECK_EQ(z[4], 4);     // clamped to -1.0
    // int8, same idea.
    const uint8_t xs[2] = {s8(-118), s8(127)}, ys[2] = {s8(-108), s8(-126)};
    rknpu_ref::add(true, {0.5f, -118}, {0.25f, -108}, {1.0f, -123}, Activation::None, 2, xs, ys, z);
    CHECK_EQ(int8_t(z[0]), -123);
    CHECK_EQ(int8_t(z[1]), -5);    // 122.5 - 4.5 = 118
}

static void test_concat()
{
    // [1,1,2,2] (0.25 / 0) and [1,1,2,1] (0.5 / 3) along channels into 0.5 / 3.
    const uint8_t a[4] = {1, 3, 0, 255};
    const uint8_t b[2] = {7, 9};
    const uint8_t *in[2] = {a, b};
    const int dims[2][4] = {{1, 1, 2, 2}, {1, 1, 2, 1}};
    const Quant q[2] = {{0.25f, 0}, {0.5f, 3}};
    uint8_t out[6];
    rknpu_ref::concat(false, 2, in, dims, q, 3, {0.5f, 3}, out);
    CHECK_EQ(out[0], 4);     // 0.25 -> 0.5 steps: 0.5 rounds away -> 1, + 3
    CHECK_EQ(out[1], 5);     // 1.5 -> 2
    CHECK_EQ(out[2], 7);     // copied
    CHECK_EQ(out[3], 3);
    CHECK_EQ(out[4], 131);   // 127.5 -> 128 + 3
    CHECK_EQ(out[5], 9);
    // Along H: whole rows of each input in turn; equal quantisation copies.
    const int dh[2][4] = {{1, 1, 2, 1}, {1, 1, 2, 1}};
    const Quant same[2] = {{0.5f, 3}, {0.5f, 3}};
    const uint8_t c[2] = {1, 2}, d[2] = {3, 4};
    const uint8_t *in2[2] = {c, d};
    rknpu_ref::concat(false, 2, in2, dh, same, 1, {0.5f, 3}, out);
    CHECK(out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
    // Requantising clamps.
    const uint8_t e[2] = {0, 255};
    const uint8_t *in3[1] = {e};
    const int de[1][4] = {{1, 1, 1, 2}};
    const Quant qe[1] = {{1.0f, 128}};
    rknpu_ref::concat(false, 1, in3, de, qe, 3, {0.25f, 10}, out);
    CHECK(out[0] == 0 && out[1] == 255);
}

static void test_softmax()
{
    // Equal inputs share the probability.
    const uint8_t eq[4] = {50, 50, 50, 50};
    uint8_t out[4];
    rknpu_ref::softmax(false, {0.1f, 0}, {1.f / 256, 0}, 1.0f, 1, 4, eq, out);
    for (uint8_t v : out)
        CHECK_EQ(v, 64);
    rknpu_ref::softmax(true, {0.1f, 0}, {1.f / 256, -128}, 1.0f, 1, 4, eq, out);
    for (uint8_t v : out)
        CHECK_EQ(int8_t(v), -64);
    // One dominant value takes everything (saturated at 255 / 127).
    const uint8_t dom[3] = {255, 0, 10};
    rknpu_ref::softmax(false, {1.0f, 0}, {1.f / 256, 0}, 1.0f, 1, 3, dom, out);
    CHECK(out[0] == 255 && out[1] == 0 && out[2] == 0);
    // Monotonic, close to the float result, rows independent.
    const uint8_t x[8] = {10, 20, 30, 40, 40, 30, 20, 10};
    uint8_t y[8];
    rknpu_ref::softmax(false, {0.05f, 0}, {1.f / 256, 0}, 1.0f, 2, 4, x, y);
    double sum = 0;
    for (int i = 0; i < 4; i++)
        sum += std::exp(0.05 * (x[i] - 40));
    for (int i = 0; i < 4; i++) {
        const double want = 256 * std::exp(0.05 * (x[i] - 40)) / sum;
        CHECK(std::fabs(y[i] - want) <= 1.0);
        CHECK_EQ(y[i], y[7 - i]);
    }
    CHECK(y[0] < y[1] && y[1] < y[2] && y[2] < y[3]);
    CHECK(rknpu_ref::softmax_supported({0.1f, 0}, 1.0f));
    CHECK(!rknpu_ref::softmax_supported({1e-9f, 0}, 1.0f));
}

// Fully connected requantises in double (TFLite's reference kernels):
// halves round away from zero.
static void test_fully_connected()
{
    Graph g;
    auto t = [&](const char *name, std::vector<int> shape, GType type, Quant q, std::vector<uint8_t> data = {}) {
        GTensor x;
        x.name = name;
        x.shape = shape;
        x.type = type;
        x.q = q;
        x.data = data;
        g.tensors.push_back(x);
        return int(g.tensors.size() - 1);
    };
    const int x = t("x", {1, 2}, GType::I8, {1.0f, 0});
    const int w = t("w", {3, 2}, GType::I8, {1.0f, 0}, {1, 2, s8(-1), s8(-2), 1, 0});
    const int y = t("y", {1, 3}, GType::I8, {2.0f, 0});
    GOp op;
    op.kind = GOpKind::FullyConnected;
    op.in = {x, w, -1};
    op.out = {y};
    g.ops = {op};
    g.inputs = {x};
    g.outputs = {y};
    std::vector<std::vector<uint8_t>> values;
    std::string err;
    CHECK_EQ(run_reference(g, {{1, 1}}, values, &err), 0);   // acc 3, -3, 1
    CHECK_EQ(int8_t(values[2][0]), 2);    // 1.5
    CHECK_EQ(int8_t(values[2][1]), -2);   // -1.5
    CHECK_EQ(int8_t(values[2][2]), 1);    // 0.5
}

static void test_checks()
{
    Graph g;
    GTensor a;
    a.name = "a";
    a.shape = {1, 4};
    a.q = {0.1f, 0};
    g.tensors = {a, a};
    GOp op;
    op.kind = GOpKind::Reshape;
    op.in = {0};
    op.out = {1};
    g.ops = {op};
    g.outputs = {1};
    std::string err;
    CHECK_EQ(check_graph(g, &err), -EINVAL);   // input never written
    g.inputs = {0};
    CHECK_EQ(check_graph(g, &err), 0);
    g.tensors[1].shape = {1, 5};
    CHECK_EQ(check_graph(g, &err), -EINVAL);
    g.tensors[1].shape = {2, 2};
    CHECK_EQ(check_graph(g, &err), 0);
    g.ops.push_back(op);                       // written twice
    CHECK_EQ(check_graph(g, &err), -EINVAL);
    g.ops.pop_back();
    g.tensors[1].type = GType::I8;
    CHECK_EQ(check_graph(g, &err), -ENOTSUP);
    g.tensors[1].type = GType::U8;
    g.tensors[0].q.zero_point = 300;
    CHECK_EQ(check_graph(g, &err), -EINVAL);
    g.tensors[0].q.zero_point = 0;
    g.ops[0].act = Activation::Relu;
    CHECK_EQ(check_graph(g, &err), -ENOTSUP);
    CHECK(!err.empty());
}

int main()
{
    test_loader();
    test_fuzz();
    test_avg_pool();
    test_max_pool();
    test_add();
    test_concat();
    test_softmax();
    test_fully_connected();
    test_checks();
    std::printf("rknpu-graph-unit: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
