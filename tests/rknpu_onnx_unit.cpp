// SPDX-License-Identifier: MIT
// Host tests of the ONNX reader: models built here with a small protobuf
// writer cover every decoded field, packed and unpacked repeated fields,
// raw_data and the typed fields for each data type, skipped fields of every
// wire type, and the canonical dump; malformed and unsupported files must be
// rejected, and truncated or corrupted files must never crash the reader.
#include "onnx_reader.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace rknpu::onnx;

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
#define CHECK_STR(a, b)                                                                          \
    do {                                                                                         \
        g_checks++;                                                                              \
        const std::string sa_ = (a), sb_ = (b);                                                  \
        if (sa_ != sb_) {                                                                        \
            g_fail++;                                                                            \
            std::fprintf(stderr, "%s:%d: %s ==\n%s\nexpected\n%s\n", __FILE__, __LINE__, #a, sa_.c_str(), \
                         sb_.c_str());                                                           \
        }                                                                                        \
    } while (0)

// ------------------------------------------------------------ protobuf writer

enum { VARINT = 0, I64 = 1, LEN = 2, I32 = 5 };

struct Pb {
    std::vector<uint8_t> b;

    Pb &raw_varint(uint64_t v)
    {
        while (v >= 0x80) {
            b.push_back(uint8_t(v | 0x80));
            v >>= 7;
        }
        b.push_back(uint8_t(v));
        return *this;
    }
    Pb &le(uint64_t v, int size)
    {
        for (int i = 0; i < size; i++)
            b.push_back(uint8_t(v >> (8 * i)));
        return *this;
    }
    Pb &tag(uint32_t field, uint32_t wire) { return raw_varint(uint64_t(field) << 3 | wire); }
    // int32 / int64 / enum fields: negative values as 10-byte two's complement.
    Pb &v(uint32_t field, int64_t x) { return tag(field, VARINT).raw_varint(uint64_t(x)); }
    Pb &fx32(uint32_t field, uint32_t x) { return tag(field, I32).le(x, 4); }
    Pb &fx64(uint32_t field, uint64_t x) { return tag(field, I64).le(x, 8); }
    Pb &f(uint32_t field, float x)
    {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return fx32(field, u);
    }
    Pb &bytes(uint32_t field, const std::vector<uint8_t> &x)
    {
        tag(field, LEN).raw_varint(x.size());
        b.insert(b.end(), x.begin(), x.end());
        return *this;
    }
    Pb &s(uint32_t field, const std::string &x)
    {
        return bytes(field, std::vector<uint8_t>(x.begin(), x.end()));
    }
    Pb &m(uint32_t field, const Pb &msg) { return bytes(field, msg.b); }
    Pb &packed(uint32_t field, const std::vector<uint64_t> &xs)
    {
        Pb p;
        for (uint64_t x : xs)
            p.raw_varint(x);
        return m(field, p);
    }
    Pb &packed_fixed(uint32_t field, const std::vector<uint64_t> &xs, int size)
    {
        Pb p;
        for (uint64_t x : xs)
            p.le(x, size);
        return m(field, p);
    }
    // A field of every wire type the reader must skip, under one number.
    Pb &unknown(uint32_t field)
    {
        v(field, -3);
        fx64(field, 0x0123456789abcdefull);
        s(field, "skipped");
        Pb nested;
        nested.v(1, 1).s(2, "x");
        m(field, nested);
        return fx32(field, 0xdeadbeef);
    }
};

static uint32_t fbits(float x)
{
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

static uint64_t dbits(double x)
{
    uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}

static std::vector<uint8_t> le_bytes(const std::vector<uint64_t> &vals, size_t es)
{
    std::vector<uint8_t> out;
    for (uint64_t v : vals)
        for (size_t i = 0; i < es; i++)
            out.push_back(uint8_t(v >> (8 * i)));
    return out;
}

static std::vector<uint64_t> u64s(const std::vector<int64_t> &dims)
{
    return std::vector<uint64_t>(dims.begin(), dims.end());
}

static Pb dim_value(int64_t d) { return Pb().v(1, d); }
static Pb dim_param(const std::string &p) { return Pb().s(2, p); }

// ValueInfoProto with a tensor type; dims built by the caller.
static Pb value_info(const std::string &name, int32_t elem, const std::vector<Pb> *dims)
{
    Pb tt;
    tt.v(1, elem);
    if (dims) {
        Pb shape;
        for (const Pb &d : *dims)
            shape.m(1, d);
        tt.m(2, shape);
    }
    return Pb().s(1, name).m(2, Pb().m(1, tt));
}

static Pb raw_tensor(const std::string &name, int32_t dt, const std::vector<int64_t> &dims,
                     const std::vector<uint8_t> &raw)
{
    return Pb().packed(1, u64s(dims)).v(2, dt).s(8, name).bytes(9, raw);
}

static Pb opset(const std::string &domain, int64_t version)
{
    Pb o;
    if (!domain.empty())
        o.s(1, domain);
    return o.v(2, version);
}

// A model around one graph; ir_version 8, opset 13.
static std::vector<uint8_t> model_of(const Pb &graph)
{
    return Pb().v(1, 8).m(7, graph).m(8, opset("", 13)).b;
}

static int parse(const std::vector<uint8_t> &b, Model &m, std::string *err = nullptr)
{
    return load(b.data(), b.size(), m, err);
}

static int parse(const std::vector<uint8_t> &b, std::string *err = nullptr)
{
    Model m;
    return load(b.data(), b.size(), m, err);
}

// ------------------------------------------------------------ data types

struct TypeCase {
    int32_t dt;
    uint32_t field;   // typed field
    int wire;         // VARINT, I32 or I64
    std::vector<uint64_t> vals;
};

static std::vector<TypeCase> type_cases()
{
    const uint64_t m1 = ~0ull;   // -1 sign-extended, as protobuf writes negative int32/int64
    return {
        {FLOAT, 4, I32,
         {fbits(1.5f), fbits(-0.0f), fbits(INFINITY), fbits(3e-38f), fbits(-2.f), fbits(0.1f)}},
        {UINT8, 5, VARINT, {0, 1, 255, 128, 0x1ff, 7}},   // 0x1ff narrows to 0xff
        {INT8, 5, VARINT, {uint64_t(int64_t(-128)), m1, 0, 1, 127, 5}},
        {UINT16, 5, VARINT, {0, 1, 65535, 300, 0x8000, 3}},
        {INT16, 5, VARINT, {uint64_t(int64_t(-32768)), m1, 0, 1, 32767, 1000}},
        {INT32, 5, VARINT, {uint64_t(int64_t(INT32_MIN)), m1, 0, 1, uint64_t(INT32_MAX), 77}},
        {INT64, 7, VARINT, {uint64_t(INT64_MIN), m1, 0, 1, uint64_t(INT64_MAX), 1ull << 40}},
        {BOOL, 5, VARINT, {0, 1, 1, 0, 1, 0}},
        {FLOAT16, 5, VARINT, {0x3c00, 0xbc00, 0x7c00, 0x0001, 0x8000, 0x3555}},
        {DOUBLE, 10, I64, {dbits(0.1), dbits(-1e300), dbits(0), dbits(-0.0), dbits(1.0 / 3), dbits(2)}},
        {UINT32, 11, VARINT, {0, 1, 0xffffffff, 0x80000000, 12345, 6}},
        {UINT64, 11, VARINT, {0, 1, ~0ull, 1ull << 63, 12345, 6}},
    };
}

// The typed form of a case: packed in one field, or one field per element.
static Pb typed_tensor(const std::string &name, const TypeCase &c, bool packed)
{
    Pb t;
    t.s(8, name);
    if (packed) {
        if (c.wire == VARINT)
            t.packed(c.field, c.vals);
        else
            t.packed_fixed(c.field, c.vals, c.wire == I32 ? 4 : 8);
    } else {
        for (uint64_t x : c.vals) {
            if (c.wire == VARINT)
                t.v(c.field, int64_t(x));
            else if (c.wire == I32)
                t.fx32(c.field, uint32_t(x));
            else
                t.fx64(c.field, x);
        }
    }
    // Data type and unpacked dims after the data: any field order is valid.
    t.v(2, c.dt).v(1, 2).v(1, 3);
    return t;
}

// ------------------------------------------------------------ full model

struct Built {
    std::vector<uint8_t> file;
    std::vector<size_t> boundaries;   // offsets where a valid model ends
};

static Pb sub_graph()
{
    Pb n;
    n.s(1, "a").s(2, "b").s(4, "Identity");
    return Pb().m(1, n).s(2, "then");
}

static Built full_model()
{
    Pb g;
    g.s(2, "main").s(10, "graph doc").unknown(99);
    // Inputs: symbolic and unknown dims, no shape, a scalar, a sequence.
    std::vector<Pb> xd = {dim_value(1), dim_value(3), dim_param("H"), Pb(), dim_value(-5)};
    xd[1].s(3, "channel");   // denotation, skipped
    g.m(11, value_info("x", FLOAT, &xd));
    g.m(11, value_info("noshape", INT8, nullptr));
    std::vector<Pb> none;
    g.m(11, value_info("scalar", INT64, &none));
    Pb seq;
    seq.s(1, "seq").m(2, Pb().m(4, Pb().m(1, Pb().m(1, Pb().v(1, FLOAT)))));
    g.m(11, seq);
    Pb unknown_vi = value_info("odd", UINT8, &none);
    unknown_vi.unknown(77).s(3, "doc");
    g.m(11, unknown_vi);
    std::vector<Pb> yd = {dim_value(1), dim_value(10)};
    g.m(12, value_info("y", INT16, &yd));
    std::vector<Pb> md = {dim_param("N"), dim_value(0)};
    g.m(13, value_info("mid", FLOAT16, &md));
    g.m(14, Pb().s(1, "w_FLOAT_raw"));   // quantization_annotation, skipped
    g.m(16, Pb().s(1, "k").s(2, "v"));   // metadata_props, skipped

    // Initializers: each data type as raw_data, packed and unpacked fields.
    for (const TypeCase &c : type_cases()) {
        const std::string base = "w" + std::to_string(c.dt);
        g.m(5, raw_tensor(base + "_raw", c.dt, {2, 3}, le_bytes(c.vals, element_size(c.dt))));
        g.m(5, typed_tensor(base + "_packed", c, true));
        g.m(5, typed_tensor(base + "_unpacked", c, false));
    }
    Pb str;
    str.v(1, 2).v(2, STRING).s(6, "a").s(6, "bc").s(8, "names");
    g.m(5, str);
    Pb empty;   // zero elements, no data field at all (as Resize's empty roi)
    empty.v(1, 0).v(2, FLOAT).s(8, "empty");
    g.m(5, empty);
    Pb scalar = raw_tensor("scalar_i32", INT32, {}, le_bytes({uint64_t(int64_t(-2))}, 4));
    scalar.s(12, "doc").v(14, 0).unknown(98);   // data_location DEFAULT and skipped fields
    g.m(5, scalar);

    // Conv: omitted optional input, packed and unpacked ints, all scalars.
    Pb conv;
    conv.s(1, "x").s(1, "w1_raw").s(1, "").s(2, "y").s(3, "conv0").s(4, "Conv").s(6, "node doc");
    conv.m(5, Pb().s(1, "kernel_shape").v(20, ATTR_INTS).packed(8, {3, 3}));
    conv.m(5, Pb().s(1, "strides").v(20, ATTR_INTS).v(8, 1).v(8, 2));
    conv.m(5, Pb().v(20, ATTR_INTS).s(1, "pads").packed(8, {0, uint64_t(int64_t(-1)), 1ull << 40}));
    conv.m(5, Pb().s(1, "group").v(20, ATTR_INT).v(3, -7).s(13, "attr doc").unknown(30));
    conv.m(5, Pb().s(1, "alpha").v(20, ATTR_FLOAT).f(2, 0.25f));
    conv.m(5, Pb().s(1, "auto_pad").v(20, ATTR_STRING).s(4, "NOTSET"));
    conv.unknown(50).s(8, "overload");
    g.m(1, conv);

    // Constant nodes with tensor and list values.
    Pb k1;
    k1.s(2, "k1").s(3, "k1").s(4, "Constant");
    const Pb kt1 = raw_tensor("", FLOAT, {2}, le_bytes({fbits(1), fbits(-1)}, 4));
    k1.m(5, Pb().s(1, "value").v(20, ATTR_TENSOR).m(5, kt1));
    g.m(1, k1);
    Pb k2;
    k2.s(2, "k2").s(3, "k2").s(4, "Constant");
    TypeCase i64 = type_cases()[6];
    k2.m(5, Pb().s(1, "value").v(20, ATTR_TENSOR).m(5, typed_tensor("kt", i64, true)));
    g.m(1, k2);
    Pb k3;
    k3.s(2, "k3").s(3, "k3").s(4, "Constant");
    k3.m(5, Pb().s(1, "value_floats").v(20, ATTR_FLOATS).packed_fixed(7, {fbits(0.5f), fbits(-3)}, 4));
    g.m(1, k3);
    Pb k4;
    k4.s(2, "k4").s(3, "k4").s(4, "Constant");
    k4.m(5, Pb().s(1, "value_floats").v(20, ATTR_FLOATS).f(7, 1.25f).f(7, 2.5f).f(7, -0.f));
    g.m(1, k4);

    // Lists of strings and tensors; subgraphs and sparse values are skipped.
    Pb misc;
    misc.s(1, "y").s(1, "").s(2, "z").s(2, "").s(4, "Custom").s(7, "com.example");
    misc.m(5, Pb().s(1, "names").v(20, ATTR_STRINGS).s(9, "a").s(9, "").s(9, "c\"d"));
    Pb ts;
    ts.s(1, "tensors").v(20, ATTR_TENSORS);
    ts.m(10, raw_tensor("t0", UINT8, {3}, {1, 2, 3}));
    ts.m(10, typed_tensor("t1", type_cases()[4], false));
    misc.m(5, ts);
    misc.m(5, Pb().s(1, "then_branch").v(20, ATTR_GRAPH).m(6, sub_graph()));
    misc.m(5, Pb().s(1, "branches").v(20, ATTR_GRAPHS).m(11, sub_graph()).m(11, sub_graph()));
    const Pb sparse = Pb().m(1, raw_tensor("v", FLOAT, {1}, {0, 0, 0, 0}));
    misc.m(5, Pb().s(1, "sparse").v(20, ATTR_SPARSE_TENSOR).m(22, sparse));
    misc.m(5, Pb().s(1, "ref").v(20, ATTR_FLOAT).s(21, "parent_attr"));
    g.m(1, misc);

    Pb q;
    q.s(1, "z").s(1, "w1_raw").s(2, "zq").s(3, "q").s(4, "QuantizeLinear").s(7, "com.microsoft");
    q.m(5, Pb().s(1, "axis").v(20, ATTR_INT).v(3, 1));
    g.m(1, q);

    Built out;
    Pb mp;
    mp.v(1, 8).s(2, "producer").s(3, "1.0").s(4, "org.test").v(5, 3).s(6, "model doc");
    mp.m(7, g);
    out.boundaries.push_back(mp.b.size());
    mp.m(8, opset("", 13));
    out.boundaries.push_back(mp.b.size());
    mp.m(8, opset("com.microsoft", 1));
    out.boundaries.push_back(mp.b.size());
    mp.m(8, opset("ai.onnx.ml", 3));
    out.boundaries.push_back(mp.b.size());
    mp.m(14, Pb().s(1, "key").s(2, "value"));   // metadata_props
    out.boundaries.push_back(mp.b.size());
    mp.m(20, Pb().m(1, sub_graph()));           // training_info
    out.boundaries.push_back(mp.b.size());
    mp.m(25, Pb().s(1, "fn").m(7, Pb().s(4, "Relu")));   // functions
    out.boundaries.push_back(mp.b.size());
    // Unknown fields of each wire type; every one ends a valid model.
    mp.v(1000, -3);
    out.boundaries.push_back(mp.b.size());
    mp.fx64(1000, 1);
    out.boundaries.push_back(mp.b.size());
    mp.s(1000, "skipped");
    out.boundaries.push_back(mp.b.size());
    mp.fx32(1000, 2);
    out.boundaries.push_back(mp.b.size());
    out.file = mp.b;
    return out;
}

static const Node *find_node(const Model &m, const std::string &name)
{
    for (const Node &n : m.nodes)
        if (n.name == name)
            return &n;
    return nullptr;
}

static void test_full_model()
{
    const Built b = full_model();
    Model m;
    std::string err;
    CHECK_EQ(parse(b.file, m, &err), 0);
    if (!err.empty())
        std::fprintf(stderr, "%s\n", err.c_str());
    CHECK_EQ(m.ir_version, 8);
    CHECK_EQ(m.opsets.size(), 3);
    CHECK_EQ(m.opset(), 13);
    CHECK_EQ(m.opset("ai.onnx"), 13);
    CHECK_EQ(m.opset("com.microsoft"), 1);
    CHECK_EQ(m.opset("ai.onnx.ml"), 3);
    CHECK_EQ(m.opset("com.example"), 0);
    CHECK_STR(m.graph_name, "main");

    CHECK_EQ(m.inputs.size(), 5);
    if (m.inputs.size() == 5) {
        const ValueInfo &x = m.inputs[0];
        CHECK_STR(x.name, "x");
        CHECK_EQ(x.elem_type, FLOAT);
        CHECK(x.has_shape);
        CHECK(x.dims == std::vector<int64_t>({1, 3, -1, -1, -1}));
        CHECK(!m.inputs[1].has_shape && m.inputs[1].dims.empty() && m.inputs[1].elem_type == INT8);
        CHECK(m.inputs[2].has_shape && m.inputs[2].dims.empty() && m.inputs[2].elem_type == INT64);
        CHECK(m.inputs[3].name == "seq" && m.inputs[3].elem_type == 0 && !m.inputs[3].has_shape);
        CHECK(m.inputs[4].name == "odd" && m.inputs[4].elem_type == UINT8 && m.inputs[4].has_shape);
    }
    CHECK_EQ(m.outputs.size(), 1);
    if (m.outputs.size() == 1)
        CHECK(m.outputs[0].name == "y" && m.outputs[0].elem_type == INT16 &&
              m.outputs[0].dims == std::vector<int64_t>({1, 10}));
    CHECK_EQ(m.value_info.size(), 1);
    if (m.value_info.size() == 1)
        CHECK(m.value_info[0].dims == std::vector<int64_t>({-1, 0}));

    // Every data type decodes to the same bytes from each encoding.
    const std::vector<TypeCase> cases = type_cases();
    CHECK_EQ(m.initializers.size(), cases.size() * 3 + 3);
    for (const TypeCase &c : cases) {
        const std::vector<uint8_t> want = le_bytes(c.vals, element_size(c.dt));
        CHECK_EQ(want.size(), 6 * element_size(c.dt));
        for (const char *form : {"_raw", "_packed", "_unpacked"}) {
            const Tensor *t = m.initializer("w" + std::to_string(c.dt) + form);
            CHECK(t != nullptr);
            if (!t)
                continue;
            CHECK_EQ(t->data_type, c.dt);
            CHECK(t->dims == std::vector<int64_t>({2, 3}));
            CHECK_EQ(t->elements(), 6);
            if (t->raw != want)
                std::fprintf(stderr, "data type %d%s decoded wrong\n", c.dt, form);
            CHECK(t->raw == want);
        }
    }
    const Tensor *u8 = m.initializer("w2_packed");
    CHECK(u8 && u8->raw[4] == 0xff);
    const Tensor *names = m.initializer("names");
    CHECK(names && names->data_type == STRING && names->raw.empty() && names->elements() == 2);
    const Tensor *empty = m.initializer("empty");
    CHECK(empty && empty->raw.empty() && empty->elements() == 0);
    const Tensor *scalar = m.initializer("scalar_i32");
    CHECK(scalar && scalar->dims.empty() && scalar->elements() == 1 &&
          scalar->raw == std::vector<uint8_t>({0xfe, 0xff, 0xff, 0xff}));
    CHECK(m.initializer("nothing") == nullptr);

    // Nodes keep file order; the subgraphs add none.
    CHECK_EQ(m.nodes.size(), 7);
    const Node *conv = find_node(m, "conv0");
    CHECK(conv != nullptr);
    if (conv) {
        CHECK_STR(conv->op_type, "Conv");
        CHECK_STR(conv->domain, "");
        CHECK(conv->input == std::vector<std::string>({"x", "w1_raw", ""}));
        CHECK(conv->output == std::vector<std::string>({"y"}));
        CHECK_EQ(conv->attrs.size(), 6);
        const Attribute *a = conv->attr("kernel_shape");
        CHECK(a && a->type == ATTR_INTS && a->ints == std::vector<int64_t>({3, 3}));
        a = conv->attr("strides");
        CHECK(a && a->ints == std::vector<int64_t>({1, 2}));
        a = conv->attr("pads");
        CHECK(a && a->ints == std::vector<int64_t>({0, -1, 1ll << 40}));
        a = conv->attr("group");
        CHECK(a && a->type == ATTR_INT && a->i == -7);
        a = conv->attr("alpha");
        CHECK(a && a->type == ATTR_FLOAT && a->f == 0.25f);
        a = conv->attr("auto_pad");
        CHECK(a && a->type == ATTR_STRING && a->s == "NOTSET");
        CHECK(conv->attr("dilations") == nullptr);
    }
    const Node *k1 = find_node(m, "k1"), *k2 = find_node(m, "k2");
    const Node *k3 = find_node(m, "k3"), *k4 = find_node(m, "k4");
    CHECK(k1 && k2 && k3 && k4);
    if (k1 && k2 && k3 && k4) {
        CHECK(k1->input.empty() && k1->output.size() == 1 && k1->output[0] == "k1");
        const Attribute *a = k1->attr("value");
        CHECK(a && a->type == ATTR_TENSOR && a->has_t && a->t.data_type == FLOAT &&
              a->t.raw == le_bytes({fbits(1), fbits(-1)}, 4));
        a = k2->attr("value");
        CHECK(a && a->has_t && a->t.name == "kt" && a->t.raw == le_bytes(type_cases()[6].vals, 8));
        a = k3->attr("value_floats");
        CHECK(a && a->floats == std::vector<float>({0.5f, -3.f}));
        a = k4->attr("value_floats");
        CHECK(a && a->floats.size() == 3 && a->floats[1] == 2.5f && std::signbit(a->floats[2]));
    }
    const Node *misc = m.nodes.size() == 7 ? &m.nodes[5] : nullptr;
    CHECK(misc != nullptr);
    if (misc) {
        CHECK(misc->op_type == "Custom" && misc->domain == "com.example" && misc->name.empty());
        CHECK(misc->input == std::vector<std::string>({"y", ""}));
        CHECK(misc->output == std::vector<std::string>({"z", ""}));
        const Attribute *a = misc->attr("names");
        CHECK(a && a->strings == std::vector<std::string>({"a", "", "c\"d"}));
        a = misc->attr("tensors");
        CHECK(a && a->type == ATTR_TENSORS && a->tensors.size() == 2);
        if (a && a->tensors.size() == 2) {
            CHECK(a->tensors[0].name == "t0" && a->tensors[0].raw == std::vector<uint8_t>({1, 2, 3}));
            CHECK(a->tensors[1].data_type == INT16 && a->tensors[1].raw == le_bytes(type_cases()[4].vals, 2));
        }
        a = misc->attr("then_branch");
        CHECK(a && a->type == ATTR_GRAPH && !a->has_t);
        a = misc->attr("branches");
        CHECK(a && a->type == ATTR_GRAPHS);
        a = misc->attr("sparse");
        CHECK(a && a->type == ATTR_SPARSE_TENSOR && !a->has_t);
        a = misc->attr("ref");
        CHECK(a && a->type == ATTR_FLOAT && a->f == 0);
    }
    const Node *q = find_node(m, "q");
    CHECK(q && q->domain == "com.microsoft" && q->attr("axis") && q->attr("axis")->i == 1);

    // Same text from the same model; different model, different text.
    Model again;
    CHECK_EQ(parse(b.file, again), 0);
    CHECK_STR(dump(again), dump(m));
}

// ------------------------------------------------------------ dump

static std::string hash_hex(const std::vector<uint8_t> &b)
{
    char s[24];
    std::snprintf(s, sizeof(s), "%016llx", (unsigned long long)fnv1a64(b.data(), b.size()));
    return s;
}

static void test_dump()
{
    // FNV-1a 64 reference values.
    CHECK(fnv1a64(nullptr, 0) == 0xcbf29ce484222325ull);
    const uint8_t a = 'a';
    CHECK(fnv1a64(&a, 1) == 0xaf63dc4c8601ec8cull);
    const std::string foobar = "foobar";
    CHECK(fnv1a64(reinterpret_cast<const uint8_t *>(foobar.data()), 6) == 0x85944171f73967e8ull);

    Pb g;
    g.s(2, "tiny");
    std::vector<Pb> xd = {dim_value(1), dim_param("N"), dim_value(4)};
    g.m(11, value_info("x", FLOAT, &xd));
    g.m(11, value_info("s", 0, nullptr));
    std::vector<Pb> none;
    g.m(12, value_info("y", INT8, &none));
    const std::vector<uint8_t> w = {0x80, 0x7f};
    g.m(5, raw_tensor("w", INT8, {2}, w));
    Pb c;
    c.s(2, "k").s(3, "c").s(4, "Constant");
    const std::vector<uint8_t> kv = le_bytes({fbits(0.5f)}, 4);
    c.m(5, Pb().s(1, "value").v(20, ATTR_TENSOR).m(5, raw_tensor("", FLOAT, {}, kv)));
    g.m(1, c);
    Pb n;
    n.s(1, "x").s(1, "k").s(1, "").s(2, "y").s(3, std::string("q\"\\\x01\xff", 5)).s(4, "QuantizeLinear");
    n.s(7, "com.microsoft");
    n.m(5, Pb().s(1, "axis").v(20, ATTR_INT).v(3, -1));
    n.m(5, Pb().s(1, "f").v(20, ATTR_FLOAT).f(2, 0.1f));
    n.m(5, Pb().s(1, "fs").v(20, ATTR_FLOATS).packed_fixed(7, {fbits(1), fbits(-2.5f), fbits(1e-20f)}, 4));
    n.m(5, Pb().s(1, "is").v(20, ATTR_INTS).packed(7, {}).packed(8, {1, uint64_t(int64_t(-2))}));
    n.m(5, Pb().s(1, "str").v(20, ATTR_STRING).s(4, "a b"));
    n.m(5, Pb().s(1, "ss").v(20, ATTR_STRINGS).s(9, "").s(9, "\n"));
    n.m(5, Pb().s(1, "ts").v(20, ATTR_TENSORS).m(10, raw_tensor("a", UINT8, {1}, {9}))
               .m(10, raw_tensor("b", UINT8, {0}, {})));
    n.m(5, Pb().s(1, "g").v(20, ATTR_GRAPH).m(6, sub_graph()));
    n.m(5, Pb().s(1, "none"));
    g.m(1, n);
    std::vector<uint8_t> file = Pb().v(1, 7).m(7, g).m(8, opset("", 13)).m(8, opset("com.microsoft", 1)).b;
    Model m;
    CHECK_EQ(parse(file, m), 0);
    const std::string want = "ir_version 7\n"
                             "opset \"\" 13\n"
                             "opset \"com.microsoft\" 1\n"
                             "graph \"tiny\"\n"
                             "input \"x\" 1 [1,-1,4]\n"
                             "input \"s\" 0 ?\n"
                             "output \"y\" 3 []\n"
                             "initializer \"w\" 3 [2] 2 " + hash_hex(w) + "\n"
                             "node \"Constant\" \"\" \"c\" in [] out [\"k\"]\n"
                             "attr \"value\" 4 t \"\" 1 [] 1 " + hash_hex(kv) + "\n"
                             "node \"QuantizeLinear\" \"com.microsoft\" \"q\\\"\\\\\\x01\\xff\" "
                             "in [\"x\",\"k\",\"\"] out [\"y\"]\n"
                             "attr \"axis\" 2 i -1\n"
                             "attr \"f\" 1 f 0.100000001\n"
                             "attr \"fs\" 6 floats [1,-2.5,9.99999968e-21]\n"
                             "attr \"is\" 7 ints [1,-2]\n"
                             "attr \"str\" 3 s \"a b\"\n"
                             "attr \"ss\" 8 strings [\"\",\"\\x0a\"]\n"
                             "attr \"ts\" 9 tensors [\"a\" 2 [1] 1 " + hash_hex({9}) + "; \"b\" 2 [0] 0 " +
                             hash_hex({}) + "]\n"
                             "attr \"g\" 5\n"
                             "attr \"none\" 0\n";
    CHECK_STR(dump(m), want);
}

// ------------------------------------------------------------ errors

struct BadCase {
    const char *what;
    std::vector<uint8_t> file;
    int rc;
};

static std::vector<uint8_t> with_init(const Pb &tensor) { return model_of(Pb().m(5, tensor)); }

static std::vector<uint8_t> bytes_of(std::initializer_list<int> v)
{
    std::vector<uint8_t> b;
    for (int x : v)
        b.push_back(uint8_t(x));
    return b;
}

static void test_errors()
{
    const std::vector<uint8_t> f6 = le_bytes({fbits(1), fbits(2), fbits(3), fbits(4), fbits(5), fbits(6)}, 4);
    const std::vector<uint8_t> f5(f6.begin(), f6.end() - 4);
    std::vector<uint8_t> long_varint = {0x08};
    for (int i = 0; i < 10; i++)
        long_varint.push_back(0x80);
    long_varint.push_back(0x01);
    std::vector<uint8_t> overflow_varint = {0x08};
    for (int i = 0; i < 9; i++)
        overflow_varint.push_back(0xff);
    overflow_varint.push_back(0x02);
    Pb big_tag;
    big_tag.raw_varint(1ull << 35).raw_varint(0);
    // A node whose length runs past its graph but not past the file.
    Pb inner;
    inner.tag(1, LEN).raw_varint(50).s(4, "Relu");
    Pb graph_then_pad = Pb().m(7, inner);
    graph_then_pad.unknown(100).unknown(101).unknown(102);

    const std::vector<BadCase> cases = {
        {"empty file", {}, -EINVAL},
        {"no graph", Pb().v(1, 8).m(8, opset("", 13)).b, -EINVAL},
        {"truncated varint", bytes_of({0x08, 0x80}), -EINVAL},
        {"truncated tag", bytes_of({0x80}), -EINVAL},
        {"11-byte varint", long_varint, -EINVAL},
        {"varint past 64 bits", overflow_varint, -EINVAL},
        {"field number 0", bytes_of({0x00, 0x00}), -EINVAL},
        {"field number 0 LEN", bytes_of({0x02, 0x00}), -EINVAL},
        {"field number too large", big_tag.b, -EINVAL},
        {"length past the end", bytes_of({0x3a, 0x05, 0x12, 0x01}), -EINVAL},
        {"nested length past its message", graph_then_pad.b, -EINVAL},
        {"start group", Pb().tag(100, 3).m(7, Pb()).b, -EINVAL},
        {"end group", Pb().m(7, Pb()).tag(100, 4).b, -EINVAL},
        {"wire type 6", Pb().m(7, Pb()).tag(100, 6).b, -EINVAL},
        {"wire type 7", Pb().m(7, Pb()).tag(100, 7).b, -EINVAL},
        {"truncated fixed32", bytes_of({0x3a, 0x00, 0x15, 1, 2, 3}), -EINVAL},
        {"truncated fixed64", bytes_of({0x3a, 0x00, 0x11, 1, 2, 3, 4, 5, 6, 7}), -EINVAL},
        {"ir_version as fixed32", Pb().fx32(1, 8).m(7, Pb()).b, -EINVAL},
        {"graph as varint", Pb().v(7, 1).b, -EINVAL},
        {"node name as varint", model_of(Pb().m(1, Pb().v(3, 1))), -EINVAL},
        {"attribute f as varint", model_of(Pb().m(1, Pb().m(5, Pb().s(1, "a").v(2, 1)))), -EINVAL},
        {"packed floats, partial element",
         model_of(Pb().m(1, Pb().m(5, Pb().s(1, "a").bytes(7, {0, 0, 0x80, 0x3f, 0, 0})))), -EINVAL},
        {"packed doubles, partial element", with_init(Pb().v(1, 1).v(2, DOUBLE).bytes(10, {1, 2, 3, 4})),
         -EINVAL},
        {"packed varints, truncated", with_init(Pb().bytes(1, {0x80}).v(2, FLOAT)), -EINVAL},
        {"negative dim", with_init(raw_tensor("t", FLOAT, {-1}, {})), -EINVAL},
        {"dims overflow", with_init(raw_tensor("t", FLOAT, {1ll << 40, 1ll << 40}, {})), -EINVAL},
        {"bytes overflow", with_init(raw_tensor("t", DOUBLE, {1ll << 62}, {})), -EINVAL},
        {"raw_data short", with_init(raw_tensor("t", FLOAT, {2, 3}, f5)), -EINVAL},
        {"raw_data long", with_init(raw_tensor("t", FLOAT, {5}, f6)), -EINVAL},
        {"raw_data for int16 odd", with_init(raw_tensor("t", INT16, {2}, {1, 2, 3})), -EINVAL},
        {"typed count short", with_init(Pb().v(1, 4).v(2, FLOAT).packed_fixed(4, {1, 2, 3}, 4)), -EINVAL},
        {"typed count long", with_init(Pb().v(1, 2).v(2, INT64).packed(7, {1, 2, 3})), -EINVAL},
        {"no data", with_init(Pb().v(1, 2).v(2, FLOAT).s(8, "t")), -EINVAL},
        {"scalar without data", with_init(Pb().v(2, INT8).s(8, "t")), -EINVAL},
        {"raw and typed", with_init(raw_tensor("t", FLOAT, {1}, {0, 0, 0, 0}).fx32(4, 0)), -EINVAL},
        {"int64_data in float", with_init(raw_tensor("t", FLOAT, {1}, {0, 0, 0, 0}).v(7, 1)), -EINVAL},
        {"float_data in int8", with_init(Pb().v(1, 1).v(2, INT8).fx32(4, 0)), -EINVAL},
        {"int32_data in uint32", with_init(Pb().v(1, 1).v(2, UINT32).v(5, 1)), -EINVAL},
        {"uint64_data in int64", with_init(Pb().v(1, 1).v(2, INT64).v(11, 1)), -EINVAL},
        {"double_data in float", with_init(Pb().v(1, 1).v(2, FLOAT).fx64(10, 0)), -EINVAL},
        {"string_data in uint8", with_init(raw_tensor("t", UINT8, {1}, {0}).s(6, "a")), -EINVAL},
        {"string with raw_data", with_init(Pb().v(1, 1).v(2, STRING).s(6, "a").bytes(9, {0})), -EINVAL},
        {"string count", with_init(Pb().v(1, 2).v(2, STRING).s(6, "a")), -EINVAL},
        {"no data type", with_init(Pb().v(1, 1).bytes(9, {0, 0, 0, 0})), -EINVAL},
        {"bad tensor in Constant",
         model_of(Pb().m(1, Pb().m(5, Pb().s(1, "value").m(5, raw_tensor("", FLOAT, {2}, {0}))))), -EINVAL},
        {"bad tensor in tensors",
         model_of(Pb().m(1, Pb().m(5, Pb().s(1, "v").m(10, raw_tensor("", INT32, {1}, {0}))))), -EINVAL},
        {"complex64", with_init(raw_tensor("t", 14, {1}, {0, 0, 0, 0, 0, 0, 0, 0})), -ENOTSUP},
        {"bfloat16", with_init(raw_tensor("t", 16, {1}, {0, 0})), -ENOTSUP},
        {"int4", with_init(raw_tensor("t", 22, {2}, {0})), -ENOTSUP},
        {"external data location", with_init(raw_tensor("t", FLOAT, {1}, {}).v(14, 1)), -ENOTSUP},
        {"external data entries",
         with_init(Pb().v(1, 1).v(2, FLOAT).s(8, "t").m(13, Pb().s(1, "location").s(2, "w.bin"))), -ENOTSUP},
        {"external in Constant",
         model_of(Pb().m(1, Pb().m(5, Pb().s(1, "value").m(5, Pb().v(2, FLOAT).v(14, 1))))), -ENOTSUP},
        {"segment", with_init(raw_tensor("t", FLOAT, {1}, {0, 0, 0, 0}).m(3, Pb().v(1, 0).v(2, 1))),
         -ENOTSUP},
        {"sparse initializer", model_of(Pb().m(15, Pb().m(1, raw_tensor("v", FLOAT, {1}, {0, 0, 0, 0})))),
         -ENOTSUP},
    };
    for (const BadCase &c : cases) {
        Model m;
        m.graph_name = "stale";
        std::string err;
        const int rc = parse(c.file, m, &err);
        if (rc != c.rc)
            std::fprintf(stderr, "%s: rc %d, expected %d (%s)\n", c.what, rc, c.rc, err.c_str());
        CHECK_EQ(rc, c.rc);
        const char *prefix = c.rc == -EINVAL ? "malformed ONNX: " : "unsupported ONNX: ";
        CHECK(err.compare(0, std::strlen(prefix), prefix) == 0);
        CHECK(err.find(" at offset ") != std::string::npos);
        CHECK(m.graph_name.empty() && m.nodes.empty() && m.initializers.empty());   // reset on error
        CHECK_EQ(parse(c.file, nullptr), c.rc);                                      // err optional
    }

    // Accepted edge cases.
    std::vector<uint8_t> max_varint = {0x08};
    for (int i = 0; i < 9; i++)
        max_varint.push_back(0xff);
    max_varint.push_back(0x01);
    Pb mv;
    mv.b = max_varint;
    mv.m(7, Pb());
    Model m;
    CHECK_EQ(parse(mv.b, m), 0);
    CHECK_EQ(m.ir_version, -1);
    CHECK_EQ(parse(with_init(raw_tensor("t", FLOAT, {1ll << 40, 1ll << 40, 0}, {})), m), 0);
    CHECK_EQ(m.initializers.size(), 1);
    CHECK_EQ(parse(with_init(raw_tensor("t", FLOAT, {1}, {0, 0, 0, 0}).v(14, 0)), m), 0);
    // Repeated scalars in a message: last wins; repeated messages merge.
    CHECK_EQ(parse(Pb().v(1, 3).v(1, 9).m(7, Pb().s(2, "a")).m(7, Pb().m(1, Pb().s(4, "Relu"))).b, m), 0);
    CHECK(m.ir_version == 9 && m.graph_name == "a" && m.nodes.size() == 1);

    std::string err;
    CHECK_EQ(load_file("/nonexistent/model.onnx", m, &err), -ENOENT);
    CHECK(!err.empty());
    CHECK_EQ(load_file("/dev/null", m, &err), -EINVAL);   // empty: no graph
}

// Subgraphs and nested types are skipped without recursion, however deep.
static void test_deep_nesting()
{
    Pb g = sub_graph();
    for (int i = 0; i < 3000; i++) {
        Pb node;
        node.s(4, "If").m(5, Pb().s(1, "then_branch").v(20, ATTR_GRAPH).m(6, g));
        g = Pb().m(1, node);
    }
    Pb t;
    t.m(1, Pb().v(1, FLOAT));
    for (int i = 0; i < 3000; i++)
        t = Pb().m(4, Pb().m(1, t));   // sequence of sequence of ...
    g.m(11, Pb().s(1, "deep").m(2, t));
    Model m;
    std::string err;
    CHECK_EQ(parse(model_of(g), m, &err), 0);
    CHECK_EQ(m.nodes.size(), 1);
    CHECK(m.inputs.size() == 1 && m.inputs[0].elem_type == 0);
}

// ------------------------------------------------------------ fuzz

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
};

// A parse either fails with a message or gives tensors that match their dims.
static int g_accepted = 0;
static void try_one(const std::vector<uint8_t> &b)
{
    Model m;
    std::string err;
    const int rc = parse(b, m, &err);
    CHECK(rc == 0 || rc == -EINVAL || rc == -ENOTSUP);
    if (rc != 0) {
        CHECK(!err.empty());
        return;
    }
    g_accepted++;
    auto check = [](const Tensor &t) {
        if (t.data_type == STRING)
            CHECK(t.raw.empty());
        else
            CHECK(t.raw.size() == t.elements() * element_size(t.data_type) && element_size(t.data_type));
    };
    for (const Tensor &t : m.initializers)
        check(t);
    for (const Node &n : m.nodes)
        for (const Attribute &a : n.attrs) {
            if (a.has_t)
                check(a.t);
            for (const Tensor &t : a.tensors)
                check(t);
        }
    CHECK(!dump(m).empty());
}

static void test_fuzz()
{
    const Built b = full_model();
    // Every prefix: only the ones that end on a field boundary after the
    // graph are complete models.
    g_accepted = 0;
    int boundary_ok = 0;
    for (size_t n = 0; n <= b.file.size(); n++) {
        const std::vector<uint8_t> prefix(b.file.begin(), b.file.begin() + long(n));
        const int before = g_accepted;
        try_one(prefix);
        bool boundary = false;
        for (size_t x : b.boundaries)
            boundary |= x == n;
        if (g_accepted != before)
            CHECK(boundary);
        boundary_ok += boundary && g_accepted != before;
    }
    CHECK_EQ(boundary_ok, b.boundaries.size());

    // Every byte replaced, then random bit flips.
    g_accepted = 0;
    for (size_t i = 0; i < b.file.size(); i++)
        for (uint8_t v : {uint8_t(0), uint8_t(0xff), uint8_t(b.file[i] ^ 0x80), uint8_t(b.file[i] + 1)}) {
            std::vector<uint8_t> c = b.file;
            c[i] = v;
            try_one(c);
        }
    const int byte_accepted = g_accepted;
    Rng r(17);
    for (int i = 0; i < 20000; i++) {
        std::vector<uint8_t> c = b.file;
        for (int k = 0; k < 1 + i % 4; k++)
            c[r.next() % c.size()] ^= uint8_t(1u << (r.next() % 8));
        try_one(c);
    }
    std::printf("fuzz: %zu bytes, %zu prefixes, %d byte mutations accepted, %d of 20000 flips accepted\n",
                b.file.size(), b.file.size() + 1, byte_accepted, g_accepted - byte_accepted);
}

int main()
{
    test_full_model();
    test_dump();
    test_errors();
    test_deep_nesting();
    test_fuzz();
    std::printf("rknpu-onnx-unit: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
