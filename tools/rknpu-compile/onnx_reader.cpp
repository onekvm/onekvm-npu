// SPDX-License-Identifier: MIT
// ONNX ModelProto reader (see onnx_reader.h).
//
// Protobuf wire format: each field is a varint tag (field number << 3 |
// wire type) followed by a varint, 8 bytes, a varint length and that many
// bytes, or 4 bytes. Field numbers and enum values follow onnx/onnx.proto
// (ONNX, Apache-2.0). Fields not listed there are skipped whatever their
// wire type; a known field with an unexpected wire type is rejected.
// Optional fields seen twice keep the last value and messages seen twice
// merge, as protobuf does.
#include "onnx_reader.h"

#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace rknpu::onnx {

namespace {

enum Wire : uint32_t { VARINT = 0, I64 = 1, LEN = 2, SGROUP = 3, EGROUP = 4, I32 = 5 };

struct Field {
    uint32_t num = 0, wire = 0;
    uint64_t v = 0;            // VARINT value; I64 / I32 bits
    size_t pos = 0, len = 0;   // LEN payload (file offsets)
    size_t at = 0;             // offset of the tag, for errors
};

// A TensorProto as read, converted by finish() once all its fields are known
// (protobuf allows any field order, so data_type may follow the data).
struct TensorParts {
    Tensor t;
    std::vector<uint64_t> f32, i32, i64, f64, u64;   // typed fields as bits / varints
    size_t strings = 0;                              // string_data entries
    bool raw = false;
    size_t raw_pos = 0, raw_len = 0;
    bool external = false, segment = false;
    uint64_t location = 0;
    size_t at = 0;
};

class Parser {
public:
    explicit Parser(const uint8_t *p) : p_(p) {}

    int rc() const { return rc_; }
    const std::string &error() const { return error_; }

    bool fail(int rc, const std::string &what, size_t at)
    {
        if (!rc_) {
            rc_ = rc;
            error_ = std::string(rc == -EINVAL ? "malformed ONNX: " : "unsupported ONNX: ") + what +
                     " at offset " + std::to_string(at);
        }
        return false;
    }
    bool bad(const std::string &what, size_t at) { return fail(-EINVAL, what, at); }

    bool model(size_t pos, size_t end, Model &m, bool &has_graph);

private:
    const uint8_t *p_;
    int rc_ = 0;
    std::string error_;

    uint64_t le(size_t pos, unsigned size) const
    {
        uint64_t v = 0;
        for (unsigned i = 0; i < size; i++)
            v |= uint64_t(p_[pos + i]) << (8 * i);
        return v;
    }
    std::string str(const Field &f) const
    {
        return std::string(reinterpret_cast<const char *>(p_ + f.pos), f.len);
    }

    // At most 10 bytes; the 10th may only carry bit 63.
    bool varint(size_t &pos, size_t end, uint64_t &v)
    {
        v = 0;
        for (unsigned i = 0; i < 10; i++) {
            if (pos >= end)
                return bad("truncated varint", pos);
            const uint8_t b = p_[pos++];
            if (i == 9 && b > 1)
                return bad("varint longer than 64 bits", pos - 1);
            v |= uint64_t(b & 0x7f) << (7 * i);
            if (!(b & 0x80))
                return true;
        }
        return bad("varint longer than 64 bits", pos);
    }

    // Next field of the message ending at `end`; false at its end or on error.
    bool next(size_t &pos, size_t end, Field &f)
    {
        if (rc_ || pos >= end)
            return false;
        f = Field{};
        f.at = pos;
        uint64_t tag;
        if (!varint(pos, end, tag))
            return false;
        if (tag >> 3 == 0 || tag >> 3 > 0x1fffffff)
            return bad("invalid field number", f.at);
        f.num = uint32_t(tag >> 3);
        f.wire = uint32_t(tag & 7);
        switch (f.wire) {
        case VARINT:
            return varint(pos, end, f.v);
        case I64:
        case I32: {
            const unsigned size = f.wire == I64 ? 8 : 4;
            if (end - pos < size)
                return bad("truncated fixed-size field", f.at);
            f.v = le(pos, size);
            pos += size;
            return true;
        }
        case LEN: {
            uint64_t len;
            if (!varint(pos, end, len))
                return false;
            if (len > end - pos)
                return bad("length past the end of the message", f.at);
            f.pos = pos;
            f.len = size_t(len);
            pos += f.len;
            return true;
        }
        case SGROUP:
        case EGROUP:
            return bad("deprecated group wire type", f.at);
        default:
            return bad("invalid wire type " + std::to_string(f.wire), f.at);
        }
    }

    bool want(const Field &f, uint32_t wire, const char *msg)
    {
        if (f.wire == wire)
            return true;
        return bad(std::string(msg) + " field " + std::to_string(f.num) + " has wire type " +
                       std::to_string(f.wire) + ", expected " + std::to_string(wire),
                   f.at);
    }

    // Repeated varints: packed (one LEN field) or one VARINT field each.
    bool varints(const Field &f, std::vector<uint64_t> &out, const char *msg)
    {
        if (f.wire == VARINT) {
            out.push_back(f.v);
            return true;
        }
        if (!want(f, LEN, msg))
            return false;
        size_t pos = f.pos;
        const size_t end = f.pos + f.len;
        while (pos < end) {
            uint64_t v;
            if (!varint(pos, end, v))
                return false;
            out.push_back(v);
        }
        return true;
    }

    // Repeated fixed32 / fixed64: packed or one I32 / I64 field each.
    bool fixeds(const Field &f, unsigned size, std::vector<uint64_t> &out, const char *msg)
    {
        if (f.wire == (size == 4 ? I32 : I64)) {
            out.push_back(f.v);
            return true;
        }
        if (!want(f, LEN, msg))
            return false;
        if (f.len % size)
            return bad(std::string(msg) + " field " + std::to_string(f.num) + ": packed length " +
                           std::to_string(f.len) + " not a multiple of " + std::to_string(size),
                       f.at);
        for (size_t pos = f.pos; pos < f.pos + f.len; pos += size)
            out.push_back(le(pos, size));
        return true;
    }

    bool graph(const Field &f, Model &m);
    bool opset(const Field &f, std::pair<std::string, int64_t> &o);
    bool node(const Field &f, Node &n);
    bool attribute(const Field &f, Attribute &a);
    bool tensor(const Field &f, TensorParts &tp);
    bool finish(TensorParts &tp, Tensor &out);
    bool value_info(const Field &f, ValueInfo &v);
    bool type_proto(const Field &f, ValueInfo &v);
    bool tensor_type(const Field &f, ValueInfo &v);
    bool shape(const Field &f, ValueInfo &v);
    bool dimension(const Field &f, int64_t &d);
};

bool Parser::model(size_t pos, size_t end, Model &m, bool &has_graph)
{
    const char *msg = "ModelProto";
    Field f;
    while (next(pos, end, f)) {
        switch (f.num) {
        case 1:   // ir_version
            if (!want(f, VARINT, msg))
                return false;
            m.ir_version = int64_t(f.v);
            break;
        case 7:   // graph
            if (!graph(f, m))
                return false;
            has_graph = true;
            break;
        case 8: {   // opset_import
            std::pair<std::string, int64_t> o;
            if (!opset(f, o))
                return false;
            m.opsets.push_back(o);
            break;
        }
        default:
            break;
        }
    }
    return !rc_;
}

bool Parser::opset(const Field &f, std::pair<std::string, int64_t> &o)
{
    const char *msg = "OperatorSetIdProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // domain
            if (!want(g, LEN, msg))
                return false;
            o.first = str(g);
        } else if (g.num == 2) {   // version
            if (!want(g, VARINT, msg))
                return false;
            o.second = int64_t(g.v);
        }
    }
    return !rc_;
}

bool Parser::graph(const Field &f, Model &m)
{
    const char *msg = "GraphProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        switch (g.num) {
        case 1:   // node
            m.nodes.emplace_back();
            if (!node(g, m.nodes.back()))
                return false;
            break;
        case 2:   // name
            if (!want(g, LEN, msg))
                return false;
            m.graph_name = str(g);
            break;
        case 5: {   // initializer
            TensorParts tp;
            m.initializers.emplace_back();
            if (!tensor(g, tp) || !finish(tp, m.initializers.back()))
                return false;
            break;
        }
        case 11:   // input
        case 12:   // output
        case 13: {   // value_info
            std::vector<ValueInfo> &list = g.num == 11 ? m.inputs : g.num == 12 ? m.outputs : m.value_info;
            list.emplace_back();
            if (!value_info(g, list.back()))
                return false;
            break;
        }
        case 15:   // sparse_initializer
            return fail(-ENOTSUP, "sparse initializer", g.at);
        default:
            break;
        }
    }
    return !rc_;
}

bool Parser::node(const Field &f, Node &n)
{
    const char *msg = "NodeProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        switch (g.num) {
        case 1:   // input
        case 2:   // output
        case 3:   // name
        case 4:   // op_type
        case 7:   // domain
            if (!want(g, LEN, msg))
                return false;
            if (g.num == 1)
                n.input.push_back(str(g));
            else if (g.num == 2)
                n.output.push_back(str(g));
            else
                (g.num == 3 ? n.name : g.num == 4 ? n.op_type : n.domain) = str(g);
            break;
        case 5:   // attribute
            n.attrs.emplace_back();
            if (!attribute(g, n.attrs.back()))
                return false;
            break;
        default:
            break;
        }
    }
    return !rc_;
}

bool Parser::attribute(const Field &f, Attribute &a)
{
    const char *msg = "AttributeProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    TensorParts t;
    std::vector<uint64_t> v;
    while (next(pos, f.pos + f.len, g)) {
        switch (g.num) {
        case 1:   // name
        case 4:   // s
        case 9:   // strings
            if (!want(g, LEN, msg))
                return false;
            if (g.num == 9)
                a.strings.push_back(str(g));
            else
                (g.num == 1 ? a.name : a.s) = str(g);
            break;
        case 2: {   // f
            if (!want(g, I32, msg))
                return false;
            const uint32_t bits = uint32_t(g.v);
            std::memcpy(&a.f, &bits, 4);
            break;
        }
        case 3:   // i
            if (!want(g, VARINT, msg))
                return false;
            a.i = int64_t(g.v);
            break;
        case 5:   // t
            if (!tensor(g, t))
                return false;
            a.has_t = true;
            break;
        case 7:   // floats
            v.clear();
            if (!fixeds(g, 4, v, msg))
                return false;
            for (uint64_t x : v) {
                const uint32_t bits = uint32_t(x);
                float fl;
                std::memcpy(&fl, &bits, 4);
                a.floats.push_back(fl);
            }
            break;
        case 8:   // ints
            v.clear();
            if (!varints(g, v, msg))
                return false;
            for (uint64_t x : v)
                a.ints.push_back(int64_t(x));
            break;
        case 10: {   // tensors
            TensorParts tp;
            a.tensors.emplace_back();
            if (!tensor(g, tp) || !finish(tp, a.tensors.back()))
                return false;
            break;
        }
        case 20:   // type
            if (!want(g, VARINT, msg))
                return false;
            a.type = int32_t(uint32_t(g.v));
            break;
        default:   // g, graphs, sparse_tensor(s), tp, type_protos, doc_string, ref_attr_name
            break;
        }
    }
    if (rc_)
        return false;
    return !a.has_t || finish(t, a.t);
}

bool Parser::tensor(const Field &f, TensorParts &tp)
{
    const char *msg = "TensorProto";
    if (!want(f, LEN, msg))
        return false;
    if (!tp.at)
        tp.at = f.at;
    size_t pos = f.pos;
    Field g;
    std::vector<uint64_t> dims;
    while (next(pos, f.pos + f.len, g)) {
        switch (g.num) {
        case 1:   // dims
            if (!varints(g, dims, msg))
                return false;
            break;
        case 2:   // data_type
            if (!want(g, VARINT, msg))
                return false;
            tp.t.data_type = int32_t(uint32_t(g.v));
            break;
        case 3:   // segment
            if (!want(g, LEN, msg))
                return false;
            tp.segment = true;
            break;
        case 4:   // float_data
            if (!fixeds(g, 4, tp.f32, msg))
                return false;
            break;
        case 5:   // int32_data
            if (!varints(g, tp.i32, msg))
                return false;
            break;
        case 6:   // string_data
            if (!want(g, LEN, msg))
                return false;
            tp.strings++;
            break;
        case 7:   // int64_data
            if (!varints(g, tp.i64, msg))
                return false;
            break;
        case 8:   // name
            if (!want(g, LEN, msg))
                return false;
            tp.t.name = str(g);
            break;
        case 9:   // raw_data
            if (!want(g, LEN, msg))
                return false;
            tp.raw = true;
            tp.raw_pos = g.pos;
            tp.raw_len = g.len;
            break;
        case 10:   // double_data
            if (!fixeds(g, 8, tp.f64, msg))
                return false;
            break;
        case 11:   // uint64_data
            if (!varints(g, tp.u64, msg))
                return false;
            break;
        case 13:   // external_data
            if (!want(g, LEN, msg))
                return false;
            tp.external = true;
            break;
        case 14:   // data_location
            if (!want(g, VARINT, msg))
                return false;
            tp.location = g.v;
            break;
        default:
            break;
        }
    }
    for (uint64_t d : dims)
        tp.t.dims.push_back(int64_t(d));
    return !rc_;
}

// Checks the element count against the dims and packs the data into raw.
bool Parser::finish(TensorParts &tp, Tensor &out)
{
    Tensor &t = tp.t;
    const std::string who = "tensor \"" + t.name + "\"";
    const std::string type = "data type " + std::to_string(t.data_type);
    if (tp.external || tp.location == 1)
        return fail(-ENOTSUP, who + ": external data", tp.at);
    if (tp.segment)
        return fail(-ENOTSUP, who + ": segment", tp.at);
    // Element count; a zero dimension makes it 0 whatever the others are.
    bool zero = false;
    for (int64_t d : t.dims) {
        if (d < 0)
            return bad(who + ": negative dimension " + std::to_string(d), tp.at);
        zero |= d == 0;
    }
    uint64_t n = zero ? 0 : 1;
    for (int64_t d : t.dims) {
        if (n > UINT64_MAX / uint64_t(d ? d : 1))
            return bad(who + ": element count overflows", tp.at);
        n *= uint64_t(d);
    }
    // The typed field each data type uses (onnx.proto); 5 = none (STRING).
    const std::vector<uint64_t> *fields[] = {&tp.f32, &tp.i32, &tp.i64, &tp.f64, &tp.u64};
    static const char *const names[] = {"float_data", "int32_data", "int64_data", "double_data",
                                        "uint64_data"};
    size_t k = 5;
    switch (t.data_type) {
    case FLOAT:
        k = 0;
        break;
    case UINT8: case INT8: case UINT16: case INT16: case INT32: case BOOL: case FLOAT16:
        k = 1;
        break;
    case INT64:
        k = 2;
        break;
    case DOUBLE:
        k = 3;
        break;
    case UINT32: case UINT64:
        k = 4;
        break;
    case STRING:
        break;
    case UNDEFINED:
        return bad(who + ": no data type", tp.at);
    default:
        return fail(-ENOTSUP, who + ": " + type, tp.at);
    }
    for (size_t j = 0; j < 5; j++)
        if (j != k && !fields[j]->empty())
            return bad(who + ": " + names[j] + " with " + type, tp.at);
    if (t.data_type == STRING) {
        if (tp.raw)
            return bad(who + ": raw_data with " + type, tp.at);
        if (tp.strings != n)
            return bad(who + ": " + std::to_string(tp.strings) + " strings, dims give " + std::to_string(n),
                       tp.at);
        out = std::move(t);
        return true;
    }
    if (tp.strings)
        return bad(who + ": string_data with " + type, tp.at);
    const size_t es = element_size(t.data_type);
    if (n > SIZE_MAX / es)
        return bad(who + ": element count overflows", tp.at);
    const std::vector<uint64_t> *typed = fields[k];
    const char *name = names[k];
    if (tp.raw) {
        if (!typed->empty())
            return bad(who + ": both raw_data and " + name, tp.at);
        if (tp.raw_len != n * es)
            return bad(who + ": raw_data of " + std::to_string(tp.raw_len) + " bytes, dims and " + type +
                           " give " + std::to_string(n * es),
                       tp.at);
        t.raw.assign(p_ + tp.raw_pos, p_ + tp.raw_pos + tp.raw_len);
    } else {
        if (typed->size() != n)
            return bad(who + ": " + std::to_string(typed->size()) + " elements in " + name + ", dims give " +
                           std::to_string(n),
                       tp.at);
        // Typed values narrowed to the element size: int32_data holds 8- and
        // 16-bit integers, bool and float16 bits; uint64_data holds uint32.
        t.raw.resize(size_t(n) * es);
        for (size_t i = 0; i < n; i++)
            for (size_t b = 0; b < es; b++)
                t.raw[i * es + b] = uint8_t((*typed)[i] >> (8 * b));
    }
    out = std::move(t);
    return true;
}

bool Parser::value_info(const Field &f, ValueInfo &v)
{
    const char *msg = "ValueInfoProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // name
            if (!want(g, LEN, msg))
                return false;
            v.name = str(g);
        } else if (g.num == 2) {   // type
            if (!type_proto(g, v))
                return false;
        }
    }
    return !rc_;
}

bool Parser::type_proto(const Field &f, ValueInfo &v)
{
    const char *msg = "TypeProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // tensor_type
            if (!tensor_type(g, v))
                return false;
        } else if (g.num == 4 || g.num == 5 || g.num == 7 || g.num == 8 || g.num == 9) {
            // sequence / map / opaque / sparse tensor / optional: the oneof
            // now holds a type the reader does not describe.
            v.elem_type = 0;
            v.dims.clear();
            v.has_shape = false;
        }
    }
    return !rc_;
}

bool Parser::tensor_type(const Field &f, ValueInfo &v)
{
    const char *msg = "TypeProto.Tensor";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // elem_type
            if (!want(g, VARINT, msg))
                return false;
            v.elem_type = int32_t(uint32_t(g.v));
        } else if (g.num == 2) {   // shape
            v.has_shape = true;
            if (!shape(g, v))
                return false;
        }
    }
    return !rc_;
}

bool Parser::shape(const Field &f, ValueInfo &v)
{
    const char *msg = "TensorShapeProto";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // dim
            int64_t d = -1;
            if (!dimension(g, d))
                return false;
            v.dims.push_back(d);
        }
    }
    return !rc_;
}

// dim_value, or -1 for dim_param, a negative value or neither.
bool Parser::dimension(const Field &f, int64_t &d)
{
    const char *msg = "TensorShapeProto.Dimension";
    if (!want(f, LEN, msg))
        return false;
    size_t pos = f.pos;
    Field g;
    while (next(pos, f.pos + f.len, g)) {
        if (g.num == 1) {   // dim_value
            if (!want(g, VARINT, msg))
                return false;
            d = int64_t(g.v) < 0 ? -1 : int64_t(g.v);
        } else if (g.num == 2) {   // dim_param
            if (!want(g, LEN, msg))
                return false;
            d = -1;
        }
    }
    return !rc_;
}

// ------------------------------------------------------------ dump

void quote(std::string &o, const std::string &s)
{
    o += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += char(c);
        } else if (c >= 0x20 && c < 0x7f) {
            o += char(c);
        } else {
            char b[8];
            std::snprintf(b, sizeof(b), "\\x%02x", c);
            o += b;
        }
    }
    o += '"';
}

void dims_text(std::string &o, const std::vector<int64_t> &dims)
{
    o += '[';
    for (size_t i = 0; i < dims.size(); i++) {
        if (i)
            o += ',';
        o += std::to_string(dims[i]);
    }
    o += ']';
}

void float_text(std::string &o, float f)
{
    char b[32];
    std::snprintf(b, sizeof(b), "%.9g", double(f));
    o += b;
}

void tensor_text(std::string &o, const Tensor &t)
{
    quote(o, t.name);
    o += ' ' + std::to_string(t.data_type) + ' ';
    dims_text(o, t.dims);
    char b[32];
    std::snprintf(b, sizeof(b), " %016" PRIx64, fnv1a64(t.raw.data(), t.raw.size()));
    o += ' ' + std::to_string(t.elements()) + b;
}

void value_text(std::string &o, const char *kind, const ValueInfo &v)
{
    o += kind;
    o += ' ';
    quote(o, v.name);
    o += ' ' + std::to_string(v.elem_type) + ' ';
    if (v.has_shape)
        dims_text(o, v.dims);
    else
        o += '?';
    o += '\n';
}

void names_text(std::string &o, const std::vector<std::string> &names)
{
    o += '[';
    for (size_t i = 0; i < names.size(); i++) {
        if (i)
            o += ',';
        quote(o, names[i]);
    }
    o += ']';
}

void attr_text(std::string &o, const Attribute &a)
{
    o += "attr ";
    quote(o, a.name);
    o += ' ' + std::to_string(a.type);
    switch (a.type) {
    case ATTR_FLOAT:
        o += " f ";
        float_text(o, a.f);
        break;
    case ATTR_INT:
        o += " i " + std::to_string(a.i);
        break;
    case ATTR_STRING:
        o += " s ";
        quote(o, a.s);
        break;
    case ATTR_TENSOR:
        o += " t ";
        tensor_text(o, a.t);
        break;
    case ATTR_FLOATS:
        o += " floats [";
        for (size_t k = 0; k < a.floats.size(); k++) {
            if (k)
                o += ',';
            float_text(o, a.floats[k]);
        }
        o += ']';
        break;
    case ATTR_INTS:
        o += " ints ";
        dims_text(o, a.ints);
        break;
    case ATTR_STRINGS:
        o += " strings ";
        names_text(o, a.strings);
        break;
    case ATTR_TENSORS:
        o += " tensors [";
        for (size_t k = 0; k < a.tensors.size(); k++) {
            if (k)
                o += "; ";
            tensor_text(o, a.tensors[k]);
        }
        o += ']';
        break;
    default:
        break;
    }
    o += '\n';
}

}  // namespace

size_t element_size(int32_t data_type)
{
    switch (data_type) {
    case UINT8: case INT8: case BOOL:
        return 1;
    case UINT16: case INT16: case FLOAT16:
        return 2;
    case FLOAT: case INT32: case UINT32:
        return 4;
    case INT64: case DOUBLE: case UINT64:
        return 8;
    default:
        return 0;
    }
}

size_t Tensor::elements() const
{
    size_t n = 1;
    for (int64_t d : dims)
        n *= size_t(d);
    return n;
}

const Attribute *Node::attr(const std::string &n) const
{
    for (const Attribute &a : attrs)
        if (a.name == n)
            return &a;
    return nullptr;
}

const Tensor *Model::initializer(const std::string &n) const
{
    for (const Tensor &t : initializers)
        if (t.name == n)
            return &t;
    return nullptr;
}

int64_t Model::opset(const std::string &domain) const
{
    const auto norm = [](const std::string &d) { return d == "ai.onnx" ? std::string() : d; };
    const std::string want = norm(domain);
    for (const auto &o : opsets)
        if (norm(o.first) == want)
            return o.second;
    return 0;
}

int load(const uint8_t *data, size_t size, Model &m, std::string *err)
{
    m = Model{};
    Parser p(data);
    bool has_graph = false;
    if (p.model(0, size, m, has_graph) && !has_graph)
        p.bad("no graph", size);
    if (p.rc()) {
        if (err)
            *err = p.error();
        m = Model{};
        return p.rc();
    }
    return 0;
}

int load_file(const std::string &path, Model &m, std::string *err)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err)
            *err = "cannot open " + path;
        return -ENOENT;
    }
    const std::vector<uint8_t> data{std::istreambuf_iterator<char>(f), {}};
    if (f.bad()) {
        if (err)
            *err = "cannot read " + path;
        return -EIO;
    }
    return load(data.data(), data.size(), m, err);
}

uint64_t fnv1a64(const uint8_t *data, size_t size)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; i++) {
        h ^= data[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string dump(const Model &m)
{
    std::string o = "ir_version " + std::to_string(m.ir_version) + '\n';
    for (const auto &op : m.opsets) {
        o += "opset ";
        quote(o, op.first);
        o += ' ' + std::to_string(op.second) + '\n';
    }
    o += "graph ";
    quote(o, m.graph_name);
    o += '\n';
    for (const ValueInfo &v : m.inputs)
        value_text(o, "input", v);
    for (const ValueInfo &v : m.outputs)
        value_text(o, "output", v);
    for (const ValueInfo &v : m.value_info)
        value_text(o, "value_info", v);
    for (const Tensor &t : m.initializers) {
        o += "initializer ";
        tensor_text(o, t);
        o += '\n';
    }
    for (const Node &n : m.nodes) {
        o += "node ";
        quote(o, n.op_type);
        o += ' ';
        quote(o, n.domain);
        o += ' ';
        quote(o, n.name);
        o += " in ";
        names_text(o, n.input);
        o += " out ";
        names_text(o, n.output);
        o += '\n';
        for (const Attribute &a : n.attrs)
            attr_text(o, a);
    }
    return o;
}

}  // namespace rknpu::onnx
