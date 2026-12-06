// SPDX-License-Identifier: Apache-2.0
// Portions Copyright The TensorFlow Authors.
// Modified for OneKVM by OneKVM contributors; see NOTICE.
// TFLite model (flatbuffer, schema v3) -> Graph.
//
// The flatbuffer reader is hand-written and treats the file as untrusted:
// every table, vtable, field, vector and string is bounds-checked before it
// is read, so malformed input ends in -EINVAL, never in an out-of-bounds
// read. Field slots and enum values follow tensorflow/lite/schema/schema.fbs;
// SAME/VALID padding is resolved as tflite::ComputePaddingHeightWidth does
// and the builtin code as tflite::GetBuiltinCode (TensorFlow Lite,
// Apache-2.0).
#include "graph.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

namespace rknpu {

using rknpu_ref::Activation;

namespace {

// ------------------------------------------------------------ flatbuffer

struct Table {
    uint64_t pos = 0, vt = 0;
    uint32_t vsize = 0, osize = 0;
    bool valid = false;
};

struct Vec {
    uint64_t pos = 0;   // first element
    uint32_t len = 0;
};

class Reader {
public:
    Reader(const uint8_t *p, size_t n) : p_(p), n_(n) {}

    const std::string &error() const { return error_; }
    bool failed() const { return !error_.empty(); }
    void fail(const std::string &what, uint64_t at)
    {
        if (error_.empty())
            error_ = "malformed flatbuffer: " + what + " at offset " + std::to_string(at);
    }

    bool in(uint64_t off, uint64_t len) const { return off <= n_ && len <= n_ - off; }
    uint32_t u8(uint64_t off) const { return p_[off]; }
    uint32_t u16(uint64_t off) const { return uint32_t(p_[off]) | uint32_t(p_[off + 1]) << 8; }
    uint32_t u32(uint64_t off) const { return u16(off) | u16(off + 2) << 16; }
    uint64_t u64(uint64_t off) const { return uint64_t(u32(off)) | uint64_t(u32(off + 4)) << 32; }

    Table table(uint64_t pos, const char *what)
    {
        Table t;
        if (failed())
            return t;
        if (!in(pos, 4)) {
            fail(std::string(what) + " outside the file", pos);
            return t;
        }
        const int64_t vt = int64_t(pos) - int64_t(int32_t(u32(pos)));
        if (vt < 0 || !in(uint64_t(vt), 4)) {
            fail(std::string(what) + " vtable outside the file", pos);
            return t;
        }
        t.pos = pos;
        t.vt = uint64_t(vt);
        t.vsize = u16(t.vt);
        t.osize = u16(t.vt + 2);
        if (t.vsize < 4 || (t.vsize & 1) || !in(t.vt, t.vsize) || t.osize < 4 || !in(pos, t.osize)) {
            fail(std::string(what) + " vtable invalid", pos);
            return t;
        }
        t.valid = true;
        return t;
    }

    // Absolute position of a field, 0 when absent.
    uint64_t field(const Table &t, int slot, uint32_t size)
    {
        if (!t.valid || failed())
            return 0;
        const uint32_t vo = 4 + 2 * uint32_t(slot);
        if (vo + 2 > t.vsize)
            return 0;
        const uint32_t fo = u16(t.vt + vo);
        if (!fo)
            return 0;
        if (fo < 4 || fo + size > t.osize) {
            fail("field outside its table", t.pos);
            return 0;
        }
        return t.pos + fo;
    }

    uint32_t get_u8(const Table &t, int slot, uint32_t def)
    {
        const uint64_t f = field(t, slot, 1);
        return f ? u8(f) : def;
    }
    int32_t get_i32(const Table &t, int slot, int32_t def)
    {
        const uint64_t f = field(t, slot, 4);
        return f ? int32_t(u32(f)) : def;
    }
    uint32_t get_u32(const Table &t, int slot, uint32_t def)
    {
        const uint64_t f = field(t, slot, 4);
        return f ? u32(f) : def;
    }
    uint64_t get_u64(const Table &t, int slot, uint64_t def)
    {
        const uint64_t f = field(t, slot, 8);
        return f ? u64(f) : def;
    }
    float get_f32(const Table &t, int slot, float def)
    {
        const uint64_t f = field(t, slot, 4);
        if (!f)
            return def;
        const uint32_t b = u32(f);
        float v;
        std::memcpy(&v, &b, 4);
        return v;
    }

    // Target of an offset field, 0 when absent.
    uint64_t ref(const Table &t, int slot)
    {
        const uint64_t f = field(t, slot, 4);
        return f ? follow(f) : 0;
    }

    uint64_t follow(uint64_t at)
    {
        const uint64_t target = at + u32(at);
        if (target == at || !in(target, 4)) {
            fail("offset outside the file", at);
            return 0;
        }
        return target;
    }

    Table child(const Table &t, int slot, const char *what)
    {
        const uint64_t r = ref(t, slot);
        return r ? table(r, what) : Table{};
    }

    Vec vec(const Table &t, int slot, uint32_t elem_size)
    {
        Vec v;
        const uint64_t r = ref(t, slot);
        if (!r)
            return v;
        const uint32_t len = u32(r);
        if (!in(r + 4, uint64_t(len) * elem_size)) {
            fail("vector longer than the file", r);
            return v;
        }
        v.pos = r + 4;
        v.len = len;
        return v;
    }

    Table vec_table(const Vec &v, uint32_t i, const char *what)
    {
        if (failed() || i >= v.len)
            return Table{};
        const uint64_t at = v.pos + 4 * uint64_t(i);
        const uint64_t target = follow(at);
        return target ? table(target, what) : Table{};
    }

    std::vector<int> ints(const Table &t, int slot)
    {
        const Vec v = vec(t, slot, 4);
        std::vector<int> r(v.len);
        for (uint32_t i = 0; i < v.len; i++)
            r[i] = int32_t(u32(v.pos + 4 * uint64_t(i)));
        return r;
    }

    // Strings carry a NUL after their bytes (the flatbuffers verifier rule).
    std::string str(const Table &t, int slot)
    {
        const Vec v = vec(t, slot, 1);
        if (!v.pos)
            return {};
        if (!in(v.pos + v.len, 1) || p_[v.pos + v.len] != 0) {
            fail("string without terminator", v.pos);
            return {};
        }
        return std::string(reinterpret_cast<const char *>(p_ + v.pos), v.len);
    }

    const uint8_t *data(uint64_t pos) const { return p_ + pos; }

private:
    const uint8_t *p_;
    size_t n_;
    std::string error_;
};

// ------------------------------------------------------------ schema

// tensorflow/lite/schema/schema.fbs field slots (unions take two).
enum ModelSlot { kModelVersion = 0, kModelOpcodes = 1, kModelSubgraphs = 2, kModelBuffers = 4 };
enum OpcodeSlot { kOpcodeDeprecated = 0, kOpcodeCustom = 1, kOpcodeBuiltin = 3 };
enum SubgraphSlot { kSgTensors = 0, kSgInputs = 1, kSgOutputs = 2, kSgOperators = 3 };
enum TensorSlot {
    kTensorShape = 0, kTensorType = 1, kTensorBuffer = 2, kTensorName = 3, kTensorQuant = 4,
    kTensorVariable = 5, kTensorSparsity = 6, kTensorExternal = 10
};
enum QuantSlot { kQuantScale = 2, kQuantZeroPoint = 3, kQuantDetailsType = 4, kQuantDimension = 6 };
enum OperatorSlot { kOpIndex = 0, kOpInputs = 1, kOpOutputs = 2, kOpOptionsType = 3, kOpOptions = 4 };
enum BufferSlot { kBufferData = 0, kBufferOffset = 1, kBufferSize = 2 };

enum TensorType { kFloat32 = 0, kInt32 = 2, kUInt8 = 3, kInt8 = 9 };

enum Builtin {
    kAdd = 0, kAveragePool2D = 1, kConcatenation = 2, kConv2D = 3, kDepthwiseConv2D = 4,
    kFullyConnected = 9, kMaxPool2D = 17, kReshape = 22, kSoftmax = 25, kCustom = 32, kSqueeze = 43
};

// BuiltinOptions union members.
enum Options {
    kOptNone = 0, kOptConv2D = 1, kOptDepthwiseConv2D = 2, kOptPool2D = 5, kOptFullyConnected = 8,
    kOptSoftmax = 9, kOptConcatenation = 10, kOptAdd = 11, kOptReshape = 17, kOptSqueeze = 30
};

const char *builtin_name(int code)
{
    static const std::map<int, const char *> names = {
        {0, "ADD"}, {1, "AVERAGE_POOL_2D"}, {2, "CONCATENATION"}, {3, "CONV_2D"}, {4, "DEPTHWISE_CONV_2D"},
        {5, "DEPTH_TO_SPACE"}, {6, "DEQUANTIZE"}, {9, "FULLY_CONNECTED"}, {14, "LOGISTIC"}, {17, "MAX_POOL_2D"},
        {18, "MUL"}, {19, "RELU"}, {21, "RELU6"}, {22, "RESHAPE"}, {23, "RESIZE_BILINEAR"}, {25, "SOFTMAX"},
        {28, "TANH"}, {32, "CUSTOM"}, {34, "PAD"}, {39, "TRANSPOSE"}, {40, "MEAN"}, {41, "SUB"}, {43, "SQUEEZE"},
        {45, "STRIDED_SLICE"}, {49, "SPLIT"}, {60, "PADV2"}, {65, "SLICE"}, {67, "TRANSPOSE_CONV"},
        {83, "PACK"}, {97, "RESIZE_NEAREST_NEIGHBOR"}, {98, "LEAKY_RELU"}, {114, "QUANTIZE"},
        {117, "HARD_SWISH"}};
    const auto it = names.find(code);
    return it == names.end() ? nullptr : it->second;
}

std::string op_label(int code)
{
    const char *n = builtin_name(code);
    return n ? std::string(n) : "builtin " + std::to_string(code);
}

int bad(std::string *err, const std::string &m)
{
    if (err)
        *err = m;
    return -EINVAL;
}

int unsup(std::string *err, const std::string &m)
{
    if (err)
        *err = m;
    return -ENOTSUP;
}

bool map_activation(uint32_t a, Activation *out)
{
    switch (a) {
    case 0: *out = Activation::None; return true;
    case 1: *out = Activation::Relu; return true;
    case 2: *out = Activation::ReluN1To1; return true;
    case 3: *out = Activation::Relu6; return true;
    default: return false;
    }
}

// tflite::ComputePaddingHeightWidth for one dimension, dilation 1.
bool resolve_padding(uint32_t padding, int in, int k, int stride, int &before, int &after)
{
    if (stride < 1 || k < 1 || in < 1 || padding > 1)
        return false;
    const int64_t out = padding == 0 ? (int64_t(in) + stride - 1) / stride : (int64_t(in) + stride - k) / stride;
    if (out < 1)
        return false;
    const int64_t total = std::max<int64_t>((out - 1) * stride + k - in, 0);
    before = int(total / 2);
    after = int(total - total / 2);
    return true;
}

struct Loader {
    Reader &r;
    Graph &g;
    std::string *err;
    std::vector<int> quant_dim;   // per tensor, for per-channel weights

    int tensors(const Vec &list, const Vec &buffers, size_t file_size);
    int op(const Table &t, const std::vector<int> &codes, const std::vector<std::string> &customs, size_t index);
    int window(GOp &op, uint32_t padding, int in_tensor, int k_h, int k_w, const std::string &where);
};

int Loader::tensors(const Vec &list, const Vec &buffers, size_t file_size)
{
    // Tensors may share a buffer; bound the copies by the file size.
    const uint64_t copy_budget = 8 * uint64_t(file_size) + (1u << 20);
    uint64_t copied = 0;
    g.tensors.resize(list.len);
    quant_dim.assign(list.len, 0);
    for (uint32_t i = 0; i < list.len; i++) {
        const Table tt = r.vec_table(list, i, "tensor");
        if (r.failed())
            return bad(err, r.error());
        GTensor &gt = g.tensors[i];
        gt.name = r.str(tt, kTensorName);
        gt.shape = r.ints(tt, kTensorShape);
        const std::string where = "tensor " + std::to_string(i) + " (" + gt.name + ")";
        switch (r.get_u8(tt, kTensorType, kFloat32)) {
        case kUInt8: gt.type = GType::U8; break;
        case kInt8: gt.type = GType::I8; break;
        case kInt32: gt.type = GType::I32; break;
        default:
            return unsup(err, where + ": type " + std::to_string(r.get_u8(tt, kTensorType, kFloat32)) +
                                  " not supported (u8, i8, i32 only)");
        }
        if (r.get_u8(tt, kTensorVariable, 0))
            return unsup(err, where + ": variable tensors not supported");
        if (r.ref(tt, kTensorSparsity))
            return unsup(err, where + ": sparse tensors not supported");
        if (r.get_u32(tt, kTensorExternal, 0))
            return unsup(err, where + ": external buffers not supported");

        const Table q = r.child(tt, kTensorQuant, "quantization");
        if (q.valid) {
            if (r.get_u8(q, kQuantDetailsType, 0))
                return unsup(err, where + ": custom quantisation not supported");
            const Vec sv = r.vec(q, kQuantScale, 4), zv = r.vec(q, kQuantZeroPoint, 8);
            if (r.failed())
                return bad(err, r.error());
            if (zv.len > sv.len && !(sv.len == 0 && zv.len <= 1))
                return bad(err, where + ": more zero points than scales");
            std::vector<float> scales(sv.len);
            for (uint32_t k = 0; k < sv.len; k++) {
                const uint32_t b = r.u32(sv.pos + 4 * uint64_t(k));
                std::memcpy(&scales[k], &b, 4);
            }
            std::vector<int64_t> zps(zv.len);
            for (uint32_t k = 0; k < zv.len; k++)
                zps[k] = int64_t(r.u64(zv.pos + 8 * uint64_t(k)));
            for (int64_t z : zps)
                if (z < INT32_MIN || z > INT32_MAX)
                    return bad(err, where + ": zero point out of range");
            if (sv.len >= 1) {
                gt.q.scale = scales[0];
                gt.q.zero_point = zps.empty() ? 0 : int32_t(zps[0]);
            }
            if (sv.len > 1) {
                gt.channel_scale = scales;
                for (int64_t z : zps)
                    if (z != 0)
                        return unsup(err, where + ": per-channel zero points must be 0");
                gt.q.zero_point = 0;
                quant_dim[i] = r.get_i32(q, kQuantDimension, 0);
            }
        }

        const uint32_t b = r.get_u32(tt, kTensorBuffer, 0);
        if (b >= buffers.len && !(b == 0 && buffers.len == 0))
            return bad(err, where + ": buffer index out of range");
        if (b > 0) {
            const Table bt = r.vec_table(buffers, b, "buffer");
            const Vec dv = r.vec(bt, kBufferData, 1);
            const uint64_t off = r.get_u64(bt, kBufferOffset, 0), size = r.get_u64(bt, kBufferSize, 0);
            if (r.failed())
                return bad(err, r.error());
            uint64_t pos = 0, len = 0;
            if (dv.len) {
                pos = dv.pos;
                len = dv.len;
            } else if (off > 1) {   // stored after the flatbuffer (models > 2 GB)
                if (!r.in(off, size))
                    return bad(err, where + ": buffer outside the file");
                pos = off;
                len = size;
            }
            if (len) {
                copied += len;
                if (copied > copy_budget)
                    return bad(err, where + ": constant data larger than the file allows");
                gt.data.assign(r.data(pos), r.data(pos) + len);
            }
        }
        if (r.failed())
            return bad(err, r.error());
    }
    return 0;
}

int Loader::window(GOp &op, uint32_t padding, int in_tensor, int k_h, int k_w, const std::string &where)
{
    if (padding > 1)
        return bad(err, where + ": unknown padding " + std::to_string(padding));
    if (op.stride_h < 1 || op.stride_w < 1)
        return bad(err, where + ": stride must be positive");
    if (in_tensor < 0 || size_t(in_tensor) >= g.tensors.size())
        return bad(err, where + ": input index out of range");
    const std::vector<int> &s = g.tensors[size_t(in_tensor)].shape;
    if (s.size() != 4)
        return unsup(err, where + ": input must be 4-D");
    if (!resolve_padding(padding, s[1], k_h, op.stride_h, op.pad_top, op.pad_bottom) ||
        !resolve_padding(padding, s[2], k_w, op.stride_w, op.pad_left, op.pad_right))
        return bad(err, where + ": window does not fit the input");
    return 0;
}

int Loader::op(const Table &t, const std::vector<int> &codes, const std::vector<std::string> &customs,
               size_t index)
{
    const uint32_t oi = r.get_u32(t, kOpIndex, 0);
    if (oi >= codes.size())
        return bad(err, "operator " + std::to_string(index) + ": opcode index out of range");
    const int code = codes[oi];
    GOp op;
    op.in = r.ints(t, kOpInputs);
    op.out = r.ints(t, kOpOutputs);
    const uint32_t opt_type = r.get_u8(t, kOpOptionsType, kOptNone);
    const Table opt = r.child(t, kOpOptions, "options");
    if (r.failed())
        return bad(err, r.error());
    const std::string where = "operator " + std::to_string(index) + " (" + op_label(code) + ")";
    auto options = [&](uint32_t want) { return opt_type == want || opt_type == kOptNone; };
    auto act = [&](uint32_t a) {
        if (map_activation(a, &op.act))
            return 0;
        return unsup(err, where + ": fused activation " + std::to_string(a) + " not supported");
    };
    auto weights_shape = [&](int k) -> const std::vector<int> * {
        if (op.in.size() < 2 || op.in[size_t(k)] < 0 || size_t(op.in[size_t(k)]) >= g.tensors.size())
            return nullptr;
        return &g.tensors[size_t(op.in[size_t(k)])].shape;
    };

    switch (code) {
    case kConv2D:
    case kDepthwiseConv2D: {
        const bool dw = code == kDepthwiseConv2D;
        if (!options(dw ? kOptDepthwiseConv2D : kOptConv2D))
            return bad(err, where + ": wrong options");
        op.kind = dw ? GOpKind::DepthwiseConv : GOpKind::Conv;
        const uint32_t padding = r.get_u8(opt, 0, 0);
        op.stride_w = r.get_i32(opt, 1, 0);
        op.stride_h = r.get_i32(opt, 2, 0);
        const int act_slot = dw ? 4 : 3;
        if (int rc = act(r.get_u8(opt, act_slot, 0)))
            return rc;
        const int dil_w = r.get_i32(opt, act_slot + 1, 1), dil_h = r.get_i32(opt, act_slot + 2, 1);
        if (dil_w != 1 || dil_h != 1)
            return unsup(err, where + ": dilation not supported");
        if (op.in.size() == 2)
            op.in.push_back(-1);
        const std::vector<int> *w = weights_shape(1);
        if (op.in.size() != 3 || !w || w->size() != 4)
            return bad(err, where + ": needs input, 4-D weights and optional bias");
        if (int rc = window(op, padding, op.in[0], (*w)[1], (*w)[2], where))
            return rc;
        break;
    }
    case kFullyConnected: {
        if (!options(kOptFullyConnected))
            return bad(err, where + ": wrong options");
        op.kind = GOpKind::FullyConnected;
        if (int rc = act(r.get_u8(opt, 0, 0)))
            return rc;
        if (r.get_u8(opt, 1, 0) != 0)
            return unsup(err, where + ": shuffled weights not supported");
        if (op.in.size() == 2)
            op.in.push_back(-1);
        if (op.in.size() != 3)
            return bad(err, where + ": needs input, weights and optional bias");
        break;
    }
    case kAveragePool2D:
    case kMaxPool2D: {
        if (!options(kOptPool2D))
            return bad(err, where + ": wrong options");
        op.kind = code == kAveragePool2D ? GOpKind::AvgPool : GOpKind::MaxPool;
        const uint32_t padding = r.get_u8(opt, 0, 0);
        op.stride_w = r.get_i32(opt, 1, 0);
        op.stride_h = r.get_i32(opt, 2, 0);
        op.filter_w = r.get_i32(opt, 3, 0);
        op.filter_h = r.get_i32(opt, 4, 0);
        if (int rc = act(r.get_u8(opt, 5, 0)))
            return rc;
        if (op.in.size() != 1)
            return bad(err, where + ": needs one input");
        if (int rc = window(op, padding, op.in[0], op.filter_h, op.filter_w, where))
            return rc;
        break;
    }
    case kAdd:
        if (!options(kOptAdd))
            return bad(err, where + ": wrong options");
        op.kind = GOpKind::Add;
        if (int rc = act(r.get_u8(opt, 0, 0)))
            return rc;
        break;
    case kConcatenation: {
        if (!options(kOptConcatenation))
            return bad(err, where + ": wrong options");
        op.kind = GOpKind::Concat;
        op.axis = r.get_i32(opt, 0, 0);
        if (int rc = act(r.get_u8(opt, 1, 0)))
            return rc;
        if (op.out.size() == 1 && op.out[0] >= 0 && size_t(op.out[0]) < g.tensors.size() && op.axis < 0)
            op.axis += int(g.tensors[size_t(op.out[0])].shape.size());
        break;
    }
    case kReshape:
    case kSqueeze:
        if (!options(code == kReshape ? kOptReshape : kOptSqueeze))
            return bad(err, where + ": wrong options");
        op.kind = GOpKind::Reshape;
        if (op.in.empty() || op.in.size() > 2)
            return bad(err, where + ": needs one data input");
        op.in.resize(1);   // the shape operand is implied by the output tensor
        break;
    case kSoftmax:
        if (!options(kOptSoftmax))
            return bad(err, where + ": wrong options");
        op.kind = GOpKind::Softmax;
        op.beta = r.get_f32(opt, 0, 0.0f);
        break;
    case kCustom:
        return unsup(err, "operator " + std::to_string(index) + ": custom operator " + customs[oi] +
                              " not supported");
    default: return unsup(err, where + ": not supported");
    }
    if (r.failed())
        return bad(err, r.error());
    g.ops.push_back(op);
    return 0;
}

}  // namespace

int load_tflite(const uint8_t *data, size_t size, Graph &g, std::string *err)
{
    g = Graph{};
    if (!data || size < 8)
        return bad(err, "file too short for a TFLite model");
    if (std::memcmp(data + 4, "TFL3", 4) != 0)
        return bad(err, "not a TFLite model (no TFL3 identifier)");
    Reader r(data, size);
    const Table model = r.table(r.u32(0), "model");
    if (!model.valid)
        return bad(err, r.error());
    const uint32_t version = r.get_u32(model, kModelVersion, 0);
    if (version != 3)
        return unsup(err, "schema version " + std::to_string(version) + " (expected 3)");

    const Vec opcode_list = r.vec(model, kModelOpcodes, 4);
    std::vector<int> codes(opcode_list.len);
    std::vector<std::string> customs(opcode_list.len);
    for (uint32_t i = 0; i < opcode_list.len; i++) {
        const Table oc = r.vec_table(opcode_list, i, "operator code");
        const int deprecated = int8_t(r.get_u8(oc, kOpcodeDeprecated, 0));
        codes[i] = std::max(r.get_i32(oc, kOpcodeBuiltin, 0), deprecated);
        customs[i] = r.str(oc, kOpcodeCustom);
        if (r.failed())
            return bad(err, r.error());
    }

    const Vec subgraphs = r.vec(model, kModelSubgraphs, 4);
    const Vec buffers = r.vec(model, kModelBuffers, 4);
    if (r.failed())
        return bad(err, r.error());
    if (subgraphs.len < 1)
        return bad(err, "model has no subgraph");
    const Table sg = r.vec_table(subgraphs, 0, "subgraph");
    const Vec tensor_list = r.vec(sg, kSgTensors, 4);
    const Vec op_list = r.vec(sg, kSgOperators, 4);
    if (r.failed())
        return bad(err, r.error());

    Loader l{r, g, err, {}};
    if (int rc = l.tensors(tensor_list, buffers, size))
        return rc;
    g.inputs = r.ints(sg, kSgInputs);
    g.outputs = r.ints(sg, kSgOutputs);
    for (uint32_t i = 0; i < op_list.len; i++) {
        const Table ot = r.vec_table(op_list, i, "operator");
        if (r.failed())
            return bad(err, r.error());
        if (int rc = l.op(ot, codes, customs, i))
            return rc;
    }
    if (r.failed())
        return bad(err, r.error());

    // Per-channel quantisation only on conv weights (along the output
    // channels) and their biases (ignored there).
    std::vector<char> allowed(g.tensors.size(), 0);
    for (const GOp &op : g.ops) {
        const bool conv = op.kind == GOpKind::Conv || op.kind == GOpKind::FullyConnected;
        if (!conv && op.kind != GOpKind::DepthwiseConv)
            continue;
        for (size_t k = 1; k < op.in.size() && k < 3; k++) {
            const int t = op.in[k];
            if (t < 0 || size_t(t) >= g.tensors.size())
                continue;
            const int want = k == 1 && !conv ? 3 : 0;
            if (!g.tensors[size_t(t)].channel_scale.empty() && l.quant_dim[size_t(t)] != want)
                return unsup(err, "tensor " + std::to_string(t) + ": per-channel scales along dimension " +
                                      std::to_string(l.quant_dim[size_t(t)]) + " not supported");
            allowed[size_t(t)] = 1;
        }
    }
    for (size_t t = 0; t < g.tensors.size(); t++)
        if (!g.tensors[t].channel_scale.empty() && !allowed[t])
            return unsup(err, "tensor " + std::to_string(t) + ": per-channel quantisation outside conv weights");
    return check_graph(g, err);
}

int load_tflite_file(const std::string &path, Graph &g, std::string *err)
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
    return load_tflite(data.data(), data.size(), g, err);
}

}  // namespace rknpu
