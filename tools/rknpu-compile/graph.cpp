// SPDX-License-Identifier: MIT
// Graph helpers and the checks shared by the TFLite loader, the CPU
// reference and the compiler. The acceptance rules mirror what the TFLite
// kernels' Prepare() functions enforce (TensorFlow Lite, Apache-2.0).
#include "graph.h"

#include "cpu_ops.h"

#include <cerrno>
#include <cmath>
#include <string>

namespace rknpu {

using rknpu_ref::Activation;
using rknpu_ref::ConvSpec;

namespace {

// Largest tensor the checks accept; keeps every size computation in range.
constexpr uint64_t kMaxElements = uint64_t(1) << 28;
constexpr int kMaxRank = 8;
constexpr int kMaxWindow = 1 << 12;   // kernel / pooling window side
constexpr int kMaxStridePad = 1 << 16;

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

bool quantized(const GTensor &t)
{
    return std::isfinite(t.q.scale) && t.q.scale > 0;
}

std::string shape_str(const std::vector<int> &s)
{
    std::string r = "[";
    for (size_t i = 0; i < s.size(); i++)
        r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

std::string tname(const Graph &g, int t)
{
    return "tensor " + std::to_string(t) + " (" + g.tensors[size_t(t)].name + ")";
}

int check_tensor(const Graph &g, int index, std::string *err)
{
    const GTensor &t = g.tensors[size_t(index)];
    if (t.shape.size() > size_t(kMaxRank))
        return unsup(err, tname(g, index) + ": rank above 8");
    uint64_t n = 1;
    for (int d : t.shape) {
        if (d < 1)
            return unsup(err, tname(g, index) + ": empty or dynamic shape " + shape_str(t.shape));
        if (n * uint64_t(d) > kMaxElements)
            return unsup(err, tname(g, index) + ": too large " + shape_str(t.shape));
        n *= uint64_t(d);
    }
    if (t.is_const() && uint64_t(t.data.size()) != n * type_size(t.type))
        return bad(err, tname(g, index) + ": constant holds " + std::to_string(t.data.size()) + " bytes, shape " +
                            shape_str(t.shape) + " needs " + std::to_string(n * type_size(t.type)));
    if (t.type == GType::U8 && (t.q.zero_point < 0 || t.q.zero_point > 255))
        return bad(err, tname(g, index) + ": zero point out of range");
    if (t.type == GType::I8 && (t.q.zero_point < -128 || t.q.zero_point > 127))
        return bad(err, tname(g, index) + ": zero point out of range");
    if (t.type == GType::I16 && (t.q.zero_point < -32768 || t.q.zero_point > 32767))
        return bad(err, tname(g, index) + ": zero point out of range");
    for (float s : t.channel_scale)
        if (!std::isfinite(s) || !(s > 0))
            return bad(err, tname(g, index) + ": channel scales must be positive");
    if (!std::isfinite(t.q.scale) || t.q.scale < 0)
        return bad(err, tname(g, index) + ": bad scale");
    return 0;
}

bool is_8bit(GType t) { return t == GType::U8 || t == GType::I8; }

bool nhwc(const GTensor &t) { return t.shape.size() == 4 && t.shape[0] == 1; }

// TFLite's broadcast of two shapes (right aligned, 1 stretches).
bool broadcast_shape(const std::vector<int> &a, const std::vector<int> &b, std::vector<int> &out)
{
    const size_t n = std::max(a.size(), b.size());
    out.assign(n, 1);
    for (size_t i = 0; i < n; i++) {
        const int da = i < n - a.size() ? 1 : a[i - (n - a.size())];
        const int db = i < n - b.size() ? 1 : b[i - (n - b.size())];
        if (da != db && da != 1 && db != 1)
            return false;
        out[i] = da == 1 ? db : da;
    }
    return true;
}

int check_conv(const Graph &g, const GOp &op, size_t index, std::string *err)
{
    const std::string where = std::string(op_name(op.kind)) + " op " + std::to_string(index);
    if (op.in.size() != 3 || op.out.size() != 1)
        return bad(err, where + ": needs input, weights, bias and one output");
    const GTensor &x = g.tensors[size_t(op.in[0])], &w = g.tensors[size_t(op.in[1])];
    const GTensor &y = g.tensors[size_t(op.out[0])];
    if (!is_8bit(x.type) || w.type != x.type || y.type != x.type)
        return unsup(err, where + ": input, weights and output must all be u8 or all i8");
    if (!w.is_const())
        return unsup(err, where + ": weights must be constant");
    if (!quantized(x) || !quantized(w) || !quantized(y))
        return bad(err, where + ": input, weights and output need a scale");
    ConvSpec s;
    if (!conv_spec(g, op, s))
        return bad(err, where + ": bad shapes");
    const bool fc = op.kind == GOpKind::FullyConnected;
    if (fc) {
        if (w.shape.size() != 2)
            return bad(err, where + ": weights must be [out, in]");
        if (x.elements() != size_t(s.in_c))
            return unsup(err, where + ": input " + shape_str(x.shape) + " is not one batch of " +
                                  std::to_string(s.in_c));
        if (y.shape.empty() || y.shape.back() != s.out_c || y.elements() != size_t(s.out_c))
            return bad(err, where + ": output shape " + shape_str(y.shape));
    } else {
        if (!nhwc(x) || !nhwc(y) || w.shape.size() != 4)
            return bad(err, where + ": input/output must be [1,H,W,C], weights 4-D");
        if (op.kind == GOpKind::DepthwiseConv && (w.shape[0] != 1 || w.shape[3] != x.shape[3]))
            return unsup(err, where + ": only depth multiplier 1 (weights [1,H,W,C])");
        if (op.kind == GOpKind::Conv && w.shape[3] != x.shape[3])
            return unsup(err, where + ": weights " + shape_str(w.shape) + " do not match input channels" +
                                  " (grouped convolution)");
        if (op.stride_h > kMaxStridePad || op.stride_w > kMaxStridePad || op.pad_top > kMaxStridePad ||
            op.pad_left > kMaxStridePad || op.pad_bottom > kMaxStridePad || op.pad_right > kMaxStridePad ||
            s.k_h > kMaxWindow || s.k_w > kMaxWindow)
            return unsup(err, where + ": stride, padding or kernel too large");
        const std::string e = rknpu_ref::check(s);
        if (!e.empty())
            return bad(err, where + ": " + e);
        if (y.shape[1] != s.out_h() || y.shape[2] != s.out_w() || y.shape[3] != s.out_c)
            return bad(err, where + ": output " + shape_str(y.shape) + ", expected [1," + std::to_string(s.out_h()) +
                                "," + std::to_string(s.out_w()) + "," + std::to_string(s.out_c) + "]");
    }
    if (!w.channel_scale.empty()) {
        if (w.channel_scale.size() != size_t(s.out_c))
            return bad(err, where + ": " + std::to_string(w.channel_scale.size()) + " channel scales for " +
                                std::to_string(s.out_c) + " channels");
        if (x.type != GType::I8)
            return unsup(err, where + ": per-channel weights need i8 tensors");
    }
    // TFLite rejects (conv) or ignores (depthwise) an int8 weight zero point.
    if (x.type == GType::I8 && !fc && w.q.zero_point != 0)
        return unsup(err, where + ": i8 weights need zero point 0");
    if (op.in[2] >= 0) {
        const GTensor &b = g.tensors[size_t(op.in[2])];
        if (b.type != GType::I32 || !b.is_const() || b.elements() != size_t(s.out_c))
            return bad(err, where + ": bias must be constant i32 [" + std::to_string(s.out_c) + "]");
        if (b.q.zero_point != 0)
            return bad(err, where + ": bias zero point must be 0");
        // GetQuantizedConvolutionMultipler's bias scale check (u8 conv and
        // per-tensor fully connected only, as in TFLite).
        if (w.channel_scale.empty() && (fc || x.type == GType::U8)) {
            const double product = double(x.q.scale) * double(w.q.scale);
            if (std::abs(product - double(b.q.scale)) / double(y.q.scale) > 0.02)
                return bad(err, where + ": bias scale does not match input scale * weight scale");
        }
    }
    return 0;
}

int check_pool(const Graph &g, const GOp &op, const std::string &where, std::string *err)
{
    const GTensor &x = g.tensors[size_t(op.in[0])], &y = g.tensors[size_t(op.out[0])];
    if (!nhwc(x) || !nhwc(y) || x.shape[3] != y.shape[3])
        return bad(err, where + ": input/output must be [1,H,W,C] with equal C");
    if (op.filter_h < 1 || op.filter_w < 1 || op.filter_h > kMaxWindow || op.filter_w > kMaxWindow ||
        op.stride_h < 1 || op.stride_w < 1 || op.stride_h > kMaxStridePad || op.stride_w > kMaxStridePad)
        return bad(err, where + ": bad window or stride");
    // Every window must overlap the input (TFLite fails otherwise).
    if (op.pad_top < 0 || op.pad_left < 0 || op.pad_bottom < 0 || op.pad_right < 0 ||
        op.pad_top >= op.filter_h || op.pad_bottom >= op.filter_h || op.pad_left >= op.filter_w ||
        op.pad_right >= op.filter_w)
        return bad(err, where + ": padding must be smaller than the window");
    const int ph = x.shape[1] + op.pad_top + op.pad_bottom, pw = x.shape[2] + op.pad_left + op.pad_right;
    if (ph < op.filter_h || pw < op.filter_w)
        return bad(err, where + ": window larger than padded input");
    const int oh = (ph - op.filter_h) / op.stride_h + 1, ow = (pw - op.filter_w) / op.stride_w + 1;
    if (y.shape[1] != oh || y.shape[2] != ow)
        return bad(err, where + ": output " + shape_str(y.shape) + ", expected [1," + std::to_string(oh) + "," +
                            std::to_string(ow) + "," + std::to_string(x.shape[3]) + "]");
    return 0;
}

int check_op(const Graph &g, const GOp &op, size_t index, std::string *err)
{
    const std::string where = std::string(op_name(op.kind)) + " op " + std::to_string(index);
    if (is_op16(g, op))
        return check_op16(g, op, index, err);
    switch (op.kind) {
    case GOpKind::Conv:
    case GOpKind::DepthwiseConv:
    case GOpKind::FullyConnected: return check_conv(g, op, index, err);
    default: break;
    }
    if (op.out.size() != 1 || op.in.empty())
        return bad(err, where + ": needs inputs and one output");
    const GTensor &y = g.tensors[size_t(op.out[0])];
    for (int t : op.in)
        if (!is_8bit(g.tensors[size_t(t)].type) || g.tensors[size_t(t)].type != y.type)
            return unsup(err, where + ": tensors must all be u8 or all i8");
    if (!is_8bit(y.type))
        return unsup(err, where + ": tensors must be u8 or i8");
    const bool act_allowed = op.kind == GOpKind::AvgPool || op.kind == GOpKind::MaxPool || op.kind == GOpKind::Add;
    if (!act_allowed && op.act != Activation::None)
        return unsup(err, where + ": no fused activation allowed");
    if (act_allowed && op.act != Activation::None && !quantized(y))
        return bad(err, where + ": activation needs an output scale");

    switch (op.kind) {
    case GOpKind::AvgPool:
    case GOpKind::MaxPool:
        if (op.in.size() != 1)
            return bad(err, where + ": needs one input");
        return check_pool(g, op, where, err);
    case GOpKind::Add: {
        if (op.in.size() != 2)
            return bad(err, where + ": needs two inputs");
        const GTensor &a = g.tensors[size_t(op.in[0])], &b = g.tensors[size_t(op.in[1])];
        if (!quantized(a) || !quantized(b) || !quantized(y))
            return bad(err, where + ": inputs and output need a scale");
        std::vector<int> s;
        if (!broadcast_shape(a.shape, b.shape, s) || s != y.shape)
            return bad(err, where + ": shapes " + shape_str(a.shape) + " + " + shape_str(b.shape) + " -> " +
                                shape_str(y.shape));
        if (!rknpu_ref::add_supported(a.q, b.q, y.q))
            return unsup(err, where + ": output scale too small for the input scales");
        return 0;
    }
    case GOpKind::Concat: {
        const int rank = int(y.shape.size());
        if (rank > 4)
            return unsup(err, where + ": rank above 4");
        if (op.axis < 0 || op.axis >= rank)
            return bad(err, where + ": axis out of range");
        long long sum = 0;
        for (int t : op.in) {
            const GTensor &x = g.tensors[size_t(t)];
            if (int(x.shape.size()) != rank)
                return bad(err, where + ": inputs must have the output's rank");
            for (int d = 0; d < rank; d++)
                if (d != op.axis && x.shape[size_t(d)] != y.shape[size_t(d)])
                    return bad(err, where + ": input " + shape_str(x.shape) + " does not fit " + shape_str(y.shape));
            sum += x.shape[size_t(op.axis)];
            const bool same = x.q.scale == y.q.scale && x.q.zero_point == y.q.zero_point;
            if (!same && y.type == GType::I8)
                return unsup(err, where + ": i8 inputs must share the output quantisation (as in TFLite)");
            if (!same && (!quantized(x) || !quantized(y)))
                return bad(err, where + ": requantising needs scales");
        }
        if (sum != y.shape[size_t(op.axis)])
            return bad(err, where + ": axis sizes do not add up to the output");
        return 0;
    }
    case GOpKind::Reshape: {
        if (op.in.size() != 1)
            return bad(err, where + ": needs one input");
        if (g.tensors[size_t(op.in[0])].elements() != y.elements())
            return bad(err, where + ": element count changes");
        return 0;
    }
    case GOpKind::Softmax: {
        if (op.in.size() != 1)
            return bad(err, where + ": needs one input");
        const GTensor &x = g.tensors[size_t(op.in[0])];
        if (x.shape != y.shape || x.shape.empty())
            return bad(err, where + ": output shape must equal the input's");
        if (!quantized(x) || !std::isfinite(op.beta) || !(op.beta > 0))
            return bad(err, where + ": needs an input scale and beta > 0");
        if (y.type == GType::I8 &&
            (y.q.zero_point != -128 || std::abs(y.q.scale - 1.f / 256) > 0.001f * 1.f / 256))
            return unsup(err, where + ": i8 output must be scale 1/256, zero point -128");
        if (!rknpu_ref::softmax_supported(x.q, op.beta))
            return unsup(err, where + ": input scale * beta too small");
        return 0;
    }
    default: return bad(err, where + ": unknown op");
    }
}

}  // namespace

size_t GTensor::elements() const
{
    size_t n = 1;
    for (int d : shape)
        n *= d > 0 ? size_t(d) : 0;
    return n;
}

const char *op_name(GOpKind k)
{
    switch (k) {
    case GOpKind::Conv: return "Conv";
    case GOpKind::DepthwiseConv: return "DepthwiseConv";
    case GOpKind::FullyConnected: return "FullyConnected";
    case GOpKind::AvgPool: return "AvgPool";
    case GOpKind::MaxPool: return "MaxPool";
    case GOpKind::Add: return "Add";
    case GOpKind::Concat: return "Concat";
    case GOpKind::Reshape: return "Reshape";
    case GOpKind::Softmax: return "Softmax";
    case GOpKind::Normalize: return "Normalize";
    case GOpKind::Lut: return "Lut";
    case GOpKind::Mul: return "Mul";
    case GOpKind::GlobalAvgPool: return "GlobalAvgPool";
    case GOpKind::Resize: return "Resize";
    case GOpKind::DepthToSpace: return "DepthToSpace";
    case GOpKind::Requant: return "Requant";
    case GOpKind::Quantize: return "Quantize";
    case GOpKind::LayerNorm: return "LayerNorm";
    case GOpKind::Linear: return "Linear";
    case GOpKind::Attention: return "Attention";
    case GOpKind::Swish: return "Swish";
    case GOpKind::CtcBest: return "CtcBest";
    }
    return "?";
}

const char *type_name(GType t)
{
    switch (t) {
    case GType::U8: return "u8";
    case GType::I8: return "i8";
    case GType::I32: return "i32";
    case GType::I16: return "i16";
    case GType::F32: return "f32";
    }
    return "?";
}

size_t type_size(GType t)
{
    switch (t) {
    case GType::I16: return 2;
    case GType::I32:
    case GType::F32: return 4;
    default: return 1;
    }
}

bool conv_spec(const Graph &g, const GOp &op, ConvSpec &s)
{
    const bool fc = op.kind == GOpKind::FullyConnected;
    if ((op.kind != GOpKind::Conv && op.kind != GOpKind::DepthwiseConv && !fc) || op.in.size() < 2 ||
        op.out.size() != 1)
        return false;
    for (int t : {op.in[0], op.in[1], op.out[0]})
        if (t < 0 || size_t(t) >= g.tensors.size())
            return false;
    const GTensor &x = g.tensors[size_t(op.in[0])], &w = g.tensors[size_t(op.in[1])];
    const GTensor &y = g.tensors[size_t(op.out[0])];
    s = ConvSpec{};
    s.is_signed = x.type == GType::I8 || x.type == GType::I16;
    s.i16 = x.type == GType::I16;
    s.input = x.q;
    s.weights = w.q;
    s.output = y.q;
    s.act = op.act;
    if (fc) {
        if (w.shape.size() != 2)
            return false;
        s.in_h = s.in_w = 1;
        s.out_c = w.shape[0];
        s.in_c = w.shape[1];
        return true;
    }
    if (x.shape.size() != 4 || w.shape.size() != 4)
        return false;
    s.in_h = x.shape[1];
    s.in_w = x.shape[2];
    s.in_c = x.shape[3];
    s.depthwise = op.kind == GOpKind::DepthwiseConv;
    s.out_c = s.depthwise ? w.shape[3] : w.shape[0];
    s.k_h = w.shape[1];
    s.k_w = w.shape[2];
    s.stride_h = op.stride_h;
    s.stride_w = op.stride_w;
    s.pad_top = op.pad_top;
    s.pad_left = op.pad_left;
    s.pad_bottom = op.pad_bottom;
    s.pad_right = op.pad_right;
    return true;
}

int check_graph(const Graph &g, std::string *err)
{
    const int n = int(g.tensors.size());
    if (g.tensors.size() > size_t(1) << 24 || g.ops.size() > size_t(1) << 24)
        return unsup(err, "graph too large");
    for (int t = 0; t < n; t++)
        if (int rc = check_tensor(g, t, err))
            return rc;
    std::vector<char> ready(size_t(n), 0);
    for (int t = 0; t < n; t++)
        ready[size_t(t)] = g.tensors[size_t(t)].is_const();
    for (size_t i = 0; i < g.inputs.size(); i++) {
        const int t = g.inputs[i];
        if (t < 0 || t >= n)
            return bad(err, "graph input " + std::to_string(i) + " out of range");
        if (g.tensors[size_t(t)].is_const() || ready[size_t(t)])
            return bad(err, "graph input " + tname(g, t) + " is constant or listed twice");
        if (!is_8bit(g.tensors[size_t(t)].type))
            return unsup(err, "graph input " + tname(g, t) + " must be u8 or i8");
        ready[size_t(t)] = 1;
    }
    for (size_t i = 0; i < g.ops.size(); i++) {
        const GOp &op = g.ops[i];
        const std::string where = std::string(op_name(op.kind)) + " op " + std::to_string(i);
        const bool has_bias = op.kind == GOpKind::Conv || op.kind == GOpKind::DepthwiseConv ||
                              op.kind == GOpKind::FullyConnected;
        for (size_t k = 0; k < op.in.size(); k++) {
            const int t = op.in[k];
            if (t == -1 && has_bias && k == 2)
                continue;
            if (t < 0 || t >= n)
                return bad(err, where + ": input index " + std::to_string(t) + " out of range");
            if (!ready[size_t(t)])
                return bad(err, where + ": reads " + tname(g, t) + " before it is written");
        }
        for (int t : op.out) {
            if (t < 0 || t >= n)
                return bad(err, where + ": output index " + std::to_string(t) + " out of range");
            if (ready[size_t(t)])
                return bad(err, where + ": writes " + tname(g, t) + ", which is constant, an input or already written");
        }
        if (int rc = check_op(g, op, i, err))
            return rc;
        for (int t : op.out)
            ready[size_t(t)] = 1;
    }
    for (size_t i = 0; i < g.outputs.size(); i++) {
        const int t = g.outputs[i];
        if (t < 0 || t >= n || !ready[size_t(t)] || g.tensors[size_t(t)].is_const())
            return bad(err, "graph output " + std::to_string(i) + " is not computed");
    }
    return 0;
}

}  // namespace rknpu
