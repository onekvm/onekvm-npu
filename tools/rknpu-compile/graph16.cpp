// SPDX-License-Identifier: MIT
// Operators of 16-bit graphs: checks and the reference (cpu_ops16).
//
// Activations are i16 [1, H, W, C] with a scale and a zero point; the
// graph input is u8 and outputs may be f32. Each op carries its integer
// parameters (see graph.h); with x, y the input and output values, z their
// zero points:
//   Conv, DepthwiseConv  in: x, weights (i16 OHWI / 1HWC, zero point 0),
//                        bias (i32 or -1). conv16 with cvt_scale/cvt_shift,
//                        clamp_lo/clamp_hi; the output zero point is a
//                        multiple of 128. Runs on the NPU when it can.
//   Normalize            in: x (u8), tables (i16 [C x 256]).
//                        y[p][c] = tables[c * 256 + x[p][c]].
//   Lut                  in: x, table (i16 or f32, 32768 entries). y has
//                        the table's type: table[x - kQ16Min].
//   Add                  in: a, b (same shape). add16 with mult[0], mult[1]
//                        (one shift), clamp_lo/clamp_hi.
//   Mul                  in: x [1, H, W, C], s [1, 1, 1, C]. mul16_channel
//                        with mult[0].
//   GlobalAvgPool        [1, H, W, C] -> [1, 1, 1, C]; mult[0] includes
//                        1 / (H * W).
//   Resize               nearest, integer factors factor_h, factor_w; same
//                        quantisation in and out.
//   DepthToSpace         CRD, block factor_h; same quantisation.
//   Requant              requant16 with mult[0].
//   Concat               channels (axis 3); every input has the output's
//                        quantisation (the importer requantises first).
//   AvgPool              i16, no padding: avg_pool16 with filter_h/w,
//                        stride_h/w, mult[0] (includes 1 / (kh * kw)).
// Float operators (cpu_opsf.h) on f32 [1, 1, R, C] tensors:
//   Quantize             f32 -> i16 of as many elements (quant16_f32 with
//                        the output's quantisation).
//   LayerNorm            in: x, gamma, beta (f32 [C]); eps.
//   Linear               in: x [1, 1, R, K], weights (f32 [1, 1, N, K]),
//                        bias (f32 [N] or -1) -> [1, 1, R, N].
//   Attention            qkv [1, 1, T, 3D] -> [1, 1, T, D]; heads, scale.
//   Swish                x * sigmoid(x).
//   Add                  f32 inputs and output of one shape.
//   CtcBest              in: x (i16 [1, H, W, C]), table (f32, 32768
//                        entries); out: prob, index (f32 [1, H, W, 1]).
#include "graph.h"

#include "cpu_opsf.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>

namespace rknpu {

using rknpu_ref::kQ16Max;
using rknpu_ref::kQ16Min;

namespace {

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

bool nhwc(const GTensor &t) { return t.shape.size() == 4 && t.shape[0] == 1; }

bool quantized(const GTensor &t) { return std::isfinite(t.q.scale) && t.q.scale > 0; }

// An i16 activation.
bool act16(const GTensor &t) { return t.type == GType::I16 && nhwc(t) && !t.is_const() && quantized(t); }

// An f32 activation [1, 1, R, C].
bool act32(const GTensor &t) { return t.type == GType::F32 && nhwc(t) && t.shape[1] == 1 && !t.is_const(); }

bool const32(const GTensor &t, size_t elements)
{
    return t.type == GType::F32 && t.is_const() && t.elements() == elements;
}

bool same_quant(const GTensor &a, const GTensor &b)
{
    return a.q.scale == b.q.scale && a.q.zero_point == b.q.zero_point;
}

bool mult_ok(const rknpu_ref::Mult16 &m) { return m.m >= 0 && m.k >= 0 && m.k <= 62; }

bool clamp_ok(const GOp &op) { return kQ16Min <= op.clamp_lo && op.clamp_lo <= op.clamp_hi && op.clamp_hi <= kQ16Max; }

std::vector<int32_t> bias_values(const Graph &g, int t)
{
    std::vector<int32_t> b;
    if (t < 0)
        return b;
    const std::vector<uint8_t> &d = g.tensors[size_t(t)].data;
    b.resize(d.size() / 4);
    std::memcpy(b.data(), d.data(), b.size() * 4);
    return b;
}

int check_conv16(const Graph &g, const GOp &op, const std::string &where, std::string *err)
{
    if (op.in.size() != 3)
        return bad(err, where + ": needs input, weights and bias");
    const GTensor &x = g.tensors[size_t(op.in[0])], &w = g.tensors[size_t(op.in[1])];
    const GTensor &y = g.tensors[size_t(op.out[0])];
    if (!act16(x) || !act16(y))
        return bad(err, where + ": input and output must be i16 [1,H,W,C] with a scale");
    if (w.type != GType::I16 || !w.is_const() || w.shape.size() != 4 || !w.channel_scale.empty() ||
        w.q.zero_point != 0 || !quantized(w))
        return bad(err, where + ": weights must be constant per-tensor i16 with zero point 0");
    if (op.kind == GOpKind::DepthwiseConv ? w.shape[0] != 1 || w.shape[3] != x.shape[3] : w.shape[3] != x.shape[3])
        return unsup(err, where + ": weights do not match the input channels");
    if (op.stride_h < 1 || op.stride_w < 1 || op.stride_h > 64 || op.stride_w > 64 || op.pad_top < 0 ||
        op.pad_left < 0 || op.pad_bottom < 0 || op.pad_right < 0 || op.pad_top > 64 || op.pad_left > 64 ||
        op.pad_bottom > 64 || op.pad_right > 64 || w.shape[1] > 64 || w.shape[2] > 64)
        return unsup(err, where + ": stride, padding or kernel too large");
    rknpu_ref::ConvSpec s;
    if (!conv_spec(g, op, s))
        return bad(err, where + ": bad shapes");
    const std::string e = rknpu_ref::check(s);
    if (!e.empty())
        return bad(err, where + ": " + e);
    if (y.shape[1] != s.out_h() || y.shape[2] != s.out_w() || y.shape[3] != s.out_c)
        return bad(err, where + ": output shape");
    if (y.q.zero_point % 128)
        return bad(err, where + ": output zero point must be a multiple of 128");
    if (!op.cvt_scale || op.cvt_scale > 0xffff || op.cvt_shift > 60 || !clamp_ok(op))
        return bad(err, where + ": requantisation or clamp out of range");
    if (op.in[2] >= 0) {
        const GTensor &b = g.tensors[size_t(op.in[2])];
        if (b.type != GType::I32 || !b.is_const() || b.elements() != size_t(s.out_c))
            return bad(err, where + ": bias must be constant i32 [" + std::to_string(s.out_c) + "]");
    }
    return 0;
}

}  // namespace

bool is_op16(const Graph &g, const GOp &op)
{
    switch (op.kind) {
    case GOpKind::Normalize:
    case GOpKind::Lut:
    case GOpKind::Mul:
    case GOpKind::GlobalAvgPool:
    case GOpKind::Resize:
    case GOpKind::DepthToSpace:
    case GOpKind::Requant:
    case GOpKind::Quantize:
    case GOpKind::LayerNorm:
    case GOpKind::Linear:
    case GOpKind::Attention:
    case GOpKind::Swish:
    case GOpKind::CtcBest: return true;
    default: break;
    }
    auto wide = [&](int t) {
        return t >= 0 && size_t(t) < g.tensors.size() &&
               (g.tensors[size_t(t)].type == GType::I16 || g.tensors[size_t(t)].type == GType::F32);
    };
    for (int t : op.in)
        if (wide(t))
            return true;
    for (int t : op.out)
        if (wide(t))
            return true;
    return false;
}

rknpu_ref::Conv16 conv16_params(const Graph &g, const GOp &op)
{
    const GTensor &x = g.tensors[size_t(op.in[0])], &w = g.tensors[size_t(op.in[1])];
    const GTensor &y = g.tensors[size_t(op.out[0])];
    rknpu_ref::Conv16 p;
    p.in_h = x.shape[1];
    p.in_w = x.shape[2];
    p.in_c = x.shape[3];
    p.out_c = y.shape[3];
    p.k_h = w.shape[1];
    p.k_w = w.shape[2];
    p.stride_h = op.stride_h;
    p.stride_w = op.stride_w;
    p.pad_top = op.pad_top;
    p.pad_left = op.pad_left;
    p.pad_bottom = op.pad_bottom;
    p.pad_right = op.pad_right;
    p.depthwise = op.kind == GOpKind::DepthwiseConv;
    p.in_zp = x.q.zero_point;
    p.out_zp = y.q.zero_point;
    p.scale = op.cvt_scale;
    p.shift = op.cvt_shift;
    p.out_min = op.clamp_lo;
    p.out_max = op.clamp_hi;
    return p;
}

int check_op16(const Graph &g, const GOp &op, size_t index, std::string *err)
{
    const std::string where = std::string(op_name(op.kind)) + " op " + std::to_string(index);
    if (op.out.size() != (op.kind == GOpKind::CtcBest ? 2u : 1u) || op.in.empty())
        return bad(err, where + ": needs inputs and one output (CtcBest: two)");
    if (op.act != rknpu_ref::Activation::None)
        return unsup(err, where + ": no fused activation in 16-bit graphs (use the clamp)");
    const GTensor &y = g.tensors[size_t(op.out[0])];
    auto in = [&](size_t k) -> const GTensor & { return g.tensors[size_t(op.in[k])]; };
    auto need = [&](size_t n) { return op.in.size() == n; };
    switch (op.kind) {
    case GOpKind::Conv:
    case GOpKind::DepthwiseConv: return check_conv16(g, op, where, err);
    case GOpKind::Normalize: {
        if (!need(2))
            return bad(err, where + ": needs input and tables");
        const GTensor &x = in(0), &t = in(1);
        if (x.type != GType::U8 || !nhwc(x) || x.is_const() || !act16(y) || y.shape != x.shape)
            return bad(err, where + ": u8 [1,H,W,C] -> i16 of the same shape");
        if (t.type != GType::I16 || !t.is_const() || t.elements() != size_t(x.shape[3]) * 256)
            return bad(err, where + ": tables must be constant i16 [C x 256]");
        return 0;
    }
    case GOpKind::Lut: {
        if (!need(2))
            return bad(err, where + ": needs input and table");
        const GTensor &x = in(0), &t = in(1);
        if (!act16(x) || !t.is_const() || t.elements() != 32768 || (t.type != GType::I16 && t.type != GType::F32))
            return bad(err, where + ": i16 input, constant i16 or f32 table of 32768 entries");
        if (y.type != t.type || y.shape != x.shape || (y.type == GType::I16 && !act16(y)))
            return bad(err, where + ": output must have the table's type and the input's shape");
        return 0;
    }
    case GOpKind::Add:
        if (y.type == GType::F32) {
            if (!need(2) || !act32(in(0)) || !act32(in(1)) || !act32(y) || in(0).shape != y.shape ||
                in(1).shape != y.shape)
                return bad(err, where + ": f32 inputs and output of one shape");
            return 0;
        }
        if (!need(2) || !act16(in(0)) || !act16(in(1)) || !act16(y) || in(0).shape != y.shape ||
            in(1).shape != y.shape)
            return bad(err, where + ": i16 inputs and output of one shape");
        if (op.mult.size() != 2 || !mult_ok(op.mult[0]) || !mult_ok(op.mult[1]) || op.mult[0].k != op.mult[1].k ||
            !clamp_ok(op))
            return bad(err, where + ": multipliers or clamp");
        return 0;
    case GOpKind::Mul: {
        if (!need(2) || !act16(in(0)) || !act16(in(1)) || !act16(y) || in(0).shape != y.shape)
            return bad(err, where + ": i16 tensors, output shaped as the input");
        const std::vector<int> cs{1, 1, 1, y.shape[3]};
        if (in(1).shape != cs)
            return unsup(err, where + ": only a [1,1,1,C] second input");
        if (op.mult.size() != 1 || !mult_ok(op.mult[0]))
            return bad(err, where + ": multiplier");
        return 0;
    }
    case GOpKind::GlobalAvgPool: {
        if (!need(1) || !act16(in(0)) || !act16(y))
            return bad(err, where + ": i16 input and output");
        const std::vector<int> cs{1, 1, 1, in(0).shape[3]};
        if (y.shape != cs)
            return bad(err, where + ": output must be [1,1,1,C]");
        if (op.mult.size() != 1 || !mult_ok(op.mult[0]))
            return bad(err, where + ": multiplier");
        return 0;
    }
    case GOpKind::Resize:
    case GOpKind::DepthToSpace: {
        if (!need(1) || !act16(in(0)) || !act16(y) || !same_quant(in(0), y))
            return bad(err, where + ": i16 input and output with one quantisation");
        const GTensor &x = in(0);
        const bool d2s = op.kind == GOpKind::DepthToSpace;
        const int fh = op.factor_h, fw = d2s ? op.factor_h : op.factor_w;
        if (fh < 1 || fw < 1 || fh > 64 || fw > 64 || (d2s && x.shape[3] % (fh * fw)))
            return bad(err, where + ": factors");
        const std::vector<int> ys{1, x.shape[1] * fh, x.shape[2] * fw, d2s ? x.shape[3] / (fh * fw) : x.shape[3]};
        if (y.shape != ys)
            return bad(err, where + ": output shape");
        return 0;
    }
    case GOpKind::Requant:
        if (!need(1) || !act16(in(0)) || !act16(y) || in(0).shape != y.shape)
            return bad(err, where + ": i16 input and output of one shape");
        if (op.mult.size() != 1 || !mult_ok(op.mult[0]))
            return bad(err, where + ": multiplier");
        return 0;
    case GOpKind::Concat: {
        if (!act16(y) || op.axis != 3)
            return unsup(err, where + ": i16 concat along channels only");
        int sum = 0;
        for (size_t k = 0; k < op.in.size(); k++) {
            const GTensor &x = in(k);
            if (!act16(x) || !same_quant(x, y) || x.shape[1] != y.shape[1] || x.shape[2] != y.shape[2])
                return bad(err, where + ": inputs must be i16 with the output's quantisation and size");
            sum += x.shape[3];
        }
        if (sum != y.shape[3])
            return bad(err, where + ": channels do not add up");
        return 0;
    }
    case GOpKind::AvgPool: {
        if (!need(1) || !act16(in(0)) || !act16(y))
            return bad(err, where + ": i16 input and output");
        const GTensor &x = in(0);
        if (op.pad_top || op.pad_left || op.pad_bottom || op.pad_right)
            return unsup(err, where + ": padding");
        if (op.filter_h < 1 || op.filter_w < 1 || op.stride_h < 1 || op.stride_w < 1 || op.filter_h > 64 ||
            op.filter_w > 64 || op.stride_h > 64 || op.stride_w > 64 || op.filter_h > x.shape[1] ||
            op.filter_w > x.shape[2])
            return bad(err, where + ": window");
        const std::vector<int> ys{1, (x.shape[1] - op.filter_h) / op.stride_h + 1,
                                  (x.shape[2] - op.filter_w) / op.stride_w + 1, x.shape[3]};
        if (y.shape != ys)
            return bad(err, where + ": output shape");
        if (op.mult.size() != 1 || !mult_ok(op.mult[0]))
            return bad(err, where + ": multiplier");
        return 0;
    }
    case GOpKind::Quantize:
        if (!need(1) || in(0).type != GType::F32 || in(0).is_const() || !nhwc(in(0)) || !act16(y) ||
            in(0).elements() != y.elements())
            return bad(err, where + ": f32 input, i16 output of as many elements");
        return 0;
    case GOpKind::LayerNorm: {
        if (!need(3) || !act32(in(0)) || !act32(y) || in(0).shape != y.shape)
            return bad(err, where + ": f32 input and output of one shape");
        const size_t c = size_t(y.shape[3]);
        if (!const32(in(1), c) || !const32(in(2), c) || !std::isfinite(op.eps) || op.eps < 0)
            return bad(err, where + ": gamma, beta (f32 [C]) or eps");
        return 0;
    }
    case GOpKind::Linear: {
        if (!need(3) || !act32(in(0)) || !act32(y))
            return bad(err, where + ": f32 input and output");
        const GTensor &x = in(0), &w = in(1);
        if (w.type != GType::F32 || !w.is_const() || w.shape.size() != 4 || w.shape[0] != 1 || w.shape[1] != 1 ||
            w.shape[3] != x.shape[3])
            return bad(err, where + ": weights must be constant f32 [1, 1, N, K]");
        if (y.shape != std::vector<int>{1, 1, x.shape[2], w.shape[2]})
            return bad(err, where + ": output shape");
        if (op.in[2] >= 0 && !const32(in(2), size_t(w.shape[2])))
            return bad(err, where + ": bias must be constant f32 [N]");
        return 0;
    }
    case GOpKind::Attention:
        if (!need(1) || !act32(in(0)) || !act32(y) || in(0).shape[2] != y.shape[2] ||
            in(0).shape[3] != 3 * y.shape[3] || op.heads < 1 || y.shape[3] % op.heads ||
            !std::isfinite(op.scale) || !(op.scale > 0))
            return bad(err, where + ": qkv [1,1,T,3D] -> [1,1,T,D], heads dividing D, positive scale");
        return 0;
    case GOpKind::Swish:
        if (!need(1) || !act32(in(0)) || !act32(y) || in(0).shape != y.shape)
            return bad(err, where + ": f32 input and output of one shape");
        return 0;
    case GOpKind::CtcBest: {
        if (!need(2) || !act16(in(0)) || !const32(in(1), 32768))
            return bad(err, where + ": i16 input and an f32 table of 32768 entries");
        const std::vector<int> os{1, in(0).shape[1], in(0).shape[2], 1};
        for (int t : op.out)
            if (g.tensors[size_t(t)].type != GType::F32 || g.tensors[size_t(t)].shape != os)
                return bad(err, where + ": outputs must be f32 [1, H, W, 1]");
        return 0;
    }
    default: return unsup(err, where + ": not supported in 16-bit graphs");
    }
}

int run_op16(const Graph &g, const GOp &op, std::vector<std::vector<uint8_t>> &values, std::string *err)
{
    auto bytes = [&](int t) -> const uint8_t * {
        const GTensor &x = g.tensors[size_t(t)];
        return x.is_const() ? x.data.data() : values[size_t(t)].data();
    };
    auto i16 = [&](int t) { return reinterpret_cast<const int16_t *>(bytes(t)); };
    auto f32 = [&](int t) { return reinterpret_cast<const float *>(bytes(t)); };
    auto T = [&](size_t k) -> const GTensor & { return g.tensors[size_t(op.in[k])]; };
    const GTensor &y = g.tensors[size_t(op.out[0])];
    std::vector<uint8_t> &out = values[size_t(op.out[0])];
    out.assign(y.elements() * type_size(y.type), 0);
    int16_t *o = reinterpret_cast<int16_t *>(out.data());
    float *fo = reinterpret_cast<float *>(out.data());
    const int32_t zy = y.q.zero_point;
    switch (op.kind) {
    case GOpKind::Conv:
    case GOpKind::DepthwiseConv: {
        const std::vector<int32_t> bias = bias_values(g, op.in[2]);
        rknpu_ref::conv16(conv16_params(g, op), i16(op.in[0]), i16(op.in[1]), bias.empty() ? nullptr : bias.data(),
                          o);
        return 0;
    }
    case GOpKind::Normalize:
        rknpu_ref::normalize_u8(size_t(y.shape[1]) * size_t(y.shape[2]), y.shape[3], bytes(op.in[0]),
                                i16(op.in[1]), o);
        return 0;
    case GOpKind::Lut:
        if (y.type == GType::F32)
            rknpu_ref::lut16_f32(y.elements(), i16(op.in[0]), reinterpret_cast<const float *>(bytes(op.in[1])),
                                 reinterpret_cast<float *>(out.data()));
        else
            rknpu_ref::lut16(y.elements(), i16(op.in[0]), i16(op.in[1]), o);
        return 0;
    case GOpKind::Add:
        if (y.type == GType::F32) {
            rknpu_ref::add_f32(y.elements(), f32(op.in[0]), f32(op.in[1]), fo);
            return 0;
        }
        rknpu_ref::add16(y.elements(), i16(op.in[0]), T(0).q.zero_point, op.mult[0], i16(op.in[1]),
                         T(1).q.zero_point, op.mult[1], zy, op.clamp_lo, op.clamp_hi, o);
        return 0;
    case GOpKind::Mul:
        rknpu_ref::mul16_channel(size_t(y.shape[1]) * size_t(y.shape[2]), y.shape[3], i16(op.in[0]),
                                 T(0).q.zero_point, i16(op.in[1]), T(1).q.zero_point, op.mult[0], zy, o);
        return 0;
    case GOpKind::GlobalAvgPool:
        rknpu_ref::global_avg_pool16(T(0).shape[1], T(0).shape[2], T(0).shape[3], i16(op.in[0]), T(0).q.zero_point,
                                     op.mult[0], zy, o);
        return 0;
    case GOpKind::Resize:
        rknpu_ref::resize_nearest16(T(0).shape[1], T(0).shape[2], T(0).shape[3], op.factor_h, op.factor_w,
                                    i16(op.in[0]), o);
        return 0;
    case GOpKind::DepthToSpace:
        rknpu_ref::depth_to_space16(T(0).shape[1], T(0).shape[2], T(0).shape[3], op.factor_h, i16(op.in[0]), o);
        return 0;
    case GOpKind::Requant:
        rknpu_ref::requant16(y.elements(), i16(op.in[0]), T(0).q.zero_point, op.mult[0], zy, o);
        return 0;
    case GOpKind::Concat: {
        std::vector<const int16_t *> ins;
        std::vector<int> cs;
        std::vector<int32_t> zx(op.in.size(), 0);
        std::vector<rknpu_ref::Mult16> M(op.in.size());
        std::unique_ptr<bool[]> id(new bool[op.in.size()]);
        for (size_t k = 0; k < op.in.size(); k++) {
            ins.push_back(i16(op.in[k]));
            cs.push_back(T(k).shape[3]);
            id[k] = true;
        }
        rknpu_ref::concat16_channels(size_t(y.shape[1]) * size_t(y.shape[2]), uint32_t(ins.size()), ins.data(),
                                     cs.data(), zx.data(), M.data(), id.get(), zy, y.shape[3], o);
        return 0;
    }
    case GOpKind::AvgPool:
        rknpu_ref::avg_pool16(T(0).shape[1], T(0).shape[2], T(0).shape[3], op.filter_h, op.filter_w, op.stride_h,
                              op.stride_w, i16(op.in[0]), T(0).q.zero_point, op.mult[0], zy, o);
        return 0;
    case GOpKind::Quantize:
        rknpu_ref::quant16_f32(y.elements(), f32(op.in[0]), y.q.scale, zy, o);
        return 0;
    case GOpKind::LayerNorm:
        rknpu_ref::layernorm_f32(y.elements() / size_t(y.shape[3]), y.shape[3], f32(op.in[0]), f32(op.in[1]),
                                 f32(op.in[2]), op.eps, fo);
        return 0;
    case GOpKind::Linear:
        rknpu_ref::linear_f32(size_t(y.shape[2]), T(1).shape[3], T(1).shape[2], f32(op.in[0]), f32(op.in[1]),
                              op.in[2] >= 0 ? f32(op.in[2]) : nullptr, fo);
        return 0;
    case GOpKind::Attention: {
        std::vector<float> scratch(size_t(y.shape[2]));
        rknpu_ref::mha_f32(y.shape[2], op.heads, y.shape[3] / op.heads, f32(op.in[0]), op.scale, fo,
                           scratch.data());
        return 0;
    }
    case GOpKind::Swish:
        rknpu_ref::swish_f32(y.elements(), f32(op.in[0]), fo);
        return 0;
    case GOpKind::CtcBest: {
        std::vector<uint8_t> &o2 = values[size_t(op.out[1])];
        o2.assign(g.tensors[size_t(op.out[1])].elements() * 4, 0);
        rknpu_ref::ctc_best16(size_t(T(0).shape[1]) * size_t(T(0).shape[2]), T(0).shape[3], i16(op.in[0]),
                              f32(op.in[1]), fo, reinterpret_cast<float *>(o2.data()));
        return 0;
    }
    default: break;
    }
    if (err)
        *err = std::string(op_name(op.kind)) + ": not a 16-bit operator";
    return -EINVAL;
}

}  // namespace rknpu
