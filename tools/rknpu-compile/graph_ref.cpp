// SPDX-License-Identifier: Apache-2.0
// Portions Copyright The TensorFlow Authors.
// Modified for OneKVM by OneKVM contributors; see NOTICE.
// run_reference: a Graph through the TFLite reference kernels, bit exact.
// Conv and depthwise go through rknpu_ref::conv_tflite, pooling, add,
// concatenation and softmax through cpu_ops. Fully connected and the int8
// per-channel conv are transcribed here from TensorFlow Lite (Apache-2.0):
// reference_ops / reference_integer_ops FullyConnected (whose reference
// kernels requantise in double: round(acc * s_in * s_w / s_out)) and
// reference_integer_ops ConvPerChannel / DepthwiseConvPerChannel.
#include "cpu_ops.h"
#include "graph.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>

namespace rknpu {

using rknpu_ref::ConvSpec;

namespace {

int fail(std::string *err, int rc, const std::string &m)
{
    if (err)
        *err = m;
    return rc;
}

std::vector<int32_t> bias_values(const Graph &g, int t)
{
    std::vector<int32_t> b;
    if (t < 0)
        return b;
    const std::vector<uint8_t> &d = g.tensors[size_t(t)].data;
    b.resize(d.size() / 4);
    for (size_t i = 0; i < b.size(); i++)
        b[i] = int32_t(uint32_t(d[4 * i]) | uint32_t(d[4 * i + 1]) << 8 | uint32_t(d[4 * i + 2]) << 16 |
                       uint32_t(d[4 * i + 3]) << 24);
    return b;
}

uint8_t store(bool is_signed, int32_t v) { return is_signed ? uint8_t(int8_t(v)) : uint8_t(v); }

// ConvPerChannel / DepthwiseConvPerChannel: weights zero point 0, one
// multiplier per output channel from double(s_in) * s_w[c] / s_out.
void conv_per_channel(const ConvSpec &s, const std::vector<float> &scales, const uint8_t *in, const uint8_t *w,
                      const int32_t *bias, uint8_t *out)
{
    std::vector<int32_t> mult(size_t(s.out_c));
    std::vector<int> shift(size_t(s.out_c));
    for (int c = 0; c < s.out_c; c++)
        rknpu_ref::quantize_multiplier(
            double(s.input.scale) * double(scales[size_t(c)]) / double(s.output.scale), &mult[size_t(c)],
            &shift[size_t(c)]);
    int32_t lo, hi;
    rknpu_ref::activation_range(s, &lo, &hi);
    const int oh = s.out_h(), ow = s.out_w();
    for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
            for (int oc = 0; oc < s.out_c; oc++) {
                const int32_t acc = static_cast<int32_t>(rknpu_ref::accumulator(s, in, w, bias, oy, ox, oc));
                int32_t v = rknpu_ref::multiply_by_quantized_multiplier(acc, mult[size_t(oc)], shift[size_t(oc)]) +
                            s.output.zero_point;
                out[(size_t(oy) * ow + ox) * s.out_c + oc] = store(s.is_signed, std::min(std::max(v, lo), hi));
            }
}

// FullyConnected / FullyConnectedPerChannel of the reference kernels.
void fully_connected(const ConvSpec &s, const std::vector<float> &scales, const uint8_t *in, const uint8_t *w,
                     const int32_t *bias, uint8_t *out)
{
    int32_t lo, hi;
    rknpu_ref::activation_range(s, &lo, &hi);
    for (int oc = 0; oc < s.out_c; oc++) {
        const double ws = scales.empty() ? double(s.weights.scale) : double(scales[size_t(oc)]);
        const double effective_output_scale = double(s.input.scale) * ws / double(s.output.scale);
        const int32_t acc = static_cast<int32_t>(rknpu_ref::accumulator(s, in, w, bias, 0, 0, oc));
        double r = std::round(double(acc) * effective_output_scale);
        r = std::min(std::max(r, -2147483648.0), 2147483647.0);
        const int32_t v = static_cast<int32_t>(r) + s.output.zero_point;
        out[oc] = store(s.is_signed, std::min(std::max(v, lo), hi));
    }
}

// Right-aligned broadcast of a tensor to the output shape.
std::vector<uint8_t> broadcast(const std::vector<uint8_t> &v, const std::vector<int> &shape,
                               const std::vector<int> &to)
{
    size_t n = 1;
    for (int d : to)
        n *= size_t(d);
    if (shape == to)
        return v;
    std::vector<uint8_t> out(n);
    const size_t rank = to.size(), off = rank - shape.size();
    std::vector<size_t> stride(rank, 0);
    size_t s = 1;
    for (size_t i = rank; i-- > off;) {
        stride[i] = shape[i - off] == 1 ? 0 : s;
        s *= size_t(shape[i - off]);
    }
    std::vector<int> idx(rank, 0);
    for (size_t i = 0; i < n; i++) {
        size_t src = 0;
        for (size_t d = 0; d < rank; d++)
            src += size_t(idx[d]) * stride[d];
        out[i] = v[src];
        for (size_t d = rank; d-- > 0;) {
            if (++idx[d] < to[d])
                break;
            idx[d] = 0;
        }
    }
    return out;
}

int run_op(const Graph &g, size_t index, std::vector<std::vector<uint8_t>> &values, const ConvHook &hook,
           std::string *err)
{
    const GOp &op = g.ops[index];
    if (is_op16(g, op))
        return run_op16(g, op, values, err);
    auto value = [&](int t) -> const std::vector<uint8_t> & {
        const GTensor &x = g.tensors[size_t(t)];
        return x.is_const() ? x.data : values[size_t(t)];
    };
    const GTensor &y = g.tensors[size_t(op.out[0])];
    std::vector<uint8_t> &out = values[size_t(op.out[0])];
    out.assign(y.elements(), 0);
    const bool is_signed = y.type == GType::I8;

    switch (op.kind) {
    case GOpKind::Conv:
    case GOpKind::DepthwiseConv:
    case GOpKind::FullyConnected: {
        ConvSpec s;
        conv_spec(g, op, s);
        const GTensor &w = g.tensors[size_t(op.in[1])];
        const std::vector<int32_t> bias = bias_values(g, op.in[2]);
        const int32_t *b = bias.empty() ? nullptr : bias.data();
        const uint8_t *x = value(op.in[0]).data();
        if (hook && hook(index, s, x, w.data.data(), b, out.data()))
            return 0;
        if (op.kind == GOpKind::FullyConnected)
            fully_connected(s, w.channel_scale, x, w.data.data(), b, out.data());
        else if (!w.channel_scale.empty())
            conv_per_channel(s, w.channel_scale, x, w.data.data(), b, out.data());
        else
            rknpu_ref::conv_tflite(s, x, w.data.data(), b, out.data());
        return 0;
    }
    case GOpKind::AvgPool:
    case GOpKind::MaxPool: {
        const GTensor &x = g.tensors[size_t(op.in[0])];
        rknpu_ref::PoolParams p;
        p.filter_h = op.filter_h;
        p.filter_w = op.filter_w;
        p.stride_h = op.stride_h;
        p.stride_w = op.stride_w;
        p.pad_top = op.pad_top;
        p.pad_left = op.pad_left;
        p.act = op.act;
        (op.kind == GOpKind::AvgPool ? rknpu_ref::avg_pool : rknpu_ref::max_pool)(
            is_signed, y.q, x.shape[1], x.shape[2], x.shape[3], p, y.shape[1], y.shape[2], value(op.in[0]).data(),
            out.data());
        return 0;
    }
    case GOpKind::Add: {
        const GTensor &a = g.tensors[size_t(op.in[0])], &b = g.tensors[size_t(op.in[1])];
        const std::vector<uint8_t> va = broadcast(value(op.in[0]), a.shape, y.shape);
        const std::vector<uint8_t> vb = broadcast(value(op.in[1]), b.shape, y.shape);
        rknpu_ref::add(is_signed, a.q, b.q, y.q, op.act, out.size(), va.data(), vb.data(), out.data());
        return 0;
    }
    case GOpKind::Concat: {
        // Rank <= 4 (check_graph), viewed as 4-D with leading 1s.
        const int lead = 4 - int(y.shape.size());
        std::vector<const uint8_t *> ptrs;
        std::vector<std::array<int, 4>> dims;
        std::vector<rknpu_ref::Quant> qs;
        for (int t : op.in) {
            const std::vector<int> &sh = g.tensors[size_t(t)].shape;
            std::array<int, 4> d{1, 1, 1, 1};
            for (size_t k = 0; k < sh.size(); k++)
                d[size_t(lead) + k] = sh[k];
            dims.push_back(d);
            ptrs.push_back(value(t).data());
            qs.push_back(g.tensors[size_t(t)].q);
        }
        rknpu_ref::concat(is_signed, uint32_t(op.in.size()), ptrs.data(),
                          reinterpret_cast<const int(*)[4]>(dims.data()), qs.data(), op.axis + lead, y.q, out.data());
        return 0;
    }
    case GOpKind::Reshape: out = value(op.in[0]); return 0;
    case GOpKind::Softmax: {
        const GTensor &x = g.tensors[size_t(op.in[0])];
        const size_t depth = size_t(x.shape.back());
        rknpu_ref::softmax(is_signed, x.q, y.q, op.beta, x.elements() / depth, depth, value(op.in[0]).data(),
                           out.data());
        return 0;
    }
    default: break;
    }
    return fail(err, -EINVAL, "unknown op");
}

}  // namespace

int run_reference(const Graph &g, const std::vector<std::vector<uint8_t>> &inputs,
                  std::vector<std::vector<uint8_t>> &values, std::string *err)
{
    return run_reference(g, inputs, values, err, ConvHook());
}

int run_reference(const Graph &g, const std::vector<std::vector<uint8_t>> &inputs,
                  std::vector<std::vector<uint8_t>> &values, std::string *err, const ConvHook &hook)
{
    if (int rc = check_graph(g, err))
        return rc;
    if (inputs.size() != g.inputs.size())
        return fail(err, -EINVAL,
                    "graph has " + std::to_string(g.inputs.size()) + " inputs, got " + std::to_string(inputs.size()));
    values.assign(g.tensors.size(), {});
    for (size_t i = 0; i < g.inputs.size(); i++) {
        const GTensor &t = g.tensors[size_t(g.inputs[i])];
        if (inputs[i].size() != t.elements())
            return fail(err, -EINVAL,
                        "input " + std::to_string(i) + " (" + t.name + ") needs " + std::to_string(t.elements()) +
                            " bytes, got " + std::to_string(inputs[i].size()));
        values[size_t(g.inputs[i])] = inputs[i];
    }
    for (size_t i = 0; i < g.ops.size(); i++)
        if (int rc = run_op(g, i, values, hook, err))
            return rc;
    return 0;
}

}  // namespace rknpu
