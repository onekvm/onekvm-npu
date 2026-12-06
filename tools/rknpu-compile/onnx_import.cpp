// SPDX-License-Identifier: MIT
// QDQ ONNX importer (see onnx_import.h). Operator semantics follow the ONNX
// operator specification (onnx.proto / Operators.md) and, for
// MultiHeadAttention, ONNX Runtime's contrib operator documentation.
#include "onnx_import.h"

#include "compiler.h"
#include "onnx_reader.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>

namespace rknpu {

using rknpu_ref::kQ16Max;
using rknpu_ref::kQ16Min;

namespace {

namespace ox = rknpu::onnx;

using Fn = std::function<double(double)>;

int16_t quantize16(double x, double s, int32_t z)
{
    // QuantizeLinear: round half to even, saturate (to the 15-bit domain).
    const double v = std::nearbyint(x / s) + z;
    return int16_t(std::min<double>(std::max<double>(v, kQ16Min), kQ16Max));
}

struct Importer {
    const ox::Model &m;
    const OnnxImportOptions &o;
    Graph &g;
    std::string *err;

    std::map<std::string, const ox::Tensor *> init;
    std::map<std::string, std::vector<size_t>> consumers;
    std::vector<char> done;
    std::map<std::string, int> quant;     // QuantizeLinear output -> graph tensor
    // A float ONNX value: the graph tensor holding its elements and where
    // each ONNX index lies in that tensor's (row-major) storage. Views
    // (Reshape, Transpose, Slice...) only change shape, stride and offset.
    // For an i16 tensor the value is f(dequantised element), f empty
    // meaning the identity: elementwise functions wait in f until something
    // needs the result (a QuantizeLinear makes them one Lut).
    struct Val {
        int t = -1;
        Fn f;
        std::vector<int64_t> shape, stride;   // stride 0 on unit dimensions
        int64_t offset = 0;
    };
    std::map<std::string, Val> val;
    std::map<std::string, std::vector<int>> final_out;   // graph output -> tensors already computed
    struct ConstDq {
        const ox::Tensor *q, *scale, *zp;
        int64_t axis;
    };
    std::map<std::string, ConstDq> cdq;   // DequantizeLinear of an initializer
    std::string model_input;

    Importer(const ox::Model &m_, const OnnxImportOptions &o_, Graph &g_, std::string *e)
        : m(m_), o(o_), g(g_), err(e)
    {
    }

    int fail(int rc, const std::string &why)
    {
        if (err)
            *err = why;
        return rc;
    }
    int bad(const std::string &why) { return fail(-EINVAL, why); }
    int unsup(const std::string &why) { return fail(-ENOTSUP, why); }

    static std::string where(const ox::Node &n) { return n.op_type + " " + n.name; }

    // Values of a numeric initializer as doubles.
    static bool values(const ox::Tensor *t, std::vector<double> &v)
    {
        if (!t)
            return false;
        const size_t n = t->elements();
        v.resize(n);
        const uint8_t *p = t->raw.data();
        for (size_t i = 0; i < n; i++) {
            switch (t->data_type) {
            case ox::FLOAT: { float f; std::memcpy(&f, p + 4 * i, 4); v[i] = f; break; }
            case ox::DOUBLE: std::memcpy(&v[i], p + 8 * i, 8); break;
            case ox::UINT8: v[i] = p[i]; break;
            case ox::INT8: v[i] = int8_t(p[i]); break;
            case ox::INT16: { int16_t x; std::memcpy(&x, p + 2 * i, 2); v[i] = x; break; }
            case ox::UINT16: { uint16_t x; std::memcpy(&x, p + 2 * i, 2); v[i] = x; break; }
            case ox::INT32: { int32_t x; std::memcpy(&x, p + 4 * i, 4); v[i] = x; break; }
            case ox::INT64: { int64_t x; std::memcpy(&x, p + 8 * i, 8); v[i] = double(x); break; }
            default: return false;
            }
        }
        return true;
    }

    const ox::Tensor *initializer(const std::string &name) const
    {
        auto it = init.find(name);
        return it == init.end() ? nullptr : it->second;
    }

    bool scalar(const std::string &name, double *out) const
    {
        std::vector<double> v;
        if (!values(initializer(name), v) || v.size() != 1)
            return false;
        *out = v[0];
        return true;
    }

    static int64_t attr_i(const ox::Node &n, const char *name, int64_t def)
    {
        const ox::Attribute *a = n.attr(name);
        return a ? a->i : def;
    }
    static float attr_f(const ox::Node &n, const char *name, float def)
    {
        const ox::Attribute *a = n.attr(name);
        return a ? a->f : def;
    }
    static std::string attr_s(const ox::Node &n, const char *name, const char *def)
    {
        const ox::Attribute *a = n.attr(name);
        return a ? a->s : def;
    }
    static std::vector<int64_t> attr_ints(const ox::Node &n, const char *name)
    {
        const ox::Attribute *a = n.attr(name);
        return a ? a->ints : std::vector<int64_t>();
    }

    // Scale and zero point of a QuantizeLinear / DequantizeLinear (per tensor).
    int qparams(const ox::Node &n, double *s, int32_t *z)
    {
        if (n.input.size() < 2 || !scalar(n.input[1], s) || !(*s > 0) || !std::isfinite(*s))
            return bad(where(n) + ": needs a positive scalar scale");
        double zv = 0;
        if (n.input.size() > 2 && !n.input[2].empty()) {
            const ox::Tensor *zt = initializer(n.input[2]);
            if (!zt || !scalar(n.input[2], &zv))
                return bad(where(n) + ": zero point");
            if (zt->data_type != ox::INT16)
                return unsup(where(n) + ": activations must be int16");
        } else {
            return unsup(where(n) + ": activations must be int16 (zero point missing)");
        }
        *z = int32_t(zv);
        return 0;
    }

    int new_tensor(const std::string &name, const std::vector<int> &shape, GType type, double s, int32_t z)
    {
        GTensor t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        t.q.scale = float(s);
        t.q.zero_point = z;
        g.tensors.push_back(std::move(t));
        return int(g.tensors.size() - 1);
    }

    int const_tensor(const std::string &name, const std::vector<int> &shape, GType type, const void *data,
                     size_t bytes, float scale = 0)
    {
        const int t = new_tensor(name, shape, type, scale, 0);
        const uint8_t *p = static_cast<const uint8_t *>(data);
        g.tensors[size_t(t)].data.assign(p, p + bytes);
        return t;
    }

    GOp &add_op(GOpKind k, std::vector<int> in, int out)
    {
        GOp op;
        op.kind = k;
        op.in = std::move(in);
        op.out = {out};
        g.ops.push_back(op);
        return g.ops.back();
    }

    const GTensor &T(int t) const { return g.tensors[size_t(t)]; }

    // The output quantisation of a compute node: its only consumer must be
    // a QuantizeLinear, which this marks done; returns the new tensor.
    int quantized_output(const ox::Node &n, const std::vector<int> &shape, int *out)
    {
        const std::string &y = n.output[0];
        auto it = consumers.find(y);
        if (it == consumers.end() || it->second.size() != 1)
            return unsup(where(n) + ": output must feed exactly one QuantizeLinear");
        const size_t qi = it->second[0];
        const ox::Node &qn = m.nodes[qi];
        if (qn.op_type != "QuantizeLinear" || qn.input[0] != y)
            return unsup(where(n) + ": output must feed exactly one QuantizeLinear");
        for (const auto &gout : m.outputs)
            if (gout.name == y)
                return unsup(where(n) + ": float output of a quantised operator");
        double s;
        int32_t z;
        if (int rc = qparams(qn, &s, &z))
            return rc;
        *out = new_tensor(qn.output[0], shape, GType::I16, s, z);
        quant[qn.output[0]] = *out;
        done[qi] = 1;
        return 0;
    }

    // ---- Views ----

    static int64_t product(const std::vector<int64_t> &v)
    {
        int64_t n = 1;
        for (int64_t d : v)
            n *= d;
        return n;
    }

    static void zero_units(Val &v)
    {
        for (size_t k = 0; k < v.shape.size(); k++)
            if (v.shape[k] == 1)
                v.stride[k] = 0;
    }

    static std::vector<int64_t> row_major(const std::vector<int64_t> &shape)
    {
        std::vector<int64_t> st(shape.size(), 0);
        int64_t s = 1;
        for (size_t k = shape.size(); k-- > 0;) {
            st[k] = shape[k] == 1 ? 0 : s;
            s *= shape[k];
        }
        return st;
    }

    // An i16 [1, H, W, C] tensor seen as the ONNX NCHW value it holds.
    Val nchw_view(int t) const
    {
        const std::vector<int> &s = T(t).shape;
        Val v;
        v.t = t;
        v.shape = {1, s[3], s[1], s[2]};
        v.stride = {0, 1, int64_t(s[2]) * s[3], s[3]};
        zero_units(v);
        return v;
    }

    // A tensor seen as a row-major ONNX value of the given shape.
    static Val flat_view(int t, const std::vector<int64_t> &shape)
    {
        Val v;
        v.t = t;
        v.shape = shape;
        v.stride = row_major(shape);
        return v;
    }

    static bool same_view(const Val &a, const Val &b)
    {
        return a.t == b.t && a.shape == b.shape && a.stride == b.stride && a.offset == b.offset;
    }

    static bool same_layout(const Val &a, const Val &b)
    {
        return a.shape == b.shape && a.stride == b.stride && a.offset == b.offset;
    }

    // v covers all of its tensor and is an NCHW value stored NHWC: the
    // [1, H, W, C] shape of that storage.
    bool nchw(const Val &v, std::vector<int> *nhwc) const
    {
        if (v.shape.size() != 4 || v.shape[0] != 1 || v.offset || product(v.shape) != int64_t(T(v.t).elements()))
            return false;
        Val c;
        c.shape = v.shape;
        c.stride = {0, 1, v.shape[3] * v.shape[1], v.shape[1]};
        zero_units(c);
        if (c.stride != v.stride)
            return false;
        *nhwc = {1, int(v.shape[2]), int(v.shape[3]), int(v.shape[1])};
        return true;
    }

    // v is its whole tensor as row-major vectors along the last ONNX axis,
    // stored as the tensor's own [1, H, W, C] rows: rows and length.
    bool rows(const Val &v, int *R, int *C) const
    {
        const GTensor &t = T(v.t);
        if (v.shape.empty() || v.offset || v.stride != row_major(v.shape) ||
            product(v.shape) != int64_t(t.elements()) || t.shape.size() != 4 || v.shape.back() != t.shape[3])
            return false;
        *C = t.shape[3];
        *R = int(t.elements() / size_t(t.shape[3]));
        return true;
    }

    int value(const ox::Node &n, size_t k, Val *v)
    {
        if (k >= n.input.size() || n.input[k].empty())
            return bad(where(n) + ": missing input");
        auto it = val.find(n.input[k]);
        if (it == val.end())
            return unsup(where(n) + ": input " + n.input[k] + " is not computed from int16 activations");
        *v = it->second;
        return 0;
    }

    // A dequantised i16 activation in its NHWC storage.
    int activation(const ox::Node &n, size_t k, int *t)
    {
        Val v;
        if (int rc = value(n, k, &v))
            return rc;
        std::vector<int> s;
        if (T(v.t).type != GType::I16 || v.f || !nchw(v, &s) || s != T(v.t).shape)
            return unsup(where(n) + ": input " + n.input[k] + " is not a dequantised int16 activation");
        *t = v.t;
        return 0;
    }

    // Lookup table of f(dequantised src) over the 15-bit domain.
    template <typename Out>
    std::vector<Out> table(int src, const Fn &f, std::function<Out(double)> store)
    {
        const GTensor &x = T(src);
        std::vector<Out> tab(32768);
        for (int32_t q = kQ16Min; q <= kQ16Max; q++) {
            const double d = (q - x.q.zero_point) * double(x.q.scale);
            tab[size_t(q - kQ16Min)] = store(f ? f(d) : d);
        }
        return tab;
    }

    int lut(int src, const Fn &f, const std::string &name, GType type, double s, int32_t z, int *out)
    {
        const std::vector<int> shape = T(src).shape;
        *out = new_tensor(name, shape, type, type == GType::F32 ? 1.0 : s, type == GType::F32 ? 0 : z);
        int tab;
        if (type == GType::F32) {
            const std::vector<float> v = table<float>(src, f, [](double x) { return float(x); });
            tab = const_tensor(name + "@table", {1, 1, 1, 32768}, GType::F32, v.data(), v.size() * 4);
        } else {
            const std::vector<int16_t> v = table<int16_t>(src, f, [&](double x) { return quantize16(x, s, z); });
            tab = const_tensor(name + "@table", {1, 1, 1, 32768}, GType::I16, v.data(), v.size() * 2);
        }
        add_op(GOpKind::Lut, {src, tab}, *out);
        return 0;
    }

    // The value as an f32 tensor (a Lut computes pending functions and
    // dequantises); the view stays. Remembered for later readers.
    int to_f32(const std::string &name, Val *out)
    {
        Val &v = val[name];
        if (T(v.t).type != GType::F32) {
            int t;
            if (int rc = lut(v.t, v.f, name + "@f32", GType::F32, 1.0, 0, &t))
                return rc;
            v.t = t;
            v.f = nullptr;
        }
        *out = v;
        return 0;
    }

    // The value as an i16 tensor: pending functions go through a Lut into a
    // quantisation covering their range over the input's domain.
    int to_i16(const ox::Node &n, const std::string &name, int *t)
    {
        Val &v = val[name];
        std::vector<int> s;
        if (T(v.t).type != GType::I16 || !nchw(v, &s) || s != T(v.t).shape)
            return unsup(where(n) + ": input " + name + " is not an int16 activation");
        if (v.f) {
            const std::vector<double> y = table<double>(v.t, v.f, [](double x) { return x; });
            double lo = INFINITY, hi = -INFINITY;
            for (double x : y)
                if (std::isfinite(x)) {
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
            if (!(lo <= hi))
                return unsup(where(n) + ": " + name + " has no finite values");
            const double sc = std::max((hi - lo) / 32767, 1e-30);
            const double zp = std::min(32767.0, std::max(-32768.0, std::nearbyint(kQ16Min - lo / sc)));
            int out;
            if (int rc = lut(v.t, v.f, name + "@q", GType::I16, double(float(sc)), int32_t(zp), &out))
                return rc;
            v = nchw_view(out);
        }
        *t = v.t;
        return 0;
    }

    int requant(int src, double s, int32_t z, const std::string &name, int *out)
    {
        const GTensor &x = T(src);
        if (double(x.q.scale) == double(float(s)) && x.q.zero_point == z) {
            *out = src;
            return 0;
        }
        rknpu_ref::Mult16 M;
        if (!rknpu_ref::mult16(double(x.q.scale) / double(float(s)), &M))
            return unsup(name + ": requantisation scale");
        *out = new_tensor(name, x.shape, GType::I16, s, z);
        add_op(GOpKind::Requant, {src}, *out).mult = {M};
        return 0;
    }

    // Elementwise float function of a node, or nullptr.
    int unary(const ox::Node &n, Fn *f)
    {
        const std::string &op = n.op_type;
        if (op == "Relu") {
            *f = [](double x) { return std::max(x, 0.0); };
        } else if (op == "HardSwish") {
            *f = [](double x) { return x * std::max(0.0, std::min(1.0, x / 6 + 0.5)); };
        } else if (op == "HardSigmoid") {
            const double a = attr_f(n, "alpha", 0.2f), b = attr_f(n, "beta", 0.5f);
            *f = [a, b](double x) { return std::max(0.0, std::min(1.0, a * x + b)); };
        } else if (op == "Sigmoid") {
            *f = [](double x) { return 1 / (1 + std::exp(-x)); };
        } else if (op == "Identity") {
            *f = [](double x) { return x; };
        } else if (op == "Clip") {
            double lo = -INFINITY, hi = INFINITY;
            if (n.input.size() > 1 && !n.input[1].empty() && !scalar(n.input[1], &lo))
                return unsup(where(n) + ": non-constant bound");
            if (n.input.size() > 2 && !n.input[2].empty() && !scalar(n.input[2], &hi))
                return unsup(where(n) + ": non-constant bound");
            *f = [lo, hi](double x) { return std::min(std::max(x, lo), hi); };
        } else if (op == "Mul" || op == "Add" || op == "Sub" || op == "Div") {
            if (n.input.size() != 2)
                return bad(where(n) + ": two inputs");
            double k;
            const bool first = scalar(n.input[0], &k);
            if (!first && !scalar(n.input[1], &k))
                return 1;   // not a scalar op
            if (op == "Mul")
                *f = [k](double x) { return x * k; };
            else if (op == "Add")
                *f = [k](double x) { return x + k; };
            else if (op == "Sub")
                *f = first ? Fn([k](double x) { return k - x; }) : Fn([k](double x) { return x - k; });
            else
                *f = first ? Fn([k](double x) { return k / x; }) : Fn([k](double x) { return x / k; });
        } else {
            return 1;
        }
        return 0;
    }

    int conv(const ox::Node &n)
    {
        int x;
        if (int rc = activation(n, 0, &x))
            return rc;
        if (n.input.size() < 2 || !cdq.count(n.input[1]))
            return unsup(where(n) + ": weights must be a dequantised int16 initializer");
        const ConstDq &wd = cdq[n.input[1]];
        const ox::Tensor &wq = *wd.q;
        if (wq.data_type != ox::INT16 || wq.dims.size() != 4)
            return unsup(where(n) + ": weights must be int16 [O, I, kh, kw]");
        const int O = int(wq.dims[0]), I = int(wq.dims[1]), kh = int(wq.dims[2]), kw = int(wq.dims[3]);
        const GTensor &xt = T(x);
        const int C = xt.shape[3];
        const int64_t group = attr_i(n, "group", 1);
        bool dw = false;
        if (group == 1 && I == C)
            dw = false;
        else if (group == C && I == 1 && O == C)
            dw = true;
        else
            return unsup(where(n) + ": grouped convolution");
        if (attr_s(n, "auto_pad", "NOTSET") != "NOTSET")
            return unsup(where(n) + ": auto_pad");
        for (int64_t d : attr_ints(n, "dilations"))
            if (d != 1)
                return unsup(where(n) + ": dilation");
        std::vector<int64_t> st = attr_ints(n, "strides"), pads = attr_ints(n, "pads");
        if (st.empty())
            st = {1, 1};
        if (pads.empty())
            pads = {0, 0, 0, 0};
        const std::vector<int64_t> ks = attr_ints(n, "kernel_shape");
        if (st.size() != 2 || pads.size() != 4 || (!ks.empty() && (ks.size() != 2 || ks[0] != kh || ks[1] != kw)))
            return bad(where(n) + ": attributes");
        std::vector<double> wv, ws, wz;
        if (!values(&wq, wv) || !values(wd.scale, ws) || (wd.zp && !values(wd.zp, wz)))
            return bad(where(n) + ": weight quantisation");
        for (double z : wz)
            if (z != 0)
                return unsup(where(n) + ": weight zero point");
        if (ws.size() != 1 && ws.size() != size_t(O))
            return unsup(where(n) + ": weight scales");
        const size_t per = size_t(I) * kh * kw;
        std::vector<double> wf(wv.size());
        double wmax = 0, l1max = 0;
        for (int oc = 0; oc < O; oc++) {
            double l1 = 0;
            for (size_t k = 0; k < per; k++) {
                const double v = wv[size_t(oc) * per + k] * ws[ws.size() == 1 ? 0 : size_t(oc)];
                wf[size_t(oc) * per + k] = v;
                wmax = std::max(wmax, std::abs(v));
                l1 += std::abs(v);
            }
            l1max = std::max(l1max, l1);
        }
        const double S = std::max({wmax / 32767, l1max / o.l1_bound, 1e-30});
        const float Sf = float(S);
        // OHWI (1HWC depthwise) int16.
        std::vector<int16_t> w16(per * size_t(O));
        for (int oc = 0; oc < O; oc++)
            for (int ic = 0; ic < I; ic++)
                for (int ky = 0; ky < kh; ky++)
                    for (int kx = 0; kx < kw; kx++) {
                        const double v = wf[((size_t(oc) * I + ic) * kh + ky) * kw + kx] / double(Sf);
                        const int16_t q = int16_t(std::min(32767.0, std::max(-32767.0, std::nearbyint(v))));
                        const size_t at = dw ? (size_t(ky) * kw + kx) * C + oc : ((size_t(oc) * kh + ky) * kw + kx) * I + ic;
                        w16[at] = q;
                    }
        const double sx = double(xt.q.scale);
        std::vector<int32_t> b32(size_t(O), 0);
        int bias = -1;
        if (n.input.size() > 2 && !n.input[2].empty()) {
            if (!cdq.count(n.input[2]))
                return unsup(where(n) + ": bias must be a dequantised initializer");
            const ConstDq &bd = cdq[n.input[2]];
            std::vector<double> bv, bs;
            if (!values(bd.q, bv) || !values(bd.scale, bs) || bv.size() != size_t(O) ||
                (bs.size() != 1 && bs.size() != size_t(O)))
                return bad(where(n) + ": bias");
            for (int oc = 0; oc < O; oc++) {
                const double v = std::nearbyint(bv[size_t(oc)] * bs[bs.size() == 1 ? 0 : size_t(oc)] / (sx * double(Sf)));
                if (std::abs(v) >= 2147483647.0)
                    return unsup(where(n) + ": bias out of range");
                b32[size_t(oc)] = int32_t(v);
            }
        }
        const int oh = int((xt.shape[1] + pads[0] + pads[2] - kh) / st[0] + 1);
        const int ow = int((xt.shape[2] + pads[1] + pads[3] - kw) / st[1] + 1);
        if (oh < 1 || ow < 1)
            return bad(where(n) + ": output size");
        int y;
        if (int rc = quantized_output(n, {1, oh, ow, O}, &y))
            return rc;
        if (T(y).q.zero_point % 128)
            return unsup(where(n) + ": output zero point must be a multiple of 128 (onnx_quantize.py)");
        const std::string base = T(y).name;
        const int wt = const_tensor(base + "@w", {dw ? 1 : O, kh, kw, dw ? C : I}, GType::I16, w16.data(),
                                    w16.size() * 2, Sf);
        bias = const_tensor(base + "@b", {O}, GType::I32, b32.data(), b32.size() * 4, float(sx * double(Sf)));
        GOp &op = add_op(dw ? GOpKind::DepthwiseConv : GOpKind::Conv, {x, wt, bias}, y);
        op.stride_h = int(st[0]);
        op.stride_w = int(st[1]);
        op.pad_top = int(pads[0]);
        op.pad_left = int(pads[1]);
        op.pad_bottom = int(pads[2]);
        op.pad_right = int(pads[3]);
        std::string why;
        if (int rc = conv_requant(xt.q.scale, Sf, T(y).q.scale, o.soc, &op.cvt_scale, &op.cvt_shift, &why))
            return fail(rc, where(n) + ": " + why);
        return 0;
    }

    int binary(const ox::Node &n)
    {
        int a, b;
        if (int rc = activation(n, 0, &a))
            return rc;
        if (int rc = activation(n, 1, &b))
            return rc;
        if (n.op_type == "Mul" && T(a).shape[1] == 1 && T(a).shape[2] == 1 && T(b).shape != T(a).shape)
            std::swap(a, b);
        const std::vector<int> shape = T(a).shape;
        int y;
        if (int rc = quantized_output(n, shape, &y))
            return rc;
        const double sy = double(T(y).q.scale), sa = double(T(a).q.scale), sb = double(T(b).q.scale);
        if (n.op_type == "Add") {
            if (T(b).shape != shape)
                return unsup(where(n) + ": add with broadcasting");
            rknpu_ref::Mult16 ma, mb;
            if (!rknpu_ref::mult16_pair(sa / sy, sb / sy, &ma, &mb))
                return unsup(where(n) + ": scales");
            add_op(GOpKind::Add, {a, b}, y).mult = {ma, mb};
            return 0;
        }
        const std::vector<int> cs{1, 1, 1, shape[3]};
        if (T(b).shape != cs)
            return unsup(where(n) + ": only x * [1, C, 1, 1]");
        rknpu_ref::Mult16 M;
        if (!rknpu_ref::mult16(sa * sb / sy, &M))
            return unsup(where(n) + ": scales");
        add_op(GOpKind::Mul, {a, b}, y).mult = {M};
        return 0;
    }

    int gap(const ox::Node &n)
    {
        int x;
        if (int rc = activation(n, 0, &x))
            return rc;
        const std::vector<int> &xs = T(x).shape;
        int y;
        if (int rc = quantized_output(n, {1, 1, 1, xs[3]}, &y))
            return rc;
        rknpu_ref::Mult16 M;
        if (!rknpu_ref::mult16(double(T(x).q.scale) / (double(T(y).q.scale) * xs[1] * xs[2]), &M))
            return unsup(where(n) + ": scales");
        add_op(GOpKind::GlobalAvgPool, {x}, y).mult = {M};
        return 0;
    }

    // Resize / DepthToSpace: same quantisation in and out.
    int movement(const ox::Node &n)
    {
        int x;
        if (int rc = activation(n, 0, &x))
            return rc;
        const std::vector<int> xs = T(x).shape;
        int fh, fw;
        GOpKind k;
        std::vector<int> ys;
        if (n.op_type == "DepthToSpace") {
            const int b = int(attr_i(n, "blocksize", 0));
            if (attr_s(n, "mode", "DCR") != "CRD")
                return unsup(where(n) + ": only mode CRD");
            if (b < 1 || xs[3] % (b * b))
                return bad(where(n) + ": blocksize");
            fh = fw = b;
            k = GOpKind::DepthToSpace;
            ys = {1, xs[1] * b, xs[2] * b, xs[3] / (b * b)};
        } else {
            if (attr_s(n, "mode", "nearest") != "nearest" ||
                attr_s(n, "coordinate_transformation_mode", "half_pixel") != "asymmetric")
                return unsup(where(n) + ": only nearest, asymmetric");
            const std::string nm = attr_s(n, "nearest_mode", "round_prefer_floor");
            std::vector<double> sc, sz;
            if (n.input.size() > 2 && !n.input[2].empty() && !values(initializer(n.input[2]), sc))
                return unsup(where(n) + ": non-constant scales");
            if (n.input.size() > 3 && !n.input[3].empty() && !values(initializer(n.input[3]), sz))
                return unsup(where(n) + ": non-constant sizes");
            double rh, rw;
            if (sc.size() == 4) {
                if (sc[0] != 1 || sc[1] != 1)
                    return unsup(where(n) + ": scales on N or C");
                rh = sc[2];
                rw = sc[3];
            } else if (sz.size() == 4) {
                if (sz[0] != 1 || sz[1] != xs[3])
                    return unsup(where(n) + ": sizes on N or C");
                rh = sz[2] / xs[1];
                rw = sz[3] / xs[2];
            } else {
                return unsup(where(n) + ": scales or sizes needed");
            }
            fh = int(rh);
            fw = int(rw);
            if (fh < 1 || fw < 1 || fh != rh || fw != rw)
                return unsup(where(n) + ": only integer factors");
            if (nm != "floor" && !(nm == "round_prefer_floor" && fh <= 2 && fw <= 2))
                return unsup(where(n) + ": nearest_mode " + nm);
            k = GOpKind::Resize;
            ys = {1, xs[1] * fh, xs[2] * fw, xs[3]};
        }
        const int y = new_tensor(n.output[0], ys, GType::I16, T(x).q.scale, T(x).q.zero_point);
        GOp &op = add_op(k, {x}, y);
        op.factor_h = fh;
        op.factor_w = fw;
        val[n.output[0]] = nchw_view(y);
        return 0;
    }

    // ---- View operators ----

    // Constant integer list from input k (opset 13+) or attribute name.
    bool ints(const ox::Node &n, size_t k, const char *name, std::vector<int64_t> &out, bool *present)
    {
        std::vector<double> v;
        *present = false;
        if (n.input.size() > k && !n.input[k].empty()) {
            if (!values(initializer(n.input[k]), v))
                return false;
            out.clear();
            for (double x : v)
                out.push_back(int64_t(x));
            *present = true;
            return true;
        }
        if (n.attr(name)) {
            out = attr_ints(n, name);
            *present = true;
        }
        return true;
    }

    static bool axis_of(int64_t a, size_t rank, size_t *out)
    {
        if (a < 0)
            a += int64_t(rank);
        if (a < 0 || a >= int64_t(rank))
            return false;
        *out = size_t(a);
        return true;
    }

    // The same elements under a new shape: dimensions above 1 must keep
    // their order and sizes (unit dimensions come and go), or the value is
    // row-major and stays so.
    static bool reshape_view(Val &v, const std::vector<int64_t> &shape)
    {
        std::vector<int64_t> os, ost, ns;
        for (size_t k = 0; k < v.shape.size(); k++)
            if (v.shape[k] != 1) {
                os.push_back(v.shape[k]);
                ost.push_back(v.stride[k]);
            }
        for (int64_t d : shape)
            if (d != 1)
                ns.push_back(d);
        if (os == ns) {
            std::vector<int64_t> st(shape.size(), 0);
            size_t j = 0;
            for (size_t k = 0; k < shape.size(); k++)
                if (shape[k] != 1)
                    st[k] = ost[j++];
            v.shape = shape;
            v.stride = st;
            return true;
        }
        if (product(shape) != product(v.shape) || v.stride != row_major(v.shape))
            return false;
        v.shape = shape;
        v.stride = row_major(shape);
        return true;
    }

    int view(const ox::Node &n)
    {
        Val v;
        if (int rc = value(n, 0, &v))
            return rc;
        const std::string &op = n.op_type;
        const size_t rank = v.shape.size();
        bool present;
        if (op == "Transpose") {
            std::vector<int64_t> perm = attr_ints(n, "perm");
            if (perm.empty())
                for (size_t k = rank; k-- > 0;)
                    perm.push_back(int64_t(k));
            if (perm.size() != rank)
                return bad(where(n) + ": perm");
            Val w = v;
            std::vector<bool> used(rank, false);
            for (size_t k = 0; k < rank; k++) {
                size_t a;
                if (!axis_of(perm[k], rank, &a) || used[a])
                    return bad(where(n) + ": perm");
                used[a] = true;
                w.shape[k] = v.shape[a];
                w.stride[k] = v.stride[a];
            }
            val[n.output[0]] = w;
            return 0;
        }
        if (op == "Slice") {
            std::vector<double> st, en, ax, sp;
            if (n.input.size() < 3 || !values(initializer(n.input[1]), st) || !values(initializer(n.input[2]), en) ||
                (n.input.size() > 3 && !n.input[3].empty() && !values(initializer(n.input[3]), ax)) ||
                (n.input.size() > 4 && !n.input[4].empty() && !values(initializer(n.input[4]), sp)))
                return unsup(where(n) + ": non-constant parameters");
            if (ax.empty())
                for (size_t k = 0; k < st.size(); k++)
                    ax.push_back(double(k));
            if (st.size() != en.size() || ax.size() != st.size() || (!sp.empty() && sp.size() != st.size()))
                return bad(where(n) + ": parameters");
            for (size_t k = 0; k < st.size(); k++) {
                size_t a;
                if (!axis_of(int64_t(ax[k]), rank, &a))
                    return bad(where(n) + ": axis");
                if (!sp.empty() && sp[k] != 1)
                    return unsup(where(n) + ": only step 1");
                const int64_t d = v.shape[a];
                auto clampi = [d](double x) {
                    int64_t i = x < -9e18 ? INT64_MIN / 2 : x > 9e18 ? INT64_MAX / 2 : int64_t(x);
                    if (i < 0)
                        i += d;
                    return std::min(std::max<int64_t>(i, 0), d);
                };
                const int64_t b = clampi(st[k]), e = clampi(en[k]);
                if (e <= b)
                    return unsup(where(n) + ": empty slice");
                v.offset += b * v.stride[a];
                v.shape[a] = e - b;
            }
            zero_units(v);
            val[n.output[0]] = v;
            return 0;
        }
        std::vector<int64_t> shape;
        if (op == "Reshape") {
            std::vector<double> sv;
            if (n.input.size() < 2 || !values(initializer(n.input[1]), sv))
                return unsup(where(n) + ": non-constant shape");
            const bool allowzero = attr_i(n, "allowzero", 0) != 0;
            int64_t known = 1;
            int infer = -1;
            for (size_t k = 0; k < sv.size(); k++) {
                int64_t d = int64_t(sv[k]);
                if (d == 0 && !allowzero) {
                    if (k >= rank)
                        return bad(where(n) + ": shape");
                    d = v.shape[k];
                }
                if (d == -1) {
                    if (infer >= 0)
                        return bad(where(n) + ": shape");
                    infer = int(k);
                } else if (d < 1) {
                    return unsup(where(n) + ": shape");
                } else {
                    known *= d;
                }
                shape.push_back(d);
            }
            if (infer >= 0) {
                if (product(v.shape) % known)
                    return bad(where(n) + ": shape");
                shape[size_t(infer)] = product(v.shape) / known;
            }
        } else if (op == "Flatten") {
            size_t a = 0;
            int64_t ai = attr_i(n, "axis", 1);
            if (ai == int64_t(rank))
                a = rank;
            else if (!axis_of(ai, rank, &a))
                return bad(where(n) + ": axis");
            int64_t outer = 1;
            for (size_t k = 0; k < a; k++)
                outer *= v.shape[k];
            shape = {outer, product(v.shape) / outer};
        } else if (op == "Squeeze") {
            std::vector<int64_t> axes;
            if (!ints(n, 1, "axes", axes, &present))
                return unsup(where(n) + ": non-constant axes");
            std::vector<bool> drop(rank, false);
            for (int64_t ai : axes) {
                size_t a;
                if (!axis_of(ai, rank, &a) || v.shape[a] != 1)
                    return bad(where(n) + ": axes");
                drop[a] = true;
            }
            for (size_t k = 0; k < rank; k++)
                if (present ? !drop[k] : v.shape[k] != 1)
                    shape.push_back(v.shape[k]);
        } else {   // Unsqueeze
            std::vector<int64_t> axes;
            if (!ints(n, 1, "axes", axes, &present) || !present)
                return unsup(where(n) + ": non-constant axes");
            const size_t out_rank = rank + axes.size();
            std::vector<bool> unit(out_rank, false);
            for (int64_t ai : axes) {
                size_t a;
                if (!axis_of(ai, out_rank, &a) || unit[a])
                    return bad(where(n) + ": axes");
                unit[a] = true;
            }
            size_t j = 0;
            for (size_t k = 0; k < out_rank; k++)
                shape.push_back(unit[k] ? 1 : v.shape[j++]);
        }
        if (product(shape) != product(v.shape) || !reshape_view(v, shape))
            return unsup(where(n) + ": reshape that moves elements");
        val[n.output[0]] = v;
        return 0;
    }

    // ---- Float operators ----

    // A constant float tensor (initializer or dequantised initializer).
    bool const_floats(const std::string &name, std::vector<double> &v, std::vector<int64_t> &dims)
    {
        if (const ox::Tensor *t = initializer(name)) {
            dims = t->dims;
            return values(t, v);
        }
        auto it = cdq.find(name);
        if (it == cdq.end())
            return false;
        const ConstDq &d = it->second;
        std::vector<double> q, sc, zp;
        if (!values(d.q, q) || !values(d.scale, sc) || (d.zp && !values(d.zp, zp)))
            return false;
        dims = d.q->dims;
        size_t inner = 1, ch = 1;
        if (sc.size() != 1) {
            size_t a;
            if (!axis_of(d.axis, dims.size(), &a) || size_t(dims[a]) != sc.size())
                return false;
            ch = sc.size();
            for (size_t k = a + 1; k < dims.size(); k++)
                inner *= size_t(dims[k]);
        }
        if (!zp.empty() && zp.size() != sc.size())
            return false;
        v.resize(q.size());
        for (size_t i = 0; i < q.size(); i++) {
            const size_t c = ch == 1 ? 0 : (i / inner) % ch;
            v[i] = (q[i] - (zp.empty() ? 0 : zp[c])) * sc[c];
        }
        return true;
    }

    int float_const(const std::string &name, const std::vector<double> &v, const std::vector<int> &shape)
    {
        std::vector<float> f(v.begin(), v.end());
        return const_tensor(name, shape, GType::F32, f.data(), f.size() * 4);
    }

    // The single consumer of output k of node n, or nullptr.
    const ox::Node *only_consumer(const ox::Node &n, size_t *index)
    {
        auto it = consumers.find(n.output[0]);
        if (it == consumers.end() || it->second.size() != 1)
            return nullptr;
        for (const auto &o : m.outputs)
            if (o.name == n.output[0])
                return nullptr;
        *index = it->second[0];
        return &m.nodes[*index];
    }

    // New f32 [1, 1, R, C] tensor for an ONNX value of the given shape.
    int float_out(const std::string &name, const std::vector<int64_t> &shape, int R, int C)
    {
        const int t = new_tensor(name, {1, 1, R, C}, GType::F32, 1.0, 0);
        val[name] = flat_view(t, shape);
        return t;
    }

    int matmul(const ox::Node &n)
    {
        Val x;
        if (int rc = value(n, 0, &x))
            return rc;
        if (int rc = to_f32(n.input[0], &x))
            return rc;
        int R, K;
        if (!rows(x, &R, &K))
            return unsup(where(n) + ": input is not row-major vectors");
        std::vector<double> w;
        std::vector<int64_t> wd;
        if (n.input.size() != 2 || !const_floats(n.input[1], w, wd))
            return unsup(where(n) + ": weights must be constant");
        if (wd.size() != 2 || wd[0] != K)
            return unsup(where(n) + ": weights must be [K, N]");
        const int N = int(wd[1]);
        // [N, K]: each output's weights contiguous.
        std::vector<double> wt(w.size());
        for (int k = 0; k < K; k++)
            for (int j = 0; j < N; j++)
                wt[size_t(j) * K + k] = w[size_t(k) * N + j];
        std::string out = n.output[0];
        int bias = -1;
        size_t ci;
        if (const ox::Node *a = only_consumer(n, &ci); a && a->op_type == "Add" && a->input.size() == 2) {
            const std::string &other = a->input[0] == out ? a->input[1] : a->input[0];
            std::vector<double> b;
            std::vector<int64_t> bd;
            if (const_floats(other, b, bd) && b.size() == size_t(N) && (bd.empty() || bd.back() == N)) {
                bias = float_const(a->output[0] + "@b", b, {N});
                out = a->output[0];
                done[ci] = 1;
            }
        }
        const int wt_t = float_const(out + "@w", wt, {1, 1, N, K});
        std::vector<int64_t> shape = x.shape;
        shape.back() = N;
        const int y = float_out(out, shape, R, N);
        add_op(GOpKind::Linear, {x.t, wt_t, bias}, y);
        return 0;
    }

    int layernorm(const ox::Node &n)
    {
        Val x;
        if (int rc = value(n, 0, &x))
            return rc;
        if (int rc = to_f32(n.input[0], &x))
            return rc;
        int R, C;
        if (!rows(x, &R, &C))
            return unsup(where(n) + ": input is not row-major vectors");
        const int64_t axis = attr_i(n, "axis", -1);
        if (axis != -1 && axis != int64_t(x.shape.size()) - 1)
            return unsup(where(n) + ": only the last axis");
        for (size_t k = 1; k < n.output.size(); k++)
            if (!n.output[k].empty() && consumers.count(n.output[k]))
                return unsup(where(n) + ": mean or inverse deviation outputs");
        std::vector<double> gamma, beta;
        std::vector<int64_t> d;
        if (n.input.size() < 2 || !const_floats(n.input[1], gamma, d) || gamma.size() != size_t(C))
            return unsup(where(n) + ": scale must be constant [C]");
        if (n.input.size() > 2 && !n.input[2].empty()) {
            if (!const_floats(n.input[2], beta, d) || beta.size() != size_t(C))
                return unsup(where(n) + ": bias must be constant [C]");
        } else {
            beta.assign(size_t(C), 0.0);
        }
        const int gt = float_const(n.output[0] + "@gamma", gamma, {C});
        const int bt = float_const(n.output[0] + "@beta", beta, {C});
        const int y = float_out(n.output[0], x.shape, R, C);
        add_op(GOpKind::LayerNorm, {x.t, gt, bt}, y).eps = attr_f(n, "epsilon", 1e-5f);
        return 0;
    }

    int attention(const ox::Node &n)
    {
        if (n.input.size() < 3)
            return unsup(where(n) + ": needs query, key and value");
        for (size_t k = 3; k < n.input.size(); k++)
            if (!n.input[k].empty())
                return unsup(where(n) + ": bias, masks and past states");
        if (attr_i(n, "unidirectional", 0))
            return unsup(where(n) + ": unidirectional");
        Val q, k, v;
        if (int rc = value(n, 0, &q))
            return rc;
        if (int rc = value(n, 1, &k))
            return rc;
        if (int rc = value(n, 2, &v))
            return rc;
        const GTensor &t = T(q.t);
        if (t.type != GType::F32 || k.t != q.t || v.t != q.t || q.shape.size() != 3 || q.shape[0] != 1 ||
            k.shape != q.shape || v.shape != q.shape)
            return unsup(where(n) + ": query, key and value must be slices of one [1, T, 3D] tensor");
        const int64_t T_ = q.shape[1], D = q.shape[2];
        const std::vector<int64_t> st{0, T_ == 1 ? 0 : 3 * D, D == 1 ? 0 : 1};
        if (t.shape != std::vector<int>{1, 1, int(T_), int(3 * D)} || q.stride != st || k.stride != st ||
            v.stride != st || q.offset != 0 || k.offset != D || v.offset != 2 * D)
            return unsup(where(n) + ": query, key and value must be slices of one [1, T, 3D] tensor");
        const int heads = int(attr_i(n, "num_heads", 0));
        if (heads < 1 || D % heads)
            return bad(where(n) + ": num_heads");
        const float scale = attr_f(n, "scale", float(1 / std::sqrt(double(D / heads))));
        const int y = float_out(n.output[0], {1, T_, D}, int(T_), int(D));
        GOp &op = add_op(GOpKind::Attention, {q.t}, y);
        op.heads = heads;
        op.scale = scale;
        return 0;
    }

    // Sigmoid of a float tensor: only as x * sigmoid(x).
    int float_sigmoid(const ox::Node &n, const Val &x)
    {
        size_t ci;
        const ox::Node *mul = only_consumer(n, &ci);
        if (!mul || mul->op_type != "Mul" || mul->input.size() != 2 ||
            !((mul->input[0] == n.input[0] && mul->input[1] == n.output[0]) ||
              (mul->input[1] == n.input[0] && mul->input[0] == n.output[0])))
            return unsup(where(n) + ": float sigmoid other than x * sigmoid(x)");
        const GTensor &xt = T(x.t);
        const int y = new_tensor(mul->output[0], xt.shape, GType::F32, 1.0, 0);
        add_op(GOpKind::Swish, {x.t}, y);
        Val o = x;
        o.t = y;
        val[mul->output[0]] = o;
        done[ci] = 1;
        return 0;
    }

    // Softmax over the last axis ending in a graph output: per-step best
    // class and its probability (CTC decoding).
    int softmax(const ox::Node &n)
    {
        bool output = false;
        for (const auto &o : m.outputs)
            output |= o.name == n.output[0];
        if (!o.ctc_best || !output)
            return unsup(where(n) + ": softmax (only as a CTC output with --ctc-best)");
        Val x;
        if (int rc = value(n, 0, &x))
            return rc;
        const int64_t axis = attr_i(n, "axis", -1);
        if (axis != -1 && axis != int64_t(x.shape.size()) - 1)
            return unsup(where(n) + ": only the last axis");
        int R, C;
        if (T(x.t).type != GType::I16 || x.f || !rows(x, &R, &C))
            return unsup(where(n) + ": input must be dequantised int16 rows");
        const GTensor &xt = T(x.t);
        std::vector<float> tab(32768);
        for (size_t d = 0; d < tab.size(); d++)
            tab[d] = float(std::exp(-double(d) * double(xt.q.scale)));
        const int table = const_tensor(n.output[0] + "@exp", {32768}, GType::F32, tab.data(), tab.size() * 4);
        const std::vector<int> os{1, xt.shape[1], xt.shape[2], 1};
        const int prob = new_tensor(n.output[0] + "_prob", os, GType::F32, 1.0, 0);
        const int idx = new_tensor(n.output[0] + "_argmax", os, GType::F32, 1.0, 0);
        GOp op;
        op.kind = GOpKind::CtcBest;
        op.in = {x.t, table};
        op.out = {prob, idx};
        g.ops.push_back(op);
        final_out[n.output[0]] = {prob, idx};
        return 0;
    }

    int avgpool(const ox::Node &n)
    {
        int x;
        if (n.input.empty())
            return bad(where(n) + ": no input");
        if (!val.count(n.input[0]))
            return unsup(where(n) + ": input is not an int16 activation");
        if (int rc = to_i16(n, n.input[0], &x))
            return rc;
        const std::vector<int64_t> ks = attr_ints(n, "kernel_shape");
        std::vector<int64_t> st = attr_ints(n, "strides"), pads = attr_ints(n, "pads");
        if (st.empty())
            st = {1, 1};
        if (pads.empty())
            pads = {0, 0, 0, 0};
        if (ks.size() != 2 || st.size() != 2 || pads.size() != 4)
            return bad(where(n) + ": attributes");
        for (int64_t p : pads)
            if (p)
                return unsup(where(n) + ": padding");
        if (attr_i(n, "ceil_mode", 0) || attr_s(n, "auto_pad", "NOTSET") != "NOTSET")
            return unsup(where(n) + ": ceil_mode or auto_pad");
        for (int64_t d : attr_ints(n, "dilations"))
            if (d != 1)
                return unsup(where(n) + ": dilation");
        const std::vector<int> &xs = T(x).shape;
        if (ks[0] < 1 || ks[1] < 1 || ks[0] > xs[1] || ks[1] > xs[2] || st[0] < 1 || st[1] < 1)
            return bad(where(n) + ": window");
        int y;
        if (int rc = quantized_output(
                n, {1, int((xs[1] - ks[0]) / st[0] + 1), int((xs[2] - ks[1]) / st[1] + 1), xs[3]}, &y))
            return rc;
        rknpu_ref::Mult16 M;
        if (!rknpu_ref::mult16(double(T(x).q.scale) / (double(T(y).q.scale) * double(ks[0] * ks[1])), &M))
            return unsup(where(n) + ": scales");
        GOp &op = add_op(GOpKind::AvgPool, {x}, y);
        op.filter_h = int(ks[0]);
        op.filter_w = int(ks[1]);
        op.stride_h = int(st[0]);
        op.stride_w = int(st[1]);
        op.mult = {M};
        return 0;
    }

    int concat(const ox::Node &n)
    {
        int64_t axis = attr_i(n, "axis", 1);
        if (axis < 0)
            axis += 4;
        if (axis != 1)
            return unsup(where(n) + ": only channel concat");
        std::vector<int> ins;
        int c = 0;
        for (size_t k = 0; k < n.input.size(); k++) {
            int t;
            if (int rc = activation(n, k, &t))
                return rc;
            ins.push_back(t);
            c += T(t).shape[3];
        }
        const std::vector<int> &s0 = T(ins[0]).shape;
        int y;
        if (int rc = quantized_output(n, {1, s0[1], s0[2], c}, &y))
            return rc;
        for (size_t k = 0; k < ins.size(); k++)
            if (int rc = requant(ins[k], T(y).q.scale, T(y).q.zero_point,
                                 T(y).name + "@in" + std::to_string(k), &ins[k]))
                return rc;
        add_op(GOpKind::Concat, ins, y).axis = 3;
        return 0;
    }

    int input_quantize(const ox::Node &n, double s, int32_t z)
    {
        const ox::ValueInfo *vi = nullptr;
        for (const auto &v : m.inputs)
            if (v.name == n.input[0])
                vi = &v;
        if (!vi || vi->dims.size() != 4 || vi->dims[0] != 1)
            return unsup("model input must be [1, C, H, W]");
        for (int64_t d : vi->dims)
            if (d < 1)
                return unsup("model input needs a fixed shape");
        const int C = int(vi->dims[1]), H = int(vi->dims[2]), W = int(vi->dims[3]);
        if (o.mean.size() != size_t(C) || o.std.size() != size_t(C))
            return bad("mean and std need one value per input channel");
        const int x = new_tensor(vi->name, {1, H, W, C}, GType::U8, 1.0, 0);
        g.inputs.push_back(x);
        std::vector<int16_t> tab(size_t(C) * 256);
        for (int c = 0; c < C; c++)
            for (int v = 0; v < 256; v++)
                tab[size_t(c) * 256 + v] = quantize16((v / 255.0 - o.mean[size_t(c)]) / o.std[size_t(c)], s, z);
        const int t = const_tensor(vi->name + "@normalize", {1, 1, C, 256}, GType::I16, tab.data(), tab.size() * 2);
        const int y = new_tensor(n.output[0], {1, H, W, C}, GType::I16, s, z);
        add_op(GOpKind::Normalize, {x, t}, y);
        quant[n.output[0]] = y;
        return 0;
    }

    int quantize(const ox::Node &n)
    {
        double s;
        int32_t z;
        if (int rc = qparams(n, &s, &z))
            return rc;
        const std::string &x = n.input[0];
        if (x == model_input)
            return input_quantize(n, s, z);
        auto it = val.find(x);
        if (it == val.end())
            return unsup(where(n) + ": quantises " + x + ", which is not computed from int16 activations");
        const Val &v = it->second;
        std::vector<int> shape;
        if (!nchw(v, &shape))
            return unsup(where(n) + ": quantises " + x + ", which is not an NCHW value in storage order");
        int &out = quant[n.output[0]];
        if (T(v.t).type == GType::F32) {
            out = new_tensor(n.output[0], shape, GType::I16, s, z);
            add_op(GOpKind::Quantize, {v.t}, out);
            return 0;
        }
        if (shape != T(v.t).shape)
            return unsup(where(n) + ": quantises a reshaped value");
        if (v.f)
            return lut(v.t, v.f, n.output[0], GType::I16, s, z, &out);
        return requant(v.t, s, z, n.output[0], &out);
    }

    int node(size_t i)
    {
        const ox::Node &n = m.nodes[i];
        const std::string &op = n.op_type;
        if (!n.domain.empty() && n.domain != "ai.onnx" &&
            !(n.domain == "com.microsoft" &&
              (op == "QuantizeLinear" || op == "DequantizeLinear" || op == "MultiHeadAttention")))
            return unsup(where(n) + ": domain " + n.domain);
        if (n.output.empty())
            return bad(where(n) + ": no output");
        if (op == "QuantizeLinear")
            return quantize(n);
        if (op == "DequantizeLinear") {
            const std::string &x = n.input[0];
            if (initializer(x)) {
                if (n.input.size() < 2 || !initializer(n.input[1]))
                    return bad(where(n) + ": constant scale needed");
                const ox::Tensor *zp = n.input.size() > 2 && !n.input[2].empty() ? initializer(n.input[2]) : nullptr;
                cdq[n.output[0]] = {initializer(x), initializer(n.input[1]), zp, attr_i(n, "axis", 1)};
                return 0;
            }
            auto it = quant.find(x);
            if (it == quant.end())
                return unsup(where(n) + ": dequantises " + x + ", which no QuantizeLinear produced");
            double s;
            int32_t z;
            if (int rc = qparams(n, &s, &z))
                return rc;
            if (float(s) != T(it->second).q.scale || z != T(it->second).q.zero_point)
                return unsup(where(n) + ": parameters differ from the QuantizeLinear's");
            val[n.output[0]] = nchw_view(it->second);
            return 0;
        }
        if (op == "Reshape" || op == "Transpose" || op == "Squeeze" || op == "Unsqueeze" || op == "Flatten" ||
            op == "Slice")
            return view(n);
        if (op == "Sigmoid" && val.count(n.input[0]) && T(val[n.input[0]].t).type == GType::F32)
            return float_sigmoid(n, val[n.input[0]]);
        Fn f;
        const int u = unary(n, &f);
        if (u < 0)
            return u;
        if (u == 0) {
            // Elementwise float function: waits in the value's f.
            const std::string *x = nullptr;
            for (const std::string &in : n.input)
                if (!in.empty() && !initializer(in))
                    x = &in;
            if (!x)
                return bad(where(n) + ": no activation input");
            auto it = val.find(*x);
            if (it == val.end() || T(it->second.t).type != GType::I16)
                return unsup(where(n) + ": input " + *x + " is not an int16 activation");
            Val v = it->second;
            const Fn g0 = v.f;
            v.f = g0 ? Fn([g0, f](double d) { return f(g0(d)); }) : f;
            val[n.output[0]] = v;
            return 0;
        }
        if ((op == "Add" || op == "Mul" || op == "Sub" || op == "Div") && n.input.size() == 2 &&
            val.count(n.input[0]) && val.count(n.input[1])) {
            const Val a = val[n.input[0]], b = val[n.input[1]];
            if (T(a.t).type == GType::I16 && same_view(a, b) && (a.f || b.f)) {
                // Two functions of the same elements (x * sigmoid(x)): one function.
                const Fn fa = a.f ? a.f : Fn([](double d) { return d; });
                const Fn fb = b.f ? b.f : Fn([](double d) { return d; });
                Val v = a;
                if (op == "Add")
                    v.f = [fa, fb](double d) { return fa(d) + fb(d); };
                else if (op == "Mul")
                    v.f = [fa, fb](double d) { return fa(d) * fb(d); };
                else if (op == "Sub")
                    v.f = [fa, fb](double d) { return fa(d) - fb(d); };
                else
                    v.f = [fa, fb](double d) { return fa(d) / fb(d); };
                val[n.output[0]] = v;
                return 0;
            }
            if (op == "Add" && (T(a.t).type == GType::F32 || T(b.t).type == GType::F32)) {
                Val fa, fb;
                if (int rc = to_f32(n.input[0], &fa))
                    return rc;
                if (int rc = to_f32(n.input[1], &fb))
                    return rc;
                if (!same_layout(fa, fb) || T(fa.t).shape != T(fb.t).shape)
                    return unsup(where(n) + ": float add of differently laid out values");
                const int y = new_tensor(n.output[0], T(fa.t).shape, GType::F32, 1.0, 0);
                add_op(GOpKind::Add, {fa.t, fb.t}, y);
                Val o = fa;
                o.t = y;
                val[n.output[0]] = o;
                return 0;
            }
        }
        if (op == "Conv")
            return conv(n);
        if (op == "Add" || op == "Mul")
            return binary(n);
        if (op == "GlobalAveragePool")
            return gap(n);
        if (op == "AveragePool")
            return avgpool(n);
        if (op == "Resize" || op == "DepthToSpace")
            return movement(n);
        if (op == "Concat")
            return concat(n);
        if (op == "MatMul")
            return matmul(n);
        if (op == "LayerNormalization")
            return layernorm(n);
        if (op == "MultiHeadAttention")
            return attention(n);
        if (op == "Softmax")
            return softmax(n);
        return unsup(where(n) + ": operator not supported");
    }

    int outputs()
    {
        for (const auto &vo : m.outputs) {
            auto fo = final_out.find(vo.name);
            if (fo != final_out.end()) {
                for (int t : fo->second)
                    g.outputs.push_back(t);
                continue;
            }
            auto it = val.find(vo.name);
            if (it == val.end())
                return unsup("model output " + vo.name + " is not computed from int16 activations");
            int t = it->second.t;
            if (T(t).type != GType::F32)
                if (int rc = lut(t, it->second.f, vo.name, GType::F32, 1.0, 0, &t))
                    return rc;
            g.outputs.push_back(t);
        }
        return 0;
    }

    // Lut that only clamps (same quantisation) after a Conv or Add whose
    // output nothing else reads: the producer clamps instead.
    void fold_clamps()
    {
        std::vector<int> readers(g.tensors.size(), 0), producer(g.tensors.size(), -1);
        for (size_t i = 0; i < g.ops.size(); i++) {
            for (int t : g.ops[i].in)
                if (t >= 0)
                    readers[size_t(t)]++;
            producer[size_t(g.ops[i].out[0])] = int(i);
        }
        for (int t : g.outputs)
            readers[size_t(t)]++;
        std::vector<char> drop(g.ops.size(), 0);
        for (size_t i = 0; i < g.ops.size(); i++) {
            GOp &L = g.ops[i];
            if (L.kind != GOpKind::Lut)
                continue;
            const int x = L.in[0], y = L.out[0];
            const GTensor &tab = T(L.in[1]);
            if (T(y).type != GType::I16 || T(x).q.scale != T(y).q.scale || T(x).q.zero_point != T(y).q.zero_point ||
                readers[size_t(x)] != 1 || producer[size_t(x)] < 0)
                continue;
            GOp &P = g.ops[size_t(producer[size_t(x)])];
            if (P.kind != GOpKind::Conv && P.kind != GOpKind::DepthwiseConv && P.kind != GOpKind::Add)
                continue;
            const int16_t *v = reinterpret_cast<const int16_t *>(tab.data.data());
            const int32_t lo = v[0], hi = v[32767];
            bool clamp = lo <= hi;
            for (int32_t q = kQ16Min; clamp && q <= kQ16Max; q++)
                clamp = v[q - kQ16Min] == std::min(std::max(q, lo), hi);
            const int32_t nlo = std::max(P.clamp_lo, lo), nhi = std::min(P.clamp_hi, hi);
            if (!clamp || nlo > nhi)
                continue;
            P.clamp_lo = nlo;
            P.clamp_hi = nhi;
            P.out[0] = y;
            producer[size_t(y)] = producer[size_t(x)];
            drop[i] = 1;
        }
        std::vector<GOp> kept;
        for (size_t i = 0; i < g.ops.size(); i++)
            if (!drop[i])
                kept.push_back(std::move(g.ops[i]));
        g.ops = std::move(kept);
    }

    int run()
    {
        for (const auto &t : m.initializers)
            init[t.name] = &t;
        for (size_t i = 0; i < m.nodes.size(); i++)
            for (const std::string &in : m.nodes[i].input)
                if (!in.empty())
                    consumers[in].push_back(i);
        std::vector<std::string> real_inputs;
        for (const auto &v : m.inputs)
            if (!init.count(v.name))
                real_inputs.push_back(v.name);
        if (real_inputs.size() != 1)
            return unsup("only models with one input");
        model_input = real_inputs[0];
        done.assign(m.nodes.size(), 0);
        for (size_t i = 0; i < m.nodes.size(); i++) {
            if (done[i])
                continue;
            if (int rc = node(i))
                return rc;
        }
        if (g.inputs.empty())
            return unsup("the model input is not quantised");
        if (int rc = outputs())
            return rc;
        fold_clamps();
        return check_graph(g, err);
    }
};

}  // namespace

int load_onnx(const std::string &path, const OnnxImportOptions &o, Graph &g, std::string *err)
{
    ox::Model m;
    if (int rc = ox::load_file(path, m, err))
        return rc;
    g = Graph{};
    Importer imp(m, o, g, err);
    return imp.run();
}

}  // namespace rknpu
