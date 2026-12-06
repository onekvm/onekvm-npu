// SPDX-License-Identifier: MIT
#include "spec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace rknpu {

using rknpu_ref::ConvSpec;

void random_coefficients(ConvModel &m, uint64_t seed)
{
    Rng r(seed);
    if (m.spec.i16) {
        // As large as the 32-bit accumulator allows for this fan-in
        // (compile_conv: 16384 * sum |w| + |bias - zx * sum w| < 2^31).
        const ConvSpec &s = m.spec;
        const int32_t fan_in = s.k_h * s.k_w * (s.depthwise ? 1 : s.in_c);
        const int32_t lim = std::max(1, std::min(32767, 65000 / fan_in));
        m.weights.resize(s.weights_size() * 2);
        for (size_t i = 0; i < s.weights_size(); i++) {
            const uint16_t v = uint16_t(int16_t(r.range(-lim, lim)));
            m.weights[2 * i] = uint8_t(v);
            m.weights[2 * i + 1] = uint8_t(v >> 8);
        }
        m.bias.resize(size_t(s.out_c));
        for (auto &b : m.bias)
            b = r.range(-(1 << 20), 1 << 20);
        return;
    }
    m.weights.resize(m.spec.weights_size());
    for (auto &w : m.weights)
        w = uint8_t(r.next());
    m.bias.resize(size_t(m.spec.out_c));
    for (auto &b : m.bias)
        b = r.range(-4096, 4096);
}

std::vector<uint8_t> random_input(const ConvSpec &s, uint64_t seed)
{
    Rng r(seed);
    std::vector<uint8_t> v(s.input_size() * s.elem_size());
    if (s.i16) {
        for (size_t i = 0; i < s.input_size(); i++) {
            const uint16_t x = uint16_t(int16_t(r.range(s.qmin(), s.qmax())));
            v[2 * i] = uint8_t(x);
            v[2 * i + 1] = uint8_t(x >> 8);
        }
        return v;
    }
    for (auto &x : v)
        x = uint8_t(r.next());
    return v;
}

void same_padding(ConvSpec &s)
{
    auto pad = [](int in, int k, int stride, int &before, int &after) {
        const int out = (in + stride - 1) / stride;
        const int total = std::max((out - 1) * stride + k - in, 0);
        before = total / 2;
        after = total - before;
    };
    pad(s.in_h, s.k_h, s.stride_h, s.pad_top, s.pad_bottom);
    pad(s.in_w, s.k_w, s.stride_w, s.pad_left, s.pad_right);
}

bool read_file(const std::string &path, std::vector<uint8_t> &out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

bool write_file(const std::string &path, const void *data, size_t size)
{
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = std::fwrite(data, 1, size, f) == size;
    return std::fclose(f) == 0 && ok;
}

namespace {

bool num(const Json *j, double &out)
{
    if (!j || j->type != Json::Number)
        return false;
    out = j->num;
    return true;
}

bool integer(const Json *j, int &out)
{
    if (!j || !j->is_int())
        return false;
    out = int(j->num);
    return true;
}

bool pair(const Json *j, int &a, int &b)
{
    if (j && j->is_int()) {
        a = b = int(j->num);
        return true;
    }
    return j && j->type == Json::Array && j->arr.size() == 2 && integer(&j->arr[0], a) &&
           integer(&j->arr[1], b);
}

std::string quant(const Json *j, const char *what, rknpu_ref::Quant &q)
{
    double scale;
    int zp = 0;
    if (!j || !num(j->get("scale"), scale))
        return std::string(what) + ".scale missing";
    if (j->get("zero_point") && !integer(j->get("zero_point"), zp))
        return std::string(what) + ".zero_point must be an integer";
    q.scale = float(scale);
    q.zero_point = zp;
    return {};
}

std::string path_in(const std::string &dir, const std::string &name)
{
    return name.empty() || name[0] == '/' || dir.empty() ? name : dir + "/" + name;
}

}  // namespace

std::string load_spec(const Json &j, const std::string &dir, ConvModel &m)
{
    if (j.type != Json::Object)
        return "spec must be an object";
    ConvSpec &s = m.spec;
    s = ConvSpec{};
    if (const Json *n = j.get("name"))
        m.name = n->str;
    const Json *dt = j.get("dtype");
    if (dt && dt->str != "u8" && dt->str != "i8" && dt->str != "i16")
        return "dtype must be u8, i8 or i16";
    s.is_signed = dt && (dt->str == "i8" || dt->str == "i16");
    s.i16 = dt && dt->str == "i16";

    const Json *in = j.get("input"), *out = j.get("output"), *w = j.get("weights");
    if (!in || !integer(in->get("height"), s.in_h) || !integer(in->get("width"), s.in_w) ||
        !integer(in->get("channels"), s.in_c))
        return "input.height/width/channels missing";
    std::string e = quant(in, "input", s.input);
    if (!e.empty())
        return e;
    if (!out)
        return "output missing";
    if ((e = quant(out, "output", s.output)).size())
        return e;
    if (const Json *d = j.get("depthwise"))
        s.depthwise = d->type == Json::Bool && d->b;
    s.out_c = s.in_c;
    if (out->get("channels") && !integer(out->get("channels"), s.out_c))
        return "output.channels must be an integer";
    if (!w || !pair(w->get("kernel"), s.k_h, s.k_w))
        return "weights.kernel missing ([height, width])";
    if ((e = quant(w, "weights", s.weights)).size())
        return e;
    if (j.get("stride") && !pair(j.get("stride"), s.stride_h, s.stride_w))
        return "stride must be [height, width]";
    if (const Json *a = j.get("activation"))
        if (!rknpu_ref::parse_activation(a->str, &s.act))
            return "unknown activation " + a->str;

    const Json *pad = j.get("padding");
    if (!pad || (pad->type == Json::String && pad->str == "valid")) {
        // no padding
    } else if (pad->type == Json::String && pad->str == "same") {
        same_padding(s);
    } else if (pad->type == Json::Array && pad->arr.size() == 4 && integer(&pad->arr[0], s.pad_top) &&
               integer(&pad->arr[1], s.pad_left) && integer(&pad->arr[2], s.pad_bottom) &&
               integer(&pad->arr[3], s.pad_right)) {
        // explicit
    } else {
        return "padding must be \"valid\", \"same\" or [top, left, bottom, right]";
    }
    if ((e = rknpu_ref::check(s)).size())
        return e;

    // Coefficients: "data" list, raw "file", or "random" seed.
    int seed;
    if (integer(w->get("random"), seed)) {
        random_coefficients(m, uint64_t(seed));
        m.bias.clear();
    } else if (const Json *f = w->get("file")) {
        if (!read_file(path_in(dir, f->str), m.weights))
            return "cannot read " + f->str;
    } else if (const Json *d = w->get("data")) {
        for (const Json &v : d->arr) {
            int x;
            if (!integer(&v, x))
                return "weights.data must hold integers";
            m.weights.push_back(uint8_t(x));
            if (s.i16)
                m.weights.push_back(uint8_t(x >> 8));
        }
    } else {
        return "weights need data, file or random";
    }
    if (m.weights.size() != s.weights_size() * s.elem_size())
        return "weights: expected " + std::to_string(s.weights_size()) + " values";

    if (const Json *b = j.get("bias")) {
        if (const Json *f = b->get("file")) {
            std::vector<uint8_t> raw;
            if (!read_file(path_in(dir, f->str), raw) || raw.size() != size_t(s.out_c) * 4)
                return "bias file must hold out_c int32 values";
            m.bias.resize(size_t(s.out_c));
            std::memcpy(m.bias.data(), raw.data(), raw.size());
        } else if (const Json *d = b->get("data")) {
            m.bias.clear();
            for (const Json &v : d->arr) {
                int x;
                if (!integer(&v, x))
                    return "bias.data must hold integers";
                m.bias.push_back(x);
            }
        } else if (integer(b->get("random"), seed)) {
            Rng r{static_cast<uint64_t>(seed)};
            m.bias.resize(size_t(s.out_c));
            const int32_t lim = s.i16 ? 1 << 20 : 4096;
            for (auto &v : m.bias)
                v = r.range(-lim, lim);
        } else {
            return "bias needs data, file or random";
        }
    }
    if (!m.bias.empty() && m.bias.size() != size_t(s.out_c))
        return "bias: expected out_c values";
    return {};
}

std::string load_spec_file(const std::string &path, ConvModel &m)
{
    std::vector<uint8_t> raw;
    if (!read_file(path, raw))
        return "cannot read " + path;
    Json j;
    const std::string e = parse_json(std::string(raw.begin(), raw.end()), j);
    if (!e.empty())
        return path + ": " + e;
    const size_t slash = path.rfind('/');
    return load_spec(j, slash == std::string::npos ? "" : path.substr(0, slash), m);
}

}  // namespace rknpu
