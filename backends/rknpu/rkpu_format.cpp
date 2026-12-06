// SPDX-License-Identifier: MIT
#include "rkpu_format.h"

#include <onekvm/npu_backend_v1.h>

#include "reference.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <set>

namespace rkpu {

namespace {

constexpr uint64_t kMaxBo = 64ull << 20;   // ONEKVM_RKNPU_MAX_BO_SIZE
constexpr uint64_t kMaxDim = 1u << 16;

int fail(std::string *err, int rc, const std::string &why)
{
    if (err)
        *err = why;
    return rc;
}

bool pow2(uint64_t v) { return v && !(v & (v - 1)); }

template <typename T>
void put(std::vector<uint8_t> &out, uint64_t at, const T &v)
{
    std::memcpy(out.data() + at, &v, sizeof(v));
}

uint64_t align8(uint64_t v) { return (v + 7) & ~uint64_t(7); }

bool is8(uint32_t dtype) { return dtype == ONEKVM_NPU_DTYPE_U8 || dtype == ONEKVM_NPU_DTYPE_I8; }
// Element types of activations: 8-bit, int16 (16-bit graphs) and float
// (model outputs and CPU tables only, never in NPU layout).
bool io_dtype(uint32_t dtype) { return is8(dtype) || dtype == ONEKVM_NPU_DTYPE_I16 || dtype == ONEKVM_NPU_DTYPE_F32; }

uint64_t elements(const TensorEntry &t)
{
    return uint64_t(t.dims[0]) * uint64_t(t.dims[1]) * uint64_t(t.dims[2]) * uint64_t(t.dims[3]);
}

bool same_dims(const TensorEntry &a, const TensorEntry &b)
{
    return !std::memcmp(a.dims, b.dims, sizeof(a.dims));
}

bool same_quant(const TensorEntry &a, const TensorEntry &b)
{
    return a.dtype == b.dtype && a.scale == b.scale && a.zero_point == b.zero_point;
}

// An activation a CPU kernel reads or writes: batch 1, NHWC, 8-bit.
bool activation(const TensorEntry &t) { return t.format == FMT_NHWC && is8(t.dtype) && t.dims[0] == 1; }

// The same for 16-bit graphs.
bool activation16(const TensorEntry &t)
{
    return t.format == FMT_NHWC && t.dtype == ONEKVM_NPU_DTYPE_I16 && t.dims[0] == 1;
}

// A constant of a CPU operator (weights, tables).
bool constant(const TensorEntry &t, uint32_t dtype)
{
    return t.format == FMT_NHWC && t.dtype == dtype && t.io == IO_INTERNAL;
}

// A float activation (row-major, vectors along dims[3]).
bool activation_f32(const TensorEntry &t)
{
    return t.format == FMT_NHWC && t.dtype == ONEKVM_NPU_DTYPE_F32 && t.dims[0] == 1;
}

bool float_param(int32_t bits, bool positive)
{
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return std::isfinite(f) && (positive ? f > 0 : f >= 0);
}

bool mult_ok(int32_t m, int32_t k) { return m >= 0 && k >= 0 && k <= 62; }

bool clamp_ok(int32_t p)
{
    const int32_t lo = clamp_lo(p), hi = clamp_hi(p);
    return -16384 <= lo && lo <= hi && hi <= 16383;
}

int check_cpu_op16(const Model &m, const CpuOpEntry &op, const std::string &what, std::string *err)
{
    const uint32_t *a = m.cpu_args.data() + op.args_first;
    const TensorEntry &in = m.tensors[a[0]], &out = m.tensors[a[op.in_count]];
    const int32_t *p = op.params;
    auto need = [&](uint32_t n) { return op.in_count == n; };
    auto arg = [&](uint32_t k) -> const TensorEntry & { return m.tensors[a[k]]; };
    switch (op.kind) {
    case CPU_MERGE16: {
        if (!need(2) || !clamp_ok(p[P_CLAMP]))
            return fail(err, -EINVAL, what + ": merge16");
        const TensorEntry &hi = arg(1);
        if (in.format != FMT_NC1HWC2 || hi.format != FMT_NC1HWC2 || in.dtype != ONEKVM_NPU_DTYPE_I8 ||
            hi.dtype != ONEKVM_NPU_DTYPE_I8 || !same_dims(in, hi) || in.c2 != hi.c2 || in.surfaces != hi.surfaces ||
            in.line_stride != hi.line_stride || in.surface_stride != hi.surface_stride || in.origin != hi.origin ||
            in.size != hi.size || in.chan_map_count || hi.chan_map_count || !activation16(out) ||
            !same_dims(in, out) || in.dims[0] != 1)
            return fail(err, -EINVAL, what + ": merge16 tensors");
        return 0;
    }
    case CPU_CONV16: {
        if (!need(3) || (p[P_DEPTHWISE] != 0 && p[P_DEPTHWISE] != 1) || !clamp_ok(p[P_CLAMP]) || p[P_CVT_SCALE] < 1 ||
            p[P_CVT_SCALE] > 0xffff || p[P_CVT_SHIFT] < 0 || p[P_CVT_SHIFT] > 60)
            return fail(err, -EINVAL, what + ": conv16");
        for (uint32_t k = P_STRIDE_H; k <= P_PAD_RIGHT; k++)
            if (p[k] < 0 || p[k] > 64)
                return fail(err, -EINVAL, what + ": conv16 parameters");
        const TensorEntry &w = arg(1);
        if (!activation16(in) || !activation16(out) || !constant(w, ONEKVM_NPU_DTYPE_I16) || out.zero_point % 128 ||
            in.zero_point < -32768 || in.zero_point > 32767)
            return fail(err, -EINVAL, what + ": conv16 tensors");
        const bool dw = p[P_DEPTHWISE];
        const int64_t kh = w.dims[1], kw = w.dims[2];
        const int64_t ph = in.dims[1] + p[P_PAD_TOP] + p[P_PAD_BOTTOM] - kh;
        const int64_t pw = in.dims[2] + p[P_PAD_LEFT] + p[P_PAD_RIGHT] - kw;
        if (!p[P_STRIDE_H] || !p[P_STRIDE_W] || kh < 1 || kw < 1 || kh > 64 || kw > 64 || ph < 0 || pw < 0 ||
            w.dims[0] != (dw ? 1 : out.dims[3]) || w.dims[3] != in.dims[3] || (dw && out.dims[3] != in.dims[3]) ||
            out.dims[1] != ph / p[P_STRIDE_H] + 1 || out.dims[2] != pw / p[P_STRIDE_W] + 1)
            return fail(err, -EINVAL, what + ": conv16 shape");
        if (a[2] != kNoTensor && (!constant(arg(2), ONEKVM_NPU_DTYPE_I32) || elements(arg(2)) != uint64_t(out.dims[3])))
            return fail(err, -EINVAL, what + ": conv16 bias");
        return 0;
    }
    case CPU_NORMALIZE:
        if (!need(2) || in.format != FMT_NHWC || in.dtype != ONEKVM_NPU_DTYPE_U8 || in.dims[0] != 1 ||
            !constant(arg(1), ONEKVM_NPU_DTYPE_I16) || elements(arg(1)) != uint64_t(in.dims[3]) * 256 ||
            !activation16(out) || !same_dims(in, out))
            return fail(err, -EINVAL, what + ": normalize");
        return 0;
    case CPU_LUT16: {
        if (!need(2))
            return fail(err, -EINVAL, what + ": lut16");
        const TensorEntry &t = arg(1);
        if (!activation16(in) || t.format != FMT_NHWC || t.io != IO_INTERNAL ||
            (t.dtype != ONEKVM_NPU_DTYPE_I16 && t.dtype != ONEKVM_NPU_DTYPE_F32) || elements(t) != 32768 ||
            out.format != FMT_NHWC || out.dtype != t.dtype || !same_dims(in, out))
            return fail(err, -EINVAL, what + ": lut16 tensors");
        return 0;
    }
    case CPU_ADD16:
        if (!need(2) || !activation16(in) || !activation16(arg(1)) || !activation16(out) || !same_dims(in, arg(1)) ||
            !same_dims(in, out) || !mult_ok(p[P_M0], p[P_K]) || !mult_ok(p[P_M1], p[P_K]) || !clamp_ok(p[P_CLAMP]))
            return fail(err, -EINVAL, what + ": add16");
        return 0;
    case CPU_MUL16: {
        const TensorEntry &sc = arg(op.in_count > 1 ? 1 : 0);
        if (!need(2) || !activation16(in) || !activation16(sc) || !activation16(out) || !same_dims(in, out) ||
            sc.dims[1] != 1 || sc.dims[2] != 1 || sc.dims[3] != in.dims[3] || !mult_ok(p[P_M0], p[P_K]))
            return fail(err, -EINVAL, what + ": mul16");
        return 0;
    }
    case CPU_GAP16:
        if (!need(1) || !activation16(in) || !activation16(out) || out.dims[1] != 1 || out.dims[2] != 1 ||
            out.dims[3] != in.dims[3] || !mult_ok(p[P_M0], p[P_K]))
            return fail(err, -EINVAL, what + ": gap16");
        return 0;
    case CPU_RESIZE16:
        if (!need(1) || !activation16(in) || !activation16(out) || !same_quant(in, out) ||
            out.dims[3] != in.dims[3] || out.dims[1] % in.dims[1] || out.dims[2] % in.dims[2] ||
            out.dims[1] / in.dims[1] > 64 || out.dims[2] / in.dims[2] > 64)
            return fail(err, -EINVAL, what + ": resize16");
        return 0;
    case CPU_D2S16: {
        const int64_t b = p[P_BLOCK];
        if (!need(1) || !activation16(in) || !activation16(out) || !same_quant(in, out) || b < 1 || b > 64 ||
            out.dims[1] != in.dims[1] * b || out.dims[2] != in.dims[2] * b || out.dims[3] * b * b != in.dims[3])
            return fail(err, -EINVAL, what + ": d2s16");
        return 0;
    }
    case CPU_REQUANT16:
        if (!need(1) || !activation16(in) || !activation16(out) || !same_dims(in, out) || !mult_ok(p[P_M0], p[P_K]))
            return fail(err, -EINVAL, what + ": requant16");
        return 0;
    case CPU_CONCAT16: {
        if (!activation16(out))
            return fail(err, -EINVAL, what + ": concat16");
        int64_t sum = 0;
        for (uint32_t k = 0; k < op.in_count; k++) {
            const TensorEntry &t = arg(k);
            if (!activation16(t) || !same_quant(t, out) || t.dims[1] != out.dims[1] || t.dims[2] != out.dims[2])
                return fail(err, -EINVAL, what + ": concat16 input");
            sum += t.dims[3];
        }
        if (sum != out.dims[3])
            return fail(err, -EINVAL, what + ": concat16 channels");
        return 0;
    }
    case CPU_AVGPOOL16: {
        for (uint32_t k : {P_STRIDE_H, P_STRIDE_W, P_FILTER_H, P_FILTER_W})
            if (p[k] < 1 || p[k] > 64)
                return fail(err, -EINVAL, what + ": avgpool16 parameters");
        const int64_t ph = in.dims[1] - p[P_FILTER_H], pw = in.dims[2] - p[P_FILTER_W];
        if (!need(1) || !activation16(in) || !activation16(out) || ph < 0 || pw < 0 ||
            out.dims[1] != ph / p[P_STRIDE_H] + 1 || out.dims[2] != pw / p[P_STRIDE_W] + 1 ||
            out.dims[3] != in.dims[3] || !mult_ok(p[P_POOL_M], p[P_POOL_K]))
            return fail(err, -EINVAL, what + ": avgpool16");
        return 0;
    }
    case CPU_QUANT16:
        if (!need(1) || !activation_f32(in) || !activation16(out) || elements(in) != elements(out) ||
            !(out.scale > 0) || !std::isfinite(out.scale))
            return fail(err, -EINVAL, what + ": quant16");
        return 0;
    case CPU_LAYERNORM:
        if (!need(3) || !activation_f32(in) || !activation_f32(out) || !same_dims(in, out) ||
            !constant(arg(1), ONEKVM_NPU_DTYPE_F32) || !constant(arg(2), ONEKVM_NPU_DTYPE_F32) ||
            elements(arg(1)) != uint64_t(in.dims[3]) || elements(arg(2)) != uint64_t(in.dims[3]) ||
            !float_param(p[P_EPS], false))
            return fail(err, -EINVAL, what + ": layernorm");
        return 0;
    case CPU_LINEAR: {
        if (!need(3))
            return fail(err, -EINVAL, what + ": linear");
        const TensorEntry &w = arg(1);
        if (!activation_f32(in) || !activation_f32(out) || !constant(w, ONEKVM_NPU_DTYPE_F32) ||
            w.dims[0] != 1 || w.dims[1] != 1 || w.dims[3] != in.dims[3] || out.dims[1] != in.dims[1] ||
            out.dims[2] != in.dims[2] || out.dims[3] != w.dims[2])
            return fail(err, -EINVAL, what + ": linear tensors");
        if (a[2] != kNoTensor && (!constant(arg(2), ONEKVM_NPU_DTYPE_F32) || elements(arg(2)) != uint64_t(w.dims[2])))
            return fail(err, -EINVAL, what + ": linear bias");
        return 0;
    }
    case CPU_MHA:
        if (!need(1) || !activation_f32(in) || !activation_f32(out) || in.dims[1] != 1 || out.dims[1] != 1 ||
            out.dims[2] != in.dims[2] || in.dims[3] != 3 * out.dims[3] || p[P_HEADS] < 1 ||
            out.dims[3] % p[P_HEADS] || !float_param(p[P_SCALE], true))
            return fail(err, -EINVAL, what + ": mha");
        return 0;
    case CPU_SWISH:
        if (!need(1) || !activation_f32(in) || !activation_f32(out) || !same_dims(in, out))
            return fail(err, -EINVAL, what + ": swish");
        return 0;
    case CPU_ADD_F32:
        if (!need(2) || !activation_f32(in) || !activation_f32(arg(1)) || !activation_f32(out) ||
            !same_dims(in, arg(1)) || !same_dims(in, out))
            return fail(err, -EINVAL, what + ": add_f32");
        return 0;
    case CPU_CTC_BEST16: {
        const TensorEntry &o2 = m.tensors[a[op.in_count + 1]];
        if (!need(2) || !activation16(in) || !constant(arg(1), ONEKVM_NPU_DTYPE_F32) || elements(arg(1)) != 32768)
            return fail(err, -EINVAL, what + ": ctc_best16");
        for (const TensorEntry *t : {&out, &o2})
            if (!activation_f32(*t) || t->dims[1] != in.dims[1] || t->dims[2] != in.dims[2] || t->dims[3] != 1)
                return fail(err, -EINVAL, what + ": ctc_best16 outputs");
        return 0;
    }
    default: return fail(err, -ENOTSUP, what + ": kind");
    }
}

int check_cpu_op(const Model &m, const CpuOpEntry &op, const std::string &what, std::string *err)
{
    const uint64_t nargs = uint64_t(op.in_count) + op.out_count;
    if (op.flags || op.reserved || op.out_count != (op.kind == CPU_CTC_BEST16 ? 2u : 1u) || !op.in_count ||
        op.args_first > m.cpu_args.size() || nargs > m.cpu_args.size() - op.args_first)
        return fail(err, -EINVAL, what);
    const uint32_t *a = m.cpu_args.data() + op.args_first;
    for (uint32_t k = 0; k < nargs; k++) {
        const bool optional_bias = (op.kind == CPU_CONV || op.kind == CPU_CONV16 || op.kind == CPU_LINEAR) && k == 2;
        if (a[k] == kNoTensor ? !optional_bias : a[k] >= m.tensors.size())
            return fail(err, -EINVAL, what + ": tensor index");
    }
    const TensorEntry &in = m.tensors[a[0]], &out = m.tensors[a[op.in_count]];
    for (uint32_t k = op.in_count; k < nargs; k++)
        if (m.tensors[a[k]].io == IO_INPUT)
            return fail(err, -EINVAL, what + ": output");
    if (op.kind >= CPU_MERGE16 && op.kind <= CPU_CTC_BEST16)
        return check_cpu_op16(m, op, what, err);
    if (!is8(out.dtype) && !(op.kind == CPU_CONVERT && out.dtype == ONEKVM_NPU_DTYPE_I16))
        return fail(err, -EINVAL, what + ": output");
    const int32_t *p = op.params;
    // Strides, pads and windows of convolutions and pools.
    if (op.kind == CPU_CONV || op.kind == CPU_AVG_POOL || op.kind == CPU_MAX_POOL)
        for (uint32_t k = P_STRIDE_H; k <= P_FILTER_W; k++)
            if (p[k] < 0 || p[k] > 0xffff)
                return fail(err, -EINVAL, what + ": parameters");
    const bool act_ok = p[P_ACT] >= 0 && p[P_ACT] <= int32_t(rknpu_ref::Activation::ReluN1To1);
    switch (op.kind) {
    case CPU_CONVERT:
        if (op.in_count != 1 || !same_dims(in, out) || !same_quant(in, out) ||
            !(is8(in.dtype) || in.dtype == ONEKVM_NPU_DTYPE_I16) || in.dims[0] != 1)
            return fail(err, -EINVAL, what + ": convert");
        return 0;
    case CPU_RESHAPE:
        if (op.in_count != 1 || !activation(in) || !activation(out) || !same_quant(in, out) ||
            elements(in) != elements(out))
            return fail(err, -EINVAL, what + ": reshape");
        return 0;
    case CPU_CONV: {
        if (op.in_count != 3 || !act_ok || (p[P_DEPTHWISE] != 0 && p[P_DEPTHWISE] != 1))
            return fail(err, -EINVAL, what + ": conv");
        const TensorEntry &w = m.tensors[a[1]];
        if (!activation(in) || !activation(out) || w.format != FMT_NHWC || w.dtype != in.dtype ||
            out.dtype != in.dtype || w.io != IO_INTERNAL)
            return fail(err, -EINVAL, what + ": conv tensors");
        rknpu_ref::ConvSpec cs;
        cpu_conv_spec(m, op, cs);
        if (w.dims[0] != (cs.depthwise ? 1 : cs.out_c) || w.dims[3] != cs.in_c ||
            !rknpu_ref::check(cs).empty() || out.dims[1] != cs.out_h() || out.dims[2] != cs.out_w())
            return fail(err, -EINVAL, what + ": conv shape");
        if (a[2] != kNoTensor) {
            const TensorEntry &b = m.tensors[a[2]];
            if (b.format != FMT_NHWC || b.dtype != ONEKVM_NPU_DTYPE_I32 || b.io != IO_INTERNAL ||
                elements(b) != uint64_t(cs.out_c))
                return fail(err, -EINVAL, what + ": conv bias");
        }
        return 0;
    }
    case CPU_AVG_POOL:
    case CPU_MAX_POOL: {
        if (op.in_count != 1 || !act_ok || !activation(in) || !activation(out) || !same_quant(in, out) ||
            !p[P_STRIDE_H] || !p[P_STRIDE_W] || !p[P_FILTER_H] || !p[P_FILTER_W] ||
            in.dims[3] != out.dims[3])
            return fail(err, -EINVAL, what + ": pool");
        const int64_t ph = in.dims[1] + p[P_PAD_TOP] + p[P_PAD_BOTTOM] - p[P_FILTER_H];
        const int64_t pw = in.dims[2] + p[P_PAD_LEFT] + p[P_PAD_RIGHT] - p[P_FILTER_W];
        if (ph < 0 || pw < 0 || out.dims[1] != ph / p[P_STRIDE_H] + 1 || out.dims[2] != pw / p[P_STRIDE_W] + 1 ||
            p[P_PAD_TOP] >= p[P_FILTER_H] || p[P_PAD_LEFT] >= p[P_FILTER_W] ||
            p[P_PAD_BOTTOM] >= p[P_FILTER_H] || p[P_PAD_RIGHT] >= p[P_FILTER_W])
            return fail(err, -EINVAL, what + ": pool shape");
        return 0;
    }
    case CPU_ADD: {
        if (op.in_count != 2 || !act_ok)
            return fail(err, -EINVAL, what + ": add");
        const TensorEntry &b = m.tensors[a[1]];
        if (!activation(in) || !activation(b) || !activation(out) || !same_dims(in, b) ||
            !same_dims(in, out) || b.dtype != in.dtype || out.dtype != in.dtype)
            return fail(err, -EINVAL, what + ": add tensors");
        return 0;
    }
    case CPU_CONCAT: {
        const int axis = p[P_AXIS];
        if (axis < 1 || axis > 3 || !activation(out))
            return fail(err, -EINVAL, what + ": concat");
        int64_t sum = 0;
        for (uint32_t k = 0; k < op.in_count; k++) {
            const TensorEntry &t = m.tensors[a[k]];
            if (!activation(t) || t.dtype != out.dtype)
                return fail(err, -EINVAL, what + ": concat input");
            for (int d = 1; d < 4; d++)
                if (d != axis && t.dims[d] != out.dims[d])
                    return fail(err, -EINVAL, what + ": concat dims");
            sum += t.dims[axis];
        }
        if (sum != out.dims[axis])
            return fail(err, -EINVAL, what + ": concat dims");
        return 0;
    }
    case CPU_SOFTMAX: {
        float beta;
        std::memcpy(&beta, &p[P_BETA], sizeof(beta));
        if (op.in_count != 1 || !activation(in) || !activation(out) || !same_dims(in, out) ||
            in.dtype != out.dtype || !std::isfinite(beta) || beta <= 0)
            return fail(err, -EINVAL, what + ": softmax");
        return 0;
    }
    default: return fail(err, -ENOTSUP, what + ": kind");
    }
}

}  // namespace

void cpu_conv_spec(const Model &m, const CpuOpEntry &op, rknpu_ref::ConvSpec &cs)
{
    const uint32_t *a = m.cpu_args.data() + op.args_first;
    const TensorEntry &in = m.tensors[a[0]], &w = m.tensors[a[1]], &out = m.tensors[a[3]];
    const int32_t *p = op.params;
    cs = rknpu_ref::ConvSpec{};
    cs.is_signed = in.dtype == ONEKVM_NPU_DTYPE_I8;
    cs.in_h = int(in.dims[1]);
    cs.in_w = int(in.dims[2]);
    cs.in_c = int(in.dims[3]);
    cs.depthwise = p[P_DEPTHWISE];
    cs.out_c = int(out.dims[3]);
    cs.k_h = int(w.dims[1]);
    cs.k_w = int(w.dims[2]);
    cs.stride_h = p[P_STRIDE_H];
    cs.stride_w = p[P_STRIDE_W];
    cs.pad_top = p[P_PAD_TOP];
    cs.pad_left = p[P_PAD_LEFT];
    cs.pad_bottom = p[P_PAD_BOTTOM];
    cs.pad_right = p[P_PAD_RIGHT];
    cs.input = {in.scale, in.zero_point};
    cs.weights = {w.scale, w.zero_point};
    cs.output = {out.scale, out.zero_point};
    cs.act = rknpu_ref::Activation(p[P_ACT]);
}

const char *soc_name(uint32_t soc)
{
    switch (soc) {
    case SOC_RV1106: return "rv1106";
    case SOC_RK3588: return "rk3588";
    default: return "unknown";
    }
}

std::vector<uint8_t> serialize(const Model &m)
{
    struct Payload {
        uint32_t type, entry_size, count;
        const void *data;
        uint64_t size;
    };
    const Payload payloads[] = {
        {SEC_BOS, sizeof(BoEntry), uint32_t(m.bos.size()), m.bos.data(), m.bos.size() * sizeof(BoEntry)},
        {SEC_TENSORS, sizeof(TensorEntry), uint32_t(m.tensors.size()), m.tensors.data(),
         m.tensors.size() * sizeof(TensorEntry)},
        {SEC_TASKS, sizeof(TaskEntry), uint32_t(m.tasks.size()), m.tasks.data(),
         m.tasks.size() * sizeof(TaskEntry)},
        {SEC_RELOCS, sizeof(RelocEntry), uint32_t(m.relocs.size()), m.relocs.data(),
         m.relocs.size() * sizeof(RelocEntry)},
        {SEC_SEGMENTS, sizeof(SegmentEntry), uint32_t(m.segments.size()), m.segments.data(),
         m.segments.size() * sizeof(SegmentEntry)},
        {SEC_BO_LISTS, 4, uint32_t(m.bo_lists.size()), m.bo_lists.data(), m.bo_lists.size() * 4},
        {SEC_DATA, 1, uint32_t(m.data_size()), m.data_bytes(), m.data_size()},
        {SEC_NOTES, 1, uint32_t(m.notes.size()), m.notes.data(), m.notes.size()},
        {SEC_CHANNEL_MAP, 4, uint32_t(m.chan_map.size()), m.chan_map.data(), m.chan_map.size() * 4},
        {SEC_CPU_OPS, sizeof(CpuOpEntry), uint32_t(m.cpu_ops.size()), m.cpu_ops.data(),
         m.cpu_ops.size() * sizeof(CpuOpEntry)},
        {SEC_CPU_ARGS, 4, uint32_t(m.cpu_args.size()), m.cpu_args.data(), m.cpu_args.size() * 4},
    };
    const uint32_t nsec = sizeof(payloads) / sizeof(payloads[0]);
    uint64_t at = sizeof(FileHeader) + nsec * sizeof(SectionEntry);
    std::vector<SectionEntry> table;
    for (const auto &p : payloads) {
        at = align8(at);
        table.push_back({p.type, p.entry_size, p.count, 0, at, p.size});
        at += p.size;
    }
    std::vector<uint8_t> out(align8(at), 0);
    FileHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(h.magic));
    h.version = kVersion;
    h.header_size = sizeof(FileHeader);
    h.soc = m.soc;
    h.section_count = nsec;
    h.section_entry_size = sizeof(SectionEntry);
    h.section_table_offset = sizeof(FileHeader);
    h.file_size = out.size();
    h.pc_data_amount_scale = m.pc_data_amount_scale;
    h.pc_task_number_bits = m.pc_task_number_bits;
    h.dma_address_bits = m.dma_address_bits;
    h.regcmd_align = m.regcmd_align;
    put(out, 0, h);
    for (uint32_t i = 0; i < nsec; i++) {
        put(out, sizeof(FileHeader) + i * sizeof(SectionEntry), table[i]);
        if (payloads[i].size)
            std::memcpy(out.data() + table[i].offset, payloads[i].data, payloads[i].size);
    }
    return out;
}

int validate(const Model &m, std::string *err)
{
    if (m.pc_data_amount_scale != 1 && m.pc_data_amount_scale != 2)
        return fail(err, -EINVAL, "pc_data_amount_scale must be 1 or 2");
    if (m.pc_task_number_bits != 12 && m.pc_task_number_bits != 16)
        return fail(err, -EINVAL, "pc_task_number_bits must be 12 or 16");
    if (m.dma_address_bits != 32)
        return fail(err, -ENOTSUP, "only 32-bit DMA addresses are supported");
    if (!pow2(m.regcmd_align) || m.regcmd_align < 16 || m.regcmd_align > 4096)
        return fail(err, -EINVAL, "regcmd_align");

    for (size_t i = 0; i < m.bos.size(); i++) {
        const BoEntry &b = m.bos[i];
        if (b.kind < BO_REGCMD || b.kind > BO_HOST || !b.size || b.size > kMaxBo ||
            !pow2(b.align) || b.align > 4096 || b.init_size > b.size ||
            b.init_offset > m.data_size() || b.init_size > m.data_size() - b.init_offset)
            return fail(err, -EINVAL, "bo " + std::to_string(i));
    }

    std::set<uint32_t> io_seen[3];
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const TensorEntry &t = m.tensors[i];
        const std::string what = "tensor " + std::to_string(i);
        if (!memchr(t.name, 0, sizeof(t.name)) || t.io > IO_OUTPUT)
            return fail(err, -EINVAL, what);
        if (!io_dtype(t.dtype) && !(t.dtype == ONEKVM_NPU_DTYPE_I32 && t.format == FMT_NHWC && t.io == IO_INTERNAL))
            return fail(err, -ENOTSUP, what + ": dtype");
        const uint64_t esize = onekvm_npu_dtype_size(t.dtype);
        if (t.ndim != 4 || (t.format != FMT_NC1HWC2 && t.format != FMT_NHWC))
            return fail(err, -ENOTSUP, what + ": layout");
        for (uint32_t d = 0; d < 4; d++)
            if (t.dims[d] <= 0 || uint64_t(t.dims[d]) > kMaxDim)
                return fail(err, -EINVAL, what + ": dims");
        // Only constants (OHWI weights) have a first dimension other than 1.
        if (t.dims[0] != 1 && (t.format != FMT_NHWC || t.io != IO_INTERNAL))
            return fail(err, -ENOTSUP, what + ": batch");
        if (t.bo >= m.bos.size() || t.offset > m.bos[t.bo].size || t.size > m.bos[t.bo].size - t.offset)
            return fail(err, -EINVAL, what + ": bo");
        if (t.io != IO_INTERNAL && !io_seen[t.io].insert(t.io_index).second)
            return fail(err, -EINVAL, what + ": duplicate io_index");
        if (t.format == FMT_NHWC) {
            if (m.bos[t.bo].kind != BO_HOST || t.size != elements(t) * esize || t.offset % esize || t.c2 || t.surfaces ||
                t.line_stride || t.surface_stride || t.pad_value || t.origin || t.chan_map_count)
                return fail(err, -EINVAL, what + ": NHWC placement");
            continue;
        }
        if (t.c2 > 64 || !t.c2 || t.dtype == ONEKVM_NPU_DTYPE_F32)
            return fail(err, -ENOTSUP, what + ": layout");
        const uint64_t top = t.origin & 0xffff, left = t.origin >> 16;
        const uint64_t h = uint64_t(t.dims[1]) + top, w = uint64_t(t.dims[2]) + left, c = uint64_t(t.dims[3]);
        if (m.bos[t.bo].kind != BO_TENSOR)
            return fail(err, -EINVAL, what + ": bo");
        if (t.surfaces < (c + t.c2 - 1) / t.c2 || t.line_stride < w * t.c2 * esize ||
            t.surface_stride < h * t.line_stride ||
            t.size < (t.surfaces - 1) * t.surface_stride + h * t.line_stride)
            return fail(err, -EINVAL, what + ": placement");
        const int32_t pad_max = esize == 2 ? 32767 : 127;
        if (t.pad_value < -pad_max - 1 || t.pad_value > pad_max)
            return fail(err, -EINVAL, what + ": pad_value");
        if (t.chan_map_count) {
            if (t.chan_map_first > m.chan_map.size() ||
                t.chan_map_count > m.chan_map.size() - t.chan_map_first ||
                t.chan_map_count > uint64_t(t.surfaces) * t.c2)
                return fail(err, -EINVAL, what + ": channel map");
            std::vector<bool> present(c);
            uint64_t found = 0;
            for (uint32_t k = 0; k < t.chan_map_count; k++) {
                const uint32_t v = m.chan_map[t.chan_map_first + k];
                const uint32_t bits = esize == 2 ? 0xffffu : 0xffu;
                const bool ok = (v & kChanConst) ? (v & ~(kChanConst | bits)) == 0 : v == kChanPad || v < c;
                if (!ok)
                    return fail(err, -EINVAL, what + ": channel map entry");
                if (!(v & (kChanConst | kChanPad)) && !present[v]) {
                    present[v] = true;
                    found++;
                }
            }
            if (found != c)
                return fail(err, -EINVAL, what + ": channel map misses a channel");
        }
    }
    for (uint32_t io : {IO_INPUT, IO_OUTPUT}) {
        if (io_seen[io].empty())
            return fail(err, -EINVAL, io == IO_INPUT ? "no input" : "no output");
        if (*io_seen[io].rbegin() != io_seen[io].size() - 1)
            return fail(err, -EINVAL, "io_index not dense");
    }
    for (const TensorEntry &t : m.tensors)
        if (t.io != IO_INTERNAL && !io_dtype(t.dtype))
            return fail(err, -EINVAL, "input or output dtype");

    for (size_t i = 0; i < m.cpu_ops.size(); i++)
        if (int rc = check_cpu_op(m, m.cpu_ops[i], "cpu op " + std::to_string(i), err))
            return rc;

    const uint64_t max_tasks = (1ull << m.pc_task_number_bits) - 1;
    for (size_t i = 0; i < m.segments.size(); i++) {
        const SegmentEntry &s = m.segments[i];
        const std::string what = "segment " + std::to_string(i);
        if (s.kind == SEG_CPU) {
            if (!s.count || s.first > m.cpu_ops.size() || s.count > m.cpu_ops.size() - s.first ||
                s.bo_list || s.in_count || s.out_count || s.reserved[0] || s.reserved[1])
                return fail(err, -EINVAL, what);
            continue;
        }
        if (s.kind != SEG_NPU || !s.count || s.count > max_tasks || s.first > m.tasks.size() ||
            s.count > m.tasks.size() - s.first)
            return fail(err, -EINVAL, what);
        if (uint64_t(s.bo_list) + s.in_count + s.out_count > m.bo_lists.size() || !s.out_count)
            return fail(err, -EINVAL, what + ": bo list");
        for (uint32_t k = 0; k < s.in_count + s.out_count; k++)
            if (m.bo_lists[s.bo_list + k] >= m.bos.size() || m.bos[m.bo_lists[s.bo_list + k]].kind == BO_HOST)
                return fail(err, -EINVAL, what + ": bo list entry");
        for (uint32_t k = s.first; k < s.first + s.count; k++)
            if (m.tasks[k].segment != i)
                return fail(err, -EINVAL, what + ": task segment");
    }
    if (m.segments.empty())
        return fail(err, -EINVAL, "no segments");

    for (size_t i = 0; i < m.tasks.size(); i++) {
        const TaskEntry &t = m.tasks[i];
        const std::string what = "task " + std::to_string(i);
        if (t.segment >= m.segments.size() || m.segments[t.segment].kind != SEG_NPU ||
            t.regcmd_bo >= m.bos.size() ||
            m.bos[t.regcmd_bo].kind != BO_REGCMD)
            return fail(err, -EINVAL, what);
        const uint64_t fetch = fetch_bytes(t.regcmd_count, m.pc_data_amount_scale);
        if (!t.regcmd_count || t.regcmd_offset % m.regcmd_align ||
            t.regcmd_offset > m.bos[t.regcmd_bo].size ||
            fetch > m.bos[t.regcmd_bo].size - t.regcmd_offset)
            return fail(err, -EINVAL, what + ": regcmd range");
        // PC_DATA_AMOUNT is a 16-bit field holding beats - 1.
        if (fetch / 8 / m.pc_data_amount_scale - 1 > 0xffff)
            return fail(err, -EINVAL, what + ": regcmd too long");
        if (!t.int_mask || t.int_mask > 0x1ffff)
            return fail(err, -EINVAL, what + ": int_mask");
    }

    for (size_t i = 0; i < m.relocs.size(); i++) {
        const RelocEntry &r = m.relocs[i];
        const std::string what = "reloc " + std::to_string(i);
        if (r.type != RELOC_REGCMD_VALUE)
            return fail(err, -ENOTSUP, what + ": type");
        if (r.bo >= m.bos.size() || m.bos[r.bo].kind != BO_REGCMD || r.offset % 8 ||
            r.offset > m.bos[r.bo].init_size || m.bos[r.bo].init_size - r.offset < 8 ||
            r.target_bo >= m.bos.size() || m.bos[r.target_bo].kind == BO_HOST ||
            r.addend >= m.bos[r.target_bo].size)
            return fail(err, -EINVAL, what);
        uint64_t entry;
        std::memcpy(&entry, m.data_bytes() + m.bos[r.bo].init_offset + r.offset, 8);
        if ((entry >> 16) & 0xffffffffull)
            return fail(err, -EINVAL, what + ": template value not zero");
    }
    return 0;
}

int parse(const uint8_t *data, uint64_t size, Model &m, std::string *err, bool borrow_data)
{
    m = Model{};
    FileHeader h;
    if (size < sizeof(h))
        return fail(err, -EINVAL, "short file");
    std::memcpy(&h, data, sizeof(h));
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)))
        return fail(err, -EINVAL, "bad magic");
    if (h.version != kVersion)
        return fail(err, h.version > kVersion ? -ENOTSUP : -EINVAL, "version");
    if (h.header_size < sizeof(h) || h.header_size > size || h.file_size != size ||
        h.section_entry_size < sizeof(SectionEntry) || h.section_count > 64 ||
        h.section_table_offset > size ||
        uint64_t(h.section_count) * h.section_entry_size > size - h.section_table_offset)
        return fail(err, -EINVAL, "header");
    m.soc = h.soc;
    m.pc_data_amount_scale = h.pc_data_amount_scale;
    m.pc_task_number_bits = h.pc_task_number_bits;
    m.dma_address_bits = h.dma_address_bits;
    m.regcmd_align = h.regcmd_align;

    std::set<uint32_t> seen;
    for (uint32_t i = 0; i < h.section_count; i++) {
        SectionEntry s;
        std::memcpy(&s, data + h.section_table_offset + uint64_t(i) * h.section_entry_size, sizeof(s));
        if (!s.entry_size || s.offset > size || s.size > size - s.offset ||
            uint64_t(s.entry_size) * s.count != s.size)
            return fail(err, -EINVAL, "section " + std::to_string(i));
        if (!seen.insert(s.type).second)
            return fail(err, -EINVAL, "duplicate section");
        const uint8_t *p = data + s.offset;
        auto table = [&](auto &vec) {
            using T = typename std::decay_t<decltype(vec)>::value_type;
            if (s.entry_size < sizeof(T) && s.count)
                return false;
            vec.resize(s.count);
            for (uint32_t k = 0; k < s.count; k++)
                std::memcpy(&vec[k], p + uint64_t(k) * s.entry_size, sizeof(T));
            return true;
        };
        bool ok = true;
        switch (s.type) {
        case SEC_BOS: ok = table(m.bos); break;
        case SEC_TENSORS: ok = table(m.tensors); break;
        case SEC_TASKS: ok = table(m.tasks); break;
        case SEC_RELOCS: ok = table(m.relocs); break;
        case SEC_SEGMENTS: ok = table(m.segments); break;
        case SEC_BO_LISTS: ok = table(m.bo_lists); break;
        case SEC_CHANNEL_MAP: ok = table(m.chan_map); break;
        case SEC_CPU_OPS: ok = table(m.cpu_ops); break;
        case SEC_CPU_ARGS: ok = table(m.cpu_args); break;
        case SEC_DATA:
            if (s.entry_size != 1)
                return fail(err, -EINVAL, "data section");
            if (borrow_data) {
                m.data_view = p;
                m.data_view_size = s.size;
            } else {
                m.data.assign(p, p + s.size);
            }
            break;
        case SEC_NOTES:
            if (s.entry_size != 1)
                return fail(err, -EINVAL, "notes section");
            m.notes.assign(reinterpret_cast<const char *>(p), s.size);
            break;
        default: break;   // newer optional section
        }
        if (!ok)
            return fail(err, -EINVAL, "section entry size");
    }
    return validate(m, err);
}

}  // namespace rkpu
