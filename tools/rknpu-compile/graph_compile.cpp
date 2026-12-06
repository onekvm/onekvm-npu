// SPDX-License-Identifier: MIT
#include "graph_compile.h"

#include <onekvm/npu_backend_v1.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace rknpu {

namespace {

int fail(std::string *err, int rc, const std::string &why)
{
    if (err)
        *err = why;
    return rc;
}

uint32_t dtype_of(GType t)
{
    switch (t) {
    case GType::U8: return ONEKVM_NPU_DTYPE_U8;
    case GType::I8: return ONEKVM_NPU_DTYPE_I8;
    case GType::I16: return ONEKVM_NPU_DTYPE_I16;
    case GType::F32: return ONEKVM_NPU_DTYPE_F32;
    default: return ONEKVM_NPU_DTYPE_I32;
    }
}

// Graph shapes as the 4-D dims the model format uses: NHWC as is, [1, N]
// as [1, 1, 1, N], conv weights OHWI / 1HWC as is.
bool dims4(const std::vector<int> &shape, int64_t dims[4])
{
    if (shape.empty() || shape.size() > 4)
        return false;
    for (int k = 0; k < 4; k++)
        dims[k] = 1;
    // 2-D [1, N] and 1-D [N] keep the last dimension as channels.
    const size_t lead = 4 - shape.size();
    for (size_t k = 0; k < shape.size(); k++)
        dims[lead + k] = shape[k];
    if (shape.size() == 2 && shape[0] != 1)
        return false;
    return true;
}

void set_name(rkpu::TensorEntry &t, int index, const std::string &name, const char *suffix = "")
{
    std::string n = "t" + std::to_string(index) + suffix + " " + name;
    if (n.size() >= rkpu::kNameMax)
        n = n.substr(0, rkpu::kNameMax - 1);
    std::memset(t.name, 0, sizeof(t.name));
    std::memcpy(t.name, n.data(), n.size());
}

struct Builder {
    const Graph &g;
    const GraphCompileOptions &o;
    GraphCompileOutput &out;
    rkpu::Model &m;
    std::vector<int> host, npu_out;   // graph tensor -> model tensor (-1)
    uint32_t cpu_first = 0, cpu_count = 0;

    Builder(const Graph &graph, const GraphCompileOptions &opt, GraphCompileOutput &o_)
        : g(graph), o(opt), out(o_), m(o_.model), host(graph.tensors.size(), -1),
          npu_out(graph.tensors.size(), -1)
    {
    }

    void flush_cpu()
    {
        if (cpu_count)
            m.segments.push_back({rkpu::SEG_CPU, cpu_first, cpu_count, 0, 0, 0, {0, 0}});
        cpu_count = 0;
    }

    void add_cpu(uint32_t kind, const std::vector<uint32_t> &in, const std::vector<uint32_t> &outs,
                 const int32_t *params = nullptr)
    {
        if (!cpu_count)
            cpu_first = uint32_t(m.cpu_ops.size());
        rkpu::CpuOpEntry op{};
        op.kind = kind;
        op.args_first = uint32_t(m.cpu_args.size());
        op.in_count = uint32_t(in.size());
        op.out_count = uint32_t(outs.size());
        if (params)
            std::memcpy(op.params, params, sizeof(op.params));
        m.cpu_args.insert(m.cpu_args.end(), in.begin(), in.end());
        m.cpu_args.insert(m.cpu_args.end(), outs.begin(), outs.end());
        m.cpu_ops.push_back(op);
        cpu_count++;
    }
    void add_cpu(uint32_t kind, const std::vector<uint32_t> &in, uint32_t output, const int32_t *params = nullptr)
    {
        add_cpu(kind, in, std::vector<uint32_t>{output}, params);
    }

    uint32_t add_host_bo(uint64_t size, const void *init, uint64_t init_size)
    {
        rkpu::BoEntry b{};
        b.kind = rkpu::BO_HOST;
        b.size = std::max<uint64_t>(size, 1);
        b.align = 64;
        b.init_offset = m.data.size();
        b.init_size = init_size;
        const uint8_t *p = static_cast<const uint8_t *>(init);
        if (init_size)
            m.data.insert(m.data.end(), p, p + init_size);
        while (m.data.size() % 8)
            m.data.push_back(0);
        m.bos.push_back(b);
        return uint32_t(m.bos.size() - 1);
    }

    // NHWC tensor in its own host buffer; constants get their bytes.
    int nhwc_tensor(int gt, const char *suffix, bool constant)
    {
        const GTensor &src = g.tensors[size_t(gt)];
        rkpu::TensorEntry t{};
        set_name(t, gt, src.name, suffix);
        t.io = rkpu::IO_INTERNAL;
        t.dtype = dtype_of(src.type);
        t.ndim = 4;
        if (!dims4(src.shape, t.dims))
            return -1;
        t.scale = src.q.scale;
        t.zero_point = src.q.zero_point;
        t.format = rkpu::FMT_NHWC;
        const uint64_t esize = type_size(src.type);
        t.size = uint64_t(t.dims[0]) * t.dims[1] * t.dims[2] * t.dims[3] * esize;
        if (constant && src.data.size() != t.size)
            return -1;
        t.bo = add_host_bo(t.size, constant ? src.data.data() : nullptr, constant ? t.size : 0);
        m.tensors.push_back(t);
        return int(m.tensors.size() - 1);
    }

    // A constant as an NHWC host tensor with the given 4-D dims.
    uint32_t const_tensor(int gt, const char *suffix, const int64_t dims[4])
    {
        const GTensor &src = g.tensors[size_t(gt)];
        rkpu::TensorEntry t{};
        set_name(t, gt, src.name, suffix);
        t.io = rkpu::IO_INTERNAL;
        t.dtype = dtype_of(src.type);
        t.ndim = 4;
        for (int k = 0; k < 4; k++)
            t.dims[k] = dims[k];
        t.scale = src.q.scale;
        t.zero_point = src.q.zero_point;
        t.format = rkpu::FMT_NHWC;
        t.size = src.data.size();
        t.bo = add_host_bo(t.size, src.data.data(), t.size);
        m.tensors.push_back(t);
        return uint32_t(m.tensors.size() - 1);
    }

    // The activation as an NHWC host tensor, converting the NPU output to
    // it on first use.
    int ensure_host(int gt)
    {
        if (host[size_t(gt)] >= 0)
            return host[size_t(gt)];
        const int t = nhwc_tensor(gt, "", false);
        if (t < 0)
            return -1;
        host[size_t(gt)] = t;
        if (npu_out[size_t(gt)] >= 0)
            add_cpu(rkpu::CPU_CONVERT, {uint32_t(npu_out[size_t(gt)])}, uint32_t(t));
        return t;
    }

    // Appends a compiled single-convolution model; returns its first tensor.
    uint32_t append(const rkpu::Model &src)
    {
        const uint32_t bo0 = uint32_t(m.bos.size()), t0 = uint32_t(m.tensors.size());
        const uint32_t task0 = uint32_t(m.tasks.size()), seg0 = uint32_t(m.segments.size());
        const uint32_t list0 = uint32_t(m.bo_lists.size()), map0 = uint32_t(m.chan_map.size());
        const uint64_t data0 = m.data.size();
        m.data.insert(m.data.end(), src.data.begin(), src.data.end());
        while (m.data.size() % 8)
            m.data.push_back(0);
        for (rkpu::BoEntry b : src.bos) {
            b.init_offset += data0;
            m.bos.push_back(b);
        }
        for (rkpu::TensorEntry t : src.tensors) {
            t.bo += bo0;
            if (t.chan_map_count)
                t.chan_map_first += map0;
            m.tensors.push_back(t);
        }
        for (rkpu::TaskEntry t : src.tasks) {
            t.segment += seg0;
            t.regcmd_bo += bo0;
            m.tasks.push_back(t);
        }
        for (rkpu::RelocEntry r : src.relocs) {
            r.bo += bo0;
            r.target_bo += bo0;
            m.relocs.push_back(r);
        }
        for (rkpu::SegmentEntry s : src.segments) {
            s.first += task0;
            s.bo_list += list0;
            m.segments.push_back(s);
        }
        for (uint32_t b : src.bo_lists)
            m.bo_lists.push_back(b + bo0);
        m.chan_map.insert(m.chan_map.end(), src.chan_map.begin(), src.chan_map.end());
        return t0;
    }
};

// A 16-bit graph op as a CPU operator: ins (the activations) gains its
// constants; kind and params are set.
int cpu16(Builder &b, const GOp &op, const std::string &where, std::vector<uint32_t> &ins, int32_t *p,
          uint32_t &kind, std::string *err)
{
    const Graph &g = b.g;
    auto mult = [&](size_t k, uint32_t pm) {
        p[pm] = op.mult[k].m;
        p[rkpu::P_K] = op.mult[k].k;
    };
    switch (op.kind) {
    case GOpKind::Conv:
    case GOpKind::DepthwiseConv: {
        const GTensor &w = g.tensors[size_t(op.in[1])];
        int64_t d[4];
        if (!dims4(w.shape, d))
            return fail(err, -EINVAL, where + ": weights");
        ins.push_back(b.const_tensor(op.in[1], "@w", d));
        if (op.in[2] >= 0) {
            const int64_t bd[4] = {1, 1, 1, int64_t(g.tensors[size_t(op.in[2])].elements())};
            ins.push_back(b.const_tensor(op.in[2], "@b", bd));
        } else {
            ins.push_back(rkpu::kNoTensor);
        }
        p[rkpu::P_STRIDE_H] = op.stride_h;
        p[rkpu::P_STRIDE_W] = op.stride_w;
        p[rkpu::P_PAD_TOP] = op.pad_top;
        p[rkpu::P_PAD_LEFT] = op.pad_left;
        p[rkpu::P_PAD_BOTTOM] = op.pad_bottom;
        p[rkpu::P_PAD_RIGHT] = op.pad_right;
        p[rkpu::P_DEPTHWISE] = op.kind == GOpKind::DepthwiseConv;
        p[rkpu::P_CVT_SCALE] = int32_t(op.cvt_scale);
        p[rkpu::P_CVT_SHIFT] = int32_t(op.cvt_shift);
        p[rkpu::P_CLAMP] = rkpu::clamp_param(op.clamp_lo, op.clamp_hi);
        kind = rkpu::CPU_CONV16;
        return 0;
    }
    case GOpKind::Normalize:
    case GOpKind::Lut: {
        const int64_t d[4] = {1, 1, 1, int64_t(g.tensors[size_t(op.in[1])].elements())};
        ins.push_back(b.const_tensor(op.in[1], op.kind == GOpKind::Lut ? "@table" : "@tables", d));
        kind = op.kind == GOpKind::Lut ? rkpu::CPU_LUT16 : rkpu::CPU_NORMALIZE;
        return 0;
    }
    case GOpKind::Add:
        if (g.tensors[size_t(op.out[0])].type == GType::F32) {
            kind = rkpu::CPU_ADD_F32;
            return 0;
        }
        mult(1, rkpu::P_M1);
        mult(0, rkpu::P_M0);
        p[rkpu::P_CLAMP] = rkpu::clamp_param(op.clamp_lo, op.clamp_hi);
        kind = rkpu::CPU_ADD16;
        return 0;
    case GOpKind::Mul: mult(0, rkpu::P_M0); kind = rkpu::CPU_MUL16; return 0;
    case GOpKind::GlobalAvgPool: mult(0, rkpu::P_M0); kind = rkpu::CPU_GAP16; return 0;
    case GOpKind::Requant: mult(0, rkpu::P_M0); kind = rkpu::CPU_REQUANT16; return 0;
    case GOpKind::Resize: kind = rkpu::CPU_RESIZE16; return 0;
    case GOpKind::DepthToSpace:
        p[rkpu::P_BLOCK] = op.factor_h;
        kind = rkpu::CPU_D2S16;
        return 0;
    case GOpKind::Concat: kind = rkpu::CPU_CONCAT16; return 0;
    case GOpKind::AvgPool:
        p[rkpu::P_STRIDE_H] = op.stride_h;
        p[rkpu::P_STRIDE_W] = op.stride_w;
        p[rkpu::P_FILTER_H] = op.filter_h;
        p[rkpu::P_FILTER_W] = op.filter_w;
        p[rkpu::P_POOL_M] = op.mult[0].m;
        p[rkpu::P_POOL_K] = op.mult[0].k;
        kind = rkpu::CPU_AVGPOOL16;
        return 0;
    case GOpKind::Quantize: kind = rkpu::CPU_QUANT16; return 0;
    case GOpKind::LayerNorm: {
        const int64_t d[4] = {1, 1, 1, int64_t(g.tensors[size_t(op.in[1])].elements())};
        ins.push_back(b.const_tensor(op.in[1], "@gamma", d));
        ins.push_back(b.const_tensor(op.in[2], "@beta", d));
        std::memcpy(&p[rkpu::P_EPS], &op.eps, sizeof(float));
        kind = rkpu::CPU_LAYERNORM;
        return 0;
    }
    case GOpKind::Linear: {
        const GTensor &w = g.tensors[size_t(op.in[1])];
        const int64_t d[4] = {1, 1, w.shape[2], w.shape[3]};
        ins.push_back(b.const_tensor(op.in[1], "@w", d));
        if (op.in[2] >= 0) {
            const int64_t bd[4] = {1, 1, 1, w.shape[2]};
            ins.push_back(b.const_tensor(op.in[2], "@b", bd));
        } else {
            ins.push_back(rkpu::kNoTensor);
        }
        kind = rkpu::CPU_LINEAR;
        return 0;
    }
    case GOpKind::Attention:
        p[rkpu::P_HEADS] = op.heads;
        std::memcpy(&p[rkpu::P_SCALE], &op.scale, sizeof(float));
        kind = rkpu::CPU_MHA;
        return 0;
    case GOpKind::Swish: kind = rkpu::CPU_SWISH; return 0;
    case GOpKind::CtcBest: {
        const int64_t d[4] = {1, 1, 1, 32768};
        ins.push_back(b.const_tensor(op.in[1], "@exp", d));
        kind = rkpu::CPU_CTC_BEST16;
        return 0;
    }
    default: return fail(err, -ENOTSUP, where + ": not a 16-bit CPU operator");
    }
}

bool conv_like(GOpKind k)
{
    return k == GOpKind::Conv || k == GOpKind::DepthwiseConv || k == GOpKind::FullyConnected;
}

rknpu_ref::Activation act_of(const GOp &op) { return op.act; }

// Activation buffers whose lifetimes do not overlap share one buffer.
// Lifetime: the steps (NPU segment, CPU operator) using any tensor in the
// buffer; graph inputs live from the start, outputs to the end. Buffers
// with initial contents (constants, tail fills) are never shared.
void share_memory(rkpu::Model &m)
{
    const size_t nb = m.bos.size();
    std::vector<int64_t> first(nb, INT64_MAX), last(nb, -1);
    auto use = [&](uint32_t bo, int64_t step) {
        first[bo] = std::min(first[bo], step);
        last[bo] = std::max(last[bo], step);
    };
    int64_t step = 0;
    for (const auto &s : m.segments) {
        if (s.kind == rkpu::SEG_NPU) {
            for (uint32_t k = 0; k < s.in_count + s.out_count; k++)
                use(m.bo_lists[s.bo_list + k], step);
            step++;
            continue;
        }
        for (uint32_t i = s.first; i < s.first + s.count; i++, step++) {
            const auto &op = m.cpu_ops[i];
            for (uint32_t k = 0; k < op.in_count + op.out_count; k++) {
                const uint32_t t = m.cpu_args[op.args_first + k];
                if (t != rkpu::kNoTensor)
                    use(m.tensors[t].bo, step);
            }
        }
    }
    for (const auto &t : m.tensors) {
        if (t.io == rkpu::IO_INPUT)
            use(t.bo, -1);
        if (t.io == rkpu::IO_OUTPUT)
            use(t.bo, step);
    }
    std::vector<uint32_t> order;
    for (uint32_t b = 0; b < nb; b++)
        if ((m.bos[b].kind == rkpu::BO_TENSOR || m.bos[b].kind == rkpu::BO_HOST) && !m.bos[b].init_size &&
            last[b] >= 0)
            order.push_back(b);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return first[a] < first[b]; });
    // Greedy interval colouring per buffer kind.
    struct Slot {
        uint32_t kind;
        int64_t free_after;
        std::vector<uint32_t> members;
    };
    std::vector<Slot> slots;
    std::vector<int> slot_of(nb, -1);
    for (uint32_t b : order) {
        int pick = -1;
        for (size_t s = 0; s < slots.size(); s++)
            if (slots[s].kind == m.bos[b].kind && slots[s].free_after < first[b] &&
                (pick < 0 || slots[s].free_after > slots[size_t(pick)].free_after))
                pick = int(s);
        if (pick < 0) {
            slots.push_back({m.bos[b].kind, -2, {}});
            pick = int(slots.size() - 1);
        }
        slots[size_t(pick)].free_after = last[b];
        slots[size_t(pick)].members.push_back(b);
        slot_of[b] = pick;
    }
    // New buffer table: unshared buffers keep their entry; each slot becomes
    // one buffer as large and as aligned as its largest member.
    std::vector<uint32_t> remap(nb);
    std::vector<rkpu::BoEntry> bos;
    std::vector<int> slot_bo(slots.size(), -1);
    for (uint32_t b = 0; b < nb; b++) {
        if (slot_of[b] < 0) {
            remap[b] = uint32_t(bos.size());
            bos.push_back(m.bos[b]);
            continue;
        }
        const int s = slot_of[b];
        if (slot_bo[size_t(s)] < 0) {
            slot_bo[size_t(s)] = int(bos.size());
            bos.push_back(m.bos[b]);
        }
        rkpu::BoEntry &e = bos[size_t(slot_bo[size_t(s)])];
        e.size = std::max(e.size, m.bos[b].size);
        e.align = std::max(e.align, m.bos[b].align);
        remap[b] = uint32_t(slot_bo[size_t(s)]);
    }
    m.bos = bos;
    for (auto &t : m.tensors)
        t.bo = remap[t.bo];
    for (auto &t : m.tasks)
        t.regcmd_bo = remap[t.regcmd_bo];
    for (auto &r : m.relocs) {
        r.bo = remap[r.bo];
        r.target_bo = remap[r.target_bo];
    }
    for (auto &b : m.bo_lists)
        b = remap[b];
}

}  // namespace

int compile_graph(const Graph &g, const GraphCompileOptions &o, GraphCompileOutput &out, std::string *err)
{
    out = GraphCompileOutput{};
    if (int rc = check_graph(g, err))
        return rc;
    rkpu::Model &m = out.model;
    m.soc = o.soc.soc;
    m.pc_data_amount_scale = o.soc.pc_data_amount_scale;
    m.pc_task_number_bits = o.soc.pc_task_number_bits;
    m.dma_address_bits = 32;
    m.regcmd_align = o.soc.regcmd_align;
    out.layers.resize(g.ops.size());

    // Which tensors each op reads (activations only) and how often.
    std::vector<int> readers(g.tensors.size(), 0);
    auto act_inputs = [&](const GOp &op) {
        std::vector<int> v;
        if (conv_like(op.kind))
            v.push_back(op.in[0]);
        else
            for (int t : op.in)
                if (t >= 0 && !g.tensors[size_t(t)].is_const())
                    v.push_back(t);
        return v;
    };
    for (const GOp &op : g.ops)
        for (int t : act_inputs(op))
            readers[size_t(t)]++;

    // Convolutions first: which ones the NPU takes.
    std::vector<CompileOutput> conv(g.ops.size());
    std::vector<bool> on_npu(g.ops.size(), false);
    for (size_t i = 0; i < g.ops.size(); i++) {
        const GOp &op = g.ops[i];
        if (!conv_like(op.kind))
            continue;
        if (!g.tensors[size_t(op.in[1])].channel_scale.empty())
            return fail(err, -ENOTSUP, "op " + std::to_string(i) + ": per-channel quantisation");
        GraphLayer &L = out.layers[i];
        if (!o.npu || std::count(o.force_cpu.begin(), o.force_cpu.end(), int(i))) {
            L.why = "kept on the CPU";
            continue;
        }
        ConvModel cm;
        if (!conv_spec(g, op, cm.spec))
            return fail(err, -EINVAL, "op " + std::to_string(i) + ": convolution parameters");
        if (cm.spec.i16 && (op.kind == GOpKind::FullyConnected || (cm.spec.k_h == 1 && cm.spec.k_w == 1 &&
                                                                    cm.spec.in_h * cm.spec.in_w <= o.cpu16_pixels))) {
            // Tiny 16-bit convs (SE blocks on pooled vectors): the CPU is
            // faster than a round trip through the NPU.
            L.why = "small 16-bit conv";
            continue;
        }
        cm.name = g.tensors[size_t(op.out[0])].name.substr(0, 60);
        cm.weights = g.tensors[size_t(op.in[1])].data;
        if (op.in.size() > 2 && op.in[2] >= 0) {
            const auto &b = g.tensors[size_t(op.in[2])].data;
            cm.bias.resize(b.size() / 4);
            std::memcpy(cm.bias.data(), b.data(), cm.bias.size() * 4);
        }
        std::string why;
        const int rc = compile_conv(cm, o.soc, conv[i], &why);
        if (rc == -ENOTSUP) {
            L.why = why;
            continue;
        }
        if (rc)
            return fail(err, rc, "op " + std::to_string(i) + ": " + why);
        if (cm.spec.i16 && (conv[i].requant.scale != op.cvt_scale || conv[i].requant.shift != op.cvt_shift))
            return fail(err, -EINVAL, "op " + std::to_string(i) + ": OUT_CVT " + std::to_string(conv[i].requant.scale) +
                                          " >> " + std::to_string(conv[i].requant.shift) + " differs from the graph's " +
                                          std::to_string(op.cvt_scale) + " >> " + std::to_string(op.cvt_shift));
        on_npu[i] = true;
        L.npu = true;
        L.requant = conv[i].requant;
        L.tasks = uint32_t(conv[i].model.tasks.size());
        L.weight_bo_bytes = conv[i].model.bos[CBO_WEIGHTS].size;
        L.dma_read = conv[i].dma_read;
        L.dma_weight = conv[i].dma_weight;
        L.dma_write = conv[i].dma_write;
        out.dma_read += L.dma_read;
        out.dma_weight += L.dma_weight;
        out.dma_write += L.dma_write;
    }

    Builder b(g, o, out);
    std::vector<int> direct_input(g.tensors.size(), -1);   // graph input fed straight to one NPU conv
    for (size_t k = 0; k < g.inputs.size(); k++) {
        const int gt = g.inputs[k];
        if (readers[size_t(gt)] != 1)
            continue;
        for (size_t i = 0; i < g.ops.size(); i++)
            if (on_npu[i] && g.ops[i].in[0] == gt)
                direct_input[size_t(gt)] = int(k);
    }
    for (size_t k = 0; k < g.inputs.size(); k++) {
        const int gt = g.inputs[k];
        if (direct_input[size_t(gt)] >= 0)
            continue;
        const int t = b.ensure_host(gt);
        if (t < 0)
            return fail(err, -ENOTSUP, "input shape");
        m.tensors[size_t(t)].io = rkpu::IO_INPUT;
        m.tensors[size_t(t)].io_index = uint32_t(k);
    }

    for (size_t i = 0; i < g.ops.size(); i++) {
        const GOp &op = g.ops[i];
        const std::string where = "op " + std::to_string(i) + " (" + op_name(op.kind) + ")";
        const int gout = op.out[0];
        int32_t p[10] = {};
        if (on_npu[i]) {
            const int gin = op.in[0];
            const bool wide = g.tensors[size_t(gin)].type == GType::I16;
            int src = -1;
            if (direct_input[size_t(gin)] < 0) {
                src = b.npu_out[size_t(gin)] >= 0 && !wide ? b.npu_out[size_t(gin)] : b.ensure_host(gin);
                if (src < 0)
                    return fail(err, -ENOTSUP, where + ": input shape");
            }
            const uint32_t conv_in = uint32_t(m.tensors.size());
            // The convert writes the conv's input tensor, appended next.
            if (src >= 0)
                b.add_cpu(rkpu::CPU_CONVERT, {uint32_t(src)}, conv_in);
            b.flush_cpu();
            const uint32_t t0 = b.append(conv[i].model);
            rkpu::TensorEntry &ti = m.tensors[t0], &to = m.tensors[t0 + 1];
            set_name(ti, gin, g.tensors[size_t(gin)].name, "@in");
            ti.io = rkpu::IO_INTERNAL;
            ti.io_index = 0;
            if (direct_input[size_t(gin)] >= 0) {
                ti.io = rkpu::IO_INPUT;
                ti.io_index = uint32_t(direct_input[size_t(gin)]);
            }
            set_name(to, gout, g.tensors[size_t(gout)].name, "@npu");
            to.io = rkpu::IO_INTERNAL;
            to.io_index = 0;
            if (wide) {
                // The two int8 passes, merged into the host tensor.
                rkpu::TensorEntry &th = m.tensors[t0 + 2];
                set_name(th, gout, g.tensors[size_t(gout)].name, "@hi");
                th.io = rkpu::IO_INTERNAL;
                th.io_index = 0;
                set_name(m.tensors[t0 + 1], gout, g.tensors[size_t(gout)].name, "@lo");
                const int h_out = b.nhwc_tensor(gout, "", false);
                if (h_out < 0)
                    return fail(err, -ENOTSUP, where + ": output shape");
                b.host[size_t(gout)] = h_out;
                p[rkpu::P_CLAMP] = rkpu::clamp_param(op.clamp_lo, op.clamp_hi);
                b.add_cpu(rkpu::CPU_MERGE16, {t0 + 1, t0 + 2}, uint32_t(h_out), p);
                continue;
            }
            // FC outputs are [1, N]: the conv's [1, 1, 1, N] is the same.
            b.npu_out[size_t(gout)] = int(t0 + 1);
            continue;
        }
        std::vector<uint32_t> ins;
        for (int t : act_inputs(op)) {
            const int h = b.ensure_host(t);
            if (h < 0)
                return fail(err, -ENOTSUP, where + ": input shape");
            ins.push_back(uint32_t(h));
        }
        std::vector<uint32_t> outs;
        for (int t : op.out) {
            const int h = b.nhwc_tensor(t, "", false);
            if (h < 0)
                return fail(err, -ENOTSUP, where + ": output shape");
            b.host[size_t(t)] = h;
            outs.push_back(uint32_t(h));
        }
        const int h_out = int(outs[0]);
        uint32_t kind = 0;
        if (is_op16(g, op)) {
            if (int rc = cpu16(b, op, where, ins, p, kind, err))
                return rc;
            b.add_cpu(kind, ins, outs, p);
            continue;
        }
        switch (op.kind) {
        case GOpKind::FullyConnected:
            // The TFLite kernel requantises differently from conv.
            return fail(err, -ENOTSUP, where + ": fully connected on the CPU");
        case GOpKind::Conv:
        case GOpKind::DepthwiseConv: {
            rknpu_ref::ConvSpec cs;
            if (!conv_spec(g, op, cs))
                return fail(err, -EINVAL, where + ": convolution parameters");
            // Weights as OHWI (1HWC depthwise), bias as [1, 1, 1, out_c].
            GTensor w = g.tensors[size_t(op.in[1])];
            w.shape = {cs.depthwise ? 1 : cs.out_c, cs.k_h, cs.k_w, cs.in_c};
            const int wt = [&] {
                rkpu::TensorEntry t{};
                set_name(t, op.in[1], w.name, "@w");
                t.dtype = dtype_of(w.type);
                t.ndim = 4;
                for (int k = 0; k < 4; k++)
                    t.dims[k] = w.shape[size_t(k)];
                t.scale = w.q.scale;
                t.zero_point = w.q.zero_point;
                t.format = rkpu::FMT_NHWC;
                t.size = w.data.size();
                t.bo = b.add_host_bo(t.size, w.data.data(), t.size);
                m.tensors.push_back(t);
                return int(m.tensors.size() - 1);
            }();
            ins.push_back(uint32_t(wt));
            if (op.in.size() > 2 && op.in[2] >= 0) {
                const GTensor &bias = g.tensors[size_t(op.in[2])];
                rkpu::TensorEntry t{};
                set_name(t, op.in[2], bias.name, "@b");
                t.dtype = ONEKVM_NPU_DTYPE_I32;
                t.ndim = 4;
                t.dims[0] = t.dims[1] = t.dims[2] = 1;
                t.dims[3] = cs.out_c;
                t.scale = bias.q.scale;
                t.format = rkpu::FMT_NHWC;
                t.size = uint64_t(cs.out_c) * 4;
                if (bias.data.size() != t.size)
                    return fail(err, -EINVAL, where + ": bias size");
                t.bo = b.add_host_bo(t.size, bias.data.data(), t.size);
                m.tensors.push_back(t);
                ins.push_back(uint32_t(m.tensors.size() - 1));
            } else {
                ins.push_back(rkpu::kNoTensor);
            }
            p[rkpu::P_STRIDE_H] = cs.stride_h;
            p[rkpu::P_STRIDE_W] = cs.stride_w;
            p[rkpu::P_PAD_TOP] = cs.pad_top;
            p[rkpu::P_PAD_LEFT] = cs.pad_left;
            p[rkpu::P_PAD_BOTTOM] = cs.pad_bottom;
            p[rkpu::P_PAD_RIGHT] = cs.pad_right;
            p[rkpu::P_ACT] = int32_t(cs.act);
            p[rkpu::P_DEPTHWISE] = cs.depthwise;
            kind = rkpu::CPU_CONV;
            break;
        }
        case GOpKind::AvgPool:
        case GOpKind::MaxPool:
            p[rkpu::P_STRIDE_H] = op.stride_h;
            p[rkpu::P_STRIDE_W] = op.stride_w;
            p[rkpu::P_PAD_TOP] = op.pad_top;
            p[rkpu::P_PAD_LEFT] = op.pad_left;
            p[rkpu::P_PAD_BOTTOM] = op.pad_bottom;
            p[rkpu::P_PAD_RIGHT] = op.pad_right;
            p[rkpu::P_FILTER_H] = op.filter_h;
            p[rkpu::P_FILTER_W] = op.filter_w;
            p[rkpu::P_ACT] = int32_t(act_of(op));
            kind = op.kind == GOpKind::AvgPool ? rkpu::CPU_AVG_POOL : rkpu::CPU_MAX_POOL;
            break;
        case GOpKind::Add:
            if (g.tensors[size_t(op.in[0])].shape != g.tensors[size_t(op.in[1])].shape ||
                g.tensors[size_t(op.in[0])].shape != g.tensors[size_t(gout)].shape)
                return fail(err, -ENOTSUP, where + ": add with broadcasting");
            p[rkpu::P_ACT] = int32_t(act_of(op));
            kind = rkpu::CPU_ADD;
            break;
        case GOpKind::Concat: {
            // NHWC axis of the 4-D dims (2-D tensors concatenate channels).
            const int rank = int(g.tensors[size_t(gout)].shape.size());
            int axis = op.axis < 0 ? op.axis + rank : op.axis;
            axis += 4 - rank;
            p[rkpu::P_AXIS] = axis;
            kind = rkpu::CPU_CONCAT;
            break;
        }
        case GOpKind::Reshape: kind = rkpu::CPU_RESHAPE; break;
        case GOpKind::Softmax: {
            std::memcpy(&p[rkpu::P_BETA], &op.beta, sizeof(float));
            kind = rkpu::CPU_SOFTMAX;
            break;
        }
        default: return fail(err, -ENOTSUP, where + ": not an 8-bit operator");
        }
        b.add_cpu(kind, ins, uint32_t(h_out), p);
    }

    for (size_t k = 0; k < g.outputs.size(); k++) {
        const int gt = g.outputs[k];
        int t = b.host[size_t(gt)];
        if (t < 0 && b.npu_out[size_t(gt)] >= 0 && m.tensors[size_t(b.npu_out[size_t(gt)])].io == rkpu::IO_INTERNAL)
            t = b.npu_out[size_t(gt)];
        if (t < 0)
            t = b.ensure_host(gt);
        if (t < 0)
            return fail(err, -ENOTSUP, "output shape");
        m.tensors[size_t(t)].io = rkpu::IO_OUTPUT;
        m.tensors[size_t(t)].io_index = uint32_t(k);
    }
    b.flush_cpu();

    out.tensor_map.assign(g.tensors.size(), -1);
    for (size_t t = 0; t < g.tensors.size(); t++)
        out.tensor_map[t] = b.host[t] >= 0 ? b.host[t] : b.npu_out[t];
    for (size_t k = 0; k < g.inputs.size(); k++)
        if (direct_input[size_t(g.inputs[k])] >= 0)
            for (size_t t = 0; t < m.tensors.size(); t++)
                if (m.tensors[t].io == rkpu::IO_INPUT && m.tensors[t].io_index == k)
                    out.tensor_map[size_t(g.inputs[k])] = int(t);
    if (o.share_memory)
        share_memory(m);

    for (const auto &bo : m.bos) {
        if (bo.kind == rkpu::BO_HOST)
            out.host_bytes += bo.size;
        else
            out.device_bytes += bo.size;
        if (bo.kind == rkpu::BO_WEIGHTS)
            out.weight_bytes += bo.size;
    }
    std::ostringstream s;
    uint32_t npu = 0, cpu = 0;
    for (size_t i = 0; i < g.ops.size(); i++) {
        const GraphLayer &L = out.layers[i];
        s << "op " << i << ' ' << op_name(g.ops[i].kind);
        if (L.npu) {
            npu++;
            s << " npu tasks " << L.tasks << " weights " << L.weight_bo_bytes << " dma " << L.dma_read << '/'
              << L.dma_weight << '/' << L.dma_write;
        } else {
            cpu++;
            s << " cpu" << (L.why.empty() ? "" : ": " + L.why);
        }
        s << '\n';
    }
    s << "ops " << g.ops.size() << ": npu " << npu << ", cpu " << cpu << "; segments " << m.segments.size()
      << ", tasks " << m.tasks.size() << ", cpu ops " << m.cpu_ops.size() << "\nmemory: device "
      << out.device_bytes << " (weights " << out.weight_bytes << "), host " << out.host_bytes << "\n";
    out.summary = s.str();
    m.notes = "rknpu-graph 1\n" + out.summary;
    std::string why;
    if (int rc = rkpu::validate(m, &why))
        return fail(err, rc, "compiled model does not validate: " + why);
    return 0;
}

int run_expected(const Graph &g, const GraphCompileOutput &c, const std::vector<std::vector<uint8_t>> &inputs,
                 std::vector<std::vector<uint8_t>> &values, std::string *err)
{
    const ConvHook hook = [&](size_t op, const rknpu_ref::ConvSpec &s, const uint8_t *in, const uint8_t *w,
                              const int32_t *bias, uint8_t *out) {
        if (op >= c.layers.size() || !c.layers[op].npu)
            return false;
        rknpu_ref::conv_npu(s, c.layers[op].requant, rknpu_ref::Round::HalfEven, rknpu_ref::Round::HalfUp, in, w,
                            bias, out);
        return true;
    };
    return run_reference(g, inputs, values, err, hook);
}

}  // namespace rknpu
