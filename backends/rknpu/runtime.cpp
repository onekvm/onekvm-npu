// SPDX-License-Identifier: MIT
#include "runtime.h"

#include "cpu_ops.h"
#include "cpu_ops16.h"
#include "cpu_opsf.h"
#include "reference.h"

#include <time.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace rknpu {

uint64_t monotonic_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

namespace {

int fail(std::string *err, int rc, const std::string &why)
{
    if (err)
        *err = why;
    return rc;
}

uint64_t elems(const rkpu::TensorEntry &t) { return uint64_t(t.dims[1]) * t.dims[2] * t.dims[3]; }
uint64_t nhwc_bytes(const rkpu::TensorEntry &t) { return elems(t) * onekvm_npu_dtype_size(t.dtype); }

bool is_signed(const rkpu::TensorEntry &t) { return t.dtype == ONEKVM_NPU_DTYPE_I8; }

rknpu_ref::Quant quant(const rkpu::TensorEntry &t) { return {t.scale, t.zero_point}; }

// n bytes, each XOR flip (0 or 0x80), four at a time.
inline void copy_flip(uint8_t *d, const uint8_t *p, size_t n, uint8_t flip)
{
    const uint32_t f4 = flip * 0x01010101u;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t v;
        std::memcpy(&v, p + i, 4);
        v ^= f4;
        std::memcpy(d + i, &v, 4);
    }
    for (; i < n; i++)
        d[i] = uint8_t(p[i] ^ flip);
}

// n bytes of a repeating 16-byte pattern; d is element aligned and the
// pattern starts at an element.
inline void fill_pattern(uint8_t *d, size_t n, const uint8_t *pattern16)
{
    for (; n >= 16; n -= 16, d += 16)
        std::memcpy(d, pattern16, 16);
    std::memcpy(d, pattern16, n);
}

}  // namespace

void make_pack_plan(const rkpu::TensorEntry &t, const uint32_t *chan_map, PackPlan &p)
{
    const uint32_t c = uint32_t(t.dims[3]);
    p.flip = t.dtype == ONEKVM_NPU_DTYPE_U8 ? 0x80 : 0;
    // Element bytes: 1, or 2 for int16 (little-endian, pad value and
    // constants 16 bits).
    const uint32_t es = uint32_t(onekvm_npu_dtype_size(t.dtype));
    p.h = uint32_t(t.dims[1]);
    p.w = uint32_t(t.dims[2]);
    p.top = t.origin & 0xffff;
    p.left = t.origin >> 16;
    p.c2 = size_t(t.c2) * es;
    p.ls = size_t(t.line_stride);
    p.ss = size_t(t.surface_stride);
    p.rows = p.ss / p.ls;
    p.cols = p.ls / p.c2;
    p.cb = size_t(c) * es;
    p.size = size_t(t.size);
    const uint8_t pad[2] = {uint8_t(t.pad_value), uint8_t(t.pad_value >> 8)};
    for (size_t k = 0; k < sizeof p.pat; k++)
        p.pat[k] = pad[k % es];
    // Stored bytes no element maps to (padding channels, border rows and
    // columns, row and surface tails) hold pad_value; constant channels
    // their value everywhere in the surface, copies the element channel
    // inside the element area.
    p.sf.assign(t.surfaces, PackPlan::Surface());
    for (uint32_t s = 0; s < t.surfaces; s++) {
        PackPlan::Surface &f = p.sf[s];
        f.atom.resize(p.c2);
        for (size_t k = 0; k < p.c2; k++)
            f.atom[k] = pad[k % es];
        for (uint32_t k = 0; k < t.c2; k++) {
            const uint32_t ch = s * t.c2 + k;
            uint32_t v = ch < c ? ch : rkpu::kChanPad;
            if (t.chan_map_count)
                v = ch < t.chan_map_count ? chan_map[ch] : rkpu::kChanPad;
            if (v & rkpu::kChanConst) {
                for (uint32_t b = 0; b < es; b++)
                    f.atom[k * es + b] = uint8_t(v >> (8 * b));
                f.background_pad = false;
            } else if (v != rkpu::kChanPad) {
                const uint32_t dst = k * es, src = v * es;
                if (!f.runs.empty() && f.runs.back().dst + f.runs.back().n == dst &&
                    f.runs.back().src + f.runs.back().n == src)
                    f.runs.back().n += es;
                else
                    f.runs.push_back({dst, src, es});
            }
        }
        f.full = f.runs.size() == 1 && f.runs[0].dst == 0 && f.runs[0].n == p.c2;
    }
}

namespace {

// count atoms of the surface's background (pad or constant channels).
inline void fill_background(const PackPlan &p, const PackPlan::Surface &f, uint8_t *d, size_t count)
{
    if (f.background_pad)
        fill_pattern(d, count * p.c2, p.pat);
    else
        for (size_t i = 0; i < count; i++)
            std::memcpy(d + i * p.c2, f.atom.data(), p.c2);
}

template <size_t C2>
inline void copy_atoms(const PackPlan &p, const PackPlan::Surface &f, const uint8_t *src, uint8_t *px)
{
    const size_t c2 = C2 ? C2 : p.c2;
    if (f.full && !p.flip) {
        src += f.runs[0].src;
        for (uint32_t x = 0; x < p.w; x++, px += c2, src += p.cb)
            std::memcpy(px, src, c2);
        return;
    }
    for (uint32_t x = 0; x < p.w; x++, px += c2, src += p.cb) {
        std::memcpy(px, f.atom.data(), c2);
        for (const PackPlan::Run &r : f.runs)
            copy_flip(px + r.dst, src + r.src, r.n, p.flip);
    }
}

}  // namespace

void pack_row(const PackPlan &p, uint32_t s, size_t y, const uint8_t *src_row, uint8_t *out)
{
    const PackPlan::Surface &f = p.sf[s];
    const size_t tail = p.ls - p.cols * p.c2;
    if (y < p.top || y - p.top >= p.h) {
        fill_background(p, f, out, p.cols);
    } else {
        fill_background(p, f, out, p.left);
        uint8_t *px = out + size_t(p.left) * p.c2;
        if (p.c2 == 32)
            copy_atoms<32>(p, f, src_row, px);
        else if (p.c2 == 16)
            copy_atoms<16>(p, f, src_row, px);
        else
            copy_atoms<0>(p, f, src_row, px);
        fill_background(p, f, px + size_t(p.w) * p.c2, p.cols > p.left + p.w ? p.cols - p.left - p.w : 0);
    }
    fill_pattern(out + p.cols * p.c2, tail, p.pat);
}

void pack_tails(const PackPlan &p, uint8_t *npu)
{
    for (size_t s = 0; s < p.sf.size(); s++)
        fill_pattern(npu + s * p.ss + p.rows * p.ls, p.ss - p.rows * p.ls, p.pat);
    const size_t used = p.sf.size() * p.ss;
    if (p.size > used)
        fill_pattern(npu + used, p.size - used, p.pat);
}

void pack_tensor(const rkpu::TensorEntry &t, const uint32_t *chan_map, const uint8_t *nhwc, uint8_t *npu)
{
    PackPlan p;
    make_pack_plan(t, chan_map, p);
    // Row by row so the source row stays in cache across surfaces.
    for (size_t y = 0; y < p.rows; y++) {
        const bool element_row = y >= p.top && y - p.top < p.h;
        const uint8_t *src_row = element_row ? nhwc + (y - p.top) * size_t(p.w) * p.cb : nullptr;
        for (uint32_t s = 0; s < p.sf.size(); s++)
            pack_row(p, s, y, src_row, npu + s * p.ss + y * p.ls);
    }
    pack_tails(p, npu);
}

void unpack_tensor(const rkpu::TensorEntry &t, const uint32_t *chan_map, const uint8_t *npu, uint8_t *nhwc)
{
    const uint32_t h = uint32_t(t.dims[1]), w = uint32_t(t.dims[2]), c = uint32_t(t.dims[3]);
    const uint8_t flip = t.dtype == ONEKVM_NPU_DTYPE_U8 ? 0x80 : 0;
    const uint32_t es = uint32_t(onekvm_npu_dtype_size(t.dtype));
    const uint32_t top = t.origin & 0xffff, left = t.origin >> 16;
    const size_t c2 = size_t(t.c2) * es, ls = size_t(t.line_stride), ss = size_t(t.surface_stride);
    const size_t cb = size_t(c) * es;
    if (!t.chan_map_count) {
        // Row by row; within a row each surface's atoms are runs of channels.
        for (uint32_t y = 0; y < h; y++) {
            uint8_t *dst_row = nhwc + size_t(y) * w * cb;
            for (uint32_t s = 0; s < t.surfaces; s++) {
                const size_t c0 = size_t(s) * c2, n = std::min<size_t>(c2, cb - c0);
                const uint8_t *p = npu + s * ss + (y + top) * ls + size_t(left) * c2;
                uint8_t *d = dst_row + c0;
                for (uint32_t x = 0; x < w; x++, p += c2, d += cb)
                    copy_flip(d, p, n, flip);
            }
        }
        return;
    }
    // Byte offset of each element channel's first stored copy.
    std::vector<size_t> at(c);
    for (uint32_t k = t.chan_map_count; k-- > 0;) {
        const uint32_t v = chan_map[k];
        if (!(v & (rkpu::kChanConst | rkpu::kChanPad)))
            at[v] = size_t(k / t.c2) * ss + size_t(k % t.c2) * es;
    }
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *row = npu + size_t(y + top) * ls + size_t(left) * c2;
        uint8_t *dst = nhwc + size_t(y) * w * cb;
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t *px = row + size_t(x) * c2;
            for (uint32_t ch = 0; ch < c; ch++)
                for (uint32_t b = 0; b < es; b++)
                    dst[size_t(x) * cb + size_t(ch) * es + b] = uint8_t(px[at[ch] + b] ^ flip);
        }
    }
}

int LoadedModel::load(Device &dev, const uint8_t *data, uint64_t size,
                      std::unique_ptr<LoadedModel> &out, std::string *err)
{
    std::unique_ptr<LoadedModel> lm(new (std::nothrow) LoadedModel(dev));
    if (!lm)
        return -ENOMEM;
    rkpu::Model &m = lm->m_;
    // The data section is read from the caller's buffer while loading.
    int rc = rkpu::parse(data, size, m, err, true);
    if (rc)
        return rc;
    struct DropView {
        rkpu::Model &m;
        ~DropView()
        {
            m.data_view = nullptr;
            m.data_view_size = 0;
        }
    } drop_view{m};
    const DeviceInfo &di = dev.info();
    if (m.pc_data_amount_scale != di.pc_data_amount_scale ||
        m.pc_task_number_bits != di.pc_task_number_bits)
        return fail(err, -ENOTSUP, std::string("model built for ") + rkpu::soc_name(m.soc) +
                                       " PC parameters the driver does not report");
    if (di.regcmd_align && m.regcmd_align % di.regcmd_align)
        return fail(err, -ENOTSUP, "regcmd alignment below the driver's");
    uint64_t need = 0;
    for (const auto &b : m.bos) {
        if (b.kind == rkpu::BO_HOST)
            continue;
        if (di.max_bo_size && b.size > di.max_bo_size)
            return fail(err, -ENOTSUP, "buffer larger than the driver allows");
        need += (b.size + 4095) & ~uint64_t(4095);
    }
    if (dev.memory_limit && dev.memory_used + need > dev.memory_limit)
        return fail(err, -ENOMEM, "device memory limit reached");

    lm->bos_.resize(m.bos.size());
    lm->host_.resize(m.bos.size());
    for (size_t i = 0; i < m.bos.size(); i++) {
        if (m.bos[i].kind == rkpu::BO_HOST) {
            try {
                lm->host_[i].assign(size_t(m.bos[i].size), 0);
            } catch (const std::bad_alloc &) {
                return -ENOMEM;
            }
            lm->host_memory_ += m.bos[i].size;
            continue;
        }
        Bo &b = lm->bos_[i];
        if ((rc = dev.create_bo(m.bos[i].size, b)))
            return fail(err, rc, "buffer allocation failed");
        lm->memory_ += b.size;
        dev.memory_used += b.size;
        if (b.dma % m.bos[i].align || b.dma + b.size > (1ull << m.dma_address_bits))
            return fail(err, -ENOTSUP, "buffer address unusable by the NPU");
    }
    // Contents straight from the data section; relocated regcmd entries are
    // then written from the file's template (the mappings are write-combined,
    // so they are never read back).
    const uint8_t *file_data = m.data_bytes();
    for (size_t i = 0; i < m.bos.size(); i++) {
        const rkpu::BoEntry &e = m.bos[i];
        if (!e.init_size)
            continue;
        uint8_t *dst = e.kind == rkpu::BO_HOST ? lm->host_[i].data() : lm->bos_[i].map;
        std::memcpy(dst, file_data + e.init_offset, size_t(e.init_size));
    }
    for (const auto &r : m.relocs) {
        const uint64_t addr = lm->bos_[r.target_bo].dma + r.addend;
        if (addr > 0xffffffffull)
            return fail(err, -ENOTSUP, "relocated address above 4 GiB");
        uint64_t entry;
        std::memcpy(&entry, file_data + m.bos[r.bo].init_offset + r.offset, 8);
        entry = (entry & ~(0xffffffffull << 16)) | (addr << 16);
        std::memcpy(lm->bos_[r.bo].map + r.offset, &entry, 8);
    }
    for (size_t i = 0; i < m.bos.size(); i++)
        if (m.bos[i].kind != rkpu::BO_HOST && (rc = dev.fini_bo(lm->bos_[i])))
            return fail(err, rc, "buffer sync failed");

    // Tensors.
    uint64_t staging = 0, scratch = 0;
    for (const auto &t : m.tensors) {
        if (t.format == rkpu::FMT_NC1HWC2) {
            staging = std::max(staging, t.size);
            scratch = std::max(scratch, nhwc_bytes(t));
        }
        if (t.io == rkpu::IO_INTERNAL)
            continue;
        auto &list = t.io == rkpu::IO_INPUT ? lm->in_t_ : lm->out_t_;
        if (list.size() <= t.io_index)
            list.resize(t.io_index + 1);
        list[t.io_index] = &t;
    }
    for (int side = 0; side < 2; side++) {
        auto &src = side ? lm->out_t_ : lm->in_t_;
        auto &dst = side ? lm->out_desc_ : lm->in_desc_;
        for (const rkpu::TensorEntry *t : src) {
            onekvm_npu_tensor_desc_v1 d{};
            d.struct_size = sizeof(d);
            std::snprintf(d.name, sizeof(d.name), "%s", t->name);
            d.dtype = t->dtype;
            d.layout = ONEKVM_NPU_LAYOUT_NHWC;
            d.ndim = 4;
            for (int k = 0; k < 4; k++)
                d.dims[k] = t->dims[k];
            d.size_bytes = nhwc_bytes(*t);
            d.scale = t->scale;
            d.zero_point = t->zero_point;
            dst.push_back(d);
        }
    }
    try {
        lm->staging_.resize(size_t(staging));
        lm->scratch_.resize(size_t(scratch));
        bool merge = false;
        for (const auto &op : m.cpu_ops)
            merge |= op.kind == rkpu::CPU_MERGE16;
        if (merge)
            lm->staging2_.resize(size_t(staging));
        uint64_t line = 0;
        for (const auto &t : m.tensors)
            if (t.format == rkpu::FMT_NC1HWC2)
                line = std::max(line, t.line_stride);
        lm->row_.resize(size_t(line));
        uint64_t steps = 0;
        for (const auto &op : m.cpu_ops)
            if (op.kind == rkpu::CPU_MHA)
                steps = std::max<uint64_t>(steps, uint64_t(m.tensors[m.cpu_args[op.args_first]].dims[2]));
        lm->fscratch_.resize(size_t(steps));
        lm->plans_.resize(m.tensors.size());
        lm->plan_fusion();
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    }

    // Jobs: one per NPU segment (CPU segments keep an empty slot).
    lm->tasks_.resize(m.segments.size());
    lm->handles_.resize(m.segments.size());
    lm->jobs_.resize(m.segments.size());
    for (size_t i = 0; i < m.segments.size(); i++) {
        const auto &s = m.segments[i];
        if (s.kind != rkpu::SEG_NPU)
            continue;
        auto &tasks = lm->tasks_[i];
        for (uint32_t k = s.first; k < s.first + s.count; k++) {
            const rkpu::TaskEntry &t = m.tasks[k];
            tasks.push_back({lm->bos_[t.regcmd_bo].handle, t.regcmd_offset, t.regcmd_count, t.int_mask});
        }
        auto &handles = lm->handles_[i];
        for (uint32_t k = 0; k < s.in_count + s.out_count; k++)
            handles.push_back(lm->bos_[m.bo_lists[s.bo_list + k]].handle);
        lm->jobs_[i] = {tasks.data(), uint32_t(tasks.size()), handles.data(), s.in_count,
                        handles.data() + s.in_count, s.out_count};
    }
    out = std::move(lm);
    return 0;
}

LoadedModel::~LoadedModel()
{
    for (Bo &b : bos_)
        if (b.handle)
            dev_.destroy_bo(b);
    dev_.memory_used -= memory_;
}

int LoadedModel::fetch(const rkpu::TensorEntry &t, uint8_t *dst, uint64_t deadline_ns)
{
    Bo &b = bos_[t.bo];
    const uint64_t t0 = monotonic_ns();
    int rc = dev_.prep_bo(b, deadline_ns);
    if (rc)
        return rc;
    std::memcpy(dst, b.map + t.offset, size_t(t.size));
    rc = dev_.fini_bo(b);
    prof_.device_read_ns += monotonic_ns() - t0;
    prof_.device_read_bytes += t.size;
    return rc;
}

// MERGE16 (NPU lo, hi -> host A) [-> LUT16 (A -> B, int16 table)] ->
// CONVERT (A or B -> NPU C, int16) in one CPU segment, A and B read by no
// other operator and not model outputs: each element row is merged, looked
// up and packed in cached memory and only C's stored rows are written.
void LoadedModel::plan_fusion()
{
    const size_t n = m_.cpu_ops.size();
    fuse_.assign(n, 0);
    std::vector<uint32_t> readers(m_.tensors.size(), 0);
    for (const auto &op : m_.cpu_ops)
        for (uint32_t i = 0; i < op.in_count; i++) {
            const uint32_t t = m_.cpu_args[op.args_first + i];
            if (t < readers.size())   // not kNoTensor
                readers[t]++;
        }
    auto arg = [&](size_t k, uint32_t i) { return m_.cpu_args[m_.cpu_ops[k].args_first + i]; };
    auto out_of = [&](size_t k) { return arg(k, m_.cpu_ops[k].in_count); };
    auto private_host = [&](uint32_t t) {
        const rkpu::TensorEntry &e = m_.tensors[t];
        return readers[t] == 1 && e.io == rkpu::IO_INTERNAL && e.format == rkpu::FMT_NHWC &&
               e.dtype == ONEKVM_NPU_DTYPE_I16;
    };
    std::vector<uint8_t> same_segment(n, 0);   // op k + 1 is in op k's segment
    for (const auto &s : m_.segments)
        if (s.kind == rkpu::SEG_CPU)
            for (uint32_t k = s.first; k + 1 < s.first + s.count; k++)
                same_segment[k] = 1;
    for (size_t k = 0; k + 1 < n; k++) {
        if (m_.cpu_ops[k].kind != rkpu::CPU_MERGE16 || !same_segment[k])
            continue;
        const uint32_t a = out_of(k);
        size_t last = k + 1;
        uint32_t conv_in = a;
        if (m_.cpu_ops[last].kind == rkpu::CPU_LUT16 && arg(last, 0) == a && same_segment[last] &&
            m_.tensors[out_of(last)].dtype == ONEKVM_NPU_DTYPE_I16) {
            conv_in = out_of(last);
            last++;
        }
        const rkpu::CpuOpEntry &cv = m_.cpu_ops[last];
        if (cv.kind != rkpu::CPU_CONVERT || arg(last, 0) != conv_in || !private_host(a) ||
            (conv_in != a && !private_host(conv_in)))
            continue;
        const rkpu::TensorEntry &c = m_.tensors[out_of(last)], &at = m_.tensors[a];
        if (c.format != rkpu::FMT_NC1HWC2 || c.dtype != ONEKVM_NPU_DTYPE_I16 || c.dims[1] != at.dims[1] ||
            c.dims[2] != at.dims[2] || c.dims[3] != at.dims[3])
            continue;
        fuse_[k] = uint8_t(last - k + 1);
        fused_count_++;
        fuse_row_.resize(std::max(fuse_row_.size(), size_t(at.dims[2]) * size_t(at.dims[3])));
        k = last;
    }
}

int LoadedModel::run_fused(uint32_t k, uint64_t deadline_ns)
{
    const rkpu::CpuOpEntry &mg = m_.cpu_ops[k];
    const uint32_t *a = m_.cpu_args.data() + mg.args_first;
    const rkpu::TensorEntry &in = m_.tensors[a[0]], &hi = m_.tensors[a[1]];
    const uint32_t last = k + fuse_[k] - 1;
    const int16_t *table = nullptr;
    if (fuse_[k] == 3)
        table = i16(m_.tensors[m_.cpu_args[m_.cpu_ops[k + 1].args_first + 1]]);
    const rkpu::TensorEntry &c = m_.tensors[m_.cpu_args[m_.cpu_ops[last].args_first + 1]];
    int rc = fetch(in, staging_.data(), deadline_ns);
    if (!rc)
        rc = fetch(hi, staging2_.data(), deadline_ns);
    if (rc)
        return rc;
    const uint64_t t0 = monotonic_ns();
    const int32_t lo_c = rkpu::clamp_lo(mg.params[rkpu::P_CLAMP]), hi_c = rkpu::clamp_hi(mg.params[rkpu::P_CLAMP]);
    const uint32_t w = uint32_t(in.dims[2]), ch = uint32_t(in.dims[3]);
    const uint32_t itop = in.origin & 0xffff, ileft = in.origin >> 16;
    const PackPlan &p = plan(c);
    Bo &b = bos_[c.bo];
    if ((rc = dev_.prep_bo(b, deadline_ns)))
        return rc;
    uint8_t *base = b.map + c.offset;
    int16_t *row16 = fuse_row_.data();
    const uint8_t *src_row = reinterpret_cast<const uint8_t *>(row16);
    for (size_t y = 0; y < p.rows; y++) {
        const bool element_row = y >= p.top && y - p.top < p.h;
        if (element_row) {
            const size_t ey = y - p.top;
            for (uint32_t s = 0; s < in.surfaces; s++) {
                const uint32_t c0 = s * in.c2;
                if (c0 >= ch)
                    break;
                const size_t at = s * size_t(in.surface_stride) + (ey + itop) * size_t(in.line_stride) +
                                  size_t(ileft) * in.c2;
                rknpu_ref::merge16_runs(w, std::min(in.c2, ch - c0),
                                        reinterpret_cast<const int8_t *>(staging_.data() + at),
                                        reinterpret_cast<const int8_t *>(staging2_.data() + at), in.c2, lo_c, hi_c,
                                        row16 + c0, ch);
            }
            if (table)
                rknpu_ref::lut16(size_t(w) * ch, row16, table, row16);
        }
        for (uint32_t s = 0; s < p.sf.size(); s++) {
            pack_row(p, s, y, src_row, row_.data());
            std::memcpy(base + s * p.ss + y * p.ls, row_.data(), p.ls);
        }
    }
    pack_tails(p, base);
    rc = dev_.fini_bo(b);
    prof_.device_write_ns += monotonic_ns() - t0;
    prof_.device_write_bytes += c.size;
    return rc;
}

int LoadedModel::read(const rkpu::TensorEntry &t, uint8_t *nhwc, uint64_t deadline_ns)
{
    if (t.format == rkpu::FMT_NHWC) {
        std::memcpy(nhwc, host(t), size_t(t.size));
        return 0;
    }
    // Device mappings are write-combined: copy the whole tensor once, then
    // rearrange in cached memory.
    Bo &b = bos_[t.bo];
    const uint64_t t0 = monotonic_ns();
    int rc = dev_.prep_bo(b, deadline_ns);
    if (rc)
        return rc;
    std::memcpy(staging_.data(), b.map + t.offset, size_t(t.size));
    if ((rc = dev_.fini_bo(b)))
        return rc;
    const uint64_t t1 = monotonic_ns();
    unpack_tensor(t, chan_map(t), staging_.data(), nhwc);
    prof_.device_read_ns += t1 - t0;
    prof_.device_read_bytes += t.size;
    prof_.layout_ns += monotonic_ns() - t1;
    return 0;
}

const PackPlan &LoadedModel::plan(const rkpu::TensorEntry &t)
{
    const size_t i = size_t(&t - m_.tensors.data());
    if (!plans_[i]) {
        plans_[i].reset(new PackPlan);
        make_pack_plan(t, chan_map(t), *plans_[i]);
    }
    return *plans_[i];
}

// Device mappings are write-combined: each stored row is built in cached
// memory and copied out whole, in address order within the row.
int LoadedModel::write(const rkpu::TensorEntry &t, const uint8_t *nhwc, uint64_t deadline_ns)
{
    if (t.format == rkpu::FMT_NHWC) {
        std::memmove(host(t), nhwc, size_t(t.size));
        return 0;
    }
    const uint64_t t0 = monotonic_ns();
    const PackPlan &p = plan(t);
    Bo &b = bos_[t.bo];
    int rc = dev_.prep_bo(b, deadline_ns);
    if (rc)
        return rc;
    uint8_t *base = b.map + t.offset;
    for (size_t y = 0; y < p.rows; y++) {
        const bool element_row = y >= p.top && y - p.top < p.h;
        const uint8_t *src_row = element_row ? nhwc + (y - p.top) * size_t(p.w) * p.cb : nullptr;
        for (uint32_t s = 0; s < p.sf.size(); s++) {
            pack_row(p, s, y, src_row, row_.data());
            std::memcpy(base + s * p.ss + y * p.ls, row_.data(), p.ls);
        }
    }
    pack_tails(p, base);
    rc = dev_.fini_bo(b);
    prof_.device_write_ns += monotonic_ns() - t0;
    prof_.device_write_bytes += t.size;
    return rc;
}

int LoadedModel::run_cpu(const rkpu::CpuOpEntry &op, uint64_t deadline_ns)
{
    const uint32_t *a = m_.cpu_args.data() + op.args_first;
    const rkpu::TensorEntry &in = m_.tensors[a[0]], &out = m_.tensors[a[op.in_count]];
    const int32_t *p = op.params;
    const auto act = rknpu_ref::Activation(p[rkpu::P_ACT]);
    switch (op.kind) {
    case rkpu::CPU_CONVERT:
        if (in.format == rkpu::FMT_NHWC)
            return write(out, host(in), deadline_ns);
        if (out.format == rkpu::FMT_NHWC)
            return read(in, host(out), deadline_ns);
        if (int rc = read(in, scratch_.data(), deadline_ns))
            return rc;
        return write(out, scratch_.data(), deadline_ns);
    case rkpu::CPU_RESHAPE:
        std::memmove(host(out), host(in), size_t(out.size));
        return 0;
    case rkpu::CPU_CONV: {
        rknpu_ref::ConvSpec cs;
        rkpu::cpu_conv_spec(m_, op, cs);
        const int32_t *bias =
            a[2] == rkpu::kNoTensor ? nullptr : reinterpret_cast<const int32_t *>(host(m_.tensors[a[2]]));
        rknpu_ref::conv_tflite(cs, host(in), host(m_.tensors[a[1]]), bias, host(out));
        return 0;
    }
    case rkpu::CPU_AVG_POOL:
    case rkpu::CPU_MAX_POOL: {
        rknpu_ref::PoolParams pp{p[rkpu::P_FILTER_H], p[rkpu::P_FILTER_W], p[rkpu::P_STRIDE_H],
                                 p[rkpu::P_STRIDE_W], p[rkpu::P_PAD_TOP], p[rkpu::P_PAD_LEFT], act};
        auto fn = op.kind == rkpu::CPU_AVG_POOL ? rknpu_ref::avg_pool : rknpu_ref::max_pool;
        fn(is_signed(in), quant(in), int(in.dims[1]), int(in.dims[2]), int(in.dims[3]), pp,
           int(out.dims[1]), int(out.dims[2]), host(in), host(out));
        return 0;
    }
    case rkpu::CPU_ADD: {
        const rkpu::TensorEntry &b = m_.tensors[a[1]];
        rknpu_ref::add(is_signed(in), quant(in), quant(b), quant(out), act, size_t(elems(out)), host(in),
                       host(b), host(out));
        return 0;
    }
    case rkpu::CPU_CONCAT: {
        std::vector<const uint8_t *> ptrs;
        std::vector<int> dims;   // 4 per input
        std::vector<rknpu_ref::Quant> qs;
        for (uint32_t k = 0; k < op.in_count; k++) {
            const rkpu::TensorEntry &t = m_.tensors[a[k]];
            ptrs.push_back(host(t));
            for (int d = 0; d < 4; d++)
                dims.push_back(int(t.dims[d]));
            qs.push_back(quant(t));
        }
        rknpu_ref::concat(is_signed(out), op.in_count, ptrs.data(),
                          reinterpret_cast<const int(*)[4]>(dims.data()), qs.data(), p[rkpu::P_AXIS],
                          quant(out), host(out));
        return 0;
    }
    case rkpu::CPU_SOFTMAX: {
        float beta;
        std::memcpy(&beta, &p[rkpu::P_BETA], sizeof(beta));
        rknpu_ref::softmax(is_signed(in), quant(in), quant(out), beta, size_t(in.dims[1] * in.dims[2]),
                           size_t(in.dims[3]), host(in), host(out));
        return 0;
    }
    case rkpu::CPU_MERGE16: {
        // Both passes copied out as stored, then merged straight from the
        // NPU layout (validate(): same layout, no channel map).
        const rkpu::TensorEntry &hi = m_.tensors[a[1]];
        int rc = fetch(in, staging_.data(), deadline_ns);
        if (!rc)
            rc = fetch(hi, staging2_.data(), deadline_ns);
        if (rc)
            return rc;
        const uint32_t h = uint32_t(in.dims[1]), w = uint32_t(in.dims[2]), c = uint32_t(in.dims[3]);
        const uint32_t top = in.origin & 0xffff, left = in.origin >> 16;
        const int32_t lo_c = rkpu::clamp_lo(p[rkpu::P_CLAMP]), hi_c = rkpu::clamp_hi(p[rkpu::P_CLAMP]);
        int16_t *o = i16(out);
        for (uint32_t s = 0; s < in.surfaces; s++) {
            const uint32_t c0 = s * in.c2;
            if (c0 >= c)
                break;
            const uint32_t n = std::min(in.c2, c - c0);
            for (uint32_t y = 0; y < h; y++) {
                const size_t at = s * size_t(in.surface_stride) + (y + top) * size_t(in.line_stride) + size_t(left) * in.c2;
                rknpu_ref::merge16_runs(w, n, reinterpret_cast<const int8_t *>(staging_.data() + at),
                                        reinterpret_cast<const int8_t *>(staging2_.data() + at), in.c2, lo_c, hi_c,
                                        o + size_t(y) * w * c + c0, c);
            }
        }
        return 0;
    }
    case rkpu::CPU_CONV16: {
        const rkpu::TensorEntry &w = m_.tensors[a[1]];
        rknpu_ref::Conv16 c;
        c.in_h = int(in.dims[1]);
        c.in_w = int(in.dims[2]);
        c.in_c = int(in.dims[3]);
        c.out_c = int(out.dims[3]);
        c.k_h = int(w.dims[1]);
        c.k_w = int(w.dims[2]);
        c.stride_h = p[rkpu::P_STRIDE_H];
        c.stride_w = p[rkpu::P_STRIDE_W];
        c.pad_top = p[rkpu::P_PAD_TOP];
        c.pad_left = p[rkpu::P_PAD_LEFT];
        c.pad_bottom = p[rkpu::P_PAD_BOTTOM];
        c.pad_right = p[rkpu::P_PAD_RIGHT];
        c.depthwise = p[rkpu::P_DEPTHWISE] != 0;
        c.in_zp = in.zero_point;
        c.out_zp = out.zero_point;
        c.scale = uint32_t(p[rkpu::P_CVT_SCALE]);
        c.shift = uint32_t(p[rkpu::P_CVT_SHIFT]);
        c.out_min = rkpu::clamp_lo(p[rkpu::P_CLAMP]);
        c.out_max = rkpu::clamp_hi(p[rkpu::P_CLAMP]);
        const int32_t *bias =
            a[2] == rkpu::kNoTensor ? nullptr : reinterpret_cast<const int32_t *>(host(m_.tensors[a[2]]));
        rknpu_ref::conv16(c, i16(in), i16(w), bias, i16(out));
        return 0;
    }
    case rkpu::CPU_NORMALIZE:
        rknpu_ref::normalize_u8(size_t(in.dims[1] * in.dims[2]), int(in.dims[3]), host(in), i16(m_.tensors[a[1]]),
                                i16(out));
        return 0;
    case rkpu::CPU_LUT16:
        if (out.dtype == ONEKVM_NPU_DTYPE_F32)
            rknpu_ref::lut16_f32(size_t(elems(out)), i16(in), reinterpret_cast<const float *>(host(m_.tensors[a[1]])),
                                 reinterpret_cast<float *>(host(out)));
        else
            rknpu_ref::lut16(size_t(elems(out)), i16(in), i16(m_.tensors[a[1]]), i16(out));
        return 0;
    case rkpu::CPU_ADD16: {
        const rkpu::TensorEntry &b = m_.tensors[a[1]];
        rknpu_ref::add16(size_t(elems(out)), i16(in), in.zero_point, {p[rkpu::P_M0], p[rkpu::P_K]}, i16(b),
                         b.zero_point, {p[rkpu::P_M1], p[rkpu::P_K]}, out.zero_point, rkpu::clamp_lo(p[rkpu::P_CLAMP]),
                         rkpu::clamp_hi(p[rkpu::P_CLAMP]), i16(out));
        return 0;
    }
    case rkpu::CPU_MUL16: {
        const rkpu::TensorEntry &sc = m_.tensors[a[1]];
        rknpu_ref::mul16_channel(size_t(in.dims[1] * in.dims[2]), int(in.dims[3]), i16(in), in.zero_point, i16(sc),
                                 sc.zero_point, {p[rkpu::P_M0], p[rkpu::P_K]}, out.zero_point, i16(out));
        return 0;
    }
    case rkpu::CPU_GAP16:
        rknpu_ref::global_avg_pool16(int(in.dims[1]), int(in.dims[2]), int(in.dims[3]), i16(in), in.zero_point,
                                     {p[rkpu::P_M0], p[rkpu::P_K]}, out.zero_point, i16(out));
        return 0;
    case rkpu::CPU_RESIZE16:
        rknpu_ref::resize_nearest16(int(in.dims[1]), int(in.dims[2]), int(in.dims[3]), int(out.dims[1] / in.dims[1]),
                                    int(out.dims[2] / in.dims[2]), i16(in), i16(out));
        return 0;
    case rkpu::CPU_D2S16:
        rknpu_ref::depth_to_space16(int(in.dims[1]), int(in.dims[2]), int(in.dims[3]), p[rkpu::P_BLOCK], i16(in),
                                    i16(out));
        return 0;
    case rkpu::CPU_REQUANT16:
        rknpu_ref::requant16(size_t(elems(out)), i16(in), in.zero_point, {p[rkpu::P_M0], p[rkpu::P_K]},
                             out.zero_point, i16(out));
        return 0;
    case rkpu::CPU_CONCAT16: {
        // Every input shares the output's quantisation: plain copies.
        const size_t pixels = size_t(out.dims[1] * out.dims[2]), oc = size_t(out.dims[3]);
        size_t c0 = 0;
        for (uint32_t k = 0; k < op.in_count; k++) {
            const rkpu::TensorEntry &t = m_.tensors[a[k]];
            const size_t c = size_t(t.dims[3]);
            const int16_t *src = i16(t);
            int16_t *dst = i16(out) + c0;
            for (size_t px = 0; px < pixels; px++)
                std::memcpy(dst + px * oc, src + px * c, c * 2);
            c0 += c;
        }
        return 0;
    }
    case rkpu::CPU_AVGPOOL16:
        rknpu_ref::avg_pool16(int(in.dims[1]), int(in.dims[2]), int(in.dims[3]), p[rkpu::P_FILTER_H],
                              p[rkpu::P_FILTER_W], p[rkpu::P_STRIDE_H], p[rkpu::P_STRIDE_W], i16(in), in.zero_point,
                              {p[rkpu::P_POOL_M], p[rkpu::P_POOL_K]}, out.zero_point, i16(out));
        return 0;
    case rkpu::CPU_QUANT16:
        rknpu_ref::quant16_f32(size_t(elems(out)), f32(in), out.scale, out.zero_point, i16(out));
        return 0;
    case rkpu::CPU_LAYERNORM: {
        float eps;
        std::memcpy(&eps, &p[rkpu::P_EPS], sizeof(eps));
        const size_t c = size_t(in.dims[3]);
        rknpu_ref::layernorm_f32(size_t(elems(in)) / c, int(c), f32(in), f32(m_.tensors[a[1]]), f32(m_.tensors[a[2]]),
                                 eps, f32(out));
        return 0;
    }
    case rkpu::CPU_LINEAR: {
        const rkpu::TensorEntry &w = m_.tensors[a[1]];
        const float *bias = a[2] == rkpu::kNoTensor ? nullptr : f32(m_.tensors[a[2]]);
        rknpu_ref::linear_f32(size_t(in.dims[1] * in.dims[2]), int(w.dims[3]), int(w.dims[2]), f32(in), f32(w), bias,
                              f32(out));
        return 0;
    }
    case rkpu::CPU_MHA: {
        float scale;
        std::memcpy(&scale, &p[rkpu::P_SCALE], sizeof(scale));
        const int heads = p[rkpu::P_HEADS];
        rknpu_ref::mha_f32(int(in.dims[2]), heads, int(out.dims[3]) / heads, f32(in), scale, f32(out),
                           fscratch_.data());
        return 0;
    }
    case rkpu::CPU_SWISH:
        rknpu_ref::swish_f32(size_t(elems(out)), f32(in), f32(out));
        return 0;
    case rkpu::CPU_ADD_F32:
        rknpu_ref::add_f32(size_t(elems(out)), f32(in), f32(m_.tensors[a[1]]), f32(out));
        return 0;
    case rkpu::CPU_CTC_BEST16:
        rknpu_ref::ctc_best16(size_t(in.dims[1] * in.dims[2]), int(in.dims[3]), i16(in), f32(m_.tensors[a[1]]),
                              f32(out), f32(m_.tensors[a[op.in_count + 1]]));
        return 0;
    default: return -ENOTSUP;
    }
}

int LoadedModel::run(const onekvm_npu_buffer_v1 *in, uint32_t in_n, const onekvm_npu_buffer_v1 *out,
                     uint32_t out_n, uint64_t deadline_ns, SubmitStats *stats)
{
    if (in_n != in_desc_.size() || out_n != out_desc_.size())
        return -EINVAL;
    for (uint32_t i = 0; i < in_n; i++)
        if (in[i].struct_size < sizeof(*in) || !in[i].data || in[i].size != in_desc_[i].size_bytes)
            return -EINVAL;
    for (uint32_t i = 0; i < out_n; i++)
        if (out[i].struct_size < sizeof(*out) || !out[i].data || out[i].size != out_desc_[i].size_bytes)
            return -EINVAL;
    cancelled_.store(false);
    if (deadline_ns && monotonic_ns() >= deadline_ns)
        return -ETIMEDOUT;
    times_.clear();
    prof_ = CpuProfile{};

    int rc;
    for (uint32_t i = 0; i < in_n; i++)
        if ((rc = write(*in_t_[i], static_cast<const uint8_t *>(in[i].data), deadline_ns)))
            return rc;

    SubmitStats total;
    for (size_t i = 0; i < m_.segments.size(); i++) {
        if (cancelled_.load())
            return -ECANCELED;
        const rkpu::SegmentEntry &s = m_.segments[i];
        const uint64_t t0 = monotonic_ns();
        uint64_t hw = 0;
        if (s.kind == rkpu::SEG_CPU) {
            for (uint32_t k = s.first; k < s.first + s.count; k++) {
                const uint64_t k0 = monotonic_ns();
                const CpuProfile before = prof_;
                const bool fused = fusion_ && fuse_[k];
                if ((rc = fused ? run_fused(k, deadline_ns) : run_cpu(m_.cpu_ops[k], deadline_ns)))
                    return rc;
                const uint32_t kind = fused ? CpuProfile::kFused : m_.cpu_ops[k].kind;
                if (fused)
                    k += fuse_[k] - 1;
                if (kind < CpuProfile::kKinds) {
                    prof_.kind_ns[kind] += monotonic_ns() - k0;
                    prof_.kind_runs[kind]++;
                }
                // Kernel time: the op's time minus its conversions.
                prof_.kernel_ns += (monotonic_ns() - k0) -
                                   ((prof_.device_read_ns - before.device_read_ns) +
                                    (prof_.device_write_ns - before.device_write_ns) +
                                    (prof_.layout_ns - before.layout_ns));
            }
        } else {
            uint64_t timeout = 0;
            if (deadline_ns) {
                if (t0 >= deadline_ns)
                    return -ETIMEDOUT;
                timeout = deadline_ns - t0;
            }
            SubmitStats st;
            rc = dev_.submit(&jobs_[i], 1, timeout, st);
            total.completed_jobs += st.completed_jobs;
            total.completed_tasks += st.completed_tasks;
            total.hw_time_ns += st.hw_time_ns;
            total.debug_valid = st.debug_valid;
            total.int_raw_status = st.int_raw_status;
            total.task_status = st.task_status;
            total.dma_data_read += st.dma_data_read;
            total.dma_weight_read += st.dma_weight_read;
            total.dma_data_write += st.dma_data_write;
            if (stats)
                *stats = total;
            if (rc)
                return rc;
            hw = st.hw_time_ns;
        }
        times_.push_back({s.kind, monotonic_ns() - t0, hw});
    }
    if (stats)
        *stats = total;
    if (cancelled_.load())
        return -ECANCELED;

    for (uint32_t i = 0; i < out_n; i++)
        if ((rc = read(*out_t_[i], static_cast<uint8_t *>(out[i].data), deadline_ns)))
            return rc;
    return 0;
}

int LoadedModel::read_tensor(uint32_t index, uint8_t *nhwc)
{
    if (index >= m_.tensors.size())
        return -EINVAL;
    const rkpu::TensorEntry &t = m_.tensors[index];
    if (t.dtype == ONEKVM_NPU_DTYPE_I32)
        return -EINVAL;
    return read(t, nhwc, 0);
}

}  // namespace rknpu
