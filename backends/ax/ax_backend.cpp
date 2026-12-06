// SPDX-License-Identifier: MIT
// AX630C (AX620E family) backend on the open driver (/dev/onekvm-ax-npu).
//
// Loads Pulsar2 .axmodel files whose graph is one NPU subgraph. The model is
// an ONNX container: the NPU program is a FlatBuffers initializer
// ("npu_0_b1_data"), its parameters another initializer ("npu_0_params").
// The layout was derived from observed hardware behavior (no vendor code):
//
//   load: program (u64 command array) -> contiguous buffer; parameters,
//         DDR scratch ring, one buffer per input/output (and per 4-byte
//         "*_offset" companion, kept 0).
//   run:  OCM[4 * rtv_index] = buffer physical address >> 5 for every
//         buffer the program addresses, the two 128-byte queue descriptors
//         (in-OCM parameters) copied to their OCM offsets (the hardware
//         consumes them), then the driver starts the program.
#include <onekvm/ax630c_npu.h>
#include <onekvm/npu_backend_v1.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- protobuf

struct Pb {
    const uint8_t *p, *end;
    bool ok = true;

    uint64_t varint()
    {
        uint64_t v = 0;
        for (int s = 0; s < 64; s += 7) {
            if (p >= end) {
                ok = false;
                return 0;
            }
            const uint8_t c = *p++;
            v |= uint64_t(c & 0x7f) << s;
            if (!(c & 0x80))
                return v;
        }
        ok = false;
        return 0;
    }

    // Next field; for length-delimited fields sub/len are set.
    bool next(uint32_t &field, uint32_t &wire, uint64_t &value, const uint8_t *&sub)
    {
        if (!ok || p >= end)
            return false;
        const uint64_t key = varint();
        field = uint32_t(key >> 3);
        wire = key & 7;
        sub = nullptr;
        switch (wire) {
        case 0: value = varint(); break;
        case 1:
            if (end - p < 8) return ok = false;
            std::memcpy(&value, p, 8);
            p += 8;
            break;
        case 5: {
            if (end - p < 4) return ok = false;
            uint32_t v;
            std::memcpy(&v, p, 4);
            value = v;
            p += 4;
            break;
        }
        case 2:
            value = varint();
            if (!ok || value > uint64_t(end - p))
                return ok = false;
            sub = p;
            p += value;
            break;
        default: return ok = false;
        }
        return ok;
    }
};

Pb sub(const uint8_t *s, uint64_t n) { return Pb{s, s + n}; }

struct ValueInfo {
    std::string name;
    uint32_t elem = 0;
    std::vector<int64_t> dims;
};

struct Onnx {
    std::map<std::string, std::pair<const uint8_t *, uint64_t>> initializers;
    std::vector<ValueInfo> inputs, outputs;
    std::vector<std::string> attrs;   // string attributes of every node
    size_t nodes = 0;
};

ValueInfo value_info(Pb pb)
{
    ValueInfo v;
    uint32_t f, w;
    uint64_t n;
    const uint8_t *s;
    while (pb.next(f, w, n, s)) {
        if (f == 1 && s)
            v.name.assign(reinterpret_cast<const char *>(s), n);
        if (f != 2 || !s)
            continue;
        Pb type = sub(s, n);
        while (type.next(f, w, n, s)) {
            if (f != 1 || !s)
                continue;
            Pb tensor = sub(s, n);
            while (tensor.next(f, w, n, s)) {
                if (f == 1 && !s)
                    v.elem = uint32_t(n);
                if (f != 2 || !s)
                    continue;
                Pb shape = sub(s, n);
                while (shape.next(f, w, n, s)) {
                    if (f != 1 || !s)
                        continue;
                    Pb dim = sub(s, n);
                    int64_t d = -1;
                    while (dim.next(f, w, n, s))
                        if (f == 1 && !s)
                            d = int64_t(n);
                    v.dims.push_back(d);
                }
            }
        }
    }
    return v;
}

bool parse_onnx(const uint8_t *data, uint64_t size, Onnx &o)
{
    Pb model{data, data + size};
    uint32_t f, w;
    uint64_t n;
    const uint8_t *s;
    while (model.next(f, w, n, s)) {
        if (f != 7 || !s)   // ModelProto.graph
            continue;
        Pb graph = sub(s, n);
        while (graph.next(f, w, n, s)) {
            if (!s)
                continue;
            if (f == 1) {   // node
                o.nodes++;
                Pb node = sub(s, n);
                while (node.next(f, w, n, s)) {
                    if (f != 5 || !s)
                        continue;
                    Pb attr = sub(s, n);
                    while (attr.next(f, w, n, s))
                        if (f == 4 && s)
                            o.attrs.emplace_back(reinterpret_cast<const char *>(s), n);
                }
            } else if (f == 5) {   // initializer
                Pb init = sub(s, n);
                std::string name;
                const uint8_t *raw = nullptr;
                uint64_t raw_n = 0;
                while (init.next(f, w, n, s)) {
                    if (f == 8 && s)
                        name.assign(reinterpret_cast<const char *>(s), n);
                    if (f == 9 && s) {
                        raw = s;
                        raw_n = n;
                    }
                }
                if (!init.ok)
                    return false;
                if (raw)
                    o.initializers[name] = {raw, raw_n};
            } else if (f == 11) {
                o.inputs.push_back(value_info(sub(s, n)));
            } else if (f == 12) {
                o.outputs.push_back(value_info(sub(s, n)));
            }
        }
        if (!graph.ok)
            return false;
    }
    return model.ok;
}

// ------------------------------------------------------------- FlatBuffers

struct Fb {
    const uint8_t *b;
    uint64_t size;

    bool in(uint64_t off, uint64_t n) const { return off <= size && n <= size - off; }
    uint32_t u32(uint64_t off) const
    {
        uint32_t v = 0;
        if (in(off, 4))
            std::memcpy(&v, b + off, 4);
        return v;
    }
    uint16_t u16(uint64_t off) const
    {
        uint16_t v = 0;
        if (in(off, 2))
            std::memcpy(&v, b + off, 2);
        return v;
    }
};

struct Table {
    const Fb *fb = nullptr;
    uint64_t pos = 0, vt = 0;
    uint16_t vsize = 0;
    bool valid = false;

    static Table at(const Fb &fb, uint64_t pos)
    {
        Table t;
        if (!fb.in(pos, 4))
            return t;
        const int32_t soff = int32_t(fb.u32(pos));
        const int64_t vt = int64_t(pos) - soff;
        if (vt < 0 || !fb.in(uint64_t(vt), 4))
            return t;
        t.fb = &fb;
        t.pos = pos;
        t.vt = uint64_t(vt);
        t.vsize = fb.u16(t.vt);
        t.valid = t.vsize >= 4 && fb.in(t.vt, t.vsize);
        return t;
    }
    uint16_t field(int slot) const
    {
        const uint64_t o = 4 + 2 * uint64_t(slot);
        return valid && o + 2 <= vsize ? fb->u16(vt + o) : 0;
    }
    uint64_t scalar(int slot, unsigned bytes) const
    {
        const uint16_t o = field(slot);
        uint64_t v = 0;
        if (o && fb->in(pos + o, bytes))
            std::memcpy(&v, fb->b + pos + o, bytes);
        return v;
    }
    // Offset of the referenced object, 0 if absent.
    uint64_t ref(int slot) const
    {
        const uint16_t o = field(slot);
        if (!o || !fb->in(pos + o, 4))
            return 0;
        return pos + o + fb->u32(pos + o);
    }
    Table table(int slot) const { return ref(slot) ? at(*fb, ref(slot)) : Table{}; }
    // Vector: data offset and element count; false if absent or out of range.
    bool vec(int slot, unsigned elem, uint64_t &data, uint64_t &count) const
    {
        const uint64_t r = ref(slot);
        if (!r || !fb->in(r, 4))
            return false;
        count = fb->u32(r);
        data = r + 4;
        return fb->in(data, count * elem);
    }
    std::string str(int slot) const
    {
        uint64_t d, n;
        if (!vec(slot, 1, d, n))
            return {};
        return std::string(reinterpret_cast<const char *>(fb->b + d), n);
    }
    std::vector<Table> tables(int slot) const
    {
        std::vector<Table> v;
        uint64_t d, n;
        if (!vec(slot, 4, d, n))
            return v;
        for (uint64_t i = 0; i < n; i++)
            v.push_back(at(*fb, d + 4 * i + fb->u32(d + 4 * i)));
        return v;
    }
};

struct BufDesc {
    std::string name;
    uint64_t offset = 0, size = 0;
    bool in_ocm = false;
};

BufDesc buf_desc(const Table &t)
{
    return {t.str(0), t.scalar(1, 8), t.scalar(2, 8), t.scalar(3, 1) != 0};
}

constexpr uint64_t kMaxBuffer = 256ull << 20;
constexpr uint32_t kOcmSize = 0x280000;

// ------------------------------------------------------------------ device

struct Buffer {
    int fd = -1;
    uint32_t handle = 0;
    uint64_t phys = 0, size = 0;
    uint8_t *map = nullptr;

    ~Buffer()
    {
        if (map)
            munmap(map, size);
        if (handle)
            ioctl(fd, ONEKVM_AXNPU_IOC_FREE, &handle);
    }
    // Cached mappings: hand CPU writes to the NPU / see what it wrote.
    void sync(uint32_t direction, uint64_t bytes = 0) const
    {
        onekvm_axnpu_sync y{};
        y.handle = handle;
        y.direction = direction;
        y.size = bytes;
        ioctl(fd, ONEKVM_AXNPU_IOC_SYNC, &y);
    }
    int alloc(int dev, uint64_t bytes)
    {
        onekvm_axnpu_alloc a{};
        a.size = std::max<uint64_t>(bytes, 32);
        fd = dev;
        if (ioctl(dev, ONEKVM_AXNPU_IOC_ALLOC, &a) != 0)
            return -errno;
        handle = a.handle;
        phys = a.phys;
        size = (a.size + 4095) & ~uint64_t(4095);
        void *m = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, dev, off_t(a.mmap_offset));
        if (m == MAP_FAILED)
            return -errno;
        map = static_cast<uint8_t *>(m);  // zeroed by the driver
        return 0;
    }
};

}  // namespace

struct onekvm_npu_device {
    int fd = -1;
    uint8_t *ocm = nullptr;
};

struct onekvm_npu_model {
    onekvm_npu_device *dev = nullptr;
    Buffer program, ringbuf, params_ddr;
    std::vector<std::unique_ptr<Buffer>> owned;
    struct Rtv {
        uint32_t index;
        const Buffer *buf;
        uint64_t extra;   // byte offset inside buf
    };
    std::vector<Rtv> rtv;
    struct OcmCopy {
        uint32_t offset;
        std::vector<uint8_t> data;
    };
    std::vector<OcmCopy> ocm_copies;
    int64_t ocm_base_index = -1;
    uint32_t ocm_base_value = 0;
    onekvm_axnpu_queue queue[2]{};
    struct Io {
        onekvm_npu_tensor_desc_v1 desc{};
        Buffer *buf = nullptr;
    };
    std::vector<Io> in, out;
    onekvm_npu_model_stats_v1 stats{};
};

namespace {

uint32_t dtype_of(uint32_t onnx)
{
    switch (onnx) {
    case 1: return ONEKVM_NPU_DTYPE_F32;
    case 2: return ONEKVM_NPU_DTYPE_U8;
    case 3: return ONEKVM_NPU_DTYPE_I8;
    case 5: return ONEKVM_NPU_DTYPE_I16;
    case 6: return ONEKVM_NPU_DTYPE_I32;
    case 10: return ONEKVM_NPU_DTYPE_F16;
    case 16: return ONEKVM_NPU_DTYPE_BF16;
    default: return ONEKVM_NPU_DTYPE_UNKNOWN;
    }
}

// The key of the parameters initializer named by "const_data_key" in the
// npu_graph_info JSON, e.g. {"name": "params", "const_data_key": "npu_0_params"}.
std::string json_value(const std::string &json, const std::string &key)
{
    const std::string k = "\"" + key + "\"";
    size_t p = json.find(k);
    if (p == std::string::npos)
        return {};
    p = json.find('"', json.find(':', p + k.size()) + 1);
    const size_t e = json.find('"', p + 1);
    return p == std::string::npos || e == std::string::npos ? std::string()
                                                             : json.substr(p + 1, e - p - 1);
}

int fill_desc(const ValueInfo &v, uint64_t size, onekvm_npu_tensor_desc_v1 &d)
{
    d.struct_size = sizeof(d);
    std::snprintf(d.name, sizeof(d.name), "%s", v.name.c_str());
    d.dtype = dtype_of(v.elem);
    if (!d.dtype || v.dims.empty() || v.dims.size() > ONEKVM_NPU_DIMS_MAX)
        return -ENOTSUP;
    d.ndim = uint32_t(v.dims.size());
    uint64_t elems = 1;
    for (size_t i = 0; i < v.dims.size(); i++) {
        if (v.dims[i] <= 0)
            return -ENOTSUP;
        d.dims[i] = v.dims[i];
        elems *= uint64_t(v.dims[i]);
    }
    d.size_bytes = elems * onekvm_npu_dtype_size(d.dtype);
    if (d.size_bytes != size)
        return -EINVAL;
    // Pulsar2 image inputs are stored as given: 4-D with 1, 3 or 4 channels last.
    d.layout = d.ndim == 4 && (d.dims[3] == 1 || d.dims[3] == 3 || d.dims[3] == 4)
                   ? ONEKVM_NPU_LAYOUT_NHWC
                   : ONEKVM_NPU_LAYOUT_NONE;
    return 0;
}

int load_model(onekvm_npu_device *dev, const uint8_t *data, uint64_t size,
               onekvm_npu_model &m)
{
    Onnx onnx;
    if (!parse_onnx(data, size, onnx))
        return -EINVAL;
    // Exactly one NPU subgraph and no CPU operators.
    std::string neu_key, params_key;
    for (const auto &a : onnx.attrs)
        if (a.find("\"dotneus\"") != std::string::npos) {
            if (!neu_key.empty())
                return -ENOTSUP;
            neu_key = json_value(a, "neu_key");
            params_key = json_value(a, "const_data_key");
        }
    if (neu_key.empty() || onnx.nodes != 1)
        return -ENOTSUP;
    const auto blob_it = onnx.initializers.find(neu_key);
    if (blob_it == onnx.initializers.end())
        return -EINVAL;
    const Fb fb{blob_it->second.first, blob_it->second.second};
    const Table root = Table::at(fb, fb.u32(0));
    if (!root.valid || root.scalar(9, 1) != 1)
        return -EINVAL;

    // Program.
    const Table prog = root.table(5);
    uint64_t cmd, cmd_n;
    if (!prog.valid || !prog.vec(2, 8, cmd, cmd_n) || !cmd_n || cmd_n * 8 > kMaxBuffer)
        return -EINVAL;
    int rc = m.program.alloc(dev->fd, cmd_n * 8);
    if (rc)
        return rc;
    std::memcpy(m.program.map, fb.b + cmd, cmd_n * 8);
    m.program.sync(ONEKVM_AXNPU_SYNC_TO_DEVICE);
    m.stats.device_memory_bytes += m.program.size;
    for (const Table &q : prog.tables(1)) {
        const uint32_t s = uint32_t(q.scalar(0, 1)), qsize = uint32_t(q.scalar(1, 4)),
                       off = uint32_t(q.scalar(2, 4));
        if (s > 1 || !qsize || (qsize & 31) || (off & 31) || off >= kOcmSize ||
            qsize > kOcmSize - off || m.queue[s].size)
            return -EINVAL;
        m.queue[s] = {off, qsize};
    }

    // OCM table, name -> rtv index.
    const Table ocm = root.table(6);
    if (!ocm.valid)
        return -EINVAL;
    const uint32_t ocm_usage = uint32_t(ocm.scalar(0, 4)),
                   reserved = uint32_t(ocm.scalar(1, 4));
    if (ocm_usage > kOcmSize || reserved > kOcmSize)
        return -ENOSPC;
    std::map<std::string, uint32_t> rtv;
    for (const Table &t : ocm.tables(2)) {
        const uint32_t idx = uint32_t(t.scalar(1, 4));
        if (uint64_t(idx) * 4 + 4 > reserved)
            return -EINVAL;
        rtv[t.str(0)] = idx;
    }
    const auto base = rtv.find("_ocm_base");
    if (base != rtv.end()) {
        m.ocm_base_index = base->second;
        m.ocm_base_value = ((reserved + 31) & ~31u) >> 5;
    }

    // Constant data by name (in-OCM parameters, DDR parameters).
    std::map<std::string, std::pair<uint64_t, uint64_t>> consts;
    for (const Table &t : root.tables(4)) {
        uint64_t d, n;
        if (t.vec(0, 1, d, n))
            consts[t.str(1)] = {d, n};
    }

    const Table bufs = root.table(2);
    if (!bufs.valid)
        return -EINVAL;
    auto new_buffer = [&](uint64_t bytes) -> Buffer * {
        if (!bytes || bytes > kMaxBuffer)
            return nullptr;
        auto b = std::make_unique<Buffer>();
        if (b->alloc(dev->fd, bytes))
            return nullptr;
        m.stats.device_memory_bytes += b->size;
        m.owned.push_back(std::move(b));
        return m.owned.back().get();
    };
    auto rtv_of = [&](const std::string &name, int64_t &idx) {
        const auto it = rtv.find(name);
        idx = it == rtv.end() ? -1 : int64_t(it->second);
        return idx >= 0;
    };

    // Parameters: in OCM (copied each run) or in DDR (one buffer).
    std::vector<BufDesc> ddr_params;
    for (const Table &t : bufs.tables(3)) {
        const BufDesc p = buf_desc(t);
        const auto c = consts.find(p.name);
        if (c == consts.end() || c->second.second < p.size)
            return -EINVAL;
        if (p.in_ocm) {
            if (p.offset >= kOcmSize || p.size > kOcmSize - p.offset)
                return -EINVAL;
            m.ocm_copies.push_back({uint32_t(p.offset),
                                    std::vector<uint8_t>(fb.b + c->second.first,
                                                         fb.b + c->second.first + p.size)});
        } else {
            ddr_params.push_back(p);
        }
    }
    if (!ddr_params.empty()) {
        uint64_t total = 0;
        for (const auto &p : ddr_params)
            total += (p.size + 31) & ~uint64_t(31);
        if ((rc = m.params_ddr.alloc(dev->fd, total)))
            return rc;
        m.stats.device_memory_bytes += m.params_ddr.size;
        uint64_t at = 0;
        for (const auto &p : ddr_params) {
            int64_t idx;
            if (!rtv_of(p.name, idx))
                return -EINVAL;
            const auto &c = consts[p.name];
            std::memcpy(m.params_ddr.map + at, fb.b + c.first, p.size);
            m.rtv.push_back({uint32_t(idx), &m.params_ddr, at});
            at += (p.size + 31) & ~uint64_t(31);
        }
        m.params_ddr.sync(ONEKVM_AXNPU_SYNC_TO_DEVICE);
    }

    // DDR scratch ring.
    for (const Table &t : bufs.tables(2)) {
        const BufDesc r = buf_desc(t);
        int64_t idx;
        if (!rtv_of(r.name, idx))
            return -EINVAL;
        if (!m.ringbuf.handle) {
            if (r.size > kMaxBuffer || (rc = m.ringbuf.alloc(dev->fd, r.size)))
                return rc ? rc : -EFBIG;
            m.stats.device_memory_bytes += m.ringbuf.size;
        }
        if (r.size > m.ringbuf.size)
            return -EINVAL;
        m.rtv.push_back({uint32_t(idx), &m.ringbuf, 0});
    }

    // Inputs and outputs: user tensors, constant inputs (parameters from an
    // initializer), and 4-byte "*_offset" companions left at 0.
    for (int side = 0; side < 2; side++) {
        const auto &graph = side ? onnx.outputs : onnx.inputs;
        for (const Table &t : bufs.tables(side)) {
            const BufDesc d = buf_desc(t);
            if (d.in_ocm)
                return -ENOTSUP;
            int64_t idx;
            if (!rtv_of(d.name, idx))
                return -EINVAL;
            Buffer *b = new_buffer(d.size);
            if (!b)
                return -ENOMEM;
            m.rtv.push_back({uint32_t(idx), b, 0});
            const auto vi = std::find_if(graph.begin(), graph.end(),
                                         [&](const ValueInfo &v) { return v.name == d.name; });
            if (vi != graph.end()) {
                onekvm_npu_model::Io io;
                io.buf = b;
                if ((rc = fill_desc(*vi, d.size, io.desc)))
                    return rc;
                (side ? m.out : m.in).push_back(io);
            } else if (!side && d.name == "params" && !params_key.empty()) {
                const auto p = onnx.initializers.find(params_key);
                if (p == onnx.initializers.end() || p->second.second > d.size)
                    return -EINVAL;
                std::memcpy(b->map, p->second.first, p->second.second);
                b->sync(ONEKVM_AXNPU_SYNC_TO_DEVICE);
            } else if (d.size > 32) {
                return -ENOTSUP;   // an input nobody fills
            }
        }
    }
    if (m.in.size() != onnx.inputs.size() || m.out.size() != onnx.outputs.size() || m.out.empty())
        return -ENOTSUP;
    return 0;
}

uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

int ax_info(onekvm_npu_backend_info_v1 *info)
{
    if (!info || info->struct_size < sizeof(*info))
        return -EINVAL;
    std::snprintf(info->id, sizeof(info->id), "ax");
    std::snprintf(info->runtime_version, sizeof(info->runtime_version), "onekvm-ax630c-npu");
    std::snprintf(info->model_format, sizeof(info->model_format), "axmodel");
    info->features = ONEKVM_NPU_FEATURE_ACCELERATOR;
    return 0;
}

int ax_open(const char *, onekvm_npu_device **out)
{
    const int fd = ::open(ONEKVM_AXNPU_DEVICE, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return -errno;
    onekvm_axnpu_info info{};
    void *ocm;
    if (ioctl(fd, ONEKVM_AXNPU_IOC_INFO, &info) != 0 || info.ocm_size < kOcmSize ||
        (ocm = mmap(nullptr, kOcmSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                    off_t(ONEKVM_AXNPU_OCM_OFFSET))) == MAP_FAILED) {
        const int e = errno ? errno : ENODEV;
        ::close(fd);
        return -e;
    }
    auto *dev = new (std::nothrow) onekvm_npu_device;
    if (!dev) {
        munmap(ocm, kOcmSize);
        ::close(fd);
        return -ENOMEM;
    }
    dev->fd = fd;
    dev->ocm = static_cast<uint8_t *>(ocm);
    *out = dev;
    return 0;
}

void ax_close(onekvm_npu_device *dev)
{
    if (!dev)
        return;
    munmap(dev->ocm, kOcmSize);
    ::close(dev->fd);
    delete dev;
}

int ax_load(onekvm_npu_device *dev, const void *data, uint64_t size, onekvm_npu_model **out)
{
    auto *m = new (std::nothrow) onekvm_npu_model;
    if (!m)
        return -ENOMEM;
    m->dev = dev;
    m->stats.struct_size = sizeof(m->stats);
    const int rc = load_model(dev, static_cast<const uint8_t *>(data), size, *m);
    if (rc) {
        delete m;
        return rc;
    }
    *out = m;
    return 0;
}

void ax_unload(onekvm_npu_model *m) { delete m; }

int ax_io_count(onekvm_npu_model *m, uint32_t *in, uint32_t *out)
{
    *in = uint32_t(m->in.size());
    *out = uint32_t(m->out.size());
    return 0;
}

int ax_io_desc(onekvm_npu_model *m, int output, uint32_t index, onekvm_npu_tensor_desc_v1 *d)
{
    const auto &v = output ? m->out : m->in;
    if (index >= v.size() || !d || d->struct_size < sizeof(*d))
        return -EINVAL;
    *d = v[index].desc;
    return 0;
}

// The OCM is device memory: copy with aligned 32-bit stores.
void ocm_write(uint8_t *ocm, uint32_t off, const void *src, size_t n)
{
    volatile uint32_t *d = reinterpret_cast<volatile uint32_t *>(ocm + off);
    const uint8_t *s = static_cast<const uint8_t *>(src);
    for (size_t i = 0; i < n / 4; i++) {
        uint32_t v;
        std::memcpy(&v, s + 4 * i, 4);
        d[i] = v;
    }
}

int ax_run(onekvm_npu_model *m, const onekvm_npu_buffer_v1 *in, uint32_t in_n,
           const onekvm_npu_buffer_v1 *out, uint32_t out_n, uint64_t deadline_ns)
{
    if (in_n != m->in.size() || out_n != m->out.size())
        return -EINVAL;
    for (uint32_t i = 0; i < in_n; i++)
        if (in[i].size != m->in[i].desc.size_bytes)
            return -EINVAL;
    for (uint32_t i = 0; i < out_n; i++)
        if (out[i].size != m->out[i].desc.size_bytes)
            return -EINVAL;
    uint32_t timeout_ms = 30000;
    if (deadline_ns) {
        const uint64_t now = now_ns();
        if (now >= deadline_ns)
            return -ETIMEDOUT;
        timeout_ms = uint32_t(std::min<uint64_t>((deadline_ns - now) / 1000000 + 1, 30000));
    }
    for (uint32_t i = 0; i < in_n; i++) {
        std::memcpy(m->in[i].buf->map, in[i].data, in[i].size);
        m->in[i].buf->sync(ONEKVM_AXNPU_SYNC_TO_DEVICE, in[i].size);
    }

    uint8_t *ocm = m->dev->ocm;
    for (const auto &r : m->rtv) {
        const uint32_t v = uint32_t((r.buf->phys + r.extra) >> 5);
        ocm_write(ocm, 4 * r.index, &v, 4);
    }
    if (m->ocm_base_index >= 0)
        ocm_write(ocm, uint32_t(4 * m->ocm_base_index), &m->ocm_base_value, 4);
    for (const auto &c : m->ocm_copies)
        ocm_write(ocm, c.offset, c.data.data(), c.data.size());

    onekvm_axnpu_run run{};
    run.program = m->program.phys;
    run.queue[0] = m->queue[0];
    run.queue[1] = m->queue[1];
    run.timeout_ms = timeout_ms;
    if (ioctl(m->dev->fd, ONEKVM_AXNPU_IOC_RUN, &run) != 0)
        return errno == ETIMEDOUT ? -ETIMEDOUT : -(errno ? errno : EIO);
    for (uint32_t i = 0; i < out_n; i++) {
        m->out[i].buf->sync(ONEKVM_AXNPU_SYNC_FROM_DEVICE, out[i].size);
        std::memcpy(out[i].data, m->out[i].buf->map, out[i].size);
    }
    m->stats.last_run_ns = uint64_t(run.elapsed_us) * 1000;
    m->stats.runs++;
    return 0;
}

int ax_cancel(onekvm_npu_model *) { return -ENOTSUP; }

int ax_stats(onekvm_npu_model *m, onekvm_npu_model_stats_v1 *s)
{
    if (!s || s->struct_size < sizeof(*s))
        return -EINVAL;
    *s = m->stats;
    return 0;
}

const onekvm_npu_backend_v1 kBackend = {
    sizeof(onekvm_npu_backend_v1), ONEKVM_NPU_BACKEND_ABI_V1, ax_info, ax_open, ax_close,
    ax_load, ax_unload, ax_io_count, ax_io_desc, ax_run, ax_cancel, ax_stats,
};

}  // namespace

extern "C" ONEKVM_NPU_EXPORT const onekvm_npu_backend_v1 *onekvm_npu_backend_query(uint32_t abi)
{
    return abi == ONEKVM_NPU_BACKEND_ABI_V1 ? &kBackend : nullptr;
}
