// SPDX-License-Identifier: MIT
// Loads a .rkpu model onto an rknpu::Device and runs it: allocates one BO
// per model buffer (host memory for BO_HOST), copies initial contents,
// patches relocations, then runs the segments in order: NPU segments as one
// SUBMIT each, CPU segments with the integer kernels of reference.h and
// cpu_ops.h. Inputs and outputs are converted between NHWC and the stored
// layout around a run.
#ifndef ONEKVM_RKNPU_RUNTIME_H
#define ONEKVM_RKNPU_RUNTIME_H

#include "device.h"
#include "rkpu_format.h"

#include <onekvm/npu_backend_v1.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace rknpu {

// NHWC (u8/i8 as described by t) <-> NC1HWC2 int8 bytes at dst/src
// (t.size bytes). Stored bytes no element maps to get t.pad_value.
// chan_map: the tensor's SEC_CHANNEL_MAP entries (t.chan_map_count of them);
// unpacking reads each element channel from its first stored copy.
void pack_tensor(const rkpu::TensorEntry &t, const uint32_t *chan_map, const uint8_t *nhwc, uint8_t *npu);
void unpack_tensor(const rkpu::TensorEntry &t, const uint32_t *chan_map, const uint8_t *npu, uint8_t *nhwc);

// pack_tensor one stored row at a time: make_pack_plan once per tensor,
// then pack_row for every surface s and stored row y < rows (line_stride
// bytes; src_row is the NHWC element row y - top, ignored outside the
// element rows) and pack_tails for the rest of the tensor.
struct PackPlan {
    struct Run {
        uint32_t dst, src, n;   // atom bytes [dst, dst + n) <- pixel bytes [src, src + n)
    };
    struct Surface {
        std::vector<uint8_t> atom;   // pad_value and constant channels
        std::vector<Run> runs;
        bool background_pad = true;  // atom is all pad (no constants)
        bool full = false;           // one run covers the whole atom
    };
    uint32_t h = 0, w = 0, top = 0, left = 0;
    size_t c2 = 0, ls = 0, ss = 0, rows = 0, cols = 0, cb = 0, size = 0;
    uint8_t flip = 0;
    uint8_t pat[16] = {};   // the pad element repeated
    std::vector<Surface> sf;
};
void make_pack_plan(const rkpu::TensorEntry &t, const uint32_t *chan_map, PackPlan &p);
void pack_row(const PackPlan &p, uint32_t s, size_t y, const uint8_t *src_row, uint8_t *out);
void pack_tails(const PackPlan &p, uint8_t *npu);

// Time spent per segment in the last run.
struct SegmentTime {
    uint32_t kind;       // rkpu::SegmentKind
    uint64_t ns;         // wall time, conversions and BO syncs included
    uint64_t hw_ns;      // NPU segments: driver-reported hardware time
};

// Where the CPU time of the last run went (inputs and outputs included).
struct CpuProfile {
    uint64_t device_read_ns = 0, device_read_bytes = 0;     // copies out of device buffers
    uint64_t device_write_ns = 0, device_write_bytes = 0;   // packing straight into device buffers
    uint64_t layout_ns = 0;    // NHWC <-> NC1HWC2 rearrangement in cached memory
    uint64_t kernel_ns = 0;    // CPU operators other than conversions
    // Whole time of each CPU operator kind (conversions included) and runs.
    // kFused: MERGE16 [-> LUT16] -> CONVERT run as one pass (see fuse_).
    static constexpr uint32_t kKinds = 32, kFused = kKinds - 1;
    uint64_t kind_ns[kKinds] = {};
    uint32_t kind_runs[kKinds] = {};
};

class LoadedModel {
public:
    // 0, -EINVAL (malformed), -ENOTSUP (not runnable on this device),
    // -ENOMEM / driver errors.
    static int load(Device &dev, const uint8_t *data, uint64_t size,
                    std::unique_ptr<LoadedModel> &out, std::string *err);
    ~LoadedModel();

    const std::vector<onekvm_npu_tensor_desc_v1> &inputs() const { return in_desc_; }
    const std::vector<onekvm_npu_tensor_desc_v1> &outputs() const { return out_desc_; }

    // deadline_ns: absolute CLOCK_MONOTONIC, 0 = none. stats: hardware time
    // and DMA counters summed over the NPU segments, debug fields of the
    // last submission.
    int run(const onekvm_npu_buffer_v1 *in, uint32_t in_n, const onekvm_npu_buffer_v1 *out,
            uint32_t out_n, uint64_t deadline_ns, SubmitStats *stats = nullptr);
    // Results of a run in progress are discarded (SUBMIT cannot be stopped).
    void cancel() { cancelled_.store(true); }

    // Contents of any activation tensor (not I32 constants) after a run, as
    // NHWC (debugging); nhwc holds elements x dtype size bytes. Tensors whose
    // memory a later segment reuses show the later contents; the host
    // tensors between a fused MERGE16 and its CONVERT are not written unless
    // fusion is off.
    int read_tensor(uint32_t index, uint8_t *nhwc);
    // A CPU segment's MERGE16 -> [LUT16 ->] CONVERT chain runs as one pass
    // (when the tensors in between have no other reader); on by default.
    void set_fusion(bool on) { fusion_ = on; }
    // Chains that run fused when fusion is on.
    size_t fused_chains() const { return fused_count_; }

    uint64_t device_memory_bytes() const { return memory_; }
    uint64_t host_memory_bytes() const { return host_memory_; }
    // The parsed file without its data section (released after loading).
    const rkpu::Model &file() const { return m_; }
    const std::vector<Bo> &bos() const { return bos_; }
    const std::vector<SegmentTime> &last_times() const { return times_; }
    const CpuProfile &last_profile() const { return prof_; }

private:
    LoadedModel(Device &dev) : dev_(dev) {}

    uint8_t *host(const rkpu::TensorEntry &t) { return host_[t.bo].data() + t.offset; }
    int16_t *i16(const rkpu::TensorEntry &t) { return reinterpret_cast<int16_t *>(host(t)); }
    float *f32(const rkpu::TensorEntry &t) { return reinterpret_cast<float *>(host(t)); }
    const uint32_t *chan_map(const rkpu::TensorEntry &t) const { return m_.chan_map.data() + t.chan_map_first; }
    // NHWC bytes of an 8-bit tensor; NC1HWC2 tensors are read through the
    // staging buffer into `scratch`.
    int read(const rkpu::TensorEntry &t, uint8_t *nhwc, uint64_t deadline_ns);
    int write(const rkpu::TensorEntry &t, const uint8_t *nhwc, uint64_t deadline_ns);
    int run_cpu(const rkpu::CpuOpEntry &op, uint64_t deadline_ns);

    Device &dev_;
    rkpu::Model m_;
    std::vector<Bo> bos_;                         // handle 0 for BO_HOST
    std::vector<std::vector<uint8_t>> host_;      // BO_HOST memory
    uint64_t memory_ = 0, host_memory_ = 0;
    std::vector<const rkpu::TensorEntry *> in_t_, out_t_;
    std::vector<onekvm_npu_tensor_desc_v1> in_desc_, out_desc_;
    std::vector<std::vector<Task>> tasks_;
    std::vector<std::vector<uint32_t>> handles_;
    std::vector<Job> jobs_;                       // per segment (unused for CPU segments)
    std::vector<uint8_t> staging_, scratch_, staging2_;   // staging2_: second pass of MERGE16
    // Copies tensor t's bytes out of its device buffer (no rearrangement).
    int fetch(const rkpu::TensorEntry &t, uint8_t *dst, uint64_t deadline_ns);
    // fuse_[k]: number of CPU ops starting at op k that run as one fused
    // chain (0: op k runs alone; ops inside a chain are skipped).
    std::vector<uint8_t> fuse_;
    size_t fused_count_ = 0;
    bool fusion_ = true;
    std::vector<int16_t> fuse_row_;
    std::vector<uint8_t> row_;                    // one stored row on its way to a device buffer
    std::vector<float> fscratch_;                 // CPU_MHA scores
    std::vector<std::unique_ptr<PackPlan>> plans_;   // per tensor, built on first write
    const PackPlan &plan(const rkpu::TensorEntry &t);
    void plan_fusion();
    int run_fused(uint32_t k, uint64_t deadline_ns);
    std::vector<SegmentTime> times_;
    CpuProfile prof_;
    std::atomic<bool> cancelled_{false};
};

}  // namespace rknpu

#endif
