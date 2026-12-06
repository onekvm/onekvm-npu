// SPDX-License-Identifier: MIT
// Thin device interface of the rknpu backend. All driver ioctls live in
// device_kernel.cpp; tests and the host sweep plug in an emulated device.
// Semantics follow the onekvm_rknpu UAPI (rocket-like): handle-based BOs
// with write-combined CPU mappings, PREP/FINI for CPU ownership, and a
// synchronous SUBMIT of jobs made of regcmd tasks.
#ifndef ONEKVM_RKNPU_DEVICE_H
#define ONEKVM_RKNPU_DEVICE_H

#include <cstdint>
#include <memory>

namespace rknpu {

#define RKNPU_DEVICE_PATH "/dev/onekvm-rknpu"

struct DeviceInfo {
    uint32_t hw_version = 0;
    uint32_t hw_version_num = 0;
    uint32_t drv_version = 0;
    uint32_t uapi_version = 0;
    uint32_t aclk_rate_hz = 0;
    uint32_t pc_task_number_bits = 0;
    uint32_t pc_data_amount_scale = 0;
    uint32_t regcmd_align = 0;
    uint64_t max_bo_size = 0;
};

struct Bo {
    uint32_t handle = 0;
    uint64_t dma = 0;      // address the NPU uses
    uint64_t size = 0;
    uint8_t *map = nullptr;
};

struct Task {
    uint32_t regcmd_handle;
    uint32_t regcmd_offset;
    uint32_t regcmd_count;
    uint32_t int_mask;
};

struct Job {
    const Task *tasks;
    uint32_t task_count;
    const uint32_t *in_handles;
    uint32_t in_count;
    const uint32_t *out_handles;
    uint32_t out_count;
};

// What the driver reports about a submission. The debug fields describe
// the last job that ran (raw register values; DMA counters cumulative over
// that job's tasks, unit not established) and are valid when debug_valid
// is set: after success or a timeout.
struct SubmitStats {
    uint64_t hw_time_ns = 0;
    uint32_t completed_jobs = 0;
    uint32_t completed_tasks = 0;
    bool debug_valid = false;
    uint32_t int_raw_status = 0;   // PC INTERRUPT_RAW_STATUS
    uint32_t task_status = 0;      // PC TASK_STATUS, task number field
    uint32_t dma_data_read = 0;
    uint32_t dma_weight_read = 0;
    uint32_t dma_data_write = 0;
};

class Device {
public:
    virtual ~Device() = default;
    virtual const DeviceInfo &info() const = 0;
    // Zero-filled, mapped buffer below 4 GiB.
    virtual int create_bo(uint64_t size, Bo &bo) = 0;
    virtual void destroy_bo(Bo &bo) = 0;
    // CPU ownership: prep waits for jobs using the BO (absolute
    // CLOCK_MONOTONIC deadline); fini hands CPU writes to the NPU.
    virtual int prep_bo(const Bo &bo, uint64_t deadline_ns) = 0;
    virtual int fini_bo(const Bo &bo) = 0;
    // Runs the jobs in order; timeout_ns per job, 0 = driver default.
    virtual int submit(const Job *jobs, uint32_t count, uint64_t timeout_ns, SubmitStats &st) = 0;

    // Device memory the models loaded on this device may hold together
    // (bytes, 0 = no limit). A load past it fails with -ENOMEM before
    // allocating, so the memory left stays usable by others (live video
    // shares the pool on RV1106). Loads must not run concurrently.
    uint64_t memory_limit = 0;
    uint64_t memory_used = 0;
};

// The onekvm_rknpu character device. Returns 0 or a negative errno.
int open_kernel_device(const char *path, std::unique_ptr<Device> &out);

uint64_t monotonic_ns();

}  // namespace rknpu

#endif
