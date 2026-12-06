// SPDX-License-Identifier: MIT
// rknpu::Device on the onekvm_rknpu driver (/dev/onekvm-rknpu). The only
// file that issues ioctls; moving to mainline rocket means rewriting this.
#define _FILE_OFFSET_BITS 64   // 64-bit mmap offsets on 32-bit ARM
#include "device.h"

#include <onekvm_rknpu.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <new>
#include <vector>

namespace rknpu {

namespace {

int xioctl(int fd, unsigned long cmd, void *arg)
{
    for (;;) {
        if (ioctl(fd, cmd, arg) == 0)
            return 0;
        if (errno != EINTR)
            return -errno;
    }
}

class KernelDevice final : public Device {
public:
    explicit KernelDevice(int fd) : fd_(fd) {}
    ~KernelDevice() override { ::close(fd_); }

    int init()
    {
        onekvm_rknpu_query q{};
        int rc = xioctl(fd_, ONEKVM_RKNPU_IOCTL_QUERY, &q);
        if (rc)
            return rc;
        if (q.uapi_version < ONEKVM_RKNPU_UAPI_VERSION)
            return -ENOTSUP;
        info_.hw_version = q.hw_version;
        info_.hw_version_num = q.hw_version_num;
        info_.drv_version = q.drv_version;
        info_.uapi_version = q.uapi_version;
        info_.aclk_rate_hz = q.aclk_rate_hz;
        info_.pc_task_number_bits = q.pc_task_number_bits;
        info_.pc_data_amount_scale = q.pc_data_amount_scale;
        info_.regcmd_align = q.regcmd_align ? q.regcmd_align : 16;
        info_.max_bo_size = q.max_bo_size ? q.max_bo_size : ONEKVM_RKNPU_MAX_BO_SIZE;
        return 0;
    }

    const DeviceInfo &info() const override { return info_; }

    int create_bo(uint64_t size, Bo &bo) override
    {
        if (!size || size > info_.max_bo_size || size > 0xffffffffull)
            return -EINVAL;
        onekvm_rknpu_create_bo c{};
        c.size = uint32_t(size);
        int rc = xioctl(fd_, ONEKVM_RKNPU_IOCTL_CREATE_BO, &c);
        if (rc)
            return rc;
        const long page = sysconf(_SC_PAGESIZE);
        const uint64_t mapped = (size + uint64_t(page) - 1) / uint64_t(page) * uint64_t(page);
        void *m = mmap(nullptr, size_t(mapped), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, off_t(c.offset));
        if (m == MAP_FAILED) {
            rc = -errno;
            onekvm_rknpu_destroy_bo d{};
            d.handle = c.handle;
            xioctl(fd_, ONEKVM_RKNPU_IOCTL_DESTROY_BO, &d);
            return rc;
        }
        bo.handle = c.handle;
        bo.dma = c.dma_address;
        bo.size = mapped;
        bo.map = static_cast<uint8_t *>(m);
        return 0;
    }

    void destroy_bo(Bo &bo) override
    {
        if (bo.map)
            munmap(bo.map, size_t(bo.size));
        if (bo.handle) {
            onekvm_rknpu_destroy_bo d{};
            d.handle = bo.handle;
            xioctl(fd_, ONEKVM_RKNPU_IOCTL_DESTROY_BO, &d);
        }
        bo = Bo{};
    }

    int prep_bo(const Bo &bo, uint64_t deadline_ns) override
    {
        onekvm_rknpu_prep_bo p{};
        p.handle = bo.handle;
        p.timeout_ns = int64_t(deadline_ns ? deadline_ns : monotonic_ns() + 30000000000ull);
        return xioctl(fd_, ONEKVM_RKNPU_IOCTL_PREP_BO, &p);
    }

    int fini_bo(const Bo &bo) override
    {
        onekvm_rknpu_fini_bo f{};
        f.handle = bo.handle;
        return xioctl(fd_, ONEKVM_RKNPU_IOCTL_FINI_BO, &f);
    }

    int submit(const Job *jobs, uint32_t count, uint64_t timeout_ns, SubmitStats &st) override
    {
        std::vector<std::vector<onekvm_rknpu_task>> tasks(count);
        std::vector<onekvm_rknpu_job> kjobs(count);
        for (uint32_t j = 0; j < count; j++) {
            for (uint32_t t = 0; t < jobs[j].task_count; t++) {
                onekvm_rknpu_task k{};
                k.regcmd_handle = jobs[j].tasks[t].regcmd_handle;
                k.regcmd_offset = jobs[j].tasks[t].regcmd_offset;
                k.regcmd_count = jobs[j].tasks[t].regcmd_count;
                k.int_mask = jobs[j].tasks[t].int_mask;
                tasks[j].push_back(k);
            }
            onekvm_rknpu_job &k = kjobs[j];
            k.tasks = uint64_t(uintptr_t(tasks[j].data()));
            k.task_count = jobs[j].task_count;
            k.task_struct_size = sizeof(onekvm_rknpu_task);
            k.in_bo_handles = uint64_t(uintptr_t(jobs[j].in_handles));
            k.in_bo_handle_count = jobs[j].in_count;
            k.out_bo_handles = uint64_t(uintptr_t(jobs[j].out_handles));
            k.out_bo_handle_count = jobs[j].out_count;
        }
        // SUBMIT blocks. -EINTR means nothing of the current job ran; the
        // jobs before it completed, so only the rest is submitted again.
        st = SubmitStats{};
        uint32_t done = 0;
        int rc;
        for (;;) {
            onekvm_rknpu_submit s{};
            s.jobs = uint64_t(uintptr_t(kjobs.data() + done));
            s.job_count = count - done;
            s.job_struct_size = sizeof(onekvm_rknpu_job);
            // The driver takes at most ONEKVM_RKNPU_MAX_TIMEOUT_NS per job;
            // a longer deadline is the caller's to enforce between jobs.
            s.timeout_ns = std::min<uint64_t>(timeout_ns, ONEKVM_RKNPU_MAX_TIMEOUT_NS);
            rc = ioctl(fd_, ONEKVM_RKNPU_IOCTL_SUBMIT, &s) ? -errno : 0;
            done += s.completed_jobs;
            st.completed_jobs = done;
            st.completed_tasks += s.completed_tasks;
            st.hw_time_ns += s.hw_time_ns;
            if (rc == 0 || rc == -ETIMEDOUT) {
                st.debug_valid = true;
                st.int_raw_status = s.last_int_raw_status;
                st.task_status = s.last_task_status;
                st.dma_data_read = s.dma_data_read;
                st.dma_weight_read = s.dma_weight_read;
                st.dma_data_write = s.dma_data_write;
            }
            if (rc != -EINTR || done >= count)
                break;
        }
        return rc;
    }

private:
    int fd_;
    DeviceInfo info_;
};

}  // namespace

int open_kernel_device(const char *path, std::unique_ptr<Device> &out)
{
    const int fd = ::open(path ? path : RKNPU_DEVICE_PATH, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return -errno;
    auto *dev = new (std::nothrow) KernelDevice(fd);
    if (!dev) {
        ::close(fd);
        return -ENOMEM;
    }
    std::unique_ptr<Device> d(dev);
    const int rc = dev->init();
    if (rc)
        return rc;
    out = std::move(d);
    return 0;
}

}  // namespace rknpu
