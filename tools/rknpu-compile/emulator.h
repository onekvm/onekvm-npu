// SPDX-License-Identifier: MIT
// Host model of a regcmd task and an emulated rknpu::Device.
//
// The emulator executes a convolution task from its register values only
// (sizes, strides, addresses, zero points, OUT_CVT) against buffers found
// by DMA address, under the same register interpretation the compiler
// uses (Mesa's). It checks the PC tail, register/block pairing, agreement
// between the blocks' copies of each size, and that every DMA footprint
// lies inside one buffer. It proves the compiler, relocations and backend
// layout conversions agree with each other; it says nothing about the
// real NPU, which only the device sweep can.
#ifndef ONEKVM_RKNPU_EMULATOR_H
#define ONEKVM_RKNPU_EMULATOR_H

#include "device.h"
#include "reference.h"
#include "soc.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace rknpu {

class DmaSpace {
public:
    virtual ~DmaSpace() = default;
    // Host pointer for [addr, addr + len) if it lies inside one buffer the
    // task may read (write = false) or write.
    virtual uint8_t *map(uint64_t addr, uint64_t len, bool write) = 0;
};

struct EmuOptions {
    SocParams soc = soc_rv1106();
    rknpu_ref::Round round = rknpu_ref::Round::HalfEven;   // RV1106 OUT_CVT (tie* cases)
    rknpu_ref::Round truncate_round = rknpu_ref::Round::HalfUp;
    uint64_t dma_base = 0x10000000;   // first fake DMA address
};

struct TailInfo {
    bool chained = false;      // PC_BASE_ADDRESS command present
    uint32_t next_address = 0; // its value (0 for the last task)
    uint32_t next_amount = 0;  // PC_REGISTER_AMOUNTS value
};

struct EmuCounters {
    uint64_t data_read = 0, weight_read = 0, data_write = 0;
};

// Structure of a task: tail, register targets, beat padding.
std::string check_regcmd(const uint64_t *cmds, uint32_t count, TailInfo *tail);

// Runs one task. `cbuf` models the convolution buffer across the tasks of
// a job (needed by the RV1106 grouped path). Returns "" or what was wrong.
std::string emulate_task(const uint64_t *cmds, uint32_t count, DmaSpace &dma, const EmuOptions &o,
                         EmuCounters *counters, std::vector<uint8_t> *cbuf = nullptr);

// rknpu::Device in host memory. Buffers get fake 32-bit DMA addresses;
// SUBMIT checks what the onekvm_rknpu driver checks, then the PC chain, and
// emulates every task. A task may read only buffers in its job's input or
// output list and write only those in the output list. A task whose last
// command is not the operation enable never completes (-ETIMEDOUT). Errors
// are kept in last_error().
class EmuDevice final : public Device, public DmaSpace {
public:
    explicit EmuDevice(const EmuOptions &o = EmuOptions());
    ~EmuDevice() override;

    const DeviceInfo &info() const override { return info_; }
    DeviceInfo &mutable_info() { return info_; }
    int create_bo(uint64_t size, Bo &bo) override;
    void destroy_bo(Bo &bo) override;
    int prep_bo(const Bo &bo, uint64_t deadline_ns) override;
    int fini_bo(const Bo &bo) override;
    int submit(const Job *jobs, uint32_t count, uint64_t timeout_ns, SubmitStats &st) override;
    uint8_t *map(uint64_t addr, uint64_t len, bool write) override;

    // Buffer by handle (for the ioctl shim and tests).
    bool lookup(uint32_t handle, Bo &bo) const;
    // Shared ownership of a buffer's memory, and a new handle for memory
    // from another device (dma-buf import): same DMA address and contents.
    std::shared_ptr<uint8_t> memory(uint32_t handle) const;
    int import_bo(const Bo &src, std::shared_ptr<uint8_t> mem, Bo &bo);
    const std::string &last_error() const { return error_; }
    uint64_t submits() const { return submits_; }
    uint32_t live_bos() const { return uint32_t(bos_.size()); }
    // Regcmd commands of the most recent submission, per task.
    const std::vector<std::vector<uint64_t>> &last_regcmds() const { return last_regcmds_; }
    EmuOptions &options() { return opt_; }

private:
    int reject(int rc, const std::string &why);

    EmuOptions opt_;
    DeviceInfo info_;
    std::map<uint32_t, Bo> bos_;
    std::map<uint32_t, std::shared_ptr<uint8_t>> mem_;
    uint32_t next_handle_ = 1;
    uint64_t next_dma_;
    std::string error_;
    uint64_t submits_ = 0;
    std::vector<std::vector<uint64_t>> last_regcmds_;
    const Job *job_ = nullptr;   // job being emulated: limits map()
    std::vector<uint8_t> cbuf_;  // convolution buffer, kept across a job's tasks
};

}  // namespace rknpu

#endif
