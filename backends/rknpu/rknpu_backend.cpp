// SPDX-License-Identifier: MIT
// RV1106 (PicoKVM) backend on the open onekvm_rknpu driver; no vendor
// library. Runs .rkpu models made by tools/rknpu-compile (regcmd programs
// for the NPU, see docs/zh/rknpu-model-format.md). Models this backend
// cannot run (CPU segments, other SoC parameters) are refused with
// -ENOTSUP so the daemon can fall back to the CPU backend.
//
// open() options, separated by ';': "device=/dev/onekvm-rknpu" and
// "max_device_memory=N[K|M]": device memory all loaded models may hold
// together; a load past it fails with -ENOMEM (the daemon then unloads the
// least recently used model). Live video shares that memory on RV1106.
#include "runtime.h"

#include <onekvm/npu_backend_v1.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

struct onekvm_npu_device {
    std::unique_ptr<rknpu::Device> dev;
};

struct onekvm_npu_model {
    std::unique_ptr<rknpu::LoadedModel> lm;
    onekvm_npu_model_stats_v1 stats{};
};

namespace {

std::string option(const char *options, const char *key)
{
    if (!options)
        return {};
    const std::string s(options), k = std::string(key) + "=";
    size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find(';', p);
        if (e == std::string::npos)
            e = s.size();
        if (s.compare(p, k.size(), k) == 0)
            return s.substr(p + k.size(), e - p - k.size());
        p = e + 1;
    }
    return {};
}

int rk_info(onekvm_npu_backend_info_v1 *info)
{
    if (!info || info->struct_size < sizeof(*info))
        return -EINVAL;
    std::snprintf(info->id, sizeof(info->id), "rknpu");
    std::snprintf(info->runtime_version, sizeof(info->runtime_version), "onekvm-rknpu");
    std::snprintf(info->model_format, sizeof(info->model_format), "rkpu");
    info->features = ONEKVM_NPU_FEATURE_ACCELERATOR;
    return 0;
}

int rk_open(const char *options, onekvm_npu_device **out)
{
    if (!out)
        return -EINVAL;
    const std::string path = option(options, "device");
    auto *d = new (std::nothrow) onekvm_npu_device;
    if (!d)
        return -ENOMEM;
    const std::string limit = option(options, "max_device_memory");
    uint64_t limit_bytes = 0;
    if (!limit.empty()) {
        char *end = nullptr;
        errno = 0;
        limit_bytes = std::strtoull(limit.c_str(), &end, 10);
        const std::string unit(end);
        const int shift = unit.empty() ? 0 : unit == "K" ? 10 : unit == "M" ? 20 : -1;
        if (errno || end == limit.c_str() || shift < 0 || limit_bytes > (UINT64_MAX >> shift)) {
            delete d;
            return -EINVAL;
        }
        limit_bytes <<= shift;
    }
    const int rc = rknpu::open_kernel_device(path.empty() ? RKNPU_DEVICE_PATH : path.c_str(), d->dev);
    if (rc) {
        delete d;
        return rc;
    }
    d->dev->memory_limit = limit_bytes;
    *out = d;
    return 0;
}

void rk_close(onekvm_npu_device *d) { delete d; }

int rk_load(onekvm_npu_device *d, const void *data, uint64_t size, onekvm_npu_model **out)
{
    if (!d || !data || !out)
        return -EINVAL;
    auto *m = new (std::nothrow) onekvm_npu_model;
    if (!m)
        return -ENOMEM;
    std::string err;
    const int rc = rknpu::LoadedModel::load(*d->dev, static_cast<const uint8_t *>(data), size, m->lm, &err);
    if (rc) {
        if (getenv("ONEKVM_NPU_DEBUG"))
            std::fprintf(stderr, "rknpu: load: %s\n", err.c_str());
        delete m;
        return rc;
    }
    m->stats.struct_size = sizeof(m->stats);
    m->stats.device_memory_bytes = m->lm->device_memory_bytes();
    *out = m;
    return 0;
}

void rk_unload(onekvm_npu_model *m) { delete m; }

int rk_io_count(onekvm_npu_model *m, uint32_t *in, uint32_t *out)
{
    *in = uint32_t(m->lm->inputs().size());
    *out = uint32_t(m->lm->outputs().size());
    return 0;
}

int rk_io_desc(onekvm_npu_model *m, int output, uint32_t index, onekvm_npu_tensor_desc_v1 *d)
{
    const auto &v = output ? m->lm->outputs() : m->lm->inputs();
    if (index >= v.size() || !d || d->struct_size < sizeof(*d))
        return -EINVAL;
    *d = v[index];
    return 0;
}

int rk_run(onekvm_npu_model *m, const onekvm_npu_buffer_v1 *in, uint32_t in_n,
           const onekvm_npu_buffer_v1 *out, uint32_t out_n, uint64_t deadline_ns)
{
    rknpu::SubmitStats st;
    const uint64_t t0 = rknpu::monotonic_ns();
    const int rc = m->lm->run(in, in_n, out, out_n, deadline_ns, &st);
    if (rc)
        return rc;
    m->stats.last_run_ns = st.hw_time_ns ? st.hw_time_ns : rknpu::monotonic_ns() - t0;
    m->stats.runs++;
    return 0;
}

// SUBMIT cannot be interrupted; a cancel discards the pass in progress.
int rk_cancel(onekvm_npu_model *m)
{
    m->lm->cancel();
    return 0;
}

int rk_stats(onekvm_npu_model *m, onekvm_npu_model_stats_v1 *s)
{
    if (!s || s->struct_size < sizeof(*s))
        return -EINVAL;
    *s = m->stats;
    return 0;
}

const onekvm_npu_backend_v1 kBackend = {
    sizeof(onekvm_npu_backend_v1), ONEKVM_NPU_BACKEND_ABI_V1, rk_info, rk_open, rk_close,
    rk_load, rk_unload, rk_io_count, rk_io_desc, rk_run, rk_cancel, rk_stats,
};

}  // namespace

extern "C" ONEKVM_NPU_EXPORT const onekvm_npu_backend_v1 *onekvm_npu_backend_query(uint32_t abi)
{
    return abi == ONEKVM_NPU_BACKEND_ABI_V1 ? &kBackend : nullptr;
}
