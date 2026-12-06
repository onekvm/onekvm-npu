// SPDX-License-Identifier: MIT
// Test backend: a "model" is the text "ONEKVM-MOCK <n> <scale> [delay_ms]".
// It has one F32 input [1,n] and one F32 output [1,n] = input * scale.
// delay_ms makes run() wait so deadlines and cancel() can be exercised.
// Option "max_models=N": loading more than N models at once fails with
// -ENOMEM, like an accelerator out of memory.
#include <onekvm/npu_backend_v1.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <new>
#include <string>
#include <thread>

struct onekvm_npu_device {
    int models = 0;
    int max_models = 0;  // 0: no limit
};

struct onekvm_npu_model {
    onekvm_npu_device *device;
    uint32_t n;
    float scale;
    uint32_t delay_ms;
    std::atomic<bool> cancel{false};
    uint64_t runs = 0;
    uint64_t last_ns = 0;
};

static uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

static int mock_info(onekvm_npu_backend_info_v1 *info)
{
    if (!info || info->struct_size < sizeof(*info))
        return -EINVAL;
    std::snprintf(info->id, sizeof(info->id), "mock");
    std::snprintf(info->runtime_version, sizeof(info->runtime_version), "1");
    std::snprintf(info->model_format, sizeof(info->model_format), "mock");
    info->features = ONEKVM_NPU_FEATURE_CANCEL;
    return 0;
}

static int mock_open(const char *options, onekvm_npu_device **device)
{
    if (!device)
        return -EINVAL;
    int max_models = 0;
    if (options && std::sscanf(options, "max_models=%d", &max_models) != 1)
        return -EINVAL;
    *device = new (std::nothrow) onekvm_npu_device;
    if (!*device)
        return -ENOMEM;
    (*device)->max_models = max_models;
    return 0;
}

static void mock_close(onekvm_npu_device *device) { delete device; }

static int mock_load(onekvm_npu_device *device, const void *data, uint64_t size,
                     onekvm_npu_model **model)
{
    if (!device || !data || !model || size == 0 || size > 256)
        return -EINVAL;
    std::string text(static_cast<const char *>(data), size_t(size));
    unsigned n = 0, delay = 0;
    float scale = 0;
    if (std::sscanf(text.c_str(), "ONEKVM-MOCK %u %f %u", &n, &scale, &delay) < 2 ||
        n == 0 || n > 4096)
        return -EINVAL;
    if (device->max_models > 0 && device->models >= device->max_models)
        return -ENOMEM;
    auto *m = new (std::nothrow) onekvm_npu_model;
    if (!m)
        return -ENOMEM;
    m->device = device;
    m->n = n;
    m->scale = scale;
    m->delay_ms = delay;
    device->models++;
    *model = m;
    return 0;
}

static void mock_unload(onekvm_npu_model *model)
{
    if (!model)
        return;
    model->device->models--;
    delete model;
}

static int mock_io_count(onekvm_npu_model *model, uint32_t *inputs, uint32_t *outputs)
{
    if (!model || !inputs || !outputs)
        return -EINVAL;
    *inputs = *outputs = 1;
    return 0;
}

static int mock_io_desc(onekvm_npu_model *model, int output, uint32_t index,
                        onekvm_npu_tensor_desc_v1 *desc)
{
    if (!model || !desc || desc->struct_size < sizeof(*desc) || index != 0)
        return -EINVAL;
    const uint32_t size = desc->struct_size;
    std::memset(desc, 0, sizeof(*desc));
    desc->struct_size = size;
    std::snprintf(desc->name, sizeof(desc->name), output ? "y" : "x");
    desc->dtype = ONEKVM_NPU_DTYPE_F32;
    desc->layout = ONEKVM_NPU_LAYOUT_NONE;
    desc->ndim = 2;
    desc->dims[0] = 1;
    desc->dims[1] = model->n;
    desc->size_bytes = uint64_t(model->n) * 4;
    return 0;
}

static int mock_run(onekvm_npu_model *model, const onekvm_npu_buffer_v1 *inputs,
                    uint32_t input_count, const onekvm_npu_buffer_v1 *outputs,
                    uint32_t output_count, uint64_t deadline_ns)
{
    if (!model || !inputs || !outputs || input_count != 1 || output_count != 1)
        return -EINVAL;
    const uint64_t bytes = uint64_t(model->n) * 4;
    if (!inputs[0].data || inputs[0].size != bytes || !outputs[0].data ||
        outputs[0].size != bytes)
        return -EINVAL;
    const uint64_t start = now_ns();
    model->cancel.store(false);
    for (uint32_t waited = 0; waited < model->delay_ms; ++waited) {
        if (model->cancel.load())
            return -ECANCELED;
        if (deadline_ns && now_ns() >= deadline_ns)
            return -ETIMEDOUT;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const float *x = static_cast<const float *>(inputs[0].data);
    float *y = static_cast<float *>(outputs[0].data);
    for (uint32_t i = 0; i < model->n; ++i)
        y[i] = x[i] * model->scale;
    model->runs++;
    model->last_ns = now_ns() - start;
    return 0;
}

static int mock_cancel(onekvm_npu_model *model)
{
    if (!model)
        return -EINVAL;
    model->cancel.store(true);
    return 0;
}

static int mock_stats(onekvm_npu_model *model, onekvm_npu_model_stats_v1 *stats)
{
    if (!model || !stats || stats->struct_size < sizeof(*stats))
        return -EINVAL;
    stats->device_memory_bytes = uint64_t(model->n) * 8;
    stats->last_run_ns = model->last_ns;
    stats->runs = model->runs;
    return 0;
}

static const onekvm_npu_backend_v1 backend = {
    sizeof(onekvm_npu_backend_v1), ONEKVM_NPU_BACKEND_ABI_V1,
    mock_info, mock_open, mock_close, mock_load, mock_unload,
    mock_io_count, mock_io_desc, mock_run, mock_cancel, mock_stats,
};

extern "C" ONEKVM_NPU_EXPORT const onekvm_npu_backend_v1 *
onekvm_npu_backend_query(uint32_t abi_version)
{
    return abi_version == ONEKVM_NPU_BACKEND_ABI_V1 ? &backend : nullptr;
}
