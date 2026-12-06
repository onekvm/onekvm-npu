// SPDX-License-Identifier: MIT
// Sophgo CV18xx (SG2002) TPU backend over cviruntime.
//
// cviruntime opens /dev/cvi-tpu0 and /dev/ion itself when a model is
// registered; tensors live in its physically contiguous buffers, so run()
// copies host buffers in and out. The OneKVM cviruntime build allocates from
// the "lazy-cma" ION heap. cviruntime cannot interrupt a forward pass, so
// cancel() discards the result of the pass in progress.
#include <onekvm/npu_backend_v1.h>

#include <cviruntime.h>

#include <sys/stat.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <new>
#include <vector>

struct onekvm_npu_device {
    int models = 0;
};

struct onekvm_npu_model {
    CVI_MODEL_HANDLE handle = nullptr;
    CVI_TENSOR *inputs = nullptr, *outputs = nullptr;
    int32_t input_num = 0, output_num = 0;
    std::vector<onekvm_npu_tensor_desc_v1> in, out;
    uint64_t device_bytes = 0;
    uint64_t runs = 0, last_ns = 0;
    std::atomic<bool> cancelled{false};
};

static uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

static uint32_t dtype_of(CVI_FMT fmt)
{
    switch (fmt) {
    case CVI_FMT_FP32: return ONEKVM_NPU_DTYPE_F32;
    case CVI_FMT_BF16: return ONEKVM_NPU_DTYPE_BF16;
    case CVI_FMT_INT8: return ONEKVM_NPU_DTYPE_I8;
    case CVI_FMT_UINT8: return ONEKVM_NPU_DTYPE_U8;
    case CVI_FMT_INT16: return ONEKVM_NPU_DTYPE_I16;
    case CVI_FMT_INT32: return ONEKVM_NPU_DTYPE_I32;
    default: return ONEKVM_NPU_DTYPE_UNKNOWN;
    }
}

static int describe(CVI_TENSOR *t, onekvm_npu_tensor_desc_v1 *d)
{
    std::memset(d, 0, sizeof(*d));
    d->struct_size = sizeof(*d);
    std::snprintf(d->name, sizeof(d->name), "%s", CVI_NN_TensorName(t));
    d->dtype = dtype_of(t->fmt);
    const CVI_SHAPE shape = CVI_NN_TensorShape(t);
    if (d->dtype == ONEKVM_NPU_DTYPE_UNKNOWN || shape.dim_size == 0 ||
        shape.dim_size > ONEKVM_NPU_DIMS_MAX)
        return -ENOTSUP;
    d->ndim = uint32_t(shape.dim_size);
    for (size_t i = 0; i < shape.dim_size; ++i)
        d->dims[i] = shape.dim[i];
    d->layout = d->ndim == 4 ? ONEKVM_NPU_LAYOUT_NCHW : ONEKVM_NPU_LAYOUT_NONE;
    d->size_bytes = uint64_t(CVI_NN_TensorCount(t)) * onekvm_npu_dtype_size(d->dtype);
    // Fused preprocessing (model_deploy --fuse_preprocess): U8 frames.
    if (t->pixel_format == CVI_NN_PIXEL_YUV_NV21 || t->pixel_format == CVI_NN_PIXEL_YUV_NV12) {
        if (d->ndim != 4 || d->dtype != ONEKVM_NPU_DTYPE_U8)
            return -ENOTSUP;
        d->layout = t->pixel_format == CVI_NN_PIXEL_YUV_NV21 ? ONEKVM_NPU_LAYOUT_NV21
                                                              : ONEKVM_NPU_LAYOUT_NV12;
        d->size_bytes = uint64_t(d->dims[2]) * uint64_t(d->dims[3]) * 3 / 2;
        // Aligned frames pad rows and planes; only the unpadded case is dense.
        if (CVI_NN_TensorSize(t) != d->size_bytes)
            return -ENOTSUP;
        return 0;
    }
    if (t->aligned && t->pixel_format != CVI_NN_PIXEL_TENSOR &&
        CVI_NN_TensorSize(t) != d->size_bytes)
        return -ENOTSUP;
    // The runtime's buffer may be padded; the ABI exchanges the dense tensor.
    if (CVI_NN_TensorSize(t) < d->size_bytes)
        return -EINVAL;
    if (d->dtype == ONEKVM_NPU_DTYPE_I8 || d->dtype == ONEKVM_NPU_DTYPE_U8) {
        d->scale = CVI_NN_TensorQuantScale(t);
        d->zero_point = CVI_NN_TensorQuantZeroPoint(t);
    }
    return 0;
}

static int cvi_info(onekvm_npu_backend_info_v1 *info)
{
    if (!info || info->struct_size < sizeof(*info))
        return -EINVAL;
    std::snprintf(info->id, sizeof(info->id), "cvi");
    std::snprintf(info->runtime_version, sizeof(info->runtime_version), "cviruntime");
    std::snprintf(info->model_format, sizeof(info->model_format), "cvimodel");
    info->features = ONEKVM_NPU_FEATURE_ACCELERATOR;
    return 0;
}

static int cvi_open(const char *, onekvm_npu_device **device)
{
    struct stat st{};
    if (!device)
        return -EINVAL;
    // soph_tpu is loaded on demand (onekvm-device-nanokvm-npu.service).
    if (stat("/dev/cvi-tpu0", &st) != 0 || !S_ISCHR(st.st_mode))
        return -ENODEV;
    *device = new (std::nothrow) onekvm_npu_device;
    return *device ? 0 : -ENOMEM;
}

static void cvi_close(onekvm_npu_device *device) { delete device; }

static void cvi_unload(onekvm_npu_model *model)
{
    if (!model)
        return;
    if (model->handle)
        CVI_NN_CleanupModel(model->handle);
    delete model;
}

static int cvi_load(onekvm_npu_device *device, const void *data, uint64_t size,
                    onekvm_npu_model **model)
{
    if (!device || !data || !model || size == 0 || size > UINT32_MAX)
        return -EINVAL;
    auto *m = new (std::nothrow) onekvm_npu_model;
    if (!m)
        return -ENOMEM;
    if (CVI_NN_RegisterModelFromBuffer(static_cast<const int8_t *>(data), uint32_t(size),
                                       &m->handle) != CVI_RC_SUCCESS ||
        CVI_NN_GetInputOutputTensors(m->handle, &m->inputs, &m->input_num, &m->outputs,
                                     &m->output_num) != CVI_RC_SUCCESS ||
        m->input_num <= 0 || m->output_num <= 0) {
        cvi_unload(m);
        return -EINVAL;
    }
    m->in.resize(size_t(m->input_num));
    m->out.resize(size_t(m->output_num));
    for (int32_t i = 0; i < m->input_num; ++i) {
        const int rc = describe(&m->inputs[i], &m->in[size_t(i)]);
        if (rc != 0) {
            cvi_unload(m);
            return rc;
        }
        m->device_bytes += CVI_NN_TensorSize(&m->inputs[i]);
    }
    for (int32_t i = 0; i < m->output_num; ++i) {
        const int rc = describe(&m->outputs[i], &m->out[size_t(i)]);
        if (rc != 0) {
            cvi_unload(m);
            return rc;
        }
        m->device_bytes += CVI_NN_TensorSize(&m->outputs[i]);
    }
    device->models++;
    *model = m;
    return 0;
}

static int cvi_io_count(onekvm_npu_model *model, uint32_t *inputs, uint32_t *outputs)
{
    if (!model || !inputs || !outputs)
        return -EINVAL;
    *inputs = uint32_t(model->in.size());
    *outputs = uint32_t(model->out.size());
    return 0;
}

static int cvi_io_desc(onekvm_npu_model *model, int output, uint32_t index,
                       onekvm_npu_tensor_desc_v1 *desc)
{
    if (!model || !desc || desc->struct_size < sizeof(*desc))
        return -EINVAL;
    const auto &v = output ? model->out : model->in;
    if (index >= v.size())
        return -EINVAL;
    *desc = v[index];
    return 0;
}

static int cvi_run(onekvm_npu_model *model, const onekvm_npu_buffer_v1 *inputs,
                   uint32_t input_count, const onekvm_npu_buffer_v1 *outputs,
                   uint32_t output_count, uint64_t deadline_ns)
{
    if (!model || !inputs || !outputs || input_count != model->in.size() ||
        output_count != model->out.size())
        return -EINVAL;
    for (uint32_t i = 0; i < input_count; ++i)
        if (!inputs[i].data || inputs[i].size != model->in[i].size_bytes)
            return -EINVAL;
    for (uint32_t i = 0; i < output_count; ++i)
        if (!outputs[i].data || outputs[i].size != model->out[i].size_bytes)
            return -EINVAL;
    const uint64_t start = now_ns();
    if (deadline_ns && start >= deadline_ns)
        return -ETIMEDOUT;
    model->cancelled.store(false);
    for (uint32_t i = 0; i < input_count; ++i)
        std::memcpy(CVI_NN_TensorPtr(&model->inputs[i]), inputs[i].data, inputs[i].size);
    if (CVI_NN_Forward(model->handle, model->inputs, model->input_num, model->outputs,
                       model->output_num) != CVI_RC_SUCCESS)
        return -EIO;
    // The pass ran to completion; a cancel during it discards the result.
    if (model->cancelled.load())
        return -ECANCELED;
    for (uint32_t i = 0; i < output_count; ++i)
        std::memcpy(outputs[i].data, CVI_NN_TensorPtr(&model->outputs[i]), outputs[i].size);
    model->runs++;
    model->last_ns = now_ns() - start;
    return deadline_ns && now_ns() > deadline_ns ? -ETIMEDOUT : 0;
}

static int cvi_cancel(onekvm_npu_model *model)
{
    if (!model)
        return -EINVAL;
    model->cancelled.store(true);
    return 0;
}

static int cvi_stats(onekvm_npu_model *model, onekvm_npu_model_stats_v1 *stats)
{
    if (!model || !stats || stats->struct_size < sizeof(*stats))
        return -EINVAL;
    // Input and output tensors only; weights and activations are not exposed.
    stats->device_memory_bytes = model->device_bytes;
    stats->last_run_ns = model->last_ns;
    stats->runs = model->runs;
    return 0;
}

static const onekvm_npu_backend_v1 backend = {
    sizeof(onekvm_npu_backend_v1), ONEKVM_NPU_BACKEND_ABI_V1,
    cvi_info, cvi_open, cvi_close, cvi_load, cvi_unload,
    cvi_io_count, cvi_io_desc, cvi_run, cvi_cancel, cvi_stats,
};

extern "C" ONEKVM_NPU_EXPORT const onekvm_npu_backend_v1 *
onekvm_npu_backend_query(uint32_t abi_version)
{
    return abi_version == ONEKVM_NPU_BACKEND_ABI_V1 ? &backend : nullptr;
}
