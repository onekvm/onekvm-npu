// SPDX-License-Identifier: MIT
// CPU backend: ONNX Runtime (C API). Reference outputs and devices without
// an accelerator. Options: "threads=N" (intra-op threads, default 1).
#include <onekvm/npu_backend_v1.h>
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

static const OrtApi *ort()
{
    static const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    return api;
}

// Release an OrtStatus and report whether it was an error.
static bool failed(OrtStatus *status)
{
    if (!status)
        return false;
    std::fprintf(stderr, "onekvm-npu cpu: %s\n", ort()->GetErrorMessage(status));
    ort()->ReleaseStatus(status);
    return true;
}

static uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

struct onekvm_npu_device {
    OrtEnv *env = nullptr;
    int threads = 1;
};

struct Tensor {
    std::string name;
    ONNXTensorElementDataType ort_type;
    onekvm_npu_tensor_desc_v1 desc;
};

struct onekvm_npu_model {
    OrtSession *session = nullptr;
    OrtRunOptions *run_options = nullptr;
    std::vector<Tensor> inputs, outputs;
    uint64_t size = 0;
    uint64_t runs = 0, last_ns = 0;
    std::atomic<bool> cancelled{false};
};

static uint32_t dtype_of(ONNXTensorElementDataType t)
{
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return ONEKVM_NPU_DTYPE_F32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return ONEKVM_NPU_DTYPE_F16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return ONEKVM_NPU_DTYPE_BF16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return ONEKVM_NPU_DTYPE_I8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return ONEKVM_NPU_DTYPE_U8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return ONEKVM_NPU_DTYPE_I16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return ONEKVM_NPU_DTYPE_I32;
    default: return ONEKVM_NPU_DTYPE_UNKNOWN;
    }
}

static int cpu_info(onekvm_npu_backend_info_v1 *info)
{
    if (!info || info->struct_size < sizeof(*info))
        return -EINVAL;
    std::snprintf(info->id, sizeof(info->id), "cpu");
    std::snprintf(info->runtime_version, sizeof(info->runtime_version),
                  "onnxruntime %s", OrtGetApiBase()->GetVersionString());
    std::snprintf(info->model_format, sizeof(info->model_format), "onnx");
    info->features = ONEKVM_NPU_FEATURE_CANCEL;
    return 0;
}

static int cpu_open(const char *options, onekvm_npu_device **device)
{
    if (!device || !ort())
        return -EINVAL;
    auto *d = new (std::nothrow) onekvm_npu_device;
    if (!d)
        return -ENOMEM;
    if (options) {
        const char *t = std::strstr(options, "threads=");
        if (t)
            d->threads = std::max(1, std::atoi(t + 8));
    }
    if (failed(ort()->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "onekvm-npu", &d->env))) {
        delete d;
        return -EIO;
    }
    *device = d;
    return 0;
}

static void cpu_close(onekvm_npu_device *device)
{
    if (!device)
        return;
    ort()->ReleaseEnv(device->env);
    delete device;
}

static int describe(OrtSession *s, bool output, size_t index, Tensor &t)
{
    OrtAllocator *alloc = nullptr;
    char *name = nullptr;
    OrtTypeInfo *type = nullptr;
    const OrtTensorTypeAndShapeInfo *shape = nullptr;
    size_t ndim = 0;
    int rc = -EINVAL;

    if (failed(ort()->GetAllocatorWithDefaultOptions(&alloc)) ||
        failed(output ? ort()->SessionGetOutputName(s, index, alloc, &name)
                      : ort()->SessionGetInputName(s, index, alloc, &name)))
        return -EIO;
    t.name = name;
    alloc->Free(alloc, name);
    if (failed(output ? ort()->SessionGetOutputTypeInfo(s, index, &type)
                      : ort()->SessionGetInputTypeInfo(s, index, &type)))
        return -EIO;
    if (failed(ort()->CastTypeInfoToTensorInfo(type, &shape)) || !shape ||
        failed(ort()->GetTensorElementType(shape, &t.ort_type)) ||
        failed(ort()->GetDimensionsCount(shape, &ndim)) || ndim == 0 ||
        ndim > ONEKVM_NPU_DIMS_MAX)
        goto out;
    {
        int64_t dims[ONEKVM_NPU_DIMS_MAX];
        if (failed(ort()->GetDimensions(shape, dims, ndim)))
            goto out;
        std::memset(&t.desc, 0, sizeof(t.desc));
        t.desc.struct_size = sizeof(t.desc);
        std::snprintf(t.desc.name, sizeof(t.desc.name), "%s", t.name.c_str());
        t.desc.dtype = dtype_of(t.ort_type);
        t.desc.ndim = uint32_t(ndim);
        uint64_t elems = 1;
        for (size_t i = 0; i < ndim; ++i) {
            // Fixed-shape models only; a symbolic batch dimension becomes 1.
            if (dims[i] <= 0) {
                if (i != 0)
                    goto out;
                dims[i] = 1;
            }
            t.desc.dims[i] = dims[i];
            elems *= uint64_t(dims[i]);
        }
        t.desc.layout = ndim == 4 ? ONEKVM_NPU_LAYOUT_NCHW : ONEKVM_NPU_LAYOUT_NONE;
        t.desc.size_bytes = elems * onekvm_npu_dtype_size(t.desc.dtype);
        rc = t.desc.dtype == ONEKVM_NPU_DTYPE_UNKNOWN ? -ENOTSUP : 0;
    }
out:
    ort()->ReleaseTypeInfo(type);
    return rc;
}

static int cpu_load(onekvm_npu_device *device, const void *data, uint64_t size,
                    onekvm_npu_model **model)
{
    if (!device || !data || !size || !model)
        return -EINVAL;
    OrtSessionOptions *opts = nullptr;
    if (failed(ort()->CreateSessionOptions(&opts)))
        return -EIO;
    if (failed(ort()->SetIntraOpNumThreads(opts, device->threads)) ||
        failed(ort()->SetInterOpNumThreads(opts, 1)) ||
        failed(ort()->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL))) {
        ort()->ReleaseSessionOptions(opts);
        return -EIO;
    }
    auto *m = new (std::nothrow) onekvm_npu_model;
    int rc = -ENOMEM;
    if (!m)
        goto out;
    rc = -EINVAL;
    if (failed(ort()->CreateSessionFromArray(device->env, data, size_t(size), opts,
                                             &m->session)) ||
        failed(ort()->CreateRunOptions(&m->run_options)))
        goto out;
    {
        size_t nin = 0, nout = 0;
        if (failed(ort()->SessionGetInputCount(m->session, &nin)) ||
            failed(ort()->SessionGetOutputCount(m->session, &nout)))
            goto out;
        m->inputs.resize(nin);
        m->outputs.resize(nout);
        for (size_t i = 0; i < nin; ++i)
            if ((rc = describe(m->session, false, i, m->inputs[i])) != 0)
                goto out;
        for (size_t i = 0; i < nout; ++i)
            if ((rc = describe(m->session, true, i, m->outputs[i])) != 0)
                goto out;
    }
    m->size = size;
    *model = m;
    m = nullptr;
    rc = 0;
out:
    if (m) {
        if (m->run_options)
            ort()->ReleaseRunOptions(m->run_options);
        if (m->session)
            ort()->ReleaseSession(m->session);
        delete m;
    }
    ort()->ReleaseSessionOptions(opts);
    return rc;
}

static void cpu_unload(onekvm_npu_model *model)
{
    if (!model)
        return;
    ort()->ReleaseRunOptions(model->run_options);
    ort()->ReleaseSession(model->session);
    delete model;
}

static int cpu_io_count(onekvm_npu_model *model, uint32_t *inputs, uint32_t *outputs)
{
    if (!model || !inputs || !outputs)
        return -EINVAL;
    *inputs = uint32_t(model->inputs.size());
    *outputs = uint32_t(model->outputs.size());
    return 0;
}

static int cpu_io_desc(onekvm_npu_model *model, int output, uint32_t index,
                       onekvm_npu_tensor_desc_v1 *desc)
{
    if (!model || !desc || desc->struct_size < sizeof(*desc))
        return -EINVAL;
    const auto &v = output ? model->outputs : model->inputs;
    if (index >= v.size())
        return -EINVAL;
    *desc = v[index].desc;
    return 0;
}

static int cpu_run(onekvm_npu_model *model, const onekvm_npu_buffer_v1 *inputs,
                   uint32_t input_count, const onekvm_npu_buffer_v1 *outputs,
                   uint32_t output_count, uint64_t deadline_ns)
{
    if (!model || !inputs || !outputs || input_count != model->inputs.size() ||
        output_count != model->outputs.size())
        return -EINVAL;
    for (uint32_t i = 0; i < input_count; ++i)
        if (!inputs[i].data || inputs[i].size != model->inputs[i].desc.size_bytes)
            return -EINVAL;
    for (uint32_t i = 0; i < output_count; ++i)
        if (!outputs[i].data || outputs[i].size != model->outputs[i].desc.size_bytes)
            return -EINVAL;
    const uint64_t start = now_ns();
    if (deadline_ns && start >= deadline_ns)
        return -ETIMEDOUT;

    OrtMemoryInfo *mem = nullptr;
    if (failed(ort()->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem)))
        return -EIO;
    std::vector<OrtValue *> in(input_count, nullptr), out(output_count, nullptr);
    std::vector<const char *> in_names(input_count), out_names(output_count);
    int rc = -EIO;
    auto wrap = [&](const Tensor &t, const onekvm_npu_buffer_v1 &b, OrtValue **v) {
        return !failed(ort()->CreateTensorWithDataAsOrtValue(
            mem, b.data, size_t(b.size), t.desc.dims, t.desc.ndim, t.ort_type, v));
    };
    for (uint32_t i = 0; i < input_count; ++i) {
        in_names[i] = model->inputs[i].name.c_str();
        if (!wrap(model->inputs[i], inputs[i], &in[i]))
            goto out;
    }
    for (uint32_t i = 0; i < output_count; ++i) {
        out_names[i] = model->outputs[i].name.c_str();
        if (!wrap(model->outputs[i], outputs[i], &out[i]))
            goto out;
    }
    {
        // ONNX Runtime has no deadline; a watcher sets terminate instead.
        std::mutex lock;
        std::condition_variable done_cv;
        bool done = false;
        std::atomic<bool> timed_out{false};
        model->cancelled.store(false);
        (void)failed(ort()->RunOptionsUnsetTerminate(model->run_options));
        std::thread watcher;
        if (deadline_ns)
            watcher = std::thread([&] {
                std::unique_lock<std::mutex> l(lock);
                const auto wait = std::chrono::nanoseconds(deadline_ns - start);
                if (!done_cv.wait_for(l, wait, [&] { return done; })) {
                    timed_out.store(true);
                    (void)failed(ort()->RunOptionsSetTerminate(model->run_options));
                }
            });
        OrtStatus *status = ort()->Run(model->session, model->run_options, in_names.data(),
                                       in.data(), input_count, out_names.data(),
                                       output_count, out.data());
        {
            std::lock_guard<std::mutex> l(lock);
            done = true;
        }
        done_cv.notify_all();
        if (watcher.joinable())
            watcher.join();
        if (status) {
            ort()->ReleaseStatus(status);
            rc = timed_out.load() ? -ETIMEDOUT
                 : model->cancelled.load() ? -ECANCELED : -EIO;
            goto out;
        }
    }
    model->runs++;
    model->last_ns = now_ns() - start;
    rc = 0;
out:
    for (auto *v : in)
        if (v)
            ort()->ReleaseValue(v);
    for (auto *v : out)
        if (v)
            ort()->ReleaseValue(v);
    ort()->ReleaseMemoryInfo(mem);
    return rc;
}

static int cpu_cancel(onekvm_npu_model *model)
{
    if (!model)
        return -EINVAL;
    model->cancelled.store(true);
    (void)failed(ort()->RunOptionsSetTerminate(model->run_options));
    return 0;
}

static int cpu_stats(onekvm_npu_model *model, onekvm_npu_model_stats_v1 *stats)
{
    if (!model || !stats || stats->struct_size < sizeof(*stats))
        return -EINVAL;
    stats->device_memory_bytes = 0; // host memory only
    stats->last_run_ns = model->last_ns;
    stats->runs = model->runs;
    return 0;
}

static const onekvm_npu_backend_v1 backend = {
    sizeof(onekvm_npu_backend_v1), ONEKVM_NPU_BACKEND_ABI_V1,
    cpu_info, cpu_open, cpu_close, cpu_load, cpu_unload,
    cpu_io_count, cpu_io_desc, cpu_run, cpu_cancel, cpu_stats,
};

extern "C" ONEKVM_NPU_EXPORT const onekvm_npu_backend_v1 *
onekvm_npu_backend_query(uint32_t abi_version)
{
    return abi_version == ONEKVM_NPU_BACKEND_ABI_V1 ? &backend : nullptr;
}
