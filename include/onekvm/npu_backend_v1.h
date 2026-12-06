/* SPDX-License-Identifier: MIT */
#ifndef ONEKVM_NPU_BACKEND_V1_H
#define ONEKVM_NPU_BACKEND_V1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * OneKVM NPU backend ABI v1.
 *
 * A backend is a shared library that wraps one vendor runtime (Sophgo
 * cviruntime, Axera ax_engine, Rockchip RKNN, ONNX Runtime on the CPU...).
 * It only loads and executes models; pre- and post-processing live in the
 * onekvm-npu task layer so every backend is fed and read the same way.
 *
 * Rules:
 *  - Plain C. Structures carry struct_size and only ever grow at the end;
 *    readers must check struct_size before touching a field added later.
 *  - Functions return 0 or a negative errno value. They never abort the
 *    process on bad input.
 *  - One device handle may hold several models. Calls on one model are not
 *    concurrent, except cancel(), which may come from any thread.
 */
#define ONEKVM_NPU_BACKEND_ABI_V1 1u
#define ONEKVM_NPU_BACKEND_QUERY_SYMBOL "onekvm_npu_backend_query"

#if defined(__GNUC__)
#define ONEKVM_NPU_EXPORT __attribute__((visibility("default")))
#else
#define ONEKVM_NPU_EXPORT
#endif

#define ONEKVM_NPU_NAME_MAX 64
#define ONEKVM_NPU_DIMS_MAX 8

enum onekvm_npu_dtype_v1 {
    ONEKVM_NPU_DTYPE_UNKNOWN = 0,
    ONEKVM_NPU_DTYPE_F32 = 1,
    ONEKVM_NPU_DTYPE_F16 = 2,
    ONEKVM_NPU_DTYPE_BF16 = 3,
    ONEKVM_NPU_DTYPE_I8 = 4,
    ONEKVM_NPU_DTYPE_U8 = 5,
    ONEKVM_NPU_DTYPE_I16 = 6,
    ONEKVM_NPU_DTYPE_I32 = 7,
};

#define ONEKVM_NPU_DTYPE_MASK(t) (1ull << (t))

/* Element layout of a 4-D image tensor; other tensors use NONE. */
enum onekvm_npu_layout_v1 {
    ONEKVM_NPU_LAYOUT_NONE = 0,
    ONEKVM_NPU_LAYOUT_NCHW = 1,
    ONEKVM_NPU_LAYOUT_NHWC = 2,
    /* U8 camera frame for models with fused preprocessing: dims stay
     * {1, 3, H, W}; data is the H x W luma plane followed by H/2 x W
     * interleaved chroma (NV21: V first, NV12: U first), no row padding.
     * size_bytes = W * H * 3 / 2. The model converts and normalizes. */
    ONEKVM_NPU_LAYOUT_NV21 = 3,
    ONEKVM_NPU_LAYOUT_NV12 = 4,
};

/* Backend features. */
#define ONEKVM_NPU_FEATURE_CANCEL      (1ull << 0) /* cancel() stops a run */
#define ONEKVM_NPU_FEATURE_ACCELERATOR (1ull << 1) /* not a CPU fallback */

struct onekvm_npu_backend_info_v1 {
    uint32_t struct_size;
    char id[ONEKVM_NPU_NAME_MAX];              /* "cvi", "cpu", ... */
    char runtime_version[ONEKVM_NPU_NAME_MAX]; /* vendor runtime, "" unknown */
    char model_format[ONEKVM_NPU_NAME_MAX];    /* file suffix: "cvimodel", "onnx" */
    uint64_t features;
};

struct onekvm_npu_tensor_desc_v1 {
    uint32_t struct_size;
    char name[ONEKVM_NPU_NAME_MAX];
    uint32_t dtype;   /* enum onekvm_npu_dtype_v1 */
    uint32_t layout;  /* enum onekvm_npu_layout_v1 */
    uint32_t ndim;
    int64_t dims[ONEKVM_NPU_DIMS_MAX];
    uint64_t size_bytes;
    /* Quantized tensors: real = (q - zero_point) * scale. scale 0 = none. */
    float scale;
    int32_t zero_point;
};

/* Host memory handed to run(); size must equal the tensor's size_bytes. */
struct onekvm_npu_buffer_v1 {
    uint32_t struct_size;
    void *data;
    uint64_t size;
};

struct onekvm_npu_model_stats_v1 {
    uint32_t struct_size;
    uint64_t device_memory_bytes; /* resident weights + activations */
    uint64_t last_run_ns;
    uint64_t runs;
};

typedef struct onekvm_npu_device onekvm_npu_device;
typedef struct onekvm_npu_model onekvm_npu_model;

struct onekvm_npu_backend_v1 {
    uint32_t struct_size;
    uint32_t abi_version;

    int (*info)(struct onekvm_npu_backend_info_v1 *info);

    /* options: backend-specific "key=value;..." string, may be NULL. */
    int (*open)(const char *options, onekvm_npu_device **device);
    void (*close)(onekvm_npu_device *device);

    /* The backend copies what it needs; data may be freed after return. */
    int (*load)(onekvm_npu_device *device, const void *data, uint64_t size,
                onekvm_npu_model **model);
    void (*unload)(onekvm_npu_model *model);

    int (*io_count)(onekvm_npu_model *model, uint32_t *inputs,
                    uint32_t *outputs);
    int (*io_desc)(onekvm_npu_model *model, int output, uint32_t index,
                   struct onekvm_npu_tensor_desc_v1 *desc);

    /* deadline_ns: CLOCK_MONOTONIC; 0 = none. -ETIMEDOUT when exceeded,
       -ECANCELED after cancel(). Outputs are written only on success. */
    int (*run)(onekvm_npu_model *model,
               const struct onekvm_npu_buffer_v1 *inputs, uint32_t input_count,
               const struct onekvm_npu_buffer_v1 *outputs, uint32_t output_count,
               uint64_t deadline_ns);
    int (*cancel)(onekvm_npu_model *model);

    int (*stats)(onekvm_npu_model *model, struct onekvm_npu_model_stats_v1 *stats);
};

typedef const struct onekvm_npu_backend_v1 *(*onekvm_npu_backend_query_fn)(
    uint32_t abi_version);

ONEKVM_NPU_EXPORT const struct onekvm_npu_backend_v1 *
onekvm_npu_backend_query(uint32_t abi_version);

static inline uint64_t onekvm_npu_dtype_size(uint32_t dtype)
{
    switch (dtype) {
    case ONEKVM_NPU_DTYPE_F32:
    case ONEKVM_NPU_DTYPE_I32: return 4;
    case ONEKVM_NPU_DTYPE_F16:
    case ONEKVM_NPU_DTYPE_BF16:
    case ONEKVM_NPU_DTYPE_I16: return 2;
    case ONEKVM_NPU_DTYPE_I8:
    case ONEKVM_NPU_DTYPE_U8: return 1;
    default: return 0;
    }
}

#ifdef __cplusplus
}
#endif

#endif
