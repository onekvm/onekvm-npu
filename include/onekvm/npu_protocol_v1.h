/* SPDX-License-Identifier: MIT */
#ifndef ONEKVM_NPU_PROTOCOL_V1_H
#define ONEKVM_NPU_PROTOCOL_V1_H

/*
 * onekvm-npud socket protocol v1 (Unix stream socket, host byte order).
 *
 * Each request is a header, input_count uint64 sizes, then the input bytes
 * back to back. Each response is a header, then for every tensor a
 * onekvm_npu_tensor_desc_v1, then the output bytes back to back. A connection
 * may carry several requests; they are served one at a time per daemon.
 * Closing the connection while a request runs cancels it.
 *
 * Models are found by id in the daemon's model directories, or supplied by
 * the caller: LOAD sends no inputs and passes one open model file
 * (SCM_RIGHTS, attached to the request header). The daemon reads the file
 * and answers like DESCRIBE; `model` then names it for later requests on the
 * same connection, ahead of the model directories.
 */
#include <stdint.h>

#include "npu_backend_v1.h"

#define ONEKVM_NPU_PROTO_MAGIC 0x55504e4fu /* "ONPU" */
#define ONEKVM_NPU_PROTO_VERSION 1u
#define ONEKVM_NPU_SOCKET_PATH "/run/onekvm-npu.sock"
#define ONEKVM_NPU_MAX_TENSORS 16
#define ONEKVM_NPU_MAX_PAYLOAD (64ull << 20)

enum onekvm_npu_op_v1 {
    ONEKVM_NPU_OP_INFO = 1,     /* response: tensor_count 0, then backend info */
    ONEKVM_NPU_OP_DESCRIBE = 2, /* response: input descs, then output descs */
    ONEKVM_NPU_OP_RUN = 3,      /* response: output descs, then output data */
    ONEKVM_NPU_OP_LOAD = 4,     /* model file descriptor; response as DESCRIBE */
};

struct onekvm_npu_request_v1 {
    uint32_t magic;
    uint32_t version;
    uint32_t op;
    uint32_t input_count;
    char model[ONEKVM_NPU_NAME_MAX]; /* [a-z0-9_-], NUL terminated */
    uint32_t timeout_ms;             /* 0 = daemon default */
    uint32_t reserved;
};

struct onekvm_npu_response_v1 {
    uint32_t magic;
    int32_t status;       /* 0 or negative errno */
    uint32_t input_count; /* DESCRIBE only */
    uint32_t output_count;
    uint64_t run_ns;      /* RUN: backend time */
    uint64_t load_ns;     /* RUN/DESCRIBE: model load time if loaded now */
};

#endif
