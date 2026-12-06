// SPDX-License-Identifier: MIT
// Minimal C++ client of onekvm-npud (npu_protocol_v1.h). One connection
// carries any number of requests; closing it cancels a request in progress.
#pragma once

#include <onekvm/npu_protocol_v1.h>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace onekvm::npu {

struct ModelInfo {
    std::vector<onekvm_npu_tensor_desc_v1> inputs, outputs;
    uint64_t load_ns = 0, run_ns = 0;
};

class Client {
public:
    Client() = default;
    Client(const Client &) = delete;
    Client &operator=(const Client &) = delete;
    ~Client() { close(); }

    // Returns 0 or a negative errno.
    int connect(const std::string &path = ONEKVM_NPU_SOCKET_PATH)
    {
        close();
        sockaddr_un a{};
        a.sun_family = AF_UNIX;
        if (path.size() >= sizeof(a.sun_path))
            return -ENAMETOOLONG;
        std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
        fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0)
            return -errno;
        if (::connect(fd_, reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0) {
            const int e = errno;
            close();
            return -e;
        }
        return 0;
    }

    void close()
    {
        if (fd_ >= 0)
            ::close(fd_);
        fd_ = -1;
    }

    int info(onekvm_npu_backend_info_v1 *out)
    {
        ModelInfo d;
        int rc = request(ONEKVM_NPU_OP_INFO, "", nullptr, nullptr, 0, &d);
        if (rc == 0 && !read_all(out, sizeof(*out)))
            rc = fail();
        return rc;
    }

    // Passes an open model file to the daemon; NAME then refers to it on
    // this connection. The caller keeps FILE open or closes it as it likes.
    int load(const std::string &name, int file, ModelInfo *info)
    {
        return request(ONEKVM_NPU_OP_LOAD, name, nullptr, nullptr, 0, info, 0, file);
    }

    int describe(const std::string &model, ModelInfo *info)
    {
        return request(ONEKVM_NPU_OP_DESCRIBE, model, nullptr, nullptr, 0, info);
    }

    // inputs[i] must have the model's dense input size; outputs are resized.
    int run(const std::string &model, const std::vector<const void *> &inputs,
            const std::vector<uint64_t> &sizes, std::vector<std::vector<char>> *outputs,
            uint64_t *run_ns = nullptr, uint32_t timeout_ms = 0)
    {
        if (inputs.size() != sizes.size())
            return -EINVAL;
        ModelInfo d;
        const int rc = request(ONEKVM_NPU_OP_RUN, model, inputs.data(), sizes.data(),
                               uint32_t(inputs.size()), &d, timeout_ms);
        if (rc != 0)
            return rc;
        outputs->resize(d.outputs.size());
        for (size_t i = 0; i < d.outputs.size(); ++i) {
            (*outputs)[i].resize(d.outputs[i].size_bytes);
            if (!read_all((*outputs)[i].data(), (*outputs)[i].size()))
                return fail();
        }
        if (run_ns)
            *run_ns = d.run_ns;
        return 0;
    }

private:
    int fd_ = -1;

    int fail()
    {
        close();
        return -EPROTO;
    }

    bool read_all(void *buf, size_t len)
    {
        auto *p = static_cast<char *>(buf);
        while (len) {
            const ssize_t n = ::read(fd_, p, len);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                return false;
            p += n;
            len -= size_t(n);
        }
        return true;
    }

    bool write_all(const void *buf, size_t len)
    {
        auto *p = static_cast<const char *>(buf);
        while (len) {
            const ssize_t n = ::send(fd_, p, len, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                return false;
            p += n;
            len -= size_t(n);
        }
        return true;
    }

    // Sends BUF with FILE attached to its first byte.
    bool send_with_file(const void *buf, size_t len, int file)
    {
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
        iovec iov{const_cast<void *>(buf), len};
        msghdr m{};
        m.msg_iov = &iov;
        m.msg_iovlen = 1;
        m.msg_control = control;
        m.msg_controllen = sizeof(control);
        cmsghdr *c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &file, sizeof(int));
        ssize_t n;
        do
            n = ::sendmsg(fd_, &m, MSG_NOSIGNAL);
        while (n < 0 && errno == EINTR);
        if (n <= 0)
            return false;
        return size_t(n) == len || write_all(static_cast<const char *>(buf) + n, len - size_t(n));
    }

    int request(uint32_t op, const std::string &model, const void *const *inputs,
                const uint64_t *sizes, uint32_t count, ModelInfo *info,
                uint32_t timeout_ms = 0, int file = -1)
    {
        if (fd_ < 0)
            return -ENOTCONN;
        if (model.size() >= ONEKVM_NPU_NAME_MAX || count > ONEKVM_NPU_MAX_TENSORS)
            return -EINVAL;
        onekvm_npu_request_v1 q{};
        q.magic = ONEKVM_NPU_PROTO_MAGIC;
        q.version = ONEKVM_NPU_PROTO_VERSION;
        q.op = op;
        q.input_count = count;
        q.timeout_ms = timeout_ms;
        std::memcpy(q.model, model.c_str(), model.size() + 1);
        bool ok = file < 0 ? write_all(&q, sizeof(q)) : send_with_file(&q, sizeof(q), file);
        for (uint32_t i = 0; ok && i < count; ++i)
            ok = write_all(&sizes[i], sizeof(sizes[i]));
        for (uint32_t i = 0; ok && i < count; ++i)
            ok = write_all(inputs[i], sizes[i]);
        onekvm_npu_response_v1 r{};
        if (!ok || !read_all(&r, sizeof(r)) || r.magic != ONEKVM_NPU_PROTO_MAGIC)
            return fail();
        // Descriptors follow the header even when the request failed.
        const int rc = read_descs(r, info);
        return rc != 0 ? rc : r.status;
    }

    int read_descs(const onekvm_npu_response_v1 &r, ModelInfo *info)
    {
        if (r.input_count > ONEKVM_NPU_MAX_TENSORS || r.output_count > ONEKVM_NPU_MAX_TENSORS)
            return fail();
        info->inputs.resize(r.input_count);
        info->outputs.resize(r.output_count);
        info->load_ns = r.load_ns;
        info->run_ns = r.run_ns;
        if ((r.input_count &&
             !read_all(info->inputs.data(), r.input_count * sizeof(info->inputs[0]))) ||
            (r.output_count &&
             !read_all(info->outputs.data(), r.output_count * sizeof(info->outputs[0]))))
            return fail();
        return 0;
    }
};

} // namespace onekvm::npu
