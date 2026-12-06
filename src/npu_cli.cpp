// SPDX-License-Identifier: MIT
// onekvm-npu: command-line client of onekvm-npud.
//
//   onekvm-npu [--socket PATH] info
//   onekvm-npu [--socket PATH] describe MODEL
//   onekvm-npu [--socket PATH] load FILE
//   onekvm-npu [--socket PATH] run MODEL [-o PREFIX] INPUT.bin...
//
// MODEL is a model id, or a model file (a path with '/') passed to the daemon.
//
// run writes PREFIX<i>.bin per output (default "out") and prints timings.
// load passes the model file itself to the daemon and describes it.
#include <onekvm/npu_protocol_v1.h>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static bool read_all(int fd, void *buf, size_t len)
{
    auto *p = static_cast<char *>(buf);
    while (len) {
        const ssize_t n = read(fd, p, len);
        if (n <= 0)
            return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

static bool write_all(int fd, const void *buf, size_t len)
{
    auto *p = static_cast<const char *>(buf);
    while (len) {
        const ssize_t n = write(fd, p, len);
        if (n <= 0)
            return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

static void print_desc(const char *side, uint32_t i, const onekvm_npu_tensor_desc_v1 &d)
{
    std::printf("%s[%u] %s dtype %u dims", side, i, d.name, d.dtype);
    for (uint32_t k = 0; k < d.ndim && k < ONEKVM_NPU_DIMS_MAX; ++k)
        std::printf(" %lld", static_cast<long long>(d.dims[k]));
    std::printf(" bytes %llu\n", static_cast<unsigned long long>(d.size_bytes));
}

// Sends header with an open file attached (LOAD).
static bool send_with_file(int fd, const onekvm_npu_request_v1 &q, int file)
{
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
    iovec iov{const_cast<onekvm_npu_request_v1 *>(&q), sizeof(q)};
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
    const ssize_t n = sendmsg(fd, &m, MSG_NOSIGNAL);
    return n > 0 && write_all(fd, reinterpret_cast<const char *>(&q) + n, sizeof(q) - size_t(n));
}

int main(int argc, char **argv)
{
    std::string path = ONEKVM_NPU_SOCKET_PATH, prefix = "out";
    int a = 1;
    if (a + 1 < argc && std::strcmp(argv[a], "--socket") == 0) {
        path = argv[a + 1];
        a += 2;
    }
    if (a >= argc) {
        std::fprintf(stderr, "usage: %s [--socket PATH] info|describe MODEL|load FILE|run MODEL [-o PREFIX] IN...\n", argv[0]);
        return 2;
    }
    const std::string cmd = argv[a++];
    onekvm_npu_request_v1 q{};
    q.magic = ONEKVM_NPU_PROTO_MAGIC;
    q.version = ONEKVM_NPU_PROTO_VERSION;
    std::vector<std::vector<char>> inputs;
    int file = -1, model_arg = 0;
    if (cmd == "info") {
        q.op = ONEKVM_NPU_OP_INFO;
    } else if (cmd == "load" && a + 1 == argc) {
        q.op = ONEKVM_NPU_OP_LOAD;
        std::snprintf(q.model, sizeof(q.model), "file");
        file = open(argv[a], O_RDONLY | O_CLOEXEC);
        if (file < 0) {
            std::fprintf(stderr, "cannot read %s\n", argv[a]);
            return 2;
        }
    } else if ((cmd == "describe" || cmd == "run") && a < argc) {
        q.op = cmd == "run" ? ONEKVM_NPU_OP_RUN : ONEKVM_NPU_OP_DESCRIBE;
        model_arg = a;
        std::snprintf(q.model, sizeof(q.model), "%s", argv[a++]);
        for (; a < argc; ++a) {
            if (std::strcmp(argv[a], "-o") == 0 && a + 1 < argc) {
                prefix = argv[++a];
                continue;
            }
            std::ifstream f(argv[a], std::ios::binary);
            if (!f) {
                std::fprintf(stderr, "cannot read %s\n", argv[a]);
                return 2;
            }
            inputs.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
    } else {
        std::fprintf(stderr, "unknown command\n");
        return 2;
    }
    q.input_count = uint32_t(inputs.size());

    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path.c_str());
    if (fd < 0 || connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("connect");
        return 1;
    }
    bool ok;
    if (q.op == ONEKVM_NPU_OP_RUN && std::strchr(q.model, '/')) {
        // A model file: load it on this connection first, then run it by name.
        const std::string path = argv[model_arg];
        file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        onekvm_npu_request_v1 l = q;
        l.op = ONEKVM_NPU_OP_LOAD;
        l.input_count = 0;
        std::snprintf(l.model, sizeof(l.model), "file");
        std::snprintf(q.model, sizeof(q.model), "file");
        onekvm_npu_response_v1 lr{};
        if (file < 0 || !send_with_file(fd, l, file) || !read_all(fd, &lr, sizeof(lr)) ||
            lr.magic != ONEKVM_NPU_PROTO_MAGIC) {
            std::fprintf(stderr, "cannot load %s\n", path.c_str());
            return 1;
        }
        close(file);
        file = -1;
        if (lr.status != 0) {
            std::fprintf(stderr, "load: %s\n", std::strerror(-lr.status));
            return 1;
        }
        std::vector<onekvm_npu_tensor_desc_v1> skip(lr.input_count + lr.output_count);
        if (!skip.empty() && !read_all(fd, skip.data(), skip.size() * sizeof(skip[0])))
            return 1;
        if (lr.load_ns)
            std::printf("load %.2f ms\n", lr.load_ns / 1e6);
    }
    if (file < 0) {
        ok = write_all(fd, &q, sizeof(q));
    } else {
        ok = send_with_file(fd, q, file);
        close(file);
    }
    for (const auto &in : inputs) {
        const uint64_t s = in.size();
        ok = ok && write_all(fd, &s, 8);
    }
    for (const auto &in : inputs)
        ok = ok && write_all(fd, in.data(), in.size());
    onekvm_npu_response_v1 r{};
    if (!ok || !read_all(fd, &r, sizeof(r)) || r.magic != ONEKVM_NPU_PROTO_MAGIC) {
        std::fprintf(stderr, "protocol error\n");
        return 1;
    }
    if (r.status != 0) {
        std::fprintf(stderr, "error: %s\n", std::strerror(-r.status));
        return 1;
    }
    if (q.op == ONEKVM_NPU_OP_INFO) {
        onekvm_npu_backend_info_v1 info{};
        if (!read_all(fd, &info, sizeof(info)))
            return 1;
        std::printf("backend %s\nruntime %s\nformat %s\nfeatures %#llx\n", info.id,
                    info.runtime_version, info.model_format,
                    static_cast<unsigned long long>(info.features));
        return 0;
    }
    std::vector<onekvm_npu_tensor_desc_v1> in(r.input_count), out(r.output_count);
    if ((!in.empty() && !read_all(fd, in.data(), in.size() * sizeof(in[0]))) ||
        (!out.empty() && !read_all(fd, out.data(), out.size() * sizeof(out[0]))))
        return 1;
    for (uint32_t i = 0; i < in.size(); ++i)
        print_desc("in", i, in[i]);
    for (uint32_t i = 0; i < out.size(); ++i)
        print_desc("out", i, out[i]);
    if (r.load_ns)
        std::printf("load %.2f ms\n", r.load_ns / 1e6);
    if (q.op == ONEKVM_NPU_OP_RUN) {
        for (uint32_t i = 0; i < out.size(); ++i) {
            std::vector<char> data(out[i].size_bytes);
            if (!read_all(fd, data.data(), data.size()))
                return 1;
            const std::string name = prefix + std::to_string(i) + ".bin";
            std::ofstream(name, std::ios::binary).write(data.data(), std::streamsize(data.size()));
        }
        std::printf("run %.2f ms\n", r.run_ns / 1e6);
    }
    close(fd);
    return 0;
}
