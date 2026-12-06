// SPDX-License-Identifier: MIT
// onekvm-npud: NPU inference daemon, started on demand by onekvm-npu.socket.
//
//   onekvm-npud [--backend-dir DIR] [--backend FILE.so] [--models DIR]
//               [--user-models DIR] [--idle SECONDS] [--timeout MS]
//               [--listen PATH] [--options STR]
//
// Picks one backend (an accelerator that opens, else the CPU backend), loads
// models lazily from <dir>/<id>/model.<format>, or from a file the caller
// passes (ONEKVM_NPU_OP_LOAD), and keeps them until it exits after IDLE
// seconds without a connection. When the accelerator runs out of memory for
// a model, the least recently used other models are unloaded and reload on
// their next run. Uploaded models (USER-MODELS,
// default /data/onekvm/npu-models, writable by extensions with the
// npu-models permission) take precedence over installed ones (MODELS); they
// are opened without following symlinks and must be regular files.
#include <onekvm/npu_backend_v1.h>
#include <onekvm/npu_protocol_v1.h>

#include <dirent.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Options {
    std::string backend_dir = "/usr/lib/onekvm-npu/backends";
    std::string backend;
    std::string models = "/usr/share/onekvm-npu/models";
    std::string user_models = "/data/onekvm/npu-models";
    std::string listen;
    std::string backend_options;
    int idle_s = 30;
    uint32_t timeout_ms = 30000;
};

struct Model {
    onekvm_npu_model *handle = nullptr;  // nullptr: unloaded to make room, reloads on use
    std::vector<onekvm_npu_tensor_desc_v1> in, out;
    std::string id;   // installed or uploaded model, reread by id
    int file = -1;    // caller's model file (own descriptor), reread from it
    uint64_t used_ns = 0;
};

const onekvm_npu_backend_v1 *g_backend;
onekvm_npu_device *g_device;
onekvm_npu_backend_info_v1 g_info{};
std::map<std::string, Model> g_models;
// Connections are served on their own threads. Models and the backend are
// used under this lock; socket I/O is not, so one client's transfer overlaps
// another's run.
std::mutex g_lock;
std::atomic<int> g_connections{0};
constexpr int kMaxConnections = 16;

uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

bool read_all(int fd, void *buf, size_t len)
{
    auto *p = static_cast<char *>(buf);
    while (len) {
        const ssize_t n = read(fd, p, len);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return false;
        }
        p += n;
        len -= size_t(n);
    }
    return true;
}

bool write_all(int fd, const void *buf, size_t len)
{
    auto *p = static_cast<const char *>(buf);
    while (len) {
        const ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return false;
        }
        p += n;
        len -= size_t(n);
    }
    return true;
}

// Try one backend library; keep it if it opens.
bool try_backend(const std::string &path, const std::string &options)
{
    void *lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "onekvm-npud: %s\n", dlerror());
        return false;
    }
    auto query = reinterpret_cast<onekvm_npu_backend_query_fn>(
        dlsym(lib, ONEKVM_NPU_BACKEND_QUERY_SYMBOL));
    const onekvm_npu_backend_v1 *b = query ? query(ONEKVM_NPU_BACKEND_ABI_V1) : nullptr;
    onekvm_npu_backend_info_v1 info{};
    info.struct_size = sizeof(info);
    onekvm_npu_device *dev = nullptr;
    if (!b || b->struct_size < sizeof(*b) || b->info(&info) != 0 ||
        b->open(options.empty() ? nullptr : options.c_str(), &dev) != 0) {
        std::fprintf(stderr, "onekvm-npud: backend %s unusable\n", path.c_str());
        dlclose(lib);
        return false;
    }
    g_backend = b;
    g_device = dev;
    g_info = info;
    return true;
}

bool pick_backend(const Options &o)
{
    if (!o.backend.empty())
        return try_backend(o.backend, o.backend_options);
    std::vector<std::string> accel, cpu;
    if (DIR *d = opendir(o.backend_dir.c_str())) {
        while (dirent *e = readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() > 3 && name.compare(name.size() - 3, 3, ".so") == 0)
                (name.find("cpu") != std::string::npos ? cpu : accel)
                    .push_back(o.backend_dir + "/" + name);
        }
        closedir(d);
    }
    std::sort(accel.begin(), accel.end());
    std::sort(cpu.begin(), cpu.end());
    for (const auto &p : accel)
        if (try_backend(p, o.backend_options))
            return true;
    for (const auto &p : cpu)
        if (try_backend(p, o.backend_options))
            return true;
    return false;
}

bool valid_id(const char *id)
{
    const size_t n = strnlen(id, ONEKVM_NPU_NAME_MAX);
    if (n == 0 || n == ONEKVM_NPU_NAME_MAX)
        return false;
    for (size_t i = 0; i < n; ++i) {
        const char c = id[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_'))
            return false;
    }
    return true;
}

constexpr off_t kMaxModelBytes = off_t(256) << 20;

// A model file's bytes for one load: the file mapped privately (pages a
// backend writes to are copied), so loading adds no copy to the daemon's memory (on small devices that copy pushed the
// system into swap while it allocated accelerator memory), or read when it
// cannot be mapped. A caller truncating its file during the load makes the
// daemon fail with SIGBUS; the socket starts it again on the next request.
class Blob {
public:
    Blob() = default;
    Blob(const Blob &) = delete;
    Blob &operator=(const Blob &) = delete;
    ~Blob()
    {
        if (map_)
            munmap(map_, size_);
    }
    const void *data() const { return map_ ? map_ : buf_.data(); }
    size_t size() const { return size_; }

    // A regular file of at most kMaxModelBytes.
    int read(int fd)
    {
        struct stat st {};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
            return -EINVAL;
        if (st.st_size <= 0 || st.st_size > kMaxModelBytes)
            return -EFBIG;
        size_ = size_t(st.st_size);
        void *p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (p != MAP_FAILED) {
            map_ = p;
            madvise(map_, size_, MADV_SEQUENTIAL);
            return 0;
        }
        buf_.resize(size_);
        size_t got = 0;
        while (got < size_) {
            const ssize_t n = pread(fd, buf_.data() + got, size_ - got, off_t(got));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                return -EIO;
            got += size_t(n);
        }
        return 0;
    }

private:
    void *map_ = nullptr;
    size_t size_ = 0;
    std::vector<char> buf_;
};

// Reads DIR/<id>/model.<format> without following symlinks below DIR.
int read_model(const std::string &dir, const std::string &id, Blob *blob)
{
    const int base = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (base < 0)
        return -ENOENT;
    const int sub = openat(base, id.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    close(base);
    if (sub < 0)
        return -ENOENT;
    const std::string name = "model." + std::string(g_info.model_format);
    const int fd = openat(sub, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    close(sub);
    if (fd < 0)
        return -ENOENT;
    const int rc = blob->read(fd);
    close(fd);
    return rc;
}

// Loads BLOB into the backend for the model cached as KEY. When the
// accelerator is out of memory, unloads the least recently used other model
// (it reloads on its next run) and tries again.
int backend_load(const std::string &key, const Blob &blob, onekvm_npu_model **handle)
{
    for (;;) {
        onekvm_npu_model *h = nullptr;
        const int rc = g_backend->load(g_device, blob.data(), blob.size(), &h);
        if (rc == 0)
            *handle = h;
        if (rc != -ENOMEM)
            return rc;
        auto victim = g_models.end();
        for (auto it = g_models.begin(); it != g_models.end(); ++it)
            if (it->first != key && it->second.handle &&
                (victim == g_models.end() || it->second.used_ns < victim->second.used_ns))
                victim = it;
        if (victim == g_models.end())
            return rc;
        g_backend->unload(victim->second.handle);
        victim->second.handle = nullptr;
        std::fprintf(stderr, "onekvm-npud: unloaded %s to make room\n", victim->first.c_str());
    }
}

// Loads BLOB as M's backend model and reads its tensor descriptors.
int load_into(const std::string &key, const Blob &blob, Model &m, uint64_t *load_ns)
{
    const uint64_t t0 = now_ns();
    onekvm_npu_model *h = nullptr;
    int rc = backend_load(key, blob, &h);
    if (rc != 0)
        return rc;
    *load_ns = now_ns() - t0;
    uint32_t nin = 0, nout = 0;
    rc = g_backend->io_count(h, &nin, &nout);
    if (rc == 0 && (nin > ONEKVM_NPU_MAX_TENSORS || nout > ONEKVM_NPU_MAX_TENSORS))
        rc = -E2BIG;
    std::vector<onekvm_npu_tensor_desc_v1> in(rc == 0 ? nin : 0), out(rc == 0 ? nout : 0);
    for (uint32_t side = 0; rc == 0 && side < 2; ++side) {
        auto &v = side ? out : in;
        for (uint32_t i = 0; rc == 0 && i < v.size(); ++i) {
            v[i].struct_size = sizeof(v[i]);
            rc = g_backend->io_desc(h, int(side), i, &v[i]);
        }
    }
    if (rc != 0) {
        g_backend->unload(h);
        return rc;
    }
    m.handle = h;
    m.in = std::move(in);
    m.out = std::move(out);
    m.used_ns = now_ns();
    std::fprintf(stderr, "onekvm-npud: loaded %s (%.1f ms)\n", key.c_str(), *load_ns / 1e6);
    return 0;
}

// Reads DIR/<id>/model.<format>, uploaded models first.
int read_model_by_id(const Options &o, const std::string &id, Blob *blob)
{
    const int rc = read_model(o.user_models, id, blob);
    return rc == -ENOENT ? read_model(o.models, id, blob) : rc;
}

int get_model(const Options &o, const std::string &id, Model **out, uint64_t *load_ns)
{
    auto it = g_models.find(id);
    if (it != g_models.end()) {
        *out = &it->second;
        return 0;
    }
    Blob blob;
    Model m;
    m.id = id;
    int rc = read_model_by_id(o, id, &blob);
    if (rc == 0)
        rc = load_into(id, blob, m, load_ns);
    if (rc != 0)
        return rc;
    *out = &g_models.emplace(id, std::move(m)).first->second;
    return 0;
}

// Loads M (cached as KEY) again if it was unloaded to make room.
int ensure_loaded(const Options &o, const std::string &key, Model &m, uint64_t *load_ns)
{
    m.used_ns = now_ns();
    if (m.handle)
        return 0;
    Blob blob;
    const int rc = m.file >= 0 ? blob.read(m.file) : read_model_by_id(o, m.id, &blob);
    return rc != 0 ? rc : load_into(key, blob, m, load_ns);
}

// Callers' model files stay loaded while the daemon runs, keyed by file
// identity so that every connection passing the same file shares one copy.
constexpr size_t kMaxFileModels = 16;

int get_file_model(int file, std::string *key, Model **out, uint64_t *load_ns)
{
    struct stat st {};
    if (fstat(file, &st) != 0 || !S_ISREG(st.st_mode))
        return -EINVAL;
    *key = "file:" + std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino) + ":" +
           std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." +
           std::to_string(st.st_mtim.tv_nsec) + ":" + std::to_string(st.st_ctim.tv_sec) + "." +
           std::to_string(st.st_ctim.tv_nsec);
    auto it = g_models.find(*key);
    if (it != g_models.end()) {
        *out = &it->second;
        return 0;
    }
    const size_t files = size_t(std::count_if(g_models.begin(), g_models.end(), [](const auto &kv) {
        return kv.first.compare(0, 5, "file:") == 0;
    }));
    if (files >= kMaxFileModels)
        return -ENOSPC;
    Blob blob;
    int rc = blob.read(file);
    if (rc != 0)
        return rc;
    // The model keeps its own descriptor to reload the file later.
    Model m;
    m.file = fcntl(file, F_DUPFD_CLOEXEC, 0);
    if (m.file < 0)
        return -errno;
    rc = load_into(*key, blob, m, load_ns);
    if (rc != 0) {
        close(m.file);
        return rc;
    }
    *out = &g_models.emplace(*key, std::move(m)).first->second;
    return 0;
}

// Reads a request header and the descriptor passed with it, if any.
bool read_header(int fd, onekvm_npu_request_v1 *q, int *passed)
{
    auto *p = reinterpret_cast<char *>(q);
    size_t len = sizeof(*q);
    while (len) {
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int) * 4)];
        iovec iov{p, len};
        msghdr m{};
        m.msg_iov = &iov;
        m.msg_iovlen = 1;
        m.msg_control = control;
        m.msg_controllen = sizeof(control);
        const ssize_t n = recvmsg(fd, &m, MSG_CMSG_CLOEXEC);
        if (n < 0 && errno == EINTR)
            continue;
        for (cmsghdr *c = CMSG_FIRSTHDR(&m); n > 0 && c; c = CMSG_NXTHDR(&m, c)) {
            if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS)
                continue;
            const size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
            for (size_t i = 0; i < count; ++i) {
                int f;
                std::memcpy(&f, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
                if (*passed < 0)
                    *passed = f;
                else
                    close(f);
            }
        }
        if (n <= 0)
            return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

bool reply(int fd, int status, const std::vector<onekvm_npu_tensor_desc_v1> *in,
           const std::vector<onekvm_npu_tensor_desc_v1> *out,
           const std::vector<std::vector<char>> *data, uint64_t run_ns, uint64_t load_ns)
{
    onekvm_npu_response_v1 r{};
    r.magic = ONEKVM_NPU_PROTO_MAGIC;
    r.status = status;
    r.input_count = in ? uint32_t(in->size()) : 0;
    r.output_count = out ? uint32_t(out->size()) : 0;
    r.run_ns = run_ns;
    r.load_ns = load_ns;
    if (!write_all(fd, &r, sizeof(r)))
        return false;
    for (auto *v : {in, out})
        if (v && !v->empty() && !write_all(fd, v->data(), v->size() * sizeof((*v)[0])))
            return false;
    if (data)
        for (const auto &d : *data)
            if (!write_all(fd, d.data(), d.size()))
                return false;
    return true;
}

// Serve requests on one connection until it closes. Returns false on a
// protocol error (the connection is dropped).
bool serve(const Options &o, int fd)
{
    std::map<std::string, std::string> loaded; // name on this connection -> key
    for (;;) {
        onekvm_npu_request_v1 q{};
        int file = -1;
        const bool got = read_header(fd, &q, &file);
        struct Closer {
            int fd;
            ~Closer()
            {
                if (fd >= 0)
                    close(fd);
            }
        } closer{file};
        if (!got)
            return true;
        if (q.magic != ONEKVM_NPU_PROTO_MAGIC || q.version != ONEKVM_NPU_PROTO_VERSION ||
            q.input_count > ONEKVM_NPU_MAX_TENSORS)
            return false;
        std::vector<uint64_t> sizes(q.input_count);
        if (q.input_count && !read_all(fd, sizes.data(), sizes.size() * 8))
            return false;
        uint64_t total = 0;
        for (uint64_t s : sizes)
            total += s;
        if (total > ONEKVM_NPU_MAX_PAYLOAD)
            return false;
        std::vector<std::vector<char>> inputs(q.input_count);
        for (uint32_t i = 0; i < q.input_count; ++i) {
            inputs[i].resize(sizes[i]);
            if (sizes[i] && !read_all(fd, inputs[i].data(), sizes[i]))
                return false;
        }

        if (q.op == ONEKVM_NPU_OP_INFO) {
            if (!reply(fd, 0, nullptr, nullptr, nullptr, 0, 0) ||
                !write_all(fd, &g_info, sizeof(g_info)))
                return false;
            continue;
        }
        q.model[ONEKVM_NPU_NAME_MAX - 1] = '\0';
        const bool load = q.op == ONEKVM_NPU_OP_LOAD;
        if ((q.op != ONEKVM_NPU_OP_DESCRIBE && q.op != ONEKVM_NPU_OP_RUN && !load) ||
            !valid_id(q.model) || (load && (file < 0 || q.input_count))) {
            if (!reply(fd, -EINVAL, nullptr, nullptr, nullptr, 0, 0))
                return false;
            continue;
        }
        std::unique_lock<std::mutex> lock(g_lock);
        Model *m = nullptr;
        uint64_t load_ns = 0;
        std::string key;
        int rc;
        if (load) {
            rc = get_file_model(file, &key, &m, &load_ns);
            if (rc == 0)
                loaded[q.model] = key;
        } else if (auto it = loaded.find(q.model); it != loaded.end()) {
            key = it->second;
            const auto found = g_models.find(key);
            m = found == g_models.end() ? nullptr : &found->second;
            rc = m ? 0 : -ENOENT;
        } else {
            key = q.model;
            rc = get_model(o, key, &m, &load_ns);
        }
        if (rc == 0) {
            if (q.op == ONEKVM_NPU_OP_RUN)
                rc = ensure_loaded(o, key, *m, &load_ns);
            else
                m->used_ns = now_ns();
        }
        if (rc != 0) {
            lock.unlock();
            if (!reply(fd, rc, nullptr, nullptr, nullptr, 0, 0))
                return false;
            continue;
        }
        const std::vector<onekvm_npu_tensor_desc_v1> in_desc = m->in, out_desc = m->out;
        if (q.op != ONEKVM_NPU_OP_RUN) {
            lock.unlock();
            if (!reply(fd, 0, &in_desc, &out_desc, nullptr, 0, load_ns))
                return false;
            continue;
        }

        std::vector<std::vector<char>> outputs(m->out.size());
        std::vector<onekvm_npu_buffer_v1> ib(inputs.size()), ob(outputs.size());
        for (size_t i = 0; i < inputs.size(); ++i)
            ib[i] = {sizeof(onekvm_npu_buffer_v1), inputs[i].data(), inputs[i].size()};
        for (size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].resize(m->out[i].size_bytes);
            ob[i] = {sizeof(onekvm_npu_buffer_v1), outputs[i].data(), outputs[i].size()};
        }
        const uint32_t timeout = q.timeout_ms ? std::min(q.timeout_ms, o.timeout_ms) : o.timeout_ms;
        const uint64_t deadline = now_ns() + uint64_t(timeout) * 1000000ull;

        // A client that goes away while its request runs cancels it.
        // The eventfd wakes the watcher as soon as the run returns.
        const int done = eventfd(0, EFD_CLOEXEC);
        std::thread watch;
        if (done >= 0)
            watch = std::thread([&] {
                pollfd p[2] = {{fd, POLLRDHUP, 0}, {done, POLLIN, 0}};
                for (;;) {
                    if (poll(p, 2, -1) < 0) {
                        if (errno == EINTR)
                            continue;
                        return;
                    }
                    if (p[1].revents)
                        return;
                    if (p[0].revents & (POLLRDHUP | POLLHUP | POLLERR)) {
                        g_backend->cancel(m->handle);
                        return;
                    }
                }
            });
        const uint64_t t0 = now_ns();
        rc = g_backend->run(m->handle, ib.data(), uint32_t(ib.size()), ob.data(),
                            uint32_t(ob.size()), deadline);
        const uint64_t run_ns = now_ns() - t0;
        if (done >= 0) {
            const uint64_t one = 1;
            if (write(done, &one, sizeof(one)) != sizeof(one))
                std::fprintf(stderr, "onekvm-npud: eventfd write failed\n");
            watch.join();
            close(done);
        }
        lock.unlock();
        if (!reply(fd, rc, nullptr, &out_desc, rc == 0 ? &outputs : nullptr, run_ns, load_ns))
            return false;
    }
}

int listen_socket(const Options &o)
{
    const char *fds = std::getenv("LISTEN_FDS");
    const char *pid = std::getenv("LISTEN_PID");
    if (o.listen.empty() && fds && pid && std::atoi(fds) == 1 && std::atoi(pid) == getpid())
        return 3; // SD_LISTEN_FDS_START
    const std::string path = o.listen.empty() ? ONEKVM_NPU_SOCKET_PATH : o.listen;
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (fd < 0 || path.size() >= sizeof(a.sun_path))
        return -1;
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    unlink(path.c_str());
    const mode_t old = umask(0177);
    const bool ok = bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) == 0 &&
                    listen(fd, 8) == 0;
    umask(old);
    return ok ? fd : -1;
}

} // namespace

int main(int argc, char **argv)
{
    Options o;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--backend-dir") o.backend_dir = v;
        else if (k == "--backend") o.backend = v;
        else if (k == "--models") o.models = v;
        else if (k == "--user-models") o.user_models = v;
        else if (k == "--idle") o.idle_s = std::max(1, std::atoi(v.c_str()));
        else if (k == "--timeout") o.timeout_ms = uint32_t(std::max(1, std::atoi(v.c_str())));
        else if (k == "--listen") o.listen = v;
        else if (k == "--options") o.backend_options = v;
        else {
            std::fprintf(stderr, "onekvm-npud: unknown option %s\n", k.c_str());
            return 2;
        }
    }
    const int lfd = listen_socket(o);
    if (lfd < 0) {
        std::perror("onekvm-npud: listen");
        return 1;
    }
    if (!pick_backend(o)) {
        std::fprintf(stderr, "onekvm-npud: no usable backend\n");
        return 1;
    }
    std::fprintf(stderr, "onekvm-npud: backend %s (%s)\n", g_info.id, g_info.runtime_version);

    for (;;) {
        pollfd p{lfd, POLLIN, 0};
        const int r = poll(&p, 1, o.idle_s * 1000);
        if (r == 0 && g_connections == 0)
            break; // idle: exit; systemd starts us again on the next connection
        if (r == 0)
            continue;
        if (r < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        const int cfd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
        if (cfd < 0)
            continue;
        if (g_connections >= kMaxConnections) {
            close(cfd);
            continue;
        }
        g_connections++;
        std::thread([&o, cfd] {
            if (!serve(o, cfd))
                std::fprintf(stderr, "onekvm-npud: protocol error, connection dropped\n");
            close(cfd);
            g_connections--;
        }).detach();
    }
    std::lock_guard<std::mutex> lock(g_lock);
    for (auto &kv : g_models) {
        if (kv.second.handle)
            g_backend->unload(kv.second.handle);
        if (kv.second.file >= 0)
            close(kv.second.file);
    }
    g_backend->close(g_device);
    std::fprintf(stderr, "onekvm-npud: idle, exiting\n");
    return 0;
}
