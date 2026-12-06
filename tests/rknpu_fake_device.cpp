// SPDX-License-Identifier: MIT
// LD_PRELOAD shim: /dev/onekvm-rknpu backed by rknpu::EmuDevice, so the
// rknpu backend runs unmodified (real ioctl path) on a host.
//
// The ioctl layer checks the onekvm_rknpu UAPI rules (struct sizes,
// reserved fields, limits, handles); EmuDevice then checks the regcmd
// programs (PC tail and chain, amount, register blocks, DMA inside the
// job's buffers) and emulates each conv task. Several descriptors may be
// open, each with its own buffers; EXPORT_BO/IMPORT_BO share a buffer
// between them. A task without the operation-enable command never
// completes: SUBMIT returns ETIMEDOUT, as on the NPU.
//
// Environment:
//   RKNPU_FAKE_DUMP=FILE    append every submitted regcmd (text)
//   RKNPU_FAKE_ROUND=MODE   requant rounding of the emulator (half-up)
//   RKNPU_FAKE_SET=K=V,...  SoC parameter overrides (soc.h names); QUERY
//                           reports pc_task_number_bits/pc_data_amount_scale
//   RKNPU_FAKE_STRICT=1     abort on a rejected ioctl or leaked buffers
//   RKNPU_FAKE_LOG=1        log ioctls to stderr
#include "emulator.h"
#include "compiler.h"

#include <onekvm_rknpu.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#define ONEKVM_FAKE_EXPORT __attribute__((visibility("default")))

using namespace rknpu;

namespace {

// Recursive: allocations made under the lock may mmap/munmap, which come
// back through the interposers below.
std::recursive_mutex g_mu;
std::map<int, std::unique_ptr<EmuDevice>> g_devs;   // open device descriptors
struct Export {
    Bo bo;
    std::shared_ptr<uint8_t> mem;
};
std::map<int, Export> g_exports;                     // dma-buf descriptors
std::multiset<void *> g_maps;
unsigned g_opens;

bool env_on(const char *n)
{
    const char *v = getenv(n);
    return v && *v && std::strcmp(v, "0") != 0;
}

void logf(const char *fmt, ...)
{
    if (!env_on("RKNPU_FAKE_LOG"))
        return;
    va_list ap;
    va_start(ap, fmt);
    std::fputs("rknpu_fake: ", stderr);
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
    va_end(ap);
}

int reject(int err, const std::string &why)
{
    std::fprintf(stderr, "rknpu_fake: rejected: %s\n", why.c_str());
    if (env_on("RKNPU_FAKE_STRICT"))
        std::abort();
    errno = err;
    return -1;
}

// The real functions, resolved once before main(): dlsym() may allocate,
// so it must not run under g_mu.
using open_fn = int (*)(const char *, int, ...);
using open2_fn = int (*)(const char *, int);
using close_fn = int (*)(int);
using ioctl_fn = int (*)(int, unsigned long, ...);
using mmap_fn = void *(*)(void *, size_t, int, int, int, off_t);
using munmap_fn = int (*)(void *, size_t);
open_fn real_open, real_open64;
open2_fn real_open_2;
close_fn real_close;
ioctl_fn real_ioctl;
mmap_fn real_mmap;
munmap_fn real_munmap;

template <typename F> void resolve(F &f, const char *name) { f = reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }

__attribute__((constructor)) void resolve_all()
{
    resolve(real_open, "open");
    resolve(real_open64, "open64");
    resolve(real_open_2, "__open_2");
    resolve(real_close, "close");
    resolve(real_ioctl, "ioctl");
    resolve(real_mmap, "mmap");
    resolve(real_munmap, "munmap");
}

bool is_node(const char *path) { return path && std::strcmp(path, RKNPU_DEVICE_PATH) == 0; }

int fake_open()
{
    std::lock_guard<std::recursive_mutex> l(g_mu);
    EmuOptions o;
    o.dma_base = 0x10000000ull + uint64_t(g_opens++ % 6) * 0x20000000ull;   // disjoint per descriptor
    if (const char *r = getenv("RKNPU_FAKE_ROUND"))
        if (!rknpu_ref::parse_round(r, &o.round)) {
            std::fprintf(stderr, "rknpu_fake: bad RKNPU_FAKE_ROUND\n");
            errno = EINVAL;
            return -1;
        }
    if (const char *set = getenv("RKNPU_FAKE_SET")) {
        std::string all(set);
        size_t p = 0;
        while (p < all.size()) {
            size_t e = all.find(',', p);
            if (e == std::string::npos)
                e = all.size();
            const std::string err = soc_set(o.soc, all.substr(p, e - p));
            if (!err.empty()) {
                std::fprintf(stderr, "rknpu_fake: %s\n", err.c_str());
                errno = EINVAL;
                return -1;
            }
            p = e + 1;
        }
    }
    const int fd = real_open("/dev/null", O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return -1;
    g_devs[fd].reset(new EmuDevice(o));
    logf("open fd %d", fd);
    return fd;
}

void dump(const EmuDevice &d)
{
    const char *path = getenv("RKNPU_FAKE_DUMP");
    if (!path)
        return;
    std::FILE *f = std::fopen(path, "a");
    if (!f)
        return;
    std::fprintf(f, "submit %llu tasks %zu\n", static_cast<unsigned long long>(d.submits()),
                 d.last_regcmds().size());
    for (size_t t = 0; t < d.last_regcmds().size(); t++) {
        const auto &c = d.last_regcmds()[t];
        std::fprintf(f, "task %zu count %zu\n", t, c.size());
        std::fputs(dump_regcmd(c.data(), c.size()).c_str(), f);
    }
    std::fclose(f);
}

template <typename T> bool all_zero(const T &v)
{
    static const T zero{};
    return std::memcmp(&v, &zero, sizeof(T)) == 0;
}

int do_submit(EmuDevice &d, onekvm_rknpu_submit &s)
{
    if (!s.job_count || s.job_count > ONEKVM_RKNPU_MAX_JOBS)
        return reject(EINVAL, "job_count");
    if (s.job_struct_size != sizeof(onekvm_rknpu_job))
        return reject(EINVAL, "job_struct_size");
    if (s.flags || s.reserved)
        return reject(EINVAL, "submit flags/reserved");
    if (s.timeout_ns > ONEKVM_RKNPU_MAX_TIMEOUT_NS)
        return reject(EINVAL, "timeout");
    const auto *kj = reinterpret_cast<const onekvm_rknpu_job *>(uintptr_t(s.jobs));
    std::vector<std::vector<Task>> tasks(s.job_count);
    std::vector<Job> jobs(s.job_count);
    for (uint32_t j = 0; j < s.job_count; j++) {
        const onekvm_rknpu_job &k = kj[j];
        if (!k.task_count || k.task_count > ONEKVM_RKNPU_MAX_TASKS)
            return reject(EINVAL, "task_count");
        if (k.task_struct_size != sizeof(onekvm_rknpu_task))
            return reject(EINVAL, "task_struct_size");
        if (k.in_bo_handle_count > ONEKVM_RKNPU_MAX_BO_HANDLES ||
            k.out_bo_handle_count > ONEKVM_RKNPU_MAX_BO_HANDLES)
            return reject(EINVAL, "handle counts");
        const auto *kt = reinterpret_cast<const onekvm_rknpu_task *>(uintptr_t(k.tasks));
        for (uint32_t t = 0; t < k.task_count; t++) {
            if (kt[t].flags & ~ONEKVM_RKNPU_TASK_FLAGS_MASK || kt[t].reserved)
                return reject(EINVAL, "task flags/reserved");
            if (kt[t].regcmd_offset % d.info().regcmd_align)
                return reject(EINVAL, "regcmd_offset alignment");
            tasks[j].push_back({kt[t].regcmd_handle, kt[t].regcmd_offset, kt[t].regcmd_count, kt[t].int_mask});
        }
        jobs[j] = {tasks[j].data(), k.task_count,
                   reinterpret_cast<const uint32_t *>(uintptr_t(k.in_bo_handles)), k.in_bo_handle_count,
                   reinterpret_cast<const uint32_t *>(uintptr_t(k.out_bo_handles)), k.out_bo_handle_count};
    }
    SubmitStats st;
    const int rc = d.submit(jobs.data(), s.job_count, s.timeout_ns, st);
    dump(d);
    s.completed_jobs = st.completed_jobs;
    s.completed_tasks = st.completed_tasks;
    s.hw_time_ns = st.hw_time_ns;
    s.last_int_raw_status = st.int_raw_status;
    s.last_task_status = st.task_status;
    s.dma_data_read = st.dma_data_read;
    s.dma_weight_read = st.dma_weight_read;
    s.dma_data_write = st.dma_data_write;
    logf("submit jobs %u -> %d %s", s.job_count, rc, d.last_error().c_str());
    if (rc == -ETIMEDOUT) {   // an expected outcome, not a misuse
        logf("submit timed out: %s", d.last_error().c_str());
        errno = ETIMEDOUT;
        return -1;
    }
    if (rc)
        return reject(-rc, "submit: " + d.last_error());
    return 0;
}

// Called with g_mu held.
int fake_ioctl(EmuDevice &d, unsigned long cmd, void *arg)
{
    switch (cmd) {
    case ONEKVM_RKNPU_IOCTL_QUERY: {
        auto *q = static_cast<onekvm_rknpu_query *>(arg);
        *q = onekvm_rknpu_query{};
        q->hw_version = d.info().hw_version;
        q->uapi_version = ONEKVM_RKNPU_UAPI_VERSION;
        q->drv_version = 100;
        q->pc_task_number_bits = d.info().pc_task_number_bits;
        q->pc_data_amount_scale = d.info().pc_data_amount_scale;
        q->regcmd_align = d.info().regcmd_align;
        q->max_bo_size = uint32_t(d.info().max_bo_size);
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_CREATE_BO: {
        auto *c = static_cast<onekvm_rknpu_create_bo *>(arg);
        if (c->handle || c->dma_address || c->offset)
            return reject(EINVAL, "create_bo outputs not zero");
        Bo b;
        const int rc = d.create_bo(c->size, b);
        if (rc)
            return reject(-rc, "create_bo: " + d.last_error());
        c->handle = b.handle;
        c->dma_address = b.dma;
        c->offset = uint64_t(b.handle) << 24;
        logf("create_bo %u -> handle %u dma 0x%llx", c->size, b.handle,
             static_cast<unsigned long long>(b.dma));
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_DESTROY_BO: {
        auto *x = static_cast<onekvm_rknpu_destroy_bo *>(arg);
        Bo b;
        if (x->reserved || !d.lookup(x->handle, b))
            return reject(ENOENT, "destroy_bo handle");
        d.destroy_bo(b);   // memory lives on while another handle shares it
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_PREP_BO: {
        auto *x = static_cast<onekvm_rknpu_prep_bo *>(arg);
        Bo b;
        if (x->reserved || !d.lookup(x->handle, b))
            return reject(ENOENT, "prep_bo handle");
        if (x->timeout_ns <= 0)
            return reject(EINVAL, "prep_bo needs an absolute deadline");
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_FINI_BO: {
        auto *x = static_cast<onekvm_rknpu_fini_bo *>(arg);
        Bo b;
        if (x->reserved || !d.lookup(x->handle, b))
            return reject(ENOENT, "fini_bo handle");
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_SUBMIT:
        return do_submit(d, *static_cast<onekvm_rknpu_submit *>(arg));
    case ONEKVM_RKNPU_IOCTL_EXPORT_BO: {
        auto *x = static_cast<onekvm_rknpu_export_bo *>(arg);
        Bo b;
        if (x->reserved || (x->flags & ~unsigned(O_CLOEXEC)) || !d.lookup(x->handle, b))
            return reject(EINVAL, "export_bo arguments");
        const int fd = real_open(
            "/dev/null", O_RDWR | ((x->flags & O_CLOEXEC) ? O_CLOEXEC : 0));
        if (fd < 0)
            return -1;
        g_exports[fd] = {b, d.memory(b.handle)};
        x->fd = fd;
        return 0;
    }
    case ONEKVM_RKNPU_IOCTL_IMPORT_BO: {
        auto *x = static_cast<onekvm_rknpu_import_bo *>(arg);
        const auto it = g_exports.find(x->fd);
        if (x->flags || x->reserved || x->handle || it == g_exports.end())
            return reject(EINVAL, "import_bo arguments");
        Bo b;
        const int rc = d.import_bo(it->second.bo, it->second.mem, b);
        if (rc)
            return reject(-rc, "import_bo: " + d.last_error());
        x->handle = b.handle;
        x->dma_address = b.dma;
        x->offset = uint64_t(b.handle) << 24;
        x->size = b.size;
        return 0;
    }
    default:
        return reject(ENOTTY, "unknown ioctl");
    }
}

}  // namespace

extern "C" {

ONEKVM_FAKE_EXPORT int open(const char *path, int flags, ...)
{
    if (is_node(path))
        return fake_open();
    va_list ap;
    va_start(ap, flags);
    const mode_t mode = mode_t(va_arg(ap, int));
    va_end(ap);
    return real_open(path, flags, mode);
}

ONEKVM_FAKE_EXPORT int open64(const char *path, int flags, ...)
{
    if (is_node(path))
        return fake_open();
    va_list ap;
    va_start(ap, flags);
    const mode_t mode = mode_t(va_arg(ap, int));
    va_end(ap);
    return real_open64(path, flags, mode);
}

ONEKVM_FAKE_EXPORT int __open_2(const char *path, int flags)
{
    if (is_node(path))
        return fake_open();
    return real_open_2(path, flags);
}

ONEKVM_FAKE_EXPORT int close(int fd)
{
    {
        std::lock_guard<std::recursive_mutex> l(g_mu);
        g_exports.erase(fd);
        const auto it = g_devs.find(fd);
        if (it != g_devs.end()) {
            const uint32_t leaked = it->second->live_bos();
            g_devs.erase(it);
            logf("close, %u buffers left", leaked);
            if (leaked) {
                std::fprintf(stderr, "rknpu_fake: %u buffers not destroyed\n", leaked);
                if (env_on("RKNPU_FAKE_STRICT"))
                    std::abort();
            }
        }
    }
    return real_close(fd);
}

ONEKVM_FAKE_EXPORT int ioctl(int fd, unsigned long cmd, ...)
{
    va_list ap;
    va_start(ap, cmd);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    {
        std::lock_guard<std::recursive_mutex> l(g_mu);
        const auto it = g_devs.find(fd);
        if (it != g_devs.end())
            return fake_ioctl(*it->second, cmd, arg);
    }
    return real_ioctl(fd, cmd, arg);
}

ONEKVM_FAKE_EXPORT void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    if (fd < 0 || (flags & MAP_ANONYMOUS))
        return real_mmap(addr, len, prot, flags, fd, off);
    std::unique_lock<std::recursive_mutex> l(g_mu);
    const auto it = g_devs.find(fd);
    if (it != g_devs.end()) {
        Bo b;
        if (!(flags & MAP_SHARED) || off & ((1 << 24) - 1) || !it->second->lookup(uint32_t(off >> 24), b) ||
            len > b.size) {
            reject(EINVAL, "mmap of an unknown buffer");
            return MAP_FAILED;
        }
        g_maps.insert(b.map);
        return b.map;
    }
    l.unlock();
    return real_mmap(addr, len, prot, flags, fd, off);
}

ONEKVM_FAKE_EXPORT void *mmap64(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    return mmap(addr, len, prot, flags, fd, off);
}

ONEKVM_FAKE_EXPORT int munmap(void *addr, size_t len)
{
    {
        std::lock_guard<std::recursive_mutex> l(g_mu);
        const auto it = g_maps.find(addr);
        if (it != g_maps.end()) {
            g_maps.erase(it);   // one mapping; the same memory may be mapped twice
            return 0;
        }
    }
    return real_munmap(addr, len);
}

}  // extern "C"
