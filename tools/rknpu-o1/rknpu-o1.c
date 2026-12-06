// SPDX-License-Identifier: MIT
// rknpu-o1: device checks of the onekvm_rknpu driver (milestone O1).
//
//   rknpu-o1 [--device PATH] query
//   rknpu-o1 [--device PATH] bo-loop N
//   rknpu-o1 [--device PATH] export-import
//   rknpu-o1 [--device PATH] timeout N
//
// Uses only the driver UAPI (linux/onekvm_rknpu.h, version 2). Exit status
// 0 when every step met its expectation, 1 on the first failed step (named
// on stderr), 2 on bad usage.
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64   /* mmap offsets on 32-bit ARM */
#include <onekvm_rknpu.h>

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static const char *g_device = "/dev/onekvm-rknpu";

#define FAIL(...)                                  \
    do {                                           \
        fprintf(stderr, "FAIL ");                  \
        fprintf(stderr, __VA_ARGS__);              \
        fputc('\n', stderr);                       \
        return -1;                                 \
    } while (0)

struct bo {
    uint32_t handle;
    uint64_t dma;
    uint64_t offset;
    size_t len;   /* mapped length */
    void *map;
};

static int xioctl(int fd, unsigned long req, void *arg)
{
    int rc;
    do
        rc = ioctl(fd, req, arg);
    while (rc < 0 && errno == EINTR);
    return rc;
}

static int64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static size_t page_round(uint64_t size)
{
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    return (size_t)((size + page - 1) / page * page);
}

static int dev_open(const char *step)
{
    const int fd = open(g_device, O_RDWR | O_CLOEXEC);
    if (fd < 0)
        FAIL("%s: open %s: %s", step, g_device, strerror(errno));
    return fd;
}

static int do_query(int fd, struct onekvm_rknpu_query *q, const char *step)
{
    memset(q, 0, sizeof(*q));
    if (xioctl(fd, ONEKVM_RKNPU_IOCTL_QUERY, q))
        FAIL("%s: QUERY: %s", step, strerror(errno));
    return 0;
}

static int bo_create(int fd, uint32_t size, struct bo *b, const char *step)
{
    struct onekvm_rknpu_create_bo c;
    memset(&c, 0, sizeof(c));
    memset(b, 0, sizeof(*b));
    c.size = size;
    if (xioctl(fd, ONEKVM_RKNPU_IOCTL_CREATE_BO, &c))
        FAIL("%s: CREATE_BO %u: %s", step, size, strerror(errno));
    b->handle = c.handle;
    b->dma = c.dma_address;
    b->offset = c.offset;
    b->len = page_round(size);
    if (!c.handle)
        FAIL("%s: CREATE_BO returned handle 0", step);
    if (!c.dma_address || c.dma_address + b->len > (1ull << 32))
        FAIL("%s: CREATE_BO dma 0x%" PRIx64 " size %zu not inside 32-bit space", step, b->dma, b->len);
    b->map = mmap(NULL, b->len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)c.offset);
    if (b->map == MAP_FAILED) {
        b->map = NULL;
        FAIL("%s: mmap BO %u (offset 0x%" PRIx64 "): %s", step, b->handle, b->offset, strerror(errno));
    }
    return 0;
}

static int bo_destroy(int fd, struct bo *b, const char *step)
{
    struct onekvm_rknpu_destroy_bo d;
    if (b->map && munmap(b->map, b->len))
        FAIL("%s: munmap BO %u: %s", step, b->handle, strerror(errno));
    b->map = NULL;
    memset(&d, 0, sizeof(d));
    d.handle = b->handle;
    if (b->handle && xioctl(fd, ONEKVM_RKNPU_IOCTL_DESTROY_BO, &d))
        FAIL("%s: DESTROY_BO %u: %s", step, b->handle, strerror(errno));
    b->handle = 0;
    return 0;
}

static int bo_prep(int fd, uint32_t handle, const char *step)
{
    struct onekvm_rknpu_prep_bo p;
    memset(&p, 0, sizeof(p));
    p.handle = handle;
    p.timeout_ns = now_ns() + 1000000000;
    if (xioctl(fd, ONEKVM_RKNPU_IOCTL_PREP_BO, &p))
        FAIL("%s: PREP_BO %u: %s", step, handle, strerror(errno));
    return 0;
}

static int bo_fini(int fd, uint32_t handle, const char *step)
{
    struct onekvm_rknpu_fini_bo f;
    memset(&f, 0, sizeof(f));
    f.handle = handle;
    if (xioctl(fd, ONEKVM_RKNPU_IOCTL_FINI_BO, &f))
        FAIL("%s: FINI_BO %u: %s", step, handle, strerror(errno));
    return 0;
}

static uint32_t pattern(uint32_t seed, size_t i)
{
    return (uint32_t)(i * 2654435761u) ^ (seed * 0x9e3779b9u) ^ 0x5a5a5a5au;
}

static void fill(void *map, size_t len, uint32_t seed)
{
    volatile uint32_t *w = map;
    for (size_t i = 0; i < len / 4; i++)
        w[i] = pattern(seed, i);
}

/* Index of the first word that differs, or -1. */
static long check(const void *map, size_t len, uint32_t seed)
{
    const volatile uint32_t *w = map;
    for (size_t i = 0; i < len / 4; i++)
        if (w[i] != pattern(seed, i))
            return (long)i;
    return -1;
}

/* CmaFree from /proc/meminfo in KiB, -1 when not reported. */
static long cma_free_kib(void)
{
    char line[256];
    long v = -1;
    FILE *f = fopen("/proc/meminfo", "re");
    if (!f)
        return -1;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "CmaFree: %ld kB", &v) == 1)
            break;
    fclose(f);
    return v;
}

/* ------------------------------------------------------------------ query */

static int cmd_query(void)
{
    struct onekvm_rknpu_query q;
    const int fd = dev_open("query");
    if (fd < 0)
        return -1;
    const int rc = do_query(fd, &q, "query");
    close(fd);
    if (rc)
        return rc;
    printf("hw_version            0x%08x\n", q.hw_version);
    printf("hw_version_num        0x%04x\n", q.hw_version_num);
    printf("drv_version           %u (%u.%u.%u)\n", q.drv_version, q.drv_version / 10000,
           q.drv_version / 100 % 100, q.drv_version % 100);
    printf("uapi_version          %u (tool built for %u)\n", q.uapi_version, ONEKVM_RKNPU_UAPI_VERSION);
    printf("aclk_rate_hz          %u\n", q.aclk_rate_hz);
    printf("hclk_rate_hz          %u\n", q.hclk_rate_hz);
    printf("pc_task_number_bits   %u\n", q.pc_task_number_bits);
    printf("pc_data_amount_scale  %u\n", q.pc_data_amount_scale);
    printf("regcmd_align          %u\n", q.regcmd_align);
    printf("max_bo_size           %u\n", q.max_bo_size);
    for (int i = 0; i < 6; i++)
        printf("reserved[%d]           %u\n", i, q.reserved[i]);
    if (!q.hw_version && !q.hw_version_num)
        FAIL("query: hw_version and hw_version_num are both 0 (NPU not powered or not clocked?)");
    if (q.uapi_version != ONEKVM_RKNPU_UAPI_VERSION)
        FAIL("query: driver UAPI %u, tool built for %u", q.uapi_version, ONEKVM_RKNPU_UAPI_VERSION);
    printf("query: ok\n");
    return 0;
}

/* ---------------------------------------------------------------- bo-loop */

static int cmd_bo_loop(long n)
{
    static const uint32_t sizes[] = {4u << 10, 64u << 10, 1u << 20, 8u << 20};
    const long before = cma_free_kib();
    long lowest = before;
    int nonzero = 0;
    const int fd = dev_open("bo-loop");
    if (fd < 0)
        return -1;
    if (before < 0)
        printf("CmaFree not reported in /proc/meminfo\n");
    else
        printf("CmaFree before %ld KiB\n", before);
    for (long i = 0; i < n; i++) {
        const uint32_t size = sizes[i % 4];
        char step[64];
        struct bo b;
        snprintf(step, sizeof(step), "bo-loop #%ld (%u bytes)", i, size);
        if (bo_create(fd, size, &b, step))
            goto fail;
        const long cma = cma_free_kib();
        if (cma >= 0 && cma < lowest)
            lowest = cma;
        if (bo_prep(fd, b.handle, step))
            goto fail;
        /* New buffers should not carry old contents: first and last page. */
        const uint8_t *p = b.map;
        for (size_t k = 0; k < 4096; k++)
            if (p[k] || p[b.len - 1 - k]) {
                nonzero++;
                break;
            }
        fill(b.map, b.len, (uint32_t)i);
        const long bad = check(b.map, b.len, (uint32_t)i);
        if (bad >= 0) {
            fprintf(stderr, "FAIL %s: word %ld reads 0x%08x, wrote 0x%08x\n", step, bad,
                    ((volatile uint32_t *)b.map)[bad], pattern((uint32_t)i, (size_t)bad));
            goto fail;
        }
        if (bo_fini(fd, b.handle, step) || bo_destroy(fd, &b, step))
            goto fail;
        if (n <= 8 || (i + 1) % (n / 8) == 0)
            printf("  #%ld: %u bytes dma 0x%" PRIx64 " ok\n", i, size, b.dma);
    }
    close(fd);
    const long after = cma_free_kib();
    if (before >= 0 && after >= 0)
        printf("CmaFree after %ld KiB, delta %+ld KiB, lowest during loop %ld KiB\n", after, after - before,
               lowest);
    if (nonzero)
        printf("WARN %d new buffer(s) were not zero-filled\n", nonzero);
    if (before >= 0 && after >= 0 && before - after > 8192)
        printf("WARN CmaFree dropped by %ld KiB (other CMA users, or a leak)\n", before - after);
    printf("bo-loop: ok (%ld buffers)\n", n);
    return 0;
fail:
    close(fd);
    return -1;
}

/* ---------------------------------------------------------- export-import */

static int cmd_export_import(void)
{
    const char *step = "export-import";
    struct bo a, b;
    struct onekvm_rknpu_export_bo e;
    struct onekvm_rknpu_import_bo im;
    int fd1 = -1, fd2 = -1, buf = -1, rc = -1;
    memset(&b, 0, sizeof(b));
    if ((fd1 = dev_open(step)) < 0)
        return -1;
    if (bo_create(fd1, 64u << 10, &a, "export-import: create"))
        goto out;

    memset(&e, 0, sizeof(e));
    e.handle = a.handle;
    e.flags = O_CLOEXEC;
    if (xioctl(fd1, ONEKVM_RKNPU_IOCTL_EXPORT_BO, &e)) {
        fprintf(stderr, "FAIL export-import: EXPORT_BO: %s\n", strerror(errno));
        goto out;
    }
    buf = e.fd;
    if (buf < 0 || !(fcntl(buf, F_GETFD) & FD_CLOEXEC)) {
        fprintf(stderr, "FAIL export-import: EXPORT_BO fd %d without FD_CLOEXEC\n", buf);
        goto out;
    }

    /* Import on a second descriptor, as another process would. */
    if ((fd2 = dev_open(step)) < 0)
        goto out;
    memset(&im, 0, sizeof(im));
    im.fd = buf;
    if (xioctl(fd2, ONEKVM_RKNPU_IOCTL_IMPORT_BO, &im)) {
        fprintf(stderr, "FAIL export-import: IMPORT_BO: %s\n", strerror(errno));
        goto out;
    }
    b.handle = im.handle;
    b.dma = im.dma_address;
    b.offset = im.offset;
    b.len = page_round(im.size);
    printf("exported handle %u dma 0x%" PRIx64 " -> dma-buf fd %d -> imported handle %u dma 0x%" PRIx64
           " size %" PRIu64 "\n",
           a.handle, a.dma, buf, b.handle, b.dma, (uint64_t)im.size);
    if (!b.handle || b.dma != a.dma || im.size < (64u << 10)) {
        fprintf(stderr, "FAIL export-import: imported BO differs (dma 0x%" PRIx64 " vs 0x%" PRIx64
                        ", size %" PRIu64 ")\n",
                b.dma, a.dma, (uint64_t)im.size);
        goto out;
    }
    close(buf);   /* the import keeps the buffer */
    buf = -1;
    b.map = mmap(NULL, b.len, PROT_READ | PROT_WRITE, MAP_SHARED, fd2, (off_t)b.offset);
    if (b.map == MAP_FAILED) {
        b.map = NULL;
        fprintf(stderr, "FAIL export-import: mmap imported BO: %s\n", strerror(errno));
        goto out;
    }

    /* Exporter writes, importer reads; then the other way round. */
    if (bo_prep(fd1, a.handle, "export-import: write 1"))
        goto out;
    fill(a.map, a.len, 1);
    if (bo_fini(fd1, a.handle, "export-import: write 1") || bo_prep(fd2, b.handle, "export-import: read 1"))
        goto out;
    long bad = check(b.map, a.len, 1);
    if (bad >= 0) {
        fprintf(stderr, "FAIL export-import: importer does not see word %ld written by exporter\n", bad);
        goto out;
    }
    fill(b.map, a.len, 2);
    if (bo_fini(fd2, b.handle, "export-import: write 2") || bo_prep(fd1, a.handle, "export-import: read 2"))
        goto out;
    bad = check(a.map, a.len, 2);
    if (bad >= 0) {
        fprintf(stderr, "FAIL export-import: exporter does not see word %ld written by importer\n", bad);
        goto out;
    }
    if (bo_fini(fd1, a.handle, step))
        goto out;
    if (bo_destroy(fd2, &b, "export-import: destroy imported") ||
        bo_destroy(fd1, &a, "export-import: destroy exported"))
        goto out;
    printf("export-import: ok\n");
    rc = 0;
out:
    if (buf >= 0)
        close(buf);
    if (fd2 >= 0) {
        if (b.handle)
            bo_destroy(fd2, &b, "export-import: cleanup");
        close(fd2);
    }
    if (a.handle)
        bo_destroy(fd1, &a, "export-import: cleanup");
    close(fd1);
    return rc;
}

/* ---------------------------------------------------------------- timeout */

static int cmd_timeout(long n)
{
    struct onekvm_rknpu_query q0, q;
    struct bo r;
    int fd = dev_open("timeout");
    if (fd < 0)
        return -1;
    if (do_query(fd, &q0, "timeout: query"))
        goto fail;
    if (q0.uapi_version < 2) {
        fprintf(stderr, "FAIL timeout: driver UAPI %u has no SUBMIT debug outputs (needs 2)\n", q0.uapi_version);
        goto fail;
    }
    /* Four zero commands: no operation enable, so no completion interrupt. */
    if (bo_create(fd, 4096, &r, "timeout: regcmd"))
        goto fail;
    memset(r.map, 0, r.len);
    if (bo_fini(fd, r.handle, "timeout: regcmd"))
        goto fail;

    struct onekvm_rknpu_task task;
    struct onekvm_rknpu_job job;
    memset(&task, 0, sizeof(task));
    memset(&job, 0, sizeof(job));
    task.regcmd_handle = r.handle;
    task.regcmd_offset = 0;
    task.regcmd_count = 4;
    task.int_mask = 0x300;
    job.tasks = (uint64_t)(uintptr_t)&task;
    job.task_count = 1;
    job.task_struct_size = sizeof(task);

    for (long i = 0; i < n; i++) {
        struct onekvm_rknpu_submit s;
        memset(&s, 0, sizeof(s));
        s.jobs = (uint64_t)(uintptr_t)&job;
        s.job_count = 1;
        s.job_struct_size = sizeof(job);
        s.timeout_ns = 200000000;
        const int64_t t0 = now_ns();
        const int rc = ioctl(fd, ONEKVM_RKNPU_IOCTL_SUBMIT, &s);
        const int err = rc ? errno : 0;
        const int64_t ms = (now_ns() - t0) / 1000000;
        printf("  #%ld: SUBMIT -> %s (errno %d) after %" PRId64 " ms; completed jobs %u tasks %u; int_raw 0x%x task_status %u "
               "dma rd %u wt %u wr %u; hw %" PRIu64 " ns\n",
               i, rc ? strerror(err) : "success", err, ms, s.completed_jobs, s.completed_tasks, s.last_int_raw_status,
               s.last_task_status, s.dma_data_read, s.dma_weight_read, s.dma_data_write, (uint64_t)s.hw_time_ns);
        if (!rc || err != ETIMEDOUT) {
            fprintf(stderr, "FAIL timeout #%ld: SUBMIT returned %s, expected ETIMEDOUT\n", i,
                    rc ? strerror(err) : "success");
            goto fail;
        }
        if (s.completed_tasks || s.completed_jobs) {
            fprintf(stderr, "FAIL timeout #%ld: completed jobs %u tasks %u, expected 0\n", i, s.completed_jobs,
                    s.completed_tasks);
            goto fail;
        }
        /* The job is over: the regcmd BO is no longer busy. */
        if (bo_prep(fd, r.handle, "timeout: regcmd idle after timeout") ||
            bo_fini(fd, r.handle, "timeout: regcmd idle after timeout"))
            goto fail;
        if (do_query(fd, &q, "timeout: query after reset"))
            goto fail;
        if (q.hw_version != q0.hw_version || q.hw_version_num != q0.hw_version_num) {
            fprintf(stderr, "FAIL timeout #%ld: version registers 0x%x/0x%x after reset, were 0x%x/0x%x\n", i,
                    q.hw_version, q.hw_version_num, q0.hw_version, q0.hw_version_num);
            goto fail;
        }
    }
    if (bo_destroy(fd, &r, "timeout: destroy"))
        goto fail;
    close(fd);

    /* A new descriptor works after the resets. */
    fd = dev_open("timeout: reopen");
    if (fd < 0)
        return -1;
    if (bo_create(fd, 4096, &r, "timeout: create after reset") || do_query(fd, &q, "timeout: query after reopen"))
        goto fail;
    if (q.hw_version != q0.hw_version || q.hw_version_num != q0.hw_version_num) {
        fprintf(stderr, "FAIL timeout: version registers changed after reopen\n");
        goto fail;
    }
    if (bo_destroy(fd, &r, "timeout: destroy after reopen"))
        goto fail;
    close(fd);
    printf("timeout: ok (%ld timeouts, recovered: hw 0x%x/0x%x)\n", n, q.hw_version, q.hw_version_num);
    return 0;
fail:
    close(fd);
    return -1;
}

static int usage(void)
{
    fprintf(stderr, "usage: rknpu-o1 [--device PATH] query | bo-loop N | export-import | timeout N\n");
    return 2;
}

static int count_arg(int argc, char **argv, int i, long *n)
{
    char *end;
    if (i >= argc)
        return -1;
    *n = strtol(argv[i], &end, 0);
    return *end || *n < 1 ? -1 : 0;
}

int main(int argc, char **argv)
{
    int i = 1;
    long n = 0;
    if (i + 1 < argc && !strcmp(argv[i], "--device")) {
        g_device = argv[i + 1];
        i += 2;
    }
    if (i >= argc)
        return usage();
    const char *cmd = argv[i++];
    int rc;
    if (!strcmp(cmd, "query") && i == argc)
        rc = cmd_query();
    else if (!strcmp(cmd, "bo-loop") && !count_arg(argc, argv, i, &n) && i + 1 == argc)
        rc = cmd_bo_loop(n);
    else if (!strcmp(cmd, "export-import") && i == argc)
        rc = cmd_export_import();
    else if (!strcmp(cmd, "timeout") && !count_arg(argc, argv, i, &n) && i + 1 == argc)
        rc = cmd_timeout(n);
    else
        return usage();
    return rc ? 1 : 0;
}
