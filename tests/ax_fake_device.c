// SPDX-License-Identifier: MIT
// LD_PRELOAD stand-in for /dev/onekvm-ax-npu: buffers are host memory with
// fake physical addresses; RUN records the OCM and the request to
// $AX_FAKE_DUMP (ocm.bin, run.txt) and reports success.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <onekvm/ax630c_npu.h>

#define FAKE_FD 1000
static uint8_t *ocm;
static struct { void *mem; uint64_t phys, size; } bufs[256];
static uint64_t next_phys = 0x60000000;

int open(const char *path, int flags, ...)
{
    static int (*real)(const char *, int, ...);
    if (!real)
        real = dlsym(RTLD_NEXT, "open");
    if (!strcmp(path, ONEKVM_AXNPU_DEVICE)) {
        if (!ocm)
            ocm = calloc(1, 0x280000);
        return FAKE_FD;
    }
    va_list ap;
    va_start(ap, flags);
    int mode = va_arg(ap, int);
    va_end(ap);
    return real(path, flags, mode);
}

int close(int fd)
{
    static int (*real)(int);
    if (!real)
        real = dlsym(RTLD_NEXT, "close");
    return fd == FAKE_FD ? 0 : real(fd);
}

int ioctl(int fd, unsigned long cmd, ...)
{
    static int (*real)(int, unsigned long, ...);
    if (!real)
        real = dlsym(RTLD_NEXT, "ioctl");
    va_list ap;
    va_start(ap, cmd);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (fd != FAKE_FD)
        return real(fd, cmd, arg);
    if (cmd == ONEKVM_AXNPU_IOC_INFO) {
        struct onekvm_axnpu_info *i = arg;
        i->ocm_size = 0x280000;
        i->eu_clock_mhz = 800;
        return 0;
    }
    if (cmd == ONEKVM_AXNPU_IOC_ALLOC) {
        struct onekvm_axnpu_alloc *a = arg;
        for (unsigned h = 1; h < 256; h++)
            if (!bufs[h].mem) {
                bufs[h].size = (a->size + 4095) & ~4095ull;
                bufs[h].mem = calloc(1, bufs[h].size);
                bufs[h].phys = next_phys;
                next_phys += bufs[h].size + 0x1000;
                a->handle = h;
                a->phys = bufs[h].phys;
                a->mmap_offset = (uint64_t)h << 28;
                return 0;
            }
        errno = ENOMEM;
        return -1;
    }
    if (cmd == ONEKVM_AXNPU_IOC_FREE || cmd == ONEKVM_AXNPU_IOC_SYNC)
        return 0;
    if (cmd == ONEKVM_AXNPU_IOC_RUN) {
        struct onekvm_axnpu_run *r = arg;
        const char *dir = getenv("AX_FAKE_DUMP");
        if (dir) {
            char p[512];
            snprintf(p, sizeof(p), "%s/ocm.bin", dir);
            FILE *f = fopen(p, "wb");
            fwrite(ocm, 1, 0x3000, f);
            fclose(f);
            snprintf(p, sizeof(p), "%s/run.txt", dir);
            f = fopen(p, "w");
            fprintf(f, "program %#llx q0 %#x/%#x q1 %#x/%#x\n", (unsigned long long)r->program,
                    r->queue[0].ocm_offset, r->queue[0].size, r->queue[1].ocm_offset, r->queue[1].size);
            for (unsigned h = 1; h < 256; h++)
                if (bufs[h].mem)
                    fprintf(f, "buf %u phys %#llx size %#llx\n", h,
                            (unsigned long long)bufs[h].phys, (unsigned long long)bufs[h].size);
            fclose(f);
        }
        r->result = 0;
        return 0;
    }
    errno = ENOTTY;
    return -1;
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    static void *(*real)(void *, size_t, int, int, int, off_t);
    if (!real)
        real = dlsym(RTLD_NEXT, "mmap");
    if (fd != FAKE_FD)
        return real(addr, len, prot, flags, fd, off);
    unsigned h = (unsigned)((uint64_t)off >> 28);
    return h ? bufs[h].mem : ocm;
}

int munmap(void *addr, size_t len)
{
    static int (*real)(void *, size_t);
    if (!real)
        real = dlsym(RTLD_NEXT, "munmap");
    for (unsigned h = 0; h < 256; h++)
        if (addr == bufs[h].mem || addr == ocm)
            return 0;
    return real(addr, len);
}
