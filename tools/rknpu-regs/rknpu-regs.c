// SPDX-License-Identifier: MIT
// rknpu-regs: read, write and probe RV1106 NPU registers for bring-up.
//
//   rknpu-regs read ADDR [COUNT]     print COUNT words from ADDR (default 1)
//   rknpu-regs dump START END        print every nonzero word in [START, END)
//   rknpu-regs write ADDR VALUE      write one word, print the readback
//   rknpu-regs probe START END       per word: write all ones, then zero, print
//                                    both readbacks, restore the old value
//   rknpu-regs fill START END VALUE  write VALUE to every word in [START, END)
//   rknpu-regs save START END FILE   copy the words in [START, END) to FILE
//   rknpu-regs load START FILE       write FILE (whole words) from START on
//
// --base 0xff680000 --size 0x40000 reaches the 256 KiB convolution buffer
// (NPU_CBUF in the RV1106 TRM address map).
//
// Offsets are relative to the NPU base (default 0xff660000, --base). The
// tool holds /dev/onekvm-rknpu open so the driver keeps the clocks on, and
// maps the block through /dev/mem. Debug only: probe skips the PC and
// interrupt block below 0x1000 and each block's S_STATUS, S_POINTER and
// OPERATION_ENABLE words, but other writes take effect at once.
//
// After a job the PC stays in master mode and ignores CPU writes to the
// blocks at 0x1000 and above. write and probe switch it to slave mode first
// (PC_DATA_ADDR = 1, as the driver does before every job), so do not run
// them while a job is in flight.
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define NPU_BASE 0xff660000u
#define NPU_SIZE 0x10000u

static uint32_t g_size = NPU_SIZE;

static volatile uint32_t *g_regs;

static int parse(const char *s, uint32_t *v)
{
    char *end;
    errno = 0;
    unsigned long long x = strtoull(s, &end, 0);
    if (!*s || *end || errno || x > 0xffffffffull)
        return -1;
    *v = (uint32_t)x;
    return 0;
}

static int offset_ok(uint32_t off)
{
    return off < g_size && !(off & 3);
}

static uint32_t rd(uint32_t off) { return g_regs[off / 4]; }
static void wr(uint32_t off, uint32_t v) { g_regs[off / 4] = v; }

#define PC_DATA_ADDR 0x10u

static uint32_t g_base = NPU_BASE;

// Slave mode: CPU writes to the blocks reach the registers again. Only for
// the register block, not for other windows such as the CBUF.
static void cpu_access(void)
{
    if (g_base == NPU_BASE)
        wr(PC_DATA_ADDR, 1);
}

// S_STATUS, S_POINTER and OPERATION_ENABLE start a block or switch its
// register group; the PC and interrupt registers live below 0x1000.
static int probe_safe(uint32_t off)
{
    return off >= 0x1000 && (off & 0xfff) > 0x8;
}

static int usage(void)
{
    fprintf(stderr,
            "usage: rknpu-regs [--base ADDR] [--size BYTES] [--device PATH] read ADDR [COUNT]\n"
            "       rknpu-regs [...] dump START END\n"
            "       rknpu-regs [...] write ADDR VALUE\n"
            "       rknpu-regs [...] probe START END\n"
            "       rknpu-regs [...] fill START END VALUE\n"
            "       rknpu-regs [...] save START END FILE\n"
            "       rknpu-regs [...] load START FILE\n");
    return 2;
}

int main(int argc, char **argv)
{
    uint32_t base = NPU_BASE;
    const char *device = "/dev/onekvm-rknpu";
    int i = 1;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "--base") && i + 1 < argc) {
            if (parse(argv[++i], &base))
                return usage();
        } else if (!strcmp(argv[i], "--size") && i + 1 < argc) {
            if (parse(argv[++i], &g_size) || !g_size || (g_size & 0xfff) || g_size > 0x100000)
                return usage();
        } else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            device = argv[++i];
        } else {
            return usage();
        }
    }
    if (i >= argc)
        return usage();
    const char *cmd = argv[i++];
    uint32_t a = 0, b = 0;
    if (i < argc && parse(argv[i], &a))
        return usage();
    const int nargs = argc - i;
    const int is_save = !strcmp(cmd, "save");
    const int is_load = !strcmp(cmd, "load");
    if (!is_load && i + 1 < argc && parse(argv[i + 1], &b))
        return usage();
    uint32_t c = 0;
    if (!is_save && i + 2 < argc && parse(argv[i + 2], &c))
        return usage();
    g_base = base;

    int npu = open(device, O_RDWR | O_CLOEXEC);
    if (npu < 0) {
        fprintf(stderr, "open %s: %s\n", device, strerror(errno));
        return 1;
    }
    int mem = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
    if (mem < 0) {
        fprintf(stderr, "open /dev/mem: %s\n", strerror(errno));
        return 1;
    }
    void *p = mmap(NULL, g_size, PROT_READ | PROT_WRITE, MAP_SHARED, mem, base);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap %#" PRIx32 ": %s\n", base, strerror(errno));
        return 1;
    }
    g_regs = p;

    if (!strcmp(cmd, "read") && (nargs == 1 || nargs == 2)) {
        const uint32_t n = nargs == 2 ? b : 1;
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t off = a + 4 * k;
            if (!offset_ok(off))
                return usage();
            printf("0x%04" PRIx32 " 0x%08" PRIx32 "\n", off, rd(off));
        }
    } else if (!strcmp(cmd, "dump") && nargs == 2) {
        for (uint32_t off = a; off < b; off += 4) {
            if (!offset_ok(off))
                return usage();
            const uint32_t v = rd(off);
            if (v)
                printf("0x%04" PRIx32 " 0x%08" PRIx32 "\n", off, v);
        }
    } else if (!strcmp(cmd, "write") && nargs == 2) {
        if (!offset_ok(a))
            return usage();
        if (a >= 0x1000)
            cpu_access();
        wr(a, b);
        printf("0x%04" PRIx32 " 0x%08" PRIx32 "\n", a, rd(a));
    } else if (!strcmp(cmd, "probe") && nargs == 2) {
        printf("offset old ones zero\n");
        cpu_access();
        for (uint32_t off = a; off < b; off += 4) {
            if (!offset_ok(off))
                return usage();
            if (!probe_safe(off))
                continue;
            const uint32_t old = rd(off);
            wr(off, 0xffffffffu);
            const uint32_t ones = rd(off);
            wr(off, 0);
            const uint32_t zero = rd(off);
            wr(off, old);
            if (old || ones || zero)
                printf("0x%04" PRIx32 " 0x%08" PRIx32 " 0x%08" PRIx32 " 0x%08" PRIx32 "\n", off, old,
                       ones, zero);
        }
    } else if (!strcmp(cmd, "fill") && nargs == 3) {
        if (!offset_ok(a) || b > g_size || (b & 3) || b < a)
            return usage();
        cpu_access();
        for (uint32_t off = a; off < b; off += 4)
            wr(off, c);
    } else if (is_save && nargs == 3) {
        if (!offset_ok(a) || b > g_size || (b & 3) || b < a)
            return usage();
        FILE *f = fopen(argv[i + 2], "wb");
        if (!f) {
            fprintf(stderr, "open %s: %s\n", argv[i + 2], strerror(errno));
            return 1;
        }
        for (uint32_t off = a; off < b; off += 4) {
            const uint32_t v = rd(off);
            if (fwrite(&v, 4, 1, f) != 1) {
                fprintf(stderr, "write %s: %s\n", argv[i + 2], strerror(errno));
                fclose(f);
                return 1;
            }
        }
        if (fclose(f)) {
            fprintf(stderr, "close %s: %s\n", argv[i + 2], strerror(errno));
            return 1;
        }
    } else if (is_load && nargs == 2) {
        if (!offset_ok(a))
            return usage();
        FILE *f = fopen(argv[i + 1], "rb");
        if (!f) {
            fprintf(stderr, "open %s: %s\n", argv[i + 1], strerror(errno));
            return 1;
        }
        cpu_access();
        uint32_t v, off = a;
        while (off < g_size && fread(&v, 4, 1, f) == 1) {
            wr(off, v);
            off += 4;
        }
        fclose(f);
        printf("%" PRIu32 " bytes\n", off - a);
    } else {
        return usage();
    }
    munmap(p, g_size);
    close(mem);
    close(npu);
    return 0;
}
