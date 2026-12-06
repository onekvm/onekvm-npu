// SPDX-License-Identifier: MIT
// Backend conformance test.
//
//   conformance BACKEND.so MODEL [INPUT.bin... -- EXPECTED.bin... [TOL]]
//
// Checks the ABI contract every backend must keep, then optionally runs the
// model on the given raw inputs and compares each F32 output element with the
// expected raw output (absolute tolerance TOL, default 1e-4). Quantized or
// half outputs are compared byte-for-byte. Prints one line per check.
#include <onekvm/npu_backend_v1.h>

#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

static int failures;
#define CHECK(cond, what)                                                       \
    do {                                                                        \
        if (cond) {                                                             \
            std::printf("ok   %s\n", what);                                     \
        } else {                                                                \
            std::printf("FAIL %s (%s:%d)\n", what, __FILE__, __LINE__);        \
            failures++;                                                         \
        }                                                                       \
    } while (0)

static std::vector<char> read_file(const char *path)
{
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

static uint64_t now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s BACKEND.so MODEL [INPUT... -- EXPECTED... [TOL]]\n", argv[0]);
        return 2;
    }
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    auto query = reinterpret_cast<onekvm_npu_backend_query_fn>(
        dlsym(lib, ONEKVM_NPU_BACKEND_QUERY_SYMBOL));
    CHECK(query, "query symbol exported");
    if (!query)
        return 1;
    CHECK(query(ONEKVM_NPU_BACKEND_ABI_V1 + 1) == nullptr, "unknown ABI version rejected");
    const onekvm_npu_backend_v1 *b = query(ONEKVM_NPU_BACKEND_ABI_V1);
    CHECK(b && b->abi_version == ONEKVM_NPU_BACKEND_ABI_V1 &&
              b->struct_size >= sizeof(onekvm_npu_backend_v1),
          "function table");
    if (!b)
        return 1;

    onekvm_npu_backend_info_v1 info{};
    CHECK(b->info(&info) == -EINVAL, "info rejects struct_size 0");
    info.struct_size = sizeof(info);
    CHECK(b->info(&info) == 0 && info.id[0] && info.model_format[0], "info");
    std::printf("     backend %s runtime '%s' format %s features %#llx\n", info.id,
                info.runtime_version, info.model_format,
                static_cast<unsigned long long>(info.features));

    onekvm_npu_device *dev = nullptr;
    CHECK(b->open(nullptr, &dev) == 0 && dev, "open");
    if (!dev)
        return 1;

    const std::vector<char> blob = read_file(argv[2]);
    onekvm_npu_model *model = nullptr;
    const char junk[] = "not a model";
    CHECK(b->load(dev, junk, sizeof(junk), &model) < 0 && !model, "load rejects garbage");
    model = nullptr;
    uint64_t t0 = now_ns();
    CHECK(b->load(dev, blob.data(), blob.size(), &model) == 0 && model, "load model");
    std::printf("     load %.1f ms\n", (now_ns() - t0) / 1e6);
    if (!model)
        return 1;

    uint32_t nin = 0, nout = 0;
    CHECK(b->io_count(model, &nin, &nout) == 0 && nin > 0 && nout > 0, "io_count");
    std::vector<onekvm_npu_tensor_desc_v1> in(nin), out(nout);
    bool descs_ok = true;
    for (uint32_t side = 0; side < 2; ++side) {
        auto &v = side ? out : in;
        for (uint32_t i = 0; i < v.size(); ++i) {
            v[i].struct_size = sizeof(v[i]);
            if (b->io_desc(model, int(side), i, &v[i]) != 0) {
                descs_ok = false;
                continue;
            }
            uint64_t elems = 1;
            for (uint32_t d = 0; d < v[i].ndim; ++d)
                elems *= uint64_t(v[i].dims[d]);
            const uint64_t es = onekvm_npu_dtype_size(v[i].dtype);
            if (!es || v[i].ndim == 0 || v[i].ndim > ONEKVM_NPU_DIMS_MAX ||
                v[i].size_bytes != elems * es)
                descs_ok = false;
            std::printf("     %s[%u] %s dtype %u dims", side ? "out" : "in", i, v[i].name,
                        v[i].dtype);
            for (uint32_t d = 0; d < v[i].ndim; ++d)
                std::printf(" %lld", static_cast<long long>(v[i].dims[d]));
            std::printf(" bytes %llu scale %g zp %d\n",
                        static_cast<unsigned long long>(v[i].size_bytes), v[i].scale,
                        v[i].zero_point);
        }
    }
    CHECK(descs_ok, "tensor descriptors consistent");
    onekvm_npu_tensor_desc_v1 bad{};
    bad.struct_size = sizeof(bad);
    CHECK(b->io_desc(model, 0, nin, &bad) < 0, "io_desc rejects out-of-range index");

    // Inputs: files given on the command line, else zeros.
    int arg = 3;
    std::vector<std::vector<char>> ibuf(nin), obuf(nout);
    for (uint32_t i = 0; i < nin; ++i) {
        if (arg < argc && std::strcmp(argv[arg], "--") != 0)
            ibuf[i] = read_file(argv[arg++]);
        else
            ibuf[i].assign(in[i].size_bytes, 0);
    }
    for (uint32_t i = 0; i < nout; ++i)
        obuf[i].assign(out[i].size_bytes, 0);
    auto wrap = [](std::vector<std::vector<char>> &v) {
        std::vector<onekvm_npu_buffer_v1> r(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            r[i] = {sizeof(onekvm_npu_buffer_v1), v[i].data(), v[i].size()};
        return r;
    };
    auto ib = wrap(ibuf), ob = wrap(obuf);

    bool sizes_ok = true;
    for (uint32_t i = 0; i < nin; ++i)
        sizes_ok = sizes_ok && ibuf[i].size() == in[i].size_bytes;
    CHECK(sizes_ok, "input files match tensor sizes");

    if (nin > 0) {
        auto short_in = ib;
        short_in[0].size -= 1;
        CHECK(b->run(model, short_in.data(), nin, ob.data(), nout, 0) == -EINVAL,
              "run rejects wrong input size");
    }
    CHECK(b->run(model, ib.data(), nin - 1, ob.data(), nout, 0) == -EINVAL,
          "run rejects wrong input count");

    // Timing: first run, then the median of five.
    t0 = now_ns();
    int rc = b->run(model, ib.data(), nin, ob.data(), nout, 0);
    const double first_ms = (now_ns() - t0) / 1e6;
    CHECK(rc == 0, "run");
    std::vector<double> ms;
    for (int i = 0; i < 5 && rc == 0; ++i) {
        t0 = now_ns();
        rc = b->run(model, ib.data(), nin, ob.data(), nout, 0);
        ms.push_back((now_ns() - t0) / 1e6);
    }
    CHECK(rc == 0, "repeated run");
    if (!ms.empty()) {
        std::sort(ms.begin(), ms.end());
        std::printf("     run first %.2f ms, median %.2f ms (5 runs)\n", first_ms, ms[2]);
    }

    onekvm_npu_model_stats_v1 st{};
    st.struct_size = sizeof(st);
    CHECK(b->stats(model, &st) == 0 && st.runs >= 6, "stats count runs");
    std::printf("     device memory %llu bytes\n",
                static_cast<unsigned long long>(st.device_memory_bytes));

    // Deadline in the past must not hang or report success with stale data.
    rc = b->run(model, ib.data(), nin, ob.data(), nout, 1);
    CHECK(rc == -ETIMEDOUT || rc == 0, "past deadline returns ETIMEDOUT (or finishes)");

    if (info.features & ONEKVM_NPU_FEATURE_CANCEL) {
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            b->cancel(model);
        });
        rc = b->run(model, ib.data(), nin, ob.data(), nout, 0);
        canceller.join();
        CHECK(rc == -ECANCELED || rc == 0, "cancel stops or lets a short run finish");
    }

    // Reference comparison.
    if (arg < argc && std::strcmp(argv[arg], "--") == 0) {
        ++arg;
        rc = b->run(model, ib.data(), nin, ob.data(), nout, 0);
        CHECK(rc == 0, "reference run");
        double tol = 1e-4;
        std::vector<const char *> expected;
        for (; arg < argc; ++arg)
            expected.push_back(argv[arg]);
        if (expected.size() == nout + 1) {
            tol = std::atof(expected.back());
            expected.pop_back();
        }
        for (uint32_t i = 0; i < nout && i < expected.size(); ++i) {
            const std::vector<char> want = read_file(expected[i]);
            bool same = want.size() == obuf[i].size();
            double max_err = 0;
            if (same && out[i].dtype == ONEKVM_NPU_DTYPE_F32) {
                const float *a = reinterpret_cast<const float *>(obuf[i].data());
                const float *e = reinterpret_cast<const float *>(want.data());
                for (size_t k = 0; k < want.size() / 4; ++k)
                    max_err = std::max(max_err, double(std::fabs(a[k] - e[k])));
                same = max_err <= tol;
            } else if (same) {
                same = std::memcmp(want.data(), obuf[i].data(), want.size()) == 0;
            }
            std::printf("     out[%u] max abs error %g (tol %g)\n", i, max_err, tol);
            CHECK(same, "output matches reference");
        }
    }

    b->unload(model);
    b->close(dev);
    dlclose(lib);
    std::printf(failures ? "conformance: %d failure(s)\n" : "conformance: ok\n", failures);
    return failures != 0;
}
