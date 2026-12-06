// SPDX-License-Identifier: MIT
// rknpu-run: loads a .rkpu model on the onekvm_rknpu device (or the host
// emulator), runs it on raw NHWC inputs, checks that repeated runs agree,
// reports times and DMA counters and can dump every tensor for per-layer
// comparison with the integer model (rknpu-graph compare).
#include "emulator.h"
#include "runtime.h"

#include <sys/resource.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace rknpu;

namespace {

void usage()
{
    std::fprintf(stderr,
                 "usage: rknpu-run MODEL.rkpu INPUT.bin... [options]\n"
                 "  --emulate       run on the host emulator instead of " RKNPU_DEVICE_PATH "\n"
                 "  --repeat N      run N times; every run must give the same outputs (default 1)\n"
                 "  --out PREFIX    write output i to PREFIX<i>.bin\n"
                 "  --expect FILE   compare the next output with FILE (repeatable)\n"
                 "  --dump DIR      after the first run write every activation tensor to DIR/m<index>.bin\n"
                 "                  and list them in DIR/manifest.txt\n"
                 "  --times         print the time of every segment of the last run\n"
                 "  --raw DIR       after the first run write every device buffer to DIR/b<index>.bin (debugging)\n"
                 "  --prefill BYTE  fill every tensor buffer with BYTE before the first run (debugging)\n"
                 "  --no-fuse       run MERGE16 -> CONVERT chains op by op (implied by --dump)\n"
                 "exit: 0 ok, 1 failure or mismatch, 2 usage\n");
}

bool read_file(const std::string &path, std::vector<uint8_t> &out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool write_file(const std::string &path, const uint8_t *p, size_t n)
{
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = std::fwrite(p, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}

const char *cpu_kind(uint32_t k)
{
    switch (k) {
    case rkpu::CPU_CONVERT: return "convert";
    case rkpu::CPU_CONV: return "conv";
    case rkpu::CPU_AVG_POOL: return "avgpool";
    case rkpu::CPU_MAX_POOL: return "maxpool";
    case rkpu::CPU_ADD: return "add";
    case rkpu::CPU_CONCAT: return "concat";
    case rkpu::CPU_RESHAPE: return "reshape";
    case rkpu::CPU_SOFTMAX: return "softmax";
    case rkpu::CPU_MERGE16: return "merge16";
    case rkpu::CPU_CONV16: return "conv16";
    case rkpu::CPU_NORMALIZE: return "normalize";
    case rkpu::CPU_LUT16: return "lut16";
    case rkpu::CPU_ADD16: return "add16";
    case rkpu::CPU_MUL16: return "mul16";
    case rkpu::CPU_GAP16: return "gap16";
    case rkpu::CPU_RESIZE16: return "resize16";
    case rkpu::CPU_D2S16: return "d2s16";
    case rkpu::CPU_REQUANT16: return "requant16";
    case rkpu::CPU_CONCAT16: return "concat16";
    case rkpu::CPU_AVGPOOL16: return "avgpool16";
    case rkpu::CPU_QUANT16: return "quant16";
    case rkpu::CPU_LAYERNORM: return "layernorm";
    case rkpu::CPU_LINEAR: return "linear";
    case rkpu::CPU_MHA: return "mha";
    case rkpu::CPU_SWISH: return "swish";
    case rkpu::CPU_ADD_F32: return "add_f32";
    case rkpu::CPU_CTC_BEST16: return "ctc_best16";
    case CpuProfile::kFused: return "fused merge16..convert";
    default: return "?";
    }
}

}  // namespace

int main(int argc, char **argv)
{
    std::string model_path, out_prefix, dump_dir, raw_dir;
    int prefill = -1;
    std::vector<std::string> inputs, expects;
    bool emulate = false, times = false, fuse = true;
    long repeat = 1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "--emulate") {
            emulate = true;
        } else if (a == "--times") {
            times = true;
        } else if (a == "--no-fuse") {
            fuse = false;
        } else if (a == "--repeat" && (v = next())) {
            repeat = std::strtol(v, nullptr, 10);
        } else if (a == "--out" && (v = next())) {
            out_prefix = v;
        } else if (a == "--expect" && (v = next())) {
            expects.push_back(v);
        } else if (a == "--dump" && (v = next())) {
            dump_dir = v;
        } else if (a == "--raw" && (v = next())) {
            raw_dir = v;
        } else if (a == "--prefill" && (v = next())) {
            prefill = int(std::strtol(v, nullptr, 0)) & 0xff;
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            usage();
            return 2;
        } else if (model_path.empty()) {
            model_path = a;
        } else {
            inputs.push_back(a);
        }
    }
    if (model_path.empty() || repeat < 1) {
        usage();
        return 2;
    }

    std::vector<uint8_t> file;
    if (!read_file(model_path, file)) {
        std::fprintf(stderr, "cannot read %s\n", model_path.c_str());
        return 1;
    }
    std::unique_ptr<Device> dev;
    if (emulate) {
        dev.reset(new EmuDevice());
    } else if (int rc = open_kernel_device(RKNPU_DEVICE_PATH, dev)) {
        std::fprintf(stderr, "open %s: %s\n", RKNPU_DEVICE_PATH, std::strerror(-rc));
        return 1;
    }
    std::unique_ptr<LoadedModel> lm;
    std::string err;
    const uint64_t t_load = monotonic_ns();
    if (int rc = LoadedModel::load(*dev, file.data(), file.size(), lm, &err)) {
        std::fprintf(stderr, "load: %d %s\n", rc, err.c_str());
        return 1;
    }
    file = std::vector<uint8_t>();   // the runtime holds what it needs
    lm->set_fusion(fuse && dump_dir.empty());
    const rkpu::Model &m = lm->file();
    uint32_t npu_segs = 0, cpu_segs = 0;
    for (const auto &s : m.segments)
        (s.kind == rkpu::SEG_NPU ? npu_segs : cpu_segs)++;
    std::printf("model %s: segments %zu (npu %u, cpu %u), tasks %zu, cpu ops %zu (%zu fused chains%s); device "
                "memory %llu, host memory %llu; load %.1f ms\n",
                model_path.c_str(), m.segments.size(), npu_segs, cpu_segs, m.tasks.size(), m.cpu_ops.size(),
                lm->fused_chains(), fuse && dump_dir.empty() ? "" : ", off",
                (unsigned long long)lm->device_memory_bytes(), (unsigned long long)lm->host_memory_bytes(),
                double(monotonic_ns() - t_load) / 1e6);

    const auto &ind = lm->inputs();
    const auto &outd = lm->outputs();
    if (inputs.size() != ind.size()) {
        std::fprintf(stderr, "model has %zu inputs, %zu given\n", ind.size(), inputs.size());
        return 2;
    }
    std::vector<std::vector<uint8_t>> in_data(ind.size());
    std::vector<onekvm_npu_buffer_v1> ib(ind.size());
    for (size_t k = 0; k < ind.size(); k++) {
        if (!read_file(inputs[k], in_data[k]) || in_data[k].size() != ind[k].size_bytes) {
            std::fprintf(stderr, "%s: need %llu bytes for input %zu (%s)\n", inputs[k].c_str(),
                         (unsigned long long)ind[k].size_bytes, k, ind[k].name);
            return 1;
        }
        ib[k] = {uint32_t(sizeof(onekvm_npu_buffer_v1)), in_data[k].data(), in_data[k].size()};
    }
    std::vector<std::vector<uint8_t>> first(outd.size()), cur(outd.size());
    std::vector<onekvm_npu_buffer_v1> ob(outd.size());

    // Raw access to the device buffers (debugging): BO_TENSOR buffers are
    // prefilled, every buffer is written out after the first run.
    auto each_bo = [&](auto fn) -> bool {
        for (size_t b = 0; b < m.bos.size(); b++) {
            if (m.bos[b].kind == rkpu::BO_HOST)
                continue;
            const Bo &bo = lm->bos()[b];
            if (dev->prep_bo(bo, 0) || !fn(b, bo) || dev->fini_bo(bo))
                return false;
        }
        return true;
    };
    if (prefill >= 0 && !each_bo([&](size_t b, const Bo &bo) {
            if (m.bos[b].kind == rkpu::BO_TENSOR)
                std::memset(bo.map, prefill, size_t(bo.size));
            return true;
        })) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }

    int status = 0;
    double wall_min = 1e30, wall_max = 0, wall_sum = 0, hw_sum = 0;
    SubmitStats st, st_first;
    for (long r = 0; r < repeat; r++) {
        auto &dst = r ? cur : first;
        for (size_t k = 0; k < outd.size(); k++) {
            dst[k].assign(size_t(outd[k].size_bytes), 0);
            ob[k] = {uint32_t(sizeof(onekvm_npu_buffer_v1)), dst[k].data(), dst[k].size()};
        }
        const uint64_t t0 = monotonic_ns();
        const int rc = lm->run(ib.data(), uint32_t(ib.size()), ob.data(), uint32_t(ob.size()),
                               monotonic_ns() + 20000000000ull, &st);
        const double wall = double(monotonic_ns() - t0) / 1e6;
        if (rc) {
            std::fprintf(stderr, "run %ld: %d %s\n", r, rc, emulate ? static_cast<EmuDevice &>(*dev).last_error().c_str() : "");
            return 1;
        }
        wall_min = std::min(wall_min, wall);
        wall_max = std::max(wall_max, wall);
        wall_sum += wall;
        hw_sum += double(st.hw_time_ns) / 1e6;
        if (!r) {
            st_first = st;
            if (!raw_dir.empty() && !each_bo([&](size_t b, const Bo &bo) {
                    return write_file(raw_dir + "/b" + std::to_string(b) + ".bin", bo.map, size_t(bo.size));
                })) {
                std::fprintf(stderr, "raw dump failed\n");
                return 1;
            }
            if (!dump_dir.empty()) {
                std::string manifest;
                for (uint32_t t = 0; t < m.tensors.size(); t++) {
                    const rkpu::TensorEntry &te = m.tensors[t];
                    if (te.dtype == ONEKVM_NPU_DTYPE_I32)
                        continue;
                    const size_t n = size_t(te.dims[0] * te.dims[1] * te.dims[2] * te.dims[3]) *
                                     size_t(onekvm_npu_dtype_size(te.dtype));
                    std::vector<uint8_t> v(n);
                    if (lm->read_tensor(t, v.data()) ||
                        !write_file(dump_dir + "/m" + std::to_string(t) + ".bin", v.data(), n)) {
                        std::fprintf(stderr, "dump of tensor %u failed\n", t);
                        return 1;
                    }
                    char line[256];
                    std::snprintf(line, sizeof(line), "%u %lld %lld %lld %lld %s\n", t, (long long)te.dims[0],
                                  (long long)te.dims[1], (long long)te.dims[2], (long long)te.dims[3], te.name);
                    manifest += line;
                }
                if (!write_file(dump_dir + "/manifest.txt", reinterpret_cast<const uint8_t *>(manifest.data()),
                                manifest.size())) {
                    std::fprintf(stderr, "cannot write %s/manifest.txt\n", dump_dir.c_str());
                    return 1;
                }
            }
        } else {
            for (size_t k = 0; k < outd.size(); k++)
                if (cur[k] != first[k]) {
                    std::printf("run %ld: output %zu differs from the first run\n", r, k);
                    status = 1;
                }
            if (st.dma_data_read != st_first.dma_data_read || st.dma_weight_read != st_first.dma_weight_read ||
                st.dma_data_write != st_first.dma_data_write) {
                std::printf("run %ld: DMA counters %u/%u/%u differ from the first run\n", r, st.dma_data_read,
                            st.dma_weight_read, st.dma_data_write);
                status = 1;
            }
        }
    }
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::printf("runs %ld: wall ms min %.2f avg %.2f max %.2f, npu hw ms avg %.2f; dma rd %u wt %u wr %u; "
                "peak rss %ld KiB\n",
                repeat, wall_min, wall_sum / double(repeat), wall_max, hw_sum / double(repeat), st_first.dma_data_read,
                st_first.dma_weight_read, st_first.dma_data_write, ru.ru_maxrss);
    if (times) {
        double npu = 0, cpu = 0;
        const auto &tv = lm->last_times();
        for (size_t s = 0; s < tv.size(); s++) {
            const rkpu::SegmentEntry &se = m.segments[s];
            std::string what;
            if (se.kind == rkpu::SEG_CPU)
                for (uint32_t k = se.first; k < se.first + se.count; k++)
                    what += std::string(k == se.first ? "" : ",") + cpu_kind(m.cpu_ops[k].kind);
            else
                what = std::to_string(se.count) + " tasks";
            std::printf("  segment %zu %s %.3f ms%s%s\n", s, se.kind == rkpu::SEG_NPU ? "npu" : "cpu",
                        double(tv[s].ns) / 1e6,
                        se.kind == rkpu::SEG_NPU ? (" (hw " + std::to_string(tv[s].hw_ns / 1000) + " us)").c_str() : "",
                        (" " + what).c_str());
            (se.kind == rkpu::SEG_NPU ? npu : cpu) += double(tv[s].ns) / 1e6;
        }
        std::printf("  total npu segments %.2f ms, cpu segments %.2f ms\n", npu, cpu);
        const CpuProfile &pr = lm->last_profile();
        std::printf("  cpu: device reads %.2f ms (%.1f MB), device writes %.2f ms (%.1f MB), layout %.2f ms, "
                    "kernels %.2f ms\n",
                    double(pr.device_read_ns) / 1e6, double(pr.device_read_bytes) / 1e6, double(pr.device_write_ns) / 1e6,
                    double(pr.device_write_bytes) / 1e6, double(pr.layout_ns) / 1e6, double(pr.kernel_ns) / 1e6);
        for (uint32_t k = 0; k < CpuProfile::kKinds; k++)
            if (pr.kind_runs[k])
                std::printf("  cpu %s: %u ops, %.2f ms\n", cpu_kind(k), pr.kind_runs[k], double(pr.kind_ns[k]) / 1e6);
    }
    for (size_t k = 0; k < outd.size(); k++) {
        if (!out_prefix.empty() &&
            !write_file(out_prefix + std::to_string(k) + ".bin", first[k].data(), first[k].size())) {
            std::fprintf(stderr, "cannot write output %zu\n", k);
            return 1;
        }
        if (k < expects.size()) {
            std::vector<uint8_t> want;
            if (!read_file(expects[k], want) || want.size() != first[k].size()) {
                std::fprintf(stderr, "%s: size does not match output %zu\n", expects[k].c_str(), k);
                return 1;
            }
            size_t diff = 0;
            int maxd = 0;
            for (size_t i = 0; i < want.size(); i++)
                if (want[i] != first[k][i]) {
                    diff++;
                    maxd = std::max(maxd, std::abs(int(want[i]) - int(first[k][i])));
                }
            std::printf("output %zu: %s (%zu of %zu bytes differ, max %d)\n", k, diff ? "MISMATCH" : "match", diff,
                        want.size(), maxd);
            if (diff)
                status = 1;
        }
    }
    return status;
}
