// SPDX-License-Identifier: MIT
// Conv specs: JSON input of rknpu-compile and deterministic test data.
#ifndef ONEKVM_RKNPU_SPEC_H
#define ONEKVM_RKNPU_SPEC_H

#include "compiler.h"
#include "json.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rknpu {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint32_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
    int32_t range(int32_t lo, int32_t hi) { return lo + int32_t(next() % uint32_t(hi - lo + 1)); }
};

// Random weights (full byte range) and biases (+-4096) from seed.
void random_coefficients(ConvModel &m, uint64_t seed);
std::vector<uint8_t> random_input(const rknpu_ref::ConvSpec &s, uint64_t seed);

// TFLite SAME padding for the spec's sizes and strides.
void same_padding(rknpu_ref::ConvSpec &s);

// JSON spec (format: docs/zh/rknpu-compiler.md). dir resolves file names.
std::string load_spec(const Json &j, const std::string &dir, ConvModel &m);
std::string load_spec_file(const std::string &path, ConvModel &m);

bool read_file(const std::string &path, std::vector<uint8_t> &out);
bool write_file(const std::string &path, const void *data, size_t size);

}  // namespace rknpu

#endif
