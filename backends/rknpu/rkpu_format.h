// SPDX-License-Identifier: MIT
// OneKVM RKNPU model file (.rkpu), written by tools/rknpu-compile and loaded
// by the rknpu backend. Layout and rules: docs/zh/rknpu-model-format.md.
//
// All integers little-endian. A file is a 64-byte header, a section table
// and section payloads; table entries carry their own entry_size so readers
// accept newer files whose entries grew at the end.
#ifndef ONEKVM_RKPU_FORMAT_H
#define ONEKVM_RKPU_FORMAT_H

#include <cstdint>
#include <string>
#include <vector>

namespace rknpu_ref {
struct ConvSpec;
}

namespace rkpu {

constexpr char kMagic[8] = {'O', 'K', 'R', 'K', 'N', 'P', 'U', '\0'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kNameMax = 64;
constexpr uint32_t kDimsMax = 8;

enum Soc : uint32_t { SOC_UNKNOWN = 0, SOC_RV1106 = 1, SOC_RK3588 = 2 };

enum SectionType : uint32_t {
    SEC_BOS = 1,       // BoEntry[]
    SEC_TENSORS = 2,   // TensorEntry[]
    SEC_TASKS = 3,     // TaskEntry[]
    SEC_RELOCS = 4,    // RelocEntry[]
    SEC_SEGMENTS = 5,  // SegmentEntry[]
    SEC_BO_LISTS = 6,  // uint32_t[] referenced by segments
    SEC_CPU_OPS = 7,   // CpuOpEntry[]
    SEC_DATA = 8,      // bytes: BO initial contents
    SEC_NOTES = 9,     // UTF-8 text: compiler, SoC parameters, summary
    SEC_CHANNEL_MAP = 10,  // uint32_t[]: sources of stored channels
    SEC_CPU_ARGS = 11,     // uint32_t[]: tensor indices of CPU operators
};

struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    uint32_t soc;                 // enum Soc
    uint32_t flags;               // 0
    uint32_t section_count;
    uint32_t section_entry_size;  // sizeof(SectionEntry)
    uint64_t section_table_offset;
    uint64_t file_size;
    // PC front-end parameters the regcmds were generated for; the backend
    // compares them with what the driver reports.
    uint32_t pc_data_amount_scale;
    uint32_t pc_task_number_bits;
    uint32_t dma_address_bits;
    uint32_t regcmd_align;
};
static_assert(sizeof(FileHeader) == 64, "FileHeader layout");

struct SectionEntry {
    uint32_t type;        // enum SectionType
    uint32_t entry_size;  // bytes per entry, 1 for byte sections
    uint32_t count;
    uint32_t reserved;
    uint64_t offset;      // from file start
    uint64_t size;        // entry_size * count
};
static_assert(sizeof(SectionEntry) == 32, "SectionEntry layout");

// BO_HOST: memory the runtime allocates for CPU operators; never given to
// the NPU (no task, relocation or segment BO list may name it).
enum BoKind : uint32_t { BO_REGCMD = 1, BO_WEIGHTS = 2, BO_BIASES = 3, BO_TENSOR = 4, BO_HOST = 5 };

struct BoEntry {
    uint32_t kind;          // enum BoKind
    uint32_t flags;         // 0
    uint64_t size;          // bytes the device buffer must hold
    uint32_t align;         // required DMA address alignment
    uint32_t reserved;
    uint64_t init_offset;   // in SEC_DATA
    uint64_t init_size;     // <= size; the rest is zero
    uint64_t reserved2;
};
static_assert(sizeof(BoEntry) == 48, "BoEntry layout");

enum TensorIo : uint32_t { IO_INTERNAL = 0, IO_INPUT = 1, IO_OUTPUT = 2 };
enum NpuFormat : uint32_t { FMT_NC1HWC2 = 1, FMT_NHWC = 2 };

// A tensor as callers see it (NHWC, dtype, quantisation) and where it lives.
// FMT_NC1HWC2 (in a BO_TENSOR): c2 channels per atom, int8 values (u8
// tensors are stored with 0x80 flipped); stored bytes no element maps to
// (padding channels, border rows and columns) hold pad_value.
// FMT_NHWC (in a BO_HOST): plain NHWC bytes of the dtype (u8 not flipped,
// i32 little-endian), size = elements x dtype size; c2, surfaces, strides,
// pad_value, origin and channel map are 0. Internal FMT_NHWC tensors with
// BO initial contents are constants (CPU convolution weights and biases).
struct TensorEntry {
    char name[kNameMax];
    uint32_t io;             // enum TensorIo
    uint32_t io_index;
    uint32_t dtype;          // onekvm_npu_dtype_v1: U8 or I8
    uint32_t ndim;           // 4 (NHWC)
    int64_t dims[kDimsMax];
    float scale;
    int32_t zero_point;      // in the dtype's domain
    uint32_t bo;
    uint32_t format;         // enum NpuFormat
    uint64_t offset;         // byte offset in the BO
    uint64_t size;           // bytes the NPU may touch from offset
    uint32_t c2;             // channels per atom
    uint32_t surfaces;       // C1: number of c2-channel surfaces stored
    uint64_t line_stride;    // bytes between rows
    uint64_t surface_stride; // bytes between surfaces
    int32_t pad_value;       // int8 value of padding channels (and of the border)
    uint32_t origin;         // pad_left << 16 | pad_top: where element (0, 0) sits in
                             // the stored rows
    // 0 stores element channel c as stored channel c. Otherwise stored
    // channel i < chan_map_count is filled as SEC_CHANNEL_MAP[
    // chan_map_first + i] says and channels past chan_map_count hold
    // pad_value; every element channel appears at least once (reading the
    // tensor takes its first occurrence).
    uint32_t chan_map_first;
    uint32_t chan_map_count;
};
static_assert(sizeof(TensorEntry) == 216, "TensorEntry layout");

// SEC_CHANNEL_MAP entry: an element channel (< dims[3]) copied into the
// element area, pad_value in the border; kChanConst | uint8_t(v): the int8
// constant v at every stored position, border included; kChanPad:
// pad_value everywhere.
constexpr uint32_t kChanConst = 0x80000000u;
constexpr uint32_t kChanPad = 0x40000000u;

enum CpuOpKind : uint32_t {
    CPU_CONVERT = 1,    // 1 -> 1: same dims, dtype and quantisation; any formats
    CPU_CONV = 2,       // input, weights, bias (kNoTensor: none) -> output (TFLite conv)
    CPU_AVG_POOL = 3,   // 1 -> 1
    CPU_MAX_POOL = 4,   // 1 -> 1
    CPU_ADD = 5,        // 2 -> 1, same dims
    CPU_CONCAT = 6,     // n -> 1 along P_AXIS
    CPU_RESHAPE = 7,    // 1 -> 1: same element count, dtype and quantisation
    CPU_SOFTMAX = 8,    // 1 -> 1 over the channel dimension
    // 16-bit graphs (cpu_ops16.h): i16 NHWC tensors unless noted; zero
    // points come from the tensors.
    CPU_MERGE16 = 9,    // lo, hi (the i8 output passes of a 16-bit NPU conv, one layout) -> output
                        // (merge16_n); P_CLAMP
    CPU_CONV16 = 10,    // input, weights (i16 OHWI, 1HWC when P_DEPTHWISE), bias (i32 or kNoTensor)
                        // -> output (conv16); strides, pads, P_CVT_SCALE, P_CVT_SHIFT, P_CLAMP
    CPU_NORMALIZE = 11, // x (u8), tables (i16, C x 256) -> output (normalize_u8)
    CPU_LUT16 = 12,     // x, table (i16 or f32, 32768 entries) -> output of the table's dtype
    CPU_ADD16 = 13,     // a, b (same dims) -> output (add16); P_M0, P_M1, P_K, P_CLAMP
    CPU_MUL16 = 14,     // x [1,H,W,C], s [1,1,1,C] -> output (mul16_channel); P_M0, P_K
    CPU_GAP16 = 15,     // [1,H,W,C] -> [1,1,1,C] (global_avg_pool16); P_M0, P_K
    CPU_RESIZE16 = 16,  // nearest, integer factors from the dims; one quantisation
    CPU_D2S16 = 17,     // DepthToSpace CRD, block P_BLOCK; one quantisation
    CPU_REQUANT16 = 18, // 1 -> 1 (requant16); P_M0, P_K
    CPU_CONCAT16 = 19,  // n -> 1 along channels; one quantisation
    // Float and mixed kinds (cpu_opsf.h); f32 tensors are row-major with
    // the last dimension (dims[3]) as the vector length c.
    CPU_AVGPOOL16 = 20, // [1,H,W,C] -> [1,OH,OW,C] (avg_pool16), no padding; strides, filter,
                        // P_POOL_M, P_POOL_K
    CPU_QUANT16 = 21,   // f32 -> i16 of as many elements (quant16_f32 with the output's quantisation)
    CPU_LAYERNORM = 22, // x, gamma, beta (f32 [c]) -> f32 of x's dims (layernorm_f32); P_EPS
    CPU_LINEAR = 23,    // x [1,1,R,K], w (f32 [1,1,N,K]), bias (f32 [N] or kNoTensor) -> f32 [1,1,R,N]
                        // (linear_f32)
    CPU_MHA = 24,       // qkv f32 [1,1,T,3D] -> f32 [1,1,T,D] (mha_f32); P_HEADS, P_SCALE
    CPU_SWISH = 25,     // f32 -> f32, same dims (swish_f32)
    CPU_ADD_F32 = 26,   // a, b f32 (same dims) -> f32 (add_f32)
    CPU_CTC_BEST16 = 27,// x i16 [1,H,W,C], table (f32, 32768) -> prob, index (two outputs, f32
                        // [1,H,W,1]) (ctc_best16)
};
constexpr uint32_t kNoTensor = 0xffffffffu;

// params[] of a CpuOpEntry. CONV: strides, pads, P_ACT, P_DEPTHWISE (weights
// OHWI, or 1HWC when set). Pools: strides, pads (bottom/right only size the
// output), filter, P_ACT. ADD: P_ACT. CONCAT: P_AXIS (1..3, NHWC). SOFTMAX:
// P_BETA (float bits). P_ACT holds rknpu_ref::Activation.
// 16-bit kinds: P_M0, P_M1 multipliers (>= 0) with the common shift P_K
// (0..62); P_CLAMP = uint16(lo) | hi << 16, kQ16Min <= lo <= hi <= kQ16Max;
// CONV16 also uses the strides, pads and P_DEPTHWISE above. AVGPOOL16:
// strides and filter as above, multiplier P_POOL_M with shift P_POOL_K.
// Float values (P_EPS, P_SCALE) are float bits; P_HEADS divides D.
enum CpuParam : uint32_t {
    P_STRIDE_H = 0, P_STRIDE_W, P_PAD_TOP, P_PAD_LEFT, P_PAD_BOTTOM, P_PAD_RIGHT,
    P_FILTER_H, P_FILTER_W, P_ACT, P_DEPTHWISE,
    P_AXIS = 0, P_BETA = 0,
    P_M0 = 0, P_M1 = 1, P_K = 2, P_BLOCK = 0,
    P_CVT_SCALE = 6, P_CVT_SHIFT = 7, P_CLAMP = 8,
    P_POOL_M = 8, P_POOL_K = 9,
    P_EPS = 0, P_HEADS = 0, P_SCALE = 1,
};

inline int32_t clamp_param(int32_t lo, int32_t hi) { return int32_t(uint32_t(uint16_t(lo)) | uint32_t(hi) << 16); }
inline int32_t clamp_lo(int32_t p) { return int16_t(uint16_t(uint32_t(p) & 0xffff)); }
inline int32_t clamp_hi(int32_t p) { return int16_t(uint16_t(uint32_t(p) >> 16)); }

// A CPU operator: SEC_CPU_ARGS[args_first ..] holds in_count input tensors,
// then out_count outputs (1; 2 for CTC_BEST16). All tensors are FMT_NHWC
// except CONVERT's and MERGE16's inputs.
struct CpuOpEntry {
    uint32_t kind;          // enum CpuOpKind
    uint32_t flags;         // 0
    uint32_t args_first;
    uint32_t in_count;
    uint32_t out_count;
    uint32_t reserved;
    int32_t params[10];
};
static_assert(sizeof(CpuOpEntry) == 64, "CpuOpEntry layout");

struct TaskEntry {
    uint32_t segment;
    uint32_t regcmd_bo;
    uint32_t regcmd_offset;  // bytes, multiple of regcmd_align
    uint32_t regcmd_count;   // 64-bit commands, including the PC tail
    uint32_t int_mask;       // completion interrupt bits
    uint32_t flags;          // 0
};
static_assert(sizeof(TaskEntry) == 24, "TaskEntry layout");

// RELOC_REGCMD_VALUE: the 64-bit regcmd entry at `offset` of BO `bo` gets
// its value field (bits 16..47) set to the low 32 bits of
// dma_address(target_bo) + addend. The template value field is zero.
enum RelocType : uint32_t { RELOC_REGCMD_VALUE = 1 };

struct RelocEntry {
    uint32_t type;
    uint32_t bo;
    uint64_t offset;
    uint32_t target_bo;
    uint32_t reserved;
    uint64_t addend;
};
static_assert(sizeof(RelocEntry) == 32, "RelocEntry layout");

enum SegmentKind : uint32_t { SEG_NPU = 1, SEG_CPU = 2 };

// NPU segment: tasks [first, first + count) submitted as one job; the BO
// list at bo_list holds in_count BOs the job reads, then out_count it writes.
// CPU segment: CPU operators [first, first + count) in order; bo_list,
// in_count and out_count are 0. Segments run in table order.
struct SegmentEntry {
    uint32_t kind;
    uint32_t first;
    uint32_t count;
    uint32_t bo_list;
    uint32_t in_count;
    uint32_t out_count;
    uint32_t reserved[2];
};
static_assert(sizeof(SegmentEntry) == 32, "SegmentEntry layout");

struct Model {
    uint32_t soc = SOC_UNKNOWN;
    uint32_t pc_data_amount_scale = 0;
    uint32_t pc_task_number_bits = 0;
    uint32_t dma_address_bits = 32;
    uint32_t regcmd_align = 64;
    std::vector<BoEntry> bos;
    std::vector<TensorEntry> tensors;
    std::vector<TaskEntry> tasks;
    std::vector<RelocEntry> relocs;
    std::vector<SegmentEntry> segments;
    std::vector<uint32_t> bo_lists;
    std::vector<uint32_t> chan_map;
    std::vector<CpuOpEntry> cpu_ops;
    std::vector<uint32_t> cpu_args;
    std::vector<uint8_t> data;
    std::string notes;
    // parse(..., borrow_data): the data section stays in the caller's buffer
    // (data is empty) while that buffer lives.
    const uint8_t *data_view = nullptr;
    uint64_t data_view_size = 0;

    const uint8_t *data_bytes() const { return data_view ? data_view : data.data(); }
    uint64_t data_size() const { return data_view ? data_view_size : data.size(); }
};

std::vector<uint8_t> serialize(const Model &m);

// Parses and checks internal consistency (bounds, indices, alignment).
// Returns 0, -EINVAL for a malformed file, -ENOTSUP for a valid file this
// reader cannot run (newer version, CPU segments...). err gets a reason.
// borrow_data: point at the data section in `data` instead of copying it.
int parse(const uint8_t *data, uint64_t size, Model &m, std::string *err, bool borrow_data = false);

// Static checks shared by parse() and the compiler.
int validate(const Model &m, std::string *err);

const char *soc_name(uint32_t soc);

// ConvSpec of a CPU_CONV operator (call after validate()).
void cpu_conv_spec(const Model &m, const CpuOpEntry &op, rknpu_ref::ConvSpec &cs);

// Bytes of 64-bit commands the PC fetches for regcmd_count commands.
inline uint64_t fetch_bytes(uint32_t count, uint32_t scale)
{
    const uint64_t beats = (uint64_t(count) + scale - 1) / scale;
    return beats * scale * 8;
}

}  // namespace rkpu

#endif
