// SPDX-License-Identifier: MIT
// Minimal ONNX model reader: decodes the protobuf of a ModelProto into plain
// structs for the QDQ importer. Only the graph structure is kept: nodes,
// attributes, initializers and the declared inputs, outputs and value_info.
// Producer, doc strings, metadata, model functions, training info and
// quantisation annotations are skipped.
//
// The file is untrusted: every length and count is bounds-checked, element
// counts must match the dims, and nothing recurses (subgraph attributes and
// non-tensor types are skipped), so malformed input ends in -EINVAL, never in
// an out-of-bounds read or an allocation larger than the data it holds.
#ifndef ONEKVM_RKNPU_ONNX_READER_H
#define ONEKVM_RKNPU_ONNX_READER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rknpu::onnx {

// TensorProto.DataType values the reader converts (onnx.proto).
enum DataType : int32_t {
    UNDEFINED = 0, FLOAT = 1, UINT8 = 2, INT8 = 3, UINT16 = 4, INT16 = 5, INT32 = 6, INT64 = 7,
    STRING = 8, BOOL = 9, FLOAT16 = 10, DOUBLE = 11, UINT32 = 12, UINT64 = 13,
};

// AttributeProto.AttributeType values (onnx.proto).
enum AttributeType : int32_t {
    ATTR_UNDEFINED = 0, ATTR_FLOAT = 1, ATTR_INT = 2, ATTR_STRING = 3, ATTR_TENSOR = 4, ATTR_GRAPH = 5,
    ATTR_FLOATS = 6, ATTR_INTS = 7, ATTR_STRINGS = 8, ATTR_TENSORS = 9, ATTR_GRAPHS = 10,
    ATTR_SPARSE_TENSOR = 11, ATTR_SPARSE_TENSORS = 12, ATTR_TYPE_PROTO = 13, ATTR_TYPE_PROTOS = 14,
};

// Bytes per element of the types above; 0 for STRING and anything else
// (complex, bfloat16, float8, 4-bit types: load() rejects such tensors).
size_t element_size(int32_t data_type);

struct Tensor {
    std::string name;
    int32_t data_type = 0;
    std::vector<int64_t> dims;   // all >= 0; empty = scalar (1 element)
    // Elements packed little-endian in element_size(data_type) bytes each,
    // whether the file used raw_data or the typed fields; empty for STRING.
    std::vector<uint8_t> raw;

    size_t elements() const;     // product of dims (load() checked it fits)
};

struct Attribute {
    std::string name;
    int32_t type = 0;            // AttributeType, as stored in the file
    float f = 0;
    int64_t i = 0;
    std::string s;
    std::vector<float> floats;
    std::vector<int64_t> ints;
    std::vector<std::string> strings;
    bool has_t = false;
    Tensor t;
    std::vector<Tensor> tensors;
    // GRAPH(S), SPARSE_TENSOR(S) and TYPE_PROTO(S) values are skipped: only
    // the type tells they were there.
};

struct Node {
    std::string name, op_type, domain;         // domain "" (or "ai.onnx") = default
    std::vector<std::string> input, output;    // "" = omitted optional input or output
    std::vector<Attribute> attrs;

    const Attribute *attr(const std::string &name) const;   // nullptr if absent
};

struct ValueInfo {
    std::string name;
    int32_t elem_type = 0;       // 0: no tensor type (missing or sequence/map/...)
    std::vector<int64_t> dims;   // -1: symbolic (dim_param) or unknown
    bool has_shape = false;      // false: rank unknown, dims empty
};

struct Model {
    int64_t ir_version = 0;
    std::vector<std::pair<std::string, int64_t>> opsets;   // (domain, version) in file order
    std::string graph_name;
    std::vector<Node> nodes;                                // file order
    std::vector<Tensor> initializers;
    std::vector<ValueInfo> inputs, outputs, value_info;

    const Tensor *initializer(const std::string &name) const;   // nullptr if absent
    // Version imported for a domain ("" and "ai.onnx" are the same); 0 if
    // the domain is not imported.
    int64_t opset(const std::string &domain = "") const;
};

// Parses a serialized ModelProto. Returns 0, -EINVAL (malformed: truncated
// or overlong varints, lengths past the end, wire-type groups, negative
// dims, element counts or raw_data sizes that do not match the dims, no
// graph) or -ENOTSUP (external data, sparse initializers, tensor segments,
// data types element_size() does not know); err explains. Repeated scalar
// fields are accepted packed and unpacked; unknown fields are skipped.
int load(const uint8_t *data, size_t size, Model &m, std::string *err);
// As load(); -ENOENT / -EIO when the file cannot be read.
int load_file(const std::string &path, Model &m, std::string *err);

// FNV-1a 64 of a byte string (the hash dump() prints).
uint64_t fnv1a64(const uint8_t *data, size_t size);

// Canonical text of a model, one item per line, for tests and debugging:
//   ir_version <n>
//   opset "<domain>" <version>                      per opset_import, file order
//   graph "<name>"
//   input|output|value_info "<name>" <elem_type> <dims>
//   initializer <tensor>
//   node "<op_type>" "<domain>" "<name>" in [<names>] out [<names>]
//   attr "<name>" <type> <value>                    after its node, file order
// <dims> is [d0,d1,...] (-1 = symbolic/unknown) or ? without a shape.
// <tensor> is "<name>" <data_type> [dims] <elements> <fnv1a64 of raw, 16 hex>.
// <value> by attribute type: FLOAT f <%.9g>, INT i <n>, STRING s "<bytes>",
// TENSOR t <tensor>, FLOATS floats [..], INTS ints [..], STRINGS
// strings ["..",..], TENSORS tensors [<tensor>; <tensor>]; nothing else.
// Strings are quoted with \", \\ and \xNN for bytes outside printable ASCII.
std::string dump(const Model &m);

}  // namespace rknpu::onnx

#endif
