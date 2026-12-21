// Xenithium · GGUF reader: a split file set (NAME-0000k-of-0000n.gguf) or one file, read in place.
// Gives the metadata (key/value), the tensor table (name, ggml type, dims, shard, absolute data offset, bytes),
// and fp32 row decoders for the dense types (from llama.cpp's ggml-quants.c). The IQ expert types are decoded by
// kernels::iq_dequant_row (moe_iq.hpp).
// Dims are in GGUF order: dims[0] is the row length (the contiguous axis). A safetensors shape is the reverse.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xenithium::model {

// ggml_type ids as written in the file (ggml.h).
enum class GgmlType : uint32_t {
  f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8, q8_1 = 9,
  q2_k = 10, q3_k = 11, q4_k = 12, q5_k = 13, q6_k = 14, q8_k = 15,
  iq2_xxs = 16, iq2_xs = 17, iq3_xxs = 18, iq1_s = 19, iq4_nl = 20, iq3_s = 21, iq2_s = 22, iq4_xs = 23,
  i8 = 24, i16 = 25, i32 = 26, i64 = 27, f64 = 28, iq1_m = 29, bf16 = 30, mxfp4 = 39, mxfp8 = 43,
};

const char *ggml_type_name(GgmlType t);   // "q4_k", ...; "?" for an id not in the table
int ggml_block_elems(GgmlType t);         // weights in one block (1 for f32/f16/bf16); 0 when unknown
int ggml_block_bytes(GgmlType t);         // bytes of one block; 0 when unknown
// Bytes of a row of n weights (n % block_elems == 0).
uint64_t ggml_row_bytes(GgmlType t, int64_t n);

// One metadata value. Scalars: `i` (integers and bool), `f` (floats, and the integers as double), `s` (string).
// Arrays: `arr_type` is the element type and one of `strs`, `ints`, `nums` holds the elements.
struct GgufValue {
  enum Kind : uint32_t { u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, boolean = 7, string = 8, array = 9, u64 = 10, i64 = 11, f64 = 12 };
  Kind kind = u8, arr_type = u8;
  int64_t i = 0;
  double f = 0;
  std::string s;
  std::vector<std::string> strs;
  std::vector<int64_t> ints;
  std::vector<double> nums;
};

struct GgufTensor {
  std::string name;
  GgmlType type = GgmlType::f32;
  std::vector<int64_t> dims;  // GGUF order: dims[0] = row length
  uint32_t shard = 0;         // index into GgufModel::shards
  uint64_t offset = 0;        // absolute file offset of the first byte
  uint64_t bytes = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (const int64_t d : dims) n *= d;
    return n;
  }
  int64_t row_elems() const { return dims.empty() ? 1 : dims[0]; }
  int64_t rows() const { return numel() / row_elems(); }
  uint64_t row_bytes() const { return ggml_row_bytes(type, row_elems()); }
};

struct GgufShard {
  std::string path;            // absolute
  uint64_t file_bytes = 0;
  int64_t mtime = 0;           // seconds (st_mtime)
  uint64_t data_offset = 0;    // start of the tensor data section
  uint64_t header_hash = 0;    // FNV-1a 64 of bytes [0, data_offset)
  size_t tensors = 0;
};

class GgufModel {
 public:
  // `path`: a directory with one split set (or one .gguf file), a .gguf file, or any shard of a split set (then all
  // shards of that set are opened). Throws std::runtime_error on a malformed file or a missing shard.
  static GgufModel open(const std::string &path);

  const std::vector<GgufShard> &shards() const { return shards_; }
  const std::vector<GgufTensor> &tensors() const { return tensors_; }
  const GgufTensor *find(std::string_view name) const;
  const GgufTensor &at(std::string_view name) const;  // throws when absent

  // Metadata of the first shard (the split set repeats only split.* keys in the others).
  const std::vector<std::pair<std::string, GgufValue>> &kv() const { return kv_; }
  const GgufValue *get(std::string_view key) const;
  // Typed lookups; throw when absent or of another kind (ints accept any integer kind, nums any number kind).
  int64_t get_int(std::string_view key) const;
  double get_num(std::string_view key) const;
  const std::string &get_str(std::string_view key) const;
  const std::vector<std::string> &get_strs(std::string_view key) const;
  const std::vector<int64_t> &get_ints(std::string_view key) const;
  const std::vector<double> &get_nums(std::string_view key) const;
  int64_t get_int(std::string_view key, int64_t dflt) const;
  double get_num(std::string_view key, double dflt) const;

  // pread of bytes [off, off + bytes) of a tensor's data (relative to the tensor's first byte).
  void read(const GgufTensor &t, uint64_t off, uint64_t bytes, void *dst) const;
  // Rows [r0, r0 + n) of a 2-D view (dims[0] x rows()) decoded to fp32: dst holds n x row_elems() floats.
  // Types: f32, f16, bf16, q8_0, q4_k, q5_k, q6_k, q2_k, q3_k, mxfp4, mxfp8.
  void read_rows_f32(const GgufTensor &t, int64_t r0, int64_t n, float *dst) const;

  GgufModel() = default;
  GgufModel(GgufModel &&) noexcept;
  GgufModel &operator=(GgufModel &&) noexcept;
  GgufModel(const GgufModel &) = delete;
  GgufModel &operator=(const GgufModel &) = delete;
  ~GgufModel();

 private:
  std::vector<GgufShard> shards_;
  std::vector<int> fds_;
  std::vector<GgufTensor> tensors_;
  std::vector<std::pair<std::string, GgufValue>> kv_;
  std::unordered_map<std::string, uint32_t> by_name_, kv_index_;
};

// Decode n weights of type t (n % block_elems == 0) to fp32 with the values of llama.cpp's dequantize_row_*.
// Throws std::runtime_error for a type without a decoder here.
void gguf_dequant_row(GgmlType t, const void *src, float *dst, int64_t n);

}  // namespace xenithium::model
