// The host and TP8 loaders use one set of GGUF metadata and extent checks.
#pragma once

#include <cstring>
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

namespace xenithium::arch::deepseek41::spark {

struct Tensor {
  const uint8_t *data;
  uint32_t type;
  int rows, cols;
};

struct File {
  explicit File(const std::string &path);
  std::shared_ptr<const uint8_t> mapping;
  std::unordered_map<std::string, Tensor> tensors;
};

constexpr int cards = 8, H = DSpark::width, slice = H / cards, inter = 2304 / cards;
constexpr int local_vocab = DSpark::vocab / cards;
enum class Split { replicate, rows, columns, experts, taps };

// Matrix rows are flattened in GGUF order. Each expert has its own row
// partition. The feature projection has one column partition per tap.
struct Shard {
  Tensor src;
  int card;
  Split split;
  int ranks = cards;

  int rows() const { return split == Split::rows || split == Split::experts ? src.rows / ranks : src.rows; }
  int cols() const { return split == Split::columns || split == Split::taps ? src.cols / ranks : src.cols; }
  size_t stride(int n) const {
    switch (src.type) {
      case 8: return n / 32 * 34;
      case 39: return n / 32 * 17;
      case 30: return n * 2;
      default: return n * 4;
    }
  }
  size_t bytes() const { return rows() * stride(cols()); }

  void pack(uint8_t *out, bool native_q8 = false) const {
    const int group = split == Split::experts ? 2304 / ranks : rows();
    const int tap_bytes = H / ranks / 32 * 34;
    uint8_t taps[DSpark::taps * (H / 4 / 32 * 34)];
    for (int r = 0; r < rows(); ++r) {
      const int from = src.rows == rows() ? r : (r / group * ranks + card) * group + r % group;
      const auto *p = src.data + from * stride(src.cols);
      auto *dst = out + r * stride(cols());
      if (split == Split::taps) {
        for (int i = 0; i < DSpark::taps; ++i)
          std::memcpy(taps + i * tap_bytes, p + (i * ranks + card) * tap_bytes, tap_bytes);
        p = taps;
      } else if (split == Split::columns) {
        p += card * stride(cols());
      }
      if (src.type == 8 && !native_q8) kernels::i2_q8_pack_row(p, 0, cols(), dst);
      else std::memcpy(dst, p, stride(cols()));
    }
  }
};

}  // namespace xenithium::arch::deepseek41::spark
