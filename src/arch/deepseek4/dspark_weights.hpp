// DSpark TP8 weight layout.
#pragma once

#include <cstring>
#include "dspark.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

namespace xenithium::arch::deepseek4::spark {

constexpr int cards = 8, H = DSpark::width, slice = H / cards, inter = 2048 / cards;
constexpr int local_vocab = DSpark::vocab / cards;
enum class Split { replicate, rows, columns, experts, taps };

// Matrix rows are flattened in GGUF order. Each expert has its own row
// partition. The feature projection has one column partition per tap.
struct Shard {
  Tensor src;
  int card;
  Split split;

  int rows() const { return split == Split::rows || split == Split::experts ? src.rows / cards : src.rows; }
  int cols() const { return split == Split::columns || split == Split::taps ? src.cols / cards : src.cols; }
  size_t stride(int n) const {
    switch (src.type) {
      case 8: return n / 32 * 34;
      case 39: return n / 32 * 17;
      case 30: return n * 2;
      default: return n * 4;
    }
  }
  size_t bytes() const { return rows() * stride(cols()); }

  void pack(uint8_t *out) const {
    const int group = split == Split::experts ? inter : rows();
    constexpr int tap_bytes = slice / 32 * 34;
    uint8_t taps[DSpark::taps * tap_bytes];
    for (int r = 0; r < rows(); ++r) {
      const int from = src.rows == rows() ? r : (r / group * cards + card) * group + r % group;
      const auto *p = src.data + from * stride(src.cols);
      auto *dst = out + r * stride(cols());
      if (split == Split::taps) {
        for (int i = 0; i < DSpark::taps; ++i)
          std::memcpy(taps + i * tap_bytes, p + (i * cards + card) * tap_bytes, tap_bytes);
        p = taps;
      } else if (split == Split::columns) {
        p += card * stride(cols());
      }
      if (src.type == 8) kernels::i2_q8_pack_row(p, 0, cols(), dst);
      else std::memcpy(dst, p, stride(cols()));
    }
  }
};

}  // namespace xenithium::arch::deepseek4::spark
