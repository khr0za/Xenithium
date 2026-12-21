// Lossless GGML MXFP4 tensor storage. The caller supplies the block count from the tensor shape.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace xenithium::kernels::splitmoe {

// DMA payload in bytes, N blocks:
//   E2M1[16*N], scales[N] or indices[ceil(N/4)] + exceptions[5*M], palette[4], mode[1].
// Mode 0 stores raw scales. Mode 1 packs four indices per byte, low bits first.
// Mode 2 uses the same indices. Index 3 means palette[3] unless the block has
// an exception. Each exception stores a little-endian block number and the original scale.
class Mxfp4Palette {
 public:
  std::span<const std::uint8_t> bytes() const { return data_; }
  std::size_t storage_bytes() const { return data_.size(); }
  std::size_t blocks() const { return n_; }
  bool raw() const { return data_.back() == 0; }
  std::size_t exceptions() const {
    return raw() ? 0 : (data_.size() - 5 - records_offset()) / 5;
  }

  std::uint8_t scale(std::size_t i) const {
    if (i >= n_) throw std::out_of_range("MXFP4 block");
    if (raw()) return data_[16 * n_ + i];
    const auto code = index(i);
    if (code == 3 && data_.back() == 2) {
      std::size_t first = 0, last = exceptions();
      while (first < last) {
        const auto mid = first + (last - first) / 2;
        const auto block = exception_block(mid);
        if (block == i) return data_[records_offset() + 5 * mid + 4];
        if (block < i) first = mid + 1;
        else last = mid;
      }
    }
    return data_[data_.size() - 5 + code];
  }

  std::vector<std::uint8_t> unpack() const {
    std::vector<std::uint8_t> out(17 * n_);
    const auto *palette = data_.data() + data_.size() - 5;
    for (std::size_t i = 0; i < n_; ++i) {
      out[17 * i] = raw() ? data_[16 * n_ + i] : palette[index(i)];
      std::memcpy(out.data() + 17 * i + 1, data_.data() + 16 * i, 16);
    }
    for (std::size_t j = 0; j < exceptions(); ++j)
      out[17 * exception_block(j)] = data_[records_offset() + 5 * j + 4];
    return out;
  }

 private:
  friend Mxfp4Palette pack_mxfp4(std::span<const std::uint8_t>);
  explicit Mxfp4Palette(std::size_t n) : n_(n) {}
  std::size_t records_offset() const { return 16 * n_ + (n_ + 3) / 4; }
  unsigned index(std::size_t i) const { return (data_[16 * n_ + i / 4] >> (2 * (i % 4))) & 3u; }
  std::size_t exception_block(std::size_t j) const {
    const auto *p = data_.data() + records_offset() + 5 * j;
    return p[0] | (std::uint32_t{p[1]} << 8) | (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
  }
  std::size_t n_;
  std::vector<std::uint8_t> data_;
};

inline Mxfp4Palette pack_mxfp4(std::span<const std::uint8_t> ggml) {
  if (ggml.size() % 17) throw std::invalid_argument("Incomplete MXFP4 block");
  const std::size_t n = ggml.size() / 17;
  std::array<std::size_t, 256> counts{};
  for (std::size_t i = 0; i < n; ++i) ++counts[ggml[17 * i]];
  std::array<std::uint8_t, 256> order, code;
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + 4, order.end(), [&](auto a, auto b) {
    return counts[a] == counts[b] ? a < b : counts[a] > counts[b];
  });
  code.fill(4);
  std::size_t misses = n;
  for (std::uint8_t j = 0; j < 4; ++j) {
    code[order[j]] = j;
    misses -= counts[order[j]];
  }

  Mxfp4Palette out(n);
  const auto packed = out.records_offset() + 5 * misses;
  const bool raw = packed >= ggml.size() || (misses && n > std::numeric_limits<std::uint32_t>::max());
  const auto payload = raw ? ggml.size() : packed;
  out.data_.resize(payload + 5);
  std::copy_n(order.begin(), 4, out.data_.data() + payload);
  out.data_.back() = raw ? 0 : (misses ? 2 : 1);
  auto pos = out.records_offset();
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(out.data_.data() + 16 * i, ggml.data() + 17 * i + 1, 16);
    const auto e = ggml[17 * i];
    if (raw) {
      out.data_[16 * n + i] = e;
      continue;
    }
    const auto c = code[e];
    out.data_[16 * n + i / 4] |= static_cast<std::uint8_t>((c == 4 ? 3 : c) << (2 * (i % 4)));
    if (c == 4) {
      for (int shift = 0; shift < 32; shift += 8)
        out.data_[pos++] = static_cast<std::uint8_t>(i >> shift);
      out.data_[pos++] = e;
    }
  }
  return out;
}

}  // namespace xenithium::kernels::splitmoe
