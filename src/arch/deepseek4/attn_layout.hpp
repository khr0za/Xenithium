#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

#include "batch.hpp"
#include "pages.hpp"

namespace xenithium::arch::deepseek4 {

// Row offsets, independent of the vector width. CSA keeps two blocks in the
// compressor ring because each output overlaps the preceding block.
struct AttnLayout {
  int capacity, ratio;
  const int32_t *pages = nullptr;

  // Extra physical rows protect live history from a speculative suffix.
  // The logical attention span and completed-block count never grow.
  int extra = 0;
  constexpr int window_size() const { return kernels::kCsaWin + extra; }
  constexpr int window(int slot, int pos) const { return slot * window_size() + pos % window_size(); }
  constexpr int raw_begin(int pos) const { return pos < kernels::kCsaWin ? 0 : pos + 1 - kernels::kCsaWin; }
  constexpr int block_count(int pos) const { return ratio ? (pos + 1) / ratio : 0; }
  constexpr int compressed(int slot, int block) const {
    if (!pages) return slot * (capacity / ratio) + block;
    const int blocks = kPage / ratio;
    const int page = pages[slot * (capacity / kPage) + block / blocks];
    return page * blocks + block % blocks;
  }
  constexpr int ring_size() const { return (ratio == kCsaRatio ? 2 * ratio : ratio) + extra; }
  constexpr int ring(int slot, int pos) const { return slot * ring_size() + pos % ring_size(); }
};

// Prompt and verify rows are contiguous. Other rows use distinct slots. Negative
// results refer to committed history, which must survive until all reads end.
constexpr int chunk_row(int row, bool contiguous, int pos, int t) {
  if (!contiguous && t < pos) return -1;
  return row + t - pos;
}

// Each query sees its own causal prefix, even when the entire chunk has
// already written its compressed blocks. The window is committed last.
template <int D, int Top, class Raw, class Stored>
struct CausalKeys {
  AttnLayout layout;
  bool contiguous;
  const Raw *window, *raw;
  const Stored *blocks;
  const int32_t *selected;

  int count(StepRow row) const {
    if (row.slot < 0) return 0;
    const int complete = layout.block_count(row.pos);
    const int n = layout.ratio == kCsaRatio && complete > Top ? Top : complete;
    return row.pos + 1 - layout.raw_begin(row.pos) + n;
  }
  float get(int r, StepRow row, int j, int d) const {
    const int t = layout.raw_begin(row.pos) + j;
    if (t <= row.pos) {
      const int i = chunk_row(r, contiguous, row.pos, t);
      return float(i < 0 ? window[layout.window(row.slot, t) * D + d] : raw[i * D + d]);
    }
    const int b = t - row.pos - 1;
    const bool indexed = layout.ratio == kCsaRatio && layout.block_count(row.pos) > Top;
    const int block = indexed ? selected[r * Top + b] : b;
    return float(blocks[layout.compressed(row.slot, block) * D + d]);
  }
};

// Each CSA column pools the previous block's first half and the current
// block's second half. HCA has only the current block. Values and gates in
// the ring already include all processing from the previous chunk.
struct CompressorInput {
  AttnLayout layout;
  int dim;
  const float *values, *scores, *v, *s, *ape;

  float pool(StepRow row, int r, bool contiguous, int d) const {
    const int ratio = layout.ratio;
    const bool overlap = ratio == kCsaRatio;
    const int width = overlap ? 2 * dim : dim;
    const int start = row.pos + 1 - ratio;
    const int first = overlap && start ? start - ratio : start;
    auto read = [&](int t, bool score) {
      const int j = chunk_row(r, contiguous, row.pos, t);
      const int col = overlap && t >= start ? d + dim : d;
      if (j < 0) return (score ? scores : values)[layout.ring(row.slot, t) * width + col];
      const int a = j * width + col;
      return score ? s[a] + ape[(t % ratio) * width + col] : v[a];
    };
    float mx = read(first, true);
    for (int t = first + 1; t <= row.pos; ++t) mx = std::fmax(mx, read(t, true));
    float mass = 0.f, sum = 0.f;
    for (int t = first; t <= row.pos; ++t) {
      const float weight = std::exp(read(t, true) - mx);
      mass += weight;
      sum += weight * read(t, false);
    }
    return sum / mass;
  }
};

// The normalized compressed keys have unit RMS before the learned gain.
// Store them in unscaled E4M3FN with nearest-even rounding and saturation.
struct KvFp8 {
  uint8_t bits;
  KvFp8() = default;

  explicit KvFp8(float x) {
    const uint32_t word = std::bit_cast<uint32_t>(x);
    const uint32_t mag = word & 0x7fffffff;
    uint32_t code;
    if (mag < std::bit_cast<uint32_t>(0x1p-6f)) {
      // At 2^14, one float ULP equals the E4M3 subnormal step (2^-9).
      code = std::bit_cast<uint32_t>(std::bit_cast<float>(mag) + 0x1p14f) - std::bit_cast<uint32_t>(0x1p14f);
    } else if (mag >= std::bit_cast<uint32_t>(448.f)) {
      code = mag > 0x7f800000 ? 127 : 126;
    } else {
      const uint32_t rounded = mag + 0x7ffff + ((mag >> 20) & 1);
      code = (rounded >> 20) - ((127 - 7) << 3);
    }
    bits = static_cast<uint8_t>(((word >> 24) & 128) | code);
  }

  explicit operator float() const {
    const uint32_t mag = bits & 127;
    const uint32_t normal = mag == 127 ? 0x7fc00000 : (mag << 20) + ((127 - 7) << 23);
    const float x = mag < 8 ? static_cast<float>(mag) * 0x1p-9f : std::bit_cast<float>(normal);
    return bits & 128 ? -x : x;
  }
};
static_assert(sizeof(KvFp8) == 1);

}  // namespace xenithium::arch::deepseek4
