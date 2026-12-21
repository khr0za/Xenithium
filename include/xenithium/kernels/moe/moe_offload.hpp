// Decode routing after top-k selection. The inputs are the compacted rows, before a cold handle is published.
#pragma once

#include <cstdint>

namespace xenithium::kernels::splitmoe {

constexpr bool filter_active(int rows, int budget, float top_p) {
  return (rows >= 2 && budget > 0) || (top_p > 0.f && top_p < 1.f);
}

constexpr bool shadow_active(bool has_table, float threshold) {
  return has_table && threshold > 0.f && threshold <= 1.f;
}

// Router weights include the model's route scale. Compare the fraction of retained mass.
// Protect all ties for the strongest expert. A mask can contain both native and proxy rows.
template <class Route>
inline uint32_t proxy_rows(const Route &rt, int slot, float threshold, uint32_t live, int first) {
  uint32_t result = 0;
  for (uint32_t bits = live; bits; bits &= bits - 1u) {
    const int bit = __builtin_ctz(bits);
    const int r = first + bit;
    const float weight = rt.weight[r][slot];
    float sum = 0.f, strongest = 0.f;
    for (int j = 0; j < rt.row_n[r]; ++j) {
      const float w = rt.topw[r][j];
      sum += w;
      if (w > strongest) strongest = w;
    }
    if (weight < strongest && weight < threshold * sum) result |= 1u << bit;
  }
  return result;
}

struct DispatchMasks {
  uint32_t gpu, cpu, proxy;
};

template <class Route>
inline DispatchMasks split_slot(const Route &rt, int slot, bool cold, bool cached, float threshold, int word = 0) {
  const uint32_t live = word ? rt.mask_hi[0][slot] : rt.mask[slot];
  if (!cold) return {live, 0, 0};
  const uint32_t shadow = shadow_active(cached, threshold) ? proxy_rows(rt, slot, threshold, live, 32 * word) : 0u;
  return {0, live & ~shadow, shadow};
}

// Wide scratch stores the retained slots in ascending order, then the shared term.
template <class Route>
inline int proxy_entry(const Route &rt, int slot, int row, int shape, int topk) {
  if (shape <= 32) return slot * shape + row;
  int rank = 0;
  for (int j = 0; j < rt.row_n[row]; ++j) rank += rt.row_slot[row][j] < slot;
  return row * (topk + 1) + rank;
}

constexpr int hobbit_level(uint8_t packed, int index) {
  return 2 * ((packed >> (2 * index)) & 3) - 3;
}

}  // namespace xenithium::kernels::splitmoe
