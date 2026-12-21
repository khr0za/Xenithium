// HOBBIT shadow weights. A block holds a little-endian BF16 scale and 32
// two-bit codes in column order, least significant first. Value = (2q - 3) * scale.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace xenithium::kernels::splitmoe {

inline constexpr size_t kHobbitBlockBytes = 10;

constexpr size_t hobbit_capacity(size_t free_bytes, size_t reserve, size_t table_bytes, size_t expert_bytes) {
  if (!expert_bytes || free_bytes <= reserve) return 0;
  const size_t room = std::min<size_t>(free_bytes - reserve, 512u << 20);
  return room > table_bytes ? (room - table_bytes) / expert_bytes : 0;
}

// The store owns placement. Pick only from its cold tail, round robin across local
// layers, with the most frequent remaining expert first in each layer.
template <class Hot>
inline std::vector<std::pair<int, int>> hobbit_picks(int first, int end, int experts, size_t capacity,
                                                      const std::vector<double> &rank, Hot hot) {
  std::vector<std::vector<int>> cold(end);
  for (int m = first; m < end; ++m) {
    for (int e = 0; e < experts; ++e)
      if (!hot(m, e)) cold[m].push_back(e);
    if (!rank.empty()) {
      const auto hits = [&](int e) { return std::max(0., rank[m * experts + e]); };
      std::stable_sort(cold[m].begin(), cold[m].end(), [&](int a, int b) { return hits(a) > hits(b); });
    }
  }
  std::vector<std::pair<int, int>> picks;
  for (size_t j = 0; j < static_cast<size_t>(experts) && picks.size() < capacity; ++j)
    for (int m = first; m < end && picks.size() < capacity; ++m)
      if (j < cold[m].size()) picks.emplace_back(m, cold[m][j]);
  return picks;
}

// Native MXFP4, one E8M0 byte and 16 pairs of E2M1 nibbles. For every
// split between the two output magnitudes, the least-squares scale is
// dot(x,q)/dot(q,q). Maximize dot(x,q)^2/dot(q,q) using integer half units.
inline void hobbit_pack_block(const uint8_t *src, uint8_t *dst) {
  constexpr unsigned levels[] = {0, 1, 2, 3, 4, 6, 8, 12};
  unsigned counts[8]{};
  for (int j = 1; j <= 16; ++j) {
    ++counts[src[j] & 7];
    ++counts[(src[j] >> 4) & 7];
  }
  unsigned dot = 0, norm = 32;
  for (unsigned i = 1; i <= 7; ++i) dot += levels[i] * counts[i];
  unsigned best = dot, best_norm = norm, cut = 8;
  for (unsigned i = 7; i > 0; --i) {
    dot += 2 * levels[i] * counts[i];
    norm += 8 * counts[i];
    if (dot * dot * best_norm > best * best * norm) {
      best = dot;
      best_norm = norm;
      cut = i;
    }
  }
  const float scale = std::ldexp(static_cast<float>(best) / best_norm, int(src[0]) - 128);
  uint32_t bits;
  std::memcpy(&bits, &scale, sizeof(bits));
  const uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
  const uint32_t bf = std::min(rounded, 0x7eaau);  // keep 3 * scale finite
  dst[0] = static_cast<uint8_t>(bf);
  dst[1] = static_cast<uint8_t>(bf >> 8);
  for (int j = 0; j < 8; ++j) {
    unsigned packed = 0;
    for (int t = 0; t < 4; ++t) {
      const unsigned n = (src[1 + 4 * (j % 4) + t] >> (4 * (j / 4))) & 15;
      const unsigned positive = 2 + ((n & 7) >= cut);
      // The symmetric codebook has no zero. Alternate the sign of zero
      // to avoid a positive offset on rows with many zero weights.
      const bool negative = (n & 7) == 0 ? (t & 1) != 0 : n >= 8;
      packed |= (negative ? 3 - positive : positive) << (2 * t);
    }
    dst[2 + j] = static_cast<uint8_t>(packed);
  }
}

}  // namespace xenithium::kernels::splitmoe
