#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::glm_dsa {

// One consecutive prompt or one token per active sequence. The same records
// address both the MLA and indexer caches, including on a graph replay.
inline int64_t prepare_segments(int32_t *records, const int64_t *positions, int slots, int64_t capacity,
                                const int *ids, int rows, bool batch) {
  const int segments = batch ? rows : 1;
  const int length = batch ? 1 : rows;
  uint32_t seen = 0;
  int64_t bound = 0;
  for (int i = 0; i < segments; ++i) {
    const int id = ids[i];
    if (id < 0 || id >= slots || (seen & (1u << id)))
      throw std::invalid_argument("glm_dsa model: duplicate or invalid slot");
    seen |= 1u << id;
    const int64_t end = positions[id] + length;
    if (end > capacity) throw std::runtime_error("glm_dsa model: step exceeds context");
    bound = std::max(bound, end);
    records[i * kernels::kSegRec + kernels::kSegSlot] = id;
    records[i * kernels::kSegRec + kernels::kSegPos] = static_cast<int32_t>(positions[id]);
  }
  return bound;
}

}  // namespace xenithium::arch::glm_dsa
