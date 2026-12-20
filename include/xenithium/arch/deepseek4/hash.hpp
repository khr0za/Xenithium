// Each token's six experts occupy one row of the pinned ffn_gate_tid2eid table.
#pragma once

#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::deepseek4 {

inline void validate_hash_route(const int32_t *ids, int topk, int experts) {
  for (int rank = 0; rank < topk; ++rank) {
    if (ids[rank] < 0 || ids[rank] >= experts)
      throw std::runtime_error("deepseek4: ffn_gate_tid2eid expert id outside the expert table");
    for (int j = 0; j < rank; ++j)
      if (ids[j] == ids[rank]) throw std::runtime_error("deepseek4: ffn_gate_tid2eid contains a repeated expert id");
  }
}

}  // namespace xenithium::arch::deepseek4
