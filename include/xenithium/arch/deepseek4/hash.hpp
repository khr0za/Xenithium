// DeepSeek-V4's token-to-expert table selects the experts, but their weights still come from the router.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::deepseek4 {

inline void hash_route_bias(const int32_t *ids, int topk, float *bias, int experts) {
  // moe_decode selects by sqrt(softplus(logit)) + bias and weights by the unbiased score. Each rank's
  // gap exceeds the largest score of any finite fp32 logit (< 2^64), so the ids retain table order.
  std::fill_n(bias, experts, 0.f);
  for (int rank = 0; rank < topk; ++rank) {
    const int e = ids[rank];
    if (e < 0 || e >= experts || bias[e] != 0.f)
      throw std::runtime_error("deepseek4: ffn_gate_tid2eid contains an invalid or repeated expert id");
    bias[e] = static_cast<float>(topk - rank) * 0x1p66f;
  }
}

}  // namespace xenithium::arch::deepseek4
