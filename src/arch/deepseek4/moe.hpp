// Xenithium · deepseek4 MoE layers' dense weights (router, selection bias, shared expert) and kernel shape.
// Slot m = layer. Hash layers select by the current token's expert list. Later layers use exp_probs_b.
#pragma once

#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::deepseek4 {

struct MoeSet {
  kernels::MoeShape shape;
  std::vector<std::vector<kernels::MoeWeights>> w;  // [card][slot]
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  // hash_bias[card]: device fp32[hash_layers][experts] for the current token.
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards, const std::vector<const float *> &hash_bias);
};

}  // namespace xenithium::arch::deepseek4
