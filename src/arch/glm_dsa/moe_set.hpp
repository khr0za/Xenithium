// Xenithium · glm_dsa MoE layers' dense weights (router, exp_probs_b bias, shared expert) and MoeShape.
#pragma once

#include <vector>

#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::glm_dsa {

struct MoeSet {
  kernels::MoeShape shape;                          // card = 0; use shape_of(c)
  std::vector<std::vector<kernels::MoeWeights>> w;  // [card][moe_slot]
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

}  // namespace xenithium::arch::glm_dsa
