// Xenithium · glm_dsa MoE layers' dense weights (router, exp_probs_b bias, shared expert) and MoeShape.
#pragma once

#include <vector>

#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::glm_dsa {

inline kernels::MoeShape moe_shape(const MoeDims &d, int cards) {
  kernels::MoeShape shape{d.hidden, d.inter, d.experts, d.topk, d.shared_inter, cards, 0};
  shape.tp = true;
  shape.rows_cap = kernels::kStepRows32;
  shape.route = kernels::MoeRouteMode::sigmoid_norm;
  shape.route_scale = d.route_scale;
  shape.route_floor = d.route_floor;
  shape.route_bias = d.route_bias;
  shape.shared_gate = d.shared_gate;
  shape.act_clamp = d.act_clamp;
  shape.iq = true;
  shape.shared_split = true;
  return shape;
}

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
