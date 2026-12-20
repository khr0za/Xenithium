// Xenithium · deepseek4 MoE layers' dense weights (router, selection bias, shared expert) and kernel shape.
// Every layer is MoE: slot m = layer. Layers 0..hash_layers-1 have no exp_probs_b in the checkpoint and receive a
// zeroed bias buffer until moe_decode adds a selected_experts override for hash-routed layers.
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
  // zero_bias[card]: device fp32[experts] zero buffer used for hash-routed layers (< hash_layers).
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards, const std::vector<const float *> &zero_bias);
};

}  // namespace xenithium::arch::deepseek4
