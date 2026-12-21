#include "moe.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MoeSet m;
  const MoeDims d = cfg.moe_dims();
  m.shape = k::MoeShape{d.hidden, d.inter, d.experts, d.topk, d.shared_inter, cards, 0};
  m.shape.tp = true;
  m.shape.rows_cap = k::kStepRows64;
  m.shape.route = k::MoeRouteMode::sqrt_softplus_norm;  // p = sqrt(softplus(logit)), select by p + exp_probs_b
  m.shape.route_scale = d.route_scale;
  m.shape.route_floor = d.route_floor;
  m.shape.route_bias = d.route_bias;
  m.shape.shared_gate = d.shared_gate;
  m.shape.act_clamp = d.act_clamp;
  m.shape.iq = true;
  const int spec_budget = util::env_int_or("XEN_MOE_SPEC_BUDGET", 0);
  const double aset_topp = util::env_real_or("XEN_MOE_ASET_TOPP", 0.0);
  m.shape.spec_budget = spec_budget > 0 ? spec_budget : 0;
  m.shape.aset_topp = (aset_topp > 0.0 && aset_topp < 1.0) ? static_cast<float>(aset_topp) : 0.0f;
  if (m.shape.spec_budget > 0 || m.shape.aset_topp > 0.0f) {
    std::fprintf(stderr, "deepseek41 moe: opt-in router pruning active (XEN_MOE_SPEC_BUDGET=%d, XEN_MOE_ASET_TOPP=%.4f)\n",
                 m.shape.spec_budget, static_cast<double>(m.shape.aset_topp));
    std::fprintf(stderr, "deepseek41 moe: CPU offload pruning supported\n");
  }
  m.w.assign(static_cast<size_t>(cards), std::vector<k::MoeWeights>(static_cast<size_t>(cfg.moe_layers())));
  for (int c = 0; c < cards; ++c)
    for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
      auto &w = m.w[static_cast<size_t>(c)][static_cast<size_t>(cfg.moe_slot(l))];
      w.router = dense.at(c, block_name(l, "ffn_gate_inp.weight")).dense();
      const auto &bias = dense.at(c, block_name(l, "exp_probs_b.bias"));
      w.route_bias = reinterpret_cast<const float *>(bias.ptr);
      w.shared_gu = dense.at(c, block_name(l, "ffn_gate_shexp.weight")).dense();
      w.shared_down = dense.at(c, block_name(l, "ffn_down_shexp.weight")).dense();
      if (c == 0 && l == cfg.first_layer) m.shape.shared_split = w.shared_down.k != d.shared_inter;
      if (w.router.n != d.experts || w.router.kind != k::DenseKind::bf16 || bias.bytes != static_cast<size_t>(d.experts) * 4 ||
          w.shared_gu.n != 2 * m.shape.shared_w() || w.shared_down.n != d.hidden || w.shared_down.k != m.shape.shared_w())
        throw std::runtime_error("deepseek41 moe: unexpected shapes for layer " + std::to_string(l) +
                                 " (want a bf16 router of exactly `experts` rows, exp_probs_b fp32, shared gate | up [2 shared_w][hidden] and down [hidden][shared_w])");
    }
  return m;
}

}  // namespace xenithium::arch::deepseek41
