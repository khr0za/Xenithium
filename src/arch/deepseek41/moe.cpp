#include "moe.hpp"

#include <stdexcept>
#include <string>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MoeSet m;
  const MoeDims d = cfg.moe_dims();
  m.shape = k::MoeShape{d.hidden, d.inter, d.experts, d.topk, d.shared_inter, cards, 0};
  m.shape.tp = true;
  m.shape.rows_cap = k::kStepRows32;
  m.shape.route = k::MoeRouteMode::sqrt_softplus_norm;  // p = sqrt(softplus(logit)), select by p + exp_probs_b
  m.shape.route_scale = d.route_scale;
  m.shape.route_floor = d.route_floor;
  m.shape.route_bias = d.route_bias;
  m.shape.shared_gate = d.shared_gate;
  m.shape.act_clamp = d.act_clamp;
  m.shape.iq = true;
  m.w.assign(static_cast<size_t>(cards), std::vector<k::MoeWeights>(static_cast<size_t>(cfg.moe_layers())));
  for (int c = 0; c < cards; ++c)
    for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
      auto &w = m.w[static_cast<size_t>(c)][static_cast<size_t>(cfg.moe_slot(l))];
      w.router = dense.at(c, block_name(l, "ffn_gate_inp.weight")).dense();
      const auto &bias = dense.at(c, block_name(l, "exp_probs_b.bias"));
      w.route_bias = reinterpret_cast<const float *>(bias.ptr);
      w.shared_gu = dense.at(c, block_name(l, "ffn_gate_shexp.weight")).dense();
      w.shared_down = dense.at(c, block_name(l, "ffn_down_shexp.weight")).dense();
      if (w.router.n != d.experts || w.router.kind != k::DenseKind::bf16 || bias.bytes != static_cast<size_t>(d.experts) * 4 ||
          w.shared_gu.n != 2 * d.shared_inter || w.shared_down.n != d.hidden || w.shared_down.k != d.shared_inter)
        throw std::runtime_error("deepseek41 moe: unexpected shapes for layer " + std::to_string(l) +
                                 " (want a bf16 router of exactly `experts` rows, exp_probs_b fp32, shared gate | up and down replicated)");
    }
  return m;
}

}  // namespace xenithium::arch::deepseek41
