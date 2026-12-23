// Changed by khr0za.
#include "xenithium/arch/qwen38/moe.hpp"

#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen38 {

kernels::MoeBlobLayout moe_blob_layout(const ExpertLayout &lay) {
  kernels::MoeBlobLayout b;
  b.gu_codes = lay.gu_codes;
  b.dn_codes = lay.dn_codes;
  b.gu_scales = lay.gu_scales;
  b.dn_scales = lay.dn_scales;
  return b;
}

kernels::MoeBlobLayout expert_card_layout(const Config &cfg, int cards, bool tp, size_t *stride) {
  if (cfg.fp8_experts()) {
    if (!tp) throw std::runtime_error("qwen38 moe: FP8 experts run the expert TP layout only (moe_tp)");
    return kernels::moe_fp8_blob(cfg.hidden, cfg.moe_inter, cards, stride);
  }
  if (cfg.int8_experts()) {
    if (!tp) throw std::runtime_error("qwen38 moe: int8 experts run the expert TP layout only (moe_tp)");
    return kernels::moe_i8_blob(cfg.hidden, cfg.moe_inter, cards, stride);
  }
  const ExpertLayout full = ExpertLayout::of(cfg);
  if (stride) *stride = full.stride;
  return tp ? kernels::moe_tp_layout(cfg.hidden, cfg.moe_inter, cards, stride) : moe_blob_layout(full);
}

kernels::MoeShape moe_shape(const Config &cfg, int cards, bool tp) {
  kernels::MoeShape s{cfg.hidden, cfg.moe_inter, cfg.experts, cfg.topk, cfg.shared_inter, cards, 0};
  s.tp = tp;
  // FP8: W8A16 (kernels/moe/moe_fp8.hpp); int8: W8A16, and W8A8 for prompt reads on request (kernels/moe/moe_i8.hpp)
  s.format = cfg.fp8_experts() ? kernels::MoeWeightFormat::fp8 : cfg.int8_experts() ? kernels::MoeWeightFormat::i8 : kernels::MoeWeightFormat::w4;
  return s;
}

int moe_router_n(const Config &cfg) { return dense_rows_padded(cfg.experts + 1); }

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, int cards, bool tp) {
  MoeSet m;
  m.shape = moe_shape(cfg, cards, tp);
  const auto blob = expert_card_layout(cfg, cards, tp);
  m.w.resize(static_cast<size_t>(cards));
  for (int c = 0; c < cards; ++c)
    for (int l = 0; l < cfg.layers; ++l) {
      const std::string L = std::string(kPrefix) + "layers." + std::to_string(l) + ".mlp.";
      kernels::MoeWeights w;
      const auto &r = dense.at(c, L + "gate.weight");
      w.router = kernels::streamed(r.dense());  // read once a step: 1-8-row loads past L2 (kernels::DenseL2)
      w.shared_gu = dense.at(c, L + "shared_expert.gate_proj.weight").dense();
      w.shared_down = dense.at(c, L + "shared_expert.down_proj.weight").dense();
      w.blob = blob;
      if (r.rows != cfg.experts + 1 || w.router.n != moe_router_n(cfg) || w.router.kind != kernels::DenseKind::bf16 ||
          w.shared_gu.n != 2 * cfg.shared_inter || w.shared_down.n != cfg.hidden || w.shared_down.k != cfg.shared_inter)
        throw std::runtime_error("qwen38 moe: unexpected shapes for layer " + std::to_string(l) +
                                 " (router needs the shared gate row, shared gate needs up appended)");
      m.w[c].push_back(w);
    }
  return m;
}

}  // namespace xenithium::arch::qwen38
