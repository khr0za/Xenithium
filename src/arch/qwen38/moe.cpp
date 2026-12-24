// Changed by khr0za.
#include "xenithium/arch/qwen38/moe.hpp"

#include "xenithium/arch/qwen38/runtime_vram.hpp"

#include <algorithm>
#include <cstdlib>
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

util::CardSpans expert_spans(const Config &cfg, int cards) { return kernels::moe_even_spans(cfg.moe_inter, cards); }

int expert_span_piece(const Config &cfg) { return cfg.w8_experts() ? kernels::kMoeSpanGroup : kernels::kMoeSpanHalf; }

util::CardSpans expert_spans_by_weights(const Config &cfg, std::span<const uint32_t> weights) {
  constexpr size_t kPair = 2;
  if (weights.size() != kPair)
    throw std::invalid_argument("qwen38 moe: a split of the expert columns by card weights is two cards', got " + std::to_string(weights.size()) + " weights");
  if (util::card_weights_equal(weights)) return expert_spans(cfg, static_cast<int>(kPair));
  return util::card_spans(cfg.moe_inter, expert_span_piece(cfg), kExpertSpanLeast, weights);
}

std::vector<util::CardSpans> legal_expert_spans(const Config &cfg) {
  const int piece = expert_span_piece(cfg), inter = cfg.moe_inter;
  const util::CardSpans even = expert_spans(cfg, 2);
  std::vector<int> firsts;  // card 0's columns in every uneven table
  for (int first = (kExpertSpanLeast + piece - 1) / piece * piece; inter - first >= kExpertSpanLeast; first += piece)
    if (first != even[0].len) firsts.push_back(first);
  // by growing distance from the equal split, the wider card 0 before the narrower at one distance
  std::ranges::sort(firsts, [&even](int a, int b) {
    const int away_a = std::abs(a - even[0].len), away_b = std::abs(b - even[0].len);
    return away_a != away_b ? away_a < away_b : a > b;
  });
  std::vector<util::CardSpans> tables{even};
  for (const int first : firsts) tables.push_back({.of = {{{0, first}, {first, inter - first}}}, .cards = 2});
  return tables;
}

std::string expert_spans_text(const Config &cfg, const util::CardSpans &spans) {
  std::string text;
  for (int card = 0; card < spans.cards; ++card) text += (card ? ":" : "") + std::to_string(spans[card].len);
  return text + " of " + std::to_string(cfg.moe_inter) + " expert columns";
}

kernels::MoeBlobLayout expert_card_layout(const Config &cfg, const kernels::MoeShape &shape, size_t *stride) {
  if (cfg.w8_experts()) {
    if (!shape.tp) throw std::runtime_error("qwen38 moe: FP8, int8 and NVFP4 experts run the expert TP layout only (moe_tp)");
    const kernels::Fp8ExpertLayout lay = w8_expert_layout(cfg, shape.span());
    if (stride) *stride = lay.stride;
    return {.gu_codes = lay.gu_codes, .dn_codes = lay.dn_codes, .gu_scales = lay.gu_scales, .dn_scales = lay.dn_scales};
  }
  if (shape.tp) return kernels::moe_tp_layout(cfg.hidden, cfg.moe_inter, shape.span(), stride);
  const ExpertLayout full = ExpertLayout::of(cfg);
  if (stride) *stride = full.stride;
  return moe_blob_layout(full);
}

std::vector<size_t> expert_card_strides(const Config &cfg, const kernels::MoeShape &shape) {
  std::vector<size_t> strides(static_cast<size_t>(shape.cards));
  kernels::MoeShape on_card = shape;
  for (int c = 0; c < shape.cards; ++c) {
    on_card.card = c;
    expert_card_layout(cfg, on_card, &strides[static_cast<size_t>(c)]);
  }
  return strides;
}

kernels::MoeShape moe_shape(const Config &cfg, int cards, bool tp, const util::CardSpans &spans) {
  kernels::MoeShape s{cfg.hidden, cfg.moe_inter, cfg.experts, cfg.topk, cfg.shared_inter, cards, 0};
  s.tp = tp;
  if (tp) {
    if (spans.cards != cards)
      throw std::invalid_argument("qwen38 moe: expert TP on " + std::to_string(cards) + " card" + (cards == 1 ? "" : "s") + " needs every card's span of the " +
                                  std::to_string(cfg.moe_inter) + " expert columns, and the table holds " + std::to_string(spans.cards) +
                                  " (set ModelOptions::expert_spans where the options are built: expert_spans(cfg, cards) is the equal split)");
    s.spans = spans;
  }
  // FP8 and int8g32: W8A16, nvfp4: W4A16 (kernels/moe/moe_fp8.hpp); int8: W8A16, and W8A8 for prompt reads on request (kernels/moe/moe_i8.hpp)
  s.format = cfg.fp8_experts()       ? kernels::MoeWeightFormat::fp8
             : cfg.int8_experts()    ? kernels::MoeWeightFormat::i8
             : cfg.int8g32_experts() ? kernels::MoeWeightFormat::i8g32
             : cfg.nvfp4_experts()   ? kernels::MoeWeightFormat::nvfp4
                                     : kernels::MoeWeightFormat::w4;
  return s;
}

int moe_router_n(const Config &cfg) { return dense_rows_padded(cfg.experts + 1); }

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, const kernels::MoeShape &shape) {
  MoeSet m;
  m.shape = shape;
  m.shape.card = 0;
  m.w.resize(static_cast<size_t>(shape.cards));
  for (int c = 0; c < shape.cards; ++c) {
    const auto blob = expert_card_layout(cfg, m.shape_of(c));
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
  }
  return m;
}

}  // namespace xenithium::arch::qwen38
