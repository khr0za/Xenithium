// Changed by khr0za.
// Xenithium · qwen38 MoE weights per (card, layer) for kernels::moe_decode.
//
// Router: mlp.gate (512 rows) with mlp.shared_expert_gate appended (bf16, 528 rows padded).
// Shared expert: gate_proj with up_proj appended (int8, 1280 rows) and down_proj (int8). All
// replicated (dense plan). The expert blob tables are set separately: they come from wherever
// the experts live (ExpertStore, or a probe's own single-layer upload).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::qwen38 {

kernels::MoeBlobLayout moe_blob_layout(const ExpertLayout &lay);
// Every card's span of the routed experts' intermediate columns under expert TP on `cards` cards: the equal split
// (kernels::moe_even_spans), or a pair's split by card weights. These are the arch's resolvers: whoever builds a
// load's options calls one once and carries the table in ModelOptions::expert_spans (the serving backend's
// model_options, which also picks among legal_expert_spans for `auto`; a tool beside its own options). No shape,
// layout or size function calls them: they read the table they are handed.
[[nodiscard]] util::CardSpans expert_spans(const Config &cfg, int cards);
// A split between two cards is in whole pieces of expert_span_piece columns and leaves no card fewer than
// kExpertSpanLeast: 64-column pieces keep the int4 experts' 64-k halves whole on both cards (W4A8 decode, the
// rotated basis and the CPU path read halves; 32-column pieces would also change the decode down k split), FP8
// experts' 128 x 128 scale blocks and int8 experts' 128-k code blocks may not be cut, and 128 columns is the narrowest
// span the kernels are tested at.
inline constexpr int kExpertSpanLeast = 128;
[[nodiscard]] int expert_span_piece(const Config &cfg);
// Two cards' spans nearest to the weights (card 0's first) among the legal ones; a boundary exactly between two
// pieces goes to the equal split's side, and equal weights give expert_spans(cfg, 2) itself (util::card_spans).
[[nodiscard]] util::CardSpans expert_spans_by_weights(const Config &cfg, std::span<const uint32_t> weights);
// Every legal table of two cards, the equal split first, then by growing distance from it (card 0 the wider first).
[[nodiscard]] std::vector<util::CardSpans> legal_expert_spans(const Config &cfg);
// "384:256 of 640 expert columns": a table as the load log and the plan name it.
[[nodiscard]] std::string expert_spans_text(const Config &cfg, const util::CardSpans &spans);
// The routed experts' blob on the card `shape` is for (MoeSet::shape_of) and its stride: the TP blob of the card's span
// (int4: kernels::moe_tp_layout; FP8, Config::fp8_experts: kernels::fp8_expert_layout, TP only; int8,
// Config::int8_experts: kernels::i8_expert_layout, TP only) or the EP owner's full int4 blob.
kernels::MoeBlobLayout expert_card_layout(const Config &cfg, const kernels::MoeShape &shape, size_t *stride = nullptr);
// Every card's blob stride ([card], shape.cards entries): the bytes between two of its blobs. The cards' strides
// differ when their spans do, so whatever allocates, addresses, copies or hashes a card's blob takes that card's entry:
// the expert store, the load's hot fit and set-aside, the memory plan.
[[nodiscard]] std::vector<size_t> expert_card_strides(const Config &cfg, const kernels::MoeShape &shape);

struct MoeSet {
  kernels::MoeShape shape;                            // card = 0; use shape_of(c)
  std::vector<std::vector<kernels::MoeWeights>> w;    // [card][layer], blobs null
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  // The weights of shape.cards cards; each card's blob layout is the one of its span (expert_card_layout).
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, const kernels::MoeShape &shape);
};

// The MoE's shape before the load's options (model_moe_shape adds the options), and the router's rows on the card:
// mlp.gate with the shared gate row appended, padded to whole dense row tiles. Under tp the shape carries `spans`, the
// load's table (ModelOptions::expert_spans): one span per card, or the call is refused.
[[nodiscard]] kernels::MoeShape moe_shape(const Config &cfg, int cards, bool tp, const util::CardSpans &spans = {});
[[nodiscard]] int moe_router_n(const Config &cfg);

}  // namespace xenithium::arch::qwen38
