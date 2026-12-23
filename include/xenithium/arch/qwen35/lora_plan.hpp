// Xenithium · where a LoRA adapter's targets land in the qwen35 runtime (host: no device, no file data read).
// The runtime's matrices are fused and split over the cards; a target's delta W = scale x B A follows its base matrix:
//
//   slot         base matrix (card c)                        A on card c            B on card c        delta lands in
//   q, k, v      rows of q|k|v [qkv_n / C][hidden]           whole [r][hidden]      its output rows    the fp32 q|k|v row, at
//                                                                                   [n / C][r]         the section's offset
//   gate, up     rows of gate|up [2 ipc][hidden]             whole [r][hidden]      [ipc][r]           the fp32 gate|up row
//                (ipc: the card's MLP columns)
//   gdn q, k, v  rows of q|k|v|z [qkvz_n / C][hidden]        whole [r][hidden]      the section's rows the fp32 q|k|v|z row,
//   (in_proj_qkv)  (each section split by head)                                     of its heads       at the section's offset
//                                                                                   [n / C][r]
//   o, down,     columns of o / down / out_proj              its input columns      whole [hidden][r]  the fp32 partial
//   gdn out        [hidden][in / C] (down: [hidden][ipc])    [r][in / C]
//   gdn a, b     rows of in_proj_a / in_proj_b [vh / C][hidden]: merged on the card, a copy of the card's rows with
//                bf16(W + scale B A) (the GDN core reads the two matrices raw: there is no fp32 output to add to)
//
// The row-split slots: the card computes its own rows' delta from the whole input. in_proj_qkv is one A / B pair placed
// as three slots, one per section (B's rows [b_row0, b_row0 + out) of the section, cut by head like the base matrix);
// z (in_proj_z) has no slot. The column-split slots: each card's (x_c A_c^T) B^T goes into its partial before the
// two-card sum the layer already makes, and the sum of the cards' deltas is the whole delta (linear), so no card sends
// anything new.
// Supported: self_attn.{q,k,v,o}_proj on the full-attention layers, mlp.{gate,up,down}_proj on every dense MLP and
// linear_attn.{in_proj_qkv,out_proj,in_proj_a,in_proj_b} on the Gated DeltaNet layers. Anything else (in_proj_z, the
// conv, a routed expert, a norm) is refused by name.
#pragma once

#include <cstddef>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/adapter.hpp"
#include "xenithium/util/card_spans.hpp"

namespace xenithium::arch::qwen35 {

// gdn_q / gdn_k / gdn_v: in_proj_qkv's sections; gdn_a / gdn_b: in_proj_a / in_proj_b (merged, LoraPlacement::merged).
enum class LoraSlot { q, k, v, o, gate, up, down, gdn_q, gdn_k, gdn_v, gdn_out, gdn_a, gdn_b };

// One target on one card (every card holds the same shapes; only the slice it reads differs).
struct LoraPlacement {
  int layer = 0;
  LoraSlot slot = LoraSlot::q;
  const model::TensorInfo *a = nullptr, *b = nullptr;  // the adapter's tensors (model::Adapter owns them)
  bool by_rows = true;  // split by output rows (q, k, v, gate, up, the GDN's q, k, v, a, b); false: by input columns (o, down, gdn out)
  int in = 0, out = 0;  // the base Linear's dimensions (an in_proj_qkv section: its rows)
  int k = 0, n = 0;     // a card's A columns and B rows
  int out_off = 0;      // the delta's first column in the card's target row
  int b_row0 = 0;       // the slot's first row in the adapter's B (in_proj_qkv's k / v sections; 0 otherwise)
  // in_proj_a / in_proj_b: the delta is merged into the card's copy of the base rows [n][k] (bf16) instead of applied
  // as a low-rank pair; nothing is packed for it and its card bytes are the copy's.
  bool merged = false;
};

struct LoraPlan {
  int cards = 1;
  // The MLP's columns per card the plan was made for (arch/qwen35/mlp_columns.hpp): gate / up / down are cut by it.
  util::CardSpans mlp_columns{};
  int rank = 0;    // the adapter's r
  int rank16 = 0;  // r rounded up to 16: the dense GEMM body takes columns in tiles of 16 (the pad rows / columns are 0)
  float scale = 1.f;
  std::vector<LoraPlacement> at;  // by layer, then slot

  // The first unit of card `card`'s slice of a placement: B's output row (a row-split slot) or A's input column (a
  // column-split slot). An MLP slot starts at the card's first MLP column, any other at card x its slice.
  [[nodiscard]] int slice_start(const LoraPlacement &p, int card) const;
  size_t targets() const;  // the adapter's adapted matrices (in_proj_qkv's three sections count once)
  int n_max() const;  // the widest applied delta on a card (sizes the scratch; merged slots take none)
  // Per card: the packed A / B bytes and the merged copies, and the scratch for calls of up to m_max rows (mid fp32 +
  // bf16, the delta).
  size_t weight_bytes() const;
  size_t scratch_bytes(int m_max) const;
  static int scratch_rows(int m_max);  // never under a decode step's largest row shape
};

// Throws std::runtime_error naming the tensor when a target is not one of the slots above, sits on a layer without
// that module (an attention module on a Gated DeltaNet layer or the reverse), does not match the base Linear's shape,
// or its slice does not split over the cards (in tiles of 16, except the merged slots, which split by value head).
// mlp_columns: the load's table, one span per card (its card count is the plan's). An MLP target with columns that
// differ between the cards is refused by name: a placement is one shape for every card.
LoraPlan lora_plan(const Config &cfg, const model::Adapter &adapter, const util::CardSpans &mlp_columns);

}  // namespace xenithium::arch::qwen35
