// Xenithium · where a LoRA adapter's targets land in the qwen35 runtime (arch/qwen35/lora_plan.hpp).
#include "xenithium/arch/qwen35/lora_plan.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen35 {

namespace {

constexpr int kTile = 16;  // the dense GEMM body's column tile

struct SlotName {
  std::string_view module;
  LoraSlot slot;
};
// (in_proj_qkv names its first section's slot: the target is placed as gdn_q, gdn_k and gdn_v)
constexpr std::array<SlotName, 11> kSlots = {{{"self_attn.q_proj", LoraSlot::q},
                                              {"self_attn.k_proj", LoraSlot::k},
                                              {"self_attn.v_proj", LoraSlot::v},
                                              {"self_attn.o_proj", LoraSlot::o},
                                              {"mlp.gate_proj", LoraSlot::gate},
                                              {"mlp.up_proj", LoraSlot::up},
                                              {"mlp.down_proj", LoraSlot::down},
                                              {"linear_attn.in_proj_qkv", LoraSlot::gdn_q},
                                              {"linear_attn.out_proj", LoraSlot::gdn_out},
                                              {"linear_attn.in_proj_a", LoraSlot::gdn_a},
                                              {"linear_attn.in_proj_b", LoraSlot::gdn_b}}};

[[noreturn]] void fail(const model::TensorInfo &t, const std::string &what) { throw std::runtime_error("lora adapter: " + t.name + ": " + what); }

bool mlp_slot(LoraSlot s) { return s == LoraSlot::gate || s == LoraSlot::up || s == LoraSlot::down; }

// The slot's base Linear and where its delta starts in a card's target row. mlp: the MLP's columns on a card (the
// plan refuses tables whose cards differ, so every card has this many).
LoraPlacement place(const Config &cfg, LoraSlot slot, int cards, int mlp) {
  const int q_n = cfg.q_heads * (cfg.attn_output_gate ? 2 : 1) * cfg.head_dim;  // query | gate of every head
  const int kv_n = cfg.kv_heads * cfg.head_dim;
  const int lk = cfg.lin_k_heads * cfg.lin_k_dim, lv = cfg.lin_v_heads * cfg.lin_v_dim;  // the GDN's q / k and v sections
  LoraPlacement p;
  p.slot = slot;
  switch (slot) {
    case LoraSlot::q: p.by_rows = true, p.in = cfg.hidden, p.out = q_n, p.out_off = 0; break;
    case LoraSlot::k: p.by_rows = true, p.in = cfg.hidden, p.out = kv_n, p.out_off = q_n / cards; break;
    case LoraSlot::v: p.by_rows = true, p.in = cfg.hidden, p.out = kv_n, p.out_off = (q_n + kv_n) / cards; break;
    case LoraSlot::o: p.by_rows = false, p.in = cfg.q_heads * cfg.head_dim, p.out = cfg.hidden, p.out_off = 0; break;
    case LoraSlot::gate: p.by_rows = true, p.in = cfg.hidden, p.out = cfg.inter, p.out_off = 0; break;
    case LoraSlot::up: p.by_rows = true, p.in = cfg.hidden, p.out = cfg.inter, p.out_off = mlp; break;  // after the card's gate columns
    case LoraSlot::down: p.by_rows = false, p.in = cfg.inter, p.out = cfg.hidden, p.out_off = 0; break;
    // the card's GDN projection row is [q | k | v | z] of its heads: each section starts at its share of the ones before
    case LoraSlot::gdn_q: p.by_rows = true, p.in = cfg.hidden, p.out = lk, p.out_off = 0, p.b_row0 = 0; break;
    case LoraSlot::gdn_k: p.by_rows = true, p.in = cfg.hidden, p.out = lk, p.out_off = lk / cards, p.b_row0 = lk; break;
    case LoraSlot::gdn_v: p.by_rows = true, p.in = cfg.hidden, p.out = lv, p.out_off = 2 * (lk / cards), p.b_row0 = 2 * lk; break;
    case LoraSlot::gdn_out: p.by_rows = false, p.in = lv, p.out = cfg.hidden, p.out_off = 0; break;
    case LoraSlot::gdn_a:
    case LoraSlot::gdn_b: p.by_rows = true, p.in = cfg.hidden, p.out = cfg.lin_v_heads, p.out_off = 0, p.merged = true; break;
  }
  p.k = p.by_rows ? p.in : p.in / cards;
  p.n = p.by_rows ? p.out / cards : p.out;
  if (mlp_slot(slot)) (p.by_rows ? p.n : p.k) = mlp;  // the MLP is cut by its columns' table, not by the card count
  return p;
}

bool attention_slot(LoraSlot s) { return s == LoraSlot::q || s == LoraSlot::k || s == LoraSlot::v || s == LoraSlot::o; }
constexpr std::array kGdnSlots = {LoraSlot::gdn_q, LoraSlot::gdn_k, LoraSlot::gdn_v, LoraSlot::gdn_out, LoraSlot::gdn_a, LoraSlot::gdn_b};
bool gdn_slot(LoraSlot s) { return std::ranges::find(kGdnSlots, s) != kGdnSlots.end(); }

// The slots one adapter target is placed as: in_proj_qkv (named by gdn_q in kSlots) as its q | k | v sections, any other
// module as its own slot.
constexpr std::array kQkvSections = {LoraSlot::gdn_q, LoraSlot::gdn_k, LoraSlot::gdn_v};
std::span<const LoraSlot> placed_slots(const LoraSlot &named) { return named == LoraSlot::gdn_q ? std::span<const LoraSlot>(kQkvSections) : std::span(&named, 1); }

}  // namespace

size_t LoraPlan::targets() const {
  return static_cast<size_t>(std::count_if(at.begin(), at.end(), [](const LoraPlacement &p) { return p.slot != LoraSlot::gdn_k && p.slot != LoraSlot::gdn_v; }));
}

int LoraPlan::n_max() const {
  int n = 0;
  for (const LoraPlacement &p : at)
    if (!p.merged) n = std::max(n, p.n);
  return n;
}

size_t LoraPlan::weight_bytes() const {
  size_t bytes = 0;
  for (const LoraPlacement &p : at)  // the packed A and B, or the merged copy of the card's base rows (bf16)
    bytes += (p.merged ? static_cast<size_t>(p.n) * p.k : static_cast<size_t>(rank16) * p.k + static_cast<size_t>(p.n) * rank16) * 2;
  return bytes;
}

// A decode call's largest row shape (kernels::kLoraDecodeRows, gemm/lora.hpp; this file stays free of device headers).
int LoraPlan::scratch_rows(int m_max) { return std::max(kernels::kStepRows64, m_max); }

size_t LoraPlan::scratch_bytes(int m_max) const {
  const size_t rows = static_cast<size_t>(scratch_rows(m_max));
  return rows * rank16 * (4 + 2) + rows * n_max() * 4;
}

int LoraPlan::slice_start(const LoraPlacement &p, int card) const {
  if (mlp_slot(p.slot)) return static_cast<int>(util::card_range(mlp_columns, card).begin);
  return card * (p.by_rows ? p.n : p.k);
}

LoraPlan lora_plan(const Config &cfg, const model::Adapter &adapter, const util::CardSpans &mlp_columns) {
  const int cards = mlp_columns.cards;
  if (cards < 1) throw std::invalid_argument("lora_plan: the MLP's columns per card (one span per card of the load)");
  const int mlp = static_cast<int>(util::card_range(mlp_columns, 0).size());
  LoraPlan plan;
  plan.cards = cards;
  plan.mlp_columns = mlp_columns;
  plan.rank = adapter.rank();
  plan.rank16 = (adapter.rank() + kTile - 1) / kTile * kTile;
  plan.scale = adapter.scale();
  for (const model::LoraTarget &t : adapter.targets()) {
    const auto name = std::find_if(kSlots.begin(), kSlots.end(), [&](const SlotName &s) { return s.module == t.module; });
    if (name == kSlots.end())
      fail(*t.a, "module " + t.module +
                     " has no adapter path in this runtime (self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj and linear_attn.{in_proj_qkv,out_proj,in_proj_a,in_proj_b} do)");
    if (t.layer >= cfg.layers) fail(*t.a, "layer " + std::to_string(t.layer) + " is past the model's " + std::to_string(cfg.layers) + " layers");
    const bool full = cfg.full_attention[static_cast<size_t>(t.layer)];
    if (attention_slot(name->slot) && !full)
      fail(*t.a, "layer " + std::to_string(t.layer) + " is not a full-attention layer (it has no " + t.module + ")");
    if (gdn_slot(name->slot) && (full || cfg.lin_v_heads < 1))
      fail(*t.a, "layer " + std::to_string(t.layer) + " is not a Gated DeltaNet layer (it has no " + t.module + ")");
    // in_proj_qkv: one A / B pair, placed as its q | k | v sections (B holds all three: 2 key widths + the value width)
    const LoraPlacement named = place(cfg, name->slot, cards, mlp);
    // A placement is one shape for every card (LoraPlacement's n, k and out_off): an MLP target needs the cards'
    // columns alike.
    if (mlp_slot(name->slot) && !util::card_spans_alike(mlp_columns)) {
      std::string counts;
      for (int c = 0; c < cards; ++c) counts += (c ? ":" : "") + std::to_string(mlp_columns[c].len);
      fail(*t.a, "the MLP's columns per card are " + counts + ", and an adapter's " + t.module +
                     " slice is placed with one shape on every card; load the adapter with the MLP split evenly");
    }
    const int b_out = name->slot == LoraSlot::gdn_q ? cfg.lin_qkv() : named.out;
    if (t.a->dim(1) != named.in) fail(*t.a, "has " + std::to_string(t.a->dim(1)) + " input columns, the base " + t.module + " has " + std::to_string(named.in));
    if (t.b->dim(0) != b_out) fail(*t.b, "has " + std::to_string(t.b->dim(0)) + " output rows, the base " + t.module + " has " + std::to_string(b_out));
    for (const LoraSlot slot : placed_slots(name->slot)) {
      LoraPlacement p = place(cfg, slot, cards, mlp);
      p.layer = t.layer, p.a = t.a, p.b = t.b;
      // a merged slot splits by value head (no GEMM tile); an applied one in whole 16-column tiles
      const bool divides = mlp_slot(slot) ? util::card_spans_tile(mlp_columns, cfg.inter, 1) : (p.by_rows ? p.out : p.in) % cards == 0;
      if (!divides || (!p.merged && (p.k % kTile || p.n % kTile)))
        fail(*t.a, "its slice on " + std::to_string(cards) + " card(s) is not a whole number of " + (p.merged ? "value heads" : "16-column tiles"));
      plan.at.push_back(p);
    }
  }
  // by layer, then slot: the order the loader packs and the order a layer applies them
  std::stable_sort(plan.at.begin(), plan.at.end(),
                   [](const LoraPlacement &x, const LoraPlacement &y) { return x.layer != y.layer ? x.layer < y.layer : x.slot < y.slot; });
  return plan;
}

}  // namespace xenithium::arch::qwen35
