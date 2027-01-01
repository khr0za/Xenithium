#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <iterator>
#include <cstdint>
#include <stdexcept>
#include <functional>
#include <future>
#include <span>
#include <vector>

#include "dspark_batch.hpp"
#include "dspark_gpu_markov.hpp"

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::arch::deepseek41 {

class Model;
struct BatchWindow;  // dspark_schedule.hpp

namespace pp2 {

constexpr int ranks = 4;
constexpr int split = 20;
constexpr int layers = 40;
constexpr int min_split = split;                // keep Engram {1, 14} and ratio-2 KV sources {2, 8, 14} on Stage 0
constexpr int max_split = DSpark::first_layer;  // keep DSpark taps {37, 38, 39} and LM head on Stage 1

// Active split handoff for Pipeline -> encoder construction without changing ModelOptions.
inline int &pending_split_slot() {
  static thread_local int value = split;
  return value;
}
inline int active_split_layer() { return pending_split_slot(); }
inline void set_active_split_layer(int split_layer) { pending_split_slot() = split_layer; }

// Pure-host 64-byte-isolated device-flag sync constants and wrap-safe readiness check for
// Copy Engine cross-stage residual/CSA handoffs (zero host event.wait_and_throw() stalls).
inline constexpr size_t kFlagLineWords = 16;  // 64 bytes per isolated HostUncached cache line
inline constexpr size_t kFlagSrcRing = 64;    // 64-entry source sequence ring per (lane, rank)

inline constexpr size_t flag_done_word_offset(int lane, int rank) {
  return static_cast<size_t>((lane & 1) * ranks + rank) * kFlagLineWords;
}

inline constexpr size_t flag_src_word_offset(int lane, int rank, uint32_t seq) {
  return static_cast<size_t>((lane & 1) * ranks + rank) * kFlagSrcRing + static_cast<size_t>(seq & (kFlagSrcRing - 1));
}

inline constexpr bool flag_ready(uint32_t got, uint32_t want) {
  return static_cast<int32_t>(got - want) >= 0;
}

// 2-phase deterministic PP2 decode command packet dispatched via Model::preview_verify sentinel
// so StepAdapter and DSparkSchedule drive Stage 0 / Stage 1 independently without changing model.hpp.
inline constexpr int kTwoPhaseCmdMagic = -0x50325032;

enum class TwoPhaseOp : int { Query, Stage0Start, Stage0Join, Stage1Finish, Drain, PromptMany };

// One request's prompt tokens in a PromptMany call.
struct PromptSeg {
  int slot = 0;
  const int32_t *tokens = nullptr;
  int n = 0;
};

struct TwoPhaseCmd {
  TwoPhaseOp op = TwoPhaseOp::Query;
  int lane = 0;
  const int *slots = nullptr;
  int count = 0;
  const int32_t *tokens = nullptr;
  int seg_rows = 1;
  int rows = 0;
  bool async = false;
  bool defer_dst0_copy = false;
  bool handled = false;
  bool supported = false;
  int step_cap = 0;
  double stage0_ms = 0;  // Query: TwoPhaseStage::ms
  int split = 0;         // Query: the active split layer
  int prompt_rows = 0;   // Query: the most tokens of one PromptMany prompt (one chunk), 0 = no PromptMany
  // Stage0Start, Stage1Finish: segments of unequal rows, in place of slots, count, tokens, seg_rows and rows.
  // Stage 0 copies it.
  const BatchWindow *window = nullptr;
  std::span<const PromptSeg> prompts;    // PromptMany: different slots
  std::function<void(int, int)> prompt;  // PromptMany: (i, rows) after prompts[i], its last token in head row rows - 1
};

inline TwoPhaseCmd *&two_phase_cmd_slot() {
  static thread_local TwoPhaseCmd *slot = nullptr;
  return slot;
}

template <class M>
inline bool dispatch_two_phase(M &m, TwoPhaseCmd &cmd) {
  if constexpr (requires { m.preview_verify(0, 0.f, std::vector<int>{}, 1); }) {
    struct Guard {
      TwoPhaseCmd *prev;
      ~Guard() { two_phase_cmd_slot() = prev; }
    } guard{two_phase_cmd_slot()};
    two_phase_cmd_slot() = &cmd;
    // Pass neutral default preview values (0, 0.f, {}, 1) so test fakes that ignore two_phase_cmd_slot()
    // observe zero state change while real Models (and PP2 mocks) intercept the thread-local command slot.
    m.preview_verify(0, 0.f, {}, 1);
    return cmd.handled;
  }
  (void)m;
  (void)cmd;
  return false;
}

struct CrossStageCsa {
  std::vector<int> kv_sources;   // ratio-1 KV sources < split_layer read by Stage 1 layers >= split_layer
  std::vector<int> sel_sources;  // index sources < split_layer read by Stage 1 layers >= split_layer
  int cand_src = -1;             // >= 0 when cand_src < split_layer and a Stage 1 index source reads its blocks
  bool empty() const { return kv_sources.empty() && sel_sources.empty() && cand_src < 0; }
};

inline CrossStageCsa cross_stage_csa(const Config &cfg, int split_layer) {
  CrossStageCsa out;
  if (split_layer <= min_split || split_layer >= cfg.layers) return out;
  Config s1 = cfg;
  s1.first_layer = split_layer;
  s1.end_layer = cfg.layers;
  for (const int l : cfg.kv_sources) {
    if (l < split_layer && s1.needs_kv_cache(l)) out.kv_sources.push_back(l);
  }
  for (const int l : cfg.index_sources) {
    if (l < split_layer && s1.needs_index_sel(l)) out.sel_sources.push_back(l);
  }
  if (cfg.cand_src >= 0 && cfg.cand_src < split_layer && s1.needs_index_sel(cfg.cand_src))
    out.cand_src = cfg.cand_src;
  return out;
}

inline size_t csa_sel_bytes(const Config &cfg, int split_layer, int rows) {
  const auto cross = cross_stage_csa(cfg, split_layer);
  size_t total = 0;
  for (const int l : cross.sel_sources) {
    total += static_cast<size_t>(rows) * (static_cast<size_t>(cfg.idx_topk) + 1u) * sizeof(int32_t);
    if (l == cross.cand_src)
      total += static_cast<size_t>(rows) * (static_cast<size_t>(cfg.cand_blocks) + 1u) * sizeof(int32_t);
  }
  return total;
}

inline size_t csa_kv_row_bytes(const Config &cfg, int split_layer) {
  const auto cross = cross_stage_csa(cfg, split_layer);
  return cross.kv_sources.size() * static_cast<size_t>(kernels::kCsaLat + kernels::kCsaIdxDim) * sizeof(uint16_t);
}

inline void check_target(const Config &cfg) {
  if (cfg.layers != layers || cfg.hc != kernels::kMhcStreams || !cfg.hc_lag_pre || cfg.cand_src != split ||
      cfg.engram.layers != std::vector<int>{1, 14})
    throw std::invalid_argument("deepseek41 PP2 requires the 40-layer lagged target with CSA candidates at layer 20");
}

inline void select_stage(Config &cfg, int stage, int split_layer = split) {
  if (stage != 0 && stage != 1) throw std::invalid_argument("deepseek41 PP2 has the stages 0 and 1");
  check_target(cfg);
  if (split_layer < min_split || split_layer > max_split)
    throw std::invalid_argument("deepseek41 PP2 split layer out of range [20, 37]");
  const auto shape = cfg.csa_shape();
  for (int l = 0; l < layers; ++l) {
    const auto &role = shape.layers.at(l);
    if (role.ratio > 1 && ((role.kv_src < split_layer) != (l < split_layer) || (role.topk_src < split_layer) != (l < split_layer)))
      throw std::invalid_argument("deepseek41 PP2 cannot share ratio-2 CSA state across the split");
    if (role.ratio == 1 && role.kv_src >= split_layer && l < split_layer)
      throw std::invalid_argument("deepseek41 PP2 invalid CSA source direction across the split");
  }
  cfg.first_layer = stage == 0 ? 0 : split_layer;
  cfg.end_layer = stage == 0 ? split_layer : layers;
}

// ---- The A, B, A layout: two handoffs (XEN_DS41_PP2_LAYERS) --------------------------------------------------------------
// Group B (cards 0-3) runs the layers [first, end). Group A (cards 4-7) runs the layers before and after them, and holds
// the embedding, the head and the drafter. end 0: the layout is off, and the stages split at one layer (select_stage).
struct Layout {
  int first = 0, end = 0;
  bool on() const { return end > 0; }
  bool operator==(const Layout &) const = default;
};

// The layout that the next group B model takes (as pending_split_slot).
inline Layout &pending_layout() {
  static thread_local Layout value;
  return value;
}

enum class Group : int { a, b };

// Unset, empty, "0" or "off": the old layout. "auto": plan_layout takes the boundaries from the layer times. "first,end"
// fixes them by hand. Another text throws: a typing error must not run a test on the other layout.
struct LayoutSetting {
  bool on = false;
  std::optional<Layout> fixed;  // empty with on: auto
};

inline LayoutSetting parse_layout(std::optional<std::string_view> text) {
  if (!text || text->empty() || *text == "0" || *text == "off") return {};
  if (*text == "auto") return {true, std::nullopt};
  Layout l;
  const char *at = text->data(), *stop = at + text->size();
  const auto a = std::from_chars(at, stop, l.first);
  if (a.ec == std::errc{} && a.ptr != stop && *a.ptr == ',') {
    const auto b = std::from_chars(a.ptr + 1, stop, l.end);
    if (b.ec == std::errc{} && b.ptr == stop && l.end > 0) return {true, l};
  }
  throw std::invalid_argument("XEN_DS41_PP2_LAYERS=" + std::string(*text) + ": use off, auto or first,end (example: 10,28)");
}

inline void select_group(Config &cfg, Group group, const Layout &layout) {
  check_target(cfg);
  if (layout.first < 1 || layout.end <= layout.first || layout.end > max_split)
    throw std::invalid_argument("deepseek41 PP2 layout: group B needs 1 <= first < end <= 37");
  // Group A's second part runs at an older position than its first one, so only the first part can read n-gram rows.
  // Group B always reads them: the saved prefixes take the sequence's tokens from it.
  if (layout.first > cfg.engram.layers.back() || layout.end <= cfg.engram.layers.back())
    throw std::invalid_argument("deepseek41 PP2 layout: group B needs the n-gram layer " + std::to_string(cfg.engram.layers.back()));
  const auto shape = cfg.csa_shape();
  for (int l = layout.end; l < layers; ++l) {
    const auto &role = shape.layers[static_cast<size_t>(l)];
    if (role.ratio <= 0) continue;
    // Group A's two parts share the selection buffers, so the second part cannot read a selection of the first.
    if (role.topk_src < layout.first || (role.topk_src > cfg.cand_src && cfg.cand_src < layout.first))
      throw std::invalid_argument("deepseek41 PP2 layout: layer " + std::to_string(l) + " reads a CSA selection of group A's first part");
  }
  const bool b = group == Group::b;
  cfg.first_layer = b ? layout.first : 0;
  cfg.end_layer = b ? layout.end : layers;
  cfg.gap_first = b ? 0 : layout.first;
  cfg.gap_end = b ? 0 : layout.end;
}

// The CSA state that group `to` reads from layers of group `from`.
inline CrossStageCsa cross_csa(const Config &from, const Config &to) {
  CrossStageCsa out;
  auto crosses = [&](int l) { return from.owns(l) && !to.owns(l); };
  for (const int l : from.kv_sources)
    if (crosses(l) && to.needs_kv_cache(l)) out.kv_sources.push_back(l);
  for (const int l : from.index_sources)
    if (crosses(l) && to.needs_index_sel(l)) out.sel_sources.push_back(l);
  if (from.cand_src >= 0 && crosses(from.cand_src) && to.needs_index_sel(from.cand_src)) out.cand_src = from.cand_src;
  return out;
}

// The compressed rows that positions [pos0, pos0 + rows) close at a KV source of this ratio. An open row stays with the
// source's group: no layer reads it before its last token.
struct KvRows {
  int64_t row0 = 0;
  int count = 0;
};
inline constexpr KvRows closed_rows(int64_t pos0, int64_t rows, int ratio) {
  return {pos0 / ratio, static_cast<int>((pos0 + rows) / ratio - pos0 / ratio)};
}

// The time of each layer in our profile of a 16,216-token prompt (ms; eight cards on each layer, 3-bit file, two runs).
// Only the shares count. Layers 21..39 run only the rows that the prompt's last token needs.
inline constexpr std::array<int, layers> kPromptLayerMs{167, 152, 168, 131, 130, 133, 132, 131, 150, 138, 142, 141, 138, 133,
                                                        183, 135, 135, 129, 130, 131, 30,  22,  21,  19,  19,  18,  17,  15,
                                                        16,  14,  13,  11,  11,  9,   8,   6,   6,   4,   4,   1};

// GPU DSpark TP4 per-card VRAM on Socket 1 (calibrated to dspark_gpu.cpp: 1.949 GiB @ 5 slots, 1.980 GiB @ 16 slots).
inline constexpr uint64_t kDsparkTp4BaseBytes = 2078000000ull;
inline constexpr uint64_t kDsparkStage1EmbedStageBytes =
    static_cast<uint64_t>(kernels::kStepRows32) * 5120ull * 2ull +
    static_cast<uint64_t>(kernels::kStepRows32) * 4ull;
inline constexpr uint64_t kDsparkTp4SlotBytes =
    3ull * DSpark::window * kernels::kCsaLat * sizeof(float) +
    static_cast<uint64_t>(DSpark::feature_rows) * DSpark::taps * (DSpark::width / ranks) * sizeof(float);
inline constexpr uint64_t kStageFixedOverheadBytes = 256ull << 20;  // wires, step scratch, RoPE, tables

inline uint64_t dspark_tp4_vram_bytes(int slots, bool continuous_pp2, int64_t vocab = DSpark::vocab) {
  uint64_t b = kDsparkTp4BaseBytes + kDsparkStage1EmbedStageBytes +
               static_cast<uint64_t>(std::max(1, slots)) * kDsparkTp4SlotBytes;
  if (continuous_pp2 && slots > 1)
    b += 64ull * static_cast<uint64_t>(vocab / ranks) * sizeof(float);
  return b;
}

struct StageBudget {
  int first_layer = 0;
  int end_layer = 0;
  uint64_t dense_bytes = 0;
  uint64_t expert_bytes = 0;
  uint64_t slot_bytes = 0;
  uint64_t kv_total_bytes = 0;
  uint64_t dspark_bytes = 0;
  uint64_t extra_bytes = 0;
  uint64_t total_bytes = 0;
  uint64_t overflow_bytes = 0;
  int64_t est_cold_experts = 0;
};

struct SplitInput {
  std::vector<uint64_t> layer_dense;    // [40] per-card TP4 dense bytes
  std::vector<uint64_t> layer_experts;  // [40] per-card TP4 routed expert bytes
  uint64_t lm_head_bytes = 0;           // Stage 1 output.weight + output_norm.weight
  uint64_t dspark_embed_bytes = 0;      // Stage 1 token_embd VRAM (0 with P17-E host-pinned Socket-1 gather)
  uint64_t dspark_runtime_bytes = 0;    // Stage 1 GPU DSpark runtime bytes when --mtp active
  uint64_t stage1_extra_bytes = 0;      // Stage 1 prefix_logits (when slots > 1)
  int slots = 1;
  int64_t context = 4096;
  int64_t kv_pool_tokens = 0;           // 0 = slots x context
  uint64_t stage0_vram_budget = 0;      // usable VRAM minus reserve & fixed overhead (0 = minimize peak)
  uint64_t stage1_vram_budget = 0;      // usable VRAM minus reserve & fixed overhead (0 = minimize peak)
  bool even_only = false;               // true: try even layer counts only, and take the lowest VRAM peak
};

struct SplitPlan {
  int split_layer = split;
  StageBudget stage0{};
  StageBudget stage1{};
  CrossStageCsa cross{};
};

// stage 1 has the head and the drafter. cross_sel_bytes: its buffers for the selections that it receives.
inline StageBudget stage_budget(const Config &local, const SplitInput &in, int stage, size_t cross_sel_bytes) {
  StageBudget b;
  b.first_layer = local.first_layer;
  b.end_layer = local.layer_end();
  for (int l = b.first_layer; l < b.end_layer; ++l) {
    if (!local.owns(l)) continue;
    b.dense_bytes += in.layer_dense[static_cast<size_t>(l)];
    b.expert_bytes += in.layer_experts[static_cast<size_t>(l)];
  }
  if (stage == 1) {
    b.dense_bytes += in.lm_head_bytes + in.dspark_embed_bytes;
    b.dspark_bytes = in.dspark_runtime_bytes;
    b.extra_bytes = in.stage1_extra_bytes + cross_sel_bytes;
  }
  const int64_t aligned_ctx = std::max<int64_t>(kSlotPage, (in.context + kSlotPage - 1) / kSlotPage * kSlotPage);
  b.slot_bytes = static_cast<uint64_t>(slot_state_bytes(local, aligned_ctx));
  b.kv_total_bytes = b.slot_bytes * static_cast<uint64_t>(std::max(1, in.slots));
  if (in.kv_pool_tokens > 0) {
    const uint64_t fixed = static_cast<uint64_t>(slot_state_bytes(local, 0));
    b.kv_total_bytes = fixed * static_cast<uint64_t>(std::max(1, in.slots)) +
                       static_cast<uint64_t>(slot_state_bytes(local, std::max(aligned_ctx, in.kv_pool_tokens))) - fixed;
  }
  b.total_bytes = b.dense_bytes + b.expert_bytes + b.kv_total_bytes + b.dspark_bytes + b.extra_bytes;
  const uint64_t budget = stage == 0 ? in.stage0_vram_budget : in.stage1_vram_budget;
  if (budget > 0 && b.total_bytes > budget) {
    b.overflow_bytes = b.total_bytes - budget;
    const int64_t stage_experts = static_cast<int64_t>(local.owned_layers()) * local.experts;
    if (stage_experts > 0 && b.expert_bytes > 0) {
      const uint64_t avg = b.expert_bytes / static_cast<uint64_t>(stage_experts);
      b.est_cold_experts = std::min<int64_t>(stage_experts, static_cast<int64_t>((b.overflow_bytes + avg - 1) / std::max<uint64_t>(1, avg)));
    }
  }
  return b;
}

inline StageBudget evaluate_stage(const Config &cfg, const SplitInput &in, int stage, int split_layer) {
  Config local = cfg;
  select_stage(local, stage, split_layer);
  return stage_budget(local, in, stage, 2u * csa_sel_bytes(cfg, split_layer, 64));
}

struct LayoutPlan {
  Layout layout;
  double share_a = 0;  // group A's part of the prompt time (kPromptLayerMs)
  StageBudget a, b;
  CrossStageCsa a_to_b, b_to_a;
};

inline LayoutPlan evaluate_layout(const Config &cfg, const SplitInput &in, const Layout &layout) {
  LayoutPlan p;
  p.layout = layout;
  Config a = cfg, b = cfg;
  select_group(a, Group::a, layout);
  select_group(b, Group::b, layout);
  p.a_to_b = cross_csa(a, b), p.b_to_a = cross_csa(b, a);
  int ms_a = 0, ms = 0;
  for (int l = 0; l < layers; ++l) ms += kPromptLayerMs[static_cast<size_t>(l)], ms_a += a.owns(l) ? kPromptLayerMs[static_cast<size_t>(l)] : 0;
  p.share_a = static_cast<double>(ms_a) / ms;
  const size_t sel = 64u * (static_cast<size_t>(cfg.idx_topk) + 1u + static_cast<size_t>(cfg.cand_blocks) + 1u) * sizeof(int32_t);
  p.a = stage_budget(a, in, 1, 2u * sel * p.b_to_a.sel_sources.size());
  p.b = stage_budget(b, in, 0, 0);
  return p;
}

// The boundaries from the layer times. The slower group sets the speed of a long prompt. Among the layouts within two
// points of the best one, the fewest bytes past the VRAM win: an expert in system RAM costs more than two points.
// Group A's second part starts at an index source, so that only layer 20's candidates cross back.
inline LayoutPlan plan_layout(const Config &cfg, const SplitInput &in) {
  if (static_cast<int>(in.layer_dense.size()) != layers || static_cast<int>(in.layer_experts.size()) != layers)
    throw std::invalid_argument("deepseek41 PP2 layout planner requires 40 per-layer dense and expert sizes");
  std::vector<LayoutPlan> plans;
  auto slower = [](const LayoutPlan &p) { return std::max(p.share_a, 1 - p.share_a); };
  auto overflow = [](const LayoutPlan &p) { return std::max(p.a.overflow_bytes, p.b.overflow_bytes); };
  double best = 1;
  for (const int end : {20, 24, 28, 32, 36})
    for (int first = 1; first <= split; ++first) {
      if (first >= end) continue;
      try {
        plans.push_back(evaluate_layout(cfg, in, {first, end}));
      } catch (const std::invalid_argument &) {
        continue;  // a layer of the second part reads a selection of the first one
      }
      best = std::min(best, slower(plans.back()));
    }
  const LayoutPlan *take = nullptr;
  for (const auto &p : plans) {
    if (slower(p) > best + 0.02) continue;
    if (!take || overflow(p) < overflow(*take) || (overflow(p) == overflow(*take) && slower(p) < slower(*take))) take = &p;
  }
  if (!take) throw std::logic_error("deepseek41 PP2 layout planner found no layout");
  return *take;
}

// Stage 1 runs DSpark in each cycle too. Wave 5 (UD-Q4_K_XL, 16 slots, depth 2): 6 ms, the time that about 1.5 GiB more
// overflow costs a stage.
inline constexpr uint64_t kDsparkOverflowBytes = 1536ull << 20;

inline SplitPlan plan_balanced_split(const Config &cfg, const SplitInput &in) {
  if (static_cast<int>(in.layer_dense.size()) != layers || static_cast<int>(in.layer_experts.size()) != layers)
    throw std::invalid_argument("deepseek41 PP2 split planner requires 40 per-layer dense and expert sizes");
  auto make_plan = [&](int s) {
    SplitPlan p;
    p.split_layer = s;
    p.stage0 = evaluate_stage(cfg, in, 0, s);
    p.stage1 = evaluate_stage(cfg, in, 1, s);
    p.cross = cross_stage_csa(cfg, s);
    return p;
  };
  const SplitPlan base = make_plan(split);
  const bool budgeted = in.stage0_vram_budget > 0 && in.stage1_vram_budget > 0;
  auto fits = [&](const SplitPlan &p) { return budgeted && p.stage0.overflow_bytes == 0 && p.stage1.overflow_bytes == 0; };
  // Keep split=20 when both stages already fit within their VRAM budgets (avoids replicating kv[20] and sel[20]).
  if (fits(base)) return base;
  // Never shift past 20 when Stage 0 is already at least as heavy as Stage 1.
  if (base.stage0.total_bytes >= base.stage1.total_bytes) return base;

  SplitPlan best = base;
  // The overflow of the slower stage, which sets the decode cycle.
  auto max_ov = [&](const SplitPlan &p) {
    const uint64_t drafter = p.stage1.dspark_bytes > 0 && !in.even_only ? kDsparkOverflowBytes : 0;
    return std::max(p.stage0.overflow_bytes, p.stage1.overflow_bytes + drafter);
  };
  auto better = [&](const SplitPlan &a, const SplitPlan &b) {
    const uint64_t a_max_ov = max_ov(a), b_max_ov = max_ov(b);
    if (a_max_ov != b_max_ov) return a_max_ov < b_max_ov;
    const uint64_t a_tot_ov = a.stage0.overflow_bytes + a.stage1.overflow_bytes;
    const uint64_t b_tot_ov = b.stage0.overflow_bytes + b.stage1.overflow_bytes;
    if (a_tot_ov != b_tot_ov) return a_tot_ov < b_tot_ov;
    const uint64_t a_peak = std::max(a.stage0.total_bytes, a.stage1.total_bytes);
    const uint64_t b_peak = std::max(b.stage0.total_bytes, b.stage1.total_bytes);
    if (a_peak != b_peak) return a_peak < b_peak;
    const uint64_t a_diff = a.stage0.total_bytes > a.stage1.total_bytes ? a.stage0.total_bytes - a.stage1.total_bytes
                                                                        : a.stage1.total_bytes - a.stage0.total_bytes;
    const uint64_t b_diff = b.stage0.total_bytes > b.stage1.total_bytes ? b.stage0.total_bytes - b.stage1.total_bytes
                                                                        : b.stage1.total_bytes - b.stage0.total_bytes;
    if (a_diff != b_diff) return a_diff < b_diff;
    return a.split_layer < b.split_layer;
  };
  const int step = in.even_only ? 2 : 1;
  for (int s = min_split + step; s <= max_split; s += step) {
    const SplitPlan cand = make_plan(s);
    // Past split=20, Stage 0 is the slower stage and sets the decode cycle. Give it the fewest layers that fit.
    if (!in.even_only && fits(cand)) return cand;
    if (better(cand, best)) best = cand;
  }
  return best;
}

// Complete F19's post on the sender. The next attention pre still needs the lagged coefficients.
// Append whole FP32 records after the live BF16 streams so each peer pair needs only one copy.
inline size_t bytes(int rows, int hidden) {
  return static_cast<size_t>(rows) * (kernels::kMhcStreams * hidden * sizeof(uint16_t) + sizeof(kernels::MhcMix));
}
template <typename Bf16>
kernels::MhcMix *mix(Bf16 *res, int rows, int hidden) {
  static_assert(sizeof(Bf16) == 2);
  return reinterpret_cast<kernels::MhcMix *>(res + static_cast<size_t>(rows) * kernels::kMhcStreams * hidden);
}

// The sender and receiver use different SYCL contexts. Wait on the host
// at the first read of this lane, never on the peer's compute queue.
class Handoff {
 public:
  struct Link;
  std::shared_ptr<Link> link;

  template <class Sender, class Receiver>
  void transfer(Sender &src, Receiver &dst, int rows, int hidden) {
    if (pending_) throw std::logic_error("deepseek41 PP2 lane still in use");
    auto send = [&](int r) {
      return src.queue(r).memcpy(dst.res(r), src.res(r), bytes(rows, hidden));
    };
    std::array events{send(0), send(1), send(2), send(3)};
    pending_ = [events = std::move(events)]() mutable {
      for (auto &event : events) event.wait_and_throw();
    };
  }

  struct KvCopyRun {
    const void *src_lat = nullptr;
    void *dst_lat = nullptr;
    size_t lat_bytes = 0;
    const void *src_sc = nullptr;
    void *dst_sc = nullptr;
    size_t sc_bytes = 0;
    const void *src_ik = nullptr;
    void *dst_ik = nullptr;
    size_t ik_bytes = 0;
  };

  void drain();
  int split_layer() const;
  void copy_kv_runs(const std::array<std::vector<KvCopyRun>, ranks> &runs);

  template <class WaitFn>
  void set_pending(WaitFn fn) {
    if (pending_) throw std::logic_error("deepseek41 PP2 lane still in use");
    pending_ = std::move(fn);
    discard_ = {};
  }

  template <class WaitFn, class DiscardFn>
  void set_pending(WaitFn fn, DiscardFn discard_fn) {
    if (pending_) throw std::logic_error("deepseek41 PP2 lane still in use");
    pending_ = std::move(fn);
    discard_ = std::move(discard_fn);
  }

  bool pending() const { return static_cast<bool>(pending_); }

  void consume() {
    if (!pending_) throw std::logic_error("deepseek41 PP2 missing or stale handoff");
    discard_ = {};
    std::exchange(pending_, {})();
  }

  void consume_if_pending() {
    if (pending_) consume();
  }

  void discard_if_pending() {
    if (!pending_) return;
    pending_ = {};
    if (auto fn = std::exchange(discard_, {})) fn();
  }

 private:
  std::function<void()> pending_;
  std::function<void()> discard_;
};

// Run Stage 0 independently through the end of the Stage 1 draft.
// Join before either side reuses a lane or the engine can change slots.
template<class Produce, class Consume>
void overlap(Produce produce, Consume consume) {
  auto pending = std::async(std::launch::async, produce);
  consume();
  pending.get();
}

// The schedule of the A, B, A layout for a number of pieces (microbatches of a step, or chunks of a prompt). In beat t,
// group A runs the second part of piece t - 2 and then the first part of piece t, while group B runs piece t - 1 on a
// second thread. swap(t) runs between the beats, on idle groups. The second part goes first: its rows are the oldest, and
// the two parts share group A's buffers for the CSA selections.
template <class Front, class Middle, class Back, class Swap>
void aba_beats(int pieces, Front front, Middle middle, Back back, Swap swap) {
  for (int t = 0; t < pieces + 2; ++t) {
    const int m = t - 1, b = t - 2;
    auto group_a = [&] {
      if (b >= 0 && b < pieces) back(b);
      if (t < pieces) front(t);
    };
    const bool a_runs = b >= 0 || t < pieces, b_runs = m >= 0 && m < pieces;
    if (a_runs && b_runs) overlap([&] { middle(m); }, group_a);
    else if (b_runs) middle(m);
    else group_a();
    swap(t);
  }
}

// The bare step API has no host flag. Bind each projection to its final
// destination. Only Model::logits copies rows to the host. Head exposes a
// read-only card view, but this caller owns the mutable head exclusively.
template<class Head, class Submit>
void with_logits(Head &head, std::array<float *, ranks> buffers, Submit submit) {
  auto swap = [&] {
    for (int r = 0; r < ranks; ++r)
      std::swap(const_cast<typename Head::Card &>(head.card(r)).logits, buffers[r]);
  };
  swap();
  try {
    submit();
  } catch (...) {
    swap();
    throw;
  }
  swap();
}

// Only the accepted prefix can be committed to the drafter. The next Stage 0 Engram
// lookup must use that same prefix, including when verification rejected the first ID.
inline void rollback(int rejected, int64_t &first, int64_t &second, std::vector<int32_t> &history) {
  if (first != second || static_cast<size_t>(first) != history.size() || rejected < 0 || rejected > first)
    throw std::logic_error("deepseek41 PP2 inconsistent verification positions");
  second -= rejected;
  first = second;
  history.resize(static_cast<size_t>(first));
}

// Each stage reuses its step scratch once per microbatch. Round down
// before doubling so an odd chain width cannot overflow the first half.
constexpr int verify_rows_cap(int step_cap, int width) {
  return 2 * (step_cap / width) * width;
}

// Never split an anchor from its draft tokens.
constexpr int chunk_rows(int rows, int seg_rows, int step_cap) {
  return seg_rows ? ((rows / seg_rows + 1) / 2) * seg_rows : step_cap;
}

struct Chunk {
  int begin, rows;
};

// The producer sends into the inactive receiver buffers. Swap only after
// both the transfer and the previous consumer have finished on every rank.
// Prompts run one after the other: the first chunk of the next prompt is sent
// while the last chunk of the prompt before it is consumed.
// send(prompt, chunk) and consume(prompt, chunk, last chunk of its prompt).
template <class Send, class Swap, class Consume>
void prompts_pipeline(std::span<const int> lengths, int cap, Send send, Swap swap, Consume consume) {
  if (lengths.empty()) return;
  size_t p = 0;
  Chunk current{0, std::min(lengths[0], cap)};
  send(p, current);
  for (;;) {
    swap();
    const int end = current.begin + current.rows;
    const bool last = end == lengths[p];
    const size_t q = last ? p + 1 : p;
    if (q == lengths.size()) {
      consume(p, current, true);
      return;
    }
    const int begin = last ? 0 : end;
    const Chunk next{begin, std::min(lengths[q] - begin, cap)};
    auto pending = std::async(std::launch::async, send, q, next);
    consume(p, current, last);
    pending.get();
    p = q;
    current = next;
  }
}

template <class Send, class Swap, class Consume>
void prompt_pipeline(int n, int cap, Send send, Swap swap, Consume consume) {
  prompts_pipeline(std::span<const int>(&n, 1), cap, [&](size_t, Chunk b) { send(b); }, swap,
                   [&](size_t, Chunk b, bool last) { consume(b, last); });
}

// ---- B=1 PP2 x TP4 Concurrent Socket-1 PEARL DSpark + Socket-0 Lookahead (100% lossless) -------------------------------

struct PearlCandidate {
  int32_t anchor = -1;
  int expected_keep = 0;      // 1..rlen
  bool shifted_leaf = false;  // true: anchor is tokens[rlen-1]; row.ids[0] predicts bonus, row.ids[1..] are drafts
};

struct PearlHit {
  bool hit = false;
  bool full_p2 = false;
  DraftRow row;
};

struct PearlBeamPlan {
  bool valid = false;
  int leaf_row = -1;
  int leaf_depth = 0;
  int32_t submit_anchor = -1;
  int32_t direct_anchor = -1;  // >= 0: pruned Beam-0 child direct match; < 0: reroot top-4 subtree on target pick
};

// Online tok/s self-gating for B=1 PEARL: compares true inter-step tok/s (keep / step_ms) on PEARL-hit steps
// against exact steps and auto-suppresses PEARL for 32 steps if lagged-feature acceptance drops below break-even.
struct PearlGate {
  double exact_tps_ema = 0.0;
  double pearl_tps_ema = 0.0;
  int exact_obs = 0;
  int pearl_obs = 0;
  int suppress = 0;
  uint64_t launches = 0;
  uint64_t hits = 0;
  uint64_t p2_launches = 0;
  uint64_t p2_hits = 0;

  void reset() {
    exact_tps_ema = 0.0;
    pearl_tps_ema = 0.0;
    exact_obs = 0;
    pearl_obs = 0;
    suppress = 0;
  }

  bool allow() {
    if (suppress > 0) {
      --suppress;
      return false;
    }
    return true;
  }

  void observe(bool from_pearl, int accepted_tokens, double step_ms) {
    if (accepted_tokens < 1 || !(step_ms > 0.05)) return;
    const double tps = static_cast<double>(accepted_tokens) / (step_ms * 1e-3);
    if (from_pearl) {
      ++pearl_obs;
      pearl_tps_ema = pearl_obs == 1 ? tps : pearl_tps_ema + 0.20 * (tps - pearl_tps_ema);
      if (pearl_obs >= 6 && exact_obs >= 4 && pearl_tps_ema < exact_tps_ema * 0.98) {
        suppress = 32;
        pearl_obs = 0;
      }
    } else {
      ++exact_obs;
      exact_tps_ema = exact_obs == 1 ? tps : exact_tps_ema + 0.20 * (tps - exact_tps_ema);
    }
  }
};

// Exact greedy walk down a NativeTreeMask from root 0 using target picks[0..rows-1].
// Writes visited row indices into out_path (if non-null) and returns path length >= 1.
inline int greedy_tree_accept_path(const NativeTreeMask &mask, const int32_t *tokens, const int32_t *picks,
                                   int *out_path = nullptr) {
  if (!tokens || !picks || mask.rows < 1) return 0;
  int cur = 0;
  int n = 0;
  if (out_path) out_path[n] = 0;
  ++n;
  while (true) {
    const int32_t pick = picks[cur];
    int next = -1;
    for (int r = cur + 1; r < mask.rows; ++r) {
      if (mask.parent[r] == cur && tokens[r] == pick) {
        next = r;
        break;
      }
    }
    if (next < 0) break;
    if (out_path) out_path[n] = next;
    ++n;
    cur = next;
  }
  return n;
}

// Re-root a MarkovBeamTree on an arbitrary node index `root_node` (extracting its connected subtree
// in causal topological order up to `max_nodes`, with exact NativeTreeMask).
inline bool reroot_beam_at_node(const spark::MarkovBeamTree &src, int root_node, int min_nodes, int max_nodes,
                                spark::MarkovBeamTree &out) {
  out = {};
  const int n = std::min(src.count, spark::markov_tree_max_nodes);
  const int cap_n = std::clamp(max_nodes, 1, spark::markov_tree_max_nodes);
  if (root_node < 0 || root_node >= n) return false;
  int8_t remap[spark::markov_tree_max_nodes];
  for (int i = 0; i < spark::markov_tree_max_nodes; ++i) remap[i] = -1;
  out.count = 1;
  out.ids[0] = src.ids[root_node];
  out.parent[0] = -1;
  out.step_prob[0] = 1.f;
  out.cum_prob[0] = 1.f;
  remap[root_node] = 0;
  for (int r = root_node + 1; r < n && out.count < cap_n; ++r) {
    const int p = static_cast<int>(src.parent[r]);
    if (p < 0 || p >= r || remap[p] < 0) continue;
    const int nr = out.count++;
    remap[r] = static_cast<int8_t>(nr);
    out.ids[nr] = src.ids[r];
    out.parent[nr] = remap[p];
    out.step_prob[nr] = src.step_prob[r];
    out.cum_prob[nr] = out.cum_prob[remap[p]] * src.step_prob[r];
  }
  if (out.count < std::max(2, min_nodes)) {
    out = {};
    return false;
  }
  NativeTreeMask::build_unchecked(out.parent, out.count, out.mask);
  return true;
}

inline bool trim_beam_tree(const spark::MarkovBeamTree &src, int min_nodes, int max_nodes,
                           spark::MarkovBeamTree &out) {
  return reroot_beam_at_node(src, 0, min_nodes, max_nodes, out);
}

// Re-root a MarkovBeamTree on a depth-1 child matching new_root_tok (any of top-4 M=4 beams),
// extracting its connected subtree in causal topological order with exact NativeTreeMask.
inline bool reroot_beam_tree(const spark::MarkovBeamTree &src, int32_t new_root_tok, int min_nodes,
                             spark::MarkovBeamTree &out) {
  out = {};
  const int n = std::min(src.count, spark::markov_tree_max_nodes);
  if (n < 2) return false;
  int root_c = -1;
  for (int r = 1; r < n; ++r) {
    if (src.parent[r] == 0 && src.ids[r] == new_root_tok) {
      root_c = r;
      break;
    }
  }
  if (root_c < 0) return false;
  return reroot_beam_at_node(src, root_c, min_nodes, spark::markov_tree_max_nodes, out);
}

// Extract the primary Beam-0 spine node indices from a NativeTreeMask (root 0 following first child).
inline int extract_beam_spine(const NativeTreeMask &mask, int *out_spine) {
  if (!out_spine || mask.rows < 1) return 0;
  int cur = 0;
  int sp_len = 0;
  out_spine[sp_len++] = 0;
  while (sp_len < NativeTreeMask::kMaxNodes) {
    int next = -1;
    for (int r = cur + 1; r < mask.rows; ++r) {
      if (mask.parent[r] == cur) {
        next = r;
        break;
      }
    }
    if (next < 0) break;
    out_spine[sp_len++] = next;
    cur = next;
  }
  return sp_len;
}

// ---- Multi-Root Continuous SpecPP2-B1 Lookahead Forest (100% lossless, KLD = 0.000000) ---------------------------------
// Packs up to 3 high-probability exit roots from step t into uniform-segment NativeTreeMask lanes on Socket 0:
//   Root 0: Full-accept exit (top-1 / top-2 bonus tokens from P1 DSpark at p0 + sp_len).
//   Root 1: Late rejection exit (depth d-1 runner-up alternative from saved beam tree at p0 + sp_len - 1).
//   Root 2: Mid-tree rejection exit (depth d-2 runner-up alternative at p0 + sp_len - 2, or Beam-1 leaf exit).
// Each root runs in its own segment k (seg_rows = S) with exact seg_pin_[k].pos = root[k].pos0, exact per-segment
// Engram n-grams, exact Zone 0/1/2 CSA causal masks, and exact per-root top-512 CSA index selection at all contexts.
struct SpecForestRoot {
  int exit_node = -1;               // exit node index in step t's verify tree
  int exit_len = 0;                 // accepted path length (keep) in step t
  int64_t pos0 = 0;                 // sequence start position for this root
  int seg_index = 0;                // segment index k in the packed forest
  spark::MarkovBeamTree tree{};     // exact non-chain subtree packed in Stage 0 (count >= 3, !mask.is_chain())
  spark::MarkovBeamTree raw_tree{}; // untrimmed subtree (up to 16 nodes) preserving d-1/d-2 alternates for step t+2
  bool direct_p1 = false;           // true if sourced from fresh P1 DSpark
  bool from_spine = true;           // true if exit_node lies on step t's Beam-0 spine
};

struct SpecForestPlan {
  static constexpr int kMaxRoots = 3;
  static constexpr int kMaxForestRows = 16;  // <= 16 rows: fits B70 StepGraph buckets and scratch lanes
  bool valid = false;
  int slot = -1;
  int lane = 1;
  int root_count = 0;
  int seg_rows = 0;
  int total_rows = 0;
  int max_depth = 0;
  int64_t max_pos_need = 0;
  std::array<SpecForestRoot, kMaxRoots> roots{};
  std::array<int32_t, kMaxForestRows> tokens{};
  std::array<uint64_t, kMaxForestRows> tree_mask{};
  std::array<int32_t, kMaxForestRows> tree_pos{};
  std::array<int8_t, kMaxForestRows> local_parent{};
  std::array<int8_t, kMaxForestRows> seg_of_row{};
};

struct SpecForestMatch {
  bool hit = false;
  int root_idx = -1;
  int rows = 0;
  bool contiguous = false;
  std::array<int, NativeTreeMask::kMaxNodes> forest_rows{};
};

// Build a 100%-lossless Multi-Root Lookahead Forest from step t's verify tree, P1 DSpark beam tree,
// and saved 16-node MarkovBeamTree. Filters roots to non-chain subtrees (!mask.is_chain(), count >= 3)
// so verify_tree_mask routes every hit through NativeTreeMask bit-for-bit identically to standalone Stage 0.
inline SpecForestPlan build_spec_forest(int slot, int64_t p0, int64_t cap, int step_cap, int vocab,
                                        const NativeTreeMask &cur_mask, const int32_t *cur_tokens,
                                        const PearlBeamPlan &bplan, const spark::MarkovBeamTree *p1_tree,
                                        const spark::MarkovBeamTree *last_beam, bool saved_match,
                                        int target_lane, int min_primary_nodes = 4, int min_alt_nodes = 3) {
  SpecForestPlan plan{};
  if (slot < 0 || !cur_tokens || cur_mask.rows < 2 || vocab < 1 || step_cap < 4) return plan;
  const int row_budget = std::min(SpecForestPlan::kMaxForestRows, step_cap);
  int spine[NativeTreeMask::kMaxNodes]{};
  const int sp_len = extract_beam_spine(cur_mask, spine);
  if (sp_len < 2) return plan;

  // Map a node path in cur_mask to its corresponding node index in last_beam (if saved_match).
  auto find_in_last = [&](int cur_node) -> int {
    if (!saved_match || !last_beam || last_beam->count < 2 || last_beam->ids[0] != cur_tokens[0]) return -1;
    int path[NativeTreeMask::kMaxNodes]{};
    int plen = 0;
    for (int u = cur_node; u >= 0 && plen < NativeTreeMask::kMaxNodes; u = cur_mask.parent[u]) path[plen++] = u;
    std::reverse(path, path + plen);
    int rcur = 0;
    for (int i = 1; i < plen; ++i) {
      int rnext = -1;
      for (int r = rcur + 1; r < last_beam->count; ++r) {
        if (last_beam->parent[r] == rcur && last_beam->ids[r] == cur_tokens[path[i]]) {
          rnext = r;
          break;
        }
      }
      if (rnext < 0) return -1;
      rcur = rnext;
    }
    return rcur;
  };

  auto has_child_in_cur = [&](int cur_node, int32_t tok) -> bool {
    for (int r = cur_node + 1; r < cur_mask.rows; ++r)
      if (cur_mask.parent[r] == cur_node && cur_tokens[r] == tok) return true;
    return false;
  };

  // Collect raw candidates before choosing the uniform segment width S.
  std::vector<SpecForestRoot> cands;
  auto push_cand = [&](int exit_node, int exit_len, const spark::MarkovBeamTree &sub,
                       const spark::MarkovBeamTree &raw_sub, bool direct_p1, bool from_spine) {
    if (exit_node < 0 || exit_len < 1 || sub.count < 3 || sub.mask.is_chain()) return;
    if (sub.ids[0] < 0 || sub.ids[0] >= vocab) return;
    const int64_t rpos0 = p0 + exit_len;
    if (rpos0 + sub.mask.max_depth + 1 > cap || rpos0 + sub.mask.max_depth + 1 > 1048576) return;
    for (int r = 0; r < sub.count; ++r)
      if (sub.ids[r] < 0 || sub.ids[r] >= vocab) return;
    for (const auto &ex : cands)
      if (ex.pos0 == rpos0 && ex.tree.ids[0] == sub.ids[0]) return;
    SpecForestRoot root{};
    root.exit_node = exit_node;
    root.exit_len = exit_len;
    root.pos0 = rpos0;
    root.tree = sub;
    root.raw_tree = raw_sub.count >= sub.count ? raw_sub : sub;
    root.direct_p1 = direct_p1;
    root.from_spine = from_spine;
    cands.push_back(root);
  };

  // Priority 1: Full-accept exit roots from P1 DSpark (direct anchor or top-2 depth-1 children).
  std::vector<std::pair<spark::MarkovBeamTree, spark::MarkovBeamTree>> p1_extra_subs;
  if (bplan.valid && p1_tree && p1_tree->count >= 3) {
    const int exit_len = bplan.leaf_depth + 1;
    if (bplan.direct_anchor >= 0) {
      spark::MarkovBeamTree sub{};
      if (trim_beam_tree(*p1_tree, min_primary_nodes, 8, sub))
        push_cand(bplan.leaf_row, exit_len, sub, *p1_tree, true, true);
    } else {
      std::vector<std::pair<float, int>> d1;
      for (int r = 1; r < p1_tree->count; ++r) {
        if (p1_tree->parent[r] == 0 && p1_tree->ids[r] >= 0 && p1_tree->ids[r] < vocab)
          d1.push_back({p1_tree->step_prob[r], r});
      }
      std::sort(d1.begin(), d1.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      for (size_t idx = 0; idx < d1.size() && idx < 2; ++idx) {
        spark::MarkovBeamTree raw_sub{}, sub{};
        const int need_n = idx == 0 ? min_primary_nodes : min_alt_nodes;
        if (reroot_beam_at_node(*p1_tree, d1[idx].second, need_n, spark::markov_tree_max_nodes, raw_sub) &&
            trim_beam_tree(raw_sub, need_n, 8, sub) && !sub.mask.is_chain()) {
          if (idx == 0) push_cand(bplan.leaf_row, exit_len, sub, raw_sub, true, true);
          else p1_extra_subs.push_back({sub, raw_sub});
        }
      }
    }
  } else if (saved_match && last_beam && sp_len >= 2) {
    // On a P2 hit without fresh P1 DSpark, harvest pruned Beam-0 leaf continuation if present in last_beam.
    const int rleaf = find_in_last(spine[sp_len - 1]);
    if (rleaf >= 0) {
      int best_c = -1;
      float best_p = -1.f;
      for (int r = rleaf + 1; r < last_beam->count; ++r) {
        if (last_beam->parent[r] == rleaf && !has_child_in_cur(spine[sp_len - 1], last_beam->ids[r]) &&
            last_beam->step_prob[r] > best_p) {
          best_p = last_beam->step_prob[r];
          best_c = r;
        }
      }
      if (best_c >= 0) {
        spark::MarkovBeamTree raw_sub{}, sub{};
        if (reroot_beam_at_node(*last_beam, best_c, min_primary_nodes, spark::markov_tree_max_nodes, raw_sub) &&
            trim_beam_tree(raw_sub, min_primary_nodes, 8, sub))
          push_cand(spine[sp_len - 1], sp_len, sub, raw_sub, false, true);
      }
    }
  }

  // Priority 2: Depth d-1 reject exit (pruned runner-up sibling at spine[sp_len - 2]).
  // Priority 3: Depth d-2 reject exit (pruned runner-up sibling at spine[sp_len - 3]).
  auto try_pruned_exit = [&](int cur_node, int exit_len, bool from_spine) {
    const int rnode = find_in_last(cur_node);
    if (rnode < 0) return;
    std::vector<std::pair<float, int>> sibs;
    for (int r = rnode + 1; r < last_beam->count; ++r) {
      if (last_beam->parent[r] == rnode && !has_child_in_cur(cur_node, last_beam->ids[r]))
        sibs.push_back({last_beam->step_prob[r], r});
    }
    std::sort(sibs.begin(), sibs.end(), [](const auto &a, const auto &b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    for (const auto &[prob, rc] : sibs) {
      (void)prob;
      spark::MarkovBeamTree raw_sub{}, sub{};
      if (reroot_beam_at_node(*last_beam, rc, min_alt_nodes, spark::markov_tree_max_nodes, raw_sub) &&
          trim_beam_tree(raw_sub, min_alt_nodes, 6, sub) && !sub.mask.is_chain()) {
        push_cand(cur_node, exit_len, sub, raw_sub, false, from_spine);
        return;
      }
    }
  };
  if (sp_len >= 3) try_pruned_exit(spine[sp_len - 2], sp_len - 1, true);
  if (sp_len >= 4) try_pruned_exit(spine[sp_len - 3], sp_len - 2, true);

  // Fill remaining root slots (up to kMaxRoots = 3) with full-accept top-2 bonus from P1 DSpark.
  if (bplan.valid) {
    for (const auto &[sub2, raw2] : p1_extra_subs)
      if (static_cast<int>(cands.size()) < SpecForestPlan::kMaxRoots)
        push_cand(bplan.leaf_row, bplan.leaf_depth + 1, sub2, raw2, true, true);
  }
  if (cands.empty()) return plan;

  const int M = std::min(static_cast<int>(cands.size()), SpecForestPlan::kMaxRoots);
  const int seg_cap = std::min(8, row_budget / M);
  if (seg_cap < 3) return plan;

  // Trim each chosen root to <= seg_cap while keeping non-chain structure, then choose uniform seg_rows S.
  std::vector<SpecForestRoot> final_roots;
  int max_cnt = 0;
  for (int k = 0; k < M; ++k) {
    SpecForestRoot r = cands[static_cast<size_t>(k)];
    if (r.tree.count > seg_cap) {
      spark::MarkovBeamTree trimmed{};
      if (!trim_beam_tree(r.tree, 3, seg_cap, trimmed) || trimmed.mask.is_chain()) continue;
      r.tree = trimmed;
    }
    max_cnt = std::max(max_cnt, r.tree.count);
    final_roots.push_back(r);
  }
  if (final_roots.empty()) return plan;
  const int final_M = static_cast<int>(final_roots.size());
  const int S = std::min(max_cnt, row_budget / final_M);
  if (S < 3 || final_M * S > row_budget) return plan;

  plan.valid = true;
  plan.slot = slot;
  plan.lane = target_lane & 1;
  plan.root_count = final_M;
  plan.seg_rows = S;
  plan.total_rows = final_M * S;
  plan.max_depth = 0;
  plan.max_pos_need = plan.total_rows;
  for (int k = 0; k < final_M; ++k) {
    auto &dst = plan.roots[static_cast<size_t>(k)];
    dst = final_roots[static_cast<size_t>(k)];
    dst.seg_index = k;
    plan.max_depth = std::max(plan.max_depth, dst.tree.mask.max_depth);
    plan.max_pos_need = std::max(plan.max_pos_need, dst.pos0 + dst.tree.mask.max_depth + 1);
    const int base = k * S;
    for (int j = 0; j < S; ++j) {
      const size_t r = static_cast<size_t>(base + j);
      plan.seg_of_row[r] = static_cast<int8_t>(k);
      if (j < dst.tree.count) {
        plan.tokens[r] = dst.tree.ids[j];
        plan.tree_mask[r] = dst.tree.mask.tree_mask[j];
        plan.tree_pos[r] = static_cast<int32_t>(dst.pos0 + dst.tree.mask.depth[j]);
        plan.local_parent[r] = dst.tree.parent[j];
      } else {
        // Harmless segment-tail pad (never referenced by any active row's bitmask).
        plan.tokens[r] = dst.tree.ids[0];
        plan.tree_mask[r] = 1ull;
        plan.tree_pos[r] = static_cast<int32_t>(dst.pos0);
        plan.local_parent[r] = -1;
      }
    }
  }
  return plan;
}

// Verify 100% bit-exact match of (slot, pos0, token IDs, causal tree parent/mask) against any root
// in a pre-executed Multi-Root SpecForestPlan (supports both exact trees and DynaSpec-trimmed prefix subtrees).
inline SpecForestMatch match_spec_forest(const SpecForestPlan &plan, int slot, int64_t pos0,
                                         const int32_t *tokens, const NativeTreeMask &mask) {
  SpecForestMatch out{};
  if (!plan.valid || plan.slot != slot || !tokens || mask.rows < 2 || mask.is_chain() ||
      mask.rows > plan.seg_rows)
    return out;
  for (int k = 0; k < plan.root_count; ++k) {
    const auto &root = plan.roots[static_cast<size_t>(k)];
    if (root.pos0 != pos0 || root.tree.count < mask.rows || root.tree.ids[0] != tokens[0]) continue;
    int map[NativeTreeMask::kMaxNodes]{};
    map[0] = 0;
    bool ok = true;
    for (int j = 1; j < mask.rows; ++j) {
      const int p_in = static_cast<int>(mask.parent[j]);
      if (p_in < 0 || p_in >= j) {
        ok = false;
        break;
      }
      const int p_root = map[p_in];
      int found = -1;
      for (int c = p_root + 1; c < root.tree.count; ++c) {
        if (static_cast<int>(root.tree.parent[c]) == p_root && root.tree.ids[c] == tokens[j]) {
          found = c;
          break;
        }
      }
      if (found < 0) {
        ok = false;
        break;
      }
      map[j] = found;
    }
    if (!ok) continue;
    // Double-check exact causal ancestor bitmask equivalence across every pair (j, a).
    for (int j = 0; j < mask.rows && ok; ++j) {
      if (static_cast<int>(root.tree.mask.depth[map[j]]) != static_cast<int>(mask.depth[j])) {
        ok = false;
        break;
      }
      uint64_t expected_mask = 0ull;
      for (int a = 0; a <= j; ++a)
        if (mask.attends(j, a)) expected_mask |= (1ull << static_cast<unsigned>(map[a]));
      if (root.tree.mask.tree_mask[map[j]] != expected_mask) ok = false;
    }
    if (!ok) continue;
    out.hit = true;
    out.root_idx = k;
    out.rows = mask.rows;
    out.contiguous = true;
    const int base = k * plan.seg_rows;
    for (int j = 0; j < mask.rows; ++j) {
      out.forest_rows[static_cast<size_t>(j)] = base + map[j];
      if (j > 0 && out.forest_rows[static_cast<size_t>(j)] != out.forest_rows[static_cast<size_t>(j - 1)] + 1)
        out.contiguous = false;
    }
    return out;
  }
  return out;
}

// Plan a Socket-1 concurrent PEARL Markov beam pre-draft for the active verify tree (or collapsed chain).
// Uses a pruned Beam-0 child from saved_raw when available (e.g. beam8 / DynaSpec trimmed depth < 5),
// otherwise pre-drafts from Beam-0's leaf token so top-4 depth-1 children can be re-rooted on hit.
inline PearlBeamPlan plan_beam_pearl(const NativeTreeMask &mask, const int32_t *tokens,
                                     const spark::MarkovBeamTree *saved_raw, bool saved_match, int vocab) {
  PearlBeamPlan plan{};
  if (!tokens || mask.rows < 2 || vocab < 1) return plan;
  int cur = 0;
  int spine[NativeTreeMask::kMaxNodes]{};
  int sp_len = 0;
  spine[sp_len++] = 0;
  while (sp_len < NativeTreeMask::kMaxNodes) {
    int next = -1;
    for (int r = cur + 1; r < mask.rows; ++r) {
      if (mask.parent[r] == cur) {
        next = r;
        break;
      }
    }
    if (next < 0) break;
    spine[sp_len++] = next;
    cur = next;
  }
  const int leaf_depth = static_cast<int>(mask.depth[cur]);
  if (leaf_depth < 1 || tokens[cur] < 0 || tokens[cur] >= vocab) return plan;
  plan.leaf_row = cur;
  plan.leaf_depth = leaf_depth;
  if (saved_match && saved_raw && saved_raw->count > 1 && saved_raw->ids[0] == tokens[0]) {
    int rcur = 0;
    bool ok = true;
    for (int i = 1; i < sp_len; ++i) {
      int rnext = -1;
      for (int r = rcur + 1; r < saved_raw->count; ++r) {
        if (saved_raw->parent[r] == rcur && saved_raw->ids[r] == tokens[spine[i]]) {
          rnext = r;
          break;
        }
      }
      if (rnext < 0) {
        ok = false;
        break;
      }
      rcur = rnext;
    }
    if (ok) {
      for (int r = rcur + 1; r < saved_raw->count; ++r) {
        if (saved_raw->parent[r] == rcur && saved_raw->ids[r] >= 0 && saved_raw->ids[r] < vocab) {
          plan.submit_anchor = saved_raw->ids[r];
          plan.direct_anchor = saved_raw->ids[r];
          plan.valid = true;
          return plan;
        }
      }
    }
  }
  plan.submit_anchor = tokens[cur];
  plan.direct_anchor = -1;
  plan.valid = true;
  return plan;
}

// Build up to min(6, 32 / d_pred) speculative Socket-1 linear PEARL candidates for [tokens[0..rlen-1]].
// Candidate 0 is always the full-accept continuation (direct lookahead token if drafted past rlen-1,
// else shifted leaf tokens[rlen-1] when d_pred >= 3); candidates 1..M-1 cover runner-up alternates when
// allow_multi is true (committed == p0 so DSparkGpu::submit executes 0 commits and never duplicates work).
inline std::vector<PearlCandidate> build_linear_pearl_candidates(const int32_t *tokens, int rlen,
                                                                 const DraftRow *last_draft, bool last_draft_match,
                                                                 int d_pred, int vocab, bool allow_multi) {
  std::vector<PearlCandidate> cands;
  if (!tokens || rlen < 2 || d_pred < 1 || vocab < 1) return cands;
  bool verified_matches_last = false;
  if (last_draft_match && last_draft && static_cast<int>(last_draft->ids.size()) >= rlen - 1) {
    verified_matches_last = true;
    for (int j = 0; j < rlen - 1; ++j) {
      if (last_draft->ids[static_cast<size_t>(j)] != tokens[j + 1]) {
        verified_matches_last = false;
        break;
      }
    }
  }
  if (verified_matches_last && static_cast<int>(last_draft->ids.size()) >= rlen) {
    const int32_t next_tok = last_draft->ids[static_cast<size_t>(rlen - 1)];
    if (next_tok >= 0 && next_tok < vocab) cands.push_back({next_tok, rlen, false});
  } else if (d_pred >= 3 && tokens[rlen - 1] >= 0 && tokens[rlen - 1] < vocab) {
    cands.push_back({tokens[rlen - 1], rlen, true});
  }
  if (!allow_multi || !verified_matches_last) return cands;
  const int max_cands = std::min(6, std::max(1, kernels::kStepRows32 / std::max(1, d_pred)));
  for (int j = 0; j < rlen - 1 && static_cast<int>(cands.size()) < max_cands; ++j) {
    if (j >= static_cast<int>(last_draft->alternate.size())) break;
    const int32_t alt = last_draft->alternate[static_cast<size_t>(j)];
    if (alt < 0 || alt >= vocab || alt == tokens[j + 1]) continue;
    bool dup = false;
    for (const auto &c : cands) {
      if (!c.shifted_leaf && c.anchor == alt) {
        dup = true;
        break;
      }
    }
    if (!dup) cands.push_back({alt, j + 1, false});
  }
  return cands;
}

inline PearlHit match_linear_pearl_hit(const std::vector<PearlCandidate> &cands, const std::vector<DraftRow> &rows,
                                       int rlen, int keep, int32_t anchor) {
  PearlHit out{};
  const size_t n = std::min(cands.size(), rows.size());
  for (size_t i = 0; i < n; ++i) {
    if (!cands[i].shifted_leaf && cands[i].anchor == anchor && rows[i].ids.size() >= 2) {
      out.hit = true;
      out.full_p2 = (i == 0 && keep == rlen);
      out.row = rows[i];
      return out;
    }
  }
  if (keep == rlen && n > 0 && cands[0].shifted_leaf && rows[0].ids.size() >= 3 && rows[0].ids[0] == anchor) {
    out.hit = true;
    out.full_p2 = true;
    out.row.ids.assign(rows[0].ids.begin() + 1, rows[0].ids.end());
    if (rows[0].alternate.size() == rows[0].ids.size())
      out.row.alternate.assign(rows[0].alternate.begin() + 1, rows[0].alternate.end());
    if (rows[0].confidence.size() == rows[0].ids.size())
      out.row.confidence.assign(rows[0].confidence.begin() + 1, rows[0].confidence.end());
  }
  return out;
}

inline std::vector<int32_t> build_p2_tokens(const PearlCandidate &cand0, const DraftRow &row0, int max_drafts,
                                            float cutoff, int vocab) {
  std::vector<int32_t> out;
  if (max_drafts < 1 || vocab < 1) return out;
  int32_t anchor = -1;
  size_t first_draft = 0;
  if (cand0.shifted_leaf) {
    if (row0.ids.size() < 3) return out;
    anchor = row0.ids[0];
    first_draft = 1;
  } else {
    if (row0.ids.size() < 2) return out;
    anchor = cand0.anchor;
    first_draft = 0;
  }
  if (anchor < 0 || anchor >= vocab) return out;
  out.push_back(anchor);
  const int avail = static_cast<int>(row0.ids.size() - first_draft);
  const int lim = std::min(max_drafts, avail);
  for (int j = 0; j < lim; ++j) {
    const size_t idx = first_draft + static_cast<size_t>(j);
    if (cutoff > 0.f && idx < row0.confidence.size() && !(row0.confidence[idx] >= cutoff)) break;
    const int32_t tok = row0.ids[idx];
    if (tok < 0 || tok >= vocab) break;
    out.push_back(tok);
  }
  if (out.size() < 2) out.clear();
  return out;
}

template <class Fn>
void stage_single_slot(int64_t *positions, std::vector<int32_t> *history, int slot, int64_t start, Fn fn) {
  const int64_t orig_pos = positions[slot];
  std::vector<int32_t> suffix;
  bool has_seq = false;
  if (history) {
    auto &seq = history[slot];
    if (seq.size() >= static_cast<size_t>(start)) {
      suffix.assign(seq.begin() + start, seq.end());
      has_seq = true;
    }
  }
  positions[slot] = start;
  auto restore = [&] {
    if (history && has_seq) {
      auto &seq = history[slot];
      seq.resize(static_cast<size_t>(start));
      seq.insert(seq.end(), suffix.begin(), suffix.end());
    }
    positions[slot] = orig_pos;
  };
  try {
    fn();
  } catch (...) {
    restore();
    throw;
  }
  restore();
}

inline void commit_single_slot(int64_t *positions, std::vector<int32_t> *history, int slot, const int32_t *toks,
                               int n) {
  const int64_t p0 = positions[slot];
  if (history) {
    auto &seq = history[slot];
    if (!seq.empty() || p0 == 0) {
      seq.resize(static_cast<size_t>(p0));
      seq.insert(seq.end(), toks, toks + n);
    }
  }
  positions[slot] = p0 + n;
}

struct PearlB1 {
  // Saved previous B=1 drafts so the next verify step knows alternates and pruned Beam-0 children.
  int last_lin_slot = -1;
  int64_t last_lin_pos = 0;
  int32_t last_lin_anchor = -1;
  int last_lin_depth = 0;
  DraftRow last_lin_row;

  int last_beam_slot = -1;
  int64_t last_beam_pos = 0;
  int32_t last_beam_anchor = -1;
  int last_beam_depth = 0;
  spark::MarkovBeamTree last_beam_tree{};

  // Ready PEARL P1 linear draft (collected after Stage 0, matched after Stage 1 -> returned by take_drafts).
  bool lin_ready = false;
  int lin_slot = -1;
  int32_t lin_anchor = -1;
  int64_t lin_start = 0;
  int lin_depth = 0;
  DraftRow lin_row;

  // Ready PEARL P1 beam tree (collected after Stage 0, resolved in accept_tree_path -> returned by draft_beam_tree).
  bool beam_ready = false;
  bool beam_resolved = false;
  int beam_slot = -1;
  int64_t beam_next_pos = 0;
  int beam_leaf_row = -1;
  int32_t beam_direct_anchor = -1;
  int32_t beam_resolved_anchor = -1;
  int beam_depth = 0;
  spark::MarkovBeamTree beam_tree{};

  // Ready PEARL P2 Stage-0 pre-execution on Socket 0 (overlapped with Stage 1 on linear chains).
  bool p2_ready = false;
  bool p2_window = false;
  int p2_slot = -1;
  int64_t p2_pos0 = 0;
  int p2_lane = 1;
  int p2_seg_rows = 0;
  std::vector<int32_t> p2_tokens;

  // Ready Multi-Root SpecPP2-B1 forest pre-executed on Socket 0 (beam / NativeTreeMask).
  bool forest_ready = false;
  SpecForestPlan forest{};
  spark::MarkovBeamTree forest_resolved_raw{};
  int forest_resolved_slot = -1;
  int64_t forest_resolved_pos = 0;
  uint64_t forest_launches = 0;
  uint64_t forest_hits = 0;
  std::array<uint64_t, SpecForestPlan::kMaxRoots> forest_root_hits{};

  // Lag cap and online tok/s gate.
  bool current_step_from_pearl = false;
  int gate_slot = -1;
  bool has_last_end = false;
  int64_t last_end_ns = 0;
  PearlGate gate{};

  void clear_lin_ready() {
    lin_ready = false;
    lin_slot = -1;
    lin_anchor = -1;
    lin_start = 0;
    lin_depth = 0;
    lin_row = {};
  }

  void clear_beam_ready() {
    beam_ready = false;
    beam_resolved = false;
    beam_slot = -1;
    beam_next_pos = 0;
    beam_leaf_row = -1;
    beam_direct_anchor = -1;
    beam_resolved_anchor = -1;
    beam_depth = 0;
    beam_tree = {};
  }

  void clear_p2() {
    p2_ready = false;
    p2_window = false;
    p2_slot = -1;
    p2_pos0 = 0;
    p2_lane = 1;
    p2_seg_rows = 0;
    p2_tokens.clear();
  }

  void clear_forest() {
    forest_ready = false;
    forest = {};
    forest_resolved_raw = {};
    forest_resolved_slot = -1;
    forest_resolved_pos = 0;
  }

  void clear_pending_step() {
    clear_lin_ready();
    clear_beam_ready();
    clear_p2();
    clear_forest();
  }

  void arm_forest(SpecForestPlan plan) {
    clear_forest();
    if (plan.valid) {
      forest = std::move(plan);
      forest_ready = true;
      // Ensure Model::accept_tree_path enters resolve_beam_hit() even when no single-root P1 beam was armed.
      if (!beam_ready) {
        beam_ready = true;
        beam_resolved = false;
        beam_slot = forest.slot;
        beam_leaf_row = -1;
      }
    }
  }

  void save_lin_draft(int slot, int64_t pos, int32_t anchor, int depth, const DraftRow &row) {
    last_lin_slot = slot;
    last_lin_pos = pos;
    last_lin_anchor = anchor;
    last_lin_depth = depth;
    last_lin_row = row;
  }

  void save_beam_tree(int slot, int64_t pos, int32_t anchor, int depth, const spark::MarkovBeamTree &tree) {
    last_beam_slot = slot;
    last_beam_pos = pos;
    last_beam_anchor = anchor;
    last_beam_depth = depth;
    // Preserve the untrimmed P1 subtree when draft_beam_tree just served a trimmed SpecForest root so the next
    // step keeps pruned d-1 and d-2 runner-up alternatives across consecutive forest hits.
    if (forest_resolved_slot == slot && forest_resolved_pos == pos && forest_resolved_raw.count > tree.count &&
        forest_resolved_raw.ids[0] == anchor) {
      last_beam_tree = forest_resolved_raw;
    } else {
      last_beam_tree = tree;
    }
  }

  void arm_lin_ready(int slot, int32_t anchor, int64_t start, int depth, DraftRow row) {
    clear_lin_ready();
    lin_ready = true;
    lin_slot = slot;
    lin_anchor = anchor;
    lin_start = start;
    lin_depth = depth;
    lin_row = std::move(row);
  }

  void arm_p2(int slot, int64_t pos0, int lane, bool is_window, int seg_rows, std::vector<int32_t> toks) {
    clear_p2();
    p2_ready = true;
    p2_window = is_window;
    p2_slot = slot;
    p2_pos0 = pos0;
    p2_lane = lane;
    p2_seg_rows = seg_rows;
    p2_tokens = std::move(toks);
  }

  bool matches_p2(int slot, int64_t pos0, const int32_t *toks, int n, bool is_window, int seg_rows) const {
    if (!p2_ready || p2_window != is_window || p2_slot != slot || p2_pos0 != pos0 || p2_seg_rows != seg_rows ||
        static_cast<int>(p2_tokens.size()) != n || !toks)
      return false;
    return std::equal(p2_tokens.begin(), p2_tokens.end(), toks);
  }

  void arm_beam_ready(int slot, int64_t next_pos, int leaf_row, int32_t direct_anchor, int depth,
                      const spark::MarkovBeamTree &tree) {
    clear_beam_ready();
    beam_ready = true;
    beam_slot = slot;
    beam_next_pos = next_pos;
    beam_leaf_row = leaf_row;
    beam_direct_anchor = direct_anchor;
    beam_depth = depth;
    beam_tree = tree;
  }

  bool resolve_beam_hit(int slot, int64_t new_pos, int leaf_row, int32_t anchor, int min_nodes = 4) {
    // First check all pre-executed Multi-Root SpecPP2-B1 forest roots (full-accept top-1/top-2, d-1, d-2).
    // Serving a matching forest root skips Socket-1 DSpark AND guarantees step t+1 hits Stage-0 lane scratch!
    if (forest_ready && forest.valid && forest.slot == slot) {
      for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < forest.root_count; ++k) {
          const auto &rt = forest.roots[static_cast<size_t>(k)];
          if (rt.pos0 != new_pos || rt.tree.count < 3 || rt.tree.ids[0] != anchor) continue;
          if (pass == 0 && rt.exit_node != leaf_row) continue;
          beam_ready = true;
          beam_resolved = true;
          beam_slot = slot;
          beam_next_pos = new_pos;
          beam_leaf_row = leaf_row;
          beam_direct_anchor = anchor;
          beam_resolved_anchor = anchor;
          beam_tree = rt.tree;
          forest_resolved_raw = rt.raw_tree;
          forest_resolved_slot = slot;
          forest_resolved_pos = new_pos;
          ++gate.hits;
          return true;
        }
      }
    }
    if (!beam_ready || slot != beam_slot || new_pos != beam_next_pos || leaf_row != beam_leaf_row) {
      clear_beam_ready();
      return false;
    }
    if (beam_direct_anchor >= 0) {
      if (anchor == beam_direct_anchor && beam_tree.count >= 2 && beam_tree.ids[0] == anchor) {
        beam_resolved = true;
        beam_resolved_anchor = anchor;
        ++gate.hits;
        return true;
      }
      clear_beam_ready();
      return false;
    }
    spark::MarkovBeamTree sub{};
    if (reroot_beam_tree(beam_tree, anchor, min_nodes, sub)) {
      beam_tree = sub;
      beam_resolved = true;
      beam_resolved_anchor = anchor;
      ++gate.hits;
      return true;
    }
    clear_beam_ready();
    return false;
  }

  bool take_beam_tree(int slot, int64_t pos, int32_t anchor, spark::MarkovBeamTree &out) {
    const bool hit = beam_ready && beam_resolved && slot == beam_slot && pos == beam_next_pos &&
                     anchor == beam_resolved_anchor && beam_tree.count >= 2 && beam_tree.ids[0] == anchor;
    if (hit) {
      out = beam_tree;
      current_step_from_pearl = true;
    }
    clear_beam_ready();
    return hit;
  }

  void observe_step(int slot, int accepted_tokens, int64_t now_ns) {
    if (gate_slot != slot) {
      gate_slot = slot;
      has_last_end = false;
      gate.reset();
    }
    if (has_last_end && now_ns > last_end_ns) {
      const double step_ms = static_cast<double>(now_ns - last_end_ns) * 1e-6;
      if (step_ms < 2000.0) gate.observe(current_step_from_pearl, accepted_tokens, step_ms);
    }
    current_step_from_pearl = false;
    has_last_end = true;
    last_end_ns = now_ns;
  }
};

// Only Stage 0 can run ahead of BatchEngine. It may write future CSA
// positions, but its logical history advances only on a matching step.
struct Carry {
  std::vector<int> members;
  std::vector<int64_t> starts;
  std::vector<int32_t> tokens;
  // Stage 0 reads starts and tokens while Stage 1 predicts the second half.
  std::vector<int64_t> tail_starts;
  std::vector<int32_t> tail_anchors;
  std::vector<DraftRow> drafts;
  int width = 0;
  // Inter-step zero-bubble state (both uniform pipeline_step and BatchWindow pipeline_window).
  std::vector<int> mb0_slots;
  std::vector<int> mb0_rows;
  int mb0_bucket_rows = 0;
  int draft_depth_used = 0;
  bool mb0_window = false;
  bool mb0_staged = false;
  bool dst0_ready = false;
  int miss_streak = 0;
  int suppress_steps = 0;
  // B=1 PP2 Socket-1 async DSparkGpu pre-draft state (overlaps Socket-1 DSpark with host accept/SSE/rollback).
  int b1_slot = -1;
  int32_t b1_anchor = -1;
  int64_t b1_start = 0;
  int b1_depth = 0;
  std::function<bool(DraftRow &)> b1_collect;
  PearlB1 pearl;

  Carry() = default;
  ~Carry() { drain_b1(); }
  Carry(Carry &&other) noexcept
      : members(std::move(other.members)), starts(std::move(other.starts)), tokens(std::move(other.tokens)),
        tail_starts(std::move(other.tail_starts)), tail_anchors(std::move(other.tail_anchors)),
        drafts(std::move(other.drafts)), width(other.width), mb0_slots(std::move(other.mb0_slots)),
        mb0_rows(std::move(other.mb0_rows)), mb0_bucket_rows(other.mb0_bucket_rows),
        draft_depth_used(other.draft_depth_used), mb0_window(other.mb0_window), mb0_staged(other.mb0_staged),
        dst0_ready(other.dst0_ready), miss_streak(other.miss_streak), suppress_steps(other.suppress_steps),
        b1_slot(std::exchange(other.b1_slot, -1)), b1_anchor(std::exchange(other.b1_anchor, -1)),
        b1_start(std::exchange(other.b1_start, 0)), b1_depth(std::exchange(other.b1_depth, 0)),
        b1_collect(std::exchange(other.b1_collect, {})), pearl(std::move(other.pearl)) {}
  Carry &operator=(Carry &&other) noexcept {
    if (this == &other) return *this;
    drain_b1();
    members = std::move(other.members);
    starts = std::move(other.starts);
    tokens = std::move(other.tokens);
    tail_starts = std::move(other.tail_starts);
    tail_anchors = std::move(other.tail_anchors);
    drafts = std::move(other.drafts);
    width = other.width;
    mb0_slots = std::move(other.mb0_slots);
    mb0_rows = std::move(other.mb0_rows);
    mb0_bucket_rows = other.mb0_bucket_rows;
    draft_depth_used = other.draft_depth_used;
    mb0_window = other.mb0_window;
    mb0_staged = other.mb0_staged;
    dst0_ready = other.dst0_ready;
    miss_streak = other.miss_streak;
    suppress_steps = other.suppress_steps;
    b1_slot = std::exchange(other.b1_slot, -1);
    b1_anchor = std::exchange(other.b1_anchor, -1);
    b1_start = std::exchange(other.b1_start, 0);
    b1_depth = std::exchange(other.b1_depth, 0);
    b1_collect = std::exchange(other.b1_collect, {});
    pearl = std::move(other.pearl);
    return *this;
  }

  void drain_b1() {
    auto collect = std::exchange(b1_collect, {});
    b1_slot = -1;
    b1_anchor = -1;
    b1_start = 0;
    b1_depth = 0;
    if (mb0_slots.empty() && members.empty()) width = 0;
    if (collect) {
      try {
        DraftRow discard;
        (void)collect(discard);
      } catch (...) {
      }
    }
  }

  void arm_b1_predraft(int slot, int32_t anchor, int64_t start, int depth, std::function<bool(DraftRow &)> collect) {
    drain_b1();
    pearl.clear_lin_ready();
    b1_slot = slot;
    b1_anchor = anchor;
    b1_start = start;
    b1_depth = depth;
    b1_collect = std::move(collect);
    // Keep carry.width > 0 while b1_collect is in flight so Model::submit_draft_async / commit_native_tree
    // never double-submit onto Socket-1 DSparkGpu before take_drafts() or clear_prediction() drains it.
    width = depth + 1;
  }

  void arm_b1_pearl_lin(int slot, int32_t anchor, int64_t start, int depth, DraftRow row) {
    drain_b1();
    pearl.arm_lin_ready(slot, anchor, start, depth, std::move(row));
    width = depth + 1;
  }

  bool b1_pending() const { return static_cast<bool>(b1_collect) || pearl.lin_ready; }

  void clear_prediction() {
    drain_b1();
    pearl.clear_pending_step();
    members.clear();
    starts.clear();
    tokens.clear();
    tail_starts.clear();
    tail_anchors.clear();
    drafts.clear();
    width = 0;
    mb0_slots.clear();
    mb0_rows.clear();
    mb0_bucket_rows = 0;
    draft_depth_used = 0;
    mb0_window = false;
    mb0_staged = false;
    dst0_ready = false;
  }

  void observe_outcome(bool hit, bool same_slots_and_starts) {
    if (hit || !same_slots_and_starts) {
      miss_streak = 0;
      suppress_steps = 0;
      return;
    }
    ++miss_streak;
    if (miss_streak >= 2) suppress_steps = 8;
  }

  bool should_skip_lookahead() {
    if (suppress_steps > 0) {
      --suppress_steps;
      return true;
    }
    return false;
  }

  bool has_step_plan() const { return !mb0_window && width > 0 && !mb0_slots.empty(); }
  bool has_window_plan() const { return mb0_window && width > 0 && !mb0_slots.empty() && mb0_bucket_rows > 0; }

  bool matches(const int *slots, int count, const int64_t *positions, const int32_t *input, int span) const {
    if (mb0_window || !width || width != span || int(members.size()) != count ||
        !std::equal(members.begin(), members.end(), slots)) return false;
    for (size_t i = 0; i < starts.size(); ++i)
      if (positions[slots[i]] != starts[i]) return false;
    return std::equal(tokens.begin(), tokens.end(), input);
  }

  // Prefix-only match for MB0: keeps Stage 0's primed work valid even when MB1 membership changes.
  bool same_mb0_step(const int *slots, int mb0_count, const int64_t *positions, int span) const {
    if (mb0_window || !mb0_staged || !width || width != span || int(mb0_slots.size()) != mb0_count ||
        !std::equal(mb0_slots.begin(), mb0_slots.end(), slots)) return false;
    for (int i = 0; i < mb0_count; ++i)
      if (positions[slots[i]] != starts[static_cast<size_t>(i)]) return false;
    return true;
  }

  bool matches_mb0(const int *slots, int mb0_count, const int64_t *positions, const int32_t *input, int span) const {
    return same_mb0_step(slots, mb0_count, positions, span) &&
           int(tokens.size()) == mb0_count * span &&
           std::equal(tokens.begin(), tokens.end(), input);
  }

  template <class Window>
  bool same_mb0_window(const Window &mb0) const {
    if (!mb0_window || !mb0_staged || !width || mb0.bucket_rows != mb0_bucket_rows ||
        mb0.active_rows != int(tokens.size()) || mb0.segments.size() != mb0_slots.size())
      return false;
    for (size_t i = 0; i < mb0_slots.size(); ++i) {
      const auto &seg = mb0.segments[i];
      if (seg.slot != mb0_slots[i] || seg.pos0 != starts[i] || seg.rows != mb0_rows[i]) return false;
    }
    return true;
  }

  template <class Window>
  bool matches_window(const Window &mb0) const {
    if (!same_mb0_window(mb0)) return false;
    for (int r = 0; r < mb0.active_rows; ++r)
      if (mb0.rows[static_cast<size_t>(r)].token != tokens[static_cast<size_t>(r)]) return false;
    return true;
  }

  // Stop at the first rejected proposal, including when the physical
  // graph padded a short chain with copies of the anchor.
  template<class Draft>
  void predict(const int *slots, int count, const int64_t *ends, int64_t capacity,
               const int32_t *input, int span, const std::vector<int32_t> &picks,
               const std::vector<int> &lengths, int depth, int next_width, float cutoff, int eos, Draft draft, bool last = false) {
    const int half = (count + 1) / 2;
    const int begin = last ? half : 0, end = last ? count : half;
    std::vector<int32_t> anchors;
    std::vector<int64_t> positions;
    for (int i = begin; i < end; ++i) {
      int keep = 1;
      const int off = (i - begin) * span;
      const int length = lengths.empty() ? 1 : lengths[i];
      while (keep < length && picks[off + keep - 1] == input[off + keep]) ++keep;
      const auto start = ends[slots[i]] - span + keep;
      if (start + next_width > capacity ||
          (eos >= 0 && std::find(picks.begin() + off, picks.begin() + off + keep, eos) != picks.begin() + off + keep))
        return;
      positions.push_back(start);
      anchors.push_back(picks[off + keep - 1]);
    }
    if (depth) {
      auto rows = draft(std::vector<int>(slots + begin, slots + end), anchors, positions);
      drafts.insert(drafts.end(), std::make_move_iterator(rows.begin()), std::make_move_iterator(rows.end()));
    }
    if (last) {
      tail_starts = std::move(positions);
      tail_anchors = std::move(anchors);
      return;
    }
    members.assign(slots, slots + count);
    mb0_slots.assign(slots, slots + half);
    starts = std::move(positions);
    width = next_width;
    mb0_rows.assign(static_cast<size_t>(half), width);
    mb0_bucket_rows = 0;
    draft_depth_used = depth;
    mb0_window = false;
    mb0_staged = false;
    dst0_ready = false;
    tokens.clear();
    for (int i = 0; i < half; ++i) {
      tokens.push_back(anchors[i]);
      for (int j = 0; j < depth; ++j) {
        const auto &row = drafts[i];
        if (cutoff > 0 && j < int(row.confidence.size()) && !(row.confidence[j] >= cutoff)) break;
        tokens.push_back(row.ids[j]);
      }
      tokens.resize((i + 1) * width, anchors[i]);
    }
  }

  template <class Draft, class BucketFn>
  void predict_window(const int *slots, const int *seg_rows, int count, int split, const int64_t *ends, int64_t capacity,
                      const int32_t *mb_tokens, const std::vector<int32_t> &picks, int depth, bool coarse_tail,
                      int step_cap, float cutoff, int eos, Draft draft, BucketFn bucket_fn, bool last = false) {
    if (count < 2 || split < 1 || split >= count) return;
    const int begin = last ? split : 0;
    const int end = last ? count : split;
    std::vector<int32_t> anchors;
    std::vector<int64_t> positions;
    anchors.reserve(static_cast<size_t>(end - begin));
    positions.reserve(static_cast<size_t>(end - begin));
    int off = 0;
    for (int i = begin; i < end; ++i) {
      const int rlen = seg_rows[i];
      if (rlen < 1 || off + rlen > int(picks.size())) return;
      int keep = 1;
      while (keep < rlen && picks[static_cast<size_t>(off + keep - 1)] == mb_tokens[off + keep]) ++keep;
      const int64_t start = ends[slots[i]] - rlen + keep;
      const int64_t need_next = depth > 0 ? (1 + static_cast<int64_t>(depth)) : 1;
      if (start + need_next > capacity ||
          (eos >= 0 && std::find(picks.begin() + off, picks.begin() + off + keep, eos) != picks.begin() + off + keep))
        return;
      positions.push_back(start);
      anchors.push_back(picks[static_cast<size_t>(off + keep - 1)]);
      off += rlen;
    }
    if (depth > 0) {
      auto rows = draft(std::vector<int>(slots + begin, slots + end), anchors, positions);
      if (int(rows.size()) != end - begin) return;
      drafts.insert(drafts.end(), std::make_move_iterator(rows.begin()), std::make_move_iterator(rows.end()));
    }
    if (last) {
      tail_starts = std::move(positions);
      tail_anchors = std::move(anchors);
      return;
    }
    std::vector<int> next_rows;
    std::vector<int32_t> next_tokens;
    next_rows.reserve(static_cast<size_t>(split));
    int max_r = 1;
    for (int i = 0; i < split; ++i) {
      int r_i = 1;
      next_tokens.push_back(anchors[static_cast<size_t>(i)]);
      if (depth > 0) {
        const auto &row = drafts[static_cast<size_t>(i)];
        const int target_d = seg_rows[i] > 1 ? std::min(depth, seg_rows[i] - 1) : depth;
        const int d_lim = std::min({target_d, int(row.ids.size()),
                                    static_cast<int>(std::max<int64_t>(0, capacity - positions[static_cast<size_t>(i)] - 1))});
        for (int j = 0; j < d_lim; ++j) {
          if (cutoff > 0 && j < int(row.confidence.size()) && !(row.confidence[static_cast<size_t>(j)] >= cutoff)) break;
          next_tokens.push_back(row.ids[static_cast<size_t>(j)]);
          ++r_i;
        }
      }
      next_rows.push_back(r_i);
      if (r_i > max_r) max_r = r_i;
    }
    const int active = static_cast<int>(next_tokens.size());
    const int bucket = coarse_tail ? bucket_fn(active, step_cap) : active;
    if (active <= 0 || bucket > step_cap) {
      drafts.clear();
      return;
    }
    members.assign(slots, slots + count);
    mb0_slots.assign(slots, slots + split);
    starts = std::move(positions);
    mb0_rows = std::move(next_rows);
    tokens = std::move(next_tokens);
    mb0_bucket_rows = bucket;
    draft_depth_used = depth;
    mb0_window = true;
    mb0_staged = false;
    dst0_ready = false;
    width = max_r;
  }

  std::vector<DraftRow> take_drafts(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                                    int depth, const int64_t *positions) {
    if (pearl.lin_ready) {
      const bool match = (slots.size() == 1 && slots[0] == pearl.lin_slot && anchors.size() == 1 &&
                          anchors[0] == pearl.lin_anchor && positions[slots[0]] == pearl.lin_start &&
                          depth >= 1 && !pearl.lin_row.ids.empty());
      DraftRow row = std::move(pearl.lin_row);
      pearl.clear_lin_ready();
      if (mb0_slots.empty() && members.empty()) width = 0;
      if (match) {
        if (static_cast<int>(row.ids.size()) > depth) row.ids.resize(static_cast<size_t>(depth));
        if (static_cast<int>(row.alternate.size()) > depth) row.alternate.resize(static_cast<size_t>(depth));
        if (static_cast<int>(row.confidence.size()) > depth) row.confidence.resize(static_cast<size_t>(depth));
        pearl.current_step_from_pearl = true;
        pearl.save_lin_draft(slots[0], positions[slots[0]], anchors[0], depth, row);
        return {std::move(row)};
      }
      return {};
    }
    if (b1_collect) {
      auto collect = std::exchange(b1_collect, {});
      const bool match = (slots.size() == 1 && slots[0] == b1_slot && anchors.size() == 1 &&
                          anchors[0] == b1_anchor && depth == b1_depth && positions[slots[0]] == b1_start);
      b1_slot = -1;
      b1_anchor = -1;
      b1_start = 0;
      b1_depth = 0;
      if (mb0_slots.empty() && members.empty()) width = 0;
      DraftRow row;
      const bool ok = collect(row);
      if (ok && match) {
        pearl.save_lin_draft(slots[0], positions[slots[0]], anchors[0], depth, row);
        return {std::move(row)};
      }
      return {};
    }
    if (slots != members || drafts.size() != slots.size()) return {};
    size_t tok_off = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
      const bool first = i < starts.size();
      const auto start = first ? starts[i] : tail_starts[i - starts.size()];
      const auto anchor = first ? tokens[tok_off] : tail_anchors[i - starts.size()];
      if (first) tok_off += mb0_rows.empty() ? static_cast<size_t>(width) : static_cast<size_t>(mb0_rows[i]);
      if (positions[slots[i]] != start || anchors[i] != anchor || int(drafts[i].ids.size()) != depth) return {};
    }
    return std::exchange(drafts, {});
  }

  template <class Fn>
  void stage_slots(int64_t *positions, std::vector<int32_t> *history, Fn fn) const {
    const auto &sl = mb0_slots.empty() ? members : mb0_slots;
    std::vector<int64_t> orig_pos(starts.size());
    std::vector<std::vector<int32_t>> suffix(starts.size());
    std::vector<uint8_t> has_seq(starts.size(), 0);
    for (size_t i = 0; i < starts.size(); ++i) {
      const int slot = sl[i];
      orig_pos[i] = positions[slot];
      if (history) {
        auto &seq = history[slot];
        if (seq.size() >= static_cast<size_t>(starts[i])) {
          suffix[i].assign(seq.begin() + starts[i], seq.end());
          has_seq[i] = 1;
        }
      }
      positions[slot] = starts[i];
    }
    auto restore = [&] {
      for (size_t i = 0; i < starts.size(); ++i) {
        const int slot = sl[i];
        if (history && has_seq[i]) {
          auto &seq = history[slot];
          seq.resize(static_cast<size_t>(starts[i]));
          seq.insert(seq.end(), suffix[i].begin(), suffix[i].end());
        }
        positions[slot] = orig_pos[i];
      }
    };
    try {
      fn();
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  template<class Encode>
  void stage(int64_t *positions, std::vector<int32_t> *history, Encode encode) const {
    const auto &sl = mb0_slots.empty() ? members : mb0_slots;
    stage_slots(positions, history, [&] { encode(tokens.data(), int(tokens.size()), sl.data(), width); });
  }

  template <class Encode>
  void stage_window(int64_t *positions, std::vector<int32_t> *history, Encode encode) const {
    stage_slots(positions, history, encode);
  }

  void commit(int64_t *positions, std::vector<int32_t> *history) const {
    const auto &sl = mb0_slots.empty() ? members : mb0_slots;
    size_t tok_off = 0;
    for (size_t i = 0; i < starts.size(); ++i) {
      const int r_i = mb0_rows.empty() ? width : mb0_rows[i];
      const int slot = sl[i];
      const int64_t p0 = positions[slot];
      if (history) {
        auto &seq = history[slot];
        if (!seq.empty() || p0 == 0) {
          seq.resize(static_cast<size_t>(p0));
          const auto begin = tokens.begin() + static_cast<std::ptrdiff_t>(tok_off);
          seq.insert(seq.end(), begin, begin + r_i);
        }
      }
      positions[slot] = p0 + r_i;
      tok_off += static_cast<size_t>(r_i);
    }
  }
};

// Send the next lane as soon as its encoder finishes, even if the
// decoder is still running. Each lookahead must join before lane reuse.
template <class Encode, class Copy, class Decode>
void pipeline(int n, int cap, Encode encode, Copy copy, Decode decode, bool primed = false,
              const std::function<void()> &tail = {}, bool copy_primed = false) {
  Chunk current{0, std::min(n, cap)};
  if (!primed) encode(current);
  if (!copy_primed) copy(current);
  while (current.rows) {
    const int end = current.begin + current.rows;
    Chunk next{end, std::min(n - end, cap)};
    decode(current, [&] {
      if (next.rows) {
        encode(next);
        copy(next);
      } else if (tail) tail();
    });
    current = next;
  }
}

}  // namespace pp2

}  // namespace xenithium::arch::deepseek41
