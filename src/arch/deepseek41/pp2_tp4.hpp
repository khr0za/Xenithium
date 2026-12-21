#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <utility>
#include <iterator>
#include <cstdint>
#include <stdexcept>
#include <functional>
#include <future>
#include <vector>

#include "dspark_batch.hpp"

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::arch::deepseek41 {

class Model;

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

inline void select_stage(Config &cfg, int stage, int split_layer = split) {
  if ((stage != 0 && stage != 1) || cfg.layers != layers || cfg.hc != kernels::kMhcStreams || !cfg.hc_lag_pre ||
      cfg.cand_src != split || cfg.engram.layers != std::vector<int>{1, 14})
    throw std::invalid_argument("deepseek41 PP2 requires the 40-layer lagged target with CSA candidates at layer 20");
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

// GPU DSpark TP4 per-card VRAM on Socket 1 (calibrated to dspark_gpu.cpp: 1.949 GiB @ 5 slots, 1.980 GiB @ 16 slots).
inline constexpr uint64_t kDsparkTp4BaseBytes = 2078000000ull;
inline constexpr uint64_t kDsparkTp4SlotBytes =
    3ull * DSpark::window * kernels::kCsaLat * sizeof(float) +
    static_cast<uint64_t>(DSpark::feature_rows) * DSpark::taps * (DSpark::width / ranks) * sizeof(float);
inline constexpr uint64_t kStageFixedOverheadBytes = 256ull << 20;  // wires, step scratch, RoPE, tables

inline uint64_t dspark_tp4_vram_bytes(int slots, bool continuous_pp2, int64_t vocab = DSpark::vocab) {
  uint64_t b = kDsparkTp4BaseBytes + static_cast<uint64_t>(std::max(1, slots)) * kDsparkTp4SlotBytes;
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
  uint64_t dspark_embed_bytes = 0;      // Stage 1 BF16 token_embd.weight when --mtp active
  uint64_t dspark_runtime_bytes = 0;    // Stage 1 GPU DSpark runtime bytes when --mtp active
  uint64_t stage1_extra_bytes = 0;      // Stage 1 prefix_logits (when slots > 1)
  int slots = 1;
  int64_t context = 4096;
  uint64_t stage0_vram_budget = 0;      // usable VRAM minus reserve & fixed overhead (0 = minimize peak)
  uint64_t stage1_vram_budget = 0;      // usable VRAM minus reserve & fixed overhead (0 = minimize peak)
  bool even_only = false;               // true: keep even layer counts on both stages (preserves StepGraph parity)
};

struct SplitPlan {
  int split_layer = split;
  StageBudget stage0{};
  StageBudget stage1{};
  CrossStageCsa cross{};
};

inline StageBudget evaluate_stage(const Config &cfg, const SplitInput &in, int stage, int split_layer) {
  Config local = cfg;
  select_stage(local, stage, split_layer);
  StageBudget b;
  b.first_layer = local.first_layer;
  b.end_layer = local.layer_end();
  for (int l = b.first_layer; l < b.end_layer; ++l) {
    b.dense_bytes += in.layer_dense[static_cast<size_t>(l)];
    b.expert_bytes += in.layer_experts[static_cast<size_t>(l)];
  }
  if (stage == 1) {
    b.dense_bytes += in.lm_head_bytes + in.dspark_embed_bytes;
    b.dspark_bytes = in.dspark_runtime_bytes;
    b.extra_bytes = in.stage1_extra_bytes + 2u * csa_sel_bytes(cfg, split_layer, 64);
  }
  const int64_t aligned_ctx = std::max<int64_t>(kSlotPage, (in.context + kSlotPage - 1) / kSlotPage * kSlotPage);
  b.slot_bytes = static_cast<uint64_t>(slot_state_bytes(local, aligned_ctx));
  b.kv_total_bytes = b.slot_bytes * static_cast<uint64_t>(std::max(1, in.slots));
  b.total_bytes = b.dense_bytes + b.expert_bytes + b.kv_total_bytes + b.dspark_bytes + b.extra_bytes;
  const uint64_t budget = stage == 0 ? in.stage0_vram_budget : in.stage1_vram_budget;
  if (budget > 0 && b.total_bytes > budget) {
    b.overflow_bytes = b.total_bytes - budget;
    const int64_t stage_experts = static_cast<int64_t>(b.end_layer - b.first_layer) * cfg.experts;
    if (stage_experts > 0 && b.expert_bytes > 0) {
      const uint64_t avg = b.expert_bytes / static_cast<uint64_t>(stage_experts);
      b.est_cold_experts = std::min<int64_t>(stage_experts, static_cast<int64_t>((b.overflow_bytes + avg - 1) / std::max<uint64_t>(1, avg)));
    }
  }
  return b;
}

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
  // Keep split=20 when both stages already fit within their VRAM budgets (avoids replicating kv[20] and sel[20]).
  if (budgeted && base.stage0.overflow_bytes == 0 && base.stage1.overflow_bytes == 0) return base;
  // Never shift past 20 when Stage 0 is already at least as heavy as Stage 1.
  if (base.stage0.total_bytes >= base.stage1.total_bytes) return base;

  SplitPlan best = base;
  auto better = [&](const SplitPlan &a, const SplitPlan &b) {
    const uint64_t a_max_ov = std::max(a.stage0.overflow_bytes, a.stage1.overflow_bytes);
    const uint64_t b_max_ov = std::max(b.stage0.overflow_bytes, b.stage1.overflow_bytes);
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
  }

  void consume() {
    if (!pending_) throw std::logic_error("deepseek41 PP2 missing or stale handoff");
    std::exchange(pending_, {})();
  }

 private:
  std::function<void()> pending_;
};

// Run Stage 0 independently through the end of the Stage 1 draft.
// Join before either side reuses a lane or the engine can change slots.
template<class Produce, class Consume>
void overlap(Produce produce, Consume consume) {
  auto pending = std::async(std::launch::async, produce);
  consume();
  pending.get();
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
template <class Send, class Swap, class Consume>
void prompt_pipeline(int n, int cap, Send send, Swap swap, Consume consume) {
  Chunk current{0, std::min(n, cap)};
  send(current);
  for (;;) {
    swap();
    const int end = current.begin + current.rows;
    if (end == n) {
      consume(current, true);
      return;
    }
    const Chunk next{end, std::min(n - end, cap)};
    auto pending = std::async(std::launch::async, send, next);
    consume(current, false);
    pending.get();
    current = next;
  }
}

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

  bool matches(const int *slots, int count, const int64_t *positions, const int32_t *input, int span) const {
    if (!width || width != span || int(members.size()) != count ||
        !std::equal(members.begin(), members.end(), slots)) return false;
    for (size_t i = 0; i < starts.size(); ++i)
      if (positions[slots[i]] != starts[i]) return false;
    return std::equal(tokens.begin(), tokens.end(), input);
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
      if (start + next_width > capacity || std::find(picks.begin() + off, picks.begin() + off + keep, eos) != picks.begin() + off + keep)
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
    starts = std::move(positions);
    width = next_width;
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

  std::vector<DraftRow> take_drafts(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                                    int depth, const int64_t *positions) {
    if (slots != members || drafts.size() != slots.size()) return {};
    for (size_t i = 0; i < slots.size(); ++i) {
      const bool first = i < starts.size();
      const auto start = first ? starts[i] : tail_starts[i - starts.size()];
      const auto anchor = first ? tokens[i * width] : tail_anchors[i - starts.size()];
      if (positions[slots[i]] != start || anchors[i] != anchor || int(drafts[i].ids.size()) != depth) return {};
    }
    return std::exchange(drafts, {});
  }

  template<class Encode>
  void stage(int64_t *positions, std::vector<int32_t> *history, Encode encode) const {
    std::vector<std::vector<int32_t>> suffix(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
      const int slot = members[i];
      auto &seq = history[slot];
      suffix[i].assign(seq.begin() + starts[i], seq.end());
      positions[slot] = starts[i];
    }
    auto restore = [&] {
      for (size_t i = 0; i < starts.size(); ++i) {
        const int slot = members[i];
        auto &seq = history[slot];
        seq.resize(starts[i]);
        seq.insert(seq.end(), suffix[i].begin(), suffix[i].end());
        positions[slot] = seq.size();
      }
    };
    try {
      encode(tokens.data(), int(tokens.size()), members.data(), width);
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  void commit(int64_t *positions, std::vector<int32_t> *history) const {
    for (size_t i = 0; i < starts.size(); ++i) {
      const auto begin = tokens.begin() + i * width;
      auto &seq = history[members[i]];
      seq.insert(seq.end(), begin, begin + width);
      positions[members[i]] += width;
    }
  }
};

// Send the next lane as soon as its encoder finishes, even if the
// decoder is still running. Each lookahead must join before lane reuse.
template <class Encode, class Copy, class Decode>
void pipeline(int n, int cap, Encode encode, Copy copy, Decode decode, bool primed = false,
              const std::function<void()> &tail = {}) {
  Chunk current{0, std::min(n, cap)};
  if (!primed) encode(current);
  copy(current);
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
