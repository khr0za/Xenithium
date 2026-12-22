#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dspark_batch.hpp"
#include "dspark_gpu_markov.hpp"
#include "pp2_tp4.hpp"
#include "step_graph.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

struct DSparkOptions {
  int tree = 0, tree_seqs = 2, lookup = 0;
  float cutoff = 0.02f;
  std::vector<int> depths{};
  // -1: auto (unpadded B=1 + zero-pad heterogeneous BatchWindow + NNLS when tree > 0,
  //           step_rows_cap > 32, or XEN_DSPARK_VARLEN=1),
  //  0: legacy fixed-bucket padding, 1: unpadded varlen + zero-pad BatchWindow + NNLS DraftCost.
  int varlen = -1;
  // -1: auto (coarse row-bucket slot=-1 tail masking when varlen heterogeneous window is active),
  //  0: exact unpadded row count (no tail masking), 1: coarse row-bucket tail masking (#20).
  int coarse_buckets = -1;
};

// Coarse step row buckets for graph-replay reuse across R <= 64 (#20).
// Matches Battlemage DPAS M=4/8/16/32/64 tile boundaries and canonical B=1..16
// batch widths with at most 10 distinct graph shapes instead of 64.
inline constexpr int kCoarseStepBuckets[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64};
inline constexpr int kMaskedTailSlot = -1;

constexpr int coarse_step_bucket(int active_rows, int cap = kernels::kStepRows64) {
  if (cap < 1) return 1;
  if (active_rows <= 1) return 1;
  if (active_rows >= cap) return cap;
  for (int b : kCoarseStepBuckets) {
    if (b >= active_rows) return b < cap ? b : cap;
  }
  const int aligned = ((active_rows + 15) / 16) * 16;
  return aligned < cap ? aligned : cap;
}

// Zero-pad heterogeneous per-slot step descriptor (#49) with coarse-bucket
// slot = -1 tail masking (#20). Active slots pack contiguously in [0, active_rows)
// with zero inter-slot padding; optional tail rows [active_rows, bucket_rows) carry
// slot = -1 and never mutate any slot's KV or position state.
struct BatchWindowRow {
  int slot = kMaskedTailSlot;
  int64_t pos = 0;
  int32_t token = 0;
  int seg = -1;
  int seg_row = 0;
  constexpr bool masked() const { return slot < 0; }
};

struct BatchWindowSegment {
  int slot = 0;
  int seg_index = 0;
  int row_offset = 0;
  int rows = 0;
  int64_t pos0 = 0;
};

struct BatchWindow {
  std::vector<BatchWindowSegment> segments;
  std::vector<BatchWindowRow> rows;
  int active_rows = 0;
  int bucket_rows = 0;
  int64_t pos_need = 0;

  int masked_rows() const { return bucket_rows - active_rows; }
  bool empty() const { return active_rows <= 0; }
  bool has_masked_tail() const { return bucket_rows > active_rows; }
  bool is_uniform() const {
    if (segments.size() <= 1) return true;
    const int r0 = segments[0].rows;
    for (size_t i = 1; i < segments.size(); ++i)
      if (segments[i].rows != r0) return false;
    return true;
  }

  bool valid(int max_slots, int64_t capacity) const {
    if (active_rows < 0 || bucket_rows < active_rows || static_cast<int>(rows.size()) != bucket_rows)
      return false;
    if (active_rows == 0) return segments.empty() && bucket_rows == 0;
    uint64_t seen64 = 0;
    std::vector<uint8_t> seen_wide;
    if (max_slots > 64) seen_wide.assign(static_cast<size_t>(max_slots), 0);
    int cursor = 0;
    for (size_t si = 0; si < segments.size(); ++si) {
      const auto &seg = segments[si];
      if (seg.slot < 0 || seg.slot >= max_slots || seg.rows < 1 || seg.rows > active_rows - cursor ||
          seg.row_offset != cursor || seg.pos0 < 0 || capacity < seg.rows || seg.pos0 > capacity - seg.rows)
        return false;
      if (max_slots <= 64) {
        if ((seen64 >> static_cast<unsigned>(seg.slot)) & 1ull) return false;
        seen64 |= 1ull << static_cast<unsigned>(seg.slot);
      } else {
        if (seen_wide[static_cast<size_t>(seg.slot)]) return false;
        seen_wide[static_cast<size_t>(seg.slot)] = 1;
      }
      for (int j = 0; j < seg.rows; ++j) {
        const auto &r = rows[static_cast<size_t>(cursor + j)];
        if (r.slot != seg.slot || r.pos != seg.pos0 + j || r.seg != static_cast<int>(si) || r.seg_row != j)
          return false;
      }
      cursor += seg.rows;
    }
    if (cursor != active_rows) return false;
    for (int r = active_rows; r < bucket_rows; ++r) {
      const auto &row = rows[static_cast<size_t>(r)];
      if (row.slot != kMaskedTailSlot || row.seg != -1 || row.pos != 0 || row.token != 0 || row.seg_row != 0)
        return false;
    }
    return true;
  }

  // Stage per-row segment records [bucket_rows][stride]: active rows write (pos, slot),
  // masked tail rows write (pos=0, slot=-1). Returns CSA grid bound (>= bucket_rows).
  int64_t stage_row_records(int32_t *records, int stride = kernels::kSegRec) const {
    if (!records || stride < kernels::kSegRec || bucket_rows < 0 || static_cast<int>(rows.size()) < bucket_rows)
      throw std::invalid_argument("DSpark BatchWindow invalid record buffer");
    int64_t need = bucket_rows;
    for (int r = 0; r < bucket_rows; ++r) {
      int32_t *rec = records + static_cast<size_t>(r) * static_cast<size_t>(stride);
      for (int k = 0; k < stride; ++k) rec[k] = 0;
      const auto &row = rows[static_cast<size_t>(r)];
      if (row.slot < 0) {
        rec[kernels::kSegPos] = 0;
        rec[kernels::kSegSlot] = kMaskedTailSlot;
      } else {
        rec[kernels::kSegPos] = static_cast<int32_t>(row.pos);
        rec[kernels::kSegSlot] = row.slot;
        need = std::max(need, row.pos + 1);
      }
    }
    return need;
  }

  // Advance slot positions strictly for active rows. Masked slot = -1 rows never touch state.
  void commit_positions(int64_t *positions, int max_slots) const {
    if (!positions) return;
    if (bucket_rows < 0 || static_cast<int>(rows.size()) < bucket_rows)
      throw std::invalid_argument("DSpark BatchWindow invalid row buffer");
    for (int r = 0; r < bucket_rows; ++r) {
      const auto &row = rows[static_cast<size_t>(r)];
      if (row.slot < 0) continue;
      if (row.slot >= max_slots) throw std::invalid_argument("DSpark BatchWindow slot out of range");
      positions[row.slot] = row.pos + 1;
    }
  }
};

template <class PosFn>
inline std::vector<BatchWindow> pack_batch_windows(const std::vector<core::StepModel::SpecSeg> &segs,
                                                   PosFn &&position_of, int max_slots, int64_t capacity,
                                                   int row_cap, bool coarse_buckets) {
  if (segs.empty() || row_cap < 1 || max_slots < 1)
    throw std::invalid_argument("DSpark BatchWindow requires nonempty segments and positive limits");
  uint64_t seen64 = 0;
  std::vector<uint8_t> seen_wide;
  if (max_slots > 64) seen_wide.assign(static_cast<size_t>(max_slots), 0);
  for (const auto &s : segs) {
    if (s.slot < 0 || s.slot >= max_slots || !s.tokens || s.rows < 1 || s.rows > row_cap)
      throw std::invalid_argument("DSpark BatchWindow invalid segment");
    if (max_slots <= 64) {
      if ((seen64 >> static_cast<unsigned>(s.slot)) & 1ull)
        throw std::invalid_argument("DSpark BatchWindow duplicate slot");
      seen64 |= 1ull << static_cast<unsigned>(s.slot);
    } else {
      if (seen_wide[static_cast<size_t>(s.slot)])
        throw std::invalid_argument("DSpark BatchWindow duplicate slot");
      seen_wide[static_cast<size_t>(s.slot)] = 1;
    }
    const int64_t p0 = position_of(s.slot);
    if (p0 < 0 || capacity < s.rows || p0 > capacity - s.rows)
      throw std::invalid_argument("DSpark BatchWindow exceeds context");
  }
  std::vector<BatchWindow> windows;
  size_t idx = 0;
  while (idx < segs.size()) {
    BatchWindow w;
    while (idx < segs.size() && w.active_rows + segs[idx].rows <= row_cap) {
      const auto &s = segs[idx];
      const int64_t p0 = position_of(s.slot);
      const int seg_local = static_cast<int>(w.segments.size());
      w.segments.push_back({s.slot, static_cast<int>(idx), w.active_rows, s.rows, p0});
      for (int j = 0; j < s.rows; ++j) {
        w.rows.push_back({s.slot, p0 + j, s.tokens[j], seg_local, j});
      }
      w.active_rows += s.rows;
      w.pos_need = std::max(w.pos_need, p0 + s.rows);
      ++idx;
    }
    w.bucket_rows = coarse_buckets ? coarse_step_bucket(w.active_rows, row_cap) : w.active_rows;
    if (w.bucket_rows > w.active_rows) {
      w.rows.resize(static_cast<size_t>(w.bucket_rows), BatchWindowRow{});
    }
    w.pos_need = std::max<int64_t>(w.pos_need, w.bucket_rows);
    windows.push_back(std::move(w));
  }
  return windows;
}

// Grammar-aware draft pruning helpers (#31): inspect vocabulary allowed-token bitsets
// in O(1) when legal, prune dead drafts before verification, and substitute/extend
// uniquely forced grammar tokens without mutating the live constraint.
struct GrammarMaskSummary {
  bool unconstrained = false;
  bool token_allowed = false;
  int32_t forced_token = -1;
};

inline GrammarMaskSummary inspect_grammar_mask(const uint64_t *mask, int64_t vocab, int32_t query_tok) {
  GrammarMaskSummary s;
  if (!mask || vocab <= 0) {
    s.unconstrained = true;
    s.token_allowed = true;
    return s;
  }
  if (query_tok >= 0 && query_tok < vocab) {
    const uint64_t word = mask[static_cast<size_t>(query_tok) >> 6];
    if (((word >> static_cast<unsigned>(query_tok & 63)) & 1ull) != 0ull) {
      s.token_allowed = true;
      return s;
    }
  }
  const size_t nwords = static_cast<size_t>((vocab + 63) / 64);
  const unsigned rem = static_cast<unsigned>(vocab & 63);
  const uint64_t last_mask = rem == 0u ? ~0ull : ((1ull << rem) - 1ull);
  int count = 0;
  int32_t only = -1;
  for (size_t w = 0; w < nwords; ++w) {
    uint64_t bits = mask[w];
    if (w + 1 == nwords) bits &= last_mask;
    if (!bits) continue;
    const int pc = std::popcount(bits);
    if (count + pc >= 2) {
      s.forced_token = -1;
      return s;
    }
    only = static_cast<int32_t>((w << 6) + static_cast<size_t>(std::countr_zero(bits)));
    count += pc;
  }
  if (count == 0) {
    s.unconstrained = true;
    s.token_allowed = true;
    return s;
  }
  s.forced_token = only;
  return s;
}

struct GrammarPruneStats {
  int kept = 0;
  int pruned = 0;
  int forced = 0;
};

inline GrammarPruneStats prune_draft_chain_grammar(std::vector<int32_t> &drafts, core::TokenConstraint &live,
                                                   const core::ConstraintSpec *spec,
                                                   const std::vector<int32_t> &emitted, int64_t vocab,
                                                   int max_forced_total = 0,
                                                   std::vector<float> *confidence = nullptr) {
  GrammarPruneStats st;
  const int orig = static_cast<int>(drafts.size());
  if (orig == 0 && max_forced_total <= 0) return st;

  auto trim_conf = [&](int n) {
    if (confidence && static_cast<int>(confidence->size()) > n) confidence->resize(static_cast<size_t>(n));
  };

  const int32_t tok0 = orig > 0 ? drafts[0] : -1;
  const auto m0 = inspect_grammar_mask(live.allowed(), vocab, tok0);
  if (m0.unconstrained) {
    st.kept = orig;
    return st;
  }
  if (orig == 0) {
    if (m0.forced_token < 0 || max_forced_total <= 0) return st;
    drafts.push_back(m0.forced_token);
    st.kept = 1;
    st.forced = 1;
    if (spec && max_forced_total > 1 && emitted.size() <= 4096) {
      auto probe = spec->start();
      for (int32_t t : emitted) probe->accept(t);
      probe->accept(m0.forced_token);
      while (static_cast<int>(drafts.size()) < max_forced_total) {
        const auto ms = inspect_grammar_mask(probe->allowed(), vocab, -1);
        if (ms.unconstrained || ms.forced_token < 0) break;
        drafts.push_back(ms.forced_token);
        probe->accept(ms.forced_token);
        ++st.kept;
        ++st.forced;
      }
    }
    return st;
  }
  if (!m0.token_allowed) {
    if (m0.forced_token >= 0 && max_forced_total > 0) {
      drafts.resize(1);
      drafts[0] = m0.forced_token;
      if (confidence) confidence->clear();
      st.pruned = orig;
      st.kept = 1;
      st.forced = 1;
      if (spec && max_forced_total > 1 && emitted.size() <= 4096) {
        auto probe = spec->start();
        for (int32_t t : emitted) probe->accept(t);
        probe->accept(m0.forced_token);
        while (static_cast<int>(drafts.size()) < max_forced_total) {
          const auto ms = inspect_grammar_mask(probe->allowed(), vocab, -1);
          if (ms.unconstrained || ms.forced_token < 0) break;
          drafts.push_back(ms.forced_token);
          probe->accept(ms.forced_token);
          ++st.kept;
          ++st.forced;
        }
      }
      return st;
    }
    drafts.clear();
    if (confidence) confidence->clear();
    st.pruned = orig;
    st.kept = 0;
    return st;
  }
  if (orig == 1 || !spec || emitted.size() > 4096) {
    st.kept = orig;
    return st;
  }
  auto probe = spec->start();
  for (int32_t t : emitted) probe->accept(t);
  probe->accept(drafts[0]);
  int keep = 1;
  for (int j = 1; j < orig; ++j) {
    const auto mj = inspect_grammar_mask(probe->allowed(), vocab, drafts[static_cast<size_t>(j)]);
    if (mj.unconstrained) {
      keep = orig;
      break;
    }
    if (mj.token_allowed) {
      probe->accept(drafts[static_cast<size_t>(j)]);
      ++keep;
      continue;
    }
    st.pruned = orig - keep;
    drafts.resize(static_cast<size_t>(keep));
    trim_conf(keep);
    if (mj.forced_token >= 0 && keep < max_forced_total) {
      drafts.push_back(mj.forced_token);
      probe->accept(mj.forced_token);
      ++keep;
      ++st.forced;
      while (keep < max_forced_total) {
        const auto mf = inspect_grammar_mask(probe->allowed(), vocab, -1);
        if (mf.unconstrained || mf.forced_token < 0) break;
        drafts.push_back(mf.forced_token);
        probe->accept(mf.forced_token);
        ++keep;
        ++st.forced;
      }
    }
    st.kept = keep;
    return st;
  }
  st.kept = keep;
  return st;
}

// Prune grammar-illegal branches out of a compact MarkovBeamTree before verification.
// Root node 0 (anchor) is always kept; any node whose parent was pruned or whose token
// fails the grammar mask along its ancestor path is removed cleanly.
inline int prune_beam_tree_grammar(spark::MarkovBeamTree &tree, core::TokenConstraint &live,
                                   const core::ConstraintSpec *spec,
                                   const std::vector<int32_t> &emitted, int64_t vocab) {
  const int count = std::min(tree.count, spark::markov_tree_max_nodes);
  if (count <= 1) return 0;
  const uint64_t *root_mask = live.allowed();
  if (!root_mask) return 0;

  spark::MarkovBeamTree out{};
  out.count = 1;
  out.ids[0] = tree.ids[0];
  out.parent[0] = -1;
  out.step_prob[0] = tree.step_prob[0];
  out.cum_prob[0] = tree.cum_prob[0];

  int8_t remap[spark::markov_tree_max_nodes];
  for (int i = 0; i < spark::markov_tree_max_nodes; ++i) remap[i] = -1;
  remap[0] = 0;

  int pruned = 0;
  for (int r = 1; r < count; ++r) {
    const int p = static_cast<int>(tree.parent[r]);
    if (p < 0 || p >= r || remap[p] < 0) {
      ++pruned;
      continue;
    }
    bool allowed = false;
    if (p == 0) {
      allowed = inspect_grammar_mask(root_mask, vocab, tree.ids[r]).token_allowed;
    } else if (spec && emitted.size() <= 4096) {
      std::vector<int32_t> anc;
      for (int cur = p; cur > 0; cur = static_cast<int>(tree.parent[cur])) anc.push_back(tree.ids[cur]);
      std::reverse(anc.begin(), anc.end());
      auto probe = spec->start();
      for (int32_t t : emitted) probe->accept(t);
      for (int32_t t : anc) probe->accept(t);
      allowed = inspect_grammar_mask(probe->allowed(), vocab, tree.ids[r]).token_allowed;
    } else {
      allowed = true;
    }
    if (!allowed) {
      ++pruned;
      continue;
    }
    const int nr = out.count++;
    remap[r] = static_cast<int8_t>(nr);
    out.ids[nr] = tree.ids[r];
    out.parent[nr] = remap[p];
    out.step_prob[nr] = tree.step_prob[r];
    out.cum_prob[nr] = tree.cum_prob[r];
  }
  NativeTreeMask::build_unchecked(out.parent, out.count, out.mask);
  tree = out;
  return pruned;
}

// Select up to max_leaves distinct fork positions maximizing exact expected
// accepted-token gain reach[j] * p_alt[j], where reach[j] = prod_{i < j} p_top1[i].
// When ecospec_weight > 0, alternates reusing a token already present in the main
// chain get a marginal expert-locality discount (higher acceptance per loaded expert).
inline std::vector<int> select_expected_gain_forks(const std::vector<int32_t> &ids,
                                                   const std::vector<int32_t> &alternate,
                                                   const std::vector<float> &p_top1,
                                                   int max_leaves,
                                                   const std::vector<float> *p_alt = nullptr,
                                                   double ecospec_weight = 0.0) {
  if (max_leaves <= 0) return {};
  const int n = static_cast<int>(std::min({ids.size(), alternate.size(), p_top1.size()}));
  std::vector<std::pair<double, int>> scored;
  scored.reserve(static_cast<size_t>(n));
  double reach = 1.0;
  for (int j = 0; j < n; ++j) {
    const double p1 = static_cast<double>(std::clamp(p_top1[j], 0.f, 1.f));
    const double pa = (p_alt && j < static_cast<int>(p_alt->size()))
                          ? static_cast<double>(std::clamp((*p_alt)[j], 0.f, 1.f - static_cast<float>(p1)))
                          : (1.0 - p1);
    const double gain = reach * pa;
    reach *= p1;
    if (alternate[j] != ids[j]) {
      double score = gain;
      if (ecospec_weight > 0.0) {
        bool shared_tok = false;
        for (int k = 0; k < n; ++k) shared_tok |= (ids[k] == alternate[j]);
        const double phi = shared_tok ? 0.55 : 1.0;
        score = gain / (1.0 + ecospec_weight * phi);
      }
      scored.push_back({score, j});
    }
  }
  std::stable_sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<int> chosen;
  const int take = std::min(max_leaves, static_cast<int>(scored.size()));
  chosen.reserve(static_cast<size_t>(take));
  for (int k = 0; k < take; ++k) chosen.push_back(scored[k].second);
  return chosen;
}

// EcoSpec compact tree (up to R = 64 nodes) selected to maximize expected
// accepted tokens per marginal loaded MoE expert, preserving exact causal
// parent-index invariants (parent[0] = -1, 0 <= parent[r] < r).
struct EcoSpecTree {
  int count = 0;
  int32_t ids[NativeTreeMask::kMaxNodes]{};
  int8_t parent[NativeTreeMask::kMaxNodes]{};
  float step_prob[NativeTreeMask::kMaxNodes]{};
  float cum_prob[NativeTreeMask::kMaxNodes]{};
  float marginal_experts[NativeTreeMask::kMaxNodes]{};
  NativeTreeMask mask{};
  double expected_tokens = 1.0;
  double est_unique_experts = 0.0;
};

// Estimate the fraction phi in [0.25, 1.0] of marginal unique MoE experts a
// candidate node adds to the already-selected tree: shared token IDs and shared
// parent/sibling context reuse routing paths and lower marginal expert load.
inline double ecospec_marginal_expert_factor(int32_t token, int parent_row, int depth,
                                             const int32_t *sel_tokens, const int8_t *sel_depths,
                                             const int8_t *sel_children, int sel_count) {
  double phi = 1.0;
  bool same_depth_tok = false;
  bool any_tok = false;
  for (int i = 0; i < sel_count; ++i) {
    if (sel_tokens[i] == token) {
      any_tok = true;
      if (static_cast<int>(sel_depths[i]) == depth) same_depth_tok = true;
    }
  }
  if (same_depth_tok) phi *= 0.35;
  else if (any_tok) phi *= 0.55;
  if (parent_row >= 0 && parent_row < sel_count) {
    const int sibs = std::min(3, static_cast<int>(sel_children[parent_row]));
    if (sibs > 0) phi /= (1.0 + 0.25 * static_cast<double>(sibs));
  }
  return std::clamp(phi, 0.25, 1.0);
}

// Temperature-aware sampling parameters for stochastic DSpark + Leviathan/Chen verification.
struct SamplingConfig {
  float temperature = 0.0f;  // <= 0 => bit-exact greedy
  int top_k = 0;
  float top_p = 1.0f;
  float min_p = 0.0f;
  uint64_t seed = 0;
};

inline int32_t greedy_pick_logits(const float *logits, int vocab) {
  int32_t best_id = 0;
  float best_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab; ++v) {
    if (logits[v] > best_v) {
      best_v = logits[v];
      best_id = v;
    }
  }
  return best_id;
}

inline void softmax_distribution(const float *logits, int vocab, const SamplingConfig &cfg,
                                 std::vector<float> &prob) {
  prob.assign(static_cast<size_t>(vocab), 0.f);
  if (vocab <= 0) return;
  if (cfg.temperature <= 0.f) {
    prob[static_cast<size_t>(greedy_pick_logits(logits, vocab))] = 1.f;
    return;
  }
  const float inv_t = 1.f / cfg.temperature;
  float max_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab; ++v) {
    const float sv = logits[v] * inv_t;
    if (sv > max_v) max_v = sv;
  }
  const float floor_v = cfg.min_p > 0.f ? (max_v + std::log(cfg.min_p)) : -std::numeric_limits<float>::infinity();
  std::vector<std::pair<float, int>> kept;
  kept.reserve(static_cast<size_t>(vocab));
  for (int v = 0; v < vocab; ++v) {
    const float sv = logits[v] * inv_t;
    if (sv >= floor_v && std::isfinite(sv)) kept.push_back({sv, v});
  }
  if (kept.empty()) {
    prob[static_cast<size_t>(greedy_pick_logits(logits, vocab))] = 1.f;
    return;
  }
  auto better = [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  if (cfg.top_k > 0 && cfg.top_k < static_cast<int>(kept.size())) {
    std::partial_sort(kept.begin(), kept.begin() + cfg.top_k, kept.end(), better);
    kept.resize(static_cast<size_t>(cfg.top_k));
  } else if (cfg.top_p < 1.f) {
    std::sort(kept.begin(), kept.end(), better);
  }
  std::vector<double> w(kept.size());
  double z = 0.0;
  for (size_t i = 0; i < kept.size(); ++i) {
    w[i] = std::exp(static_cast<double>(kept[i].first) - static_cast<double>(max_v));
    z += w[i];
  }
  if (cfg.top_p < 1.f && kept.size() > 1) {
    const double need = static_cast<double>(cfg.top_p) * z;
    double acc = 0.0;
    size_t keep = 0;
    while (keep < kept.size() && (keep == 0 || acc < need)) acc += w[keep++];
    kept.resize(keep);
    w.resize(keep);
    z = acc;
  }
  const double inv_z = z > 0.0 ? (1.0 / z) : 0.0;
  for (size_t i = 0; i < kept.size(); ++i)
    prob[static_cast<size_t>(kept[i].second)] = static_cast<float>(w[i] * inv_z);
}

inline double rejection_uniform(uint64_t seed, uint64_t pos, uint64_t salt) {
  const uint64_t h = spark::markov_mix64(seed ^ spark::markov_mix64(pos * 0x9e3779b97f4a7c15ull ^ salt));
  return (static_cast<double>(h >> 11) + 0.5) * 0x1p-53;
}

inline int32_t sample_categorical(const float *prob, int vocab, double u) {
  double total = 0.0;
  for (int v = 0; v < vocab; ++v)
    if (prob[v] > 0.f) total += static_cast<double>(prob[v]);
  if (!(total > 0.0)) return 0;
  double r = std::clamp(u, 0.0, 1.0 - 1e-15) * total;
  int32_t last = 0;
  for (int v = 0; v < vocab; ++v) {
    if (!(prob[v] > 0.f)) continue;
    last = v;
    r -= static_cast<double>(prob[v]);
    if (r < 0.0) return v;
  }
  return last;
}

struct RejectionStep {
  bool accepted = false;
  int32_t token = 0;
  float accept_prob = 0.f;
};

// Exact single-token Leviathan / Chen speculative rejection sampling:
// accepts draft_tok with prob min(1, p_target(x) / q_draft(x)), else draws
// from the exact residual norm(max(0, p_target - q_draft)).
inline RejectionStep leviathan_chen_step(const float *p_target, const float *q_draft, int vocab,
                                         int32_t draft_tok, double u_accept, double u_residual) {
  const double p_x = (draft_tok >= 0 && draft_tok < vocab) ? static_cast<double>(std::max(0.f, p_target[draft_tok])) : 0.0;
  const double q_x = (draft_tok >= 0 && draft_tok < vocab) ? static_cast<double>(std::max(0.f, q_draft[draft_tok])) : 0.0;
  const double alpha = q_x > 0.0 ? std::min(1.0, p_x / q_x) : (p_x > 0.0 ? 1.0 : 0.0);
  if (u_accept < alpha) return {true, draft_tok, static_cast<float>(alpha)};
  std::vector<float> res(static_cast<size_t>(vocab), 0.f);
  double z = 0.0;
  for (int v = 0; v < vocab; ++v) {
    const double d = std::max(0.0, static_cast<double>(p_target[v]) - static_cast<double>(q_draft[v]));
    res[static_cast<size_t>(v)] = static_cast<float>(d);
    z += d;
  }
  if (z > 0.0) {
    const double inv_z = 1.0 / z;
    for (float &rv : res) rv = static_cast<float>(rv * inv_z);
    return {false, sample_categorical(res.data(), vocab, u_residual), static_cast<float>(alpha)};
  }
  return {false, sample_categorical(p_target, vocab, u_residual), static_cast<float>(alpha)};
}

// Sparse candidate-space softmax distribution for top-k / top-p / min-p sampling
// over compact (cand_ids, cand_vals) candidate tiles without full-vocab D2H.
inline void softmax_distribution_cands(const int32_t *cand_ids, const float *cand_vals, int cn,
                                       const SamplingConfig &cfg, std::vector<std::pair<int32_t, float>> &out) {
  out.clear();
  if (cn <= 0 || !cand_ids || !cand_vals) return;
  if (cfg.temperature <= 0.f) {
    int best = -1;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < cn; ++i) {
      const float v = cand_vals[i];
      if (!std::isfinite(v)) continue;
      if (best < 0 || v > best_v || (v == best_v && cand_ids[i] < cand_ids[best])) {
        best = i;
        best_v = v;
      }
    }
    if (best >= 0) out.push_back({cand_ids[best], 1.f});
    return;
  }
  const float inv_t = 1.f / cfg.temperature;
  float max_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < cn; ++i) {
    const float sv = cand_vals[i] * inv_t;
    if (std::isfinite(sv) && sv > max_v) max_v = sv;
  }
  if (!std::isfinite(max_v)) return;
  const float floor_v = cfg.min_p > 0.f ? (max_v + std::log(cfg.min_p)) : -std::numeric_limits<float>::infinity();
  std::vector<std::pair<float, int32_t>> kept;
  kept.reserve(static_cast<size_t>(cn));
  for (int i = 0; i < cn; ++i) {
    const float sv = cand_vals[i] * inv_t;
    if (sv >= floor_v && std::isfinite(sv)) kept.push_back({sv, cand_ids[i]});
  }
  if (kept.empty()) return;
  auto better = [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  if (cfg.top_k > 0 && cfg.top_k < static_cast<int>(kept.size())) {
    std::partial_sort(kept.begin(), kept.begin() + cfg.top_k, kept.end(), better);
    kept.resize(static_cast<size_t>(cfg.top_k));
  } else if (cfg.top_p < 1.f) {
    std::sort(kept.begin(), kept.end(), better);
  }
  std::vector<double> w(kept.size());
  double z = 0.0;
  for (size_t i = 0; i < kept.size(); ++i) {
    w[i] = std::exp(static_cast<double>(kept[i].first) - static_cast<double>(max_v));
    z += w[i];
  }
  if (cfg.top_p < 1.f && kept.size() > 1) {
    const double need = static_cast<double>(cfg.top_p) * z;
    double acc = 0.0;
    size_t keep = 0;
    while (keep < kept.size() && (keep == 0 || acc < need)) acc += w[keep++];
    kept.resize(keep);
    w.resize(keep);
    z = acc;
  }
  if (!(z > 0.0)) return;
  const double inv_z = 1.0 / z;
  out.reserve(kept.size());
  for (size_t i = 0; i < kept.size(); ++i) out.push_back({kept[i].second, static_cast<float>(w[i] * inv_z)});
  // Order by ascending token ID so sparse CDF sampling matches dense softmax_distribution token-for-token.
  std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
}

inline int32_t sample_categorical_sparse(const std::vector<std::pair<int32_t, float>> &dist, double u) {
  double total = 0.0;
  for (const auto &[tok, p] : dist)
    if (p > 0.f) total += static_cast<double>(p);
  if (!(total > 0.0)) return dist.empty() ? 0 : dist.front().first;
  double r = std::clamp(u, 0.0, 1.0 - 1e-15) * total;
  int32_t last = dist.front().first;
  for (const auto &[tok, p] : dist) {
    if (!(p > 0.f)) continue;
    last = tok;
    r -= static_cast<double>(p);
    if (r < 0.0) return tok;
  }
  return last;
}

struct TreeRejectionResult {
  std::vector<int> path;
  std::vector<int32_t> emitted;
  int accepted_drafts = 0;
};

// Lossless chain/tree speculative verification.
// At temperature <= 0: exact greedy argmax walk (bit-exact parity with greedy target).
// At temperature > 0: sequential Leviathan/Chen residual tree rejection sampling.
inline TreeRejectionResult verify_tree_rejection(const int32_t *tokens, const int *parents, int rows,
                                                 const float *target_logits, const float *draft_probs, int vocab,
                                                 const SamplingConfig &cfg, uint64_t base_pos) {
  TreeRejectionResult res;
  if (rows < 1 || !tokens || !target_logits || vocab < 1) return res;
  if (cfg.temperature > 0.f && rows > 1 && !draft_probs)
    throw std::invalid_argument("DSpark rejection verify requires draft_probs when temperature > 0");
  res.path.push_back(0);
  int cur = 0;
  if (cfg.temperature <= 0.f) {
    while (true) {
      const int32_t pick = greedy_pick_logits(target_logits + static_cast<size_t>(cur) * vocab, vocab);
      res.emitted.push_back(pick);
      int next = -1;
      for (int r = cur + 1; r < rows; ++r) {
        const int p = parents ? parents[r] : (r - 1);
        if (p == cur && tokens[r] == pick) {
          next = r;
          break;
        }
      }
      if (next < 0) break;
      res.path.push_back(next);
      ++res.accepted_drafts;
      cur = next;
    }
    return res;
  }
  std::vector<float> p_cur(static_cast<size_t>(vocab)), q_cur(static_cast<size_t>(vocab));
  std::vector<float> tmp(static_cast<size_t>(vocab));
  uint64_t step = 0;
  while (true) {
    softmax_distribution(target_logits + static_cast<size_t>(cur) * vocab, vocab, cfg, p_cur);
    std::vector<int> children;
    for (int r = cur + 1; r < rows; ++r) {
      const int p = parents ? parents[r] : (r - 1);
      if (p == cur) children.push_back(r);
    }
    if (children.empty()) {
      const double u_bonus = rejection_uniform(cfg.seed, base_pos + step, 0x243f6a8885a308d3ull);
      res.emitted.push_back(sample_categorical(p_cur.data(), vocab, u_bonus));
      break;
    }
    const float *q_src = draft_probs + static_cast<size_t>(cur) * vocab;
    std::copy_n(q_src, vocab, q_cur.begin());
    int accepted_child = -1;
    for (size_t ci = 0; ci < children.size(); ++ci) {
      const int c = children[ci];
      const int32_t tok = tokens[c];
      const double p_x = (tok >= 0 && tok < vocab) ? static_cast<double>(std::max(0.f, p_cur[static_cast<size_t>(tok)])) : 0.0;
      const double q_x = (tok >= 0 && tok < vocab) ? static_cast<double>(std::max(0.f, q_cur[static_cast<size_t>(tok)])) : 0.0;
      const double alpha = q_x > 0.0 ? std::min(1.0, p_x / q_x) : 0.0;
      const double u_acc = rejection_uniform(cfg.seed, base_pos + step, static_cast<uint64_t>(c) * 2ull + 1ull);
      if (u_acc < alpha) {
        accepted_child = c;
        res.emitted.push_back(tok);
        res.path.push_back(c);
        ++res.accepted_drafts;
        break;
      }
      // Update residual target p_cur <- norm(max(0, p_cur - q_cur)).
      double zp = 0.0;
      for (int v = 0; v < vocab; ++v) {
        const double d = std::max(0.0, static_cast<double>(p_cur[static_cast<size_t>(v)]) -
                                           static_cast<double>(q_cur[static_cast<size_t>(v)]));
        tmp[static_cast<size_t>(v)] = static_cast<float>(d);
        zp += d;
      }
      if (zp > 0.0) {
        const double inv_zp = 1.0 / zp;
        for (int v = 0; v < vocab; ++v) p_cur[static_cast<size_t>(v)] = static_cast<float>(tmp[static_cast<size_t>(v)] * inv_zp);
      }
      // Condition q_cur on != tok for next without-replacement sibling draw.
      if (ci + 1 < children.size() && tok >= 0 && tok < vocab) {
        q_cur[static_cast<size_t>(tok)] = 0.f;
        double zq = 0.0;
        for (int v = 0; v < vocab; ++v) zq += static_cast<double>(std::max(0.f, q_cur[static_cast<size_t>(v)]));
        if (zq > 0.0) {
          const double inv_zq = 1.0 / zq;
          for (int v = 0; v < vocab; ++v) q_cur[static_cast<size_t>(v)] = static_cast<float>(q_cur[static_cast<size_t>(v)] * inv_zq);
        }
      }
    }
    if (accepted_child < 0) {
      const double u_res = rejection_uniform(cfg.seed, base_pos + step, 0x9e3779b97f4a7c15ull);
      res.emitted.push_back(sample_categorical(p_cur.data(), vocab, u_res));
      break;
    }
    cur = accepted_child;
    ++step;
  }
  return res;
}

// Lossless chain/tree speculative verification directly over compact candidate
// tiles (cand_ids / cand_vals [rows][cn]) and sparse draft distributions,
// eliminating full-vocab dense arrays while preserving exact p_target(x).
inline TreeRejectionResult verify_tree_rejection_cands(
    const int32_t *tokens, const int *parents, int rows, const int32_t *cand_ids, const float *cand_vals, int cn,
    const std::vector<std::vector<std::pair<int32_t, float>>> &draft_dists, const SamplingConfig &cfg,
    uint64_t base_pos) {
  TreeRejectionResult res;
  if (rows < 1 || !tokens || !cand_ids || !cand_vals || cn < 1) return res;
  if (cfg.temperature > 0.f && rows > 1 && static_cast<int>(draft_dists.size()) < rows)
    throw std::invalid_argument("DSpark candidate rejection verify requires draft_dists when temperature > 0");
  res.path.push_back(0);
  int cur = 0;
  std::vector<std::pair<int32_t, float>> p_cur, q_cur;
  if (cfg.temperature <= 0.f) {
    while (true) {
      softmax_distribution_cands(cand_ids + static_cast<size_t>(cur) * cn, cand_vals + static_cast<size_t>(cur) * cn, cn,
                                 cfg, p_cur);
      const int32_t pick = p_cur.empty() ? 0 : p_cur.front().first;
      res.emitted.push_back(pick);
      int next = -1;
      for (int r = cur + 1; r < rows; ++r) {
        const int p = parents ? parents[r] : (r - 1);
        if (p == cur && tokens[r] == pick) {
          next = r;
          break;
        }
      }
      if (next < 0) break;
      res.path.push_back(next);
      ++res.accepted_drafts;
      cur = next;
    }
    return res;
  }
  auto prob_of = [](const std::vector<std::pair<int32_t, float>> &dist, int32_t tok) -> double {
    for (const auto &[id, pr] : dist)
      if (id == tok) return static_cast<double>(std::max(0.f, pr));
    return 0.0;
  };
  uint64_t step = 0;
  while (true) {
    softmax_distribution_cands(cand_ids + static_cast<size_t>(cur) * cn, cand_vals + static_cast<size_t>(cur) * cn, cn,
                               cfg, p_cur);
    std::vector<int> children;
    for (int r = cur + 1; r < rows; ++r) {
      const int p = parents ? parents[r] : (r - 1);
      if (p == cur) children.push_back(r);
    }
    if (children.empty()) {
      const double u_bonus = rejection_uniform(cfg.seed, base_pos + step, 0x243f6a8885a308d3ull);
      res.emitted.push_back(sample_categorical_sparse(p_cur, u_bonus));
      break;
    }
    q_cur = draft_dists[static_cast<size_t>(cur)];
    int accepted_child = -1;
    for (size_t ci = 0; ci < children.size(); ++ci) {
      const int c = children[ci];
      const int32_t tok = tokens[c];
      const double p_x = prob_of(p_cur, tok);
      const double q_x = prob_of(q_cur, tok);
      const double alpha = q_x > 0.0 ? std::min(1.0, p_x / q_x) : 0.0;
      const double u_acc = rejection_uniform(cfg.seed, base_pos + step, static_cast<uint64_t>(c) * 2ull + 1ull);
      if (u_acc < alpha) {
        accepted_child = c;
        res.emitted.push_back(tok);
        res.path.push_back(c);
        ++res.accepted_drafts;
        break;
      }
      double zp = 0.0;
      std::vector<std::pair<int32_t, float>> next_p;
      next_p.reserve(p_cur.size());
      for (const auto &[id, pv] : p_cur) {
        const double d = std::max(0.0, static_cast<double>(pv) - prob_of(q_cur, id));
        if (d > 0.0) {
          next_p.push_back({id, static_cast<float>(d)});
          zp += d;
        }
      }
      if (zp > 0.0) {
        const double inv_zp = 1.0 / zp;
        for (auto &[id, pv] : next_p) pv = static_cast<float>(static_cast<double>(pv) * inv_zp);
        p_cur = std::move(next_p);
      }
      if (ci + 1 < children.size()) {
        double zq = 0.0;
        for (auto &[id, qv] : q_cur) {
          if (id == tok) qv = 0.f;
          else if (qv > 0.f) zq += static_cast<double>(qv);
        }
        if (zq > 0.0) {
          const double inv_zq = 1.0 / zq;
          for (auto &[id, qv] : q_cur) qv = static_cast<float>(static_cast<double>(qv) * inv_zq);
        }
      }
    }
    if (accepted_child < 0) {
      const double u_res = rejection_uniform(cfg.seed, base_pos + step, 0x9e3779b97f4a7c15ull);
      res.emitted.push_back(sample_categorical_sparse(p_cur, u_res));
      break;
    }
    cur = accepted_child;
    ++step;
  }
  return res;
}

// Per-slot draft demand and optimal global multi-slot budget allocation (#50).
struct SlotDraftDemand {
  int slot = 0;
  int max_depth = 0;
  std::vector<float> accept_probs;
  float min_gain = 0.0f;
};

struct MultiSlotAllocation {
  std::vector<int> depths;
  int total_rows = 0;
  int bucket_rows = 0;
  double expected_tokens = 0.0;
  double predicted_ms = 0.0;
  double tokens_per_ms = 0.0;
};

// Online per-depth empirical acceptance calibrator mapping raw DSpark softmax
// step_prob at depth d (0-indexed: d=0 is depth 1) to calibrated acceptance
// probability p_cal(d, step_prob) fitted from Slot::pos_accept[d], with sane
// monotonic priors before warmup completes and sibling mass conservation <= 1.
struct DepthAcceptCalibrator {
  static constexpr int kTrackedPos = 15;
  static constexpr float kPriorWeight = 4.0f;
  static constexpr float kConfidenceSlope = 0.85f;
  static constexpr float kSiblingBeta = 1.15f;

  static float prior_accept(int depth_idx) {
    constexpr float kTable[5] = {0.74f, 0.66f, 0.58f, 0.51f, 0.45f};
    if (depth_idx <= 0) return kTable[0];
    if (depth_idx < 5) return kTable[depth_idx];
    return std::max(0.25f, kTable[4] * std::pow(0.92f, static_cast<float>(depth_idx - 4)));
  }

  static float prior_raw_prob(int depth_idx) {
    constexpr float kTable[5] = {0.48f, 0.34f, 0.26f, 0.21f, 0.17f};
    if (depth_idx <= 0) return kTable[0];
    if (depth_idx < 5) return kTable[depth_idx];
    return std::max(0.12f, kTable[4] * std::pow(0.92f, static_cast<float>(depth_idx - 4)));
  }

  static float logit(float p) {
    const float c = std::clamp(p, 1e-4f, 1.f - 1e-4f);
    return std::log(c / (1.f - c));
  }

  static float sigmoid(float z) {
    if (z >= 0.f) {
      const float e = std::exp(-z);
      return 1.f / (1.f + e);
    }
    const float e = std::exp(z);
    return e / (1.f + e);
  }

  static float empirical_accept(int depth_idx, const float *pos_accept, const int *pos_obs = nullptr) {
    const float pri = prior_accept(depth_idx);
    if (!pos_accept || depth_idx < 0 || depth_idx >= kTrackedPos) return pri;
    if (pos_obs && pos_obs[depth_idx] <= 0) return pri;
    const float v = pos_accept[depth_idx];
    if (!(v >= 0.f) || !std::isfinite(v)) return pri;
    return std::clamp(v, 0.02f, 0.995f);
  }

  static float reference_raw_prob(int depth_idx, const float *pos_raw_prob, const int *pos_obs = nullptr) {
    const float pri = prior_raw_prob(depth_idx);
    if (!pos_raw_prob || depth_idx < 0 || depth_idx >= kTrackedPos) return pri;
    if (pos_obs && pos_obs[depth_idx] <= 0) return pri;
    const float v = pos_raw_prob[depth_idx];
    if (!(v > 0.f) || !std::isfinite(v)) return pri;
    return std::clamp(v, 0.02f, 0.98f);
  }

  static float calibrate_step(int depth_idx, float step_prob, const float *pos_accept,
                              const int *pos_obs = nullptr, const float *pos_raw_prob = nullptr) {
    if (!(step_prob > 0.f) || !std::isfinite(step_prob)) return 0.f;
    const float p_emp = empirical_accept(depth_idx, pos_accept, pos_obs);
    const float p_ref = reference_raw_prob(depth_idx, pos_raw_prob, pos_obs);
    const float z = logit(p_emp) + kConfidenceSlope * (logit(step_prob) - logit(p_ref));
    return std::clamp(sigmoid(z), 0.f, 0.995f);
  }

  // Calibrate every node's cumulative reach probability in a causal tree
  // (0 <= parent[r] < r) while conserving sibling mass <= 1.0 under each parent.
  template <class Int = int8_t>
  static void calibrate_tree_cum_probs(const Int *parents, const float *step_probs, int count,
                                       const float *pos_accept, const int *pos_obs,
                                       const float *pos_raw_prob, float *out_cum) {
    if (!out_cum || count <= 0) return;
    const int n = std::min(count, NativeTreeMask::kMaxNodes);
    int8_t depth[NativeTreeMask::kMaxNodes]{};
    float sum_sp[NativeTreeMask::kMaxNodes]{};
    float sum_pow[NativeTreeMask::kMaxNodes]{};
    float child_pow[NativeTreeMask::kMaxNodes]{};
    for (int r = 1; r < n; ++r) {
      const int p = parents ? std::clamp(static_cast<int>(parents[r]), 0, r - 1) : (r - 1);
      depth[r] = static_cast<int8_t>(depth[p] + 1);
      const float sp = (step_probs && std::isfinite(step_probs[r]) && step_probs[r] > 0.f)
                           ? std::clamp(step_probs[r], 0.f, 1.f)
                           : 0.f;
      sum_sp[p] += sp;
      const float w = sp > 0.f ? std::pow(sp, kSiblingBeta) : 0.f;
      child_pow[r] = w;
      sum_pow[p] += w;
    }
    out_cum[0] = 1.f;
    for (int r = 1; r < n; ++r) {
      const int p = parents ? std::clamp(static_cast<int>(parents[r]), 0, r - 1) : (r - 1);
      const int d_idx = static_cast<int>(depth[r]) - 1;
      float pc = 0.f;
      if (sum_pow[p] > 0.f && child_pow[r] > 0.f) {
        const float group_sp = std::min(0.995f, sum_sp[p]);
        const float p_group = calibrate_step(d_idx, group_sp, pos_accept, pos_obs, pos_raw_prob);
        pc = p_group * (child_pow[r] / sum_pow[p]);
      }
      out_cum[r] = out_cum[p] * pc;
    }
  }

  struct Pass2Decision {
    bool enable = false;
    int extra_depth = 0;        // optimal extra depth in 1..5 (depths 6..10) when enabled
    float expected_gain = 0.f;  // expected marginal accepted tokens on depths 6..10
    double net_tps_delta = 0.0; // predicted tok/ms gain over Pass-1-only spine
  };

  // Auto-gate 2-pass iterative DSpark (depths 6..10) from empirical per-depth acceptance
  // pos_accept[0..9] and the target verify cost curve predict_ms(R), guaranteeing 0.0 ms
  // Pass-2 overhead on hard or lagged-feature-degraded streams.
  template <class PredictFn>
  static Pass2Decision evaluate_pass2(const float *pos_accept, const int *pos_obs, const float *pos_raw_prob,
                                      PredictFn &&predict_ms, int max_tree_nodes, double draft_ms,
                                      int max_extra = DSpark::max_depth) {
    Pass2Decision out{};
    const int lim = std::min({max_extra, DSpark::max_depth, std::max(0, max_tree_nodes - (DSpark::max_depth + 1))});
    if (lim <= 0) return out;
    const float p0 = empirical_accept(0, pos_accept, pos_obs);
    const float p4 = empirical_accept(DSpark::max_depth - 1, pos_accept, pos_obs);
    const int obs0 = pos_obs ? pos_obs[0] : 0;
    const int obs4 = pos_obs ? pos_obs[DSpark::max_depth - 1] : 0;
    const int obs5 = pos_obs ? pos_obs[DSpark::max_depth] : 0;
    if (obs0 >= 4 && p0 < 0.40f) return out;
    if (obs4 >= 4 && p4 < 0.30f) return out;

    // Calibrated reach into depth 5 conditioned on passing Pass 1's leaf confidence gate
    // (cum_prob >= 0.30 => geometric mean step_prob = 0.30^(1/5) = 0.786003).
    constexpr float kGateStepProb = 0.786003f;
    double reach5 = 1.0;
    double tau1 = 1.0;
    for (int d = 0; d < DSpark::max_depth; ++d) {
      reach5 *= static_cast<double>(calibrate_step(d, kGateStepProb, pos_accept, pos_obs, pos_raw_prob));
      tau1 += reach5;
    }

    float p_deep[DSpark::max_depth]{};
    float prev = p4;
    for (int m = 0; m < DSpark::max_depth; ++m) {
      const int d = DSpark::max_depth + m;
      if (pos_accept && pos_obs && pos_obs[d] > 0 && pos_accept[d] >= 0.f && std::isfinite(pos_accept[d])) {
        p_deep[m] = std::clamp(pos_accept[d], 0.02f, 0.995f);
      } else if (obs4 >= 2) {
        p_deep[m] = std::clamp(prev * 0.92f, 0.02f, 0.95f);
      } else {
        p_deep[m] = prior_accept(d);
      }
      prev = p_deep[m];
    }

    const int r1 = DSpark::max_depth + 1;
    const double dms = std::max(0.0, draft_ms);
    const double base_tps = tau1 / std::max(1e-6, static_cast<double>(predict_ms(r1)) + dms);
    int best_k = 0;
    double best_delta = 0.0;
    double best_gain = 0.0;
    double cum_p2 = reach5;
    double extra = 0.0;
    for (int k = 1; k <= lim; ++k) {
      cum_p2 *= static_cast<double>(p_deep[k - 1]);
      extra += cum_p2;
      const int r2 = std::min(max_tree_nodes, r1 + k);
      const double tps2 = (tau1 + extra) / std::max(1e-6, static_cast<double>(predict_ms(r2)) + 2.0 * dms);
      const double delta = tps2 - base_tps;
      if (delta > best_delta) {
        best_delta = delta;
        best_k = k;
        best_gain = extra;
      }
    }
    if (best_k > 0 && best_delta > 0.0) {
      out.enable = true;
      out.extra_depth = best_k;
      out.expected_gain = static_cast<float>(best_gain);
      out.net_tps_delta = best_delta;
      return out;
    }
    // Cold-start probe before 3 empirical depth-6 observations exist (gated on non-hard Pass 1).
    if (obs5 < 3 && p4 >= 0.40f && p_deep[0] >= 0.38f && reach5 >= 0.50) {
      out.enable = true;
      out.extra_depth = lim;
      out.expected_gain = static_cast<float>(extra);
      out.net_tps_delta = 0.0;
    }
    return out;
  }
};

// Online exact 3-parameter non-negative least squares (NNLS) fit of per-step
// target verify latency c(R) = c_0 + c_1 * R + c_u * U(R) (c_0, c_1, c_u >= 0)
// where U(R) = E * (1 - (1 - k_e / E)^R) models MoE unique-expert occupancy
// across R = 1..64 on Battlemage, with exponential decay (#50).
class DraftCostNNLS {
 public:
  static constexpr int kDefaultExperts = 384;  // DeepSeek-V4.1 routed experts
  static constexpr int kDefaultTopK = 6;       // DeepSeek-V4.1 top-k routed experts per token

  static double moe_unique_experts(int rows, double experts = kDefaultExperts, int topk = kDefaultTopK) {
    const double r = static_cast<double>(std::max(1, rows));
    if (!(experts > 0.0) || topk <= 0) return 0.0;
    const double e = experts;
    const double ke = std::clamp(static_cast<double>(topk), 0.0, e);
    if (ke >= e) return e;
    return e * (-std::expm1(r * std::log1p(-ke / e)));
  }

  explicit DraftCostNNLS(double decay = 0.95, double default_c0 = 10.0, double default_c1 = 0.40,
                         double default_cu = 0.05, int experts = kDefaultExperts, int topk = kDefaultTopK)
      : decay_(std::clamp(decay, 0.5, 1.0)),
        experts_(std::max(0, experts)),
        topk_(std::max(0, topk)),
        pool_(experts_),
        c0_(std::max(0.0, default_c0)),
        c1_(std::max(0.0, default_c1)),
        cu_(experts_ > 0 && topk_ > 0 ? std::max(0.0, default_cu) : 0.0) {}

  // Fit U(R) to a measured count of unique experts per layer. Correlated routing
  // acts like a smaller uniform pool, so one pool size covers every row count.
  void observe_unique(int rows, double unique) {
    if (rows < 2 || experts_ <= topk_ || topk_ <= 0 || !(unique > 0.0) || !std::isfinite(unique)) return;
    double lo = topk_, hi = experts_;
    for (int i = 0; i < 40; ++i) {
      const double mid = 0.5 * (lo + hi);
      (moe_unique_experts(rows, mid, topk_) < unique ? lo : hi) = mid;
    }
    pool_ = pool_measured_ ? pool_ + (hi - pool_) * 0.1 : hi;
    pool_measured_ = true;
  }

  void observe(int rows, double ms) {
    if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
    const double f[3] = {1.0, static_cast<double>(rows), unique_experts(rows)};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) g_[i][j] = g_[i][j] * decay_ + f[i] * f[j];
      h_[i] = h_[i] * decay_ + f[i] * ms;
    }
    stt_ = stt_ * decay_ + ms * ms;
    if (n_ == 0) {
      min_r_ = max_r_ = rows;
    } else {
      min_r_ = std::min(min_r_, rows);
      max_r_ = std::max(max_r_, rows);
    }
    if (distinct_r_ < 3) {
      bool found = false;
      for (int i = 0; i < distinct_r_; ++i) found |= (seen_r_[i] == rows);
      if (!found) seen_r_[distinct_r_++] = rows;
    }
    ++n_;
    solve();
  }

  bool calibrated() const { return n_ >= 2 && min_r_ < max_r_; }
  bool moe_calibrated() const { return distinct_r_ >= 3; }
  int samples() const { return n_; }
  int experts() const { return experts_; }
  int topk() const { return topk_; }
  double c0() const { return c0_; }
  double c1() const { return c1_; }
  double cu() const { return cu_; }
  double expert_pool() const { return pool_; }
  double unique_experts(int rows) const { return moe_unique_experts(rows, pool_, topk_); }
  double predict_ms(int rows) const {
    const int r = std::max(1, rows);
    return std::max(1e-6, c0_ + c1_ * static_cast<double>(r) + cu_ * unique_experts(r));
  }

  int pick_chain_depth(const float *accept_probs, int max_depth, double draft_ms = 0.0) const {
    if (max_depth <= 0 || !accept_probs) return 0;
    int best_d = 0;
    double best_tps = 1.0 / predict_ms(1);
    double reach = 1.0, expected = 1.0;
    for (int d = 1; d <= max_depth; ++d) {
      reach *= static_cast<double>(std::clamp(accept_probs[d - 1], 0.f, 1.f));
      expected += reach;
      const double cost = predict_ms(1 + d) + draft_ms;
      const double tps = expected / cost;
      if (tps > best_tps) {
        best_tps = tps;
        best_d = d;
      }
    }
    return best_d;
  }

  int pick_tree_nodes(const float *cum_probs, int max_nodes, double draft_ms = 0.0) const {
    if (max_nodes <= 1 || !cum_probs) return 1;
    int best_r = 1;
    double expected = static_cast<double>(std::max(0.f, cum_probs[0]));
    if (!(expected > 0.0)) expected = 1.0;
    double best_tps = expected / predict_ms(1);
    for (int r = 2; r <= max_nodes; ++r) {
      expected += static_cast<double>(std::max(0.f, cum_probs[r - 1]));
      const double cost = predict_ms(r) + draft_ms;
      const double tps = expected / cost;
      if (tps > best_tps) {
        best_tps = tps;
        best_r = r;
      }
    }
    return best_r;
  }

  // Choose the optimal tree node budget (directly across canonical DynaSpec
  // buckets {2, 4, 6, 8, 12, 16, 24, 32} when snap_canonical is true) by maximizing
  // calibrated E[tau] / (c_target(R) + draft_ms) from per-depth pos_accept[d].
  template <class Int = int8_t>
  int pick_tree_nodes(const Int *parents, const float *step_probs, int max_nodes, const float *pos_accept,
                      const int *pos_obs = nullptr, const float *pos_raw_prob = nullptr, double draft_ms = 0.0,
                      bool snap_canonical = true) const {
    const int n = std::min(max_nodes, NativeTreeMask::kMaxNodes);
    if (n <= 1 || !step_probs) return std::max(1, n);
    float cal_cum[NativeTreeMask::kMaxNodes]{};
    DepthAcceptCalibrator::calibrate_tree_cum_probs(parents, step_probs, n, pos_accept, pos_obs, pos_raw_prob, cal_cum);
    if (!snap_canonical) return pick_tree_nodes(cal_cum, n, draft_ms);
    double prefix[NativeTreeMask::kMaxNodes + 1]{};
    for (int r = 0; r < n; ++r) prefix[r + 1] = prefix[r] + static_cast<double>(std::max(0.f, cal_cum[r]));
    constexpr int kBuckets[] = {2, 4, 6, 8, 12, 16, 24, 32};
    const double dms = std::max(0.0, draft_ms);
    int best_r = std::min(2, n);
    double best_tps = -1.0;
    auto eval = [&](int r) {
      const double tps = prefix[r] / (predict_ms(r) + dms);
      if (tps > best_tps) {
        best_tps = tps;
        best_r = r;
      }
    };
    int last_r = 0;
    for (int b : kBuckets) {
      const int r = std::min(b, n);
      if (r != last_r) {
        eval(r);
        last_r = r;
      }
    }
    if (n > 32 && n != last_r) eval(n);
    return best_r;
  }

  DepthAcceptCalibrator::Pass2Decision evaluate_pass2(const float *pos_accept, const int *pos_obs,
                                                      const float *pos_raw_prob, int max_tree_nodes,
                                                      double draft_ms = 0.0,
                                                      int max_extra = DSpark::max_depth) const {
    return DepthAcceptCalibrator::evaluate_pass2(
        pos_accept, pos_obs, pos_raw_prob, [this](int r) { return predict_ms(r); }, max_tree_nodes, draft_ms,
        max_extra);
  }

  // Exact global multi-slot draft budget allocation across B concurrent slots (#50).
  // Because per-slot expected token gain is concave in draft depth, marginal-gain
  // water-filling yields the exact global optimum for every total row count R <= row_budget.
  MultiSlotAllocation allocate_multi_slot(const std::vector<SlotDraftDemand> &demands, int row_budget,
                                          double draft_ms = 0.0, bool use_coarse_buckets = false) const {
    MultiSlotAllocation out;
    const int B = static_cast<int>(demands.size());
    if (B == 0) return out;
    const int cap = std::max(B, row_budget);
    out.depths.assign(static_cast<size_t>(B), 0);
    std::vector<int> cur_d(static_cast<size_t>(B), 0);
    std::vector<int> slot_cap(static_cast<size_t>(B), 0);
    std::vector<double> next_gain(static_cast<size_t>(B), 0.0);
    for (int i = 0; i < B; ++i) {
      const auto &dm = demands[static_cast<size_t>(i)];
      const int lim = std::max(0, std::min(dm.max_depth, static_cast<int>(dm.accept_probs.size())));
      slot_cap[static_cast<size_t>(i)] = lim;
      if (lim > 0) {
        const double p0 = std::clamp(static_cast<double>(dm.accept_probs[0]), 0.0, 1.0);
        next_gain[static_cast<size_t>(i)] = p0 >= static_cast<double>(dm.min_gain) ? p0 : 0.0;
      }
    }
    auto eval_ms = [&](int rows, bool any_draft) {
      const int eff = use_coarse_buckets ? coarse_step_bucket(rows, cap) : rows;
      return predict_ms(eff) + (any_draft ? std::max(0.0, draft_ms) : 0.0);
    };
    double expected = static_cast<double>(B);
    out.total_rows = B;
    out.bucket_rows = use_coarse_buckets ? coarse_step_bucket(B, cap) : B;
    out.expected_tokens = expected;
    out.predicted_ms = eval_ms(B, false);
    out.tokens_per_ms = expected / out.predicted_ms;

    const int max_extra = cap - B;
    for (int k = 1; k <= max_extra; ++k) {
      int best_i = -1;
      double best_g = 0.0;
      for (int i = 0; i < B; ++i) {
        if (cur_d[static_cast<size_t>(i)] < slot_cap[static_cast<size_t>(i)] &&
            next_gain[static_cast<size_t>(i)] > best_g) {
          best_g = next_gain[static_cast<size_t>(i)];
          best_i = i;
        }
      }
      if (best_i < 0) break;
      const size_t bi = static_cast<size_t>(best_i);
      const int nd = ++cur_d[bi];
      expected += best_g;
      if (nd < slot_cap[bi]) {
        const double p = std::clamp(static_cast<double>(demands[bi].accept_probs[static_cast<size_t>(nd)]), 0.0, 1.0);
        const double g = best_g * p;
        next_gain[bi] = g >= static_cast<double>(demands[bi].min_gain) ? g : 0.0;
      } else {
        next_gain[bi] = 0.0;
      }
      const int rows = B + k;
      const int b_rows = use_coarse_buckets ? coarse_step_bucket(rows, cap) : rows;
      const double ms = eval_ms(rows, true);
      const double tps = expected / ms;
      if (tps > out.tokens_per_ms) {
        out.depths = cur_d;
        out.total_rows = rows;
        out.bucket_rows = b_rows;
        out.expected_tokens = expected;
        out.predicted_ms = ms;
        out.tokens_per_ms = tps;
      }
    }
    return out;
  }

 private:
  void solve() {
    auto quad = [&](double a, double b, double u) {
      const double c[3] = {a, b, u};
      double q = 0.0;
      for (int i = 0; i < 3; ++i) {
        double row = 0.0;
        for (int j = 0; j < 3; ++j) row += g_[i][j] * c[j];
        q += c[i] * row - 2.0 * c[i] * h_[i];
      }
      return q;
    };
    if (distinct_r_ < 2) {
      if (!(g_[0][0] > 0.0)) return;
      const double r_mean = g_[0][1] / g_[0][0];
      const double u_mean = g_[0][2] / g_[0][0];
      const double pred = c0_ + c1_ * r_mean + cu_ * u_mean;
      const double obs = h_[0] / g_[0][0];
      if (pred > 1e-9 && obs > 0.0) {
        const double scale = obs / pred;
        c0_ *= scale;
        c1_ *= scale;
        cu_ *= scale;
      }
      return;
    }
    // Evaluate all 8 active-set KKT candidates for 3-variable NNLS in increasing
    // model complexity order with scale-invariant tie tolerance.
    const double tol = 1e-12 * std::max(1e-12, stt_);
    double best_a = 0.0, best_b = 0.0, best_u = 0.0, best_q = 0.0;
    auto consider = [&](double a, double b, double u) {
      if (a < -1e-12 || b < -1e-12 || u < -1e-12) return;
      if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(u)) return;
      a = std::max(0.0, a);
      b = std::max(0.0, b);
      u = std::max(0.0, u);
      const double q = quad(a, b, u);
      if (q < best_q - tol) {
        best_q = q;
        best_a = a;
        best_b = b;
        best_u = u;
      }
    };
    if (g_[0][0] > 1e-12) consider(std::max(0.0, h_[0] / g_[0][0]), 0.0, 0.0);
    if (g_[1][1] > 1e-12) consider(0.0, std::max(0.0, h_[1] / g_[1][1]), 0.0);
    if (g_[2][2] > 1e-12) consider(0.0, 0.0, std::max(0.0, h_[2] / g_[2][2]));

    auto solve2 = [&](int i, int j) {
      const double a = g_[i][i], b = g_[i][j], d = g_[j][j];
      const double det = a * d - b * b;
      if (!(det > 1e-12 * std::max(1.0, a * d))) return;
      double c[3] = {0.0, 0.0, 0.0};
      c[i] = (d * h_[i] - b * h_[j]) / det;
      c[j] = (a * h_[j] - b * h_[i]) / det;
      consider(c[0], c[1], c[2]);
    };
    solve2(0, 1);
    solve2(0, 2);
    solve2(1, 2);

    if (distinct_r_ >= 3 && g_[0][0] > 1e-12 && g_[1][1] > 1e-12 && g_[2][2] > 1e-12) {
      const double d[3] = {std::sqrt(g_[0][0]), std::sqrt(g_[1][1]), std::sqrt(g_[2][2])};
      double M[3][4];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = g_[i][j] / (d[i] * d[j]);
        M[i][3] = h_[i] / d[i];
      }
      bool ok = true;
      for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r)
          if (std::abs(M[r][col]) > std::abs(M[piv][col])) piv = r;
        if (!(std::abs(M[piv][col]) > 1e-12)) {
          ok = false;
          break;
        }
        if (piv != col) {
          for (int k = col; k < 4; ++k) std::swap(M[col][k], M[piv][k]);
        }
        const double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
          const double factor = M[r][col] * inv;
          for (int k = col + 1; k < 4; ++k) M[r][k] -= factor * M[col][k];
        }
      }
      if (ok) {
        double x[3];
        for (int i = 2; i >= 0; --i) {
          double rhs = M[i][3];
          for (int j = i + 1; j < 3; ++j) rhs -= M[i][j] * x[j];
          x[i] = rhs / M[i][i];
        }
        consider(x[0] / d[0], x[1] / d[1], x[2] / d[2]);
      }
    }
    c0_ = best_a;
    c1_ = best_b;
    cu_ = best_u;
  }

  double decay_ = 0.95;
  int experts_ = kDefaultExperts;
  int topk_ = kDefaultTopK;
  double pool_ = kDefaultExperts;
  bool pool_measured_ = false;
  double g_[3][3]{};
  double h_[3]{};
  double stt_ = 0.0;
  int n_ = 0, min_r_ = 0, max_r_ = 0;
  int seen_r_[3]{};
  int distinct_r_ = 0;
  double c0_ = 10.0, c1_ = 0.40, cu_ = 0.05;
};

// Best-first EcoSpec tree builder over arbitrary R = 1..64 candidate nodes.
// Maximizes marginal accepted tokens per marginal MoE expert cost using
// DraftCostNNLS's c1 + cu * dU(r) * phi(u | T), strictly preserving valid
// causal parent indices (0 <= parent[r] < r) and, when preserve_draw_order
// is true, exact Plackett-Luce sibling order for lossless stochastic verify.
inline void select_ecospec_tree(const spark::MarkovBeamCand *cands, int cand_count, int32_t anchor,
                                int max_nodes, const DraftCostNNLS &cost, EcoSpecTree &out,
                                bool preserve_draw_order = false, bool protect_main_chain = false,
                                const float *score_probs = nullptr) {
  out = {};
  max_nodes = std::clamp(max_nodes, 1, NativeTreeMask::kMaxNodes);
  out.count = 1;
  out.ids[0] = anchor;
  out.parent[0] = -1;
  out.step_prob[0] = 1.f;
  out.cum_prob[0] = 1.f;
  out.marginal_experts[0] = static_cast<float>(cost.unique_experts(1));
  out.expected_tokens = 1.0;
  out.est_unique_experts = cost.unique_experts(1);
  if (!cands || cand_count <= 1) {
    NativeTreeMask::build_unchecked(out.parent, out.count, out.mask);
    return;
  }
  std::vector<int8_t> mapped(static_cast<size_t>(cand_count), -1);
  std::vector<int8_t> next_sib(static_cast<size_t>(cand_count), 0);
  int8_t sel_depths[NativeTreeMask::kMaxNodes]{};
  int8_t sel_children[NativeTreeMask::kMaxNodes]{};
  mapped[0] = 0;

  const double c1 = cost.c1() > 1e-6 ? cost.c1() : 0.40;
  const double cu = cost.cu() > 1e-6 ? cost.cu() : 0.05;
  auto cand_prob = [&](int i) -> double {
    if (score_probs) return static_cast<double>(std::max(0.f, score_probs[i]));
    return static_cast<double>(cands[i].cum_prob);
  };
  if (protect_main_chain && !preserve_draw_order) {
    // Protect the greedy Beam-0 spine (sib_rank == 0 chain from root) so raw
    // uncalibrated T=1 softmax cum_prob decay cannot starve depths 4 and 5.
    int cur = 0;
    while (out.count < max_nodes) {
      int best = -1;
      double best_p = -1.0;
      for (int i = 1; i < cand_count; ++i) {
        if (mapped[static_cast<size_t>(i)] >= 0) continue;
        if (cands[i].parent != cur || cands[i].sib_rank != 0) continue;
        if (!(cands[i].cum_prob > 0.f)) continue;
        const double cp = cand_prob(i);
        if (best < 0 || cp > best_p) {
          best = i;
          best_p = cp;
        }
      }
      if (best < 0) break;
      const int r = out.count;
      const int par_row = static_cast<int>(mapped[static_cast<size_t>(cur)]);
      const int depth = static_cast<int>(sel_depths[par_row]) + 1;
      const double du_indep = std::max(0.0, cost.unique_experts(r + 1) - cost.unique_experts(r));
      const double phi = ecospec_marginal_expert_factor(cands[best].token, par_row, depth, out.ids, sel_depths,
                                                        sel_children, out.count);
      mapped[static_cast<size_t>(best)] = static_cast<int8_t>(r);
      out.ids[r] = cands[best].token;
      out.parent[r] = static_cast<int8_t>(par_row);
      out.step_prob[r] = cands[best].step_prob;
      out.cum_prob[r] = cands[best].cum_prob;
      const double d_exp = du_indep * phi;
      out.marginal_experts[r] = static_cast<float>(d_exp);
      sel_depths[r] = static_cast<int8_t>(depth);
      ++sel_children[par_row];
      out.expected_tokens += cand_prob(best);
      out.est_unique_experts += d_exp;
      ++out.count;
      cur = best;
    }
  }
  while (out.count < max_nodes) {
    const int r = out.count;
    const double du_indep = std::max(0.0, cost.unique_experts(r + 1) - cost.unique_experts(r));
    int best = -1;
    double best_score = -1.0;
    double best_phi = 1.0;
    for (int i = 1; i < cand_count; ++i) {
      if (mapped[static_cast<size_t>(i)] >= 0) continue;
      const int p = cands[i].parent;
      if (p < 0 || p >= cand_count || mapped[static_cast<size_t>(p)] < 0) continue;
      if (preserve_draw_order && cands[i].sib_rank != next_sib[static_cast<size_t>(p)]) continue;
      const double cp = cand_prob(i);
      if (!(cp > 0.0)) continue;
      const int par_row = static_cast<int>(mapped[static_cast<size_t>(p)]);
      const int depth = static_cast<int>(sel_depths[par_row]) + 1;
      const double phi = ecospec_marginal_expert_factor(cands[i].token, par_row, depth, out.ids, sel_depths,
                                                        sel_children, out.count);
      const double denom = std::max(1e-6, c1 + cu * du_indep * phi);
      const double sc = cp / denom;
      if (best < 0 || sc > best_score ||
          (sc == best_score && (cands[i].depth < cands[best].depth ||
                                (cands[i].depth == cands[best].depth && i < best)))) {
        best = i;
        best_score = sc;
        best_phi = phi;
      }
    }
    if (best < 0) break;
    const int par_row = static_cast<int>(mapped[static_cast<size_t>(cands[best].parent)]);
    mapped[static_cast<size_t>(best)] = static_cast<int8_t>(r);
    if (preserve_draw_order) ++next_sib[static_cast<size_t>(cands[best].parent)];
    out.ids[r] = cands[best].token;
    out.parent[r] = static_cast<int8_t>(par_row);
    out.step_prob[r] = cands[best].step_prob;
    out.cum_prob[r] = cands[best].cum_prob;
    const double d_exp = du_indep * best_phi;
    out.marginal_experts[r] = static_cast<float>(d_exp);
    sel_depths[r] = static_cast<int8_t>(sel_depths[par_row] + 1);
    ++sel_children[par_row];
    out.expected_tokens += cand_prob(best);
    out.est_unique_experts += d_exp;
    ++out.count;
  }
  NativeTreeMask::build_unchecked(out.parent, out.count, out.mask);
}

// Re-score and compact a MarkovBeamTree via EcoSpec locality while preserving
// exact parent-index topology, greedy Beam-0 spine protection (depths 1..5+),
// calibrated acceptance scoring, and Plackett-Luce sibling order at T > 0.
inline void rerank_beam_tree_ecospec(const spark::MarkovBeamTree &in, int max_nodes, const DraftCostNNLS &cost,
                                     EcoSpecTree &out, bool preserve_draw_order = false,
                                     const float *pos_accept = nullptr, const int *pos_obs = nullptr,
                                     const float *pos_raw_prob = nullptr) {
  const int n = std::clamp(in.count, 0, spark::markov_tree_max_nodes);
  if (n <= 0) {
    out = {};
    return;
  }
  spark::MarkovBeamCand cands[spark::markov_tree_max_nodes]{};
  int8_t sib_count[spark::markov_tree_max_nodes]{};
  int8_t depth[spark::markov_tree_max_nodes]{};
  cands[0] = {in.ids[0], -1, 0, 0, 1.f, 1.f, 0.f};
  for (int r = 1; r < n; ++r) {
    const int p = std::clamp(static_cast<int>(in.parent[r]), 0, r - 1);
    depth[r] = static_cast<int8_t>(depth[p] + 1);
    cands[r] = {in.ids[r], static_cast<int16_t>(p), depth[r], sib_count[p]++, in.step_prob[r], in.cum_prob[r], 0.f};
  }
  float cal_cum[spark::markov_tree_max_nodes]{};
  const float *score_probs = nullptr;
  if (!preserve_draw_order) {
    DepthAcceptCalibrator::calibrate_tree_cum_probs(in.parent, in.step_prob, n, pos_accept, pos_obs, pos_raw_prob,
                                                    cal_cum);
    score_probs = cal_cum;
  }
  select_ecospec_tree(cands, n, in.ids[0], std::min(max_nodes, n), cost, out, preserve_draw_order,
                      /*protect_main_chain=*/!preserve_draw_order, score_probs);
}

// Speculative continuation hypothesis for Saguaro/PEARL zero-bubble async drafting.
struct SpecContinuation {
  int accepted_rows = 1;
  int32_t anchor = 0;
  int64_t next_pos = 0;
  std::vector<int> path;
};

// Predict the top-1 (and optional top-2 alternate) continuation branch from a
// verified segment and target picks so async drafting can start before accept().
template <class Int = int>
inline std::vector<SpecContinuation> predict_top2_continuations(
    const int32_t *tokens, const Int *parents, int rows, const int32_t *picks, int64_t base_pos,
    int32_t alt_anchor = -1) {
  std::vector<SpecContinuation> out;
  if (!tokens || !picks || rows < 1) return out;
  SpecContinuation top1;
  top1.path.push_back(0);
  int cur = 0;
  while (true) {
    const int32_t pk = picks[cur];
    int next = -1;
    for (int r = cur + 1; r < rows; ++r) {
      const int p = parents ? static_cast<int>(parents[r]) : (r - 1);
      if (p == cur && tokens[r] == pk) {
        next = r;
        break;
      }
    }
    if (next < 0) {
      top1.anchor = pk;
      break;
    }
    top1.path.push_back(next);
    cur = next;
  }
  top1.accepted_rows = static_cast<int>(top1.path.size());
  top1.next_pos = base_pos + top1.accepted_rows;
  out.push_back(std::move(top1));

  // Optional top-2 branch: either a sibling tree leaf off the last branch point
  // or the runner-up anchor token for stochastic/sampled speculative pre-drafting.
  if (parents && rows > 2) {
    const int fork_parent = out[0].path.size() >= 2 ? out[0].path[out[0].path.size() - 2] : 0;
    const int taken = out[0].path.size() >= 2 ? out[0].path.back() : -1;
    for (int r = fork_parent + 1; r < rows; ++r) {
      if (static_cast<int>(parents[r]) == fork_parent && r != taken) {
        SpecContinuation top2;
        for (int u : out[0].path) {
          top2.path.push_back(u);
          if (u == fork_parent) break;
        }
        top2.path.push_back(r);
        top2.accepted_rows = static_cast<int>(top2.path.size());
        top2.anchor = picks[r];
        top2.next_pos = base_pos + top2.accepted_rows;
        out.push_back(std::move(top2));
        return out;
      }
    }
  }
  if (alt_anchor >= 0 && alt_anchor != out[0].anchor) {
    SpecContinuation top2 = out[0];
    top2.anchor = alt_anchor;
    out.push_back(std::move(top2));
  }
  return out;
}

// BatchEngine owns sampling and lookup after prefill. A logical batch
// may need several physical target steps.
template <class M>
class DSparkSchedule {
  using SpecSeg = core::StepModel::SpecSeg;
  using SpecAccept = core::StepModel::SpecAccept;
  struct Slot {
    static constexpr int kTrackedPos = 15;
    static constexpr int kHistCap = 32768;
    static constexpr int kGramTable = 16384;
    static constexpr int kGramMask = kGramTable - 1;
    std::vector<int32_t> prompt;
    std::vector<int32_t> history;
    std::vector<int32_t> gram_head;
    std::vector<int32_t> gram_prev;
    int requested = 0;
    std::vector<float> confidence;
    std::vector<int> parents;
    SamplingConfig sampling{};
    uint64_t sample_pos = 0;
    float pos_accept[kTrackedPos] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
                                     -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
    float pos_raw_prob[kTrackedPos] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
                                       -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
    int pos_obs[kTrackedPos]{};
    bool host = false;
  };
  struct AsyncPreDraft {
    bool active = false;
    std::vector<int> slots;
    std::vector<int32_t> anchors;
    std::vector<int64_t> positions;
    int depth = 0;
  };
  struct Segment {
    int slot, offset, rows, width;
    int branch = -1, branch2 = -1;
    bool native_tree = false;
    NativeTreeMask native_mask{};
    int64_t base_pos = 0;
  };
  static constexpr bool kTree1 = requires(M &m, const int32_t *t) {
    m.verify_tree(0, t, 7, 0);
    m.accept_tree(0, 2, true);
  };
  static constexpr bool kTree2 = requires(M &m, const int32_t *t) {
    m.verify_tree(0, t, 8, 0, 1);
    m.accept_tree(0, 2, 1);
  };
  static constexpr bool kTreeNative = requires(M &m, const int32_t *t, const NativeTreeMask &mask, const int *path) {
    m.verify_tree_mask(0, t, mask);
    m.accept_tree_path(0, path, 2);
  };
  static constexpr bool kTreeBeamDraft = requires(M &m) {
    { m.draft_beam_tree(0, int32_t{0}, 5, 16) } -> std::same_as<spark::MarkovBeamTree>;
  };
  static constexpr bool kVerifyWindow = requires(M &m, const BatchWindow &w) {
    m.verify_window(w);
  };
  static constexpr bool kAsyncDraft = requires(M &m, const std::vector<int> &slots,
                                               const std::vector<int32_t> &anchors,
                                               const std::vector<int64_t> &positions, int depth) {
    m.submit_draft_async(slots, anchors, positions, depth);
    { m.take_draft_async(slots, depth) } -> std::same_as<std::vector<DraftRow>>;
  };
  static constexpr bool kLogitsCands = requires(M &m, std::vector<int32_t> &ids, std::vector<float> &vals) {
    { m.logits_cands(1, 1, ids, vals) } -> std::convertible_to<int>;
  };

 public:
  DSparkSchedule(M &model, int slots, DSparkOptions opt)
      : m_(model), opt_(std::move(opt)), slots_(slots), varlen_env_(util::env_flag("XEN_DSPARK_VARLEN")) {}

  int limit() const {
    if constexpr (requires { m_.draft_depth(); }) return m_.draft_depth();
    return 0;
  }
  bool trees() const {
    if constexpr (requires { m_.tree_enabled(); })
      return opt_.tree > 0 && opt_.tree_seqs > 0 && m_.tree_enabled();
    return false;
  }
  bool native_trees() const { return kTreeNative && trees(); }
  bool beam_draft_enabled() const {
    if constexpr (requires { m_.beam_tree_enabled(); }) return m_.beam_tree_enabled();
    return true;
  }
  bool supports_verify_window() const { return kVerifyWindow; }
  bool has_explicit_depths() const { return !opt_.depths.empty(); }
  bool varlen_b1() const {
    return opt_.varlen > 0 || (opt_.varlen < 0 && (opt_.tree > 0 || varlen_env_));
  }
  bool varlen_het() const {
    return opt_.varlen > 0 || (opt_.varlen < 0 && (opt_.tree > 0 || varlen_env_ || m_.step_rows_cap() > kernels::kStepRows32));
  }
  bool coarse_buckets_enabled() const {
    return kVerifyWindow && (opt_.coarse_buckets > 0 || (opt_.coarse_buckets < 0 && varlen_het()));
  }
  double draft_ms_est() const { return draft_ms_est_; }
  const std::vector<BatchWindow> &last_windows() const { return last_windows_; }
  MultiSlotAllocation allocate_depths(const std::vector<SlotDraftDemand> &demands, int row_budget = 0,
                                      double draft_ms = -1.0, int coarse_override = -1) const {
    const int cap = row_budget > 0 ? row_budget : m_.step_rows_cap();
    const double dms = draft_ms >= 0.0 ? draft_ms : draft_ms_est_;
    const bool coarse = coarse_override >= 0 ? (coarse_override > 0) : coarse_buckets_enabled();
    return cost_model_.allocate_multi_slot(demands, cap, dms, coarse);
  }
  int tree_leaves() const {
    if (!trees()) return 0;
    if constexpr (kTree2) {
      if (opt_.tree == 2 || opt_.tree >= 8) return 2;
    }
    return 1;
  }
  int max_tree_nodes() const {
    if (!trees()) return 0;
    if constexpr (kTreeNative) {
      const int req = opt_.tree <= 2 ? (1 + limit() + opt_.tree) : opt_.tree;
      const int cap = opt_.tree > NativeTreeMask::kMarkovTreeMax ? NativeTreeMask::kMaxNodes
                                                                 : NativeTreeMask::kMarkovTreeMax;
      return std::min({req, cap, m_.step_rows_cap()});
    }
    return std::min(m_.step_rows_cap(), 1 + limit() + tree_leaves());
  }
  int max_width() const {
    int w = 1 + limit() + tree_leaves();
    if constexpr (kTreeNative) w = std::max(w, max_tree_nodes());
    return std::min(m_.step_rows_cap(), w);
  }
  const auto &parents(int slot) const { return slots_[slot].parents; }
  const NativeTreeMask &last_tree_mask() const { return last_tree_mask_; }
  const DraftCostNNLS &cost_model() const { return cost_model_; }
  DraftCostNNLS &cost_model() { return cost_model_; }
  void set_sampling(int slot, const SamplingConfig &cfg) {
    slots_[slot].sampling = cfg;
    sync_slot_sample_params(slot);
  }
  void set_draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
    auto &s = slots_[slot];
    s.sampling.seed = key;
    s.sampling.temperature = inv_t > 0.f ? (1.f / inv_t) : 0.f;
    s.sample_pos = pos;
    sync_slot_sample_params(slot);
  }
  const SamplingConfig &sampling(int slot) const { return slots_[slot].sampling; }
  uint64_t async_draft_hits() const { return async_hits_; }
  uint64_t async_draft_misses() const { return async_misses_; }
  int optimal_depth(const std::vector<float> &accept_probs, double draft_ms = 0.0) const {
    const int cap = std::min(static_cast<int>(accept_probs.size()), limit());
    return cost_model_.pick_chain_depth(accept_probs.data(), cap, draft_ms);
  }
  int optimal_tree_nodes(const std::vector<float> &cum_probs, double draft_ms = 0.0) const {
    const int cap = std::min(static_cast<int>(cum_probs.size()), max_width());
    return cost_model_.pick_tree_nodes(cum_probs.data(), cap, draft_ms);
  }
  int depth(int sequences) const {
    if (sequences < 1) return 0;
    const int k = sequences <= int(opt_.depths.size()) ? opt_.depths[sequences - 1]
                  : sequences == 1 ? 5 : sequences <= 4 ? 4 : sequences <= 8 ? 3 : large_depth_;
    return std::min(k, limit());
  }
  // Deepest draft of a mixed-depth window that keeps all streams in one launch.
  // The engine then gives the verify rows to the streams that accept the most.
  int window_depth(int sequences) const {
    return std::min(limit(), std::max(1, spark::dspark_draft_rows / std::max(1, sequences)));
  }
  void begin(int slot) {
    drain_async_predraft();
    slots_[slot] = {};
    sync_slot_sample_params(slot);
    verified_.clear();
    last_windows_.clear();
    window_mode_ = pp2_window_ = false;
  }
  void prompt(int slot, const int32_t *tokens, int n) {
    last_ = slot;
    auto &s = slots_[slot];
    if (opt_.lookup && depth(1)) {
      s.prompt.insert(s.prompt.end(), tokens, tokens + n);
      append_history(s, tokens, n);
    }
  }
  void host_logits() { slots_[last_].host = true; }
  const auto &confidence(int slot) const { return slots_[slot].confidence; }

  std::vector<int32_t> first(int slot, int32_t anchor, int count, int sequences) {
    auto &s = slots_[slot];
    auto prompt = std::move(s.prompt);
    append_history(s, &anchor, 1);
    count = std::min(count, depth(sequences));
    if (count <= 0) return {};
    // The engine's lookup starts only after the first verify. Search
    // the completed prompt once, including matches across prefill chunks.
    if (opt_.lookup > 0 && prompt.size() >= static_cast<size_t>(opt_.lookup)) {
      prompt.push_back(anchor);
      const auto suffix = prompt.end() - opt_.lookup;
      auto match = std::find_end(prompt.begin(), prompt.end() - 1, suffix, prompt.end());
      if (match != prompt.end() - 1) {
        match += opt_.lookup;
        return {match, match + std::min<std::ptrdiff_t>(count, prompt.end() - match)};
      }
    }
    if constexpr (kTreeBeamDraft && kTreeNative) {
      if (sequences == 1 && trees() && max_tree_nodes() > 1 && beam_draft_enabled()) {
        sync_slot_sample_params(slot);
        return beam_proposals(s, slot, anchor, count);
      }
    }
    sync_slot_sample_params(slot);
    auto rows = m_.draft_batch({slot}, {anchor}, count);
    return proposals(s, std::move(rows.front()), count, sequences);
  }

  void verify(const std::vector<SpecSeg> &segs) {
    if (segs.empty()) throw std::invalid_argument("DSpark requires a nonempty batch");
    drain_async_predraft();
    verified_.clear();
    last_windows_.clear();
    tokens_.clear();
    window_mode_ = pp2_window_ = false;
    uint64_t seen = 0;
    std::vector<uint8_t> seen_wide;
    if (slots_.size() > 64) seen_wide.assign(slots_.size(), 0);
    bool host = false;
    const int k = depth(int(segs.size()));
    const bool draftless = depth(1) == 0;
    const bool unpad_b1 = segs.size() == 1 && (draftless || varlen_b1());
    const bool zero_pad_het = kVerifyWindow && segs.size() > 1 && (draftless || varlen_het());
    const bool use_window = kVerifyWindow && (unpad_b1 || zero_pad_het);
    const int seg_cap = draftless ? m_.step_rows_cap() : max_width();
    int bucket = (!unpad_b1 && !zero_pad_het && opt_.lookup) ? 1 + k : 1;
    for (const auto &s : segs) {
      if (s.slot < 0 || size_t(s.slot) >= slots_.size() || !s.tokens || s.rows < 1 || s.rows > seg_cap)
        throw std::invalid_argument("DSpark invalid verify segment");
      const bool dup = slots_.size() <= 64 ? ((seen >> static_cast<unsigned>(s.slot)) & 1ull) != 0ull
                                           : seen_wide[static_cast<size_t>(s.slot)] != 0;
      if (dup) throw std::invalid_argument("DSpark invalid verify segment");
      if (slots_.size() <= 64) seen |= 1ull << static_cast<unsigned>(s.slot);
      else seen_wide[static_cast<size_t>(s.slot)] = 1;
      host |= slots_[s.slot].host;
      // A shortened tree may have lost one or more trailing alternate rows.
      if (s.parent) {
        if (segs.size() != 1 || !trees() || s.parent[0] != -1)
          throw std::invalid_argument("DSpark invalid tree root");
        if constexpr (kTreeNative) {
          const NativeTreeMask mask = NativeTreeMask::from_parents(s.parent, s.rows);
          last_tree_mask_ = mask;
          if (!mask.is_chain()) {
            const int64_t p0 = m_.position(s.slot);
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree_mask(s.slot, s.tokens, mask);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, -1, -1, true, mask, p0});
            tokens_.assign(s.tokens, s.tokens + s.rows);
            picks_ = m_.tokens(s.rows);
            single_ = true;
            maybe_launch_async_predraft(host);
            return;
          }
        }
        int chain = 1;
        while (chain < s.rows && s.parent[chain] == chain - 1) ++chain;
        const int leaves = s.rows - chain;
        if (leaves > tree_leaves()) throw std::invalid_argument("DSpark invalid main path");
        for (int i = 0; i < leaves; ++i) {
          const int p = s.parent[chain + i];
          if (p < 0 || p >= chain - 1) throw std::invalid_argument("DSpark invalid tree leaf");
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parent, s.rows);
        if (leaves == 1) {
          if constexpr (kTree1) {
            const int parent = s.parent[chain];
            const int64_t p0 = m_.position(s.slot);
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree(s.slot, s.tokens, s.rows, parent);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, parent, -1, false, last_tree_mask_, p0});
            tokens_.assign(s.tokens, s.tokens + s.rows);
            picks_ = m_.tokens(s.rows);
            single_ = true;
            maybe_launch_async_predraft(host);
            return;
          }
        } else if (leaves == 2) {
          if constexpr (kTree2) {
            const int p0 = s.parent[chain], p1 = s.parent[chain + 1];
            const int64_t base_pos = m_.position(s.slot);
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree(s.slot, s.tokens, s.rows, p0, p1);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, p0, p1, false, last_tree_mask_, base_pos});
            tokens_.assign(s.tokens, s.tokens + s.rows);
            picks_ = m_.tokens(s.rows);
            single_ = true;
            maybe_launch_async_predraft(host);
            return;
          }
        }
      }
      if (unpad_b1 || zero_pad_het) {
        bucket = s.rows;
      } else {
        bucket = std::max({bucket, s.rows, 1 + std::min(k, slots_[s.slot].requested)});
      }
      verified_.push_back({s.slot, int(tokens_.size()), s.rows, 0, -1, -1, false, {}, m_.position(s.slot)});
      tokens_.insert(tokens_.end(), s.tokens, s.tokens + s.rows);
    }
    // Zero-pad heterogeneous BatchWindow (#49) keeps each slot at exact active rows s.rows.
    // Legacy padded runs keep a shared bucket width bounded by context.
    for (auto &s : verified_) {
      s.width = (unpad_b1 || zero_pad_het) ? s.rows
                                           : int(std::min<int64_t>(bucket, m_.capacity() - m_.position(s.slot)));
      if (s.width < s.rows || static_cast<int64_t>(s.width) > m_.capacity() - m_.position(s.slot))
        throw std::invalid_argument("DSpark verify exceeds context");
    }
    if (unpad_b1 || zero_pad_het) {
      last_windows_ = pack_batch_windows(
          segs, [this](int sl) { return m_.position(sl); }, int(slots_.size()), m_.capacity(),
          m_.step_rows_cap(), coarse_buckets_enabled() && segs.size() > 1);
    }
    if constexpr (kVerifyWindow) {
      if (use_window) {
        run_windows(host);
        maybe_launch_async_predraft(host);
        return;
      }
    }
    run(host);
    maybe_launch_async_predraft(host);
  }

  // Deterministic 2-microbatch PP2 Stage 0 start (zero verified_ mutation).
  // width 0: a window step, where each segment runs its own rows. Else all segments are padded to `width` rows.
  void pp2_stage0_verify_start(int lane, const std::vector<SpecSeg> &segs, int width, bool async,
                               bool defer_dst0_copy) {
    if (segs.empty() || width < 0) throw std::invalid_argument("DSpark PP2 2-phase empty verify batch");
    if (width == 0) {
      const BatchWindow win = pp2_window(segs);
      pp2::TwoPhaseCmd cmd{};
      cmd.op = pp2::TwoPhaseOp::Stage0Start;
      cmd.lane = lane & 1;
      cmd.window = &win;
      cmd.async = async;
      cmd.defer_dst0_copy = defer_dst0_copy;
      if (!pp2::dispatch_two_phase(m_, cmd))
        throw std::logic_error("DSpark PP2 2-phase Stage0Start unhandled by model");
      return;
    }
    const int n = static_cast<int>(segs.size()) * width;
    if (n > m_.step_rows_cap()) throw std::invalid_argument("DSpark PP2 2-phase verify exceeds step_rows_cap");
    std::vector<int> slots;
    std::vector<int32_t> input;
    slots.reserve(segs.size());
    input.reserve(static_cast<size_t>(n));
    for (const auto &s : segs) {
      if (s.slot < 0 || s.slot >= int(slots_.size()) || !s.tokens || s.rows < 1 || s.rows > width)
        throw std::invalid_argument("DSpark PP2 2-phase invalid verify segment");
      if (static_cast<int64_t>(width) > m_.capacity() - m_.position(s.slot))
        throw std::invalid_argument("DSpark PP2 2-phase verify exceeds context");
      slots.push_back(s.slot);
      input.insert(input.end(), s.tokens, s.tokens + s.rows);
      input.insert(input.end(), width - s.rows, s.tokens[0]);
    }
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Stage0Start;
    cmd.lane = lane & 1;
    cmd.slots = slots.data();
    cmd.count = static_cast<int>(slots.size());
    cmd.tokens = input.data();
    cmd.seg_rows = width;
    cmd.rows = n;
    cmd.async = async;
    cmd.defer_dst0_copy = defer_dst0_copy;
    if (!pp2::dispatch_two_phase(m_, cmd))
      throw std::logic_error("DSpark PP2 2-phase Stage0Start unhandled by model");
  }

  // Deterministic 2-microbatch PP2 Stage 1 finish (populates verified_ & picks_ for picks/logits/accept).
  void pp2_stage1_verify_finish(int lane, const std::vector<SpecSeg> &segs, int width) {
    if (segs.empty() || width < 0) throw std::invalid_argument("DSpark PP2 2-phase empty verify batch");
    drain_async_predraft();
    BatchWindow win;
    if (width == 0) win = pp2_window(segs);
    const int n = width == 0 ? win.bucket_rows : static_cast<int>(segs.size()) * width;
    if (n > m_.step_rows_cap()) throw std::invalid_argument("DSpark PP2 2-phase verify exceeds step_rows_cap");
    verified_.clear();
    last_windows_.clear();
    tokens_.clear();
    picks_.clear();
    logits_.clear();
    window_mode_ = pp2_window_ = width == 0;
    single_ = true;
    std::vector<int> slots;
    std::vector<int32_t> input;
    slots.reserve(segs.size());
    input.reserve(static_cast<size_t>(n));
    for (const auto &s : segs) {
      const int w = width == 0 ? s.rows : width;
      if (s.slot < 0 || s.slot >= int(slots_.size()) || !s.tokens || s.rows < 1 || s.rows > w)
        throw std::invalid_argument("DSpark PP2 2-phase invalid verify segment");
      verified_.push_back({s.slot, int(tokens_.size()), s.rows, w, -1, -1, false, {}, m_.position(s.slot)});
      tokens_.insert(tokens_.end(), s.tokens, s.tokens + s.rows);
      slots.push_back(s.slot);
      input.insert(input.end(), s.tokens, s.tokens + s.rows);
      input.insert(input.end(), w - s.rows, s.tokens[0]);
    }
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Stage1Finish;
    cmd.lane = lane & 1;
    cmd.slots = slots.data();
    cmd.count = static_cast<int>(slots.size());
    cmd.tokens = input.data();
    cmd.seg_rows = width;
    cmd.rows = n;
    if (width == 0) cmd.window = &win;
    const auto t0 = std::chrono::steady_clock::now();
    if (!pp2::dispatch_two_phase(m_, cmd))
      throw std::logic_error("DSpark PP2 2-phase Stage1Finish unhandled by model");
    observe_step_time(n, t0);
    picks_.resize(tokens_.size());
    const auto ids = m_.tokens(n);
    size_t start = 0;
    for (const auto &s : verified_) {
      std::copy_n(ids.data() + start, s.rows, picks_.data() + s.offset);
      start += static_cast<size_t>(s.width);
    }
  }

  bool verified() const { return !verified_.empty(); }
  void picks(int rows, int32_t *out) const {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark pick count");
    std::copy(picks_.begin(), picks_.end(), out);
  }
  void logits(int rows, std::vector<float> &out) {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark logits count");
    if (single_) {
      if (window_mode_) return m_.logits(rows, out);
      const int width = verified_.front().width;
      if (rows == int(verified_.size()) * width || verified_.size() == 1) return m_.logits(rows, out);
      std::vector<float> padded;
      m_.logits(int(verified_.size()) * width, padded);
      const size_t vocab = m_.config().vocab;
      out.resize(rows * vocab);
      for (size_t i = 0; i < verified_.size(); ++i) {
        const auto &s = verified_[i];
        std::copy_n(padded.data() + i * width * vocab, s.rows * vocab, out.data() + s.offset * vocab);
      }
      return;
    }
    if (logits_.empty()) {
      // Only a switch to host logits after a split device-only verify
      // needs the chunks whose logits the last step replaced.
      for (const auto &s : verified_) discard(s.width, s.slot);
      if constexpr (kVerifyWindow) {
        if (window_mode_) {
          run_windows(true);
          out = logits_;
          return;
        }
      }
      run(true);
    }
    out = logits_;
  }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark logits_cands count");
    if constexpr (kLogitsCands) {
      if (single_) {
        if (window_mode_) return m_.logits_cands(rows, T, ids, vals);
        const int width = verified_.front().width;
        if (rows == int(verified_.size()) * width || verified_.size() == 1)
          return m_.logits_cands(rows, T, ids, vals);
        std::vector<int32_t> pad_ids;
        std::vector<float> pad_vals;
        const int cn = m_.logits_cands(int(verified_.size()) * width, T, pad_ids, pad_vals);
        ids.resize(static_cast<size_t>(rows) * static_cast<size_t>(cn));
        vals.resize(ids.size());
        for (size_t i = 0; i < verified_.size(); ++i) {
          const auto &s = verified_[i];
          std::copy_n(pad_ids.data() + i * static_cast<size_t>(width) * static_cast<size_t>(cn),
                      static_cast<size_t>(s.rows) * static_cast<size_t>(cn),
                      ids.data() + static_cast<size_t>(s.offset) * static_cast<size_t>(cn));
          std::copy_n(pad_vals.data() + i * static_cast<size_t>(width) * static_cast<size_t>(cn),
                      static_cast<size_t>(s.rows) * static_cast<size_t>(cn),
                      vals.data() + static_cast<size_t>(s.offset) * static_cast<size_t>(cn));
        }
        return cn;
      }
      // Split verify: re-run windows/chunks collecting candidate tiles per segment.
      for (const auto &s : verified_) discard(s.width, s.slot);
      int cn = 0;
      if constexpr (kVerifyWindow) {
        if (window_mode_) {
          std::vector<int32_t> w_ids;
          std::vector<float> w_vals;
          for (const auto &win : last_windows_) {
            m_.verify_window(win);
            const int wcn = m_.logits_cands(win.active_rows, T, w_ids, w_vals);
            if (cn == 0) {
              cn = wcn;
              ids.resize(tokens_.size() * static_cast<size_t>(cn));
              vals.resize(ids.size());
            }
            for (const auto &seg : win.segments) {
              const auto &v = verified_[static_cast<size_t>(seg.seg_index)];
              std::copy_n(w_ids.data() + static_cast<size_t>(seg.row_offset) * static_cast<size_t>(cn),
                          static_cast<size_t>(seg.rows) * static_cast<size_t>(cn),
                          ids.data() + static_cast<size_t>(v.offset) * static_cast<size_t>(cn));
              std::copy_n(w_vals.data() + static_cast<size_t>(seg.row_offset) * static_cast<size_t>(cn),
                          static_cast<size_t>(seg.rows) * static_cast<size_t>(cn),
                          vals.data() + static_cast<size_t>(v.offset) * static_cast<size_t>(cn));
            }
          }
          return cn;
        }
      }
      std::vector<int32_t> c_ids;
      std::vector<float> c_vals;
      std::vector<int> slots;
      std::vector<int32_t> input;
      std::vector<size_t> batch_idx;
      std::vector<uint8_t> done(verified_.size(), 0);
      for (size_t first = 0; first < verified_.size(); ++first) {
        if (done[first]) continue;
        const int w = verified_[first].width;
        const int cap = verify_cap(w);
        slots.clear();
        input.clear();
        batch_idx.clear();
        for (size_t i = first; i < verified_.size(); ++i) {
          if (done[i] || verified_[i].width != w) continue;
          if (int(input.size()) + w > cap) break;
          done[i] = 1;
          batch_idx.push_back(i);
          const auto &s = verified_[i];
          slots.push_back(s.slot);
          input.insert(input.end(), tokens_.begin() + s.offset, tokens_.begin() + s.offset + s.rows);
          input.insert(input.end(), w - s.rows, tokens_[s.offset]);
        }
        const int n = int(input.size());
        m_.verify_batch(slots, input.data(), w);
        const int ccn = m_.logits_cands(n, T, c_ids, c_vals);
        if (cn == 0) {
          cn = ccn;
          ids.resize(tokens_.size() * static_cast<size_t>(cn));
          vals.resize(ids.size());
        }
        for (size_t bi = 0; bi < batch_idx.size(); ++bi) {
          const auto &s = verified_[batch_idx[bi]];
          const size_t start = bi * static_cast<size_t>(w) * static_cast<size_t>(cn);
          std::copy_n(c_ids.data() + start, static_cast<size_t>(s.rows) * static_cast<size_t>(cn),
                      ids.data() + static_cast<size_t>(s.offset) * static_cast<size_t>(cn));
          std::copy_n(c_vals.data() + start, static_cast<size_t>(s.rows) * static_cast<size_t>(cn),
                      vals.data() + static_cast<size_t>(s.offset) * static_cast<size_t>(cn));
        }
      }
      return cn;
    } else {
      (void)T;
      (void)ids;
      (void)vals;
      return 0;
    }
  }

  // Exact lossless Leviathan/Chen stochastic speculative verification for a single
  // verified segment (chain or R=1..64 tree) using full target logits.
  TreeRejectionResult verify_rejection(const SpecSeg &seg, const float *draft_probs,
                                       const SamplingConfig &cfg, uint64_t base_pos) {
    verify({seg});
    std::vector<float> target_logits;
    logits(seg.rows, target_logits);
    return verify_tree_rejection(seg.tokens, seg.parent, seg.rows, target_logits.data(), draft_probs,
                                 static_cast<int>(m_.config().vocab), cfg, base_pos);
  }

  // Exact lossless Leviathan/Chen stochastic speculative verification over compact
  // top-k candidate tiles (falls back to dense logits if M lacks logits_cands).
  TreeRejectionResult verify_rejection_cands(
      const SpecSeg &seg, int cand_t, const std::vector<std::vector<std::pair<int32_t, float>>> &draft_dists,
      const SamplingConfig &cfg, uint64_t base_pos) {
    verify({seg});
    if constexpr (kLogitsCands) {
      if (cand_t > 0) {
        std::vector<int32_t> c_ids;
        std::vector<float> c_vals;
        const int cn = logits_cands(seg.rows, cand_t, c_ids, c_vals);
        if (cn > 0) {
          return verify_tree_rejection_cands(seg.tokens, seg.parent, seg.rows, c_ids.data(), c_vals.data(), cn,
                                             draft_dists, cfg, base_pos);
        }
      }
    }
    const int vocab = static_cast<int>(m_.config().vocab);
    std::vector<float> target_logits;
    logits(seg.rows, target_logits);
    std::vector<float> dense_q(static_cast<size_t>(seg.rows) * static_cast<size_t>(vocab), 0.f);
    for (int r = 0; r < seg.rows && r < static_cast<int>(draft_dists.size()); ++r) {
      for (const auto &[id, pr] : draft_dists[static_cast<size_t>(r)]) {
        if (id >= 0 && id < vocab) dense_q[static_cast<size_t>(r) * static_cast<size_t>(vocab) + id] = pr;
      }
    }
    return verify_tree_rejection(seg.tokens, seg.parent, seg.rows, target_logits.data(), dense_q.data(), vocab, cfg,
                                 base_pos);
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) {
    if (a.empty() || a.size() != verified_.size()) throw std::invalid_argument("DSpark accept batch mismatch");
    std::vector<int> slots, selected;
    std::vector<int32_t> anchors;
    std::vector<std::vector<int32_t>> result(a.size());
    int count = 0, offered = 0, kept = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto &s = verified_[i];
      const auto &p = a[i];
      if (!p.next || p.n < 1 || p.n > s.rows) throw std::invalid_argument("DSpark invalid accepted prefix");
      if (s.native_tree) {
        if constexpr (kTreeNative) {
          std::vector<int> default_path;
          const int *path = p.path;
          if (!path) {
            default_path.resize(static_cast<size_t>(p.n));
            std::iota(default_path.begin(), default_path.end(), 0);
            path = default_path.data();
          }
          if (path[0] != 0) throw std::invalid_argument("DSpark invalid native tree root path");
          for (int j = 1; j < p.n; ++j) {
            if (path[j] <= path[j - 1] || path[j] >= s.rows ||
                s.native_mask.parent[path[j]] != path[j - 1])
              throw std::invalid_argument("DSpark invalid native tree path");
          }
          m_.accept_tree_path(s.slot, path, p.n);
          if (s.rows > 1) observe_slot_tree_accept(slots_[s.slot], s.native_mask, path, p.n);
        }
      } else {
        const int chain = s.branch >= 0 ? s.rows - (s.branch2 >= 0 ? 2 : 1) : s.rows;
        int leaf = 0;
        if (s.branch >= 0 && p.path) {
          const int last = p.path[p.n - 1];
          if (last == chain) leaf = 1;
          else if (s.branch2 >= 0 && last == chain + 1) leaf = 2;
        }
        if (s.branch >= 0) {
          const int expected = leaf == 1 ? s.branch + 2 : leaf == 2 ? s.branch2 + 2 : 0;
          if ((leaf == 0 && p.n > chain) || (leaf > 0 && p.n != expected))
            throw std::invalid_argument("DSpark invalid accepted branch");
        }
        for (int j = 0; p.path && j < p.n - int(leaf > 0); ++j)
          if (p.path[j] != j) throw std::invalid_argument("DSpark invalid accepted path");
        if (s.branch >= 0) {
          if (s.branch2 >= 0) {
            if constexpr (kTree2) m_.accept_tree(s.slot, p.n, leaf);
          } else if constexpr (kTree1) {
            m_.accept_tree(s.slot, p.n, leaf == 1);
          }
        } else {
          discard(s.width - p.n, s.slot);
        }
        if (s.rows > 1) observe_slot_chain_accept(slots_[s.slot], chain - 1, p.n - 1, leaf > 0);
      }
      if (!slots_[s.slot].confidence.empty()) {
        offered += s.rows - 1;
        kept += p.n - 1;
      }
      if (opt_.lookup > 0 && depth(1) > 0) {
        auto &sl = slots_[s.slot];
        if (sl.history.empty() && s.offset < static_cast<int>(tokens_.size()))
          append_history(sl, &tokens_[static_cast<size_t>(s.offset)], 1);
        append_history(sl, p.next, p.n);
      }
      slots_[s.slot].requested = 0;
      slots_[s.slot].confidence.clear();
      slots_[s.slot].parents.clear();
      if (p.depth <= 0 || depth(1) <= 0) continue;  // finished, draftless, or the engine supplied lookup drafts
      selected.push_back(int(i));
      slots.push_back(s.slot);
      anchors.push_back(p.next[p.n - 1]);
      count = std::max(count, p.depth);
    }
    // Above eight streams, try a third proposal when at least three
    // quarters of the last batch survived. Explicit depths take priority.
    if (a.size() > 8 && offered) large_depth_ = 4 * kept >= 3 * offered ? 3 : 2;
    verified_.clear();
    if (!slots.empty()) {
      for (int sl : slots) sync_slot_sample_params(sl);
      if constexpr (kTreeBeamDraft && kTreeNative) {
        if (slots.size() == 1 && trees() && max_tree_nodes() > 1 && beam_draft_enabled()) {
          drain_async_predraft();
          const int i = selected[0];
          const int cap1 = std::min(a[i].depth, depth(1));
          result[i] = beam_proposals(slots_[slots[0]], slots[0], anchors[0], cap1);
          return result;
        }
      }
      // After a PP2 window step the engine shares its rows by the drafts' confidence, so an explicit depth does not cap them.
      const int max_d = pp2_window_ ? window_depth(int(slots.size())) : draft_cap(int(slots.size()));
      count = std::min(count, max_d);
      if (count <= 0) {
        drain_async_predraft();
        return result;
      }
      if constexpr (kAsyncDraft) {
        if (async_predraft_.active) {
          // A deeper pre-draft, or one with more streams, still serves every stream that it predicted.
          std::vector<size_t> at;
          bool hit = async_predraft_.depth >= count;
          for (size_t j = 0; hit && j < slots.size(); ++j) {
            const auto it = std::find(async_predraft_.slots.begin(), async_predraft_.slots.end(), slots[j]);
            const auto i = static_cast<size_t>(it - async_predraft_.slots.begin());
            hit = it != async_predraft_.slots.end() && async_predraft_.anchors[i] == anchors[j] &&
                  async_predraft_.positions[i] == m_.position(slots[j]);
            at.push_back(i);
          }
          auto pre = m_.take_draft_async(async_predraft_.slots, async_predraft_.depth);
          async_predraft_.active = false;
          if (hit && pre.size() == async_predraft_.slots.size()) {
            ++async_hits_;
            for (size_t j = 0; j < slots.size(); ++j) {
              const int i = selected[j];
              result[i] = proposals(slots_[slots[j]], std::move(pre[at[j]]), std::min(a[i].depth, count), int(slots.size()));
            }
            return result;
          }
          ++async_misses_;
        }
      }
      const auto td0 = std::chrono::steady_clock::now();
      auto rows = m_.draft_batch(slots, anchors, count);
      observe_draft_time(td0);
      for (size_t j = 0; j < slots.size(); ++j) {
        const int i = selected[j];
        result[i] = proposals(slots_[slots[j]], std::move(rows[j]), std::min(a[i].depth, count), int(slots.size()));
      }
    } else {
      drain_async_predraft();
    }
    return result;
  }

 private:
  // The model takes back at most max_width() rows in one call. A copied chain in a PP2 window step can be longer.
  void discard(int rows, int slot) {
    const int most = limit() > 0 ? max_width() : rows;
    for (; rows > most; rows -= most) m_.discard_suffix(most, slot);
    m_.discard_suffix(rows, slot);
  }

  int draft_cap(int sequences) const {
    return kVerifyWindow && sequences > 1 && varlen_het() && opt_.depths.empty() ? window_depth(sequences)
                                                                                 : depth(sequences);
  }

  // The one window of a PP2 half: each segment at its own rows, no masked tail (the engine pads a segment instead).
  BatchWindow pp2_window(const std::vector<SpecSeg> &segs) const {
    auto w = pack_batch_windows(segs, [this](int sl) { return m_.position(sl); }, int(slots_.size()), m_.capacity(),
                                m_.step_rows_cap(), false);
    if (w.size() != 1) throw std::invalid_argument("DSpark PP2 2-phase verify exceeds step_rows_cap");
    return std::move(w.front());
  }

  int adaptive_beam_depth(const Slot &s) const {
    if (s.pos_obs[0] < 8) return 0;
    const float p0 = DepthAcceptCalibrator::empirical_accept(0, s.pos_accept, s.pos_obs);
    const float p1 = DepthAcceptCalibrator::empirical_accept(1, s.pos_accept, s.pos_obs);
    if (p0 < 0.22f && p1 < 0.15f) return 2;
    if (s.pos_obs[2] >= 6) {
      const float p2 = DepthAcceptCalibrator::empirical_accept(2, s.pos_accept, s.pos_obs);
      const float p3 = DepthAcceptCalibrator::empirical_accept(3, s.pos_accept, s.pos_obs);
      if (p2 < 0.15f && p3 < 0.12f) return 3;
    }
    return 0;
  }

  void sync_slot_sample_params(int slot) const {
    if (slot < 0 || slot >= spark::markov_max_slots) return;
    const auto &s = slots_[slot];
    const float inv_t = s.sampling.temperature > 0.f ? (1.f / s.sampling.temperature) : 0.f;
    float drop_cut = 0.f;
    int max_bd = 0;
    int pass2_d = 0;
    if (inv_t == 0.f && trees() && opt_.depths.size() <= 1 && varlen_b1()) {
      if (opt_.cutoff > 0.f) drop_cut = std::max(opt_.cutoff, 0.08f);
      max_bd = adaptive_beam_depth(s);
      const int tree_cap = max_tree_nodes();
      if (max_bd == 0 && limit() >= DSpark::max_depth && tree_cap >= DSpark::max_depth + 2 && beam_draft_enabled()) {
        const int max_extra = std::min(DSpark::max_depth, tree_cap - 1 - DSpark::max_depth);
        const auto p2 = cost_model_.evaluate_pass2(s.pos_accept, s.pos_obs, s.pos_raw_prob, tree_cap, draft_ms_est_,
                                                   max_extra);
        // Keep a single Pass-2 GPU graph shape (max_extra) while DynaSpec trims verify rows dynamically.
        if (p2.enable) pass2_d = max_extra;
      }
    }
    spark::active_slot_sample_params()[static_cast<size_t>(slot)] = {
        s.sampling.seed, s.sample_pos, inv_t, opt_.cutoff, drop_cut, max_bd, pass2_d};
  }

  void drain_async_predraft() {
    if constexpr (kAsyncDraft) {
      if (async_predraft_.active) {
        (void)m_.take_draft_async(async_predraft_.slots, async_predraft_.depth);
        async_predraft_.active = false;
      }
    }
  }

  void maybe_launch_async_predraft(bool host) {
    if constexpr (kAsyncDraft) {
      if (host || verified_.empty() || (verified_.size() == 1 && trees() && kTreeBeamDraft && kTreeNative && beam_draft_enabled()))
        return;
      const int d = draft_cap(static_cast<int>(verified_.size()));
      if (d <= 0) return;
      // The engine sets the noise position of a sampled stream after this step, so its batch drafts later.
      if (verified_.size() > 1)
        for (const auto &v : verified_)
          if (slots_[v.slot].sampling.temperature > 0.f) return;
      std::vector<int> p_slots;
      std::vector<int32_t> p_anchors;
      std::vector<int64_t> p_pos;
      p_slots.reserve(verified_.size());
      p_anchors.reserve(verified_.size());
      p_pos.reserve(verified_.size());
      for (const auto &v : verified_) {
        const int8_t *par = (v.native_tree || v.branch >= 0) ? v.native_mask.parent : nullptr;
        const auto conts = predict_top2_continuations(tokens_.data() + v.offset, par, v.rows, picks_.data() + v.offset,
                                                      v.base_pos);
        if (conts.empty() || conts[0].next_pos + d >= m_.capacity()) return;
        if (opt_.lookup > 0 && verified_.size() == 1 && !slots_[v.slot].gram_head.empty()) {
          const auto &sl = slots_[v.slot];
          int32_t tail[16];
          int tlen = 0;
          const int hist_take = std::min<int>(static_cast<int>(sl.history.size()),
                                              std::max(0, 16 - static_cast<int>(conts[0].path.size())));
          const int hist_off = static_cast<int>(sl.history.size()) - hist_take;
          for (int i = 0; i < hist_take; ++i) tail[tlen++] = sl.history[static_cast<size_t>(hist_off + i)];
          for (size_t j = 1; j < conts[0].path.size() && tlen < 15; ++j)
            tail[tlen++] = tokens_[static_cast<size_t>(v.offset + conts[0].path[j])];
          if (tlen < 16) tail[tlen++] = conts[0].anchor;
          if (!lookup_suffix_continuation(sl, tail, tlen, 1).empty()) return;
        }
        p_slots.push_back(v.slot);
        p_anchors.push_back(conts[0].anchor);
        p_pos.push_back(conts[0].next_pos);
      }
      for (int sl : p_slots) sync_slot_sample_params(sl);
      m_.submit_draft_async(p_slots, p_anchors, p_pos, d);
      async_predraft_ = {true, std::move(p_slots), std::move(p_anchors), std::move(p_pos), d};
    } else {
      (void)host;
    }
  }
  void observe_step_time(int rows, std::chrono::steady_clock::time_point t0) {
    bool recorded = false;
    if constexpr (requires { m_.step_recorded(); }) recorded = m_.step_recorded();
    if (recorded) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Optional hook: mean unique routed experts per layer in the last step.
    if constexpr (requires { m_.step_unique_experts(); }) cost_model_.observe_unique(rows, m_.step_unique_experts());
    cost_model_.observe(rows, ms);
  }

  void observe_draft_time(std::chrono::steady_clock::time_point t0) {
    bool recorded = false;
    if constexpr (requires { m_.step_recorded(); }) recorded = m_.step_recorded();
    if (recorded) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!(ms > 0.0) || !std::isfinite(ms)) return;
    draft_ms_est_ = draft_ms_obs_ == 0 ? ms : draft_ms_est_ + (ms - draft_ms_est_) * 0.15;
    ++draft_ms_obs_;
  }

  static void observe_slot_depth(Slot &s, int j, float accepted_x, float raw_step_prob) {
    if (j < 0 || j >= Slot::kTrackedPos) return;
    constexpr float kPrior = DepthAcceptCalibrator::kPriorWeight;
    if (s.pos_accept[j] < 0.f) s.pos_accept[j] = DepthAcceptCalibrator::prior_accept(j);
    const float alpha = std::max(0.08f, 1.f / (kPrior + static_cast<float>(++s.pos_obs[j])));
    s.pos_accept[j] += (accepted_x - s.pos_accept[j]) * alpha;
    if (raw_step_prob > 0.f && std::isfinite(raw_step_prob)) {
      if (s.pos_raw_prob[j] < 0.f) s.pos_raw_prob[j] = DepthAcceptCalibrator::prior_raw_prob(j);
      const float rp = std::clamp(raw_step_prob, 1e-4f, 0.995f);
      s.pos_raw_prob[j] += (rp - s.pos_raw_prob[j]) * alpha;
    }
  }

  static void observe_slot_chain_accept(Slot &s, int drafted, int accepted, bool ended_on_leaf) {
    for (int j = 0; j < accepted && j < Slot::kTrackedPos; ++j) {
      const float rp = j < static_cast<int>(s.confidence.size()) ? s.confidence[static_cast<size_t>(j)] : -1.f;
      observe_slot_depth(s, j, 1.f, rp);
    }
    if (!ended_on_leaf && accepted < drafted && accepted < Slot::kTrackedPos) {
      const float rp =
          accepted < static_cast<int>(s.confidence.size()) ? s.confidence[static_cast<size_t>(accepted)] : -1.f;
      observe_slot_depth(s, accepted, 0.f, rp);
    }
  }

  static void observe_slot_tree_accept(Slot &s, const NativeTreeMask &mask, const int *path, int n) {
    for (int j = 0; j + 1 < n && j < Slot::kTrackedPos; ++j) {
      const int node = path[j + 1];
      const float rp =
          (node > 0 && node - 1 < static_cast<int>(s.confidence.size())) ? s.confidence[static_cast<size_t>(node - 1)]
                                                                         : -1.f;
      observe_slot_depth(s, j, 1.f, rp);
    }
    const int last = path[n - 1];
    bool has_child = false;
    float best_child_sp = -1.f;
    for (int c = last + 1; c < mask.rows; ++c) {
      if (mask.parent[c] != last) continue;
      has_child = true;
      if (c - 1 < static_cast<int>(s.confidence.size()))
        best_child_sp = std::max(best_child_sp, s.confidence[static_cast<size_t>(c - 1)]);
    }
    if (has_child && n - 1 < Slot::kTrackedPos) observe_slot_depth(s, n - 1, 0.f, best_child_sp);
  }

  int gram_len() const { return std::clamp(opt_.lookup, 1, 4); }

  static uint32_t gram_hash(const int32_t *p, int len) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < len; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      h *= 0xbf58476d1ce4e5b9ull;
    }
    return static_cast<uint32_t>((h ^ (h >> 32)) & static_cast<uint64_t>(Slot::kGramMask));
  }

  void append_history(Slot &s, const int32_t *toks, int n) {
    if (opt_.lookup <= 0 || depth(1) <= 0 || !toks || n <= 0) return;
    if (s.gram_head.empty()) s.gram_head.assign(Slot::kGramTable, -1);
    const int gl = gram_len();
    for (int i = 0; i < n; ++i) {
      const int idx = static_cast<int>(s.history.size());
      s.history.push_back(toks[i]);
      s.gram_prev.push_back(-1);
      if (idx + 1 >= gl) {
        const uint32_t h = gram_hash(s.history.data() + idx + 1 - gl, gl);
        s.gram_prev[static_cast<size_t>(idx)] = s.gram_head[h];
        s.gram_head[h] = idx;
      }
    }
    if (static_cast<int>(s.history.size()) > Slot::kHistCap + 4096) {
      const int drop = static_cast<int>(s.history.size()) - Slot::kHistCap;
      s.history.erase(s.history.begin(), s.history.begin() + drop);
      s.gram_head.assign(Slot::kGramTable, -1);
      s.gram_prev.assign(s.history.size(), -1);
      for (int idx = gl - 1; idx < static_cast<int>(s.history.size()); ++idx) {
        const uint32_t h = gram_hash(s.history.data() + idx + 1 - gl, gl);
        s.gram_prev[static_cast<size_t>(idx)] = s.gram_head[h];
        s.gram_head[h] = idx;
      }
    }
  }

  std::vector<int32_t> lookup_suffix_continuation(const Slot &s, const int32_t *tail, int tail_len,
                                                  int max_ext) const {
    std::vector<int32_t> out;
    if (opt_.lookup <= 0 || s.gram_head.empty() || !tail || tail_len < opt_.lookup || max_ext <= 0) return out;
    const int hsz = static_cast<int>(s.history.size());
    if (hsz <= opt_.lookup) return out;
    const int gl = gram_len();
    const uint32_t h = gram_hash(tail + tail_len - gl, gl);
    int best_pos = -1, best_len = opt_.lookup - 1;
    int hops = 0;
    for (int pos = s.gram_head[h]; pos >= opt_.lookup - 1 && hops < 24; pos = s.gram_prev[static_cast<size_t>(pos)], ++hops) {
      if (pos + 1 >= hsz) continue;
      int mlen = 0;
      const int lim = std::min(tail_len, pos + 1);
      while (mlen < lim && s.history[static_cast<size_t>(pos - mlen)] == tail[tail_len - 1 - mlen]) ++mlen;
      if (mlen > best_len) {
        best_len = mlen;
        best_pos = pos;
        if (mlen == tail_len) break;
      }
    }
    if (best_pos < 0) return out;
    const int take = std::min(max_ext, hsz - (best_pos + 1));
    out.assign(s.history.begin() + best_pos + 1, s.history.begin() + best_pos + 1 + take);
    return out;
  }

  static int snap_beam_bucket(int want, int avail) {
    if (avail <= 2) return std::max(1, avail);
    constexpr int kBeamBuckets[] = {2, 4, 6, 8, 12, 16, 24, 32};
    for (int b : kBeamBuckets)
      if (b >= want) return std::min(b, avail);
    return avail;
  }

  // Losslessly fuse prompt/generation suffix matches into a greedy MarkovBeamTree:
  // (1) grafts or boosts any matching root suffix branch, and
  // (2) extends Beam-0's depth-5 or depth-10 leaf (up to depth 31) when the predicted
  //     leaf tail matches earlier context, preserving <= budget nodes (<= 32) and exact
  //     NativeTreeMask causal invariants.
  void fuse_suffix_into_beam_tree(const Slot &s, int slot, int32_t anchor, int budget,
                                  spark::MarkovBeamTree &tree) const {
    if (opt_.lookup <= 0 || s.gram_head.empty() || tree.count < 1 || budget < 2) return;
    const int cap = std::min(budget, spark::markov_tree_max_nodes);
    const int max_depth_cap = static_cast<int>(
        std::min<int64_t>(spark::markov_tree_max_nodes - 1, std::max<int64_t>(0, m_.capacity() - m_.position(slot) - 1)));
    if (max_depth_cap < 2) return;

    std::vector<spark::MarkovBeamCand> pool;
    pool.reserve(80);
    std::vector<int8_t> sib_cnt(static_cast<size_t>(tree.count), 0);
    std::vector<int8_t> depth_of(static_cast<size_t>(tree.count), 0);
    pool.push_back({anchor, -1, 0, 0, 1.f, 1.f, 0.f});
    for (int r = 1; r < tree.count; ++r) {
      const int p = std::clamp(static_cast<int>(tree.parent[r]), 0, r - 1);
      depth_of[static_cast<size_t>(r)] = static_cast<int8_t>(depth_of[static_cast<size_t>(p)] + 1);
      pool.push_back({tree.ids[r], static_cast<int16_t>(p), depth_of[static_cast<size_t>(r)],
                      sib_cnt[static_cast<size_t>(p)]++, tree.step_prob[r], tree.cum_prob[r], 0.f});
    }

    auto find_child = [&](int parent_idx, int32_t tok) -> int {
      for (int i = 1; i < static_cast<int>(pool.size()); ++i)
        if (pool[static_cast<size_t>(i)].parent == parent_idx && pool[static_cast<size_t>(i)].token == tok) return i;
      return -1;
    };
    auto append_chain = [&](int start_node, const std::vector<int32_t> &ext, float base_cp) {
      int cur = start_node;
      int cur_d = static_cast<int>(pool[static_cast<size_t>(cur)].depth);
      float cur_cp = base_cp;
      for (int32_t tok : ext) {
        if (cur_d >= max_depth_cap || static_cast<int>(pool.size()) >= spark::markov_beam_max_cand_2pass) break;
        const int existing = find_child(cur, tok);
        if (existing >= 0) {
          cur_cp = std::max(cur_cp * 0.82f, pool[static_cast<size_t>(existing)].cum_prob);
          pool[static_cast<size_t>(existing)].cum_prob = cur_cp;
          cur = existing;
          ++cur_d;
          continue;
        }
        const int ni = static_cast<int>(pool.size());
        cur_cp *= 0.82f;
        const int8_t sr = sib_cnt[static_cast<size_t>(cur)]++;
        pool.push_back({tok, static_cast<int16_t>(cur), static_cast<int8_t>(cur_d + 1), sr, 0.82f, cur_cp, 0.f});
        sib_cnt.push_back(0);
        cur = ni;
        ++cur_d;
      }
    };

    const bool has_anchor_at_end = !s.history.empty() && s.history.back() == anchor;
    // 1. Root suffix match (extends matching main path or grafts high-yield suffix branch).
    {
      int32_t tail[16];
      int tlen = 0;
      const int take = std::min<int>(static_cast<int>(s.history.size()), has_anchor_at_end ? 16 : 15);
      const int off = static_cast<int>(s.history.size()) - take;
      for (int i = 0; i < take; ++i) tail[tlen++] = s.history[static_cast<size_t>(off + i)];
      if (!has_anchor_at_end && tlen < 16) tail[tlen++] = anchor;
      const auto ext = lookup_suffix_continuation(s, tail, tlen, std::min(20, max_depth_cap));
      if (!ext.empty()) append_chain(0, ext, 1.f);
    }

    // 2. Beam-0 main-chain leaf extension past depth 5/10 (up to max_depth_cap <= 31).
    {
      int cur = 0;
      int32_t main_toks[spark::markov_tree_max_nodes];
      int main_len = 0;
      while (main_len < spark::markov_tree_max_nodes) {
        int next = -1;
        for (int i = 1; i < static_cast<int>(pool.size()); ++i) {
          if (pool[static_cast<size_t>(i)].parent == cur && pool[static_cast<size_t>(i)].sib_rank == 0) {
            next = i;
            break;
          }
        }
        if (next < 0) break;
        main_toks[main_len++] = pool[static_cast<size_t>(next)].token;
        cur = next;
      }
      if (main_len >= 1 && main_len < max_depth_cap) {
        int32_t tail[16];
        int tlen = 0;
        const int keep_hist = std::max(0, 16 - main_len - (has_anchor_at_end ? 0 : 1));
        const int take = std::min<int>(static_cast<int>(s.history.size()), keep_hist);
        const int off = static_cast<int>(s.history.size()) - take;
        for (int i = 0; i < take; ++i) tail[tlen++] = s.history[static_cast<size_t>(off + i)];
        if (!has_anchor_at_end && tlen < 16) tail[tlen++] = anchor;
        for (int i = 0; i < main_len && tlen < 16; ++i) tail[tlen++] = main_toks[i];
        const auto ext = lookup_suffix_continuation(s, tail, tlen, std::min(20, max_depth_cap - main_len));
        if (!ext.empty()) append_chain(cur, ext, std::max(pool[static_cast<size_t>(cur)].cum_prob, 0.25f));
      }
    }

    if (static_cast<int>(pool.size()) > tree.count) {
      spark::build_markov_beam_tree(pool.data(), static_cast<int>(pool.size()), anchor, cap, tree, false);
    }
  }

  std::vector<int32_t> beam_proposals(Slot &s, int slot, int32_t anchor, int count) {
    s.requested = count;
    if constexpr (kTreeBeamDraft && kTreeNative) {
      const int budget = max_tree_nodes();
      const auto td0 = std::chrono::steady_clock::now();
      auto raw_tree = m_.draft_beam_tree(slot, anchor, count, budget);
      observe_draft_time(td0);
      const bool preserve_order = s.sampling.temperature > 0.f;
      if (opt_.lookup > 0 && !preserve_order)
        fuse_suffix_into_beam_tree(s, slot, anchor, budget, raw_tree);
      const bool dynaspec = varlen_b1() && cost_model_.calibrated() && opt_.depths.size() <= 1 && trees();
      const bool may_trim = raw_tree.count > budget || dynaspec;
      s.parents.clear();
      s.confidence.clear();
      std::vector<int32_t> out;
      if (may_trim) {
        EcoSpecTree eco{};
        rerank_beam_tree_ecospec(raw_tree, budget, cost_model_, eco, preserve_order,
                                 s.pos_accept, s.pos_obs, s.pos_raw_prob);
        int keep = eco.count;
        if (keep > 1 && dynaspec) {
          const int opt_r = cost_model_.pick_tree_nodes(eco.parent, eco.step_prob, keep,
                                                        s.pos_accept, s.pos_obs, s.pos_raw_prob,
                                                        draft_ms_est_, /*snap_canonical=*/true);
          keep = snap_beam_bucket(opt_r, keep);
        }
        if (keep > 1) {
          s.parents.reserve(static_cast<size_t>(keep));
          s.confidence.reserve(static_cast<size_t>(keep - 1));
          out.reserve(static_cast<size_t>(keep - 1));
          for (int r = 0; r < keep; ++r) s.parents.push_back(static_cast<int>(eco.parent[r]));
          for (int r = 1; r < keep; ++r) {
            out.push_back(eco.ids[r]);
            s.confidence.push_back(eco.step_prob[r]);
          }
          last_tree_mask_ = NativeTreeMask::from_parents(s.parents.data(), keep);
        }
        return out;
      }
      const int keep = raw_tree.count;
      if (keep > 1) {
        s.parents.reserve(static_cast<size_t>(keep));
        s.confidence.reserve(static_cast<size_t>(keep - 1));
        out.reserve(static_cast<size_t>(keep - 1));
        for (int r = 0; r < keep; ++r) s.parents.push_back(static_cast<int>(raw_tree.parent[r]));
        for (int r = 1; r < keep; ++r) {
          out.push_back(raw_tree.ids[r]);
          s.confidence.push_back(raw_tree.step_prob[r]);
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parents.data(), keep);
      }
      return out;
    } else {
      (void)slot;
      (void)anchor;
      return {};
    }
  }

  std::vector<int32_t> proposals(Slot &s, DraftRow row, int count, int sequences) {
    s.requested = count;
    count = std::min(count, int(row.ids.size()));
    for (int j = 0; j < count && j < int(row.confidence.size()); ++j)
      if (opt_.cutoff > 0 && !(row.confidence[j] >= opt_.cutoff)) count = j;
    if (sequences == 1 && varlen_b1() && cost_model_.calibrated() && opt_.depths.empty() &&
        !row.confidence.empty() && count > 0) {
      const int opt_d = cost_model_.pick_chain_depth(row.confidence.data(),
                                                     std::min(count, static_cast<int>(row.confidence.size())));
      count = std::min(count, opt_d);
    }
    row.ids.resize(count);
    if (row.confidence.size() > row.ids.size()) row.confidence.resize(count);
    s.confidence = std::move(row.confidence);
    // Put siblings last so every truncated prefix remains a valid chain or smaller tree.
    const int leaves = sequences == 1 ? std::min(tree_leaves(), max_width() - (count + 1)) : 0;
    if (leaves > 0) {
      const double du = std::max(0.0, cost_model_.unique_experts(count + 2) - cost_model_.unique_experts(count + 1));
      const double c1 = cost_model_.c1() > 1e-6 ? cost_model_.c1() : 0.40;
      const double cu = cost_model_.cu() > 1e-6 ? cost_model_.cu() : 0.05;
      auto chosen = select_expected_gain_forks(row.ids, row.alternate, s.confidence, leaves, nullptr, (cu * du) / c1);
      const int found = static_cast<int>(chosen.size());
      // Put the deeper fork first so legacy TreeMask keeps the trailing segment inside row_shape 16.
      if (found == 2 && chosen[0] < chosen[1]) std::swap(chosen[0], chosen[1]);
      if (found > 0) {
        for (int i = 0; i <= count; ++i) s.parents.push_back(i - 1);
        for (int k = 0; k < found; ++k) {
          s.parents.push_back(chosen[k]);
          row.ids.push_back(row.alternate[chosen[k]]);
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parents.data(), static_cast<int>(s.parents.size()));
      }
    }
    return std::move(row.ids);
  }

  int verify_cap(int width) const {
    if constexpr (requires { m_.verify_rows_cap(width); }) return m_.verify_rows_cap(width);
    return m_.step_rows_cap();
  }

  void run_windows(bool host) {
    if constexpr (kVerifyWindow) {
      window_mode_ = true;
      const size_t vocab = m_.config().vocab;
      single_ = last_windows_.size() == 1;
      picks_.resize(tokens_.size());
      logits_.clear();
      if (!single_ && host) logits_.resize(tokens_.size() * vocab);
      std::vector<float> logits;
      for (const auto &win : last_windows_) {
        if constexpr (requires { m_.preview_verify(0, 0.f, std::vector<int>{}, 1); }) {
          if (depth(1) > 0 && single_ && !host && win.segments.size() > 1 && !win.has_masked_tail() && win.is_uniform()) {
            std::vector<int> lengths;
            int requested = 0;
            for (const auto &s : verified_) {
              lengths.push_back(s.rows);
              requested = std::max(requested, slots_[s.slot].requested);
            }
            const int policy = depth(static_cast<int>(win.segments.size()));
            const int next = std::min(requested, policy);
            m_.preview_verify(next, opt_.cutoff, std::move(lengths), opt_.lookup ? policy + 1 : next + 1);
          }
        }
        const auto t0 = std::chrono::steady_clock::now();
        m_.verify_window(win);
        observe_step_time(win.bucket_rows, t0);
        const auto ids = m_.tokens(win.active_rows);
        if (!logits_.empty()) m_.logits(win.active_rows, logits);
        for (const auto &seg : win.segments) {
          const auto &v = verified_[static_cast<size_t>(seg.seg_index)];
          std::copy_n(ids.data() + seg.row_offset, seg.rows, picks_.data() + v.offset);
          if (!logits_.empty())
            std::copy_n(logits.data() + static_cast<size_t>(seg.row_offset) * vocab,
                        static_cast<size_t>(seg.rows) * vocab,
                        logits_.data() + static_cast<size_t>(v.offset) * vocab);
        }
      }
    }
  }

  void run(bool host) {
    window_mode_ = false;
    const size_t vocab = m_.config().vocab;
    const int width = verified_.front().width;
    single_ = int(verified_.size()) * width <= verify_cap(width) &&
              std::all_of(verified_.begin(), verified_.end(), [&](const auto &s) { return s.width == width; });
    picks_.resize(tokens_.size());
    logits_.clear();
    if (!single_ && host) logits_.resize(tokens_.size() * vocab);
    std::vector<float> logits;
    std::vector<int> slots;
    std::vector<int32_t> input;
    std::vector<size_t> batch_idx;
    std::vector<uint8_t> done(verified_.size(), 0);
    for (size_t first = 0; first < verified_.size(); ++first) {
      if (done[first]) continue;
      const int w = verified_[first].width;
      const int cap = verify_cap(w);
      if (cap < w) throw std::invalid_argument("DSpark verify exceeds row cap");
      slots.clear();
      input.clear();
      batch_idx.clear();
      for (size_t i = first; i < verified_.size(); ++i) {
        if (done[i] || verified_[i].width != w) continue;
        if (int(input.size()) + w > cap) break;
        done[i] = 1;
        batch_idx.push_back(i);
        const auto &s = verified_[i];
        slots.push_back(s.slot);
        input.insert(input.end(), tokens_.begin() + s.offset, tokens_.begin() + s.offset + s.rows);
        input.insert(input.end(), w - s.rows, tokens_[s.offset]);
      }
      const int n = int(input.size());
      if constexpr (requires { m_.preview_verify(0, 0.f, std::vector<int>{}, 1); }) {
        if (depth(1) > 0 && single_ && !host && slots.size() > 1) {
          std::vector<int> lengths;
          int requested = 0;
          for (const auto &s : verified_) {
            lengths.push_back(s.rows);
            requested = std::max(requested, slots_[s.slot].requested);
          }
          // The engine may cap depth below the model's policy. Follow
          // its last request. Lookup can still force a wider graph.
          const int policy = depth(int(slots.size()));
          const int next = std::min(requested, policy);
          m_.preview_verify(next, opt_.cutoff, std::move(lengths), opt_.lookup ? policy + 1 : next + 1);
        }
      }
      const auto t0 = std::chrono::steady_clock::now();
      m_.verify_batch(slots, input.data(), w);
      observe_step_time(n, t0);
      const auto ids = m_.tokens(n);
      if (!logits_.empty()) m_.logits(n, logits);
      for (size_t bi = 0; bi < batch_idx.size(); ++bi) {
        const auto &s = verified_[batch_idx[bi]];
        const auto start = bi * static_cast<size_t>(w);
        std::copy_n(ids.data() + start, s.rows, picks_.data() + s.offset);
        if (!logits_.empty())
          std::copy_n(logits.data() + start * vocab, static_cast<size_t>(s.rows) * vocab,
                      logits_.data() + static_cast<size_t>(s.offset) * vocab);
      }
    }
  }

  M &m_;
  DSparkOptions opt_;
  std::vector<Slot> slots_;
  bool varlen_env_ = false;
  int last_ = 0, large_depth_ = 2;
  std::vector<Segment> verified_;
  std::vector<BatchWindow> last_windows_;
  std::vector<int32_t> tokens_, picks_;
  std::vector<float> logits_;
  bool single_ = false;
  bool window_mode_ = false;
  bool pp2_window_ = false;  // the last verify was a PP2 window step
  double draft_ms_est_ = 0.0;
  int draft_ms_obs_ = 0;
  NativeTreeMask last_tree_mask_{};
  DraftCostNNLS cost_model_{};
  AsyncPreDraft async_predraft_{};
  uint64_t async_hits_ = 0;
  uint64_t async_misses_ = 0;
};

}  // namespace xenithium::arch::deepseek41
