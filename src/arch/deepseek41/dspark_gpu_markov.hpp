// Replicate W1 to read the anchor locally. Quantize W2 to L2-resident
// per-row INT8 (8.27 MB per TP4 card) so dependent Markov steps hit L2.
// Only the two winning keys cross the wire at each Markov step.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "dspark_weights.hpp"
#include "step_graph.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "../../kernels/comm/mailbox_esimd.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

inline constexpr int markov_width = 256;
inline constexpr int markov_groups = 64;
inline constexpr int markov_prefilter_min = 16;  // 16 tiles x 16 = 256 tokens/card floor
inline constexpr int markov_prefilter_max = 64;  // 64 tiles x 16 = 1,024 tokens per TP4 card

// Resolve XEN_DSPARK_MARKOV_TOPK to a tile budget (0 = full vocab).
// Any enabled value keeps the 64-tile budget (1,024 tokens/card, >= 16-tile floor)
// so small settings (16/32) do not prune conditional bigram winners before W1 @ W2^T.
inline constexpr int markov_prefilter_tiles_from_env(int topk_env) {
  return topk_env > 0 ? markov_prefilter_max : 0;
}

inline constexpr int markov_prefilter_clamp(int requested, int total_tiles) {
  if (requested <= 0 || total_tiles <= 0) return 0;
  const int hi = total_tiles < markov_prefilter_max ? total_tiles : markov_prefilter_max;
  const int lo = total_tiles < markov_prefilter_min ? total_tiles : markov_prefilter_min;
  return requested < lo ? lo : (requested > hi ? hi : requested);
}

// Resolve per-card DSpark 2-bit LM-head screen tile budget from Head's screen config.
// On EP2 (8 shards of 16,160 cols), each card screens T in [8, 32] tiles so Socket 1 merges
// 2*T in [16, 64] tiles (4,096 global tokens at default T=32).
// On TP4 (4 shards of 32,320 cols), each card screens up to 64 tiles (4,096 global tokens),
// matching TP8 Head's margin and XEN_DSPARK_MARKOV_TOPK=64 without pruning bigram winners.
inline constexpr int dspark_lm_screen_tiles(int head_tiles_per_part, int head_shards,
                                            int markov_topk_tiles, bool ep2_mode) {
  (void)head_shards;
  if (head_tiles_per_part <= 0) return 0;
  if (ep2_mode) {
    const int lo = markov_prefilter_min / 2;
    const int hi = markov_prefilter_max / 2;
    return head_tiles_per_part < lo ? lo : (head_tiles_per_part > hi ? hi : head_tiles_per_part);
  }
  const int scaled = head_tiles_per_part * 2;
  const int want = scaled > markov_topk_tiles ? scaled : markov_topk_tiles;
  return want < markov_prefilter_min ? markov_prefilter_min
                                     : (want > markov_prefilter_max ? markov_prefilter_max : want);
}

// Rows of one draft launch: 16 streams at depth 3. With the 16 anchors they fill a 64-row verify step.
inline constexpr int dspark_draft_rows = 48;

// Maximum DSpark row count where 2-bit lm2 screen + dense_gemm_tiles beats full dense_gemm.
// On EP2, screening also cuts cross-socket PCIe logits transfers by ~30x so all rows <= max_rows win.
// On BF16 lm_head, 2-bit screen + rescore beats full BF16 GEMM through max_rows (dspark_draft_rows).
// On TP4 INT8 lm_head, rescoring 64 tiles/row beats full INT8 GEMM for rows <= 16.
inline constexpr int dspark_lm_screen_max_rows(bool is_bf16, bool ep2_mode, int max_rows) {
  if (ep2_mode || is_bf16) return max_rows;
  return max_rows < 16 ? max_rows : 16;
}

// Host twin of TP8 -> TP4 DenseKind::i2 shard merge for DSpark LM-head screening:
// merges two adjacent [k/128][n0/16][512] code shards and [k/128][n0] scale shards
// into one [k/128][(2*n0)/16][512] code shard and [k/128][2*n0] scale shard.
inline void merge_lm_i2_shards_host(const uint8_t *codes0, const float *scales0,
                                    const uint8_t *codes1, const float *scales1, int n0, int k,
                                    std::vector<uint8_t> &out_codes, std::vector<float> &out_scales) {
  if (!codes0 || !scales0 || !codes1 || !scales1 || n0 <= 0 || n0 % 16 != 0 || k <= 0 || k % 128 != 0)
    throw std::invalid_argument("DSpark lm2 shard merge: invalid dimensions");
  const size_t groups = static_cast<size_t>(k / 128);
  const size_t code_group = static_cast<size_t>(n0) * 32u;  // (n0 / 16) tiles * 512 B
  const size_t scale_group = static_cast<size_t>(n0);
  out_codes.resize(2u * groups * code_group);
  out_scales.resize(2u * groups * scale_group);
  for (size_t g = 0; g < groups; ++g) {
    std::memcpy(out_codes.data() + (2u * g + 0u) * code_group, codes0 + g * code_group, code_group);
    std::memcpy(out_codes.data() + (2u * g + 1u) * code_group, codes1 + g * code_group, code_group);
    std::memcpy(out_scales.data() + (2u * g + 0u) * scale_group, scales0 + g * scale_group,
                scale_group * sizeof(float));
    std::memcpy(out_scales.data() + (2u * g + 1u) * scale_group, scales1 + g * scale_group,
                scale_group * sizeof(float));
  }
}

// Resolve effective lookup length from XEN_LOOKUP (already defaulted to opt_lookup when unset or empty)
// and CLI --lookup. Keeps 0 off (including bare mode), maps 1 to the active default (4 when opt is 0),
// and clamps 2..8.
inline int resolve_lookup_len(int env_lookup, int opt_lookup) {
  if (env_lookup <= 0) return 0;
  if (env_lookup == 1) return opt_lookup > 0 ? std::clamp(opt_lookup, 2, 8) : 4;
  return std::clamp(env_lookup, 2, 8);
}

// Startup StepGraph pre-warm planners shared between serve.cpp and host unit tests.
inline std::vector<int> prewarm_linear_rows(int draft_depth_b1, bool tree_on, int max_tree_nodes, int step_cap) {
  const int cap = step_cap < 1 ? 1 : step_cap;
  std::vector<int> rows;
  auto add = [&](int r) {
    if (r < 1 || r > cap) return;
    if (std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  };
  add(1);
  if (draft_depth_b1 <= 0) return rows;
  if (tree_on) {
    // DynaSpec R=2 and pure-chain REST/SAM verifications route through linear step() via verify_tree_mask.
    const int limit = std::min(cap, max_tree_nodes > 0 ? max_tree_nodes : (1 + draft_depth_b1));
    for (int r : {2, 4, 6, 8})
      if (r <= limit) add(r);
    return rows;
  }
  const int hi = std::min(cap, 1 + draft_depth_b1);
  for (int r = 2; r <= hi; ++r) add(r);
  return rows;
}

inline std::vector<int> prewarm_tree_rows(bool tree_on, int max_tree_nodes, int step_cap) {
  std::vector<int> rows;
  if (!tree_on) return rows;
  const int limit = std::min(step_cap, max_tree_nodes > 0 ? max_tree_nodes : NativeTreeMask::kMarkovTreeMax);
  for (int r : {4, 6, 8, 12, 16, 24, 32}) {
    if (r <= limit) rows.push_back(r);
  }
  if (limit >= 3 && std::find(rows.begin(), rows.end(), limit) == rows.end()) rows.push_back(limit);
  return rows;
}

inline std::vector<int64_t> prewarm_csa_bounds(int64_t capacity, bool resident, bool multi_bound_cache) {
  std::vector<int64_t> bounds;
  if (capacity < 64) return bounds;
  auto add = [&](int64_t b) {
    const int64_t clamped = std::min(b, capacity);
    if (clamped >= 64 && std::find(bounds.begin(), bounds.end(), clamped) == bounds.end()) bounds.push_back(clamped);
  };
  if (multi_bound_cache) {
    add(1024);
    if (capacity > 1024) add(4096);
    if (resident && capacity >= 16384) add(16384);
    return bounds;
  }
  // Single-bound-per-bucket StepGraph cache: warm 4096 (activators of csa_index scored=true and 2K decode)
  // without evicting itself across multiple bounds.
  if (capacity >= 4096) add(4096);
  else add(1024);
  return bounds;
}

inline int64_t prewarm_prompt_len_for_bound(int64_t bound, int max_rows, int64_t capacity) {
  const int rows = max_rows < 1 ? 1 : max_rows;
  if (capacity <= rows) return 0;
  int64_t pos0 = 32;
  if (bound > 1024) {
    // Smallest pos0 whose StepGraphKey::make(..., pos0 + r, capacity) hits `bound` for all r >= 1.
    int64_t prev = 1024;
    while (prev * 2 < bound) prev *= 2;
    pos0 = prev + 1;
  }
  const int64_t max_pos0 = capacity - rows;
  if (pos0 > max_pos0) pos0 = max_pos0;
  return pos0 < 1 ? 1 : pos0;
}

inline NativeTreeMask prewarm_tree_mask(int rows) {
  if (rows < 1 || rows > NativeTreeMask::kMaxNodes)
    throw std::invalid_argument("DSpark prewarm_tree_mask: invalid rows");
  int8_t par[NativeTreeMask::kMaxNodes]{};
  par[0] = -1;
  if (rows >= 2) par[1] = 0;
  if (rows >= 3) par[2] = 0;  // branch at root so mask.is_chain() == false -> native_tree StepGraph bucket
  for (int i = 3; i < rows; ++i) par[i] = static_cast<int8_t>(i - 1);
  return NativeTreeMask::from_parents(par, rows);
}

// Token zero must also avoid the 0xffffffff empty mailbox word.
inline uint64_t markov_key(float score, uint32_t id) {
  return kernels::i2_head_pick_key(score, id) - 1;
}

inline uint32_t markov_order_f32(float score) {
  uint32_t bits = std::bit_cast<uint32_t>(score);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;
  if (bits == 0x80000000u) bits = 0u;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline float markov_score_from_order(uint32_t ord) {
  if (ord == 0u) return -std::numeric_limits<float>::infinity();
  const uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
  return std::bit_cast<float>(bits);
}

inline uint64_t markov_mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Uniform draw in (0, 1) matching xenithium::util::gumbel for coupled / stochastic drafts.
inline float markov_gumbel_u(uint64_t seed, uint64_t pos, uint32_t token) {
  const uint64_t h = markov_mix64(seed ^ markov_mix64(pos * 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(token)));
  return (static_cast<float>(static_cast<uint32_t>(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

inline float markov_gumbel_host(uint64_t seed, uint64_t pos, uint32_t token) {
  return -std::log(-std::log(markov_gumbel_u(seed, pos, token)));
}

struct MarkovSampleParams {
  uint64_t seed = 0;
  uint64_t pos = 0;
  float inv_temp = 0.f;        // 0 => bit-exact greedy
  float conf_cutoff = 0.f;     // > 0 => GPU confidence early-exit floor
  float beam0_drop_cut = 0.f;  // > 0 => greedy Beam-0 sharp-drop early-exit floor at depths 1..2
  int32_t max_beam_depth = 0;  // > 0 => cap Markov beam expansion depth (1..DSpark::max_depth)
  int32_t pass2_depth = 0;     // > 0 => calibrated 2-pass iterative DSpark extra depth (1..DSpark::max_depth)
};

// Return true when greedy Beam-0 step_prob collapses at depth 1 (r == 0) or
// drops sharply at depth 2 (r == 1) so expanding depths 3..5 would waste GPU work.
inline bool markov_beam0_sharp_drop(int r, float p_cur, float p_prev, float drop_cut) {
  if (!(drop_cut > 0.f)) return false;
  if (r == 0) return !(p_cur >= drop_cut);
  if (r == 1) {
    const float abs_cut = drop_cut * 0.85f;
    if (!(p_cur >= abs_cut)) return true;
    const float cliff_cut = drop_cut * 1.6f;
    if (p_prev >= 0.40f && p_cur < cliff_cut && p_cur < p_prev * 0.22f) return true;
  }
  return false;
}

inline constexpr int markov_max_slots = 16;

// Per-slot sampling and confidence-exit parameters shared on the engine thread
// between StepAdapter::draft_sampling and DSparkGpu::submit.
inline std::array<MarkovSampleParams, markov_max_slots> &active_slot_sample_params() {
  thread_local std::array<MarkovSampleParams, markov_max_slots> params{};
  return params;
}

inline constexpr int markov_beam_width = 4;
inline constexpr int markov_beam_top = 4;
inline constexpr int markov_tree_max_nodes = 32;  // R <= 32 nodes (strictly inside NativeTreeMask::kMaxNodes = 64)
static_assert(markov_tree_max_nodes <= NativeTreeMask::kMaxNodes);
inline constexpr int markov_beam_max_cand =
    1 + markov_beam_top + (DSpark::max_depth - 1) * markov_beam_width * markov_beam_top;
inline constexpr int markov_beam_max_cand_2pass = 2 * markov_beam_max_cand;
inline constexpr float markov_pass2_cum_prob_min = 0.30f;
inline constexpr float markov_pass2_step_prob_min = 0.70f;

struct MarkovBeamCand {
  int32_t token = 0;
  int16_t parent = -1;
  int8_t depth = 0;
  int8_t sib_rank = 0;  // Plackett-Luce / Gumbel-Top-K draw order under parent (0..3)
  float step_prob = 1.f;
  float cum_prob = 1.f;
  float logit = 0.f;
};

struct MarkovBeamState {
  int32_t prev_tok[markov_beam_width]{};
  int16_t prev_cand[markov_beam_width]{};
  int active_beams = 1;
  int cand_count = 0;
  int stopped_depth = 0;
  float beam_cum_prob[markov_beam_width]{1.f, 0.f, 0.f, 0.f};
  float main_margin[DSpark::max_depth]{};
  MarkovBeamCand cands[markov_beam_max_cand]{};
};

struct MarkovBeamTree {
  int count = 0;
  int32_t ids[markov_tree_max_nodes]{};
  int8_t parent[markov_tree_max_nodes]{};
  float step_prob[markov_tree_max_nodes]{};
  float cum_prob[markov_tree_max_nodes]{};
  NativeTreeMask mask{};
};

struct MarkovBeamLeaf {
  int idx = -1;
  int depth = 0;
  int32_t token = -1;
  float step_prob = 0.f;
  float cum_prob = 0.f;
};

// Locate the deepest greedy Beam-0 spine leaf (sib_rank == 0 from root) in a candidate pool.
inline MarkovBeamLeaf find_markov_beam0_leaf(const MarkovBeamCand *cands, int cand_count,
                                             int max_depth = DSpark::max_depth) {
  MarkovBeamLeaf leaf{};
  if (!cands || cand_count <= 1 || max_depth < 1) return leaf;
  const int n = cand_count < markov_beam_max_cand_2pass ? cand_count : markov_beam_max_cand_2pass;
  int cur = 0;
  for (int step = 0; step < max_depth; ++step) {
    int best = -1;
    float best_cp = -1.f;
    for (int i = cur + 1; i < n; ++i) {
      if (cands[i].parent == cur && cands[i].sib_rank == 0 && cands[i].cum_prob > 0.f &&
          (best < 0 || cands[i].cum_prob > best_cp)) {
        best = i;
        best_cp = cands[i].cum_prob;
      }
    }
    if (best < 0) break;
    cur = best;
    leaf.idx = cur;
    leaf.depth = static_cast<int>(cands[cur].depth);
    leaf.token = cands[cur].token;
    leaf.step_prob = cands[cur].step_prob;
    leaf.cum_prob = cands[cur].cum_prob;
  }
  return leaf;
}

// Confidence gate for launching Pass 2 anchored at Pass 1's depth-5 Beam-0 leaf.
inline bool markov_pass2_should_launch(const MarkovBeamLeaf &leaf, int pass1_depth, int pass2_depth,
                                       bool stochastic) {
  if (stochastic || pass2_depth <= 0 || pass2_depth > DSpark::max_depth) return false;
  if (pass1_depth != DSpark::max_depth || leaf.idx <= 0 || leaf.depth != pass1_depth) return false;
  if (leaf.token < 0 || leaf.token >= DSpark::vocab || leaf.token == DSpark::mask) return false;
  if (!std::isfinite(leaf.cum_prob) || !std::isfinite(leaf.step_prob)) return false;
  return leaf.cum_prob >= markov_pass2_cum_prob_min || leaf.step_prob >= markov_pass2_step_prob_min;
}

// Graft Pass 2's candidate pool (anchored at `leaf.token`) onto Pass 1's `leaf.idx`,
// preserving strict causal parent ordering (0 <= parent < i), depth 6..10 indices,
// and exact chain-rule cum_prob products.
inline int merge_markov_two_pass_cands(const MarkovBeamState &pass1, const MarkovBeamLeaf &leaf,
                                       const MarkovBeamState &pass2, MarkovBeamCand *out_cands,
                                       int max_out = markov_beam_max_cand_2pass) {
  if (!out_cands || max_out <= 0) return 0;
  const int cap = max_out < markov_beam_max_cand_2pass ? max_out : markov_beam_max_cand_2pass;
  const int n1 = std::clamp(pass1.cand_count, 0, std::min(markov_beam_max_cand, cap));
  for (int i = 0; i < n1; ++i) out_cands[i] = pass1.cands[i];
  if (leaf.idx <= 0 || leaf.idx >= n1 || pass2.cand_count <= 1) return n1;
  int16_t map2[markov_beam_max_cand];
  for (int i = 0; i < markov_beam_max_cand; ++i) map2[i] = -1;
  map2[0] = static_cast<int16_t>(leaf.idx);
  const int n2 = std::clamp(pass2.cand_count, 0, markov_beam_max_cand);
  int count = n1;
  for (int j = 1; j < n2 && count < cap; ++j) {
    const int p2 = static_cast<int>(pass2.cands[j].parent);
    if (p2 < 0 || p2 >= j || map2[p2] < 0) continue;
    const int depth = leaf.depth + static_cast<int>(pass2.cands[j].depth);
    if (depth >= NativeTreeMask::kMaxNodes) continue;
    MarkovBeamCand c = pass2.cands[j];
    c.parent = map2[p2];
    c.depth = static_cast<int8_t>(depth);
    c.cum_prob = leaf.cum_prob * pass2.cands[j].cum_prob;
    map2[j] = static_cast<int16_t>(count);
    out_cands[count++] = c;
  }
  return count;
}

// Best-first frontier tree builder over up to max_nodes <= 32 compact nodes.
// When preserve_draw_order is true (stochastic Gumbel-Top-K mode), sibling k > 0
// under a parent is unlocked only after sibling k - 1 joins, preserving exact
// Plackett-Luce prefix and row-index draw order for lossless Leviathan/Chen tree verify.
// In greedy mode (preserve_draw_order == false), first reserves the full Beam-0
// main chain (depths 1..5 or 1..10 in 2-pass mode) so wide trees dominate linear
// chains pointwise, then fills remaining slots with depth-calibrated continuation scores
// (compensating for flat T=1 [MASK] softmax decay on depths >= 2) while skipping duplicate (parent, token).
inline void build_markov_beam_tree(const MarkovBeamCand *cands, int cand_count, int32_t anchor,
                                   int max_nodes, MarkovBeamTree &out, bool preserve_draw_order = false,
                                   int max_depth_cap = 0, float beam0_drop_cut = 0.f) {
  out = {};
  if (max_nodes < 1) max_nodes = 1;
  if (max_nodes > markov_tree_max_nodes) max_nodes = markov_tree_max_nodes;
  out.count = 1;
  out.ids[0] = anchor;
  out.parent[0] = -1;
  out.step_prob[0] = 1.f;
  out.cum_prob[0] = 1.f;
  int8_t mapped[markov_beam_max_cand_2pass];
  int8_t next_sib[markov_beam_max_cand_2pass];
  for (int i = 0; i < markov_beam_max_cand_2pass; ++i) {
    mapped[i] = -1;
    next_sib[i] = 0;
  }
  mapped[0] = 0;
  const int n = cand_count < markov_beam_max_cand_2pass ? cand_count : markov_beam_max_cand_2pass;
  int eff_depth = max_depth_cap > 0 ? max_depth_cap : markov_tree_max_nodes;
  if (!preserve_draw_order && beam0_drop_cut > 0.f) {
    int b0_1 = -1;
    float best_p1 = -1.f;
    for (int i = 1; i < n; ++i) {
      if (cands[i].parent == 0 && cands[i].sib_rank == 0 && cands[i].cum_prob > best_p1) {
        b0_1 = i;
        best_p1 = cands[i].cum_prob;
      }
    }
    if (b0_1 >= 0) {
      const float p1 = cands[b0_1].step_prob;
      if (markov_beam0_sharp_drop(0, p1, 1.f, beam0_drop_cut)) {
        if (eff_depth > 1) eff_depth = 1;
      } else {
        int b0_2 = -1;
        float best_p2 = -1.f;
        for (int i = 1; i < n; ++i) {
          if (cands[i].parent == b0_1 && cands[i].sib_rank == 0 && cands[i].cum_prob > best_p2) {
            b0_2 = i;
            best_p2 = cands[i].cum_prob;
          }
        }
        if (b0_2 >= 0 && markov_beam0_sharp_drop(1, cands[b0_2].step_prob, p1, beam0_drop_cut)) {
          bool alt_strong = false;
          const float alt_floor = beam0_drop_cut * 1.5f;
          for (int i = 1; i < n; ++i) {
            if (i != b0_2 && cands[i].depth == 2 && cands[i].step_prob >= beam0_drop_cut &&
                cands[i].cum_prob >= alt_floor) {
              alt_strong = true;
              break;
            }
          }
          if (!alt_strong && eff_depth > 2) eff_depth = 2;
        }
      }
    }
  }
  auto add_node = [&](int idx) {
    const int r = out.count++;
    mapped[idx] = static_cast<int8_t>(r);
    if (preserve_draw_order) ++next_sib[cands[idx].parent];
    out.ids[r] = cands[idx].token;
    out.parent[r] = mapped[cands[idx].parent];
    out.step_prob[r] = cands[idx].step_prob;
    out.cum_prob[r] = cands[idx].cum_prob;
  };
  if (!preserve_draw_order) {
    // Guarantee the full greedy main chain (sib_rank == 0 off root -> leaf).
    int cur = 0;
    while (out.count < max_nodes) {
      int best = -1;
      float best_p = -1.f;
      for (int i = 1; i < n; ++i) {
        if (mapped[i] >= 0 || cands[i].parent != cur || cands[i].sib_rank != 0 || cands[i].depth > eff_depth)
          continue;
        const float cp = cands[i].cum_prob;
        if (cp > 0.f && (best < 0 || cp > best_p)) {
          best = i;
          best_p = cp;
        }
      }
      if (best < 0) break;
      add_node(best);
      cur = best;
    }
  }
  while (out.count < max_nodes) {
    int best = -1;
    float best_sc = -1.f;
    for (int i = 1; i < n; ++i) {
      if (mapped[i] >= 0 || cands[i].depth > eff_depth) continue;
      const int p = cands[i].parent;
      if (p < 0 || p >= n || mapped[p] < 0) continue;
      if (preserve_draw_order && cands[i].sib_rank != next_sib[p]) continue;
      const float cp = cands[i].cum_prob;
      if (!(cp > 0.f)) continue;
      if (!preserve_draw_order) {
        bool dup = false;
        const int8_t par_row = mapped[p];
        for (int r = 1; r < out.count; ++r) {
          if (out.parent[r] == par_row && out.ids[r] == cands[i].token) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
      }
      float sc = cp;
      if (!preserve_draw_order && cands[i].sib_rank == 0 && cands[i].depth >= 2) {
        const int cap_d = cands[i].depth < DSpark::max_depth ? static_cast<int>(cands[i].depth) : DSpark::max_depth;
        float boost = 1.f;
        for (int d = 1; d < cap_d; ++d) boost *= 1.6f;
        sc = cp * boost;
      }
      if (best < 0 || sc > best_sc ||
          (sc == best_sc && (cands[i].depth < cands[best].depth ||
                             (cands[i].depth == cands[best].depth && i < best)))) {
        best = i;
        best_sc = sc;
      }
    }
    if (best < 0 || !(best_sc > 0.f)) break;
    add_node(best);
  }
  NativeTreeMask::build_unchecked(out.parent, out.count, out.mask);
}

inline int32_t markov_token(uint32_t inverted) {
  const uint32_t id = 0xfffffffeu - inverted;
  // The next step reads W1 before the host can observe a wire error.
  return id < DSpark::vocab ? int32_t(id) : 0;
}

inline int markov_previous(int row, int step, const int32_t *anchors, const int32_t *tokens) {
  return step ? tokens[row - 1] : anchors[row];
}

inline int markov_row(int slot, int slots, int depth, int step) {
  return (slot < slots ? slot : slots - 1) * depth + step;
}

inline size_t markov_i8_tile(int tile) { return static_cast<size_t>(tile) * 4096; }

// Quantize BF16 markov_w2 [count][256] to per-row INT8 and pack into
// contiguous 4096-byte VNNI tiles [tile][16 calls][8 K-pairs][16 lanes][2 int8].
inline void quantize_pack_markov_w2(const uint16_t *bf16_rows, int count,
                                    std::vector<int8_t> &packed, std::vector<float> &scale) {
  if (count < 16 || count % 16) throw std::invalid_argument("DSpark: markov_w2 rows must be a multiple of 16");
  std::vector<int8_t> codes(static_cast<size_t>(count) * markov_width);
  scale.resize(static_cast<size_t>(count));
  kernels::quantize_i8_rows(bf16_rows, count, markov_width, codes.data(), scale.data());
  packed.resize(codes.size());
  for (int t = 0; t < count / 16; ++t) {
    int8_t *dst = packed.data() + markov_i8_tile(t);
    for (int c = 0; c < 16; ++c)
      for (int p = 0; p < 8; ++p)
        for (int lane = 0; lane < 16; ++lane) {
          const int8_t *src = codes.data() + static_cast<size_t>(t * 16 + lane) * markov_width + c * 16 + 2 * p;
          dst[(c * 8 + p) * 32 + lane * 2 + 0] = src[0];
          dst[(c * 8 + p) * 32 + lane * 2 + 1] = src[1];
        }
  }
}

// Host twin of the exact tile-max top-K prefilter (16 tokens per tile).
inline void prefilter_markov_tiles_ref(const float *logits, int vocab, int top_tiles, int32_t *out) {
  const int tiles = vocab / 16;
  top_tiles = std::clamp(top_tiles, 1, tiles);
  std::vector<std::pair<uint32_t, int32_t>> keys(static_cast<size_t>(tiles));
  for (int t = 0; t < tiles; ++t) {
    uint32_t best = 0u;
    for (int j = 0; j < 16; ++j) best = std::max(best, markov_order_f32(logits[t * 16 + j]));
    keys[t] = {best, t};
  }
  std::partial_sort(keys.begin(), keys.begin() + top_tiles, keys.end(),
                    [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  for (int i = 0; i < top_tiles; ++i) out[i] = keys[i].second;
}

// Canonical bit-exact commutative log-sum-exp combine (host mirror of device beam_combine_lse).
// Normalizes -0.0f to +0.0f and orders finite positive operands so (m_hi, s_hi) >= (m_lo, s_lo),
// guaranteeing identical 32-bit results on both sides of every TP4 butterfly hop.
inline void beam_combine_lse_host(float &m_a, float &s_a, float m_b, float s_b) {
  uint32_t ma_bits = std::bit_cast<uint32_t>(m_a);
  uint32_t mb_bits = std::bit_cast<uint32_t>(m_b);
  if (ma_bits == 0x80000000u) {
    ma_bits = 0u;
    m_a = 0.f;
  }
  if (mb_bits == 0x80000000u) {
    mb_bits = 0u;
    m_b = 0.f;
  }
  const bool a_ok = (s_a > 0.f) && ((ma_bits & 0x7f800000u) != 0x7f800000u) &&
                    ((std::bit_cast<uint32_t>(s_a) & 0x7f800000u) != 0x7f800000u);
  const bool b_ok = (s_b > 0.f) && ((mb_bits & 0x7f800000u) != 0x7f800000u) &&
                    ((std::bit_cast<uint32_t>(s_b) & 0x7f800000u) != 0x7f800000u);
  if (!b_ok) {
    if (!a_ok) {
      m_a = -std::numeric_limits<float>::infinity();
      s_a = 0.f;
    }
    return;
  }
  if (!a_ok) {
    m_a = m_b;
    s_a = s_b;
    return;
  }
  const bool swap = (m_b > m_a) || (ma_bits == mb_bits && std::bit_cast<uint32_t>(s_b) > std::bit_cast<uint32_t>(s_a));
  const float m_hi = swap ? m_b : m_a;
  const float s_hi = swap ? s_b : s_a;
  const float m_lo = swap ? m_a : m_b;
  const float s_lo = swap ? s_a : s_b;
  const float scaled = (ma_bits == mb_bits) ? s_lo : static_cast<float>(s_lo * std::exp(m_lo - m_hi));
  m_a = m_hi;
  s_a = static_cast<float>(s_hi + scaled);
}

// Host twin of M=4 prefiltered Markov beam expansion (greedy at inv_temp == 0,
// Gumbel-Top-K stochastic sampling at inv_temp > 0) emitting up to 16 compact
// tree nodes and a native uint64_t tree_mask[64] causal ancestor bitmask.
inline void markov_beam_expand_ref(int32_t anchor, int depth, int vocab, const uint16_t *w1_bf16,
                                   const int8_t *w2_packed_i8, const float *w2_scale, const float *logits,
                                   int prefilter_tiles, int max_nodes, MarkovSampleParams sample,
                                   MarkovBeamTree &out_tree, std::vector<int32_t> *main_ids = nullptr,
                                   std::vector<int32_t> *main_alt = nullptr,
                                   std::vector<float> *main_margin = nullptr,
                                   int *stopped_depth_out = nullptr) {
  if (depth < 1 || depth > DSpark::max_depth || vocab < 16 || vocab % 16)
    throw std::invalid_argument("DSpark beam ref: invalid depth or vocab");
  const int tiles = vocab / 16;
  const int use_tiles = (prefilter_tiles > 0 && prefilter_tiles < tiles) ? markov_prefilter_clamp(prefilter_tiles, tiles) : tiles;
  std::vector<int32_t> cand_tiles(static_cast<size_t>(depth) * use_tiles);
  for (int r = 0; r < depth; ++r) {
    if (use_tiles < tiles) {
      prefilter_markov_tiles_ref(logits + static_cast<size_t>(r) * vocab, vocab, use_tiles,
                                 cand_tiles.data() + static_cast<size_t>(r) * use_tiles);
    } else {
      for (int t = 0; t < tiles; ++t) cand_tiles[static_cast<size_t>(r) * use_tiles + t] = t;
    }
  }
  if (main_ids) main_ids->assign(static_cast<size_t>(depth), 0);
  if (main_alt) main_alt->assign(static_cast<size_t>(depth), 0);
  if (main_margin) main_margin->assign(static_cast<size_t>(depth), 0.f);

  MarkovBeamState st{};
  st.cands[0] = {anchor, -1, 0, 0, 1.f, 1.f, 0.f};
  st.cand_count = 1;
  st.prev_tok[0] = anchor;
  st.prev_cand[0] = 0;
  st.beam_cum_prob[0] = 1.f;
  st.active_beams = 1;

  const bool stochastic = sample.inv_temp > 0.f;
  const float early_cut = sample.conf_cutoff > 0.f ? sample.conf_cutoff : 0.f;
  float x[markov_width];
  for (int r = 0; r < depth; ++r) {
    if (st.active_beams <= 0) {
      if (main_ids) (*main_ids)[r] = DSpark::mask;
      if (main_alt) (*main_alt)[r] = DSpark::mask;
      st.main_margin[r] = 0.f;
      if (main_margin) (*main_margin)[r] = 0.f;
      continue;
    }
    const int start_cand = st.cand_count;
    const int32_t *rtiles = cand_tiles.data() + static_cast<size_t>(r) * use_tiles;
    const float *rlogits = logits + static_cast<size_t>(r) * vocab;
    for (int b = 0; b < st.active_beams; ++b) {
      const int prev = st.prev_tok[b];
      for (int j = 0; j < markov_width; ++j)
        x[j] = kernels::bf16_value(w1_bf16[static_cast<size_t>(prev) * markov_width + j]);
      uint32_t bsc[markov_beam_top]{}, bid[markov_beam_top]{};
      float braw[markov_beam_top]{};
      float bmax = -std::numeric_limits<float>::infinity();
      float bsum = 0.f;
      auto better = [](uint32_t s1, uint32_t i1, uint32_t s2, uint32_t i2) {
        return s1 > s2 || (s1 == s2 && i1 > i2);
      };
      for (int ti = 0; ti < use_tiles; ++ti) {
        const int t = rtiles[ti];
        const int8_t *tw = w2_packed_i8 + markov_i8_tile(t);
        float v_scaled[16];
        float tmax = -std::numeric_limits<float>::infinity();
        for (int lane = 0; lane < 16; ++lane) {
          const int tok = t * 16 + lane;
          float dot = 0.f;
          for (int c = 0; c < 16; ++c)
            for (int p = 0; p < 8; ++p) {
              const int8_t *q = tw + (c * 8 + p) * 32 + lane * 2;
              dot += x[c * 16 + 2 * p] * float(q[0]) + x[c * 16 + 2 * p + 1] * float(q[1]);
            }
          const float raw = dot * w2_scale[tok] + rlogits[tok];
          v_scaled[lane] = stochastic ? raw * sample.inv_temp : raw;
          if (std::isfinite(v_scaled[lane]) && v_scaled[lane] > tmax) tmax = v_scaled[lane];
        }
        float tsum = 0.f;
        if (std::isfinite(tmax)) {
          for (int lane = 0; lane < 16; ++lane)
            if (std::isfinite(v_scaled[lane])) tsum += std::exp(v_scaled[lane] - tmax);
        }
        beam_combine_lse_host(bmax, bsum, tmax, tsum);
        for (int lane = 0; lane < 16; ++lane) {
          const uint32_t tok = static_cast<uint32_t>(t * 16 + lane);
          const float v_rank = stochastic
                                   ? (v_scaled[lane] + markov_gumbel_host(sample.seed, sample.pos + uint64_t(r), tok))
                                   : v_scaled[lane];
          const uint32_t ord = markov_order_f32(v_rank);
          const uint32_t inv_id = 0xfffffffeu - tok;
          if (!better(ord, inv_id, bsc[markov_beam_top - 1], bid[markov_beam_top - 1])) continue;
          int pos = markov_beam_top - 1;
          while (pos > 0 && better(ord, inv_id, bsc[pos - 1], bid[pos - 1])) {
            bsc[pos] = bsc[pos - 1];
            bid[pos] = bid[pos - 1];
            braw[pos] = braw[pos - 1];
            --pos;
          }
          bsc[pos] = ord;
          bid[pos] = inv_id;
          braw[pos] = v_scaled[lane];
        }
      }
      const float inv_sum = bsum > 0.f ? (1.f / bsum) : 0.f;
      if (b == 0) {
        if (main_ids) (*main_ids)[r] = markov_token(bid[0]);
        if (main_alt) (*main_alt)[r] = markov_token(bid[1]);
        st.main_margin[r] = braw[0] - braw[1];
        if (main_margin) (*main_margin)[r] = st.main_margin[r];
      }
      int8_t sib = 0;
      for (int k = 0; k < markov_beam_top; ++k) {
        if (bid[k] == 0u || st.cand_count >= markov_beam_max_cand) continue;
        const float sp = (inv_sum > 0.f && std::isfinite(braw[k])) ? (std::exp(braw[k] - bmax) * inv_sum) : 0.f;
        st.cands[st.cand_count++] = {markov_token(bid[k]), st.prev_cand[b], static_cast<int8_t>(r + 1), sib++,
                                     sp, st.beam_cum_prob[b] * sp, braw[k]};
      }
    }
    int next_active = 0;
    const int depth_cap = sample.max_beam_depth > 0 ? sample.max_beam_depth : 0;
    const float drop_cut = (!stochastic && sample.beam0_drop_cut > 0.f) ? sample.beam0_drop_cut : 0.f;
    const bool hit_depth_cap = depth_cap > 0 && (r + 1) >= depth_cap;
    bool beam0_drop = false;
    if (!hit_depth_cap && drop_cut > 0.f && st.cand_count > start_cand && st.cands[start_cand].parent == st.prev_cand[0]) {
      beam0_drop = markov_beam0_sharp_drop(r, st.cands[start_cand].step_prob, st.beam_cum_prob[0], drop_cut);
      if (beam0_drop && r == 1) {
        const float alt_floor = drop_cut * 1.5f;
        for (int i = start_cand + 1; i < st.cand_count; ++i) {
          if (st.cands[i].step_prob >= drop_cut && st.cands[i].cum_prob >= alt_floor) {
            beam0_drop = false;
            break;
          }
        }
      }
    }
    if (!hit_depth_cap && !beam0_drop && st.cand_count > start_cand) {
      int chosen[markov_beam_width]{};
      // Gate Beam 0 on marginal step_prob so cumulative T=1 softmax decay does not
      // abort confident depth 2..5 main-chain expansions while uniform/flat logits stop at depth 1.
      if (!(early_cut > 0.f) || st.cands[start_cand].step_prob >= early_cut)
        chosen[next_active++] = start_cand;
      const float sec_cum_cut = early_cut * 0.125f;
      while (next_active < markov_beam_width) {
        int best_i = -1;
        float best_p = -1.f;
        for (int i = start_cand; i < st.cand_count; ++i) {
          bool used = false;
          for (int u = 0; u < next_active; ++u) used |= (chosen[u] == i);
          if (used) continue;
          const float cp = st.cands[i].cum_prob;
          if (early_cut > 0.f && (!(st.cands[i].step_prob >= early_cut) || !(cp >= sec_cum_cut))) continue;
          if (best_i < 0 || cp > best_p) {
            best_i = i;
            best_p = cp;
          }
        }
        if (best_i < 0 || !(best_p > 0.f)) break;
        chosen[next_active++] = best_i;
      }
      for (int b = 0; b < next_active; ++b) {
        st.prev_tok[b] = st.cands[chosen[b]].token;
        st.prev_cand[b] = static_cast<int16_t>(chosen[b]);
        st.beam_cum_prob[b] = st.cands[chosen[b]].cum_prob;
      }
    }
    st.active_beams = next_active;
    if (next_active == 0 && st.stopped_depth == 0) st.stopped_depth = r + 1;
  }
  if (stopped_depth_out) *stopped_depth_out = st.stopped_depth > 0 ? st.stopped_depth : depth;
  build_markov_beam_tree(st.cands, st.cand_count, anchor, max_nodes, out_tree, stochastic);
}

// Host mirror of GPU chain early-exit gating (DSparkStepConfidence + DSparkMerge skip).
// Returns the number of Markov steps executed on GPU before all slots stopped.
inline int markov_chain_early_exit_ref(int slots, int depth, const float *step_conf, const float *cutoffs,
                                       std::vector<int> &slot_steps, std::vector<float> &out_conf) {
  slot_steps.assign(static_cast<size_t>(slots), 0);
  out_conf.assign(static_cast<size_t>(slots) * static_cast<size_t>(depth), 0.f);
  std::vector<uint8_t> active(static_cast<size_t>(slots), 1);
  int wire_steps = 0;
  for (int r = 0; r < depth; ++r) {
    bool any = false;
    for (int s = 0; s < slots; ++s) {
      const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(depth) + static_cast<size_t>(r);
      if (r > 0 && !active[static_cast<size_t>(s)]) {
        out_conf[idx] = 0.f;
        continue;
      }
      const float c = step_conf[idx];
      out_conf[idx] = c;
      const float cut = cutoffs ? cutoffs[s] : 0.f;
      if (cut > 0.f && !(c >= cut)) {
        active[static_cast<size_t>(s)] = 0;
      } else {
        active[static_cast<size_t>(s)] = 1;
        ++slot_steps[static_cast<size_t>(s)];
        any = true;
      }
    }
    if (!any) break;
    ++wire_steps;
  }
  return wire_steps;
}

#if defined(SYCL_LANGUAGE_VERSION)
template <int M, bool Stochastic = false> class DSparkMarkov;
class DSparkMarkovPrefilter;
template <bool Stochastic = false> class DSparkMarkovTopK;
template <bool Stochastic = false> class DSparkMarkovBeamTopK;
template <bool Stochastic = false> class DSparkMarkovBeamFull;
class DSparkBeamMerge;
class DSparkBeamTree;
class DSparkMerge;
class DSparkConfidence;
class DSparkStepConfidence;
constexpr size_t markov_scratch_bytes = kernels::kSegs16 * 4 * markov_groups * sizeof(uint32_t);
static_assert(markov_scratch_bytes >= size_t(markov_beam_width) * markov_groups * 16 * sizeof(uint32_t));

namespace markov_detail {
namespace es = sycl::ext::intel::esimd;
using Pair = es::simd<uint32_t, 4>;
using bf16 = sycl::ext::oneapi::bfloat16;

// The first two words hold ordered scores. The last two hold inverted
// token IDs, so equal scores select the smaller ID even across shards.
template <int N>
inline Pair top2(es::simd<uint32_t, N> scores, es::simd<uint32_t, N> ids) SYCL_ESIMD_FUNCTION {
  Pair keys;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t peak = es::hmax<uint32_t>(scores);
    auto tied = ids;
    tied.merge(0u, scores != peak);
    const uint32_t winner = es::hmax<uint32_t>(tied);
    keys[i] = peak;
    keys[i + 2] = winner;
    scores.merge(0u, ids == winner);
    ids.merge(0u, ids == winner);
  }
  return keys;
}

inline Pair combine(Pair a, Pair b) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 4> scores, ids;
  scores.select<2, 1>(0) = a.select<2, 1>(0);
  scores.select<2, 1>(2) = b.select<2, 1>(0);
  ids.select<2, 1>(0) = a.select<2, 1>(2);
  ids.select<2, 1>(2) = b.select<2, 1>(2);
  return top2(scores, ids);
}

inline es::simd<uint32_t, 16> order_scores(es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 16> bits = v.bit_cast_view<uint32_t>().read();
  bits.merge(0u, bits == 0x80000000u);
  es::simd<uint32_t, 16> scores = bits | 0x80000000u;
  scores.merge(~bits, (bits & 0x80000000u) != 0u);
  scores.merge(0u, (bits & 0x7fffffffu) > 0x7f800000u);
  return scores;
}

inline es::simd<float, 16> esimd_gumbel_16(uint64_t seed, uint64_t pos, uint32_t base_tok) SYCL_ESIMD_FUNCTION {
  es::simd<float, 16> u;
  for (int j = 0; j < 16; ++j) u[j] = markov_gumbel_u(seed, pos, base_tok + static_cast<uint32_t>(j));
  return -es::log(-es::log(u));
}

inline bool beam_rank_better(uint32_t s1, uint32_t i1, uint32_t s2, uint32_t i2) SYCL_ESIMD_FUNCTION {
  return s1 > s2 || (s1 == s2 && i1 > i2);
}

inline void beam_insert_top4(uint32_t (&sc)[4], uint32_t (&id)[4], float (&raw)[4],
                             uint32_t c_sc, uint32_t c_id, float c_raw) SYCL_ESIMD_FUNCTION {
  if (c_id == 0u) return;
  if (!beam_rank_better(c_sc, c_id, sc[3], id[3])) return;
  if (id[0] == c_id || id[1] == c_id || id[2] == c_id || id[3] == c_id) return;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (beam_rank_better(c_sc, c_id, sc[k], id[k])) {
      const uint32_t ts = sc[k], ti = id[k];
      const float tr = raw[k];
      sc[k] = c_sc;
      id[k] = c_id;
      raw[k] = c_raw;
      c_sc = ts;
      c_id = ti;
      c_raw = tr;
    }
  }
}

inline float beam_opaque_f32(float v, uint32_t zero) SYCL_ESIMD_FUNCTION {
  return std::bit_cast<float>(std::bit_cast<uint32_t>(v) ^ zero);
}

inline void beam_combine_lse(float &m_a, float &s_a, float m_b, float s_b, uint32_t zero = 0u) SYCL_ESIMD_FUNCTION {
  uint32_t ma_bits = std::bit_cast<uint32_t>(m_a);
  uint32_t mb_bits = std::bit_cast<uint32_t>(m_b);
  if (ma_bits == 0x80000000u) {
    ma_bits = 0u;
    m_a = 0.f;
  }
  if (mb_bits == 0x80000000u) {
    mb_bits = 0u;
    m_b = 0.f;
  }
  const bool a_ok = (s_a > 0.f) && ((ma_bits & 0x7f800000u) != 0x7f800000u) &&
                    ((std::bit_cast<uint32_t>(s_a) & 0x7f800000u) != 0x7f800000u);
  const bool b_ok = (s_b > 0.f) && ((mb_bits & 0x7f800000u) != 0x7f800000u) &&
                    ((std::bit_cast<uint32_t>(s_b) & 0x7f800000u) != 0x7f800000u);
  if (!b_ok) {
    if (!a_ok) {
      m_a = -INFINITY;
      s_a = 0.f;
    }
    return;
  }
  if (!a_ok) {
    m_a = m_b;
    s_a = s_b;
    return;
  }
  const bool swap = (m_b > m_a) || (ma_bits == mb_bits && std::bit_cast<uint32_t>(s_b) > std::bit_cast<uint32_t>(s_a));
  const float m_hi = swap ? m_b : m_a;
  const float s_hi = swap ? s_b : s_a;
  const float m_lo = swap ? m_a : m_b;
  const float s_lo = swap ? s_a : s_b;
  const float scaled = (ma_bits == mb_bits)
                           ? s_lo
                           : beam_opaque_f32(s_lo * float(es::exp(es::simd<float, 1>(m_lo - m_hi))[0]), zero);
  m_a = m_hi;
  s_a = beam_opaque_f32(s_hi + scaled, zero);
}

inline es::simd<uint32_t, 16> beam_merge_16(es::simd<uint32_t, 16> a, es::simd<uint32_t, 16> b,
                                            uint32_t zero = 0u) SYCL_ESIMD_FUNCTION {
  uint32_t sc[4], id[4];
  float raw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    sc[k] = a[k];
    id[k] = a[4 + k];
    raw[k] = std::bit_cast<float>(uint32_t(a[8 + k]));
  }
  float mx = std::bit_cast<float>(uint32_t(a[12]));
  float se = std::bit_cast<float>(uint32_t(a[13]));
#pragma unroll
  for (int k = 0; k < 4; ++k)
    beam_insert_top4(sc, id, raw, b[k], b[4 + k], std::bit_cast<float>(uint32_t(b[8 + k])));
  beam_combine_lse(mx, se, std::bit_cast<float>(uint32_t(b[12])), std::bit_cast<float>(uint32_t(b[13])), zero);
  es::simd<uint32_t, 16> out(0u);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    out[k] = sc[k];
    out[4 + k] = id[k];
    out[8 + k] = std::bit_cast<uint32_t>(raw[k]);
  }
  out[12] = std::bit_cast<uint32_t>(mx);
  out[13] = std::bit_cast<uint32_t>(se);
  return out;
}

// Compute M x 16 INT8 tile dot products over K = 256 reading activations from SLM.
template <int M>
inline es::simd<float, M * 16> dot_tile_i8(const int8_t *tile_w, uint32_t w1_slm) SYCL_ESIMD_FUNCTION {
  constexpr auto l2_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                          es::cache_hint_L2<es::cache_hint::cached>, es::alignment<32>};
  es::simd<float, M * 16> dot(0.f);
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    es::simd<int8_t, 256> raw = es::block_load<int8_t, 256>(tile_w + c * 256, l2_hint);
    es::simd<bf16, 256> b;
    b.template select<128, 1>(0) = es::simd<float, 128>(raw.template select<128, 1>(0));
    b.template select<128, 1>(128) = es::simd<float, 128>(raw.template select<128, 1>(128));
    es::simd<bf16, M * 16> a;
#pragma unroll
    for (int m = 0; m < M; ++m)
      a.template select<16, 1>(m * 16) = es::slm_block_load<bf16, 16>(w1_slm + static_cast<uint32_t>((m * markov_width + c * 16) * 2));
    dot = es::xmx::dpas<8, M, float, float, bf16, bf16>(dot, b, a);
  }
  return dot;
}

// Full-vocab L2-resident INT8 Markov scoring. Stages W1[prev] once in SLM
// per work-group and reuses each 4 KB W2 tile across M = 1, 4, or 8 slots.
template <int M, bool Stochastic = false>
inline void score(sycl::queue &q, int slots, int depth, int r, const int32_t *anchor, const int32_t *tokens,
                  const bf16 *w1, const int8_t *w2, const float *w2_scale, const float *logits, int card,
                  uint32_t *partial, const MarkovSampleParams *sample_dev = nullptr,
                  const uint32_t *early_state = nullptr) {
  constexpr int groups = markov_groups, items = 16;
  constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16;
  constexpr uint32_t best_slm_bytes = M * 4 * items * sizeof(uint32_t);
  constexpr uint32_t w1_slm_bytes = M * markov_width * sizeof(bf16);
  const int base = card * vocab, batches = (slots + M - 1) / M;
  q.parallel_for<DSparkMarkov<M, Stochastic>>(sycl::nd_range<1>(size_t(batches) * groups * items, items),
                                              [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<best_slm_bytes + w1_slm_bytes>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int group = it.get_group(0), lane = it.get_local_id(0);
    const int first = group / groups * M;
    if (early_state) {
      uint32_t any_live = 0u;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const int s = first + m < slots ? first + m : slots - 1;
        any_live |= early_state[s];
      }
      if (!any_live) return;
    }
    int row[M], prev[M];
    Pair best[M];
    MarkovSampleParams sp[M]{};
    if constexpr (Stochastic) {
      if (sample_dev) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const int s = first + m < slots ? first + m : slots - 1;
          sp[m] = sample_dev[s];
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      row[m] = markov_row(first + m, slots, depth, r);
      prev[m] = markov_previous(row[m], r, anchor, tokens);
      best[m] = Pair(0u);
      const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + prev[m] * markov_width + lane * 16);
      es::slm_block_store<bf16, 16>(best_slm_bytes + static_cast<uint32_t>((m * markov_width + lane * 16) * 2), lat);
    }
    es::barrier();
    for (int t = group % groups * items + lane; t < tiles; t += groups * items) {
      es::simd<float, M * 16> dot = dot_tile_i8<M>(w2 + markov_i8_tile(t), best_slm_bytes);
      const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        es::simd<float, 16> v = dot.template select<16, 1>(m * 16) * sc +
                                es::block_load<float, 16>(logits + row[m] * vocab + t * 16);
        if constexpr (Stochastic) {
          if (sp[m].inv_temp > 0.f) {
            v = v * sp[m].inv_temp +
                esimd_gumbel_16(sp[m].seed, sp[m].pos + static_cast<uint64_t>(r), static_cast<uint32_t>(base + t * 16));
          }
        }
        const es::simd<uint32_t, 16> scores = order_scores(v);
        const es::simd<uint32_t, 16> ids = 0xfffffffeu - es::simd<uint32_t, 16>(base + t * 16, 1);
        const Pair pair = top2(scores, ids);
        best[m] = t < groups * items ? pair : combine(best[m], pair);
      }
    }
    constexpr auto align = es::properties{es::alignment<8>};
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const int at = (2 * m * items + lane) * 8;
      es::slm_block_store<uint32_t, 2>(at, best[m].template select<2, 1>(0), align);
      es::slm_block_store<uint32_t, 2>(at + items * 8, best[m].template select<2, 1>(2), align);
    }
    es::barrier();
    if (lane >= M || first + lane >= slots) return;
    const int at = 2 * lane * items * 8;
    Pair pair = top2(es::slm_block_load<uint32_t, 2 * items>(at),
                     es::slm_block_load<uint32_t, 2 * items>(at + items * 8));
    auto *dst = partial + (first + lane) * 4 * groups + group % groups * 2;
    es::block_store<uint32_t, 2>(dst, pair.select<2, 1>(0), align);
    es::block_store<uint32_t, 2>(dst + 2 * groups, pair.select<2, 1>(2), align);
  });
}

// Select the exact top-prefilter_tiles (up to 64 tiles = 1,024 tokens per card)
// by per-tile max target logit once per draft forward pass.
inline void prefilter(sycl::queue &q, int rows, const float *logits, int prefilter_tiles, int32_t *cand_tiles) {
  constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16, items = 64;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> keys(sycl::range<1>(tiles), h);
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
    sycl::local_accessor<uint32_t, 1> state(sycl::range<1>(4), h);
    h.parallel_for<DSparkMarkovPrefilter>(sycl::nd_range<1>(size_t(rows) * items, items),
                                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      using LA = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                  sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      const int row = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const float *src = logits + static_cast<size_t>(row) * vocab;
      for (int t = lid; t < tiles; t += items) {
        uint32_t best = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          uint32_t bits = sycl::bit_cast<uint32_t>(src[t * 16 + j]);
          uint32_t ord = 0u;
          if ((bits & 0x7fffffffu) <= 0x7f800000u) {
            if (bits == 0x80000000u) bits = 0u;
            ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
          }
          if (ord > best) best = ord;
        }
        keys[t] = best;
      }
      if (lid == 0) {
        state[0] = 0u;
        state[1] = static_cast<uint32_t>(prefilter_tiles);
        state[2] = 0u;
      }
      sycl::group_barrier(it.get_group());
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
        for (int b = lid; b < 256; b += items) hist[b] = 0u;
        sycl::group_barrier(it.get_group());
        const uint32_t prefix = state[0];
        for (int t = lid; t < tiles; t += items) {
          const uint32_t k = keys[t];
          if ((k & mask) == prefix) LA(hist[(k >> shift) & 0xffu]).fetch_add(1u);
        }
        sycl::group_barrier(it.get_group());
        if (lid == 0) {
          const uint32_t remain = state[1];
          uint32_t acc = 0u;
          for (int b = 255; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (acc + c >= remain) {
              state[0] = prefix | (static_cast<uint32_t>(b) << shift);
              state[1] = remain - acc;
              break;
            }
            acc += c;
          }
        }
        sycl::group_barrier(it.get_group());
      }
      const uint32_t th = state[0];
      int32_t *dst = cand_tiles + static_cast<size_t>(row) * prefilter_tiles;
      for (int t = lid; t < tiles; t += items) {
        if (keys[t] > th) {
          const uint32_t p = LA(state[2]).fetch_add(1u);
          if (p < static_cast<uint32_t>(prefilter_tiles)) dst[p] = t;
        }
      }
      sycl::group_barrier(it.get_group());
      for (int t = lid; t < tiles; t += items) {
        if (keys[t] == th) {
          const uint32_t p = LA(state[2]).fetch_add(1u);
          if (p < static_cast<uint32_t>(prefilter_tiles)) dst[p] = t;
        }
      }
    });
  });
}

// Score only the prefiltered candidate tiles (up to 64 tiles = 1,024 tokens per card).
// Emits 64 partial pairs per slot in the exact layout consumed by DSparkMerge.
template <bool Stochastic = false>
inline void score_prefiltered(sycl::queue &q, int slots, int depth, int r, const int32_t *anchor,
                              const int32_t *tokens, const bf16 *w1, const int8_t *w2, const float *w2_scale,
                              const float *logits, const int32_t *cand_tiles, int prefilter_tiles, int card,
                              uint32_t *partial, const MarkovSampleParams *sample_dev = nullptr,
                              const uint32_t *early_state = nullptr) {
  constexpr int groups = markov_groups, vocab = DSpark::vocab / 4;
  const int base = card * vocab;
  q.parallel_for<DSparkMarkovTopK<Stochastic>>(sycl::nd_range<1>(size_t(slots) * groups, groups),
                                               [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<markov_width * sizeof(bf16)>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int slot = it.get_group(0), lane = it.get_local_id(0);
    if (early_state && early_state[slot] == 0u) return;
    const int row = slot * depth + r;
    const int prev = markov_previous(row, r, anchor, tokens);
    if (lane < 16) {
      const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + prev * markov_width + lane * 16);
      es::slm_block_store<bf16, 16>(static_cast<uint32_t>(lane * 32), lat);
    }
    es::barrier();
    Pair pair(0u);
    if (lane < prefilter_tiles) {
      const int t = cand_tiles[row * prefilter_tiles + lane];
      const es::simd<float, 16> dot = dot_tile_i8<1>(w2 + markov_i8_tile(t), 0);
      const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
      es::simd<float, 16> v = dot * sc + es::block_load<float, 16>(logits + row * vocab + t * 16);
      if constexpr (Stochastic) {
        if (sample_dev && sample_dev[slot].inv_temp > 0.f) {
          const MarkovSampleParams sp = sample_dev[slot];
          v = v * sp.inv_temp +
              esimd_gumbel_16(sp.seed, sp.pos + static_cast<uint64_t>(r), static_cast<uint32_t>(base + t * 16));
        }
      }
      const es::simd<uint32_t, 16> scores = order_scores(v);
      const es::simd<uint32_t, 16> ids = 0xfffffffeu - es::simd<uint32_t, 16>(base + t * 16, 1);
      pair = top2(scores, ids);
    }
    constexpr auto align = es::properties{es::alignment<8>};
    auto *dst = partial + slot * 4 * groups + lane * 2;
    es::block_store<uint32_t, 2>(dst, pair.select<2, 1>(0), align);
    es::block_store<uint32_t, 2>(dst + 2 * groups, pair.select<2, 1>(2), align);
  });
}

// Per-step GPU confidence evaluation + early-exit gating before Markov W2 DPAS.
// Runs identically on every TP4 card from bit-identical post-XOR inputs so all
// cards agree on early_state[slot] and can skip wasted PickWire hops in lockstep.
inline void step_confidence(sycl::queue &q, int slots, int depth, int r, const int32_t *anchor,
                            const int32_t *tokens, const bf16 *w1, const bf16 *res, const kernels::MhcMix *mix,
                            const float *conf_proj, float *confidence, const MarkovSampleParams *sample_dev,
                            uint32_t *early_state) {
  constexpr int lanes = 32, width = markov_width;
  q.parallel_for<DSparkStepConfidence>(sycl::nd_range<1>(size_t(slots) * lanes, lanes),
                                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<lanes * sizeof(float)>();
    const int slot = it.get_group(0), lane = it.get_local_id(0);
    const int row = slot * depth + r;
    if (r > 0 && early_state[slot] == 0u) {
      if (lane == 0) confidence[row] = 0.f;
      return;
    }
    es::simd<float, 32> sum(0.f);
    for (int j = lane * 32; j < H; j += lanes * 32) {
      es::simd<float, 32> hidden(0.f);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const es::simd<float, 32> x = es::block_load<bf16, 32>(res + (row * 4 + s) * H + j);
        hidden += x * mix[row].pre[s];
      }
      sum += hidden * es::block_load<float, 32>(conf_proj + j);
    }
    if (lane < width / 32) {
      const int prev = markov_previous(row, r, anchor, tokens);
      const es::simd<float, 32> latent = es::block_load<bf16, 32>(w1 + prev * width + lane * 32);
      sum += latent * es::block_load<float, 32>(conf_proj + H + lane * 32);
    }
    es::slm_scalar_store<float>(lane * sizeof(float), es::reduce<float>(sum, std::plus<>()));
    es::barrier();
    if (lane != 0) return;
    const float logit = es::reduce<float>(es::slm_block_load<float, lanes>(0), std::plus<>());
    const es::simd<float, 1> e = es::exp(es::simd<float, 1>(-logit));
    const float conf = 1.f / (1.f + float(e[0]));
    confidence[row] = conf;
    const float cut = sample_dev ? sample_dev[slot].conf_cutoff : 0.f;
    early_state[slot] = (!(cut > 0.f) || conf >= cut) ? 1u : 0u;
  });
}

template <bool Stochastic>
inline es::simd<uint32_t, 16> beam_pack_tile(es::simd<float, 16> raw, const es::simd<float, 16> &gumbel,
                                             uint32_t tok_base, const MarkovSampleParams &sp) SYCL_ESIMD_FUNCTION {
  es::simd<float, 16> v_scaled = raw;
  if constexpr (Stochastic) {
    if (sp.inv_temp > 0.f) v_scaled *= sp.inv_temp;
  }
  const es::simd<uint32_t, 16> vbits = v_scaled.bit_cast_view<uint32_t>().read();
  const auto non_fin = (vbits & 0x7f800000u) == 0x7f800000u;
  es::simd<float, 16> v_fin = v_scaled;
  v_fin.merge(-INFINITY, non_fin);
  const float tmax = es::hmax<float>(v_fin);
  float tsum = 0.f;
  if ((std::bit_cast<uint32_t>(tmax) & 0x7f800000u) != 0x7f800000u) {
    es::simd<float, 16> ex = es::exp(v_fin - tmax);
    ex.merge(0.f, non_fin);
    tsum = es::reduce<float>(ex, std::plus<>());
  }
  es::simd<uint32_t, 16> scores;
  if constexpr (Stochastic) {
    es::simd<float, 16> v_rank = v_scaled;
    if (sp.inv_temp > 0.f) v_rank += gumbel;
    scores = order_scores(v_rank);
  } else {
    (void)gumbel;
    scores = order_scores(v_scaled);
  }
  es::simd<uint32_t, 16> ids = 0xfffffffeu - es::simd<uint32_t, 16>(tok_base, 1u);
  es::simd<uint32_t, 16> out(0u);
#pragma unroll
  for (int i = 0; i < markov_beam_top; ++i) {
    const uint32_t peak = es::hmax<uint32_t>(scores);
    auto tied = ids;
    tied.merge(0u, scores != peak);
    const uint32_t winner = es::hmax<uint32_t>(tied);
    const auto hit = ids == winner;
    float w_raw = 0.f;
    if constexpr (Stochastic) {
      es::simd<float, 16> sel(0.f);
      sel.merge(v_scaled, hit);
      w_raw = es::reduce<float>(sel, std::plus<>());
    } else {
      w_raw = markov_score_from_order(peak);
    }
    out[i] = peak;
    out[4 + i] = winner;
    out[8 + i] = std::bit_cast<uint32_t>(w_raw);
    scores.merge(0u, hit);
    ids.merge(0u, hit);
  }
  out[12] = std::bit_cast<uint32_t>(tmax);
  out[13] = std::bit_cast<uint32_t>(tsum);
  return out;
}

// Score M=4 active Markov beam prefixes in one fused pass over prefiltered tiles
// (16 WGs x 4 lanes = 64 tiles; stages up to 4 W1 vectors in SLM and calls dot_tile_i8<1/4>
// so each W2 tile, w2_scale, logits tile, and Gumbel draw is read once across all beams).
template <bool Stochastic = false>
inline void score_prefiltered_beam(sycl::queue &q, int r, const int32_t *anchor, const MarkovBeamState *state,
                                   const bf16 *w1, const int8_t *w2, const float *w2_scale, const float *logits,
                                   const int32_t *cand_tiles, int prefilter_tiles, int card, uint32_t *partial,
                                   const MarkovSampleParams *sample_dev = nullptr) {
  constexpr int groups = markov_groups, items = 4, wgs = groups / items, vocab = DSpark::vocab / 4;
  const int base = card * vocab;
  q.parallel_for<DSparkMarkovBeamTopK<Stochastic>>(
      sycl::nd_range<1>(size_t(wgs) * items, items),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<markov_beam_width * markov_width * sizeof(bf16)>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int lane = it.get_local_id(0);
    const int l = it.get_group(0) * items + lane;
    const int active = r == 0 ? 1 : state->active_beams;
    if (active <= 0) return;
#pragma unroll
    for (int m = 0; m < markov_beam_width; ++m) {
      if (m == 0 || active > 1) {
        const int prev = r == 0 ? anchor[0] : state->prev_tok[m < active ? m : 0];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int off = (lane * 4 + c) * 16;
          const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + size_t(prev) * markov_width + off);
          es::slm_block_store<bf16, 16>(static_cast<uint32_t>((m * markov_width + off) * 2), lat);
        }
      }
    }
    es::barrier();
    if (l >= prefilter_tiles) {
      es::simd<uint32_t, 16> empty(0u);
      empty[12] = 0xff800000u;  // -INFINITY
#pragma unroll
      for (int m = 0; m < markov_beam_width; ++m) {
        if (m < active)
          es::block_store<uint32_t, 16>(partial + (size_t(m) * groups + l) * 16, empty,
                                        es::properties{es::alignment<16>});
      }
      return;
    }
    const int t = cand_tiles[r * prefilter_tiles + l];
    const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
    const es::simd<float, 16> base_log = es::block_load<float, 16>(logits + size_t(r) * vocab + size_t(t) * 16);
    MarkovSampleParams sp{};
    es::simd<float, 16> gumbel(0.f);
    if constexpr (Stochastic) {
      if (sample_dev && sample_dev->inv_temp > 0.f) {
        sp = *sample_dev;
        gumbel = esimd_gumbel_16(sp.seed, sp.pos + static_cast<uint64_t>(r), static_cast<uint32_t>(base + t * 16));
      }
    }
    const uint32_t tok_base = static_cast<uint32_t>(base + t * 16);
    if (active == 1) {
      const es::simd<float, 16> dot = dot_tile_i8<1>(w2 + markov_i8_tile(t), 0u);
      const es::simd<uint32_t, 16> out = beam_pack_tile<Stochastic>(dot * sc + base_log, gumbel, tok_base, sp);
      es::block_store<uint32_t, 16>(partial + size_t(l) * 16, out, es::properties{es::alignment<16>});
    } else {
      es::simd<float, markov_beam_width * 16> dot = dot_tile_i8<markov_beam_width>(w2 + markov_i8_tile(t), 0u);
#pragma unroll
      for (int m = 0; m < markov_beam_width; ++m) {
        if (m < active) {
          const es::simd<float, 16> dm = dot.template select<16, 1>(m * 16);
          const es::simd<uint32_t, 16> out = beam_pack_tile<Stochastic>(dm * sc + base_log, gumbel, tok_base, sp);
          es::block_store<uint32_t, 16>(partial + (size_t(m) * groups + l) * 16, out,
                                        es::properties{es::alignment<16>});
        }
      }
    }
  });
}

// Full-vocab fused M=4 Markov beam scoring over all L2-resident W2 tiles (no prefilter pruning).
// Emits the exact [4][64][16] partial layout consumed by beam_merge.
template <bool Stochastic = false>
inline void score_full_beam(sycl::queue &q, int r, const int32_t *anchor, const MarkovBeamState *state,
                            const bf16 *w1, const int8_t *w2, const float *w2_scale, const float *logits,
                            int card, uint32_t *partial, const MarkovSampleParams *sample_dev = nullptr) {
  constexpr int groups = markov_groups, items = 16;
  constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16;
  constexpr uint32_t w1_slm_bytes = markov_beam_width * markov_width * sizeof(bf16);
  constexpr uint32_t part_slm_bytes = markov_beam_width * items * 16 * sizeof(uint32_t);
  const int base = card * vocab;
  q.parallel_for<DSparkMarkovBeamFull<Stochastic>>(
      sycl::nd_range<1>(size_t(groups) * items, items),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<w1_slm_bytes + part_slm_bytes>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int group = it.get_group(0), lane = it.get_local_id(0);
    const uint32_t zero = static_cast<uint32_t>(r < 0);
    const int active = r == 0 ? 1 : state->active_beams;
    if (active <= 0) return;
#pragma unroll
    for (int m = 0; m < markov_beam_width; ++m) {
      if (m == 0 || active > 1) {
        const int prev = r == 0 ? anchor[0] : state->prev_tok[m < active ? m : 0];
        const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + size_t(prev) * markov_width + lane * 16);
        es::slm_block_store<bf16, 16>(static_cast<uint32_t>((m * markov_width + lane * 16) * 2), lat);
      }
    }
    es::barrier();
    MarkovSampleParams sp{};
    if constexpr (Stochastic) {
      if (sample_dev && sample_dev->inv_temp > 0.f) sp = *sample_dev;
    }
    es::simd<uint32_t, 16> acc[markov_beam_width];
#pragma unroll
    for (int m = 0; m < markov_beam_width; ++m) {
      acc[m] = 0u;
      acc[m][12] = 0xff800000u;  // -INFINITY
    }
    bool first_tile = true;
    for (int t = group * items + lane; t < tiles; t += groups * items) {
      const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
      const es::simd<float, 16> base_log = es::block_load<float, 16>(logits + size_t(r) * vocab + size_t(t) * 16);
      es::simd<float, 16> gumbel(0.f);
      if constexpr (Stochastic) {
        if (sp.inv_temp > 0.f)
          gumbel = esimd_gumbel_16(sp.seed, sp.pos + static_cast<uint64_t>(r), static_cast<uint32_t>(base + t * 16));
      }
      const uint32_t tok_base = static_cast<uint32_t>(base + t * 16);
      if (active == 1) {
        const es::simd<float, 16> dot = dot_tile_i8<1>(w2 + markov_i8_tile(t), 0u);
        const es::simd<uint32_t, 16> cur = beam_pack_tile<Stochastic>(dot * sc + base_log, gumbel, tok_base, sp);
        acc[0] = first_tile ? cur : beam_merge_16(acc[0], cur, zero);
      } else {
        es::simd<float, markov_beam_width * 16> dot = dot_tile_i8<markov_beam_width>(w2 + markov_i8_tile(t), 0u);
#pragma unroll
        for (int m = 0; m < markov_beam_width; ++m) {
          if (m < active) {
            const es::simd<float, 16> dm = dot.template select<16, 1>(m * 16);
            const es::simd<uint32_t, 16> cur = beam_pack_tile<Stochastic>(dm * sc + base_log, gumbel, tok_base, sp);
            acc[m] = first_tile ? cur : beam_merge_16(acc[m], cur, zero);
          }
        }
      }
      first_tile = false;
    }
#pragma unroll
    for (int m = 0; m < markov_beam_width; ++m) {
      if (m < active)
        es::slm_block_store<uint32_t, 16>(w1_slm_bytes + static_cast<uint32_t>((m * items + lane) * 64), acc[m]);
    }
    es::barrier();
    if (lane >= active) return;
    uint32_t bsc[4]{}, bid[4]{};
    float braw[4]{};
    float bmax = -INFINITY, bsum = 0.f;
    for (int l = 0; l < items; ++l) {
      const es::simd<uint32_t, 16> w =
          es::slm_block_load<uint32_t, 16>(w1_slm_bytes + static_cast<uint32_t>((lane * items + l) * 64));
      beam_combine_lse(bmax, bsum, std::bit_cast<float>(uint32_t(w[12])), std::bit_cast<float>(uint32_t(w[13])), zero);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        beam_insert_top4(bsc, bid, braw, w[k], w[4 + k], std::bit_cast<float>(uint32_t(w[8 + k])));
    }
    es::simd<uint32_t, 16> packed(0u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      packed[k] = bsc[k];
      packed[4 + k] = bid[k];
      packed[8 + k] = std::bit_cast<uint32_t>(braw[k]);
    }
    packed[12] = std::bit_cast<uint32_t>(bmax);
    packed[13] = std::bit_cast<uint32_t>(bsum);
    es::block_store<uint32_t, 16>(partial + (size_t(lane) * groups + group) * 16, packed,
                                  es::properties{es::alignment<16>});
  });
}

// Merge M=4 beam partials across up to 64 prefiltered tiles (4-way parallel sub-reduction per beam,
// 16 ESIMD threads in 1 WG -> 16 tiles/thread instead of 64) and 4 TP4 cards (2-hop XOR),
// update next beam prefixes identically on every card, and append beam tree candidates.
// All 4 cards always run the single-thread 64-word PickWire exchange and advance *wire.step
// in lockstep (including after early-exit) so no card can skip a hop or desync parity.
inline void beam_merge(sycl::queue &q, int r, const int32_t *anchor, const kernels::PickWire &wire,
                       const uint32_t *partial, MarkovBeamState *state, int32_t *tokens, int32_t *runner_up,
                       float *margin, const MarkovSampleParams *sample_dev = nullptr,
                       int group_limit = markov_groups) {
  namespace mail = kernels::mail;
  constexpr int groups = markov_groups;
  constexpr int subs = 4;
  constexpr int wg = markov_beam_width * subs;
  constexpr uint32_t sub_slm_bytes = wg * 16 * sizeof(uint32_t);
  constexpr uint32_t msg_slm_bytes = markov_beam_width * 16 * sizeof(uint32_t);
  constexpr int half = kernels::kPickWireWords / 2;
  static_assert(markov_beam_width * 16 == 64 && 64 <= half);
  const int limit = (group_limit > 0 && group_limit < groups) ? group_limit : groups;
  q.parallel_for<DSparkBeamMerge>(sycl::nd_range<1>(wg, wg),
                                  [wire, partial, state, anchor, tokens, runner_up, margin, sample_dev, r, limit](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<sub_slm_bytes + msg_slm_bytes>();
    const int tid = it.get_local_id(0);
    const int b = tid / subs, sub = tid % subs;
    const uint32_t zero = static_cast<uint32_t>(r < 0);
    const int prev_active = r == 0 ? 1 : state->active_beams;
    es::simd<uint32_t, 16> packed(0u);
    packed[12] = 0xff800000u;  // -INFINITY
    if (b < prev_active) {
      uint32_t bsc[4]{}, bid[4]{};
      float braw[4]{};
      float bmax = -INFINITY, bsum = 0.f;
      for (int l = sub; l < limit; l += subs) {
        const es::simd<uint32_t, 16> w =
            es::block_load<uint32_t, 16>(partial + (size_t(b) * groups + l) * 16, es::properties{es::alignment<16>});
        beam_combine_lse(bmax, bsum, std::bit_cast<float>(uint32_t(w[12])), std::bit_cast<float>(uint32_t(w[13])), zero);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          beam_insert_top4(bsc, bid, braw, w[k], w[4 + k], std::bit_cast<float>(uint32_t(w[8 + k])));
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        packed[k] = bsc[k];
        packed[4 + k] = bid[k];
        packed[8 + k] = std::bit_cast<uint32_t>(braw[k]);
      }
      packed[12] = std::bit_cast<uint32_t>(bmax);
      packed[13] = std::bit_cast<uint32_t>(bsum);
    }
    es::slm_block_store<uint32_t, 16>(static_cast<uint32_t>(tid * 64), packed, es::properties{es::alignment<16>});
    es::barrier();

    if (tid < markov_beam_width) {
      es::simd<uint32_t, 16> acc = es::slm_block_load<uint32_t, 16>(static_cast<uint32_t>((tid * subs) * 64));
      if (tid < prev_active) {
#pragma unroll
        for (int s = 1; s < subs; ++s) {
          const es::simd<uint32_t, 16> nxt =
              es::slm_block_load<uint32_t, 16>(static_cast<uint32_t>((tid * subs + s) * 64));
          acc = beam_merge_16(acc, nxt, zero);
        }
      }
      es::slm_block_store<uint32_t, 16>(sub_slm_bytes + static_cast<uint32_t>(tid * 64), acc,
                                        es::properties{es::alignment<16>});
    }
    es::barrier();

    if (tid != 0) return;

    const int offset = (*wire.step & 1) * half;
    es::simd<uint32_t, 64> msg = es::slm_block_load<uint32_t, 64>(sub_slm_bytes);
    auto hop = [&](uint32_t *peer, int region) SYCL_ESIMD_FUNCTION {
      const int at = offset + region;
      mail::mail_send<64>(peer + at, msg, kernels::kMailEmpty, 0u);
      es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
      es::simd<uint32_t, 64> got =
          mail::mail_take<64>(wire.inbox + at, kernels::kMailEmpty, wire.wait_cycles, wire.error, 0u);
      if (prev_active > 0) {
#pragma unroll
        for (int beam = 0; beam < markov_beam_width; ++beam) {
          const int off = beam * 16;
          msg.select<16, 1>(off) = beam_merge_16(es::simd<uint32_t, 16>(msg.select<16, 1>(off)),
                                                 es::simd<uint32_t, 16>(got.select<16, 1>(off)), zero);
        }
      }
    };
    hop(wire.peer_inbox, 0);
    hop(wire.peer2_inbox, kernels::kPickWireWords);
    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();

    if (prev_active <= 0) {
      tokens[r] = DSpark::mask;
      runner_up[r] = DSpark::mask;
      state->main_margin[r] = 0.f;
      if (margin) margin[r] = 0.f;
      ++*wire.step;
      return;
    }
    if (r == 0) {
      state->cands[0] = {anchor[0], -1, 0, 0, 1.f, 1.f, 0.f};
      state->cand_count = 1;
      state->stopped_depth = 0;
      state->prev_cand[0] = 0;
      state->beam_cum_prob[0] = 1.f;
    }
    const int start_cand = state->cand_count;
#pragma unroll
    for (int beam = 0; beam < markov_beam_width; ++beam) {
      if (beam >= prev_active) continue;
      es::simd<uint32_t, 16> w = msg.select<16, 1>(beam * 16);
      const float gmax = std::bit_cast<float>(uint32_t(w[12]));
      const float gsum = std::bit_cast<float>(uint32_t(w[13]));
      const bool gmax_fin = (uint32_t(w[12]) & 0x7f800000u) != 0x7f800000u;
      const float inv_sum = (gsum > 0.f && gmax_fin) ? (1.f / gsum) : 0.f;
      const es::simd<float, 4> raw4 = w.select<4, 1>(8).bit_cast_view<float>().read();
      const es::simd<float, 4> probs = es::exp(raw4 - gmax) * inv_sum;
      if (beam == 0) {
        tokens[r] = markov_token(w[4]);
        runner_up[r] = markov_token(w[5]);
        state->main_margin[r] = float(raw4[0]) - float(raw4[1]);
        if (margin) margin[r] = state->main_margin[r];
      }
      const int16_t par_cand = state->prev_cand[beam];
      const float par_cum = state->beam_cum_prob[beam];
      int8_t sib = 0;
      for (int k = 0; k < markov_beam_top; ++k) {
        if (w[4 + k] == 0u || state->cand_count >= markov_beam_max_cand) continue;
        const bool raw_fin = (uint32_t(w[8 + k]) & 0x7f800000u) != 0x7f800000u;
        const float sp = (inv_sum > 0.f && raw_fin) ? float(probs[k]) : 0.f;
        state->cands[state->cand_count++] = {markov_token(w[4 + k]), par_cand, static_cast<int8_t>(r + 1), sib++,
                                             sp, par_cum * sp, float(raw4[k])};
      }
    }
    int next_active = 0;
    const int depth_cap = (sample_dev && sample_dev->max_beam_depth > 0) ? sample_dev->max_beam_depth : 0;
    const bool is_stoch = sample_dev && sample_dev->inv_temp > 0.f;
    const float drop_cut = (!is_stoch && sample_dev && sample_dev->beam0_drop_cut > 0.f) ? sample_dev->beam0_drop_cut : 0.f;
    const bool hit_depth_cap = depth_cap > 0 && (r + 1) >= depth_cap;
    bool beam0_drop = false;
    if (!hit_depth_cap && drop_cut > 0.f && state->cand_count > start_cand &&
        state->cands[start_cand].parent == state->prev_cand[0]) {
      beam0_drop = markov_beam0_sharp_drop(r, state->cands[start_cand].step_prob, state->beam_cum_prob[0], drop_cut);
      if (beam0_drop && r == 1) {
        const float alt_floor = drop_cut * 1.5f;
        for (int i = start_cand + 1; i < state->cand_count; ++i) {
          if (state->cands[i].step_prob >= drop_cut && state->cands[i].cum_prob >= alt_floor) {
            beam0_drop = false;
            break;
          }
        }
      }
    }
    if (!hit_depth_cap && !beam0_drop && state->cand_count > start_cand) {
      const float cut = (sample_dev && sample_dev->conf_cutoff > 0.f) ? sample_dev->conf_cutoff : 0.f;
      int c0 = start_cand, c1 = -1, c2 = -1, c3 = -1;
      if (!(cut > 0.f) || state->cands[c0].step_prob >= cut) {
        next_active = 1;
      } else {
        c0 = -1;
      }
      const float sec_cum_cut = cut * 0.125f;
      for (int slot = next_active; slot < markov_beam_width; ++slot) {
        int best_i = -1;
        float best_p = -1.f;
        for (int i = start_cand; i < state->cand_count; ++i) {
          if (i == c0 || i == c1 || i == c2 || i == c3) continue;
          const float cp = state->cands[i].cum_prob;
          if (cut > 0.f && (!(state->cands[i].step_prob >= cut) || !(cp >= sec_cum_cut))) continue;
          if (best_i < 0 || cp > best_p) {
            best_i = i;
            best_p = cp;
          }
        }
        if (best_i < 0 || !(best_p > 0.f)) break;
        if (slot == 0) c0 = best_i;
        else if (slot == 1) c1 = best_i;
        else if (slot == 2) c2 = best_i;
        else c3 = best_i;
        ++next_active;
      }
      const int chosen[markov_beam_width] = {c0, c1, c2, c3};
#pragma unroll
      for (int j = 0; j < markov_beam_width; ++j) {
        const int idx = chosen[j];
        if (idx >= 0) {
          state->prev_tok[j] = state->cands[idx].token;
          state->prev_cand[j] = static_cast<int16_t>(idx);
          state->beam_cum_prob[j] = state->cands[idx].cum_prob;
        }
      }
    }
    state->active_beams = next_active;
    if (next_active == 0 && state->stopped_depth == 0) state->stopped_depth = r + 1;
    ++*wire.step;
  });
}

inline void beam_tree(sycl::queue &q, const int32_t *anchor, const MarkovBeamState *state, int max_nodes,
                      MarkovBeamTree *out_tree, const MarkovSampleParams *sample_dev = nullptr) {
  q.parallel_for<DSparkBeamTree>(sycl::range<1>(1), [=](sycl::id<1>) {
    const bool preserve_order = sample_dev && sample_dev->inv_temp > 0.f;
    const int depth_cap = (sample_dev && sample_dev->max_beam_depth > 0) ? sample_dev->max_beam_depth : 0;
    const float drop_cut = (!preserve_order && sample_dev && sample_dev->beam0_drop_cut > 0.f)
                               ? sample_dev->beam0_drop_cut
                               : 0.f;
    build_markov_beam_tree(state->cands, state->cand_count, anchor[0], max_nodes, *out_tree, preserve_order,
                           depth_cap, drop_cut);
  });
}
}  // namespace markov_detail

inline void markov_confidence(sycl::queue &q, int rows, int depth, const int32_t *anchor, const int32_t *tokens,
                              const sycl::ext::oneapi::bfloat16 *w1, const sycl::ext::oneapi::bfloat16 *res,
                              const kernels::MhcMix *mix, const float *conf_proj, float *confidence,
                              const MarkovBeamState *beam_state = nullptr) {
  namespace es = sycl::ext::intel::esimd;
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int lanes = 32, width = markov_width;
  q.parallel_for<DSparkConfidence>(sycl::nd_range<1>(size_t(rows) * lanes, lanes),
                                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<lanes * sizeof(float)>();
    const int row = it.get_group(0), lane = it.get_local_id(0);
    if (beam_state && beam_state->stopped_depth > 0 && (row % depth) >= beam_state->stopped_depth) {
      if (lane == 0) confidence[row] = 0.f;
      return;
    }
    es::simd<float, 32> sum(0.f);
    for (int j = lane * 32; j < H; j += lanes * 32) {
      es::simd<float, 32> hidden(0.f);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const es::simd<float, 32> x = es::block_load<bf16, 32>(res + (row * 4 + s) * H + j);
        hidden += x * mix[row].pre[s];
      }
      sum += hidden * es::block_load<float, 32>(conf_proj + j);
    }
    if (lane < width / 32) {
      const int prev = markov_previous(row, row % depth, anchor, tokens);
      const es::simd<float, 32> latent = es::block_load<bf16, 32>(w1 + prev * width + lane * 32);
      sum += latent * es::block_load<float, 32>(conf_proj + H + lane * 32);
    }
    es::slm_scalar_store<float>(lane * sizeof(float), es::reduce<float>(sum, std::plus<>()));
    es::barrier();
    if (lane != 0) return;
    const float logit = es::reduce<float>(es::slm_block_load<float, lanes>(0), std::plus<>());
    const es::simd<float, 1> e = es::exp(es::simd<float, 1>(-logit));
    confidence[row] = 1.f / (1.f + float(e[0]));
  });
}

inline void markov(sycl::queue &q, int card, int rows, int depth, const int32_t *anchor,
                   const sycl::ext::oneapi::bfloat16 *w1, const int8_t *w2, const float *w2_scale,
                   const float *logits, const kernels::PickWire &wire, int32_t *tokens, void *scratch,
                   const sycl::ext::oneapi::bfloat16 *res, const kernels::MhcMix *mix, const float *conf_proj,
                   float *confidence, int32_t *runner_up, int32_t *cand_tiles = nullptr,
                   int prefilter_tiles = 0, bool stochastic = false, const MarkovSampleParams *sample_dev = nullptr,
                   float *margin = nullptr, uint32_t *early_state = nullptr, bool prefiltered_ready = false) {
  namespace es = sycl::ext::intel::esimd;
  namespace mail = kernels::mail;
  static constexpr int groups = markov_groups;
  static constexpr int half = kernels::kPickWireWords / 2, peers = half / 32;
  static_assert(peers * 2 >= kernels::kSegs16);
  const int slots = rows / depth;
  auto *partial = static_cast<uint32_t *>(scratch);
  const int pf_tiles = (prefilter_tiles > 0 && cand_tiles)
                           ? markov_prefilter_clamp(prefilter_tiles, (DSpark::vocab / 4) / 16)
                           : 0;
  if (pf_tiles > 0 && !prefiltered_ready)
    markov_detail::prefilter(q, rows, logits, pf_tiles, cand_tiles);
  for (int r = 0; r < depth; ++r) {
    if (early_state) {
      markov_detail::step_confidence(q, slots, depth, r, anchor, tokens, w1, res, mix, conf_proj, confidence,
                                     sample_dev, early_state);
    }
    if (pf_tiles > 0) {
      if (stochastic)
        markov_detail::score_prefiltered<true>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits,
                                               cand_tiles, pf_tiles, card, partial, sample_dev, early_state);
      else
        markov_detail::score_prefiltered<false>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits,
                                                cand_tiles, pf_tiles, card, partial, nullptr, early_state);
    } else if (!stochastic && slots >= 5) {
      markov_detail::score<8, false>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial,
                                     nullptr, early_state);
    } else if (slots >= 2) {
      if (stochastic)
        markov_detail::score<4, true>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial,
                                      sample_dev, early_state);
      else
        markov_detail::score<4, false>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial,
                                       nullptr, early_state);
    } else {
      if (stochastic)
        markov_detail::score<1, true>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial,
                                      sample_dev, early_state);
      else
        markov_detail::score<1, false>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial,
                                       nullptr, early_state);
    }

    // One work-group owns the draft pick parity. Each 128-byte mailbox
    // message carries one or two slots, so 16 slots fit in a single hop.
    const size_t active = std::min(slots, peers);
    q.parallel_for<DSparkMerge>(sycl::nd_range<1>(active, active),
        [wire, slots, partial, tokens, runner_up, margin, early_state, depth, r](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int item = it.get_local_id(0);
      if (early_state) {
        uint32_t any_live = 0u;
        for (int s = 0; s < slots; ++s) any_live |= early_state[s];
        if (!any_live) {
          for (int s = item; s < slots; s += peers) {
            tokens[s * depth + r] = DSpark::mask;
            runner_up[s * depth + r] = DSpark::mask;
            if (margin) margin[s * depth + r] = 0.f;
          }
          return;
        }
      }
      const int offset = (*wire.step & 1) * half + item * 32;
      es::simd<uint32_t, 32> best(0u);
      for (int s = item; s < slots; s += peers) {
        if (early_state && early_state[s] == 0u) continue;
        const auto *p = partial + s * 4 * groups;
        best.select<4, 1>(s / peers * 4) = markov_detail::top2(es::block_load<uint32_t, 2 * groups>(p),
                                                                 es::block_load<uint32_t, 2 * groups>(p + 2 * groups));
      }
      auto hop = [&](uint32_t *peer, int region) SYCL_ESIMD_FUNCTION {
        const int at = offset + region;
        mail::mail_send<32>(peer + at, best, kernels::kMailEmpty, 0u);
        es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
        auto got = mail::mail_take<32>(wire.inbox + at, kernels::kMailEmpty, wire.wait_cycles, wire.error, 0u);
        for (int s = item; s < slots; s += peers) {
          const int j = s / peers * 4;
          best.select<4, 1>(j) = markov_detail::combine(best.select<4, 1>(j), got.select<4, 1>(j));
        }
      };
      hop(wire.peer_inbox, 0);
      hop(wire.peer2_inbox, kernels::kPickWireWords);
      es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
      for (int s = item; s < slots; s += peers) {
        const int j = s / peers * 4;
        if (early_state && early_state[s] == 0u) {
          tokens[s * depth + r] = DSpark::mask;
          runner_up[s * depth + r] = DSpark::mask;
          if (margin) margin[s * depth + r] = 0.f;
        } else {
          tokens[s * depth + r] = markov_token(best[j + 2]);
          runner_up[s * depth + r] = markov_token(best[j + 3]);
          if (margin) margin[s * depth + r] = markov_score_from_order(best[j + 0]) - markov_score_from_order(best[j + 1]);
        }
      }
      es::barrier();
      if (item == 0) ++*wire.step;
    });
  }

  // conf_proj consumes the pre-normalization collapse and the previous
  // latent. Neither input is vocabulary-sharded.
  if (early_state || card != 0) return;
  markov_confidence(q, rows, depth, anchor, tokens, w1, res, mix, conf_proj, confidence);
}

// B=1 M=4 Markov beam expansion (prefiltered or full-vocab when prefilter_tiles == 0)
// populating beam_state on all TP4 cards and optionally emitting MarkovBeamTree on GPU
// (pass out_tree == nullptr to build the tree on host from copied beam_state).
inline void markov_beam(sycl::queue &q, int card, int depth, const int32_t *anchor,
                        const sycl::ext::oneapi::bfloat16 *w1, const int8_t *w2, const float *w2_scale,
                        const float *logits, const kernels::PickWire &wire, int32_t *tokens, void *scratch,
                        const sycl::ext::oneapi::bfloat16 *res, const kernels::MhcMix *mix, const float *conf_proj,
                        float *confidence, int32_t *runner_up, int32_t *cand_tiles, int prefilter_tiles,
                        MarkovBeamState *beam_state, MarkovBeamTree *out_tree, int max_nodes,
                        bool stochastic = false, const MarkovSampleParams *sample_dev = nullptr,
                        float *margin = nullptr, bool prefiltered_ready = false) {
  auto *partial = static_cast<uint32_t *>(scratch);
  const int pf_tiles = (prefilter_tiles > 0 && cand_tiles)
                           ? markov_prefilter_clamp(prefilter_tiles, (DSpark::vocab / 4) / 16)
                           : 0;
  if (pf_tiles > 0 && !prefiltered_ready) markov_detail::prefilter(q, depth, logits, pf_tiles, cand_tiles);
  const int merge_limit = pf_tiles > 0 ? pf_tiles : markov_groups;
  for (int r = 0; r < depth; ++r) {
    if (pf_tiles > 0) {
      if (stochastic)
        markov_detail::score_prefiltered_beam<true>(q, r, anchor, beam_state, w1, w2, w2_scale, logits, cand_tiles,
                                                    pf_tiles, card, partial, sample_dev);
      else
        markov_detail::score_prefiltered_beam<false>(q, r, anchor, beam_state, w1, w2, w2_scale, logits, cand_tiles,
                                                     pf_tiles, card, partial);
    } else {
      if (stochastic)
        markov_detail::score_full_beam<true>(q, r, anchor, beam_state, w1, w2, w2_scale, logits, card, partial,
                                             sample_dev);
      else
        markov_detail::score_full_beam<false>(q, r, anchor, beam_state, w1, w2, w2_scale, logits, card, partial);
    }
    markov_detail::beam_merge(q, r, anchor, wire, partial, beam_state, tokens, runner_up, margin, sample_dev,
                              merge_limit);
  }
  if (card != 0) return;
  if (out_tree) markov_detail::beam_tree(q, anchor, beam_state, max_nodes, out_tree, sample_dev);
  if (confidence) markov_confidence(q, depth, depth, anchor, tokens, w1, res, mix, conf_proj, confidence, beam_state);
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
