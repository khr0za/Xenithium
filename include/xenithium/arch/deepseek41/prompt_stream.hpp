// Xenithium · deepseek41: the switches and planners of the prompt group's stream path (model_group.cpp).
//   XEN_DS_PROMPT_STREAM            unset: on by default for resident PP2/TP8 and cold MXFP4 PP2/TP8 when VRAM
//                                   allows, off for other cold-tier loads (no hot-set VRAM reserved). 1: also enables
//                                   cold expert ring streaming (moe_rows_picks). 0: disables streaming.
//   XEN_DS_PROMPT_STREAM_MIB        VRAM per card for the ring and the stream's buffers (default 1536, or 1024 for
//                                   auto cold MXFP4); taken out of the hot-set budget at load when cold streaming is on
//   XEN_DS_PROMPT_STREAM_EXPERTS    expert passes (one sort of a call's picks), else row passes; defaults on for
//                                   resident grouped XMX and cold MXFP4 streaming unless explicitly set to 0
//   XEN_DS_PROMPT_STREAM_OVERLAP=1  the ring copies on the copy engine, else on the compute queue (defaults on for
//                                   cold MXFP4 streaming unless explicitly set to 0)
//   XEN_DS_PROMPT_STREAM_XCHG=1     the stream path stays on with the live expert exchange (the hot tables are rebuilt at
//                                   each group call); defaults on for cold MXFP4 streaming unless explicitly set to 0
//   XEN_DS_PROMPT_STREAM_PASS       rows per pass (default 512, at least 32)
//   XEN_DS_PROMPT_STREAM_RATIO      a layer streams when its cold pairs >= RATIO x its cold experts (default 12, or 3
//                                   for auto cold MXFP4 unless explicitly set)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

struct ResidentPrompt {
  int rows = 0, pass = 0;
  size_t group_bytes = 0, stream_bytes = 0, wire_room = 0;
};

// Charge both allocations to the same free-space reading. Prefer a full
// expert pass over reading the weights again to finish a larger group.
template <class GroupBytes, class StreamBytes>
ResidentPrompt fit_resident_prompt(int target, int step, int pass_limit, size_t group_cap, size_t stream_cap,
                                   size_t room, GroupBytes group_bytes, StreamBytes stream_bytes) {
  for (int steps = target / step; steps; steps /= 2) {
    const int rows = steps * step;
    const size_t group = group_bytes(rows);
    if (group > group_cap || group > room) continue;
    const int pass = pass_limit ? std::min(rows, pass_limit) : rows;
    const size_t stream = stream_bytes(rows, pass);
    const size_t left = std::min(stream_cap, room - group);
    if (stream <= left) return {rows, pass, group, stream, left - stream};
  }
  return {};
}

// When expert passes are active and no explicit XEN_DS_PROMPT_STREAM_PASS limit was set, step `pass` down
// (rows -> rows/2 -> rows/4, floored at min(rows, 1024), or 256 for tight <= 1024-row groups) if doing so frees
// enough ring headroom for both the full batched CSA/Engram slab and folded wire reduction buffers (desired_ring_bytes).
// Expert passes still sort all `rows * topk` picks once by expert, so only ~1 boundary expert per pass split is read twice.
template <class StreamBytes>
ResidentPrompt refine_resident_pass(ResidentPrompt plan, int step, bool use_experts, int pass_limit,
                                    size_t desired_ring_bytes, StreamBytes stream_bytes) {
  if (!plan.rows || !use_experts || pass_limit > 0 || plan.wire_room >= desired_ring_bytes || step <= 0) return plan;
  const size_t total_stream_room = plan.stream_bytes + plan.wire_room;
  const int pass_floor = plan.rows <= 1024 ? 256 : 1024;
  const int min_pass = std::max(step, std::min(plan.rows, pass_floor) / step * step);
  for (int cand = (plan.pass / 2 / step) * step; cand >= min_pass; cand = (cand / 2 / step) * step) {
    const size_t sbytes = stream_bytes(plan.rows, cand);
    if (sbytes > total_stream_room) continue;
    plan.pass = cand;
    plan.stream_bytes = sbytes;
    plan.wire_room = total_stream_room - sbytes;
    if (plan.wire_room >= desired_ring_bytes) break;
  }
  return plan;
}

// Batched CSA / Engram / shared-expert prefill chunk caps and shared scratch slab layout (256-byte aligned sub-buffers).
// CSA phases and Engram execute sequentially on each card's in-order queue and share one slab.
inline constexpr int kPrefillCsaMaxBatch = 1024;
inline constexpr int kPrefillEngramMaxBatch = 1024;
inline constexpr int kPrefillSharedMaxBatch = 512;
inline constexpr int kPrefillWireMaxFold = 8;  // 8 x 128 = 1,024-row reductions (180 MiB on TP8 vs 652-720 MiB)

inline constexpr size_t prefill_align256(size_t bytes) { return (bytes + 255u) & ~size_t{255}; }

struct PrefillBatchLayout {
  int csa_rows = 0;
  int eng_rows = 0;
  size_t total_bytes = 0;
  size_t csa_peak_bytes = 0;
  size_t qr_off = 0, win_off = 0, ya_off = 0;
  size_t yx_off = 0, yiq_off = 0;
  size_t idx_cnt_off = 0, idx_score_off = 0, idx_score_bytes = 0;
  size_t yq_off = 0, ol_off = 0, oa_off = 0;
  size_t eng_kv_off = 0, eng_emb_off = 0;
};

struct PrefillBatchSpec {
  int q_rank = 1280;
  int lat = 512;
  int hq = 8;           // this card's attention heads (8 on TP8, 16 on TP4, 32 on TP2)
  int head_group = 8;
  int o_rank = 1024;
  int idx_x_max = 1056; // max csa_index_x_rows (512 + 512 + 32)
  int idx_heads = 32;
  int idx_dim = 128;
  int idx_score_cols = 16384;  // direct-selection score table columns per row (<= kCsaDirectMax)
  int eng_kv_n = 25600; // (4 + 1) * 5120
  int eng_emb = 6144;
  bool has_engram = true;
  bool staged_engram = true;
};

inline PrefillBatchLayout plan_prefill_batch(int csa_rows, int eng_rows, const PrefillBatchSpec &sp) {
  PrefillBatchLayout L;
  L.csa_rows = csa_rows;
  L.eng_rows = sp.has_engram ? eng_rows : 0;
  size_t csa_peak = 0;
  if (L.csa_rows > 0) {
    const size_t R = static_cast<size_t>(L.csa_rows);
    const int hgn = sp.hq / sp.head_group;
    L.qr_off = 0;
    const size_t qr_end = prefill_align256(R * static_cast<size_t>(sp.q_rank) * 2u);
    L.win_off = qr_end;
    const size_t base = qr_end + prefill_align256(R * static_cast<size_t>(sp.lat) * 2u);
    // Prep phase: ya lives past qr + win.
    L.ya_off = base;
    const size_t prep_end = base + prefill_align256(R * static_cast<size_t>(sp.q_rank + sp.lat) * 4u);
    // Index phase: yx + yiq + batched score table live past qr + win (ya is dead).
    L.yx_off = base;
    const size_t yx_end = base + prefill_align256(R * static_cast<size_t>(sp.idx_x_max) * 4u);
    L.yiq_off = yx_end;
    const size_t yiq_end = yx_end + prefill_align256(R * static_cast<size_t>(sp.idx_heads * sp.idx_dim) * 4u);
    L.idx_cnt_off = yiq_end;
    const size_t cnt_end = yiq_end + prefill_align256(R * sizeof(int32_t));
    L.idx_score_off = cnt_end;
    const size_t score_cols = sp.idx_score_cols > 0 ? static_cast<size_t>(sp.idx_score_cols) : 0u;
    const size_t idx_end = cnt_end + prefill_align256(R * score_cols * sizeof(uint32_t));
    // Decode phase: yq + ol live past qr + win; after attention, qr + win + yq are dead so oa reuses offset 0.
    L.yq_off = base;
    const size_t yq_end = base + prefill_align256(R * static_cast<size_t>(sp.hq * sp.lat) * 4u);
    L.ol_off = yq_end;
    const size_t dec_end = yq_end + prefill_align256(R * static_cast<size_t>(sp.hq * sp.lat) * 2u);
    const size_t oa_bytes = prefill_align256(R * static_cast<size_t>(hgn * sp.o_rank) * 2u);
    L.oa_off = oa_bytes <= L.ol_off ? 0 : dec_end;
    const size_t out_end = L.oa_off == 0 ? dec_end : dec_end + oa_bytes;
    csa_peak = std::max({prep_end, idx_end, out_end});
  }
  size_t eng_peak = 0;
  if (L.eng_rows > 0) {
    const size_t Re = static_cast<size_t>(L.eng_rows);
    L.eng_kv_off = 0;
    const size_t kv_end = prefill_align256(Re * static_cast<size_t>(sp.eng_kv_n) * 4u);
    L.eng_emb_off = kv_end;
    // Always reserve eng_emb so GPU IQ4_NL decode writes decoded BF16 rows into the slab.
    eng_peak = kv_end + prefill_align256(Re * static_cast<size_t>(sp.eng_emb) * 2u);
  }
  L.csa_peak_bytes = csa_peak;
  L.total_bytes = std::max(csa_peak, eng_peak);
  if (L.csa_rows > 0 && L.total_bytes > L.idx_score_off) L.idx_score_bytes = L.total_bytes - L.idx_score_off;
  return L;
}

// The attention scratch of a layer that has no index and stores no compressed rows, on batches of twice csa_rows: half the
// launches of its dense projections. It needs no score table, so it fits in the first csa_peak_bytes of the same slab,
// with its own W8A8 scratch after it (the shared one holds csa_rows rows). csa_rows == 0: no room, keep the normal batch.
struct PrefillWideBatch {
  PrefillBatchLayout layout;
  size_t a8_q_off = 0, a8_s_off = 0;
};

inline PrefillWideBatch plan_wide_batch(const PrefillBatchLayout &L, int group_rows, const PrefillBatchSpec &sp, int hidden) {
  const int rows = 2 * L.csa_rows;
  if (L.csa_rows < kPrefillCsaMaxBatch || group_rows < rows) return {};
  PrefillBatchSpec s = sp;
  s.has_engram = false;
  s.idx_x_max = s.idx_heads = s.idx_dim = s.idx_score_cols = 0;
  PrefillWideBatch W;
  W.layout = plan_prefill_batch(rows, 0, s);
  const size_t R = static_cast<size_t>(rows), k = static_cast<size_t>(std::max(hidden, sp.hq * sp.lat));
  W.a8_q_off = prefill_align256(W.layout.total_bytes);
  W.a8_s_off = W.a8_q_off + prefill_align256(R * k);
  const size_t end = W.a8_s_off + prefill_align256((k + 127) / 128 * ((R + 15) / 16 * 16) * sizeof(float));
  return end <= L.csa_peak_bytes ? W : PrefillWideBatch{};
}

// Precomputed 4-row sorted CSA union & mask cache layout (reused across all layers sharing one index source).
// On TP8 and PP2 Stage 0 with 1,024-row Engram enabled, [csa_peak_bytes .. total_bytes) leaves 24.37 MiB inside
// the existing 112 MiB slab, holding the full 4,096-row union cache (10.00 MiB) with 0 B extra VRAM.
struct CsaUnionLayout {
  int q_group = 4;
  int qgroups = 0;
  int max_keys = 0;
  size_t ids_off = 0;
  size_t masks_off = 0;
  size_t counts_off = 0;
  size_t total_bytes = 0;
};

inline constexpr CsaUnionLayout plan_csa_union_cache(int rows, int top_k = 512, int q_group = 4) {
  CsaUnionLayout U;
  U.q_group = q_group;
  if (rows <= 0 || top_k <= 0 || q_group <= 0) return U;
  U.qgroups = (rows + q_group - 1) / q_group;
  U.max_keys = q_group * top_k;
  const size_t n_slots = static_cast<size_t>(U.qgroups) * static_cast<size_t>(U.max_keys);
  U.ids_off = 0;
  const size_t ids_end = prefill_align256(n_slots * sizeof(int32_t));
  U.masks_off = ids_end;
  const size_t masks_end = ids_end + prefill_align256(n_slots * sizeof(uint8_t));
  U.counts_off = masks_end;
  U.total_bytes = masks_end + prefill_align256(static_cast<size_t>(U.qgroups) * sizeof(int32_t));
  return U;
}

// Balanced contiguous query-row shard for TP-sharded CSA index scoring (TP8 / TP4 / TP2).
struct CsaIndexShard {
  int r0 = 0;
  int r1 = 0;
  int count = 0;
};

inline constexpr CsaIndexShard csa_index_shard(int rows, int rank, int world) {
  if (rows <= 0 || world <= 0 || rank < 0 || rank >= world) return {};
  const int r0 = static_cast<int>((static_cast<int64_t>(rank) * rows) / world);
  const int r1 = static_cast<int>((static_cast<int64_t>(rank + 1) * rows) / world);
  return {r0, r1, r1 - r0};
}

// PP2 prompt pipeline microbatch sizing: 256 rows for prompts <= 2,048 tokens (cuts the 2-stage
// bubble from 33%->20% at 1K and 20%->11.1% at 2K), and 512 rows for 4K-16K prompts (cuts 8K
// bubble from 11.1%->5.9% and 16K bubble from 5.9%->3.0% with zero cross-socket Hop-3 allreduces).
inline constexpr int kPp2ShortMicrobatch = 256;
inline constexpr int kPp2ShortMaxTokens = 2048;
inline constexpr int kPp2LongMicrobatch = 512;

inline constexpr int pp2_prompt_microbatch(int n, int group_rows, int step_cap = 32) {
  if (group_rows <= 0) return 0;
  const int target = n <= kPp2ShortMaxTokens ? kPp2ShortMicrobatch : kPp2LongMicrobatch;
  const int cap = std::min(group_rows, target);
  if (step_cap > 0 && cap >= step_cap) return (cap / step_cap) * step_cap;
  return cap;
}

// Cold PP2 prompt pipeline microbatch sizing: 512 rows for prompts <= 2,048 tokens and 1,024 rows for
// 4K-16K prompts, halving cold expert PCIe/DDR4 re-reads on 4K-16K while keeping the 2-stage bubble at 5.9% on 16K.
inline constexpr int kPp2ColdShortMicrobatch = 512;
inline constexpr int kPp2ColdLongMicrobatch = 1024;

inline constexpr int pp2_cold_prompt_microbatch(int n, int group_rows, int step_cap = 32) {
  if (group_rows <= 0) return 0;
  const int target = n <= kPp2ShortMaxTokens ? kPp2ColdShortMicrobatch : kPp2ColdLongMicrobatch;
  const int cap = std::min(group_rows, target);
  if (step_cap > 0 && cap >= step_cap) return (cap / step_cap) * step_cap;
  return cap;
}

// Effective VRAM floor for cold prompt-group allocation when XEN_DS_PROMPT_GROUP_FLOOR_GIB is unset.
// Honors explicit env overrides; otherwise keeps min(3.0, max(0.5, reserve_gib - 0.5)) GiB untouched so
// --reserve 2.0/2.5 cold loads retain >= 1.5/2.0 GiB free while unlocking the prompt group + stream ring.
inline double cold_prompt_floor_gib(double reserve_gib, bool floor_explicit, double explicit_floor_gib) {
  if (floor_explicit) return std::max(0.0, explicit_floor_gib);
  return std::min(3.0, std::max(0.5, reserve_gib - 0.5));
}

// Balanced segment split for PP2 Two-Batch Overlap (TBO) over a multi-slot BatchWindow.
// Never splits a slot's segment and preserves exact row ordering: returns split in [1, n_segs - 1]
// minimizing max(left_rows, right_rows) (tie-breaking on smaller imbalance, then left >= right).
inline constexpr int pp2_split_window_segments(const int *seg_rows, int n_segs) {
  if (!seg_rows || n_segs < 2) return 0;
  int total = 0;
  for (int i = 0; i < n_segs; ++i) total += seg_rows[i];
  int best_split = 1;
  int best_max = total;
  int best_diff = total;
  int left = 0;
  for (int i = 1; i < n_segs; ++i) {
    left += seg_rows[i - 1];
    const int right = total - left;
    const int hi = left > right ? left : right;
    const int diff = left > right ? (left - right) : (right - left);
    if (hi < best_max || (hi == best_max && (diff < best_diff || (diff == best_diff && left >= right)))) {
      best_max = hi;
      best_diff = diff;
      best_split = i;
    }
  }
  return best_split;
}

// Pick the largest batched CSA and Engram chunk sizes (multiples of `step`, capped at 1,024 and `group_rows`)
// whose shared scratch slab fits within `room_bytes`.
inline PrefillBatchLayout fit_prefill_batch(int group_rows, int step, size_t room_bytes, const PrefillBatchSpec &sp) {
  auto cap_mult = [&](int max_rows) {
    const int lim = std::min(group_rows, max_rows);
    return lim >= step ? (lim / step) * step : 0;
  };
  int csa = cap_mult(kPrefillCsaMaxBatch);
  int eng = sp.has_engram ? cap_mult(kPrefillEngramMaxBatch) : 0;
  // First fit CSA batch size (40 layers benefit most); then fit Engram up to the remaining slab budget.
  PrefillBatchSpec csa_only = sp;
  csa_only.has_engram = false;
  while (csa > 0 && plan_prefill_batch(csa, 0, csa_only).total_bytes > room_bytes) csa = (csa / 2 / step) * step;
  while (eng > 0 && plan_prefill_batch(csa, eng, sp).total_bytes > room_bytes) eng = (eng / 2 / step) * step;
  return plan_prefill_batch(csa, eng, sp);
}

struct ResidentWireSlabPlan {
  size_t wire_room = 0;
  PrefillBatchLayout slab;
};

// Partition `ring_bytes` between the shared CSA/Engram prefill slab and folded allreduce wire buffers.
// Protects batched CSA/Engram (>= 512 rows when room allows) before reserving 2x wire units, and caps
// wire_room at `max_fold` units (default 8 = 1,024-row reductions) to keep TP8 prompt-group VRAM compact.
inline ResidentWireSlabPlan plan_resident_wire_and_slab(int group_rows, int step, int pair_rows,
                                                        size_t wire_unit_bytes, size_t ring_bytes,
                                                        const PrefillBatchSpec &sp,
                                                        int max_fold = kPrefillWireMaxFold) {
  ResidentWireSlabPlan out;
  const int want_fold = (wire_unit_bytes > 0 && pair_rows > 0 && max_fold > 0)
                            ? std::min(max_fold, (group_rows + pair_rows - 1) / pair_rows)
                            : 0;
  const int min_batch = step > 0 ? (std::min(group_rows, 512) / step) * step : 0;
  const size_t min_slab =
      min_batch > 0 ? plan_prefill_batch(min_batch, sp.has_engram ? min_batch : 0, sp).total_bytes : 0u;
  const size_t min_wire =
      (want_fold > 1 && ring_bytes >= 2u * wire_unit_bytes + min_slab) ? 2u * wire_unit_bytes : 0u;
  const size_t slab_cap = ring_bytes > min_wire ? ring_bytes - min_wire : 0u;
  out.slab = fit_prefill_batch(group_rows, step, slab_cap, sp);
  const size_t raw_wire = ring_bytes > out.slab.total_bytes ? ring_bytes - out.slab.total_bytes : 0u;
  const size_t max_wire = static_cast<size_t>(want_fold) * wire_unit_bytes;
  out.wire_room = std::min(raw_wire, max_wire);
  return out;
}

struct ColdStreamPlan {
  int slots = 0;
  size_t ring_bytes = 0;
  size_t wire_room = 0;
  size_t union_extra_bytes = 0;
  PrefillBatchLayout slab;
  CsaUnionLayout union_layout;
  bool union_aliased = false;
};

// Partition cold stream VRAM (`rem_bytes` = stream budget minus fixed stream scratch) among the
// double-buffered expert ring, shared batched CSA/Engram slab (+ 4-row union cache), and folded wire buffers.
// Always satisfies ring_bytes + wire_room + slab.total_bytes + union_extra_bytes <= rem_bytes.
inline ColdStreamPlan plan_cold_stream_partition(int group_rows, int step, int pair_rows, size_t stride,
                                                 int max_cold, int top_k, size_t wire_unit_bytes, size_t rem_bytes,
                                                 const PrefillBatchSpec &sp, int max_fold = kPrefillWireMaxFold,
                                                 int max_ring_slots = 64) {
  ColdStreamPlan out;
  if (stride == 0 || rem_bytes < 8u * stride) return out;
  const int slot_cap = std::max(4, std::min(max_ring_slots, max_cold > 0 ? max_cold : max_ring_slots));
  const int base_slots = std::min(slot_cap, 16);
  const size_t min_ring = (2u * static_cast<size_t>(base_slots) * stride <= rem_bytes)
                              ? (2u * static_cast<size_t>(base_slots) * stride)
                              : (8u * stride);
  const size_t non_ring_room = rem_bytes - min_ring;
  ResidentWireSlabPlan ws =
      plan_resident_wire_and_slab(group_rows, step, pair_rows, wire_unit_bytes, non_ring_room, sp, max_fold);
  out.slab = ws.slab;
  if (out.slab.total_bytes > 0) {
    const CsaUnionLayout u_lay = plan_csa_union_cache(group_rows, top_k, 4);
    if (u_lay.total_bytes > 0) {
      const size_t u_off = prefill_align256(out.slab.csa_peak_bytes);
      if (out.slab.total_bytes >= u_off + u_lay.total_bytes) {
        out.union_layout = u_lay;
        out.union_aliased = true;
      } else if (non_ring_room >= out.slab.total_bytes + u_lay.total_bytes) {
        out.union_layout = u_lay;
        out.union_aliased = false;
        out.union_extra_bytes = u_lay.total_bytes;
        const size_t raw_wire = non_ring_room - out.slab.total_bytes - out.union_extra_bytes;
        ws.wire_room = std::min(ws.wire_room, raw_wire);
      }
    }
  }
  const int fold_est =
      (wire_unit_bytes > 0 && ws.wire_room >= 2u * wire_unit_bytes) ? static_cast<int>(ws.wire_room / wire_unit_bytes) : 0;
  out.wire_room = static_cast<size_t>(fold_est) * wire_unit_bytes;
  const size_t non_ring_used = out.slab.total_bytes + out.union_extra_bytes + out.wire_room;
  const size_t ring_room = rem_bytes > non_ring_used ? (rem_bytes - non_ring_used) : 0u;
  out.slots = std::min(slot_cap, static_cast<int>(ring_room / (2u * stride)));
  out.ring_bytes = 2u * static_cast<size_t>(out.slots) * stride;
  return out;
}

// Under very tight VRAM headroom, if `plan.rows > 512` still cannot leave room for a 512-row batched
// CSA/Engram slab even after stepping `pass` down, step `rows` down to `plan.rows / 2` so attention and
// Engram stay batched (>= 512 rows) instead of collapsing to 32-row chunks.
template <class GroupBytes, class StreamBytes>
ResidentPrompt fit_resident_with_slab(int target, int step, bool use_experts, int pass_limit, size_t group_cap,
                                      size_t stream_cap, size_t available, size_t wire_unit,
                                      const PrefillBatchSpec &sp, GroupBytes group_bytes, StreamBytes stream_bytes) {
  auto plan_for = [&](int want_rows) {
    ResidentPrompt p =
        fit_resident_prompt(want_rows, step, pass_limit, group_cap, stream_cap, available, group_bytes, stream_bytes);
    if (p.rows > 0) {
      const int target_csa = std::min(p.rows, kPrefillCsaMaxBatch) / step * step;
      const int target_eng = sp.has_engram ? std::min(p.rows, kPrefillEngramMaxBatch) / step * step : 0;
      const size_t full_slab = plan_prefill_batch(target_csa, target_eng, sp).total_bytes;
      const int want_fold = wire_unit ? std::min(kPrefillWireMaxFold, (p.rows + 127) / 128) : 0;
      const size_t desired_ring = full_slab + static_cast<size_t>(want_fold) * wire_unit;
      p = refine_resident_pass(p, step, use_experts, pass_limit, desired_ring, stream_bytes);
    }
    return p;
  };
  ResidentPrompt plan = plan_for(target);
  const int min_batch = step > 0 ? (std::min(plan.rows, 512) / step) * step : 0;
  const size_t min_slab =
      min_batch > 0 ? plan_prefill_batch(min_batch, sp.has_engram ? min_batch : 0, sp).total_bytes : 0u;
  if (plan.rows > 512 && min_slab > 0 && plan.wire_room < min_slab) {
    const ResidentPrompt smaller = plan_for(plan.rows / 2);
    if (smaller.rows >= min_batch && smaller.wire_room >= min_slab) return smaller;
  }
  return plan;
}

// The rows before a prompt's end that layers 20..39 read (PromptSkipPlan::span with the drafter's tail of 144):
// 144 + 19 * 127. A prompt that ends this far past a position reads no window row of these layers below it.
inline constexpr int64_t kUpperSpan = 2557;

// Resolve the effective PromptSkipPlan target end for a prefill call [pos0, pos0 + n).
// When prefix snapshots are off (snap_cap <= 0), skips all interior chunks toward noted_end.
// When prefix snapshots are on, the last aligned chunk boundary before noted_end leaves a snapshot. A prompt that ends
// kUpperSpan or more rows after it skips layers 21..39 there too: the snapshot is lower-only (Model::snap_save), and
// only a prompt with as many rows after it continues from it. Else the boundary is the target, for a full snapshot.
// An explicit early cut (n < group_rows and call_end % snap_align == 0) is always a target: short prompts share it.
inline constexpr int64_t prompt_skip_target(int64_t pos0, int n, int64_t noted_end, int group_rows,
                                            int snap_cap, int snap_align, bool project) {
  const int64_t call_end = pos0 + static_cast<int64_t>(n);
  const int64_t full_end = noted_end > call_end ? noted_end : (project ? call_end : int64_t{0});
  if (snap_cap <= 0 || full_end <= call_end || group_rows <= 0) return full_end;
  const bool aligned_call = snap_align <= 1 || (call_end % snap_align) == 0;
  if (n < group_rows && aligned_call) {
    // 2414 <= n < kUpperSpan after a skipped call: run_group sees the rows of layer 21, but layer 20 lacks up to 127
    // window rows. Such a cut stays a skipped one, so that its snapshot is lower-only.
    const bool short_window = pos0 > 0 && n >= kUpperSpan - 143 && n < kUpperSpan;
    return short_window ? full_end : call_end;
  }
  int64_t snap_target =
      ((full_end - 1) / static_cast<int64_t>(group_rows)) * static_cast<int64_t>(group_rows);
  if (snap_align > 1) snap_target = (snap_target / snap_align) * snap_align;
  if (snap_target > pos0 && full_end - snap_target < kUpperSpan) return snap_target;
  return full_end;
}

// Exact causal-cone prompt skip after the last persistent KV/Engram state layer (layer 20 in DeepSeek-V4.1).
// Layers after `last_kv_layer` have only a `window`-token sliding window (128), so tokens before the backward
// receptive field of the prompt tail never affect the final token, DSpark taps, or any later decode/prefill call.
struct PromptSkipPlan {
  bool active = false;
  int layers = 0;
  int last_kv_layer = -1;
  int window = 128;
  int tail_keep = 128;
  int64_t prompt_end = 0;

  static PromptSkipPlan make(int total_layers, int last_kv, int win, int64_t end_pos, bool all_heads,
                             bool owns_final_layer, int min_tail_in = 0) {
    PromptSkipPlan p;
    p.layers = total_layers;
    p.last_kv_layer = last_kv;
    p.window = win;
    p.tail_keep = std::max(win, min_tail_in);
    p.prompt_end = end_pos;
    p.active = !all_heads && owns_final_layer && last_kv >= 0 && last_kv < total_layers && end_pos > 0 && win >= 1;
    return p;
  }

  // Rows before prompt_end that `last_kv_layer` and the layers after it read from their windows: win_prep_start of
  // last_kv_layer is prompt_end - span().
  int64_t span() const {
    return static_cast<int64_t>(tail_keep) + static_cast<int64_t>(layers - 1 - last_kv_layer) * static_cast<int64_t>(window - 1);
  }

  // Earliest absolute position whose input residual (mHC attn pre) is needed at layer `l`.
  int64_t in_start(int l) const {
    if (!active || l <= last_kv_layer) return 0;
    const int steps_from_end = (layers - 1) - l;
    const int64_t span = static_cast<int64_t>(tail_keep) + static_cast<int64_t>(steps_from_end) * static_cast<int64_t>(window - 1);
    return std::max<int64_t>(0, prompt_end - span);
  }

  // Earliest absolute position whose output (after layer `l` attention + FFN) is needed by later layers or head.
  int64_t out_start(int l) const {
    if (!active || l < last_kv_layer) return 0;
    if (l >= layers - 1) return std::max<int64_t>(0, prompt_end - 1);
    return in_start(l + 1);
  }

  // Earliest absolute position whose local sliding-window row (csa_prep -> win[l]) is needed at layer `l`.
  // At last_kv_layer, compressed KV is still written for all rows [0, prompt_end), while win[last_kv_layer] is only
  // needed for out_start(last_kv_layer)'s window and the prompt tail's decode window.
  int64_t win_prep_start(int l) const {
    if (!active || l < last_kv_layer) return 0;
    if (l > last_kv_layer) return in_start(l);
    const int64_t for_attn = out_start(l) - static_cast<int64_t>(window - 1);
    const int64_t for_tail = prompt_end - static_cast<int64_t>(window);
    return std::max<int64_t>(0, std::min(for_attn, for_tail));
  }

  int prep_row0(int l, int64_t pos0, int n) const { return clamp_row(in_start(l), pos0, n); }
  int win_prep_row0(int l, int64_t pos0, int n) const { return clamp_row(win_prep_start(l), pos0, n); }
  int out_row0(int l, int64_t pos0, int n) const { return clamp_row(out_start(l), pos0, n); }

 private:
  static int clamp_row(int64_t abs_start, int64_t pos0, int n) {
    if (abs_start <= pos0) return 0;
    if (abs_start >= pos0 + n) return n;
    return static_cast<int>(abs_start - pos0);
  }
};

struct PromptStreamEnv {
  static constexpr int64_t kColdMxfp4DefaultReserveMiB = 1024;
  static constexpr double kColdMxfp4DefaultRatio = 3.0;
  bool on = false, experts = false, overlap = false, xchg = false;
  bool auto_resident = false;
  bool experts_explicit = false;
  bool overlap_explicit = false;
  bool xchg_explicit = false;
  bool mib_explicit = false;
  bool ratio_explicit = false;
  int pass_rows = 512;
  double ratio = 12.0;
  int64_t mib = 1536;
  // Cold-tier VRAM per card taken out of the hot-set budget at load (0 unless explicitly enabled via =1).
  int64_t reserve_bytes() const { return on ? mib << 20 : 0; }
  // Effective stream enable: explicit on, or default-on when resident VRAM allows (XEN_DS_PROMPT_STREAM unset).
  bool enabled(bool resident_vram) const { return on || (auto_resident && resident_vram); }
  // Stream enable including default-on cold MXFP4 streaming (XEN_DS_PROMPT_STREAM unset).
  bool enabled_for(bool resident_vram, bool cold_mxfp4) const {
    return on || (auto_resident && (resident_vram || cold_mxfp4));
  }
  // Stream scratch budget cap when enabled (explicit or auto-resident).
  size_t stream_cap_bytes(bool resident_vram) const { return enabled(resident_vram) ? static_cast<size_t>(mib) << 20 : 0; }
  // Expert passes default on for resident grouped XMX unless explicitly disabled with XEN_DS_PROMPT_STREAM_EXPERTS=0.
  bool experts_for(bool resident_vram) const { return experts || (resident_vram && !experts_explicit); }
  bool experts_for(bool resident_vram, bool cold_mxfp4) const {
    return experts || ((resident_vram || cold_mxfp4) && !experts_explicit);
  }
  // Copy-engine overlap, live-exchange rehot, and layer stream ratio default on/tuned for cold MXFP4 unless overridden.
  bool overlap_for(bool cold_mxfp4) const { return overlap || (cold_mxfp4 && !overlap_explicit); }
  bool xchg_for(bool cold_mxfp4) const { return xchg || (cold_mxfp4 && !xchg_explicit); }
  double ratio_for(bool cold_mxfp4) const { return (cold_mxfp4 && !ratio_explicit) ? kColdMxfp4DefaultRatio : ratio; }
  // Cold-tier stream reservation out of hot_budget: full mib on explicit =1, or 1 GiB (capped at 25% of hot_budget)
  // for auto cold MXFP4 loads. Never reserves from resident loads.
  int64_t cold_reserve_bytes(bool cold_mxfp4, int64_t hot_budget) const {
    if (hot_budget <= 0) return 0;
    if (on) return std::min<int64_t>(hot_budget, reserve_bytes());
    if (auto_resident && cold_mxfp4) {
      const int64_t want = (mib_explicit ? mib : kColdMxfp4DefaultReserveMiB) << 20;
      return std::min<int64_t>(want, hot_budget / 4);
    }
    return 0;
  }
};

inline PromptStreamEnv prompt_stream_env() {
  auto num = [](const char *name, double def) { return util::env_real_or(name, def); };
  PromptStreamEnv e;
  const bool stream_set = util::env_set("XEN_DS_PROMPT_STREAM");
  e.on = num("XEN_DS_PROMPT_STREAM", 0) != 0;
  e.auto_resident = !stream_set;
  e.experts_explicit = util::env_set("XEN_DS_PROMPT_STREAM_EXPERTS");
  e.experts = num("XEN_DS_PROMPT_STREAM_EXPERTS", 0) != 0;
  e.overlap_explicit = util::env_set("XEN_DS_PROMPT_STREAM_OVERLAP");
  e.overlap = num("XEN_DS_PROMPT_STREAM_OVERLAP", 0) != 0;
  e.xchg_explicit = util::env_set("XEN_DS_PROMPT_STREAM_XCHG");
  e.xchg = num("XEN_DS_PROMPT_STREAM_XCHG", 0) != 0;
  const double pr = num("XEN_DS_PROMPT_STREAM_PASS", 512);
  e.pass_rows = pr < 32 ? 32 : static_cast<int>(pr);
  e.ratio_explicit = util::env_set("XEN_DS_PROMPT_STREAM_RATIO");
  e.ratio = num("XEN_DS_PROMPT_STREAM_RATIO", 12.0);
  e.mib_explicit = util::env_set("XEN_DS_PROMPT_STREAM_MIB");
  const double mb = num("XEN_DS_PROMPT_STREAM_MIB", 1536);
  e.mib = mb < 64 ? 64 : static_cast<int64_t>(mb);
  return e;
}

}  // namespace xenithium::arch::deepseek41
