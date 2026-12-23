#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "mailbox_esimd.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::hop3 {

enum class Format { fp32, bf16, i8 };

struct Policy {
  bool int8 = util::env_is_one("XEN_WIRE_HOP3_INT8");
  int min_rows = util::env_int_or("XEN_WIRE_HOP3_INT8_MIN_ROWS", 3);
  Format fallback = util::env_unless_zero("XEN_WIRE_HOP3_BF16") ? Format::bf16 : Format::fp32;

  bool rs = util::env_unless_zero("XEN_WIRE_RS_HOP3_AG");
  // Opt-in until xenithium-test-wire passes with it on the eight-B70 host. It hung there three times, each time after a
  // run with XEN_WIRE_HOP3_INT8=1 had lost the cards. No fault is known in the BF16 code.
  bool hop1_bf16 = util::env_is_one("XEN_WIRE_HOP1_BF16");

  // For the fused four-card sums only: pair_reduce keeps its operands exact unless its wire has bf16 set.
  // Other widths can share an FP32 mailbox with the fused HC mixer.
  bool quad_bf16(int n) const { return n >= 4096 && (n % 4096 == 0 || n % 5120 == 0) && hop1_bf16; }
  Format format(int rows) const { return int8 && rows >= min_rows ? Format::i8 : fallback; }
};

constexpr float row_scale(float amax) { return amax > 0.f ? amax * (1.f / 127.f) : 1.f; }

// Hop 3's copy into the peer card's VRAM. The next kernel on q raises the peer's arrival flag, and the data has no word that
// shows a late write: a kernel that overtakes the copy (comm/copy.hpp, copy offload) makes the peer add the sum of two calls
// before. So the queue waits for the copy's own event first. A recorded graph has that edge already.
inline sycl::event copy_to_peer(sycl::queue &q, void *peer, const void *src, size_t bytes) {
  const sycl::event copied = q.memcpy(peer, src, bytes);
  if (q.ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) q.ext_oneapi_submit_barrier({copied});
  return copied;
}

// A peer may already have sent the next parity. Counts wrap together.
constexpr bool ready(uint32_t got, uint32_t want) { return static_cast<int32_t>(got - want) >= 0; }

// Disjoint offsets inside kOctDmaFlagBytes (256 B = 64 uint32_t words) for up to 4 overlapped slices.
// Host flags: 4 disjoint 64-byte cache lines (0, 16, 32, 48).
// Device sent: slice 0 epoch at line 0 (0..15, 64 B aligned for 1-slice compat); claims at line 1 (16,20,24,28);
// dones at line 2 (32,36,40,44); slices 1..3 epochs at line 3 (48, 52, 56; 16 B aligned).
inline constexpr int kMaxDmaSlices = 4;
inline constexpr int kMaxPipeSlices = 8;
inline constexpr size_t kSlice0FlagOff = 0;
inline constexpr size_t kSlice1FlagOff = 16;
inline constexpr size_t kSlice2FlagOff = 32;
inline constexpr size_t kSlice3FlagOff = 48;
inline constexpr size_t kSlice0EpochOff = 0;
inline constexpr size_t kSlice0ClaimOff = 16;
inline constexpr size_t kSlice0DoneOff = 32;
inline constexpr size_t kSlice1EpochOff = 48;
inline constexpr size_t kSlice1ClaimOff = 20;
inline constexpr size_t kSlice1DoneOff = 36;
inline constexpr size_t kSlice2EpochOff = 52;
inline constexpr size_t kSlice2ClaimOff = 24;
inline constexpr size_t kSlice2DoneOff = 40;
inline constexpr size_t kSlice3EpochOff = 56;
inline constexpr size_t kSlice3ClaimOff = 28;
inline constexpr size_t kSlice3DoneOff = 44;
// Non-sliced decode wide RS+INT8 L2 arrive/depart counters (words 60..61 of 64-word zeroed sent),
// plus eager Copy-Engine completion mirror (word 62) for overlapping MPK res preload with cq->memcpy.
inline constexpr size_t kWideArriveOff = 60;
inline constexpr size_t kWideDepartOff = 61;
inline constexpr size_t kCopyDoneOff = 62;
inline constexpr int kWideRsMaxTokens = 64;  // kDecodeRows in moe.cpp follows it. The kernels here hold 64 rows.
// INT8 hop 3 above this many rows uses the launches from before 85106e70. With the two kernels of that commit,
// xenithium-test-wire lost all eight cards at 9 INT8 rows. The faulting instruction is not known.
inline constexpr int kI8FusedMaxTokens = 8;

// Hop-3 cross-socket polling backoffs (GT clock ticks at 2.8 GHz: 16 ticks = 5.7 ns).
inline constexpr uint64_t kWinnerPollBackoff = 16;
inline constexpr uint64_t kL2SpinBackoff = 16;

// Intra-socket Copy-Engine RS+AG completion flag layout: 4 disjoint 64-byte cache lines (256 B) per
// (phase, parity, slot) to eliminate false sharing across 3 concurrent PCIe Copy Engine peer writes.
inline constexpr size_t kCeFlagLinesWords = 64;   // 4 senders x 16 uint32_t = 256 B
inline constexpr size_t kCeFlagLineStride = 16;   // 64 B per sender rank
inline constexpr uint32_t kCeSeqs = 4096;         // monotonic seq in [1, kCeSeqs)
inline constexpr uint64_t kCePollBackoff = 16;    // L2-cached intra-socket CE flag poll backoff (5.7 ns)
inline constexpr int kQuadCeMinRows = 12;         // TP4 decode/prefill CE RS+AG crossover (matches kOwnerShareCopyMinRows)
inline constexpr int kOctDecodeCeMinRows = 16;    // TP8 decode CE RS+AG crossover (R=16..64)
inline constexpr int kDecCeMaxN = 5120;           // max decode width for dedicated dec_recv buffer (0 inbox pollution)
inline constexpr int kDecCeMaxTokens = 64;        // max TP8 decode rows in dec_recv (B=16 at depth 3)
inline constexpr size_t kDecCeRsParityBytes =
    3u * static_cast<size_t>(kDecCeMaxTokens) * static_cast<size_t>(kDecCeMaxN / 4) * sizeof(float);  // 960 KiB
inline constexpr size_t kDecCeAgParityBytes =
    3u * static_cast<size_t>(kDecCeMaxTokens) * static_cast<size_t>(kDecCeMaxN / 4) * sizeof(uint16_t);  // 480 KiB
inline constexpr size_t kDecCeRecvBytes = 2u * kDecCeRsParityBytes + 2u * kDecCeAgParityBytes;            // 2,880 KiB

inline constexpr uint32_t ce_next_seq(uint32_t seq) { return seq % (kCeSeqs - 1u) + 1u; }
inline constexpr int ce_send_order(int rank, int k) { return (rank + k) & 3; }
inline constexpr size_t ce_peer_stride_bytes(int ntok, int width, bool b16) {
  return static_cast<size_t>(ntok) * static_cast<size_t>(width) * (b16 ? sizeof(uint16_t) : sizeof(float));
}
inline constexpr size_t ce_rs_flag_off(int parity, int slot) {
  return (static_cast<size_t>(parity & 1) * kMaxDmaSlices + static_cast<size_t>(slot)) * kCeFlagLinesWords;
}
inline constexpr size_t ce_ag_flag_off(int parity, int slot) {
  return (2u * kMaxDmaSlices + static_cast<size_t>(parity & 1) * kMaxDmaSlices + static_cast<size_t>(slot)) *
         kCeFlagLinesWords;
}
inline constexpr size_t ce_reset_flag_off() { return 4u * kMaxDmaSlices * kCeFlagLinesWords; }
inline constexpr size_t ce_graph_rs_flag_off(int parity) {
  return (4u * kMaxDmaSlices + 1u + static_cast<size_t>(parity & 1)) * kCeFlagLinesWords;
}
inline constexpr size_t ce_graph_ag_flag_off(int parity) {
  return (4u * kMaxDmaSlices + 3u + static_cast<size_t>(parity & 1)) * kCeFlagLinesWords;
}
inline constexpr size_t ce_graph_cnt_off(int phase, int parity) {
  return (4u * kMaxDmaSlices + 5u) * kCeFlagLinesWords +
         (static_cast<size_t>(phase & 1) * 2u + static_cast<size_t>(parity & 1)) * kCeFlagLineStride;
}
inline constexpr size_t ce_dec_rs_off(int parity) { return static_cast<size_t>(parity & 1) * kDecCeRsParityBytes; }
inline constexpr size_t ce_dec_ag_off(int parity) {
  return 2u * kDecCeRsParityBytes + static_cast<size_t>(parity & 1) * kDecCeAgParityBytes;
}
inline constexpr int mpk_spare_rows(int rows) { return (rows + kMhcMixes) / (kMhcMixes + 1); }

inline constexpr size_t slice_flag_off(int s) { return static_cast<size_t>(s) * 16; }
inline constexpr size_t slice_epoch_off(int s) { return s == 0 ? 0u : 48u + static_cast<size_t>(s - 1) * 4; }
inline constexpr size_t slice_claim_off(int s) { return 16u + static_cast<size_t>(s) * 4; }
inline constexpr size_t slice_done_off(int s) { return 32u + static_cast<size_t>(s) * 4; }

struct Plan {
  int rows, n, n_max, parity;
  Format format;
  int token_width = n;
  bool rs = false;
  int active_tokens = 0;
  // Row-owner mode when not 0 (pair_reduce_row_owner): each rank owns whole tokens, not columns. Equals elements().
  size_t owner_stride = 0;

  // A compact tile contains just one rank's 128 columns from each stripe.
  int width() const { return rs ? token_width / 4 : token_width; }
  size_t full_offset(size_t compact, int rank) const {
    constexpr size_t tile = mail::kMailMsgWords;
    if (owner_stride) return static_cast<size_t>(rank) * owner_stride + compact;
    return rs ? (compact / tile * 4 + rank) * tile + compact % tile : compact;
  }
  int tokens() const { return active_tokens > 0 ? active_tokens : rows * (n / token_width); }
  size_t elements() const { return static_cast<size_t>(tokens()) * width(); }
  uint32_t scale_index(uint32_t offset) const { return offset / width(); }
  int add_cols() const {
    if (rs) return mail::kMailMsgWords;
    const int width = format == Format::i8 ? token_width : n;
    if (rows == 1 && width % 256 == 0) return 256;
    return width % 128 == 0 ? 128 : 64;
  }
  bool split_rs() const { return rs && elements() / mail::kMailMsgWords > mail::kQuadSplitItems; }
  // Multi-stripe overlapped RS+AG Copy-Engine DMA (2, 4, or 8 slices streaming over a 4-slot ring) for all formats.
  static constexpr int dma_ring_slots(int nslices) { return nslices < kMaxDmaSlices ? nslices : kMaxDmaSlices; }
  int slice_tok0(int s, int nslices) const { return tokens() * s / nslices; }
  int slice_ntok(int s, int nslices) const { return slice_tok0(s + 1, nslices) - slice_tok0(s, nslices); }
  size_t slice_stride(int nslices) const { return slot() / static_cast<size_t>(dma_ring_slots(nslices)); }
  size_t slice_elements(int slice_tokens) const { return static_cast<size_t>(slice_tokens) * width(); }
  size_t slice_bytes(int slice_tokens) const {
    if (format == Format::i8) return slice_elements(slice_tokens) + static_cast<size_t>(slice_tokens) * sizeof(float);
    return slice_elements(slice_tokens) * (format == Format::bf16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t slice_add_wg(int slice_tokens) const {
    const size_t items = slice_elements(slice_tokens) / add_cols();
    if (items <= 40) return 1;
    if (items <= 80) return 2;
    if (items <= 160) return 4;
    if (items <= 320) return 8;
    if (items <= 1024) return 16;
    return 32;
  }
  size_t slice_add_groups(int slice_tokens) const {
    const size_t wg = slice_add_wg(slice_tokens);
    return (slice_elements(slice_tokens) / add_cols() + wg - 1) / wg;
  }
  int dma_slices() const {
    if (!rs || tokens() < 4) return 1;
    const size_t total = bytes();
    const int ns = (tokens() >= 2048 && total >= 2097152) ? kMaxPipeSlices
                 : (total >= 131072 ? 4 : (total >= 65536 ? 2 : 1));
    if (ns < 2) return 1;
    const size_t stride_bytes = slice_stride(ns) * sizeof(float);
    if ((stride_bytes % 4096) != 0) return 1;
    for (int s = 0; s < ns; ++s) {
      const int nt = slice_ntok(s, ns);
      if (nt < 1 || slice_bytes(nt) > stride_bytes) return 1;
    }
    return ns;
  }
  bool two_slice() const { return dma_slices() >= 2; }
  // The slices of a BF16 prompt sum send their all-gather without gaps when a later launch takes every slice. One sum
  // has one layout, because the words of the two layouts overlap. Decode sums (up to 64 rows) keep a word for each value.
  bool packed_gather() const {
    if (!rs || format != Format::bf16 || width() % (2 * mail::kMailMsgWords) != 0 || tokens() <= kWideRsMaxTokens) return false;
    return owner_stride != 0 || slice_elements(tokens() / dma_slices()) / mail::kMailMsgWords > mail::kQuadSplitItems;
  }
  int slice_mid() const { return tokens() / 2; }
  size_t slice1_offset() const { return slot() / 2; }
  bool fuse_rs_i8() const {
    const size_t stripes = static_cast<size_t>(width() / mail::kMailMsgWords);
    return rs && format == Format::i8 && stripes >= 8 && stripes <= 16;
  }
  // The decode copy-engine path. dec_recv holds whole rows, so the mailbox limit behind split_rs() does not apply.
  bool dec_ce() const {
    return rs && token_width == n && n <= kDecCeMaxN && tokens() >= kOctDecodeCeMinRows &&
           tokens() <= kDecCeMaxTokens && (format != Format::i8 || fuse_rs_i8());
  }
  bool wide_rs_i8() const { return fuse_rs_i8() && !split_rs() && tokens() >= 2 && tokens() <= kWideRsMaxTokens; }
  bool ce_rs_ag_fits(int nslices, bool b16) const {
    if (!rs || nslices < 1 || nslices > kMaxPipeSlices || tokens() < 2) return false;
    if (format == Format::i8 && !fuse_rs_i8()) return false;
    const int ring = dma_ring_slots(nslices);
    if ((kPairRows % ring) != 0) return false;
    const size_t scratch_slot_bytes = slice_stride(nslices) * sizeof(float);
    const size_t inbox_slot_bytes =
        (static_cast<size_t>(kPairRows) * static_cast<size_t>(n) / static_cast<size_t>(ring)) * sizeof(uint32_t);
    if ((scratch_slot_bytes % 4096u) != 0 || (inbox_slot_bytes % 4096u) != 0) return false;
    for (int s = 0; s < nslices; ++s) {
      const int nt = slice_ntok(s, nslices);
      if (nt < 1) return false;
      const size_t rs_b = ce_peer_stride_bytes(nt, width(), b16);
      const size_t ag_b = ce_peer_stride_bytes(nt, width(), true);
      if (3u * rs_b + ag_b > scratch_slot_bytes) return false;
      if (3u * rs_b > inbox_slot_bytes || 3u * ag_b > inbox_slot_bytes) return false;
    }
    return true;
  }
  bool ce_dual_parity_fits(bool b16) const {
    if (!rs || tokens() < 2 || (format == Format::i8 && !fuse_rs_i8())) return false;
    const size_t half_bytes = (slot() / 2u) * sizeof(float);
    const size_t inbox_parity_bytes = static_cast<size_t>(kPairRows) * static_cast<size_t>(n) * sizeof(uint32_t);
    if ((half_bytes % 4096u) != 0 || (inbox_parity_bytes % 4096u) != 0) return false;
    const size_t rs_b = ce_peer_stride_bytes(tokens(), width(), b16);
    const size_t ag_b = ce_peer_stride_bytes(tokens(), width(), true);
    return bytes() <= half_bytes && 3u * rs_b + ag_b <= half_bytes && 3u * rs_b <= inbox_parity_bytes &&
           3u * ag_b <= inbox_parity_bytes;
  }
  size_t add_wg() const {
    if (rs) {
      const size_t items = elements() / mail::kMailMsgWords;
      if (items <= 40) return 1;
      if (items <= 80) return 2;
      if (items <= 160) return 4;
      if (items <= 320) return 8;
      if (items <= 1024) return 16;
      return 32;
    }
    return rows == 1 ? 16 : 4;
  }
  size_t add_groups() const { return (elements() / add_cols() + add_wg() - 1) / add_wg(); }
  size_t bytes() const {
    if (format == Format::i8) return elements() + tokens() * sizeof(float);
    return elements() * (format == Format::bf16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t slot() const { return static_cast<size_t>(kPairRows) * n_max; }

  // A folded row can contain stale padding. No token shares its scale.
  template <typename Float>
  Float *scales(Float *payload) const { return payload + elements() / sizeof(float); }
  template <typename Float>
  Float *slice_scales(Float *payload, int slice_tokens) const { return payload + slice_elements(slice_tokens) / sizeof(float); }

  // OctDma allocates four FP32 slots. Slots 0 and 1 receive alternating copies.
  // Slot 2 holds packed sends. Slot 3 stages FP32 intra-quad sums for local INT8 quantisation.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return format == Format::fp32 && !rs ? quad : own_buf + 2 * slot(); }
  float *scratch(float *own_buf) const { return own_buf + 3 * slot(); }

  // Both sockets must use the transmitted precision, including for the local operand.
  struct Inputs { const float *lo, *hi; };
  Inputs add_inputs(const float *send, const float *recv, int card) const {
    return card < 4 ? Inputs{send, recv} : Inputs{recv, send};
  }
};

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

inline const Policy &policy() {
  static const Policy p;
  return p;
}

// Enable striped 4x RS+AG for rows >= 2 (R=2..16 speculative verify, B=4..16 decode, and folded prefill).
// R=1 bare decode skips striping so OctDmaWaitAddMhcPostPreK fuses Hop-3 DMA + mHC post_pre in one launch.
inline bool use_stripes(int rows, int n, int token_width = 0) {
  const int tw = token_width > 0 ? token_width : n;
  if ((tw != 4096 && tw != 5120) || n < tw || n % tw != 0) return false;
  return rows >= 2;
}

struct MhcPostPreArgs {
  MhcShape shape{};
  bf16 *res = nullptr;
  MhcWeights weights{};
  MhcScratch scratch{};
  const float *norm_w = nullptr;
  bf16 *x = nullptr;
  MhcMix *mix = nullptr;
  const MhcMix *prev = nullptr;
};

inline bool can_fuse_mhc_post_pre(const Plan &plan, const MhcShape &s, int rows) {
  return !plan.rs && rows >= 1 && rows <= 8 && s.streams == kMhcStreams && s.hidden == plan.n &&
         (s.hidden % 512) == 0 && s.hidden <= 5120 && plan.token_width == plan.n;
}

inline bool can_fuse_striped_mhc_post_pre(const Plan &plan, const MhcShape &s) {
  return plan.rs && plan.tokens() >= 2 && s.streams == kMhcStreams && s.hidden == plan.token_width &&
         (s.hidden == 4096 || s.hidden == 5120);
}

inline bool can_fuse_striped_decode_mhc_mpk(const Plan &plan, const MhcShape &s, const float *norm_w) {
  return can_fuse_striped_mhc_post_pre(plan, s) && !plan.split_rs() && plan.tokens() <= kWideRsMaxTokens &&
         plan.token_width == plan.n && s.lag_pre && s.rows_cap >= plan.tokens() && s.rows_cap >= 2 &&
         norm_w != nullptr;
}

// The decode copy-engine path from 52 rows (split_rs): its all-gather feeds mhc_post_pre's own 9..64-row kernel, so the
// fused step equals the separate launch bit for bit. A deferred MoE sum has no copy-engine path and stops at 51 rows.
inline bool can_fuse_decode_ce_mhc(const Plan &plan, const MhcShape &s, const float *norm_w) {
  return can_fuse_striped_mhc_post_pre(plan, s) && plan.dec_ce() && plan.split_rs() && s.hidden == 5120 && s.lag_pre &&
         plan.tokens() <= 64 && s.rows_cap >= plan.tokens() && norm_w != nullptr;
}

inline bool can_fuse_quad_decode_mhc_mpk(int cards, int rows, const MhcShape &s, const float *norm_w) {
  return cards == kWireCardsMax && rows >= 1 && rows <= kWideRsMaxTokens &&
         rows + mpk_spare_rows(rows) <= s.rows_cap && s.rows_cap >= 2 && s.streams == kMhcStreams && s.lag_pre &&
         norm_w != nullptr && (s.hidden == 4096 || s.hidden == 5120);
}

inline bool can_fuse_quad_prefill_ce_mhc(int cards, int rows, int live_tokens, const MhcShape &s) {
  if (cards != kWireCardsMax || s.streams != kMhcStreams || (s.hidden != 4096 && s.hidden != 5120)) return false;
  if (live_tokens > 0) return rows >= 2 && live_tokens >= 2 && live_tokens <= s.rows_cap;
  return rows >= kQuadCeMinRows && rows <= s.rows_cap;
}

inline constexpr auto kCePeerLdUc =
    esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                      esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<128>};

inline uint32_t ce_resolve_want(const uint32_t *want_ptr, uint32_t want_imm) SYCL_ESIMD_FUNCTION {
  if (!want_ptr) return want_imm;
  constexpr auto kRdCnt = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
  return static_cast<uint32_t>(esimd::block_load<uint32_t, kCeFlagLineStride>(want_ptr, kRdCnt)[0]);
}

inline bool wait_ce_flags(const uint32_t *lines, int self_rank, uint32_t want, uint64_t wait_cycles,
                          uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr auto kRdL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
  auto arrived = [&](esimd::simd<uint32_t, kCeFlagLinesWords> v) SYCL_ESIMD_FUNCTION -> bool {
    bool all = true;
#pragma unroll
    for (int s = 0; s < kWireCardsMax; ++s)
      all = all && (s == self_rank || static_cast<uint32_t>(v[kCeFlagLineStride * s]) == want);
    return all;
  };
  esimd::simd<uint32_t, kCeFlagLinesWords> v = esimd::block_load<uint32_t, kCeFlagLinesWords>(lines, kRdL2);
  if (arrived(v)) return true;
  const uint64_t t0 = esimd::rdtsc();
  while (!arrived(v)) {
    const uint64_t t1 = esimd::rdtsc();
    while (esimd::rdtsc() - t1 < kCePollBackoff) {
    }
    v = esimd::block_load<uint32_t, kCeFlagLinesWords>(lines, kRdL2);
    if (!arrived(v) && esimd::rdtsc() - t0 > wait_cycles) {
      error[0] = 1u;
      return false;
    }
  }
  return true;
}

// The all-gather's messages of a prompt slice in a card's inbox, 64 words for a tile of 128 results. The host computes
// the three numbers, so a kernel finds a message with 32-bit math and no division.
struct GatherSlots {
  uint32_t base = 0, rank_step = 0, tile_step = 0;
  size_t at(uint32_t tile, int rank) const { return base + static_cast<uint32_t>(rank) * rank_step + tile * tile_step; }
};
inline GatherSlots gather_slots(const Plan &plan, bool packed) {
  constexpr size_t N = mail::kMailMsgWords;
  return {static_cast<uint32_t>(pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0)),
          static_cast<uint32_t>(packed ? plan.elements() / 2 : plan.full_offset(0, 1)),
          static_cast<uint32_t>(packed ? N / 2 : plan.full_offset(N, 0))};
}

inline void gather_send(const Plan &plan, mail::QuadPeers qp, size_t at, esimd::simd<bf16, mail::kMailMsgWords> v,
                        bf16 *out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
  const size_t own = plan.full_offset(at, qp.rank);
  const auto words = mail::pack_bf16<N>(v);
#pragma unroll
  for (int d = 1; d <= 3; ++d)
    mail::mail_send<N / 2>(qp.peer(d) + base + own, words, kPairMailEmpty, mail::kNanPairWord);
  v.copy_to(out + own);
}

// Issue all 3 intra-quad AG reads in parallel with one shared system fence and deadline.
// SLOTS: a prompt slice's messages are at `slots`. Otherwise they have a word for each value (gather_send).
template <bool SLOTS = false>
inline void gather_take_item(const Plan &plan, mail::QuadPeers qp, size_t at, uint64_t wait_cycles, uint32_t *error,
                             bf16 *out, GatherSlots slots = {}) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  constexpr int W = N / 2;
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
  size_t off[3];
  uint32_t *src[3];
  esimd::simd<uint32_t, W> words[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    off[i] = plan.full_offset(at, qp.rank ^ (i + 1));
    if constexpr (SLOTS) src[i] = qp.own + slots.at(static_cast<uint32_t>(at / N), qp.rank ^ (i + 1));
    else src[i] = qp.own + base + off[i];
    words[i] = esimd::block_load<uint32_t, W>(src[i], mail::kUc);
  }
  auto missing = [&]() SYCL_ESIMD_FUNCTION {
    return ((words[0] == kPairMailEmpty) | (words[1] == kPairMailEmpty) | (words[2] == kPairMailEmpty)).any();
  };
  if (missing()) {
    const uint64_t t0 = esimd::rdtsc();
    do {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
#pragma unroll
      for (int i = 0; i < 3; ++i)
        if ((words[i] == kPairMailEmpty).any()) words[i] = esimd::block_load<uint32_t, W>(src[i], mail::kUc);
    } while (missing() && esimd::rdtsc() - t0 <= wait_cycles);
    if (missing()) {
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        if ((words[i] == kPairMailEmpty).any()) {
          mail::mail_capture(error, src[i], W, words[i][0], words[i][W - 1]);
          words[i] = mail::kNanPairWord;
        }
      }
      error[0] = 1u;
    }
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    esimd::block_store<uint32_t, W>(src[i], esimd::simd<uint32_t, W>(kPairMailEmpty), mail::kUc);
    mail::unpack_bf16<N>(words[i]).copy_to(out + off[i]);
  }
}

inline void gather(const Plan &plan, mail::QuadPeers qp, size_t at, esimd::simd<bf16, mail::kMailMsgWords> v,
                   uint64_t wait_cycles, uint32_t *error, bf16 *out) SYCL_ESIMD_FUNCTION {
  gather_send(plan, qp, at, v, out);
  gather_take_item(plan, qp, at, wait_cycles, error, out);
}

// Take one exact 128-bf16 intra-quad AG stripe (col128 = lid * 128) for fused striped prefill AG + mhc_post_pre.
// Own rank loads its already-written stripe from block_out; peer ranks poll and reset the 64-word AG mailbox message
// and write block_out so downstream observers see identical bits. mine: this card's sum wrote the stripe.
// SLOT: a prompt slice's message is at word `slot` of the inbox (GatherSlots::at).
template <bool SLOT = false>
inline esimd::simd<bf16, mail::kMailMsgWords> gather_take_128(const Plan &plan, mail::QuadPeers qp, int row, int lid,
                                                              bool mine, uint64_t wait_cycles, uint32_t *error,
                                                              bf16 *block_out, size_t slot = 0) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  constexpr int W = N / 2;
  const size_t full = static_cast<size_t>(row) * static_cast<size_t>(plan.token_width) + static_cast<size_t>(lid) * N;
  if (mine) return esimd::block_load<bf16, N>(block_out + full);
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
  uint32_t *src = qp.own + (SLOT ? slot : base + full);
  esimd::simd<uint32_t, W> words = esimd::block_load<uint32_t, W>(src, mail::kUc);
  if ((words == kPairMailEmpty).any()) {
    const uint64_t t0 = esimd::rdtsc();
    do {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      words = esimd::block_load<uint32_t, W>(src, mail::kUc);
    } while ((words == kPairMailEmpty).any() && esimd::rdtsc() - t0 <= wait_cycles);
    if ((words == kPairMailEmpty).any()) {
      mail::mail_capture(error, src, W, words[0], words[W - 1]);
      words = mail::kNanPairWord;
      error[0] = 1u;
    }
  }
  esimd::block_store<uint32_t, W>(src, esimd::simd<uint32_t, W>(kPairMailEmpty), mail::kUc);
  esimd::simd<bf16, N> v = mail::unpack_bf16<N>(words);
  v.copy_to(block_out + full);
  return v;
}
inline esimd::simd<bf16, mail::kMailMsgWords> gather_take_stripe_128(const Plan &plan, mail::QuadPeers qp, int row,
                                                                     int lid, uint64_t wait_cycles, uint32_t *error,
                                                                     bf16 *block_out) SYCL_ESIMD_FUNCTION {
  return gather_take_128(plan, qp, row, lid, (lid & 3) == qp.rank, wait_cycles, error, block_out);
}

struct CeQuadInfo {
  sycl::queue *cq = nullptr;
  uint32_t *flags[kWireCardsMax]{};
  uint8_t *dec_recv[kWireCardsMax]{};
  const uint32_t *seq_tab = nullptr;
  size_t inbox_slot_bytes = 0;
  bool recording = false;
  bool ok() const { return flags[0] != nullptr && (recording || (cq != nullptr && seq_tab != nullptr)); }
  bool dec_ok() const { return ok() && dec_recv[0] != nullptr; }
};

// Multi-stage Copy-Engine RS+AG handle exposed for P17-B/P17-D dual-stream M0/M1 parity-slot overlap
// and fused MoE reduce(1) + next-layer mhc_post_pre on TP8 and TP4 prefill.
struct CeReduceHandle {
  Plan plan{};
  PairWire wire{};
  CeQuadInfo ce{};
  const float *part = nullptr;
  bf16 *out = nullptr;
  uint8_t *pack_base = nullptr;
  bf16 *ag_send_buf = nullptr;
  float *send_buf = nullptr;
  float *recv_peer = nullptr;
  float *recv_own = nullptr;
  int hop3_slot = 0;
  int ce_slot = 0;
  int own_rank = 0;
  int rows_cap = kPairRows;
  int n_cap = 0;
  bool oct = false;
  bool b16 = true;
  bool active = false;
  uint32_t rs_seq = 0;
  uint32_t ag_seq = 0;
  size_t rs_peer_bytes = 0;
  size_t ag_peer_bytes = 0;
  sycl::event ev_rs_ce{};
  sycl::event ev_dma{};
  sycl::event ev_ag_ce{};
};

// XEN_PF_PROFILE on profiling queues: the launches of one folded eight-card prompt sum on the shader ring, in queue order.
//   hop1_rs      pack and store the partials into the three peers of the socket
//   hop1_take    wait for the peers' partials and add them
//   hop3_cross   copy the socket's sum to the other socket
//   add_ag_send  wait for the other socket's sum, add it and store the result into the three peers
//   ag_take_mhc  wait for the peers' results, take them and run the mHC mixer (fused sums)
enum class Hop { hop1_rs, hop1_take, hop3_cross, add_ag_send, ag_take_mhc };
inline constexpr int kHops = 5;
using HopLaunches = std::vector<std::pair<Hop, sycl::event>>;
bool hop_profile(const sycl::queue &q);
void hop_report(int card, int tokens, bool mhc, HopLaunches launches);

void check_dma(sycl::queue &q, const WireQuad &quad);
bool wide_rs_i8_enabled(sycl::queue &q);
sycl::queue *copy_queue(sycl::queue &q);
CeQuadInfo ce_prepare_tp8(sycl::queue &q, const WireQuad &quad, int n, int ring_slots);
CeQuadInfo ce_prepare_tp8_decode(sycl::queue &q, const WireQuad &quad);
sycl::event ce_device_flag(sycl::queue &q, int own_rank, uint32_t *const flags[kWireCardsMax], size_t flag_off,
                           size_t cnt_off);
uint32_t ce_next_rs_seq(sycl::queue &q, const WireQuad &quad, int parity, int slot);
uint32_t ce_next_ag_seq(sycl::queue &q, const WireQuad &quad, int parity, int slot);
void ce_wait_prev_stage(sycl::queue &q, const WireQuad &quad);
void ce_record_last_event(sycl::queue &q, const WireQuad &quad, const sycl::event &ev);
void ce_clean_dirty_inbox(sycl::queue &q, const WireQuad &quad, size_t inbox_words, uint64_t wait_cycles,
                          uint32_t *error);
sycl::event quant_i8_rs(sycl::queue &q, const Plan &plan, const float *src, float *send, uint32_t *sent);
sycl::event quant_i8_rs_slice(sycl::queue &q, const Plan &plan, int tok0, int ntok, const float *src, float *send_slice,
                              uint32_t *epoch_ptr);
sycl::event wait_add_rs_slice(sycl::queue &q, const Plan &plan, const PairWire &wire, int slice, int tok0, int ntok,
                              float *send_slice, float *recv_slice, bf16 *out, bool force_split_ag = false);
sycl::event wait_add_ce_slice(sycl::queue &q, const Plan &plan, const PairWire &wire, int slice, int tok0, int ntok,
                              float *send_slice, float *recv_slice, bf16 *out, bf16 *ag_send_slice);
sycl::event ce_ag_take_slice(sycl::queue &q, int own_rank, int tok0, int ntok, size_t stripes, const uint8_t *recv_base,
                             size_t peer_stride_bytes, const uint32_t *ce_flags_own, uint32_t ag_seq,
                             uint64_t wait_cycles, uint32_t *error, bf16 *out,
                             const uint32_t *ag_cnt_ptr = nullptr);
sycl::event ce_ag_mhc_post_pre_slice(sycl::queue &q, int own_rank, int tok0, int ntok, size_t stripes,
                                     const uint8_t *recv_base, size_t peer_stride_bytes, const uint32_t *ce_flags_own,
                                     uint32_t ag_seq, uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                     const MhcPostPreArgs &mhc, const bf16 *fn_vnni,
                                     const uint32_t *ag_cnt_ptr = nullptr);
sycl::event ce_ag_mhc_post_pre_mpk(sycl::queue &q, int own_rank, int rows, size_t stripes, const uint8_t *recv_base,
                                   size_t peer_stride_bytes, const uint32_t *ce_flags_own, uint32_t ag_seq,
                                   const uint32_t *ag_cnt_ptr, uint64_t wait_cycles, uint32_t *error, float *ss_buf,
                                   size_t ss_stride, bf16 *block_out, const MhcPostPreArgs &mhc, const bf16 *fn_vnni);
// The same all-gather into mhc_post_pre's kernel for 9..64 rows (can_fuse_decode_ce_mhc).
struct CeBlockSource;
sycl::event ce_ag_mhc_post_pre_mid(sycl::queue &q, int own_rank, int rows, size_t stripes, const uint8_t *recv_base,
                                   size_t peer_stride_bytes, const uint32_t *ce_flags_own, uint32_t ag_seq,
                                   const uint32_t *ag_cnt_ptr, uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                   const MhcPostPreArgs &mhc, const bf16 *fn_vnni);
sycl::event gather_take(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, uint64_t wait_cycles, uint32_t *error, bf16 *out);
sycl::event gather_take_slice(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, int tok0, int ntok,
                              uint64_t wait_cycles, uint32_t *error, bf16 *out);
sycl::event gather_take_mhc_post_pre_slice(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, int tok0, int ntok,
                                           uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                           const MhcPostPreArgs &mhc, const bf16 *fn_vnni, bool packed = false);
sycl::event copy_add(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send, bf16 *out,
                     bool force_split_ag = false);
sycl::event copy_add_mhc_post_pre(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send,
                                  bf16 *block_out, const MhcPostPreArgs &mhc);
sycl::event copy_add_rs_ag_mhc_post_pre_mpk(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send,
                                            float *ss_scratch, bf16 *block_out, const MhcPostPreArgs &mhc,
                                            const bf16 *fn_vnni);
sycl::event reduce_oct_dma_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire,
                                        int parity, bf16 *block_out, const MhcPostPreArgs &mhc);
CeReduceHandle ce_reduce_rs_start(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                  bf16 *out, bool dual_parity = false);
sycl::event ce_reduce_hop3_ag_start(sycl::queue &q, CeReduceHandle &h);
sycl::event ce_reduce_finish(sycl::queue &q, CeReduceHandle &h, const MhcPostPreArgs *mhc = nullptr);

// The stores of a prompt slice into the cards of the socket. Each sender's messages are one run without gaps in the inbox,
// and few items store long parts of it. xenithium-test-wire --same-socket-bw-probe, GB/s out of each of the four cards:
// 8.1 for 512 B in every 2 KB from 2,560 items, 9.0 without the gaps, 9.8 without the gaps from 80 items.
inline constexpr size_t kSendItems = 80, kSendWg = 10;
inline constexpr size_t send_run(size_t msgs) { return (msgs + kSendItems - 1) / kSendItems; }  // messages of an item
inline sycl::nd_range<1> send_range(size_t msgs, size_t run) {
  return sycl::nd_range<1>(((msgs + run - 1) / run + kSendWg - 1) / kSendWg * kSendWg, kSendWg);
}

// tile / lanes without a division in the kernel. Exact for 8 lanes below 65,536 tiles and for 10 below 81,920, where the
// product still fits in 32 bits. A sum has at most 40,960 tiles.
inline constexpr uint32_t lane_inverse(int lanes) {
  return ((1u << 19) + static_cast<uint32_t>(lanes) - 1u) / static_cast<uint32_t>(lanes);
}
inline constexpr int tile_token(int tile, uint32_t lane_mul) { return static_cast<int>((static_cast<uint32_t>(tile) * lane_mul) >> 19); }

// One stripe's partials of a slice in the owner's inbox. A sender's run holds its partials for one owner, and the four
// runs fill the slice's own rows.
struct RsTile {
  size_t slot_base;
  int at, run;  // words: a slot has at most kPairRows * n
  RsTile(size_t slot_base, int token_width, int tok0, int ntok, int local_tok, int lane)
      : slot_base(slot_base), at(tok0 * token_width + local_tok * (token_width / 4) + lane * mail::kMailMsgWords),
        run(ntok * (token_width / 4)) {}
  size_t partial(int src) const { return slot_base + static_cast<size_t>(at + src * run); }
};

// Named ESIMD functor structs avoid SYCL kernel name collisions across callers and
// deduplicate OctRsSendK across sliced and unsliced paths. Do not attach grf_size<256>:
// icpx/ocloc under spir64_gen AOT splits a separate module without passing -doubleGRF to ESIMD.
template <int MoeRows, bool B16, typename Input>
struct OctRsSendK {
  mail::QuadPeers qp;
  size_t slot_base;
  int token_width;
  int tok0;
  int ntok;
  uint32_t zero;
  Input input;
  // The host fills these. A tile of expert rows is a sum of many loads, so those tiles keep an item each.
  int lanes = token_width / (4 * mail::kMailMsgWords);
  uint32_t lane_mul = lane_inverse(lanes);
  int all = ntok * lanes;
  int per_item = MoeRows > 0 ? 1 : static_cast<int>(send_run(static_cast<size_t>(all)));
  sycl::nd_range<1> range() const { return send_range(static_cast<size_t>(all), static_cast<size_t>(per_item)); }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    const int first = static_cast<int>(it.get_global_id(0)) * per_item;
    const int last = first + per_item < all ? first + per_item : all;
    int local_tok = tile_token(first, lane_mul), lane = first - local_tok * lanes;
#pragma unroll 1
    for (int t = first; t < last; ++t) {
      const int tok = tok0 + local_tok, col = lane * 4 * N;
      const RsTile tile(slot_base, token_width, tok0, ntok, local_tok, lane);
#pragma unroll 1
      for (int d = 3; d >= 1; --d) {
        auto v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
        uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
        if constexpr (B16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
        else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
      }
      if (++lane == lanes) lane = 0, ++local_tok;
    }
  }
};

template <int MoeRows, bool Oct, bool B16, typename Input>
struct OctRsTakeK {
  Plan plan;
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  int tokens;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *dst_buf;
  uint32_t *sent;
  bf16 *out;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
    const int col = lane * 4 * N;
    const size_t at = (static_cast<size_t>(tok) * stripes + lane) * N;
    const RsTile tile(slot_base, token_width, 0, tokens, tok, lane);
    const auto v = mail::opaque<N>(input(tok, col + qp.rank * N), zero);
    const auto sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    if constexpr (!Oct) {
      gather_send(plan, qp, at, sum, out);
      return;
    } else {
      if (plan.format == Format::bf16) {
        esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + at);
      } else {
        sum.copy_to(dst_buf + at);
      }
      if (plan.format != Format::i8 && at == 0) {
        auto epoch = esimd::block_load<uint32_t, 4>(sent);
        epoch += 1u;
        esimd::block_store<uint32_t, 4>(sent, epoch);
      }
    }
  }
};

template <int MoeRows, bool B16, typename Input>
struct OctRsTakeSliceK {
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  int tok0;
  int ntok;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *dst_buf;
  uint32_t *epoch_s;
  Format format;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int tok = tok0 + local_tok;
    const int lane = static_cast<int>(it.get_global_id(1));
    const int col = lane * 4 * N;
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + lane) * N;
    const RsTile tile(slot_base, token_width, tok0, ntok, local_tok, lane);
    const auto v = mail::opaque<N>(input(tok, col + qp.rank * N), zero);
    const auto sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    if (format == Format::bf16) {
      esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + local_at);
    } else {
      sum.copy_to(dst_buf + local_at);
    }
    if (format != Format::i8 && local_at == 0) {
      auto epoch = esimd::block_load<uint32_t, 4>(epoch_s);
      epoch += 1u;
      esimd::block_store<uint32_t, 4>(epoch_s, epoch);
    }
  }
};

// Shared SLM token-peak INT8 quantisation + epoch bump epilogue for fused striped RS kernels.
// Caller must invoke esimd::slm_init<16 * sizeof(float)>() with WG size {1, stripes} (8 <= stripes <= 16).
inline void quant_i8_stripe_epilogue(esimd::simd<float, mail::kMailMsgWords> sum, int local_tok, int lane,
                                     size_t stripes, size_t local_at, float *send_buf, float *scales_dst,
                                     uint32_t *epoch_ptr) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  esimd::slm_scalar_store<float>(static_cast<uint32_t>(lane * sizeof(float)), esimd::hmax<float>(esimd::abs(sum)));
  if (static_cast<size_t>(lane) + stripes < 16u)
    esimd::slm_scalar_store<float>(static_cast<uint32_t>((static_cast<size_t>(lane) + stripes) * sizeof(float)), 0.f);
  esimd::barrier();
  const float peak = esimd::hmax<float>(esimd::slm_block_load<float, 16>(0));
  if (lane == 0) scales_dst[local_tok] = row_scale(peak);
  const float inv =
      peak > 0.f ? static_cast<float>(esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(peak))[0])
                 : 0.f;
  const auto rounded = esimd::rnde<float, N>(sum * inv);
  const esimd::simd<int8_t, N> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
  codes.copy_to(reinterpret_cast<int8_t *>(send_buf) + local_at);
  if (local_tok == 0 && lane == 0) {
    auto epoch = esimd::block_load<uint32_t, 4>(epoch_ptr);
    epoch += 1u;
    esimd::block_store<uint32_t, 4>(epoch_ptr, epoch);
  }
}

// Local FP32 -> 3-peer contiguous BF16 (or FP32 when !B16) stripe packer for intra-socket Copy-Engine RS.
// Writes solely to local VRAM (0 P2P shader stores); bulk cq->memcpy transfers each peer buffer at Copy-Engine rate.
template <int MoeRows, bool B16, typename Input>
struct OctRsPackBf16K {
  int own_rank;
  size_t stripes;
  int tok0;
  uint32_t zero;
  uint8_t *pack_base;
  size_t peer_stride_bytes;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int lane = static_cast<int>(it.get_global_id(1));
    const int tok = tok0 + local_tok;
    const int col = lane * 4 * N;
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + static_cast<size_t>(lane)) * N;
#pragma unroll 1
    for (int d = 1; d <= 3; ++d) {
      const esimd::simd<float, N> v = mail::opaque<N>(input(tok, col + (own_rank ^ d) * N), zero);
      uint8_t *dst = pack_base + static_cast<size_t>(d - 1) * peer_stride_bytes;
      if constexpr (B16) {
        const esimd::simd<bf16, N> bv = v;
        bv.copy_to(reinterpret_cast<bf16 *>(dst) + local_at);
      } else {
        v.copy_to(reinterpret_cast<float *>(dst) + local_at);
      }
    }
  }
};

// Local Copy-Engine RS take + exact (p0+p1)+(p2+p3) FP32 sum + SLM token-peak INT8 quantisation.
// Polls 3 L2-cached 64 B completion flags once per WG on lane 0, reads 3 peer buffers past L1/L2, and quantises to send.
template <int MoeRows, bool B16, typename Input>
struct OctRsTakeCeI8K {
  int own_rank;
  size_t stripes;
  int tok0;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  const uint8_t *recv_base;
  size_t peer_stride_bytes;
  const uint32_t *ce_flags_own;
  uint32_t rs_seq;
  float *send_slice;
  float *scales_dst;
  uint32_t *epoch_s;
  Input input;
  const uint32_t *rs_cnt_ptr = nullptr;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    esimd::slm_init<128>();
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int lane = static_cast<int>(it.get_local_id(1));
    const int tok = tok0 + local_tok;
    const int col = lane * 4 * N;
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + static_cast<size_t>(lane)) * N;
    esimd::simd<float, N> v = mail::opaque<N>(input(tok, col + own_rank * N), zero);
    if constexpr (B16) v = esimd::simd<bf16, N>(v);
    if (lane == 0) {
      const uint32_t want = ce_resolve_want(rs_cnt_ptr, rs_seq);
      const bool ok = wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
      esimd::slm_scalar_store<uint32_t>(64u, ok ? 1u : 0u);
    }
    esimd::barrier();
    if (esimd::slm_scalar_load<uint32_t>(64u) == 0u) return;
    auto load_peer = [&](int d) SYCL_ESIMD_FUNCTION -> esimd::simd<float, N> {
      const uint8_t *src = recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes;
      if constexpr (B16) {
        const auto words =
            esimd::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t *>(src) + local_at / 2, kCePeerLdUc);
        return esimd::simd<float, N>(mail::unpack_bf16<N>(words));
      } else {
        return esimd::block_load<float, N>(reinterpret_cast<const float *>(src) + local_at, kCePeerLdUc);
      }
    };
    const esimd::simd<float, N> p01 = mail::opaque<N>(v + load_peer(1), zero);
    const esimd::simd<float, N> p23 = mail::opaque<N>(load_peer(2) + load_peer(3), zero);
    const esimd::simd<float, N> sum = p01 + p23;
    quant_i8_stripe_epilogue(sum, local_tok, lane, stripes, local_at, send_slice, scales_dst, epoch_s);
  }
};

// Local Copy-Engine RS take + exact (p0+p1)+(p2+p3) FP32 sum for BF16 or FP32 Hop-3 formats.
template <int MoeRows, bool B16, typename Input>
struct OctRsTakeCeK {
  int own_rank;
  size_t stripes;
  int tok0;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  const uint8_t *recv_base;
  size_t peer_stride_bytes;
  const uint32_t *ce_flags_own;
  uint32_t rs_seq;
  float *dst_buf;
  uint32_t *epoch_s;
  Format format;
  Input input;
  const uint32_t *rs_cnt_ptr = nullptr;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    esimd::slm_init<64>();
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int lane = static_cast<int>(it.get_local_id(1));
    const int tok = tok0 + local_tok;
    const int col = lane * 4 * N;
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + static_cast<size_t>(lane)) * N;
    esimd::simd<float, N> v = mail::opaque<N>(input(tok, col + own_rank * N), zero);
    if constexpr (B16) v = esimd::simd<bf16, N>(v);
    if (lane == 0) {
      const uint32_t want = ce_resolve_want(rs_cnt_ptr, rs_seq);
      const bool ok = wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
      esimd::slm_scalar_store<uint32_t>(0u, ok ? 1u : 0u);
    }
    esimd::barrier();
    if (esimd::slm_scalar_load<uint32_t>(0u) == 0u) return;
    auto load_peer = [&](int d) SYCL_ESIMD_FUNCTION -> esimd::simd<float, N> {
      const uint8_t *src = recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes;
      if constexpr (B16) {
        const auto words =
            esimd::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t *>(src) + local_at / 2, kCePeerLdUc);
        return esimd::simd<float, N>(mail::unpack_bf16<N>(words));
      } else {
        return esimd::block_load<float, N>(reinterpret_cast<const float *>(src) + local_at, kCePeerLdUc);
      }
    };
    const esimd::simd<float, N> p01 = mail::opaque<N>(v + load_peer(1), zero);
    const esimd::simd<float, N> p23 = mail::opaque<N>(load_peer(2) + load_peer(3), zero);
    const esimd::simd<float, N> sum = p01 + p23;
    if (format == Format::bf16) {
      esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + local_at);
    } else {
      sum.copy_to(dst_buf + local_at);
    }
    if (format != Format::i8 && local_at == 0) {
      auto epoch = esimd::block_load<uint32_t, 4>(epoch_s);
      epoch += 1u;
      esimd::block_store<uint32_t, 4>(epoch_s, epoch);
    }
  }
};

// Fused RS take + SLM token-peak INT8 quantisation for split and multi-slice TP8 paths (all MoeRows):
// skips the intermediate FP32 scratch round-trip and saves one kernel launch per call/slice.
template <int MoeRows, bool B16, typename Input>
struct OctRsTakeSliceI8K {
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  int tok0;
  int ntok;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *send_slice;
  float *scales_dst;
  uint32_t *epoch_s;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    esimd::slm_init<16 * sizeof(float)>();
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int lane = static_cast<int>(it.get_local_id(1));
    const int tok = tok0 + local_tok;
    const int col = lane * 4 * N;
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + lane) * N;
    const RsTile tile(slot_base, token_width, tok0, ntok, local_tok, lane);
    const auto v = mail::opaque<N>(input(tok, col + qp.rank * N), zero);
    const auto sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    quant_i8_stripe_epilogue(sum, local_tok, lane, stripes, local_at, send_slice, scales_dst, epoch_s);
  }
};

// Fused single-launch striped RS + SLM token-peak INT8 quantisation for non-split TP8 decode and small slices
// (items <= kQuadSplitItems): skips the intermediate FP32 scratch round-trip and eliminates the separate quant launch.
template <int MoeRows, bool B16, typename Input>
struct OctReduceScatterI8K {
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  int tok0;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *send_buf;
  float *scales_dst;
  uint32_t *sent;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    esimd::slm_init<16 * sizeof(float)>();
    const int local_tok = static_cast<int>(it.get_global_id(0));
    const int tok = tok0 + local_tok;
    const int lane = static_cast<int>(it.get_local_id(1));
    const int col = lane * 4 * N;
    const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
    esimd::simd<float, N> v;
#pragma unroll 1
    for (int d = 3;; --d) {
      v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
      if (d == 0) break;
      uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
      if constexpr (B16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
      else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
    }
    const auto sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    const size_t local_at = (static_cast<size_t>(local_tok) * stripes + lane) * N;
    quant_i8_stripe_epilogue(sum, local_tok, lane, stripes, local_at, send_buf, scales_dst, sent);
  }
};

// 32-core-saturated single-launch striped RS + L2 token-peak INT8 quantisation for TP8 decode R=2..16:
// spreads tokens * stripes 1-thread WGs across all 32 Xe2 cores (zero SLM, zero intra-WG barrier),
// computes the exact per-token peak via unused Slot-3 scratch + self-resetting sent[60..61] L2 barrier,
// and bumps sent[0..3] on the final departing WG for 100% SYCL graph-replay safety.
template <int MoeRows, bool B16, typename Input>
struct OctReduceScatterI8WideK {
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  int tokens;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *send_buf;
  float *scales_dst;
  float *scratch_buf;
  uint32_t *sent;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    constexpr auto kPubF4 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>,
                                              esimd::alignment<4>};
    constexpr auto kRdF64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                              esimd::alignment<64>};
    constexpr auto kRdE16 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                              esimd::alignment<16>};
    constexpr auto kPubE16 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::write_back>,
                                               esimd::alignment<16>};
    constexpr auto kAtomL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::write_back>};
    const int tok = static_cast<int>(it.get_global_id(0));
    const int lane = static_cast<int>(it.get_global_id(1));
    const int col = lane * 4 * N;
    const uint32_t total_wgs = static_cast<uint32_t>(tokens) * static_cast<uint32_t>(stripes);
    const uint32_t next_epoch = static_cast<uint32_t>(esimd::block_load<uint32_t, 4>(sent, kRdE16)[0]) + 1u;

    const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
    esimd::simd<float, N> v;
#pragma unroll 1
    for (int d = 3;; --d) {
      v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
      if (d == 0) break;
      uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
      if constexpr (B16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
      else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
    }
    const esimd::simd<float, N> sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    const float lmax = esimd::hmax<float>(esimd::abs(sum));
    float *tok_peaks = scratch_buf + static_cast<size_t>(tok) * 16u;
    esimd::block_store<float, 1>(tok_peaks + lane, esimd::simd<float, 1>(lmax), kPubF4);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();

    const esimd::simd<uint32_t, 1> off0(0u);
    const esimd::simd_mask<1> mask(1);
    const auto arrived = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(sent + kWideArriveOff, off0, mask);
    bool ok = true;
    if (static_cast<uint32_t>(arrived[0]) + 1u < total_wgs) {
      const uint64_t t0 = esimd::rdtsc();
      while (static_cast<uint32_t>(
                 esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(sent + kWideArriveOff, off0, mask, kAtomL2)[0]) <
             total_wgs) {
        if (esimd::rdtsc() - t0 > wait_cycles) {
          error[0] = 1u;
          ok = false;
          break;
        }
        const uint64_t t1 = esimd::rdtsc();
        while (esimd::rdtsc() - t1 < 16u) {
        }
      }
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();

    if (ok) {
      esimd::simd<float, 16> pvec = esimd::block_load<float, 16>(tok_peaks, kRdF64);
      const esimd::simd<uint32_t, 16> idx(0u, 1u);
      pvec.merge(esimd::simd<float, 16>(0.f), idx >= static_cast<uint32_t>(stripes));
      const float peak = esimd::hmax<float>(pvec);
      if (lane == 0) scales_dst[tok] = row_scale(peak);
      const float inv = peak > 0.f ? static_cast<float>(esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(peak))[0]) : 0.f;
      const auto rounded = esimd::rnde<float, N>(sum * inv);
      const esimd::simd<int8_t, N> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
      const size_t local_at = (static_cast<size_t>(tok) * stripes + lane) * N;
      codes.copy_to(reinterpret_cast<int8_t *>(send_buf) + local_at);
    }

    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
    const auto departed = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(sent + kWideDepartOff, off0, mask);
    if (static_cast<uint32_t>(departed[0]) + 1u == total_wgs) {
      const esimd::simd<uint32_t, 1> z1(0u);
      esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(sent + kWideArriveOff, off0, z1, mask);
      esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(sent + kWideDepartOff, off0, z1, mask);
      esimd::block_store<uint32_t, 4>(sent, esimd::simd<uint32_t, 4>(next_epoch), kPubE16);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
    }
  }
};

template <int MoeRows, bool Oct, bool B16, typename Input>
struct OctReduceScatterK {
  Plan plan;
  mail::QuadPeers qp;
  size_t slot_base;
  size_t stripes;
  int token_width;
  uint32_t zero;
  uint64_t wait_cycles;
  uint32_t *error;
  float *dst_buf;
  uint32_t *sent;
  bf16 *out;
  Input input;

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int N = mail::kMailMsgWords;
    const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
    const int col = lane * 4 * N;
    const size_t at = (static_cast<size_t>(tok) * stripes + lane) * N;
    const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
    esimd::simd<float, N> v;
#pragma unroll 1
    for (int d = 3;; --d) {
      v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
      if (d == 0) break;
      uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
      if constexpr (B16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
      else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
    }
    const auto sum = mail::take_stripe<B16>(v, qp, tile, wait_cycles, error, zero);
    if constexpr (!Oct) {
      gather(plan, qp, at, sum, wait_cycles, error, out);
      return;
    } else {
      if (plan.format == Format::bf16) {
        esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + at);
      } else {
        sum.copy_to(dst_buf + at);
      }
      if (plan.format != Format::i8 && at == 0) {
        auto epoch = esimd::block_load<uint32_t, 4>(sent);
        epoch += 1u;
        esimd::block_store<uint32_t, 4>(sent, epoch);
      }
    }
  }
};

// Input produces one FP32 tile from a partial or directly from the expert rows.
// Only same-socket inboxes and local scratch/send buffers enter these kernels.
// P2P mailbox launches always use wg=1 (no SLM, no barriers) so tiles spread
// across all 32 Xe cores. When Copy-Engine overlap triggers (dma_slices >= 2 on
// an eager queue), pipelines 2 or 4 disjoint token slices over the dedicated
// Copy Engine queue (strictly Copy-Engine memcpy, never cross-socket shader writes).
template <int MoeRows, typename Input>
sycl::event oct_intra_quad(sycl::queue &q, int rows, int n, const PairWire &wire, int parity, bf16 *out, Input input,
                           const MhcPostPreArgs *mhc = nullptr, const bf16 *fn_vnni = nullptr) {
  constexpr int N = mail::kMailMsgWords;
  const auto &quad = wire.quad;
  const auto &dma = quad.dma;
  const bool oct = quad.cards == kWireOctMax;
  if (oct) check_dma(q, quad);
  const int token_width = (oct && dma.token_width) ? dma.token_width : n;
  const int max_tokens = rows * (n / token_width);
  const int tokens = (oct && dma.live_tokens > 0 && dma.live_tokens < max_tokens) ? dma.live_tokens : max_tokens;
  const Plan plan{rows, n, dma.n_max, parity & 1, oct ? policy().format(tokens) : Format::bf16, token_width, true,
                  tokens};
  const mail::QuadPeers qp = mail::intra_quad_peers(quad);
  float *send = oct ? plan.send(dma.buf[quad.card], dma.hold) : nullptr;
  float *dst_buf = oct ? (plan.format == Format::i8 ? plan.scratch(dma.buf[quad.card]) : send) : nullptr;
  uint32_t *sent = dma.sent, *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool b16 = policy().hop1_bf16;
  const bool split = plan.split_rs();
  const size_t stripes = plan.width() / N;
  const size_t slot_base = pair_slot_at(plan.parity, 0, n, 0);

  const bool fuse_i8 = oct && plan.fuse_rs_i8();
  const bool fuse_mhc =
      oct && mhc != nullptr && fn_vnni != nullptr && out != nullptr && can_fuse_striped_mhc_post_pre(plan, mhc->shape);
  const bool fuse_mhc_mpk =
      fuse_mhc && can_fuse_striped_decode_mhc_mpk(plan, mhc->shape, mhc->norm_w) &&
      mhc->scratch.part != nullptr && mhc->scratch.count != nullptr && wide_rs_i8_enabled(q);
  const bool fuse_mhc_mid = fuse_mhc && can_fuse_decode_ce_mhc(plan, mhc->shape, mhc->norm_w) &&
                            mhc->scratch.part != nullptr && mhc->scratch.count != nullptr && wide_rs_i8_enabled(q);
  float *ss_scratch = oct ? plan.scratch(dma.buf[quad.card]) : nullptr;
  // TP8 Wide Decode Copy-Engine Intra-Socket RS+AG (R=16..64, H=4096/5120):
  // uses dedicated 2,880 KiB/card dec_recv (0 quad.inbox pollution -> replay-safe with StepGraph shader interleaving),
  // Copy-Engine cross-socket Hop 3, and 40-WG OctCeAgMhcPostPreMpkK (full 32-core saturation).
  if (oct && plan.dec_ce()) {
    const size_t rs_peer_b = ce_peer_stride_bytes(tokens, plan.width(), b16);
    const size_t ag_peer_b = ce_peer_stride_bytes(tokens, plan.width(), true);
    const size_t ss_off = (3u * rs_peer_b + ag_peer_b + 255u) & ~size_t(255u);
    const size_t ss_bytes = static_cast<size_t>(tokens) * 64u * sizeof(float);
    if (3u * rs_peer_b <= kDecCeRsParityBytes && 3u * ag_peer_b <= kDecCeAgParityBytes &&
        ss_off + ss_bytes <= plan.slot() * sizeof(float)) {
      const CeQuadInfo ce = ce_prepare_tp8_decode(q, quad);
      if (ce.dec_ok()) {
        if (!ce.recording) ce_wait_prev_stage(q, quad);
        const size_t card = static_cast<size_t>(quad.card), peer = card ^ 4;
        const int rank = qp.rank;
        uint8_t *pack_s = reinterpret_cast<uint8_t *>(ss_scratch);
        bf16 *ag_send_s = reinterpret_cast<bf16 *>(pack_s + 3u * rs_peer_b);
        float *ss_disjoint = reinterpret_cast<float *>(pack_s + ss_off);
        const size_t r0_off = ce_dec_rs_off(plan.parity);
        const size_t r1_off = ce_dec_ag_off(plan.parity);
        const sycl::nd_range<2> pack_range({static_cast<size_t>(tokens), stripes}, {1, 1});
        const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
        const sycl::event ev_pack =
            b16 ? q.parallel_for(pack_range,
                                 OctRsPackBf16K<MoeRows, true, Input>{rank, stripes, 0, zero, pack_s, rs_peer_b, input})
                : q.parallel_for(
                      pack_range,
                      OctRsPackBf16K<MoeRows, false, Input>{rank, stripes, 0, zero, pack_s, rs_peer_b, input});
        uint32_t rs_seq = 0;
        const uint32_t *own_rs_flags = nullptr;
        const uint32_t *rs_cnt_ptr = nullptr;
        if (ce.recording) {
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            q.memcpy(ce.dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_peer_b,
                     pack_s + static_cast<size_t>(d - 1) * rs_peer_b, rs_peer_b);
          }
          const size_t fl_off = ce_graph_rs_flag_off(plan.parity);
          const size_t cnt_off = ce_graph_cnt_off(0, plan.parity);
          ce_device_flag(q, rank, ce.flags, fl_off, cnt_off);
          own_rs_flags = ce.flags[rank] + fl_off;
          rs_cnt_ptr = ce.flags[rank] + cnt_off;
        } else {
          rs_seq = ce_next_rs_seq(q, quad, plan.parity, 0);
          const size_t rs_flag_off = ce_rs_flag_off(plan.parity, 0);
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            uint8_t *peer_r0 = ce.dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_peer_b;
            const uint8_t *local_p = pack_s + static_cast<size_t>(d - 1) * rs_peer_b;
            if (k == 1) ce.cq->memcpy(peer_r0, local_p, rs_peer_b, ev_pack);
            else ce.cq->memcpy(peer_r0, local_p, rs_peer_b);
            ce.cq->memcpy(ce.flags[peer_rank] + rs_flag_off + static_cast<size_t>(rank) * kCeFlagLineStride,
                          ce.seq_tab + static_cast<size_t>(rs_seq) * kCeFlagLineStride,
                          kCeFlagLineStride * sizeof(uint32_t));
          }
          own_rs_flags = ce.flags[rank] + rs_flag_off;
        }
        const uint8_t *own_r0 = ce.dec_recv[rank] + r0_off;
        sycl::event ev_ready;
        if (fuse_i8) {
          ev_ready =
              b16 ? q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, true, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                                error, own_r0, rs_peer_b, own_rs_flags,
                                                                                rs_seq, send, plan.scales(send), sent,
                                                                                input, rs_cnt_ptr})
                  : q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, false, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                                 error, own_r0, rs_peer_b, own_rs_flags,
                                                                                 rs_seq, send, plan.scales(send), sent,
                                                                                 input, rs_cnt_ptr});
        } else {
          const Format fmt = plan.format;
          ev_ready =
              b16 ? q.parallel_for(qrange, OctRsTakeCeK<MoeRows, true, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                              error, own_r0, rs_peer_b, own_rs_flags,
                                                                              rs_seq, send, sent, fmt, input,
                                                                              rs_cnt_ptr})
                  : q.parallel_for(qrange, OctRsTakeCeK<MoeRows, false, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                               error, own_r0, rs_peer_b, own_rs_flags,
                                                                               rs_seq, send, sent, fmt, input,
                                                                               rs_cnt_ptr});
        }
        // Cross-socket Hop 3 runs on q.memcpy (UR-managed copy path, never the raw imported bcs copy_queue).
        float *recv_peer = plan.receive(dma.buf[peer]);
        float *recv_own = plan.receive(dma.buf[card]);
        (void)ev_ready;
        copy_to_peer(q, recv_peer, send, plan.bytes());
        const sycl::event ev_add = wait_add_ce_slice(q, plan, wire, 0, 0, tokens, send, recv_own, out, ag_send_s);
        uint32_t ag_seq = 0;
        const uint32_t *own_ag_flags = nullptr;
        const uint32_t *ag_cnt_ptr = nullptr;
        sycl::event last_ag_copy{};
        if (ce.recording) {
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            q.memcpy(ce.dec_recv[peer_rank] + r1_off + static_cast<size_t>(d - 1) * ag_peer_b, ag_send_s, ag_peer_b);
          }
          const size_t fl_off = ce_graph_ag_flag_off(plan.parity);
          const size_t cnt_off = ce_graph_cnt_off(1, plan.parity);
          ce_device_flag(q, rank, ce.flags, fl_off, cnt_off);
          own_ag_flags = ce.flags[rank] + fl_off;
          ag_cnt_ptr = ce.flags[rank] + cnt_off;
        } else {
          ag_seq = ce_next_ag_seq(q, quad, plan.parity, 0);
          const size_t ag_flag_off = ce_ag_flag_off(plan.parity, 0);
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            uint8_t *peer_r1 = ce.dec_recv[peer_rank] + r1_off + static_cast<size_t>(d - 1) * ag_peer_b;
            if (k == 1) ce.cq->memcpy(peer_r1, ag_send_s, ag_peer_b, ev_add);
            else ce.cq->memcpy(peer_r1, ag_send_s, ag_peer_b);
            last_ag_copy = ce.cq->memcpy(ce.flags[peer_rank] + ag_flag_off + static_cast<size_t>(rank) * kCeFlagLineStride,
                                         ce.seq_tab + static_cast<size_t>(ag_seq) * kCeFlagLineStride,
                                         kCeFlagLineStride * sizeof(uint32_t));
          }
          own_ag_flags = ce.flags[rank] + ag_flag_off;
        }
        const uint8_t *own_r1 = ce.dec_recv[rank] + r1_off;
        sycl::event last_ev;
        if (fuse_mhc_mpk) {
          last_ev = ce_ag_mhc_post_pre_mpk(q, rank, tokens, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq,
                                           ag_cnt_ptr, wait_cycles, error, ss_disjoint, 64u, out, *mhc, fn_vnni);
        } else if (fuse_mhc_mid) {
          last_ev = ce_ag_mhc_post_pre_mid(q, rank, tokens, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq,
                                           ag_cnt_ptr, wait_cycles, error, out, *mhc, fn_vnni);
        } else if (fuse_mhc) {
          last_ev = ce_ag_mhc_post_pre_slice(q, rank, 0, tokens, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq,
                                             wait_cycles, error, out, *mhc, fn_vnni, ag_cnt_ptr);
        } else {
          last_ev = ce_ag_take_slice(q, rank, 0, tokens, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq, wait_cycles,
                                     error, out, ag_cnt_ptr);
        }
        if (!ce.recording) ce_record_last_event(q, quad, last_ag_copy);
        return last_ev;
      }
    }
  }
  const int nslices = oct ? plan.dma_slices() : 1;
  if (oct && nslices >= 2) {
    // Off while a host reboot (PCI SERR) near the first folded prompt is open: folded sums use the shader ring below.
    constexpr bool kEnablePrefillCeRsAg = false;
    // Folded prefill only: the copies leave raw data in quad.inbox. The next shader call cleans it, but a recorded
    // decode step would read it as mail. No decode set is folded.
    if (kEnablePrefillCeRsAg && split && plan.token_width < plan.n && plan.ce_rs_ag_fits(nslices, b16)) {
      const int ring = Plan::dma_ring_slots(nslices);
      const CeQuadInfo ce = ce_prepare_tp8(q, quad, n, ring);
      if (ce.ok()) {
        ce_wait_prev_stage(q, quad);
        sycl::queue *cq = ce.cq;
        const size_t card = static_cast<size_t>(quad.card), peer = card ^ 4;
        const int sock = quad.card & ~3;
        const int rank = qp.rank;
        const size_t s_stride = plan.slice_stride(nslices);
        const size_t scratch_slot_bytes = s_stride * sizeof(float);
        float *recv_peer_base = plan.receive(dma.buf[peer]);
        float *recv_own_base = plan.receive(dma.buf[card]);
        uint8_t *scratch_base = reinterpret_cast<uint8_t *>(ss_scratch);
        const size_t r0_parity_off = pair_slot_at(plan.parity, 0, n, 0) * sizeof(uint32_t);
        const size_t r1_parity_off = (pair_hop_words(n) + pair_slot_at(plan.parity, 0, n, 0)) * sizeof(uint32_t);
        const Format fmt = plan.format;

        sycl::event ev_ag_ce[kMaxPipeSlices];
        auto submit_ce_rs_slice = [&](int s) {
          const int slot = s & (kMaxDmaSlices - 1);
          const int tok0 = plan.slice_tok0(s, nslices);
          const int ntok = plan.slice_ntok(s, nslices);
          const size_t rs_peer_b = ce_peer_stride_bytes(ntok, plan.width(), b16);
          uint8_t *pack_s = scratch_base + static_cast<size_t>(slot) * scratch_slot_bytes;
          float *send_s = send + static_cast<size_t>(slot) * s_stride;
          float *recv_peer_s = recv_peer_base + static_cast<size_t>(slot) * s_stride;
          uint32_t *epoch_s = sent + slice_epoch_off(slot);
          const uint32_t rs_seq = ce_next_rs_seq(q, quad, plan.parity, slot);
          const size_t rs_flag_off = ce_rs_flag_off(plan.parity, slot);
          const sycl::nd_range<2> qrange({static_cast<size_t>(ntok), stripes}, {1, stripes});

          const sycl::event ev_pack =
              b16 ? q.parallel_for(qrange, OctRsPackBf16K<MoeRows, true, Input>{rank, stripes, tok0, zero, pack_s,
                                                                                rs_peer_b, input})
                  : q.parallel_for(qrange, OctRsPackBf16K<MoeRows, false, Input>{rank, stripes, tok0, zero, pack_s,
                                                                                 rs_peer_b, input});
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            uint8_t *peer_r0 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(sock + peer_rank)]) +
                               r0_parity_off + static_cast<size_t>(slot) * ce.inbox_slot_bytes +
                               static_cast<size_t>(d - 1) * rs_peer_b;
            const uint8_t *local_p = pack_s + static_cast<size_t>(d - 1) * rs_peer_b;
            if (k == 1) cq->memcpy(peer_r0, local_p, rs_peer_b, ev_pack);
            else cq->memcpy(peer_r0, local_p, rs_peer_b);
            cq->memcpy(ce.flags[peer_rank] + rs_flag_off + static_cast<size_t>(rank) * kCeFlagLineStride,
                       ce.seq_tab + static_cast<size_t>(rs_seq) * kCeFlagLineStride, kCeFlagLineStride * sizeof(uint32_t));
          }
          const uint8_t *own_r0 = reinterpret_cast<const uint8_t *>(qp.own) + r0_parity_off +
                                  static_cast<size_t>(slot) * ce.inbox_slot_bytes;
          const uint32_t *own_rs_flags = ce.flags[rank] + rs_flag_off;
          sycl::event ev_ready;
          if (fuse_i8) {
            ev_ready =
                b16 ? q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, true, Input>{rank, stripes, tok0, zero, wait_cycles,
                                                                                  error, own_r0, rs_peer_b, own_rs_flags,
                                                                                  rs_seq, send_s,
                                                                                  plan.slice_scales(send_s, ntok),
                                                                                  epoch_s, input})
                    : q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, false, Input>{rank, stripes, tok0, zero, wait_cycles,
                                                                                   error, own_r0, rs_peer_b, own_rs_flags,
                                                                                   rs_seq, send_s,
                                                                                   plan.slice_scales(send_s, ntok),
                                                                                   epoch_s, input});
          } else {
            ev_ready =
                b16 ? q.parallel_for(qrange, OctRsTakeCeK<MoeRows, true, Input>{rank, stripes, tok0, zero, wait_cycles,
                                                                                error, own_r0, rs_peer_b, own_rs_flags,
                                                                                rs_seq, send_s, epoch_s, fmt, input})
                    : q.parallel_for(qrange, OctRsTakeCeK<MoeRows, false, Input>{rank, stripes, tok0, zero, wait_cycles,
                                                                                 error, own_r0, rs_peer_b, own_rs_flags,
                                                                                 rs_seq, send_s, epoch_s, fmt, input});
          }
          (void)ev_ready;
          copy_to_peer(q, recv_peer_s, send_s, plan.slice_bytes(ntok));
        };

        const int init_submit = nslices < kMaxDmaSlices ? nslices : kMaxDmaSlices;
        for (int s = 0; s < init_submit; ++s) submit_ce_rs_slice(s);
        sycl::event last_ev;
        for (int k = 0; k < nslices; ++k) {
          const int slot = k & (kMaxDmaSlices - 1);
          const int tok0 = plan.slice_tok0(k, nslices);
          const int ntok = plan.slice_ntok(k, nslices);
          const size_t rs_peer_b = ce_peer_stride_bytes(ntok, plan.width(), b16);
          const size_t ag_peer_b = ce_peer_stride_bytes(ntok, plan.width(), true);
          float *send_s = send + static_cast<size_t>(slot) * s_stride;
          float *recv_own_s = recv_own_base + static_cast<size_t>(slot) * s_stride;
          bf16 *ag_send_s = reinterpret_cast<bf16 *>(scratch_base + static_cast<size_t>(slot) * scratch_slot_bytes +
                                                     3u * rs_peer_b);
          const uint32_t ag_seq = ce_next_ag_seq(q, quad, plan.parity, slot);
          const size_t ag_flag_off = ce_ag_flag_off(plan.parity, slot);

          const sycl::event ev_add =
              wait_add_ce_slice(q, plan, wire, slot, tok0, ntok, send_s, recv_own_s, out, ag_send_s);
          sycl::event last_ag_copy;
          for (int p = 1; p < kWireCardsMax; ++p) {
            const int peer_rank = ce_send_order(rank, p);
            const int d = peer_rank ^ rank;
            uint8_t *peer_r1 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(sock + peer_rank)]) +
                               r1_parity_off + static_cast<size_t>(slot) * ce.inbox_slot_bytes +
                               static_cast<size_t>(d - 1) * ag_peer_b;
            if (p == 1) cq->memcpy(peer_r1, ag_send_s, ag_peer_b, ev_add);
            else cq->memcpy(peer_r1, ag_send_s, ag_peer_b);
            last_ag_copy = cq->memcpy(ce.flags[peer_rank] + ag_flag_off + static_cast<size_t>(rank) * kCeFlagLineStride,
                                      ce.seq_tab + static_cast<size_t>(ag_seq) * kCeFlagLineStride,
                                      kCeFlagLineStride * sizeof(uint32_t));
          }
          ev_ag_ce[k] = last_ag_copy;
          const uint8_t *own_r1 = reinterpret_cast<const uint8_t *>(qp.own) + r1_parity_off +
                                  static_cast<size_t>(slot) * ce.inbox_slot_bytes;
          const uint32_t *own_ag_flags = ce.flags[rank] + ag_flag_off;
          if (fuse_mhc) {
            last_ev = ce_ag_mhc_post_pre_slice(q, rank, tok0, ntok, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq,
                                               wait_cycles, error, out, *mhc, fn_vnni);
          } else {
            last_ev = ce_ag_take_slice(q, rank, tok0, ntok, stripes, own_r1, ag_peer_b, own_ag_flags, ag_seq,
                                       wait_cycles, error, out);
          }
          // Reuse ring slot ((k-1)&3) for slice k+3 ONLY AFTER AgTake(k) observed all 3 intra-socket peers'
          // AG_CE(k) flags (proving every peer completed Take(k-1) and AgTake(k-1)) and WaitAdd(k) observed
          // cross-socket peer's Hop-3 flag (proving cross-socket peer completed WaitAdd(k-1)), plus local
          // ev_ag_ce[k-1] ensuring local cq finished reading Slot 3 slot ((k-1)&3).
          if (k >= 1 && k + kMaxDmaSlices - 1 < nslices) {
            q.ext_oneapi_submit_barrier({ev_ag_ce[k - 1]});
            submit_ce_rs_slice(k + kMaxDmaSlices - 1);
          }
        }
        ce_record_last_event(q, quad, ev_ag_ce[nslices - 1]);
        return last_ev;
      }
    }
    if (copy_queue(q) != nullptr) {
      ce_clean_dirty_inbox(q, quad, pair_wire_words(n, quad.cards), wait_cycles, error);
      const size_t card = static_cast<size_t>(quad.card), peer = card ^ 4;
      const size_t s_stride = plan.slice_stride(nslices);
      float *recv_peer_base = plan.receive(dma.buf[peer]);
      float *recv_own_base = plan.receive(dma.buf[card]);
      const bool is_i8 = plan.format == Format::i8;
      const Format fmt = plan.format;
      const bool profile = plan.token_width < plan.n && hop_profile(q);
      HopLaunches launches;
      auto timed = [&](Hop hop, const sycl::event &ev) {
        if (profile) launches.emplace_back(hop, ev);
        return ev;
      };

      auto run_rs_slice = [&]<bool B16>(int tok0, int ntok, float *send_s, uint32_t *epoch_s) -> sycl::event {
        const sycl::nd_range<2> qrange({static_cast<size_t>(ntok), stripes}, {1, stripes});
        const bool small_slice = static_cast<size_t>(ntok) * stripes <= mail::kQuadSplitItems;
        if (fuse_i8 && small_slice) {
          return q.parallel_for(
              qrange, OctReduceScatterI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, tok0, zero,
                                                               wait_cycles, error, send_s,
                                                               plan.slice_scales(send_s, ntok), epoch_s, input});
        }
        const OctRsSendK<MoeRows, B16, Input> rs_send{qp, slot_base, token_width, tok0, ntok, zero, input};
        timed(Hop::hop1_rs, q.parallel_for(rs_send.range(), rs_send));
        if (fuse_i8) {
          return q.parallel_for(
              qrange, OctRsTakeSliceI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, tok0, ntok, zero,
                                                             wait_cycles, error, send_s,
                                                             plan.slice_scales(send_s, ntok), epoch_s, input});
        }
        const sycl::nd_range<2> srange({static_cast<size_t>(ntok), stripes}, {1, 1});
        float *take_dst = is_i8 ? (dst_buf + static_cast<size_t>(tok0) * stripes * N) : send_s;
        const sycl::event ev_take = q.parallel_for(
            srange, OctRsTakeSliceK<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, tok0, ntok, zero,
                                                         wait_cycles, error, take_dst, epoch_s, fmt, input});
        return is_i8 ? quant_i8_rs_slice(q, plan, tok0, ntok, dst_buf, send_s, epoch_s) : ev_take;
      };

      auto submit_rs_dma = [&](int s) {
        const int slot = s & (kMaxDmaSlices - 1);
        const int tok0 = plan.slice_tok0(s, nslices);
        const int ntok = plan.slice_ntok(s, nslices);
        float *send_s = send + static_cast<size_t>(slot) * s_stride;
        float *recv_peer_s = recv_peer_base + static_cast<size_t>(slot) * s_stride;
        uint32_t *epoch_s = sent + slice_epoch_off(slot);
        const sycl::event ev_ready = b16 ? run_rs_slice.template operator()<true>(tok0, ntok, send_s, epoch_s)
                                         : run_rs_slice.template operator()<false>(tok0, ntok, send_s, epoch_s);
        timed(Hop::hop1_take, ev_ready);
        timed(Hop::hop3_cross, copy_to_peer(q, recv_peer_s, send_s, plan.slice_bytes(ntok)));
      };

      // Full 4-slot streaming ring: fill all min(nslices, 4) slots upfront on q (UR-managed cross-socket copy).
      // For nslices > 4, slice k+3 reuses slot ((k-1)&3) right after WaitAdd(k) observes peer's WaitAdd(k).
      const int init_submit = nslices < kMaxDmaSlices ? nslices : kMaxDmaSlices;
      for (int s = 0; s < init_submit; ++s) submit_rs_dma(s);
      sycl::event last_ev;
      for (int k = 0; k < nslices; ++k) {
        const int slot = k & (kMaxDmaSlices - 1);
        const int tok0 = plan.slice_tok0(k, nslices);
        const int ntok = plan.slice_ntok(k, nslices);
        float *send_s = send + static_cast<size_t>(slot) * s_stride;
        float *recv_own_s = recv_own_base + static_cast<size_t>(slot) * s_stride;
        const sycl::event ev_add = wait_add_rs_slice(q, plan, wire, slot, tok0, ntok, send_s, recv_own_s, out, fuse_mhc);
        timed(Hop::add_ag_send, ev_add);
        if (k >= 1 && k + kMaxDmaSlices - 1 < nslices) submit_rs_dma(k + kMaxDmaSlices - 1);
        if (fuse_mhc) {
          last_ev = timed(Hop::ag_take_mhc, gather_take_mhc_post_pre_slice(q, plan, qp, tok0, ntok, wait_cycles, error,
                                                                           out, *mhc, fn_vnni, plan.packed_gather()));
        } else if (static_cast<size_t>(ntok) * stripes > mail::kQuadSplitItems) {
          last_ev = timed(Hop::ag_take_mhc, gather_take_slice(q, plan, qp, tok0, ntok, wait_cycles, error, out));
        } else {
          last_ev = ev_add;
        }
      }
      if (profile) hop_report(quad.card, tokens, fuse_mhc, std::move(launches));
      return last_ev;
    }
  }

  ce_clean_dirty_inbox(q, quad, pair_wire_words(n, quad.cards), wait_cycles, error);
  if (fuse_i8) {
    const bool wide = plan.wide_rs_i8() && tokens <= kI8FusedMaxTokens && wide_rs_i8_enabled(q);
    const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
    const sycl::nd_range<2> wrange({static_cast<size_t>(tokens), stripes}, {1, 1});
    auto run_fused_i8 = [&]<bool B16>() -> sycl::event {
      if (split) {
        const OctRsSendK<MoeRows, B16, Input> rs_send{qp, slot_base, token_width, 0, tokens, zero, input};
        q.parallel_for(rs_send.range(), rs_send);
        return q.parallel_for(
            qrange, OctRsTakeSliceI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, 0, tokens, zero,
                                                           wait_cycles, error, send, plan.scales(send), sent, input});
      }
      if (wide) {
        return q.parallel_for(
            wrange, OctReduceScatterI8WideK<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, tokens, zero,
                                                                 wait_cycles, error, send, plan.scales(send),
                                                                 ss_scratch, sent, input});
      }
      return q.parallel_for(
          qrange, OctReduceScatterI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, 0, zero, wait_cycles,
                                                           error, send, plan.scales(send), sent, input});
    };
    if (b16) run_fused_i8.template operator()<true>();
    else run_fused_i8.template operator()<false>();
    if (fuse_mhc_mpk) return copy_add_rs_ag_mhc_post_pre_mpk(q, plan, wire, send, ss_scratch, out, *mhc, fn_vnni);
    const sycl::event ev = copy_add(q, plan, wire, send, out, fuse_mhc);
    if (fuse_mhc) return gather_take_mhc_post_pre_slice(q, plan, qp, 0, tokens, wait_cycles, error, out, *mhc, fn_vnni);
    return ev;
  }

  const sycl::nd_range<2> range({static_cast<size_t>(tokens), stripes}, {1, 1});
  auto run_unstriped = [&]<bool Oct, bool B16>() -> sycl::event {
    if (split) {
      const OctRsSendK<MoeRows, B16, Input> rs_send{qp, slot_base, token_width, 0, tokens, zero, input};
      q.parallel_for(rs_send.range(), rs_send);
      return q.parallel_for(
          range, OctRsTakeK<MoeRows, Oct, B16, Input>{plan, qp, slot_base, stripes, token_width, tokens, zero,
                                                      wait_cycles, error, dst_buf, sent, out, input});
    }
    return q.parallel_for(
        range, OctReduceScatterK<MoeRows, Oct, B16, Input>{plan, qp, slot_base, stripes, token_width, zero, wait_cycles,
                                                           error, dst_buf, sent, out, input});
  };

  sycl::event event;
  if (oct) event = b16 ? run_unstriped.template operator()<true, true>() : run_unstriped.template operator()<true, false>();
  else event = b16 ? run_unstriped.template operator()<false, true>() : run_unstriped.template operator()<false, false>();
  if (!oct) return split ? gather_take(q, plan, qp, wait_cycles, error, out) : event;
  if (plan.format == Format::i8) quant_i8_rs(q, plan, dst_buf, send, sent);
  if (fuse_mhc_mpk) return copy_add_rs_ag_mhc_post_pre_mpk(q, plan, wire, send, ss_scratch, out, *mhc, fn_vnni);
  const sycl::event ev = copy_add(q, plan, wire, send, out, fuse_mhc);
  if (fuse_mhc) return gather_take_mhc_post_pre_slice(q, plan, qp, 0, tokens, wait_cycles, error, out, *mhc, fn_vnni);
  return ev;
}

// Deferred striped RS-only entry point for P17-D MoE decode (TP8 R=2..16):
// executes OctReduceScatterI8WideK (or OctReduceScatterI8K / OctReduceScatterK + quant) directly from
// the fused expert combine functor into dma.buf send Slot 2 + sent[0], leaving Hop-3 DMA + AG + mhc_post_pre
// to pair_reduce_mhc_post_pre(..., /*part=*/nullptr, ...) at layer l+1 (zero intermediate FP32 hold round-trip).
template <int MoeRows, typename Input>
sycl::event oct_intra_quad_rs_only(sycl::queue &q, int rows, int n, const PairWire &wire, int parity, Input input) {
  constexpr int N = mail::kMailMsgWords;
  const auto &quad = wire.quad;
  const auto &dma = quad.dma;
  check_dma(q, quad);
  const int token_width = dma.token_width ? dma.token_width : n;
  const int max_tokens = rows * (n / token_width);
  const int tokens = (dma.live_tokens > 0 && dma.live_tokens < max_tokens) ? dma.live_tokens : max_tokens;
  const Plan plan{rows, n, dma.n_max, parity & 1, policy().format(tokens), token_width, true, tokens};
  const mail::QuadPeers qp = mail::intra_quad_peers(quad);
  float *send = plan.send(dma.buf[quad.card], dma.hold);
  float *ss_scratch = plan.scratch(dma.buf[quad.card]);
  float *dst_buf = plan.format == Format::i8 ? ss_scratch : send;
  uint32_t *sent = dma.sent, *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool b16 = policy().hop1_bf16;
  const bool split = plan.split_rs();
  const size_t stripes = plan.width() / N;
  const size_t slot_base = pair_slot_at(plan.parity, 0, n, 0);

  // TP8 Wide Decode Copy-Engine RS-only path (R=16..64, zero quad.inbox pollution, StepGraph-safe).
  if (plan.dec_ce()) {
    const size_t rs_peer_b = ce_peer_stride_bytes(tokens, plan.width(), b16);
    if (3u * rs_peer_b <= kDecCeRsParityBytes && 3u * rs_peer_b <= plan.slot() * sizeof(float)) {
      const CeQuadInfo ce = ce_prepare_tp8_decode(q, quad);
      if (ce.dec_ok()) {
        if (!ce.recording) ce_wait_prev_stage(q, quad);
        const int rank = qp.rank;
        uint8_t *pack_s = reinterpret_cast<uint8_t *>(ss_scratch);
        const size_t r0_off = ce_dec_rs_off(plan.parity);
        const sycl::nd_range<2> pack_range({static_cast<size_t>(tokens), stripes}, {1, 1});
        const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
        const sycl::event ev_pack =
            b16 ? q.parallel_for(pack_range,
                                 OctRsPackBf16K<MoeRows, true, Input>{rank, stripes, 0, zero, pack_s, rs_peer_b, input})
                : q.parallel_for(
                      pack_range,
                      OctRsPackBf16K<MoeRows, false, Input>{rank, stripes, 0, zero, pack_s, rs_peer_b, input});
        uint32_t rs_seq = 0;
        const uint32_t *own_rs_flags = nullptr;
        const uint32_t *rs_cnt_ptr = nullptr;
        sycl::event ev_rs_ce{};
        if (ce.recording) {
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            q.memcpy(ce.dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_peer_b,
                     pack_s + static_cast<size_t>(d - 1) * rs_peer_b, rs_peer_b);
          }
          const size_t fl_off = ce_graph_rs_flag_off(plan.parity);
          const size_t cnt_off = ce_graph_cnt_off(0, plan.parity);
          ce_device_flag(q, rank, ce.flags, fl_off, cnt_off);
          own_rs_flags = ce.flags[rank] + fl_off;
          rs_cnt_ptr = ce.flags[rank] + cnt_off;
        } else {
          rs_seq = ce_next_rs_seq(q, quad, plan.parity, 0);
          const size_t rs_flag_off = ce_rs_flag_off(plan.parity, 0);
          for (int k = 1; k < kWireCardsMax; ++k) {
            const int peer_rank = ce_send_order(rank, k);
            const int d = peer_rank ^ rank;
            uint8_t *peer_r0 = ce.dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_peer_b;
            const uint8_t *local_p = pack_s + static_cast<size_t>(d - 1) * rs_peer_b;
            if (k == 1) ce.cq->memcpy(peer_r0, local_p, rs_peer_b, ev_pack);
            else ce.cq->memcpy(peer_r0, local_p, rs_peer_b);
            ev_rs_ce = ce.cq->memcpy(ce.flags[peer_rank] + rs_flag_off + static_cast<size_t>(rank) * kCeFlagLineStride,
                                     ce.seq_tab + static_cast<size_t>(rs_seq) * kCeFlagLineStride,
                                     kCeFlagLineStride * sizeof(uint32_t));
          }
          own_rs_flags = ce.flags[rank] + rs_flag_off;
        }
        const uint8_t *own_r0 = ce.dec_recv[rank] + r0_off;
        sycl::event ev_ready;
        if (plan.fuse_rs_i8()) {
          ev_ready =
              b16 ? q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, true, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                                error, own_r0, rs_peer_b, own_rs_flags,
                                                                                rs_seq, send, plan.scales(send), sent,
                                                                                input, rs_cnt_ptr})
                  : q.parallel_for(qrange, OctRsTakeCeI8K<MoeRows, false, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                                 error, own_r0, rs_peer_b, own_rs_flags,
                                                                                 rs_seq, send, plan.scales(send), sent,
                                                                                 input, rs_cnt_ptr});
        } else {
          const Format fmt = plan.format;
          ev_ready =
              b16 ? q.parallel_for(qrange, OctRsTakeCeK<MoeRows, true, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                              error, own_r0, rs_peer_b, own_rs_flags,
                                                                              rs_seq, send, sent, fmt, input,
                                                                              rs_cnt_ptr})
                  : q.parallel_for(qrange, OctRsTakeCeK<MoeRows, false, Input>{rank, stripes, 0, zero, wait_cycles,
                                                                               error, own_r0, rs_peer_b, own_rs_flags,
                                                                               rs_seq, send, sent, fmt, input,
                                                                               rs_cnt_ptr});
        }
        if (!ce.recording) q.ext_oneapi_submit_barrier({ev_rs_ce});
        return ev_ready;
      }
    }
  }

  ce_clean_dirty_inbox(q, quad, pair_wire_words(n, quad.cards), wait_cycles, error);
  if (plan.fuse_rs_i8()) {
    const bool wide = plan.wide_rs_i8() && tokens <= kI8FusedMaxTokens && wide_rs_i8_enabled(q);
    const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
    const sycl::nd_range<2> wrange({static_cast<size_t>(tokens), stripes}, {1, 1});
    auto run_fused_i8 = [&]<bool B16>() -> sycl::event {
      if (split) {
        const OctRsSendK<MoeRows, B16, Input> rs_send{qp, slot_base, token_width, 0, tokens, zero, input};
        q.parallel_for(rs_send.range(), rs_send);
        return q.parallel_for(
            qrange, OctRsTakeSliceI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, 0, tokens, zero,
                                                           wait_cycles, error, send, plan.scales(send), sent, input});
      }
      if (wide) {
        return q.parallel_for(
            wrange, OctReduceScatterI8WideK<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, tokens, zero,
                                                                 wait_cycles, error, send, plan.scales(send),
                                                                 ss_scratch, sent, input});
      }
      return q.parallel_for(
          qrange, OctReduceScatterI8K<MoeRows, B16, Input>{qp, slot_base, stripes, token_width, 0, zero, wait_cycles,
                                                           error, send, plan.scales(send), sent, input});
    };
    return b16 ? run_fused_i8.template operator()<true>() : run_fused_i8.template operator()<false>();
  }
  const sycl::nd_range<2> range({static_cast<size_t>(tokens), stripes}, {1, 1});
  auto run_rs = [&]<bool B16>() -> sycl::event {
    if (split) {
      const OctRsSendK<MoeRows, B16, Input> rs_send{qp, slot_base, token_width, 0, tokens, zero, input};
      q.parallel_for(rs_send.range(), rs_send);
      return q.parallel_for(
          range, OctRsTakeK<MoeRows, true, B16, Input>{plan, qp, slot_base, stripes, token_width, tokens, zero,
                                                       wait_cycles, error, dst_buf, sent, nullptr, input});
    }
    return q.parallel_for(
        range, OctReduceScatterK<MoeRows, true, B16, Input>{plan, qp, slot_base, stripes, token_width, zero,
                                                            wait_cycles, error, dst_buf, sent, nullptr, input});
  };
  const sycl::event ev = b16 ? run_rs.template operator()<true>() : run_rs.template operator()<false>();
  return plan.format == Format::i8 ? quant_i8_rs(q, plan, dst_buf, send, sent) : ev;
}

}  // namespace xenithium::kernels::hop3
