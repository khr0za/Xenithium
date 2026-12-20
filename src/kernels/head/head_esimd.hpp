// Xenithium · Vectorized ESIMD head kernels: 128B-burst embed_gather, single-launch fused greedy_pick (n <= 65536),
// and vectorized ESIMD PickChunks (larger vocabularies / wider batches). Private to src/kernels/head/.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>

#include "comm/mailbox_esimd.hpp"
#include "xenithium/kernels/head/head.hpp"

namespace xenithium::kernels::head_esimd {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = head_bf16;

inline constexpr int kEmbedChunk = 64;   // 128-byte burst over PCIe / VRAM
inline constexpr int kPickVec = 32;      // 32 fp32 logits per ESIMD vector load
inline constexpr int kPickFusedWg = 32;  // 32 ESIMD threads per single-launch fused pick
inline constexpr int kPickChunksWg = 8;  // 8 ESIMD threads per 4096-col chunk
inline constexpr int kPickFusedMaxN = 65536;
inline constexpr int kPickFusedMaxRows = 8;

// Vectorized order-preserving 16-bit bf16 key (matches ordered_bf16 in head.cpp bit-for-bit):
// -0 -> +0, NaN -> 0 (lowest), finite/inf mapped monotonically to [1, 65535].
template <int N>
inline esimd::simd<uint32_t, N> ordered_bf16_v(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, N> h = v;
  esimd::simd<uint32_t, N> b = h.template bit_cast_view<uint16_t>().read();
  b.merge(esimd::simd<uint32_t, N>(0u), b == 0x8000u);
  esimd::simd<uint32_t, N> o = b | 0x8000u;
  o.merge((~b) & 0xffffu, (b & 0x8000u) != 0u);
  o.merge(esimd::simd<uint32_t, N>(0u), (b & 0x7fffu) > 0x7f80u);
  return o;
}

// Scan strided slices of row_ptr[c0 .. c1) in strictly ascending column index order, keeping exact argmax
// with ties broken to the lowest global index (col_base + col), returning the 64-bit wire key.
inline uint64_t scan_range_key(const float *row_ptr, int start, int step, int limit, uint32_t col_base) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, kPickVec> lane(0u, 1u);
  const esimd::simd<uint32_t, kPickVec> lane_bytes = lane * 4u;
  esimd::simd<uint32_t, kPickVec> best_o(0u);
  esimd::simd<uint32_t, kPickVec> best_idx(0xffffffffu);
  for (int c = start; c < limit; c += step) {
    const int rem = limit - c;
    if (rem >= kPickVec) {
      const esimd::simd<float, kPickVec> v = esimd::block_load<float, kPickVec>(row_ptr + c);
      const esimd::simd<uint32_t, kPickVec> o = ordered_bf16_v<kPickVec>(v);
      const esimd::simd_mask<kPickVec> better = (o > best_o) | (best_idx == 0xffffffffu);
      best_o.merge(o, better);
      best_idx.merge(lane + (col_base + static_cast<uint32_t>(c)), better);
    } else {
      const esimd::simd_mask<kPickVec> valid = lane < static_cast<uint32_t>(rem);
      const esimd::simd<float, kPickVec> v = esimd::gather<float, kPickVec>(row_ptr + c, lane_bytes, valid);
      const esimd::simd<uint32_t, kPickVec> o = ordered_bf16_v<kPickVec>(v);
      const esimd::simd_mask<kPickVec> better = valid & ((o > best_o) | (best_idx == 0xffffffffu));
      best_o.merge(o, better);
      best_idx.merge(lane + (col_base + static_cast<uint32_t>(c)), better);
    }
  }
  const esimd::simd_mask<kPickVec> has = best_idx != 0xffffffffu;
  if (!has.any()) return 0ull;
  // Mask empty lanes out of best_o max (empty lanes already have best_o == 0, and if all valid are NaN best_o == 0 too).
  const uint32_t mo = esimd::hmax<uint32_t>(best_o);
  esimd::simd<uint32_t, kPickVec> cand(0xffffffffu);
  cand.merge(best_idx, has & (best_o == mo));
  const uint32_t win_idx = esimd::hmin<uint32_t>(cand);
  return (static_cast<uint64_t>(mo) << 32) | static_cast<uint64_t>(0xfffffffeu - win_idx);
}

class EmbedGatherEsimdK;
class EmbedGatherExtEsimdK;
class PickChunksEsimdK;
template <bool WIRE>
class PickFusedEsimdK;

inline sycl::event embed_gather_esimd(sycl::queue &q, const bf16 *table, const int32_t *ids, int rows, int hidden,
                                      int streams, bf16 *res) {
  const int chunks = hidden / kEmbedChunk;
  return q.parallel_for<EmbedGatherEsimdK>(
      sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(chunks)),
      [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it[0]);
        const int c0 = static_cast<int>(it[1]) * kEmbedChunk;
        const int32_t tok = ids[r];
        const esimd::simd<bf16, kEmbedChunk> v = esimd::block_load<bf16, kEmbedChunk>(table + static_cast<size_t>(tok) * hidden + c0);
        for (int s = 0; s < streams; ++s)
          esimd::block_store<bf16, kEmbedChunk>(res + (static_cast<size_t>(r) * streams + s) * hidden + c0, v);
      });
}

inline sycl::event embed_gather_ext_esimd(sycl::queue &q, const bf16 *table, const int32_t *ids, int rows, int hidden,
                                          int streams, bf16 *res, const bf16 *extra, int32_t base) {
  const int chunks = hidden / kEmbedChunk;
  return q.parallel_for<EmbedGatherExtEsimdK>(
      sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(chunks)),
      [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it[0]);
        const int c0 = static_cast<int>(it[1]) * kEmbedChunk;
        const int32_t tok = ids[r];
        const bf16 *src = tok >= base ? (extra + static_cast<size_t>(tok - base) * hidden + c0)
                                      : (table + static_cast<size_t>(tok) * hidden + c0);
        const esimd::simd<bf16, kEmbedChunk> v = esimd::block_load<bf16, kEmbedChunk>(src);
        for (int s = 0; s < streams; ++s)
          esimd::block_store<bf16, kEmbedChunk>(res + (static_cast<size_t>(r) * streams + s) * hidden + c0, v);
      });
}

inline void slm_store_u64(uint32_t off, uint64_t v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 2> w;
  w[0] = static_cast<uint32_t>(v);
  w[1] = static_cast<uint32_t>(v >> 32);
  esimd::slm_block_store<uint32_t, 2>(off, w);
}
inline uint64_t slm_load_u64(uint32_t off) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 2> w = esimd::slm_block_load<uint32_t, 2>(off);
  return (static_cast<uint64_t>(static_cast<uint32_t>(w[1])) << 32) | static_cast<uint32_t>(w[0]);
}

// Single-launch fused ESIMD PickChunks + PickMerge (rows <= 8, n <= 65536).
template <bool WIRE>
inline sycl::event pick_fused_esimd(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base,
                                    PickWire w, int32_t *tokens) {
  return q.parallel_for<PickFusedEsimdK<WIRE>>(
      sycl::nd_range<1>(kPickFusedWg, kPickFusedWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kPickFusedWg * sizeof(uint64_t)>();
        const int lid = static_cast<int>(it.get_local_id(0));
        uint64_t my_best = 0ull;
        for (int r = 0; r < rows; ++r) {
          const float *row_ptr = logits + static_cast<size_t>(r) * ld;
          const uint64_t k = scan_range_key(row_ptr, lid * kPickVec, kPickFusedWg * kPickVec, n, static_cast<uint32_t>(col_base));
          slm_store_u64(static_cast<uint32_t>(lid * sizeof(uint64_t)), k);
          esimd::barrier();
          if (lid == r) {
            uint64_t best = 0ull;
            for (int t = 0; t < kPickFusedWg; ++t) {
              const uint64_t v = slm_load_u64(static_cast<uint32_t>(t * sizeof(uint64_t)));
              if (v > best) best = v;
            }
            my_best = best;
          }
          esimd::barrier();
        }
        int parity = 0;
        if constexpr (WIRE) parity = w.step[0] & 1;
        if (lid < rows) {
          const int r = lid;
          uint64_t best = my_best;
          if constexpr (WIRE) {
            constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                  esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<8>};
            auto hop = [&](uint32_t *peer, size_t region) SYCL_ESIMD_FUNCTION {
              const size_t slot = region + (static_cast<size_t>(parity) * kPickMaxRows + r) * 2;
              esimd::simd<uint32_t, 2> mine;
              mine[0] = static_cast<uint32_t>(best >> 32);
              mine[1] = static_cast<uint32_t>(best);
              esimd::block_store<uint32_t, 2>(peer + slot, mine, uc);
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
              esimd::simd<uint32_t, 2> got = esimd::block_load<uint32_t, 2>(w.inbox + slot, uc);
              bool ok = got[0] != kMailEmpty && got[1] != kMailEmpty;
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                  got = esimd::block_load<uint32_t, 2>(w.inbox + slot, uc);
                  ok = got[0] != kMailEmpty && got[1] != kMailEmpty;
                  if (!ok && esimd::rdtsc() - t0 > w.wait_cycles) break;
                }
              }
              if (ok) {
                const uint64_t other = (static_cast<uint64_t>(static_cast<uint32_t>(got[0])) << 32) | static_cast<uint32_t>(got[1]);
                best = other > best ? other : best;
                esimd::block_store<uint32_t, 2>(w.inbox + slot, esimd::simd<uint32_t, 2>(kMailEmpty), uc);
              } else {
                mail::mail_capture(w.error, w.inbox + slot, 2, got[0], got[1]);
                w.error[0] = 1u;
              }
            };
            hop(w.peer_inbox, 0);
            if (w.peer2_inbox) hop(w.peer2_inbox, kPickWireWords);
            if (w.peer3_inbox) hop(w.peer3_inbox, 2 * kPickWireWords);
            if (w.winning_keys) w.winning_keys[r] = best;
          }
          tokens[r] = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(best));
        }
        if constexpr (WIRE) {
          esimd::barrier();
          if (lid == 0) w.step[0] = w.step[0] + 1;
        }
      });
}

// Vectorized ESIMD PickChunks for large n or wider batches (rows > 8 || n > 65536).
inline sycl::event pick_chunks_esimd(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base,
                                     int chunks, uint64_t *keys) {
  return q.parallel_for<PickChunksEsimdK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks) * kPickChunksWg}, {1, kPickChunksWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kPickChunksWg * sizeof(uint64_t)>();
        const int r = static_cast<int>(it.get_group(0));
        const int ch = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int c0 = ch * kPickChunk;
        const int c1 = c0 + kPickChunk < n ? c0 + kPickChunk : n;
        const float *row_ptr = logits + static_cast<size_t>(r) * ld;
        const uint64_t k = scan_range_key(row_ptr, c0 + lid * kPickVec, kPickChunksWg * kPickVec, c1, static_cast<uint32_t>(col_base));
        slm_store_u64(static_cast<uint32_t>(lid * sizeof(uint64_t)), k);
        esimd::barrier();
        if (lid == 0) {
          uint64_t best = 0ull;
#pragma unroll
          for (int t = 0; t < kPickChunksWg; ++t) {
            const uint64_t v = slm_load_u64(static_cast<uint32_t>(t * sizeof(uint64_t)));
            if (v > best) best = v;
          }
          keys[static_cast<size_t>(r) * chunks + ch] = best;
        }
      });
}

}  // namespace xenithium::kernels::head_esimd
