// Xenithium · device helpers that moe.cpp and the 8-bit routed-expert kernels (moe_fp8.cpp, moe_i8.cpp) share: the
// shared expert's int8 DPAS chain and the ranked scratch entries of the shapes above 32 rows. Private to
// src/kernels/moe.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels::moed {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

inline constexpr int kW = 16;  // columns per tile
inline constexpr int kKCall = 16;
inline constexpr int kCallElems = kDenseCallElems;  // 256

// Row r's ranked entry of its j-th listed slot (j = topk: the shared slot).
inline int ranked_entry(int r, int j, int topk) SYCL_ESIMD_FUNCTION { return r * (topk + 1) + j; }
// Slot u's place in row r's list (the route's row_slot: row_n ascending slot ids), with one load of the list.
inline int listed_rank(const MoeRoute *rt, int u, int r) SYCL_ESIMD_FUNCTION {
  static_assert(kMoeMaxTopk == 16, "a row's slot list is one 16-lane load");
  const esimd::simd<int16_t, kMoeMaxTopk> list = esimd::block_load<int16_t, kMoeMaxTopk>(&rt->row_slot[r][0], esimd::properties{esimd::alignment<4>});
  const esimd::simd<int16_t, kMoeMaxTopk> lane(0, 1);
  const esimd::simd_mask<kMoeMaxTopk> before = (list < static_cast<int16_t>(u)) & (lane < static_cast<int16_t>(rt->row_n[r]));
  return static_cast<int>(esimd::cbit(esimd::pack_mask(before)));
}

// Cache hint for single-use decode weight reads: stream past L1 and do not allocate in L2,
// keeping the 24 MiB L2 free for activations, KV windows, and FP32 logits.
inline constexpr auto kStreamL1L2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>};

// Exact int8 -> bf16 widening in two 128-element halves (8 live FP32 GRFs instead of 16).
inline esimd::simd<bf16, kCallElems> widen_i8_call(esimd::simd<int8_t, kCallElems> c) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kCallElems> b;
  const esimd::simd<float, kCallElems / 2> f0 = c.template select<kCallElems / 2, 1>(0);
  b.template select<kCallElems / 2, 1>(0) = f0;
  const esimd::simd<float, kCallElems / 2> f1 = c.template select<kCallElems / 2, 1>(kCallElems / 2);
  b.template select<kCallElems / 2, 1>(kCallElems / 2) = f1;
  return b;
}

// Byte offset of 16-k call `ci` of 16-column tile `t` in pack_dense_i8 (8 calls per 128-k group, plus optional tail).
// For any even `ci`, calls `ci` and `ci + 1` sit in the same group (or same even-length tail) as 512 contiguous bytes.
inline constexpr size_t i8_call_off(int tiles, int t, int ci, int total_calls = 0) {
  const int full = (total_calls / kDenseCalls) * kDenseCalls;
  if (total_calls > 0 && ci >= full) {
    const int tail = total_calls - full;
    return (static_cast<size_t>(full / kDenseCalls) * tiles * kDenseCalls + static_cast<size_t>(t) * tail +
            static_cast<size_t>(ci - full)) * kCallElems;
  }
  const int g = ci / kDenseCalls, j = ci % kDenseCalls;
  return (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems) + static_cast<size_t>(j) * kCallElems;
}

template <bool STREAM>
inline esimd::simd<int8_t, 2 * kCallElems> load_i8_pair(const int8_t *w, size_t off) SYCL_ESIMD_FUNCTION {
  if constexpr (STREAM) return esimd::block_load<int8_t, 2 * kCallElems>(w + off, kStreamL1L2);
  else return esimd::block_load<int8_t, 2 * kCallElems>(w + off);
}

template <bool STREAM>
inline esimd::simd<int8_t, kCallElems> load_i8_one(const int8_t *w, size_t off) SYCL_ESIMD_FUNCTION {
  if constexpr (STREAM) return esimd::block_load<int8_t, kCallElems>(w + off, kStreamL1L2);
  else return esimd::block_load<int8_t, kCallElems>(w + off);
}

// Shared expert k-split and WG-packing selectors (pure constexpr so host tests verify them directly).
// Target 1,024..2,048 threads on 32-core B70 in a single wave without tail waves or SLM overflow.
inline constexpr int shared_gu_auto_ks(int s_n, int calls, int kR, int NB = 1) {
  const int max_ks = (NB >= 4) ? 8 : (NB >= 2 || kR > 4) ? 16 : 32;
  const int ks_list[6] = {32, 16, 8, 4, 2, 1};
  for (int i = 0; i < 6; ++i) {
    const int ks = ks_list[i];
    if (ks > max_ks) continue;
    if (calls < 2 * ks) continue;
    if ((calls % (2 * ks)) != 0) continue;
    if (static_cast<int64_t>(s_n) * 2 * ks <= 2048 || ks == 1) return ks;
  }
  for (int i = 0; i < 6; ++i) {
    const int ks = ks_list[i];
    if (ks > max_ks) continue;
    if (calls >= ks && (static_cast<int64_t>(s_n) * 2 * ks <= 2048 || ks == 1)) return ks;
  }
  return 1;
}

inline constexpr int shared_down_auto_ks(int tiles, int n_sh, int kR, int NB = 1) {
  const int max_ks = (NB >= 4) ? 3 : (NB >= 2) ? 4 : (kR > 4) ? 6 : 8;
  const int ks_list[6] = {8, 6, 4, 3, 2, 1};
  for (int i = 0; i < 6; ++i) {
    const int ks = ks_list[i];
    if (ks > max_ks) continue;
    if (n_sh < 2 * ks) continue;
    if ((n_sh % (2 * ks)) != 0) continue;
    if (static_cast<int64_t>(tiles) * ks <= 2048 || ks == 1) return ks;
  }
  return 1;
}

// Multi-tile work-group packing for shared_down so Xe2 never throttles on per-core WG-slot caps.
inline constexpr int shared_down_tiles_wg(int ks, int NB = 1) {
  if (NB > 1) return 1;
  if (ks == 1) return 16;
  if (ks == 2) return 8;
  if (ks == 3 || ks == 4 || ks == 6) return 4;
  if (ks == 8) return 2;
  return 1;
}

// Adaptive pass width for wide R=16..64 IQ decode (MR=8 when 0-spill, else tiled MR=4/2/1).
inline constexpr int iq_wide_decode_width(int left, bool row2 = true, bool allow_mr8 = true) {
  if (left <= 1) return 1;
  if (row2 && left == 2) return 2;
  if (allow_mr8 && left >= 5) return 8;
  return 4;
}

// Extract the next MR live row indices from a 64-bit mask (lo = rows 0..31, hi = rows 32..63).
// Inactive tail lanes repeat the last live row for loads only; callers mask stores.
template <int MR>
inline void iq_next_rows64(uint32_t &lo, uint32_t &hi, int (&row)[MR]) {
  int last = 0;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
  for (int i = 0; i < MR; ++i) {
    const bool in_lo = lo != 0u;
    const bool more = in_lo || hi != 0u;
    const int at = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi | 0x80000000u);
    last = more ? at : last;
    row[i] = last;
    lo &= lo - 1u;
    hi &= in_lo ? hi : hi - 1u;
  }
}

// int8 dense tile (layout of pack_dense_i8, full groups only), calls [c0, c1) of k:
// fp32 [kM][16] sum before the row scale.
// Uses 512-byte double-buffered weight loads (2 consecutive DPAS calls per LSC load) with half-width
// int8 -> bf16 widening and L1::streaming + L2::uncached hints when STREAM is true.
// The DPAS order c0..c1-1 is unchanged: bit-identical to the prior 256B load path.
template <int kM, bool STREAM = true>
inline esimd::simd<float, kM * kW> i8_dot_stream(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1,
                                                 int total_calls = 0) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kM * kW> acc(0.f);
  int ci = c0;
  if (ci < c1 && (ci & 1) != 0) {
    const esimd::simd<int8_t, kCallElems> c = load_i8_one<STREAM>(w, i8_call_off(tiles, t, ci, total_calls));
    esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
    for (int r = 0; r < kM; ++r)
      at.template select<kKCall, 1>(r * kKCall) = esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
    acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(c), at);
    ++ci;
  }
  if (ci + 1 < c1) {
    esimd::simd<int8_t, 2 * kCallElems> w_cur = load_i8_pair<STREAM>(w, i8_call_off(tiles, t, ci, total_calls));
    for (; ci + 1 < c1; ci += 2) {
      const bool has_next = (ci + 3 < c1);
      esimd::simd<int8_t, 2 * kCallElems> w_nxt;
      if (has_next) w_nxt = load_i8_pair<STREAM>(w, i8_call_off(tiles, t, ci + 2, total_calls));
      if constexpr (kM == 1) {
        esimd::simd<bf16, 2 * kKCall> a2 = esimd::block_load<bf16, 2 * kKCall>(x + ci * kKCall);
        acc = xmx::dpas<8, 1, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(0).read()),
                                                        a2.template select<kKCall, 1>(0).read());
        acc = xmx::dpas<8, 1, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(kCallElems).read()),
                                                        a2.template select<kKCall, 1>(kKCall).read());
      } else {
        esimd::simd<bf16, kM * kKCall> at0, at1;
#pragma unroll
        for (int r = 0; r < kM; ++r) {
          esimd::simd<bf16, 2 * kKCall> vr = esimd::block_load<bf16, 2 * kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
          at0.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(0);
          at1.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(kKCall);
        }
        acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(0).read()), at0);
        acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(kCallElems).read()), at1);
      }
      if (has_next) w_cur = w_nxt;
    }
  }
  if (ci < c1) {
    const esimd::simd<int8_t, kCallElems> c = load_i8_one<STREAM>(w, i8_call_off(tiles, t, ci, total_calls));
    esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
    for (int r = 0; r < kM; ++r)
      at.template select<kKCall, 1>(r * kKCall) = esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
    acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(c), at);
  }
  return acc;
}

// Multi-block int8 dense tile: computes NB blocks of kR rows in one weight pass, widening each
// 16-k weight call once and reusing it across all NB row blocks. Bit-identical per row to i8_dot_stream.
template <int NB, int kR, bool STREAM = false>
inline esimd::simd<float, NB * kR * kW> i8_dot_blocks(const int8_t *w, int tiles, int t, const bf16 *x, int row_stride, int c0, int c1,
                                                      int total_calls = 0) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = kR * kW;
  esimd::simd<float, NB * kAcc> acc(0.f);
  auto run_call = [&](esimd::simd<bf16, kCallElems> b, int ci) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int hh = 0; hh < NB; ++hh) {
      esimd::simd<bf16, kR * kKCall> at;
#pragma unroll
      for (int r = 0; r < kR; ++r)
        at.template select<kKCall, 1>(r * kKCall) =
            esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(hh * kR + r) * row_stride + ci * kKCall);
      esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
      ab = xmx::dpas<8, kR, float, float, bf16, bf16>(ab, b, at);
      acc.template select<kAcc, 1>(hh * kAcc) = ab;
    }
  };
  int ci = c0;
  if (ci < c1 && (ci & 1) != 0) {
    run_call(widen_i8_call(load_i8_one<STREAM>(w, i8_call_off(tiles, t, ci, total_calls))), ci);
    ++ci;
  }
  if (ci + 1 < c1) {
    esimd::simd<int8_t, 2 * kCallElems> w_cur = load_i8_pair<STREAM>(w, i8_call_off(tiles, t, ci, total_calls));
    for (; ci + 1 < c1; ci += 2) {
      const bool has_next = (ci + 3 < c1);
      esimd::simd<int8_t, 2 * kCallElems> w_nxt;
      if (has_next) w_nxt = load_i8_pair<STREAM>(w, i8_call_off(tiles, t, ci + 2, total_calls));
      run_call(widen_i8_call(w_cur.template select<kCallElems, 1>(0).read()), ci);
      run_call(widen_i8_call(w_cur.template select<kCallElems, 1>(kCallElems).read()), ci + 1);
      if (has_next) w_cur = w_nxt;
    }
  }
  if (ci < c1) {
    run_call(widen_i8_call(load_i8_one<STREAM>(w, i8_call_off(tiles, t, ci, total_calls))), ci);
  }
  return acc;
}

template <int kM, int NP = 2>
inline esimd::simd<float, kM * kW> i8_dot(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1,
                                          int total_calls = 0) SYCL_ESIMD_FUNCTION {
  (void)NP;
  return i8_dot_stream<kM, true>(w, tiles, t, x, ld, c0, c1, total_calls);
}

template <int kM, int NP = 2>
inline esimd::simd<float, kM * kW> bf16_dot(const bf16 *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kM * kW> acc(0.f);
  for (int cb = c0; cb < c1; cb += NP) {
    const int n = c1 - cb < NP ? c1 - cb : NP;
    esimd::simd<bf16, NP * kCallElems> wv;
    esimd::simd<bf16, NP * kM * kKCall> av;
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const int ci = cb + i, g = ci / kDenseCalls, j = ci % kDenseCalls;
        const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems) + static_cast<size_t>(j) * kCallElems;
        wv.template select<kCallElems, 1>(i * kCallElems) = esimd::block_load<bf16, kCallElems>(w + base);
#pragma unroll
        for (int r = 0; r < kM; ++r)
          av.template select<kKCall, 1>((i * kM + r) * kKCall) = esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
      }
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const esimd::simd<bf16, kCallElems> b = wv.template select<kCallElems, 1>(i * kCallElems);
        const esimd::simd<bf16, kM * kKCall> at = av.template select<kM * kKCall, 1>(i * kM * kKCall);
        acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b, at);
      }
  }
  return acc;
}

template <int kM, int NP = 2>
inline esimd::simd<float, kM * kW> shared_dot(const void *w, const float *scale, int tiles, int t, const bf16 *x, int ld, int c0, int c1) SYCL_ESIMD_FUNCTION {
  return scale ? i8_dot<kM, NP>(static_cast<const int8_t *>(w), tiles, t, x, ld, c0, c1)
               : bf16_dot<kM, NP>(static_cast<const bf16 *>(w), tiles, t, x, ld, c0, c1);
}

}  // namespace xenithium::kernels::moed
