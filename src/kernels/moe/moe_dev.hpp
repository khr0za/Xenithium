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

// int8 dense tile (layout of pack_dense_i8, full groups only), calls [c0, c1) of k:
// fp32 [kM][16] sum before the row scale.
// The calls' loads go out NP at a time before their DPAS. The shared
// expert's items walk 20 (gate_up, k split 8) / 10 (down, k split 2) calls, and as a load -> DPAS -> load chain
// that was the launch's critical path (the routed W4A8 items walk 2-3 blocks; a synthetic 55 x 64-item launch
// with a 3-deep chain already runs at the card's bandwidth. The DPAS order is
// unchanged: the same bits.
template <int kM, int NP = 2>
inline esimd::simd<float, kM * kW> i8_dot(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kM * kW> acc(0.f);
  for (int cb = c0; cb < c1; cb += NP) {
    const int n = c1 - cb < NP ? c1 - cb : NP;
    esimd::simd<int8_t, NP * kCallElems> wv;
    esimd::simd<bf16, NP * kM * kKCall> av;
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const int ci = cb + i, g = ci / kDenseCalls, j = ci % kDenseCalls;
        const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems) + static_cast<size_t>(j) * kCallElems;
        wv.template select<kCallElems, 1>(i * kCallElems) = esimd::block_load<int8_t, kCallElems>(w + base);
#pragma unroll
        for (int r = 0; r < kM; ++r)
          av.template select<kKCall, 1>((i * kM + r) * kKCall) = esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * ld + ci * kKCall);
      }
#pragma unroll
    for (int i = 0; i < NP; ++i)
      if (i < n) {
        const esimd::simd<int8_t, kCallElems> c = wv.template select<kCallElems, 1>(i * kCallElems);
        const esimd::simd<float, kCallElems> f = c;  // exact
        const esimd::simd<bf16, kCallElems> b(f);
        const esimd::simd<bf16, kM * kKCall> at = av.template select<kM * kKCall, 1>(i * kM * kKCall);
        acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b, at);
      }
  }
  return acc;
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
