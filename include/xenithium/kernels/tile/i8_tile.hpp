// Changed by khr0za.
// Xenithium · signed int8 weight tiles on XMX (the routed experts' "w8r1" blobs, i8_experts.hpp, and their "w8g32" blobs,
// i8g32_experts.hpp).
// Layout: the FP8 tile layout (fp8_tile.hpp): block (128-k group g, 16-column tile t) is 2048 bytes, 8 bf16 DPAS calls
// of 16 k x 16 columns in VNNI order, one int8 code per element.
//   W8A16: a code widens to bf16 exactly (|q| <= 127 has 7 significant bits) and the block is the bf16 B operand.
//   W8A8:  two adjacent bf16 calls (512 bytes, 32 k) re-ordered in registers are one s8 x s8 B operand.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/tile/dpas_int8.hpp"
#include "xenithium/kernels/tile/w8_load.hpp"

namespace xenithium::kernels::i8t {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kWidth = 16;        // columns per tile
inline constexpr int kGroup = 128;       // k per block
inline constexpr int kBlockBytes = 2048;  // one (group, tile) block
inline constexpr int kCalls = 8, kKPerCall = 16, kCallBytes = 256;  // the block as bf16 DPAS calls
inline constexpr int kCalls8 = 4, kK8 = 32, kOp8 = 512;             // the block as s8 x s8 DPAS calls
inline constexpr int kScaleGroups = 4, kBlockScales = kScaleGroups * kWidth;  // "w8g32": a block's 32-k groups and its bf16 scales

// One bf16 DPAS call's codes, widened exactly (|q| <= 127) in two halves: 8 registers of fp32 live at a time, not 16.
inline esimd::simd<bf16, kCallBytes> widen_call(esimd::simd<uint8_t, kCallBytes> raw) SYCL_ESIMD_FUNCTION {
  constexpr int kHalf = kCallBytes / 2;
  esimd::simd<int8_t, kCallBytes> c = raw.template bit_cast_view<int8_t>();
  esimd::simd<bf16, kCallBytes> b;
  const esimd::simd<float, kHalf> f0 = c.template select<kHalf, 1>(0);
  b.template select<kHalf, 1>(0) = f0;
  const esimd::simd<float, kHalf> f1 = c.template select<kHalf, 1>(kHalf);
  b.template select<kHalf, 1>(kHalf) = f1;
  return b;
}

// W8A16: acc (M x 16 fp32) continued over one block: acc + A (M x 128 bf16) x codes, one DPAS chain of 8 calls.
// Registers at M = 8 (64 bytes each): 32 (A) + 16 (two loads) + 8 (widening) + 8 (B) + 4 (A tile) + 8 (acc) = 76.
template <int M>
inline esimd::simd<float, M * kWidth> chain(esimd::simd<float, M * kWidth> acc, const uint8_t *wp, esimd::simd<bf16, M * kGroup> a_group) SYCL_ESIMD_FUNCTION {
  static_assert(kBlockBytes == w8t::kBlockBytes && 2 * kCallBytes == w8t::kLoadBytes);
  esimd::simd<uint8_t, w8t::kLoadBytes> cur = w8t::load(wp);
#pragma unroll
  for (int p = 0; p < w8t::kLoads; ++p) {
    esimd::simd<uint8_t, w8t::kLoadBytes> nxt;
    if (p + 1 < w8t::kLoads) nxt = w8t::load(wp + (p + 1) * w8t::kLoadBytes);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 2 * p + i;
      const esimd::simd<bf16, kCallBytes> bj = widen_call(cur.template select<kCallBytes, 1>(i * kCallBytes));
      esimd::simd<bf16, M * kKPerCall> a_tile;
#pragma unroll
      for (int row = 0; row < M; ++row)
        a_tile.template select<kKPerCall, 1>(row * kKPerCall) = a_group.template select<kKPerCall, 1>(row * kGroup + j * kKPerCall);
      acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, bj, a_tile);
    }
    if (p + 1 < w8t::kLoads) cur = nxt;
  }
  return acc;
}

// "w8g32": the scales [4][16] of block nb of a codes section, `scales` the section's scales.
inline const bf16 *block_scales(const uint8_t *scales, ptrdiff_t nb) SYCL_ESIMD_FUNCTION {
  return reinterpret_cast<const bf16 *>(scales) + nb * kBlockScales;
}

// acc[r] = fma(sum[r], s, acc[r]) for R rows of a tile: one 32-k group's sums join on the group's 16 column scales.
template <int R>
inline esimd::simd<float, R * kWidth> fold(esimd::simd<float, R * kWidth> acc, esimd::simd<float, R * kWidth> sum, esimd::simd<bf16, kWidth> scale) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kWidth> s = scale;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const esimd::simd<float, kWidth> x = sum.template select<kWidth, 1>(r * kWidth), y = acc.template select<kWidth, 1>(r * kWidth);
    acc.template select<kWidth, 1>(r * kWidth) = sycl::ext::intel::experimental::esimd::fma(x, s, y);
  }
  return acc;
}

// W8A16 of a "w8g32" block: acc (M x 16 fp32) continued over its four 32-k groups in k order, each a DPAS chain of two
// calls from zero, then fold. sp: the block's scales. The codes come through L2 as w8t::load's, a call's 256 bytes at a
// time with one call in advance: with two calls per load gate_up's 8-row items spill.
// Registers at M = 8: 32 (A) + 8 (two loads) + 8 (widening) + 8 (B) + 4 (A tile) + 8 (sum) + 8 (acc) + 2 (scales) = 78.
template <int M>
inline esimd::simd<float, M * kWidth> chain_g32(esimd::simd<float, M * kWidth> acc, const uint8_t *wp, const bf16 *sp, esimd::simd<bf16, M * kGroup> a_group) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kBlockScales> scales = esimd::block_load<bf16, kBlockScales>(sp);
  esimd::simd<uint8_t, kCallBytes> cur = esimd::block_load<uint8_t, kCallBytes>(wp);
#pragma unroll
  for (int g = 0; g < kScaleGroups; ++g) {
    esimd::simd<float, M * kWidth> sum(0.f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 2 * g + i;
      esimd::simd<uint8_t, kCallBytes> nxt;
      if (j + 1 < kCalls) nxt = esimd::block_load<uint8_t, kCallBytes>(wp + (j + 1) * kCallBytes);
      const esimd::simd<bf16, kCallBytes> bj = widen_call(cur);
      esimd::simd<bf16, M * kKPerCall> a_tile;
#pragma unroll
      for (int row = 0; row < M; ++row)
        a_tile.template select<kKPerCall, 1>(row * kKPerCall) = a_group.template select<kKPerCall, 1>(row * kGroup + j * kKPerCall);
      sum = xmx::dpas<8, M, float, float, bf16, bf16>(sum, bj, a_tile);
      if (j + 1 < kCalls) cur = nxt;
    }
    acc = fold<M>(acc, sum, scales.template select<kWidth, 1>(g * kWidth));
  }
  return acc;
}

// W8A8: s8 call c of a block (its bf16 calls 2c and 2c + 1) as the s8 B operand: dword (k / 4) * 16 + lane holds
// k % 4 of the call's 32 k. The stored words (k pair p of bf16 call jj, lane l at word jj * 128 + p * 16 + l) move to
// word (i / 2) * 32 + l * 2 + i % 2 with i = jj * 8 + p.
inline esimd::simd<int8_t, kOp8> s8_operand(const uint8_t *wp, int c) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint8_t, kOp8> raw = esimd::block_load<uint8_t, kOp8>(wp + c * kOp8);
  esimd::simd<uint16_t, kOp8 / 2> a = raw.template bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, kOp8 / 2> b;
#pragma unroll
  for (int d = 0; d < 8; ++d)
#pragma unroll
    for (int i = 0; i < 2; ++i) b.template select<kWidth, 2>(d * 32 + i) = a.template select<kWidth, 1>((2 * d + i) * kWidth);
  esimd::simd<int8_t, kOp8> o = b.template bit_cast_view<int8_t>();
  return o;
}

// W8A8: 8 rows x CALLS * 32 k of int8 (row r at r * CALLS * 32 in `a`) against the block's s8 calls [c0, c0 + CALLS):
// int32 [8][16], exact. Always 8 rows: the integer DPAS is used at repeat count 8 only (dpas_int8.hpp, moe.cpp).
template <int CALLS>
inline esimd::simd<int32_t, 8 * kWidth> dot_s8(const uint8_t *wp, int c0, esimd::simd<int8_t, 8 * CALLS * kK8> a) SYCL_ESIMD_FUNCTION {
  esimd::simd<int32_t, 8 * kWidth> gs(0);
#pragma unroll
  for (int c = 0; c < CALLS; ++c) {
    esimd::simd<int8_t, 8 * kK8> at;
#pragma unroll
    for (int r = 0; r < 8; ++r) at.template select<kK8, 1>(r * kK8) = a.template select<kK8, 1>(r * CALLS * kK8 + c * kK8);
    gs = dpas::accumulate<8>(gs, s8_operand(wp, c0 + c), at);
  }
  return gs;
}

}  // namespace xenithium::kernels::i8t
