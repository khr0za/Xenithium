// Changed by khr0za.
// Xenithium · the rotated V of the int8-v4 KV.
// A V row (256 dims) is stored as H32 v / sqrt(32) per 32-dim block (the int4 scale groups): the normalized Sylvester
// Hadamard of order 32 spreads a block's outliers over its 32 dims before the int4 codes and the block's bf16 scale,
// so the int4 grid covers the block's rms instead of its largest value. H32 / sqrt(32) is orthonormal and its own
// inverse, so attention over rotated V gives the rotated output: o' = sum_t p_t H v_t = H o. The finish (o / l, before
// the elementwise output gate) applies the same transform once per output row and block, back to the original basis.
// K, the page bounds (dequantised K) and the trained selector (its own projections) are untouched.
// Every user runs the same butterflies in the same order (hb = 1, 2, 4, 8, 16: (a, b) -> (a + b, a - b), then one
// multiply by 1 / sqrt(32)), so the writers, every attention finish and the host reference (qsa_ref_vrot) give the
// same fp32 bits. kVRotBlock / kVRotNorm live beside kQsaV4Group in qsa_ref.hpp.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::kernels {

// x <- H_B x (unnormalised) on every B-dim block of N contiguous dims, stages HB = 1 .. B / 2 (2D views: R blocks of
// 2 HB, halves a | b; a stage below B never crosses a B-dim block, so N = 256, B = 32 rotates the eight blocks at once)
template <int N, int B = N, int HB = 1>
inline void vrot_fwht(sycl::ext::intel::esimd::simd<float, N> &x) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  static_assert(N % B == 0, "whole blocks");
  if constexpr (HB < B) {
    constexpr int R = N / (2 * HB);
    auto v = x.template bit_cast_view<float, R, 2 * HB>();
    const esimd::simd<float, N / 2> a = v.template select<R, 1, HB, 1>(0, 0);
    const esimd::simd<float, N / 2> b = v.template select<R, 1, HB, 1>(0, HB);
    v.template select<R, 1, HB, 1>(0, 0) = a + b;
    v.template select<R, 1, HB, 1>(0, HB) = a - b;
    vrot_fwht<N, B, HB * 2>(x);
  }
}

// The SIMT form for a work-group with one item per dim (d = the item's dim, the group's dims a multiple of 32): v of
// every item rotated within its 32-dim block, normalized. A stage inside the sub-group swaps lanes; a wider one goes
// through slm (one float per item), so every item of the group must call it (it holds group barriers).
template <class Group, class SubGroup, class Slm>
inline float vrot_lane(const Group &grp, const SubGroup &sg, const Slm &slm, int d, float v) {
  const int lanes = static_cast<int>(sg.get_max_local_range()[0]);
  for (int hb = 1; hb < kVRotBlock; hb <<= 1) {
    float o;
    if (hb < lanes) {
      o = sycl::permute_group_by_xor(sg, v, hb);
    } else {
      slm[d] = v;
      sycl::group_barrier(grp);
      o = slm[d ^ hb];
      sycl::group_barrier(grp);
    }
    v = (d & hb) ? (o - v) : (v + o);
  }
  return v * kVRotNorm;
}

// The gated finish of one 32-dim block of a rotated output row: o / l back in the original basis, rounded to bf16,
// times the bf16 sigmoid of the gate (gp: the block's fp32 gate values), stored as bf16 at op. The fa body's finish
// and its tail merge both end here; a new attention body over int8-v4 ends here too. MEAN (centred V rows, qsa.hpp
// QsaWeights::v_mean): the block's fp32 means (mp) added after the rotation, before the rounding.
template <bool MEAN>
inline void vrot_finish_gated_block(sycl::ext::intel::esimd::simd<float, kVRotBlock> x, float l, const float *gp, const float *mp,
                                    sycl::ext::oneapi::bfloat16 *op) SYCL_ESIMD_FUNCTION {
  namespace esimd = sycl::ext::intel::esimd;
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int N = kVRotBlock;
  x = x / l;
  vrot_fwht<N>(x);
  esimd::simd<float, N> o = x * kVRotNorm;
  if constexpr (MEAN) o += esimd::block_load<float, N>(mp);
  const esimd::simd<float, N> a = esimd::simd<bf16, N>(o);
  const esimd::simd<float, N> gt = esimd::simd<bf16, N>(esimd::block_load<float, N>(gp));
  const esimd::simd<float, N> sg = esimd::simd<bf16, N>(esimd::simd<float, N>(1.f) / (esimd::simd<float, N>(1.f) + esimd::exp(-gt)));
  esimd::block_store<bf16, N>(op, esimd::simd<bf16, N>(a * sg));
}
inline void vrot_finish_gated(sycl::ext::intel::esimd::simd<float, kVRotBlock> x, float l, const float *gp,
                              sycl::ext::oneapi::bfloat16 *op) SYCL_ESIMD_FUNCTION {
  vrot_finish_gated_block<false>(x, l, gp, nullptr, op);
}
inline void vrot_finish_gated(sycl::ext::intel::esimd::simd<float, kVRotBlock> x, float l, const float *gp, const float *mp,
                              sycl::ext::oneapi::bfloat16 *op) SYCL_ESIMD_FUNCTION {
  vrot_finish_gated_block<true>(x, l, gp, mp, op);
}

}  // namespace xenithium::kernels
