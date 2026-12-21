#pragma once

// Included inside iq_wide. The shared W8 expert keeps its own split
// counts and BF16 rounding points when it shares the routed launches.
struct SmallShared {
  int rows, hidden, stride, tiles, first, w0, width, gks, dks, dn_calls;
  float clamp;
  const bf16 *x;
  bf16 *h;
  const int8_t *gu, *dn;
  const float *gu_scale, *dn_scale;
};

inline SmallShared small_shared_args(const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const int tiles = s.shared_inter / kW / s.cards;
  const int stride = std::max(s.inter, s.shared_inter);
  const size_t entry = static_cast<size_t>(kM) * s.topk * kM;
  const int kr = rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
  const int gks = moed::shared_gu_auto_ks(tiles, s.hidden / kKCall, kr);
  const int dks = moed::shared_down_auto_ks(s.hidden / kW, tiles, kr);
  return {rows, s.hidden, stride, tiles, s.card * tiles, s.shared_w0(), s.shared_w() / kW, gks, dks, w.shared_down.k / kKCall,
          s.act_clamp, x, sc.h + entry * stride, static_cast<const int8_t *>(w.shared_gu.w), static_cast<const int8_t *>(w.shared_down.w),
          w.shared_gu.scale, w.shared_down.scale};
}

template <int R>
inline void small_shared_partial(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1, int calls,
                                 uint32_t base) SYCL_ESIMD_FUNCTION {
  auto acc = moed::i8_dot_stream<R, true>(w, tiles, t, x, ld, c0, c1, calls);
#pragma unroll
  for (int r = 0; r < R; ++r)
    esimd::slm_block_store<float, kW>(base + r * 64, acc.template select<kW, 1>(r * kW).read());
}

// Match the fixed-length reductions in the separate shared launches.
template <int KS>
inline void small_shared_reduce_gu(int pitch, int row, simd<float, kW> &gs, simd<float, kW> &us) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int p = 0; p < KS; ++p) {
    gs += esimd::slm_block_load<float, kW>((p * pitch + row) * 64);
    us += esimd::slm_block_load<float, kW>(((KS + p) * pitch + row) * 64);
  }
}

// A shared-only group has 40 items. TP8 can require 64 splits across
// the two projections. Both 64 x 4 and 32 x 8 use 16 KiB of SLM.
inline void small_shared_gu(const SmallShared &a, int tile, int lid) SYCL_ESIMD_FUNCTION {
  const int jt = a.first + tile;
  const int local = jt - a.w0;
  const int calls = a.hidden / kKCall;
  const int pitch = a.rows <= 4 ? 4 : 8;
  for (int i = lid; i < 2 * a.gks; i += 40) {
    const int part = i % a.gks, nt = (i / a.gks) * a.width + local;
    const int c0 = part * calls / a.gks, c1 = (part + 1) * calls / a.gks;
    const uint32_t base = i * pitch * 64;
    if (a.rows <= 2) small_shared_partial<2>(a.gu, 2 * a.width, nt, a.x, a.hidden, c0, c1, 0, base);
    else if (a.rows <= 4) small_shared_partial<4>(a.gu, 2 * a.width, nt, a.x, a.hidden, c0, c1, 0, base);
    else small_shared_partial<8>(a.gu, 2 * a.width, nt, a.x, a.hidden, c0, c1, 0, base);
  }
  esimd::barrier();
  if (lid >= a.rows) return;
  simd<float, kW> gs(0.f), us(0.f);
  if (a.gks == 32) small_shared_reduce_gu<32>(pitch, lid, gs, us);
  else small_shared_reduce_gu<16>(pitch, lid, gs, us);
  gs *= esimd::block_load<float, kW>(a.gu_scale + local * kW);
  us *= esimd::block_load<float, kW>(a.gu_scale + (a.width + local) * kW);
  simd<float, kW> gb = simd<bf16, kW>(gs);
  simd<float, kW> ub = simd<bf16, kW>(us);
  act_clamp<kW>(gb, ub, a.clamp);
  const simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
  hv.copy_to(a.h + lid * a.stride + jt * kW);
}

// The down group reserves the first 2 KiB for the routed LUT. The
// caller synchronizes the shared and routed items before the sum.
inline void small_shared_dn(const SmallShared &a, int tile, int lid) SYCL_ESIMD_FUNCTION {
  const bf16 *hp = a.h + a.w0 * kKCall;
  const int c0 = a.first - a.w0 + lid * a.tiles / a.dks;
  const int c1 = a.first - a.w0 + (lid + 1) * a.tiles / a.dks;
  const uint32_t base = 2048 + lid * 8 * 64;
  if (a.rows <= 2) small_shared_partial<2>(a.dn, a.hidden / kW, tile, hp, a.stride, c0, c1, a.dn_calls, base);
  else if (a.rows <= 4) small_shared_partial<4>(a.dn, a.hidden / kW, tile, hp, a.stride, c0, c1, a.dn_calls, base);
  else small_shared_partial<8>(a.dn, a.hidden / kW, tile, hp, a.stride, c0, c1, a.dn_calls, base);
}

template <int KS>
inline simd<float, kW> small_shared_reduce_dn(int row) SYCL_ESIMD_FUNCTION {
  simd<float, kW> sum(0.f);
#pragma unroll
  for (int p = 0; p < KS; ++p)
    sum += esimd::slm_block_load<float, kW>(2048 + (p * 8 + row) * 64);
  return sum;
}

inline simd<float, kW> small_shared_sum(const SmallShared &a, int tile, int row) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  auto sum = a.dks == 3 ? small_shared_reduce_dn<3>(row) : small_shared_reduce_dn<6>(row);
  sum *= esimd::block_load<float, kW>(a.dn_scale + tile * kW);
  return sum;
}
