// Xenithium · Vectorized ESIMD mHC residual mixer kernels (mhc_pre, mhc_post_pre, mhc_post, mhc_collapse).
// Supports hidden % 512 == 0 up to 5120 (DeepSeek-V4.1 hidden=5120, GLM-5.3 hidden=4096) with XMX DPAS fn-dot reuse
// across up to 8 rows per work-group, single-pass register-cached RMSNorm, vectorized 16-lane Sinkhorn, and
// 100% SYCL graph-replay safety.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "common/inkling2_finish.hpp"
#include "xenithium/kernels/residual/mhc.hpp"

namespace xenithium::kernels::mhc_esimd {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = mhc_bf16;

inline constexpr int kS = kMhcStreams;       // 4
inline constexpr int kNP = kMhcMixes + 1;    // 25
inline constexpr int kWg = 16;               // 4 streams x 4 quarters of 32 elements = 512 elements per WG
inline constexpr int kChunk = 32;            // 64-byte bf16 cache-line burst
inline constexpr int kMaxCachedChunks = 10;  // 10 * 16 * 32 = 5120

// R=1 single-launch SLM offsets.
inline constexpr uint32_t kSlmPostR1 = 0u;     // 4 quarters x 4 streams x 32 bf16 = 1024 B
inline constexpr uint32_t kSlmDotsR1 = 1024u;  // 16 threads x 32 floats = 2048 B
inline constexpr uint32_t kSlmPreR1 = 3072u;   // 4 floats = 16 B (aligned 64 B)
inline constexpr uint32_t kSlmFlagR1 = 3136u;  // 64 B (last_group flag)
inline constexpr uint32_t kSlmTotalR1 = 3200u;

// Vectorized 4x4 Sinkhorn in one simd<float, 16> register (lane = d + 4 * s, matching mhc_ref.cpp order).
inline esimd::simd<float, 16> sinkhorn16(esimd::simd<float, 16> c, int iters, float eps) SYCL_ESIMD_FUNCTION {
  auto norm_d = [&](esimd::simd<float, 16> &x) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, 4> sum = esimd::simd<float, 4>(eps) + x.template select<4, 1>(0) + x.template select<4, 1>(4) +
                                x.template select<4, 1>(8) + x.template select<4, 1>(12);
    const esimd::simd<float, 4> inv = esimd::div_ieee(esimd::simd<float, 4>(1.f), sum);
#pragma unroll
    for (int s = 0; s < 4; ++s) x.template select<4, 1>(s * 4) *= inv;
  };
  auto norm_s = [&](esimd::simd<float, 16> &x) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, 4> sum = esimd::simd<float, 4>(eps) + x.template select<4, 4>(0) + x.template select<4, 4>(1) +
                                x.template select<4, 4>(2) + x.template select<4, 4>(3);
    const esimd::simd<float, 4> inv = esimd::div_ieee(esimd::simd<float, 4>(1.f), sum);
#pragma unroll
    for (int d = 0; d < 4; ++d) x.template select<4, 4>(d) *= inv;
  };

  esimd::simd<float, 4> mx = esimd::max<float, 4>(
      esimd::max<float, 4>(c.template select<4, 4>(0).read(), c.template select<4, 4>(1).read()),
      esimd::max<float, 4>(c.template select<4, 4>(2).read(), c.template select<4, 4>(3).read()));
#pragma unroll
  for (int d = 0; d < 4; ++d) c.template select<4, 4>(d) -= mx;
  c = esimd::exp(c);
  esimd::simd<float, 4> esum = c.template select<4, 4>(0) + c.template select<4, 4>(1) + c.template select<4, 4>(2) +
                               c.template select<4, 4>(3);
  const esimd::simd<float, 4> einv = esimd::div_ieee(esimd::simd<float, 4>(1.f), esum);
#pragma unroll
  for (int d = 0; d < 4; ++d) c.template select<4, 4>(d) = c.template select<4, 4>(d) * einv + eps;
  norm_d(c);
  for (int i = 1; i < iters; ++i) {
    norm_s(c);
    norm_d(c);
  }
  return c;
}

template <typename Props>
inline void store_part25(float *dst, esimd::simd<float, 32> v, Props props) SYCL_ESIMD_FUNCTION {
  esimd::block_store<float, 16>(dst, v.template select<16, 1>(0).read(), props);
  esimd::block_store<float, 8>(dst + 16, v.template select<8, 1>(16).read(), props);
  esimd::block_store<float, 1>(dst + 24, v.template select<1, 1>(24).read(), props);
}

template <typename Props>
inline esimd::simd<float, 32> load_part25(const float *src, Props props) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 32> v(0.f);
  v.template select<16, 1>(0) = esimd::block_load<float, 16>(src, props);
  v.template select<8, 1>(16) = esimd::block_load<float, 8>(src + 16, props);
  v.template select<1, 1>(24) = esimd::block_load<float, 1>(src + 24, props);
  return v;
}

// 4 XMX DPAS calls compute all BR rows x 24 fn dots over this thread's 32 bf16 elements, loading each 64-byte fn
// chunk once and reusing it across all BR rows in registers. STREAM_L2 bypasses L2 when one row-block covers the step
// (rows <= 8); multi-row-block steps (rows > 8) load fn through L2 so every later row-block hits L2.
template <int BR, bool STREAM_L2>
inline void dpas_fn_dots(const bf16 *fn, int K, size_t kcol, const esimd::simd<bf16, BR * 16> &r_lo,
                         const esimd::simd<bf16, BR * 16> &r_hi, esimd::simd<float, BR * 16> &c0,
                         esimd::simd<float, BR * 16> &c1) SYCL_ESIMD_FUNCTION {
  constexpr auto kStreamL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
  auto load32 = [&](int j) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, 32> {
    const bf16 *p = fn + static_cast<size_t>(j) * K + kcol;
    if constexpr (STREAM_L2) return esimd::block_load<bf16, 32>(p, kStreamL2);
    else return esimd::block_load<bf16, 32>(p);
  };
  // Tile 0: fn rows 0..15
  {
    esimd::simd<bf16, 16 * 32> kt;
#pragma unroll
    for (int j = 0; j < 16; ++j) kt.template select<32, 1>(j * 32) = load32(j);
    esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 128> bd;
#pragma unroll
    for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
    const esimd::simd<bf16, 256> bk0 = bd.template bit_cast_view<bf16>();
    c0 = xmx::dpas<8, BR, float, float, bf16, bf16>(c0, bk0, r_lo);
#pragma unroll
    for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
    const esimd::simd<bf16, 256> bk1 = bd.template bit_cast_view<bf16>();
    c0 = xmx::dpas<8, BR, float, float, bf16, bf16>(c0, bk1, r_hi);
  }
  // Tile 1: fn rows 16..23 (lanes 8..15 zero-padded)
  {
    esimd::simd<bf16, 16 * 32> kt(bf16(0.f));
#pragma unroll
    for (int j = 0; j < 8; ++j) kt.template select<32, 1>(j * 32) = load32(16 + j);
    esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 128> bd;
#pragma unroll
    for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
    const esimd::simd<bf16, 256> bk0 = bd.template bit_cast_view<bf16>();
    c1 = xmx::dpas<8, BR, float, float, bf16, bf16>(c1, bk0, r_lo);
#pragma unroll
    for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
    const esimd::simd<bf16, 256> bk1 = bd.template bit_cast_view<bf16>();
    c1 = xmx::dpas<8, BR, float, float, bf16, bf16>(c1, bk1, r_hi);
  }
}

inline esimd::simd<float, 4> finish_mix_row(esimd::simd<float, 32> co, int K, int iters, bool lag, float eps,
                                            float neps, const float *base, const float *scale, MhcMix *mix,
                                            const MhcMix *prev, int row) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 4> lag_pre(0.f);
  if (lag) {
    if (prev) {
#pragma unroll
      for (int i = 0; i < kS; ++i) lag_pre[i] = prev[row].pre[i];
    } else {
      lag_pre[0] = 1.f;
    }
  }
  const float mean_sq = co[kMhcMixes] / static_cast<float>(K) + neps;
  const float rinv = esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::sqrt_ieee(esimd::simd<float, 1>(mean_sq)))[0];
  const esimd::simd<float, 4> b_pre = esimd::block_load<float, 4>(base);
  const esimd::simd<float, 4> b_post = esimd::block_load<float, 4>(base + kS);
  const esimd::simd<float, 16> b_comb = esimd::block_load<float, 16>(base + 2 * kS);
  const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];

  const esimd::simd<float, 4> pre_arg = (co.template select<4, 1>(0) * rinv) * sc0 + b_pre;
  const esimd::simd<float, 4> pre_v =
      esimd::div_ieee(esimd::simd<float, 4>(1.f), esimd::simd<float, 4>(1.f) + esimd::exp(-pre_arg)) + eps;
  const esimd::simd<float, 4> post_arg = (co.template select<4, 1>(kS) * rinv) * sc1 + b_post;
  const esimd::simd<float, 4> post_v =
      esimd::div_ieee(esimd::simd<float, 4>(2.f), esimd::simd<float, 4>(1.f) + esimd::exp(-post_arg));
  const esimd::simd<float, 16> c0 = (co.template select<16, 1>(2 * kS) * rinv) * sc2 + b_comb;
  const esimd::simd<float, 16> comb = sinkhorn16(c0, iters, eps);

  MhcMix &m = mix[row];
#pragma unroll
  for (int i = 0; i < kS; ++i) {
    m.pre[i] = pre_v[i];
    m.post[i] = post_v[i];
  }
#pragma unroll
  for (int d = 0; d < kS; ++d)
#pragma unroll
    for (int sr = 0; sr < kS; ++sr) m.comb[d * kS + sr] = comb[d + kS * sr];

  return lag ? lag_pre : pre_v;
}

template <bool NORM, bool POST, bool CACHE>
class MhcPreR1EsimdK;
template <bool POST, int BR, bool STREAM_L2>
class MhcPreP1EsimdK;
template <bool POST, int BR>
class MhcPreP1PrefillEsimdK;
template <bool NORM, bool CACHE, int WG2>
class MhcPreP23EsimdK;
class MhcPostEsimdK;
template <bool NORM, bool CACHE, int WG2>
class MhcCollapseEsimdK;

// Single-row (rows == 1) fused single-launch kernel: 16 threads x 32-element bursts (640 threads at H=5120),
// 4 DPAS calls for fn dots, contiguous block stores/loads on sc.part, and 20-GRF register-cached RMSNorm.
template <bool NORM, bool POST, bool CACHE>
sycl::event pre_esimd_r1(sycl::queue &q, const MhcShape &s, bf16 *res, const bf16 *block, const MhcWeights &w,
                         const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s), iters = s.sinkhorn;
  const int nchunks = H / (kWg * kChunk);
  const bool lag = s.lag_pre;
  const float eps = s.eps, neps = s.norm_eps;
  const bf16 *fn = w.fn;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr auto kPubL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<16>};
  constexpr auto kRdL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreR1EsimdK<NORM, POST, CACHE>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotalR1>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid >> 2, qtr = lid & 3;
          const int h0 = kc * 128 + qtr * kChunk;

          esimd::simd<bf16, kChunk> rb;
          if constexpr (POST) {
            const esimd::simd<bf16, kChunk> rold = esimd::block_load<bf16, kChunk>(res + static_cast<size_t>(st) * H + h0);
            esimd::slm_block_store<bf16, kChunk>(kSlmPostR1 + static_cast<uint32_t>((qtr * kS + st) * kChunk * sizeof(bf16)), rold);
            esimd::barrier();
            const esimd::simd<float, kChunk> bv = esimd::block_load<bf16, kChunk>(block + h0);
            const MhcMix &m = mix[0];
            const uint32_t sbase = kSlmPostR1 + static_cast<uint32_t>(qtr * kS * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] + a1 * m.comb[st * kS + 1] +
                                                  a2 * m.comb[st * kS + 2] + a3 * m.comb[st * kS + 3];
            rb = va;
            esimd::block_store<bf16, kChunk>(res + static_cast<size_t>(st) * H + h0, rb, kPubL2);
          } else {
            rb = esimd::block_load<bf16, kChunk>(res + static_cast<size_t>(st) * H + h0);
          }

          const esimd::simd<bf16, 16> r_lo = rb.template select<16, 1>(0);
          const esimd::simd<bf16, 16> r_hi = rb.template select<16, 1>(16);
          const esimd::simd<float, kChunk> rf = rb;
          esimd::simd<float, 16> c0(0.f), c1(0.f);
          dpas_fn_dots<1, true>(fn, K, static_cast<size_t>(st) * H + h0, r_lo, r_hi, c0, c1);

          esimd::simd<float, 32> my(0.f);
          my.template select<16, 1>(0) = c0;
          my.template select<8, 1>(16) = c1.template select<8, 1>(0);
          my[kMhcMixes] = esimd::reduce<float>(rf * rf, std::plus<>());
          esimd::slm_block_store<float, 32>(kSlmDotsR1 + static_cast<uint32_t>(lid * 32 * sizeof(float)), my);
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> sum = esimd::slm_block_load<float, 32>(kSlmDotsR1);
#pragma unroll
            for (int i = 1; i < kWg; ++i) sum += esimd::slm_block_load<float, 32>(kSlmDotsR1 + static_cast<uint32_t>(i * 32 * sizeof(float)));
            store_part25(part + static_cast<size_t>(kc) * kNP, sum, kPubPart);
          }

          if (!i2dev::last_group(lid, KC, count, kSlmFlagR1)) return;

          const int kc0 = lid * KC / kWg, kc1 = (lid + 1) * KC / kWg;
          esimd::simd<float, 32> psum(0.f);
          for (int i = kc0; i < kc1; ++i) psum += load_part25(part + static_cast<size_t>(i) * kNP, kRdPart);
          esimd::slm_block_store<float, 32>(kSlmDotsR1 + static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(kSlmDotsR1);
#pragma unroll
            for (int i = 1; i < kWg; ++i) co += esimd::slm_block_load<float, 32>(kSlmDotsR1 + static_cast<uint32_t>(i * 32 * sizeof(float)));
            const esimd::simd<float, 4> pre_use = finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, 0);
            esimd::slm_block_store<float, 4>(kSlmPreR1, pre_use);
          }
          esimd::barrier();

          const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPreR1);
          const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
          auto load_mix = [&](int off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kChunk> {
            esimd::simd<float, kChunk> v0, v1, v2, v3;
            if constexpr (POST) {
              v0 = esimd::block_load<bf16, kChunk>(res + off, kRdL2);
              v1 = esimd::block_load<bf16, kChunk>(res + H + off, kRdL2);
              v2 = esimd::block_load<bf16, kChunk>(res + 2 * H + off, kRdL2);
              v3 = esimd::block_load<bf16, kChunk>(res + 3 * H + off, kRdL2);
            } else {
              v0 = esimd::block_load<bf16, kChunk>(res + off);
              v1 = esimd::block_load<bf16, kChunk>(res + H + off);
              v2 = esimd::block_load<bf16, kChunk>(res + 2 * H + off);
              v3 = esimd::block_load<bf16, kChunk>(res + 3 * H + off);
            }
            return p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
          };

          if constexpr (NORM && CACHE) {
            esimd::simd<float, kChunk> kept[kMaxCachedChunks];
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              kept[c] = load_mix(off);
              ss_v += kept[c] * kept[c];
            }
            esimd::slm_scalar_store<float>(kSlmDotsR1 + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(kSlmDotsR1);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(x + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
            }
          } else if constexpr (NORM) {
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              ss_v += mv * mv;
            }
            esimd::slm_scalar_store<float>(kSlmDotsR1 + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(kSlmDotsR1);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(x + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          } else {
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              esimd::block_store<bf16, kChunk>(x + off, esimd::simd<bf16, kChunk>(load_mix(off)));
            }
          }
        });
  });
}

// Multi-row Phase 1 (rows >= 2): each (row_block, kc) work-group processes up to BR rows in one pass over fn via
// 4 DPAS calls, eliminating the rows-times DRAM reload of fn and all inter-WG atomics/fences.
template <bool POST, int BR, bool STREAM_L2>
sycl::event pre_phase1_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                             const MhcWeights &w, const MhcScratch &sc, const MhcMix *mix) {
  static_assert(BR >= 2 && BR <= 8, "mhc pre_phase1_esimd: 2 <= BR <= 8");
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s);
  const int RG = (rows + BR - 1) / BR;
  const bf16 *fn = w.fn;
  float *part = sc.part;

  constexpr uint32_t kSlmPost = POST ? static_cast<uint32_t>(BR * 4 * kS * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDots = kSlmPost;
  constexpr uint32_t kSlmTotal = kSlmDots + static_cast<uint32_t>(kWg * BR * 32 * sizeof(float));
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP1EsimdK<POST, BR, STREAM_L2>>(
        sycl::nd_range<2>({static_cast<size_t>(RG), static_cast<size_t>(KC) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int rg = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int r0 = rg * BR;
          const int live = rows - r0 < BR ? rows - r0 : BR;
          const int st = lid >> 2, qtr = lid & 3;
          const int h0 = kc * 128 + qtr * kChunk;

          esimd::simd<bf16, BR * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
          esimd::simd<float, BR> ss(0.f);
          if constexpr (POST) {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(r0 + rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * 4 + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
            }
            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              const int row = r0 + rb;
              const size_t rbase = static_cast<size_t>(row) * K;
              const esimd::simd<float, kChunk> bv =
                  esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
              const MhcMix &m = mix[row];
              const uint32_t sbase = static_cast<uint32_t>((rb * 4 + qtr) * kS * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                    a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                    a3 * m.comb[st * kS + 3];
              esimd::simd<bf16, kChunk> rb_v = va;
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
          } else {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(r0 + rb) * K;
              esimd::simd<bf16, kChunk> rb_v =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
          }

          esimd::simd<float, BR * 16> c0(0.f), c1(0.f);
          dpas_fn_dots<BR, STREAM_L2>(fn, K, static_cast<size_t>(st) * H + h0, r_lo, r_hi, c0, c1);

          for (int rb = 0; rb < live; ++rb) {
            esimd::simd<float, 32> my(0.f);
            my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
            my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
            my[kMhcMixes] = ss[rb];
            esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
          }
          esimd::barrier();

          if (lid < live) {
            esimd::simd<float, 32> sum =
                esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
            for (int i = 1; i < kWg; ++i)
              sum += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
            store_part25(part + (static_cast<size_t>(r0 + lid) * KC + kc) * kNP, sum, kAlign4);
          }
        });
  });
}

// Prefill Phase 1 (rows >= 32): each (row_block, kc) work-group preloads and VNNI-packs fn[0..23] once into 32 GRFs
// and reuses those 4 DPAS B-operands across BR / 8 sub-blocks of 8 rows (BR=32: 4x fewer fn reads; BR=64: 8x fewer),
// keeping SLM at 16-24 KiB and peak registers well under 128 GRFs with bit-exact BR=8 summation order.
template <bool POST, int BR>
sycl::event pre_phase1_prefill_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                     const MhcWeights &w, const MhcScratch &sc, const MhcMix *mix) {
  static_assert(BR == 32 || BR == 64, "mhc pre_phase1_prefill_esimd: BR must be 32 or 64");
  constexpr int kSub = 8;
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s);
  const int RG = (rows + BR - 1) / BR;
  const bf16 *fn = w.fn;
  float *part = sc.part;

  constexpr uint32_t kSlmPost = POST ? static_cast<uint32_t>(kSub * 4 * kS * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDots = kSlmPost;
  constexpr uint32_t kSlmTotal = kSlmDots + static_cast<uint32_t>(kWg * kSub * 32 * sizeof(float));
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP1PrefillEsimdK<POST, BR>>(
        sycl::nd_range<2>({static_cast<size_t>(RG), static_cast<size_t>(KC) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int rg = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int r0 = rg * BR;
          const int st = lid >> 2, qtr = lid & 3;
          const int h0 = kc * 128 + qtr * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          esimd::simd<bf16, 256> bk00, bk01, bk10, bk11;
          {
            esimd::simd<bf16, 16 * 32> kt;
#pragma unroll
            for (int j = 0; j < 16; ++j)
              kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(j) * K + kcol);
            esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
            esimd::simd<uint32_t, 128> bd;
#pragma unroll
            for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
            bk00 = bd.template bit_cast_view<bf16>();
#pragma unroll
            for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
            bk01 = bd.template bit_cast_view<bf16>();
          }
          {
            esimd::simd<bf16, 16 * 32> kt(bf16(0.f));
#pragma unroll
            for (int j = 0; j < 8; ++j)
              kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(16 + j) * K + kcol);
            esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
            esimd::simd<uint32_t, 128> bd;
#pragma unroll
            for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
            bk10 = bd.template bit_cast_view<bf16>();
#pragma unroll
            for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
            bk11 = bd.template bit_cast_view<bf16>();
          }

#pragma unroll 1
          for (int sb = 0; sb < BR / kSub; ++sb) {
            const int rs = r0 + sb * kSub;
            if (rs >= rows) break;
            if (sb > 0) esimd::barrier();
            const int live = rows - rs < kSub ? rows - rs : kSub;

            esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
            esimd::simd<float, kSub> ss(0.f);
            if constexpr (POST) {
              for (int rb = 0; rb < live; ++rb) {
                const size_t rbase = static_cast<size_t>(rs + rb) * K;
                const esimd::simd<bf16, kChunk> rold =
                    esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
                esimd::slm_block_store<bf16, kChunk>(
                    static_cast<uint32_t>(((rb * 4 + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
              }
              esimd::barrier();
              for (int rb = 0; rb < live; ++rb) {
                const int row = rs + rb;
                const size_t rbase = static_cast<size_t>(row) * K;
                const esimd::simd<float, kChunk> bv =
                    esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
                const MhcMix &m = mix[row];
                const uint32_t sbase = static_cast<uint32_t>((rb * 4 + qtr) * kS * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                      a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                      a3 * m.comb[st * kS + 3];
                esimd::simd<bf16, kChunk> rb_v = va;
                esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
                r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
                r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
                const esimd::simd<float, kChunk> rf = rb_v;
                ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
              }
            } else {
              for (int rb = 0; rb < live; ++rb) {
                const size_t rbase = static_cast<size_t>(rs + rb) * K;
                esimd::simd<bf16, kChunk> rb_v =
                    esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
                r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
                r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
                const esimd::simd<float, kChunk> rf = rb_v;
                ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
              }
            }

            esimd::simd<float, kSub * 16> c0(0.f), c1(0.f);
            c0 = xmx::dpas<8, kSub, float, float, bf16, bf16>(c0, bk00, r_lo);
            c0 = xmx::dpas<8, kSub, float, float, bf16, bf16>(c0, bk01, r_hi);
            c1 = xmx::dpas<8, kSub, float, float, bf16, bf16>(c1, bk10, r_lo);
            c1 = xmx::dpas<8, kSub, float, float, bf16, bf16>(c1, bk11, r_hi);

            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>((lid * kSub + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < kWg; ++i)
                sum += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>((i * kSub + lid) * 32 * sizeof(float)));
              store_part25(part + (static_cast<size_t>(rs + lid) * KC + kc) * kNP, sum, kAlign4);
            }
          }
        });
  });
}

// Multi-row Phase 2+3 (rows >= 2): one full WG of WG2 threads per row reduces sc.part in the exact 16-chunk order
// as R=1, computes Sinkhorn & writes mix[row], and runs register-cached RMSNorm over res with full L1/L2 caching.
template <bool NORM, bool CACHE, int WG2>
sycl::event pre_phase23_esimd(sycl::queue &q, const MhcShape &s, int rows, const bf16 *res, const MhcWeights &w,
                              const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s), iters = s.sinkhorn;
  const int nchunks = H / (WG2 * kChunk);
  const bool lag = s.lag_pre;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = w.base, *scale = w.scale;
  const float *part = sc.part;

  constexpr int kMaxC = 5120 / (WG2 * kChunk);  // 5 for WG2=32 (10 GRFs), 10 for WG2=16 (20 GRFs)
  constexpr uint32_t kSlmDots = 0u;             // 16 x 32 floats = 2048 B
  constexpr uint32_t kSlmPre = 2048u;           // 4 floats = 16 B (aligned 64 B)
  constexpr uint32_t kSlmSs = 2112u;            // WG2 floats (aligned 64 B)
  constexpr uint32_t kSlmTotal = 2304u;
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP23EsimdK<NORM, CACHE, WG2>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(WG2)}, {1, static_cast<size_t>(WG2)}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int row = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(1));

          if (lid < kWg) {
            const int kc0 = lid * KC / kWg, kc1 = (lid + 1) * KC / kWg;
            esimd::simd<float, 32> psum(0.f);
            for (int i = kc0; i < kc1; ++i)
              psum += load_part25(part + (static_cast<size_t>(row) * KC + i) * kNP, kAlign4);
            esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
          }
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(kSlmDots);
#pragma unroll
            for (int i = 1; i < kWg; ++i) co += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(i * 32 * sizeof(float)));
            const esimd::simd<float, 4> pre_use = finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, row);
            esimd::slm_block_store<float, 4>(kSlmPre, pre_use);
          }
          esimd::barrier();

          const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPre);
          const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
          const size_t rbase = static_cast<size_t>(row) * K;
          bf16 *xo = x + static_cast<size_t>(row) * H;
          auto load_mix = [&](int off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kChunk> {
            const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase + off);
            const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off);
            const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off);
            const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off);
            return p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
          };

          if constexpr (NORM && CACHE) {
            esimd::simd<float, kChunk> kept[kMaxC];
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              kept[c] = load_mix(off);
              ss_v += kept[c] * kept[c];
            }
            esimd::slm_scalar_store<float>(kSlmSs + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, WG2> parts = esimd::slm_block_load<float, WG2>(kSlmSs);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < WG2; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
            }
          } else if constexpr (NORM) {
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              ss_v += mv * mv;
            }
            esimd::slm_scalar_store<float>(kSlmSs + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, WG2> parts = esimd::slm_block_load<float, WG2>(kSlmSs);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < WG2; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          } else {
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>(load_mix(off)));
            }
          }
        });
  });
}

template <bool NORM, bool POST, bool CACHE>
sycl::event pre_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcWeights &w,
                      const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  if (rows == 1) return pre_esimd_r1<NORM, POST, CACHE>(q, s, res, block, w, sc, norm_w, x, mix, prev);
  if (rows <= 4) pre_phase1_esimd<POST, 4, true>(q, s, rows, res, block, w, sc, mix);
  else if (rows <= 6) pre_phase1_esimd<POST, 6, true>(q, s, rows, res, block, w, sc, mix);
  else if (rows <= 8) pre_phase1_esimd<POST, 8, true>(q, s, rows, res, block, w, sc, mix);
  else if (rows < 32) pre_phase1_esimd<POST, 8, false>(q, s, rows, res, block, w, sc, mix);
  else if (rows < 256) pre_phase1_prefill_esimd<POST, 32>(q, s, rows, res, block, w, sc, mix);
  else pre_phase1_prefill_esimd<POST, 64>(q, s, rows, res, block, w, sc, mix);
  if (s.hidden % (32 * kChunk) == 0) return pre_phase23_esimd<NORM, CACHE, 32>(q, s, rows, res, w, sc, norm_w, x, mix, prev);
  return pre_phase23_esimd<NORM, CACHE, 16>(q, s, rows, res, w, sc, norm_w, x, mix, prev);
}

inline sycl::event post_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcMix *mix) {
  const int H = s.hidden, chunks = H / kChunk;
  const size_t wg = chunks % 16 == 0 ? 16 : (chunks % 8 == 0 ? 8 : 1);
  return q.parallel_for<MhcPostEsimdK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, wg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_id(0));
        const int off = static_cast<int>(it.get_global_id(1)) * kChunk;
        const size_t rbase = static_cast<size_t>(row) * kS * H + off;
        const MhcMix &m = mix[row];
        const esimd::simd<float, kChunk> bv = esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + off);
        const esimd::simd<float, kChunk> a0 = esimd::block_load<bf16, kChunk>(res + rbase);
        const esimd::simd<float, kChunk> a1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
        const esimd::simd<float, kChunk> a2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H);
        const esimd::simd<float, kChunk> a3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H);
#pragma unroll
        for (int d = 0; d < kS; ++d) {
          const esimd::simd<float, kChunk> va = bv * m.post[d] + a0 * m.comb[d * kS + 0] + a1 * m.comb[d * kS + 1] +
                                                a2 * m.comb[d * kS + 2] + a3 * m.comb[d * kS + 3];
          esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(d) * H, esimd::simd<bf16, kChunk>(va));
        }
      });
}

template <bool NORM, bool CACHE, int WG2>
inline sycl::event collapse_esimd_wg(sycl::queue &q, const MhcShape &s, int rows, const bf16 *res, const MhcMix *prev,
                                     const float *norm_w, bf16 *x) {
  const int H = s.hidden, nchunks = H / (WG2 * kChunk);
  const float neps = s.norm_eps;
  constexpr int kMaxC = 5120 / (WG2 * kChunk);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcCollapseEsimdK<NORM, CACHE, WG2>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(WG2)}, {1, static_cast<size_t>(WG2)}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<128u>();
          const int row = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(1));
          const float p0 = prev ? prev[row].pre[0] : 1.f;
          const float p1 = prev ? prev[row].pre[1] : 0.f;
          const float p2 = prev ? prev[row].pre[2] : 0.f;
          const float p3 = prev ? prev[row].pre[3] : 0.f;
          const size_t rbase = static_cast<size_t>(row) * kS * H;
          bf16 *xo = x + static_cast<size_t>(row) * H;
          auto load_mix = [&](int off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kChunk> {
            const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase + off);
            const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off);
            const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off);
            const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off);
            return p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
          };
          if constexpr (NORM && CACHE) {
            esimd::simd<float, kChunk> kept[kMaxC];
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              kept[c] = load_mix(off);
              ss_v += kept[c] * kept[c];
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, WG2> parts = esimd::slm_block_load<float, WG2>(0u);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < WG2; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
            }
          } else if constexpr (NORM) {
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              ss_v += mv * mv;
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, WG2> parts = esimd::slm_block_load<float, WG2>(0u);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < WG2; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          } else {
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * WG2 + lid) * kChunk;
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>(load_mix(off)));
            }
          }
        });
  });
}

template <bool NORM, bool CACHE>
inline sycl::event collapse_esimd(sycl::queue &q, const MhcShape &s, int rows, const bf16 *res, const MhcMix *prev,
                                  const float *norm_w, bf16 *x) {
  if (s.hidden % (32 * kChunk) == 0) return collapse_esimd_wg<NORM, CACHE, 32>(q, s, rows, res, prev, norm_w, x);
  return collapse_esimd_wg<NORM, CACHE, 16>(q, s, rows, res, prev, norm_w, x);
}

inline bool can_esimd_hidden(const MhcShape &s) {
  return s.streams == kS && (s.hidden % (kWg * kChunk)) == 0 && s.hidden <= kMaxCachedChunks * kWg * kChunk;
}

}  // namespace xenithium::kernels::mhc_esimd
