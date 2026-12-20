// Xenithium · Vectorized ESIMD mHC residual mixer kernels (mhc_pre, mhc_post_pre, mhc_post, mhc_collapse).
// Supports hidden % 512 == 0 up to 5120 (DeepSeek-V4.1 hidden=5120, GLM-5.3 hidden=4096) with single-pass register-cached
// RMSNorm, streaming L2 weight loads for fn, vectorized 16-lane Sinkhorn, and B70-safe multi-WG last_group barrier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "common/inkling2_finish.hpp"
#include "xenithium/kernels/residual/mhc.hpp"

namespace xenithium::kernels::mhc_esimd {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = mhc_bf16;

inline constexpr int kS = kMhcStreams;     // 4
inline constexpr int kNP = kMhcMixes + 1;  // 25
inline constexpr int kWg = 8;              // 4 streams x 2 halves of 64 elements = 512 elements per WG
inline constexpr int kChunk = 64;          // 128-byte bf16 cache-line burst
inline constexpr int kMaxCachedChunks = 10;  // 10 * 8 * 64 = 5120

inline constexpr uint32_t kSlmPost = 0u;      // 2 halves x 4 streams x 64 floats = 2048 B
inline constexpr uint32_t kSlmDots = 2048u;   // 8 threads x 32 floats = 1024 B
inline constexpr uint32_t kSlmPre = 3072u;    // 4 floats = 16 B (aligned 64 B)
inline constexpr uint32_t kSlmFlag = 3136u;   // 64 B (last_group flag)
inline constexpr uint32_t kSlmTotal = 3200u;

// Vectorized 4x4 Sinkhorn in one simd<float, 16> register (lane = d + 4 * s, matching mhc_ref.cpp order).
inline esimd::simd<float, 16> sinkhorn16(esimd::simd<float, 16> c, int iters, float eps) SYCL_ESIMD_FUNCTION {
  auto norm_d = [&](esimd::simd<float, 16> &x) SYCL_ESIMD_FUNCTION {
    // For each dst d (0..3), sum over src s (0..3): lanes d, d+4, d+8, d+12.
    esimd::simd<float, 4> sum = esimd::simd<float, 4>(eps) + x.template select<4, 1>(0) + x.template select<4, 1>(4) +
                                x.template select<4, 1>(8) + x.template select<4, 1>(12);
    const esimd::simd<float, 4> inv = esimd::div_ieee(esimd::simd<float, 4>(1.f), sum);
#pragma unroll
    for (int s = 0; s < 4; ++s) x.template select<4, 1>(s * 4) *= inv;
  };
  auto norm_s = [&](esimd::simd<float, 16> &x) SYCL_ESIMD_FUNCTION {
    // For each src s (0..3), sum over dst d (0..3): lanes 4s..4s+3.
    esimd::simd<float, 4> sum = esimd::simd<float, 4>(eps) + x.template select<4, 4>(0) + x.template select<4, 4>(1) +
                                x.template select<4, 4>(2) + x.template select<4, 4>(3);
    const esimd::simd<float, 4> inv = esimd::div_ieee(esimd::simd<float, 4>(1.f), sum);
#pragma unroll
    for (int d = 0; d < 4; ++d) x.template select<4, 4>(d) *= inv;
  };

  // Initial softmax over dst d for each src s, plus eps.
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

template <bool NORM, bool POST, bool CACHE>
class MhcPreEsimdK;
class MhcPostEsimdK;
template <bool NORM, bool CACHE>
class MhcCollapseEsimdK;

template <bool NORM, bool POST, bool CACHE>
sycl::event pre_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcWeights &w,
                      const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s), iters = s.sinkhorn;
  const int nchunks = H / (kWg * kChunk);
  const bool lag = s.lag_pre;
  const float eps = s.eps, neps = s.norm_eps;
  const bf16 *fn = w.fn;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr auto kStreamL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
  constexpr auto kPubL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<16>};
  constexpr auto kRdL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
  constexpr auto kPubUnaligned = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                   esimd::cache_hint_L2<esimd::cache_hint::write_back>};
  constexpr auto kRdUnaligned = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                  esimd::cache_hint_L2<esimd::cache_hint::cached>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreEsimdK<NORM, POST, CACHE>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(KC) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int row = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int st = lid >> 1, half = lid & 1;
          const int h0 = kc * 128 + half * kChunk;
          const size_t rbase = static_cast<size_t>(row) * K;

          // ---- Phase 1: optional post update + 24 dots and sum of squares ----
          esimd::simd<float, kChunk> r;
          if constexpr (POST) {
            const esimd::simd<float, kChunk> rold = esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
            esimd::slm_block_store<float, kChunk>(kSlmPost + static_cast<uint32_t>((half * kS + st) * kChunk * sizeof(float)), rold);
            esimd::barrier();
            const esimd::simd<float, kChunk> bv = esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
            const MhcMix &m = mix[row];
            esimd::simd<float, kChunk> va = bv * m.post[st];
#pragma unroll
            for (int i = 0; i < kS; ++i) {
              const esimd::simd<float, kChunk> ai =
                  esimd::slm_block_load<float, kChunk>(kSlmPost + static_cast<uint32_t>((half * kS + i) * kChunk * sizeof(float)));
              va += ai * m.comb[st * kS + i];
            }
            const esimd::simd<bf16, kChunk> rb = va;
            esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb, kPubL2);
            r = rb;
          } else {
            r = esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
          }

          esimd::simd<float, 32> my(0.f);
          const size_t kcol = static_cast<size_t>(st) * H + h0;
          for (int j = 0; j < kMhcMixes; ++j) {
            const esimd::simd<float, kChunk> wj = esimd::block_load<bf16, kChunk>(fn + static_cast<size_t>(j) * K + kcol, kStreamL2);
            my[j] = esimd::reduce<float>(wj * r, std::plus<>());
          }
          my[kMhcMixes] = esimd::reduce<float>(r * r, std::plus<>());
          esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)), my);
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> sum = esimd::slm_block_load<float, 32>(kSlmDots);
#pragma unroll
            for (int i = 1; i < kWg; ++i) sum += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(i * 32 * sizeof(float)));
            const esimd::simd<uint32_t, 32> off32(0u, 4u);
            const esimd::simd_mask<32> mask25 = esimd::simd<uint32_t, 32>(0u, 1u) < static_cast<uint32_t>(kNP);
            esimd::scatter<float, 32>(part + (static_cast<size_t>(row) * KC + kc) * kNP, off32, sum, mask25, kPubUnaligned);
          }

          if (!i2dev::last_group(lid, KC, count + row, kSlmFlag)) return;

          // ---- Phase 2: last WG reduces slices in order, computes Sinkhorn & writes mix[row] ----
          const int kc0 = lid * KC / kWg, kc1 = (lid + 1) * KC / kWg;
          esimd::simd<float, 32> psum(0.f);
          const esimd::simd<uint32_t, 32> off32(0u, 4u);
          const esimd::simd_mask<32> mask25 = esimd::simd<uint32_t, 32>(0u, 1u) < static_cast<uint32_t>(kNP);
          for (int i = kc0; i < kc1; ++i)
            psum += esimd::gather<float, 32>(part + (static_cast<size_t>(row) * KC + i) * kNP, off32, mask25, kRdUnaligned);
          esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(kSlmDots);
#pragma unroll
            for (int i = 1; i < kWg; ++i) co += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(i * 32 * sizeof(float)));
            // Read prev.pre before mix[row] is written (prev may alias mix).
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
            const esimd::simd<float, 4> pre_v = esimd::div_ieee(esimd::simd<float, 4>(1.f), esimd::simd<float, 4>(1.f) + esimd::exp(-pre_arg)) + eps;
            const esimd::simd<float, 4> post_arg = (co.template select<4, 1>(kS) * rinv) * sc1 + b_post;
            const esimd::simd<float, 4> post_v = esimd::div_ieee(esimd::simd<float, 4>(2.f), esimd::simd<float, 4>(1.f) + esimd::exp(-post_arg));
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

            esimd::slm_block_store<float, 4>(kSlmPre, lag ? lag_pre : pre_v);
          }
          esimd::barrier();

          // ---- Phase 3: single-pass register-cached stream mix + RMSNorm ----
          const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPre);
          const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
          bf16 *xo = x + static_cast<size_t>(row) * H;
          auto load_mix = [&](int off) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kChunk> {
            esimd::simd<float, kChunk> v0, v1, v2, v3;
            if constexpr (POST) {
              v0 = esimd::block_load<bf16, kChunk>(res + rbase + off, kRdL2);
              v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off, kRdL2);
              v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off, kRdL2);
              v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off, kRdL2);
            } else {
              v0 = esimd::block_load<bf16, kChunk>(res + rbase + off);
              v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off);
              v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off);
              v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off);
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
            esimd::slm_scalar_store<float>(kSlmDots + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(kSlmDots);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
            }
          } else if constexpr (NORM) {
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              ss_v += mv * mv;
            }
            esimd::slm_scalar_store<float>(kSlmDots + static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(kSlmDots);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          } else {
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>(load_mix(off)));
            }
          }
        });
  });
}

inline sycl::event post_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcMix *mix) {
  const int H = s.hidden, chunks = H / kChunk;
  const size_t wg = chunks % 8 == 0 ? 8 : 1;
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

template <bool NORM, bool CACHE>
inline sycl::event collapse_esimd(sycl::queue &q, const MhcShape &s, int rows, const bf16 *res, const MhcMix *prev,
                                  const float *norm_w, bf16 *x) {
  const int H = s.hidden, nchunks = H / (kWg * kChunk);
  const float neps = s.norm_eps;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcCollapseEsimdK<NORM, CACHE>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<64u>();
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
            esimd::simd<float, kChunk> kept[kMaxCachedChunks];
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              kept[c] = load_mix(off);
              ss_v += kept[c] * kept[c];
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(0u);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
            }
          } else if constexpr (NORM) {
            esimd::simd<float, kChunk> ss_v(0.f);
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              ss_v += mv * mv;
            }
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
            esimd::barrier();
            const esimd::simd<float, kWg> parts = esimd::slm_block_load<float, kWg>(0u);
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < kWg; ++i) ss += parts[i];
            const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss / static_cast<float>(H) + neps)))[0];
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              const esimd::simd<float, kChunk> mv = load_mix(off);
              const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          } else {
            for (int c = 0; c < nchunks; ++c) {
              const int off = (c * kWg + lid) * kChunk;
              esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>(load_mix(off)));
            }
          }
        });
  });
}

inline bool can_esimd_hidden(const MhcShape &s) {
  return s.streams == kS && (s.hidden % (kWg * kChunk)) == 0 && s.hidden <= kMaxCachedChunks * kWg * kChunk;
}

}  // namespace xenithium::kernels::mhc_esimd
