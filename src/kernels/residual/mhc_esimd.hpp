// Xenithium · Vectorized ESIMD mHC residual mixer kernels (mhc_pre, mhc_post_pre, mhc_post, mhc_collapse).
// Supports hidden % 512 == 0 up to 5120 (DeepSeek-V4.1 hidden=5120, GLM-5.3 hidden=4096) with cached VNNI-packed
// w.fn XMX DPAS reuse, KC=32 for R=1..96 (0 tail waves on 32 Xe2 cores), KC=8 for prefill, 1-launch fused R=1..8,
// BR=32 starting at rows >= 17, vectorized 16-lane Sinkhorn, and 100% SYCL graph-replay safety.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "common/inkling2_finish.hpp"
#include "xenithium/kernels/residual/mhc.hpp"

namespace xenithium::kernels::mhc_esimd {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = mhc_bf16;

inline constexpr int kS = kMhcStreams;         // 4
inline constexpr int kNP = kMhcMixes + 1;      // 25
inline constexpr int kWg = 16;                 // 4 streams x 4 quarters of 32 elements = 512 elements per WG
inline constexpr int kWg5120 = 20;             // 4 streams x 5 chunks of 32 elements = 640 elements per WG (KC=32 at H=5120)
inline constexpr int kWgPipe4096 = 32;         // 32 x 128 = 4096 elements per WG (1:1 Wire AG stripe match)
inline constexpr int kWgPipe5120 = 40;         // 40 x 128 = 5120 elements per WG (1:1 Wire AG stripe match)
inline constexpr int kChunk = 32;              // 64-byte bf16 cache-line burst
inline constexpr int kMaxCachedChunks = 10;    // 10 * 16 * 32 = 5120
inline constexpr int kVnniChunkElems = 1024;   // 4 contiguous 256-bf16 (512 B) DPAS B-tiles per 32-k chunk
inline constexpr int kPrefillMinRows = 17;     // lower BR=32 threshold from 32 to 17 (avoids R=25..31 wave spill)
inline constexpr int kPrefillKc8MinRows = 97;  // KC=8 prefill threshold (RG >= 4 -> >= 32 WGs)

// Thread-safe one-time VNNI cache for w.fn (implemented in mhc.cpp), cache-mode query,
// and cached >= 32 Xe2 core co-residency check for cooperative MPK kernels.
const bf16 *cached_fn_vnni(sycl::queue &q, int K, const bf16 *fn);
bool cache_enabled();
bool has_32_xe_cores(sycl::queue &q);

// Device-wide cooperative barrier across `groups` (32) co-resident WGs using sc.count[0..1].
// count[0] counts arrivals; count[1] counts departures and self-resets both words to 0 for graph replay.
inline bool coop_arrive_wait(int lid, uint32_t groups, uint32_t *count, uint32_t slm_flag,
                             uint64_t max_cycles = 0) SYCL_ESIMD_FUNCTION {
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
  esimd::barrier();
  if (lid == 0) {
    const esimd::simd<uint32_t, 1> off0(0u);
    const esimd::simd_mask<1> mask(1);
    constexpr auto kL2Ld = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::write_back>};
    const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(count, off0, mask);
    uint32_t ok = 1u;
    if (old[0] + 1u < groups) {
      const uint64_t t0 = max_cycles ? esimd::rdtsc() : 0u;
      while (esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(count, off0, mask, kL2Ld)[0] < groups) {
        if (max_cycles && esimd::rdtsc() - t0 > max_cycles) {
          ok = 0u;
          break;
        }
        const uint64_t t1 = esimd::rdtsc();
        while (esimd::rdtsc() - t1 < 32u) {
        }
      }
    }
    esimd::slm_scalar_store<uint32_t>(slm_flag, ok);
  }
  esimd::barrier();
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
  return esimd::slm_scalar_load<uint32_t>(slm_flag) != 0u;
}

inline void coop_depart_reset(int lid, uint32_t groups, uint32_t *count) SYCL_ESIMD_FUNCTION {
  esimd::barrier();
  if (lid == 0) {
    const esimd::simd<uint32_t, 1> off0(0u), zero(0u);
    const esimd::simd_mask<1> mask(1);
    const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(count + 1, off0, mask);
    if (old[0] + 1u == groups) {
      esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(count, off0, zero, mask);
      esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(count + 1, off0, zero, mask);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
    }
  }
}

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

template <int WG>
inline float sum_slm_floats(uint32_t off) SYCL_ESIMD_FUNCTION {
  float ss = 0.f;
  if constexpr (WG == kWg5120) {
    const esimd::simd<float, 16> p0 = esimd::slm_block_load<float, 16>(off);
    const esimd::simd<float, 4> p1 = esimd::slm_block_load<float, 4>(off + 16u * sizeof(float));
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += p0[i];
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += p1[i];
  } else if constexpr (WG == kWgPipe5120) {
    const esimd::simd<float, 32> p0 = esimd::slm_block_load<float, 32>(off);
    const esimd::simd<float, 8> p1 = esimd::slm_block_load<float, 8>(off + 32u * sizeof(float));
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += p0[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += p1[i];
  } else {
    const esimd::simd<float, WG> parts = esimd::slm_block_load<float, WG>(off);
#pragma unroll
    for (int i = 0; i < WG; ++i) ss += parts[i];
  }
  return ss;
}

// 4 XMX DPAS calls compute all BR rows x 24 fn dots over this thread's 32 bf16 elements.
// All loads stay L1/L2 cached (no L2 streaming bypass). VNNI=true reads 4 contiguous 512-byte
// pre-packed B-tiles (8 GRFs peak); VNNI=false unpacks row-major fn on the fly as fallback.
template <int BR, bool VNNI>
inline void dpas_fn_dots(const bf16 *fn, int K, size_t kcol, const esimd::simd<bf16, BR * 16> &r_lo,
                         const esimd::simd<bf16, BR * 16> &r_hi, esimd::simd<float, BR * 16> &c0,
                         esimd::simd<float, BR * 16> &c1) SYCL_ESIMD_FUNCTION {
  if constexpr (VNNI) {
    const bf16 *vp = fn + (kcol / kChunk) * kVnniChunkElems;
    c0 = xmx::dpas<8, BR, float, float, bf16, bf16>(c0, esimd::block_load<bf16, 256>(vp + 0), r_lo);
    c0 = xmx::dpas<8, BR, float, float, bf16, bf16>(c0, esimd::block_load<bf16, 256>(vp + 256), r_hi);
    c1 = xmx::dpas<8, BR, float, float, bf16, bf16>(c1, esimd::block_load<bf16, 256>(vp + 512), r_lo);
    c1 = xmx::dpas<8, BR, float, float, bf16, bf16>(c1, esimd::block_load<bf16, 256>(vp + 768), r_hi);
    return;
  }
  // Fallback: row-major [24][K] bf16 loaded through L1/L2.
  {
    esimd::simd<bf16, 16 * 32> kt;
#pragma unroll
    for (int j = 0; j < 16; ++j) kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(j) * K + kcol);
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
  {
    esimd::simd<bf16, 16 * 32> kt(bf16(0.f));
#pragma unroll
    for (int j = 0; j < 8; ++j) kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(16 + j) * K + kcol);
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

class MhcPackFnVnniK;

// One-time GPU repack of row-major w.fn [24][K] into [K/32][4][256] VNNI DPAS B-tiles.
inline sycl::event pack_fn_vnni(sycl::queue &q, int K, const bf16 *fn, bf16 *fn_vnni) {
  const size_t chunks = static_cast<size_t>(K / kChunk);
  const size_t wg = chunks % 16 == 0 ? 16 : 1;
  return q.parallel_for<MhcPackFnVnniK>(sycl::nd_range<1>(chunks, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t c = it.get_global_id(0);
    const size_t kcol = c * kChunk;
    bf16 *dst = fn_vnni + c * kVnniChunkElems;
    {
      esimd::simd<bf16, 16 * 32> kt;
#pragma unroll
      for (int j = 0; j < 16; ++j) kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(j) * K + kcol);
      esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
      esimd::simd<uint32_t, 128> bd;
#pragma unroll
      for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
      esimd::block_store<bf16, 256>(dst + 0, bd.template bit_cast_view<bf16>().read());
#pragma unroll
      for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
      esimd::block_store<bf16, 256>(dst + 256, bd.template bit_cast_view<bf16>().read());
    }
    {
      esimd::simd<bf16, 16 * 32> kt(bf16(0.f));
#pragma unroll
      for (int j = 0; j < 8; ++j) kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn + static_cast<size_t>(16 + j) * K + kcol);
      esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
      esimd::simd<uint32_t, 128> bd;
#pragma unroll
      for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
      esimd::block_store<bf16, 256>(dst + 512, bd.template bit_cast_view<bf16>().read());
#pragma unroll
      for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
      esimd::block_store<bf16, 256>(dst + 768, bd.template bit_cast_view<bf16>().read());
    }
  });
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

template <bool NORM, bool POST, bool CACHE, int BR, int WG, bool VNNI>
class MhcPreFusedEsimdK;
template <bool NORM, bool POST, int BR>
class MhcPreLagMpkSmallK;
template <bool NORM, bool POST, typename Src>
class MhcPreLagMpkMidK;
template <bool NORM, bool POST, int WG>
class MhcPreLagSinglePassK;
template <bool POST, int BR, int WG, bool VNNI>
class MhcPreP1EsimdK;
template <bool POST, int BR, int WG, bool VNNI>
class MhcPreP1PrefillEsimdK;
template <bool POST, int BR, bool VNNI>
class MhcPreP1PrefillKc8EsimdK;
template <bool NORM, bool CACHE, int WG2>
class MhcPreP23EsimdK;
class MhcPostEsimdK;
template <bool NORM, bool CACHE, int WG2>
class MhcCollapseEsimdK;

// 1-launch 32-WG cooperative MPK kernel for DeepSeek-V4.1 (lag_pre=true, H=5120, R=1..8):
// Every WG keeps its own 160 columns of res_new in SLM, computes block input mix + ss_x directly
// with zero L2/VRAM res re-reads, keeps kept[] in 2-4 GRFs across a single L2 cooperative barrier,
// parallelizes Sinkhorn across `live` WGs, and writes normalized x across all 32 Xe2 cores.
template <bool NORM, bool POST, int BR>
sycl::event pre_esimd_lag_mpk_small(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                    const MhcWeights &w, const bf16 *fn_vnni, const MhcScratch &sc, const float *norm_w,
                                    bf16 *x, MhcMix *mix, const MhcMix *prev) {
  static_assert(BR == 1 || BR == 4 || BR == 8, "mhc pre_esimd_lag_mpk_small: BR must be 1, 4, or 8");
  constexpr int WG = kWg5120;  // 20
  constexpr int kQtr = WG / kS;  // 5
  constexpr int kKc = 32;
  constexpr int kOwned = (BR + kS - 1) / kS;  // 1 for BR=1,4; 2 for BR=8 (2-4 GRFs)
  constexpr size_t kRowPartStride = 40 * kNP;  // 1000 floats allocated per row at H=5120
  constexpr size_t kRowSsOff = kKc * kNP;      // 800..831 holds per-WG ss_x[r, kc]
  const int H = s.hidden, K = s.width(), iters = s.sinkhorn;
  const int live = rows < BR ? rows : BR;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr uint32_t kSlmWorkBytes = static_cast<uint32_t>(WG * BR * 32 * sizeof(float));
  constexpr uint32_t kSlmPostHalf = static_cast<uint32_t>(BR * WG * kChunk * sizeof(bf16));
  static_assert(kSlmPostHalf * 2u == kSlmWorkBytes, "mhc pre_esimd_lag_mpk_small: double-buffered SLM layout");
  constexpr uint32_t kSlmRnewBase = POST ? kSlmPostHalf : 0u;
  constexpr uint32_t kSlmPrevPre = kSlmWorkBytes;    // BR * 4 floats (<= 128 B)
  constexpr uint32_t kSlmSsRow = kSlmPrevPre + 128u; // BR * 5 floats (<= 160 B, 256 B reserved)
  constexpr uint32_t kSlmFlag = kSlmSsRow + 256u;    // 64 B
  constexpr uint32_t kSlmTotal = kSlmFlag + 64u;

  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreLagMpkSmallK<NORM, POST, BR>>(
        sycl::nd_range<1>(static_cast<size_t>(kKc) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          // Snapshot prev[r].pre before Phase 2A writes mix[r] (safe when prev == mix).
          if (lid < live) {
            esimd::simd<float, 4> pv(0.f);
            if (prev) {
#pragma unroll
              for (int i = 0; i < kS; ++i) pv[i] = prev[lid].pre[i];
            } else {
              pv[0] = 1.f;
            }
            esimd::slm_block_store<float, 4>(kSlmPrevPre + static_cast<uint32_t>(lid * 16), pv);
          }

          esimd::simd<bf16, BR * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
          esimd::simd<float, BR> ss(0.f);
          if constexpr (POST) {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
            }
            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              const esimd::simd<float, kChunk> bv =
                  esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(rb) * H + h0);
              const MhcMix &m = mix[rb];
              const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                    a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                    a3 * m.comb[st * kS + 3];
              esimd::simd<bf16, kChunk> rb_v = va;
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
              esimd::slm_block_store<bf16, kChunk>(
                  kSlmPostHalf + static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
            esimd::barrier();
          } else {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              esimd::simd<bf16, kChunk> rb_v =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
            esimd::barrier();
          }

          // Compute lagged block input directly from SLM res_new across all 32 WGs (0 global res re-read).
          [[maybe_unused]] esimd::simd<float, kChunk> kept[kOwned];
#pragma unroll
          for (int k = 0; k < kOwned; ++k) {
            const int rb = k * kS + st;
            if (rb < live) {
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(rb * 16));
              const uint32_t sbase = kSlmRnewBase + static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> mv = pv[0] * v0 + pv[1] * v1 + pv[2] * v2 + pv[3] * v3;
              if constexpr (NORM) {
                kept[k] = mv;
                esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>((rb * kQtr + qtr) * 4),
                                               esimd::reduce<float>(mv * mv, std::plus<>()));
              } else {
                esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(rb) * H + h0, esimd::simd<bf16, kChunk>(mv));
              }
            }
          }

          esimd::simd<float, BR * 16> c0(0.f), c1(0.f);
          dpas_fn_dots<BR, true>(fn_vnni, K, kcol, r_lo, r_hi, c0, c1);

          esimd::barrier();
          for (int rb = 0; rb < live; ++rb) {
            esimd::simd<float, 32> my(0.f);
            my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
            my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
            my[kMhcMixes] = ss[rb];
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
          }
          esimd::barrier();

          if (lid < live) {
            esimd::simd<float, 32> sum =
                esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
            for (int i = 1; i < WG; ++i)
              sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
            const size_t rpart = static_cast<size_t>(lid) * kRowPartStride;
            store_part25(part + rpart + static_cast<size_t>(kc) * kNP, sum, kPubPart);
            if constexpr (NORM) {
              float ss_r = 0.f;
#pragma unroll
              for (int q_i = 0; q_i < kQtr; ++q_i)
                ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>((lid * kQtr + q_i) * 4));
              esimd::block_store<float, 1>(part + rpart + kRowSsOff + kc, esimd::simd<float, 1>(ss_r), kPubPart);
            }
          }

          coop_arrive_wait(lid, static_cast<uint32_t>(kKc), count, kSlmFlag);

          // Phase 2A: parallel Sinkhorn across WGs 0..live-1.
          if (kc < live) {
            const size_t rpart = static_cast<size_t>(kc) * kRowPartStride;
            if (lid < kWg) {
              const esimd::simd<float, 32> p0 = load_part25(part + rpart + static_cast<size_t>(2 * lid) * kNP, kRdPart);
              const esimd::simd<float, 32> p1 = load_part25(part + rpart + static_cast<size_t>(2 * lid + 1) * kNP, kRdPart);
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), p0 + p1);
            }
            esimd::barrier();
            if (lid == 0) {
              esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
#pragma unroll
              for (int i = 1; i < kWg; ++i)
                co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
              (void)finish_mix_row(co, K, iters, false, eps, neps, base, scale, mix, nullptr, kc);
            }
          }

          // Phase 2B: all 32 WGs normalize and store x directly from kept[] registers.
          if constexpr (NORM) {
            if (lid < live) {
              const esimd::simd<float, kKc> sv =
                  esimd::block_load<float, kKc>(part + static_cast<size_t>(lid) * kRowPartStride + kRowSsOff, kRdPart);
              const float ss_tot = esimd::reduce<float>(sv, std::plus<>());
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(lid * 4), xr);
            }
            esimd::barrier();
            const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
#pragma unroll
            for (int k = 0; k < kOwned; ++k) {
              const int rb = k * kS + st;
              if (rb < live) {
                const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(rb * 4));
                esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(rb) * H + h0,
                                                 esimd::simd<bf16, kChunk>((kept[k] * xr) * nw));
              }
            }
          }

          coop_depart_reset(lid, static_cast<uint32_t>(kKc), count);
        });
  });
}

// 1-launch 32-WG cooperative MPK kernel for DeepSeek-V4.1 (lag_pre=true, H=5120, R=9..64):
// Eliminates the Phase 2+3 launch and PIPE_CONTROL barrier completely. Preloads VNNI fn B-tiles
// once into 32 GRFs across all 8-row sub-blocks; each WG's 160-column res slice stays hot inside
// that Xe2 core's 256 KiB L1 cache (20-80 KiB/core) for Phase 2B RMSNorm across all 32 Xe2 cores.
// Src: BlockInMemory reads `block`, which an earlier launch wrote. Another source (hop3::CeBlockSource) brings the block
// itself: wait() once per work-group, then take() once per 32-column chunk. The additions and their order stay the same.
struct BlockInMemory {};
template <bool NORM, bool POST, typename Src = BlockInMemory>
sycl::event pre_esimd_lag_mpk_mid(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                  const MhcWeights &w, const bf16 *fn_vnni, const MhcScratch &sc, const float *norm_w,
                                  bf16 *x, MhcMix *mix, const MhcMix *prev, const Src &src = {}) {
  constexpr bool kTakes = !std::is_same_v<Src, BlockInMemory>;
  static_assert(POST || !kTakes, "mhc pre_esimd_lag_mpk_mid: only the post step reads a block");
  constexpr int WG = kWg5120;  // 20
  constexpr int kQtr = WG / kS;  // 5
  constexpr int kKc = 32;
  constexpr int kSub = 8;
  constexpr int kMaxRows = 64;
  constexpr size_t kRowPartStride = 40 * kNP;
  constexpr size_t kRowSsOff = kKc * kNP;
  const int H = s.hidden, K = s.width(), iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr uint32_t kSlmWorkBytes = static_cast<uint32_t>(WG * kSub * 32 * sizeof(float));  // 20,480 B
  constexpr uint32_t kSlmPostHalf = static_cast<uint32_t>(kSub * WG * kChunk * sizeof(bf16)); // 10,240 B
  static_assert(kSlmPostHalf * 2u == kSlmWorkBytes, "mhc pre_esimd_lag_mpk_mid: double-buffered SLM layout");
  constexpr uint32_t kSlmRnewBase = POST ? kSlmPostHalf : 0u;
  // The partial sums have their own region, disjoint from the res slices. Thus each 8-row sub-block needs no barrier
  // before the partial stores and none before the next res stores (POST: 5 -> 3 barriers, no POST: 4 -> 2).
  constexpr uint32_t kSlmSums = kSlmWorkBytes;                                                // 20,480 B
  constexpr uint32_t kSlmPrevPre = kSlmSums + kSlmWorkBytes;                                  // 64 * 16 = 1,024 B
  constexpr uint32_t kSlmSsRow = kSlmPrevPre + static_cast<uint32_t>(kMaxRows * 16);         // 8 * 5 * 4 = 160 B (256 B)
  constexpr uint32_t kSlmFlag = kSlmSsRow + 256u;                                             // 64 B
  constexpr uint32_t kSlmBlock = kSlmFlag + 64u;                                              // kTakes: 8 * 5 * 64 = 2,560 B
  constexpr uint32_t kSlmTotal =
      kSlmBlock + (kTakes ? static_cast<uint32_t>(kSub * kQtr * kChunk * sizeof(bf16)) : 0u);  // 42,304 B, kTakes: 44,864 B

  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreLagMpkMidK<NORM, POST, Src>>(
        sycl::nd_range<1>(static_cast<size_t>(kKc) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          // Snapshot prev[0..rows-1].pre into SLM before Phase 2A writes mix[] (safe when prev == mix).
          for (int r = lid; r < rows; r += WG) {
            esimd::simd<float, 4> pv(0.f);
            if (prev) {
              pv = esimd::block_load<float, 4>(prev[r].pre);
            } else {
              pv[0] = 1.f;
            }
            esimd::slm_block_store<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r * 16), pv);
          }

          // Preload all 4 VNNI DPAS B-tiles once into 32 GRFs and reuse across all sub-blocks.
          const bf16 *vp = fn_vnni + (kcol / kChunk) * kVnniChunkElems;
          const esimd::simd<bf16, 256> bk00 = esimd::block_load<bf16, 256>(vp + 0);
          const esimd::simd<bf16, 256> bk01 = esimd::block_load<bf16, 256>(vp + 256);
          const esimd::simd<bf16, 256> bk10 = esimd::block_load<bf16, 256>(vp + 512);
          const esimd::simd<bf16, 256> bk11 = esimd::block_load<bf16, 256>(vp + 768);
          if constexpr (kTakes) {
            if (lid == 0) esimd::slm_scalar_store<uint32_t>(kSlmFlag, src.wait() ? 1u : 0u);
          }
          esimd::barrier();
          if constexpr (kTakes) {
            if (esimd::slm_scalar_load<uint32_t>(kSlmFlag) == 0u) return;
          }

#pragma unroll 1
          for (int rs = 0; rs < rows; rs += kSub) {
            const int live = rows - rs < kSub ? rows - rs : kSub;

            esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
            esimd::simd<float, kSub> ss(0.f);
            if constexpr (POST) {
              if constexpr (kTakes) {
                if (st == 0) {  // one thread loads the chunk for the four streams
                  for (int rb = 0; rb < live; ++rb)
                    esimd::slm_block_store<bf16, kChunk>(
                        kSlmBlock + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk * sizeof(bf16)), src.take(rs + rb, h0));
                }
              }
              for (int rb = 0; rb < live; ++rb) {
                const size_t rbase = static_cast<size_t>(rs + rb) * K;
                const esimd::simd<bf16, kChunk> rold =
                    esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
                esimd::slm_block_store<bf16, kChunk>(
                    static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
              }
              esimd::barrier();
              for (int rb = 0; rb < live; ++rb) {
                const int row = rs + rb;
                const size_t rbase = static_cast<size_t>(row) * K;
                esimd::simd<bf16, kChunk> bo;
                if constexpr (kTakes)
                  bo = esimd::slm_block_load<bf16, kChunk>(
                      kSlmBlock + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk * sizeof(bf16)));
                else
                  bo = esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
                const esimd::simd<float, kChunk> bv = bo;
                const float mp = mix[row].post[st];
                const esimd::simd<float, 4> mc = esimd::block_load<float, 4>(mix[row].comb + st * kS);
                const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> va = bv * mp + a0 * static_cast<float>(mc[0]) +
                                                      a1 * static_cast<float>(mc[1]) + a2 * static_cast<float>(mc[2]) +
                                                      a3 * static_cast<float>(mc[3]);
                esimd::simd<bf16, kChunk> rb_v = va;
                esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
                esimd::slm_block_store<bf16, kChunk>(
                    kSlmPostHalf + static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
                r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
                r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
                const esimd::simd<float, kChunk> rf = rb_v;
                ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
              }
              esimd::barrier();
            } else {
              for (int rb = 0; rb < live; ++rb) {
                const size_t rbase = static_cast<size_t>(rs + rb) * K;
                esimd::simd<bf16, kChunk> rb_v =
                    esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
                esimd::slm_block_store<bf16, kChunk>(
                    static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
                r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
                r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
                const esimd::simd<float, kChunk> rf = rb_v;
                ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
              }
              esimd::barrier();
            }

            // Compute lagged mix (or ss_x for NORM) directly from SLM res_new.
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int rb = k * kS + st;
              if (rb < live) {
                const int row = rs + rb;
                const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(row * 16));
                const uint32_t sbase = kSlmRnewBase + static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> mv = pv[0] * v0 + pv[1] * v1 + pv[2] * v2 + pv[3] * v3;
                if constexpr (NORM) {
                  esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>((rb * kQtr + qtr) * 4),
                                                 esimd::reduce<float>(mv * mv, std::plus<>()));
                } else {
                  esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(row) * H + h0, esimd::simd<bf16, kChunk>(mv));
                }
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
              esimd::slm_block_store<float, 32>(kSlmSums + static_cast<uint32_t>((lid * kSub + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(kSlmSums + static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < WG; ++i)
                sum += esimd::slm_block_load<float, 32>(kSlmSums + static_cast<uint32_t>((i * kSub + lid) * 32 * sizeof(float)));
              const size_t rpart = static_cast<size_t>(rs + lid) * kRowPartStride;
              store_part25(part + rpart + static_cast<size_t>(kc) * kNP, sum, kPubPart);
              if constexpr (NORM) {
                float ss_r = 0.f;
#pragma unroll
                for (int q_i = 0; q_i < kQtr; ++q_i)
                  ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>((lid * kQtr + q_i) * 4));
                esimd::block_store<float, 1>(part + rpart + kRowSsOff + kc, esimd::simd<float, 1>(ss_r), kPubPart);
              }
            }
          }

          if constexpr (kTakes) {  // bounded: a group whose take timed out does not arrive
            if (!coop_arrive_wait(lid, static_cast<uint32_t>(kKc), count, kSlmFlag, src.wait_cycles)) {
              if (lid == 0) src.error[0] = 1u;
              return;
            }
          } else {
            coop_arrive_wait(lid, static_cast<uint32_t>(kKc), count, kSlmFlag);
          }

          // Phase 2A: parallel Sinkhorn across all 32 WGs.
          for (int r = kc; r < rows; r += kKc) {
            const size_t rpart = static_cast<size_t>(r) * kRowPartStride;
            if (lid < kWg) {
              const esimd::simd<float, 32> p0 = load_part25(part + rpart + static_cast<size_t>(2 * lid) * kNP, kRdPart);
              const esimd::simd<float, 32> p1 = load_part25(part + rpart + static_cast<size_t>(2 * lid + 1) * kNP, kRdPart);
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), p0 + p1);
            }
            esimd::barrier();
            if (lid == 0) {
              esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
#pragma unroll
              for (int i = 1; i < kWg; ++i)
                co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
              (void)finish_mix_row(co, K, iters, false, eps, neps, base, scale, mix, nullptr, r);
            }
            if (r + kKc < rows) esimd::barrier();
          }

          // Phase 2B: all 32 WGs write normalized x in parallel from L1-resident res slices.
          if constexpr (NORM) {
            for (int r = lid; r < rows; r += WG) {
              const esimd::simd<float, kKc> sv =
                  esimd::block_load<float, kKc>(part + static_cast<size_t>(r) * kRowPartStride + kRowSsOff, kRdPart);
              const float ss_tot = esimd::reduce<float>(sv, std::plus<>());
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(r * 4), xr);
            }
            esimd::barrier();
            const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
            for (int r = st; r < rows; r += kS) {
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r * 16));
              const size_t rbase = static_cast<size_t>(r) * K + h0;
              const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase);
              const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
              const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H);
              const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H);
              const esimd::simd<float, kChunk> mv = pv[0] * v0 + pv[1] * v1 + pv[2] * v2 + pv[3] * v3;
              const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(r * 4));
              esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(r) * H + h0,
                                               esimd::simd<bf16, kChunk>((mv * xr) * nw));
            }
          }

          coop_depart_reset(lid, static_cast<uint32_t>(kKc), count);
        });
  });
}

// Fused single-launch kernel for R=1..8 (BR in {1, 4, 8}):
// KC=32 at H=5120 (WG=20, 640 threads = 1 WG/core, 0 tail waves) and H=4096 (WG=16, 512 threads = 1 WG/core).
// Eliminates the second launch and Phase 2+3 WG starvation at R=2..8, with parallel per-row Sinkhorn in the final WG.
template <bool NORM, bool POST, bool CACHE, int BR, int WG, bool VNNI>
sycl::event pre_esimd_fused(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcWeights &w,
                            const bf16 *fn_src, const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix,
                            const MhcMix *prev) {
  static_assert(BR == 1 || BR == 4 || BR == 8, "mhc pre_esimd_fused: BR must be 1, 4, or 8");
  static_assert(WG == kWg || WG == kWg5120, "mhc pre_esimd_fused: WG must be 16 or 20");
  constexpr int kQtr = WG / kS;
  constexpr int kMaxC = (WG == kWg5120) ? 8 : kMaxCachedChunks;
  const int H = s.hidden, K = s.width(), KC = H / (kQtr * kChunk), iters = s.sinkhorn;
  const int nchunks = H / (WG * kChunk);
  const int live = rows < BR ? rows : BR;
  const bool lag = s.lag_pre;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr uint32_t kSlmPostBytes = POST ? static_cast<uint32_t>(BR * WG * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDotsBytes = static_cast<uint32_t>(WG * BR * 32 * sizeof(float));
  constexpr uint32_t kSlmWorkBytes = kSlmPostBytes > kSlmDotsBytes ? kSlmPostBytes : kSlmDotsBytes;
  constexpr uint32_t kSlmPre = kSlmWorkBytes;    // BR * 4 floats (<= 128 B)
  constexpr uint32_t kSlmFlag = kSlmPre + 128u;  // 64 B (last_group flag)
  constexpr uint32_t kSlmTotal = kSlmFlag + 64u;

  constexpr auto kPubL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<16>};
  constexpr auto kRdL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreFusedEsimdK<NORM, POST, CACHE, BR, WG, VNNI>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          esimd::simd<bf16, BR * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
          esimd::simd<float, BR> ss(0.f);
          if constexpr (POST) {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
            }
            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              const esimd::simd<float, kChunk> bv =
                  esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(rb) * H + h0);
              const MhcMix &m = mix[rb];
              const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                    a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                    a3 * m.comb[st * kS + 3];
              esimd::simd<bf16, kChunk> rb_v = va;
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v, kPubL2);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
          } else {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              esimd::simd<bf16, kChunk> rb_v =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
          }

          esimd::simd<float, BR * 16> c0(0.f), c1(0.f);
          dpas_fn_dots<BR, VNNI>(fn_src, K, kcol, r_lo, r_hi, c0, c1);

          if constexpr (POST) esimd::barrier();
          for (int rb = 0; rb < live; ++rb) {
            esimd::simd<float, 32> my(0.f);
            my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
            my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
            my[kMhcMixes] = ss[rb];
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
          }
          esimd::barrier();

          if (lid < live) {
            esimd::simd<float, 32> sum =
                esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
            for (int i = 1; i < WG; ++i)
              sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
            store_part25(part + (static_cast<size_t>(lid) * KC + kc) * kNP, sum, kPubPart);
          }

          if (!i2dev::last_group(lid, KC, count, kSlmFlag)) return;

          if constexpr (BR == 1) {
            const int red_lanes = KC < kWg ? KC : kWg;
            if (lid < red_lanes) {
              const int kc0 = lid * KC / red_lanes, kc1 = (lid + 1) * KC / red_lanes;
              esimd::simd<float, 32> psum(0.f);
              for (int i = kc0; i < kc1; ++i) psum += load_part25(part + static_cast<size_t>(i) * kNP, kRdPart);
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
            }
            esimd::barrier();
            if (lid == 0) {
              esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
              for (int i = 1; i < red_lanes; ++i)
                co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
              const esimd::simd<float, 4> pre_use = finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, 0);
              esimd::slm_block_store<float, 4>(kSlmPre, pre_use);
            }
          } else {
            if (lid < live) {
              esimd::simd<float, 32> co(0.f);
              for (int i = 0; i < KC; ++i)
                co += load_part25(part + (static_cast<size_t>(lid) * KC + i) * kNP, kRdPart);
              const esimd::simd<float, 4> pre_use = finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, lid);
              esimd::slm_block_store<float, 4>(kSlmPre + static_cast<uint32_t>(lid * 4 * sizeof(float)), pre_use);
            }
          }
          esimd::barrier();

#pragma unroll 1
          for (int r = 0; r < live; ++r) {
            if (r > 0) esimd::barrier();
            const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPre + static_cast<uint32_t>(r * 4 * sizeof(float)));
            const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
            const size_t rbase = static_cast<size_t>(r) * K;
            bf16 *xo = x + static_cast<size_t>(r) * H;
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
              esimd::simd<float, kChunk> kept[kMaxC];
              esimd::simd<float, kChunk> ss_v(0.f);
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                kept[c] = load_mix(off);
                ss_v += kept[c] * kept[c];
              }
              esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
              esimd::barrier();
              const float ss_tot = sum_slm_floats<WG>(0u);
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
                esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
              }
            } else if constexpr (NORM) {
              esimd::simd<float, kChunk> ss_v(0.f);
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                const esimd::simd<float, kChunk> mv = load_mix(off);
                ss_v += mv * mv;
              }
              esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
              esimd::barrier();
              const float ss_tot = sum_slm_floats<WG>(0u);
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                const esimd::simd<float, kChunk> mv = load_mix(off);
                const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
                esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((mv * xr) * nw));
              }
            } else {
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>(load_mix(off)));
              }
            }
          }
        });
  });
}

// Multi-row Phase 1 (R=9..16, or fallback when VNNI cache unavailable): each (row_block, kc) WG processes
// up to BR rows in one pass over fn via 4 DPAS calls with full L1/L2 caching (no STREAM_L2 bypass).
template <bool POST, int BR, int WG, bool VNNI>
sycl::event pre_phase1_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                             const bf16 *fn_src, const MhcScratch &sc, const MhcMix *mix) {
  static_assert(BR >= 2 && BR <= 8, "mhc pre_phase1_esimd: 2 <= BR <= 8");
  static_assert(WG == kWg || WG == kWg5120, "mhc pre_phase1_esimd: WG must be 16 or 20");
  constexpr int kQtr = WG / kS;
  const int H = s.hidden, K = s.width(), KC = H / (kQtr * kChunk);
  const int RG = (rows + BR - 1) / BR;
  float *part = sc.part;

  constexpr uint32_t kSlmPostBytes = POST ? static_cast<uint32_t>(BR * WG * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDotsBytes = static_cast<uint32_t>(WG * BR * 32 * sizeof(float));
  constexpr uint32_t kSlmTotal = kSlmPostBytes > kSlmDotsBytes ? kSlmPostBytes : kSlmDotsBytes;
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP1EsimdK<POST, BR, WG, VNNI>>(
        sycl::nd_range<2>({static_cast<size_t>(RG), static_cast<size_t>(KC) * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int rg = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int r0 = rg * BR;
          const int live = rows - r0 < BR ? rows - r0 : BR;
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;

          esimd::simd<bf16, BR * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
          esimd::simd<float, BR> ss(0.f);
          if constexpr (POST) {
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(r0 + rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
            }
            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              const int row = r0 + rb;
              const size_t rbase = static_cast<size_t>(row) * K;
              const esimd::simd<float, kChunk> bv =
                  esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
              const MhcMix &m = mix[row];
              const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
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
          dpas_fn_dots<BR, VNNI>(fn_src, K, static_cast<size_t>(st) * H + h0, r_lo, r_hi, c0, c1);

          if constexpr (POST) esimd::barrier();
          for (int rb = 0; rb < live; ++rb) {
            esimd::simd<float, 32> my(0.f);
            my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
            my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
            my[kMhcMixes] = ss[rb];
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
          }
          esimd::barrier();

          if (lid < live) {
            esimd::simd<float, 32> sum =
                esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
            for (int i = 1; i < WG; ++i)
              sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
            store_part25(part + (static_cast<size_t>(r0 + lid) * KC + kc) * kNP, sum, kAlign4);
          }
        });
  });
}

// Mid-batch Phase 1 (rows = 17..96, BR=32, KC=32): preloads 4 DPAS B-operands once into 32 GRFs and reuses them
// across 4 sub-blocks of 8 rows (eliminates the R=25..31 >2048 thread-slot wave spill with 32 WGs = 640 threads).
template <bool POST, int BR, int WG, bool VNNI>
sycl::event pre_phase1_prefill_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                     const bf16 *fn_src, const MhcScratch &sc, const MhcMix *mix) {
  static_assert(BR == 32 || BR == 64, "mhc pre_phase1_prefill_esimd: BR must be 32 or 64");
  static_assert(WG == kWg || WG == kWg5120, "mhc pre_phase1_prefill_esimd: WG must be 16 or 20");
  constexpr int kSub = 8;
  constexpr int kQtr = WG / kS;
  const int H = s.hidden, K = s.width(), KC = H / (kQtr * kChunk);
  const int RG = (rows + BR - 1) / BR;
  float *part = sc.part;

  constexpr uint32_t kSlmPostBytes = POST ? static_cast<uint32_t>(kSub * WG * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDotsBytes = static_cast<uint32_t>(WG * kSub * 32 * sizeof(float));
  constexpr uint32_t kSlmTotal = kSlmPostBytes > kSlmDotsBytes ? kSlmPostBytes : kSlmDotsBytes;
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP1PrefillEsimdK<POST, BR, WG, VNNI>>(
        sycl::nd_range<2>({static_cast<size_t>(RG), static_cast<size_t>(KC) * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int rg = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int r0 = rg * BR;
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          esimd::simd<bf16, 256> bk00, bk01, bk10, bk11;
          if constexpr (VNNI) {
            const bf16 *vp = fn_src + (kcol / kChunk) * kVnniChunkElems;
            bk00 = esimd::block_load<bf16, 256>(vp + 0);
            bk01 = esimd::block_load<bf16, 256>(vp + 256);
            bk10 = esimd::block_load<bf16, 256>(vp + 512);
            bk11 = esimd::block_load<bf16, 256>(vp + 768);
          } else {
            {
              esimd::simd<bf16, 16 * 32> kt;
#pragma unroll
              for (int j = 0; j < 16; ++j)
                kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn_src + static_cast<size_t>(j) * K + kcol);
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
                kt.template select<32, 1>(j * 32) = esimd::block_load<bf16, 32>(fn_src + static_cast<size_t>(16 + j) * K + kcol);
              esimd::simd<uint32_t, 16 * 16> kd = kt.template bit_cast_view<uint32_t>();
              esimd::simd<uint32_t, 128> bd;
#pragma unroll
              for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(p);
              bk10 = bd.template bit_cast_view<bf16>();
#pragma unroll
              for (int p = 0; p < 8; ++p) bd.template select<16, 1>(p * 16) = kd.template select<16, 16>(8 + p);
              bk11 = bd.template bit_cast_view<bf16>();
            }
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
                    static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
              }
              esimd::barrier();
              for (int rb = 0; rb < live; ++rb) {
                const int row = rs + rb;
                const size_t rbase = static_cast<size_t>(row) * K;
                const esimd::simd<float, kChunk> bv =
                    esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0);
                const MhcMix &m = mix[row];
                const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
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

            if constexpr (POST) esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kSub + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < WG; ++i)
                sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * kSub + lid) * 32 * sizeof(float)));
              store_part25(part + (static_cast<size_t>(rs + lid) * KC + kc) * kNP, sum, kAlign4);
            }
          }
        });
  });
}

// Prefill Phase 1 with KC=8 (rows >= 97, mhc_kchunks(s) % 8 == 0):
// Each WG loops over kSteps = mhc_kchunks(s) / 8 slices (5 at H=5120, 4 at H=4096) in one pass per 8-row sub-block,
// shrinking sc.part traffic 5x and keeping each WG's 160 KiB VNNI fn slice resident in L1/L2 (~43 GRFs peak, 0 spills).
template <bool POST, int BR, bool VNNI>
sycl::event pre_phase1_prefill_kc8_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                         const bf16 *fn_src, const MhcScratch &sc, const MhcMix *mix) {
  static_assert(BR == 32 || BR == 64, "mhc pre_phase1_prefill_kc8_esimd: BR must be 32 or 64");
  constexpr int kSub = 8;
  constexpr int kKc = 8;
  const int H = s.hidden, K = s.width();
  const int kSteps = mhc_kchunks(s) / kKc;
  const int RG = (rows + BR - 1) / BR;
  float *part = sc.part;

  constexpr uint32_t kSlmPostBytes = POST ? static_cast<uint32_t>(kSub * kWg * kChunk * sizeof(bf16)) : 0u;
  constexpr uint32_t kSlmDotsBytes = static_cast<uint32_t>(kWg * kSub * 32 * sizeof(float));
  constexpr uint32_t kSlmTotal = kSlmPostBytes > kSlmDotsBytes ? kSlmPostBytes : kSlmDotsBytes;
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreP1PrefillKc8EsimdK<POST, BR, VNNI>>(
        sycl::nd_range<2>({static_cast<size_t>(RG), static_cast<size_t>(kKc) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int rg = static_cast<int>(it.get_group(0));
          const int kc = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          const int r0 = rg * BR;
          const int st = lid >> 2, qtr = lid & 3;

#pragma unroll 1
          for (int sb = 0; sb < BR / kSub; ++sb) {
            const int rs = r0 + sb * kSub;
            if (rs >= rows) break;
            if (sb > 0) esimd::barrier();
            const int live = rows - rs < kSub ? rows - rs : kSub;

            esimd::simd<float, kSub * 16> c0(0.f), c1(0.f);
            esimd::simd<float, kSub> ss(0.f);

#pragma unroll 1
            for (int ks = 0; ks < kSteps; ++ks) {
              if constexpr (POST) {
                if (ks > 0) esimd::barrier();
              }
              const int h0 = (kc * kSteps + ks) * 128 + qtr * kChunk;
              const size_t kcol = static_cast<size_t>(st) * H + h0;
              esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));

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
                  ss[rb] += esimd::reduce<float>(rf * rf, std::plus<>());
                }
              } else {
                for (int rb = 0; rb < live; ++rb) {
                  const size_t rbase = static_cast<size_t>(rs + rb) * K;
                  esimd::simd<bf16, kChunk> rb_v =
                      esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
                  r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
                  r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
                  const esimd::simd<float, kChunk> rf = rb_v;
                  ss[rb] += esimd::reduce<float>(rf * rf, std::plus<>());
                }
              }
              dpas_fn_dots<kSub, VNNI>(fn_src, K, kcol, r_lo, r_hi, c0, c1);
            }

            if constexpr (POST) esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kSub + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < kWg; ++i)
                sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * kSub + lid) * 32 * sizeof(float)));
              store_part25(part + (static_cast<size_t>(rs + lid) * kKc + kc) * kNP, sum, kAlign4);
            }
          }
        });
  });
}

// Multi-row Phase 2+3 (rows >= 9, or fallback): reduces KC partials per row, runs Sinkhorn & writes mix[row],
// and executes register-cached RMSNorm over res with full L1/L2 caching.
template <bool NORM, bool CACHE, int WG2>
sycl::event pre_phase23_esimd(sycl::queue &q, const MhcShape &s, int rows, int KC, const bf16 *res, const MhcWeights &w,
                              const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const int H = s.hidden, K = s.width(), iters = s.sinkhorn;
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
          const int red_lanes = KC < kWg ? KC : kWg;

          if (lid < red_lanes) {
            const int kc0 = lid * KC / red_lanes, kc1 = (lid + 1) * KC / red_lanes;
            esimd::simd<float, 32> psum(0.f);
            for (int i = kc0; i < kc1; ++i)
              psum += load_part25(part + (static_cast<size_t>(row) * KC + i) * kNP, kAlign4);
            esimd::slm_block_store<float, 32>(kSlmDots + static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
          }
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(kSlmDots);
            for (int i = 1; i < red_lanes; ++i)
              co += esimd::slm_block_load<float, 32>(kSlmDots + static_cast<uint32_t>(i * 32 * sizeof(float)));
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
            const float ss = sum_slm_floats<WG2>(kSlmSs);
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
            const float ss = sum_slm_floats<WG2>(kSlmSs);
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

template <bool POST, int WG>
inline constexpr uint32_t single_pass_slm_bytes() {
  constexpr uint32_t kBr = 4u;
  constexpr uint32_t kWork = POST ? static_cast<uint32_t>(WG) * kBr * 128u * sizeof(bf16)
                                  : static_cast<uint32_t>(WG) * kBr * 32u * sizeof(float);
  return kWork + 448u;
}

// Single-pass 4-row x 128-col/thread mHC post+pre ESIMD body (WG=40 for H=5120, WG=32 for H=4096):
// Each thread lid owns one 128-bf16 stripe (4 x 32-element chunks), matching Wire AG stripes 1:1.
// When LAG=true, computes kept = prev.pre . res_new in registers in the same pass as res update and VNNI fn DPAS,
// eliminating the 4x residual stream re-read, sc.part traffic, and Phase 2+3 launch (<= 68 vector GRFs, 0 spills).
template <bool POST, bool NORM, bool LAG, int WG, typename FetchBv128>
inline void single_pass_row_block(const MhcShape &s, int r0, int live, int lid, bf16 *res, const bf16 *fn_vnni,
                                  const float *base, const float *scale, const float *norm_w, bf16 *x, MhcMix *mix,
                                  const MhcMix *prev, FetchBv128 &&fetch_bv128) SYCL_ESIMD_FUNCTION {
  static_assert(WG == kWgPipe4096 || WG == kWgPipe5120, "mhc single_pass_row_block: WG must be 32 or 40");
  constexpr int kBr = 4;
  constexpr uint32_t kWork = POST ? static_cast<uint32_t>(WG) * kBr * 128u * sizeof(bf16)
                                  : static_cast<uint32_t>(WG) * kBr * 32u * sizeof(float);
  constexpr uint32_t kSlmMixPre = kWork;                                // 4 * 16 = 64 B
  [[maybe_unused]] constexpr uint32_t kSlmMixPost = kSlmMixPre + 64u;   // 4 * 16 = 64 B
  [[maybe_unused]] constexpr uint32_t kSlmMixComb = kSlmMixPost + 64u;  // 4 * 64 = 256 B
  [[maybe_unused]] constexpr uint32_t kSlmXr = kSlmMixComb + 256u;      // 64 B
  const int H = s.hidden, K = s.width(), iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const int col128 = lid * 128;
  if constexpr (!POST) (void)fetch_bv128;
  if constexpr (!LAG) (void)prev;
  if constexpr (!NORM) (void)norm_w;

  // Snapshot prev[row].pre and mix[row].{post, comb} into SLM before any thread writes mix[row] (safe when prev == mix).
  if (lid < live) {
    const int row = r0 + lid;
    if constexpr (LAG) {
      esimd::simd<float, 4> pv(0.f);
      if (prev) {
        pv = esimd::block_load<float, 4>(prev[row].pre);
      } else {
        pv[0] = 1.f;
      }
      esimd::slm_block_store<float, 4>(kSlmMixPre + static_cast<uint32_t>(lid * 16), pv);
    }
    if constexpr (POST) {
      const esimd::simd<float, 4> post_v = esimd::block_load<float, 4>(mix[row].post);
      const esimd::simd<float, 16> comb_v = esimd::block_load<float, 16>(mix[row].comb);
      esimd::slm_block_store<float, 4>(kSlmMixPost + static_cast<uint32_t>(lid * 16), post_v);
      esimd::slm_block_store<float, 16>(kSlmMixComb + static_cast<uint32_t>(lid * 64), comb_v);
    }
  }
  if constexpr (POST) {
    for (int rb = 0; rb < live; ++rb) {
      const esimd::simd<bf16, 128> bv128 = fetch_bv128(rb, r0 + rb, col128);
      esimd::slm_block_store<bf16, 128>(static_cast<uint32_t>((lid * kBr + rb) * 128 * sizeof(bf16)), bv128);
    }
  }
  esimd::barrier();

  esimd::simd<float, kBr * 16> c0(0.f), c1(0.f);
  esimd::simd<float, kBr> ss_res(0.f);
  [[maybe_unused]] esimd::simd<float, kBr> ss_x(0.f);
  [[maybe_unused]] esimd::simd<float, (LAG && NORM) ? kChunk : 1> kept[(LAG && NORM) ? (kBr * 4) : 1];

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int off = col128 + c * kChunk;
    esimd::simd<bf16, kBr * 16> s_lo[kS], s_hi[kS];
#pragma unroll
    for (int st = 0; st < kS; ++st) {
      s_lo[st] = bf16(0.f);
      s_hi[st] = bf16(0.f);
    }
#pragma unroll
    for (int rb = 0; rb < kBr; ++rb) {
      if (rb < live) {
        const int row = r0 + rb;
        const size_t rbase = static_cast<size_t>(row) * K + off;
        [[maybe_unused]] esimd::simd<float, kChunk> mv(0.f);
        [[maybe_unused]] esimd::simd<float, 4> pv(0.f);
        if constexpr (LAG) pv = esimd::slm_block_load<float, 4>(kSlmMixPre + static_cast<uint32_t>(rb * 16));
        float ss_r = 0.f;
        if constexpr (POST) {
          const esimd::simd<float, kChunk> bv =
              esimd::slm_block_load<bf16, kChunk>(static_cast<uint32_t>(((lid * kBr + rb) * 4 + c) * kChunk * sizeof(bf16)));
          const esimd::simd<float, 4> post_v = esimd::slm_block_load<float, 4>(kSlmMixPost + static_cast<uint32_t>(rb * 16));
          const esimd::simd<float, 16> comb_v = esimd::slm_block_load<float, 16>(kSlmMixComb + static_cast<uint32_t>(rb * 64));
          const esimd::simd<float, kChunk> a0 = esimd::block_load<bf16, kChunk>(res + rbase);
          const esimd::simd<float, kChunk> a1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
          const esimd::simd<float, kChunk> a2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H);
          const esimd::simd<float, kChunk> a3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H);
#pragma unroll
          for (int st = 0; st < kS; ++st) {
            const esimd::simd<float, kChunk> va = bv * post_v[st] + a0 * comb_v[st * kS + 0] +
                                                  a1 * comb_v[st * kS + 1] + a2 * comb_v[st * kS + 2] +
                                                  a3 * comb_v[st * kS + 3];
            esimd::simd<bf16, kChunk> rb_v = va;
            esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H, rb_v);
            s_lo[st].template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
            s_hi[st].template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
            const esimd::simd<float, kChunk> rf = rb_v;
            ss_r += esimd::reduce<float>(rf * rf, std::plus<>());
            if constexpr (LAG) {
              if (st == 0) mv = static_cast<float>(pv[0]) * rf;
              else mv += static_cast<float>(pv[st]) * rf;
            }
          }
        } else {
#pragma unroll
          for (int st = 0; st < kS; ++st) {
            esimd::simd<bf16, kChunk> rb_v = esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H);
            s_lo[st].template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
            s_hi[st].template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
            const esimd::simd<float, kChunk> rf = rb_v;
            ss_r += esimd::reduce<float>(rf * rf, std::plus<>());
            if constexpr (LAG) {
              if (st == 0) mv = static_cast<float>(pv[0]) * rf;
              else mv += static_cast<float>(pv[st]) * rf;
            }
          }
        }
        ss_res[rb] += ss_r;
        if constexpr (LAG) {
          if constexpr (NORM) {
            kept[rb * 4 + c] = mv;
            ss_x[rb] += esimd::reduce<float>(mv * mv, std::plus<>());
          } else {
            esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(row) * H + off, esimd::simd<bf16, kChunk>(mv));
          }
        }
      }
    }
#pragma unroll
    for (int st = 0; st < kS; ++st) {
      dpas_fn_dots<kBr, true>(fn_vnni, K, static_cast<size_t>(st) * H + off, s_lo[st], s_hi[st], c0, c1);
    }
  }

  if constexpr (POST) esimd::barrier();
#pragma unroll
  for (int rb = 0; rb < kBr; ++rb) {
    if (rb < live) {
      esimd::simd<float, 32> my(0.f);
      my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
      my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
      my[kMhcMixes] = ss_res[rb];
      if constexpr (LAG && NORM) my[kMhcMixes + 1] = ss_x[rb];
      esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kBr + rb) * 32 * sizeof(float)), my);
    }
  }
  esimd::barrier();

  if (lid < live) {
    esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll 4
    for (int i = 1; i < WG; ++i)
      co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * kBr + lid) * 32 * sizeof(float)));
    [[maybe_unused]] const esimd::simd<float, 4> pre_use =
        finish_mix_row(co, K, iters, false, eps, neps, base, scale, mix, nullptr, r0 + lid);
    if constexpr (LAG && NORM) {
      const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                       esimd::sqrt_ieee(esimd::simd<float, 1>(co[kMhcMixes + 1] / static_cast<float>(H) + neps)))[0];
      esimd::slm_scalar_store<float>(kSlmXr + static_cast<uint32_t>(lid * 4), xr);
    } else if constexpr (!LAG) {
      esimd::slm_block_store<float, 4>(kSlmMixPre + static_cast<uint32_t>(lid * 16), pre_use);
    }
  }

  if constexpr (LAG && NORM) {
    esimd::barrier();
    esimd::simd<float, kBr> xr_v(0.f);
#pragma unroll
    for (int rb = 0; rb < kBr; ++rb)
      if (rb < live) xr_v[rb] = esimd::slm_scalar_load<float>(kSlmXr + static_cast<uint32_t>(rb * 4));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int off = col128 + c * kChunk;
      const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
#pragma unroll
      for (int rb = 0; rb < kBr; ++rb) {
        if (rb < live) {
          esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(r0 + rb) * H + off,
                                           esimd::simd<bf16, kChunk>((kept[rb * 4 + c] * static_cast<float>(xr_v[rb])) * nw));
        }
      }
    }
  } else if constexpr (!LAG) {
    esimd::barrier();
    for (int rb = 0; rb < live; ++rb) {
      if (rb > 0 && NORM) esimd::barrier();
      const int row = r0 + rb;
      const size_t rbase = static_cast<size_t>(row) * K;
      const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmMixPre + static_cast<uint32_t>(rb * 16));
      const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
      if constexpr (NORM) {
        esimd::simd<float, kChunk> tmp[4];
        esimd::simd<float, kChunk> ss_v(0.f);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int off = col128 + c * kChunk;
          const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase + off);
          const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off);
          const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off);
          const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off);
          tmp[c] = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
          ss_v += tmp[c] * tmp[c];
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
        esimd::barrier();
        const float ss_tot = sum_slm_floats<WG>(0u);
        const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                         esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int off = col128 + c * kChunk;
          const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
          esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(row) * H + off,
                                           esimd::simd<bf16, kChunk>((tmp[c] * xr) * nw));
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int off = col128 + c * kChunk;
          const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase + off);
          const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off);
          const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off);
          const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off);
          esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(row) * H + off,
                                           esimd::simd<bf16, kChunk>(p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3));
        }
      }
    }
  }
}

template <bool NORM, bool POST, int WG>
sycl::event pre_esimd_lag_single_pass(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block,
                                      const MhcWeights &w, const bf16 *fn_vnni, const float *norm_w, bf16 *x,
                                      MhcMix *mix, const MhcMix *prev) {
  constexpr int kBr = 4;
  const int H = s.hidden;
  const size_t rg = (static_cast<size_t>(rows) + kBr - 1u) / kBr;
  const float *base = w.base, *scale = w.scale;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MhcPreLagSinglePassK<NORM, POST, WG>>(
        sycl::nd_range<2>({rg, static_cast<size_t>(WG)}, {1, static_cast<size_t>(WG)}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<single_pass_slm_bytes<POST, WG>()>();
          const int r0 = static_cast<int>(it.get_group(0)) * kBr;
          const int live = rows - r0 < kBr ? rows - r0 : kBr;
          const int lid = static_cast<int>(it.get_local_id(1));
          single_pass_row_block<POST, NORM, true, WG>(
              s, r0, live, lid, res, fn_vnni, base, scale, norm_w, x, mix, prev,
              [&](int /*rb*/, int row, int col128) SYCL_ESIMD_FUNCTION {
                return esimd::block_load<bf16, 128>(block + static_cast<size_t>(row) * H + col128);
              });
        });
  });
}

template <bool NORM, bool POST, bool CACHE>
sycl::event pre_esimd(sycl::queue &q, const MhcShape &s, int rows, bf16 *res, const bf16 *block, const MhcWeights &w,
                      const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev,
                      const bf16 *fn_vnni = nullptr) {
  const bool use_vnni = fn_vnni != nullptr;
  const bf16 *fn_src = use_vnni ? fn_vnni : w.fn;
  const bool wg20 = use_vnni && s.hidden == 5120;
  const int kc_full = wg20 ? 32 : mhc_kchunks(s);

  // DeepSeek-V4.1 1-launch 32-WG cooperative MPK path for R=1..64:
  // eliminates the Phase 2+3 launch (R=9..64) and 1-core Phase 3 bottleneck (R=1..8).
  if (s.lag_pre && wg20 && rows >= 1 && rows <= 64 && s.rows_cap >= 2 && has_32_xe_cores(q)) {
    if (rows == 1) return pre_esimd_lag_mpk_small<NORM, POST, 1>(q, s, 1, res, block, w, fn_vnni, sc, norm_w, x, mix, prev);
    if (rows <= 4) return pre_esimd_lag_mpk_small<NORM, POST, 4>(q, s, rows, res, block, w, fn_vnni, sc, norm_w, x, mix, prev);
    if (rows <= 8) return pre_esimd_lag_mpk_small<NORM, POST, 8>(q, s, rows, res, block, w, fn_vnni, sc, norm_w, x, mix, prev);
    return pre_esimd_lag_mpk_mid<NORM, POST>(q, s, rows, res, block, w, fn_vnni, sc, norm_w, x, mix, prev);
  }

  // DeepSeek-V4.1 prefill single-pass path (R >= 65): fuses POST + VNNI fn DPAS + Sinkhorn + RMSNorm in 1 launch,
  // eliminating the 4x residual stream VRAM re-read and sc.part round-trip while staying bit-identical across POST=0/1.
  if (s.lag_pre && (!NORM || CACHE) && rows >= 65 && use_vnni && (s.hidden == 4096 || s.hidden == 5120)) {
    if (s.hidden == 5120)
      return pre_esimd_lag_single_pass<NORM, POST, kWgPipe5120>(q, s, rows, res, block, w, fn_vnni, norm_w, x, mix, prev);
    return pre_esimd_lag_single_pass<NORM, POST, kWgPipe4096>(q, s, rows, res, block, w, fn_vnni, norm_w, x, mix, prev);
  }

  // R=1..8: fused 1-launch kernel (KC=32 at H=5120/4096, 0 tail waves, 0 Phase 2+3 starvation).
  if (rows == 1) {
    if (wg20) return pre_esimd_fused<NORM, POST, CACHE, 1, kWg5120, true>(q, s, 1, res, block, w, fn_src, sc, norm_w, x, mix, prev);
    if (use_vnni) return pre_esimd_fused<NORM, POST, CACHE, 1, kWg, true>(q, s, 1, res, block, w, fn_src, sc, norm_w, x, mix, prev);
    return pre_esimd_fused<NORM, POST, CACHE, 1, kWg, false>(q, s, 1, res, block, w, fn_src, sc, norm_w, x, mix, prev);
  }
  if (rows <= 8 && use_vnni) {
    if (rows <= 4) {
      if (wg20) return pre_esimd_fused<NORM, POST, CACHE, 4, kWg5120, true>(q, s, rows, res, block, w, fn_src, sc, norm_w, x, mix, prev);
      return pre_esimd_fused<NORM, POST, CACHE, 4, kWg, true>(q, s, rows, res, block, w, fn_src, sc, norm_w, x, mix, prev);
    }
    if (wg20) return pre_esimd_fused<NORM, POST, CACHE, 8, kWg5120, true>(q, s, rows, res, block, w, fn_src, sc, norm_w, x, mix, prev);
    return pre_esimd_fused<NORM, POST, CACHE, 8, kWg, true>(q, s, rows, res, block, w, fn_src, sc, norm_w, x, mix, prev);
  }

  int kc_used = kc_full;
  if (rows < kPrefillMinRows) {
    if (wg20) pre_phase1_esimd<POST, 8, kWg5120, true>(q, s, rows, res, block, fn_src, sc, mix);
    else if (use_vnni) pre_phase1_esimd<POST, 8, kWg, true>(q, s, rows, res, block, fn_src, sc, mix);
    else pre_phase1_esimd<POST, 8, kWg, false>(q, s, rows, res, block, fn_src, sc, mix);
  } else if (rows >= kPrefillKc8MinRows && (mhc_kchunks(s) % 8 == 0)) {
    kc_used = 8;
    if (rows < 256) {
      if (use_vnni) pre_phase1_prefill_kc8_esimd<POST, 32, true>(q, s, rows, res, block, fn_src, sc, mix);
      else pre_phase1_prefill_kc8_esimd<POST, 32, false>(q, s, rows, res, block, fn_src, sc, mix);
    } else {
      if (use_vnni) pre_phase1_prefill_kc8_esimd<POST, 64, true>(q, s, rows, res, block, fn_src, sc, mix);
      else pre_phase1_prefill_kc8_esimd<POST, 64, false>(q, s, rows, res, block, fn_src, sc, mix);
    }
  } else {
    if (wg20) pre_phase1_prefill_esimd<POST, 32, kWg5120, true>(q, s, rows, res, block, fn_src, sc, mix);
    else if (use_vnni) pre_phase1_prefill_esimd<POST, 32, kWg, true>(q, s, rows, res, block, fn_src, sc, mix);
    else pre_phase1_prefill_esimd<POST, 32, kWg, false>(q, s, rows, res, block, fn_src, sc, mix);
  }

  if (s.hidden % (32 * kChunk) == 0)
    return pre_phase23_esimd<NORM, CACHE, 32>(q, s, rows, kc_used, res, w, sc, norm_w, x, mix, prev);
  return pre_phase23_esimd<NORM, CACHE, 16>(q, s, rows, kc_used, res, w, sc, norm_w, x, mix, prev);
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
        const esimd::simd<float, kS> mp = esimd::block_load<float, kS>(mix[row].post);
        const esimd::simd<float, kS * kS> mc = esimd::block_load<float, kS * kS>(mix[row].comb);
        const esimd::simd<float, kChunk> bv = esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + off);
        const esimd::simd<float, kChunk> a0 = esimd::block_load<bf16, kChunk>(res + rbase);
        const esimd::simd<float, kChunk> a1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
        const esimd::simd<float, kChunk> a2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H);
        const esimd::simd<float, kChunk> a3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H);
#pragma unroll
        for (int d = 0; d < kS; ++d) {
          const esimd::simd<float, kChunk> va =
              bv * static_cast<float>(mp[d]) + a0 * static_cast<float>(mc[d * kS + 0]) + a1 * static_cast<float>(mc[d * kS + 1]) +
              a2 * static_cast<float>(mc[d * kS + 2]) + a3 * static_cast<float>(mc[d * kS + 3]);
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
            const float ss = sum_slm_floats<WG2>(0u);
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
            const float ss = sum_slm_floats<WG2>(0u);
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
