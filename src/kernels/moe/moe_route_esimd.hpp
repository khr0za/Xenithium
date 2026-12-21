// Xenithium · Fused single-launch ESIMD MoE router GEMV + sqrt_softplus/sigmoid + top-k + MoeRoute builder,
// plus standalone vectorized ESIMD route kernel. Private to src/kernels/moe/.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "common/inkling2_finish.hpp"
#include "moe_iq_dec.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/moe/moe.hpp"

namespace xenithium::kernels::moe_esimd {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

inline constexpr int kW = 16;
inline constexpr int kKCall = 16;
inline constexpr int kCallElems = kDenseCallElems;  // 256
inline constexpr int kGroup = 128;
inline constexpr int kRouteWg = 16;

// Exact fp32 order-preserving uint32 key (matches ordered32 in moe.cpp bit-for-bit):
// -0 -> +0, NaN -> 1 (below -inf = 0x007fffff), 0 reserved for taken/padding.
template <int N>
inline esimd::simd<uint32_t, N> ordered32_v(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = v.template bit_cast_view<uint32_t>().read();
  b.merge(esimd::simd<uint32_t, N>(0u), b == 0x80000000u);
  esimd::simd<uint32_t, N> o = b | 0x80000000u;
  o.merge(~b, (b & 0x80000000u) != 0u);
  o.merge(esimd::simd<uint32_t, N>(1u), (b & 0x7fffffffu) > 0x7f800000u);
  return o;
}

// Vectorized sqrt(softplus(l)) accurate across [-inf, +inf], including l < -20 (tiny exp) and l > 20 (linear).
template <int N>
inline esimd::simd<float, N> sqrt_softplus_v(esimd::simd<float, N> l) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, N> lc = esimd::min(l, esimd::simd<float, N>(20.f));
  const esimd::simd<float, N> x = esimd::exp(lc);
  const esimd::simd<float, N> u = esimd::simd<float, N>(1.f) + x;
  const esimd::simd<float, N> um1 = u - esimd::simd<float, N>(1.f);
  const esimd::simd_mask<N> tiny = l < -10.f;
  const esimd::simd_mask<N> eq1 = um1 == 0.f;
  const esimd::simd<float, N> safe_um1 = esimd::merge(esimd::simd<float, N>(1.f), um1, eq1);
  esimd::simd<float, N> sp = esimd::log(u) * esimd::div_ieee(x, safe_um1);
  sp.merge(x - 0.5f * x * x, tiny | eq1);
  sp.merge(l, l > 20.f);
  return esimd::sqrt_ieee(sp);
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> l) SYCL_ESIMD_FUNCTION {
  return esimd::div_ieee(esimd::simd<float, N>(1.f), esimd::simd<float, N>(1.f) + esimd::exp(-l));
}

template <int N, bool kSqrt>
inline esimd::simd<float, N> route_p_v(esimd::simd<float, N> l) SYCL_ESIMD_FUNCTION {
  if constexpr (kSqrt) return sqrt_softplus_v<N>(l);
  else return sigmoid_v<N>(l);
}

// Shared Phase 2 body: runs in one kWg-thread ESIMD work-group (16 for kM<=16, 32 for kM=32, 64 for kM=64),
// reading `logits` [rows][ld] (BYPASS_L1 = true when freshly published by Phase 1 of the same launch),
// selecting top-K per row, and populating MoeRoute (identical contract to MoeRouteK in moe.cpp).
// SLM layout (from byte 0, total 4608 B for kM<=32, 6656 B for kM=64):
//   [0,    2048): mk_lo[512]   uint32 row mask (rows 0..31) per expert
//   [2048, 4096): mk_hi[512]   uint32 row mask (rows 32..63) per expert (kM > 32 only)
//   slot_of[512]: uint32 list slot per expert (2048 B)
//   cnt[32], off[32], hcnt[32], hoff[32]: 128 B each (512 B total)
template <int kM>
inline constexpr int kRouteWgOf = kM <= 16 ? kRouteWg : kM;
template <int kM>
inline constexpr uint32_t kRouteSlmMkOf = 0u;
template <int kM>
inline constexpr uint32_t kRouteSlmMkHiOf = kM > kStepRows32 ? 2048u : 0u;
template <int kM>
inline constexpr uint32_t kRouteSlmSlotOf = kM > kStepRows32 ? 4096u : 2048u;
template <int kM>
inline constexpr uint32_t kRouteSlmCntOf = kRouteSlmSlotOf<kM> + 2048u;
template <int kM>
inline constexpr uint32_t kRouteSlmOffOf = kRouteSlmCntOf<kM> + 128u;
template <int kM>
inline constexpr uint32_t kRouteSlmHCntOf = kRouteSlmOffOf<kM> + 128u;
template <int kM>
inline constexpr uint32_t kRouteSlmHOffOf = kRouteSlmHCntOf<kM> + 128u;
template <int kM>
inline constexpr uint32_t kRouteSlmBytesOf = kRouteSlmHOffOf<kM> + 128u;

inline constexpr uint32_t kRouteSlmMk = kRouteSlmMkOf<16>;
inline constexpr uint32_t kRouteSlmSlot = kRouteSlmSlotOf<16>;
inline constexpr uint32_t kRouteSlmCnt = kRouteSlmCntOf<16>;
inline constexpr uint32_t kRouteSlmOff = kRouteSlmOffOf<16>;
inline constexpr uint32_t kRouteSlmHCnt = kRouteSlmHCntOf<16>;
inline constexpr uint32_t kRouteSlmHOff = kRouteSlmHOffOf<16>;
inline constexpr uint32_t kRouteSlmBytes = kRouteSlmBytesOf<16>;

// Extra SLM region used ONLY by filtered kernels (kFilter = true: MoE-Spec / ASET).
// Every offset is 64-byte aligned; unfiltered kernels keep kRouteSlmBytesOf<kM> unchanged.
template <int kM>
inline constexpr uint32_t kRouteSlmRowEOf = kRouteSlmBytesOf<kM>;  // uint32_t[kM][16]
template <int kM>
inline constexpr uint32_t kRouteSlmRowWOf = kRouteSlmRowEOf<kM> + static_cast<uint32_t>(kM) * 64u;  // float[kM][16]
template <int kM>
inline constexpr uint32_t kRouteSlmRowNOf = kRouteSlmRowWOf<kM> + static_cast<uint32_t>(kM) * 64u;  // uint32_t[kM]
template <int kM>
inline constexpr uint32_t kRouteSlmScoreOf = kRouteSlmRowNOf<kM> + ((static_cast<uint32_t>(kM) * 4u + 63u) / 64u) * 64u;  // uint32_t[512]
template <int kM>
inline constexpr uint32_t kRouteSlmKeepOf = kRouteSlmScoreOf<kM> + 2048u;  // uint32_t[512]
template <int kM>
inline constexpr uint32_t kRouteSlmPrunedOf = kRouteSlmKeepOf<kM> + 2048u;  // uint32_t flag (64 B aligned)
template <int kM>
inline constexpr uint32_t kRouteFilterSlmBytesOf = kRouteSlmPrunedOf<kM> + 64u;

inline constexpr bool route_filter_active(const MoeShape &s, int rows) {
  return (s.spec_budget > 0 && rows >= 2) || (s.aset_topp > 0.f && s.aset_topp < 1.f);
}

template <int kM, int MAX_TILES, bool kSqrt, bool BYPASS_L1, bool kFilter = false>
inline void route_phase2(int part, int rows, int E, int K, int ld, int shared_lo, int shared_hi, bool iq_hot,
                         float r_scale, float r_floor, bool clamp_sum, const float *logits, const float *bias,
                         const uint8_t *const *blobs, uint32_t *hits, MoeRoute *rt,
                         int spec_budget = 0, float aset_topp = 0.f) SYCL_ESIMD_FUNCTION {
  constexpr bool kWide = kM > kStepRows32;
  constexpr int kWg = kRouteWgOf<kM>;
  constexpr uint32_t kSlmMk = kRouteSlmMkOf<kM>;
  constexpr uint32_t kSlmMkHi = kRouteSlmMkHiOf<kM>;
  constexpr uint32_t kSlmSlot = kRouteSlmSlotOf<kM>;
  constexpr uint32_t kSlmCnt = kRouteSlmCntOf<kM>;
  constexpr uint32_t kSlmOff = kRouteSlmOffOf<kM>;
  constexpr uint32_t kSlmHCnt = kRouteSlmHCntOf<kM>;
  constexpr uint32_t kSlmHOff = kRouteSlmHOffOf<kM>;
  constexpr uint32_t kSlmRowE = kRouteSlmRowEOf<kM>;
  constexpr uint32_t kSlmRowW = kRouteSlmRowWOf<kM>;
  constexpr uint32_t kSlmRowN = kRouteSlmRowNOf<kM>;
  constexpr uint32_t kSlmScore = kRouteSlmScoreOf<kM>;
  constexpr uint32_t kSlmKeep = kRouteSlmKeepOf<kM>;
  constexpr uint32_t kSlmPruned = kRouteSlmPrunedOf<kM>;

  const int tiles = E / kW;
  for (int c = part; c < tiles; c += kWg) {
    esimd::slm_block_store<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64), esimd::simd<uint32_t, 16>(0u));
    if constexpr (kWide)
      esimd::slm_block_store<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64), esimd::simd<uint32_t, 16>(0u));
  }
  esimd::barrier();

  int32_t sel_e[kMoeMaxTopk];
  esimd::simd<float, 16> wv(0.f);
  int keep_n = K;
  float orig_sum = 0.f;
  const esimd::simd_mask<16> live_k = esimd::simd<uint32_t, 16>(0u, 1u) < static_cast<uint32_t>(K);
  if (part < rows) {
    const int r = part;
    const float *lr = logits + static_cast<size_t>(r) * ld;
    esimd::simd<uint32_t, 16> keys[MAX_TILES];
    for (int c = 0; c < tiles; ++c) {
      esimd::simd<float, 16> lv;
      if constexpr (BYPASS_L1) lv = i2dev::read_row<16>(lr + c * kW);
      else lv = esimd::block_load<float, 16>(lr + c * kW);
      esimd::simd<float, 16> pv = route_p_v<16, kSqrt>(lv);
      if (bias) pv += esimd::block_load<float, 16>(bias + c * kW);
      keys[c] = ordered32_v<16>(pv);
    }

    esimd::simd<uint32_t, 16> win_idx(0u);
    for (int j = 0; j < K; ++j) {
      esimd::simd<uint32_t, 16> vmax = keys[0];
      for (int c = 1; c < tiles; ++c) vmax = esimd::max<uint32_t>(vmax, keys[c]);
      const uint32_t m = esimd::hmax<uint32_t>(vmax);
      uint32_t win = 0u;
      bool found = false;
      for (int c = 0; c < tiles; ++c) {
        const uint32_t bm = esimd::pack_mask(keys[c] == m);
        if (!found && bm != 0u) {
          const int ln = __builtin_ctz(bm);
          win = static_cast<uint32_t>(c * kW + ln);
          keys[c][ln] = 0u;
          found = true;
        }
      }
      sel_e[j] = static_cast<int32_t>(win);
      win_idx[j] = win;
    }

    esimd::simd<float, 16> win_logits(0.f);
    if constexpr (BYPASS_L1) {
      constexpr auto ld_l2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::cached>};
      win_logits = esimd::gather<float, 16>(lr, win_idx * 4u, live_k, ld_l2);
    } else {
      win_logits = esimd::gather<float, 16>(lr, win_idx * 4u, live_k);
    }
    const esimd::simd<float, 16> pv = route_p_v<16, kSqrt>(win_logits);
    float z = 0.f;
    for (int k2 = 0; k2 < K; ++k2) z += pv[k2];
    const float d = (kSqrt && !clamp_sum) ? (z + r_floor) : (z < r_floor ? r_floor : z);
    wv = esimd::div_ieee(pv, esimd::simd<float, 16>(d)) * r_scale;

    if constexpr (kFilter) {
      for (int j = 0; j < K; ++j) orig_sum += wv[j];
      // ASET: per-row dynamic top-p tail-expert skipping (min_k = min(4, K)) with norm-preserving renorm.
      if (aset_topp > 0.f && aset_topp < 1.f && K > 4) {
        int32_t tmp_e[kMoeMaxTopk];
        float tmp_w[kMoeMaxTopk];
        for (int j = 0; j < K; ++j) {
          tmp_e[j] = sel_e[j];
          tmp_w[j] = wv[j];
        }
        for (int i = 1; i < K; ++i) {
          const float wi = tmp_w[i];
          const int32_t ei = tmp_e[i];
          int pos = i - 1;
          while (pos >= 0 && (tmp_w[pos] < wi || (tmp_w[pos] == wi && tmp_e[pos] > ei))) {
            tmp_w[pos + 1] = tmp_w[pos];
            tmp_e[pos + 1] = tmp_e[pos];
            --pos;
          }
          tmp_w[pos + 1] = wi;
          tmp_e[pos + 1] = ei;
        }
        constexpr int kMinK = 4;
        float kept_sum = 0.f;
        for (int j = 0; j < kMinK; ++j) kept_sum += tmp_w[j];
        int kn = kMinK;
        const float threshold = aset_topp * orig_sum;
        while (kn < K && kept_sum < threshold) {
          kept_sum += tmp_w[kn];
          ++kn;
        }
        if (kn < K) {
          keep_n = kn;
          if (kept_sum > 0.f) {
            const esimd::simd<float, 16> sv = esimd::div_ieee(esimd::simd<float, 16>(orig_sum), esimd::simd<float, 16>(kept_sum));
            const float scale = sv[0];
            for (int j = 0; j < kn; ++j) tmp_w[j] *= scale;
          }
          for (int j = kn; j < K; ++j) tmp_w[j] = 0.f;
          for (int j = 0; j < K; ++j) {
            sel_e[j] = tmp_e[j];
            win_idx[j] = static_cast<uint32_t>(tmp_e[j]);
            wv[j] = tmp_w[j];
          }
        }
      }
      if (spec_budget > 0 && rows >= 2) {
        esimd::slm_block_store<uint32_t, 16>(kSlmRowE + static_cast<uint32_t>(r * 64), win_idx);
        esimd::slm_block_store<float, 16>(kSlmRowW + static_cast<uint32_t>(r * 64), wv);
        esimd::slm_scalar_store<uint32_t>(kSlmRowN + static_cast<uint32_t>(r * 4), static_cast<uint32_t>(keep_n));
      }
    } else {
      esimd::scatter<int32_t, 16>(&rt->ids[r][0], esimd::simd<uint32_t, 16>(0u, 4u), esimd::simd<int32_t, 16>(win_idx), live_k);
      esimd::scatter<float, 16>(&rt->topw[r][0], esimd::simd<uint32_t, 16>(0u, 4u), wv, live_k);
      rt->shared_gate[r] = 1.f;
      rt->row_n[r] = K;
    }

    esimd::simd_mask<16> live_mark = live_k;
    if constexpr (kFilter) live_mark = esimd::simd<uint32_t, 16>(0u, 1u) < static_cast<uint32_t>(keep_n);
    if constexpr (kWide) {
      const uint32_t base_mk = r < 32 ? kSlmMk : kSlmMkHi;
      const uint32_t rbit = 1u << (r & 31);
      esimd::slm_atomic_update<esimd::atomic_op::bit_or, uint32_t, 16>(
          base_mk + win_idx * 4u, esimd::simd<uint32_t, 16>(rbit), live_mark);
    } else {
      esimd::slm_atomic_update<esimd::atomic_op::bit_or, uint32_t, 16>(
          kSlmMk + win_idx * 4u, esimd::simd<uint32_t, 16>(1u << r), live_mark);
    }
  } else if (part < kM) {
    rt->shared_gate[part] = 1.f;
    rt->row_n[part] = 0;
  }
  esimd::barrier();

  // MoE-Spec: per-layer expert budgeting across rows >= 2 with row-0 infinite-priority pinning and row renorm.
  if constexpr (kFilter) {
    if (spec_budget > 0 && rows >= 2) {
      const esimd::simd<uint32_t, 16> idx16(0u, 1u);
      for (int c = part; c < tiles; c += kWg) {
        const esimd::simd<uint32_t, 16> m_lo = esimd::slm_block_load<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64));
        esimd::simd<uint32_t, 16> m_hi(0u);
        esimd::simd_mask<16> active_m = (m_lo != 0u);
        if constexpr (kWide) {
          m_hi = esimd::slm_block_load<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64));
          active_m = active_m | (m_hi != 0u);
        }
        esimd::simd<uint32_t, 16> skey(0u);
        esimd::simd<uint32_t, 16> kflg(0u);
        uint32_t pmask = esimd::pack_mask(active_m);
        while (pmask) {
          const int ln = __builtin_ctz(pmask);
          pmask &= pmask - 1u;
          const uint32_t e = static_cast<uint32_t>(c * kW + ln);
          const uint32_t ml = m_lo[ln];
          if ((ml & 1u) != 0u) {
            // Row 0 routes here: pin with infinite priority so position 0 remains exact.
            kflg[ln] = 1u;
            continue;
          }
          float s_acc = 0.f;
          uint32_t bits = ml;
          while (bits) {
            const int rr = __builtin_ctz(bits);
            bits &= bits - 1u;
            const uint32_t rn = esimd::slm_scalar_load<uint32_t>(kSlmRowN + static_cast<uint32_t>(rr * 4));
            const esimd::simd<uint32_t, 16> re = esimd::slm_block_load<uint32_t, 16>(kSlmRowE + static_cast<uint32_t>(rr * 64));
            const esimd::simd<float, 16> rw = esimd::slm_block_load<float, 16>(kSlmRowW + static_cast<uint32_t>(rr * 64));
            const uint32_t em = esimd::pack_mask((re == e) & (idx16 < rn));
            if (em != 0u) s_acc += rw[__builtin_ctz(em)];
          }
          if constexpr (kWide) {
            uint32_t hbits = m_hi[ln];
            while (hbits) {
              const int rr = 32 + __builtin_ctz(hbits);
              hbits &= hbits - 1u;
              const uint32_t rn = esimd::slm_scalar_load<uint32_t>(kSlmRowN + static_cast<uint32_t>(rr * 4));
              const esimd::simd<uint32_t, 16> re = esimd::slm_block_load<uint32_t, 16>(kSlmRowE + static_cast<uint32_t>(rr * 64));
              const esimd::simd<float, 16> rw = esimd::slm_block_load<float, 16>(kSlmRowW + static_cast<uint32_t>(rr * 64));
              const uint32_t em = esimd::pack_mask((re == e) & (idx16 < rn));
              if (em != 0u) s_acc += rw[__builtin_ctz(em)];
            }
          }
          const esimd::simd<uint32_t, 16> okv = ordered32_v<16>(esimd::simd<float, 16>(s_acc));
          const uint32_t ok = okv[0];
          skey[ln] = ok == 0u ? 1u : ok;
        }
        esimd::slm_block_store<uint32_t, 16>(kSlmScore + static_cast<uint32_t>(c * 64), skey);
        esimd::slm_block_store<uint32_t, 16>(kSlmKeep + static_cast<uint32_t>(c * 64), kflg);
      }
      esimd::barrier();

      if (part == 0) {
        const uint32_t row0_n = esimd::slm_scalar_load<uint32_t>(kSlmRowN);
        esimd::simd<uint32_t, 16> sk[MAX_TILES];
        uint32_t non_pinned = 0u;
        for (int c = 0; c < tiles; ++c) {
          sk[c] = esimd::slm_block_load<uint32_t, 16>(kSlmScore + static_cast<uint32_t>(c * 64));
          non_pinned += esimd::cbit(esimd::pack_mask(sk[c] != 0u));
        }
        const int rem = spec_budget - static_cast<int>(row0_n);
        if (non_pinned == 0u || (rem > 0 && static_cast<uint32_t>(rem) >= non_pinned)) {
          esimd::slm_scalar_store<uint32_t>(kSlmPruned, 0u);
        } else {
          esimd::slm_scalar_store<uint32_t>(kSlmPruned, 1u);
          for (int pick = 0; pick < rem; ++pick) {
            esimd::simd<uint32_t, 16> vmax = sk[0];
            for (int c = 1; c < tiles; ++c) vmax = esimd::max<uint32_t>(vmax, sk[c]);
            const uint32_t m = esimd::hmax<uint32_t>(vmax);
            if (m == 0u) break;
            bool found = false;
            for (int c = 0; c < tiles; ++c) {
              const uint32_t bm = esimd::pack_mask(sk[c] == m);
              if (!found && bm != 0u) {
                const int ln = __builtin_ctz(bm);
                sk[c][ln] = 0u;
                esimd::slm_scalar_store<uint32_t>(kSlmKeep + static_cast<uint32_t>((c * kW + ln) * 4), 1u);
                found = true;
              }
            }
          }
        }
      }
      esimd::barrier();

      const uint32_t pruned = esimd::slm_scalar_load<uint32_t>(kSlmPruned);
      if (pruned != 0u) {
        for (int c = part; c < tiles; c += kWg) {
          const esimd::simd<uint32_t, 16> kf = esimd::slm_block_load<uint32_t, 16>(kSlmKeep + static_cast<uint32_t>(c * 64));
          const esimd::simd_mask<16> drop_m = (kf == 0u);
          esimd::simd<uint32_t, 16> m_lo = esimd::slm_block_load<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64));
          m_lo.merge(esimd::simd<uint32_t, 16>(0u), drop_m);
          esimd::slm_block_store<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64), m_lo);
          if constexpr (kWide) {
            esimd::simd<uint32_t, 16> m_hi = esimd::slm_block_load<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64));
            m_hi.merge(esimd::simd<uint32_t, 16>(0u), drop_m);
            esimd::slm_block_store<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64), m_hi);
          }
        }
        if (part >= 1 && part < rows) {
          int32_t kept_e[kMoeMaxTopk], drop_e[kMoeMaxTopk];
          float kept_w[kMoeMaxTopk];
          int new_n = 0, drop_n = 0;
          float kept_sum = 0.f;
          for (int j = 0; j < keep_n; ++j) {
            const int32_t e = sel_e[j];
            if (esimd::slm_scalar_load<uint32_t>(kSlmKeep + static_cast<uint32_t>(e * 4)) != 0u) {
              kept_e[new_n] = e;
              kept_w[new_n] = wv[j];
              kept_sum += wv[j];
              ++new_n;
            } else {
              drop_e[drop_n++] = e;
            }
          }
          if (new_n < keep_n) {
            if (new_n > 0 && kept_sum > 0.f) {
              const esimd::simd<float, 16> sv = esimd::div_ieee(esimd::simd<float, 16>(orig_sum), esimd::simd<float, 16>(kept_sum));
              const float scale = sv[0];
              for (int j = 0; j < new_n; ++j) kept_w[j] *= scale;
            }
            for (int j = 0; j < new_n; ++j) {
              sel_e[j] = kept_e[j];
              wv[j] = kept_w[j];
            }
            for (int j = 0; j < drop_n; ++j) {
              sel_e[new_n + j] = drop_e[j];
              wv[new_n + j] = 0.f;
            }
            keep_n = new_n;
          }
        }
        esimd::barrier();
      }
    }
    if (part < rows) {
      const int r = part;
      esimd::simd<int32_t, 16> idv(0);
      for (int j = 0; j < K; ++j) idv[j] = sel_e[j];
      esimd::scatter<int32_t, 16>(&rt->ids[r][0], esimd::simd<uint32_t, 16>(0u, 4u), idv, live_k);
      esimd::scatter<float, 16>(&rt->topw[r][0], esimd::simd<uint32_t, 16>(0u, 4u), wv, live_k);
      rt->shared_gate[r] = 1.f;
      rt->row_n[r] = keep_n;
    }
  }

  for (int c = part; c < tiles; c += kWg) {
    const esimd::simd<uint32_t, 16> m_lo = esimd::slm_block_load<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64));
    esimd::simd_mask<16> present_m = (m_lo != 0u);
    if constexpr (kWide) {
      const esimd::simd<uint32_t, 16> m_hi = esimd::slm_block_load<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64));
      present_m = present_m | (m_hi != 0u);
    }
    const uint32_t pmask = esimd::pack_mask(present_m);
    esimd::slm_scalar_store<uint32_t>(kSlmCnt + static_cast<uint32_t>(c * 4), esimd::cbit(pmask));
    uint32_t hc = 0u;
    if (iq_hot && pmask != 0u && blobs != nullptr) {
      const esimd::simd<uint64_t, 16> bl = esimd::block_load<uint64_t, 16>(reinterpret_cast<const uint64_t *>(blobs) + c * kW);
      hc = esimd::cbit(esimd::pack_mask(present_m & (bl != 0ull)));
    }
    esimd::slm_scalar_store<uint32_t>(kSlmHCnt + static_cast<uint32_t>(c * 4), hc);
  }
  esimd::barrier();

  if (part == 0) {
    uint32_t acc = 0u, hacc = 0u;
    for (int c = 0; c < tiles; ++c) {
      esimd::slm_scalar_store<uint32_t>(kSlmOff + static_cast<uint32_t>(c * 4), acc);
      esimd::slm_scalar_store<uint32_t>(kSlmHOff + static_cast<uint32_t>(c * 4), hacc);
      acc += esimd::slm_scalar_load<uint32_t>(kSlmCnt + static_cast<uint32_t>(c * 4));
      hacc += esimd::slm_scalar_load<uint32_t>(kSlmHCnt + static_cast<uint32_t>(c * 4));
    }
    rt->count = static_cast<int32_t>(acc);
    if (iq_hot) {
      rt->hot_n = static_cast<int32_t>(hacc);
      rt->iq_gu_task = 0;
      rt->iq_dn_task = 0;
    }
    rt->shared_lo = shared_lo;
    rt->shared_hi = shared_hi;
    rt->cpu_n = 0;
    rt->join.mail = nullptr;
    rt->join.y = nullptr;
    rt->join.wait_cycles = 0;
  }
  esimd::barrier();

  for (int c = part; c < tiles; c += kWg) {
    const esimd::simd<uint32_t, 16> m_lo = esimd::slm_block_load<uint32_t, 16>(kSlmMk + static_cast<uint32_t>(c * 64));
    esimd::simd<uint32_t, 16> m_hi(0u);
    esimd::simd_mask<16> present_m = (m_lo != 0u);
    if constexpr (kWide) {
      m_hi = esimd::slm_block_load<uint32_t, 16>(kSlmMkHi + static_cast<uint32_t>(c * 64));
      present_m = present_m | (m_hi != 0u);
    }
    uint32_t pmask = esimd::pack_mask(present_m);
    if (!pmask) continue;
    uint32_t u = esimd::slm_scalar_load<uint32_t>(kSlmOff + static_cast<uint32_t>(c * 4));
    uint32_t hu = esimd::slm_scalar_load<uint32_t>(kSlmHOff + static_cast<uint32_t>(c * 4));
    while (pmask) {
      const int ln = __builtin_ctz(pmask);
      pmask &= pmask - 1u;
      const int e = c * kW + ln;
      const uint32_t mk = m_lo[ln];
      const uint8_t *bl = blobs ? blobs[e] : nullptr;
      rt->expert[u] = e;
      rt->blob[u] = bl;
      rt->mask[u] = mk;
      if constexpr (kWide) rt->mask_hi[0][u] = m_hi[ln];
      if (hits) hits[e] = hits[e] + 1u;
      esimd::slm_scalar_store<uint32_t>(kSlmSlot + static_cast<uint32_t>(e * 4), u);
      if (iq_hot && bl != nullptr) rt->hot[hu++] = static_cast<int16_t>(u);
      if constexpr (!kWide) {
#pragma unroll
        for (int rr = 0; rr < kM; ++rr)
          if (!((mk >> rr) & 1u)) rt->weight[rr][u] = 0.f;
      }
      ++u;
    }
  }
  esimd::barrier();

  if (part < rows) {
    const int r = part;
    const int rn = kFilter ? keep_n : K;
    for (int j = 0; j < rn; ++j) {
      const int e = sel_e[j];
      const uint32_t slot = esimd::slm_scalar_load<uint32_t>(kSlmSlot + static_cast<uint32_t>(e * 4));
      int rank = 0;
      for (int k2 = 0; k2 < rn; ++k2) rank += sel_e[k2] < e ? 1 : 0;
      rt->row_slot[r][rank] = static_cast<int16_t>(slot);
      rt->weight[r][slot] = wv[j];
    }
  }
}

// ---- Fused single-launch ESIMD router GEMV + route ----
template <int kM, int MC, int MAX_TILES, bool kSqrt>
class FusedRouterRouteK;
template <int kM, int MC, int MAX_TILES, bool kSqrt>
class FusedRouterRouteFilterK;

template <int kM, int MC, int MAX_TILES, bool kSqrt, bool kFilter = false>
sycl::event fused_router_route(sycl::queue &q, const MoeShape &s, int rows, const bf16 *xin, const MoeWeights &w,
                               float *logits, MoeRoute *rt, uint32_t *hits) {
  constexpr int KS = kRouteWg;  // 16
  constexpr int kRowGroups = MC <= 16 ? 1 : (MC / 16);
  constexpr int kWg = kRowGroups * KS;  // 16 (MC<=16), 32 (MC=32), 64 (MC=64)
  constexpr int kMcGroup = MC <= 16 ? MC : 16;
  constexpr bool kTwoHalves = kMcGroup > 8;
  constexpr int kR = kTwoHalves ? 8 : kMcGroup;
  constexpr int kAcc = kR * kW;
  // Cap Phase 1 SLM at 32 KiB (two 16-row groups); MC=64 publishes in two 32-row passes.
  constexpr int kSlmGroups = kRowGroups > 2 ? 2 : kRowGroups;
  constexpr uint32_t kP1Slm = static_cast<uint32_t>(kSlmGroups * KS * kMcGroup * kW * sizeof(float));
  constexpr uint32_t kP2Slm = kFilter ? kRouteFilterSlmBytesOf<kM> : kRouteSlmBytesOf<kM>;
  constexpr uint32_t kSlmFlag = kP1Slm > kP2Slm ? kP1Slm : kP2Slm;
  constexpr uint32_t kSlmTotal = kSlmFlag + 64u;
  constexpr bool kStream = MC <= 8;
  constexpr auto kPastL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
  constexpr auto kThroughL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                esimd::cache_hint_L2<esimd::cache_hint::cached>};

  const int E = s.experts, K = s.topk, H = s.hidden, tiles = E / kW, groups = H / kGroup;
  const int T = s.shared_inter / kW;
  const int shared_lo = s.card * T / s.cards, shared_hi = (s.card + 1) * T / s.cards;
  const bool iq_hot = s.iq, clamp_sum = s.clamp_route_sum;
  const float r_scale = s.route_scale, r_floor = s.route_floor;
  const int spec_budget = kFilter ? s.spec_budget : 0;
  const float aset_topp = kFilter ? s.aset_topp : 0.f;
  const bf16 *rw = static_cast<const bf16 *>(w.router.w);
  const float *bias = s.route_bias ? w.route_bias : nullptr;
  const uint8_t *const *blobs = w.blobs;
  using KernelTag = std::conditional_t<kFilter, FusedRouterRouteFilterK<kM, MC, MAX_TILES, kSqrt>,
                                       FusedRouterRouteK<kM, MC, MAX_TILES, kSqrt>>;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<KernelTag>(
        sycl::nd_range<1>(static_cast<size_t>(tiles) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int t = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int rg = kRowGroups > 1 ? (lid / KS) : 0;
          const int part = kRowGroups > 1 ? (lid % KS) : lid;
          const int row0 = rg * 16;
          const int g0 = part * groups / KS, g1 = (part + 1) * groups / KS;

          esimd::simd<float, kAcc> acc0(0.f);
          esimd::simd<float, kAcc> acc1(0.f);
          for (int g = g0; g < g1; ++g) {
            if (g + 1 < g1) {
              constexpr int kBytes = kDenseCalls * kCallElems * 2;
              const uint8_t *nb = reinterpret_cast<const uint8_t *>(rw + ((static_cast<size_t>(g) + 1) * tiles + t) * (kDenseCalls * kCallElems));
#pragma unroll
              for (int j = 0; j < kBytes / 256; ++j) {
                const uint32_t *line = reinterpret_cast<const uint32_t *>(nb + j * 256);
                if constexpr (kStream) esimd::prefetch<uint32_t, 64>(line, kPastL2);
                else esimd::prefetch<uint32_t, 64>(line, kThroughL2);
              }
            }
            esimd::simd<bf16, kR * kGroup> a0;
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              const int rr = row0 + r < rows ? row0 + r : rows - 1;
              a0.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(xin + static_cast<size_t>(rr) * H + g * kGroup);
            }
            esimd::simd<bf16, kR * kGroup> a1;
            if constexpr (kTwoHalves) {
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                const int rr = row0 + r + 8 < rows ? row0 + r + 8 : rows - 1;
                a1.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(xin + static_cast<size_t>(rr) * H + g * kGroup);
              }
            }
            const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
#pragma unroll
            for (int j = 0; j < kDenseCalls; ++j) {
              esimd::simd<bf16, kCallElems> bw;
              if constexpr (kStream) bw = esimd::block_load<bf16, kCallElems>(rw + base + j * kCallElems, kPastL2);
              else bw = esimd::block_load<bf16, kCallElems>(rw + base + j * kCallElems);
              esimd::simd<bf16, kR * kKCall> at0;
#pragma unroll
              for (int r = 0; r < kR; ++r) at0.template select<kKCall, 1>(r * kKCall) = a0.template select<kKCall, 1>(r * kGroup + j * kKCall);
              acc0 = xmx::dpas<8, kR, float, float, bf16, bf16>(acc0, bw, at0);
              if constexpr (kTwoHalves) {
                esimd::simd<bf16, kR * kKCall> at1;
#pragma unroll
                for (int r = 0; r < kR; ++r) at1.template select<kKCall, 1>(r * kKCall) = a1.template select<kKCall, 1>(r * kGroup + j * kKCall);
                acc1 = xmx::dpas<8, kR, float, float, bf16, bf16>(acc1, bw, at1);
              }
            }
          }

          auto publish_pass = [&](int pass_lo) SYCL_ESIMD_FUNCTION {
            const bool mine = (rg >= pass_lo && rg < pass_lo + kSlmGroups);
            const uint32_t rg_off = static_cast<uint32_t>((rg - pass_lo) * KS * kMcGroup * kW * sizeof(float));
            if (mine) {
#pragma unroll
              for (int r = 0; r < kR; ++r)
                esimd::slm_block_store<float, kW>(rg_off + static_cast<uint32_t>((part * kMcGroup + r) * kW * sizeof(float)),
                                                  acc0.template select<kW, 1>(r * kW).read());
              if constexpr (kTwoHalves) {
#pragma unroll
                for (int r = 0; r < kR; ++r)
                  esimd::slm_block_store<float, kW>(rg_off + static_cast<uint32_t>((part * kMcGroup + 8 + r) * kW * sizeof(float)),
                                                    acc1.template select<kW, 1>(r * kW).read());
              }
            }
            esimd::barrier();
            if (mine) {
              const int rl = part;
              const int r_abs = row0 + rl;
              if (rl < kMcGroup && r_abs < rows) {
                esimd::simd<float, kW> sum(0.f);
#pragma unroll
                for (int p = 0; p < KS; ++p)
                  sum += esimd::slm_block_load<float, kW>(rg_off + static_cast<uint32_t>((p * kMcGroup + rl) * kW * sizeof(float)));
                i2dev::publish_row<kW>(logits + static_cast<size_t>(r_abs) * E + t * kW, sum);
              }
            }
          };

          publish_pass(0);
          if constexpr (kRowGroups > kSlmGroups) {
            esimd::barrier();
            publish_pass(kSlmGroups);
          }

          if (!i2dev::last_group(lid, tiles, &rt->route_sync, kSlmFlag)) return;
          route_phase2<kM, MAX_TILES, kSqrt, true, kFilter>(lid, rows, E, K, E, shared_lo, shared_hi, iq_hot, r_scale, r_floor,
                                                            clamp_sum, logits, bias, blobs, hits, rt, spec_budget, aset_topp);
        });
  });
}

// ---- Standalone vectorized ESIMD route (for 2-launch path & standalone moe_route) ----
template <int kM, int MAX_TILES, bool kSqrt>
class RouteEsimdK;
template <int kM, int MAX_TILES, bool kSqrt>
class RouteEsimdFilterK;

template <int kM, int MAX_TILES, bool kSqrt, bool kFilter = false>
sycl::event route_esimd(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld,
                        const uint8_t *const *blobs, MoeRoute *rt, uint32_t *hits, const float *bias, const bf16 *x, uint8_t *pq) {
  constexpr int kWg = kRouteWgOf<kM>;
  constexpr uint32_t kSlmBytes = kFilter ? kRouteFilterSlmBytesOf<kM> : kRouteSlmBytesOf<kM>;
  // Extra groups quantize disjoint input blocks while group zero routes.
  // The dependent gate/up launch sees both outputs, also on graph replay.
  const int H = s.hidden, blocks = H / iqk::kQK;
  const int groups = 1 + (pq ? (rows * blocks + kWg - 1) / kWg : 0);
  const int E = s.experts, K = s.topk;
  const int T = s.shared_inter / kW;
  const int shared_lo = s.card * T / s.cards, shared_hi = (s.card + 1) * T / s.cards;
  const bool iq_hot = s.iq, clamp_sum = s.clamp_route_sum;
  const float r_scale = s.route_scale, r_floor = s.route_floor;
  const int spec_budget = kFilter ? s.spec_budget : 0;
  const float aset_topp = kFilter ? s.aset_topp : 0.f;
  using KernelTag = std::conditional_t<kFilter, RouteEsimdFilterK<kM, MAX_TILES, kSqrt>,
                                       RouteEsimdK<kM, MAX_TILES, kSqrt>>;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<KernelTag>(
        sycl::nd_range<1>(static_cast<size_t>(groups) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int part = static_cast<int>(it.get_local_id(0));
          if constexpr (kM <= 8) {
            const int group = static_cast<int>(it.get_group(0));
            if (group) {
              const int i = (group - 1) * kWg + part;
              if (i < rows * blocks) iqk::quant_x_block<false>(x, pq, H, i / blocks, i % blocks);
              return;
            }
          }
          route_phase2<kM, MAX_TILES, kSqrt, false, kFilter>(part, rows, E, K, ld, shared_lo, shared_hi, iq_hot, r_scale, r_floor,
                                                             clamp_sum, logits, bias, blobs, hits, rt, spec_budget, aset_topp);
        });
  });
}

template <int kM>
inline bool can_fuse_router_route(const MoeShape &s, int rows, const MoeWeights &w, const MoeScratch &sc, const MoeCpuLink &link) {
  if constexpr (kM > kStepRows64) return false;
  if (!s.iq || s.cards < 2 || !s.tp || s.a8 || s.shared_gate || s.selected_experts != nullptr || link.mail != nullptr || sc.stamps != nullptr)
    return false;
  if (s.route != MoeRouteMode::sqrt_softplus_norm && s.route != MoeRouteMode::sigmoid_norm) return false;
  if (rows < 1 || rows > kStepRows64) return false;
  // DeepSeek decode avoids the last-group rendezvous. Keep the fused sum order and
  // let the standalone ESIMD route use the same route_phase2 on the dense logits.
  if (s.route == MoeRouteMode::sqrt_softplus_norm && dense_auto_ksplit(s.experts, s.hidden) == kRouteWg) return false;
  return w.router.kind == DenseKind::bf16 && w.router.n == s.experts && w.router.k == s.hidden &&
         (s.experts % kW) == 0 && s.experts <= 512 && (s.hidden % kGroup) == 0 && s.hidden >= kGroup;
}

template <int kM>
inline sycl::event dispatch_fused(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w,
                                  const MoeScratch &sc) {
  const bool filt = route_filter_active(s, rows);
  auto go_tiles = [&](auto mc_c, auto sqrt_c, auto filt_c) {
    constexpr int MC = decltype(mc_c)::value;
    constexpr bool kSqrt = decltype(sqrt_c)::value;
    constexpr bool kFilt = decltype(filt_c)::value;
    if (s.experts <= 384) return fused_router_route<kM, MC, 24, kSqrt, kFilt>(q, s, rows, x, w, sc.logits, sc.route, sc.hits);
    return fused_router_route<kM, MC, 32, kSqrt, kFilt>(q, s, rows, x, w, sc.logits, sc.route, sc.hits);
  };
  auto go_filt = [&](auto mc_c, auto sqrt_c) {
    return filt ? go_tiles(mc_c, sqrt_c, std::true_type{}) : go_tiles(mc_c, sqrt_c, std::false_type{});
  };
  auto go_mode = [&](auto mc_c) {
    if (s.route == MoeRouteMode::sqrt_softplus_norm) return go_filt(mc_c, std::true_type{});
    return go_filt(mc_c, std::false_type{});
  };
  if constexpr (kM == 4) {
    if (rows == 1) return go_mode(std::integral_constant<int, 1>{});
    if (rows == 2) return go_mode(std::integral_constant<int, 2>{});
    if (rows == 3) return go_mode(std::integral_constant<int, 3>{});
    return go_mode(std::integral_constant<int, 4>{});
  } else if constexpr (kM == 8) {
    if (rows == 5) return go_mode(std::integral_constant<int, 5>{});
    if (rows == 6) return go_mode(std::integral_constant<int, 6>{});
    if (rows == 7) return go_mode(std::integral_constant<int, 7>{});
    return go_mode(std::integral_constant<int, 8>{});
  } else if constexpr (kM == 16) {
    return go_mode(std::integral_constant<int, 16>{});
  } else if constexpr (kM == 32) {
    return go_mode(std::integral_constant<int, 32>{});
  } else {
    return go_mode(std::integral_constant<int, 64>{});
  }
}

template <int kM>
inline bool can_route_esimd(const MoeShape &s, int rows, const MoeCpuLink &cpu) {
  if constexpr (kM > kStepRows64) return false;
  if (!s.tp || s.shared_gate || s.selected_experts != nullptr || cpu.mail != nullptr) return false;
  if (s.route != MoeRouteMode::sqrt_softplus_norm && s.route != MoeRouteMode::sigmoid_norm) return false;
  return rows >= 1 && rows <= kStepRows64 && (s.experts % kW) == 0 && s.experts <= 512;
}

template <int kM>
inline sycl::event dispatch_route_esimd(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld,
                                        const uint8_t *const *blobs, MoeRoute *rt, uint32_t *hits, const float *bias,
                                        const bf16 *x = nullptr, uint8_t *pq = nullptr) {
  const float *b = s.route_bias ? bias : nullptr;
  const bool filt = route_filter_active(s, rows);
  auto go = [&](auto sqrt_c, auto filt_c) {
    constexpr bool kSqrt = decltype(sqrt_c)::value;
    constexpr bool kFilt = decltype(filt_c)::value;
    if (s.experts <= 384) return route_esimd<kM, 24, kSqrt, kFilt>(q, s, rows, logits, ld, blobs, rt, hits, b, x, pq);
    return route_esimd<kM, 32, kSqrt, kFilt>(q, s, rows, logits, ld, blobs, rt, hits, b, x, pq);
  };
  auto go_filt = [&](auto sqrt_c) {
    return filt ? go(sqrt_c, std::true_type{}) : go(sqrt_c, std::false_type{});
  };
  return s.route == MoeRouteMode::sqrt_softplus_norm ? go_filt(std::true_type{}) : go_filt(std::false_type{});
}

}  // namespace xenithium::kernels::moe_esimd
