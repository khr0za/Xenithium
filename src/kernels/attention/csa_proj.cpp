// Xenithium · DeepSeek-V4.1 CSA: the weight projections (csa_proj.hpp).
#include "attention/csa_proj.hpp"

#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat, kG = kCsaHeadGroup;
constexpr int kOaK = kG * kL;  // Woa's k: the 8 heads of a group

// ---- Woa: y[r][o] = bf16(scale[o] sum_k W[o][k] ol[r][(o / o_rank) 4096 + k]): each group of o_rank rows reads the
// attended values of its own 8 heads (DPAS) ------------------------------------------------------------------------------
// W packed as dense.hpp: block (128-k group gk, 16-row tile t) = 8 calls of 16 k x 16 rows in VNNI order, which widen to
// the DPAS B operand as they are. One work-group of KS threads per tile: thread j sums the 128-k groups
// [j 32 / KS, (j + 1) 32 / KS) for every live row; all KS threads reduce rows round-robin in thread order (0..KS-1),
// scale and round. KS depends on tile count and small-R TP8 batching (TP8: 64 tiles -> KS=8 for R=1..4 to avoid
// over-splitting overhead, KS=32 for R>=5; TP4: 128 -> KS=16; TP2: 256 -> KS=8), filling B70 thread slots cleanly.
constexpr auto kStreamL1L2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                               esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};

inline esimd::simd<bf16, kDenseCallElems> widen_i8_call(esimd::simd<int8_t, kDenseCallElems> c) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kDenseCallElems> b;
  const esimd::simd<float, kDenseCallElems / 2> f0 = c.template select<kDenseCallElems / 2, 1>(0);
  b.template select<kDenseCallElems / 2, 1>(0) = f0;
  const esimd::simd<float, kDenseCallElems / 2> f1 = c.template select<kDenseCallElems / 2, 1>(kDenseCallElems / 2);
  b.template select<kDenseCallElems / 2, 1>(kDenseCallElems / 2) = f1;
  return b;
}

inline int oa_ks(int tiles, int rows) {
  if (tiles <= 64) return rows <= 4 ? 8 : 32;
  return tiles <= 128 ? 16 : 8;
}

// 1..8 rows: exact DPAS repeat count MC, 512-byte double-buffered streaming weight loads, 2D A loads (MC >= 2),
// parallel round-robin SLM reduction.
template <int MC, int KS>
class CsaGroupMvSmallK;
template <int MC, int KS>
sycl::event group_mv_small(sycl::queue &q, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y, bool ok2d) {
  constexpr int KD = kOaK, GK = KD / 128, CE = kDenseCallElems;
  static_assert(GK % KS == 0 && MC >= 1 && MC <= 8, "csa group_mv_small: KS divides GK, 1 <= MC <= 8");
  const int tiles = w.n / 16, tpg = o_rank / 16, y_ld = w.n;
  const int8_t *W8 = static_cast<const int8_t *>(w.w);
  const float *ws = w.scale;
  return q.parallel_for<CsaGroupMvSmallK<MC, KS>>(
      sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * MC * 16 * 4>();
        const int t = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
        const bf16 *xg = x + static_cast<size_t>(t / tpg) * KD;
        const auto *xg16 = reinterpret_cast<const uint16_t *>(xg);
        const int g0 = j * GK / KS, g1 = (j + 1) * GK / KS;
        esimd::simd<float, MC * 16> c(0.f);
        esimd::simd<int8_t, 2 * CE> w_cur =
            esimd::block_load<int8_t, 2 * CE>(W8 + (static_cast<size_t>(g0) * tiles + t) * (kDenseCalls * CE), kStreamL1L2);
#pragma unroll 1
        for (int gk = g0; gk < g1; ++gk) {
          esimd::simd<bf16, 128> a1;
          if constexpr (MC == 1) a1 = esimd::block_load<bf16, 128>(xg + gk * 128);
          const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (kDenseCalls * CE);
          const int8_t *nblk = W8 + (static_cast<size_t>(gk + 1) * tiles + t) * (kDenseCalls * CE);
#pragma unroll
          for (int p = 0; p < kDenseCalls / 2; ++p) {
            const bool has_next = (p + 1 < kDenseCalls / 2) || (gk + 1 < g1);
            esimd::simd<int8_t, 2 * CE> w_nxt;
            if (has_next) {
              const int8_t *np = (p + 1 < kDenseCalls / 2) ? (blk + static_cast<size_t>(p + 1) * (2 * CE)) : nblk;
              w_nxt = esimd::block_load<int8_t, 2 * CE>(np, kStreamL1L2);
            }
            const int kx = gk * 128 + p * 32;
            if constexpr (MC == 1) {
              c = xmx::dpas<8, 1, float, float, bf16, bf16>(
                  c, widen_i8_call(w_cur.template select<CE, 1>(0).read()), a1.template select<16, 1>(p * 32).read());
              c = xmx::dpas<8, 1, float, float, bf16, bf16>(
                  c, widen_i8_call(w_cur.template select<CE, 1>(CE).read()), a1.template select<16, 1>(p * 32 + 16).read());
            } else {
              esimd::simd<bf16, MC * 16> at0, at1;
              if (ok2d) {
                constexpr int kLoadH = (MC + 1) & ~1;
                esimd::simd<uint16_t, 2 * kLoadH * 16> u = esimd::load_2d<uint16_t, 16, kLoadH, 2>(
                    xg16, static_cast<unsigned>(KD * 2 - 1), static_cast<unsigned>(MC - 1), static_cast<unsigned>(x_ld * 2 - 1), kx, 0);
                esimd::simd<bf16, 2 * kLoadH * 16> ab = u.template bit_cast_view<bf16>().read();
                at0 = ab.template select<MC * 16, 1>(0).read();
                at1 = ab.template select<MC * 16, 1>(kLoadH * 16).read();
              } else {
#pragma unroll
                for (int r = 0; r < MC; ++r) {
                  esimd::simd<bf16, 32> vr = esimd::block_load<bf16, 32>(xg + static_cast<size_t>(r) * x_ld + kx);
                  at0.template select<16, 1>(r * 16) = vr.template select<16, 1>(0);
                  at1.template select<16, 1>(r * 16) = vr.template select<16, 1>(16);
                }
              }
              c = xmx::dpas<8, MC, float, float, bf16, bf16>(c, widen_i8_call(w_cur.template select<CE, 1>(0).read()), at0);
              c = xmx::dpas<8, MC, float, float, bf16, bf16>(c, widen_i8_call(w_cur.template select<CE, 1>(CE).read()), at1);
            }
            if (has_next) w_cur = w_nxt;
          }
        }
#pragma unroll
        for (int r = 0; r < MC; ++r)
          esimd::slm_block_store<float, 16>(static_cast<uint32_t>((j * MC + r) * 16 * 4), c.template select<16, 1>(r * 16));
        esimd::barrier();
        if (j >= MC) return;
        const esimd::simd<float, 16> scale = esimd::block_load<float, 16>(ws + t * 16);
        for (int r = j; r < MC; r += KS) {
          esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(r * 16 * 4));
#pragma unroll
          for (int p = 1; p < KS; ++p)
            sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * MC + r) * 16 * 4));
          esimd::block_store<bf16, 16>(y + static_cast<size_t>(r) * y_ld + t * 16, esimd::simd<bf16, 16>(sum * scale));
        }
      });
}

// 9..16 (R=16, 2 DPAS chains), 17..32 (R=32, 4 DPAS chains), and 33..64 (R=64, 8 DPAS chains) rows in the C form
// (dense.cpp::launch_c): 512-byte double-buffered streaming weight loads widened once across all chains, hardware 2D
// block loads for A (16-row strips at R=64 to keep 128-GRF spill at 0), and parallel round-robin SLM reduction across
// all KS threads (16-row strips at KS=32, 32-row halves at R=64 KS<=16, capping SLM at 32 KB).
template <int R, int KS, bool USE_2D>
class CsaGroupMvCK;
template <int R, int KS, bool USE_2D>
sycl::event group_mv_c(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  constexpr int KD = kOaK, GK = KD / 128, CE = kDenseCallElems, NCH = R / 8;
  constexpr int HR = (KS == 32 && R >= 32) ? 16 : (R == 64 ? 32 : R);
  static_assert(GK % KS == 0 && (R == 16 || R == 32 || R == 64), "csa group_mv_c: R = 16, 32 or 64");
  const int tiles = w.n / 16, tpg = o_rank / 16, y_ld = w.n;
  const int8_t *W8 = static_cast<const int8_t *>(w.w);
  const float *ws = w.scale;
  return q.parallel_for<CsaGroupMvCK<R, KS, USE_2D>>(
      sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * HR * 16 * 4>();
        const int t = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
        const bf16 *xg = x + static_cast<size_t>(t / tpg) * KD;
        const auto *xg16 = reinterpret_cast<const uint16_t *>(xg);
        const int g0 = j * GK / KS, g1 = (j + 1) * GK / KS;
        esimd::simd<float, 128> c0(0.f), c1(0.f), c2(0.f), c3(0.f), c4(0.f), c5(0.f), c6(0.f), c7(0.f);
        auto call_bk = [&](const esimd::simd<bf16, CE> &bk, int kx) SYCL_ESIMD_FUNCTION {
          if constexpr (USE_2D) {
            if constexpr (R == 64) {
              auto step16 = [&](int y0, esimd::simd<float, 128> &ca, esimd::simd<float, 128> &cb) SYCL_ESIMD_FUNCTION {
                esimd::simd<uint16_t, 16 * 16> u = esimd::load_2d<uint16_t, 16, 16>(
                    xg16, static_cast<unsigned>(KD * 2 - 1), static_cast<unsigned>(rows - 1), static_cast<unsigned>(x_ld * 2 - 1), kx, y0);
                esimd::simd<bf16, 16 * 16> at = u.template bit_cast_view<bf16>().read();
                ca = xmx::dpas<8, 8, float, float, bf16, bf16>(ca, bk, at.template select<128, 1>(0).read());
                cb = xmx::dpas<8, 8, float, float, bf16, bf16>(cb, bk, at.template select<128, 1>(128).read());
              };
              step16(0, c0, c1);
              step16(16, c2, c3);
              step16(32, c4, c5);
              step16(48, c6, c7);
            } else {
              esimd::simd<uint16_t, R * 16> u = esimd::load_2d<uint16_t, 16, R>(
                  xg16, static_cast<unsigned>(KD * 2 - 1), static_cast<unsigned>(rows - 1), static_cast<unsigned>(x_ld * 2 - 1), kx, 0);
              esimd::simd<bf16, R * 16> at = u.template bit_cast_view<bf16>().read();
              c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, bk, at.template select<128, 1>(0).read());
              c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, bk, at.template select<128, 1>(128).read());
              if constexpr (NCH > 2) {
                c2 = xmx::dpas<8, 8, float, float, bf16, bf16>(c2, bk, at.template select<128, 1>(256).read());
                c3 = xmx::dpas<8, 8, float, float, bf16, bf16>(c3, bk, at.template select<128, 1>(384).read());
              }
            }
          } else {
            auto load8 = [&](int r0) SYCL_ESIMD_FUNCTION {
              esimd::simd<bf16, 128> a(bf16(0.f));
#pragma unroll
              for (int rr = 0; rr < 8; ++rr) {
                const int row = r0 + rr;
                if (row < rows) a.template select<16, 1>(rr * 16) = esimd::block_load<bf16, 16>(xg + static_cast<size_t>(row) * x_ld + kx);
              }
              return a;
            };
            c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, bk, load8(0));
            c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, bk, load8(8));
            if constexpr (NCH > 2) {
              c2 = xmx::dpas<8, 8, float, float, bf16, bf16>(c2, bk, load8(16));
              c3 = xmx::dpas<8, 8, float, float, bf16, bf16>(c3, bk, load8(24));
            }
            if constexpr (NCH > 4) {
              c4 = xmx::dpas<8, 8, float, float, bf16, bf16>(c4, bk, load8(32));
              c5 = xmx::dpas<8, 8, float, float, bf16, bf16>(c5, bk, load8(40));
              c6 = xmx::dpas<8, 8, float, float, bf16, bf16>(c6, bk, load8(48));
              c7 = xmx::dpas<8, 8, float, float, bf16, bf16>(c7, bk, load8(56));
            }
          }
        };
        esimd::simd<int8_t, 2 * CE> w_cur =
            esimd::block_load<int8_t, 2 * CE>(W8 + (static_cast<size_t>(g0) * tiles + t) * (kDenseCalls * CE), kStreamL1L2);
#pragma unroll 1
        for (int gk = g0; gk < g1; ++gk) {
          const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (kDenseCalls * CE);
          const int8_t *nblk = W8 + (static_cast<size_t>(gk + 1) * tiles + t) * (kDenseCalls * CE);
#pragma unroll
          for (int p = 0; p < kDenseCalls / 2; ++p) {
            const bool has_next = (p + 1 < kDenseCalls / 2) || (gk + 1 < g1);
            esimd::simd<int8_t, 2 * CE> w_nxt;
            if (has_next) {
              const int8_t *np = (p + 1 < kDenseCalls / 2) ? (blk + static_cast<size_t>(p + 1) * (2 * CE)) : nblk;
              w_nxt = esimd::block_load<int8_t, 2 * CE>(np, kStreamL1L2);
            }
            call_bk(widen_i8_call(w_cur.template select<CE, 1>(0).read()), gk * 128 + p * 32);
            call_bk(widen_i8_call(w_cur.template select<CE, 1>(CE).read()), gk * 128 + p * 32 + 16);
            if (has_next) w_cur = w_nxt;
          }
        }
        const esimd::simd<float, 16> scale = esimd::block_load<float, 16>(ws + t * 16);
        auto reduce_half = [&](int r0, const esimd::simd<float, 128> &a0, const esimd::simd<float, 128> &a1,
                               const esimd::simd<float, 128> &a2, const esimd::simd<float, 128> &a3, bool two_chains) SYCL_ESIMD_FUNCTION {
          if (r0 > 0) esimd::barrier();
          const uint32_t joff = static_cast<uint32_t>(j * HR * 16 * 4);
          esimd::slm_block_store<float, 128>(joff, a0);
          esimd::slm_block_store<float, 128>(joff + 128u * 4u, a1);
          if (!two_chains) {
            esimd::slm_block_store<float, 128>(joff + 256u * 4u, a2);
            esimd::slm_block_store<float, 128>(joff + 384u * 4u, a3);
          }
          esimd::barrier();
          for (int r = j; r < HR && r0 + r < rows; r += KS) {
            esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(r * 16 * 4));
#pragma unroll
            for (int p = 1; p < KS; ++p)
              sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * HR + r) * 16 * 4));
            esimd::block_store<bf16, 16>(y + static_cast<size_t>(r0 + r) * y_ld + t * 16, esimd::simd<bf16, 16>(sum * scale));
          }
        };
        if constexpr (HR == 16 && NCH == 4) {
          reduce_half(0, c0, c1, c0, c1, true);
          reduce_half(16, c2, c3, c2, c3, true);
        } else if constexpr (HR == 16 && NCH == 8) {
          reduce_half(0, c0, c1, c0, c1, true);
          reduce_half(16, c2, c3, c2, c3, true);
          reduce_half(32, c4, c5, c4, c5, true);
          reduce_half(48, c6, c7, c6, c7, true);
        } else if constexpr (HR == 32 && NCH == 8) {
          reduce_half(0, c0, c1, c2, c3, false);
          reduce_half(32, c4, c5, c6, c7, false);
        } else {
          reduce_half(0, c0, c1, c2, c3, NCH == 2);
        }
      });
}

template <int KS>
sycl::event group_mv_ks(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  const bool ok2d = reinterpret_cast<uintptr_t>(x) % 64 == 0 && (x_ld * 2) % 32 == 0 && x_ld >= 32;
  if (rows == 1) return group_mv_small<1, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 2) return group_mv_small<2, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 3) return group_mv_small<3, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 4) return group_mv_small<4, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 5) return group_mv_small<5, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 6) return group_mv_small<6, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 7) return group_mv_small<7, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows == 8) return group_mv_small<8, KS>(q, w, o_rank, x, x_ld, y, ok2d);
  if (rows <= 16)
    return ok2d ? group_mv_c<16, KS, true>(q, rows, w, o_rank, x, x_ld, y)
                : group_mv_c<16, KS, false>(q, rows, w, o_rank, x, x_ld, y);
  if (rows <= 32)
    return ok2d ? group_mv_c<32, KS, true>(q, rows, w, o_rank, x, x_ld, y)
                : group_mv_c<32, KS, false>(q, rows, w, o_rank, x, x_ld, y);
  if (ok2d) return group_mv_c<64, KS, true>(q, rows, w, o_rank, x, x_ld, y);
  group_mv_c<32, KS, false>(q, kStepRows32, w, o_rank, x, x_ld, y);
  return group_mv_c<32, KS, false>(q, rows - kStepRows32, w, o_rank, x + static_cast<size_t>(kStepRows32) * x_ld, x_ld,
                                   y + static_cast<size_t>(kStepRows32) * w.n);
}

sycl::event group_mv_dispatch(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  if (rows < 1 || rows > kCsaMaxRows) throw std::invalid_argument("csa_proj_out: rows 1..64");
  const int ks = oa_ks(w.n / 16, rows);
  if (ks >= 32) return group_mv_ks<32>(q, rows, w, o_rank, x, x_ld, y);
  if (ks >= 16) return group_mv_ks<16>(q, rows, w, o_rank, x, x_ld, y);
  return group_mv_ks<8>(q, rows, w, o_rank, x, x_ld, y);
}

}  // namespace

sycl::event csa_proj_a(sycl::queue &q, const CsaShape &s, int rows, const csa_bf16 *x, const CsaWeights &w, const CsaScratch &sc) {
  if (w.a.n != s.q_rank + kL || w.a.k != s.hidden || !sc.ya) throw std::invalid_argument("csa_proj_a: Wa shape or ya missing");
  return dense_gemm(q, rows, x, streamed(w.a), sc.ya);
}

sycl::event csa_proj_q(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int rows, const CsaWeights &w, const CsaScratch &sc) {
  if (w.qb.n != tp.hq(s) * kL || w.qb.k != s.q_rank || !sc.qr || !sc.yq) throw std::invalid_argument("csa_proj_q: Wqb shape or scratch missing");
  return dense_gemm(q, rows, sc.qr, streamed(w.qb), sc.yq);
}

CsaProjOut csa_proj_out(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int rows, const CsaWeights &w, const CsaScratch &sc,
                        const PairWire *wire, int wire_parity, csa_bf16 *out) {
  const int hq = tp.hq(s), ng = hq / kG;
  if (w.oa.kind != DenseKind::i8 || !w.oa.valid() || w.oa.n != ng * s.o_rank || w.oa.k != kOaK || s.o_rank % 16 || w.ob.n != s.hidden ||
      w.ob.k != ng * s.o_rank)
    throw std::invalid_argument("csa_proj_out: Woa / Wob shapes do not match the shape");
  if (!sc.ol || !sc.oa || !sc.partial || !out) throw std::invalid_argument("csa_proj_out: missing scratch buffers");
  CsaProjOut e;
  e.oa = group_mv_dispatch(q, rows, w.oa, s.o_rank, sc.ol, hq * kL, sc.oa);
  e.ob = dense_gemm(q, rows, sc.oa, streamed(w.ob), sc.partial);
  e.reduce = sc.defer_sum && !wire ? e.ob : pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

}  // namespace xenithium::kernels
