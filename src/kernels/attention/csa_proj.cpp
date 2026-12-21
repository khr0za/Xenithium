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
// Threads per tile of the Woa group product. Fixed, so the partial sums add in the same order on every card. 8 is the
// fastest at 1 row on Arc Pro B70 (8: 30.8 us, 16: 32.2, 32: 31.8).
constexpr int kOaKs = 8;

// ---- Woa: y[r][o] = bf16(scale[o] sum_k W[o][k] ol[r][(o / o_rank) 4096 + k]): each group of o_rank rows reads the
// attended values of its own 8 heads (DPAS) ------------------------------------------------------------------------------
// W packed as dense.hpp: block (128-k group gk, 16-row tile t) = 8 calls of 16 k x 16 rows in VNNI order, which widen to
// the DPAS B operand as they are. One work-group of KS threads per tile: thread j sums the 128-k groups
// [j 32 / KS, (j + 1) 32 / KS) for every live row; all KS threads reduce rows round-robin in thread order (0..KS-1),
// scale and round. Fixed KS = 8 across all row counts keeps identical bits across R=1..32 and across cards.
constexpr auto kThroughL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>};

inline void prefetch_w_group(const int8_t *w_next) SYCL_ESIMD_FUNCTION {
  constexpr int kBytes = kDenseCalls * kDenseCallElems;  // 2048 B
#pragma unroll
  for (int p = 0; p < kBytes / 256; ++p)
    esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(w_next + p * 256), kThroughL2);
}

// 1..8 rows: exact DPAS repeat count MC, A hoisted per 128-k group (one 256-B load per row), parallel SLM reduction.
template <int MC, int KS>
class CsaGroupMvSmallK;
template <int MC, int KS>
sycl::event group_mv_small(sycl::queue &q, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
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
        const int g0 = j * GK / KS, g1 = (j + 1) * GK / KS;
        esimd::simd<float, MC * 16> c(0.f);
#pragma unroll 1
        for (int gk = g0; gk < g1; ++gk) {
          if (gk + 1 < g1) prefetch_w_group(W8 + (static_cast<size_t>(gk + 1) * tiles + t) * (kDenseCalls * CE));
          esimd::simd<bf16, MC * 128> a;
#pragma unroll
          for (int r = 0; r < MC; ++r)
            a.template select<128, 1>(r * 128) = esimd::block_load<bf16, 128>(xg + static_cast<size_t>(r) * x_ld + gk * 128);
          const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (kDenseCalls * CE);
#pragma unroll
          for (int cl = 0; cl < kDenseCalls; ++cl) {
            const esimd::simd<int8_t, CE> codes = esimd::block_load<int8_t, CE>(blk + cl * CE);
            const esimd::simd<float, CE> f = codes;  // exact
            const esimd::simd<bf16, CE> bk = f;
            esimd::simd<bf16, MC * 16> at;
#pragma unroll
            for (int r = 0; r < MC; ++r) at.template select<16, 1>(r * 16) = a.template select<16, 1>(r * 128 + cl * 16);
            c = xmx::dpas<8, MC, float, float, bf16, bf16>(c, bk, at);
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

// 9..16 (R=16, 2 DPAS chains) and 17..32 (R=32, 4 DPAS chains) rows in the C form (dense.cpp::launch_c): one weight
// load + widen per 16-k call shared across all chains, one hardware 2D block load for A (zero branches/spills), and
// parallel round-robin SLM reduction across all KS threads.
template <int R, int KS, bool USE_2D>
class CsaGroupMvCK;
template <int R, int KS, bool USE_2D>
sycl::event group_mv_c(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  constexpr int KD = kOaK, GK = KD / 128, CE = kDenseCallElems, NCH = R / 8;
  static_assert(GK % KS == 0 && (R == 16 || R == 32), "csa group_mv_c: R = 16 or 32");
  const int tiles = w.n / 16, tpg = o_rank / 16, y_ld = w.n;
  const int8_t *W8 = static_cast<const int8_t *>(w.w);
  const float *ws = w.scale;
  return q.parallel_for<CsaGroupMvCK<R, KS, USE_2D>>(
      sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * R * 16 * 4>();
        const int t = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
        const bf16 *xg = x + static_cast<size_t>(t / tpg) * KD;
        const auto *xg16 = reinterpret_cast<const uint16_t *>(xg);
        const int g0 = j * GK / KS, g1 = (j + 1) * GK / KS;
        esimd::simd<float, 128> c0(0.f), c1(0.f), c2(0.f), c3(0.f);
        auto call = [&](const int8_t *wptr, int kx) SYCL_ESIMD_FUNCTION {
          const esimd::simd<int8_t, CE> codes = esimd::block_load<int8_t, CE>(wptr);
          const esimd::simd<float, CE> f = codes;  // exact
          const esimd::simd<bf16, CE> bk = f;
          if constexpr (USE_2D) {
            esimd::simd<uint16_t, R * 16> u = esimd::load_2d<uint16_t, 16, R>(
                xg16, static_cast<unsigned>(KD * 2 - 1), static_cast<unsigned>(rows - 1), static_cast<unsigned>(x_ld * 2 - 1), kx, 0);
            esimd::simd<bf16, R * 16> at = u.template bit_cast_view<bf16>().read();
            c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, bk, at.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, bk, at.template select<128, 1>(128).read());
            if constexpr (NCH > 2) {
              c2 = xmx::dpas<8, 8, float, float, bf16, bf16>(c2, bk, at.template select<128, 1>(256).read());
              c3 = xmx::dpas<8, 8, float, float, bf16, bf16>(c3, bk, at.template select<128, 1>(384).read());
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
          }
        };
#pragma unroll 1
        for (int gk = g0; gk < g1; ++gk) {
          if (gk + 1 < g1) prefetch_w_group(W8 + (static_cast<size_t>(gk + 1) * tiles + t) * (kDenseCalls * CE));
          const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (kDenseCalls * CE);
#pragma unroll
          for (int cl = 0; cl < kDenseCalls; ++cl) call(blk + cl * CE, gk * 128 + cl * 16);
        }
        const uint32_t joff = static_cast<uint32_t>(j * R * 16 * 4);
        esimd::slm_block_store<float, 128>(joff, c0);
        esimd::slm_block_store<float, 128>(joff + 128u * 4u, c1);
        if constexpr (NCH > 2) {
          esimd::slm_block_store<float, 128>(joff + 256u * 4u, c2);
          esimd::slm_block_store<float, 128>(joff + 384u * 4u, c3);
        }
        esimd::barrier();
        const esimd::simd<float, 16> scale = esimd::block_load<float, 16>(ws + t * 16);
        for (int r = j; r < rows; r += KS) {
          esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(static_cast<uint32_t>(r * 16 * 4));
#pragma unroll
          for (int p = 1; p < KS; ++p)
            sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + r) * 16 * 4));
          esimd::block_store<bf16, 16>(y + static_cast<size_t>(r) * y_ld + t * 16, esimd::simd<bf16, 16>(sum * scale));
        }
      });
}

sycl::event group_mv_dispatch(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  if (rows == 1) return group_mv_small<1, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 2) return group_mv_small<2, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 3) return group_mv_small<3, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 4) return group_mv_small<4, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 5) return group_mv_small<5, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 6) return group_mv_small<6, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 7) return group_mv_small<7, kOaKs>(q, w, o_rank, x, x_ld, y);
  if (rows == 8) return group_mv_small<8, kOaKs>(q, w, o_rank, x, x_ld, y);
  const bool ok2d = reinterpret_cast<uintptr_t>(x) % 64 == 0 && (x_ld * 2) % 32 == 0;
  if (rows <= 16)
    return ok2d ? group_mv_c<16, kOaKs, true>(q, rows, w, o_rank, x, x_ld, y)
                : group_mv_c<16, kOaKs, false>(q, rows, w, o_rank, x, x_ld, y);
  return ok2d ? group_mv_c<32, kOaKs, true>(q, rows, w, o_rank, x, x_ld, y)
              : group_mv_c<32, kOaKs, false>(q, rows, w, o_rank, x, x_ld, y);
}

}  // namespace

sycl::event csa_proj_a(sycl::queue &q, const CsaShape &s, int rows, const csa_bf16 *x, const CsaWeights &w, const CsaScratch &sc) {
  if (w.a.n != s.q_rank + kL || w.a.k != s.hidden || !sc.ya) throw std::invalid_argument("csa_proj_a: Wa shape or ya missing");
  return dense_gemm(q, rows, x, w.a, sc.ya);
}

sycl::event csa_proj_q(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int rows, const CsaWeights &w, const CsaScratch &sc) {
  if (w.qb.n != tp.hq(s) * kL || w.qb.k != s.q_rank || !sc.qr || !sc.yq) throw std::invalid_argument("csa_proj_q: Wqb shape or scratch missing");
  return dense_gemm(q, rows, sc.qr, w.qb, sc.yq);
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
  e.ob = dense_gemm(q, rows, sc.oa, w.ob, sc.partial);
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

}  // namespace xenithium::kernels
