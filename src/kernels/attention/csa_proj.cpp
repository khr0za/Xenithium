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
// [j 32 / KS, (j + 1) 32 / KS) for every row; thread 0 adds the KS partials in thread order, scales and rounds.
// RB = DPAS row blocks (rows <= 8 RB). The split is fixed: the same bits on every card.
template <int RB, int KS>
class CsaGroupMvK;
template <int RB, int KS>
sycl::event group_mv(sycl::queue &q, int rows, const DenseWeights &w, int o_rank, const bf16 *x, int x_ld, bf16 *y) {
  constexpr int KD = kOaK, GK = KD / 128, CE = kDenseCallElems;
  static_assert(GK % KS == 0, "csa group_mv: KS divides the 128-k groups");
  const int tiles = w.n / 16, tpg = o_rank / 16, y_ld = w.n;
  const int8_t *W8 = static_cast<const int8_t *>(w.w);
  const float *ws = w.scale;
  return q.parallel_for<CsaGroupMvK<RB, KS>>(sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<KS * RB * 128 * 4>();
    const int t = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    const bf16 *xg = x + static_cast<size_t>(t / tpg) * KD;
    esimd::simd<float, 128 * RB> c(0.f);
#pragma unroll 1
    for (int gk = j * GK / KS; gk < (j + 1) * GK / KS; ++gk) {
      const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (kDenseCalls * CE);
#pragma unroll
      for (int cl = 0; cl < kDenseCalls; ++cl) {
        const esimd::simd<int8_t, CE> codes = esimd::block_load<int8_t, CE>(blk + cl * CE);
        const esimd::simd<float, CE> f = codes;  // exact
        const esimd::simd<bf16, CE> bk = f;
        const int kx = gk * 128 + cl * 16;
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          esimd::simd<bf16, 128> a(0.f);
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            const int row = rb * 8 + rr;
            if (row < rows) a.template select<16, 1>(rr * 16) = esimd::block_load<bf16, 16>(xg + static_cast<size_t>(row) * x_ld + kx);
          }
          esimd::simd<float, 128> cb = c.template select<128, 1>(rb * 128);
          cb = xmx::dpas<8, 8, float, float, bf16, bf16>(cb, bk, a);
          c.template select<128, 1>(rb * 128) = cb;
        }
      }
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) esimd::slm_block_store<float, 128>(static_cast<uint32_t>((j * RB + rb) * 128 * 4), c.template select<128, 1>(rb * 128));
    esimd::barrier();
    if (j != 0) return;
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(static_cast<uint32_t>(rb * 128 * 4));
#pragma unroll
      for (int p = 1; p < KS; ++p) sum += esimd::slm_block_load<float, 128>(static_cast<uint32_t>((p * RB + rb) * 128 * 4));
      c.template select<128, 1>(rb * 128) = sum;
    }
    const esimd::simd<float, 16> scale = esimd::block_load<float, 16>(ws + t * 16);
#pragma unroll
    for (int rb = 0; rb < RB; ++rb)
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const int row = rb * 8 + rr;
        if (row < rows) {
          const esimd::simd<float, 16> v = c.template select<16, 1>(rb * 128 + rr * 16) * scale;
          esimd::block_store<bf16, 16>(y + static_cast<size_t>(row) * y_ld + t * 16, esimd::simd<bf16, 16>(v));
        }
      }
  });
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
  e.oa = rows <= 8 ? group_mv<1, kOaKs>(q, rows, w.oa, s.o_rank, sc.ol, hq * kL, sc.oa)
                   : group_mv<4, kOaKs>(q, rows, w.oa, s.o_rank, sc.ol, hq * kL, sc.oa);
  e.ob = dense_gemm(q, rows, sc.oa, w.ob, sc.partial);
  e.reduce = sc.defer_sum && !wire ? e.ob : pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

}  // namespace xenithium::kernels
