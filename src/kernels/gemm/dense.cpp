// Changed by khr0za.
#include "xenithium/kernels/gemm/dense.hpp"

#include <algorithm>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/gemm/w8g32.hpp"
#include "xenithium/kernels/tile/rot_quant.hpp"
#include "xenithium/util/dec_ab.hpp"

namespace xenithium::kernels::updense {
int dense_auto_ksplit(int n, int k);
sycl::event dense_gemm_m4(sycl::queue &q, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, float *y, int ksplit);
sycl::event dense_gemm(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, float *y, int ksplit);
}  // namespace xenithium::kernels::updense

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kW = 16;                        // columns per tile = DPAS exec width
constexpr int kKCall = 16;                    // k per bf16 DPAS call
constexpr int kCallElems = kDenseCallElems;   // 256
constexpr int kGroup = 128;
constexpr int kMaxKSplit = 16, kMinItems = 1024, kNoSplitTiles = 768;
constexpr size_t kAutoStreamBytes = 2ull << 20;  // stream single-use >= 2 MiB decode matrices past L2

// The weight loads' cache hints: cached through L1/L2, or streamed past L1/L2 (L1 streaming + L2 uncached)
// so single-use decode matrices do not evict hot activations, KV windows, or FP32 logits from the 24 MiB L2.
constexpr auto kStreamL1L2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                               esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
// The 1-8-row shapes take DenseWeights::l2 or auto-stream at 2 MiB.
// The 16-row C form has a separate opt-in for single-use CSA projections.
constexpr int kStreamMaxShape = 8;

// Exact int8 -> bf16 widening in two 128-element halves to halve live FP32 GRF pressure (8 GRFs vs 16 GRFs).
inline esimd::simd<bf16, kCallElems> widen_i8_call(esimd::simd<int8_t, kCallElems> c) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kCallElems> b;
  const esimd::simd<float, kCallElems / 2> f0 = c.template select<kCallElems / 2, 1>(0);
  b.template select<kCallElems / 2, 1>(0) = f0;
  const esimd::simd<float, kCallElems / 2> f1 = c.template select<kCallElems / 2, 1>(kCallElems / 2);
  b.template select<kCallElems / 2, 1>(kCallElems / 2) = f1;
  return b;
}

template <bool STREAM = false>
inline esimd::simd<int8_t, 2 * kCallElems> load_i8_pair(const void *w, size_t elem) SYCL_ESIMD_FUNCTION {
  if constexpr (STREAM) return esimd::block_load<int8_t, 2 * kCallElems>(static_cast<const int8_t *>(w) + elem, kStreamL1L2);
  else return esimd::block_load<int8_t, 2 * kCallElems>(static_cast<const int8_t *>(w) + elem);
}

// One 16-k call's weights as bf16 (VNNI order). STREAM: L1 streaming + L2 uncached.
template <DenseKind KIND, bool STREAM = false>
inline esimd::simd<bf16, kCallElems> load_call(const void *w, size_t elem) SYCL_ESIMD_FUNCTION {
  if constexpr (KIND == DenseKind::bf16) {
    if constexpr (STREAM) return esimd::block_load<bf16, kCallElems>(static_cast<const bf16 *>(w) + elem, kStreamL1L2);
    else return esimd::block_load<bf16, kCallElems>(static_cast<const bf16 *>(w) + elem);
  } else {
    esimd::simd<int8_t, kCallElems> c;
    if constexpr (STREAM) c = esimd::block_load<int8_t, kCallElems>(static_cast<const int8_t *>(w) + elem, kStreamL1L2);
    else c = esimd::block_load<int8_t, kCallElems>(static_cast<const int8_t *>(w) + elem);
    return widen_i8_call(c);
  }
}

// Xe2 2D A loads need a 64-byte aligned base, >= 64-byte surface width/pitch (k >= 32), and 32-byte pitch alignment.
bool a2d_ok(const bf16 *x, int k) { return reinterpret_cast<uintptr_t>(x) % 64 == 0 && k >= 32 && (k * 2) % 32 == 0; }

// M: the kernel's row shape (kernels/rows.hpp: 4, 8 or 16). Every row's sum is formed alone in the
// systolic array over the same k order, so row r of an 8-row launch == row r of a 4-row one. 16 rows run
// as two 8-row halves of one work-group (launch()).
template <int M, DenseKind KIND, int KS, bool RQ, int MC, bool STREAM>
class DenseM4;


// RQ: the launch also runs a RotQuantJob (rot_quant.hpp, 128-blocks) in extra work-groups
// after the GEMM's tiles: the decode MoE's x rotate + quantise rides in the router's launch.
// STREAM: weight loads stream past L1/L2 (L1 streaming + L2 uncached; 1-8-row shapes only).
template <int M, DenseKind KIND, int KS, bool RQ = false, int MC = M, bool STREAM = false>
sycl::event launch(sycl::queue &q, const bf16 *xin, const DenseWeights &dw, float *yout, RotQuantJob rq = {}) {
  static_assert(!STREAM || M <= kStreamMaxShape, "dense: weights past L2 at the 1-8-row shapes only");
  const int n = dw.n, k = dw.k, tiles = n / kW, groups = k / kGroup, tail = (k % kGroup) / kKCall;
  const void *w = dw.w;
  const float *scale = dw.scale;
  // The 16-row shape is two halves of 8 rows in one work-group (items [half][part]): each half runs the
  // 8-row body on its rows over the same k split, so row r's bits are its 8-row bits; the halves read the same weight
  // tiles at the same time (the second from L1). The 32-row shape is four such 8-row quarters (KS <= 16:
  // the work-group holds 4 KS items; at KS 32 dense_gemm runs two 16-row launches).
  constexpr int HS = MC > 16 ? 4 : MC > 8 ? 2 : 1;
  static_assert(MC % HS == 0 && MC / HS <= 8, "dense: 16- / 32-row shapes run 8-row halves / quarters");
  constexpr int kM = MC / HS;  // rows computed per item (y rows >= MC are not written)
  constexpr int kAcc = kM * kW;
  // Pack multiple tiles per work-group at small KS (HS == 1, !RQ) so Xe2 never throttles on per-core WG-slot caps
  // (e.g. KS == 1 lm_head: 16 tiles/WG instead of 1-thread WGs) and co-scheduled tiles share x in L1.
  constexpr int kTilesWg = (!RQ && HS == 1) ? (KS == 1 ? 16 : KS == 2 ? 4 : KS == 4 ? 2 : 1) : 1;
  constexpr int kWgItems = kTilesWg * KS * HS;
  const int tile_wgs = (tiles + kTilesWg - 1) / kTilesWg;
  const size_t rq_nb = RQ ? static_cast<size_t>(rq.cols / kGroup) : 0, rq_n = RQ ? static_cast<size_t>(rq.rows) * rq_nb : 0;
  const int rq_wgs = RQ ? static_cast<int>((rq_n + kWgItems - 1) / kWgItems) : 0;
  const bool ok2d = (kM >= 2) && (KIND != DenseKind::i2) && a2d_ok(xin, k);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DenseM4<M, KIND, KS, RQ, MC, STREAM>>(
        sycl::nd_range<1>(static_cast<size_t>(tile_wgs + rq_wgs) * kWgItems, kWgItems),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
          if constexpr (KS > 1) esimd::slm_init<kTilesWg * HS * KS * kAcc * sizeof(float)>();
          const int grp = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
          if constexpr (RQ) {
            if (grp >= tile_wgs) {  // uniform per work-group (kTilesWg == 1 when RQ)
              const size_t id = static_cast<size_t>(grp - tile_wgs) * kWgItems + lid;
              if (id < rq_n) {
                if (rq.rot) rot_quant_item<kGroup, true>(rq.src, rq.ld, rq.dst, rq.scl, id, rq_nb);
                else rot_quant_item<kGroup, false>(rq.src, rq.ld, rq.dst, rq.scl, id, rq_nb);
              }
              return;
            }
          }
          const int tw = kTilesWg > 1 ? lid / KS : 0;
          const int t = grp * kTilesWg + tw;
          const int half = HS > 1 ? lid / KS : 0;
          const int part = lid % KS;
          const bool active = (kTilesWg == 1) || (t < tiles);
          if constexpr (KS == 1 && kTilesWg > 1) {
            if (!active) return;  // no barrier when KS == 1
          }
          const bf16 *x = xin + static_cast<size_t>(half) * kM * k;
          const auto *x16 = reinterpret_cast<const uint16_t *>(x);
          float *y = yout + static_cast<size_t>(half) * kM * n;
          const uint32_t slm0 = static_cast<uint32_t>((half * kTilesWg + tw) * KS * kAcc * sizeof(float));
          const int g0 = part * groups / KS, g1 = (part + 1) * groups / KS;
          esimd::simd<float, kAcc> acc(0.f);
          if (active) {
            if constexpr (KIND == DenseKind::i2) {
              for (int g = g0; g < g1; ++g) {
                esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
                for (int r = 0; r < kM; ++r)
                  a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(r) * k + g * kGroup);
                const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
                esimd::simd<float, kAcc> ag(0.f);
#pragma unroll
                for (int j = 0; j < kDenseCalls; ++j) {
                  esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
                  for (int r = 0; r < kM; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * kGroup + j * kKCall);
                  const esimd::simd<uint8_t, kCallElems / 4> b =
                      esimd::block_load<uint8_t, kCallElems / 4>(static_cast<const uint8_t *>(w) + (base + j * kCallElems) / 4);
                  esimd::simd<float, kCallElems> f;
#pragma unroll
                  for (int p = 0; p < 4; ++p) {
                    const esimd::simd<uint8_t, kCallElems / 4> c = (b >> static_cast<uint8_t>(2 * p)) & static_cast<uint8_t>(3);
                    f.template select<kCallElems / 4, 4>(p) = esimd::simd<float, kCallElems / 4>(c) - 1.5f;
                  }
                  ag = xmx::dpas<8, kM, float, float, bf16, bf16>(ag, esimd::simd<bf16, kCallElems>(f), at);
                }
                const esimd::simd<float, kW> sv = esimd::block_load<float, kW>(scale + static_cast<size_t>(g) * n + t * kW);
#pragma unroll
                for (int r = 0; r < kM; ++r) acc.template select<kW, 1>(r * kW) += ag.template select<kW, 1>(r * kW) * sv;
              }
            } else if constexpr (KIND == DenseKind::i8) {
              // 512-byte double-buffered weight loads (2 DPAS calls per load, 4 LSC loads/group, zero prefetches)
              // paired with hardware 2D A loads (kM >= 2) or one 256-byte A load/group (kM == 1).
              if (g0 < g1) {
                esimd::simd<int8_t, 2 * kCallElems> w_cur =
                    load_i8_pair<STREAM>(w, (static_cast<size_t>(g0) * tiles + t) * (kDenseCalls * kCallElems));
                for (int g = g0; g < g1; ++g) {
                  esimd::simd<bf16, kGroup> a1;
                  if constexpr (kM == 1) a1 = esimd::block_load<bf16, kGroup>(x + g * kGroup);
                  const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
                  const size_t next_g_base = (static_cast<size_t>(g + 1) * tiles + t) * (kDenseCalls * kCallElems);
#pragma unroll
                  for (int p = 0; p < kDenseCalls / 2; ++p) {
                    const bool has_next = (p + 1 < kDenseCalls / 2) || (g + 1 < g1);
                    esimd::simd<int8_t, 2 * kCallElems> w_nxt;
                    if (has_next) {
                      const size_t ne = (p + 1 < kDenseCalls / 2) ? (base + static_cast<size_t>(p + 1) * (2 * kCallElems)) : next_g_base;
                      w_nxt = load_i8_pair<STREAM>(w, ne);
                    }
                    const int k0 = g * kGroup + p * (2 * kKCall);
                    if constexpr (kM == 1) {
                      acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                          acc, widen_i8_call(w_cur.template select<kCallElems, 1>(0).read()),
                          a1.template select<kKCall, 1>(p * (2 * kKCall)).read());
                      acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                          acc, widen_i8_call(w_cur.template select<kCallElems, 1>(kCallElems).read()),
                          a1.template select<kKCall, 1>(p * (2 * kKCall) + kKCall).read());
                    } else {
                      esimd::simd<bf16, kM * kKCall> at0, at1;
                      if (ok2d) {
                        constexpr int kLoadH = (kM + 1) & ~1;
                        esimd::simd<uint16_t, 2 * kLoadH * kKCall> u = esimd::load_2d<uint16_t, kKCall, kLoadH, 2>(
                            x16, static_cast<unsigned>(k * 2 - 1), static_cast<unsigned>(kM - 1), static_cast<unsigned>(k * 2 - 1), k0, 0);
                        esimd::simd<bf16, 2 * kLoadH * kKCall> ab = u.template bit_cast_view<bf16>().read();
                        at0 = ab.template select<kM * kKCall, 1>(0).read();
                        at1 = ab.template select<kM * kKCall, 1>(kLoadH * kKCall).read();
                      } else {
#pragma unroll
                        for (int r = 0; r < kM; ++r) {
                          esimd::simd<bf16, 2 * kKCall> vr = esimd::block_load<bf16, 2 * kKCall>(x + static_cast<size_t>(r) * k + k0);
                          at0.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(0);
                          at1.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(kKCall);
                        }
                      }
                      acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(0).read()), at0);
                      acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, widen_i8_call(w_cur.template select<kCallElems, 1>(kCallElems).read()), at1);
                    }
                    if (has_next) w_cur = w_nxt;
                  }
                }
              }
            } else {
              // bf16: each 16-k call is already a 512-byte LSC block load; double-buffer across calls and groups.
              if (g0 < g1) {
                esimd::simd<bf16, kCallElems> b_cur =
                    load_call<DenseKind::bf16, STREAM>(w, (static_cast<size_t>(g0) * tiles + t) * (kDenseCalls * kCallElems));
                for (int g = g0; g < g1; ++g) {
                  esimd::simd<bf16, kGroup> a1;
                  if constexpr (kM == 1) a1 = esimd::block_load<bf16, kGroup>(x + g * kGroup);
                  const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
                  const size_t next_g_base = (static_cast<size_t>(g + 1) * tiles + t) * (kDenseCalls * kCallElems);
#pragma unroll
                  for (int p = 0; p < kDenseCalls / 2; ++p) {
                    const int j0 = p * 2, j1 = p * 2 + 1;
                    const int k0 = g * kGroup + j0 * kKCall;
                    esimd::simd<bf16, kM * kKCall> at0, at1;
                    if constexpr (kM == 1) {
                      at0 = a1.template select<kKCall, 1>(j0 * kKCall);
                      at1 = a1.template select<kKCall, 1>(j1 * kKCall);
                    } else if (ok2d) {
                      constexpr int kLoadH = (kM + 1) & ~1;
                      esimd::simd<uint16_t, 2 * kLoadH * kKCall> u = esimd::load_2d<uint16_t, kKCall, kLoadH, 2>(
                          x16, static_cast<unsigned>(k * 2 - 1), static_cast<unsigned>(kM - 1), static_cast<unsigned>(k * 2 - 1), k0, 0);
                      esimd::simd<bf16, 2 * kLoadH * kKCall> ab = u.template bit_cast_view<bf16>().read();
                      at0 = ab.template select<kM * kKCall, 1>(0).read();
                      at1 = ab.template select<kM * kKCall, 1>(kLoadH * kKCall).read();
                    } else {
#pragma unroll
                      for (int r = 0; r < kM; ++r) {
                        esimd::simd<bf16, 2 * kKCall> vr = esimd::block_load<bf16, 2 * kKCall>(x + static_cast<size_t>(r) * k + k0);
                        at0.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(0);
                        at1.template select<kKCall, 1>(r * kKCall) = vr.template select<kKCall, 1>(kKCall);
                      }
                    }
                    esimd::simd<bf16, kCallElems> b_nxt = load_call<DenseKind::bf16, STREAM>(w, base + static_cast<size_t>(j1) * kCallElems);
                    acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b_cur, at0);
                    const bool has_next = (j1 + 1 < kDenseCalls) || (g + 1 < g1);
                    if (has_next) {
                      const size_t ne = (j1 + 1 < kDenseCalls) ? (base + static_cast<size_t>(j1 + 1) * kCallElems) : next_g_base;
                      b_cur = load_call<DenseKind::bf16, STREAM>(w, ne);
                    }
                    acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, b_nxt, at1);
                  }
                }
              }
            }
            if (KIND != DenseKind::i2 && part == KS - 1 && tail > 0) {  // i2: k % 128 == 0, no tail
              const size_t base = static_cast<size_t>(groups) * tiles * kDenseCalls * kCallElems + static_cast<size_t>(t) * tail * kCallElems;
              for (int j = 0; j < tail; ++j) {
                esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
                for (int r = 0; r < kM; ++r)
                  at.template select<kKCall, 1>(r * kKCall) =
                      esimd::block_load<bf16, kKCall>(x + static_cast<size_t>(r) * k + groups * kGroup + j * kKCall);
                acc = xmx::dpas<8, kM, float, float, bf16, bf16>(acc, load_call<KIND, STREAM>(w, base + j * kCallElems), at);
              }
            }
          }
          if constexpr (KS == 1) {
            esimd::simd<float, kW> sv(1.f);
            if constexpr (KIND == DenseKind::i8) sv = esimd::block_load<float, kW>(scale + t * kW);
#pragma unroll
            for (int r = 0; r < kM; ++r) {
              esimd::simd<float, kW> v = acc.template select<kW, 1>(r * kW);
              if constexpr (KIND == DenseKind::i8) v *= sv;
              v.copy_to(y + static_cast<size_t>(r) * n + t * kW);
            }
          } else {
            if (active) esimd::slm_block_store<float, kAcc>(slm0 + static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            if (!active) return;
            esimd::simd<float, kW> sv(1.f);
            if constexpr (KIND == DenseKind::i8) {
              if (part < kM) sv = esimd::block_load<float, kW>(scale + t * kW);
            }
            for (int r = part; r < kM; r += KS) {  // rows dealt round-robin; parts summed in order
              esimd::simd<float, kW> sum(0.f);
#pragma unroll
              for (int p = 0; p < KS; ++p) sum += esimd::slm_block_load<float, kW>(slm0 + static_cast<uint32_t>((p * kAcc + r * kW) * sizeof(float)));
              if constexpr (KIND == DenseKind::i8) sum *= sv;
              sum.copy_to(y + static_cast<size_t>(r) * n + t * kW);
            }
          }
        });
  });
}

// The "C" form of the 16- / 32-row shapes for bf16 and int8 weights. One item per (tile, k part);
// each 16-k call's weights are loaded and widened once for R / 8 DPAS chains of 8 rows, A by one 2D block load of 16 k x R
// rows per call (rows >= live read 0 and are not stored). A row's sum is the same chain over the same operands in the
// same k order as in its 8-row launch, the parts summed in part order: the same bits. The halves / quarters form above
// loads and widens the tile once per half or quarter.
template <DenseKind KIND, int KS, int R, bool STREAM>
class DenseC;
template <DenseKind KIND, int KS, int R, bool STREAM = false>
sycl::event launch_c(sycl::queue &q, int live, const bf16 *xin, const DenseWeights &dw, float *yout) {
  static_assert(R == 16 || R == 32 || R == 64, "dense C form: 16, 32 or 64 rows");
  // 64 rows = eight 8-row chains on each widened call (one weight read for the step),
  // A in two 32-row 2D loads (the 2D block's height limit), the k parts reduced per 32-row half (SLM).
  const int n = dw.n, k = dw.k, tiles = n / kW, groups = k / kGroup, tail = (k % kGroup) / kKCall;
  const void *w = dw.w;
  const float *scale = dw.scale;
  constexpr int NCH = R / 8;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DenseC<KIND, KS, R, STREAM>>(sycl::nd_range<1>(static_cast<size_t>(tiles) * KS, KS), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      if constexpr (KS > 1) esimd::slm_init<KS * (R > 32 ? 32 : R) * kW * sizeof(float)>();
      const int t = static_cast<int>(it.get_group(0)), part = static_cast<int>(it.get_local_id(0));
      const auto *x16 = reinterpret_cast<const uint16_t *>(xin);
      const int g0 = part * groups / KS, g1 = (part + 1) * groups / KS;
      esimd::simd<float, 8 * kW> c0(0.f), c1(0.f), c2(0.f), c3(0.f), c4(0.f), c5(0.f), c6(0.f), c7(0.f);
      constexpr int kLR = R > 32 ? 32 : R;  // rows of one 2D A load
      auto call = [&](size_t elem, int k0) SYCL_ESIMD_FUNCTION {
        const esimd::simd<bf16, kCallElems> b = load_call<KIND, STREAM>(w, elem);
        {
          esimd::simd<uint16_t, kLR * kKCall> u = esimd::load_2d<uint16_t, kKCall, kLR>(x16, k * 2 - 1, live - 1, k * 2 - 1, k0, 0);
          esimd::simd<bf16, kLR * kKCall> at = u.template bit_cast_view<bf16>().read();
          c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, at.template select<8 * kKCall, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, b, at.template select<8 * kKCall, 1>(8 * kKCall).read());
          if constexpr (NCH > 2) {
            c2 = xmx::dpas<8, 8, float, float, bf16, bf16>(c2, b, at.template select<8 * kKCall, 1>(16 * kKCall).read());
            c3 = xmx::dpas<8, 8, float, float, bf16, bf16>(c3, b, at.template select<8 * kKCall, 1>(24 * kKCall).read());
          }
        }
        if constexpr (NCH > 4) {
          esimd::simd<uint16_t, kLR * kKCall> u = esimd::load_2d<uint16_t, kKCall, kLR>(x16, k * 2 - 1, live - 1, k * 2 - 1, k0, 32);
          esimd::simd<bf16, kLR * kKCall> at = u.template bit_cast_view<bf16>().read();
          c4 = xmx::dpas<8, 8, float, float, bf16, bf16>(c4, b, at.template select<8 * kKCall, 1>(0).read());
          c5 = xmx::dpas<8, 8, float, float, bf16, bf16>(c5, b, at.template select<8 * kKCall, 1>(8 * kKCall).read());
          c6 = xmx::dpas<8, 8, float, float, bf16, bf16>(c6, b, at.template select<8 * kKCall, 1>(16 * kKCall).read());
          c7 = xmx::dpas<8, 8, float, float, bf16, bf16>(c7, b, at.template select<8 * kKCall, 1>(24 * kKCall).read());
        }
      };
      for (int g = g0; g < g1; ++g) {
        if (g + 1 < g1) {
          constexpr int kEB = KIND == DenseKind::bf16 ? 2 : 1, kBytes = kDenseCalls * kCallElems * kEB;
          const uint8_t *nb = static_cast<const uint8_t *>(w) + ((static_cast<size_t>(g) + 1) * tiles + t) * (kDenseCalls * kCallElems) * kEB;
#pragma unroll
          for (int j = 0; j < kBytes / 256; ++j) {
            const auto *next = reinterpret_cast<const uint32_t *>(nb + j * 256);
            // Match the demand load so the prefetch also bypasses L2 for single-use weights.
            if constexpr (STREAM) esimd::prefetch<uint32_t, 64>(next, kStreamL1L2);
            else esimd::prefetch<uint32_t, 64>(next, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                                       esimd::cache_hint_L2<esimd::cache_hint::cached>});
          }
        }
        const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
#pragma unroll
        for (int j = 0; j < kDenseCalls; ++j) call(base + j * kCallElems, g * kGroup + j * kKCall);
      }
      if (part == KS - 1) {
        const size_t base = static_cast<size_t>(groups) * tiles * kDenseCalls * kCallElems + static_cast<size_t>(t) * tail * kCallElems;
        for (int j = 0; j < tail; ++j) call(base + j * kCallElems, groups * kGroup + j * kKCall);
      }
      auto store = [&](int r, esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
        if constexpr (KIND == DenseKind::i8) v *= esimd::block_load<float, kW>(scale + t * kW);
        v.copy_to(yout + static_cast<size_t>(r) * n + t * kW);
      };
      // rows [r0, r0 + HR) from four (or two) chains: stored, or the k parts summed in part order
      constexpr int HR = R > 32 ? 32 : R, kHAcc = HR * kW;
      auto finish = [&](int r0, const esimd::simd<float, 8 * kW> &a0, const esimd::simd<float, 8 * kW> &a1, const esimd::simd<float, 8 * kW> &a2,
                        const esimd::simd<float, 8 * kW> &a3) SYCL_ESIMD_FUNCTION {
        esimd::simd<float, kHAcc> acc;
        acc.template select<8 * kW, 1>(0) = a0;
        acc.template select<8 * kW, 1>(8 * kW) = a1;
        if constexpr (HR > 16) {
          acc.template select<8 * kW, 1>(16 * kW) = a2;
          acc.template select<8 * kW, 1>(24 * kW) = a3;
        }
        if constexpr (KS == 1) {
#pragma unroll
          for (int r = 0; r < HR; ++r)
            if (r0 + r < live) store(r0 + r, acc.template select<kW, 1>(r * kW));
        } else {
          if (r0 > 0) esimd::barrier();  // the last half's sums are read: the slots are free again
          esimd::slm_block_store<float, kHAcc>(static_cast<uint32_t>(part * kHAcc * sizeof(float)), acc);
          esimd::barrier();
          for (int r = part; r0 + r < live && r < HR; r += KS) {  // rows dealt round-robin; parts summed in order
            esimd::simd<float, kW> sum(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) sum += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kHAcc + r * kW) * sizeof(float)));
            store(r0 + r, sum);
          }
        }
      };
      finish(0, c0, c1, c2, c3);
      if constexpr (NCH > 4) finish(32, c4, c5, c6, c7);
    });
  });
}
// The i2 weights (the screening lm_head, the draft head) at 17-64 rows, k split 1, in one launch. One item holds
// 32 rows as four 8-row chains on each widened call. 33-64 rows add a second item per tile in the same work-group, which
// reads the same weights through L1 / L2 at the same time. launch<8, i2, 1>'s sums per row: a group's 8 calls from
// zero, then acc += group sum * scale, in group order. Keep that order: row r's bits are its 8-row bits.
// Registers: 32 (acc) + 32 (group sums) + 8 (codes) + 8 (B) + 16 (A, or the fp32 levels) = 96 of 128.
class DenseI2Wide;
inline void fold_i2(esimd::simd<float, 8 * kW> &acc, esimd::simd<float, 8 * kW> ag, esimd::simd<float, kW> sv) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int r = 0; r < 8; ++r) acc.template select<kW, 1>(r * kW) += ag.template select<kW, 1>(r * kW) * sv;
}
inline void store_i2(float *y, int n, int live, const esimd::simd<float, 8 * kW> acc) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 8 * kW> a = acc;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r < live) {
      esimd::simd<float, kW> v = a.template select<kW, 1>(r * kW);
      v.copy_to(y + static_cast<size_t>(r) * n);
    }
  }
}
sycl::event launch_i2_wide(sycl::queue &q, int rows, const bf16 *xin, const DenseWeights &dw, float *yout) {
  constexpr int kHalfRows = 32, kItems = 16, kGroupBytes = kDenseCalls * kCallElems / 4;  // 512 bytes per tile and group
  const int n = dw.n, k = dw.k, tiles = n / kW, groups = k / kGroup, halves = rows > kHalfRows ? 2 : 1;
  const auto *w = static_cast<const uint8_t *>(dw.w);
  const float *scale = dw.scale;
  const size_t items = static_cast<size_t>(tiles) * halves, global = (items + kItems - 1) / kItems * kItems;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DenseI2Wide>(sycl::nd_range<1>(global, kItems), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
      const size_t id = it.get_global_id(0);
      if (id >= items) return;  // no barrier in this kernel
      const int t = static_cast<int>(id / halves), half = static_cast<int>(id % halves);
      const int live = half == 0 ? (rows < kHalfRows ? rows : kHalfRows) : rows - kHalfRows;
      const auto *x16 = reinterpret_cast<const uint16_t *>(xin + static_cast<size_t>(half) * kHalfRows * k);
      esimd::simd<float, 8 * kW> c0(0.f), c1(0.f), c2(0.f), c3(0.f);
      for (int g = 0; g < groups; ++g) {
        const uint8_t *wg = w + (static_cast<size_t>(g) * tiles + t) * kGroupBytes;
        if (g + 1 < groups) {
          const uint8_t *nb = wg + static_cast<size_t>(tiles) * kGroupBytes;
#pragma unroll
          for (int j = 0; j < kGroupBytes / 256; ++j)
            esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(nb + j * 256),
                                          esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
        }
        esimd::simd<uint8_t, kGroupBytes> codes = esimd::block_load<uint8_t, kGroupBytes>(wg);
        esimd::simd<float, 8 * kW> a0(0.f), a1(0.f), a2(0.f), a3(0.f);
#pragma unroll
        for (int j = 0; j < kDenseCalls; ++j) {
          esimd::simd<uint8_t, kCallElems / 4> b = codes.template select<kCallElems / 4, 1>(j * (kCallElems / 4));
          esimd::simd<float, kCallElems> f;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const esimd::simd<uint8_t, kCallElems / 4> c = (b >> static_cast<uint8_t>(2 * p)) & static_cast<uint8_t>(3);
            f.template select<kCallElems / 4, 4>(p) = esimd::simd<float, kCallElems / 4>(c) - 1.5f;
          }
          const esimd::simd<bf16, kCallElems> bw(f);
          esimd::simd<uint16_t, kHalfRows * kKCall> u =
              esimd::load_2d<uint16_t, kKCall, kHalfRows>(x16, k * 2 - 1, live - 1, k * 2 - 1, g * kGroup + j * kKCall, 0);
          esimd::simd<bf16, kHalfRows * kKCall> at = u.template bit_cast_view<bf16>().read();
          a0 = xmx::dpas<8, 8, float, float, bf16, bf16>(a0, bw, at.template select<8 * kKCall, 1>(0).read());
          a1 = xmx::dpas<8, 8, float, float, bf16, bf16>(a1, bw, at.template select<8 * kKCall, 1>(8 * kKCall).read());
          a2 = xmx::dpas<8, 8, float, float, bf16, bf16>(a2, bw, at.template select<8 * kKCall, 1>(16 * kKCall).read());
          a3 = xmx::dpas<8, 8, float, float, bf16, bf16>(a3, bw, at.template select<8 * kKCall, 1>(24 * kKCall).read());
        }
        const esimd::simd<float, kW> sv = esimd::block_load<float, kW>(scale + static_cast<size_t>(g) * n + t * kW);
        fold_i2(c0, a0, sv);
        fold_i2(c1, a1, sv);
        fold_i2(c2, a2, sv);
        fold_i2(c3, a3, sv);
      }
      float *y = yout + static_cast<size_t>(half) * kHalfRows * n + t * kW;
      store_i2(y, n, live, c0);
      store_i2(y + static_cast<size_t>(8) * n, n, live - 8, c1);
      store_i2(y + static_cast<size_t>(16) * n, n, live - 16, c2);
      store_i2(y + static_cast<size_t>(24) * n, n, live - 24, c3);
    });
  });
}

template <DenseKind KIND, int R>
sycl::event dispatch_c(sycl::queue &q, int live, const bf16 *x, const DenseWeights &w, float *y, int ks) {
  if (ks >= 16) return launch_c<KIND, 16, R>(q, live, x, w, y);
  if (ks >= 8) return launch_c<KIND, 8, R>(q, live, x, w, y);
  if (ks >= 4) return launch_c<KIND, 4, R>(q, live, x, w, y);
  if (ks >= 2) return launch_c<KIND, 2, R>(q, live, x, w, y);
  return launch_c<KIND, 1, R>(q, live, x, w, y);
}
template <int M, DenseKind KIND, int MC = M, bool STREAM = false>
sycl::event dispatch(sycl::queue &q, const bf16 *x, const DenseWeights &w, float *y, int ks) {
  if (ks >= 32) return launch<M, KIND, 32, false, MC, STREAM>(q, x, w, y);
  if (ks >= 16) return launch<M, KIND, 16, false, MC, STREAM>(q, x, w, y);
  if (ks >= 8) return launch<M, KIND, 8, false, MC, STREAM>(q, x, w, y);
  if (ks >= 4) return launch<M, KIND, 4, false, MC, STREAM>(q, x, w, y);
  if (ks >= 2) return launch<M, KIND, 2, false, MC, STREAM>(q, x, w, y);
  return launch<M, KIND, 1, false, MC, STREAM>(q, x, w, y);
}
template <int M, DenseKind KIND, bool STREAM = false>
sycl::event dispatch_rows(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ks) {
  // A 1-3-row step computes only its live rows (DPAS repeat count = rows; row r's sum is formed
  // alone, so its bits do not change; the y rows past `rows` are not written).
  if constexpr (M == 4) {
    if (rows == 1) return dispatch<4, KIND, 1, STREAM>(q, x, w, y, ks);
    if (rows == 2) return dispatch<4, KIND, 2, STREAM>(q, x, w, y, ks);
    if (rows == 3) return dispatch<4, KIND, 3, STREAM>(q, x, w, y, ks);
  }
  // The 8-row shape likewise for 5-7 rows (3 x 2 MTP-1 rows, 5-7 plain streams).
  if constexpr (M == 8) {
    if (rows == 5) return dispatch<8, KIND, 5, STREAM>(q, x, w, y, ks);
    if (rows == 6) return dispatch<8, KIND, 6, STREAM>(q, x, w, y, ks);
    if (rows == 7) return dispatch<8, KIND, 7, STREAM>(q, x, w, y, ks);
  }
  return dispatch<M, KIND, M, STREAM>(q, x, w, y, ks);
}
// The matrix's kind and, at the 1-8-row shapes, its DenseWeights:l2.
template <int M, DenseKind KIND>
sycl::event dispatch_l2(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ks) {
  if constexpr (M <= kStreamMaxShape) {
    if (w.l2 == DenseL2::stream || w.bytes() >= kAutoStreamBytes)
      return dispatch_rows<M, KIND, true>(q, rows, x, w, y, ks);
  }
  return dispatch_rows<M, KIND>(q, rows, x, w, y, ks);
}
// bf16 weights only (the MoE router), with the extra rotate + quantise job.
template <int M>
sycl::event dispatch_rq(sycl::queue &q, const bf16 *x, const DenseWeights &w, float *y, int ks, const RotQuantJob &rq) {
  constexpr DenseKind B = DenseKind::bf16;
  if (ks >= 16) return launch<M, B, 16, true>(q, x, w, y, rq);
  if (ks >= 8) return launch<M, B, 8, true>(q, x, w, y, rq);
  if (ks >= 4) return launch<M, B, 4, true>(q, x, w, y, rq);
  if (ks >= 2) return launch<M, B, 2, true>(q, x, w, y, rq);
  return launch<M, B, 1, true>(q, x, w, y, rq);
}

template <int M>
sycl::event run(sycl::queue &q, const bf16 *x, const DenseWeights &w, float *y, int ksplit, int rows = M) {
  if (!w.valid()) throw std::invalid_argument("dense_gemm: n % 16, k % 16, weights (and int8 scales) required");
  if (ksplit <= 0) ksplit = dense_auto_ksplit(w.n, w.k);
  ksplit = std::max(1, std::min({ksplit, 32, std::max(1, w.k / kGroup)}));
  if (w.kind == DenseKind::i2) return dispatch<M, DenseKind::i2>(q, x, w, y, ksplit);
  return w.kind == DenseKind::i8 ? dispatch_l2<M, DenseKind::i8>(q, rows, x, w, y, ksplit) : dispatch_l2<M, DenseKind::bf16>(q, rows, x, w, y, ksplit);
}

}  // namespace

// dense_gemm's KS = 1 tile body (launch<M, KIND, 1, false, 1>) for one row and one listed tile per
// work-group. Keep every expression in step with launch() above: the bits are only equal while the bodies are.
template <DenseKind KIND>
class DenseTiles;
template <DenseKind KIND>
sycl::event launch_tiles(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &dw, float *y, const int32_t *list, int per_row) {
  const int n = dw.n, k = dw.k, tiles = n / kW, groups = k / kGroup, tail = (k % kGroup) / kKCall;
  const void *w = dw.w;
  const float *scale = dw.scale;
  constexpr int kTileWg = 8;
  const size_t per_pad = static_cast<size_t>((per_row + kTileWg - 1) / kTileWg) * kTileWg;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<DenseTiles<KIND>>(sycl::nd_range<2>({static_cast<size_t>(rows), per_pad}, {1, kTileWg}), [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
      const int r = static_cast<int>(it.get_group(0)), p = static_cast<int>(it.get_global_id(1));
      if (p >= per_row) return;
      const int gid = r * per_row + p;
      const int t = list[gid];
      const bf16 *xr = x + static_cast<size_t>(r) * k;
      esimd::simd<float, kW> acc(0.f);
      for (int g = 0; g < groups; ++g) {
        if (g + 1 < groups) {
          constexpr int kEB = KIND == DenseKind::bf16 ? 2 : 1, kBytes = kDenseCalls * kCallElems * kEB;
          const uint8_t *nb = static_cast<const uint8_t *>(w) + ((static_cast<size_t>(g) + 1) * tiles + t) * (kDenseCalls * kCallElems) * kEB;
#pragma unroll
          for (int j = 0; j < kBytes / 256; ++j)
            esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(nb + j * 256),
                                          esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
        }
        esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(xr + g * kGroup);
        const size_t base = (static_cast<size_t>(g) * tiles + t) * (kDenseCalls * kCallElems);
#pragma unroll
        for (int j = 0; j < kDenseCalls; ++j) {
          esimd::simd<bf16, kKCall> at = a.template select<kKCall, 1>(j * kKCall);
          acc = xmx::dpas<8, 1, float, float, bf16, bf16>(acc, load_call<KIND>(w, base + j * kCallElems), at);
        }
      }
      {
        const size_t base = static_cast<size_t>(groups) * tiles * kDenseCalls * kCallElems + static_cast<size_t>(t) * tail * kCallElems;
        for (int j = 0; j < tail; ++j) {
          esimd::simd<bf16, kKCall> at = esimd::block_load<bf16, kKCall>(xr + groups * kGroup + j * kKCall);
          acc = xmx::dpas<8, 1, float, float, bf16, bf16>(acc, load_call<KIND>(w, base + j * kCallElems), at);
        }
      }
      if constexpr (KIND == DenseKind::i8) acc *= esimd::block_load<float, kW>(scale + t * kW);
      acc.copy_to(y + static_cast<size_t>(r) * n + t * kW);
    });
  });
}

sycl::event dense_gemm_tiles(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, const int32_t *tiles, int per_row) {
  if (rows < 1 || rows > kMaxRows || per_row < 1) throw std::invalid_argument("dense_gemm_tiles: rows 1..128, per_row >= 1");
  if (!w.valid() || w.kind == DenseKind::i2 || w.kind == DenseKind::i8g32) throw std::invalid_argument("dense_gemm_tiles: bf16 / int8 weights");
  if (dense_auto_ksplit(w.n, w.k) != 1) throw std::invalid_argument("dense_gemm_tiles: the matrix's dense_gemm splits k (not the same bits)");
  return w.kind == DenseKind::i8 ? launch_tiles<DenseKind::i8>(q, rows, x, w, y, tiles, per_row) : launch_tiles<DenseKind::bf16>(q, rows, x, w, y, tiles, per_row);
}

int dense_auto_ksplit(int n, int k) {
  if (util::dec_ab(1 | 2)) return updense::dense_auto_ksplit(n, k);
  const int tiles = n / kW, groups = std::max(1, k / kGroup);
  if (tiles >= kNoSplitTiles) return 1;
  int ks = 1;
  while (ks < kMaxKSplit && tiles * ks < kMinItems && ks * 2 <= groups) ks *= 2;
  return ks;
}

sycl::event dense_gemm_m4(sycl::queue &q, const bf16 *x, const DenseWeights &w, float *y, int ksplit) {
  if (w.kind == DenseKind::i8g32) return w8g32_gemm(q, kDenseRows, x, w, y, ksplit);
  if (util::dec_ab(1)) return updense::dense_gemm_m4(q, x, w, y, ksplit);
  return run<kDenseRows>(q, x, w, y, ksplit);
}

sycl::event dense_gemm(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("dense_gemm: rows 1.." + std::to_string(kMaxShape) + ", got " + std::to_string(rows));
  if (w.kind == DenseKind::i8g32) return w8g32_gemm(q, rows, x, w, y, ksplit);
  if (util::dec_ab(1)) return updense::dense_gemm(q, rows, x, w, y, ksplit);
  // 65-128 rows: rows 0-63, then the rest, each as its own call below (the weights are read twice).
  if (rows > kStepRows64) {
    dense_gemm(q, kStepRows64, x, w, y, ksplit);
    return dense_gemm(q, rows - kStepRows64, x + static_cast<size_t>(kStepRows64) * w.k, w, y + static_cast<size_t>(kStepRows64) * w.n, ksplit);
  }
  // 17-64 rows of i2 weights at k split 1 (the heads: 768 tiles and more): one launch.
  if (rows > kStepRows16 && w.valid() && w.kind == DenseKind::i2 && a2d_ok(x, w.k) &&
      std::min(ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit, std::max(1, w.k / kGroup)) == 1)
    return launch_i2_wide(q, rows, x, w, y);
  // 33-64 rows in the C form at 64 rows (one weight read); else (split i2, a k split above 16, an unaligned x) two
  // launches, rows 0-31 then the rest at its own shape. Each row's bits are its 8-row bits either way.
  if (rows > kStepRows32 && w.valid() && w.kind != DenseKind::i2 && a2d_ok(x, w.k)) {
    int ks = ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit;
    ks = std::max(1, std::min({ks, 32, std::max(1, w.k / kGroup)}));
    if (ks <= 16) return w.kind == DenseKind::i8 ? dispatch_c<DenseKind::i8, 64>(q, rows, x, w, y, ks) : dispatch_c<DenseKind::bf16, 64>(q, rows, x, w, y, ks);
  }
  if (rows > kStepRows32) {
    dense_gemm(q, kStepRows32, x, w, y, ksplit);
    return dense_gemm(q, rows - kStepRows32, x + static_cast<size_t>(kStepRows32) * w.k, w, y + static_cast<size_t>(kStepRows32) * w.n, ksplit);
  }
  // 9-16 rows run the 16-row shape on 16 rows (x readable and y writable for 16 rows);
  // 17-32 rows the 32-row shape on 32 rows (four 8-row quarters per work-group), or two launches (rows 0-15, then the
  // rest) where the k split is 32 (a work-group of 128 items) or the weights are split i2. Row r's bits are its 8-row bits.
  const int sh = row_shape(rows);
  // 9-32 rows of bf16 / int8 weights in the C form (one weight load and widen per call for every
  // row chain) where the k split is at most 16 and x allows the 2D loads; only the live rows of y are written
  if (sh >= 16 && w.valid() && w.kind != DenseKind::i2 && a2d_ok(x, w.k)) {
    int ks = ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit;
    ks = std::max(1, std::min({ks, 32, std::max(1, w.k / kGroup)}));
    if (ks <= 16) {
      // DeepSeek TP8/TP4 Wa, Wqb, Wob. Both chains share each widened tile
      // in registers. Stream only the explicitly marked, aligned W8 loads.
      // All 9..16 live rows use this shape. launch_c masks its surface
      // and stores to rows, including the 12-row verification bucket.
      // Match the existing split so custom partitions keep their sum order.
      if (sh == 16 && w.kind == DenseKind::i8 && w.l2 == DenseL2::stream && reinterpret_cast<uintptr_t>(w.w) % 16 == 0) {
        if (ks == 16 && w.n == 1792 && w.k == 5120) return launch_c<DenseKind::i8, 16, 16, true>(q, rows, x, w, y);
        if (ks == 2 && w.n == 8192 && w.k == 1280) return launch_c<DenseKind::i8, 2, 16, true>(q, rows, x, w, y);
        if (ks == 4 && ((w.n == 4096 && w.k == 1280) || (w.n == 5120 && (w.k == 1024 || w.k == 2048))))
          return launch_c<DenseKind::i8, 4, 16, true>(q, rows, x, w, y);
      }
      if (w.kind == DenseKind::i8) return sh == 16 ? dispatch_c<DenseKind::i8, 16>(q, rows, x, w, y, ks) : dispatch_c<DenseKind::i8, 32>(q, rows, x, w, y, ks);
      return sh == 16 ? dispatch_c<DenseKind::bf16, 16>(q, rows, x, w, y, ks) : dispatch_c<DenseKind::bf16, 32>(q, rows, x, w, y, ks);
    }
  }
  if (sh == 32) {
    int ks = ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit;
    ks = std::max(1, std::min({ks, 32, std::max(1, w.k / kGroup)}));
    if (ks <= 16 && w.kind != DenseKind::i2) return run<32>(q, x, w, y, ksplit, rows);
    run<16>(q, x, w, y, ksplit, 16);
    return dense_gemm(q, rows - 16, x + static_cast<size_t>(16) * w.k, w, y + static_cast<size_t>(16) * w.n, ksplit);
  }
  return sh == 4 ? run<4>(q, x, w, y, ksplit, rows) : sh == 8 ? run<8>(q, x, w, y, ksplit, rows) : run<16>(q, x, w, y, ksplit, rows);
}

sycl::event dense_gemm_rq(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, const RotQuantJob &rq, int ksplit) {
  if (rows < 1 || rows > kStepRows32) throw std::invalid_argument("dense_gemm_rq: rows 1..32");  // the MoE router (qwen38)
  if (!w.valid() || w.kind != DenseKind::bf16) throw std::invalid_argument("dense_gemm_rq: bf16 weights only");
  if (!rq.src || !rq.dst || !rq.scl || rq.rows < 1 || rq.cols % kGroup || rq.ld < rq.cols) throw std::invalid_argument("dense_gemm_rq: job");
  if (ksplit <= 0) ksplit = dense_auto_ksplit(w.n, w.k);
  ksplit = std::max(1, std::min({ksplit, 16, std::max(1, w.k / kGroup)}));
  const int sh = row_shape(rows);
  if (sh == 32) return dispatch_rq<32>(q, x, w, y, ksplit, rq);  // four 8-row quarters (KS <= 16)
  return sh == 4 ? dispatch_rq<4>(q, x, w, y, ksplit, rq) : sh == 8 ? dispatch_rq<8>(q, x, w, y, ksplit, rq) : dispatch_rq<16>(q, x, w, y, ksplit, rq);
}

}  // namespace xenithium::kernels
