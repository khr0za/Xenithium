// Changed by khr0za.
// Xenithium · moe_rows' FP8, i8g32 and NVFP4 gate_up and down as a work-group per block of <= kMoeBlkRows list rows of one
// expert (moe_fp8.hpp), each a template on the weight form F (MoeWeightFormat::fp8, i8g32 or nvfp4). Their own TU because they
// need 256 GRF: built in xenithium_kernels_xl (-doubleGRF).
//
// The per-segment pair (moe_fp8.cpp) runs an item per (16-row segment's 8-row half, 16-column tile): every FP8 tile is
// loaded and widened once per 8 rows, and the down items loop over only this card's two 128-k groups. Here a block's
// x / h rows are staged once in SLM as the DPAS A tiles and each thread widens a call's codes once for all the block's
// 8-row DPAS blocks, so a tile is loaded and widened once per 32 rows; gate_up's gate and up tiles, and down's pair of
// output tiles, share each call's A load. Each (row, column) keeps the per-segment kernels' chain: per 128-k group the
// eight dpas<8, 8> calls in k order from zero, then acc = fma(sum, scale * 2^8, acc) in group order; g, u, h bf16; y
// rounded to bf16. So h and y have the same bits (test-moe-fp8 compares the two). i8g32: per 32-k group the two calls from
// zero, then i8t::fold on the group's column scales. nvfp4: one chain over every group, then the matrix's multiplier.
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "nvfp4_chain.hpp"
#include "w8_rows.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/tile/fp8_tile.hpp"
#include "xenithium/kernels/tile/i8_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

constexpr int kW = 16;           // columns per tile
constexpr int kGroup = 128;      // k per scale block
constexpr int kCalls = kGroup / w4::kKPerCall;  // DPAS calls per 128-k group
constexpr int kCallBytes = fp8t::kBlockBytes / kCalls;  // one call's FP8 codes (16 k x 16 columns)
constexpr int kTile = 8 * w4::kKPerCall;  // one 8-row DPAS A tile (bf16 elements)
constexpr int kBlkRows = kMoeBlkRows;
constexpr float kWiden = fp8t::kWidenScale;  // widen gives w x 2^-8
constexpr int kFoldCalls = kCalls / i8t::kScaleGroups;  // i8g32: calls per scaled sum
// SLM of one staged 128-k group of a block's rows (the A tiles [call][8-row block][8][16], bf16).
constexpr int kGroupSlotBytes = kBlkRows * kGroup * 2;
// gate_up stages KG groups per barrier, double-buffered.
constexpr int kGuGroupsPerBarrier = 2;

// acc + a b with one rounding: each 128-k group's scaled sum joins the accumulator as one fused multiply-add, written
// out because fast fp may otherwise contract or reassociate the unrolled group loop differently per kernel (TP1's four
// down groups did) and the block and segment kernels must round alike (moe_fp8.cpp uses the same helper).
template <int N>
inline esimd::simd<float, N> fma_acc(esimd::simd<float, N> acc, esimd::simd<float, N> a, float b) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(__builtin_elementwise_fma(a.data(), esimd::simd<float, N>(b).data(), acc.data()));
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// i8g32's and nvfp4's h before its bf16 rounding, g x sigmoid(g) x u in the written order: this file's fast floating point regroups the
// operators' product, and the segment kernels (compiled precise) do not.
template <int N>
inline esimd::simd<float, N> silu_mul_ordered(esimd::simd<float, N> g, esimd::simd<float, N> u) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  const esimd::simd<float, N> s = sigmoid_v<N>(g);
  return esimd::simd<float, N>(g.data() * s.data() * u.data());
}

// NT weight blocks (one 128-k group of NT 16-column tiles at codes[0..NT)) times NRB staged 8-row A blocks: per tile and
// block `sum` ([tile][rb][8][16]) goes on over the calls [first, first + CALLS) in k order. The tiles share each call's A
// load from SLM. nvfp4: scales[tt] is tile tt's 128 scale bytes.
template <MoeWeightFormat F, int NT, int NRB, int CALLS = kCalls>
inline esimd::simd<float, NT * NRB * 8 * kW> group_dot(const uint8_t *const (&codes)[NT], uint32_t slm_a, int first = 0, esimd::simd<float, NT * NRB * 8 * kW> sum = esimd::simd<float, NT * NRB * 8 * kW>(0.f),
                                                       const uint8_t *const *scales = nullptr) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = NRB * 8 * kW;
  esimd::simd<uint8_t, NT * kNvfp4ExpertBlockScales> sb;
  if constexpr (F == MoeWeightFormat::nvfp4)
#pragma unroll
    for (int tt = 0; tt < NT; ++tt)
      sb.template select<kNvfp4ExpertBlockScales, 1>(tt * kNvfp4ExpertBlockScales) = esimd::block_load<uint8_t, kNvfp4ExpertBlockScales>(scales[tt]);
#pragma unroll
  for (int jc = first; jc < first + CALLS; ++jc) {
    esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(slm_a + static_cast<uint32_t>(jc * NRB * kTile * 2));
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      esimd::simd<bf16, kCallBytes> b;
      if constexpr (F == MoeWeightFormat::nvfp4)
        b = fp4t::expand_call(esimd::block_load<uint8_t, kFp4CallBytes>(codes[tt] + jc * kFp4CallBytes),
                              fp4t::call_scales<kW>(sb.template select<kW, 1>(tt * kNvfp4ExpertBlockScales + jc * kW).read()));
      else if constexpr (F == MoeWeightFormat::i8g32) b = i8t::widen_call(esimd::block_load<uint8_t, kCallBytes>(codes[tt] + jc * kCallBytes));
      else b = fp8t::widen<kCallBytes>(esimd::block_load<uint8_t, kCallBytes>(codes[tt] + jc * kCallBytes));
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<float, 8 * kW> c = sum.template select<8 * kW, 1>(tt * kAcc + rb * 8 * kW);
        c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, b, at.template select<kTile, 1>(rb * kTile).read());
        sum.template select<8 * kW, 1>(tt * kAcc + rb * 8 * kW) = c;
      }
    }
  }
  return sum;
}

// Stages row r of the block (a bf16 row of 128 k at src) into a group slot as the A tiles [call][rb][8][16].
template <MoeWeightFormat F, int NRB>
inline void stage_row(const bf16 *src, int r, uint32_t slot) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(src);
  if constexpr (F == MoeWeightFormat::nvfp4) a = fp4t::shift_a<kGroup>(a);
  const int rb = r / 8, rl = r % 8;
#pragma unroll
  for (int jc = 0; jc < kCalls; ++jc)
    esimd::slm_block_store<bf16, w4::kKPerCall>(slot + static_cast<uint32_t>((((jc * NRB + rb) * 8 + rl) * w4::kKPerCall) * 2),
                                               a.template select<w4::kKPerCall, 1>(jc * w4::kKPerCall));
}

// ---- gate_up: TI threads, one per 16-column tile of this card's gate and up columns ----------------------------------
template <MoeWeightFormat F, int TI, int NRB>
inline void gate_up_body(int j, int n, int p0, int H, int I, int G, const uint8_t *codes, const uint8_t *scales, const int32_t *row, const bf16 *x,
                         bf16 *hbuf) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, kMine = (R + TI - 1) / TI, KG = kGuGroupsPerBarrier;
  int rr[kMine];  // this thread's staged rows r = j, j + TI... below R (past n: the last row)
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * TI;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i)
      if (rr[i] >= 0) stage_row<F, NRB>(x + static_cast<size_t>(rr[i]) * H + g * kGroup, j + i * TI, static_cast<uint32_t>(slot * kGroupSlotBytes));
  };
  const int CB = I / kGroup, cb = j * kW / kGroup;
  esimd::simd<float, R * kW> ag(0.f), au(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)  // the next KG groups into the other half of the slots
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    constexpr int kBlock = F == MoeWeightFormat::nvfp4 ? kNvfp4ExpertBlock : kFp8TileBytes;
    const ptrdiff_t nb = static_cast<ptrdiff_t>(g) * 2 * TI + j;
    const uint8_t *bg = codes + nb * kBlock;
    const uint32_t slot = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kGroupSlotBytes);
    const uint8_t *const gu[2] = {bg, bg + static_cast<size_t>(TI) * kBlock};  // this tile's gate and up blocks
    if constexpr (F == MoeWeightFormat::nvfp4) {
      const uint8_t *const gus[2] = {fp4e::scales_of(scales, nb), fp4e::scales_of(scales, nb + TI)};
      esimd::simd<float, 2 * R * kW> sums;
      sums.template select<R * kW, 1>(0) = ag, sums.template select<R * kW, 1>(R * kW) = au;
      sums = group_dot<F, 2, NRB>(gu, slot, 0, sums, gus);
      ag = sums.template select<R * kW, 1>(0), au = sums.template select<R * kW, 1>(R * kW);
    } else if constexpr (F == MoeWeightFormat::i8g32) {
      const bf16 *gs = i8t::block_scales(scales, nb);
      esimd::simd<bf16, i8t::kBlockScales> sg = esimd::block_load<bf16, i8t::kBlockScales>(gs);
      esimd::simd<bf16, i8t::kBlockScales> su = esimd::block_load<bf16, i8t::kBlockScales>(gs + TI * i8t::kBlockScales);
#pragma unroll
      for (int i = 0; i < i8t::kScaleGroups; ++i) {
        esimd::simd<float, 2 * R * kW> sums = group_dot<F, 2, NRB, kFoldCalls>(gu, slot, i * kFoldCalls);
        ag = i8t::fold<R>(ag, sums.template select<R * kW, 1>(0), sg.template select<kW, 1>(i * kW));
        au = i8t::fold<R>(au, sums.template select<R * kW, 1>(R * kW), su.template select<kW, 1>(i * kW));
      }
    } else {
      const float *scl = reinterpret_cast<const float *>(scales);
      const float sg = scl[g * 2 * CB + cb] * kWiden, su = scl[g * 2 * CB + CB + cb] * kWiden;
      esimd::simd<float, 2 * R * kW> sums = group_dot<F, 2, NRB>(gu, slot);
      ag = fma_acc<R * kW>(ag, sums.template select<R * kW, 1>(0), sg);
      au = fma_acc<R * kW>(au, sums.template select<R * kW, 1>(R * kW), su);
    }
    if ((g + 1) % KG == 0) esimd::barrier();  // these KG groups' SLM reads are done and the next KG are staged
  }
  if constexpr (F == MoeWeightFormat::nvfp4) ag *= fp4e::multiplier(scales, 0), au *= fp4e::multiplier(scales, 1);
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(ag.template select<8 * kW, 1>(rb * 8 * kW));
    const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(au.template select<8 * kW, 1>(rb * 8 * kW));
    esimd::simd<bf16, 8 * kW> hv;
    if constexpr (F == MoeWeightFormat::i8g32 || F == MoeWeightFormat::nvfp4) hv = silu_mul_ordered<8 * kW>(gb, ub);
    else hv = gb * sigmoid_v<8 * kW>(gb) * ub;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (rb * 8 + r < n) {
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + j * kW);
      }
  }
}

template <MoeWeightFormat F, int TI>
class Fp8GateUpBlkK;
template <MoeWeightFormat F, int TI>
sycl::event gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.parallel_for<Fp8GateUpBlkK<F, TI>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * TI, TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kGuGroupsPerBarrier * kGroupSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;  // the whole work-group
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const uint8_t *scales = blob + lay.gu_scales;
    switch ((n + 7) / 8) {  // uniform over the work-group
      case 1: gate_up_body<F, TI, 1>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      case 2: gate_up_body<F, TI, 2>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      case 3: gate_up_body<F, TI, 3>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
      default: gate_up_body<F, TI, 4>(j, n, p0, H, I, G, codes, scales, row, x, hbuf); break;
    }
  });
}

// ---- down: kDownThreads threads per block, each walking output tiles t = j, j + kDownThreads... ---------------------
// The block's h rows (NRB x 8 x this card's k, bf16) are staged once in SLM as [group][call][rb][8][16].
constexpr int kDownThreads = 16;
constexpr int kDownPairTiles = 2;  // output tiles per pass (adjacent, in one scale block)

template <MoeWeightFormat F, int CB, int NRB>
inline void down_body(int j, int n, int p0, int H, int I, const uint8_t *codes, const uint8_t *scales, const bf16 *hbuf, bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8;
  const int T = H / kW, HB = H / kGroup;
  for (int r = j; r < R; r += kDownThreads) {
    const bf16 *src = hbuf + static_cast<size_t>(p0 + (r < n ? r : n - 1)) * I;
#pragma unroll
    for (int g = 0; g < CB; ++g) stage_row<F, NRB>(src + g * kGroup, r, static_cast<uint32_t>(g * NRB * 8 * kGroup * 2));
  }
  esimd::barrier();
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>,
                                          esimd::alignment<32>};
  // A pass covers kDownPairTiles adjacent output tiles (one 128-column scale block: 8 tiles per block), sharing each
  // call's A load.
  for (int t = j * kDownPairTiles; t < T; t += kDownThreads * kDownPairTiles) {
    const int cb = t * kW / kGroup;
    esimd::simd<float, kDownPairTiles * R * kW> acc(0.f);  // [tile][R][16]
#pragma unroll
    for (int g = 0; g < CB; ++g) {
      constexpr int kBlock = F == MoeWeightFormat::nvfp4 ? kNvfp4ExpertBlock : kFp8TileBytes;
      const ptrdiff_t nb = static_cast<ptrdiff_t>(g) * T + t;
      const uint8_t *p = codes + nb * kBlock;
      const uint8_t *const pair[kDownPairTiles] = {p, p + kBlock};
      const uint32_t slot = static_cast<uint32_t>(g * NRB * 8 * kGroup * 2);
      if constexpr (F == MoeWeightFormat::nvfp4) {
        const uint8_t *const ps[kDownPairTiles] = {fp4e::scales_of(scales, nb), fp4e::scales_of(scales, nb + 1)};
        acc = group_dot<F, kDownPairTiles, NRB>(pair, slot, 0, acc, ps);
      } else if constexpr (F == MoeWeightFormat::i8g32) {
        esimd::simd<bf16, kDownPairTiles * i8t::kBlockScales> sd = esimd::block_load<bf16, kDownPairTiles * i8t::kBlockScales>(i8t::block_scales(scales, nb));
#pragma unroll
        for (int i = 0; i < i8t::kScaleGroups; ++i) {
          esimd::simd<float, kDownPairTiles * R * kW> sums = group_dot<F, kDownPairTiles, NRB, kFoldCalls>(pair, slot, i * kFoldCalls);
#pragma unroll
          for (int tt = 0; tt < kDownPairTiles; ++tt)
            acc.template select<R * kW, 1>(tt * R * kW) = i8t::fold<R>(acc.template select<R * kW, 1>(tt * R * kW), sums.template select<R * kW, 1>(tt * R * kW),
                                                                      sd.template select<kW, 1>(tt * i8t::kBlockScales + i * kW));
        }
      } else {
        acc = fma_acc<kDownPairTiles * R * kW>(acc, group_dot<F, kDownPairTiles, NRB>(pair, slot), reinterpret_cast<const float *>(scales)[g * HB + cb] * kWiden);
      }
    }
    if constexpr (F == MoeWeightFormat::nvfp4) acc *= fp4e::multiplier(scales, 0);
    esimd::simd<bf16, kDownPairTiles * R * kW> yb = acc;  // y in bf16, as the per-segment kernel
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r < n) {
        esimd::simd<bf16, kDownPairTiles * kW> v;
#pragma unroll
        for (int tt = 0; tt < kDownPairTiles; ++tt) v.template select<kW, 1>(tt * kW) = yb.template select<kW, 1>((tt * R + r) * kW);
        esimd::block_store<bf16, kDownPairTiles * kW>(y + static_cast<size_t>(p0 + r) * H + t * kW, v, hint);
      }
  }
}

template <MoeWeightFormat F, int CB>
class Fp8DownBlkK;
template <MoeWeightFormat F, int CB>
sycl::event down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local();
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  return q.parallel_for<Fp8DownBlkK<F, CB>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * kDownThreads, kDownThreads),
                                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<CB * kGroupSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const uint8_t *scales = blob + lay.dn_scales;
    switch ((n + 7) / 8) {  // uniform over the work-group
      case 1: down_body<F, CB, 1>(j, n, p0, H, I, codes, scales, hbuf, y); break;
      case 2: down_body<F, CB, 2>(j, n, p0, H, I, codes, scales, hbuf, y); break;
      case 3: down_body<F, CB, 3>(j, n, p0, H, I, codes, scales, hbuf, y); break;
      default: down_body<F, CB, 4>(j, n, p0, H, I, codes, scales, hbuf, y); break;
    }
  });
}

}  // namespace

bool moe_rows_fp8_blk_shape(const MoeShape &s) {
  const int I = s.inter_local();
  // 16 tiles (Qwen4's 512 columns on two cards) or 32 (one card); this card's k in whole 128-k scale groups; hidden in
  // gate_up's pairs of staged groups
  return (s.fp8() || s.i8g32() || s.nvfp4()) && s.tp && s.hidden % (kGroup * kGuGroupsPerBarrier) == 0 && I % kGroup == 0 && (I / kW == 16 || I / kW == 32);
}

namespace {
void check_blk_shape(const MoeShape &s, const char *who) {
  if (!moe_rows_fp8_blk_shape(s))
    throw std::invalid_argument(std::string(who) + ": FP8, group-32 int8 and NVFP4 TP experts with 256 or 512 columns per card and hidden a multiple of 256 (inter_local " +
                                std::to_string(s.inter_local()) + ", hidden " + std::to_string(s.hidden) + "); use the segment kernels");
}
}  // namespace

sycl::event moe_rows_fp8_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  check_blk_shape(s, "moe_rows_fp8_gate_up_blk");
  return w8::by_form(s, [&]<MoeWeightFormat F>() {
    return s.inter_local() / kW == 16 ? gate_up_blk<F, 16>(q, s, max_blks, x, w, sc) : gate_up_blk<F, 32>(q, s, max_blks, x, w, sc);
  });
}

sycl::event moe_rows_fp8_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  check_blk_shape(s, "moe_rows_fp8_down_blk");
  return w8::by_form(s, [&]<MoeWeightFormat F>() {
    return s.inter_local() / kGroup == 2 ? down_blk<F, 2>(q, s, max_blks, w, sc) : down_blk<F, 4>(q, s, max_blks, w, sc);
  });
}

}  // namespace xenithium::kernels
