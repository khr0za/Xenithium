// Xenithium · moe_rows' FP8 W8A16 gate_up and down as a work-group per block of <= kMoeBlkRows list rows of one expert
// (moe_fp8.hpp). Their own TU because they need 256 GRF: built in xenithium_kernels_xl (-doubleGRF).
//
// The per-segment pair (moe_fp8.cpp) runs an item per (16-row segment's 8-row half, 16-column tile): every FP8 tile is
// loaded and widened once per 8 rows, and the down items loop over only this card's two 128-k groups. Here a block's
// x / h rows are staged once in SLM as the DPAS A tiles and each thread widens a call's codes once for all the block's
// 8-row DPAS blocks, so a tile is loaded and widened once per 32 rows; gate_up's gate and up tiles, and down's pair of
// output tiles, share each call's A load. Each (row, column) keeps the per-segment kernels' chain: per 128-k group the
// eight dpas<8, 8> calls in k order from zero, then acc = fma(sum, scale * 2^8, acc) in group order; g, u, h bf16; y
// rounded to bf16. So h and y have the same bits (test-moe-fp8 compares the two).
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/tile/fp8_tile.hpp"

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

// NT FP8 blocks (one 128-k group of NT 16-column tiles at codes[0..NT)) times NRB staged 8-row A blocks: per tile and
// block the eight calls' sums from zero, in k order ([tile][rb][8][16]). The tiles share each call's A load from SLM.
template <int NT, int NRB>
inline esimd::simd<float, NT * NRB * 8 * kW> group_dot(const uint8_t *const (&codes)[NT], uint32_t slm_a) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = NRB * 8 * kW;
  esimd::simd<float, NT * kAcc> sum(0.f);
#pragma unroll
  for (int jc = 0; jc < kCalls; ++jc) {
    esimd::simd<bf16, NRB * kTile> at = esimd::slm_block_load<bf16, NRB * kTile>(slm_a + static_cast<uint32_t>(jc * NRB * kTile * 2));
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
      const esimd::simd<bf16, kCallBytes> b = fp8t::widen<kCallBytes>(esimd::block_load<uint8_t, kCallBytes>(codes[tt] + jc * kCallBytes));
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
template <int NRB>
inline void stage_row(const bf16 *src, int r, uint32_t slot) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kGroup> a = esimd::block_load<bf16, kGroup>(src);
  const int rb = r / 8, rl = r % 8;
#pragma unroll
  for (int jc = 0; jc < kCalls; ++jc)
    esimd::slm_block_store<bf16, w4::kKPerCall>(slot + static_cast<uint32_t>((((jc * NRB + rb) * 8 + rl) * w4::kKPerCall) * 2),
                                               a.template select<w4::kKPerCall, 1>(jc * w4::kKPerCall));
}

// ---- gate_up: TI threads, one per 16-column tile of this card's gate and up columns ----------------------------------
template <int TI, int NRB>
inline void gate_up_body(int j, int n, int p0, int H, int I, int G, const uint8_t *codes, const float *scl, const int32_t *row, const bf16 *x,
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
      if (rr[i] >= 0) stage_row<NRB>(x + static_cast<size_t>(rr[i]) * H + g * kGroup, j + i * TI, static_cast<uint32_t>(slot * kGroupSlotBytes));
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
    const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * TI + j) * kFp8TileBytes;
    const float sg = scl[g * 2 * CB + cb] * kWiden, su = scl[g * 2 * CB + CB + cb] * kWiden;
    const uint32_t slot = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kGroupSlotBytes);
    const uint8_t *const gu[2] = {bg, bg + static_cast<size_t>(TI) * kFp8TileBytes};  // this tile's gate and up blocks
    esimd::simd<float, 2 * R * kW> sums = group_dot<2, NRB>(gu, slot);
    ag = fma_acc<R * kW>(ag, sums.template select<R * kW, 1>(0), sg);
    au = fma_acc<R * kW>(au, sums.template select<R * kW, 1>(R * kW), su);
    if ((g + 1) % KG == 0) esimd::barrier();  // these KG groups' SLM reads are done and the next KG are staged
  }
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb) {
    const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(ag.template select<8 * kW, 1>(rb * 8 * kW));
    const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(au.template select<8 * kW, 1>(rb * 8 * kW));
    esimd::simd<bf16, 8 * kW> hv = gb * sigmoid_v<8 * kW>(gb) * ub;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (rb * 8 + r < n) {
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + j * kW);
      }
  }
}

template <int TI>
class Fp8GateUpBlkK;
template <int TI>
sycl::event gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.parallel_for<Fp8GateUpBlkK<TI>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * TI, TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kGuGroupsPerBarrier * kGroupSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;  // the whole work-group
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    switch ((n + 7) / 8) {  // uniform over the work-group
      case 1: gate_up_body<TI, 1>(j, n, p0, H, I, G, codes, scl, row, x, hbuf); break;
      case 2: gate_up_body<TI, 2>(j, n, p0, H, I, G, codes, scl, row, x, hbuf); break;
      case 3: gate_up_body<TI, 3>(j, n, p0, H, I, G, codes, scl, row, x, hbuf); break;
      default: gate_up_body<TI, 4>(j, n, p0, H, I, G, codes, scl, row, x, hbuf); break;
    }
  });
}

// ---- the same with blocks of up to kMoeFp8BlkRows (64) rows ------------------------------------------------------------
// A tile's codes are loaded and widened once per 64 rows. A thread's sums of 64 rows fill half of the 256 registers, so
// it owns one tile, not two: the work-group has 2 x TI threads (gate tiles, then up tiles), and a tile's gate and up
// threads swap half of their rows' values through SLM at the end, each finishing the h of one half.
constexpr int kWideRows = kMoeFp8BlkRows;
constexpr int kWideRb = kWideRows / 8;
constexpr int kWideSlotBytes = kWideRows * kGroup * 2;

template <int TI, int NRB>
inline void gate_up_wide_body(int j, int n, int p0, int H, int I, int G, const uint8_t *codes, const float *scl, const int32_t *row, const bf16 *x,
                              bf16 *hbuf) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, TH = 2 * TI, kMine = (R + TH - 1) / TH, KG = kGuGroupsPerBarrier, kAcc = 8 * kW;
  int rr[kMine];  // this thread's staged rows r = j, j + TH... below R (past n: the last row)
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * TH;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i)
      if (rr[i] >= 0) stage_row<NRB>(x + static_cast<size_t>(rr[i]) * H + g * kGroup, j + i * TH, static_cast<uint32_t>(slot * kWideSlotBytes));
  };
  const int t = j % TI, up = j / TI;  // this thread's tile, and whether it is the up tile
  const int CB = I / kGroup, cb = up * CB + t * kW / kGroup;
  esimd::simd<float, R * kW> acc(0.f);
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)  // the next KG groups into the other half of the slots
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    const uint8_t *const bp[1] = {codes + (static_cast<size_t>(g) * TH + j) * kFp8TileBytes};
    const uint32_t slot = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * kWideSlotBytes);
    acc = fma_acc<R * kW>(acc, group_dot<1, NRB>(bp, slot), scl[g * 2 * CB + cb] * kWiden);
    if ((g + 1) % KG == 0) esimd::barrier();  // these KG groups' SLM reads are done and the next KG are staged
  }
  // The gate thread finishes the first half of the 8-row blocks, the up thread the rest: each leaves its bf16 values of
  // the other's half in SLM (the staged rows are used up).
  constexpr int kHalfRb = (NRB + 1) / 2;
  const auto at = [t](int rb) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>((t * NRB + rb) * kAcc * 2); };
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb)
    if ((rb < kHalfRb) == (up != 0)) {
      const esimd::simd<bf16, kAcc> v = acc.template select<kAcc, 1>(rb * kAcc);
      esimd::slm_block_store<bf16, kAcc>(at(rb), v);
    }
  esimd::barrier();
#pragma unroll
  for (int rb = 0; rb < NRB; ++rb)
    if ((rb < kHalfRb) != (up != 0)) {
      const esimd::simd<float, kAcc> mine = esimd::simd<bf16, kAcc>(acc.template select<kAcc, 1>(rb * kAcc));
      const esimd::simd<float, kAcc> other = esimd::slm_block_load<bf16, kAcc>(at(rb));
      esimd::simd<float, kAcc> gb = mine, ub = other;
      if (up) {
        gb = other;
        ub = mine;
      }
      esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (rb * 8 + r < n) {
          const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
          v.copy_to(hbuf + static_cast<size_t>(p0 + rb * 8 + r) * I + t * kW);
        }
    }
}

// f(rows / 8 as a constant) for a block of n rows, 1 to kWideRows (uniform over the work-group).
template <int NRB = 1, class F>
inline void with_blocks(int nrb, const F &f) SYCL_ESIMD_FUNCTION {
  if constexpr (NRB == kWideRb) f(std::integral_constant<int, NRB>{});
  else if (nrb == NRB) f(std::integral_constant<int, NRB>{});
  else with_blocks<NRB + 1>(nrb, f);
}

template <int TI>
class Fp8GateUpWideK;
template <int TI>
sycl::event gate_up_wide(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert(2 * TI <= 32, "a 256-GRF work-group has at most 32 threads (a core's): a larger one hangs the card");
  const int H = s.hidden, I = s.inter_local(), G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  return q.parallel_for<Fp8GateUpWideK<TI>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * 2 * TI, 2 * TI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kGuGroupsPerBarrier * kWideSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;  // the whole work-group
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    with_blocks((n + 7) / 8, [&](auto nrb) SYCL_ESIMD_FUNCTION { gate_up_wide_body<TI, decltype(nrb)::value>(j, n, p0, H, I, G, codes, scl, row, x, hbuf); });
  });
}

// ---- down: kDownThreads threads per block, each walking output tiles t = j, j + kDownThreads... ---------------------
// The block's h rows (NRB x 8 x this card's k, bf16) are staged once in SLM as [group][call][rb][8][16].
constexpr int kDownThreads = 16;
constexpr int kDownPairTiles = 2;  // output tiles per pass (adjacent, in one scale block)

template <int CB, int NRB>
inline void down_body(int j, int n, int p0, int H, int I, const uint8_t *codes, const float *scl, const bf16 *hbuf, bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8;
  const int T = H / kW, HB = H / kGroup;
  for (int r = j; r < R; r += kDownThreads) {
    const bf16 *src = hbuf + static_cast<size_t>(p0 + (r < n ? r : n - 1)) * I;
#pragma unroll
    for (int g = 0; g < CB; ++g) stage_row<NRB>(src + g * kGroup, r, static_cast<uint32_t>(g * NRB * 8 * kGroup * 2));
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
      const uint8_t *p = codes + (static_cast<size_t>(g) * T + t) * kFp8TileBytes;
      const uint8_t *const pair[kDownPairTiles] = {p, p + kFp8TileBytes};
      const uint32_t slot = static_cast<uint32_t>(g * NRB * 8 * kGroup * 2);
      acc = fma_acc<kDownPairTiles * R * kW>(acc, group_dot<kDownPairTiles, NRB>(pair, slot), scl[g * HB + cb] * kWiden);
    }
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

template <int CB>
class Fp8DownBlkK;
template <int CB>
sycl::event down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local();
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  return q.parallel_for<Fp8DownBlkK<CB>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * kDownThreads, kDownThreads),
                                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<CB * kGroupSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    switch ((n + 7) / 8) {  // uniform over the work-group
      case 1: down_body<CB, 1>(j, n, p0, H, I, codes, scl, hbuf, y); break;
      case 2: down_body<CB, 2>(j, n, p0, H, I, codes, scl, hbuf, y); break;
      case 3: down_body<CB, 3>(j, n, p0, H, I, codes, scl, hbuf, y); break;
      default: down_body<CB, 4>(j, n, p0, H, I, codes, scl, hbuf, y); break;
    }
  });
}

// Blocks of up to 64 rows: a pass still covers a pair of adjacent output tiles (the stores stay 64 bytes wide), one after
// the other, because the sums of both do not fit.
template <int CB, int NRB>
inline void down_wide_body(int j, int n, int p0, int H, int I, const uint8_t *codes, const float *scl, const bf16 *hbuf, bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8;
  const int T = H / kW, HB = H / kGroup;
  for (int r = j; r < R; r += kDownThreads) {
    const bf16 *src = hbuf + static_cast<size_t>(p0 + (r < n ? r : n - 1)) * I;
#pragma unroll
    for (int g = 0; g < CB; ++g) stage_row<NRB>(src + g * kGroup, r, static_cast<uint32_t>(g * R * kGroup * 2));
  }
  esimd::barrier();
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>,
                                          esimd::alignment<32>};
  for (int t = j * kDownPairTiles; t < T; t += kDownThreads * kDownPairTiles) {
    const int cb = t * kW / kGroup;
    esimd::simd<bf16, kDownPairTiles * R * kW> yb;  // [tile][R][16]
#pragma unroll
    for (int tt = 0; tt < kDownPairTiles; ++tt) {
      esimd::simd<float, R * kW> acc(0.f);
#pragma unroll
      for (int g = 0; g < CB; ++g) {
        const uint8_t *const bp[1] = {codes + (static_cast<size_t>(g) * T + t + tt) * kFp8TileBytes};
        acc = fma_acc<R * kW>(acc, group_dot<1, NRB>(bp, static_cast<uint32_t>(g * R * kGroup * 2)), scl[g * HB + cb] * kWiden);
      }
      yb.template select<R * kW, 1>(tt * R * kW) = esimd::simd<bf16, R * kW>(acc);
    }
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

template <int CB>
class Fp8DownWideK;
template <int CB>
sycl::event down_wide(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local();
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  return q.parallel_for<Fp8DownWideK<CB>>(sycl::nd_range<1>(static_cast<size_t>(max_blks) * kDownThreads, kDownThreads),
                                          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<CB * kWideSlotBytes>();
    const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
    if (b >= blk_n[0]) return;
    const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
    const int e = bp[0], p0 = bp[1], n = bp[2];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    with_blocks((n + 7) / 8, [&](auto nrb) SYCL_ESIMD_FUNCTION { down_wide_body<CB, decltype(nrb)::value>(j, n, p0, H, I, codes, scl, hbuf, y); });
  });
}

}  // namespace

bool moe_rows_fp8_blk_shape(const MoeShape &s) {
  const int I = s.inter_local();
  // 16 tiles (Qwen4's 512 columns on two cards) or 32 (one card); this card's k in whole 128-k scale groups; hidden in
  // gate_up's pairs of staged groups
  return s.fp8() && s.tp && s.hidden % (kGroup * kGuGroupsPerBarrier) == 0 && I % kGroup == 0 && (I / kW == 16 || I / kW == 32);
}

int moe_rows_fp8_blk_rows_max(const MoeShape &s) { return s.inter_local() / kW == 16 ? kWideRows : kBlkRows; }

namespace {
void check_blk_shape(const MoeShape &s, const char *who) {
  if (!moe_rows_fp8_blk_shape(s))
    throw std::invalid_argument(std::string(who) + ": FP8 TP experts with 256 or 512 columns per card and hidden a multiple of 256 (inter_local " +
                                std::to_string(s.inter_local()) + ", hidden " + std::to_string(s.hidden) + "); use the segment kernels");
}
}  // namespace

sycl::event moe_rows_fp8_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     int blk_rows) {
  check_blk_shape(s, "moe_rows_fp8_gate_up_blk");
  if (blk_rows > moe_rows_fp8_blk_rows_max(s)) throw std::invalid_argument("moe_rows_fp8_gate_up_blk: blocks of 64 rows need 256 columns per card");
  if (blk_rows == kWideRows) return gate_up_wide<16>(q, s, max_blks, x, w, sc);
  return s.inter_local() / kW == 16 ? gate_up_blk<16>(q, s, max_blks, x, w, sc) : gate_up_blk<32>(q, s, max_blks, x, w, sc);
}

sycl::event moe_rows_fp8_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc, int blk_rows) {
  check_blk_shape(s, "moe_rows_fp8_down_blk");
  if (blk_rows > moe_rows_fp8_blk_rows_max(s)) throw std::invalid_argument("moe_rows_fp8_down_blk: blocks of 64 rows need 256 columns per card");
  if (blk_rows == kWideRows) return down_wide<2>(q, s, max_blks, w, sc);
  return s.inter_local() / kGroup == 2 ? down_blk<2>(q, s, max_blks, w, sc) : down_blk<4>(q, s, max_blks, w, sc);
}

}  // namespace xenithium::kernels
