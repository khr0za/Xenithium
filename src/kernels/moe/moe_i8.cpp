// Xenithium · signed int8 routed experts (moe_i8.hpp): the decode slot pair, the moe_rows segment pair on W8A16 and
// the moe_rows segment pair on W8A8. Compiled with -fp-model=precise (src/kernels/CMakeLists.txt).
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "w8_rows.hpp"
#include "xenithium/kernels/tile/i8_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

using w8::a_rows;
using w8::block_at;
using w8::by_row_tier;
using w8::by_slot_tier;
using w8::Geo;
using w8::geo_of;
using w8::gu_slm_bytes;
using w8::kGroup;
using w8::kR;
using w8::kW;
using w8::mask_rows;
using w8::per_row;
using w8::seg_rows;
using w8::Shared;
using w8::sigmoid_v;
using w8::silu_mul;
using w8::slot_entry;
using w8::StepGrid;
constexpr int kAcc = kR * kW;
constexpr int kSeg = kMoeSegRows;
constexpr int kHalfK = kI8HGroup;  // k per h scale under W8A8
constexpr int kTile = kFp8TileBytes;
static_assert(kI8XGroup == kGroup && 2 * kI8HGroup == kGroup, "W8A8: one x scale and two h scales per 128-k block");
static_assert(kSeg == 2 * kR, "a segment is two 8-row halves");
static_assert(gu_slm_bytes(kI8Parts, 1) == 1024 && gu_slm_bytes(kI8Parts, kR) == 8192, "gate_up: 1 KiB of SLM for a 1-row step, 8 KiB else");

template <int KS, int RC>
class I8GateUpK;
template <int TW>
class I8DownK;
class I8RowsGateUpK;
class I8RowsDownK;
template <bool QUANT, int WG>
class I8RowsGateUpA8K;
template <int WG, int TW>
class I8RowsDownA8K;

void check(const MoeShape &s, const char *who) {
  if (!s.tp || s.hidden % kGroup || s.rot) throw std::invalid_argument(std::string(who) + ": int8 experts need the TP layout, a 128-multiple hidden, no rot");
  moe_check_columns(s, kMoeSpanGroup, who);
}

// acc = fma(a, b, acc): llvm.fma is neither reassociated nor re-fused (moe_rows_gu.cpp's fma_acc).
template <int N>
inline esimd::simd<float, N> fma_acc(esimd::simd<float, N> acc, esimd::simd<float, N> a, esimd::simd<float, N> b) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), acc.data()));
}

// Gate and up of fixed k part p for M rows of tile j: one DPAS chain each, from zero. STREAM: the tile's one reader
// (tile/w8_load.hpp), an item of the k groups below g_end: each block prefetches the next one, across the item's parts.
// Registers at 8 rows: i8t::chain's 76 + 8 (the other sum) = 84 of 128, + 16 where one item adds all parts (k split 1).
template <int M, bool STREAM = false>
inline void part_chains(const Geo &gm, const bf16 *x, const int (&rows)[M], const uint8_t *codes, int j, int p, esimd::simd<float, M * kW> &cg,
                        esimd::simd<float, M * kW> &cu, int g_end = 0) SYCL_ESIMD_FUNCTION {
  cg = esimd::simd<float, M * kW>(0.f), cu = esimd::simd<float, M * kW>(0.f);
  for (int g = i8_part_begin(gm.G, p); g < i8_part_begin(gm.G, p + 1); ++g) {
    const esimd::simd<bf16, M * kGroup> a = a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows);
    cg = i8t::chain<M, STREAM>(cg, block_at(codes, w8::gu_block(gm.TI, j, g, 0)), a, block_at(codes, w8::gu_next(gm.TI, j, g, 0, g_end)));
    cu = i8t::chain<M, STREAM>(cu, block_at(codes, w8::gu_block(gm.TI, j, g, 1)), a, block_at(codes, w8::gu_next(gm.TI, j, g, 1, g_end)));
  }
}

// ---- decode gate_up: a work-group per (slot, 8-row block, tile), KS items over the fixed k parts -----------------
// The grid: w8_step.hpp's StepGrid (the shared slot's work-groups first, w8_rows.hpp). RC: the most rows of a block (8;
// 1 for a 1-row step: 1 / 8 of the shared local memory). SLM slot 2 p holds fixed part p's gate, 2 p + 1 its up.
template <int KS, int RC>
sycl::event gate_up_dec(sycl::queue &q, const MoeShape &s, int shape, int step_rows, const StepGrid &grid, const bf16 *x, const MoeWeights &w,
                        const MoeScratch &sc) {
  static_assert(kI8Parts % KS == 0, "the k split divides the fixed parts");
  const Geo gm = geo_of(s);
  const Shared sh = w8::shared_of(s, w, shape);
  const int tiles = grid.shared_rows ? std::max(gm.TI, sh.tiles) : gm.TI, topk = s.topk;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  const MoeBlobLayout lay = w.blob;
  const bool stream = w8::stream_slots();
  return q.parallel_for<I8GateUpK<KS, RC>>(
      sycl::nd_range<2>({static_cast<size_t>(grid.rows0()), static_cast<size_t>(tiles) * KS}, {1, static_cast<size_t>(KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<gu_slm_bytes(kI8Parts, RC)>();
        [[maybe_unused]] constexpr uint32_t kSlot = RC * kW * sizeof(float);
        const int g0 = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_group(1)), item = static_cast<int>(it.get_local_id(1));
        if (g0 < grid.shared_rows) {
          w8::shared_gate_up<KS, RC>(sh, gm, rt, step_rows, x, hbuf, g0, j, item);
          return;
        }
        const int v = g0 - grid.shared_rows, u = v / grid.slot_rows;
        if (u >= rt->count || j >= gm.TI) return;  // every exit is uniform per work-group
        const uint8_t *blob = rt->blob[u];
        if (!blob) return;
        const uint32_t lo = rt->mask[u], hi = grid.wide ? rt->mask_hi[0][u] : 0u;
        const int c = __builtin_popcount(lo) + __builtin_popcount(hi);
        const uint8_t *codes = blob + lay.gu_codes;
        const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
        // The slot's 8-row blocks: this grid row's one, or (the 64-row shape) each in turn.
        for (int b = v % grid.slot_rows; b * kR < c; b += grid.slot_rows) {
          if constexpr (KS > 1) {
            if (b >= grid.slot_rows) esimd::barrier();  // item 0 has read the last block's sums: SLM is free again
          }
          const int n = c - b * kR;  // this block's rows and those after it
          // The block on its row tier (uniform per work-group): M rows per DPAS call, the same sums per row.
          by_slot_tier<RC>(stream, c, [&]<int M, bool STREAM>() SYCL_ESIMD_FUNCTION {
            constexpr int kA = M * kW;
            int rows[M];
            mask_rows<M>(lo, hi, b * kR, rows);
            esimd::simd<float, kA> tg(0.f), tu(0.f);
            const int p1 = (item + 1) * (kI8Parts / KS), g_end = i8_part_begin(gm.G, p1);
            for (int p = item * (kI8Parts / KS); p < p1; ++p) {
              esimd::simd<float, kA> cg, cu;
              part_chains<M, STREAM>(gm, x, rows, codes, j, p, cg, cu, g_end);
              if constexpr (KS > 1) {
                esimd::slm_block_store<float, kA>(2 * p * kSlot, cg);
                esimd::slm_block_store<float, kA>((2 * p + 1) * kSlot, cu);
              } else {
                tg = tg + cg, tu = tu + cu;
              }
            }
            if constexpr (KS > 1) {
              esimd::barrier();
              if (item != 0) return;
              for (int p = 0; p < kI8Parts; ++p) {  // the same order as the one-item sum above
                tg = tg + esimd::slm_block_load<float, kA>(2 * p * kSlot);
                tu = tu + esimd::slm_block_load<float, kA>((2 * p + 1) * kSlot);
              }
            }
            const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
            const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
            esimd::simd<bf16, kA> hv = silu_mul<kA>(tg * per_row<M>(sg), tu * per_row<M>(su));
#pragma unroll
            for (int r = 0; r < M; ++r) {
              if (r >= n) break;
              const esimd::simd<bf16, kW> hr = hv.template select<kW, 1>(r * kW);
              hr.copy_to(hbuf + static_cast<size_t>(slot_entry(rt, grid.wide, shape, topk, u, rows[r])) * gm.HW + j * kW);
            }
          });
        }
      });
}

// ---- decode down: an item per (slot, 8-row block, TW output tiles) -------------------------------------------------
// shared_parts > 0: the shared slot's work-groups lead the grid (its k parts, w8_rows.hpp). TW 2 (w8_step.hpp's
// dn_item_tiles): the two tiles share each 128-k h load. Registers at 8 rows: i8t::chain's 76 + 8 (the other tile's
// sum) = 84 of 128.
template <int TW>
sycl::event down_dec(sycl::queue &q, const MoeShape &s, int shape, int step_rows, const StepGrid &grid, int shared_parts, const MoeWeights &w,
                     const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const Shared sh = w8::shared_of(s, w, shape);
  const int topk = s.topk;
  const MoeRoute *rt = sc.route;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const bool round_y = s.down_bf16;
  constexpr int kWg = 16;
  const size_t items = static_cast<size_t>((gm.T / TW + kWg - 1) / kWg * kWg);
  const bool stream = w8::stream_slots();
  return q.parallel_for<I8DownK<TW>>(sycl::nd_range<2>({static_cast<size_t>(grid.rows0()), items}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int g0 = static_cast<int>(it.get_group(0));
    const int t0 = static_cast<int>(it.get_global_id(1)) * TW;
    if (t0 >= gm.T) return;
    if (g0 < grid.shared_rows) {
#pragma unroll
      for (int tw = 0; tw < TW; ++tw) w8::shared_down(sh, gm, rt, step_rows, hbuf, part, g0, t0 + tw, shared_parts);
      return;
    }
    const int v = g0 - grid.shared_rows, u = v / grid.slot_rows;
    if (u >= rt->count) return;
    const uint8_t *blob = rt->blob[u];
    if (!blob) return;
    const uint32_t lo = rt->mask[u], hi = grid.wide ? rt->mask_hi[0][u] : 0u;
    const int c = __builtin_popcount(lo) + __builtin_popcount(hi);
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    for (int b = v % grid.slot_rows; b * kR < c; b += grid.slot_rows) {  // as gate_up
      const int n = c - b * kR;
      by_slot_tier<kR>(stream, c, [&]<int M, bool STREAM>() SYCL_ESIMD_FUNCTION {
        constexpr int kA = M * kW;
        int rows[M], ent[M];
        mask_rows<M>(lo, hi, b * kR, rows);
#pragma unroll
        for (int r = 0; r < M; ++r) ent[r] = slot_entry(rt, grid.wide, shape, topk, u, rows[r]);
        esimd::simd<float, TW * kA> acc(0.f);
        for (int g = 0; g < gm.CB; ++g) {
          const esimd::simd<bf16, M * kGroup> a = a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.HW, ent);
#pragma unroll
          for (int tw = 0; tw < TW; ++tw) {
            esimd::simd<float, kA> sum = acc.template select<kA, 1>(tw * kA);
            sum = i8t::chain<M, STREAM>(sum, block_at(codes, w8::dn_block(gm.T, t0 + tw, g)), a, block_at(codes, w8::dn_next(gm.T, t0, TW, g, tw, gm.CB)));
            acc.template select<kA, 1>(tw * kA) = sum;
          }
        }
#pragma unroll
        for (int tw = 0; tw < TW; ++tw) {
          esimd::simd<float, kA> y = acc.template select<kA, 1>(tw * kA);
          y = y * per_row<M>(esimd::block_load<float, kW>(scl + (t0 + tw) * kW));
          if (round_y) y = esimd::simd<bf16, kA>(y);
#pragma unroll
          for (int r = 0; r < M; ++r) {
            if (r >= n) break;
            const esimd::simd<float, kW> yr = y.template select<kW, 1>(r * kW);
            yr.copy_to(part + static_cast<size_t>(ent[r]) * gm.H + (t0 + tw) * kW);
          }
        }
      });
    }
  });
}

// A decode launch's arguments (moe_fp8.cpp's dec_grid).
StepGrid dec_grid(const char *who, int shape, int &step_rows, int live, bool shared) {
  if (row_shape(shape) != shape || shape > kStepRows64 || live < 0 || step_rows < 0 || step_rows > shape)
    throw std::invalid_argument(std::string(who) + ": a shape of 4, 8, 16, 32 or 64 rows and a step of at most that many rows");
  if (step_rows == 0) {
    if (shared) throw std::invalid_argument(std::string(who) + ": the shared slot needs the step's rows");
    step_rows = shape;
  }
  return w8::step_grid(shape, step_rows, live, shared);
}

}  // namespace

MoeBlobLayout moe_i8_blob(int hidden, int inter, util::CardSpan span, size_t *stride) {
  const I8ExpertLayout l = i8_expert_layout(hidden, inter, span);
  MoeBlobLayout b;
  b.gu_codes = l.gu_codes, b.dn_codes = l.dn_codes, b.gu_scales = l.gu_scales, b.dn_scales = l.dn_scales;
  if (stride) *stride = l.stride;
  return b;
}

sycl::event moe_i8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit,
                           int step_rows, bool shared) {
  check(s, "moe_i8_gate_up");
  if (s.a8) throw std::invalid_argument("moe_i8_gate_up: decode runs W8A16 (no a8)");
  const StepGrid grid = dec_grid("moe_i8_gate_up", shape, step_rows, live, shared);
  if (grid.rows0() == 0) return sycl::event{};
  auto by_ks = [&]<int RC>() {
    return ksplit >= 8   ? gate_up_dec<8, RC>(q, s, shape, step_rows, grid, x, w, sc)
           : ksplit >= 4 ? gate_up_dec<4, RC>(q, s, shape, step_rows, grid, x, w, sc)
           : ksplit >= 2 ? gate_up_dec<2, RC>(q, s, shape, step_rows, grid, x, w, sc)
                         : gate_up_dec<1, RC>(q, s, shape, step_rows, grid, x, w, sc);
  };
  return step_rows == 1 ? by_ks.template operator()<1>() : by_ks.template operator()<kR>();
}

sycl::event moe_i8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc, int step_rows, int shared_parts) {
  check(s, "moe_i8_down");
  if (s.a8) throw std::invalid_argument("moe_i8_down: decode runs W8A16 (no a8)");
  if (shared_parts != 0 && shared_parts != 1 && shared_parts != 2 && shared_parts != 4) throw std::invalid_argument("moe_i8_down: the shared slot's k parts 1, 2 or 4");
  const StepGrid grid = dec_grid("moe_i8_down", shape, step_rows, live, shared_parts > 0);
  if (grid.rows0() == 0) return sycl::event{};
  return w8::stream_slots() && w8::dn_item_tiles(live, s.hidden / kW) == 2 ? down_dec<2>(q, s, shape, step_rows, grid, shared_parts, w, sc)
                                                     : down_dec<1>(q, s, shape, step_rows, grid, shared_parts, w, sc);
}

// ---- moe_rows, W8A16: an item per (segment, 8-row half, tile) ---------------------------------------------------
sycl::event moe_rows_i8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_gate_up");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  const size_t per_seg = 2 * static_cast<size_t>(gm.TI), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsGateUpK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.TI, j = static_cast<int>(gid % gm.TI);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;  // this half's rows and those after it
    if (m <= 0) return;
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M], rows[M];
      seg_rows<M>(p0, n, hb, pos);
#pragma unroll
      for (int r = 0; r < M; ++r) rows[r] = row[pos[r]];
      esimd::simd<float, kA> tg(0.f), tu(0.f);
      for (int p = 0; p < kI8Parts; ++p) {  // the decode kernel's parts and order
        esimd::simd<float, kA> cg, cu;
        part_chains<M>(gm, x, rows, codes, j, p, cg, cu);
        tg = tg + cg, tu = tu + cu;
      }
      const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
      const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
      esimd::simd<bf16, kA> hv = silu_mul<kA>(tg * per_row<M>(sg), tu * per_row<M>(su));
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
      }
    });
  });
}

sycl::event moe_rows_i8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_down");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  const size_t per_seg = 2 * static_cast<size_t>(gm.T), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<I8RowsDownK>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    const int sid = static_cast<int>(gid / per_seg), hb = static_cast<int>(gid % per_seg) / gm.T, t = static_cast<int>(gid % gm.T);
    if (sid >= seg_n[0]) return;
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M];
      seg_rows<M>(p0, n, hb, pos);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g)
        acc = i8t::chain<M>(acc, codes + (static_cast<size_t>(g) * gm.T + t) * kTile, a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.I, pos));
      acc = acc * per_row<M>(esimd::block_load<float, kW>(scl + t * kW));
      esimd::simd<bf16, kA> yb = acc;  // y in bf16, as the int4 rows path
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = yb.template select<kW, 1>(r * kW);
        v.copy_to(y + static_cast<size_t>(pos[r]) * gm.H + t * kW);
      }
    });
  });
}

// ---- moe_rows, W8A8: an item per (segment, 8-row half, tile), s8 x s8 DPAS on 8 rows --------------------------
// QUANT: the h quantiser in the same launch (quant_rows<64>'s codes and scales, row_quant.hpp's rule, from the same
// bf16 h). A work-group is then the four tiles of one 64-column scale group (w8_step.hpp's a8_item): each item's
// 16-column maximum of |h| per row meets the other three through SLM, and h goes to hq / hs, not to the bf16 scratch.
template <bool QUANT, int WG>
sycl::event rows_gate_up_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert(WG == 8 || WG == 16, "W8A8 gate_up work-group width 8 or 16");
  static_assert(WG % w8::kA8QuantTiles == 0, "work-group holds whole 64-col h-scale groups");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  const int8_t *xq = sc.xq;
  const float *xs = sc.xs;
  bf16 *hbuf = sc.h;
  int8_t *hq = sc.hq;
  float *hs = sc.hs;
  const int NH = gm.I / kHalfK;  // h scales per list row
  const int wgs_per_half = gm.TI / WG;
  const size_t total_wgs = static_cast<size_t>(max_segs) * 2 * static_cast<size_t>(wgs_per_half);
  constexpr uint32_t kABytes = kR * kGroup;  // 1024 B: 8 rows x 128 int8
  constexpr uint32_t kSlotBytes = kABytes + 64u;  // + 32 B scales, 64B-aligned
  constexpr uint32_t kSlmBytes = 2u * kSlotBytes;  // 2176 B double-buffered SLM (also holds WG * kR * 4 <= 512 B am)
  return q.parallel_for<I8RowsGateUpA8K<QUANT, WG>>(sycl::nd_range<1>(total_wgs * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlmBytes>();
    const int wg = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    const int sid = wg / (2 * wgs_per_half), rem = wg % (2 * wgs_per_half);
    const int hb = rem / wgs_per_half, j = (rem % wgs_per_half) * WG + lid;
    if (sid >= seg_n[0]) return;  // uniform across work-group
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;  // uniform across work-group
    int pos[kR], rows[kR];
    seg_rows<kR>(p0, n, hb, pos);
#pragma unroll
    for (int r = 0; r < kR; ++r) rows[r] = row[pos[r]];
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.gu_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
    esimd::simd<float, kAcc> ag(0.f), au(0.f);
    for (int g = 0; g < gm.G; ++g) {
      const uint32_t off = static_cast<uint32_t>(g & 1) * kSlotBytes;
      if constexpr (WG == 16) {
        const int sr = lid / 2, sh = lid % 2;
        esimd::slm_block_store<int8_t, 64>(off + static_cast<uint32_t>(sr * kGroup + sh * 64),
                                           esimd::block_load<int8_t, 64>(xq + static_cast<size_t>(rows[sr]) * gm.H + static_cast<size_t>(g) * kGroup + sh * 64));
      } else {
        esimd::slm_block_store<int8_t, kGroup>(off + static_cast<uint32_t>(lid * kGroup),
                                               esimd::block_load<int8_t, kGroup>(xq + static_cast<size_t>(rows[lid]) * gm.H + static_cast<size_t>(g) * kGroup));
      }
      if (lid < kR) esimd::slm_scalar_store<float>(off + kABytes + static_cast<uint32_t>(lid * sizeof(float)), xs[static_cast<size_t>(rows[lid]) * gm.G + g]);
      esimd::barrier();
      esimd::simd<int8_t, kR * kGroup> a;
#pragma unroll
      for (int c = 0; c < 4; ++c) a.template select<256, 1>(c * 256) = esimd::slm_block_load<int8_t, 256>(off + static_cast<uint32_t>(c * 256));
      const esimd::simd<float, kR> sar = esimd::slm_block_load<float, kR>(off + kABytes);
      esimd::simd<float, kAcc> sa;
#pragma unroll
      for (int r = 0; r < kR; ++r) sa.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(static_cast<float>(sar[r]));
      const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kTile;
      const esimd::simd<float, kAcc> dg = i8t::dot_s8<i8t::kCalls8>(bg, 0, a);
      ag = fma_acc<kAcc>(ag, dg, sa);
      const esimd::simd<float, kAcc> du = i8t::dot_s8<i8t::kCalls8>(bg + static_cast<size_t>(gm.TI) * kTile, 0, a);
      au = fma_acc<kAcc>(au, du, sa);
    }
    const esimd::simd<float, kW> sg = esimd::block_load<float, kW>(scl + j * kW);
    const esimd::simd<float, kW> su = esimd::block_load<float, kW>(scl + gm.I + j * kW);
    esimd::simd<bf16, kAcc> hv = silu_mul<kAcc>(ag * per_row<kR>(sg), au * per_row<kR>(su));
    if constexpr (!QUANT) {
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
      }
    } else {
      esimd::simd<float, kAcc> hf = hv;  // the bf16 h the quantiser launch read
      esimd::simd<float, kR> am;
#pragma unroll
      for (int r = 0; r < kR; ++r) am[r] = esimd::hmax<float>(esimd::abs(hf.template select<kW, 1>(r * kW).read()));
      esimd::barrier();  // last g's SLM reads done before reusing SLM for h-group max
      esimd::slm_block_store<float, kR>(static_cast<uint32_t>(lid * kR * sizeof(float)), am);
      esimd::barrier();
      const int grp = lid / w8::kA8QuantTiles, gl = lid % w8::kA8QuantTiles;
#pragma unroll
      for (int i = 0; i < w8::kA8QuantTiles; ++i)
        am = esimd::max(am, esimd::slm_block_load<float, kR>(static_cast<uint32_t>((grp * w8::kA8QuantTiles + i) * kR * sizeof(float))));
      esimd::simd<float, kR> inv(0.f), sv(0.f);  // a group of zeros: codes 0, scale 0
      const esimd::simd_mask<kR> nz = am > 0.f;
      inv.merge(esimd::div_ieee(esimd::simd<float, kR>(127.f), am), nz);
      sv.merge(esimd::div_ieee(am, esimd::simd<float, kR>(127.f)), nz);
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (r >= m) break;
        const esimd::simd<float, kW> t = esimd::rnde<float, kW>(hf.template select<kW, 1>(r * kW) * static_cast<float>(inv[r]));
        const esimd::simd<int8_t, kW> qv = esimd::max(esimd::min(t, 127.f), -127.f);
        esimd::block_store<int8_t, kW>(hq + static_cast<size_t>(pos[r]) * gm.I + j * kW, qv);
        if (gl == 0) hs[static_cast<size_t>(pos[r]) * NH + j / w8::kA8QuantTiles] = sv[r];
      }
    }
  });
}

sycl::event moe_rows_i8_gate_up_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc, bool quant) {
  check(s, "moe_rows_i8_gate_up_a8");
  if (!sc.xq || !sc.xs || (quant && (!sc.hq || !sc.hs))) throw std::invalid_argument("moe_rows_i8_gate_up_a8: no xq / xs (quant: hq / hs) scratch");
  const Geo gm = geo_of(s);
  if (gm.TI % 16 == 0) return quant ? rows_gate_up_a8<true, 16>(q, s, max_segs, w, sc) : rows_gate_up_a8<false, 16>(q, s, max_segs, w, sc);
  return quant ? rows_gate_up_a8<true, 8>(q, s, max_segs, w, sc) : rows_gate_up_a8<false, 8>(q, s, max_segs, w, sc);
}

template <int WG, int TW>
sycl::event rows_down_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert((WG == 8 && TW == 1) || (WG == 16 && (TW == 1 || TW == 2)), "W8A8 down shape");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const int8_t *hq = sc.hq;
  const float *hs = sc.hs;
  bf16 *y = sc.y;
  const int NH = gm.I / kHalfK;  // h scales per list row
  constexpr int kTilesWg = WG * TW;
  const int wgs_per_half = gm.T / kTilesWg;
  const size_t total_wgs = static_cast<size_t>(max_segs) * 2 * static_cast<size_t>(wgs_per_half);
  constexpr uint32_t kHalfBytes = kR * kHalfK;  // 512 B: 8 rows x 64 int8
  constexpr uint32_t kABytes = 2u * kHalfBytes;  // 1024 B: [hh=0][hh=1]
  constexpr uint32_t kSlotBytes = kABytes + 64u;  // + 64 B (2 x 8 fp32 scales)
  constexpr uint32_t kSlmBytes = 2u * kSlotBytes;  // 2176 B double-buffered SLM
  return q.parallel_for<I8RowsDownA8K<WG, TW>>(sycl::nd_range<1>(total_wgs * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlmBytes>();
    const int wg = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    const int sid = wg / (2 * wgs_per_half), rem = wg % (2 * wgs_per_half);
    const int hb = rem / wgs_per_half, t0 = (rem % wgs_per_half) * kTilesWg + lid * TW;
    if (sid >= seg_n[0]) return;  // uniform across work-group
    const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
    const int e = sp[0], p0 = sp[1], n = sp[2];
    const int m = n - hb * kR;
    if (m <= 0) return;  // uniform across work-group
    int pos[kR];
    seg_rows<kR>(p0, n, hb, pos);
    const uint8_t *blob = blobs[e];
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    esimd::simd<float, kAcc> acc[TW];
#pragma unroll
    for (int tw = 0; tw < TW; ++tw) acc[tw] = esimd::simd<float, kAcc>(0.f);
    for (int g = 0; g < gm.CB; ++g) {
      const uint32_t off = static_cast<uint32_t>(g & 1) * kSlotBytes;
      if constexpr (WG == 16) {
        const int sr = lid / 2, sh = lid % 2;
        esimd::slm_block_store<int8_t, kHalfK>(off + static_cast<uint32_t>(sh) * kHalfBytes + static_cast<uint32_t>(sr * kHalfK),
                                               esimd::block_load<int8_t, kHalfK>(hq + static_cast<size_t>(pos[sr]) * gm.I + static_cast<size_t>(g) * kGroup + sh * kHalfK));
        esimd::slm_scalar_store<float>(off + kABytes + static_cast<uint32_t>((sh * kR + sr) * sizeof(float)), hs[static_cast<size_t>(pos[sr]) * NH + 2 * g + sh]);
      } else {
#pragma unroll
        for (int sh = 0; sh < 2; ++sh) {
          esimd::slm_block_store<int8_t, kHalfK>(off + static_cast<uint32_t>(sh) * kHalfBytes + static_cast<uint32_t>(lid * kHalfK),
                                                 esimd::block_load<int8_t, kHalfK>(hq + static_cast<size_t>(pos[lid]) * gm.I + static_cast<size_t>(g) * kGroup + sh * kHalfK));
          esimd::slm_scalar_store<float>(off + kABytes + static_cast<uint32_t>((sh * kR + lid) * sizeof(float)), hs[static_cast<size_t>(pos[lid]) * NH + 2 * g + sh]);
        }
      }
      esimd::barrier();
#pragma unroll
      for (int hh = 0; hh < kGroup / kHalfK; ++hh) {
        esimd::simd<int8_t, kR * kHalfK> a;
        a.template select<256, 1>(0) = esimd::slm_block_load<int8_t, 256>(off + static_cast<uint32_t>(hh) * kHalfBytes);
        a.template select<256, 1>(256) = esimd::slm_block_load<int8_t, 256>(off + static_cast<uint32_t>(hh) * kHalfBytes + 256u);
        const esimd::simd<float, kR> sar = esimd::slm_block_load<float, kR>(off + kABytes + static_cast<uint32_t>(hh * kR * sizeof(float)));
        esimd::simd<float, kAcc> sa;
#pragma unroll
        for (int r = 0; r < kR; ++r) sa.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(static_cast<float>(sar[r]));
#pragma unroll
        for (int tw = 0; tw < TW; ++tw) {
          const uint8_t *bd = codes + (static_cast<size_t>(g) * gm.T + t0 + tw) * kTile;
          const esimd::simd<float, kAcc> d = i8t::dot_s8<kHalfK / i8t::kK8>(bd, hh * (kHalfK / i8t::kK8), a);
          acc[tw] = fma_acc<kAcc>(acc[tw], d, sa);
        }
      }
    }
#pragma unroll
    for (int tw = 0; tw < TW; ++tw) {
      const int t = t0 + tw;
      acc[tw] = acc[tw] * per_row<kR>(esimd::block_load<float, kW>(scl + t * kW));
      esimd::simd<bf16, kAcc> yb = acc[tw];
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = yb.template select<kW, 1>(r * kW);
        v.copy_to(y + static_cast<size_t>(pos[r]) * gm.H + t * kW);
      }
    }
  });
}

sycl::event moe_rows_i8_down_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_i8_down_a8");
  if (!sc.hq || !sc.hs) throw std::invalid_argument("moe_rows_i8_down_a8: no hq / hs scratch");
  const Geo gm = geo_of(s);
  if (gm.T % 32 == 0) return rows_down_a8<16, 2>(q, s, max_segs, w, sc);
  if (gm.T % 16 == 0) return rows_down_a8<16, 1>(q, s, max_segs, w, sc);
  return rows_down_a8<8, 1>(q, s, max_segs, w, sc);
}

}  // namespace xenithium::kernels
