// Changed by khr0za.
// Xenithium · FP8 E4M3, group-32 int8 and NVFP4 routed experts (moe_fp8.hpp): the decode slot pair and the moe_rows segment
// pair, each kernel a template on the weight form F (MoeWeightFormat::fp8, i8g32 or nvfp4).
#include "xenithium/kernels/moe/moe_fp8.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "nvfp4_chain.hpp"
#include "w8_rows.hpp"
#include "xenithium/kernels/tile/fp8_tile.hpp"
#include "xenithium/kernels/tile/i8_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

using w8::a_rows;
using w8::block_at;
using w8::by_form;
using w8::by_row_tier;
using w8::Geo;
using w8::geo_of;
using w8::gu_slm_bytes;
using w8::kGroup;
using w8::kR;
using w8::kW;
using w8::mask_rows;
using w8::seg_rows;
using w8::Shared;
using w8::sigmoid_v;
using w8::slot_entry;
using w8::StepGrid;
constexpr int kSeg = kMoeSegRows;
constexpr float kWiden = fp8t::kWidenScale;  // widen gives w x 2^-8
static_assert(gu_slm_bytes(8, 1) == 1024 && gu_slm_bytes(8, kR) == 8192, "gate_up at k split 8: 1 KiB of SLM for a 1-row step, 8 KiB else");

template <MoeWeightFormat F, int KS, int RC>
class Fp8GateUpK;
template <MoeWeightFormat F>
class Fp8DownK;
template <MoeWeightFormat F>
class Fp8RowsGateUpK;
template <MoeWeightFormat F>
class Fp8RowsDownK;

// An 8-row block's activations as form F's DPAS takes them.
template <MoeWeightFormat F, int N>
inline esimd::simd<bf16, N> operand_of(esimd::simd<bf16, N> a) SYCL_ESIMD_FUNCTION {
  if constexpr (F == MoeWeightFormat::nvfp4) return fp4t::shift_a<N>(a);
  else return a;
}

// acc + a b with one rounding: the per-segment rows kernels' group accumulate, spelled as the block kernels'
// (moe_rows_fp8_blk.cpp) so both round alike whatever the compiler contracts.
template <int N>
inline esimd::simd<float, N> fma_acc(esimd::simd<float, N> acc, esimd::simd<float, N> a, float b) SYCL_ESIMD_FUNCTION {
  return esimd::simd<float, N>(__builtin_elementwise_fma(a.data(), esimd::simd<float, N>(b).data(), acc.data()));
}

void check(const MoeShape &s, const char *who) {
  if (!s.tp || s.hidden % kGroup || s.rot || s.a8) throw std::invalid_argument(std::string(who) + ": FP8, group-32 int8 and NVFP4 experts need the TP layout, a 128-multiple hidden, no rot / a8");
  moe_check_columns(s, kMoeSpanGroup, who);  // no card's span cuts a 128 x 128 scale block
}

// ---- decode gate_up: a work-group per (slot, 8-row block, tile), KS items over the k groups -------------------
// The grid: w8_step.hpp's StepGrid (the shared slot's work-groups first, w8_rows.hpp). RC: the most rows of a block (8;
// 1 for a 1-row step: 1 / 8 of the shared local memory).
template <MoeWeightFormat F, int KS, int RC>
sycl::event gate_up_dec(sycl::queue &q, const MoeShape &s, int shape, int step_rows, const StepGrid &grid, const bf16 *x, const MoeWeights &w,
                        const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const Shared sh = w8::shared_of(s, w, shape);
  const int tiles = grid.shared_rows ? std::max(gm.TI, sh.tiles) : gm.TI, topk = s.topk;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  const MoeBlobLayout lay = w.blob;
  return q.parallel_for<Fp8GateUpK<F, KS, RC>>(
      sycl::nd_range<2>({static_cast<size_t>(grid.rows0()), static_cast<size_t>(tiles) * KS}, {1, static_cast<size_t>(KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<gu_slm_bytes(KS, RC)>();
        [[maybe_unused]] constexpr uint32_t kSlot = RC * kW * sizeof(float);
        const int g0 = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_group(1)), part = static_cast<int>(it.get_local_id(1));
        if (g0 < grid.shared_rows) {
          w8::shared_gate_up<KS, RC>(sh, gm, rt, step_rows, x, hbuf, g0, j, part);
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
        const int cb = j * kW / kGroup;
        // The slot's 8-row blocks: this grid row's one, or (the 64-row shape) each in turn.
        for (int b = v % grid.slot_rows; b * kR < c; b += grid.slot_rows) {
          if constexpr (KS > 1) {
            if (b >= grid.slot_rows) esimd::barrier();  // item 0 has read the last block's sums: SLM is free again
          }
          const int n = c - b * kR;  // this block's rows and those after it
          // The block on the launch's row count (8, or 1 for a 1-row step), its weights through L2.
          // Registers of 128 at 8 rows: fp8t::dot's 76 + 16 (ag, au) = 92; i8t::chain_g32's 78 + 8 (the other of ag, au) = 86;
          // fp4e::chain's 68 + 8 = 76.
          {
            constexpr int M = RC;
            constexpr int kA = M * kW;
            int rows[M];
            mask_rows<M>(lo, hi, b * kR, rows);
            esimd::simd<float, kA> ag(0.f), au(0.f);
            const int g1 = (part + 1) * gm.G / KS;
            for (int g = part * gm.G / KS; g < g1; ++g) {
              const esimd::simd<bf16, M * kGroup> a = operand_of<F, M * kGroup>(a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows));
              if constexpr (F == MoeWeightFormat::nvfp4) {
                const ptrdiff_t ng = w8::gu_block(gm.TI, j, g, 0), nu = w8::gu_block(gm.TI, j, g, 1);
                ag = fp4e::chain<M>(ag, fp4e::codes_of(codes, ng), fp4e::scales_of(blob + lay.gu_scales, ng), a);
                au = fp4e::chain<M>(au, fp4e::codes_of(codes, nu), fp4e::scales_of(blob + lay.gu_scales, nu), a);
              } else if constexpr (F == MoeWeightFormat::i8g32) {
                const ptrdiff_t ng = w8::gu_block(gm.TI, j, g, 0), nu = w8::gu_block(gm.TI, j, g, 1);
                ag = i8t::chain_g32<M>(ag, block_at(codes, ng), i8t::block_scales(blob + lay.gu_scales, ng), a);
                au = i8t::chain_g32<M>(au, block_at(codes, nu), i8t::block_scales(blob + lay.gu_scales, nu), a);
              } else {
                const float sg = scl[g * 2 * gm.CB + cb] * kWiden, su = scl[g * 2 * gm.CB + gm.CB + cb] * kWiden;
                ag += fp8t::dot<M>(block_at(codes, w8::gu_block(gm.TI, j, g, 0)), a) * sg;
                au += fp8t::dot<M>(block_at(codes, w8::gu_block(gm.TI, j, g, 1)), a) * su;
              }
            }
            if constexpr (KS > 1) {
              esimd::slm_block_store<float, kA>(2 * part * kSlot, ag);
              esimd::slm_block_store<float, kA>((2 * part + 1) * kSlot, au);
              esimd::barrier();
              if (part != 0) continue;
              ag = esimd::simd<float, kA>(0.f), au = esimd::simd<float, kA>(0.f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                ag += esimd::slm_block_load<float, kA>(2 * p * kSlot);
                au += esimd::slm_block_load<float, kA>((2 * p + 1) * kSlot);
              }
            }
            if constexpr (F == MoeWeightFormat::nvfp4) ag *= fp4e::multiplier(blob + lay.gu_scales, 0), au *= fp4e::multiplier(blob + lay.gu_scales, 1);
            const esimd::simd<float, kA> gb = esimd::simd<bf16, kA>(ag);
            const esimd::simd<float, kA> ub = esimd::simd<bf16, kA>(au);
            esimd::simd<bf16, kA> hv = gb * sigmoid_v<kA>(gb) * ub;
#pragma unroll
            for (int r = 0; r < M; ++r) {
              if (r >= n) break;
              const esimd::simd<bf16, kW> hr = hv.template select<kW, 1>(r * kW);
              hr.copy_to(hbuf + static_cast<size_t>(slot_entry(rt, grid.wide, shape, topk, u, rows[r])) * gm.HW + j * kW);
            }
          }
        }
      });
}

// ---- decode down: an item per (slot, 8-row block, output tile) -----------------------------------------------------
// shared_parts > 0: the shared slot's work-groups lead the grid (its k parts, w8_rows.hpp).
template <MoeWeightFormat F>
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
  const size_t items = static_cast<size_t>((gm.T + kWg - 1) / kWg * kWg);
  return q.parallel_for<Fp8DownK<F>>(sycl::nd_range<2>({static_cast<size_t>(grid.rows0()), items}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int g0 = static_cast<int>(it.get_group(0));
    const int t = static_cast<int>(it.get_global_id(1));
    if (t >= gm.T) return;
    if (g0 < grid.shared_rows) {
      w8::shared_down(sh, gm, rt, step_rows, hbuf, part, g0, t, shared_parts);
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
    const int cb = t * kW / kGroup;
    for (int b = v % grid.slot_rows; b * kR < c; b += grid.slot_rows) {  // as gate_up
      const int n = c - b * kR;
      {
        constexpr int M = kR, kA = M * kW;
        int rows[M], ent[M];
        mask_rows<M>(lo, hi, b * kR, rows);
#pragma unroll
        for (int r = 0; r < M; ++r) ent[r] = slot_entry(rt, grid.wide, shape, topk, u, rows[r]);
        esimd::simd<float, kA> acc(0.f);
        for (int g = 0; g < gm.CB; ++g) {
          const esimd::simd<bf16, M * kGroup> a = operand_of<F, M * kGroup>(a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.HW, ent));
          if constexpr (F == MoeWeightFormat::nvfp4) {
            const ptrdiff_t nb = w8::dn_block(gm.T, t, g);
            acc = fp4e::chain<M>(acc, fp4e::codes_of(codes, nb), fp4e::scales_of(blob + lay.dn_scales, nb), a);
          } else if constexpr (F == MoeWeightFormat::i8g32) {
            const ptrdiff_t nb = w8::dn_block(gm.T, t, g);
            acc = i8t::chain_g32<M>(acc, block_at(codes, nb), i8t::block_scales(blob + lay.dn_scales, nb), a);
          } else {
            const float sd = scl[g * gm.HB + cb] * kWiden;
            acc += fp8t::dot<M>(block_at(codes, w8::dn_block(gm.T, t, g)), a) * sd;
          }
        }
        if constexpr (F == MoeWeightFormat::nvfp4) acc *= fp4e::multiplier(blob + lay.dn_scales, 0);
        esimd::simd<float, kA> y = acc;
        if (round_y) y = esimd::simd<bf16, kA>(y);
#pragma unroll
        for (int r = 0; r < M; ++r) {
          if (r >= n) break;
          const esimd::simd<float, kW> yr = y.template select<kW, 1>(r * kW);
          yr.copy_to(part + static_cast<size_t>(ent[r]) * gm.H + t * kW);
        }
      }
    }
  });
}

// A decode launch's arguments: the shape (4, 8, 16, 32 or 64 rows), the step's rows (0: not known, the shape's) and
// the shared slot.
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

sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit,
                            int step_rows, bool shared) {
  check(s, "moe_fp8_gate_up");
  const StepGrid grid = dec_grid("moe_fp8_gate_up", shape, step_rows, live, shared);
  if (grid.rows0() == 0) return sycl::event{};
  auto by_ks = [&]<MoeWeightFormat F, int RC>() {
    return ksplit >= 8   ? gate_up_dec<F, 8, RC>(q, s, shape, step_rows, grid, x, w, sc)
           : ksplit >= 4 ? gate_up_dec<F, 4, RC>(q, s, shape, step_rows, grid, x, w, sc)
           : ksplit >= 2 ? gate_up_dec<F, 2, RC>(q, s, shape, step_rows, grid, x, w, sc)
                         : gate_up_dec<F, 1, RC>(q, s, shape, step_rows, grid, x, w, sc);
  };
  return by_form(s, [&]<MoeWeightFormat F>() { return step_rows == 1 ? by_ks.template operator()<F, 1>() : by_ks.template operator()<F, kR>(); });
}

sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc, int step_rows, int shared_parts) {
  check(s, "moe_fp8_down");
  if (shared_parts != 0 && shared_parts != 1 && shared_parts != 2 && shared_parts != 4) throw std::invalid_argument("moe_fp8_down: the shared slot's k parts 1, 2 or 4");
  const StepGrid grid = dec_grid("moe_fp8_down", shape, step_rows, live, shared_parts > 0);
  if (grid.rows0() == 0) return sycl::event{};
  return by_form(s, [&]<MoeWeightFormat F>() { return down_dec<F>(q, s, shape, step_rows, grid, shared_parts, w, sc); });
}

// ---- moe_rows: an item per (segment, 8-row half, tile) --------------------------------------------------------
namespace {
template <MoeWeightFormat F>
sycl::event rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert(kSeg == 2 * kR, "a segment is two 8-row halves");
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  bf16 *hbuf = sc.h;
  const size_t per_seg = 2 * static_cast<size_t>(gm.TI), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<Fp8RowsGateUpK<F>>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
    const int cb = j * kW / kGroup;
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M], rows[M];
      seg_rows<M>(p0, n, hb, pos);
#pragma unroll
      for (int r = 0; r < M; ++r) rows[r] = row[pos[r]];
      esimd::simd<float, kA> ag(0.f), au(0.f);
      for (int g = 0; g < gm.G; ++g) {
        const esimd::simd<bf16, M * kGroup> a = operand_of<F, M * kGroup>(a_rows<M>(x + static_cast<size_t>(g) * kGroup, gm.H, rows));
        if constexpr (F == MoeWeightFormat::nvfp4) {
          const ptrdiff_t ng = w8::gu_block(gm.TI, j, g, 0), nu = w8::gu_block(gm.TI, j, g, 1);
          ag = fp4e::chain<M>(ag, fp4e::codes_of(codes, ng), fp4e::scales_of(blob + lay.gu_scales, ng), a);
          au = fp4e::chain<M>(au, fp4e::codes_of(codes, nu), fp4e::scales_of(blob + lay.gu_scales, nu), a);
        } else if constexpr (F == MoeWeightFormat::i8g32) {
          const ptrdiff_t ng = w8::gu_block(gm.TI, j, g, 0), nu = w8::gu_block(gm.TI, j, g, 1);
          ag = i8t::chain_g32<M>(ag, block_at(codes, ng), i8t::block_scales(blob + lay.gu_scales, ng), a);
          au = i8t::chain_g32<M>(au, block_at(codes, nu), i8t::block_scales(blob + lay.gu_scales, nu), a);
        } else {
          const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kFp8TileBytes;
          ag = fma_acc<kA>(ag, fp8t::dot<M>(bg, a), scl[g * 2 * gm.CB + cb] * kWiden);
          au = fma_acc<kA>(au, fp8t::dot<M>(bg + static_cast<size_t>(gm.TI) * kFp8TileBytes, a), scl[g * 2 * gm.CB + gm.CB + cb] * kWiden);
        }
      }
      if constexpr (F == MoeWeightFormat::nvfp4) ag *= fp4e::multiplier(blob + lay.gu_scales, 0), au *= fp4e::multiplier(blob + lay.gu_scales, 1);
      const esimd::simd<float, kA> gb = esimd::simd<bf16, kA>(ag);
      const esimd::simd<float, kA> ub = esimd::simd<bf16, kA>(au);
      esimd::simd<bf16, kA> hv = gb * sigmoid_v<kA>(gb) * ub;
#pragma unroll
      for (int r = 0; r < M; ++r) {
        if (r >= m) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(pos[r]) * gm.I + j * kW);
      }
    });
  });
}

template <MoeWeightFormat F>
sycl::event rows_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  const Geo gm = geo_of(s);
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  const size_t per_seg = 2 * static_cast<size_t>(gm.T), items = static_cast<size_t>(max_segs) * per_seg;
  constexpr int kWg = 8;
  return q.parallel_for<Fp8RowsDownK<F>>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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
    const int cb = t * kW / kGroup;
    by_row_tier(m, [&]<int M>() SYCL_ESIMD_FUNCTION {
      constexpr int kA = M * kW;
      int pos[M];
      seg_rows<M>(p0, n, hb, pos);
      esimd::simd<float, kA> acc(0.f);
      for (int g = 0; g < gm.CB; ++g) {
        const esimd::simd<bf16, M * kGroup> a = operand_of<F, M * kGroup>(a_rows<M>(hbuf + static_cast<size_t>(g) * kGroup, gm.I, pos));
        if constexpr (F == MoeWeightFormat::nvfp4) {
          const ptrdiff_t nb = w8::dn_block(gm.T, t, g);
          acc = fp4e::chain<M>(acc, fp4e::codes_of(codes, nb), fp4e::scales_of(blob + lay.dn_scales, nb), a);
        } else if constexpr (F == MoeWeightFormat::i8g32) {
          const ptrdiff_t nb = w8::dn_block(gm.T, t, g);
          acc = i8t::chain_g32<M>(acc, block_at(codes, nb), i8t::block_scales(blob + lay.dn_scales, nb), a);
        } else {
          acc = fma_acc<kA>(acc, fp8t::dot<M>(codes + (static_cast<size_t>(g) * gm.T + t) * kFp8TileBytes, a), scl[g * gm.HB + cb] * kWiden);
        }
      }
      if constexpr (F == MoeWeightFormat::nvfp4) acc *= fp4e::multiplier(blob + lay.dn_scales, 0);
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
}  // namespace

sycl::event moe_rows_fp8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_fp8_gate_up");
  return by_form(s, [&]<MoeWeightFormat F>() { return rows_gate_up<F>(q, s, max_segs, x, w, sc); });
}

sycl::event moe_rows_fp8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  check(s, "moe_rows_fp8_down");
  return by_form(s, [&]<MoeWeightFormat F>() { return rows_down<F>(q, s, max_segs, w, sc); });
}

}  // namespace xenithium::kernels
