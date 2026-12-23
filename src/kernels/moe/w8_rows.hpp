// Xenithium · row helpers shared by the 8-bit routed-expert kernels (moe_fp8.cpp, moe_i8.cpp): which rows a DPAS call
// of repeat count M carries, their A operand, the row tiers, and the shared expert's work-groups of the decode
// launches. Device code, private to src/kernels/moe (the plain integer part: moe/w8_step.hpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "moe_dev.hpp"
#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/w8_step.hpp"

namespace xenithium::kernels::w8 {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

inline constexpr int kGroup = 128;  // k per block

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// Row tiers: a block of c <= 8 rows computes on the DPAS repeat count of its tier - 1, 2, 4 or 8 rows - not always 8:
// fewer x / h row loads (a 1-row block loaded its one row eight times), a smaller part sum and epilogue. A row's sums
// do not depend on the other rows of its bf16 DPAS call (moe.cpp's by_row_tier), so every row keeps its bits whatever
// tier carries it. bf16 operands only: the integer DPAS changed bits at repeat counts 1-3 (moe.cpp), so the s8 x s8
// bodies stay on 8 rows. body: a generic lambda called as body.template operator()<rows of the tier>().
template <typename Body>
inline void by_row_tier(int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if (c <= 1) body.template operator()<1>();
  else if (c <= 2) body.template operator()<2>();
  else if (c <= 4) body.template operator()<4>();
  else body.template operator()<kR>();
}

// by_row_tier in a launch whose blocks hold at most RC rows (8, or 1: a 1-row step runs the 1-row body only).
template <int RC, typename Body>
inline void by_tier_to(int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if constexpr (RC == 1) body.template operator()<1>();
  else by_row_tier(c, body);
}

// A block of a routed slot of c rows in a decode launch whose blocks hold at most RC rows: body<rows, STREAM>. A
// single-use slot (one block) streams its weights past L2 on its row tier. A slot of more rows reads them through L2 and
// runs every block on 8 rows, its short tail too: one more body in the launch, not four. stream false (stream_slots):
// every slot of a launch of more than one row runs like the second kind.
template <int RC, typename Body>
inline void by_slot_tier(bool stream, int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if constexpr (RC == 1) {
    body.template operator()<1, true>();
  } else {
    if (!stream || !single_use(c)) body.template operator()<kR, false>();
    else if (c <= 1) body.template operator()<1, true>();
    else if (c <= 2) body.template operator()<2, true>();
    else if (c <= 4) body.template operator()<4, true>();
    else body.template operator()<kR, true>();
  }
}

// Block nb of a codes section (w8_step.hpp's numbers), nullptr for -1.
inline const uint8_t *block_at(const uint8_t *codes, ptrdiff_t nb) SYCL_ESIMD_FUNCTION { return nb < 0 ? nullptr : codes + nb * kFp8TileBytes; }

// The rows of 8-row half hb of a segment [p0, p0 + n): M list positions, past the last the last repeats.
template <int M>
inline void seg_rows(int p0, int n, int hb, int (&pos)[M]) SYCL_ESIMD_FUNCTION {
  const int m = n - hb * kR;
#pragma unroll
  for (int r = 0; r < M; ++r) pos[r] = p0 + hb * kR + (r < m ? r : m - 1);
}

// M rows of a bf16 matrix (row r at p + rows[r] * ld) -> one 128-k A operand.
template <int M>
inline esimd::simd<bf16, M * kGroup> a_rows(const bf16 *p, size_t ld, const int (&rows)[M]) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, M * kGroup> a;
#pragma unroll
  for (int r = 0; r < M; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(p + static_cast<size_t>(rows[r]) * ld);
  return a;
}

// One 16-column vector repeated for each of M rows (a per-column scale over an M x 16 tile).
template <int M>
inline esimd::simd<float, M * kW> per_row(esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, M * kW> o;
#pragma unroll
  for (int r = 0; r < M; ++r) o.template select<kW, 1>(r * kW) = v;
  return o;
}

struct Geo {
  int H, I, TI, G, CB, HB, T, HW;
};
inline Geo geo_of(const MoeShape &s) {
  Geo g;
  g.H = s.hidden, g.I = s.inter_local(), g.TI = g.I / kW, g.G = g.H / kGroup, g.CB = g.I / kGroup, g.HB = g.H / kGroup, g.T = g.H / kW;
  g.HW = std::max(s.inter, s.shared_inter);
  return g;
}

// h = bf16(bf16 g * sigmoid(bf16 g) * bf16 u), left to right: one expression for every launch and tier.
template <int N>
inline esimd::simd<bf16, N> silu_mul(esimd::simd<float, N> g, esimd::simd<float, N> u) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, N> gb = esimd::simd<bf16, N>(g);
  const esimd::simd<float, N> ub = esimd::simd<bf16, N>(u);
  const esimd::simd<float, N> gs = gb * sigmoid_v<N>(gb);
  const esimd::simd<float, N> h = gs * ub;
  return h;
}

// The h / partial entry of row r of routed slot u in a decode launch (moe.cpp's scratch_entry): [slot][row] up to the
// 32-row shape, (row, the slot's rank in the row's list) on the 64-row shape.
inline int slot_entry(const MoeRoute *rt, bool wide, int shape, int topk, int u, int r) SYCL_ESIMD_FUNCTION {
  if (wide) return moed::ranked_entry(r, moed::listed_rank(rt, u, r), topk);
  return u * shape + r;
}

// The shared expert in a decode launch of the 8-bit experts (MoeShape::w8_fused). Its work-groups lead the routed
// slots' grid, a grid row per 8-row block of the step, and form moe.cpp's sums: one int8 chain from zero per
// (projection, k part), the parts added in part order, then the column scale. The blocks run on the row tiers
// (moe.cpp's shared slot computes every row of the shape; a row's sums do not depend on its DPAS call's other rows).
// The 8-bit files are compiled with -fp-model=precise, so the part sums and silu keep the order written here.
struct Shared {
  const void *gu = nullptr, *dn = nullptr;               // MoeWeights::shared_gu / shared_down: int8 or bf16 tiles
  const float *gu_scale = nullptr, *dn_scale = nullptr;  // int8 row scales (nullptr for bf16)
  int st = 0;      // shared_inter / 16: the gate tiles (the up tiles follow them)
  int tiles = 0;   // a card's shared tiles (a fixed 1 / cards; the route record names which)
  int entry0 = 0;  // row r's h / partial entry is entry0 + r x pitch
  int pitch = 1;
};
inline Shared shared_of(const MoeShape &s, const MoeWeights &w, int shape) {
  Shared sh;
  sh.gu = w.shared_gu.w, sh.gu_scale = w.shared_gu.kind == DenseKind::i8 ? w.shared_gu.scale : nullptr;
  sh.dn = w.shared_down.w, sh.dn_scale = w.shared_down.kind == DenseKind::i8 ? w.shared_down.scale : nullptr;
  sh.st = s.shared_inter / kW, sh.tiles = sh.st / s.cards;
  if (shape > kStepRows32) sh.entry0 = moed::ranked_entry(0, s.topk, s.topk), sh.pitch = s.topk + 1;
  else sh.entry0 = shape * s.topk * shape;
  return sh;
}

// The shared slot's gate_up work-group (block b of the step's rows, tile j of this card's shared columns), item `part`
// of KS: the item's k part of gate and of up, then item 0 forms h. SLM slot 2 p holds part p's gate, 2 p + 1 its up,
// RC rows each. Every exit is uniform per work-group.
template <int KS, int RC>
inline void shared_gate_up(const Shared &sh, const Geo &gm, const MoeRoute *rt, int step_rows, const bf16 *x, bf16 *hbuf, int b, int j,
                           int part) SYCL_ESIMD_FUNCTION {
  const int s_lo = rt->shared_lo, row0 = b * kR;
  if (j >= rt->shared_hi - s_lo) return;
  const int n = step_rows - row0;  // this block's rows and those after it
  const int jt = s_lo + j, calls = gm.H / moed::kKCall, c0 = part * calls / KS, c1 = (part + 1) * calls / KS;
  by_tier_to<RC>(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
    constexpr int kA = M * kW;
    [[maybe_unused]] constexpr uint32_t kSlot = RC * kW * sizeof(float);
    const bf16 *xp = x + static_cast<size_t>(row0) * gm.H;
    esimd::simd<float, kA> g = moed::shared_dot<M>(sh.gu, sh.gu_scale, 2 * sh.st, jt, xp, gm.H, c0, c1);
    esimd::simd<float, kA> u = moed::shared_dot<M>(sh.gu, sh.gu_scale, 2 * sh.st, sh.st + jt, xp, gm.H, c0, c1);
    if constexpr (KS > 1) {
      esimd::slm_block_store<float, kA>(2 * part * kSlot, g);
      esimd::slm_block_store<float, kA>((2 * part + 1) * kSlot, u);
      esimd::barrier();
      if (part != 0) return;
      g = esimd::simd<float, kA>(0.f), u = esimd::simd<float, kA>(0.f);
#pragma unroll
      for (int p = 0; p < KS; ++p) {
        g = g + esimd::slm_block_load<float, kA>(2 * p * kSlot);
        u = u + esimd::slm_block_load<float, kA>((2 * p + 1) * kSlot);
      }
    }
    if (sh.gu_scale) {
      g = g * per_row<M>(esimd::block_load<float, kW>(sh.gu_scale + jt * kW));
      u = u * per_row<M>(esimd::block_load<float, kW>(sh.gu_scale + (sh.st + jt) * kW));
    }
    esimd::simd<bf16, kA> hv = silu_mul<kA>(g, u);
    bf16 *hp = hbuf + static_cast<size_t>(sh.entry0 + row0 * sh.pitch) * gm.HW + jt * kW;
#pragma unroll
    for (int r = 0; r < M; ++r) {
      if (r >= n) break;
      const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
      v.copy_to(hp + static_cast<size_t>(r) * sh.pitch * gm.HW);
    }
  });
}

// The shared slot's down item (block b of the step's rows, output tile t): `parts` chains over this card's shared
// columns (moe.cpp's k split of the shared down: there an item each), added in part order, times the row scale.
// Fp32, never rounded (MoeShape::down_bf16 rounds the routed experts only).
inline void shared_down(const Shared &sh, const Geo &gm, const MoeRoute *rt, int step_rows, const bf16 *hbuf, float *partial, int b, int t,
                        int parts) SYCL_ESIMD_FUNCTION {
  const int s_lo = rt->shared_lo, n_sh = rt->shared_hi - s_lo, row0 = b * kR;
  const int n = step_rows - row0;
  const int e0 = sh.entry0 + row0 * sh.pitch;
  by_row_tier(n, [&]<int M>() SYCL_ESIMD_FUNCTION {
    constexpr int kA = M * kW;
    const bf16 *hp = hbuf + static_cast<size_t>(e0) * gm.HW;
    const int ld = sh.pitch * gm.HW;
    esimd::simd<float, kA> acc = moed::shared_dot<M>(sh.dn, sh.dn_scale, gm.T, t, hp, ld, s_lo, s_lo + n_sh / parts);
    for (int pt = 1; pt < parts; ++pt) acc = acc + moed::shared_dot<M>(sh.dn, sh.dn_scale, gm.T, t, hp, ld, s_lo + pt * n_sh / parts, s_lo + (pt + 1) * n_sh / parts);
    if (sh.dn_scale) acc = acc * per_row<M>(esimd::block_load<float, kW>(sh.dn_scale + t * kW));
    float *pp = partial + static_cast<size_t>(e0) * gm.H + t * kW;
#pragma unroll
    for (int r = 0; r < M; ++r) {
      if (r >= n) break;
      const esimd::simd<float, kW> v = acc.template select<kW, 1>(r * kW);
      v.copy_to(pp + static_cast<size_t>(r) * sh.pitch * gm.H);
    }
  });
}

}  // namespace xenithium::kernels::w8
