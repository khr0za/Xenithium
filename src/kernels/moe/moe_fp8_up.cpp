// EXPERIMENT (XEN_DEC_AB): upstream 9ffd2773's FP8 decode pair in its own namespace.
// Xenithium · FP8 E4M3 routed experts (moe_fp8.hpp): the decode slot pair and the moe_rows segment pair.
#include "xenithium/kernels/moe/moe_fp8.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/tile/fp8_tile.hpp"

namespace xenithium::kernels::upfp8 {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

constexpr int kW = 16;      // columns per tile
constexpr int kGroup = 128;  // k per block (= the scale block)
constexpr int kR = 8;       // rows per DPAS chain
constexpr int kAcc = kR * kW;
namespace xmx = esimd::xmx;
using fp8t::widen;
using fp8t::kBlockBytes;
// gsum (M x 16 fp32, in units of 2^-8 * scale) = A (M x 128 bf16) * one FP8 block, or
// its first CALLS DPAS calls (16 k each: a partial last K group, no padding read).
template <int M, int CALLS = w4::kCalls>
inline esimd::simd<float, M * kW4Width> dot(const uint8_t *wp, esimd::simd<bf16, M * kW4Group> a_group)
    SYCL_ESIMD_FUNCTION {
  constexpr int kCalls = CALLS, kCallElems = bf16t::kCallElems;  // 256 bytes per call
  constexpr int kBytes = kCalls * kCallElems;
  esimd::simd<uint8_t, kBytes> raw;
  if constexpr (kBytes % 512 == 0) {
#pragma unroll
    for (int j = 0; j < kBytes / 512; ++j)
      raw.template select<512, 1>(j * 512) = esimd::block_load<uint8_t, 512>(wp + j * 512);
  } else {
#pragma unroll
    for (int j = 0; j < kBytes / 256; ++j)
      raw.template select<256, 1>(j * 256) = esimd::block_load<uint8_t, 256>(wp + j * 256);
  }
  esimd::simd<float, M * kW4Width> gsum(0.f);
#pragma unroll
  for (int j = 0; j < kCalls; ++j) {
    const esimd::simd<bf16, kCallElems> bj = widen<kCallElems>(raw.template select<kCallElems, 1>(j * kCallElems));
    esimd::simd<bf16, M * w4::kKPerCall> a_tile;
#pragma unroll
    for (int row = 0; row < M; ++row)
      a_tile.template select<w4::kKPerCall, 1>(row * w4::kKPerCall) =
          a_group.template select<w4::kKPerCall, 1>(row * kW4Group + j * w4::kKPerCall);
    gsum = xmx::dpas<8, M, float, float, bf16, bf16>(gsum, bj, a_tile);
  }
  return gsum;
}

constexpr float kWiden = fp8t::kWidenScale;  // widen gives w x 2^-8

template <int KS>
class Fp8GateUpK;
class Fp8DownK;

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// The kR rows of a slot's mask after its first `skip` rows, ascending; the tail repeats the last row. Returns the rows
// stored (<= 0: none).
inline int mask_rows(uint32_t mask, int skip, int (&rows)[kR]) SYCL_ESIMD_FUNCTION {
  const int total = __builtin_popcount(mask);
  for (int i = 0; i < skip && mask != 0u; ++i) mask &= mask - 1u;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kR; ++i) {
    last = mask != 0u ? __builtin_ctz(mask) : last;
    rows[i] = last;
    mask &= mask - 1u;  // 0 stays 0
  }
  return total - skip;
}

// kR rows of a bf16 matrix (row r at p + rows[r] * ld) -> one 128-k A operand.
inline esimd::simd<bf16, kR * kGroup> a_rows(const bf16 *p, size_t ld, const int (&rows)[kR]) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kR * kGroup> a;
#pragma unroll
  for (int r = 0; r < kR; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(p + static_cast<size_t>(rows[r]) * ld);
  return a;
}

struct Geo {
  int H, I, TI, G, CB, HB, T, HW;
};
Geo geo_of(const MoeShape &s) {
  Geo g;
  g.H = s.hidden, g.I = s.inter_local(), g.TI = g.I / kW, g.G = g.H / kGroup, g.CB = g.I / kGroup, g.HB = g.H / kGroup, g.T = g.H / kW;
  g.HW = std::max(s.inter, s.shared_inter);
  return g;
}
void check(const MoeShape &s, const char *who) {
  if (!s.tp || s.hidden % kGroup || s.rot || s.a8) throw std::invalid_argument(std::string(who) + ": FP8 experts need the TP layout, a 128-multiple hidden, no rot / a8");
}

// ---- decode gate_up: a work-group per (slot, 8-row block, tile), KS items over the k groups -------------------
template <int KS>
sycl::event gate_up_dec(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const int nb = (shape + kR - 1) / kR;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  const MoeBlobLayout lay = w.blob;
  return q.parallel_for<Fp8GateUpK<KS>>(
      sycl::nd_range<2>({static_cast<size_t>(live) * nb, static_cast<size_t>(gm.TI) * KS}, {1, static_cast<size_t>(KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * KS * kAcc * sizeof(float)>();
        const int g0 = static_cast<int>(it.get_group(0)), u = g0 / nb, b = g0 % nb;
        const int j = static_cast<int>(it.get_group(1)), part = static_cast<int>(it.get_local_id(1));
        if (u >= rt->count) return;  // every exit is uniform per work-group
        const uint8_t *blob = rt->blob[u];
        if (!blob) return;
        int rows[kR];
        const int n = mask_rows(rt->mask[u], b * kR, rows);
        if (n <= 0) return;
        const uint8_t *codes = blob + lay.gu_codes;
        const float *scl = reinterpret_cast<const float *>(blob + lay.gu_scales);
        const int cb = j * kW / kGroup;
        esimd::simd<float, kAcc> ag(0.f), au(0.f);
        for (int g = part * gm.G / KS; g < (part + 1) * gm.G / KS; ++g) {
          const esimd::simd<bf16, kR * kGroup> a = a_rows(x + static_cast<size_t>(g) * kGroup, gm.H, rows);
          const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * gm.TI + j) * kFp8TileBytes;
          const float sg = scl[g * 2 * gm.CB + cb] * kWiden, su = scl[g * 2 * gm.CB + gm.CB + cb] * kWiden;
          ag += dot<kR>(bg, a) * sg;
          au += dot<kR>(bg + static_cast<size_t>(gm.TI) * kFp8TileBytes, a) * su;
        }
        if constexpr (KS > 1) {
          esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(2 * part * kAcc * sizeof(float)), ag);
          esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((2 * part + 1) * kAcc * sizeof(float)), au);
          esimd::barrier();
          if (part != 0) return;
          ag = esimd::simd<float, kAcc>(0.f), au = esimd::simd<float, kAcc>(0.f);
#pragma unroll
          for (int p = 0; p < KS; ++p) {
            ag += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(2 * p * kAcc * sizeof(float)));
            au += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((2 * p + 1) * kAcc * sizeof(float)));
          }
        }
        const esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(ag);
        const esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(au);
        esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
        bf16 *hp = hbuf + static_cast<size_t>(u) * shape * gm.HW + j * kW;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (r >= n) break;
          const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
          v.copy_to(hp + static_cast<size_t>(rows[r]) * gm.HW);
        }
      });
}

// ---- decode down: an item per (slot, 8-row block, output tile) ----------------------------------------------------
sycl::event down_dec(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc) {
  const Geo gm = geo_of(s);
  const int nb = (shape + kR - 1) / kR;
  const MoeRoute *rt = sc.route;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const bool round_y = s.down_bf16;
  constexpr int kWg = 16;
  const size_t tiles = static_cast<size_t>((gm.T + kWg - 1) / kWg * kWg);
  return q.parallel_for<Fp8DownK>(sycl::nd_range<2>({static_cast<size_t>(live) * nb, tiles}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int g0 = static_cast<int>(it.get_group(0)), u = g0 / nb, b = g0 % nb;
    const int t = static_cast<int>(it.get_global_id(1));
    if (t >= gm.T || u >= rt->count) return;
    const uint8_t *blob = rt->blob[u];
    if (!blob) return;
    int rows[kR];
    const int n = mask_rows(rt->mask[u], b * kR, rows);
    if (n <= 0) return;
    const uint8_t *codes = blob + lay.dn_codes;
    const float *scl = reinterpret_cast<const float *>(blob + lay.dn_scales);
    const bf16 *hp = hbuf + static_cast<size_t>(u) * shape * gm.HW;
    const int cb = t * kW / kGroup;
    esimd::simd<float, kAcc> acc(0.f);
    for (int g = 0; g < gm.CB; ++g) {
      const esimd::simd<bf16, kR * kGroup> a = a_rows(hp + static_cast<size_t>(g) * kGroup, gm.HW, rows);
      acc += dot<kR>(codes + (static_cast<size_t>(g) * gm.T + t) * kFp8TileBytes, a) * (scl[g * gm.HB + cb] * kWiden);
    }
    if (round_y) acc = esimd::simd<bf16, kAcc>(acc);
    float *pp = part + static_cast<size_t>(u) * shape * gm.H + t * kW;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (r >= n) break;
      const esimd::simd<float, kW> v = acc.template select<kW, 1>(r * kW);
      v.copy_to(pp + static_cast<size_t>(rows[r]) * gm.H);
    }
  });
}

}  // namespace

sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit) {
  check(s, "moe_fp8_gate_up");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_fp8_gate_up: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return ksplit >= 8   ? gate_up_dec<8>(q, s, shape, live, x, w, sc)
         : ksplit >= 4 ? gate_up_dec<4>(q, s, shape, live, x, w, sc)
         : ksplit >= 2 ? gate_up_dec<2>(q, s, shape, live, x, w, sc)
                       : gate_up_dec<1>(q, s, shape, live, x, w, sc);
}

sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc) {
  check(s, "moe_fp8_down");
  if (shape < 1 || shape > kStepRows32 || live < 0) throw std::invalid_argument("moe_fp8_down: shape 1..32 rows");
  if (live == 0) return sycl::event{};
  return down_dec(q, s, shape, live, w, sc);
}

}  // namespace xenithium::kernels::upfp8
