// Changed by khr0za.
// Xenithium · MoE block over many rows.
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/tile/row_quant.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/util/env.hpp"
#include "comm/mailbox_esimd.hpp"
#include "moe/moe_iq_launch.hpp"
#include "moe/moe_iq_rows_int8.hpp"

namespace xenithium::kernels {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

// In-order queue: both gate lists consume x before either down list writes y.
// Each y slot holds 2H bytes, more than the 9H/8 bytes needed per input row.
void prepare_iq_rows(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, IqType gu,
                     MoeRowsScratch &sc, void *storage) {
  if (!storage || !x || rows <= 0 || s.hidden <= 0 || s.hidden % 256) return;
  auto *packed = static_cast<uint32_t *>(storage);
  moe_iq_rows_prequant(q, rows, s.hidden, x, gu, packed);
  sc.iq_x32 = packed;
}

constexpr int kW = 16;  // columns per tile
constexpr int kKCall = 16;
constexpr int kGroup = 128;
static_assert(kGroup == kMoeXGroup, "the x quantiser's groups are the weights' 128-k groups");
constexpr int kSeg = kMoeSegRows;  // 16
constexpr int kHalf = 64, kHalfBytes = kW4BlockBytes / 2;
constexpr int kLanes = 16;  // top-k sub-group
constexpr int kGroupItems = 1024;
constexpr int kCombineCols = 64;
// The combine's work-group: 8 items where a row's chunk count is a multiple of 8, else 1-item groups.
constexpr int kCombineGroupItems = 8;
// The most 64-column chunks one combine item takes on the one-card path.
constexpr int kCombineMaxChunksPerItem = 4;

// 64-column chunks per one-card combine item for `hidden` columns: the most of 4, 2, 1 that keeps a row's item count a
// multiple of kCombineGroupItems (a count that is not runs 1-item work-groups). Measured on a B70 (Qwen4-35B-A3B on one
// card, hidden 2,048, a 32K prompt, the combine kernels summed over its chunks): 4 chunks 128.8 ms, 2 129.7, 8 (1-item
// groups) 131.1, 1 143.8. Flash-Next's hidden 2,560 keeps 1 (40 items a row; 4 chunks would leave 10).
constexpr int combine_chunks_per_item(int hidden) {
  for (int ci = kCombineMaxChunksPerItem; ci > 1; ci /= 2)
    if (hidden % (kCombineCols * ci) == 0 && (hidden / (kCombineCols * ci)) % kCombineGroupItems == 0) return ci;
  return 1;
}
static_assert(combine_chunks_per_item(2048) == 4 && combine_chunks_per_item(2560) == 1, "Qwen4-35B-A3B and Flash-Next hidden sizes");

class MrTopk;
class MrTopkSwiglu;
class MrGroup;
template <int PK>
class MrDown;
class MrSwiglu;
template <bool WIRE, bool PART, bool QUAD, int CI>
class MrCombine;
class MrCombinePicks;
class MrSwigluPicks;
class MrPassBlk;
class MrSharedAdd;
class MrRoutePicks;

inline uint32_t ordered16(uint32_t b) {  // as moe.cpp: order-preserving image of bf16 bits
  if ((b & 0x7fffu) > 0x7f80u) return 0u;
  if (b == 0x8000u) b = 0u;
  return (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
}
// MoeRouteMode::sigmoid_norm (GLM), as moe.cpp's route: the same expressions, so the same ids and weight bits.
inline uint32_t ordered32(uint32_t b) {
  b = b == 0x80000000u ? 0u : b;
  const uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (b & 0x7fffffffu) > 0x7f800000u ? 1u : o;
}
inline float route_sigmoid(float l) { return 1.f / (1.f + sycl::exp(-l)); }
// MoeRouteMode::sqrt_softplus_norm (DeepSeek), as moe.cpp's route_sqrt_softplus: sqrt(softplus(l)), l > 20 gives l.
inline float route_sqrt_softplus(float l) { return sycl::sqrt(l > 20.f ? l : sycl::log1p(sycl::exp(l))); }
// The route fields of MoeShape for topk.
struct RowsRoute {
  bool sig = false, sg_on = true;
  bool sq = false;  // sqrt_softplus_norm (sig is also true): p = sqrt(softplus(l)), w = p / (sum + floor) * scale
  const float *bias = nullptr;  // sigmoid_norm with route_bias: device fp32 [experts]
  float scale = 1.f, floor = 0.f;
  bool clamp_sum = false;
  const int32_t *selected = nullptr;
};
inline RowsRoute rows_route(const MoeShape &s, const MoeWeights &w) {
  RowsRoute r;
  r.sq = s.route == MoeRouteMode::sqrt_softplus_norm;
  r.clamp_sum = s.clamp_route_sum;
  r.selected = r.sq ? s.selected_experts : nullptr;
  r.sig = s.route == MoeRouteMode::sigmoid_norm || r.sq, r.sg_on = s.shared_gate;
  r.bias = s.route_bias ? w.route_bias : nullptr, r.scale = s.route_scale, r.floor = s.route_floor;
  return r;
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// 8 rows x PK k against a PK-k piece of the TP blob's down codes (moe_tp_layout: a 64-k half block of 512 bytes, or at
// TP4's 160 columns per card a 32-k quarter of 256 bytes): fp32 [8][16] before the group's scale.
template <int PK>
inline constexpr int kPieceBytes = PK * kW4BlockBytes / kGroup;
constexpr int kQuarter = 32;
template <int PK = kHalf>
inline esimd::simd<float, 8 * kW> piece_dot8(esimd::simd<uint8_t, kPieceBytes<PK>> raw, esimd::simd<bf16, 8 * PK> a) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;  // 128
  esimd::simd<float, 8 * kW> gsum(0.f);
#pragma unroll
  for (int j = 0; j < PK / kKCall; ++j) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>(j * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    esimd::simd<bf16, 2 * kCB> b;
    b.template select<kCB, 2>(0) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(1) = esimd::simd<float, kCB>(hi);
    esimd::simd<bf16, 8 * kKCall> at;
#pragma unroll
    for (int r = 0; r < 8; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * PK + j * kKCall);
    gsum = xmx::dpas<8, 8, float, float, bf16, bf16>(gsum, b, at);
  }
  return gsum;
}

// ---- 2: top-k per row -----------------------------------------------------------------------------
// Row r's top-k on one 16-lane sub-group (a function, so the topk + swiglu launch runs the
// same code). Keys are unique (the low half is the expert id), so the picks do not depend on which
// lane holds which key. A lane holds experts x * 16 + lane, read
// by sub-group block reads when the row has PER x 16 floats (a few block messages instead of 32
// gathers); the keys sit in two halves with their maxima, and only the lane holding a pick
// rescans the half it came from (one 16-key pass per pick instead of two 32-key passes in every lane).
template <int PER>
inline void topk_row_sig(const sycl::sub_group &sg, int r, int E, int K, const float *logits, int ld, int32_t *ids, float *topw, float *sgo, RowsRoute rp);
template <int PER>
inline void topk_row(const sycl::sub_group &sg, int r, int E, int K, const float *logits, int ld, int32_t *ids, float *topw, float *sgo, RowsRoute rp) {
  if (rp.sig) {
    topk_row_sig<PER>(sg, r, E, K, logits, ld, ids, topw, sgo, rp);
    return;
  }
  namespace syex = sycl::ext::oneapi::experimental;
  constexpr int kHalfK = PER / 2;
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const float *lr = logits + static_cast<size_t>(r) * ld;
  float lv[PER];
  if (ld >= PER * kLanes) {  // uniform: the whole sub-group takes one branch
    auto gp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(lr);
    syex::group_load(sg, gp, sycl::span<float, PER>(lv, PER), syex::properties{syex::data_placement_striped, syex::full_group, syex::contiguous_memory});
  } else {
#pragma unroll
    for (int x = 0; x < PER; ++x) lv[x] = x * kLanes + lane < E ? lr[x * kLanes + lane] : 0.f;
  }
  uint32_t key[PER], hm[2] = {0u, 0u};
#pragma unroll
  for (int x = 0; x < PER; ++x) {
    const int e = x * kLanes + lane;
    const uint32_t b = sycl::bit_cast<uint16_t>(bf16(lv[x]));
    key[x] = e < E ? ((ordered16(b) << 16) | (0xffffu - static_cast<uint32_t>(e))) : 0u;
    hm[x / kHalfK] = key[x] > hm[x / kHalfK] ? key[x] : hm[x / kHalfK];
  }
  uint32_t lm = hm[0] > hm[1] ? hm[0] : hm[1];
  int my_e = 0;
  float my_v = 0.f, top = 0.f;
  for (int j = 0; j < K; ++j) {
    const uint32_t mx = sycl::reduce_over_group(sg, lm, sycl::maximum<uint32_t>());
    if (lm == mx) {  // the one lane holding the pick
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (hm[h] == mx) {
          uint32_t nm = 0;
#pragma unroll
          for (int x = 0; x < kHalfK; ++x) {
            const uint32_t k = key[h * kHalfK + x] == mx ? 0u : key[h * kHalfK + x];
            key[h * kHalfK + x] = k;
            nm = k > nm ? k : nm;
          }
          hm[h] = nm;
        }
      }
      lm = hm[0] > hm[1] ? hm[0] : hm[1];
    }
    const uint32_t o = mx >> 16;
    const uint16_t vb = static_cast<uint16_t>((o & 0x8000u) ? (o ^ 0x8000u) : (~o & 0xffffu));
    const float v = static_cast<float>(sycl::bit_cast<bf16>(vb));
    if (j == 0) top = v;
    if (lane == j) {
      my_e = static_cast<int>(0xffffu - (mx & 0xffffu));
      my_v = v;
    }
  }
  const float ex = lane < K ? sycl::exp(my_v - top) : 0.f;
  const float z = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
  if (lane < K) {
    ids[static_cast<size_t>(r) * K + lane] = my_e;
    topw[static_cast<size_t>(r) * K + lane] = ex / z;
  }
  if (lane == 0) {
    float sv = 1.f;  // shared_gate false: weight 1, column E is not read (the router has `experts` rows)
    if (rp.sg_on) {
      const float g = static_cast<float>(bf16(logits[static_cast<size_t>(r) * ld + E]));
      sv = 1.f / (1.f + sycl::exp(-g));
    }
    sgo[r] = sv;
  }
}
// sigmoid_norm: keys ordered32(p + bias) with p = sigmoid(fp32 logit); a lane holds experts x * 16 + lane. A
// pass takes the sub-group max key, then the lowest expert id at it (ties: the lowest id; a lane's experts ascend, so
// its first match is its lowest). Lane j < K then computes p of its expert again (the same bits), every lane sums the
// K p in rank order, w = p / max(sum, floor) * scale (moe.cpp route's arithmetic).
template <int PER>
inline void topk_row_sig(const sycl::sub_group &sg, int r, int E, int K, const float *logits, int ld, int32_t *ids, float *topw, float *sgo, RowsRoute rp) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const float *lr = logits + static_cast<size_t>(r) * ld;
  uint32_t key[PER];
#pragma unroll
  for (int x = 0; x < PER; ++x) {
    const int e = x * kLanes + lane;
    uint32_t k = 0u;
    if (e < E) {
      const float p = rp.sq ? route_sqrt_softplus(lr[e]) : route_sigmoid(lr[e]);
      k = ordered32(sycl::bit_cast<uint32_t>(rp.bias ? p + rp.bias[e] : p));
    }
    key[x] = k;
  }
  constexpr int kNone = 0x7fffffff;
  int my_e = rp.selected && lane < K ? rp.selected[static_cast<size_t>(r) * K + lane] : 0;
  for (int j = 0; !rp.selected && j < K; ++j) {
    uint32_t m = 0;
#pragma unroll
    for (int x = 0; x < PER; ++x) m = key[x] > m ? key[x] : m;
    m = sycl::reduce_over_group(sg, m, sycl::maximum<uint32_t>());
    int xi = PER;
#pragma unroll
    for (int x = PER - 1; x >= 0; --x) xi = key[x] == m ? x : xi;
    const int win = sycl::reduce_over_group(sg, xi < PER ? xi * kLanes + lane : kNone, sycl::minimum<int>());
#pragma unroll
    for (int x = 0; x < PER; ++x) key[x] = x * kLanes + lane == win ? 0u : key[x];
    if (lane == j) my_e = win == kNone ? 0 : win;
  }
  const float pv = lane < K ? (rp.sq ? route_sqrt_softplus(lr[my_e]) : route_sigmoid(lr[my_e])) : 0.f;
  float z = 0.f;
  for (int k2 = 0; k2 < K; ++k2) z += sycl::select_from_group(sg, pv, k2);
  const float d = rp.sq && !rp.clamp_sum ? z + rp.floor : z < rp.floor ? rp.floor : z;
  if (lane < K) {
    ids[static_cast<size_t>(r) * K + lane] = my_e;
    topw[static_cast<size_t>(r) * K + lane] = pv / d * rp.scale;
  }
  if (lane == 0) {
    float sv = 1.f;
    if (rp.sg_on) sv = route_sigmoid(static_cast<float>(bf16(lr[E])));
    sgo[r] = sv;
  }
}

// The shared expert's h for one (row, column): bf16(silu(bf16 g) * bf16 u); act_clamp c > 0: g = min(g, c),
// u = clamp(u, -c, c) first.
inline void swiglu_item(const float *sgu, bf16 *sh, int SI, size_t id, float c) {
  const int r = static_cast<int>(id / SI), cc = static_cast<int>(id % SI);
  float g = static_cast<float>(bf16(sgu[static_cast<size_t>(r) * 2 * SI + cc]));
  float u = static_cast<float>(bf16(sgu[static_cast<size_t>(r) * 2 * SI + SI + cc]));
  if (c > 0.f) {
    g = g < c ? g : c;
    u = u < c ? (u > -c ? u : -c) : c;
  }
  sh[static_cast<size_t>(r) * SI + cc] = bf16(g * (1.f / (1.f + sycl::exp(-g))) * u);
}

template <int PER>
sycl::event topk(sycl::queue &q, const MoeShape &s, int m, const float *logits, int ld, const MoeRowsScratch &sc, RowsRoute rp) {
  const int E = s.experts, K = s.topk;
  int32_t *ids = sc.ids;
  float *topw = sc.topw, *sgo = sc.sg;
  return q.parallel_for<MrTopk>(sycl::nd_range<1>(static_cast<size_t>(m) * kLanes, kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    topk_row<PER>(it.get_sub_group(), static_cast<int>(it.get_group(0)), E, K, logits, ld, ids, topw, sgo, rp);
  });
}

// Topk and the shared swiglu in one launch, when the shared gate|up rode the router's launch
// (both read only that launch's outputs). Work-groups [0, m) run topk, the rest the swiglu items, 16
// per work-group (uniform per work-group).
template <int PER>
sycl::event topk_swiglu(sycl::queue &q, const MoeShape &s, int m, const float *logits, int ld, const MoeRowsScratch &sc, RowsRoute rp) {
  const int E = s.experts, K = s.topk, SI = s.shared_inter;
  const float clamp = s.act_clamp;
  int32_t *ids = sc.ids;
  float *topw = sc.topw, *sgo = sc.sg;
  const float *sgu = sc.sgu;
  bf16 *sh = sc.sh;
  const size_t nsw = static_cast<size_t>(m) * SI, wsw = (nsw + kLanes - 1) / kLanes;
  return q.parallel_for<MrTopkSwiglu>(sycl::nd_range<1>((static_cast<size_t>(m) + wsw) * kLanes, kLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLanes)]] {
    const int g = static_cast<int>(it.get_group(0));
    if (g < m) {
      topk_row<PER>(it.get_sub_group(), g, E, K, logits, ld, ids, topw, sgo, rp);
      return;
    }
    const size_t id = static_cast<size_t>(g - m) * kLanes + it.get_local_id(0);
    if (id < nsw) swiglu_item(sgu, sh, SI, id, clamp);
  });
}

// ---- 3: group by expert ---------------------------------------------------------------------------
// After extracting hot strips, each expert has at most one regular block.
// Lay out the three NT bins in the same list, with no host count readback.
inline void iq_regular_block(sycl::nd_item<1> it, int first, int rows, int32_t *blk, int32_t *blk_n) {
  static_assert(iqk::kInt8HotThreshold <= 65);
  const int e = static_cast<int>(it.get_local_linear_id());
  const int nt = rows ? iqk::iq_dp_nt_for_rows(rows) : 0;
  const auto g = it.get_group();
  const int one = sycl::exclusive_scan_over_group(g, int(nt == 1), sycl::plus<int>());
  const int two = sycl::exclusive_scan_over_group(g, int(nt == 2), sycl::plus<int>());
  const int four = sycl::exclusive_scan_over_group(g, int(nt == 4), sycl::plus<int>());
  const int end1 = sycl::group_broadcast(g, one + int(nt == 1), kGroupItems - 1);
  const int end2 = end1 + sycl::group_broadcast(g, two + int(nt == 2), kGroupItems - 1);
  if (e == kGroupItems - 1) {
    blk_n[0] = end2 + four + int(nt == 4);
    blk_n[1] = end1;
    blk_n[2] = end2;
  }
  if (rows) {
    const int pos = nt == 1 ? one : nt == 2 ? end1 + two : end2 + four;
    int32_t *bp = blk + static_cast<size_t>(pos) * 4;
    bp[0] = e;
    bp[1] = first;
    bp[2] = rows;
  }
}

// tab (moe_rows_picks): a pick whose expert has a null entry is not listed and gets slot -1. nullptr = every pick.
// blk_rows: the block list's most rows per block (kMoeBlkRows; moe_rows_picks: 32 or 64).
// eo (moe_rows_picks' expert passes): device [2 E] = each expert's first list position and count. sc.seg null: no segments.
// hot_split (IQ DPAS): long strips use sc.seg/seg_n and remaining rows use sc.blk/blk_n.
sycl::event group(sycl::queue &q, const MoeShape &s, int m, const MoeRowsScratch &sc, const uint8_t *const *tab = nullptr, int blk_rows = kMoeBlkRows,
                  int32_t *eo = nullptr, bool hot_split = false) {
  const int E = s.experts, K = s.topk, A = m * s.topk;
  const int32_t *ids = sc.ids;
  int32_t *slot = sc.slot, *row = sc.row, *seg = sc.seg, *seg_n = sc.seg_n;
  int32_t *single = sc.iq_single;
  int32_t *blk = sc.blk, *blk_n = sc.blk_n;  // the blocks too, when set
  const bool do_hot = hot_split && seg && seg_n && blk && blk_n;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> cnt(sycl::range<1>(kMoeMaxExperts), h);
    sycl::local_accessor<int32_t, 1> off(sycl::range<1>(kMoeMaxExperts), h);
    sycl::local_accessor<int32_t, 1> cur(sycl::range<1>(kMoeMaxExperts), h);
    h.parallel_for<MrGroup>(sycl::nd_range<1>(kGroupItems, kGroupItems), [=](sycl::nd_item<1> it) {
      const int i = static_cast<int>(it.get_local_linear_id());
      using LA = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      if (i < E) {
        cnt[i] = 0;
        cur[i] = 0;
      }
      sycl::group_barrier(it.get_group());
      for (int a = i; a < A; a += kGroupItems) {
        const int e = ids[a];
        if (!tab || tab[e]) LA(cnt[e]).fetch_add(1);
      }
      sycl::group_barrier(it.get_group());
      const int c = i < E ? cnt[i] : 0;
      const int o = sycl::exclusive_scan_over_group(it.get_group(), c, sycl::plus<int>());
      if (i < E) off[i] = o;
      if (eo && i < E) eo[2 * i] = o, eo[2 * i + 1] = c;
      if (do_hot) {
        const int nh = iqk::iq_hot_blocks(c);
        const int hot_rows = sycl::min(c, nh * iqk::kInt8HotBlkRows);
        const int ho = sycl::exclusive_scan_over_group(it.get_group(), nh, sycl::plus<int>());
        for (int j = 0; j < nh; ++j) {
          int32_t *hp = seg + static_cast<size_t>(ho + j) * 4;
          hp[0] = i;
          hp[1] = o + j * iqk::kInt8HotBlkRows;
          hp[2] = sycl::min(iqk::kInt8HotBlkRows, c - j * iqk::kInt8HotBlkRows);
        }
        if (i == kGroupItems - 1) seg_n[0] = ho + nh;
        iq_regular_block(it, o + hot_rows, c - hot_rows, blk, blk_n);
      } else {
        if (seg) {
          const int ns = (c + kSeg - 1) / kSeg;
          const int so = sycl::exclusive_scan_over_group(it.get_group(), ns, sycl::plus<int>());
          for (int j = 0; j < ns; ++j) {
            int32_t *sp = seg + static_cast<size_t>(so + j) * 4;
            sp[0] = i;
            sp[1] = o + j * kSeg;
            sp[2] = sycl::min(kSeg, c - j * kSeg);
          }
          if (i == kGroupItems - 1) seg_n[0] = so + ns;
        }
        if (blk) {
          const int nb = (c + blk_rows - 1) / blk_rows;
          const int bo = sycl::exclusive_scan_over_group(it.get_group(), nb, sycl::plus<int>());
          for (int j = 0; j < nb; ++j) {
            int32_t *bp = blk + static_cast<size_t>(bo + j) * 4;
            bp[0] = i;
            bp[1] = o + j * blk_rows;
            bp[2] = sycl::min(blk_rows, c - j * blk_rows);
          }
          if (i == kGroupItems - 1) blk_n[0] = bo + nb;
        }
      }
      sycl::group_barrier(it.get_group());
      for (int a = i; a < A; a += kGroupItems) {
        const int e = ids[a];
        if (tab && !tab[e]) {
          slot[a] = -1;
          continue;
        }
        const int p = off[e] + LA(cur[e]).fetch_add(1);
        row[p] = a / K;
        slot[a] = p;
      }
      if (single) {
        // All picks for a token must be visible before we give a down
        // work-group exclusive access to that token's FP32 output.
        sycl::group_barrier(it.get_group());
        for (int r = i; r < m; r += kGroupItems) {
          int count = 0, only = -1;
          for (int a = r * K; a < (r + 1) * K; ++a) {
            const int p = slot[a];
            if (p < 0) continue;
            single[p] = -1;
            only = a;
            ++count;
          }
          if (count == 1) single[slot[only]] = only;
        }
      }
    });
  });
}

// ---- 4: gate_up -> h: moe_rows_gate_up (moe_rows_gu.cpp, 256 GRF;)

// ---- 3b: stage the multi-segment cold experts in VRAM -----------------------------------
// One work-group: rows per expert (as group), then each cold expert with >= min_segs segments claims a
// stage slot, most segments first (passes at >= 8, >= 4, >= min_segs), at most cap. tab2[e] = its stage
// slot or its own blob; list = [count, experts...].
sycl::event stage_plan(sycl::queue &q, const MoeShape &s, int m, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int E = s.experts, A = m * s.topk, cap = sc.stage_cap, mins = sc.stage_min_segs;
  const int32_t *ids = sc.ids;
  const uint8_t *cold = w.cold;
  const uint8_t *const *blobs = w.blobs;
  const uint8_t **tab2 = sc.tab2;
  uint8_t *stage = sc.stage;
  const size_t stride = sc.stage_stride;
  int32_t *list = sc.stage_list;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> cnt(sycl::range<1>(kMoeMaxExperts), h);
    sycl::local_accessor<int32_t, 1> used(sycl::range<1>(1), h);
    h.parallel_for<class MrStagePlan>(sycl::nd_range<1>(kGroupItems, kGroupItems), [=](sycl::nd_item<1> it) {
      const int i = static_cast<int>(it.get_local_linear_id());
      using LA = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      if (i < E) cnt[i] = 0;
      if (i == 0) used[0] = 0;
      sycl::group_barrier(it.get_group());
      for (int a = i; a < A; a += kGroupItems) LA(cnt[ids[a]]).fetch_add(1);
      sycl::group_barrier(it.get_group());
      const int ns = i < E ? (cnt[i] + kSeg - 1) / kSeg : 0;
      const bool want = i < E && cold[i] != 0 && ns >= mins;
      int slot = -1;
      const int lo[3] = {8, 4, mins};
      int hi = 1 << 30;
      for (int p = 0; p < 3; ++p) {
        if (want && slot < 0 && ns >= lo[p] && ns < hi) {
          const int k = LA(used[0]).fetch_add(1);
          if (k < cap) slot = k;
        }
        hi = sycl::min(hi, lo[p]);
        sycl::group_barrier(it.get_group());
      }
      if (i < E) tab2[i] = slot >= 0 ? stage + static_cast<size_t>(slot) * stride : blobs[i];
      if (slot >= 0) list[1 + slot] = i;
      if (i == 0) list[0] = sycl::min(used[0], cap);
    });
  });
}

// cap x kStageParts work-groups; group (slot, part) copies its part of the slot's blob, host -> VRAM, in
// 16-byte words, consecutive lanes on consecutive words.
constexpr int kStageParts = 16, kStageWg = 256;
sycl::event stage_copy(sycl::queue &q, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int cap = sc.stage_cap;
  const size_t words = sc.stage_stride / 16, per = (words + kStageParts - 1) / kStageParts;
  const uint8_t *const *blobs = w.blobs;
  uint8_t *stage = sc.stage;
  const int32_t *list = sc.stage_list;
  const size_t stride = sc.stage_stride;
  return q.parallel_for<class MrStageCopy>(sycl::nd_range<1>(static_cast<size_t>(cap) * kStageParts * kStageWg, kStageWg), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0));
    const int slot = g / kStageParts, part = g % kStageParts;
    if (slot >= list[0]) return;  // uniform per work-group
    const auto *src = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(blobs[list[1 + slot]]);
    auto *dst = reinterpret_cast<sycl::vec<uint32_t, 4> *>(stage + static_cast<size_t>(slot) * stride);
    const size_t b = static_cast<size_t>(part) * per, e = sycl::min(words, b + per);
    for (size_t k = b + it.get_local_id(0); k < e; k += kStageWg) dst[k] = src[k];
  });
}

// ---- 5: down -> y -----------------------------------------------------------------------------------
// y is written once and read once by combine, so its store streams past L1
// (L2 write-back).
inline void y_store(bf16 *p, esimd::simd<bf16, kW> v) SYCL_ESIMD_FUNCTION {
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
  esimd::block_store<bf16, kW>(p, v, hint);
}

template <int PK>
sycl::event down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  constexpr int kPB = kPieceBytes<PK>, PG = kGroup / PK;
  const int H = s.hidden, I = s.inter_local(), tiles = H / kW, NP = I / PK;
  const int pg0 = s.inter_start() / PK;  // this card's first piece among the expert's
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const bf16 *hbuf = sc.h;
  bf16 *y = sc.y;
  constexpr int kWg = 8;
  const size_t items = static_cast<size_t>(max_segs) * tiles;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDown<PK>>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      const int sid = gid / tiles, t = gid % tiles;
      if (sid >= seg_n[0]) return;
      const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
      const int e = sp[0], p0 = sp[1], n = sp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
      esimd::simd<float, kSeg * kW> acc(0.f);
      const int halves = n > 8 ? 2 : 1;  // a <= 8-row segment's second half skipped (rows past n are not stored)
      for (int g = 0; g < NP; ++g) {
        const esimd::simd<uint8_t, kPB> raw = esimd::block_load<uint8_t, kPB>(codes + (static_cast<size_t>(g) * tiles + t) * kPB);
        const int srow = (pg0 + g) / PG - pg0 / PG;
        const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + t * kW);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          if (hb >= halves) break;
          esimd::simd<bf16, 8 * PK> a;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = hb * 8 + r < n ? hb * 8 + r : n - 1;
            a.template select<PK, 1>(r * PK) = esimd::block_load<bf16, PK>(hbuf + static_cast<size_t>(p0 + rr) * I + g * PK);
          }
          esimd::simd<float, 8 * kW> ac = acc.template select<8 * kW, 1>(hb * 8 * kW);
          w4::apply_scale<8>(ac, piece_dot8<PK>(raw, a), scale);
          acc.template select<8 * kW, 1>(hb * 8 * kW) = ac;
        }
      }
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        if (r >= n) break;
        const esimd::simd<bf16, kW> v = acc.template select<kW, 1>(r * kW);  // y in bf16
        y_store(y + static_cast<size_t>(p0 + r) * H + t * kW, v);
      }
    });
  });
}

// ---- W4A8: int8 activations x the int4 expert codes on s8 x s4 DPAS -------------------
// The activations are quantised per (row, group): s = amax / 127, q = rne(v * (127 / amax)) (an
// all-zero group: q = 0, s = 0); x per 128-k group (gate_up), h per 64-k group (down: one half
// block). The expert weights are the decode bytes: each 32-k call's 256 bytes are reordered in
// registers from the bf16 layout (byte p * 16 + lane holds k 2p, 2p + 1) to the s4 operand (dword
// (k / 8) * 16 + lane, nibble k % 8 LSB first), and q ^ 8 = q - 8 as s4. Per row and group the
// int32 sum becomes float: acc += (float(sum) * s_a) * s_w. Every row's arithmetic depends only on
// its own row, as in the bf16 path, so calls of any size give the same rows.
// The s4 reorder and the s8 x s4 dot live in w4a8_tile.hpp (shared with the decode MoE).
constexpr int kK8 = w4a8::kK8;  // k per s8 x s4 call
constexpr int kOp8 = w4a8::kOp8;  // bytes: the s4 B operand (32 k x 16 columns) = the s8 A operand (8 rows x 32 k)
template <int G>
class MrQuant;
class MrGateUp8;
class MrDown8;

template <int G>
sycl::event quant_rows(sycl::queue &q, int rows, int cols, const bf16 *src, int8_t *dst, float *scl) {
  const int gpr = cols / G;
  const size_t n = static_cast<size_t>(rows) * gpr;
  return q.parallel_for<MrQuant<G>>(sycl::nd_range<1>((n + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    row_quant_item<G>(src, cols, dst, scl, it.get_global_id(0), n);  // row_quant.hpp (shared with pf_dense_pair)
  });
}

using w4a8::to_s4;
// 8 rows x CALLS * 32 k (row r at r * CALLS * 32 in `a`) against the s4 operands: int32 [8][16].
template <int CALLS>
inline esimd::simd<int32_t, 8 * kW> dot8_s8(esimd::simd<uint8_t, CALLS * kOp8> b, esimd::simd<uint8_t, 8 * CALLS * kK8> a) SYCL_ESIMD_FUNCTION {
  return w4a8::dot_s8<8, CALLS>(b, a);
}

// gate_up on W4A8: the work split of gate_up (2 items per (segment, tile), the up sums through SLM),
// x as int8 rows with one scale per (row, 128-group).
sycl::event gate_up8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), tiles_i = I / kW, G = H / kGroup;
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n, *row = sc.row;
  const uint8_t *xq = reinterpret_cast<const uint8_t *>(sc.xq);
  const float *xs = sc.xs;
  bf16 *hbuf = sc.h;
  const size_t wgs = static_cast<size_t>(max_segs) * tiles_i;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrGateUp8>(sycl::nd_range<1>(wgs * 2, 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kSeg * kW * sizeof(float)>();
      const int grp = static_cast<int>(it.get_group(0)), proj = static_cast<int>(it.get_local_id(0));
      const int sid = grp / tiles_i, j = grp % tiles_i;
      if (sid >= seg_n[0]) return;  // uniform per work-group
      const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
      const int e = sp[0], p0 = sp[1], n = sp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.gu_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
      const int nt = proj * tiles_i + j;
      int rr[kSeg];
      esimd::simd<uint32_t, kSeg> soff;
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        rr[r] = row[p0 + (r < n ? r : n - 1)];
        soff[r] = static_cast<uint32_t>(rr[r] * G) * 4u;
      }
      esimd::simd<float, kSeg * kW> acc(0.f);
      for (int g = 0; g < G; ++g) {
        const esimd::simd<uint8_t, kW4BlockBytes> b = w4::load_block(codes + (static_cast<size_t>(g) * 2 * tiles_i + nt) * kW4BlockBytes);  // stored as s4 operands
        const esimd::simd<float, kW> sv = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + nt * kW);
        const esimd::simd<float, kSeg> sa = esimd::gather<float, kSeg>(xs + g, soff);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          esimd::simd<uint8_t, 8 * kGroup> ah;
#pragma unroll
          for (int r = 0; r < 8; ++r)
            ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(xq + static_cast<size_t>(rr[hb * 8 + r]) * H + g * kGroup);
          esimd::simd<int32_t, 8 * kW> gs = dot8_s8<4>(b, ah);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const esimd::simd<float, kW> v = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * static_cast<float>(sa[hb * 8 + r]);
            acc.template select<kW, 1>((hb * 8 + r) * kW) += v * sv;
          }
        }
      }
      if (proj == 1) esimd::slm_block_store<float, kSeg * kW>(0, acc);
      esimd::barrier();
      if (proj == 1) return;
      const esimd::simd<float, kSeg * kW> gb = esimd::simd<bf16, kSeg * kW>(acc);
      const esimd::simd<float, kSeg * kW> ub = esimd::simd<bf16, kSeg * kW>(esimd::slm_block_load<float, kSeg * kW>(0));
      esimd::simd<bf16, kSeg * kW> hv = gb * sigmoid_v<kSeg * kW>(gb) * ub;
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        if (r >= n) break;
        const esimd::simd<bf16, kW> v = hv.template select<kW, 1>(r * kW);
        v.copy_to(hbuf + static_cast<size_t>(p0 + r) * I + j * kW);
      }
    });
  });
}

// down on W4A8: the work split of down, h as int8 with one scale per (list row, 64-k half block).
sycl::event down8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc) {
  const int H = s.hidden, I = s.inter_local(), tiles = H / kW, NH = I / kHalf;
  const int hg0 = s.inter_start() / kHalf;  // this card's first half block among the expert's
  const MoeBlobLayout lay = w.blob;
  const uint8_t *const *blobs = w.blobs;
  const int32_t *seg = sc.seg, *seg_n = sc.seg_n;
  const uint8_t *hq = reinterpret_cast<const uint8_t *>(sc.hq);
  const float *hs = sc.hs;
  bf16 *y = sc.y;
  constexpr int kWg = 8;
  const size_t items = static_cast<size_t>(max_segs) * tiles;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrDown8>(sycl::nd_range<1>((items + kWg - 1) / kWg * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int gid = static_cast<int>(it.get_global_id(0));
      const int sid = gid / tiles, t = gid % tiles;
      if (sid >= seg_n[0]) return;
      const esimd::simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(sid) * 4);
      const int e = sp[0], p0 = sp[1], n = sp[2];
      const uint8_t *blob = blobs[e];
      const uint8_t *codes = blob + lay.dn_codes;
      const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
      esimd::simd<uint32_t, kSeg> soff;
#pragma unroll
      for (int r = 0; r < kSeg; ++r) soff[r] = static_cast<uint32_t>((p0 + (r < n ? r : n - 1)) * NH) * 4u;
      esimd::simd<float, kSeg * kW> acc(0.f);
      for (int g = 0; g < NH; ++g) {
        const esimd::simd<uint8_t, kHalfBytes> b = to_s4<2>(esimd::block_load<uint8_t, kHalfBytes>(codes + (static_cast<size_t>(g) * tiles + t) * kHalfBytes));
        const int srow = (hg0 + g) / 2 - hg0 / 2;
        const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(srow) * H + t * kW);
        const esimd::simd<float, kSeg> sa = esimd::gather<float, kSeg>(hs + g, soff);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          esimd::simd<uint8_t, 8 * kHalf> a;
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int rr = hb * 8 + r < n ? hb * 8 + r : n - 1;
            a.template select<kHalf, 1>(r * kHalf) = esimd::block_load<uint8_t, kHalf>(hq + static_cast<size_t>(p0 + rr) * I + g * kHalf);
          }
          esimd::simd<int32_t, 8 * kW> gs = dot8_s8<2>(b, a);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const esimd::simd<float, kW> v = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * static_cast<float>(sa[hb * 8 + r]);
            acc.template select<kW, 1>((hb * 8 + r) * kW) += v * scale;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kSeg; ++r) {
        if (r >= n) break;
        const esimd::simd<bf16, kW> v = acc.template select<kW, 1>(r * kW);  // y in bf16
        y_store(y + static_cast<size_t>(p0 + r) * H + t * kW, v);
      }
    });
  });
}

// ---- 6: combine (+ the two-card exchange) -----------------------------------------------------------
// PART (split mode): no exchange and no shared term; the card's fp32 expert sum goes to sc.part.
// QUAD (TP4): the four-card exchange (MoeRowsWire:quad), ((e0 + e1) + (e2 + e3)) on every card.
// CI: 64-column chunks per work-item (one sort of the row's experts for all; the one-card path only). The same bits.
template <bool WIRE, bool PART = false, bool QUAD = false, int CI = 1>
// base / rows: the launch's rows [base, base + rows) (split mode finishes the peer's rows first).
sycl::event combine(sycl::queue &q, const MoeShape &s, int base, int rows, int r0, int r1, const MoeRowsScratch &sc, MoeRowsWire wire, int parity, bf16 *out) {
  static_assert(CI == 1 || (!WIRE && !QUAD), "CI > 1 on the one-card path");
  const int H = s.hidden, K = s.topk, chunks = H / (kCombineCols * CI);
  const int32_t *ids = sc.ids, *slot = sc.slot;
  const float *topw = sc.topw, *sgv = sc.sg, *sy = sc.sy;
  const bf16 *y = sc.y;
  float *part = sc.part;
  const mail::QuadPeers qp = QUAD ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = 2ull * wire.rows_max * static_cast<size_t>(H);  // (quad) hop 2's slot region after hop 1's
  const uint32_t opaque0 = static_cast<uint32_t>(wire.rows_max < 0);  // (quad) 0, a kernel argument (mail:opaque)
  return q.parallel_for<MrCombine<WIRE, PART, QUAD, CI>>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * chunks, chunks % kCombineGroupItems == 0 ? kCombineGroupItems : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = static_cast<int>(it.get_global_id(0)), r = base + id / chunks, cb0 = (id % chunks) * kCombineCols * CI;
        // The row's experts in ascending id (decode's slot order), insertion sort of <= 16.
        int ei[kMoeMaxTopk], pi[kMoeMaxTopk];
        float wi[kMoeMaxTopk];
        for (int j = 0; j < K; ++j) {
          const size_t a = static_cast<size_t>(r) * K + j;
          int e = ids[a], p = slot[a];
          float wv = topw[a];
          int x = j;
          while (x > 0 && ei[x - 1] > e) {
            ei[x] = ei[x - 1];
            pi[x] = pi[x - 1];
            wi[x] = wi[x - 1];
            --x;
          }
          ei[x] = e;
          pi[x] = p;
          wi[x] = wv;
        }
        for (int ci = 0; ci < CI; ++ci) {
        const int c0 = cb0 + ci * kCombineCols;
        esimd::simd<float, kCombineCols> acc(0.f);
        for (int j = 0; j < K; ++j) {
          const esimd::simd<float, kCombineCols> v = esimd::block_load<bf16, kCombineCols>(y + static_cast<size_t>(pi[j]) * H + c0);
          acc = v * wi[j] + acc;
        }
        if constexpr (PART) {
          acc.copy_to(part + static_cast<size_t>(r) * H + c0);
          continue;
        }
        // The shared expert is added after the two cards' expert partials meet (e0 + e1 is the same float on both
        // cards), and every card has it for every row, so a row's sum does not depend on the call's row count.
        if constexpr (QUAD) {
          const size_t at = (static_cast<size_t>(parity) * wire.rows_max + r) * H + c0;
          acc = mail::quad_sum<kCombineCols>(acc, qp, at, hop_words, kMoeMailEmpty, wire.wait_cycles, wire.error);
          // then bf16(opq(p x scale) + opq(sum)), the four-card split sum's (pair_split_finish) bits
          if (r >= r0 && r < r1) {
            const esimd::simd<float, kCombineCols> p = esimd::block_load<float, kCombineCols>(sy + static_cast<size_t>(r - r0) * H + c0);
            acc = mail::opaque<kCombineCols>(p * sgv[r], opaque0) + mail::opaque<kCombineCols>(acc, opaque0);
          }
          const esimd::simd<bf16, kCombineCols> o = acc;
          o.copy_to(out + static_cast<size_t>(r) * H + c0);
          continue;
        } else if constexpr (WIRE) {
          constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<256>};
          const size_t at = (static_cast<size_t>(parity) * wire.rows_max + r) * H + c0;
          esimd::simd<uint32_t, kCombineCols> mine = acc.template bit_cast_view<uint32_t>();
          mine.merge(esimd::simd<uint32_t, kCombineCols>(0x7fc00000u), mine == kMoeMailEmpty);
          esimd::block_store<uint32_t, kCombineCols>(wire.peer_inbox + at, mine, uc);
          esimd::simd<uint32_t, kCombineCols> got = esimd::block_load<uint32_t, kCombineCols>(wire.inbox + at, uc);
          bool ok = !(got == kMoeMailEmpty).any();
          if (!ok) {
            const uint64_t t0 = esimd::rdtsc();
            while (!ok) {
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
              got = esimd::block_load<uint32_t, kCombineCols>(wire.inbox + at, uc);
              ok = !(got == kMoeMailEmpty).any();
              if (!ok && esimd::rdtsc() - t0 > wire.wait_cycles) break;
            }
          }
          if (!ok) {
            wire.error[0] = 1u;
            got = 0x7fc00000u;
          }
          esimd::block_store<uint32_t, kCombineCols>(wire.inbox + at, esimd::simd<uint32_t, kCombineCols>(kMoeMailEmpty), uc);
          acc = acc + got.template bit_cast_view<float>();
        }
        if (r >= r0 && r < r1) {
          const esimd::simd<float, kCombineCols> p = esimd::block_load<float, kCombineCols>(sy + static_cast<size_t>(r - r0) * H + c0);
          acc = p * sgv[r] + acc;
        }
        const esimd::simd<bf16, kCombineCols> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * H + c0);
        }
      });
}

// ---- 6b: moe_rows_picks' combine: y [rows][hidden] fp32 (+)= the row's listed picks (slot >= 0) in ascending expert id
// (as combine's order), then added to y when acc.
// Rows [r0, r1) also get the shared term: sy [r - r0][hidden] x sg[r] (as combine: after the experts' sum).
// Expert passes: only the picks at list positions [pb, pb + pn), y at position - pb; with acc_on, a row with none of
// them (and no shared term) is not written.
sycl::event combine_picks(sycl::queue &q, const MoeShape &s, int rows, const MoeRowsScratch &sc, float *yo, bool acc_on, int r0, int r1, const float *sg,
                          int pb = 0, int pn = 0x7fffffff) {
  const int H = s.hidden, K = s.topk, chunks = H / kCombineCols;
  const bool direct_single = sc.iq_single != nullptr;
  const int32_t *ids = sc.ids, *slot = sc.slot;
  const float *topw = sc.topw, *sy = sc.sy;
  const bf16 *y = sc.y;
  return q.parallel_for<MrCombinePicks>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * chunks, chunks % 8 == 0 ? 8 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = static_cast<int>(it.get_global_id(0)), r = id / chunks, c0 = (id % chunks) * kCombineCols;
        int ei[kMoeMaxTopk], pi[kMoeMaxTopk];
        float wi[kMoeMaxTopk];
        int n = 0;
        for (int j = 0; j < K; ++j) {
          const size_t a = static_cast<size_t>(r) * K + j;
          const int p = slot[a] - pb;
          if (p < 0 || p >= pn) continue;  // (slot -1: not listed; pb >= 0)
          const int e = ids[a];
          const float wv = topw[a];
          int x = n++;
          while (x > 0 && ei[x - 1] > e) {
            ei[x] = ei[x - 1];
            pi[x] = pi[x - 1];
            wi[x] = wi[x - 1];
            --x;
          }
          ei[x] = e;
          pi[x] = p;
          wi[x] = wv;
        }
        // One chain per row: the running value (0, or y with acc_on) + each pick in ascending expert id. Expert
        // passes split a row's picks at a list position, which depends on the order of an expert's rows in the list
        // (group's atomics); the chain gives the same bits wherever the split falls.
        const bool sh_on = r >= r0 && r < r1;
        if (direct_single && n == 1) return;  // down wrote this token, no shared term in this pass
        if (acc_on && n == 0 && !sh_on) return;
        float *o = yo + static_cast<size_t>(r) * H + c0;
        esimd::simd<float, kCombineCols> acc(0.f);
        if (acc_on) acc = esimd::block_load<float, kCombineCols>(o);
        for (int j = 0; j < n; ++j) {
          const esimd::simd<float, kCombineCols> v = esimd::block_load<bf16, kCombineCols>(y + static_cast<size_t>(pi[j]) * H + c0);
          acc = v * wi[j] + acc;
        }
        if (sh_on) {
          const esimd::simd<float, kCombineCols> p = esimd::block_load<float, kCombineCols>(sy + static_cast<size_t>(r - r0) * H + c0);
          acc = p * sg[r] + acc;
        }
        acc.copy_to(o);
      });
}

struct IqLaunchCounts {
  int regular, hot;
};

IqLaunchCounts iq_launch_counts(int experts, int picks, int blk_rows, bool split) {
  const int regular = experts + picks / blk_rows;
  if (!split) return {regular, 0};
  // Each expert contributes floor((count + 63) / 128) hot entries.
  // At most 64 rows per expert remain for regular blocks.
  constexpr int threshold = iqk::kInt8HotThreshold, strip = iqk::kInt8HotBlkRows;
  const int hot = std::min(picks / threshold, (picks + experts * (strip - threshold)) / strip);
  return {experts, hot};
}

// Expert passes: the blocks (<= blk_rows positions of one expert) of list positions [pb, pb + pn), positions relative to pb.
// When hot_blk / hot_blk_n are set (IQ DPAS), group long strips into hot blocks.
sycl::event pass_blocks(sycl::queue &q, const MoeShape &s, const int32_t *eo, int pb, int pn, int blk_rows, int32_t *blk, int32_t *blk_n,
                        int32_t *hot_blk = nullptr, int32_t *hot_blk_n = nullptr) {
  const int E = s.experts;
  const bool do_hot = hot_blk != nullptr && hot_blk_n != nullptr;
  return q.parallel_for<MrPassBlk>(sycl::nd_range<1>(kGroupItems, kGroupItems), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_linear_id());
    int a = 0, b = 0;
    if (i < E) {
      const int o = eo[2 * i], c = eo[2 * i + 1];
      a = sycl::max(o, pb), b = sycl::min(o + c, pb + pn);
      b = sycl::max(a, b);
    }
    const int cnt = b - a;
    if (do_hot) {
      const int nh = iqk::iq_hot_blocks(cnt);
      const int hot_rows = sycl::min(cnt, nh * iqk::kInt8HotBlkRows);
      const int ho = sycl::exclusive_scan_over_group(it.get_group(), nh, sycl::plus<int>());
      for (int j = 0; j < nh; ++j) {
        int32_t *hp = hot_blk + static_cast<size_t>(ho + j) * 4;
        hp[0] = i;
        hp[1] = a - pb + j * iqk::kInt8HotBlkRows;
        hp[2] = sycl::min(iqk::kInt8HotBlkRows, cnt - j * iqk::kInt8HotBlkRows);
      }
      if (i == kGroupItems - 1) hot_blk_n[0] = ho + nh;
      iq_regular_block(it, a - pb + hot_rows, cnt - hot_rows, blk, blk_n);
      return;
    }
    const int nb = (cnt + blk_rows - 1) / blk_rows;
    const int bo = sycl::exclusive_scan_over_group(it.get_group(), nb, sycl::plus<int>());
    for (int j = 0; j < nb; ++j) {
      int32_t *bp = blk + static_cast<size_t>(bo + j) * 4;
      bp[0] = i;
      bp[1] = a - pb + j * blk_rows;
      bp[2] = sycl::min(blk_rows, cnt - j * blk_rows);
    }
    if (i == kGroupItems - 1) blk_n[0] = bo + nb;
  });
}

// y [r][hidden] += sy [r - r0][hidden] x sg[r] for rows [r0, r0 + rows)
sycl::event shared_add(sycl::queue &q, int H, int r0, int rows, const float *sy, const float *sg, float *y) {
  return q.parallel_for<MrSharedAdd>(sycl::range<1>(static_cast<size_t>(rows) * H), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const int r = r0 + static_cast<int>(i / H);
    float *o = y + static_cast<size_t>(r0) * H + i;
    *o = sy[i] * sg[r] + *o;
  });
}

sycl::event route_picks(sycl::queue &q, int rows, int K, const MoeRoute *rt, int32_t *ids, float *topw, float *sg) {
  return q.parallel_for<MrRoutePicks>(sycl::range<1>(static_cast<size_t>(rows) * K), [=](sycl::id<1> i) {
    const int r = static_cast<int>(i[0]) / K, j = static_cast<int>(i[0]) % K;
    ids[i[0]] = rt->ids[r][j];
    topw[i[0]] = rt->topw[r][j];
    if (sg && j == 0) sg[r] = rt->shared_gate[r];
  });
}

}  // namespace

sycl::event moe_group_blocks(sycl::queue &q, int T, int experts, int topk, const int32_t *ids, int block_rows,
                             int32_t *rows, int32_t *slots, int32_t *blocks, int32_t *count) {
  MoeShape shape;
  shape.experts = experts;
  shape.topk = topk;
  MoeRowsScratch sc;
  sc.ids = const_cast<int32_t *>(ids);  // group reads ids
  sc.slot = slots;
  sc.row = rows;
  sc.blk = blocks;
  sc.blk_n = count;
  return group(q, shape, T, sc, nullptr, block_rows);
}

int moe_rows_max_segs(const MoeShape &s, int rows_max) { return s.experts + rows_max * s.topk / kSeg + 1; }
int moe_rows_max_blks(const MoeShape &s, int rows_max) { return s.experts + rows_max * s.topk / kMoeBlkRows + 1; }

MoeRowsSizes moe_rows_sizes(const MoeShape &s, int rows_max, int router_n) {
  const size_t R = static_cast<size_t>(rows_max), A = R * s.topk, Rs = R;  // shared expert: every row
  MoeRowsSizes z;
  z.logits = R * router_n;
  z.ids = A;
  z.sg = R;
  z.row = A;
  z.seg = static_cast<size_t>(moe_rows_max_segs(s, rows_max)) * 4;
  const int ic = s.inter_local();
  // Unaligned IQ shards formerly reserved full down super-blocks. Both
  // routed DPAS paths prequantize x and write only live K32 records. Keep
  // aligned rows large enough for callers that alternate DPAS and DP4A.
  const bool compact = s.iq && ic % 256 && ic % 32 == 0 && s.hidden % 256 == 0 &&
                       util::env_text("XEN_IQ_ROWS") != "dp4a";
  z.h = A * (compact ? iqk::iq_compact_pitch_bf16(ic) : s.iq ? iq_h_cols(ic) : ic);
  z.y = A * s.hidden;
  z.sgu = Rs * 2 * s.shared_w();
  z.sh = Rs * s.shared_w();
  z.sy = Rs * s.hidden;
  z.xq = R * s.hidden;
  z.xs = R * (s.hidden / kGroup);
  z.hq = A * s.inter_local();
  // one scale per (list row, 64-k half) for the segment kernels; the W4A8 blocks write one per (list row, 128-k
  // segment of the card's span) into the same rows, and a 160-column span has more segments than halves
  z.hs = A * std::max(s.inter_local() / kHalf, moe_rows_blk8_hsegs(s));
  z.xr = R * s.hidden;
  z.blk = static_cast<size_t>(moe_rows_max_blks(s, rows_max)) * 4;
  return z;
}

size_t moe_rows_wire_words(const MoeShape &s, int rows_max) { return 2ull * rows_max * s.hidden * wire_hops(s.cards); }
sycl::event moe_rows_wire_init(sycl::queue &q, const MoeShape &s, int rows_max, uint32_t *inbox) {
  return q.fill(inbox, kMoeMailEmpty, moe_rows_wire_words(s, rows_max));
}

MoeEvents moe_rows(sycl::queue &q, const MoeShape &s, int m, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc, const MoeRowsWire *wire,
                   int parity, bf16 *out, bool a8, bool fuse) {
  if (!s.tp) throw std::invalid_argument("moe_rows: expert TP layout only");
  if (s.w8() && (s.rot || s.w4_bias || (a8 && !s.i8())))
    throw std::invalid_argument("moe_rows: FP8 / int8 experts: no rotation, no w4_bias; a8 (int8 activations) with one-scale-per-row int8 experts only (moe_i8.hpp)");
  if (s.shared_split) throw std::invalid_argument("moe_rows: MoeShape::shared_split is not implemented (moe_rows_picks has it)");
  if (s.experts > kGroupItems || s.experts > 32 * kLanes || s.topk > kMoeMaxTopk || s.topk > kLanes) throw std::invalid_argument("moe_rows: experts / topk");
  if (s.hidden % kCombineCols || s.shared_inter % kW) throw std::invalid_argument("moe_rows: shape");
  // W4A8 on the block list (160, 256 or 320 columns per card): the block kernels with per-segment h scales; without it the
  // per-segment kernels with 64-wide h groups, which would cut a 160-column card (as rot's H_64 blocks would)
  const bool blocks8 = a8 && !s.w8() && sc.blk && sc.blk_n && moe_rows_blk8_shape(s);
  const bool by_halves = (a8 && !blocks8) || s.rot;
  moe_check_columns(s, s.w8() ? kMoeSpanGroup : by_halves ? kMoeSpanHalf : kMoeSpanQuarter, "moe_rows");
  if (a8 && (!sc.xq || !sc.xs || !sc.hq || !sc.hs)) throw std::invalid_argument("moe_rows: W4A8 without its scratch");
  if (s.rot && !sc.xr) throw std::invalid_argument("moe_rows: rot without sc.xr");
  if (s.route != MoeRouteMode::softmax_topk && s.route != MoeRouteMode::sigmoid_norm && s.route != MoeRouteMode::sqrt_softplus_norm)
    throw std::invalid_argument("moe_rows: MoeShape::route must be softmax_topk, sigmoid_norm or sqrt_softplus_norm");
  if (s.route == MoeRouteMode::softmax_topk && (s.route_bias || s.route_scale != 1.f || s.route_floor != 0.f))
    throw std::invalid_argument("moe_rows: route_bias, route_scale and route_floor need MoeRouteMode::sigmoid_norm or sqrt_softplus_norm");
  if (s.route_bias && !w.route_bias) throw std::invalid_argument("moe_rows: MoeShape::route_bias needs MoeWeights::route_bias");
  if (w.router.n < s.experts + (s.shared_gate ? 1 : 0)) throw std::invalid_argument("moe_rows: the router has too few rows");
  if (!(s.route_floor >= 0.f) || !std::isfinite(s.route_scale) || s.topk < 1 || s.topk > s.experts)
    throw std::invalid_argument("moe_rows: route_floor >= 0, route_scale finite, topk 1..experts");
  if (s.iq && (a8 || s.rot || s.cards != w.iq.cards || w.iq.gu == IqType::none || w.iq.dn == IqType::none))
    throw std::invalid_argument("moe_rows: iq needs no a8, no rot and MoeWeights::iq of this shape");
  if (s.act_clamp > 0.f && !s.iq) throw std::invalid_argument("moe_rows: act_clamp in the int4 routed experts is not implemented (iq only)");
  if (wire && m > wire->rows_max) throw std::invalid_argument("moe_rows: more rows than the wire holds");
  if (wire && wire->split && !sc.part) throw std::invalid_argument("moe_rows: split mode without its partial buffer");
  if (wire && wire->quad.on() && ((s.cards != kWireCardsMax && s.cards != kWireOctMax) || !wire->quad.complete()))
    throw std::invalid_argument("moe_rows: the four-card wire needs MoeShape::cards 4 and every card's inbox");
  // The split's parts (one over every row for a single send)
  const MoeSplitPart whole{0, m, wire ? wire->send : nullptr};
  const std::span<const MoeSplitPart> parts = !wire || !wire->split ? std::span<const MoeSplitPart>{}
                                              : !wire->parts.empty() ? wire->parts
                                              : wire->send           ? std::span<const MoeSplitPart>(&whole, 1)
                                                                     : std::span<const MoeSplitPart>{};
  int covered = 0;
  for (const MoeSplitPart &p : parts) {
    if (!p.send || !p.send->sp || p.r0 != covered || p.m < 1) throw std::invalid_argument("moe_rows: the split's parts cover the rows in order");
    if (p.send->sp->cards != (wire->quad.on() ? kWireCardsMax : 2)) throw std::invalid_argument("moe_rows: the split's cards differ from the wire's");
    covered += p.m;
  }
  if (!parts.empty() && covered != m) throw std::invalid_argument("moe_rows: the split's parts cover every row");
  const bool routed = wire && wire->routed;
  if (routed && (parts.empty() || !wire->shared_own_rows || !blocks8))
    throw std::invalid_argument("moe_rows: routed rows need the split's parts, the shared expert on own rows and the W4A8 blocks");
  const int max_segs = moe_rows_max_segs(s, m);
  MoeEvents ev;
  // Split mode with a send: the peer's rows of the expert sum first, their copy to the peer
  // on the side queue (the copy engine) while the shared expert and the own rows run here.
  const bool overlap = !parts.empty();
  const int SI = s.shared_inter;
  // Without the overlap the shared expert's gate|up rides the router's launch (both read x; a short call's two narrow
  // GEMMs are latency-bound, one launch costs about one of them; the same bits). With fuse the W4A8 x quantiser rides
  // it too (it reads only x), and topk runs the shared swiglu beside it in one launch (both read only the router
  // launch's outputs). The same bits.
  const bool shared_early = !overlap && pf_dense_pairable(m, w.router, w.shared_gu, false, sc.da8.q != nullptr);
  // Under rot the early quantiser rotates first (rot_quant.hpp), so it rides the launch too.
  const bool quant_early = shared_early && a8 && fuse;
  if (routed) {
    // (moe_rows_route ran on each row's owner)
  } else if (shared_early) {
    const PfRowQuant rq{x, s.hidden, sc.xq, sc.xs, s.rot};
    ev.router = pf_dense_pair(q, m, w.router, x, s.hidden, PfOut{sc.logits, nullptr, w.router.n}, w.shared_gu, x, s.hidden, PfOut{sc.sgu, nullptr, 2 * SI}, true,
                              quant_early ? &rq : nullptr, nullptr, sc.da8.on());  // the shared gate|up on W8A8 when set
  } else {
    ev.router = pf_dense(q, m, w.router, x, s.hidden, PfOut{sc.logits, nullptr, w.router.n});
  }
  const bool swiglu_early = shared_early && fuse && m > 0;
  const RowsRoute rp = rows_route(s, w);
  if (!routed) ev.topk = swiglu_early ? topk_swiglu<32>(q, s, m, sc.logits, w.router.n, sc, rp) : topk<32>(q, s, m, sc.logits, w.router.n, sc, rp);
  ev.route = group(q, s, m, sc);
  // The multi-segment cold experts read from a VRAM copy (the same bytes)
  MoeWeights ws = w;
  if (sc.stage_cap > 0 && w.cold && sc.stage && sc.tab2 && sc.stage_list && m >= sc.stage_min_rows && m > kSeg * (sc.stage_min_segs - 1)) {
    if (sc.stage_stride % 16) throw std::invalid_argument("moe_rows: stage stride");
    stage_plan(q, s, m, w, sc);
    stage_copy(q, w, sc);
    ws.blobs = sc.tab2;
  }
  // MoeShape:rot: the routed experts read bf16(H_128 x) and bf16(H_64 h).
  // a8 + rot: rotation and quantiser in one launch each (moe_rot_quant_rows: the same bits as
  // moe_hadamard_rows then quant_rows, without the bf16 round trip); no rotated x copy is needed.
  if (s.iq) {  // GGUF IQ card blobs (moe_iq.cpp): h and the bf16 y partials at the list positions, as the int4 kernels
    const int max_blks = moe_rows_max_blks(s, m);  // the DPAS kernels take the block list when sc.blk is set
    MoeRowsScratch sp = sc;
    if (util::env_text("XEN_IQ_ROWS") != "dp4a") prepare_iq_rows(q, s, m, x, ws.iq.gu, sp, sc.y);
    ev.gate_up = moe_iq_rows_gate_up(q, s, max_segs, x, ws, sp, max_blks);
    ev.down = moe_iq_rows_down(q, s, max_segs, ws, sp, max_blks);
  } else if (a8) {
    if (!quant_early && !routed) {
      if (s.rot) moe_rot_quant_rows(q, m, s.hidden, s.hidden, x, sc.xq, sc.xs, kGroup, true);
      else quant_rows<kGroup>(q, m, s.hidden, x, sc.xq, sc.xs);
    }
    if (s.i8()) {  // W8A8 (moe_i8.hpp): s8 x s8 DPAS; h quantised per 64 k by gate_up, or between the two launches
      ev.gate_up = moe_rows_i8_gate_up_a8(q, s, max_segs, ws, sc, s.w8a8_fused);
      if (!s.w8a8_fused) quant_rows<kHalf>(q, m * s.topk, s.inter_local(), sc.h, sc.hq, sc.hs);
      ev.down = moe_rows_i8_down_a8(q, s, max_segs, ws, sc);
    } else if (blocks8) {  // h leaves gate_up quantised
      const int max_blks = moe_rows_max_blks(s, m);
      ev.gate_up = moe_rows_gate_up8_blk(q, s, max_blks, ws, sc);
      ev.down = moe_rows_down8_blk(q, s, max_blks, ws, sc);
    } else {
      ev.gate_up = gate_up8(q, s, max_segs, ws, sc);
      if (s.rot) moe_rot_quant_rows(q, m * s.topk, s.inter_local(), s.inter_local(), sc.h, sc.hq, sc.hs, kHalf, true);
      else quant_rows<kHalf>(q, m * s.topk, s.inter_local(), sc.h, sc.hq, sc.hs);
      ev.down = down8(q, s, max_segs, ws, sc);
    }
  } else if (s.fp8() || s.i8g32() || s.nvfp4()) {
    if (sc.blk && sc.blk_n && moe_rows_fp8_blk_shape(s)) {  // a work-group per block of the list (moe_rows_fp8_blk.cpp)
      const int max_blks = moe_rows_max_blks(s, m);
      ev.gate_up = moe_rows_fp8_gate_up_blk(q, s, max_blks, x, ws, sc);
      ev.down = moe_rows_fp8_down_blk(q, s, max_blks, ws, sc);
    } else {
      ev.gate_up = moe_rows_fp8_gate_up(q, s, max_segs, x, ws, sc);
      ev.down = moe_rows_fp8_down(q, s, max_segs, ws, sc);
    }
  } else if (s.i8()) {
    ev.gate_up = moe_rows_i8_gate_up(q, s, max_segs, x, ws, sc);
    ev.down = moe_rows_i8_down(q, s, max_segs, ws, sc);
  } else {
    const bf16 *xe = x;
    if (s.rot && m > 0) {
      moe_hadamard_rows(q, m, s.hidden, s.hidden, x, sc.xr, kGroup);
      xe = sc.xr;
    }
    // the work-group-per-block kernels when the caller gave the block list
    const bool blocks = sc.blk && sc.blk_n && moe_rows_blk_shape(s);
    const int max_blks = moe_rows_max_blks(s, m);
    ev.gate_up = blocks ? moe_rows_gate_up_blk(q, s, max_blks, xe, ws, sc) : moe_rows_gate_up(q, s, max_segs, xe, ws, sc);
    if (s.rot && m > 0) moe_hadamard_rows(q, m * s.topk, s.inter_local(), s.inter_local(), sc.h, sc.h, kHalf);
    const bool quarters = moe_tp_piece(s.span()) == kQuarter;  // TP4's 160 columns per card
    ev.down = blocks                ? moe_rows_down_blk(q, s, max_blks, ws, sc)
              : s.hidden % 32 == 0 ? moe_rows_down2(q, s, max_segs, ws, sc)
              : quarters           ? down<kQuarter>(q, s, max_segs, ws, sc)
                                   : down<kHalf>(q, s, max_segs, ws, sc);
  }
  // A part's own rows on this card, as rows of the call.
  auto own_rows = [&](const MoeSplitPart &p, int *lo, int *hi) {
    const RowRange own = pair_split_owner_rows(*p.send->sp, s.card, p.m);
    *lo = p.r0 + own.lo;
    *hi = p.r0 + own.hi;
  };
  for (const MoeSplitPart &p : parts) {
    // (four cards = every other card's rows, [0, own_lo) and [own_hi, m); two: the peer's, the same launch)
    int lo = 0, hi = 0;
    own_rows(p, &lo, &hi);
    if (lo > p.r0) combine<false, true>(q, s, p.r0, lo - p.r0, 0, m, sc, MoeRowsWire{}, 0, out);
    if (hi < p.r0 + p.m) combine<false, true>(q, s, hi, p.r0 + p.m - hi, 0, m, sc, MoeRowsWire{}, 0, out);
    ev.send = pair_split_send(q, p.send->side, s.card, p.m, s.hidden, sc.part + static_cast<size_t>(p.r0) * s.hidden, *p.send->sp, p.send->seq);
  }
  // Shared expert on every row, on each card (added after the cards' exchange, so a row's
  // sum does not depend on which card owns it; see combine). On the card's own rows only when the
  // caller's sum reads no other row's (MoeRowsWire:shared_own_rows), each buffer at the rows' own places.
  const bool shared_own = overlap && wire->shared_own_rows;
  const int r0 = 0, r1 = m;  // the rows whose shared term combine may add
  auto shared_rows = [&](int s0, int mc) {  // the shared expert on rows [s0, s0 + mc)
    if (mc <= 0) return;
    const float *sgu = sc.sgu + static_cast<size_t>(s0) * 2 * SI;
    bf16 *sh = sc.sh + static_cast<size_t>(s0) * SI;
    if (!shared_early) ev.shared_gu = pf_dense(q, mc, w.shared_gu, x + static_cast<size_t>(s0) * s.hidden, s.hidden, PfOut{sc.sgu + static_cast<size_t>(s0) * 2 * SI, nullptr, 2 * SI}, sc.da8.on());
    sycl::event sw;
    const float clamp = s.act_clamp;
    if (!swiglu_early) sw = q.parallel_for<MrSwiglu>(sycl::range<1>(static_cast<size_t>(mc) * SI), [=](sycl::id<1> id) { swiglu_item(sgu, sh, SI, id[0], clamp); });
    ev.shared_down = pf_dense(q, mc, w.shared_down, sh, SI, PfOut{sc.sy + static_cast<size_t>(s0) * s.hidden, nullptr, s.hidden}, sc.da8.on());
    // profile: the paired gate|up counts under the router; shared = swiglu.. down (swiglu in
    // the topk launch: shared = down only, the swiglu counts under topk)
    if (shared_early) ev.shared_gu = swiglu_early ? ev.shared_down : sw;
  };
  if (shared_own) {
    for (const MoeSplitPart &p : parts) {
      int lo = 0, hi = 0;
      own_rows(p, &lo, &hi);
      shared_rows(lo, hi - lo);
    }
  } else {
    shared_rows(0, m);
  }
  if (overlap) {
    // the card's own rows after the shared expert (the other cards' went first, their copy runs beside)
    for (const MoeSplitPart &p : parts) {
      int lo = 0, hi = 0;
      own_rows(p, &lo, &hi);
      ev.combine = combine<false, true>(q, s, lo, hi - lo, r0, r1, sc, MoeRowsWire{}, 0, out);
    }
  } else if (wire && wire->split) {
    ev.combine = combine<false, true>(q, s, 0, m, r0, r1, sc, MoeRowsWire{}, 0, out);
  } else {
    if (!wire) {
      static const int ci_env = util::env_int_or("XEN_MOE_COMBINE_CI", 0);  // 0: combine_chunks_per_item's choice
      switch (ci_env > 0 && s.hidden % (kCombineCols * ci_env) == 0 ? ci_env : combine_chunks_per_item(s.hidden)) {
        case 8: ev.combine = combine<false, false, false, 8>(q, s, 0, m, r0, r1, sc, MoeRowsWire{}, 0, out); break;
        case 4: ev.combine = combine<false, false, false, 4>(q, s, 0, m, r0, r1, sc, MoeRowsWire{}, 0, out); break;
        case 2: ev.combine = combine<false, false, false, 2>(q, s, 0, m, r0, r1, sc, MoeRowsWire{}, 0, out); break;
        default: ev.combine = combine<false>(q, s, 0, m, r0, r1, sc, MoeRowsWire{}, 0, out); break;
      }
    }
    else if (wire->quad.on()) ev.combine = combine<true, false, true>(q, s, 0, m, r0, r1, sc, *wire, parity & 1, out);
    else ev.combine = combine<true>(q, s, 0, m, r0, r1, sc, *wire, parity & 1, out);
  }
  return ev;
}

MoeEvents moe_rows_route(sycl::queue &q, const MoeShape &s, int lo, int hi, const bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc, bool a8) {
  if (lo < 0 || hi < lo) throw std::invalid_argument("moe_rows_route: rows");
  if (a8 && (!sc.xq || !sc.xs || s.rot)) throw std::invalid_argument("moe_rows_route: W4A8 without its scratch, or rotated experts");
  MoeEvents ev;
  const int m = hi - lo;
  if (m == 0) return ev;
  const size_t r = static_cast<size_t>(lo);
  MoeRowsScratch at = sc;  // the scratch from row lo on
  at.logits += r * w.router.n;
  at.ids += r * s.topk;
  at.topw += r * s.topk;
  at.sg += r;
  const bf16 *xr = x + r * s.hidden;
  // W4A8: the x quantiser rides the router's launch (it reads only x; the same bits as its own launch)
  if (a8)
    ev.router = pf_dense_quant(q, m, w.router, xr, s.hidden, PfOut{at.logits, nullptr, w.router.n},
                               PfRowQuant{xr, s.hidden, sc.xq + r * s.hidden, sc.xs + r * (s.hidden / kGroup)});
  else
    ev.router = pf_dense(q, m, w.router, xr, s.hidden, PfOut{at.logits, nullptr, w.router.n});
  ev.topk = ev.route = topk<32>(q, s, m, at.logits, w.router.n, at, rows_route(s, w));
  sc.mark_stage(MoeRowsStage::route);
  return ev;
}

MoeEvents moe_rows_picks(sycl::queue &q, const MoeShape &s, int m, int pass_rows, const bf16 *x, const int32_t *ids, const float *topw, const MoeWeights &w,
                         const MoeRowsScratch &sc, float *y, bool accumulate, const float *shared_gate) {
  if (!s.tp) throw std::invalid_argument("moe_rows_picks: expert TP layout only");
  if (s.experts > kGroupItems || s.topk > kMoeMaxTopk || s.topk < 1) throw std::invalid_argument("moe_rows_picks: experts / topk");
  if (s.hidden % kCombineCols || s.inter_local() % kQuarter) throw std::invalid_argument("moe_rows_picks: shape");
  if (s.rot) throw std::invalid_argument("moe_rows_picks: rot is not implemented");
  if (s.iq && (s.cards != w.iq.cards || w.iq.gu == IqType::none || w.iq.dn == IqType::none))
    throw std::invalid_argument("moe_rows_picks: iq needs MoeWeights::iq of this shape");
  if (s.act_clamp > 0.f && !s.iq) throw std::invalid_argument("moe_rows_picks: act_clamp in the int4 routed experts is not implemented (iq only)");
  if (m < 0 || pass_rows < 1 || !w.blobs || !ids || !topw || !y || (m > 0 && !x)) throw std::invalid_argument("moe_rows_picks: arguments");
  if (!sc.slot || !sc.row || !sc.seg || !sc.seg_n || !sc.h || !sc.y) throw std::invalid_argument("moe_rows_picks: scratch");
  if (shared_gate && (!sc.sgu || !sc.sh || !sc.sy || s.shared_inter <= 0 || s.shared_inter % kW)) throw std::invalid_argument("moe_rows_picks: the shared expert's scratch");
  // Keep large expert strips in the hot list even for 64-row regular blocks.
  const bool xpass = sc.pk_slot && sc.pk_row && sc.pk_eo;
  const int eff_m = xpass ? m : std::min(m, pass_rows);
  const long list_rows = static_cast<long>(eff_m) * s.topk;
  const bool adaptive = s.iq && eff_m > kMoeBlkRows && (xpass || util::env_text("XEN_IQ_ROWS") != "dp4a");
  const int want = (adaptive || eff_m >= 1024 || list_rows >= 64L * s.experts) ? 64 : kMoeBlkRows;
  const int blk_rows = s.iq && sc.blk && sc.blk_n && want == 64 ? 64 : kMoeBlkRows;
  MoeEvents ev;
  // The shared term. With all the weights on every card: the whole expert on the card's own rows [m c / cards,
  // m (c + 1) / cards). MoeShape::shared_split: the card's columns on every row (the caller's sum over the cards adds the
  // columns' terms of a row; the same work in all).
  const int K = s.topk, SI = s.shared_w();
  int own_lo = 0, own_hi = shared_gate && s.shared_split ? m : 0;
  if (shared_gate && !s.shared_split) own_lo = m * s.card / s.cards, own_hi = m * (s.card + 1) / s.cards;
  auto shared_rows = [&](const bf16 *xs, int mc) {  // the shared expert on mc rows from xs: gate|up, swiglu, down -> sy
    const float *sgu = sc.sgu;
    bf16 *sh = sc.sh;
    const float clamp = s.act_clamp;
    ev.shared_gu = pf_dense(q, mc, w.shared_gu, xs, s.hidden, PfOut{sc.sgu, nullptr, 2 * SI}, sc.da8.on());
    q.parallel_for<MrSwigluPicks>(sycl::range<1>(static_cast<size_t>(mc) * SI), [=](sycl::id<1> id) { swiglu_item(sgu, sh, SI, id[0], clamp); });
    ev.shared_down = pf_dense(q, mc, w.shared_down, sc.sh, SI, PfOut{sc.sy, nullptr, s.hidden}, sc.da8.on());
  };
  if (m == 0) return ev;
  // Expert passes reference arbitrary source rows across passes. If the idle
  // shared output (4H bytes per pass row) cannot hold all 9H/8-byte inputs,
  // use disjoint row passes. Keep the shared expert's original batch boundaries.
  const bool fits_sy = shared_gate && static_cast<int64_t>(m) * iqk::kInt8CompactWords <=
                                       static_cast<int64_t>(pass_rows) * iqk::kInt8DpasK;
  const bool split_input = xpass && s.iq && m > pass_rows && !fits_sy;
  const bool direct = xpass && s.iq && sc.blk && sc.blk_n &&
                      (split_input || (m <= pass_rows && (w.iq.h_pad || w.iq.dn == IqType::mxfp4)));
  auto add_shared = [&]() {
    if (!shared_gate) return;
    for (int r0 = own_lo; r0 < own_hi; r0 += pass_rows) {
      const int mc = std::min(pass_rows, own_hi - r0);
      shared_rows(x + static_cast<size_t>(r0) * s.hidden, mc);
      ev.combine = shared_add(q, s.hidden, r0, mc, sc.sy, shared_gate, y);
    }
    sc.mark_stage(MoeRowsStage::shared);
  };
  if (xpass && !direct) {
    // Expert passes: one sorted list of the call's picks, then passes of cap list positions (h / y hold cap rows)
    if (!sc.blk || !sc.blk_n || (!s.iq && !moe_rows_blk_shape(s))) throw std::invalid_argument("moe_rows_picks: expert passes need the block kernels");
    MoeRowsScratch g = sc;
    g.ids = const_cast<int32_t *>(ids), g.topw = const_cast<float *>(topw);  // read only here (group, combine)
    g.slot = sc.pk_slot, g.row = sc.pk_row, g.seg = nullptr, g.seg_n = nullptr, g.blk = nullptr, g.blk_n = nullptr;
    ev.route = ev.router = group(q, s, m, g, w.blobs, blk_rows, sc.pk_eo);
    const int cap = pass_rows * K, passes = (m * K + cap - 1) / cap, max_blks = moe_rows_max_blks(s, pass_rows);
    MoeRowsScratch prepared = sc;
    if (s.iq && passes == 1) prepare_iq_rows(q, s, m, x, w.iq.gu, prepared, sc.y);
    else if (s.iq) prepare_iq_rows(q, s, m, x, w.iq.gu, prepared, sc.sy);
    for (int p = 0; p < std::max(passes, 1); ++p) {
      const int pass_picks = std::min(cap, m * K - p * cap);
      const bool hot_split = s.iq && blk_rows == 64 && sc.seg && sc.seg_n && m >= iqk::kInt8HotThreshold &&
                             pass_picks >= iqk::kInt8HotThreshold;
      pass_blocks(q, s, sc.pk_eo, p * cap, cap, blk_rows, sc.blk, sc.blk_n, hot_split ? sc.seg : nullptr,
                  hot_split ? sc.seg_n : nullptr);
      MoeRowsScratch sp = prepared;
      sp.row = sc.pk_row + static_cast<size_t>(p) * cap;  // list position (relative to the pass) -> row
      sc.mark_stage(MoeRowsStage::group_prequant);
      if (s.iq) {
        const auto [launch_blks, max_hot] = iq_launch_counts(s.experts, pass_picks, blk_rows, hot_split);
        MoeRowsScratch hsp = sp;
        sp.iq_bins = hot_split;
        hsp.blk = sc.seg;
        hsp.blk_n = sc.seg_n;
        ev.gate_up = moe_iq_rows_gate_up_dpas(q, s, launch_blks, x, w, sp, true, blk_rows);
        if (hot_split) ev.gate_up = moe_iq_rows_gate_up_dpas(q, s, max_hot, x, w, hsp, true, iqk::kInt8HotBlkRows);
        sc.mark_stage(MoeRowsStage::gate_up);
        ev.down = moe_iq_rows_down_dpas(q, s, launch_blks, w, sp, true, blk_rows);
        if (hot_split) ev.down = moe_iq_rows_down_dpas(q, s, max_hot, w, hsp, true, iqk::kInt8HotBlkRows);
      } else {
        ev.gate_up = moe_rows_gate_up_blk(q, s, max_blks, x, w, sp);
        sc.mark_stage(MoeRowsStage::gate_up);
        ev.down = moe_rows_down_blk(q, s, max_blks, w, sp);
      }
      sc.mark_stage(MoeRowsStage::down);
      ev.combine = combine_picks(q, s, m, g, y, accumulate || p > 0, 0, 0, nullptr, p * cap, cap);
      sc.mark_stage(MoeRowsStage::combine);
    }
    add_shared();
    return ev;
  }
  for (int r0 = 0; r0 < m; r0 += pass_rows) {
    const int mp = std::min(pass_rows, m - r0);
    MoeRowsScratch sp = sc;
    sp.ids = const_cast<int32_t *>(ids + static_cast<size_t>(r0) * K);  // read only here (group, combine)
    sp.topw = const_cast<float *>(topw + static_cast<size_t>(r0) * K);
    const bf16 *xp = x + static_cast<size_t>(r0) * s.hidden;
    const int max_segs = moe_rows_max_segs(s, mp), max_blks = moe_rows_max_blks(s, mp);
    const bool use_dpas = direct || blk_rows != kMoeBlkRows;
    const bool hot_split = blk_rows == 64 && sp.seg && sp.seg_n && mp >= iqk::kInt8HotThreshold;
    // Streaming cold pieces often have just one listed pick per token.
    // Only row passes see every pick for a token and leave pk_row idle.
    if (direct && !shared_gate && (accumulate || K == 1)) {
      sp.iq_direct_y = y + static_cast<size_t>(r0) * s.hidden;
      sp.iq_single = sc.pk_row;
      sp.iq_accumulate = accumulate;
    }
    if (use_dpas && !hot_split) sp.seg = nullptr;
    ev.route = group(q, s, mp, sp, w.blobs, blk_rows, nullptr, hot_split);
    if (r0 == 0) ev.router = ev.route;  // the call's first launch
    if (s.iq && (use_dpas || util::env_text("XEN_IQ_ROWS") != "dp4a"))
      prepare_iq_rows(q, s, mp, xp, w.iq.gu, sp, sc.y);
    sc.mark_stage(MoeRowsStage::group_prequant);
    if (use_dpas) {  // (fewer blocks than max_blks: the rest return at once)
      const auto [launch_blks, max_hot] = iq_launch_counts(s.experts, mp * K, blk_rows, hot_split);
      MoeRowsScratch hsp = sp;
      sp.iq_bins = hot_split;
      hsp.blk = sp.seg;
      hsp.blk_n = sp.seg_n;
      ev.gate_up = moe_iq_rows_gate_up_dpas(q, s, launch_blks, xp, w, sp, true, blk_rows);
      if (hot_split) ev.gate_up = moe_iq_rows_gate_up_dpas(q, s, max_hot, xp, w, hsp, true, iqk::kInt8HotBlkRows);
      sc.mark_stage(MoeRowsStage::gate_up);
      ev.down = moe_iq_rows_down_dpas(q, s, launch_blks, w, sp, true, blk_rows);
      if (hot_split) ev.down = moe_iq_rows_down_dpas(q, s, max_hot, w, hsp, true, iqk::kInt8HotBlkRows);
    } else if (s.iq) {
      ev.gate_up = moe_iq_rows_gate_up(q, s, max_segs, xp, w, sp, max_blks);
      sc.mark_stage(MoeRowsStage::gate_up);
      ev.down = moe_iq_rows_down(q, s, max_segs, w, sp, max_blks);
    } else {
      const bool blocks = sp.blk && sp.blk_n && moe_rows_blk_shape(s);
      ev.gate_up = blocks ? moe_rows_gate_up_blk(q, s, max_blks, xp, w, sp) : moe_rows_gate_up(q, s, max_segs, xp, w, sp);
      sc.mark_stage(MoeRowsStage::gate_up);
      const bool quarters = moe_tp_piece(s.span()) == kQuarter;
      ev.down = blocks                ? moe_rows_down_blk(q, s, max_blks, w, sp)
                : s.hidden % 32 == 0 ? moe_rows_down2(q, s, max_segs, w, sp)
                : quarters           ? down<kQuarter>(q, s, max_segs, w, sp)
                                     : down<kHalf>(q, s, max_segs, w, sp);
    }
    sc.mark_stage(MoeRowsStage::down);
    // The shared expert on this pass's own rows [lo, hi) (pass rows): gate|up, swiglu, down -> sy [row - lo]
    const int lo = std::clamp(own_lo - r0, 0, mp), hi = std::clamp(own_hi - r0, 0, mp);
    const bool use_shared = shared_gate && !split_input;
    if (use_shared && hi > lo) {
      shared_rows(xp + static_cast<size_t>(lo) * s.hidden, hi - lo);
      sc.mark_stage(MoeRowsStage::shared);
    }
    ev.combine = combine_picks(q, s, mp, sp, y + static_cast<size_t>(r0) * s.hidden, accumulate, lo, use_shared ? hi : lo,
                               use_shared ? shared_gate + r0 : nullptr);
    sc.mark_stage(MoeRowsStage::combine);
  }
  if (split_input) add_shared();
  return ev;
}

sycl::event moe_route_picks(sycl::queue &q, const MoeShape &s, const MoeRoute *rt, int rows, int32_t *ids, float *topw, float *shared_gate) {
  if (rows < 0 || rows > kMoeRows || s.topk < 1 || s.topk > kMoeMaxTopk || !rt || !ids || !topw) throw std::invalid_argument("moe_route_picks: arguments");
  return route_picks(q, rows, s.topk, rt, ids, topw, shared_gate);
}

}  // namespace xenithium:kernels
