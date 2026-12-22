// Slots stay on one TP4 group for their lifetime. On TP8 each socket has
// its own head, so even the dependent Markov picks stay on local wires.
#include "dspark_gpu.hpp"
#include "dspark_gpu_linear.hpp"
#include "dspark_attention.hpp"
#include "dspark_gpu_markov.hpp"
#include "dspark_weights.hpp"
#include "head.hpp"
#include "xenithium/util/env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
namespace sx = sycl::ext::oneapi::experimental;
namespace es = sycl::ext::intel::esimd;
using namespace spark;
using bf16 = sycl::ext::oneapi::bfloat16;

template <class T> class DSpark41Norm;
class DSpark41RopeTable;
class DSpark41StoreKeys;
class DSpark41Route;
class DSpark41GatherFeatures;
class DSpark41Ep2GroupBlocks;
class DSpark41Ep2Down;
template <bool AddToPart> class DSpark41Ep2Combine;
class DSpark41Ep2Interleave;
class DSpark41Ep2PackScreened;
class DSpark41Ep2ScatterScreened;

namespace {
constexpr int tp = 4, groups = 8 / tp, heads = groups * 8;
constexpr int channels = H / tp, neurons = 2304 / tp, max_rows = spark::dspark_draft_rows;
constexpr int D = 512, rank_q = 1280, rank_o = 1024;
constexpr int window = DSpark::window, depth_max = DSpark::max_depth;
constexpr int feature_width = DSpark::taps * channels;
constexpr int batch = DSpark::window;
// Balanced EP2xTP4 split on TP8 (slots > 1): Socket 0 owns fc + 3L attn + 3L shared + 59 experts (0..58),
// Socket 1 owns Markov head + 69 experts (59..127) (balances VRAM to ~1.01 GiB/card across all 8 cards).
constexpr int ep2_split_expert = 59;
static_assert(batch <= k::kPairRows);
static_assert(rank_q % 256 == 0 && H % 256 == 0 && feature_width % 256 == 0);

inline bool route_better(float s1, int i1, float s2, int i2) SYCL_ESIMD_FUNCTION {
  return s1 > s2 || (s1 == s2 && i1 < i2);
}

template <int M>
inline void ep2_down_run(const uint8_t *tw, const int32_t *rows, int pos, int n, int tile,
                         const float *sc_h, float *sc_down) SYCL_ESIMD_FUNCTION {
  constexpr int width = neurons, hidden = H, blocks_k = width / 64;
  (void)rows;
  const float *xp[M];
#pragma unroll
  for (int m = 0; m < M; ++m)
    xp[m] = sc_h + size_t(pos + (m < n ? m : n - 1)) * width;
  es::simd<float, M * 16> acc(0.f);
#pragma unroll
  for (int b = 0; b < blocks_k; ++b)
    mxfp4_dpas_block<M, float>(tw + size_t(b) * mxfp4_dpas_block_bytes, xp, b * 64, acc);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if (m >= n) break;
    es::block_store<float, 16>(sc_down + size_t(pos + m) * hidden + tile * 16, acc.template select<16, 1>(m * 16));
  }
}

void ep2_group_blocks(sycl::queue &q, int rows, int exp_lo, int exp_hi, const int *ids, const ExpertScratch &sc) {
  const int n_exp = exp_hi - exp_lo;
  const int pairs = rows * 3;
  int32_t *out_rows = sc.rows;
  int32_t *out_slots = sc.slots;
  int32_t *out_blocks = sc.blocks;
  int32_t *out_count = sc.count;
  q.single_task<DSpark41Ep2GroupBlocks>([=]() {
    int32_t cnt[128];
    int32_t off[128];
    for (int e = 0; e < n_exp; ++e) cnt[e] = 0;
    for (int i = 0; i < pairs; ++i) {
      const int e = ids[i];
      if (e >= exp_lo && e < exp_hi) ++cnt[e - exp_lo];
    }
    int pos = 0;
    int nb = 0;
    for (int e = 0; e < n_exp; ++e) {
      off[e] = pos;
      int rem = cnt[e];
      int bpos = pos;
      while (rem > 0) {
        const int take = rem > 8 ? 8 : rem;
        out_blocks[nb * 4 + 0] = e;
        out_blocks[nb * 4 + 1] = bpos;
        out_blocks[nb * 4 + 2] = take;
        out_blocks[nb * 4 + 3] = 0;
        ++nb;
        bpos += take;
        rem -= take;
      }
      pos += cnt[e];
    }
    for (int i = 0; i < pairs; ++i) {
      const int e = ids[i];
      if (e >= exp_lo && e < exp_hi) {
        const int p = off[e - exp_lo]++;
        out_rows[p] = i / 3;
        out_slots[i] = p;
      } else {
        out_slots[i] = -1;
      }
    }
    *out_count = nb;
  });
}

template <bool AddToPart>
void ep2_combine(sycl::queue &q, int rows, const int32_t *slots, const float *weights,
                 const float *down, float *part) {
  constexpr int tiles = H / 16;
  q.parallel_for<DSpark41Ep2Combine<AddToPart>>(
      sycl::nd_range<2>({size_t(rows), size_t(tiles)}, {1, 16}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int row = it.get_global_id(0), tile = it.get_global_id(1);
        const int col = tile * 16;
        es::simd<float, 16> acc = AddToPart ? es::block_load<float, 16>(part + size_t(row) * H + col)
                                            : es::simd<float, 16>(0.f);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int s = slots[row * 3 + j];
          if (s >= 0) {
            const float w = weights[row * 3 + j];
            acc += es::block_load<float, 16>(down + size_t(s) * H + col) * w;
          }
        }
        es::block_store<float, 16>(part + size_t(row) * H + col, acc);
      });
}

void ep2_experts(sycl::queue &q, int exp_lo, int exp_hi, const uint8_t *gate_up, const uint8_t *down,
                 const bf16 *x, const int *ids, const float *weights, const ExpertScratch &sc,
                 float *out, int rows, const uint8_t *shared_down, const float *shared) {
  constexpr int width = neurons, hidden = H, blocks_k = width / 64, tiles = hidden / 16;
  constexpr size_t tile_bytes = blocks_k * mxfp4_dpas_block_bytes;
  constexpr size_t expert_bytes = tiles * tile_bytes;
  const int max_blocks = rows * 3;
  ep2_group_blocks(q, rows, exp_lo, exp_hi, ids, sc);
  if (rows <= 6) launch_gate_up<4>(q, max_blocks, gate_up, x, sc);
  else if (rows <= 12) launch_gate_up<2>(q, max_blocks, gate_up, x, sc);
  else launch_gate_up<1>(q, max_blocks, gate_up, x, sc);

  q.parallel_for<DSpark41Ep2Down>(sycl::nd_range<2>({size_t(max_blocks), size_t(tiles)}, {1, 16}),
                                  [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int block = it.get_global_id(0), tile = it.get_global_id(1);
    if (block >= *sc.count) return;
    const int32_t *blk = sc.blocks + size_t(block) * 4;
    const int e = blk[0], pos = blk[1], n = blk[2];
    const uint8_t *tw = down + size_t(e) * expert_bytes + size_t(tile) * tile_bytes;
    if (n == 1) ep2_down_run<1>(tw, sc.rows, pos, n, tile, sc.h, sc.down);
    else if (n <= 4) ep2_down_run<4>(tw, sc.rows, pos, n, tile, sc.h, sc.down);
    else ep2_down_run<8>(tw, sc.rows, pos, n, tile, sc.h, sc.down);
  });

  if (shared_down && shared) {
    q8(q, shared_down, shared, out, rows, hidden, width);
    ep2_combine<true>(q, rows, sc.slots, weights, sc.down, out);
  } else {
    ep2_combine<false>(q, rows, sc.slots, weights, sc.down, out);
  }
}

void ep2_interleave_logits(sycl::queue &q, int rows, int shard_n, const float *ab, float *out) {
  const int tiles = shard_n / 16;
  constexpr int wg = 16;
  const int ng = (tiles + wg - 1) / wg;
  const size_t half_elems = size_t(rows) * size_t(shard_n);
  const size_t full_n = size_t(shard_n) * 2u;
  q.parallel_for<DSpark41Ep2Interleave>(
      sycl::nd_range<2>({size_t(rows), size_t(ng) * wg}, {1, size_t(wg)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int row = it.get_global_id(0), tile = it.get_global_id(1);
        if (tile >= tiles) return;
        const int col = tile * 16;
        const es::simd<float, 16> lo = es::block_load<float, 16>(ab + size_t(row) * shard_n + col);
        const es::simd<float, 16> hi = es::block_load<float, 16>(ab + half_elems + size_t(row) * shard_n + col);
        es::block_store<float, 16>(out + size_t(row) * full_n + col, lo);
        es::block_store<float, 16>(out + size_t(row) * full_n + shard_n + col, hi);
      });
}

// Gather only the exact rescored tiles [rows][per_row][16] on each TP8 shard for ~30x smaller EP2 PCIe copies.
void ep2_pack_screened(sycl::queue &q, int rows, int shard_n, int per_row, const float *logits_shard,
                       const int32_t *tiles, float *vals_out) {
  constexpr int wg = 8;
  const int ng = (per_row + wg - 1) / wg;
  q.parallel_for<DSpark41Ep2PackScreened>(
      sycl::nd_range<2>({size_t(rows), size_t(ng) * wg}, {1, size_t(wg)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int row = it.get_global_id(0), i = it.get_global_id(1);
        if (i >= per_row) return;
        const size_t idx = size_t(row) * size_t(per_row) + size_t(i);
        const int t = tiles[idx];
        const es::simd<float, 16> v = es::block_load<float, 16>(logits_shard + size_t(row) * size_t(shard_n) + size_t(t) * 16u);
        es::block_store<float, 16>(vals_out + idx * 16u, v);
      });
}

// Scatter two TP8 shards' exact rescored tiles onto Socket 1's merged TP4 logits and cand_tiles buffers.
void ep2_scatter_screened(sycl::queue &q, int rows, int shard_n, int per_row, const int32_t *tiles_ab,
                          const float *vals_ab, int32_t *cand_tiles, float *logits_out) {
  constexpr int wg = 8;
  const int ng = (per_row + wg - 1) / wg;
  const int shard_tiles = shard_n / 16;
  const int merged_tiles = 2 * per_row;
  const size_t full_n = size_t(shard_n) * 2u;
  const size_t half_tiles = size_t(rows) * size_t(per_row);
  const size_t half_vals = half_tiles * 16u;
  q.parallel_for<DSpark41Ep2ScatterScreened>(
      sycl::nd_range<2>({size_t(rows), size_t(ng) * wg}, {1, size_t(wg)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int row = it.get_global_id(0), i = it.get_global_id(1);
        if (i >= per_row) return;
        const size_t idx = size_t(row) * size_t(per_row) + size_t(i);
        const int t0 = tiles_ab[idx];
        const int t1 = tiles_ab[half_tiles + idx];
        const es::simd<float, 16> v0 = es::block_load<float, 16>(vals_ab + idx * 16u);
        const es::simd<float, 16> v1 = es::block_load<float, 16>(vals_ab + half_vals + idx * 16u);
        cand_tiles[size_t(row) * size_t(merged_tiles) + size_t(i)] = t0;
        cand_tiles[size_t(row) * size_t(merged_tiles) + size_t(per_row + i)] = t1 + shard_tiles;
        es::block_store<float, 16>(logits_out + size_t(row) * full_n + size_t(t0) * 16u, v0);
        es::block_store<float, 16>(logits_out + size_t(row) * full_n + size_t(shard_n) + size_t(t1) * 16u, v1);
      });
}

struct Mixer {
  k::MhcWeights weights;
  const float *norm;
};

struct Layer {
  Mixer attn, ffn;
  const uint8_t *qa, *qb, *kv, *oa, *ob;
  const float *q_norm, *kv_norm, *sinks, *router, *bias;
  const uint8_t *gate_up, *down, *shared_gate, *shared_up, *shared_down;
  float *cache;  // one committed ring per slot
};

template <class T>
void norm(sycl::queue &q, int rows, int width, const T *x, const float *gamma, float *y) {
  constexpr int items = 16;
  q.parallel_for<DSpark41Norm<T>>(sycl::nd_range<1>(size_t(rows) * items, items),
                                  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<items * sizeof(float)>();
    const int row = it.get_group(0), lane = it.get_local_id(0);
    const size_t off = size_t(row) * width;
    es::simd<float, 16> ss(0.f);
    for (int j = lane * 16; j < width; j += items * 16) {
      const es::simd<float, 16> v = es::block_load<T, 16>(x + off + j);
      ss += v * v;
    }
    es::slm_scalar_store<float>(static_cast<uint32_t>(lane * 4), es::reduce<float>(ss, std::plus<>()));
    es::barrier();
    const float tot = es::reduce<float>(es::slm_block_load<float, items>(0u), std::plus<>());
    const float inv = es::div_ieee(es::simd<float, 1>(1.f),
                                   es::sqrt_ieee(es::simd<float, 1>(tot / static_cast<float>(width) + 1e-20f)))[0];
    for (int j = lane * 16; j < width; j += items * 16) {
      const es::simd<float, 16> v = es::block_load<T, 16>(x + off + j);
      const es::simd<float, 16> g = es::block_load<float, 16>(gamma + j);
      es::block_store<float, 16>(y + off + j, v * inv * g);
    }
  });
}

// Precompute exact csa_rope_cs FP32 cos/sin table once per step for all 3 layers.
// Layout per row: [cos[0..31], sin[0..31]].
void rope_table(sycl::queue &q, int draft_rows, const Position *draft, int count, const Position *accepted,
                float *rope_cs, const int32_t *rope_offset = nullptr) {
  const int total = draft_rows + count;
  if (total <= 0) return;
  const float factor = std::pow(10000.f, -2.f / 64);
  q.parallel_for<DSpark41RopeTable>(sycl::range<1>(size_t(total) * 32), [=](sycl::id<1> id) {
    const int row = static_cast<int>(id[0] / 32), j = static_cast<int>(id[0] % 32);
    const bool commit = row >= draft_rows;
    const auto p = commit ? accepted[row - draft_rows] : draft[row];
    if (commit && p.slot < 0) return;
    const int pos_eff = p.pos + (!commit && rope_offset ? *rope_offset : 0);
    float theta = static_cast<float>(pos_eff);
    for (int i = 0; i < j; ++i) theta *= factor;
    rope_cs[size_t(row) * 64 + j] = sycl::cos(theta);
    rope_cs[size_t(row) * 64 + 32 + j] = sycl::sin(theta);
  });
}

// Vectorized ESIMD RMS normalization, RoPE (from precomputed table), and ring insertion.
void store_keys(sycl::queue &q, int draft_rows, const Position *draft, int count, const Position *accepted,
                float *keys, const float *gamma, float *cache, const float *rope_cs) {
  constexpr int items = 16;
  q.parallel_for<DSpark41StoreKeys>(sycl::nd_range<1>(size_t(draft_rows + count) * items, items),
                                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<items * sizeof(float)>();
    const int row = it.get_group(0), lane = it.get_local_id(0);
    const bool commit = row >= draft_rows;
    const Position p = commit ? accepted[row - draft_rows] : draft[row];
    if (commit && p.slot < 0) return;
    const float *src = keys + size_t(row) * D;
    const es::simd<float, 32> v = es::block_load<float, 32>(src + lane * 32);
    es::slm_scalar_store<float>(static_cast<uint32_t>(lane * 4), es::reduce<float>(v * v, std::plus<>()));
    es::barrier();
    const float ss = es::reduce<float>(es::slm_block_load<float, items>(0u), std::plus<>());
    const float inv = es::div_ieee(es::simd<float, 1>(1.f),
                                   es::sqrt_ieee(es::simd<float, 1>(ss * (1.f / D) + 1e-20f)))[0];
    es::simd<float, 32> y = v * inv * es::block_load<float, 32>(gamma + lane * 32);
    if (lane >= 14) {
      const int off = (lane - 14) * 16;
      const es::simd<float, 16> rc = es::block_load<float, 16>(rope_cs + size_t(row) * 64 + off);
      const es::simd<float, 16> rs = es::block_load<float, 16>(rope_cs + size_t(row) * 64 + 32 + off);
      const es::simd<float, 16> a = y.select<16, 2>(0);
      const es::simd<float, 16> b = y.select<16, 2>(1);
      y.select<16, 2>(0) = a * rc - b * rs;
      y.select<16, 2>(1) = a * rs + b * rc;
    }
    float *out = commit ? (cache + size_t(p.key()) * D) : (keys + size_t(row) * D);
    es::block_store<float, 32>(out + lane * 32, y);
  });
}

// Single-launch fused ESIMD router GEMV + sqrt(softplus) + exact top-3.
// Stages x[row] (10 KB bf16) once in SLM instead of reading x 128 times from global memory.
void route(sycl::queue &q, int rows, const bf16 *x, const float *router, const float *bias,
           int *ids, float *weights) {
  constexpr int items = 64;
  constexpr uint32_t kProbSlm = H * sizeof(bf16);
  static_assert(kProbSlm % 64 == 0 && H % (items * 16) == 0);
  q.parallel_for<DSpark41Route>(sycl::nd_range<1>(size_t(rows) * items, items),
                                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<kProbSlm + 128 * sizeof(float)>();
    constexpr auto r_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                           es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int row = it.get_group(0), lane = it.get_local_id(0);
    const bf16 *xrow = x + size_t(row) * H;
    for (int j = lane * 16; j < H; j += items * 16)
      es::slm_block_store<bf16, 16>(static_cast<uint32_t>(j * 2), es::block_load<bf16, 16>(xrow + j));
    es::barrier();
    es::simd<float, 32> acc0(0.f), acc1(0.f);
    const float *r0 = router + size_t(lane) * H;
    const float *r1 = router + size_t(lane + 64) * H;
    for (int j = 0; j < H; j += 32) {
      const es::simd<float, 32> xv = es::slm_block_load<bf16, 32>(static_cast<uint32_t>(j * 2));
      acc0 += xv * es::block_load<float, 32>(r0 + j, r_hint);
      acc1 += xv * es::block_load<float, 32>(r1 + j, r_hint);
    }
    es::slm_scalar_store<float>(kProbSlm + static_cast<uint32_t>(lane * 4), es::reduce<float>(acc0, std::plus<>()));
    es::slm_scalar_store<float>(kProbSlm + static_cast<uint32_t>((lane + 64) * 4), es::reduce<float>(acc1, std::plus<>()));
    es::barrier();
    if (lane < 8) {
      const uint32_t off = kProbSlm + static_cast<uint32_t>(lane * 64);
      const es::simd<float, 16> l = es::slm_block_load<float, 16>(off);
      const es::simd<float, 16> lc = es::min(l, es::simd<float, 16>(20.f));
      const es::simd<float, 16> ex = es::exp(lc);
      const es::simd<float, 16> u = es::simd<float, 16>(1.f) + ex;
      const es::simd<float, 16> um1 = u - es::simd<float, 16>(1.f);
      const es::simd_mask<16> tiny = l < -10.f;
      const es::simd_mask<16> eq1 = um1 == 0.f;
      const es::simd<float, 16> safe_um1 = es::merge(es::simd<float, 16>(1.f), um1, eq1);
      es::simd<float, 16> sp = es::log(u) * es::div_ieee(ex, safe_um1);
      sp.merge(ex - 0.5f * ex * ex, tiny | eq1);
      sp.merge(l, l > 20.f);
      es::slm_block_store<float, 16>(off, es::sqrt_ieee(sp));
    }
    es::barrier();
    if (lane != 0) return;
    float top_sc[3] = {-INFINITY, -INFINITY, -INFINITY};
    int top_id[3] = {128, 128, 128};
    float top_pr[3] = {0.f, 0.f, 0.f};
    for (int b = 0; b < 8; ++b) {
      const es::simd<float, 16> pv = es::slm_block_load<float, 16>(kProbSlm + static_cast<uint32_t>(b * 64));
      es::simd<float, 16> sc = pv + es::block_load<float, 16>(bias + b * 16);
      const es::simd<uint32_t, 16> bits = sc.bit_cast_view<uint32_t>().read();
      sc.merge(-std::numeric_limits<float>::max(), (bits & 0x7f800000u) == 0x7f800000u);
      es::simd<int32_t, 16> idx(b * 16, 1);
#pragma unroll
      for (int pick = 0; pick < 3; ++pick) {
        const float mx = es::hmax<float>(sc);
        es::simd<int32_t, 16> cand = idx;
        cand.merge(128, sc != mx);
        const int wi = es::hmin<int32_t>(cand);
        if (wi >= 128) break;
        const auto hit = idx == wi;
        es::simd<float, 16> sel(0.f);
        sel.merge(pv, hit);
        const float wp = es::reduce<float>(sel, std::plus<>());
        sc.merge(-INFINITY, hit);
        if (route_better(mx, wi, top_sc[2], top_id[2])) {
          float cs = mx, cp = wp;
          int ci = wi;
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            if (route_better(cs, ci, top_sc[j], top_id[j])) {
              const float ts = top_sc[j], tpv = top_pr[j];
              const int ti = top_id[j];
              top_sc[j] = cs;
              top_id[j] = ci;
              top_pr[j] = cp;
              cs = ts;
              ci = ti;
              cp = tpv;
            }
          }
        }
      }
    }
    const float den_raw = top_pr[0] + top_pr[1] + top_pr[2];
    const float den = den_raw > 0x1p-14f ? den_raw : 0x1p-14f;
    const float inv_den = es::div_ieee(es::simd<float, 1>(1.5f), es::simd<float, 1>(den))[0];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      ids[row * 3 + j] = top_id[j];
      weights[row * 3 + j] = top_pr[j] * inv_den;
    }
  });
}

void gather_features(sycl::queue &q, int n, const Position *pos, const float *src, float *dst) {
  constexpr int items = 16, blocks = feature_width / 256;
  q.parallel_for<DSpark41GatherFeatures>(sycl::nd_range<1>(size_t(n) * blocks * items, items),
                                         [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = it.get_group(0), lane = it.get_local_id(0);
    const int row = g / blocks, blk = g % blocks;
    const int off = blk * 256 + lane * 16;
    const Position p = pos[row];
    const es::simd<float, 16> v = p.slot < 0 ? es::simd<float, 16>(0.f)
                                             : es::block_load<float, 16>(src + size_t(p.feature()) * feature_width + off);
    es::block_store<float, 16>(dst + size_t(row) * feature_width + off, v);
  });
}
}  // namespace

struct DSparkGpu::Plan {
  int32_t tokens[max_rows];
  Position draft[max_rows];
  MarkovSampleParams sample{};
  MarkovSampleParams slot_sample[k::kSegs16]{};
  int32_t active_slots = 0;
  int32_t rope_offset = 0;  // +5 on Pass 2 so RoPE advances without mutating or reading uncommitted L.cache
  Position accepted[k::kSegs16 * window];
};

struct DSparkGpu::Output {
  int32_t ids[max_rows], alternate[max_rows];
  float confidence[max_rows];
  float margin[max_rows];
  MarkovBeamState beam_state;
  alignas(64) uint32_t errors[tp][48];
};

struct DSparkGpu::Card {
  Fabric &fab;
  int c;
  std::vector<void *> allocations;
  size_t bytes = 0;
  std::array<Layer, 3> layer;
  const uint8_t *fc = nullptr;
  const float *enc_norm = nullptr, *output_norm = nullptr, *conf_proj = nullptr, *w2_scale = nullptr;
  const bf16 *w1 = nullptr;
  const int8_t *w2 = nullptr;
  float *ring = nullptr, *features = nullptr, *x = nullptr, *part = nullptr, *keys = nullptr, *query = nullptr;
  float *qr = nullptr, *oa = nullptr, *gate = nullptr, *weights = nullptr, *rope_cs = nullptr;
  bf16 *block = nullptr;
  int *ids = nullptr;
  int32_t *cand_tiles = nullptr;
  uint32_t *early_state = nullptr;
  int markov_prefilter_tiles = 0;
  int markov_beam_nodes = 0;
  int exp_lo = 0, exp_hi = 128;
  bool has_attn = true;
  bool has_shared = true;
  bool has_markov = true;
  ExpertScratch expert_sc{};
  void *scratch = nullptr;
  k::MhcShape shape;
  k::MhcScratch hc;
  k::MhcMix *mix = nullptr;
  // Exact shapes prevent padding a noncausal block with visible keys.
  using Graph = sx::command_graph<sx::graph_state::executable>;
  static constexpr int short_commit = depth_max + 1;
  static_assert(depth_max + short_commit <= batch);
  static uint64_t graph_key(int kind, bool stochastic, bool early_exit, int rows, int depth, int joined) {
    return (static_cast<uint64_t>(kind & 0x3) << 40) | (static_cast<uint64_t>(stochastic) << 39) |
           (static_cast<uint64_t>(early_exit) << 38) | (static_cast<uint64_t>(rows & 0xfff) << 24) |
           (static_cast<uint64_t>(depth & 0xff) << 16) | static_cast<uint64_t>(joined & 0xffff);
  }
  static int commit_bucket(int rows, int depth, int accepted) {
    if (accepted <= 0 || rows + accepted > batch) return 0;
    if (rows == depth && accepted <= short_commit) return accepted;
    constexpr int kBuckets[] = {4, 8, 12, 16, 24, 32, 48, 64, 96};
    const int room = batch - rows;
    for (int b : kBuckets) {
      if (b >= accepted) return b < room ? b : room;
    }
    return room;
  }
  std::unordered_map<uint64_t, Graph> graphs;
  mutable sycl::event last_event{};
  mutable bool has_event = false;
  mutable Head *pass2_head = nullptr;
  mutable std::array<const k::PairWire *, 8> pass2_wires{};
  mutable int pass2_slot = -1;
  mutable int pass2_end = 0;
  mutable int pass2_p1_depth = 0;
  mutable bool pass2_armed = false;
  Plan *plan = nullptr;
  Output *output = nullptr;
  k::DenseWeights lm;
  k::DenseWeights lm2;
  int lm_screen_tiles = 0;
  int lm_screen_max_rows = 0;
  void *lm_sel_scratch = nullptr;
  int32_t *ep2_tiles_dev = nullptr;
  float *ep2_vals_dev = nullptr;
  int32_t *ep2_tiles_ab = nullptr;
  float *ep2_vals_ab = nullptr;
  float *logits = nullptr;
  float *logits_shard = nullptr;
  float *logits_ab = nullptr;
  bf16 *embed_stage = nullptr;
  int32_t *embed_ids = nullptr;
  int shard_n = 0;
  k::PickWire pick;

  Card(Fabric &f, int i) : fab(f), c(i) {}
  ~Card() {
    graphs.clear();
    for (auto *p : allocations) fab.release(p);
  }
  template <class T> T *alloc(size_t count) {
    bytes += sizeof(T) * count;
    auto *p = static_cast<T *>(fab.alloc(c, sizeof(T) * count));
    allocations.push_back(p);
    return p;
  }

  void load_head(const Head &head, bool ep2_mode) {
    const Head::Card &target = head.card(c);
    const std::vector<k::DenseWeights> &shards = head.lm_;
    const bool head_has_screen = head.screen_.enabled && head.screen_.cards.size() == shards.size();
    if (ep2_mode) {
      // Reuse head.lm_[c] and head.screen_.cards[c].lm2 directly on all 8 cards (0 B duplicate lm_head or lm2 VRAM).
      lm = shards[static_cast<size_t>(c)];
      shard_n = lm.n;
      logits_shard = alloc<float>(size_t(max_rows) * size_t(shard_n));
      if (head_has_screen && head.screen_.parts == 1 && lm.valid() &&
          (lm.kind == k::DenseKind::i8 || lm.kind == k::DenseKind::bf16) &&
          k::dense_auto_ksplit(lm.n, lm.k) == 1) {
        const int t_ep2 = dspark_lm_screen_tiles(head.screen_.tiles_per_part, static_cast<int>(shards.size()),
                                                 markov_prefilter_tiles, true);
        const auto &src_lm2 = head.screen_.cards[static_cast<size_t>(c)].lm2;
        if (t_ep2 > 0 && src_lm2.valid() && src_lm2.kind == k::DenseKind::i2 &&
            src_lm2.n == lm.n && src_lm2.k == lm.k) {
          lm2 = src_lm2;
          lm_screen_tiles = t_ep2;
          lm_screen_max_rows = dspark_lm_screen_max_rows(lm.kind == k::DenseKind::bf16, true, max_rows);
          lm_sel_scratch = alloc<uint8_t>(k::head_select_scratch_bytes(shard_n));
          ep2_tiles_dev = alloc<int32_t>(size_t(max_rows) * size_t(lm_screen_tiles));
          ep2_vals_dev = alloc<float>(size_t(max_rows) * size_t(lm_screen_tiles) * 16u);
        }
      }
      if (has_markov) {
        pick = target.wire;
        pick.winning_keys = nullptr;
        pick.step = alloc<int32_t>(1);
        fab.compute(c).memset(pick.step, 0, sizeof(int32_t)).wait_and_throw();
        logits = alloc<float>(size_t(max_rows) * size_t(2 * shard_n));
        if (lm2.valid()) {
          if (!cand_tiles) cand_tiles = alloc<int32_t>(size_t(max_rows) * markov_prefilter_max);
          ep2_tiles_ab = alloc<int32_t>(2u * size_t(max_rows) * size_t(lm_screen_tiles));
          ep2_vals_ab = alloc<float>(2u * size_t(max_rows) * size_t(lm_screen_tiles) * 16u);
        } else {
          logits_ab = alloc<float>(2u * size_t(max_rows) * size_t(shard_n));
        }
      }
      return;
    }
    // The target may pick on eight cards after only four cards drafted.
    // Keep draft parity independent, sharing the drained mailbox regions.
    pick = target.wire;
    pick.winning_keys = nullptr;
    pick.step = alloc<int32_t>(1);
    auto &q = fab.compute(c);
    q.memset(pick.step, 0, sizeof(int32_t)).wait_and_throw();
    if (head.stage1_host_embed()) {
      embed_stage = alloc<bf16>(size_t(max_rows) * H);
      embed_ids = alloc<int32_t>(max_rows);
      std::array<int32_t, max_rows> id_seq{};
      for (int i = 0; i < max_rows; ++i) id_seq[static_cast<size_t>(i)] = i;
      q.memcpy(embed_ids, id_seq.data(), sizeof(id_seq)).wait_and_throw();
    }
    if (shards.size() == tp) {
      lm = shards[c];
      // Dedicated 3.9 MiB logits buffer keeps PP2 B=1 async pre-draft 100% isolated from target.logits.
      logits = alloc<float>(size_t(max_rows) * size_t(lm.n));
      if (head_has_screen && lm.valid() && (lm.kind == k::DenseKind::i8 || lm.kind == k::DenseKind::bf16) &&
          k::dense_auto_ksplit(lm.n, lm.k) == 1) {
        const int k_tiles = dspark_lm_screen_tiles(head.screen_.tiles_per_part, tp, markov_prefilter_tiles, false);
        const auto &src_lm2 = head.screen_.cards[static_cast<size_t>(c)].lm2;
        if (k_tiles > 0 && src_lm2.valid() && src_lm2.kind == k::DenseKind::i2 &&
            src_lm2.n == lm.n && src_lm2.k == lm.k) {
          lm2 = src_lm2;
          lm_screen_tiles = k_tiles;
          lm_screen_max_rows = dspark_lm_screen_max_rows(lm.kind == k::DenseKind::bf16, false, max_rows);
          if (!cand_tiles) cand_tiles = alloc<int32_t>(size_t(max_rows) * markov_prefilter_max);
        }
      }
      return;
    }

    // Merge adjacent TP8 shards in packed [128-K group][vocab tile] order
    // once at load. A host staging buffer avoids requiring cross-socket P2P.
    const int first = (c % tp) * 2;
    lm = shards[first];
    const size_t stride = lm.n * 128 * (lm.kind == k::DenseKind::bf16 ? 2 : 1);
    const size_t bytes = stride * (H / 128);
    auto *packed = alloc<uint8_t>(2 * bytes);
    auto *scale = lm.kind == k::DenseKind::i8 ? alloc<float>(2 * lm.n) : nullptr;
    std::vector<uint8_t> buffer(bytes);
    for (int i = 0; i < 2; ++i) {
      const auto &src = shards[first + i];
      auto &from = fab.compute(first + i);
      from.memcpy(buffer.data(), src.w, bytes).wait_and_throw();
      for (int g = 0; g < H / 128; ++g)
        q.memcpy(packed + (2 * g + i) * stride, buffer.data() + g * stride, stride);
      q.wait_and_throw();
      if (scale) {
        from.memcpy(buffer.data(), src.scale, lm.n * sizeof(float)).wait_and_throw();
        q.memcpy(scale + i * lm.n, buffer.data(), lm.n * sizeof(float)).wait_and_throw();
      }
    }
    lm.w = packed;
    lm.scale = scale;
    lm.n *= 2;
    logits = alloc<float>(max_rows * lm.n);

    // Merge adjacent TP8 2-bit lm2 screen shards (44.38 MiB/card on Socket 1 only) for 2.5x-4x faster DSpark LM head.
    if (head_has_screen && lm.valid() && (lm.kind == k::DenseKind::i8 || lm.kind == k::DenseKind::bf16) &&
        k::dense_auto_ksplit(lm.n, lm.k) == 1) {
      const int k_tiles = dspark_lm_screen_tiles(head.screen_.tiles_per_part, static_cast<int>(shards.size()),
                                                 markov_prefilter_tiles, false);
      const auto &s0 = head.screen_.cards[static_cast<size_t>(first)].lm2;
      const auto &s1 = head.screen_.cards[static_cast<size_t>(first + 1)].lm2;
      if (k_tiles > 0 && s0.valid() && s1.valid() && s0.kind == k::DenseKind::i2 && s1.kind == k::DenseKind::i2 &&
          s0.n * 2 == lm.n && s1.n == s0.n && s0.k == H && s1.k == H) {
        const size_t n0 = static_cast<size_t>(s0.n);
        const size_t k_groups = static_cast<size_t>(H / 128);
        const size_t code_group = n0 * 32u;  // (n0 / 16) tiles * 512 B
        const size_t code_bytes = code_group * k_groups;
        const size_t scale_group = n0 * sizeof(float);
        const size_t scale_bytes = scale_group * k_groups;
        auto *packed_codes = alloc<uint8_t>(2u * code_bytes);
        auto *packed_scales = alloc<float>(2u * k_groups * n0);
        std::vector<uint8_t> cbuf(code_bytes);
        std::vector<uint8_t> sbuf(scale_bytes);
        for (int i = 0; i < 2; ++i) {
          const auto &src = head.screen_.cards[static_cast<size_t>(first + i)].lm2;
          auto &from = fab.compute(first + i);
          from.memcpy(cbuf.data(), src.w, code_bytes).wait_and_throw();
          for (size_t g = 0; g < k_groups; ++g)
            q.memcpy(packed_codes + (2u * g + static_cast<size_t>(i)) * code_group,
                     cbuf.data() + g * code_group, code_group);
          from.memcpy(sbuf.data(), src.scale, scale_bytes).wait_and_throw();
          for (size_t g = 0; g < k_groups; ++g)
            q.memcpy(packed_scales + (2u * g + static_cast<size_t>(i)) * n0,
                     sbuf.data() + g * scale_group, scale_group);
          q.wait_and_throw();
        }
        lm2.w = packed_codes;
        lm2.scale = packed_scales;
        lm2.kind = k::DenseKind::i2;
        lm2.n = lm.n;
        lm2.k = H;
        lm_screen_tiles = k_tiles;
        lm_screen_max_rows = dspark_lm_screen_max_rows(lm.kind == k::DenseKind::bf16, false, max_rows);
        if (!cand_tiles) cand_tiles = alloc<int32_t>(size_t(max_rows) * markov_prefilter_max);
      }
    }
  }

  void load(const File &file, int slots, int e_lo, int e_hi, bool load_attn, bool load_shared, bool load_markov) {
    exp_lo = e_lo;
    exp_hi = e_hi;
    has_attn = load_attn;
    has_shared = load_shared;
    has_markov = load_markov;
    const int n_exp = exp_hi - exp_lo;
    auto &q = fab.compute(c);
    std::vector<uint8_t> buffer;
    auto matrix = [&](const std::string &name, Split split) {
      const Shard shard{file.tensors.at(name + ".weight"), c % tp, split, tp};
      buffer.resize(shard.bytes());
      shard.pack(buffer.data(), true);
      if (shard.src.type == 8) pack_q8_tiles(buffer, shard.rows(), shard.cols());
      else if (shard.src.type == 39) pack_mxfp4_tiles(buffer, shard.rows(), shard.cols());
      auto *dst = alloc<uint8_t>(buffer.size());
      q.memcpy(dst, buffer.data(), buffer.size()).wait_and_throw();
      return dst;
    };
    auto fp32 = [&](const std::string &name) {
      const auto &t = file.tensors.at(name);
      auto *dst = alloc<float>(t.rows * t.cols);
      q.memcpy(dst, t.data, t.rows * t.cols * sizeof(float)).wait_and_throw();
      return dst;
    };
    if (has_attn) fc = matrix("fc", Split::taps);
    if (has_markov) {
      w1 = reinterpret_cast<const bf16 *>(matrix("markov_w1", Split::replicate));
      const Shard shard{file.tensors.at("markov_w2.weight"), c % tp, Split::rows, tp};
      buffer.resize(shard.bytes());
      shard.pack(buffer.data(), true);
      std::vector<int8_t> w2_i8;
      std::vector<float> scale;
      quantize_pack_markov_w2(reinterpret_cast<const uint16_t *>(buffer.data()), shard.rows(), w2_i8, scale);
      auto *dst_w = alloc<int8_t>(w2_i8.size());
      auto *dst_s = alloc<float>(scale.size());
      q.memcpy(dst_w, w2_i8.data(), w2_i8.size()).wait_and_throw();
      q.memcpy(dst_s, scale.data(), scale.size() * sizeof(float)).wait_and_throw();
      w2 = dst_w;
      w2_scale = dst_s;
      const int topk_env = util::env_int_or("XEN_DSPARK_MARKOV_TOPK", 0);
      markov_prefilter_tiles = markov_prefilter_tiles_from_env(topk_env);
      const int beam_env = util::env_int_or("XEN_DSPARK_BEAM_TREE", 0);
      if (beam_env == 1) markov_beam_nodes = markov_tree_max_nodes;
      else if (beam_env > 1) markov_beam_nodes = std::clamp(beam_env, 2, markov_tree_max_nodes);
      conf_proj = fp32("conf_proj.weight");
    }
    if (has_attn) enc_norm = fp32("enc.output_norm.weight");
    output_norm = fp32("output_norm.weight");
    for (int l = 0; l < 3; ++l) {
      auto &L = layer[l];
      const auto p = "blk." + std::to_string(l) + ".";
      auto mixer = [&](const std::string &stage) {
        const auto prefix = p + "hc_" + stage;
        const auto *src = reinterpret_cast<const float *>(file.tensors.at(prefix + "_fn.weight").data);
        const std::vector<bf16> fn(src, src + 24 * 4 * H);
        auto *dst = alloc<bf16>(fn.size());
        q.memcpy(dst, fn.data(), fn.size() * sizeof(bf16)).wait_and_throw();
        return Mixer{{dst, fp32(prefix + "_base.weight"), fp32(prefix + "_scale.weight")}, fp32(p + stage + "_norm.weight")};
      };
      L.attn = mixer("attn");
      L.ffn = mixer("ffn");
      if (has_attn) {
        L.qa = matrix(p + "attn_q_a", Split::replicate);
        L.qb = matrix(p + "attn_q_b", Split::rows);
        L.kv = matrix(p + "attn_kv", Split::replicate);
        L.oa = matrix(p + "attn_output_a", Split::rows);
        L.ob = matrix(p + "attn_output_b", Split::columns);
        L.sinks = fp32(p + "attn_sinks.weight") + (c % tp) * heads;
        L.q_norm = fp32(p + "attn_q_a_norm.weight");
        L.kv_norm = fp32(p + "attn_kv_a_norm.weight");
      } else {
        L.qa = L.qb = L.kv = L.oa = L.ob = nullptr;
        L.sinks = L.q_norm = L.kv_norm = nullptr;
      }
      L.router = fp32(p + "ffn_gate_inp.weight");
      L.bias = fp32(p + "exp_probs_b.bias");
      {
        const Shard sg{file.tensors.at(p + "ffn_gate_exps.weight"), c % tp, Split::experts, tp};
        const Shard su{file.tensors.at(p + "ffn_up_exps.weight"), c % tp, Split::experts, tp};
        std::vector<uint8_t> gbuf(sg.bytes()), ubuf(su.bytes());
        sg.pack(gbuf.data(), true);
        su.pack(ubuf.data(), true);
        const size_t exp_gu_row_bytes = static_cast<size_t>(neurons) * static_cast<size_t>(H / 32) * 17u;
        const size_t exp_gu_packed = static_cast<size_t>(neurons / 8) * static_cast<size_t>(H / 64) * mxfp4_dpas_block_bytes;
        buffer.resize(static_cast<size_t>(n_exp) * exp_gu_packed);
        pack_mxfp4_gate_up_tiles(gbuf.data() + static_cast<size_t>(exp_lo) * exp_gu_row_bytes,
                                 ubuf.data() + static_cast<size_t>(exp_lo) * exp_gu_row_bytes,
                                 n_exp, neurons, H, buffer.data());
        auto *dst = alloc<uint8_t>(buffer.size());
        q.memcpy(dst, buffer.data(), buffer.size()).wait_and_throw();
        L.gate_up = dst;
      }
      {
        const Shard sd{file.tensors.at(p + "ffn_down_exps.weight"), c % tp, Split::columns, tp};
        std::vector<uint8_t> full_down(sd.bytes());
        sd.pack(full_down.data(), true);
        const size_t exp_down_bytes = static_cast<size_t>(H) * static_cast<size_t>(neurons / 32) * 17u;
        buffer.assign(full_down.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(exp_lo) * exp_down_bytes),
                      full_down.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(exp_hi) * exp_down_bytes));
        pack_mxfp4_tiles(buffer, n_exp * H, neurons);
        auto *dst = alloc<uint8_t>(buffer.size());
        q.memcpy(dst, buffer.data(), buffer.size()).wait_and_throw();
        L.down = dst;
      }
      if (has_shared) {
        L.shared_gate = matrix(p + "ffn_gate_shexp", Split::rows);
        L.shared_up = matrix(p + "ffn_up_shexp", Split::rows);
        L.shared_down = matrix(p + "ffn_down_shexp", Split::columns);
      } else {
        L.shared_gate = nullptr;
        L.shared_up = nullptr;
        L.shared_down = nullptr;
      }
      L.cache = has_attn ? alloc<float>(slots * window * D) : nullptr;
    }
    shape.hidden = H;
    shape.norm_eps = 1e-20f;
    shape.lag_pre = true;
    shape.rows_cap = max_rows;
    hc.part = alloc<float>(k::mhc_part_floats(shape));
    hc.count = alloc<uint32_t>(k::mhc_count_words(shape));
    q.memset(hc.count, 0, k::mhc_count_words(shape) * sizeof(uint32_t)).wait_and_throw();
    mix = alloc<k::MhcMix>(max_rows);
    part = alloc<float>(batch * H);
    block = alloc<bf16>(batch * H);
    if (has_attn) {
      ring = alloc<float>(slots * DSpark::feature_rows * feature_width);
      features = alloc<float>(batch * feature_width);
      x = alloc<float>(batch * H);
      keys = alloc<float>(batch * D);
      query = alloc<float>(max_rows * heads * D);
      qr = alloc<float>(max_rows * rank_q);
      oa = alloc<float>(max_rows * groups * rank_o);
      rope_cs = alloc<float>((max_rows + batch) * 64);
    }
    gate = has_shared ? alloc<float>(max_rows * neurons) : nullptr;
    ids = alloc<int>(max_rows * 3);
    weights = alloc<float>(max_rows * 3);
    constexpr int max_pairs = max_rows * 3;
    expert_sc.h = alloc<float>(max_pairs * neurons);
    expert_sc.down = alloc<float>(max_pairs * H);
    expert_sc.rows = alloc<int32_t>(max_pairs);
    expert_sc.slots = alloc<int32_t>(max_pairs);
    expert_sc.blocks = alloc<int32_t>(max_pairs * 4);
    expert_sc.count = alloc<int32_t>(16);
    if (has_markov) {
      cand_tiles = markov_prefilter_tiles ? alloc<int32_t>(max_rows * markov_prefilter_max) : nullptr;
      early_state = alloc<uint32_t>(k::kSegs16);
      q.memset(early_state, 0, k::kSegs16 * sizeof(uint32_t)).wait_and_throw();
      scratch = alloc<uint8_t>(markov_scratch_bytes);
      output = alloc<Output>(1);
      q.memset(output, 0, sizeof(Output)).wait_and_throw();
    }
    plan = alloc<Plan>(1);
  }

  // A TP4 launch asks for bf16 partials in its sums. The verifier decides every token, so a draft needs no fp32
  // operands, and the link between two cards (about 7 GB/s) is most of a sum's time. Only the copy-engine sums take
  // them (hop3::kQuadCeMinRows rows and more): fewer rows keep the fp32 shader sum. So do the commits of a new prompt
  // above 64 rows.
  static k::PairWire draft_wire(const k::PairWire &wire, int rows) {
    k::PairWire w = wire;
    w.bf16 = wire.bf16 && rows >= 12 && rows <= 64;
    return w;
  }

  void encode(const k::PairWire *wire, int first, int n, int parity) {
    auto &q = fab.compute(c);
    gather_features(q, n, plan->accepted + first, ring, features);
    q8(q, fc, features, part, n, H, feature_width);
    const k::PairWire sum = draft_wire(*wire, n);
    k::pair_reduce(q, n, H, part, &sum, parity, block);
    norm(q, n, H, block, enc_norm, x);
  }

  void commit(const k::PairWire *wire, int first, int n, int parity) {
    auto &q = fab.compute(c);
    encode(wire, first, n, parity);
    rope_table(q, 0, nullptr, n, plan->accepted + first, rope_cs);
    for (const auto &L : layer) {
      q8(q, L.kv, x, keys, n, D, H);
      store_keys(q, 0, nullptr, n, plan->accepted + first, keys, L.kv_norm, L.cache, rope_cs);
    }
  }

  void forward(const Head::Card &target, const bf16 *embedding,
               const k::PairWire *wire, int n, int depth, int accepted,
               bool stochastic = false, bool early_exit = false,
               const bf16 *host_embed_stage = nullptr) {
    auto &q = fab.compute(c);
    const auto *pos = plan->draft;
    if (accepted) encode(wire, 0, accepted, 1);
    rope_table(q, n, pos, accepted, plan->accepted, rope_cs, &plan->rope_offset);
    if (embed_stage && embed_ids && host_embed_stage) {
      q.memcpy(embed_stage, host_embed_stage, size_t(n) * H * sizeof(bf16));
      k::embed_gather(q, embed_stage, embed_ids, n, H, 4, target.res);
    } else {
      k::embed_gather(q, embedding, plan->tokens, n, H, 4, target.res);
    }
    const k::PairWire sum = draft_wire(*wire, n);
    // The sum of the block before and the mixer in front of the next one, in one launch where the wire can.
    auto sum_pre = [&](int parity, const Mixer &m) {
      k::pair_reduce_mhc_post_pre(q, n, H, part, sum, parity, block, shape, target.res, m.weights, hc, m.norm,
                                  target.out, mix, mix);
    };
    bool first = true;
    for (const auto &L : layer) {
      if (first) k::mhc_pre(q, shape, n, target.res, L.attn.weights, hc, L.attn.norm, target.out, mix);
      else sum_pre(1, L.attn);
      first = false;
      q8(q, L.kv, target.out, keys, n, D, H, 1, x, accepted);
      store_keys(q, n, pos, accepted, plan->accepted, keys, L.kv_norm, L.cache, rope_cs);
      q8(q, L.qa, target.out, qr, n, rank_q, H);
      norm(q, n, rank_q, qr, L.q_norm, qr);
      q8(q, L.qb, qr, query, n, heads * D, rank_q);
      attention(q, n, heads, depth, pos, query, L.cache, keys, L.sinks, rope_cs);
      q8(q, L.oa, query, oa, n, rank_o, heads / groups * D, groups);
      q8(q, L.ob, oa, part, n, H, groups * rank_o);

      sum_pre(0, L.ffn);
      route(q, n, target.out, L.router, L.bias, ids, weights);
      shared_gate_up(q, L.shared_gate, L.shared_up, target.out, gate, n, neurons);
      experts<tp>(q, L.gate_up, L.down, target.out, ids, weights, expert_sc, part, n, L.shared_down, gate);
    }
    k::pair_reduce(q, n, H, part, &sum, 1, block);
    k::mhc_post(q, shape, n, target.res, block, mix);
    k::mhc_collapse(q, shape, n, target.res, mix, output_norm, target.out);
    int active_pf_tiles = markov_prefilter_tiles;
    bool prefiltered_ready = false;
    if (lm2.valid() && cand_tiles && lm_screen_tiles > 0 && n <= lm_screen_max_rows) {
      k::dense_gemm(q, n, target.out, lm2, logits);
      markov_detail::prefilter(q, n, logits, lm_screen_tiles, cand_tiles);
      k::dense_gemm_tiles(q, n, target.out, lm, logits, cand_tiles, lm_screen_tiles);
      active_pf_tiles = lm_screen_tiles;
      prefiltered_ready = true;
    } else {
      k::dense_gemm(q, n, target.out, lm, logits);
    }
    if (n == depth && markov_beam_nodes > 0 && (active_pf_tiles == 0 || cand_tiles)) {
      markov_beam(q, c % tp, depth, plan->tokens, w1, w2, w2_scale, logits, pick, output->ids, scratch,
                  target.res, mix, conf_proj, output->confidence, output->alternate, cand_tiles,
                  active_pf_tiles, &output->beam_state, nullptr, markov_beam_nodes,
                  stochastic, &plan->sample, output->margin, prefiltered_ready);
    } else {
      markov(q, c % tp, n, depth, plan->tokens, w1, w2, w2_scale, logits, pick, output->ids, scratch,
             target.res, mix, conf_proj, output->confidence, output->alternate, cand_tiles,
             active_pf_tiles, stochastic, plan->slot_sample, output->margin,
             early_exit ? early_state : nullptr, prefiltered_ready);
    }
  }
  void forward_trunk_ep2(const Head::Card &target, const bf16 *embedding,
                         const k::PairWire *local_wire, const k::PairWire *oct_wire,
                         int n, int depth, int accepted, bool screened_ep2) {
    auto &q = fab.compute(c);
    const auto *pos = plan->draft;
    if (has_attn && accepted) encode(local_wire, 0, accepted, 1);
    if (has_attn) rope_table(q, n, pos, accepted, plan->accepted, rope_cs);
    k::embed_gather(q, embedding, plan->tokens, n, H, 4, target.res);
    bool first = true;
    auto pre = [&](const Mixer &m) {
      if (first) k::mhc_pre(q, shape, n, target.res, m.weights, hc, m.norm, target.out, mix);
      else k::mhc_post_pre(q, shape, n, target.res, block, m.weights, hc, m.norm, target.out, mix, mix);
      first = false;
    };
    for (const auto &L : layer) {
      pre(L.attn);
      if (has_attn) {
        q8(q, L.kv, target.out, keys, n, D, H, 1, x, accepted);
        store_keys(q, n, pos, accepted, plan->accepted, keys, L.kv_norm, L.cache, rope_cs);
        q8(q, L.qa, target.out, qr, n, rank_q, H);
        norm(q, n, rank_q, qr, L.q_norm, qr);
        q8(q, L.qb, qr, query, n, heads * D, rank_q);
        attention(q, n, heads, depth, pos, query, L.cache, keys, L.sinks, rope_cs);
        q8(q, L.oa, query, oa, n, rank_o, heads / groups * D, groups);
        q8(q, L.ob, oa, part, n, H, groups * rank_o);
      } else {
        q.memset(part, 0, size_t(n) * H * sizeof(float));
      }
      // Strict 0/1 alternating oct_wire across Attn (0) and FFN (1) eliminates cross-socket oct.dma parity races.
      k::pair_reduce(q, n, H, part, oct_wire, 0, block);

      pre(L.ffn);
      route(q, n, target.out, L.router, L.bias, ids, weights);
      if (has_shared) shared_gate_up(q, L.shared_gate, L.shared_up, target.out, gate, n, neurons);
      ep2_experts(q, exp_lo, exp_hi, L.gate_up, L.down, target.out, ids, weights, expert_sc, part, n,
                  L.shared_down, gate);
      k::pair_reduce(q, n, H, part, oct_wire, 1, block);
    }
    k::mhc_post(q, shape, n, target.res, block, mix);
    k::mhc_collapse(q, shape, n, target.res, mix, output_norm, target.out);
    if (screened_ep2 && lm2.valid() && lm_sel_scratch && ep2_tiles_dev && ep2_vals_dev && lm_screen_tiles > 0) {
      k::dense_gemm(q, n, target.out, lm2, logits_shard);
      k::head_select_tiles(q, logits_shard, shard_n, n, shard_n, lm_screen_tiles, lm_sel_scratch, ep2_tiles_dev);
      k::dense_gemm_tiles(q, n, target.out, lm, logits_shard, ep2_tiles_dev, lm_screen_tiles);
      ep2_pack_screened(q, n, shard_n, lm_screen_tiles, logits_shard, ep2_tiles_dev, ep2_vals_dev);
    } else {
      k::dense_gemm(q, n, target.out, lm, logits_shard);
    }
  }

  void forward_markov_ep2(const Head::Card &target, int n, int depth, bool stochastic, bool early_exit,
                          bool screened_ep2) {
    auto &q = fab.compute(c);
    int active_pf_tiles = markov_prefilter_tiles;
    bool prefiltered_ready = false;
    if (screened_ep2 && cand_tiles && ep2_tiles_ab && ep2_vals_ab && lm_screen_tiles > 0) {
      ep2_scatter_screened(q, n, shard_n, lm_screen_tiles, ep2_tiles_ab, ep2_vals_ab, cand_tiles, logits);
      active_pf_tiles = 2 * lm_screen_tiles;
      prefiltered_ready = true;
    } else {
      ep2_interleave_logits(q, n, shard_n, logits_ab, logits);
    }
    if (n == depth && markov_beam_nodes > 0 && (active_pf_tiles == 0 || cand_tiles)) {
      markov_beam(q, c % tp, depth, plan->tokens, w1, w2, w2_scale, logits, pick, output->ids, scratch,
                  target.res, mix, conf_proj, output->confidence, output->alternate, cand_tiles,
                  active_pf_tiles, &output->beam_state, nullptr, markov_beam_nodes,
                  stochastic, &plan->sample, output->margin, prefiltered_ready);
    } else {
      markov(q, c % tp, n, depth, plan->tokens, w1, w2, w2_scale, logits, pick, output->ids, scratch,
             target.res, mix, conf_proj, output->confidence, output->alternate, cand_tiles,
             active_pf_tiles, stochastic, plan->slot_sample, output->margin,
             early_exit ? early_state : nullptr, prefiltered_ready);
    }
  }
};

int DSparkGpu::group(int slot) const { return ep2_ ? 1 : draft_socket(fab_.size() == 8, slot); }

void DSparkGpu::accept_leaf(int slot, int from, int to) {
  if (from == to) return;
  const int c0 = ep2_ ? 0 : group(slot) * tp;
  const int c1 = c0 + tp;
  for (int c = c0; c < c1; ++c) {
    auto *ring = cards_[c]->ring;
    fab_.compute(c).memcpy(ring + Position{slot, to}.feature() * feature_width,
                           ring + Position{slot, from}.feature() * feature_width, feature_width * sizeof(float));
  }
}

DSparkGpu::DSparkGpu(Fabric &fab, Head &head, const std::string &path, bool graphs, int slots)
    : fab_(fab), ep2_(fab.size() == 8 && slots > 1), graphs_(graphs) {
  static_assert(offsetof(Output, errors) % 64 == 0);
  static_assert(sizeof(Output::errors[0]) % 64 == 0);
  const File file(path);
  if (ep2_) {
    // EP2 x TP4 across all 8 cards reusing head.lm_[c] and head.screen_.cards[c].lm2: eliminates duplicate TP4
    // replica, duplicate attn/ring on S1, and duplicate lm_head, reclaiming >= +1.13 to +1.28 GiB/card across all 8 cards.
    ep2_screen_ = true;
    for (int c = 0; c < 8; ++c) {
      const bool s1 = c >= tp;
      const int e_lo = s1 ? ep2_split_expert : 0;
      const int e_hi = s1 ? 128 : ep2_split_expert;
      cards_[c] = std::make_unique<Card>(fab, c);
      cards_[c]->load(file, slots, e_lo, e_hi, !s1, !s1, s1);
      cards_[c]->load_head(head, true);
      ep2_screen_ &= cards_[c]->lm2.valid();
    }
    for (int c = 0; c < 8; ++c) {
      if (ep2_screen_) {
        const size_t tile_n = size_t(max_rows) * size_t(cards_[c]->lm_screen_tiles);
        ep2_tiles_host_[static_cast<size_t>(c)] =
            static_cast<int32_t *>(fab.alloc_host(std::max<size_t>(tile_n * sizeof(int32_t), 4096)));
        ep2_vals_host_[static_cast<size_t>(c)] =
            static_cast<float *>(fab.alloc_host(std::max<size_t>(tile_n * 16u * sizeof(float), 4096)));
      } else {
        ep2_logits_host_[static_cast<size_t>(c)] =
            static_cast<float *>(fab.alloc_host(size_t(max_rows) * size_t(cards_[c]->shard_n) * sizeof(float)));
      }
    }
    plan_[1] = static_cast<Plan *>(fab.alloc_host(sizeof(Plan)));
    output_[0] = static_cast<Output *>(fab.alloc_host(sizeof(Output)));
    output_[1] = static_cast<Output *>(fab.alloc_host(sizeof(Output)));
    std::memset(plan_[1], 0, sizeof(Plan));
    std::memset(output_[0], 0, sizeof(Output));
    std::memset(output_[1], 0, sizeof(Output));
    std::fprintf(stderr,
                 "DSpark: 1 EP2xTP4 group (8 cards, shared head.lm_, lm2 screen %s%s), %d slots, %.3f / %.3f GiB per card (S0/S1) including cache and scratch\n",
                 ep2_screen_ ? "on " : "off",
                 ep2_screen_ ? ("(" + std::to_string(2 * cards_[0]->lm_screen_tiles) + " tiles/TP4)").c_str() : "",
                 slots, cards_[0]->bytes / 1073741824., cards_[tp]->bytes / 1073741824.);
    return;
  }
  // Single TP4 group on Socket 1 (TP8 B=1) or Stage 1 (PP2).
  const int start = slots == 1 ? group(0) : 0;
  for (int socket = start; socket < int(fab.size()) / tp; ++socket) {
    for (int c = socket * tp; c < (socket + 1) * tp; ++c) {
      cards_[c] = std::make_unique<Card>(fab, c);
      cards_[c]->load(file, slots, 0, 128, true, true, true);
      cards_[c]->load_head(head, false);
    }
    plan_[socket] = static_cast<Plan *>(fab.alloc_host(sizeof(Plan)));
    output_[socket] = static_cast<Output *>(fab.alloc_host(sizeof(Output)));
    std::memset(plan_[socket], 0, sizeof(Plan));
    std::memset(output_[socket], 0, sizeof(Output));
  }
  const auto &c0 = *cards_[start * tp];
  std::fprintf(stderr,
               "DSpark: %zu TP4 group(s), %d slots, lm2 screen %s%s%s, %.3f GiB per active card including cache and scratch\n",
               fab.size() / tp - start, slots, c0.lm2.valid() ? "on " : "off",
               c0.lm2.valid()
                   ? ("(" + std::to_string(c0.lm_screen_tiles) + " tiles, R<=" + std::to_string(c0.lm_screen_max_rows) + ")").c_str()
                   : "",
               c0.embed_stage ? ", host-staged embed" : "",
               c0.bytes / 1073741824.);
}

DSparkGpu::~DSparkGpu() {
  for (auto &card : cards_) card.reset();
  for (auto *p : plan_) if (p) fab_.release(p);
  for (auto *p : output_) if (p) fab_.release(p);
  for (auto *p : ep2_logits_host_) if (p) fab_.release(p);
  for (auto *p : ep2_tiles_host_) if (p) fab_.release(p);
  for (auto *p : ep2_vals_host_) if (p) fab_.release(p);
}

void DSparkGpu::capture(int card, int tap, int rows, int pos, const int32_t *seg, const bf16 *res, int seg_rows) {
  if (!cards_[card] || !cards_[card]->ring) return;
  const bool split = !ep2_ && fab_.size() == 8;
  const bool filter_sock = !ep2_;
  auto *dst = cards_[card]->ring;
  const int prompt = prompt_slot_;
  fab_.compute(card).parallel_for(sycl::range<1>(rows * channels), [=](sycl::id<1> id) {
    const int r = id[0] / channels, j = id[0] % channels;
    Position p{prompt, pos + r};
    if (seg) {
      const int s = seg_rows ? r / seg_rows : 0;
      const auto *record = seg + s * k::kSegRec;
      p = {record[k::kSegSlot], record[k::kSegPos] + r - s * seg_rows};
    }
    if (p.slot < 0) return;  // masked tail row: never mutate feature ring
    if (filter_sock && draft_socket(split, p.slot) != card / tp) return;
    const auto *x = res + r * 4 * H + (card % tp) * channels + j;
    float sum = 0;
    for (int s = 0; s < 4; ++s) sum += float(x[s * H]);
    dst[p.feature() * feature_width + tap * channels + j] = sum * 0.25f;
  });
}

bool DSparkGpu::submit(Head &head, const std::array<const k::PairWire *, 8> &wires, const int64_t *positions,
                       const int *slots, const int32_t *anchors, int count, int depth) {
  if (ep2_) {
    ep2_staged_.clear();
    const auto &slot_params = spark::active_slot_sample_params();
    const int sub_cap = std::max(1, max_rows / std::max(1, depth));
    bool recorded = false;
    for (int i0 = 0; i0 < count; i0 += sub_cap) {
      const int sub_n = std::min(sub_cap, count - i0);
      auto *plan = plan_[1];
      plan->sample = {};
      plan->active_slots = 0;
      plan->rope_offset = 0;
      if (cards_[0]) cards_[0]->pass2_armed = false;
      if (cards_[tp]) cards_[tp]->pass2_armed = false;
      int rows = 0, accepted = 0;
      for (int k_i = 0; k_i < sub_n; ++k_i) {
        const int slot = slots[i0 + k_i], end = static_cast<int>(positions[slot]);
        if (end < end_[slot] || end + depth > 1048576) throw std::invalid_argument("DSpark: invalid committed position");
        const MarkovSampleParams sp =
            (slot >= 0 && slot < spark::markov_max_slots) ? slot_params[static_cast<size_t>(slot)] : MarkovSampleParams{};
        if (k_i < k::kSegs16) plan->slot_sample[k_i] = sp;
        if (k_i == 0) plan->sample = sp;
        plan->active_slots = std::min(k_i + 1, k::kSegs16);
        for (int p = std::max(end_[slot], end - window); p < end; ++p)
          plan->accepted[accepted++] = {slot, p};
        for (int j = 0; j < depth; ++j) {
          plan->tokens[rows] = j ? DSpark::mask : anchors[i0 + k_i];
          plan->draft[rows++] = {slot, end + j};
        }
      }
      recorded |= launch_ep2(head, wires, rows, depth, accepted);
      for (int k_i = 0; k_i < sub_n; ++k_i) end_[slots[i0 + k_i]] = static_cast<int>(positions[slots[i0 + k_i]]);
      if (i0 + sub_n < count) {
        std::vector<DraftRow> part_out(static_cast<size_t>(sub_n));
        if (!collect_ep2(part_out.data(), sub_n, depth)) {
          ep2_staged_.clear();
          return recorded;
        }
        ep2_staged_.insert(ep2_staged_.end(), std::make_move_iterator(part_out.begin()),
                           std::make_move_iterator(part_out.end()));
      }
    }
    return recorded;
  }
  int rows[2]{}, accepted[2]{}, sock_slots[2]{};
  const auto &slot_params = spark::active_slot_sample_params();
  for (int socket = 0; socket < 2; ++socket) {
    if (cards_[socket * tp]) cards_[socket * tp]->pass2_armed = false;
    if (!plan_[socket]) continue;
    plan_[socket]->sample = {};
    plan_[socket]->active_slots = 0;
    plan_[socket]->rope_offset = 0;
  }
  for (int i = 0; i < count; ++i) {
    const int slot = slots[i], end = static_cast<int>(positions[slot]);
    if (end < end_[slot] || end + depth > 1048576) throw std::invalid_argument("DSpark: invalid committed position");
    const int socket = group(slot);
    auto *plan = plan_[socket];
    const int s_idx = sock_slots[socket]++;
    const MarkovSampleParams sp =
        (slot >= 0 && slot < spark::markov_max_slots) ? slot_params[static_cast<size_t>(slot)] : MarkovSampleParams{};
    if (s_idx < k::kSegs16) plan->slot_sample[s_idx] = sp;
    if (s_idx == 0) plan->sample = sp;
    plan->active_slots = std::min(sock_slots[socket], k::kSegs16);
    for (int p = std::max(end_[slot], end - window); p < end; ++p)
      plan->accepted[accepted[socket]++] = {slot, p};
    for (int j = 0; j < depth; ++j) {
      plan->tokens[rows[socket]] = j ? DSpark::mask : anchors[i];
      plan->draft[rows[socket]++] = {slot, end + j};
    }
  }

  bool recorded = false;
  for (int socket = 0; socket < 2; ++socket) {
    if (!rows[socket]) continue;
    recorded |= launch(head, wires, socket, rows[socket], depth, accepted[socket]);
    if (count == 1 && rows[socket] == depth && depth == depth_max && cards_[socket * tp] &&
        cards_[socket * tp]->markov_beam_nodes >= depth_max + 2 && plan_[socket]->sample.inv_temp == 0.f &&
        plan_[socket]->sample.pass2_depth > 0) {
      auto &c0 = *cards_[socket * tp];
      c0.pass2_head = &head;
      c0.pass2_wires = wires;
      c0.pass2_slot = slots[0];
      c0.pass2_end = static_cast<int>(positions[slots[0]]);
      c0.pass2_p1_depth = depth;
      c0.pass2_armed = true;
    }
  }
  for (int i = 0; i < count; ++i) end_[slots[i]] = static_cast<int>(positions[slots[i]]);
  return recorded;
}

bool DSparkGpu::launch_ep2(Head &head, const std::array<const k::PairWire *, 8> &wires,
                           int rows, int depth, int accepted) {
  auto *plan = plan_[1];
  bool recorded = false;
  std::array<k::PairWire, 8> local{};
  for (int socket = 0; socket < 2; ++socket) {
    const int base = socket * tp;
    for (int c = base; c < base + tp; ++c) {
      auto &w = local[c];
      w = *wires[c];
      w.quad = {};
      w.quad.card = c % tp;
      for (int j = 0; j < tp; ++j) w.quad.inbox[j] = wires[base + j]->inbox;
    }
  }
  const int joined = Card::commit_bucket(rows, depth, accepted);
  for (int i = accepted; i < joined; ++i) plan->accepted[i] = {-1, 0};
  bool stochastic = plan->sample.inv_temp > 0.f;
  bool early_exit = plan->sample.conf_cutoff > 0.f;
  for (int s = 0; s < plan->active_slots; ++s) {
    stochastic |= plan->slot_sample[s].inv_temp > 0.f;
    early_exit |= plan->slot_sample[s].conf_cutoff > 0.f;
  }
  auto commit = [&](int c) {
    auto &card = *cards_[c];
    fab_.compute(c).memcpy(card.plan->accepted, plan->accepted, accepted * sizeof(Position));
    for (int i = 0; i < accepted; i += batch) {
      const int parity = 1 ^ (((accepted - i - 1) / batch) & 1);
      card.commit(&local[c], i, std::min(batch, accepted - i), parity);
    }
  };
  auto trunk = [&](int c) {
    auto &card = *cards_[c];
    auto &q = fab_.compute(c);
    q.memcpy(card.plan, plan, offsetof(Plan, accepted) + joined * sizeof(Position));
    card.forward_trunk_ep2(head.card(c), head.embed_[c], &local[c], wires[c], rows, depth, joined, ep2_screen_);
    sycl::event ev{};
    if (ep2_screen_) {
      const size_t tile_n = size_t(rows) * size_t(card.lm_screen_tiles);
      q.memcpy(ep2_tiles_host_[static_cast<size_t>(c)], card.ep2_tiles_dev, tile_n * sizeof(int32_t));
      ev = q.memcpy(ep2_vals_host_[static_cast<size_t>(c)], card.ep2_vals_dev, tile_n * 16u * sizeof(float));
    } else {
      ev = q.memcpy(ep2_logits_host_[static_cast<size_t>(c)], card.logits_shard,
                    size_t(rows) * size_t(card.shard_n) * sizeof(float));
    }
    if (c < tp) ev = q.memcpy(output_[0]->errors[c], head.card(c).wire.error, sizeof(output_[0]->errors[c]));
    return ev;
  };
  auto markov_step = [&](int c) {
    auto &card = *cards_[c];
    auto &q = fab_.compute(c);
    const int r = c - tp;
    if (ep2_screen_) {
      const size_t tile_n = size_t(rows) * size_t(card.lm_screen_tiles);
      q.memcpy(card.ep2_tiles_ab, ep2_tiles_host_[static_cast<size_t>(2 * r)], tile_n * sizeof(int32_t));
      q.memcpy(card.ep2_tiles_ab + tile_n, ep2_tiles_host_[static_cast<size_t>(2 * r + 1)], tile_n * sizeof(int32_t));
      q.memcpy(card.ep2_vals_ab, ep2_vals_host_[static_cast<size_t>(2 * r)], tile_n * 16u * sizeof(float));
      q.memcpy(card.ep2_vals_ab + tile_n * 16u, ep2_vals_host_[static_cast<size_t>(2 * r + 1)],
               tile_n * 16u * sizeof(float));
    } else {
      const size_t shard_bytes = size_t(rows) * size_t(card.shard_n) * sizeof(float);
      q.memcpy(card.logits_ab, ep2_logits_host_[static_cast<size_t>(2 * r)], shard_bytes);
      q.memcpy(card.logits_ab + size_t(rows) * size_t(card.shard_n),
               ep2_logits_host_[static_cast<size_t>(2 * r + 1)], shard_bytes);
    }
    card.forward_markov_ep2(head.card(c), rows, depth, stochastic, early_exit, ep2_screen_);
    auto &status = output_[1]->errors[r];
    sycl::event ev = q.memcpy(status, head.card(c).wire.error, sizeof(status));
    if (c == tp) ev = q.memcpy(output_[1], card.output, offsetof(Output, errors));
    return ev;
  };

  auto record_range = [&](int c0, int c1, uint64_t key, auto fn) {
    if (!graphs_ || cards_[c0]->graphs.find(key) != cards_[c0]->graphs.end()) return;
    recorded = true;
    try {
      for (int c = c0; c < c1; ++c) {
        auto &q = fab_.compute(c);
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        try {
          fn(c);
        } catch (...) {
          graph.end_recording();
          throw;
        }
        graph.end_recording();
        cards_[c]->graphs.emplace(key, graph.finalize());
      }
    } catch (const sycl::exception &e) {
      for (int c = c0; c < c1; ++c) cards_[c]->graphs.erase(key);
      if (util::env_is_one("XEN_STEP_GRAPHS")) throw;
      graphs_ = false;
      std::fprintf(stderr, "DSpark: using eager draft (%s)\n", e.what());
    }
  };
  const uint64_t commit_key = Card::graph_key(1, false, false, 0, 0, accepted);
  const uint64_t trunk_key = Card::graph_key(2, false, false, rows, depth, joined);
  const uint64_t markov_key = Card::graph_key(3, stochastic, early_exit, rows, depth, 0);
  if (accepted && !joined) record_range(0, tp, commit_key, commit);
  record_range(0, 8, trunk_key, trunk);
  record_range(tp, 8, markov_key, markov_step);

  std::array<sycl::event, 8> phase1_ev{};
  for (int c = 0; c < 8; ++c) {
    auto &q = fab_.compute(c);
    auto &card = *cards_[c];
    if (accepted && !joined && c < tp) {
      if (graphs_) q.ext_oneapi_graph(card.graphs.at(commit_key));
      else commit(c);
    }
    if (graphs_) phase1_ev[static_cast<size_t>(c)] = q.ext_oneapi_graph(card.graphs.at(trunk_key));
    else phase1_ev[static_cast<size_t>(c)] = trunk(c);
  }
  for (int c = 0; c < 8; ++c) phase1_ev[static_cast<size_t>(c)].wait_and_throw();

  for (int c = tp; c < 8; ++c) {
    auto &q = fab_.compute(c);
    auto &card = *cards_[c];
    if (graphs_) card.last_event = q.ext_oneapi_graph(card.graphs.at(markov_key));
    else card.last_event = markov_step(c);
    card.has_event = true;
  }
  return recorded;
}

bool DSparkGpu::collect_ep2(DraftRow *out, int count, int depth) const {
  uint32_t errors = 0;
  for (int r = 0; r < tp; ++r) {
    const auto *w0 = output_[0]->errors[r];
    errors |= w0[0] | w0[16] | w0[32];
  }
  for (int r = 0; r < tp; ++r) {
    const auto &card = *cards_[tp + r];
    if (card.has_event) {
      card.last_event.wait_and_throw();
      card.has_event = false;
    } else {
      fab_.compute(tp + r).wait_and_throw();
    }
    const auto *w1 = output_[1]->errors[r];
    errors |= w1[0] | w1[16] | w1[32];
  }
  if (errors) return false;
  const auto *output = output_[1];
  for (int i = 0; i < count; ++i) {
    const int r = i * depth;
    out[i].ids.assign(output->ids + r, output->ids + r + depth);
    out[i].alternate.assign(output->alternate + r, output->alternate + r + depth);
    out[i].confidence.assign(output->confidence + r, output->confidence + r + depth);
  }
  return true;
}

bool DSparkGpu::launch(Head &head, const std::array<const k::PairWire *, 8> &wires, int socket,
                       int rows, int depth, int accepted) {
  const int base = socket * tp;
  auto *plan = plan_[socket];
  bool recorded = false;
  // Each target wire reserves separate hop regions. Reuse the first two
  // inside the socket after the target drains. No DMA or remote third hop.
  std::array<k::PairWire, 8> local{};
  for (int c = base; c < base + tp; ++c) {
    auto &w = local[c];
    w = *wires[c];
    w.quad = {};
    w.quad.card = c % tp;
    for (int j = 0; j < tp; ++j) w.quad.inbox[j] = wires[base + j]->inbox;
    w.bf16 = true;  // Card::draft_wire
  }
  auto commit = [&](int c) {
    auto &card = *cards_[c];
    fab_.compute(c).memcpy(card.plan->accepted, plan->accepted, accepted * sizeof(Position));
    for (int i = 0; i < accepted; i += batch) {
      // Alternate mailbox parity and end on one. Attention starts on zero.
      const int parity = 1 ^ (((accepted - i - 1) / batch) & 1);
      card.commit(&local[c], i, std::min(batch, accepted - i), parity);
    }
  };
  // Fuse commit + forward + D2H into a single executable graph for all B=1..16
  // steady-state steps (rows + accepted <= batch), padding B > 1 commits with
  // sentinel slot = -1 rows to avoid graph thrashing.
  const int joined = Card::commit_bucket(rows, depth, accepted);
  for (int i = accepted; i < joined; ++i) plan->accepted[i] = {-1, 0};
  bool stochastic = plan->sample.inv_temp > 0.f;
  bool early_exit = plan->sample.conf_cutoff > 0.f;
  for (int s = 0; s < plan->active_slots; ++s) {
    stochastic |= plan->slot_sample[s].inv_temp > 0.f;
    early_exit |= plan->slot_sample[s].conf_cutoff > 0.f;
  }
  if (rows < 1 || rows > max_rows) throw std::invalid_argument("DSpark: draft rows out of range");
  const bf16 *host_embed_stage = nullptr;
  if (head.stage1_host_embed()) {
    head.gather_stage1_embed(plan->tokens, rows);
    host_embed_stage = head.embed_stage_host();
  }
  auto forward = [&](int c) {
    auto &card = *cards_[c];
    auto &q = fab_.compute(c);
    q.memcpy(card.plan, plan, offsetof(Plan, accepted) + joined * sizeof(Position));
    card.forward(head.card(c), head.embed_[c], &local[c], rows, depth, joined, stochastic, early_exit,
                 host_embed_stage);
    auto &status = output_[socket]->errors[c - base];
    sycl::event ev = q.memcpy(status, head.card(c).wire.error, sizeof(status));
    if (c == base) ev = q.memcpy(output_[socket], card.output, offsetof(Output, errors));
    return ev;
  };

  // Record all ranks before any wire operation. Only failures before the
  // first launch can safely fall back to eager submission.
  auto record = [&](uint64_t key, auto submit) {
    if (!graphs_ || cards_[base]->graphs.find(key) != cards_[base]->graphs.end()) return;
    recorded = true;
    try {
      for (int c = base; c < base + tp; ++c) {
        auto &q = fab_.compute(c);
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        try {
          submit(c);
        } catch (...) {
          graph.end_recording();
          throw;
        }
        graph.end_recording();
        cards_[c]->graphs.emplace(key, graph.finalize());
      }
    } catch (const sycl::exception &e) {
      for (int c = base; c < base + tp; ++c) cards_[c]->graphs.erase(key);
      if (util::env_is_one("XEN_STEP_GRAPHS")) throw;
      graphs_ = false;
      std::fprintf(stderr, "DSpark: using eager draft (%s)\n", e.what());
    }
  };
  const uint64_t commit_key = Card::graph_key(1, false, false, 0, 0, accepted);
  const uint64_t shape_key = Card::graph_key(0, stochastic, early_exit, rows, depth, joined);
  if (accepted && !joined) record(commit_key, commit);
  record(shape_key, forward);
  for (int c = base; c < base + tp; ++c) {
    auto &q = fab_.compute(c);
    auto &card = *cards_[c];
    if (accepted && !joined) {
      if (graphs_) q.ext_oneapi_graph(card.graphs.at(commit_key));
      else commit(c);
    }
    if (graphs_) card.last_event = q.ext_oneapi_graph(card.graphs.at(shape_key));
    else card.last_event = forward(c);
    card.has_event = true;
  }
  return recorded;
}

bool DSparkGpu::result(DraftRow *out, const int *slots, int count, int depth) const {
  if (ep2_) {
    const int staged = static_cast<int>(ep2_staged_.size());
    for (int i = 0; i < staged && i < count; ++i) out[i] = std::move(ep2_staged_[static_cast<size_t>(i)]);
    ep2_staged_.clear();
    const int rem = count - staged;
    return rem <= 0 ? true : collect_ep2(out + staged, rem, depth);
  }
  // Snapshot errors in the forward graph. Wait only on the exact async event
  // recorded per active rank instead of draining whole queues.
  bool active[2]{};
  for (int i = 0; i < count; ++i) active[group(slots[i])] = true;
  uint32_t errors = 0;
  for (int socket = 0; socket < 2; ++socket) {
    if (!active[socket]) continue;
    for (int r = 0; r < tp; ++r) {
      const auto &card = *cards_[socket * tp + r];
      if (card.has_event) {
        card.last_event.wait_and_throw();
        card.has_event = false;
      } else {
        fab_.compute(socket * tp + r).wait_and_throw();
      }
      const auto *w = output_[socket]->errors[r];
      errors |= w[0] | w[16] | w[32];
    }
  }
  if (errors) return false;
  int offset[2]{};
  for (int i = 0; i < count; ++i) {
    const int socket = group(slots[i]);
    const auto *output = output_[socket];
    const int r = offset[socket];
    out[i].ids.assign(output->ids + r, output->ids + r + depth);
    out[i].alternate.assign(output->alternate + r, output->alternate + r + depth);
    out[i].confidence.assign(output->confidence + r, output->confidence + r + depth);
    offset[socket] += depth;
  }
  return true;
}

bool DSparkGpu::beam_tree_enabled() const {
  for (const auto &card : cards_)
    if (card && card->markov_beam_nodes > 0) return true;
  return false;
}

bool DSparkGpu::beam_result(spark::MarkovBeamTree &out, int slot) const {
  const int socket = group(slot);
  auto &lead_card = *cards_[socket * tp];
  const bool try_pass2 = !ep2_ && lead_card.pass2_armed && lead_card.pass2_slot == slot && lead_card.pass2_head != nullptr;
  Head *p2_head = lead_card.pass2_head;
  const auto p2_wires = lead_card.pass2_wires;
  const int p2_end = lead_card.pass2_end;
  const int p1_depth = lead_card.pass2_p1_depth;
  lead_card.pass2_armed = false;

  uint32_t errors = 0;
  if (ep2_) {
    for (int r = 0; r < tp; ++r) {
      const auto *w0 = output_[0]->errors[r];
      errors |= w0[0] | w0[16] | w0[32];
    }
  }
  for (int r = 0; r < tp; ++r) {
    const auto &card = *cards_[socket * tp + r];
    if (card.has_event) {
      card.last_event.wait_and_throw();
      card.has_event = false;
    } else {
      fab_.compute(socket * tp + r).wait_and_throw();
    }
    const auto *w = output_[socket]->errors[r];
    errors |= w[0] | w[16] | w[32];
  }
  if (errors) return false;
  const int max_nodes = lead_card.markov_beam_nodes;
  auto *plan = plan_[socket];
  const int32_t anchor0 = plan->tokens[0];
  const MarkovSampleParams saved_sample = plan->sample;
  const bool stochastic = saved_sample.inv_temp > 0.f;
  const int depth_cap = saved_sample.max_beam_depth > 0 ? saved_sample.max_beam_depth : 0;
  const float drop_cut = (!stochastic && saved_sample.beam0_drop_cut > 0.f) ? saved_sample.beam0_drop_cut : 0.f;

  // Confidence-gated 2-pass iterative DSpark (depths 6..10): anchored at Pass 1's depth-5 Beam-0 leaf
  // with accepted = 0 (zero L.cache / end_ mutation) and rope_offset = +5 so attention reads only
  // committed keys [0..p2_end-1] while queries and draft keys rotate to exact positions p2_end + 5..9.
  if (try_pass2 && !stochastic) {
    const MarkovBeamState st1 = output_[socket]->beam_state;
    const int room_depth = std::max(0, max_nodes - 1 - p1_depth);
    const int p2_depth = std::min({saved_sample.pass2_depth, depth_max, room_depth});
    const auto leaf = spark::find_markov_beam0_leaf(st1.cands, st1.cand_count, p1_depth);
    if (p2_depth > 0 && p2_end + p1_depth + p2_depth <= 1048576 &&
        spark::markov_pass2_should_launch(leaf, p1_depth, p2_depth, stochastic)) {
      const int base = socket * tp;
      std::array<k::PairWire, 8> local{};
      for (int c = base; c < base + tp; ++c) {
        auto &w = local[c];
        w = *p2_wires[c];
        w.quad = {};
        w.quad.card = c % tp;
        for (int j = 0; j < tp; ++j) w.quad.inbox[j] = p2_wires[base + j]->inbox;
      }
      plan->tokens[0] = leaf.token;
      for (int j = 1; j < p2_depth; ++j) plan->tokens[j] = DSpark::mask;
      for (int j = 0; j < p2_depth; ++j) plan->draft[j] = {slot, p2_end + j};
      plan->sample = saved_sample;
      plan->sample.max_beam_depth = p2_depth;
      plan->sample.pass2_depth = 0;
      plan->active_slots = 1;
      plan->slot_sample[0] = plan->sample;
      plan->rope_offset = p1_depth;
      const bool early_exit2 = plan->sample.conf_cutoff > 0.f;
      const bf16 *host_embed_stage = nullptr;
      if (p2_head->stage1_host_embed()) {
        p2_head->gather_stage1_embed(plan->tokens, p2_depth);
        host_embed_stage = p2_head->embed_stage_host();
      }
      auto forward2 = [&](int c) {
        auto &card = *cards_[c];
        auto &q = fab_.compute(c);
        q.memcpy(card.plan, plan, offsetof(Plan, accepted));
        card.forward(p2_head->card(c), p2_head->embed_[c], &local[c], p2_depth, p2_depth, 0, false, early_exit2,
                     host_embed_stage);
        auto &status = output_[socket]->errors[c - base];
        sycl::event ev = q.memcpy(status, p2_head->card(c).wire.error, sizeof(status));
        if (c == base) ev = q.memcpy(output_[socket], card.output, offsetof(Output, errors));
        return ev;
      };
      const uint64_t shape_key2 = Card::graph_key(0, false, early_exit2, p2_depth, p2_depth, 0);
      bool use_graph2 = graphs_;
      if (use_graph2 && cards_[base]->graphs.find(shape_key2) == cards_[base]->graphs.end()) {
        try {
          for (int c = base; c < base + tp; ++c) {
            auto &q = fab_.compute(c);
            sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
            graph.begin_recording(q);
            try {
              forward2(c);
            } catch (...) {
              graph.end_recording();
              throw;
            }
            graph.end_recording();
            cards_[c]->graphs.emplace(shape_key2, graph.finalize());
          }
        } catch (const sycl::exception &e) {
          for (int c = base; c < base + tp; ++c) cards_[c]->graphs.erase(shape_key2);
          if (util::env_is_one("XEN_STEP_GRAPHS")) throw;
          use_graph2 = false;
          std::fprintf(stderr, "DSpark: using eager pass-2 draft (%s)\n", e.what());
        }
      }
      for (int c = base; c < base + tp; ++c) {
        auto &q = fab_.compute(c);
        auto &card = *cards_[c];
        if (use_graph2) card.last_event = q.ext_oneapi_graph(card.graphs.at(shape_key2));
        else card.last_event = forward2(c);
        card.has_event = true;
      }
      uint32_t errors2 = 0;
      for (int r = 0; r < tp; ++r) {
        const auto &card = *cards_[base + r];
        if (card.has_event) {
          card.last_event.wait_and_throw();
          card.has_event = false;
        } else {
          fab_.compute(base + r).wait_and_throw();
        }
        const auto *w = output_[socket]->errors[r];
        errors2 |= w[0] | w[16] | w[32];
      }
      plan->rope_offset = 0;
      plan->tokens[0] = anchor0;
      plan->sample = saved_sample;
      if (errors2) return false;
      std::array<spark::MarkovBeamCand, spark::markov_beam_max_cand_2pass> merged{};
      const int merged_n = spark::merge_markov_two_pass_cands(
          st1, leaf, output_[socket]->beam_state, merged.data(), static_cast<int>(merged.size()));
      spark::build_markov_beam_tree(merged.data(), merged_n, anchor0, max_nodes, out, false, 0, drop_cut);
      return true;
    }
  }

  const auto &st = output_[socket]->beam_state;
  spark::build_markov_beam_tree(st.cands, st.cand_count, anchor0, max_nodes, out, stochastic,
                                depth_cap, drop_cut);
  return true;
}

}  // namespace xenithium::arch::deepseek41
