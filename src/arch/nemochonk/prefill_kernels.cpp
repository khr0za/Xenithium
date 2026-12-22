// Xenithium · nemochonk's prompt kernels (prefill_kernels.hpp).
#include "xenithium/arch/nemochonk/prefill_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "mxfp4.hpp"

namespace xenithium::arch::nemochonk {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
constexpr auto kAlign16 = esimd::properties{esimd::alignment<16>};

// sycl::min is not callable from ESIMD code.
template <typename T>
constexpr T lesser(T a, T b) { return a < b ? a : b; }

inline esimd::simd<float, 128> dpas8(esimd::simd<float, 128> acc, esimd::simd<bf16, 256> b, esimd::simd<bf16, 128> a) SYCL_ESIMD_FUNCTION {
  return xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b, a);
}

template <int N>
inline esimd::simd<bf16, N> to_bf16(esimd::simd<int8_t, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, N> f = v;
  return f;
}

}  // namespace

// ---- routed experts ---------------------------------------------------------------------------------------------------

sycl::event moe_pack_rows(sycl::queue &q, int max_tiles, int latent, const bf16 *z_in, const MoeTileScratch &ts) {
  const int k_blks = latent / 32;
  const int32_t *num_tiles = ts.num_tiles, *tile_cnt = ts.tile_cnt, *tile_r = ts.tile_r;
  bf16 *dst = ts.z_pack;
  constexpr int kPieces = 8;  // 32-column pieces an item copies
  const int items = (k_blks + kPieces - 1) / kPieces;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(max_tiles, items), sycl::range<2>(1, items)),
                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int tile = static_cast<int>(it.get_group(0));
    if (tile >= *num_tiles) return;
    const int cnt = tile_cnt[tile];
    const esimd::simd<int32_t, 8> r = esimd::block_load<int32_t, 8>(tile_r + static_cast<size_t>(tile) * 8, kAlign16);
    const int b0 = static_cast<int>(it.get_local_id(1)) * kPieces, b1 = lesser(b0 + kPieces, k_blks);
    for (int b = b0; b < b1; ++b) {
      esimd::simd<bf16, 256> a = bf16(0.0f);
      for (int m = 0; m < cnt; ++m) {
        esimd::simd<bf16, 32> x = esimd::block_load<bf16, 32>(z_in + static_cast<size_t>(r[m]) * latent + b * 32);
        a.select<16, 1>(m * 16) = x.select<16, 1>(0);
        a.select<16, 1>(128 + m * 16) = x.select<16, 1>(16);
      }
      esimd::block_store<bf16, 256>(dst + (static_cast<size_t>(tile) * k_blks + b) * 256, a);
    }
  });
}

namespace {

// One block of one expert against one 16-column weight tile: every 32-k piece of the weights is read and widened once
// for the block's NT row tiles. Each row's DPAS chain is the one-tile kernel's.
template <int NT, typename Out>
inline void expert_block(const uint8_t *wd, const uint8_t *ws, const bf16 *a_tiles, int k_blks, const Out &out) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, NT * 128> acc(0.0f);
  for (int b = 0; b < k_blks; ++b) {
    if (b + 1 < k_blks)
      esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(b + 1) * 256), kPastL2);
    esimd::simd<uint8_t, 256> raw = esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(b) * 256, kPastL2);
    esimd::simd<bf16, NT * 256> a;
#pragma unroll
    for (int n = 0; n < NT; ++n)
      a.template select<256, 1>(n * 256) = esimd::block_load<bf16, 256>(a_tiles + (static_cast<size_t>(n) * k_blks + b) * 256);
    esimd::simd<bf16, 256> b0 = mxfp4_vnni_call(raw.select<128, 1>(0).read());
    esimd::simd<bf16, 256> b1 = mxfp4_vnni_call(raw.select<128, 1>(128).read());
    esimd::simd<float, 16> sv = e8m0_scales16(ws + static_cast<size_t>(b) * 16);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      esimd::simd<float, 128> part(0.0f);
      part = dpas8(part, b0, a.template select<128, 1>(n * 256).read());
      part = dpas8(part, b1, a.template select<128, 1>(n * 256 + 128).read());
#pragma unroll
      for (int m = 0; m < 8; ++m)
        acc.template select<16, 1>(n * 128 + m * 16) += part.template select<16, 1>(m * 16) * sv;
    }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n) out(n, acc.template select<128, 1>(n * 128).read());
}

template <typename Out>
inline void expert_block_n(int nt, const uint8_t *wd, const uint8_t *ws, const bf16 *a, int k_blks, const Out &out) SYCL_ESIMD_FUNCTION {
  if (nt == 1) expert_block<1>(wd, ws, a, k_blks, out);
  else if (nt == 2) expert_block<2>(wd, ws, a, k_blks, out);
  else if (nt == 3) expert_block<3>(wd, ws, a, k_blks, out);
  else expert_block<4>(wd, ws, a, k_blks, out);
}

}  // namespace

sycl::event moe_w1_rows(sycl::queue &q, int max_blocks, int inter_local, int latent, float clamp_scale,
                        const uint8_t *const *w1_data, const uint8_t *const *w1_scale, const MoeTileScratch &ts) {
  const int n_tiles = inter_local / 16, k_blks = latent / 32;
  const int32_t *num_blocks = ts.num_tiles + 1, *blocks = ts.blocks;
  const bf16 *z = ts.z_pack;
  bf16 *h = ts.h_pack;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(max_blocks, n_tiles), sycl::range<2>(1, 16)),
                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int b = static_cast<int>(it.get_group(0));
    if (b >= *num_blocks) return;
    const int t = static_cast<int>(it.get_global_id(1));
    const int e = blocks[b * 4], first = blocks[b * 4 + 1], nt = blocks[b * 4 + 2];
    expert_block_n(nt, w1_data[e] + static_cast<size_t>(t) * k_blks * 256, w1_scale[e] + static_cast<size_t>(t) * k_blks * 16,
                   z + static_cast<size_t>(first) * latent * 8, k_blks,
                   [=](int n, esimd::simd<float, 128> acc) SYCL_ESIMD_FUNCTION {
      esimd::simd<bf16, 128> o;
#pragma unroll
      for (int m = 0; m < 8; ++m)
        o.select<16, 1>(m * 16) = esimd_clamped_relu2_v16(acc.select<16, 1>(m * 16).read(), clamp_scale);
      esimd::block_store<bf16, 128>(h + (static_cast<size_t>(first + n) * n_tiles + t) * 128, o);
    });
  });
}

sycl::event moe_w2_rows(sycl::queue &q, int max_blocks, int topk, int inter_local, int latent, const float *topk_weights,
                        const uint8_t *const *w2_data, const uint8_t *const *w2_scale, const MoeTileScratch &ts) {
  const int n_tiles = latent / 16, k_blks = inter_local / 32;
  const int32_t *num_blocks = ts.num_tiles + 1, *blocks = ts.blocks;
  const int32_t *tile_cnt = ts.tile_cnt, *tile_r = ts.tile_r, *tile_k = ts.tile_k;
  const bf16 *h = ts.h_pack;
  float *z_exp = ts.z_exp;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(max_blocks, n_tiles), sycl::range<2>(1, 16)),
                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int b = static_cast<int>(it.get_group(0));
    if (b >= *num_blocks) return;
    const int t = static_cast<int>(it.get_global_id(1));
    const int e = blocks[b * 4], first = blocks[b * 4 + 1], nt = blocks[b * 4 + 2];
    expert_block_n(nt, w2_data[e] + static_cast<size_t>(t) * k_blks * 256, w2_scale[e] + static_cast<size_t>(t) * k_blks * 16,
                   h + static_cast<size_t>(first) * inter_local * 8, k_blks,
                   [=](int n, esimd::simd<float, 128> acc) SYCL_ESIMD_FUNCTION {
      const int tile = first + n, cnt = tile_cnt[tile];
      for (int m = 0; m < cnt; ++m) {
        const size_t rk = static_cast<size_t>(tile_r[tile * 8 + m]) * topk + tile_k[tile * 8 + m];
        esimd::simd<float, 16> v = acc.select<16, 1>(m * 16) * topk_weights[rk];
        esimd::block_store<float, 16>(z_exp + rk * latent + t * 16, v);
      }
    });
  });
}

sycl::event moe_sum_routes(sycl::queue &q, int rows, int topk, int latent, const float *z_exp, float *z_part) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(latent)), [=](sycl::id<2> id) {
    const size_t base = id[0] * topk;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += z_exp[(base + k) * latent + id[1]];
    z_part[id[0] * latent + id[1]] = sum;
  });
}

// ---- GDP recurrence ----------------------------------------------------------------------------------------------------

sycl::event gdp_recurrence_rows(sycl::queue &q, int rows, int heads, int v_dim, int n_hh, const bf16 *qkv, const float *coef,
                                float *state, bf16 *out) {
  constexpr int VR = 2;  // state rows an item owns (4: 20 % slower)
  constexpr int K = 128;
  const int k_base = heads * K, v_base = k_base + heads * n_hh * K, total = v_base + heads * n_hh * v_dim;
  const int parts = v_dim / VR;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(heads) * parts, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int hd = g / parts, v0 = (g % parts) * VR;
    float *sp = state + (static_cast<size_t>(hd) * v_dim + v0) * K;
    esimd::simd<float, VR * K> s;
#pragma unroll
    for (int r = 0; r < VR; ++r) s.select<K, 1>(r * K) = esimd::block_load<float, K>(sp + r * K);
    // S . x for the item's rows, x scaled by f; the rows' sums run side by side
    const auto dots = [&](esimd::simd<float, K> x) SYCL_ESIMD_FUNCTION {
      esimd::simd<float, VR * 16> a;
#pragma unroll
      for (int r = 0; r < VR; ++r) a.select<16, 1>(r * 16) = s.select<16, 1>(r * K) * x.select<16, 1>(0);
#pragma unroll
      for (int i = 1; i < K / 16; ++i)
#pragma unroll
        for (int r = 0; r < VR; ++r) a.select<16, 1>(r * 16) += s.select<16, 1>(r * K + i * 16) * x.select<16, 1>(i * 16);
      esimd::simd<float, VR> d;
#pragma unroll
      for (int r = 0; r < VR; ++r) d[r] = esimd::reduce<float>(a.select<16, 1>(r * 16).read(), std::plus<>());
      return d;
    };
    const auto key = [=](int t, int p) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<bf16, K>(qkv + static_cast<size_t>(t) * total + k_base + (hd * n_hh + p) * K, kAlign16);
    };
    const auto query = [=](int t) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<bf16, K>(qkv + static_cast<size_t>(t) * total + hd * K, kAlign16);
    };
    // the next token's operands load while this one computes
    esimd::simd<bf16, 4 * K> cur, nxt;
    esimd::simd<float, 8> cc, cn;
    const auto fetch = [&](int t) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int p = 0; p < 3; ++p) nxt.select<K, 1>(p * K) = key(t, p);
      nxt.select<K, 1>(3 * K) = query(t);
      cn = esimd::block_load<float, 8>(coef + (static_cast<size_t>(t) * heads + hd) * 8, kAlign16);
    };
    fetch(0);
    for (int t = 0; t < rows; ++t) {
      cur = nxt;
      cc = cn;
      if (t + 1 < rows) fetch(t + 1);
      s *= esimd::simd<float, VR * K>(static_cast<float>(cc[0]));
#pragma unroll
      for (int p = 0; p < 3; ++p) {
        esimd::simd<float, K> k = cur.select<K, 1>(p * K);
        k *= static_cast<float>(cc[1 + p]);
        esimd::simd<uint32_t, VR / 2> vw = esimd::block_load<uint32_t, VR / 2>(
            reinterpret_cast<const uint32_t *>(qkv + static_cast<size_t>(t) * total + v_base + (hd * n_hh + p) * v_dim + v0), kAlign4);
        esimd::simd<bf16, VR> vb = vw.bit_cast_view<bf16>().read();
        esimd::simd<float, VR> d = (esimd::simd<float, VR>(vb) - dots(k)) * static_cast<float>(cc[4 + p]);
#pragma unroll
        for (int i = 0; i < K / 16; ++i)
#pragma unroll
          for (int r = 0; r < VR; ++r) s.select<16, 1>(r * K + i * 16) += k.select<16, 1>(i * 16) * static_cast<float>(d[r]);
      }
      esimd::simd<float, K> x = cur.select<K, 1>(3 * K);
      esimd::simd<bf16, VR> o = esimd::simd<bf16, VR>(dots(x) * static_cast<float>(cc[7]));
      esimd::block_store<uint32_t, VR / 2>(reinterpret_cast<uint32_t *>(out + (static_cast<size_t>(t) * heads + hd) * v_dim + v0),
                                      o.bit_cast_view<uint32_t>().read(), kAlign4);
    }
#pragma unroll
    for (int r = 0; r < VR; ++r) esimd::block_store<float, K>(sp + r * K, s.select<K, 1>(r * K).read());
  });
}

// ---- index score -------------------------------------------------------------------------------------------------------

sycl::event index_score_rows(sycl::queue &q, int rows, int64_t stride, const float *query, const float *weights, int w_stride,
                             float scale, const int8_t *keys, const float *key_scale, bf16 *qpack, float *scores) {
  constexpr int kKeys = 128;  // an item's keys
  constexpr int WG = 16;
  const int groups = (rows + 3) / 4;
  q.parallel_for(sycl::range<1>(static_cast<size_t>(groups) * 8), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(id[0]) / 8, d0 = static_cast<int>(id[0]) % 8 * 16;
    esimd::simd<bf16, 256> b;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int r = lesser(g * 4 + c / 4, rows - 1);
      esimd::simd<bf16, 16> v =
          esimd::simd<bf16, 16>(esimd::block_load<float, 16>(query + (static_cast<size_t>(r) * 4 + c % 4) * 128 + d0, kAlign4));
      b.select<8, 32>(c * 2) = v.select<8, 2>(0);
      b.select<8, 32>(c * 2 + 1) = v.select<8, 2>(1);
    }
    esimd::block_store<bf16, 256>(qpack + (static_cast<size_t>(g) * 8 + d0 / 16) * 256, b);
  });
  const size_t items = (static_cast<size_t>(stride) + kKeys - 1) / kKeys;
  const size_t global = (items + WG - 1) / WG * WG;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups, global), sycl::range<2>(1, WG)),
                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_group(0));
    const int64_t j0 = static_cast<int64_t>(it.get_global_id(1)) * kKeys;
    if (j0 >= stride) return;
    esimd::simd<bf16, 8 * 256> b;
#pragma unroll
    for (int d = 0; d < 8; ++d) b.select<256, 1>(d * 256) = esimd::block_load<bf16, 256>(qpack + (static_cast<size_t>(g) * 8 + d) * 256);
    esimd::simd<float, 16> w;
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int r = lesser(g * 4 + a, rows - 1);
      w.select<4, 1>(a * 4) =
          esimd::simd<float, 4>(esimd::simd<bf16, 4>(esimd::block_load<float, 4>(weights + static_cast<size_t>(r) * w_stride, kAlign4))) * scale;
    }
    const int64_t j1 = lesser(j0 + kKeys, stride);
    for (int64_t j = j0; j < j1; j += 16) {
      esimd::simd<float, 64> res;  // [row][key]
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<int8_t, 1024> raw;
        raw.select<512, 1>(0) = esimd::block_load<int8_t, 512>(keys + (j + h * 8) * 128, esimd::properties{esimd::alignment<64>});
        raw.select<512, 1>(512) = esimd::block_load<int8_t, 512>(keys + (j + h * 8 + 4) * 128, esimd::properties{esimd::alignment<64>});
        esimd::simd<float, 128> acc(0.0f);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          esimd::simd<bf16, 128> a;
#pragma unroll
          for (int m = 0; m < 8; ++m) a.select<16, 1>(m * 16) = to_bf16<16>(raw.select<16, 1>(m * 128 + d * 16).read());
          acc = dpas8(acc, b.select<256, 1>(d * 256).read(), a);
        }
        acc = esimd::max<float>(acc, esimd::simd<float, 128>(0.0f));
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          esimd::simd<float, 8> sum = acc.select<8, 16>(a * 4) * static_cast<float>(w[a * 4]);
#pragma unroll
          for (int c = 1; c < 4; ++c) sum += acc.select<8, 16>(a * 4 + c) * static_cast<float>(w[a * 4 + c]);
          res.select<8, 1>(a * 16 + h * 8) = sum;
        }
      }
      esimd::simd<float, 16> ks = esimd::block_load<float, 16>(key_scale + j);
#pragma unroll
      for (int a = 0; a < 4; ++a)
        if (g * 4 + a < rows)
          esimd::block_store<float, 16>(scores + static_cast<size_t>(g * 4 + a) * stride + j, res.select<16, 1>(a * 16) * ks);
    }
  });
}

// ---- sparse attention --------------------------------------------------------------------------------------------------

namespace {

constexpr int kDim = 256, kSel = 2048;  // head dim, tokens per row

// The row's 32 token slots from i0: the selection, or the prefix itself. A slot past the row's own position: -1.
inline esimd::simd<int32_t, 32> slots32(const int32_t *topk_pos, int r, int i0, int len) SYCL_ESIMD_FUNCTION {
  esimd::simd<int32_t, 32> j;
  if (topk_pos) j = esimd::block_load<int32_t, 32>(topk_pos + static_cast<size_t>(r) * kSel + i0, kAlign4);
  else j = esimd::simd<int32_t, 32>(i0, 1);
  j.merge(-1, j >= len);
  return j;
}

// kHd: the card's heads (8 on two cards, 4 on four).
template <int kHd>
sycl::event attn_rows(sycl::queue &q, int rows, int64_t pos0, const float *query, int q_stride, const int8_t *k_codes,
                      const float *k_scale, const int8_t *v_codes, const float *v_scale, const int32_t *topk_pos,
                      const AttnRowsScratch &sc, bf16 *out, void (*log)(const sycl::queue &, const sycl::event &)) {
  constexpr int kSt = kHd * 16;          // one [head][16 tokens] step of the scores
  constexpr int kTok = 32;               // tokens a score item takes
  constexpr int kItems = kSel / kTok;    // score items per row
  constexpr int kPItems = 8;             // softmax items per row
  constexpr int kDItems = 4;             // output items per row, 64 dims each
  sycl::event last;
  bool first = true;
  const auto step = [&](const sycl::event &ev) {
    if (log && !first) log(q, last);
    first = false;
    last = ev;
  };
  for (int r0 = 0; r0 < rows; r0 += kAttnBatch) {
    const int n = std::min(kAttnBatch, rows - r0);
    const float *qr = query + static_cast<size_t>(r0) * q_stride;
    const int32_t *sel = topk_pos ? topk_pos + static_cast<size_t>(r0) * kSel : nullptr;
    bf16 *o_out = out + static_cast<size_t>(r0) * kHd * kDim;
    const int len0 = static_cast<int>(pos0) + r0 + 1;
    bf16 *qp = sc.q;
    float *s = sc.s, *mx = sc.max, *sum = sc.sum;
    // q as B tiles [16 dims][8 pairs][16 columns: the heads, then zeros]
    step(q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * 4), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(id[0]) / 4, part = static_cast<int>(id[0]) % 4;
      esimd::simd<bf16, 4 * 256> b = bf16(0.0f);
#pragma unroll
      for (int h = 0; h < kHd; ++h) {
        esimd::simd<bf16, 64> v = esimd::simd<bf16, 64>(
            esimd::block_load<float, 64>(qr + static_cast<size_t>(r) * q_stride + h * kDim + part * 64, kAlign4));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          b.select<8, 32>(g * 256 + h * 2) = v.select<8, 2>(g * 16);
          b.select<8, 32>(g * 256 + h * 2 + 1) = v.select<8, 2>(g * 16 + 1);
        }
      }
#pragma unroll
      for (int g = 0; g < 4; ++g)
        esimd::block_store<bf16, 256>(qp + (static_cast<size_t>(r) * 16 + part * 4 + g) * 256, b.select<256, 1>(g * 256).read());
    }));
    // scores s [row][16 tokens][head][token] and each item's maxima
    step(q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, kItems), sycl::range<2>(1, 16)), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), i = static_cast<int>(it.get_global_id(1));
      esimd::simd<int32_t, 32> j = slots32(sel, r, i * kTok, len0 + r);
      float *mp = mx + (static_cast<size_t>(r) * kItems + i) * kHd;
      esimd::simd_mask<32> off = j < 0;
      if (off.all()) {  // no token of the row here
        esimd::block_store<float, kHd>(mp, esimd::simd<float, kHd>(-1e30f), kAlign16);
        return;
      }
      esimd::simd<int32_t, 32> at = j;
      at.merge(0, off);
      esimd::simd<float, 4 * 128> acc(0.0f);
      for (int d = 0; d < 4; ++d) {
        esimd::simd<bf16, 4 * 256> b;
#pragma unroll
        for (int g = 0; g < 4; ++g) b.select<256, 1>(g * 256) = esimd::block_load<bf16, 256>(qp + (static_cast<size_t>(r) * 16 + d * 4 + g) * 256);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          esimd::simd<int8_t, 512> k;
#pragma unroll
          for (int m = 0; m < 8; ++m)
            k.select<64, 1>(m * 64) = esimd::block_load<int8_t, 64>(k_codes + static_cast<size_t>(static_cast<int>(at[u * 8 + m])) * kDim + d * 64,
                                                                     esimd::properties{esimd::alignment<64>});
          esimd::simd<float, 128> part = acc.select<128, 1>(u * 128);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            esimd::simd<bf16, 128> a;
#pragma unroll
            for (int m = 0; m < 8; ++m) a.select<16, 1>(m * 16) = to_bf16<16>(k.select<16, 1>(m * 64 + g * 16).read());
            part = dpas8(part, b.select<256, 1>(g * 256).read(), a);
          }
          acc.select<128, 1>(u * 128) = part;
        }
      }
      esimd::simd<float, 32> ks = esimd::gather<float, 32>(k_scale, esimd::simd<uint32_t, 32>(at) * 4u);
      ks *= 0.0625f;  // 1 / sqrt(256)
      esimd::simd<float, kHd> top;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        esimd::simd<float, kSt> t;  // [head][16 tokens]
#pragma unroll
        for (int h = 0; h < kHd; ++h) {
          esimd::simd<float, 16> v = acc.select<16, 16>(c * 256 + h) * ks.select<16, 1>(c * 16);
          v.merge(-1e30f, off.select<16, 1>(c * 16));
          t.template select<16, 1>(h * 16) = v;
          const float m = esimd::hmax<float>(v);
          top[h] = c ? (static_cast<float>(top[h]) > m ? static_cast<float>(top[h]) : m) : m;
        }
        esimd::block_store<float, kSt>(s + (static_cast<size_t>(r) * (kSel / 16) + i * 2 + c) * kSt, t);
      }
      esimd::block_store<float, kHd>(mp, top, kAlign16);
    }));
    // P x the V scales over s, as two bf16 terms [2][head][16 tokens]; each item's share of the rows' sums
    step(q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, kPItems), sycl::range<2>(1, kPItems)), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), i = static_cast<int>(it.get_global_id(1));
      esimd::simd<float, kHd> top(-1e30f), l(0.0f);
      for (int c = 0; c < kItems; c += 8) {
        esimd::simd<float, 8 * kHd> m = esimd::block_load<float, 8 * kHd>(mx + (static_cast<size_t>(r) * kItems + c) * kHd);
#pragma unroll
        for (int e = 0; e < 8; ++e) top = esimd::max<float>(top, m.template select<kHd, 1>(e * kHd).read());
      }
      constexpr int kSteps = kSel / 16 / kPItems;
      for (int c = i * kSteps; c < (i + 1) * kSteps; c += 2) {
        if (!sel && c * 16 >= len0 + r) break;
        esimd::simd<int32_t, 32> j = slots32(sel, r, c * 16, len0 + r);
        esimd::simd<int32_t, 32> at = j;
        at.merge(0, j < 0);
        esimd::simd<float, 32> vs = esimd::gather<float, 32>(v_scale, esimd::simd<uint32_t, 32>(at) * 4u);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float *sp = s + (static_cast<size_t>(r) * (kSel / 16) + c + e) * kSt;
          esimd::simd<float, kSt> x = esimd::block_load<float, kSt>(sp);
          esimd::simd<bf16, 2 * kSt> p;
#pragma unroll
          for (int h = 0; h < kHd; ++h) {
            esimd::simd<float, 16> v = esimd::exp(x.template select<16, 1>(h * 16) - static_cast<float>(top[h]));
            v.merge(0.0f, j.select<16, 1>(e * 16) < 0);
            l[h] += esimd::reduce<float>(v, std::plus<>());
            v *= vs.select<16, 1>(e * 16);
            esimd::simd<bf16, 16> hi = v;
            p.template select<16, 1>(h * 16) = hi;
            p.template select<16, 1>(kSt + h * 16) = esimd::simd<bf16, 16>(v - esimd::simd<float, 16>(hi));
          }
          esimd::block_store<bf16, 2 * kSt>(reinterpret_cast<bf16 *>(sp), p);
        }
      }
      esimd::block_store<float, kHd>(sum + (static_cast<size_t>(r) * kPItems + i) * kHd, l, kAlign16);
    }));
    step(q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, kDItems), sycl::range<2>(1, kDItems)), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), d0 = static_cast<int>(it.get_global_id(1)) * 64;
      const int len = len0 + r, steps = (lesser(len, kSel) + 15) / 16;
      esimd::simd<float, 4 * kSt> o(0.0f);  // [16 dims][head][dim]
      esimd::simd<int32_t, 32> at;
      for (int c = 0; c < steps; ++c) {
        if ((c & 1) == 0) {
          at = slots32(sel, r, c * 16, len);
          at.merge(0, at < 0);
        }
        esimd::simd<int8_t, 1024> v;
#pragma unroll
        for (int m = 0; m < 16; ++m)
          v.select<64, 1>(m * 64) = esimd::block_load<int8_t, 64>(v_codes + static_cast<size_t>(static_cast<int>(at[(c & 1) * 16 + m])) * kDim + d0,
                                                                   esimd::properties{esimd::alignment<64>});
        esimd::simd<bf16, 2 * kSt> p =
            esimd::block_load<bf16, 2 * kSt>(reinterpret_cast<const bf16 *>(s + (static_cast<size_t>(r) * (kSel / 16) + c) * kSt));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          esimd::simd<bf16, 256> b;
#pragma unroll
          for (int m = 0; m < 16; ++m) b.select<16, 2>(m / 2 * 32 + m % 2) = to_bf16<16>(v.select<16, 1>(m * 64 + g * 16).read());
          esimd::simd<float, kSt> a = o.template select<kSt, 1>(g * kSt);
          a = xmx::dpas<8, kHd, float, float, bf16, bf16>(a, b, esimd::simd<bf16, kSt>(p.template select<kSt, 1>(0)));
          a = xmx::dpas<8, kHd, float, float, bf16, bf16>(a, b, esimd::simd<bf16, kSt>(p.template select<kSt, 1>(kSt)));
          o.template select<kSt, 1>(g * kSt) = a;
        }
      }
      esimd::simd<float, kPItems * kHd> l = esimd::block_load<float, kPItems * kHd>(sum + static_cast<size_t>(r) * kPItems * kHd);
#pragma unroll
      for (int h = 0; h < kHd; ++h) {
        const float inv = 1.0f / esimd::reduce<float>(l.template select<kPItems, kHd>(h).read(), std::plus<>());
        esimd::simd<bf16, 64> y;
#pragma unroll
        for (int g = 0; g < 4; ++g) y.select<16, 1>(g * 16) = esimd::simd<bf16, 16>(o.template select<16, 1>(g * kSt + h * 16) * inv);
        esimd::block_store<bf16, 64>(o_out + (static_cast<size_t>(r) * kHd + h) * kDim + d0, y);
      }
    }));
  }
  return last;
}

}  // namespace

sycl::event dsa_attn_rows(sycl::queue &q, int rows, int heads, int64_t pos0, const float *query, int q_stride, const int8_t *k_codes,
                          const float *k_scale, const int8_t *v_codes, const float *v_scale, const int32_t *topk_pos,
                          const AttnRowsScratch &sc, bf16 *out, void (*log)(const sycl::queue &, const sycl::event &)) {
  const auto run = heads == 4 ? attn_rows<4> : attn_rows<8>;
  return run(q, rows, pos0, query, q_stride, k_codes, k_scale, v_codes, v_scale, topk_pos, sc, out, log);
}

}  // namespace xenithium::arch::nemochonk
