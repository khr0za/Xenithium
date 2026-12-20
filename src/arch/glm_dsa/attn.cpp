#include "attn.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

#include "../../kernels/attention/topk_wg.hpp"

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using namespace mla;

class GlmDsaPrepK;
sycl::event launch_prep(sycl::queue &q, const MlaDsaDims &d, int rows, const MlaDsaWeights &w, const float *inv_freq,
                        const MlaDsaCache &c, const MlaDsaStep &st, const MlaDsaScratch &sc) {
  const int QR = d.q_rank, K = d.latent, RD = d.rope_dims, KVA = K + RD, AN = QR + KVA;
  const int max_tok = c.max_tokens, rstride = st.stride, seg_rows = st.seg_rows;
  const float eps = d.eps;
  const float *ya = sc.ya, *qn = w.q_norm, *kvn = w.kv_norm;
  const int32_t *rec = st.seg;
  bf16 *qr = sc.qr, *kv_cache = c.kv;
  constexpr int kWg = 128;
  return q.parallel_for<GlmDsaPrepK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), 2 * kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int u = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const auto g = it.get_group();
        const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
        const float *row = ya + static_cast<size_t>(r) * static_cast<size_t>(AN);
        if (u == 0) {
          float ss = 0.0f;
          for (int i = lid; i < QR; i += kWg) ss += row[i] * row[i];
          ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
          const float inv = sycl::rsqrt(ss / static_cast<float>(QR) + eps);
          bf16 *dst = qr + static_cast<size_t>(r) * static_cast<size_t>(QR);
          for (int i = lid; i < QR; i += kWg) dst[i] = bf16(row[i] * inv * qn[i]);
        } else {
          const float *kv = row + QR;
          float ss = 0.0f;
          for (int i = lid; i < K; i += kWg) ss += kv[i] * kv[i];
          ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
          const float inv = sycl::rsqrt(ss / static_cast<float>(K) + eps);
          bf16 *dst = kv_cache + (static_cast<size_t>(srw.slot) * static_cast<size_t>(max_tok) + static_cast<size_t>(srw.pos)) *
                                     static_cast<size_t>(KVA);
          for (int i = lid; i < K; i += kWg) dst[i] = bf16(kv[i] * inv * kvn[i]);
          const float *kpe = kv + K;
          for (int p = lid; p < RD / 2; p += kWg) {
            float y0, y1;
            rotate(kpe[2 * p], kpe[2 * p + 1], srw.pos, inv_freq[p], y0, y1);
            dst[K + 2 * p] = bf16(y0);
            dst[K + 2 * p + 1] = bf16(y1);
          }
        }
      });
}

// Lightning indexer prep:
//   unit 0: LayerNorm(ik) -> normal RoPE on [0..rope_dims) -> Hadamard(128x128) -> idx_cache[slot][pos]; scale iw
//   units 1..idx_heads: normal RoPE on [0..rope_dims) of iq[h] -> Hadamard(128x128) -> iq_rot[r][h]
class GlmDsaIdxPrepK;
sycl::event launch_idx_prep(sycl::queue &q, const MlaDsaDims &d, int rows, const MlaDsaWeights &w, const float *inv_freq,
                            const float *hadamard, const MlaDsaCache &c, const MlaDsaStep &st, const MlaDsaScratch &sc) {
  const int IH = d.idx_heads, ID = d.idx_dim, RD = d.rope_dims, IKP = ID + IH;
  const int max_tok = c.max_tokens, rstride = st.stride, seg_rows = st.seg_rows;
  const float ieps = d.idx_eps;
  const int units = st.pos_bound > d.idx_topk ? 1 + IH : 1;
  const float *yikp = sc.yikp, *yiq = sc.yiq, *ikw = w.ik_w, *ikb = w.ik_b;
  const int32_t *rec = st.seg;
  bf16 *ik_cache = c.ik, *iq_rot = sc.iq_rot;
  float *iw_out = sc.iw;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> tmp(sycl::range<1>(static_cast<size_t>(ID)), h);
    h.parallel_for<GlmDsaIdxPrepK>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(units) * static_cast<size_t>(ID)},
                          {1, static_cast<size_t>(ID)}),
        [=](sycl::nd_item<2> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int u = static_cast<int>(it.get_group(1));
          const int i = static_cast<int>(it.get_local_id(1));
          const auto g = it.get_group();
          const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
          bf16 *dst;
          if (u == 0) {
            const float *row = yikp + static_cast<size_t>(r) * IKP;
            const float v = row[i];
            const float mean = sycl::reduce_over_group(g, v, sycl::plus<float>()) / static_cast<float>(ID);
            const float dv = v - mean;
            const float var = sycl::reduce_over_group(g, dv * dv, sycl::plus<float>()) / static_cast<float>(ID);
            tmp[i] = index_key(dv, var, ieps, ikw[i], ikb[i]);
            if (i < IH) iw_out[r * IH + i] = row[ID + i] * index_scale;
            dst = ik_cache + (static_cast<size_t>(srw.slot) * max_tok + srw.pos) * ID;
          } else {
            if (srw.pos < d.idx_topk) return;
            const size_t off = (static_cast<size_t>(r) * IH + u - 1) * ID;
            tmp[i] = yiq[off + i];
            dst = iq_rot + off;
          }
          sycl::group_barrier(g);
          if (i < RD / 2) {
            float y0, y1;
            rotate(tmp[2 * i], tmp[2 * i + 1], srw.pos, inv_freq[i], y0, y1);
            tmp[2 * i] = y0;
            tmp[2 * i + 1] = y1;
          }
          sycl::group_barrier(g);
          dst[i] = bf16(hadamard_element(hadamard, &tmp[0], i));
        });
  });
}

// DPAS B operand for 16 row-major keys. Each pair of bf16 values is one VNNI word.
inline esimd::simd<bf16, 256> transpose_keys(esimd::simd<bf16, 256> keys) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> src = keys.bit_cast_view<uint32_t>(), dst;
#pragma unroll
  for (int i = 0; i < 8; ++i) dst.select<16, 1>(i * 16) = src.select<16, 8>(i);
  return dst.bit_cast_view<bf16>();
}

// Wkb absorbs the first 192 coordinates of each 256-wide Q into 512 dimensions.
// Wvb expands the attended latent to 256. Each item owns a 64-column slice of 16 outputs.
template <int KD, class X>
class GlmDsaHeadK;
template <int KD, class X>
void head_product(sycl::queue &q, int rows, int hq, int n, const bf16 *weights, const X *x, int in_stride,
                  bf16 *y, int out_stride) {
  constexpr int slices = KD / 64;
  const size_t groups = static_cast<size_t>(hq) * (n / 16);
  q.parallel_for<GlmDsaHeadK<KD, X>>(
      sycl::nd_range<2>({static_cast<size_t>((rows + 7) / 8), groups * slices}, {1, slices}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<slices * 128 * 4>();
        const int r0 = static_cast<int>(it.get_group(0)) * 8;
        const int first = static_cast<int>(it.get_group(1)) * 16;
        const int h = first / n, o = first % n;
        const int slice = static_cast<int>(it.get_local_id(1));
        esimd::simd<float, 128> block(0.f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = slice * 64 + j * 16;
          esimd::simd<bf16, 256> wk;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            wk.template select<16, 1>(i * 16) = esimd::block_load<bf16, 16>(weights + (first + i) * KD + col);
          esimd::simd<bf16, 128> a(0.f);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (r0 + i < rows)
              a.template select<16, 1>(i * 16) = esimd::block_load<X, 16>(x + ((r0 + i) * hq + h) * in_stride + col);
          block = xmx::dpas<8, 8, float, float, bf16, bf16>(block, transpose_keys(wk), a);
        }
        esimd::slm_block_store<float, 128>(slice * 128 * 4, block);
        esimd::barrier();
        if (slice != 0) return;
#pragma unroll
        for (int i = 1; i < slices; ++i) block += esimd::slm_block_load<float, 128>(i * 128 * 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (r0 + i < rows) {
            const esimd::simd<float, 16> v = block.template select<16, 1>(i * 16);
            esimd::block_store<bf16, 16>(y + ((r0 + i) * hq + h) * out_stride + o, esimd::simd<bf16, 16>(v));
          }
        }
      });
}

class GlmDsaRopeK;
void launch_q_rope(sycl::queue &q, int rows, int hq, const float *inv_freq, const MlaDsaStep &st, const MlaDsaScratch &sc) {
  q.parallel_for<GlmDsaRopeK>(sycl::range<2>(rows * hq, rope / 2), [=](sycl::id<2> id) {
    const int rh = static_cast<int>(id[0]), pair = static_cast<int>(id[1]);
    const auto srw = k::seg_row(st.seg, st.stride, st.seg_rows, rh / hq);
    const float *src = sc.yq + rh * 256 + 192 + 2 * pair;
    bf16 *dst = sc.qabs + rh * width + latent + 2 * pair;
    float a, b;
    rotate(src[0], src[1], srw.pos, inv_freq[pair], a, b);
    dst[0] = bf16(a);
    dst[1] = bf16(b);
  });
}

// One group handles the 32 index heads and 16 causal tokens. Reduce in head order
// on all cards so a near tie cannot cause different TP ranks to attend to different keys.
class GlmDsaIdxScoreK;
void launch_idx_score(sycl::queue &q, int rows, int topk, const MlaDsaCache &c, const MlaDsaStep &st,
                      const MlaDsaScratch &sc) {
  const size_t chunks = (st.pos_bound + 15) / 16;
  q.parallel_for<GlmDsaIdxScoreK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), chunks * 4}, {1, 4}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<32 * 16 * 4>();
        const int r = static_cast<int>(it.get_group(0)), t0 = static_cast<int>(it.get_group(1)) * 16;
        const int h0 = static_cast<int>(it.get_local_id(1)) * 8;
        const auto srw = k::seg_row(st.seg, st.stride, st.seg_rows, r);
        if (srw.pos < topk || t0 > srw.pos) return;
        const bf16 *keys = c.ik + (static_cast<size_t>(srw.slot) * c.max_tokens + t0) * 128;
        const bf16 *queries = sc.iq_rot + (r * 32 + h0) * 128;
        esimd::simd<float, 128> dots(0.f);
#pragma unroll 2
        for (int j = 0; j < 128; j += 16) {
          esimd::simd<bf16, 256> kt;
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            const int token = t0 + t <= srw.pos ? t : 0;
            kt.select<16, 1>(t * 16) = esimd::block_load<bf16, 16>(keys + token * 128 + j);
          }
          esimd::simd<bf16, 128> qt;
#pragma unroll
          for (int h = 0; h < 8; ++h) qt.select<16, 1>(h * 16) = esimd::block_load<bf16, 16>(queries + h * 128 + j);
          dots = xmx::dpas<8, 8, float, float, bf16, bf16>(dots, transpose_keys(kt), qt);
        }
        const esimd::simd<float, 8> weight = esimd::block_load<float, 8>(sc.iw + r * 32 + h0);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          esimd::simd<float, 16> v;
#pragma unroll
          for (int t = 0; t < 16; ++t) v[t] = index_term(dots[h * 16 + t], weight[h]);
          esimd::slm_block_store<float, 16>((h0 + h) * 16 * 4, v);
        }
        esimd::barrier();
        if (h0 != 0) return;
        esimd::simd<float, 16> total(0.f);
#pragma unroll
        for (int h = 0; h < 32; ++h) total += esimd::slm_block_load<float, 16>(h * 16 * 4);
        float *dst = sc.idx_scores + static_cast<size_t>(r) * c.max_tokens + t0;
        if (t0 + 15 <= srw.pos) esimd::block_store<float, 16>(dst, total);
        else {
          const esimd::simd<uint32_t, 16> ix(0u, 1u);
          esimd::scatter<float, 16>(dst, ix * 4u, total, ix <= static_cast<uint32_t>(srw.pos - t0));
        }
      });
}

class GlmDsaIdxTopkK;
void launch_idx_topk(sycl::queue &q, int rows, int topk, const MlaDsaCache &c, const MlaDsaStep &st,
                     const MlaDsaScratch &sc) {
  constexpr int wg = k::topk::kSelItems;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    h.parallel_for<GlmDsaIdxTopkK>(sycl::nd_range<1>(rows * wg, wg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const auto srw = k::seg_row(st.seg, st.stride, st.seg_rows, r);
      if (srw.pos < topk) return;
      const float *scores = sc.idx_scores + static_cast<size_t>(r) * c.max_tokens;
      k::topk::topk_wg<true>(
          it, {&hist[0], &sh[0]}, srw.pos + 1, [](int) { return true; },
          [&](int t) { return score_key(scores[t]); }, [](int t) { return t; }, topk,
          sc.sel + static_cast<size_t>(r) * topk, sc.sel_n + r);
    });
  });
}

// One work-group per (row, 8 heads, 64 tokens). All 36 items contribute 16 QK dimensions.
// The first 32 also use their latent values for PV. The final four hold only RoPE coordinates.
class GlmDsaAttnK;
void launch_attn(sycl::queue &q, int hq, int rows, int topk, const MlaDsaCache &c, const MlaDsaStep &st,
                 const MlaDsaScratch &sc) {
  constexpr int items = width / 16, subtiles = tile / 16;
  constexpr int partial = tile, logits = partial + items * 128, probs = logits + 8 * tile;
  const int tiles = (std::min(topk, st.pos_bound) + tile - 1) / tile;
  q.parallel_for<GlmDsaAttnK>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hq / 8), static_cast<size_t>(tiles * items)},
                        {1, 1, items}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<(probs + 8 * tile) * 4>();
        const int r = static_cast<int>(it.get_group(0)), h0 = static_cast<int>(it.get_group(1)) * 8;
        const int ti = static_cast<int>(it.get_group(2)), i = static_cast<int>(it.get_local_id(2));
        const int t0 = ti * tile;
        const auto srw = k::seg_row(st.seg, st.stride, st.seg_rows, r);
        const bool sparse = srw.pos >= topk;
        const int count = sparse ? sc.sel_n[r] : srw.pos + 1;
        if (t0 >= count) return;
        const int nt = count - t0 < tile ? count - t0 : tile;
        const size_t head0 = static_cast<size_t>(r) * hq + h0;
        const bf16 *kv = c.kv + static_cast<size_t>(srw.slot) * c.max_tokens * width;
        if (i < tile / 4) {
          esimd::simd<int32_t, 4> ids;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int t = i * 4 + j;
            const int ix = t0 + (t < nt ? t : nt - 1);
            ids[j] = sparse ? sc.sel[r * topk + ix] : ix;
          }
          esimd::slm_block_store<int32_t, 4>(i * 16, ids);
        }
        esimd::barrier();
        esimd::simd<bf16, 128> qa;
#pragma unroll
        for (int h = 0; h < 8; ++h)
          qa.select<16, 1>(h * 16) = esimd::block_load<bf16, 16>(sc.qabs + (head0 + h) * width + i * 16);
        esimd::simd<bf16, 256> kt[subtiles];
#pragma unroll
        for (int s = 0; s < subtiles; ++s) {
          if (s * 16 < nt) {
            const esimd::simd<int32_t, 16> ids = esimd::slm_block_load<int32_t, 16>(s * 16 * 4);
#pragma unroll
            for (int j = 0; j < 16; ++j)
              kt[s].select<16, 1>(j * 16) = esimd::block_load<bf16, 16>(kv + static_cast<size_t>(ids[j]) * width + i * 16);
            esimd::simd<float, 128> dot(0.f);
            dot = xmx::dpas<8, 8, float, float, bf16, bf16>(dot, transpose_keys(kt[s]), qa);
            esimd::slm_block_store<float, 128>((partial + i * 128) * 4, dot);
            esimd::barrier();
            if (i < 32) {
              esimd::simd<float, 4> acc(0.f);
#pragma unroll
              for (int j = 0; j < items; ++j) acc += esimd::slm_block_load<float, 4>((partial + j * 128 + i * 4) * 4);
              esimd::slm_block_store<float, 4>((logits + (i / 4) * tile + s * 16 + (i % 4) * 4) * 4, acc * qk_scale);
            }
            esimd::barrier();
          }
        }

        float *part = sc.part + (head0 * max_tiles + ti) * part_stride;
        if (i < 8) {
          esimd::simd<float, tile> scores = esimd::slm_block_load<float, tile>((logits + i * tile) * 4);
          const esimd::simd<int32_t, tile> idx(0, 1);
          scores.merge(esimd::simd<float, tile>(-INFINITY), idx >= nt);
          const float peak = esimd::hmax<float>(scores);
          esimd::simd<float, tile> p = esimd::exp(scores - peak);
          p.merge(esimd::simd<float, tile>(0.f), idx >= nt);
          esimd::slm_block_store<float, tile>((probs + i * tile) * 4, p);
          esimd::simd<float, 2> stats;
          stats[0] = peak;
          stats[1] = esimd::reduce<float>(p, std::plus<>());
          esimd::block_store<float, 2>(part + i * max_tiles * part_stride + latent, stats);
        }
        esimd::barrier();
        if (i >= latent / 16) return;
        esimd::simd<float, 128> out(0.f);
#pragma unroll
        for (int s = 0; s < subtiles; ++s) {
          if (s * 16 < nt) {
            esimd::simd<bf16, 256> values;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              values.select<16, 2>(j * 32) = kt[s].select<16, 1>(j * 32);
              values.select<16, 2>(j * 32 + 1) = kt[s].select<16, 1>(j * 32 + 16);
            }
            esimd::simd<float, 128> p;
#pragma unroll
            for (int h = 0; h < 8; ++h) p.select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>((probs + h * tile + s * 16) * 4);
            // Two bf16 terms retain the low bits of the softmax probabilities in the DPAS product.
            const esimd::simd<bf16, 128> hi = p;
            const esimd::simd<bf16, 128> lo = p - esimd::simd<float, 128>(hi);
            out = xmx::dpas<8, 8, float, float, bf16, bf16>(out, values, hi);
            out = xmx::dpas<8, 8, float, float, bf16, bf16>(out, values, lo);
          }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
          esimd::block_store<float, 16>(part + h * max_tiles * part_stride + i * 16, out.select<16, 1>(h * 16));
      });
}

class GlmDsaMergeK;
void launch_merge(sycl::queue &q, int hq, int rows, int topk, const MlaDsaStep &st, const MlaDsaScratch &sc) {
  q.parallel_for<GlmDsaMergeK>(sycl::nd_range<2>({static_cast<size_t>(rows * hq), latent}, {1, latent}),
      [=](sycl::nd_item<2> it) {
        const int rh = static_cast<int>(it.get_group(0)), dim = static_cast<int>(it.get_local_id(1));
        const auto srw = k::seg_row(st.seg, st.stride, st.seg_rows, rh / hq);
        const int count = srw.pos >= topk ? sc.sel_n[rh / hq] : srw.pos + 1;
        const float *part = sc.part + static_cast<size_t>(rh) * max_tiles * part_stride;
        sc.ol[rh * latent + dim] = bf16(merge_tiles(part, (count + tile - 1) / tile, dim));
      });
}

}  // namespace

sycl::event mla_dsa_decode(sycl::queue &q, const MlaDsaDims &d, int hq, int rows, const bf16 *x, const MlaDsaWeights &w,
                           const float *inv_freq, const float *hadamard, const MlaDsaCache &c, const MlaDsaStep &step,
                           const MlaDsaScratch &sc, const k::PairWire *wire, int wire_parity, bf16 *out) {
  if (rows < 1 || rows > k::kStepRows32) throw std::invalid_argument("glm_dsa mla_dsa_decode: rows must be 1..32");
  if (step.pos_bound < 1 || step.pos_bound > c.max_tokens)
    throw std::invalid_argument("glm_dsa mla_dsa_decode: invalid position bound");
  if (hq < 8 || hq % 8 || d.latent != mla::latent || d.qk_dim != 256 || d.v_dim != 256 || d.rope_dims != mla::rope ||
      d.idx_dim != 128 || d.idx_heads != 32 || d.idx_topk < 1 || d.idx_topk > mla::max_tiles * mla::tile)
    throw std::invalid_argument("glm_dsa mla_dsa_decode: incompatible GLM-5.3 Full attention dimensions");

  k::dense_gemm(q, rows, x, w.a, sc.ya);
  launch_prep(q, d, rows, w, inv_freq, c, step, sc);
  k::dense_gemm(q, rows, sc.qr, w.qb, sc.yq);
  head_product<192>(q, rows, hq, mla::latent, w.kb, sc.yq, d.qk_dim, sc.qabs, mla::width);
  launch_q_rope(q, rows, hq, inv_freq, step, sc);

  const bool select = step.pos_bound > d.idx_topk;
  if (w.full_indexer) {
    k::dense_gemm(q, rows, x, w.ikp, sc.yikp);
    if (select) k::dense_gemm(q, rows, sc.qr, w.iqb, sc.yiq);
    launch_idx_prep(q, d, rows, w, inv_freq, hadamard, c, step, sc);
    if (select) {
      launch_idx_score(q, rows, d.idx_topk, c, step, sc);
      launch_idx_topk(q, rows, d.idx_topk, c, step, sc);
    }
  }

  launch_attn(q, hq, rows, d.idx_topk, c, step, sc);
  launch_merge(q, hq, rows, d.idx_topk, step, sc);
  head_product<512>(q, rows, hq, d.v_dim, w.vb, sc.ol, mla::latent, sc.attn, d.v_dim);
  k::dense_gemm(q, rows, sc.attn, w.o, sc.partial);
  return k::pair_reduce(q, rows, d.hidden, sc.partial, wire, wire_parity, out);
}

}  // namespace xenithium::arch::glm_dsa
