#include "attn.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

// Normal paired RoPE (LLAMA_ROPE_TYPE_NORM): rotates consecutive pairs (2*i, 2*i+1) for i < rope_dims/2.
inline void apply_rope_pair(float x0, float x1, int pos, float inv_f, float &y0, float &y1) {
  const float ang = static_cast<float>(pos) * inv_f;
  const float cs = sycl::cos(ang), sn = sycl::sin(ang);
  y0 = x0 * cs - x1 * sn;
  y1 = x0 * sn + x1 * cs;
}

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
            apply_rope_pair(kpe[2 * p], kpe[2 * p + 1], srw.pos, inv_freq[p], y0, y1);
            dst[K + 2 * p] = bf16(y0);
            dst[K + 2 * p + 1] = bf16(y1);
          }
        }
      });
}

// Per (row, head): absorb q_nope [192] via Wkb[h][512][192] -> q_abs[0..511], and RoPE q_pe [64] -> q_abs[512..575].
class GlmDsaAbsorbRopeK;
sycl::event launch_absorb_rope(sycl::queue &q, const MlaDsaDims &d, int hq, int rows, const MlaDsaWeights &w,
                               const float *inv_freq, const MlaDsaStep &st, const MlaDsaScratch &sc) {
  const int K = d.latent, DN = d.qk_nope(), RD = d.rope_dims, D = d.qk_dim, KVA = K + RD;
  const int rstride = st.stride, seg_rows = st.seg_rows;
  const float *yq = sc.yq;
  const bf16 *kb = w.kb;
  const int32_t *rec = st.seg;
  bf16 *qabs = sc.qabs;
  constexpr int kWg = 128;
  return q.parallel_for<GlmDsaAbsorbRopeK>(
      sycl::nd_range<2>({static_cast<size_t>(rows) * static_cast<size_t>(hq), kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
        const int rh = static_cast<int>(it.get_group(0));
        const int r = rh / hq, h = rh % hq;
        const int lid = static_cast<int>(it.get_local_id(1));
        const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
        const float *qh = yq + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(h)) * static_cast<size_t>(D);
        bf16 *dst = qabs + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(h)) * static_cast<size_t>(KVA);
        const bf16 *wkb = kb + static_cast<size_t>(h) * static_cast<size_t>(K) * static_cast<size_t>(DN);
        for (int o = lid; o < K; o += kWg) {
          const bf16 *wrow = wkb + static_cast<size_t>(o) * static_cast<size_t>(DN);
          float acc = 0.0f;
          for (int i = 0; i < DN; ++i) acc += static_cast<float>(wrow[i]) * static_cast<float>(bf16(qh[i]));
          dst[o] = bf16(acc);
        }
        const float *qpe = qh + DN;
        for (int p = lid; p < RD / 2; p += kWg) {
          float y0, y1;
          apply_rope_pair(qpe[2 * p], qpe[2 * p + 1], srw.pos, inv_freq[p], y0, y1);
          dst[K + 2 * p] = bf16(y0);
          dst[K + 2 * p + 1] = bf16(y1);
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
  const float iw_scale = 1.0f / std::sqrt(static_cast<float>(IH * ID));
  const float *yikp = sc.yikp, *yiq = sc.yiq, *ikw = w.ik_w, *ikb = w.ik_b;
  const int32_t *rec = st.seg;
  bf16 *ik_cache = c.ik, *iq_rot = sc.iq_rot;
  float *iw_out = sc.iw;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> tmp(sycl::range<1>(static_cast<size_t>(ID)), h);
    h.parallel_for<GlmDsaIdxPrepK>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(1 + IH) * static_cast<size_t>(ID)},
                          {1, static_cast<size_t>(ID)}),
        [=](sycl::nd_item<2> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int u = static_cast<int>(it.get_group(1));
          const int i = static_cast<int>(it.get_local_id(1));
          const auto g = it.get_group();
          const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
          if (u == 0) {
            const float *row = yikp + static_cast<size_t>(r) * static_cast<size_t>(IKP);
            const float v = row[i];
            const float mean = sycl::reduce_over_group(g, v, sycl::plus<float>()) / static_cast<float>(ID);
            const float dv = v - mean;
            const float var = sycl::reduce_over_group(g, dv * dv, sycl::plus<float>()) / static_cast<float>(ID);
            tmp[i] = dv * sycl::rsqrt(var + ieps) * ikw[i] + ikb[i];
            if (i < IH) iw_out[static_cast<size_t>(r) * static_cast<size_t>(IH) + i] = row[ID + i] * iw_scale;
            sycl::group_barrier(g);
            if (i < RD / 2) {
              float y0, y1;
              apply_rope_pair(tmp[2 * i], tmp[2 * i + 1], srw.pos, inv_freq[i], y0, y1);
              tmp[2 * i] = y0;
              tmp[2 * i + 1] = y1;
            }
            sycl::group_barrier(g);
            float acc = 0.0f;
            const float *hrow = hadamard + static_cast<size_t>(i) * static_cast<size_t>(ID);
            for (int j = 0; j < ID; ++j) acc += hrow[j] * tmp[j];
            bf16 *dst = ik_cache + (static_cast<size_t>(srw.slot) * static_cast<size_t>(max_tok) + static_cast<size_t>(srw.pos)) *
                                       static_cast<size_t>(ID);
            dst[i] = bf16(acc);
          } else {
            const int head = u - 1;
            const float *qrow = yiq + (static_cast<size_t>(r) * static_cast<size_t>(IH) + static_cast<size_t>(head)) *
                                          static_cast<size_t>(ID);
            tmp[i] = qrow[i];
            sycl::group_barrier(g);
            if (i < RD / 2) {
              float y0, y1;
              apply_rope_pair(tmp[2 * i], tmp[2 * i + 1], srw.pos, inv_freq[i], y0, y1);
              tmp[2 * i] = y0;
              tmp[2 * i + 1] = y1;
            }
            sycl::group_barrier(g);
            float acc = 0.0f;
            const float *hrow = hadamard + static_cast<size_t>(i) * static_cast<size_t>(ID);
            for (int j = 0; j < ID; ++j) acc += hrow[j] * tmp[j];
            iq_rot[(static_cast<size_t>(r) * static_cast<size_t>(IH) + static_cast<size_t>(head)) * static_cast<size_t>(ID) + i] =
                bf16(acc);
          }
        });
  });
}

// Score every causal token t <= pos: score[r][t] = sum_{h=0..IH-1} max(dot(iq_rot[r][h], ik_cache[slot][t]), 0) * iw[r][h].
class GlmDsaIdxScoreK;
sycl::event launch_idx_score(sycl::queue &q, const MlaDsaDims &d, int rows, const MlaDsaCache &c, const MlaDsaStep &st,
                             const MlaDsaScratch &sc) {
  const int IH = d.idx_heads, ID = d.idx_dim, max_tok = c.max_tokens;
  const int bound = st.pos_bound, rstride = st.stride, seg_rows = st.seg_rows;
  const bf16 *iq_rot = sc.iq_rot, *ik_cache = c.ik;
  const float *iw = sc.iw;
  const int32_t *rec = st.seg;
  float *scores = sc.idx_scores;
  return q.parallel_for<GlmDsaIdxScoreK>(
      sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(bound)), [=](sycl::id<2> idx) {
        const int r = static_cast<int>(idx[0]);
        const int t = static_cast<int>(idx[1]);
        const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
        float *srow = scores + static_cast<size_t>(r) * static_cast<size_t>(max_tok);
        if (t > srw.pos) {
          srow[t] = -std::numeric_limits<float>::infinity();
          return;
        }
        const bf16 *krow = ik_cache + (static_cast<size_t>(srw.slot) * static_cast<size_t>(max_tok) + static_cast<size_t>(t)) *
                                          static_cast<size_t>(ID);
        const bf16 *qbase = iq_rot + static_cast<size_t>(r) * static_cast<size_t>(IH * ID);
        const float *wrow = iw + static_cast<size_t>(r) * static_cast<size_t>(IH);
        float total = 0.0f;
        for (int h = 0; h < IH; ++h) {
          const bf16 *qh = qbase + static_cast<size_t>(h) * static_cast<size_t>(ID);
          float dot = 0.0f;
          for (int i = 0; i < ID; ++i) dot += static_cast<float>(qh[i]) * static_cast<float>(krow[i]);
          if (dot > 0.0f) total += dot * wrow[h];
        }
        srow[t] = total;
      });
}

// Select top-k causal token indices per row (deterministic tie-break: lower token index wins).
class GlmDsaIdxTopkK;
sycl::event launch_idx_topk(sycl::queue &q, const MlaDsaDims &d, int rows, const MlaDsaCache &c, const MlaDsaStep &st,
                            const MlaDsaScratch &sc) {
  const int topk = d.idx_topk, max_tok = c.max_tokens;
  const int rstride = st.stride, seg_rows = st.seg_rows;
  const float *scores = sc.idx_scores;
  const int32_t *rec = st.seg;
  int32_t *sel = sc.sel, *sel_n = sc.sel_n;
  return q.parallel_for<GlmDsaIdxTopkK>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
    const int r = static_cast<int>(idx[0]);
    const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
    const int n = srw.pos + 1;
    int32_t *out = sel + static_cast<size_t>(r) * static_cast<size_t>(topk);
    if (n <= topk) {
      sel_n[r] = n;
      for (int t = 0; t < n; ++t) out[t] = t;
      return;
    }
    sel_n[r] = topk;
    const float *srow = scores + static_cast<size_t>(r) * static_cast<size_t>(max_tok);
    // Min-heap of size topk over (score, -index) so lowest score (or largest index on tie) is at root 0.
    auto worse = [&](int32_t a, int32_t b) {
      const float sa = srow[a], sb = srow[b];
      return sa != sb ? (sa < sb) : (a > b);
    };
    for (int i = 0; i < topk; ++i) out[i] = i;
    auto sift = [&](int i) {
      while (true) {
        int best = i;
        const int l = 2 * i + 1, ri = 2 * i + 2;
        if (l < topk && worse(out[l], out[best])) best = l;
        if (ri < topk && worse(out[ri], out[best])) best = ri;
        if (best == i) break;
        const int32_t tmp = out[i];
        out[i] = out[best];
        out[best] = tmp;
        i = best;
      }
    };
    for (int i = topk / 2 - 1; i >= 0; --i) sift(i);
    for (int t = topk; t < n; ++t) {
      if (worse(out[0], t)) {
        out[0] = t;
        sift(0);
      }
    }
  });
}

// Absorbed MLA attention per (row, head): online softmax over causal (or top-k selected) tokens, output ol [K].
class GlmDsaAttnK;
sycl::event launch_attn(sycl::queue &q, const MlaDsaDims &d, int hq, int rows, bool use_sel, const MlaDsaCache &c,
                        const MlaDsaStep &st, const MlaDsaScratch &sc) {
  const int K = d.latent, RD = d.rope_dims, KVA = K + RD, topk = d.idx_topk, max_tok = c.max_tokens;
  const int rstride = st.stride, seg_rows = st.seg_rows;
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d.qk_dim));
  const bf16 *qabs = sc.qabs, *kv_cache = c.kv;
  const int32_t *rec = st.seg, *sel = sc.sel, *sel_n = sc.sel_n;
  bf16 *ol = sc.ol;
  constexpr int kWg = 128;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> acc(sycl::range<1>(static_cast<size_t>(K)), h);
    h.parallel_for<GlmDsaAttnK>(
        sycl::nd_range<2>({static_cast<size_t>(rows) * static_cast<size_t>(hq), kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
          const int rh = static_cast<int>(it.get_group(0));
          const int r = rh / hq, head = rh % hq;
          const int lid = static_cast<int>(it.get_local_id(1));
          const auto g = it.get_group();
          const k::SegRow srw = k::seg_row(rec, rstride, seg_rows, r);
          const bf16 *qh = qabs + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(head)) *
                                      static_cast<size_t>(KVA);
          const bf16 *slot_kv = kv_cache + static_cast<size_t>(srw.slot) * static_cast<size_t>(max_tok) * static_cast<size_t>(KVA);
          const int n_att = use_sel ? sel_n[r] : (srw.pos + 1);
          const int32_t *srow = use_sel ? (sel + static_cast<size_t>(r) * static_cast<size_t>(topk)) : nullptr;

          for (int i = lid; i < K; i += kWg) acc[i] = 0.0f;
          float m_val = -std::numeric_limits<float>::infinity();
          float l_sum = 0.0f;
          for (int idx = 0; idx < n_att; ++idx) {
            const int t = use_sel ? srow[idx] : idx;
            const bf16 *kt = slot_kv + static_cast<size_t>(t) * static_cast<size_t>(KVA);
            float part = 0.0f;
            for (int i = lid; i < KVA; i += kWg) part += static_cast<float>(qh[i]) * static_cast<float>(kt[i]);
            const float score = sycl::reduce_over_group(g, part, sycl::plus<float>()) * kq_scale;
            const float m_new = sycl::fmax(m_val, score);
            const float alpha = m_val == -std::numeric_limits<float>::infinity() ? 0.0f : sycl::exp(m_val - m_new);
            const float p = sycl::exp(score - m_new);
            l_sum = l_sum * alpha + p;
            for (int i = lid; i < K; i += kWg) acc[i] = acc[i] * alpha + p * static_cast<float>(kt[i]);
            m_val = m_new;
          }
          const float inv_l = l_sum > 0.0f ? 1.0f / l_sum : 0.0f;
          bf16 *dst = ol + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(head)) * static_cast<size_t>(K);
          for (int i = lid; i < K; i += kWg) dst[i] = bf16(acc[i] * inv_l);
        });
  });
}

// Per (row, head): expand ol [512] via Wvb[h][256][512] -> attn[r][h][0..255].
class GlmDsaExpandK;
sycl::event launch_expand(sycl::queue &q, const MlaDsaDims &d, int hq, int rows, const MlaDsaWeights &w,
                          const MlaDsaScratch &sc) {
  const int K = d.latent, DV = d.v_dim;
  const bf16 *ol = sc.ol, *vb = w.vb;
  bf16 *attn = sc.attn;
  constexpr int kWg = 128;
  return q.parallel_for<GlmDsaExpandK>(
      sycl::nd_range<2>({static_cast<size_t>(rows) * static_cast<size_t>(hq), kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
        const int rh = static_cast<int>(it.get_group(0));
        const int r = rh / hq, h = rh % hq;
        const int lid = static_cast<int>(it.get_local_id(1));
        const bf16 *oh = ol + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(h)) * static_cast<size_t>(K);
        bf16 *dst = attn + (static_cast<size_t>(r) * static_cast<size_t>(hq) + static_cast<size_t>(h)) * static_cast<size_t>(DV);
        const bf16 *wvb = vb + static_cast<size_t>(h) * static_cast<size_t>(DV) * static_cast<size_t>(K);
        for (int o = lid; o < DV; o += kWg) {
          const bf16 *wrow = wvb + static_cast<size_t>(o) * static_cast<size_t>(K);
          float acc = 0.0f;
          for (int i = 0; i < K; ++i) acc += static_cast<float>(wrow[i]) * static_cast<float>(oh[i]);
          dst[o] = bf16(acc);
        }
      });
}

}  // namespace

sycl::event mla_dsa_decode(sycl::queue &q, const MlaDsaDims &d, int hq, int rows, const bf16 *x, const MlaDsaWeights &w,
                           const float *inv_freq, const float *hadamard, const MlaDsaCache &c, const MlaDsaStep &step,
                           const MlaDsaScratch &sc, const k::PairWire *wire, int wire_parity, bf16 *out) {
  if (rows < 1 || rows > k::kStepRows32) throw std::invalid_argument("glm_dsa mla_dsa_decode: rows must be 1..32");
  if (step.pos_bound < rows || step.pos_bound > c.max_tokens)
    throw std::invalid_argument("glm_dsa mla_dsa_decode: pos_bound outside [rows, max_tokens]");

  k::dense_gemm(q, rows, x, w.a, sc.ya);
  launch_prep(q, d, rows, w, inv_freq, c, step, sc);
  k::dense_gemm(q, rows, sc.qr, w.qb, sc.yq);
  launch_absorb_rope(q, d, hq, rows, w, inv_freq, step, sc);

  const bool select = step.pos_bound > d.idx_topk;
  if (w.full_indexer) {
    k::dense_gemm(q, rows, x, w.ikp, sc.yikp);
    k::dense_gemm(q, rows, sc.qr, w.iqb, sc.yiq);
    launch_idx_prep(q, d, rows, w, inv_freq, hadamard, c, step, sc);
    if (select) {
      launch_idx_score(q, d, rows, c, step, sc);
      launch_idx_topk(q, d, rows, c, step, sc);
    }
  }

  launch_attn(q, d, hq, rows, select, c, step, sc);
  launch_expand(q, d, hq, rows, w, sc);
  k::dense_gemm(q, rows, sc.attn, w.o, sc.partial);
  return k::pair_reduce(q, rows, d.hidden, sc.partial, wire, wire_parity, out);
}

}  // namespace xenithium::arch::glm_dsa
