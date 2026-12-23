// Xenithium · DeepSeek-V4.1 CSA host reference (host-only, precise floating point). Sums in double; the values that
// llama.cpp keeps as fp32 tensors are rounded to fp32 at the same points.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "xenithium/kernels/attention/csa_ref.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {

float bfr(float v) { return bf16_value(bf16_bits(v)); }
void bfr(float *v, int n) {
  for (int i = 0; i < n; ++i) v[i] = bfr(v[i]);
}

// y[n] = W[n][k] . x
void matvec(const float *W, const float *x, int n, int k, double *y) {
  for (int r = 0; r < n; ++r) {
    const float *wr = W + static_cast<size_t>(r) * k;
    double s = 0;
    for (int j = 0; j < k; ++j) s += static_cast<double>(wr[j]) * x[j];
    y[r] = s;
  }
}

void rmsnorm(const double *x, const float *w, int n, float eps, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const double inv = 1.0 / std::sqrt(ss / n + static_cast<double>(eps));
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(x[i] * inv * w[i]);
}

// Rotates the adjacent pairs of v[64] (ggml rope NORMAL); inverse = the transpose (ggml_rope_ext_back).
void rotate(float *v, const float *c, const float *s, bool inverse) {
  for (int j = 0; j < kCsaRot / 2; ++j) {
    const double x0 = v[2 * j], x1 = v[2 * j + 1], sn = inverse ? -s[j] : s[j];
    v[2 * j] = static_cast<float>(x0 * c[j] - x1 * sn);
    v[2 * j + 1] = static_cast<float>(x0 * sn + x1 * c[j]);
  }
}

const CsaRope &rope_of(const CsaShape &s, const CsaLayer &L) { return L.ratio ? s.rope_comp : s.rope_plain; }

std::vector<float> qr_of(const CsaShape &s, const CsaRefWeights &w, const float *x, bool bf) {
  std::vector<double> a(s.q_rank);
  matvec(w.q_a, x, s.q_rank, s.hidden, a.data());
  std::vector<float> qr(s.q_rank);
  rmsnorm(a.data(), w.q_norm, s.q_rank, s.eps, qr.data());
  if (bf) bfr(qr.data(), s.q_rank);
  return qr;
}

// The selection of an index source at position p (after the store of this position).
void select(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, const std::vector<float> &qr, CsaRefSeq &st,
            CsaRefTrace *trace, bool bf) {
  const CsaLayer &L = s.layers[layer];
  if (L.ratio == 0 || L.topk_src != layer) return;
  const int p = st.win[layer].n - 1;
  const CsaRefKv &kv = st.kv[L.kv_src];
  const int nv = (p + 1) / L.ratio;
  if (kv.n_rows != nv)
    throw std::logic_error("csa_ref_select: layer " + std::to_string(layer) + " position " + std::to_string(p) + " sees " +
                           std::to_string(kv.n_rows) + " rows of kv source " + std::to_string(L.kv_src) + ", expected " + std::to_string(nv));
  const int IH = kCsaIdxHeads, ID = kCsaIdxDim;

  std::vector<double> iqd(static_cast<size_t>(IH) * ID), iwd(IH);
  matvec(w.iq_b, qr.data(), IH * ID, s.q_rank, iqd.data());
  matvec(w.proj, x, IH, s.hidden, iwd.data());
  std::vector<float> iq(iqd.size()), iw(IH);
  for (size_t i = 0; i < iq.size(); ++i) iq[i] = static_cast<float>(iqd[i]);
  float c[kCsaRot / 2], sn[kCsaRot / 2];
  csa_rope_cs(rope_of(s, L), p, c, sn);
  for (int h = 0; h < IH; ++h) rotate(&iq[static_cast<size_t>(h) * ID + ID - kCsaRot], c, sn, false);
  if (bf) bfr(iq.data(), IH * ID);
  const float iscale = 1.0f / std::sqrt(static_cast<float>(IH * ID));
  for (int h = 0; h < IH; ++h) iw[h] = static_cast<float>(iwd[h]) * iscale;

  std::vector<float> score(nv);
  for (int j = 0; j < nv; ++j) {
    const float *ik = &kv.rows[static_cast<size_t>(j) * kCsaRow + kCsaLat];
    double sc = 0;
    for (int h = 0; h < IH; ++h) {
      double dot = 0;
      for (int d = 0; d < ID; ++d) dot += static_cast<double>(iq[static_cast<size_t>(h) * ID + d]) * ik[d];
      sc += std::max(dot, 0.0) * iw[h];
    }
    score[j] = static_cast<float>(sc);
  }

  CsaRefSel &sel = st.sel[layer];
  sel.blocks.clear();
  std::vector<float> bscore;
  if (layer == s.cand_src && nv > 0) {
    // best score per block of cand_block rows, the newest block pinned (+1e30 as llama.cpp), the top blocks kept
    const int bs = s.cand_block, nb = (nv + bs - 1) / bs;
    bscore.assign(nb, -INFINITY);
    for (int j = 0; j < nv; ++j) bscore[j / bs] = std::max(bscore[j / bs], score[j]);
    bscore[(nv - 1) / bs] += 1e30f;
    sel.blocks = csa_ref_topk(bscore.data(), nb, s.cand_blocks);
  }
  if (s.cand_src >= 0 && s.cand_src < layer) {
    // score inside the candidate source's blocks only. cand_blocks x cand_block >= top_k + cand_block - 1 keeps
    // llama.cpp from picking -inf rows outside the blocks, so the candidates alone decide the selection.
    const CsaRefSel &cs = st.sel[s.cand_src];
    if (cs.pos != p) throw std::logic_error("csa_ref_select: candidate source not selected at this position");
    std::vector<int> cid;
    for (int b : cs.blocks)
      for (int j = b * s.cand_block; j < std::min(nv, (b + 1) * s.cand_block); ++j) cid.push_back(j);
    std::vector<float> cscore(cid.size());
    for (size_t i = 0; i < cid.size(); ++i) cscore[i] = score[cid[i]];
    sel.ids.clear();
    for (int i : csa_ref_topk(cscore.data(), static_cast<int>(cid.size()), s.top_k)) sel.ids.push_back(cid[i]);
  } else {
    sel.ids = csa_ref_topk(score.data(), nv, s.top_k);
  }
  sel.pos = p;
  if (trace) {
    trace->score = std::move(score);
    trace->bscore = std::move(bscore);
  }
}

}  // namespace

CsaRope csa_rope_plain(float base) {
  CsaRope r;
  r.base = base;
  return r;
}

CsaRope csa_rope_yarn(float base, float factor, float beta_fast, float beta_slow, int n_ctx_orig) {
  CsaRope r;
  r.base = base;
  r.freq_scale = 1.0f / factor;
  r.ext_factor = 1.0f;
  r.attn_factor = 1.0f / (1.0f + 0.1f * std::log(1.0f / r.freq_scale));
  r.beta_fast = beta_fast;
  r.beta_slow = beta_slow;
  r.n_ctx_orig = n_ctx_orig;
  return r;
}

// ggml-cpu ops.cpp ggml_rope_cache_init + rope_yarn, ggml.c ggml_rope_yarn_corr_dims (truncated): fp32 throughout,
// theta advanced by repeated multiplication.
void csa_rope_cs(const CsaRope &r, int pos, float *cos32, float *sin32) {
  const float theta_scale = std::pow(r.base, -2.0f / kCsaRot);
  float lo = 0.f, hi = 0.f;
  if (r.ext_factor != 0.0f) {
    const auto corr_dim = [&](float beta) {
      return kCsaRot * std::log(r.n_ctx_orig / (beta * 2 * static_cast<float>(M_PI))) / (2 * std::log(r.base));
    };
    lo = std::max(0.0f, std::floor(corr_dim(r.beta_fast)));
    hi = std::min(static_cast<float>(kCsaRot - 1), std::ceil(corr_dim(r.beta_slow)));
  }
  float theta = static_cast<float>(pos);
  for (int j = 0; j < kCsaRot / 2; ++j) {
    float th = r.freq_scale * theta, ms = r.attn_factor;
    if (r.ext_factor != 0.0f) {
      const float y = (static_cast<float>(j) - lo) / std::max(0.001f, hi - lo);
      const float mix = (1 - std::min(1.0f, std::max(0.0f, y))) * r.ext_factor;
      th = th * (1 - mix) + theta * mix;
      ms *= 1.0f + 0.1f * std::log(1.0f / r.freq_scale);
    }
    cos32[j] = std::cos(th) * ms;
    sin32[j] = std::sin(th) * ms;
    theta *= theta_scale;
  }
}

std::vector<CsaLayer> csa_layers(const std::vector<int> &ratios, const std::vector<int> &kv_sources, const std::vector<int> &index_sources) {
  const int n = static_cast<int>(ratios.size());
  std::vector<CsaLayer> out(n);
  int last_kv = -1, last_idx = -1;
  for (int l = 0; l < n; ++l) {
    const bool is_kv = std::find(kv_sources.begin(), kv_sources.end(), l) != kv_sources.end();
    const bool is_idx = std::find(index_sources.begin(), index_sources.end(), l) != index_sources.end();
    if ((is_kv || is_idx) && ratios[l] == 0) throw std::invalid_argument("csa_layers: source layer " + std::to_string(l) + " has ratio 0");
    if (is_kv) last_kv = l;
    if (is_idx) last_idx = l;
    out[l].ratio = ratios[l];
    if (ratios[l] == 0) continue;
    if (ratios[l] > 2 || last_kv < 0 || last_idx < last_kv || ratios[last_kv] != ratios[l] || ratios[last_idx] != ratios[l])
      throw std::invalid_argument("csa_layers: layer " + std::to_string(l) + " has no kv / index source of its ratio");
    out[l].kv_src = last_kv;
    out[l].topk_src = last_idx;
  }
  return out;
}

std::vector<int> csa_ref_topk(const float *score, int n, int k) {
  std::vector<int> id(n);
  std::iota(id.begin(), id.end(), 0);
  if (n > k) {
    std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return score[a] > score[b]; });
    id.resize(k);
    std::sort(id.begin(), id.end());
  }
  return id;
}

void csa_ref_store(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, CsaRefTrace *trace,
                   const CsaRefOpts &opt) {
  const bool bf = opt.bf16_points;
  const CsaLayer &L = s.layers[layer];
  CsaRefWin &win = st.win[layer];
  const int p = win.n, H = s.hidden, D = kCsaLat;
  float c[kCsaRot / 2], sn[kCsaRot / 2];

  std::vector<double> a(D);
  matvec(w.kv, x, D, H, a.data());
  float *kv = &win.rows[static_cast<size_t>(p % kCsaWin) * D];
  rmsnorm(a.data(), w.kv_norm, D, s.eps, kv);
  csa_rope_cs(rope_of(s, L), p, c, sn);
  rotate(kv + D - kCsaRot, c, sn, false);
  if (bf) bfr(kv, D);
  win.n = p + 1;
  if (trace) {
    trace->kv.assign(kv, kv + D);
    trace->comp.clear();
  }
  if (L.ratio == 0 || L.kv_src != layer) return;

  // compressor: this position's value and gate logits into the open block; the block closes at (p + 1) % ratio == 0
  CsaRefKv &ks = st.kv[layer];
  const int R = L.ratio, slot = p % R;
  if (ks.open_v.empty()) {
    ks.open_v.assign(static_cast<size_t>(R) * D, 0.f);
    ks.open_s.assign(static_cast<size_t>(R) * D, 0.f);
  }
  matvec(w.c_kv, x, D, H, a.data());
  for (int d = 0; d < D; ++d) ks.open_v[static_cast<size_t>(slot) * D + d] = static_cast<float>(a[d]);
  if (R > 1) {
    matvec(w.c_gate, x, D, H, a.data());
    for (int d = 0; d < D; ++d) ks.open_s[static_cast<size_t>(slot) * D + d] = static_cast<float>(a[d]);
  }
  ks.n_open = slot + 1;
  if ((p + 1) % R) return;

  for (int d = 0; d < D; ++d) {
    double mx = -INFINITY;
    for (int j = 0; j < R; ++j) mx = std::max(mx, static_cast<double>(ks.open_s[static_cast<size_t>(j) * D + d]));
    double den = 0, num = 0;
    for (int j = 0; j < R; ++j) {
      const double e = std::exp(ks.open_s[static_cast<size_t>(j) * D + d] - mx);
      den += e;
      num += e * ks.open_v[static_cast<size_t>(j) * D + d];
    }
    a[d] = num / den;
  }
  std::vector<float> row(kCsaRow);
  rmsnorm(a.data(), w.c_norm, D, s.eps, row.data());
  if (trace) trace->comp.assign(row.begin(), row.begin() + D);
  std::vector<double> ik(kCsaIdxDim);
  matvec(w.ik, row.data(), kCsaIdxDim, D, ik.data());
  rmsnorm(ik.data(), w.ik_norm, kCsaIdxDim, s.eps, row.data() + D);
  csa_rope_cs(s.rope_comp, p + 1 - R, c, sn);
  rotate(row.data() + D - kCsaRot, c, sn, false);
  rotate(row.data() + kCsaRow - kCsaRot, c, sn, false);
  if (bf) bfr(row.data(), kCsaRow);
  ks.rows.insert(ks.rows.end(), row.begin(), row.end());
  ks.n_rows += 1;
  ks.n_open = 0;
}

void csa_ref_select(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, CsaRefTrace *trace,
                    const CsaRefOpts &opt) {
  const CsaLayer &L = s.layers[layer];
  if (L.ratio == 0 || L.topk_src != layer) return;
  const std::vector<float> qr = qr_of(s, w, x, opt.bf16_points);
  select(s, layer, w, x, qr, st, trace, opt.bf16_points);
  if (trace) {
    trace->qr = qr;
    trace->ids = st.sel[layer].ids;
    trace->out.clear();
  }
}

void csa_ref_step(const CsaShape &s, int layer, const CsaRefWeights &w, const float *x, CsaRefSeq &st, float *out, CsaRefTrace *trace,
                  const CsaRefOpts &opt) {
  const CsaLayer &L = s.layers[layer];
  const int h0 = opt.head0, nh = opt.nheads < 0 ? s.heads : opt.nheads;
  if (h0 < 0 || nh < 0 || h0 + nh > s.heads || h0 % kCsaHeadGroup || nh % kCsaHeadGroup)
    throw std::invalid_argument("csa_ref_step: head range must be whole groups of 8 inside the heads");
  const int H = s.hidden, QR = s.q_rank, D = kCsaLat;

  const bool bf = opt.bf16_points;
  csa_ref_store(s, layer, w, x, st, trace, opt);
  const std::vector<float> qr = qr_of(s, w, x, bf);
  select(s, layer, w, x, qr, st, trace, bf);
  const int p = st.win[layer].n - 1;

  // keys: the window positions, then the selected rows' latents (key = value)
  std::vector<const float *> keys;
  for (int q = std::max(0, p - kCsaWin + 1); q <= p; ++q) keys.push_back(&st.win[layer].rows[static_cast<size_t>(q % kCsaWin) * D]);
  const std::vector<int> *ids = nullptr;
  if (L.ratio) {
    const CsaRefSel &sel = st.sel[L.topk_src];
    if (sel.pos != p) throw std::logic_error("csa_ref_step: top-k source layer not selected at this position");
    ids = &sel.ids;
    for (int r : sel.ids) keys.push_back(&st.kv[L.kv_src].rows[static_cast<size_t>(r) * kCsaRow]);
  }
  const int nk = static_cast<int>(keys.size());

  float c[kCsaRot / 2], sn[kCsaRot / 2];
  csa_rope_cs(rope_of(s, L), p, c, sn);
  const double scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<double> qd(D), lg(nk), o(D);
  std::vector<float> q(D), heads(static_cast<size_t>(nh) * D);
  for (int hh = 0; hh < nh; ++hh) {
    const int h = h0 + hh;
    matvec(w.q_b + static_cast<size_t>(h) * D * QR, qr.data(), D, QR, qd.data());
    for (int d = 0; d < D; ++d) q[d] = static_cast<float>(qd[d]);
    rotate(q.data() + D - kCsaRot, c, sn, false);
    if (bf) bfr(q.data(), D);
    double mx = w.sinks[h];
    for (int t = 0; t < nk; ++t) {
      double dot = 0;
      for (int d = 0; d < D; ++d) dot += static_cast<double>(q[d]) * keys[t][d];
      lg[t] = dot * scale;
      mx = std::max(mx, lg[t]);
    }
    double den = std::exp(w.sinks[h] - mx);
    std::fill(o.begin(), o.end(), 0.0);
    for (int t = 0; t < nk; ++t) {
      const double e = std::exp(lg[t] - mx);
      den += e;
      for (int d = 0; d < D; ++d) o[d] += e * keys[t][d];
    }
    float *oh = &heads[static_cast<size_t>(hh) * D];
    for (int d = 0; d < D; ++d) oh[d] = static_cast<float>(o[d] / den);
    rotate(oh + D - kCsaRot, c, sn, true);
    if (bf) bfr(oh, D);
  }

  // wo_a per group of 8 heads, then wo_b over this head range's groups
  const int g0 = h0 / kCsaHeadGroup, ng = nh / kCsaHeadGroup, OR = s.o_rank, GK = kCsaHeadGroup * D;
  std::vector<float> oa(static_cast<size_t>(ng) * OR);
  std::vector<double> t(OR);
  for (int gg = 0; gg < ng; ++gg) {
    matvec(w.o_a + static_cast<size_t>(g0 + gg) * OR * GK, &heads[static_cast<size_t>(gg) * GK], OR, GK, t.data());
    for (int r = 0; r < OR; ++r) oa[static_cast<size_t>(gg) * OR + r] = bf ? bfr(static_cast<float>(t[r])) : static_cast<float>(t[r]);
  }
  const int OK = s.groups * OR;
  for (int n = 0; n < H; ++n) {
    const float *wr = w.o_b + static_cast<size_t>(n) * OK + static_cast<size_t>(g0) * OR;
    double acc = 0;
    for (int j = 0; j < ng * OR; ++j) acc += static_cast<double>(wr[j]) * oa[j];
    out[n] = static_cast<float>(acc);
    if (bf && nh == s.heads) out[n] = bfr(out[n]);
  }

  if (trace) {
    trace->qr = qr;
    trace->ids = ids ? *ids : std::vector<int>{};
    trace->out.assign(out, out + H);
  }
}

}  // namespace xenithium::kernels
