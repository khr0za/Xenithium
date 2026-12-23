// Xenithium · MLA + DSA host reference (host-only, precise floating point). Sums in double.
#include "xenithium/kernels/attention/mla_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {

float bfv(double v) { return bf16_value(bf16_bits(static_cast<float>(v))); }

// y[n] = W[n][k] . x
void matvec(const float *W, const float *x, int n, int k, double *y) {
  for (int r = 0; r < n; ++r) {
    const float *wr = W + static_cast<size_t>(r) * k;
    double s = 0;
    for (int j = 0; j < k; ++j) s += static_cast<double>(wr[j]) * x[j];
    y[r] = s;
  }
}

// llama.cpp CPU (lc_cpu): f16 storage and the activation quantization of its quantized matmuls (x86 code paths).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
float h16(double v) { return static_cast<float>(static_cast<_Float16>(static_cast<float>(v))); }
enum class Act { none, q8_0, q8_k };
// quantize_row_q8_0 (AVX): d = amax / 127 stored as f16, codes = round-half-even(x * 127 / amax); value = f16(d) code
// quantize_row_q8_K_ref: iscale = -127 / max (the signed element of largest |x|), codes = min(127, nearest(iscale x)),
// value = (1 / iscale) code
const float *act(const float *x, int k, Act a, std::vector<float> &buf) {
  if (a == Act::none) return x;
  buf.resize(k);
  const int B = a == Act::q8_0 ? 32 : 256;
  for (int b0 = 0; b0 < k; b0 += B) {
    float amax = 0, mx = 0;
    for (int j = b0; j < b0 + B; ++j)
      if (std::fabs(x[j]) > amax) {
        amax = std::fabs(x[j]);
        mx = x[j];
      }
    for (int j = b0; j < b0 + B; ++j) {
      if (amax == 0) {
        buf[j] = 0;
        continue;
      }
      if (a == Act::q8_0) {
        const float d = h16(amax / 127.f), id = 127.f / amax;
        buf[j] = d * std::nearbyint(x[j] * id);
      } else {
        const float iscale = -127.f / mx;
        buf[j] = (1.f / iscale) * std::min(127.f, std::nearbyint(iscale * x[j]));
      }
    }
  }
  return buf.data();
}

void rmsnorm(const double *x, const float *w, int n, float eps, bool bf, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const double inv = 1.0 / std::sqrt(ss / n + static_cast<double>(eps));
  for (int i = 0; i < n; ++i) {
    const double v = x[i] * inv * w[i];
    out[i] = bf ? bfv(v) : static_cast<float>(v);
  }
}

}  // namespace

uint16_t mla_lat_quant(const float *b, int8_t *codes) {
  float amax = 0;
  for (int i = 0; i < kMlaLat; ++i) amax = std::max(amax, std::fabs(b[i]));
  const _Float16 hs = static_cast<_Float16>(amax * kMlaI8Inv);
  const float sf = static_cast<float>(hs);
  const float is = sf > 0 ? 1.f / sf : 0.f;
  for (int i = 0; i < kMlaLat; ++i) codes[i] = static_cast<int8_t>(std::clamp(std::nearbyint(b[i] * is), -127.f, 127.f));
  uint16_t bits;
  std::memcpy(&bits, &hs, 2);
  return bits;
}

float mla_lat_value(int8_t code, uint16_t scale_bits) {
  _Float16 hs;
  std::memcpy(&hs, &scale_bits, 2);
  return bf16_value(bf16_bits(static_cast<float>(code) * static_cast<float>(hs)));
}

void mla_ref_truncate(MlaRefState &st, int n) {
  st.n = n;
  st.lat.resize(static_cast<size_t>(n) * kMlaLat);
  st.key.resize(static_cast<size_t>(n) * kMlaIdxDim);
  st.gate.resize(static_cast<size_t>(n) * kMlaIdxDim);
  st.pooled.resize(static_cast<size_t>(n / kMlaPool) * kMlaIdxDim);
  if (!st.lscale.empty()) {
    st.lat8.resize(static_cast<size_t>(n) * kMlaLat);
    st.lscale.resize(static_cast<size_t>(n));
  }
}

std::vector<int> mla_ref_select(const float *score, int n, int k) {
  std::vector<int> id(n);
  std::iota(id.begin(), id.end(), 0);
  if (n > k) {
    std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return score[a] > score[b]; });
    id.resize(k);
    std::sort(id.begin(), id.end());
  }
  return id;
}

std::vector<int> mla_ref_tokens(const std::vector<int> &pools, int p) {
  std::vector<int> t;
  t.reserve(pools.size() * kMlaPool + kMlaPool);
  for (int b : pools)
    for (int j = 0; j < kMlaPool; ++j) t.push_back(b * kMlaPool + j);
  const int nblk = (p + 1) / kMlaPool;
  for (int q = nblk * kMlaPool; q <= p; ++q) t.push_back(q);
  return t;
}

void mla_ref_store(const MlaRefWeights &w, const float *x, MlaRefState &st, const MlaRefOpts &opt) {
  const int H = w.hidden, L = kMlaLat, ID = kMlaIdxDim;
  const bool bf = opt.bf16_points, lc = opt.lc_cpu;
  const int p = st.n;
  std::vector<double> kv(L), ik(ID), g(ID);
  std::vector<float> xq;
  const float *x8 = act(x, H, lc ? Act::q8_0 : Act::none, xq);
  matvec(w.kv_a, x8, L, H, kv.data());
  matvec(w.ik, x8, ID, H, ik.data());
  matvec(w.gate, x8, ID, H, g.data());
  std::vector<float> lat(L), key(ID), gate(ID);
  rmsnorm(kv.data(), w.kv_norm, L, w.eps, bf, lat.data());
  if (lc)
    for (auto &v : lat) v = h16(v);
  if (bf && opt.lat_i8) {
    int8_t codes[kMlaLat];
    const uint16_t sb = mla_lat_quant(lat.data(), codes);
    for (int i = 0; i < L; ++i) lat[i] = mla_lat_value(codes[i], sb);
    st.lat8.insert(st.lat8.end(), codes, codes + L);
    st.lscale.push_back(sb);
  }
  {
    double mean = 0, var = 0;
    for (int i = 0; i < ID; ++i) mean += ik[i];
    mean /= ID;
    for (int i = 0; i < ID; ++i) var += (ik[i] - mean) * (ik[i] - mean);
    var /= ID;
    const double inv = 1.0 / std::sqrt(var + static_cast<double>(w.idx_eps));
    for (int i = 0; i < ID; ++i) {
      const double v = (ik[i] - mean) * inv * w.ik_w[i] + w.ik_b[i];
      key[i] = bf ? bfv(v) : lc ? h16(v) : static_cast<float>(v);
    }
  }
  for (int i = 0; i < ID; ++i) gate[i] = bf ? bfv(g[i]) : lc ? h16(g[i]) : static_cast<float>(g[i]);
  st.lat.insert(st.lat.end(), lat.begin(), lat.end());
  st.key.insert(st.key.end(), key.begin(), key.end());
  st.gate.insert(st.gate.end(), gate.begin(), gate.end());
  st.n = p + 1;
  if ((p + 1) % kMlaPool == 0) {
    const int b = p / kMlaPool;
    std::vector<float> pk(ID);
    for (int d = 0; d < ID; ++d) {
      double lg[kMlaPool], mx = -INFINITY;
      for (int j = 0; j < kMlaPool; ++j) {
        lg[j] = static_cast<double>(st.gate[static_cast<size_t>(b * kMlaPool + j) * ID + d]) + w.ape[j * ID + d];
        mx = std::max(mx, lg[j]);
      }
      double den = 0, num = 0;
      for (int j = 0; j < kMlaPool; ++j) {
        const double e = std::exp(lg[j] - mx);
        den += e;
        num += e * st.key[static_cast<size_t>(b * kMlaPool + j) * ID + d];
      }
      pk[d] = bf ? bfv(num / den) : lc ? h16(num / den) : static_cast<float>(num / den);
    }
    st.pooled.insert(st.pooled.end(), pk.begin(), pk.end());
  }
}

void mla_ref_step(const MlaRefWeights &w, const float *x, MlaRefState &st, float *out, MlaRefTrace *trace, const MlaRefOpts &opt) {
  const int H = w.hidden, QR = w.q_rank, L = kMlaLat, D = kMlaQk, ID = kMlaIdxDim, IH = kMlaIdxHeads;
  const int h0 = opt.head0, nh = opt.nheads < 0 ? w.heads : opt.nheads;
  if (h0 < 0 || nh < 0 || h0 + nh > w.heads) throw std::invalid_argument("mla_ref_step: head range out of bounds");
  const bool bf = opt.bf16_points, lc = opt.lc_cpu;
  const int p = st.n;

  std::vector<double> qa(QR), iw(IH);
  std::vector<float> xq, qrq, qq, olq, kqq;
  matvec(w.q_a, act(x, H, lc ? Act::q8_k : Act::none, xq), QR, H, qa.data());
  matvec(w.proj, x, IH, H, iw.data());
  std::vector<float> qr(QR), iwf(IH);
  rmsnorm(qa.data(), w.q_norm, QR, w.eps, bf, qr.data());
  for (int h = 0; h < IH; ++h) iwf[h] = static_cast<float>(iw[h] * kMlaIdxScale);
  mla_ref_store(w, x, st, opt);

  // indexer: score every complete pool, select the top 512
  const int nblk = (p + 1) / kMlaPool;
  std::vector<double> iqd(static_cast<size_t>(IH) * ID);
  const float *qr8 = act(qr.data(), QR, lc ? Act::q8_0 : Act::none, qrq);
  matvec(w.iq_b, qr8, IH * ID, QR, iqd.data());
  std::vector<float> iq(iqd.size());
  for (size_t i = 0; i < iq.size(); ++i) iq[i] = bf ? bfv(iqd[i]) : static_cast<float>(iqd[i]);
  std::vector<float> score(nblk);
  if (nblk > kMlaTopPools || trace) {
    for (int b = 0; b < nblk; ++b) {
      const float *kc = &st.pooled[static_cast<size_t>(b) * ID];
      double s = 0;
      for (int h = 0; h < IH; ++h) {
        double dot = 0;
        for (int d = 0; d < ID; ++d) dot += static_cast<double>(iq[h * ID + d]) * kc[d];
        s += std::max(dot, 0.0) * iwf[h];
      }
      score[b] = static_cast<float>(s);
    }
  }
  const std::vector<int> pools = mla_ref_select(score.data(), nblk, kMlaTopPools);
  const std::vector<int> toks = mla_ref_tokens(pools, p);
  const int nt = static_cast<int>(toks.size());

  // attention of the heads [h0, h0 + nh)
  std::vector<double> qd(D), qabs_d(L), s(nt);
  std::vector<float> q(D), qabs(L), ol(L), kqv(static_cast<size_t>(nh) * D);
  for (int hh = 0; hh < nh; ++hh) {
    const int h = h0 + hh;
    matvec(w.q_b + static_cast<size_t>(h) * D * QR, qr8, D, QR, qd.data());
    for (int d = 0; d < D; ++d) q[d] = bf ? bfv(qd[d]) : static_cast<float>(qd[d]);
    matvec(w.k_b + static_cast<size_t>(h) * L * D, act(q.data(), D, lc ? Act::q8_0 : Act::none, qq), L, D, qabs_d.data());
    for (int c = 0; c < L; ++c) qabs[c] = bf ? bfv(qabs_d[c]) : lc ? h16(qabs_d[c]) : static_cast<float>(qabs_d[c]);
    double mx = -INFINITY;
    for (int t = 0; t < nt; ++t) {
      const float *lt = &st.lat[static_cast<size_t>(toks[t]) * L];
      double dot = 0;
      for (int c = 0; c < L; ++c) dot += static_cast<double>(qabs[c]) * lt[c];
      s[t] = dot / 16.0;
      mx = std::max(mx, s[t]);
    }
    double den = 0;
    std::vector<double> o(L, 0.0);
    for (int t = 0; t < nt; ++t) {
      const double e = std::exp(s[t] - mx);
      den += e;
      const float *lt = &st.lat[static_cast<size_t>(toks[t]) * L];
      for (int c = 0; c < L; ++c) o[c] += e * lt[c];
    }
    for (int c = 0; c < L; ++c) ol[c] = bf ? bfv(o[c] / den) : static_cast<float>(o[c] / den);
    std::vector<double> e(D);
    matvec(w.v_b + static_cast<size_t>(h) * D * L, act(ol.data(), L, lc ? Act::q8_0 : Act::none, olq), D, L, e.data());
    for (int d = 0; d < D; ++d) kqv[static_cast<size_t>(hh) * D + d] = bf ? bfv(e[d]) : static_cast<float>(e[d]);
  }
  // output projection over this head range's columns
  const int OK = w.heads * D;
  const float *kq8 = act(kqv.data(), nh * D, lc ? Act::q8_k : Act::none, kqq);
  for (int n = 0; n < H; ++n) {
    const float *wr = w.o + static_cast<size_t>(n) * OK + static_cast<size_t>(h0) * D;
    double acc = 0;
    for (int j = 0; j < nh * D; ++j) acc += static_cast<double>(wr[j]) * kq8[j];
    out[n] = static_cast<float>(acc);
  }

  if (trace) {
    trace->q_resid = qr;
    trace->kv_cmpr.assign(st.lat.end() - L, st.lat.end());
    trace->iw = iwf;
    trace->score = score;
    trace->pools = pools;
    trace->tokens = toks;
    trace->kqv = kqv;
    trace->out.assign(out, out + H);
  }
}

}  // namespace xenithium::kernels
