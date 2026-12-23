// Xenithium · the DSpark drafter's kernels (xenithium/kernels/drafter/dspark.hpp): the CPU reference, then the B70 launchers.
// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#include "xenithium/kernels/drafter/dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/ext/intel/esimd.hpp>
#endif

namespace xenithium::kernels::dspark {

// ---- numeric helpers -------------------------------------------------------------------------------------------------------

float bf16_to_f32(uint16_t u) {
  const uint32_t b = static_cast<uint32_t>(u) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

uint16_t f32_to_bf16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  if ((b & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((b >> 16) | 0x40);
  b += 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

float f16_to_f32(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t b;
  if (e == 0) {
    if (m == 0) {
      b = s;
    } else {  // subnormal
      int sh = 0;
      uint32_t mm = m;
      while (!(mm & 0x400)) { mm <<= 1; ++sh; }
      b = s | ((113u - sh) << 23) | ((mm & 0x3ff) << 13);
    }
  } else if (e == 31) {
    b = s | 0x7f800000u | (m << 13);
  } else {
    b = s | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

uint16_t f32_to_f16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t s = (b >> 16) & 0x8000u;
  const int e = static_cast<int>((b >> 23) & 0xff) - 127 + 15;
  uint32_t m = b & 0x7fffffu;
  if (((b >> 23) & 0xff) == 0xff) return static_cast<uint16_t>(s | 0x7c00u | (m ? 0x200u : 0u));
  if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(s);
    m |= 0x800000u;
    const int shift = 14 - e;
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;
    return static_cast<uint16_t>(s | r);
  }
  uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
  return static_cast<uint16_t>(s | r);
}

size_t DsparkTensorView::row_bytes() const {
  switch (type) {
    case DType::F32: return static_cast<size_t>(cols) * 4;
    case DType::BF16:
    case DType::F16: return static_cast<size_t>(cols) * 2;
    case DType::Q8_0: return static_cast<size_t>(cols / 32) * kQ8Block;
  }
  return 0;
}

float view_at(const DsparkTensorView &m, int64_t r, int64_t c) {
  const auto *row = static_cast<const uint8_t *>(m.data) + static_cast<size_t>(r) * m.row_bytes();
  switch (m.type) {
    case DType::F32: return reinterpret_cast<const float *>(row)[c];
    case DType::BF16: return bf16_to_f32(reinterpret_cast<const uint16_t *>(row)[c]);
    case DType::F16: return f16_to_f32(reinterpret_cast<const uint16_t *>(row)[c]);
    case DType::Q8_0: {
      const uint8_t *blk = row + (c / 32) * kQ8Block;
      uint16_t d;
      std::memcpy(&d, blk, 2);
      return f16_to_f32(d) * static_cast<float>(static_cast<int8_t>(blk[2 + c % 32]));
    }
  }
  return 0.f;
}

float row_dot_ref(const DsparkTensorView &m, int64_t r, const float *x) {
  const auto *row = static_cast<const uint8_t *>(m.data) + static_cast<size_t>(r) * m.row_bytes();
  float acc = 0.f;
  if (m.type == DType::Q8_0) {  // per block: scale * sum(code * x), as the GPU path groups it
    for (int64_t b = 0; b < m.cols / 32; ++b) {
      const uint8_t *blk = row + b * kQ8Block;
      uint16_t d;
      std::memcpy(&d, blk, 2);
      float s = 0.f;
      for (int l = 0; l < 32; ++l) s += static_cast<float>(static_cast<int8_t>(blk[2 + l])) * x[b * 32 + l];
      acc += f16_to_f32(d) * s;
    }
    return acc;
  }
  if (m.type == DType::F32) {
    const auto *w = reinterpret_cast<const float *>(row);
    for (int64_t c = 0; c < m.cols; ++c) acc += w[c] * x[c];
    return acc;
  }
  if (m.type == DType::BF16) {
    const auto *w = reinterpret_cast<const uint16_t *>(row);
    for (int64_t c = 0; c < m.cols; ++c) acc += bf16_to_f32(w[c]) * x[c];
    return acc;
  }
  for (int64_t c = 0; c < m.cols; ++c) acc += view_at(m, r, c) * x[c];
  return acc;
}

void matvec_ref(const DsparkTensorView &m, const float *x, float *out) {
  for (int64_t r = 0; r < m.rows; ++r) out[r] = row_dot_ref(m, r, x);
}

void quantize_q8_0(const float *x, int64_t n, uint8_t *out) {
  for (int64_t b = 0; b < n / 32; ++b) {
    float amax = 0.f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(x[b * 32 + l]));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    uint8_t *blk = out + b * kQ8Block;
    const uint16_t dh = f32_to_f16(d);
    std::memcpy(blk, &dh, 2);
    for (int l = 0; l < 32; ++l) blk[2 + l] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(x[b * 32 + l] * id)));
  }
}

// ---- the CPU reference -----------------------------------------------------------------------------------------------------

void fuse_coeffs(const float fuse[kMixes * kTaps], float coeff[kMixes * kTaps]) {
  for (int j = 0; j < kMixes; ++j) {
    double m = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < kTaps; ++i) m = std::max(m, static_cast<double>(fuse[j * kTaps + i]));
    double e[kTaps], s = 0.0;
    for (int i = 0; i < kTaps; ++i) s += e[i] = std::exp(static_cast<double>(fuse[j * kTaps + i]) - m);
    for (int i = 0; i < kTaps; ++i) coeff[j * kTaps + i] = static_cast<float>(e[i] / s);
  }
}

void mix_ref(const float *const taps[kTaps], const float coeff_row[kTaps], const float *gamma, float *out) {
  float ss = 0.f;
  for (int c = 0; c < kWidth; ++c) {
    float m = 0.f;
    for (int i = 0; i < kTaps; ++i) m += coeff_row[i] * taps[i][c];
    out[c] = m;
    ss += m * m;
  }
  const float inv = 1.f / std::sqrt(ss / static_cast<float>(kWidth) + kEps);
  for (int c = 0; c < kWidth; ++c) out[c] = out[c] * inv * gamma[c];
}

void head_rms_ref(float *x, int heads, const float *w) {
  for (int h = 0; h < heads; ++h) {
    float *v = x + static_cast<size_t>(h) * kHeadDim;
    float ss = 0.f;
    for (int d = 0; d < kHeadDim; ++d) ss += v[d] * v[d];
    const float inv = 1.f / std::sqrt(ss / static_cast<float>(kHeadDim) + kEps);
    for (int d = 0; d < kHeadDim; ++d) v[d] = v[d] * inv * w[d];
  }
}

void rope_neox_ref(float *x, int heads, int64_t pos) {
  constexpr int half = kHeadDim / 2;
  for (int i = 0; i < half; ++i) {
    const double freq = std::pow(kRopeTheta, -2.0 * i / kHeadDim);
    const float ang = static_cast<float>(static_cast<double>(pos) * freq);
    const float c = std::cos(ang), s = std::sin(ang);
    for (int h = 0; h < heads; ++h) {
      float *v = x + static_cast<size_t>(h) * kHeadDim;
      const float a = v[i], b = v[i + half];
      v[i] = a * c - b * s;
      v[i + half] = a * s + b * c;
    }
  }
}

int64_t context_begin(int layer, int64_t pos) { return layer == 1 ? 0 : std::max<int64_t>(0, pos - kWindow); }

void block_attn_ref(const float *q, const uint16_t *k_cache, const uint16_t *v_cache, int64_t cap, int layer, int64_t pos,
                    float *out) {
  const int64_t lo = context_begin(layer, pos), hi = pos + kBlock;  // [lo, pos) context, [pos, pos + 8) the block
  const float scale = 1.f / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> sc(static_cast<size_t>(hi - lo));
  for (int r = 0; r < kBlock; ++r) {
    for (int h = 0; h < kHeads; ++h) {
      const int g = h / (kHeads / kKvHeads);
      const float *qh = q + static_cast<size_t>(r) * kQ + h * kHeadDim;
      float m = -std::numeric_limits<float>::infinity();
      for (int64_t t = lo; t < hi; ++t) {
        const uint16_t *kt = k_cache + static_cast<size_t>(t % cap) * kKV + g * kHeadDim;
        float s = 0.f;
        for (int d = 0; d < kHeadDim; ++d) s += qh[d] * f16_to_f32(kt[d]);
        sc[static_cast<size_t>(t - lo)] = s * scale;
        m = std::max(m, s * scale);
      }
      float den = 0.f;
      float acc[kHeadDim] = {};
      for (int64_t t = lo; t < hi; ++t) {
        const float e = std::exp(sc[static_cast<size_t>(t - lo)] - m);
        den += e;
        const uint16_t *vt = v_cache + static_cast<size_t>(t % cap) * kKV + g * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) acc[d] += e * f16_to_f32(vt[d]);
      }
      float *o = out + static_cast<size_t>(r) * kQ + h * kHeadDim;
      for (int d = 0; d < kHeadDim; ++d) o[d] = acc[d] / den;
    }
  }
}

namespace {
float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
}  // namespace

void markov_step_ref(const float *ctx, const DsparkTensorView &w_sp, const float *w1_row, float *state, float *latent) {
  float xs[2 * kRank];
  std::memcpy(xs, state, sizeof(float) * kRank);
  std::memcpy(xs + kRank, w1_row, sizeof(float) * kRank);
  for (int j = 0; j < kRank; ++j) {
    const float rg = ctx[j] + row_dot_ref(w_sp, j, xs);
    const float rc = ctx[kRank + j] + row_dot_ref(w_sp, kRank + j, xs);
    const float rl = ctx[2 * kRank + j] + row_dot_ref(w_sp, 2 * kRank + j, xs);
    const float g = sigmoidf(rg);
    state[j] = g * xs[j] + (1.f - g) * std::tanh(rc);
    latent[j] = std::tanh(rl);
  }
}

void fold_ref(const DsparkTensorView &head, const DsparkTensorView &out_w, const float *out_b, std::vector<uint8_t> &fold_q8,
              std::vector<float> &fold_b) {
  const int64_t n = head.rows, width = head.cols;
  fold_q8.assign(static_cast<size_t>(n) * (kRank / 32) * kQ8Block, 0);
  fold_b.assign(static_cast<size_t>(n), 0.f);
  std::vector<float> hr(static_cast<size_t>(width)), acc(kRank);
  std::vector<float> ow(static_cast<size_t>(width) * kRank);
  for (int64_t e = 0; e < width; ++e)
    for (int c = 0; c < kRank; ++c) ow[static_cast<size_t>(e) * kRank + c] = view_at(out_w, e, c);
  for (int64_t v = 0; v < n; ++v) {
    for (int64_t e = 0; e < width; ++e) hr[static_cast<size_t>(e)] = view_at(head, v, e);
    std::fill(acc.begin(), acc.end(), 0.f);
    float b = 0.f;
    for (int64_t e = 0; e < width; ++e) {
      const float hv = hr[static_cast<size_t>(e)];
      const float *w = ow.data() + static_cast<size_t>(e) * kRank;
      for (int c = 0; c < kRank; ++c) acc[static_cast<size_t>(c)] += hv * w[c];
      b += hv * out_b[e];
    }
    quantize_q8_0(acc.data(), kRank, fold_q8.data() + static_cast<size_t>(v) * (kRank / 32) * kQ8Block);
    fold_b[static_cast<size_t>(v)] = b;
  }
}

float head_logit_ref(const DsparkHeadArgs &a, int64_t v, const float *h, const float *latent) {
  const float z = row_dot_ref(a.head, v, h) + row_dot_ref(a.fold, v, latent) + a.fold_b[v];
  return a.cap * std::tanh(z / a.cap);
}

DsparkPick head_exact_ref(const DsparkHeadArgs &a, const float *h, const float *latent, float *logits) {
  std::vector<float> own;
  if (logits == nullptr) {
    own.resize(static_cast<size_t>(a.n_vocab));
    logits = own.data();
  }
  DsparkPick p;
  float best = -std::numeric_limits<float>::infinity();
  for (int64_t v = 0; v < a.n_vocab; ++v) {
    logits[v] = head_logit_ref(a, v, h, latent);
    if (logits[v] > best) {  // strict: the lowest ID keeps a tie
      best = logits[v];
      p.id = static_cast<int32_t>(v);
    }
  }
  double s = 0.0;
  for (int64_t v = 0; v < a.n_vocab; ++v) s += std::exp(static_cast<double>(logits[v]) - best);
  p.conf = static_cast<float>(1.0 / s);
  return p;
}

namespace {
int64_t tiles_of(int64_t n) { return (n + 31) / 32; }
int64_t token_of(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }

// The screen's activation, Basalt's X81 (ggml block_q8_1) per 32 values: d = amax / 127 stored FP16, code = round(x / d)
// with the FP32 d, and the scaled sum d_FP16 * sum(code).
struct XQ8 {
  std::vector<int8_t> q;
  std::vector<float> d, s;
};
XQ8 quant_x(const float *x, int n) {
  XQ8 o;
  o.q.resize(static_cast<size_t>(n));
  o.d.resize(static_cast<size_t>(n / 32));
  o.s.resize(static_cast<size_t>(n / 32));
  for (int g = 0; g < n / 32; ++g) {
    float amax = 0.f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(x[g * 32 + l]));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    int sum = 0;
    for (int l = 0; l < 32; ++l) {
      const int c = static_cast<int>(std::lround(x[g * 32 + l] * id));
      o.q[static_cast<size_t>(g * 32 + l)] = static_cast<int8_t>(c);
      sum += c;
    }
    o.d[static_cast<size_t>(g)] = f16_to_f32(f32_to_f16(d));
    o.s[static_cast<size_t>(g)] = o.d[static_cast<size_t>(g)] * static_cast<float>(sum);
  }
  return o;
}

// Copy row r's 32-weight group g: codes at ((g * rows + r) * 8), scale at (g * rows + r): adjacent rows are adjacent in
// memory. Basalt score_tile: scale * (d * sum(code * q) - 1.5 * s), the integer dot exact.
float screen_dot(const DsparkScreen &s, int64_t r, const XQ8 &x) {
  const int groups = s.cols / 32;
  const int64_t rows = s.tiles * 32;
  float acc = 0.f;
  for (int g = 0; g < groups; ++g) {
    const uint8_t *c = s.codes.data() + (static_cast<size_t>(g) * rows + r) * 8;
    int dot = 0;
    for (int l = 0; l < 32; ++l) dot += ((c[l / 4] >> (2 * (l % 4))) & 3) * x.q[static_cast<size_t>(g * 32 + l)];
    acc += f16_to_f32(s.scales[static_cast<size_t>(g) * rows + r]) *
           (x.d[static_cast<size_t>(g)] * static_cast<float>(dot) - 1.5f * x.s[static_cast<size_t>(g)]);
  }
  return acc;
}

int screen_level(float w, float sh) { return std::min(3, std::max(0, static_cast<int>(std::floor(w / sh + 2.0f)))); }
}  // namespace

// Basalt head_proxy.cuh fit_group<UNSHRINK = true>: the scale of six candidates with the least squared error, then times
// sqrt(|w|^2 / <w, w_hat>).
static uint16_t screen_fit_group(const float *w, uint8_t codes[8]) {
  float amax = 1e-9f;
  for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
  float best_s = amax / 1.5f, best_e = std::numeric_limits<float>::infinity();
  for (int t = 0; t < 6; ++t) {
    const float s = amax / 1.5f * (1.0f - 0.1f * static_cast<float>(t));
    const float sh = f16_to_f32(f32_to_f16(s));
    float e = 0.f;
    for (int l = 0; l < 32; ++l) {
      const float r = (static_cast<float>(screen_level(w[l], sh)) - 1.5f) * sh - w[l];
      e += r * r;
    }
    if (e < best_e) {
      best_e = e;
      best_s = s;
    }
  }
  uint16_t hs = f32_to_f16(best_s);
  const float sh = f16_to_f32(hs);
  float ww = 0.f, wr = 0.f;
  for (int i = 0; i < 8; ++i) codes[i] = 0;
  for (int l = 0; l < 32; ++l) {
    const int lv = screen_level(w[l], sh);
    codes[l / 4] = static_cast<uint8_t>(codes[l / 4] | (lv << (2 * (l % 4))));
    const float r = (static_cast<float>(lv) - 1.5f) * sh;
    ww += w[l] * w[l];
    wr += w[l] * r;
  }
  if (wr > 0.f) hs = f32_to_f16(sh * std::sqrt(ww / wr));
  return hs;
}

DsparkScreen screen_pack(const DsparkTensorView &m) {
  DsparkScreen s;
  s.n_rows = m.rows;
  s.tiles = tiles_of(m.rows);
  s.cols = static_cast<int>(m.cols);
  const int groups = s.cols / 32;
  const int64_t rows = s.tiles * 32;
  s.codes.assign(static_cast<size_t>(rows) * groups * 8, 0);
  s.scales.assign(static_cast<size_t>(rows) * groups, 0);
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t tok = token_of(r, s.tiles);
    if (tok >= m.rows) continue;  // past the vocabulary: zeros, never a candidate
    for (int g = 0; g < groups; ++g) {
      float w[32];
      for (int l = 0; l < 32; ++l) w[l] = view_at(m, tok, g * 32 + l);
      s.scales[static_cast<size_t>(g) * rows + r] = screen_fit_group(w, s.codes.data() + (static_cast<size_t>(g) * rows + r) * 8);
    }
  }
  return s;
}

DsparkPick head_screen_ref(const DsparkHeadArgs &a, const float *h, const float *latent) {
  const int64_t tiles = a.head_sc->tiles;
  const float ninf = -std::numeric_limits<float>::infinity();
  std::vector<float> approx(static_cast<size_t>(tiles) * 32, ninf);
  const XQ8 hq = quant_x(h, a.head_sc->cols), lq = quant_x(latent, a.fold_sc->cols);
  for (int64_t r = 0; r < tiles * 32; ++r) {
    const int64_t tok = token_of(r, tiles);
    if (tok >= a.n_vocab) continue;
    const float z = screen_dot(*a.head_sc, r, hq) + screen_dot(*a.fold_sc, r, lq) + a.fold_b[tok];
    approx[static_cast<size_t>(r)] = a.cap * std::tanh(z / a.cap);
  }
  // Basalt px::collect: per tile the best `screen_keep` rows (ties to the lower copy row); those within screen_margin of
  // the best; over screen_max of them, the screen_max best by approximate score (the lower copy row on a tie)
  std::vector<std::pair<float, int64_t>> cand;
  for (int64_t t = 0; t < tiles; ++t) {
    std::vector<std::pair<float, int64_t>> tile;
    for (int l = 0; l < 32; ++l) tile.push_back({approx[static_cast<size_t>(t * 32 + l)], t * 32 + l});
    std::stable_sort(tile.begin(), tile.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
    for (int k = 0; k < a.screen_keep && k < 32; ++k)
      if (tile[static_cast<size_t>(k)].first > ninf) cand.push_back(tile[static_cast<size_t>(k)]);
  }
  float best_approx = ninf;
  for (const auto &c : cand) best_approx = std::max(best_approx, c.first);
  std::vector<std::pair<float, int64_t>> near;
  for (const auto &c : cand)
    if (c.first >= best_approx - a.screen_margin) near.push_back(c);
  std::sort(near.begin(), near.end(), [](const auto &x, const auto &y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
  if (static_cast<int>(near.size()) > a.screen_max) near.resize(static_cast<size_t>(a.screen_max));
  DsparkPick p;
  p.rescored = static_cast<int>(near.size());
  float best = ninf;
  int64_t best_tok = std::numeric_limits<int64_t>::max();
  std::vector<float> exact(near.size());
  for (size_t c = 0; c < near.size(); ++c) {
    const int64_t tok = token_of(near[c].second, tiles);
    exact[c] = head_logit_ref(a, tok, h, latent);
    if (exact[c] > best || (exact[c] == best && tok < best_tok)) {
      best = exact[c];
      best_tok = tok;
    }
  }
  p.id = static_cast<int32_t>(best_tok);
  // Basalt px::pick: the approximate softmax sum (relative to the pick) with the rescored rows made exact, at least 1
  double s = 0.0;
  for (int64_t r = 0; r < tiles * 32; ++r)
    if (approx[static_cast<size_t>(r)] > ninf) s += std::exp(static_cast<double>(approx[static_cast<size_t>(r)]) - best);
  for (size_t c = 0; c < near.size(); ++c)
    s += std::exp(static_cast<double>(exact[c]) - best) - std::exp(static_cast<double>(near[c].first) - best);
  p.conf = static_cast<float>(1.0 / std::max(s, 1.0));
  return p;
}

#if defined(SYCL_LANGUAGE_VERSION)
// ---- the B70 kernels --------------------------------------------------------------------------------------------------------
namespace esimd = sycl::ext::intel::esimd;

namespace {
class DsMixE;
class DsQkPrep;
class DsBlockAttn;
class DsMarkovE;
class DsPackMat8;
class DsRmsRows;
class DsSwiglu;
class DsBlockIn;
class DsIota;
class DsHeadExact;
class DsHeadPick;
class DsScreenBase;
class DsScreenStep;
class DsRescorePick;
class DsFold;
class DsScreenPack;

constexpr int kChunk = 32;
constexpr int kSg = 16;           // the SIMT kernels' sub-group (B70 native SIMD16)
constexpr int kPickItems = 1024;

using local_atomic = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

inline float bf16f(uint16_t u) { return sycl::bit_cast<float>(static_cast<uint32_t>(u) << 16); }
inline float halff(const uint8_t *p) { return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(p[0] | (p[1] << 8)))); }

// One matrix row (BF16 or Q8_0) dot x over a sub-group: lane L takes 32-wide chunks L, L + 16, ...
inline float sg_row_dot(sycl::sub_group sg, const uint8_t *row, DType type, const float *x, int cols) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  float acc = 0.f;
  for (int b = lane; b < cols / 32; b += kSg) {
    float s = 0.f;
    if (type == DType::Q8_0) {
      const uint8_t *blk = row + b * kQ8Block;
      for (int l = 0; l < 32; ++l) s += static_cast<float>(static_cast<int8_t>(blk[2 + l])) * x[b * 32 + l];
      s *= halff(blk);
    } else {
      const auto *w = reinterpret_cast<const uint16_t *>(row) + b * 32;
      for (int l = 0; l < 32; ++l) s += bf16f(w[l]) * x[b * 32 + l];
    }
    acc += s;
  }
  return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

inline size_t row_bytes_of(DType t, int cols) { return t == DType::Q8_0 ? static_cast<size_t>(cols / 32) * kQ8Block : static_cast<size_t>(cols) * 2; }

struct Best {
  float v;
  int32_t id;
};
inline Best better(Best a, Best b) { return (b.v > a.v || (b.v == a.v && b.id < a.id)) ? b : a; }
template <class G>
inline Best group_best(G g, Best b) {
  const float m = sycl::reduce_over_group(g, b.v, sycl::maximum<float>());
  const int32_t id = sycl::reduce_over_group(g, b.v == m ? b.id : std::numeric_limits<int32_t>::max(), sycl::minimum<int32_t>());
  return {m, id};
}

// An orderable key of a candidate: the approximate score's bits made monotonic, then the inverted copy row (the lower row
// wins a tie), as Basalt's cand_key.
inline uint64_t cand_key(float v, int32_t row) {
  uint32_t b = sycl::bit_cast<uint32_t>(v);
  b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (static_cast<uint64_t>(b) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(row));
}
}  // namespace

sycl::event mix(sycl::queue &q, const float *tap, int64_t tap_stride, int rows, const float *coeff, const float *const *gamma,
                float *out, int64_t out_stride, const int32_t *pos, float *ring, int ring_cap) {
  return q.parallel_for<DsMixE>(sycl::range<2>(static_cast<size_t>(rows), kMixes), [=](sycl::item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it[0]), j = static_cast<int>(it[1]);
    const int32_t p = pos[r];
    float *dst = j < kMixes - 1 ? out + j * out_stride + static_cast<int64_t>(r) * kWidth
                                : ring + static_cast<int64_t>(p % ring_cap) * kWidth;
    const float a0 = coeff[j * kTaps + 0], a1 = coeff[j * kTaps + 1], a2 = coeff[j * kTaps + 2], a3 = coeff[j * kTaps + 3];
    const float *t0 = tap + static_cast<int64_t>(r) * kWidth;
    esimd::simd<float, kChunk> ss = 0.f;
    for (int c = 0; c < kWidth; c += kChunk) {
      esimd::simd<float, kChunk> m = esimd::block_load<float, kChunk>(t0 + c) * a0;
      m += esimd::block_load<float, kChunk>(t0 + tap_stride + c) * a1;
      m += esimd::block_load<float, kChunk>(t0 + 2 * tap_stride + c) * a2;
      m += esimd::block_load<float, kChunk>(t0 + 3 * tap_stride + c) * a3;
      ss += m * m;
      esimd::block_store<float, kChunk>(dst + c, m);
    }
    const float mean = esimd::reduce<float>(ss, std::plus<>()) / static_cast<float>(kWidth);
    esimd::simd<float, 1> inv = mean + kEps;
    inv = esimd::rsqrt(inv);
    const float s = inv[0];
    const float *w = gamma[j];
    for (int c = 0; c < kWidth; c += kChunk) {
      esimd::simd<float, kChunk> v = esimd::block_load<float, kChunk>(dst + c);
      esimd::block_store<float, kChunk>(dst + c, v * s * esimd::block_load<float, kChunk>(w + c));
    }
  });
}

namespace {
constexpr int kT8 = 32;      // gemm8: output rows per tile, one per SIMD lane
constexpr int kSplit = 16;   // gemm8: threads per work-group, each a k slice
template <bool Q8>
class DsGemm8E;

template <bool Q8>
sycl::event gemm8_impl(sycl::queue &q, const DsMat8 m, const float *x, int64_t x_stride, int rows, float *out, int64_t out_stride,
                       bool accumulate) {
  const size_t tiles = static_cast<size_t>(m.n_out / kT8);
  const int nb = m.k / 32;
  return q.parallel_for<DsGemm8E<Q8>>(sycl::nd_range<1>(tiles * kSplit, kSplit), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSplit * kBlock * kT8 * sizeof(float)>();
    const int64_t t = static_cast<int64_t>(it.get_group(0));
    const int s = static_cast<int>(it.get_local_id(0));
    esimd::simd<float, kT8> acc[kBlock];
#pragma unroll
    for (int r = 0; r < kBlock; ++r) acc[r] = 0.f;
    for (int b = s; b < nb; b += kSplit) {   // the group's threads read adjacent 32-column blocks of the tile
      esimd::simd<float, 32> xr[kBlock];
#pragma unroll
      for (int r = 0; r < kBlock; ++r) {
        if (r < rows) xr[r] = esimd::block_load<float, 32>(x + r * x_stride + b * 32);
        else xr[r] = 0.f;
      }
      const int64_t base = (t * m.k + static_cast<int64_t>(b) * 32) * kT8;   // element offset of column b*32, lane 0
      if constexpr (Q8) {
        const auto *wq = static_cast<const int8_t *>(m.w) + base;
        const esimd::simd<float, kT8> sc = esimd::block_load<sycl::half, kT8>(m.scales + (t * nb + b) * kT8);
#pragma unroll
        for (int c = 0; c < 32; c += 4) {   // 4 columns of the 32 rows: 128 bytes
          esimd::simd<int8_t, 4 * kT8> qv = esimd::block_load<int8_t, 4 * kT8>(wq + c * kT8);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const esimd::simd<float, kT8> w = esimd::simd<float, kT8>(qv.template select<kT8, 1>(e * kT8)) * sc;
#pragma unroll
            for (int r = 0; r < kBlock; ++r) acc[r] += w * static_cast<float>(xr[r][c + e]);
          }
        }
      } else {
        const auto *wb = static_cast<const uint16_t *>(m.w) + base;
#pragma unroll
        for (int c = 0; c < 32; c += 2) {   // 2 columns of the 32 rows: 128 bytes
          esimd::simd<uint16_t, 2 * kT8> wv = esimd::block_load<uint16_t, 2 * kT8>(wb + c * kT8);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            esimd::simd<uint32_t, kT8> u = wv.template select<kT8, 1>(e * kT8);
            u <<= 16;
            const esimd::simd<float, kT8> w = u.template bit_cast_view<float>().read();
#pragma unroll
            for (int r = 0; r < kBlock; ++r) acc[r] += w * static_cast<float>(xr[r][c + e]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kBlock; ++r) esimd::slm_block_store<float, kT8>(((s * kBlock + r) * kT8) * sizeof(float), acc[r]);
    esimd::barrier();
    if (s < rows) {   // thread s sums row s over the k slices
      esimd::simd<float, kT8> tot = 0.f;
      for (int j = 0; j < kSplit; ++j) tot += esimd::slm_block_load<float, kT8>(((j * kBlock + s) * kT8) * sizeof(float));
      float *o = out + s * out_stride + t * kT8;
      if (accumulate) tot += esimd::block_load<float, kT8>(o);
      esimd::block_store<float, kT8>(o, tot);
    }
  });
}
}  // namespace

sycl::event pack_mat8(sycl::queue &q, const uint16_t *src, int64_t ld, const DsMat8 &dst) {
  const DsMat8 m = dst;
  const int nb = m.k / 32;
  return q.parallel_for<DsPackMat8>(sycl::range<2>(static_cast<size_t>(m.n_out), static_cast<size_t>(nb)), [=](sycl::item<2> it) {
    const int64_t n = static_cast<int64_t>(it[0]), b = static_cast<int64_t>(it[1]);
    const int64_t t = n / kT8, j = n % kT8;
    const uint16_t *row = src + n * ld + b * 32;
    const int64_t at = (t * m.k + b * 32) * kT8 + j;   // column b*32 of row n
    if (m.type == DType::Q8_0) {
      float amax = 0.f;
      for (int c = 0; c < 32; ++c) amax = sycl::fmax(amax, sycl::fabs(bf16f(row[c])));
      const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
      auto *w = static_cast<int8_t *>(const_cast<void *>(m.w));
      for (int c = 0; c < 32; ++c) w[at + c * kT8] = static_cast<int8_t>(sycl::round(bf16f(row[c]) * id));
      const_cast<sycl::half *>(m.scales)[(t * nb + b) * kT8 + j] = static_cast<sycl::half>(d);
    } else {
      auto *w = static_cast<uint16_t *>(const_cast<void *>(m.w));
      for (int c = 0; c < 32; ++c) w[at + c * kT8] = row[c];
    }
  });
}

sycl::event gemm8(sycl::queue &q, const DsMat8 &m, const float *x, int64_t x_stride, int rows, float *out, int64_t out_stride,
                  bool accumulate) {
  return m.type == DType::Q8_0 ? gemm8_impl<true>(q, m, x, x_stride, rows, out, out_stride, accumulate)
                               : gemm8_impl<false>(q, m, x, x_stride, rows, out, out_stride, accumulate);
}

sycl::event rms_rows(sycl::queue &q, const float *x, const float *w, float *out, int rows) {
  constexpr int kItems = 256, kPer = kWidth / kItems;
  return q.parallel_for<DsRmsRows>(sycl::nd_range<1>(static_cast<size_t>(rows) * kItems, kItems), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    const float *xr = x + static_cast<int64_t>(r) * kWidth;
    float v[kPer], ss = 0.f;
    for (int i = 0; i < kPer; ++i) {
      v[i] = xr[t + i * kItems];
      ss += v[i] * v[i];
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / kWidth + kEps);
    for (int i = 0; i < kPer; ++i) out[static_cast<int64_t>(r) * kWidth + t + i * kItems] = v[i] * inv * w[t + i * kItems];
  });
}

sycl::event swiglu(sycl::queue &q, float *gate, const float *up, int64_t n) {
  return q.parallel_for<DsSwiglu>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
    const float a = gate[i];
    gate[i] = a / (1.f + sycl::exp(-a)) * up[i];
  });
}

sycl::event block_inputs(sycl::queue &q, const uint16_t *embd, int32_t anchor, const float *embd_norm, const float *mask, float *x) {
  constexpr int kItems = 256, kPer = kWidth / kItems;
  return q.parallel_for<DsBlockIn>(sycl::nd_range<1>(static_cast<size_t>(kBlock) * kItems, kItems), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    float *row = x + static_cast<int64_t>(r) * kWidth;
    if (r > 0) {
      for (int i = 0; i < kPer; ++i) row[t + i * kItems] = mask[t + i * kItems];
      return;
    }
    const uint16_t *e = embd + static_cast<int64_t>(anchor) * kWidth;
    float v[kPer], ss = 0.f;
    for (int i = 0; i < kPer; ++i) {
      v[i] = bf16f(e[t + i * kItems]);
      ss += v[i] * v[i];
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / kWidth + kEps);
    for (int i = 0; i < kPer; ++i) row[t + i * kItems] = v[i] * inv * embd_norm[t + i * kItems];
  });
}

sycl::event iota_pos(sycl::queue &q, int32_t *pos, int64_t pos0, int rows) {
  return q.parallel_for<DsIota>(sycl::range<1>(static_cast<size_t>(rows)),
                                [=](sycl::id<1> i) { pos[i] = static_cast<int32_t>(pos0 + static_cast<int64_t>(i[0])); });
}

sycl::event qk_prepare(sycl::queue &q, float *qv, const float *q_norm, float *k, const float *k_norm, const float *v,
                       const int32_t *pos, int rows, sycl::half *k_cache, sycl::half *v_cache, int64_t cap) {
  const int heads = qv != nullptr ? kHeads + kKvHeads : kKvHeads;
  return q.parallel_for<DsQkPrep>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * heads * kHeadDim, kHeadDim), [=](sycl::nd_item<1> it) {
        const int d = static_cast<int>(it.get_local_id(0));
        const int gid = static_cast<int>(it.get_group(0));
        const int r = gid / heads, hh = gid % heads;
        const bool is_q = qv != nullptr && hh < kHeads;
        const int kh = is_q ? 0 : hh - (qv != nullptr ? kHeads : 0);
        float *x = is_q ? qv + static_cast<int64_t>(r) * kQ + hh * kHeadDim : k + static_cast<int64_t>(r) * kKV + kh * kHeadDim;
        const float val = x[d];
        const float ss = sycl::reduce_over_group(it.get_group(), val * val, sycl::plus<float>());
        const float nv = val * sycl::rsqrt(ss / static_cast<float>(kHeadDim) + kEps) * (is_q ? q_norm[d] : k_norm[d]);
        x[d] = nv;
        sycl::group_barrier(it.get_group());
        const int half = kHeadDim / 2, i = d % half;
        const float other = x[d < half ? d + half : d - half];
        const int32_t p = pos[r];
        const float ang = static_cast<float>(static_cast<double>(p) * sycl::pow(kRopeTheta, -2.0 * i / kHeadDim));
        const float c = sycl::cos(ang), s = sycl::sin(ang);
        const float out = d < half ? nv * c - other * s : other * s + nv * c;
        sycl::group_barrier(it.get_group());
        x[d] = out;
        if (!is_q) {
          const int64_t cell = static_cast<int64_t>(p % cap) * kKV + kh * kHeadDim + d;
          k_cache[cell] = static_cast<sycl::half>(out);
          v_cache[cell] = static_cast<sycl::half>(v[static_cast<int64_t>(r) * kKV + kh * kHeadDim + d]);
        }
      });
}

// A work-group per (KV head, key split): the three query heads of the group and all 8 rows share each key and value read
// (24 query rows per key). Splits are merged by block_attn_merge's log-sum-exp.
namespace {
constexpr int kAttnSplit = 16;    // keys per split: each key costs 24 group reductions in series, so splits stay short
class DsAttnMerge;
}  // namespace

size_t block_attn_scratch_floats(int64_t max_keys) {
  const int64_t splits = (max_keys + kAttnSplit - 1) / kAttnSplit;
  return static_cast<size_t>(splits) * kBlock * kHeads * (kHeadDim + 2);
}

sycl::event block_attn(sycl::queue &q, const float *qv, const sycl::half *k_cache, const sycl::half *v_cache, int64_t cap, int layer,
                       int64_t pos, float *scratch, float *out) {
  const int64_t lo = context_begin(layer, pos), hi = pos + kBlock;
  const int64_t splits = (hi - lo + kAttnSplit - 1) / kAttnSplit;
  constexpr int kRowsQ = kBlock * 3;   // 24 query rows of one KV head
  auto e = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> qs(kRowsQ * kHeadDim, h);
    h.parallel_for<DsBlockAttn>(
        sycl::nd_range<1>(static_cast<size_t>(splits) * kKvHeads * kHeadDim, kHeadDim), [=](sycl::nd_item<1> it) {
          const int d = static_cast<int>(it.get_local_id(0));
          const int gid = static_cast<int>(it.get_group(0));
          const int g = gid % kKvHeads;
          const int64_t sp = gid / kKvHeads;
          for (int j = 0; j < kRowsQ; ++j) qs[j * kHeadDim + d] = qv[(j / 3) * kQ + (g * 3 + j % 3) * kHeadDim + d];
          sycl::group_barrier(it.get_group());
          const float scale = 1.f / sycl::sqrt(static_cast<float>(kHeadDim));
          float m[kRowsQ], den[kRowsQ], acc[kRowsQ];
          for (int j = 0; j < kRowsQ; ++j) m[j] = -std::numeric_limits<float>::infinity(), den[j] = 0.f, acc[j] = 0.f;
          const int64_t t0 = lo + sp * kAttnSplit, t1 = sycl::min(hi, t0 + kAttnSplit);
          for (int64_t t = t0; t < t1; ++t) {
            const int64_t base = static_cast<int64_t>(t % cap) * kKV + g * kHeadDim;
            const float kd = static_cast<float>(k_cache[base + d]), vd = static_cast<float>(v_cache[base + d]);
            for (int j = 0; j < kRowsQ; ++j) {
              const float s = sycl::reduce_over_group(it.get_group(), qs[j * kHeadDim + d] * kd, sycl::plus<float>()) * scale;
              const float nm = sycl::fmax(m[j], s);
              const float corr = sycl::exp(m[j] - nm), ex = sycl::exp(s - nm);
              den[j] = den[j] * corr + ex;
              acc[j] = acc[j] * corr + ex * vd;
              m[j] = nm;
            }
          }
          for (int j = 0; j < kRowsQ; ++j) {
            const int r = j / 3, hq = g * 3 + j % 3;
            float *o = scratch + ((sp * kBlock + r) * kHeads + hq) * (kHeadDim + 2);
            o[d] = acc[j];
            if (d == 0) o[kHeadDim] = m[j], o[kHeadDim + 1] = den[j];
          }
        });
  });
  return q.parallel_for<DsAttnMerge>(sycl::nd_range<1>(static_cast<size_t>(kBlock) * kHeads * kHeadDim, kHeadDim), e,
                                     [=](sycl::nd_item<1> it) {
                                       const int d = static_cast<int>(it.get_local_id(0));
                                       const int64_t rh = it.get_group(0);
                                       float M = -std::numeric_limits<float>::infinity();
                                       for (int64_t sp = 0; sp < splits; ++sp)
                                         M = sycl::fmax(M, scratch[(sp * kBlock * kHeads + rh) * (kHeadDim + 2) + kHeadDim]);
                                       float den = 0.f, acc = 0.f;
                                       for (int64_t sp = 0; sp < splits; ++sp) {
                                         const float *o = scratch + (sp * kBlock * kHeads + rh) * (kHeadDim + 2);
                                         const float w = sycl::exp(o[kHeadDim] - M);
                                         den += w * o[kHeadDim + 1];
                                         acc += w * o[d];
                                       }
                                       out[(rh / kHeads) * kQ + (rh % kHeads) * kHeadDim + d] = acc / den;
                                     });
}

sycl::event markov_step(sycl::queue &q, const float *ctx_h, const float *ctx_f, const float *bias, const uint16_t *w_sp, int64_t ld,
                        const uint16_t *w1_row, const float *state_in, float *state_out, float *latent) {
  return q.parallel_for<DsMarkovE>(sycl::range<1>(kRank), [=](sycl::item<1> it) SYCL_ESIMD_KERNEL {
    const int j = static_cast<int>(it[0]);
    float raw[3];
    for (int gi = 0; gi < 3; ++gi) {
      const int o = gi * kRank + j;
      const uint16_t *row = w_sp + static_cast<int64_t>(o) * ld;
      esimd::simd<float, kChunk> acc = 0.f;
      for (int c = 0; c < 2 * kRank; c += kChunk) {
        esimd::simd<uint32_t, kChunk> wu = esimd::block_load<uint16_t, kChunk>(row + c);
        wu <<= 16;
        esimd::simd<float, kChunk> x;
        if (c < kRank) {
          x = esimd::block_load<float, kChunk>(state_in + c);
        } else {
          esimd::simd<uint32_t, kChunk> xu = esimd::block_load<uint16_t, kChunk>(w1_row + (c - kRank));
          xu <<= 16;
          x = xu.template bit_cast_view<float>().read();
        }
        acc += wu.template bit_cast_view<float>().read() * x;
      }
      raw[gi] = esimd::reduce<float>(acc, std::plus<>()) + ctx_h[o] + ctx_f[o] + bias[o];
    }
    esimd::simd<float, 4> v;
    v[0] = -raw[0];
    v[1] = 2.f * raw[1];
    v[2] = 2.f * raw[2];
    v[3] = 0.f;
    const esimd::simd<float, 4> e = esimd::exp(v);
    const float g = 1.f / (1.f + e[0]);
    const float tc = 1.f - 2.f / (e[1] + 1.f), tl = 1.f - 2.f / (e[2] + 1.f);
    esimd::simd<float, 1> st = state_in[j];
    state_out[j] = g * st[0] + (1.f - g) * tc;
    latent[j] = tl;
  });
}

sycl::event head_exact(sycl::queue &q, const DsHeadDev &hd, const float *h, const float *latent, float *logits) {
  const DsHeadDev a = hd;
  constexpr int kRowsWg = 8;
  const size_t groups = (static_cast<size_t>(a.n_vocab) + kRowsWg - 1) / kRowsWg;
  return q.parallel_for<DsHeadExact>(
      sycl::nd_range<1>(groups * kRowsWg * kSg, kRowsWg * kSg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const auto sg = it.get_sub_group();
        const int64_t v = static_cast<int64_t>(it.get_group(0)) * kRowsWg + sg.get_group_linear_id();
        if (v >= a.n_vocab) return;
        const float z = sg_row_dot(sg, static_cast<const uint8_t *>(a.head) + v * row_bytes_of(a.head_type, kWidth), a.head_type, h, kWidth) +
                        sg_row_dot(sg, a.fold + v * (kRank / 32) * kQ8Block, DType::Q8_0, latent, kRank) + a.fold_b[v];
        if (sg.get_local_linear_id() == 0) logits[v] = a.cap * sycl::tanh(z / a.cap);
      });
}

sycl::event head_pick(sycl::queue &q, const float *logits, int64_t n_vocab, int32_t *prev, int32_t *ids, float *conf, int i,
                      const uint16_t *w1, uint16_t *w1_row) {
  return q.parallel_for<DsHeadPick>(sycl::nd_range<1>(kPickItems, kPickItems), [=](sycl::nd_item<1> it) {
    const auto g = it.get_group();
    const int t = static_cast<int>(it.get_local_id(0));
    Best b{-std::numeric_limits<float>::infinity(), std::numeric_limits<int32_t>::max()};
    for (int64_t v = t; v < n_vocab; v += kPickItems) b = better(b, {logits[v], static_cast<int32_t>(v)});
    const Best best = group_best(g, b);   // every item holds the pick: no item reads *prev after the write
    float s = 0.f;
    for (int64_t v = t; v < n_vocab; v += kPickItems) s += sycl::exp(logits[v] - best.v);
    s = sycl::reduce_over_group(g, s, sycl::plus<float>());
    if (t == 0) {
      *prev = best.id;
      ids[i] = best.id;
      conf[i] = 1.f / s;
    }
    if (t < kRank) w1_row[t] = w1[static_cast<int64_t>(best.id) * kRank + t];
  });
}

namespace {
class DsScreenQuant;
// The 2-bit code words of a group, 4 codes a byte: word d >> 2 s & 0x03030303 holds the codes of values 16 d + s + 4 b.
inline int screen_group_dot(uint32_t w0, uint32_t w1, const int32_t *rec) {
  int p = 0;
  for (int d = 0; d < 2; ++d)
    for (int sh = 0; sh < 4; ++sh) {
      const uint32_t c = ((d ? w1 : w0) >> (2 * sh)) & 0x03030303u;
      const uint32_t x = static_cast<uint32_t>(rec[d * 4 + sh]);
      for (int b = 0; b < 4; ++b) p += static_cast<int>((c >> (8 * b)) & 3u) * static_cast<int8_t>((x >> (8 * b)) & 0xffu);
    }
  return p;
}
}  // namespace

sycl::event screen_quant(sycl::queue &q, const float *x, int64_t x_stride, int rows, int n, int32_t *rec) {
  const int groups = n / 32;
  return q.parallel_for<DsScreenQuant>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(groups)), [=](sycl::item<2> it) {
    const int i = static_cast<int>(it[0]), g = static_cast<int>(it[1]);
    const float *v = x + i * x_stride + g * 32;
    float amax = 0.f;
    for (int l = 0; l < 32; ++l) amax = sycl::fmax(amax, sycl::fabs(v[l]));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    int32_t *o = rec + (static_cast<int64_t>(i) * groups + g) * kXRec;
    uint32_t words[8] = {};
    int sum = 0;
    for (int l = 0; l < 32; ++l) {
      const int c = static_cast<int>(sycl::round(v[l] * id));
      sum += c;
      const int dd = l / 16, sh = l % 4, b = (l % 16) / 4;   // value 16 dd + 4 b + sh
      words[dd * 4 + sh] |= (static_cast<uint32_t>(c) & 0xffu) << (8 * b);
    }
    for (int w = 0; w < 8; ++w) o[w] = static_cast<int32_t>(words[w]);
    const float dh = static_cast<float>(static_cast<sycl::half>(d));
    o[8] = sycl::bit_cast<int32_t>(dh);
    o[9] = sycl::bit_cast<int32_t>(dh * static_cast<float>(sum));
    for (int w = 10; w < kXRec; ++w) o[w] = 0;
  });
}

sycl::event head_screen_base(sycl::queue &q, const DsHeadDev &hd, const int32_t *h_rec, int rows, float *base) {
  const DsHeadDev a = hd;
  const int64_t n = a.tiles * 32;
  constexpr int G = kWidth / 32;
  return q.parallel_for<DsScreenBase>(sycl::range<1>(static_cast<size_t>(a.tiles)), [=](sycl::item<1> it) SYCL_ESIMD_KERNEL {
    const int64_t r0 = static_cast<int64_t>(it[0]) * 32;   // 32 copy rows, one a lane
    esimd::simd<float, 32> acc[kMaxDrafts];
#pragma unroll
    for (int i = 0; i < kMaxDrafts; ++i) acc[i] = 0.f;
    for (int g = 0; g < G; ++g) {   // each group's codes read once for every draft row
      const uint32_t *cw = reinterpret_cast<const uint32_t *>(a.head_codes + (static_cast<int64_t>(g) * n + r0) * 8);
      esimd::simd<uint32_t, 64> words;
      words.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(cw);
      words.template select<32, 1>(32) = esimd::block_load<uint32_t, 32>(cw + 32);
      const esimd::simd<uint32_t, 32> w0 = words.template select<32, 2>(0), w1 = words.template select<32, 2>(1);
      esimd::simd<uint32_t, 32> u[8];
#pragma unroll
      for (int sh = 0; sh < 4; ++sh) {
        u[sh] = (w0 >> (2 * sh)) & 0x03030303u;
        u[4 + sh] = (w1 >> (2 * sh)) & 0x03030303u;
      }
      const esimd::simd<float, 32> sc = esimd::block_load<sycl::half, 32>(reinterpret_cast<const sycl::half *>(a.head_scales) + static_cast<int64_t>(g) * n + r0);
#pragma unroll
      for (int i = 0; i < kMaxDrafts; ++i) {
        if (i >= rows) break;
        esimd::simd<int32_t, kXRec> rec = esimd::block_load<int32_t, kXRec>(h_rec + (static_cast<int64_t>(i) * G + g) * kXRec);
        esimd::simd<int32_t, 32> p = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const esimd::simd<int32_t, 32> xb = static_cast<int32_t>(rec[w]);
          p = esimd::dp4a<int32_t, int32_t, uint32_t, int32_t, 32>(p, u[w], xb);
        }
        const esimd::simd<float, 2> ds = rec.template select<2, 1>(8).template bit_cast_view<float>().read();
        const esimd::simd<float, 32> pf = p;
        acc[i] += sc * (pf * static_cast<float>(ds[0]) - 1.5f * static_cast<float>(ds[1]));
      }
    }
#pragma unroll
    for (int i = 0; i < kMaxDrafts; ++i)
      if (i < rows) esimd::block_store<float, 32>(base + static_cast<int64_t>(i) * n + r0, acc[i]);
  });
}

sycl::event head_screen_step(sycl::queue &q, const DsHeadDev &hd, const float *base_i, const int32_t *latent_rec, float *approx,
                             float2_t *cand, float2_t *part) {
  const DsHeadDev a = hd;
  const int64_t n = a.tiles * 32;
  return q.parallel_for<DsScreenStep>(sycl::nd_range<1>(static_cast<size_t>(n), 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
    const auto sg = it.get_sub_group();
    const int64_t r = static_cast<int64_t>(it.get_global_id(0));
    const int64_t tile = r >> 5;
    const int lane = static_cast<int>(r & 31);
    const int64_t tok = static_cast<int64_t>(lane) * a.tiles + tile;
    const float ninf = -std::numeric_limits<float>::infinity();
    float v = ninf;
    if (tok < a.n_vocab) {
      float z = base_i[r] + a.fold_b[tok];
      for (int g = 0; g < kRank / 32; ++g) {
        const uint32_t *cw = reinterpret_cast<const uint32_t *>(a.fold_codes + (static_cast<int64_t>(g) * n + r) * 8);
        const int32_t *rec = latent_rec + g * kXRec;
        const int p = screen_group_dot(cw[0], cw[1], rec);
        const float sc = static_cast<float>(sycl::bit_cast<sycl::half>(a.fold_scales[static_cast<int64_t>(g) * n + r]));
        z += sc * (sycl::bit_cast<float>(rec[8]) * static_cast<float>(p) - 1.5f * sycl::bit_cast<float>(rec[9]));
      }
      v = a.cap * sycl::tanh(z / a.cap);
    }
    approx[r] = v;
    const float m = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
    const float e = sycl::reduce_over_group(sg, v > ninf ? sycl::exp(v - m) : 0.f, sycl::plus<float>());
    if (lane == 0) part[tile] = {m, e};
    float mine = v;
    for (int k = 0; k < kScreenKeep; ++k) {   // the tile's best rows, the lower copy row on a tie
      const Best b = group_best(sg, Best{mine, static_cast<int32_t>(r)});
      if (lane == 0) cand[tile * kScreenKeep + k] = {b.v, sycl::bit_cast<float>(b.id)};
      if (b.id == static_cast<int32_t>(r)) mine = ninf;
    }
  });
}

sycl::event head_rescore_pick(sycl::queue &q, const DsHeadDev &hd, const float2_t *cand, const float2_t *part, const float *h,
                              const float *latent, int32_t *prev, int32_t *ids, float *conf, int i, const uint16_t *w1, uint16_t *w1_row) {
  const DsHeadDev a = hd;
  return q.submit([&](sycl::handler &hdl) {
    sycl::local_accessor<int32_t, 1> list(kScreenMaxCand, hdl);
    sycl::local_accessor<float, 1> lp(kScreenMaxCand, hdl), ex(kScreenMaxCand, hdl);
    sycl::local_accessor<int32_t, 1> cnt(1, hdl), hist(256, hdl);
    hdl.parallel_for<DsRescorePick>(sycl::nd_range<1>(kPickItems, kPickItems), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
      const auto g = it.get_group();
      const auto sg = it.get_sub_group();
      const int t = static_cast<int>(it.get_local_id(0));
      const float ninf = -std::numeric_limits<float>::infinity();
      const int64_t nc = a.tiles * kScreenKeep;
      float m = ninf;
      for (int64_t c = t; c < nc; c += kPickItems) m = sycl::fmax(m, cand[c].x());
      m = sycl::reduce_over_group(g, m, sycl::maximum<float>());
      auto qualifies = [&](int64_t c) { return cand[c].x() > ninf && cand[c].x() >= m - kScreenDelta; };
      int total = 0;
      for (int64_t c = t; c < nc; c += kPickItems) total += qualifies(c) ? 1 : 0;
      total = sycl::reduce_over_group(g, total, sycl::plus<int>());
      // over kScreenMaxCand: the key of the kScreenMaxCand-th best (radix select, a byte a pass)
      uint64_t kth = 0;
      if (total > kScreenMaxCand) {
        uint64_t want = 0;
        int need = kScreenMaxCand;
        for (int shift = 56; shift >= 0; shift -= 8) {
          for (int b = t; b < 256; b += kPickItems) hist[b] = 0;
          sycl::group_barrier(g);
          const uint64_t hi_mask = shift == 56 ? 0 : ~((uint64_t{1} << (shift + 8)) - 1);
          for (int64_t c = t; c < nc; c += kPickItems) {
            if (!qualifies(c)) continue;
            const uint64_t key = cand_key(cand[c].x(), sycl::bit_cast<int32_t>(cand[c].y()));
            if ((key & hi_mask) == want) local_atomic(hist[static_cast<int>((key >> shift) & 255)]).fetch_add(1);
          }
          sycl::group_barrier(g);
          int b = 255, above = 0;
          for (; b > 0; --b) {   // every item runs the same scan: the same answer, no broadcast needed
            if (above + hist[b] >= need) break;
            above += hist[b];
          }
          need -= above;
          want |= static_cast<uint64_t>(b) << shift;
          sycl::group_barrier(g);
        }
        kth = want;
      }
      if (t == 0) cnt[0] = 0;
      sycl::group_barrier(g);
      for (int64_t c = t; c < nc; c += kPickItems)
        if (qualifies(c) && (total <= kScreenMaxCand || cand_key(cand[c].x(), sycl::bit_cast<int32_t>(cand[c].y())) >= kth)) {
          const int p = local_atomic(cnt[0]).fetch_add(1);
          if (p < kScreenMaxCand) {
            list[p] = sycl::bit_cast<int32_t>(cand[c].y());
            lp[p] = cand[c].x();
          }
        }
      sycl::group_barrier(g);
      const int n = sycl::min(cnt[0], kScreenMaxCand);
      // a sub-group per candidate: its exact logit, by token from here
      for (int c = static_cast<int>(sg.get_group_linear_id()); c < n; c += kPickItems / kSg) {
        const int64_t tok = static_cast<int64_t>(list[c] & 31) * a.tiles + (list[c] >> 5);
        const float z = sg_row_dot(sg, static_cast<const uint8_t *>(a.head) + tok * row_bytes_of(a.head_type, kWidth), a.head_type, h, kWidth) +
                        sg_row_dot(sg, a.fold + tok * (kRank / 32) * kQ8Block, DType::Q8_0, latent, kRank) + a.fold_b[tok];
        if (sg.get_local_linear_id() == 0) ex[c] = a.cap * sycl::tanh(z / a.cap);
      }
      sycl::group_barrier(g);
      Best b{ninf, std::numeric_limits<int32_t>::max()};
      for (int c = t; c < n; c += kPickItems) b = better(b, {ex[c], static_cast<int32_t>(static_cast<int64_t>(list[c] & 31) * a.tiles + (list[c] >> 5))});
      const Best best = group_best(g, b);   // every item holds the pick (never a stale *prev)
      float s = 0.f;
      for (int64_t tl = t; tl < a.tiles; tl += kPickItems)
        if (part[tl].y() > 0.f) s += part[tl].y() * sycl::exp(part[tl].x() - best.v);
      for (int c = t; c < n; c += kPickItems) s += sycl::exp(ex[c] - best.v) - sycl::exp(lp[c] - best.v);
      s = sycl::reduce_over_group(g, s, sycl::plus<float>());
      if (t == 0) {
        *prev = best.id;
        ids[i] = best.id;
        conf[i] = 1.f / sycl::fmax(s, 1.f);
      }
      if (t < kRank) w1_row[t] = w1[static_cast<int64_t>(best.id) * kRank + t];
    });
  });
}

sycl::event fold(sycl::queue &q, const void *head, DType head_type, int64_t n_vocab, const uint16_t *out_w, const float *out_b,
                 uint8_t *fold_q8, float *fold_b) {
  return q.parallel_for<DsFold>(sycl::nd_range<1>(static_cast<size_t>(n_vocab) * kRank, kRank), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
    const int64_t v = static_cast<int64_t>(it.get_group(0));
    const int c = static_cast<int>(it.get_local_id(0));
    const uint8_t *row = static_cast<const uint8_t *>(head) + v * row_bytes_of(head_type, kWidth);
    float acc = 0.f, b = 0.f;
    for (int e = 0; e < kWidth; ++e) {
      const float hv = head_type == DType::Q8_0
                           ? halff(row + (e / 32) * kQ8Block) * static_cast<float>(static_cast<int8_t>(row[(e / 32) * kQ8Block + 2 + e % 32]))
                           : bf16f(reinterpret_cast<const uint16_t *>(row)[e]);
      acc += hv * bf16f(out_w[static_cast<int64_t>(e) * kRank + c]);
      if (e % kRank == c) b += hv * out_b[e];
    }
    b = sycl::reduce_over_group(it.get_group(), b, sycl::plus<float>());
    if (c == 0) fold_b[v] = b;
    const auto sg = it.get_sub_group();   // 32 columns: one Q8_0 block (ggml quantize_row_q8_0_ref)
    const float amax = sycl::reduce_over_group(sg, sycl::fabs(acc), sycl::maximum<float>());
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    uint8_t *blk = fold_q8 + v * (kRank / 32) * kQ8Block + (c / 32) * kQ8Block;
    blk[2 + c % 32] = static_cast<uint8_t>(static_cast<int8_t>(sycl::round(acc * id)));
    if (c % 32 == 0) {
      const uint16_t dh = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(d));
      blk[0] = static_cast<uint8_t>(dh & 255);
      blk[1] = static_cast<uint8_t>(dh >> 8);
    }
  });
}

sycl::event screen_pack(sycl::queue &q, const void *m, DType type, int64_t n_rows, int cols, uint8_t *codes, uint16_t *scales) {
  const int64_t tiles = (n_rows + 31) / 32, rows = tiles * 32;
  const int groups = cols / 32;
  return q.parallel_for<DsScreenPack>(sycl::range<2>(static_cast<size_t>(groups), static_cast<size_t>(rows)), [=](sycl::item<2> it) {
    const int g = static_cast<int>(it[0]);
    const int64_t r = static_cast<int64_t>(it[1]);
    const int64_t tok = (r & 31) * tiles + (r >> 5);
    uint8_t *c = codes + (static_cast<int64_t>(g) * rows + r) * 8;
    if (tok >= n_rows) {
      for (int b = 0; b < 8; ++b) c[b] = 0;
      scales[static_cast<int64_t>(g) * rows + r] = 0;
      return;
    }
    const uint8_t *row = static_cast<const uint8_t *>(m) + tok * row_bytes_of(type, cols);
    float w[32];
    for (int l = 0; l < 32; ++l) {
      const int e = g * 32 + l;
      w[l] = type == DType::Q8_0 ? halff(row + g * kQ8Block) * static_cast<float>(static_cast<int8_t>(row[g * kQ8Block + 2 + l]))
                                 : bf16f(reinterpret_cast<const uint16_t *>(row)[e]);
    }
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = sycl::fmax(amax, sycl::fabs(w[l]));
    auto level = [](float x, float sh) { return sycl::min(3, sycl::max(0, static_cast<int>(sycl::floor(x / sh + 2.0f)))); };
    float best_s = amax / 1.5f, best_e = std::numeric_limits<float>::infinity();
    for (int t = 0; t < 6; ++t) {
      const float s = amax / 1.5f * (1.0f - 0.1f * static_cast<float>(t));
      const float sh = static_cast<float>(static_cast<sycl::half>(s));
      float e = 0.f;
      for (int l = 0; l < 32; ++l) {
        const float rr = (static_cast<float>(level(w[l], sh)) - 1.5f) * sh - w[l];
        e += rr * rr;
      }
      if (e < best_e) best_e = e, best_s = s;
    }
    const float sh = static_cast<float>(static_cast<sycl::half>(best_s));
    float ww = 0.f, wr = 0.f;
    for (int b = 0; b < 8; ++b) c[b] = 0;
    for (int l = 0; l < 32; ++l) {
      const int lv = level(w[l], sh);
      c[l / 4] = static_cast<uint8_t>(c[l / 4] | (lv << (2 * (l % 4))));
      ww += w[l] * w[l];
      wr += w[l] * (static_cast<float>(lv) - 1.5f) * sh;
    }
    const float stored = wr > 0.f ? sh * sycl::sqrt(ww / wr) : sh;
    scales[static_cast<int64_t>(g) * rows + r] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(stored));
  });
}
#endif

}  // namespace xenithium::kernels::dspark
