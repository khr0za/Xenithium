// Xenithium · the DSpark drafter's kernels (xenithium/kernels/drafter/dspark.hpp): the CPU reference, then the B70 launchers.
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

float screen_dot(const DsparkScreen &s, int64_t r, const float *x) {
  const int groups = s.cols / 32;
  float acc = 0.f;
  for (int g = 0; g < groups; ++g) {
    const uint8_t *c = s.codes.data() + (static_cast<size_t>(r) * groups + g) * 8;
    float dot = 0.f, sum = 0.f;
    for (int l = 0; l < 32; ++l) {
      const int code = (c[l / 4] >> (2 * (l % 4))) & 3;
      dot += static_cast<float>(code) * x[g * 32 + l];
      sum += x[g * 32 + l];
    }
    acc += f16_to_f32(s.scales[static_cast<size_t>(r) * groups + g]) * (dot - 1.5f * sum);
  }
  return acc;
}
}  // namespace

DsparkScreen screen_pack(const DsparkTensorView &m) {
  DsparkScreen s;
  s.n_rows = m.rows;
  s.tiles = tiles_of(m.rows);
  s.cols = static_cast<int>(m.cols);
  const int groups = s.cols / 32;
  s.codes.assign(static_cast<size_t>(s.tiles) * 32 * groups * 8, 0);
  s.scales.assign(static_cast<size_t>(s.tiles) * 32 * groups, 0);
  for (int64_t r = 0; r < s.tiles * 32; ++r) {
    const int64_t tok = token_of(r, s.tiles);
    if (tok >= m.rows) continue;  // past the vocabulary: zeros, never a candidate
    for (int g = 0; g < groups; ++g) {
      float w[32], amax = 0.f;
      for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l] = view_at(m, tok, g * 32 + l)));
      const float sc = amax / 1.5f, inv = sc != 0.f ? 1.f / sc : 0.f;
      s.scales[static_cast<size_t>(r) * groups + g] = f32_to_f16(sc);
      uint8_t *c = s.codes.data() + (static_cast<size_t>(r) * groups + g) * 8;
      for (int l = 0; l < 32; ++l) {  // levels -1.5, -0.5, 0.5, 1.5 (x scale): boundaries -1, 0, 1
        const int code = std::clamp(static_cast<int>(std::floor(w[l] * inv)) + 2, 0, 3);
        c[l / 4] = static_cast<uint8_t>(c[l / 4] | (code << (2 * (l % 4))));
      }
    }
  }
  return s;
}

DsparkPick head_screen_ref(const DsparkHeadArgs &a, const float *h, const float *latent) {
  const int64_t tiles = a.head_sc->tiles;
  std::vector<float> approx(static_cast<size_t>(tiles) * 32, -std::numeric_limits<float>::infinity());
  for (int64_t r = 0; r < tiles * 32; ++r) {
    const int64_t tok = token_of(r, tiles);
    if (tok >= a.n_vocab) continue;
    const float z = screen_dot(*a.head_sc, r, h) + screen_dot(*a.fold_sc, r, latent) + a.fold_b[tok];
    approx[static_cast<size_t>(r)] = a.cap * std::tanh(z / a.cap);
  }
  // per tile the best `screen_keep` rows (ties to the lower copy row), then those within the margin of the best,
  // the margin halved until at most `screen_max` remain
  std::vector<std::pair<float, int64_t>> cand;
  for (int64_t t = 0; t < tiles; ++t) {
    std::vector<std::pair<float, int64_t>> tile;
    for (int l = 0; l < 32; ++l) tile.push_back({approx[static_cast<size_t>(t * 32 + l)], t * 32 + l});
    std::stable_sort(tile.begin(), tile.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
    for (int k = 0; k < a.screen_keep && k < 32; ++k)
      if (std::isfinite(tile[static_cast<size_t>(k)].first)) cand.push_back(tile[static_cast<size_t>(k)]);
  }
  float best_approx = -std::numeric_limits<float>::infinity();
  for (const auto &c : cand) best_approx = std::max(best_approx, c.first);
  float margin = a.screen_margin;
  std::vector<int64_t> rows;
  for (;;) {
    rows.clear();
    for (const auto &c : cand)
      if (c.first >= best_approx - margin) rows.push_back(c.second);
    if (static_cast<int>(rows.size()) <= a.screen_max) break;
    margin *= 0.5f;
  }
  DsparkPick p;
  p.rescored = static_cast<int>(rows.size());
  float best = -std::numeric_limits<float>::infinity();
  int64_t best_tok = std::numeric_limits<int64_t>::max();
  std::vector<float> exact(rows.size());
  for (size_t c = 0; c < rows.size(); ++c) {
    const int64_t tok = token_of(rows[c], tiles);
    exact[c] = head_logit_ref(a, tok, h, latent);
    if (exact[c] > best || (exact[c] == best && tok < best_tok)) {
      best = exact[c];
      best_tok = tok;
    }
  }
  p.id = static_cast<int32_t>(best_tok);
  // confidence: the approximate softmax sum with the rescored rows made exact
  float m = best;
  for (int64_t r = 0; r < tiles * 32; ++r) m = std::max(m, approx[static_cast<size_t>(r)]);
  double s = 0.0;
  for (int64_t r = 0; r < tiles * 32; ++r)
    if (std::isfinite(approx[static_cast<size_t>(r)])) s += std::exp(static_cast<double>(approx[static_cast<size_t>(r)]) - m);
  for (size_t c = 0; c < rows.size(); ++c)
    s += std::exp(static_cast<double>(exact[c]) - m) - std::exp(static_cast<double>(approx[static_cast<size_t>(rows[c])]) - m);
  p.conf = static_cast<float>(std::exp(static_cast<double>(best) - m) / s);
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
class DsHeadExact;
class DsHeadPick;
class DsHeadScreen;
class DsRescorePick;

constexpr int kChunk = 32;
constexpr int kAttnItems = 128;   // a work-group per (block row, query head): one item per head channel
constexpr int kPickItems = 1024;

inline float q8_dot(const uint8_t *row, const float *x, int nb) {
  float acc = 0.f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = row + b * kQ8Block;
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(blk[0] | (blk[1] << 8))));
    float s = 0.f;
    for (int l = 0; l < 32; ++l) s += static_cast<float>(static_cast<int8_t>(blk[2 + l])) * x[b * 32 + l];
    acc += d * s;
  }
  return acc;
}

inline float exact_logit(const uint8_t *head_q8, const uint8_t *fold_q8, const float *fold_b, float cap, int64_t v, const float *h,
                         const float *latent) {
  const float z = q8_dot(head_q8 + v * (kWidth / 32) * kQ8Block, h, kWidth / 32) +
                  q8_dot(fold_q8 + v * (kRank / 32) * kQ8Block, latent, kRank / 32) + fold_b[v];
  return cap * sycl::tanh(z / cap);
}

// lowest ID among equal maxima: (value, -id) ordered
struct Best {
  float v;
  int32_t id;
};
inline Best better(Best a, Best b) { return (b.v > a.v || (b.v == a.v && b.id < a.id)) ? b : a; }

inline Best group_best(sycl::group<1> g, Best b) {
  const float m = sycl::reduce_over_group(g, b.v, sycl::maximum<float>());
  const int32_t id = sycl::reduce_over_group(g, b.v == m ? b.id : std::numeric_limits<int32_t>::max(), sycl::minimum<int32_t>());
  return {m, id};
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

sycl::event block_attn(sycl::queue &q, const float *qv, const sycl::half *k_cache, const sycl::half *v_cache, int64_t cap, int layer,
                       int64_t pos, float *out) {
  const int64_t lo = context_begin(layer, pos), hi = pos + kBlock;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> qs(kHeadDim, h);
    h.parallel_for<DsBlockAttn>(sycl::nd_range<1>(static_cast<size_t>(kBlock) * kHeads * kAttnItems, kAttnItems),
                                [=](sycl::nd_item<1> it) {
                                  const int d = static_cast<int>(it.get_local_id(0));
                                  const int gid = static_cast<int>(it.get_group(0));
                                  const int r = gid / kHeads, hq = gid % kHeads, g = hq / (kHeads / kKvHeads);
                                  qs[d] = qv[static_cast<int64_t>(r) * kQ + hq * kHeadDim + d];
                                  sycl::group_barrier(it.get_group());
                                  const float scale = 1.f / sycl::sqrt(static_cast<float>(kHeadDim));
                                  float m = -std::numeric_limits<float>::infinity(), den = 0.f, acc = 0.f;
                                  for (int64_t t = lo; t < hi; ++t) {  // online softmax; a work-group shares each score
                                    const int64_t base = static_cast<int64_t>(t % cap) * kKV + g * kHeadDim;
                                    const float part = qs[d] * static_cast<float>(k_cache[base + d]);
                                    const float s = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>()) * scale;
                                    const float nm = sycl::fmax(m, s);
                                    const float corr = sycl::exp(m - nm), e = sycl::exp(s - nm);
                                    den = den * corr + e;
                                    acc = acc * corr + e * static_cast<float>(v_cache[base + d]);
                                    m = nm;
                                  }
                                  out[static_cast<int64_t>(r) * kQ + hq * kHeadDim + d] = acc / den;
                                });
  });
}

sycl::event markov_step(sycl::queue &q, const float *ctx, const uint16_t *w_sp, const uint16_t *w1_row, const float *state_in,
                        float *state_out, float *latent) {
  return q.parallel_for<DsMarkovE>(sycl::range<1>(kRank), [=](sycl::item<1> it) SYCL_ESIMD_KERNEL {
    const int j = static_cast<int>(it[0]);
    float raw[3];
    for (int gi = 0; gi < 3; ++gi) {
      const uint16_t *row = w_sp + static_cast<int64_t>(gi * kRank + j) * 2 * kRank;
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
      raw[gi] = esimd::reduce<float>(acc, std::plus<>()) + ctx[gi * kRank + j];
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

sycl::event head_exact(sycl::queue &q, const uint8_t *head_q8, const uint8_t *fold_q8, const float *fold_b, int64_t n_vocab, float cap,
                       const float *h, const float *latent, float *logits) {
  return q.parallel_for<DsHeadExact>(sycl::range<1>(static_cast<size_t>(n_vocab)), [=](sycl::item<1> it) {
    const int64_t v = static_cast<int64_t>(it[0]);
    logits[v] = exact_logit(head_q8, fold_q8, fold_b, cap, v, h, latent);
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

sycl::event head_screen(sycl::queue &q, const uint8_t *head_codes, const uint16_t *head_scales, const uint8_t *fold_codes,
                        const uint16_t *fold_scales, const float *fold_b, int64_t n_vocab, int64_t tiles, float cap, const float *h,
                        const float *latent, float *approx) {
  return q.parallel_for<DsHeadScreen>(sycl::range<1>(static_cast<size_t>(tiles) * 32), [=](sycl::item<1> it) {
    const int64_t r = static_cast<int64_t>(it[0]);
    const int64_t tok = (r & 31) * tiles + (r >> 5);
    if (tok >= n_vocab) {
      approx[r] = -std::numeric_limits<float>::infinity();
      return;
    }
    auto dot = [&](const uint8_t *codes, const uint16_t *scales, int groups, const float *x) {
      float acc = 0.f;
      for (int gi = 0; gi < groups; ++gi) {
        const uint8_t *c = codes + (r * groups + gi) * 8;
        float d = 0.f, s = 0.f;
        for (int l = 0; l < 32; ++l) {
          d += static_cast<float>((c[l / 4] >> (2 * (l % 4))) & 3) * x[gi * 32 + l];
          s += x[gi * 32 + l];
        }
        acc += static_cast<float>(sycl::bit_cast<sycl::half>(scales[r * groups + gi])) * (d - 1.5f * s);
      }
      return acc;
    };
    const float z = dot(head_codes, head_scales, kWidth / 32, h) + dot(fold_codes, fold_scales, kRank / 32, latent) + fold_b[tok];
    approx[r] = cap * sycl::tanh(z / cap);
  });
}

sycl::event head_rescore_pick(sycl::queue &q, const float *approx, int64_t n_vocab, int64_t tiles, int keep, float margin,
                              const uint8_t *head_q8, const uint8_t *fold_q8, const float *fold_b, float cap, const float *h,
                              const float *latent, int32_t *prev, int32_t *ids, float *conf, int i, const uint16_t *w1,
                              uint16_t *w1_row) {
  return q.submit([&](sycl::handler &hd) {
    sycl::local_accessor<int32_t, 1> list(kScreenMaxCand, hd);
    sycl::local_accessor<float, 1> ex(kScreenMaxCand, hd);
    sycl::local_accessor<int32_t, 1> cnt(1, hd);
    hd.parallel_for<DsRescorePick>(sycl::nd_range<1>(kPickItems, kPickItems), [=](sycl::nd_item<1> it) {
      const auto g = it.get_group();
      const int t = static_cast<int>(it.get_local_id(0));
      const float ninf = -std::numeric_limits<float>::infinity();
      // a row survives its tile when fewer than `keep` rows of the tile beat it (ties to the lower copy row)
      auto survives = [&](int64_t r) {
        const float v = approx[r];
        if (!(v > ninf)) return false;
        int above = 0;
        const int64_t t0 = r & ~int64_t{31};
        for (int l = 0; l < 32; ++l) {
          const float o = approx[t0 + l];
          above += (o > v || (o == v && t0 + l < r)) ? 1 : 0;
        }
        return above < keep;
      };
      float am = ninf;
      for (int64_t r = t; r < tiles * 32; r += kPickItems) am = sycl::fmax(am, approx[r]);
      am = sycl::reduce_over_group(g, am, sycl::maximum<float>());
      float mg = margin;
      for (;;) {  // halve the margin until the candidates fit (the same set the CPU reference takes)
        int n = 0;
        for (int64_t r = t; r < tiles * 32; r += kPickItems) n += (approx[r] >= am - mg && survives(r)) ? 1 : 0;
        n = sycl::reduce_over_group(g, n, sycl::plus<int>());
        if (n <= kScreenMaxCand) break;
        mg *= 0.5f;
      }
      if (t == 0) cnt[0] = 0;
      sycl::group_barrier(g);
      for (int64_t r = t; r < tiles * 32; r += kPickItems)
        if (approx[r] >= am - mg && survives(r)) {
          sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
              c(cnt[0]);
          list[c.fetch_add(1)] = static_cast<int32_t>(r);
        }
      sycl::group_barrier(g);
      const int n = cnt[0];
      for (int c = t; c < n; c += kPickItems) {
        const int64_t tok = (list[c] & 31) * tiles + (list[c] >> 5);
        ex[c] = exact_logit(head_q8, fold_q8, fold_b, cap, tok, h, latent);
      }
      sycl::group_barrier(g);
      Best b{ninf, std::numeric_limits<int32_t>::max()};
      for (int c = t; c < n; c += kPickItems)
        b = better(b, {ex[c], static_cast<int32_t>((list[c] & 31) * tiles + (list[c] >> 5))});
      const Best best = group_best(g, b);   // every item holds the pick (Basalt ee91017: never a stale *prev)
      const float m = sycl::fmax(am, best.v);
      float s = 0.f;
      for (int64_t r = t; r < tiles * 32; r += kPickItems)
        if (approx[r] > ninf) s += sycl::exp(approx[r] - m);
      for (int c = t; c < n; c += kPickItems) s += sycl::exp(ex[c] - m) - sycl::exp(approx[list[c]] - m);
      s = sycl::reduce_over_group(g, s, sycl::plus<float>());
      if (t == 0) {
        *prev = best.id;
        ids[i] = best.id;
        conf[i] = sycl::exp(best.v - m) / s;
      }
      if (t < kRank) w1_row[t] = w1[static_cast<int64_t>(best.id) * kRank + t];
    });
  });
}
#endif

}  // namespace xenithium::kernels::dspark
