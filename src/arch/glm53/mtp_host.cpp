// Xenithium · glm53 MTP drafter, host part: the expert repack (Q2_K / Q3_K / Q4_K -> IQ4_XS / Q6_K / IQ3_S / IQ3_XXS /
// IQ2_XXS) and the fp32 reference of one draft pass. Semantics and the sidecar format: xenithium/arch/glm53/mtp_drafter.hpp.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

float half_to_float(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

// The smallest positive fp16 >= f (f > 0, below the fp16 maximum).
uint16_t half_at_least(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  if (half_to_float(bits) < f) ++bits;
  return bits ? bits : 1;
}

// ---- Q6_K ------------------------------------------------------------------------------------------------------------
// Sub-block j (16 weights) is exact with block scale d: its int8 scale and codes, such that (d x scale) x code == v in
// fp32 (the decoder's order). The candidates come from the largest weight as code +-1 .. +-32.
bool q6k_exact_sub(const float *v, float d, int8_t *scale, int8_t *code) {
  int big = 0;
  for (int i = 1; i < 16; ++i)
    if (std::fabs(v[i]) > std::fabs(v[big])) big = i;
  if (v[big] == 0.f) {
    *scale = 0;
    std::memset(code, 0, 16);
    return true;
  }
  if (d == 0.f) return false;
  for (int c = 1; c <= 32; ++c) {
    for (const int sign : {1, -1}) {
      const float s = std::nearbyint(v[big] / (d * static_cast<float>(sign * c)));
      if (s == 0.f || s < -128.f || s > 127.f) continue;
      const float step = d * s;
      bool ok = true;
      for (int i = 0; i < 16 && ok; ++i) {
        const float q = std::nearbyint(v[i] / step);
        ok = q >= -32.f && q <= 31.f && step * q == v[i];
        code[i] = static_cast<int8_t>(q);
      }
      if (ok) {
        *scale = static_cast<int8_t>(s);
        return true;
      }
    }
  }
  return false;
}

void q6k_lossy(const float *v, uint16_t *d_bits, int8_t *scale, int8_t *code) {
  float pos[16], neg[16], gmax = 0;
  for (int j = 0; j < 16; ++j) {
    pos[j] = neg[j] = 0;
    for (int i = 0; i < 16; ++i) {
      pos[j] = std::max(pos[j], v[j * 16 + i]);
      neg[j] = std::max(neg[j], -v[j * 16 + i]);
    }
    gmax = std::max(gmax, std::max(pos[j] / 31.f, neg[j] / 32.f));
  }
  std::memset(code, 0, 256);
  std::memset(scale, 0, 16);
  *d_bits = 0;
  if (!(gmax > 0.f)) return;
  *d_bits = half_at_least(gmax / 127.f);
  const float d = half_to_float(*d_bits);
  for (int j = 0; j < 16; ++j) {
    if (pos[j] == 0.f && neg[j] == 0.f) continue;
    int lo = 1;  // the smallest scale whose codes reach the sub-block's extremes
    while (lo < 127 && (d * static_cast<float>(lo) * 31.f < pos[j] || d * static_cast<float>(lo) * 32.f < neg[j])) ++lo;
    double best = -1;
    for (int s = lo; s <= std::min(127, lo + 7); ++s) {
      const float step = d * static_cast<float>(s);
      int8_t c[16];
      double err = 0;
      for (int i = 0; i < 16; ++i) {
        const float q = std::clamp(std::nearbyint(v[j * 16 + i] / step), -32.f, 31.f);
        c[i] = static_cast<int8_t>(q);
        const double e = static_cast<double>(step * q) - v[j * 16 + i];
        err += e * e;
      }
      if (best < 0 || err < best) {
        best = err;
        scale[j] = static_cast<int8_t>(s);
        std::memcpy(code + j * 16, c, 16);
      }
    }
  }
}

// ---- IQ4_XS ----------------------------------------------------------------------------------------------------------
constexpr int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// The code whose value is nearest to t.
int iq4_nearest(float t) {
  int lo = 0, hi = 15;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (t < static_cast<float>(kIq4nl[mid])) hi = mid;
    else lo = mid;
  }
  return t - static_cast<float>(kIq4nl[lo]) <= static_cast<float>(kIq4nl[hi]) - t ? lo : hi;
}

// Codes of 32 weights at scale dl, and their squared error.
double iq4_assign(const float *v, float dl, uint8_t *idx) {
  double err = 0;
  const float inv = dl != 0.f ? 1.f / dl : 0.f;
  for (int i = 0; i < 32; ++i) {
    idx[i] = static_cast<uint8_t>(dl != 0.f ? iq4_nearest(v[i] * inv) : 8);
    const double e = static_cast<double>(dl * static_cast<float>(kIq4nl[idx[i]])) - v[i];
    err += e * e;
  }
  return err;
}

// ---- IQ2_XXS / IQ3_XXS / IQ3_S ------------------------------------------------------------------------------------------
// A grid as float columns: entry e holds G magnitudes mag[j][e]; hn[e] = half its squared norm.
template <int G, int N>
struct IqGrid {
  alignas(64) float mag[G][N] = {}, hn[N] = {};
  template <typename T>
  constexpr explicit IqGrid(const T *table) {
    for (int e = 0; e < N; ++e)
      for (int j = 0; j < G; ++j) {
        mag[j][e] = static_cast<float>((table[e] >> (8 * j)) & 0xff);
        hn[e] += 0.5f * mag[j][e] * mag[j][e];
      }
  }
};
constexpr IqGrid<8, 256> kGrid2xxs(k::iq::iq2xxs_grid);
constexpr IqGrid<4, 256> kGrid3xxs(k::iq::iq3xxs_grid);
constexpr IqGrid<4, 512> kGrid3s(k::iq::iq3s_grid);
constexpr int kIqScaleTries = 10;  // real scales tried per 32 weights: the largest |weight| at 0.5 .. 1.4 of the grid's top

// The largest dot[e] - s x hn[e] over a grid's entries: a group's squared error at scale s is |a|^2 - 2 s x it.
// entry (may be null) gets that entry. 16 independent maxima: the loops vectorise with no reordering.
template <int N>
float grid_best(const float *dot, const float *hn, float s, uint16_t *entry) {
  alignas(64) float sc[N];
  for (int e = 0; e < N; ++e) sc[e] = dot[e] - s * hn[e];
  float m[16];
  for (int l = 0; l < 16; ++l) m[l] = sc[l];
  for (int e = 16; e < N; e += 16)
    for (int l = 0; l < 16; ++l) m[l] = m[l] < sc[e + l] ? sc[e + l] : m[l];
  float best = m[0];
  for (int l = 1; l < 16; ++l) best = std::max(best, m[l]);
  if (entry) {
    int e = 0;
    while (e < N - 1 && sc[e] != best) ++e;
    *entry = static_cast<uint16_t>(e);
  }
  return best;
}

// The search of one super-block on a grid of N entries of G weights; weight = d x unit x (0.5 + scale) x magnitude x
// sign. Per 32 weights: the real scale of least squared error (kIqScaleTries tries, each group on its nearest entry).
// d = the fp16 that puts the largest real scale at code 15. Then per 32 weights the code (the nearest and its two
// neighbours) and the entries of least squared error. sign[32]: bit j = weight j of the 8 is negative. parity: only sign
// bytes with an even count of bits exist (ksigns_iq2xs); an odd one flips the weight of smallest magnitude, and the
// search takes that weight's target as negative. Returns d's fp16 bits; 0 = an all-zero block (nothing else is set).
template <int G, int N>
uint16_t iq_grid_search(const IqGrid<G, N> &t, const float *v, float unit, float top, bool parity, uint8_t *scale, uint16_t *entry, uint8_t *sign) {
  constexpr int kGroups = 32 / G;
  alignas(64) float dot[8][kGroups][N];
  float r[8], rmax = 0;
  for (int ib = 0; ib < 8; ++ib) {
    float a[32], amax = 0;
    for (int l = 0; l < 4; ++l) {
      const float *x = v + ib * 32 + l * 8;
      float *al = a + l * 8;
      int bits = 0, small = 0;
      for (int j = 0; j < 8; ++j) {
        al[j] = std::fabs(x[j]);
        bits |= (x[j] < 0.f) << j;
        if (al[j] < al[small]) small = j;
        amax = std::max(amax, al[j]);
      }
      if (parity && __builtin_popcount(static_cast<unsigned>(bits)) % 2) al[small] = -al[small], bits ^= 1 << small;
      sign[ib * 4 + l] = static_cast<uint8_t>(bits);
    }
    for (int g = 0; g < kGroups; ++g) {
      float *d = dot[ib][g];
      for (int e = 0; e < N; ++e) d[e] = a[g * G] * t.mag[0][e];
      for (int j = 1; j < G; ++j)
        for (int e = 0; e < N; ++e) d[e] += a[g * G + j] * t.mag[j][e];
    }
    r[ib] = 0;
    if (amax == 0.f) continue;
    float best = 0;
    for (int c = 0; c < kIqScaleTries; ++c) {
      const float s = amax / top * (0.5f + 0.1f * static_cast<float>(c));
      float sum = 0;
      for (int g = 0; g < kGroups; ++g) sum += grid_best<N>(dot[ib][g], t.hn, s, nullptr);
      if (s * sum > best) best = s * sum, r[ib] = s;
    }
    rmax = std::max(rmax, r[ib]);
  }
  if (!(rmax > 0.f)) return 0;
  const uint16_t d_bits = half_at_least(rmax / (15.5f * unit));
  const float d = half_to_float(d_bits) * unit;
  for (int ib = 0; ib < 8; ++ib) {
    const int s0 = static_cast<int>(std::nearbyint(r[ib] / d - 0.5f));
    float best = 0;
    int code = -1;
    for (int s = std::max(0, s0 - 1); s <= std::min(15, s0 + 1); ++s) {
      const float db = d * (0.5f + static_cast<float>(s));
      float sum = 0;
      for (int g = 0; g < kGroups; ++g) sum += grid_best<N>(dot[ib][g], t.hn, db, nullptr);
      if (code < 0 || db * sum > best) best = db * sum, code = s;
    }
    scale[ib] = static_cast<uint8_t>(code);
    for (int g = 0; g < kGroups; ++g) grid_best<N>(dot[ib][g], t.hn, d * (0.5f + static_cast<float>(code)), entry + ib * kGroups + g);
  }
  return d_bits;
}

// The u32 of 32 weights in IQ2_XXS / IQ3_XXS: four 7-bit sign codes (ksigns_iq2xs[code] = the sign byte), the scale on top.
uint32_t iq_sign_word(const uint8_t *sign, uint8_t scale) {
  uint32_t a = static_cast<uint32_t>(scale) << 28;
  for (int l = 0; l < 4; ++l) a |= static_cast<uint32_t>(sign[l] & 127) << (7 * l);
  return a;
}

}  // namespace

void mtp_iq2xxs_encode(const float *v, uint8_t *out) {
  uint8_t scale[8], sign[32];
  uint16_t entry[32];
  std::memset(out, 0, 66);
  const uint16_t d_bits = iq_grid_search(kGrid2xxs, v, 0.25f, 43.f, true, scale, entry, sign);
  if (!d_bits) return;
  std::memcpy(out, &d_bits, 2);
  for (int ib = 0; ib < 8; ++ib) {
    uint8_t *q = out + k::iq::kIq2xxsQs + 8 * ib;
    for (int l = 0; l < 4; ++l) q[l] = static_cast<uint8_t>(entry[4 * ib + l]);
    const uint32_t a1 = iq_sign_word(sign + 4 * ib, scale[ib]);
    std::memcpy(q + 4, &a1, 4);
  }
}

void mtp_iq3xxs_encode(const float *v, uint8_t *out) {
  uint8_t scale[8], sign[32];
  uint16_t entry[64];
  std::memset(out, 0, 98);
  const uint16_t d_bits = iq_grid_search(kGrid3xxs, v, 0.5f, 62.f, true, scale, entry, sign);
  if (!d_bits) return;
  std::memcpy(out, &d_bits, 2);
  for (int g = 0; g < 64; ++g) out[k::iq::kIq3xxsQs + g] = static_cast<uint8_t>(entry[g]);
  for (int ib = 0; ib < 8; ++ib) {
    const uint32_t a = iq_sign_word(sign + 4 * ib, scale[ib]);
    std::memcpy(out + k::iq::kIq3xxsSs + 4 * ib, &a, 4);
  }
}

void mtp_iq3s_encode(const float *v, uint8_t *out) {
  uint8_t scale[8], sign[32];
  uint16_t entry[64];
  std::memset(out, 0, 110);
  const uint16_t d_bits = iq_grid_search(kGrid3s, v, 2.f, 15.f, false, scale, entry, sign);
  if (!d_bits) return;
  std::memcpy(out, &d_bits, 2);
  for (int g = 0; g < 64; ++g) {
    out[k::iq::kIq3sQs + g] = static_cast<uint8_t>(entry[g]);
    out[k::iq::kIq3sQh + g / 8] |= static_cast<uint8_t>((entry[g] >> 8) << (g % 8));
  }
  std::memcpy(out + k::iq::kIq3sSigns, sign, 32);
  for (int ib = 0; ib < 8; ++ib) out[k::iq::kIq3sScales + ib / 2] |= static_cast<uint8_t>(scale[ib] << (4 * (ib % 2)));
}

void mtp_q6k_encode(const float *v, uint16_t d_hint, uint8_t *out) {
  int8_t scale[16], code[256];
  uint16_t d_bits = d_hint;
  bool exact = d_hint != 0;
  for (int j = 0; j < 16 && exact; ++j) exact = q6k_exact_sub(v + j * 16, half_to_float(d_hint), &scale[j], code + j * 16);
  if (!exact) q6k_lossy(v, &d_bits, scale, code);
  std::memset(out, 0, 210);
  for (int i = 0; i < 256; ++i) {
    const int q = code[i] + 32, half = i / 128, quarter = i % 128 / 32, l = i % 32;
    out[half * 64 + l + (quarter & 1 ? 32 : 0)] |= static_cast<uint8_t>((q & 15) << (quarter >= 2 ? 4 : 0));
    out[128 + half * 32 + l] |= static_cast<uint8_t>((q >> 4) << (2 * quarter));
  }
  std::memcpy(out + 192, scale, 16);
  std::memcpy(out + 208, &d_bits, 2);
}

void mtp_iq4xs_encode(const float *v, uint8_t *out) {
  // each sub-block's best real scale: candidates put the largest |weight| at code magnitude 92 .. 136, both signs;
  // the scale of a candidate's codes is the least-squares one
  float r[8];
  float rmax = 0;
  bool rmax_neg = false;
  for (int b = 0; b < 8; ++b) {
    const float *s = v + b * 32;
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(s[i]));
    r[b] = 0;
    if (amax == 0.f) continue;
    double best = -1;
    for (const float sign : {1.f, -1.f})
      for (int m = 92; m <= 136; m += 4) {
        const float inv = sign * static_cast<float>(m) / amax;
        double qx = 0, q2 = 0;
        for (int i = 0; i < 32; ++i) {
          const double c = kIq4nl[iq4_nearest(s[i] * inv)];
          qx += s[i] * c, q2 += c * c;
        }
        if (q2 > 0 && qx * qx / q2 > best) best = qx * qx / q2, r[b] = static_cast<float>(qx / q2);
      }
    if (std::fabs(r[b]) > rmax) rmax = std::fabs(r[b]), rmax_neg = r[b] < 0;
  }
  std::memset(out, 0, 136);
  if (rmax == 0.f) {  // all zero: d = 0, any codes
    std::memset(out + 8, 0x88, 128);
    return;
  }
  const uint16_t d_bits = half_at_least(rmax / (rmax_neg ? 32.f : 31.f));
  const float d = half_to_float(d_bits);
  uint16_t scales_h = 0;
  for (int b = 0; b < 8; ++b) {
    const float *s = v + b * 32;
    const int l0 = static_cast<int>(std::nearbyint(r[b] / d));
    double best = -1;
    int ls = 32;
    uint8_t idx[32], cand[32];
    for (int l = std::max(-32, l0 - 1); l <= std::min(31, l0 + 1); ++l) {
      const double err = iq4_assign(s, d * static_cast<float>(l), cand);
      if (best < 0 || err < best) best = err, ls = l + 32, std::memcpy(idx, cand, 32);
    }
    scales_h |= static_cast<uint16_t>((ls >> 4) << (2 * b));
    out[4 + b / 2] |= static_cast<uint8_t>((ls & 15) << (4 * (b % 2)));
    for (int i = 0; i < 16; ++i) out[8 + b * 16 + i] = static_cast<uint8_t>(idx[i] | (idx[i + 16] << 4));
  }
  std::memcpy(out, &d_bits, 2);
  std::memcpy(out + 2, &scales_h, 2);
}

const char *mtp_type_name(k::IqType t) {
  switch (t) {
    case k::IqType::iq4_xs: return "iq4_xs";
    case k::IqType::q6_k: return "q6_k";
    case k::IqType::iq3_s: return "iq3_s";
    case k::IqType::iq3_xxs: return "iq3_xxs";
    case k::IqType::iq2_xxs: return "iq2_xxs";
    default: throw std::invalid_argument("mtp_type_name: not a sidecar type");
  }
}

void mtp_encode_block(k::IqType dst, const float *v, uint8_t *out) {
  switch (dst) {
    case k::IqType::iq4_xs: return mtp_iq4xs_encode(v, out);
    case k::IqType::q6_k: return mtp_q6k_encode(v, 0, out);
    case k::IqType::iq3_s: return mtp_iq3s_encode(v, out);
    case k::IqType::iq3_xxs: return mtp_iq3xxs_encode(v, out);
    case k::IqType::iq2_xxs: return mtp_iq2xxs_encode(v, out);
    default: throw std::invalid_argument("mtp_encode_block: target type (iq4_xs, q6_k, iq3_s, iq3_xxs, iq2_xxs)");
  }
}

void mtp_repack_row(model::GgmlType src, const uint8_t *row, int n, k::IqType dst, uint8_t *out, MtpRepackStats *st) {
  using model::GgmlType;
  if (src != GgmlType::q2_k && src != GgmlType::q3_k && src != GgmlType::q4_k)
    throw std::invalid_argument(std::string("mtp_repack_row: source type ") + model::ggml_type_name(src) + " (q2_k, q3_k, q4_k)");
  if (dst != k::IqType::iq4_xs && dst != k::IqType::q6_k && dst != k::IqType::iq3_s && dst != k::IqType::iq3_xxs && dst != k::IqType::iq2_xxs)
    throw std::invalid_argument("mtp_repack_row: target type (iq4_xs, q6_k, iq3_s, iq3_xxs, iq2_xxs)");
  if (n <= 0 || n % 256) throw std::invalid_argument("mtp_repack_row: n % 256");
  const int sb = model::ggml_block_bytes(src), db = k::iq_block_bytes(dst);
  float v[256], back[256];
  for (int b = 0; b < n / 256; ++b, row += sb, out += db) {
    model::gguf_dequant_row(src, row, v, 256);
    if (dst == k::IqType::q6_k && src == GgmlType::q3_k) {
      uint16_t hint;
      std::memcpy(&hint, row + 108, 2);  // block_q3_K's d: the same grid
      mtp_q6k_encode(v, hint, out);
    } else {
      mtp_encode_block(dst, v, out);
    }
    if (!st) continue;
    k::iq_dequant_row(dst, out, back, 256);
    for (int i = 0; i < 256; ++i) {
      if (!std::isfinite(back[i])) {
        ++st->bad;
        continue;
      }
      const double e = static_cast<double>(back[i]) - v[i];
      st->err2 += e * e, st->val2 += static_cast<double>(v[i]) * v[i];
      st->max_abs = std::max(st->max_abs, std::fabs(e));
      st->max_val = std::max<double>(st->max_val, std::fabs(v[i]));
    }
    st->n += 256;
  }
}

// ---- the reference pass ------------------------------------------------------------------------------------------------
namespace {

void rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double inv = 1.0 / std::sqrt(ss / n + static_cast<double>(eps));
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(x[i] * inv * w[i]);
}

double dot(const float *a, const float *b, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

// h = silu(min(g, c)) x clamp(u, -c, c); c = 0: no clamp.
float swiglu(double g, double u, float c) {
  if (c > 0) g = std::min<double>(g, c), u = std::clamp<double>(u, -c, c);
  return static_cast<float>(g / (1.0 + std::exp(-g)) * u);
}

void moe_ref(const MtpRefWeights &w, const float *x, float *y) {
  const int H = w.hidden, E = w.experts, I = w.inter, S = w.shared_inter;
  std::vector<double> acc(static_cast<size_t>(H), 0.0);
  std::vector<float> p(static_cast<size_t>(E)), key(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    p[static_cast<size_t>(e)] = static_cast<float>(1.0 / (1.0 + std::exp(-dot(w.router + static_cast<size_t>(e) * H, x, H))));
    key[static_cast<size_t>(e)] = p[static_cast<size_t>(e)] + (w.route_bias ? w.route_bias[e] : 0.f);
  }
  std::vector<int> id(static_cast<size_t>(E));
  std::iota(id.begin(), id.end(), 0);
  std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return key[static_cast<size_t>(a)] > key[static_cast<size_t>(b)]; });
  float sum = 0;
  for (int t = 0; t < w.topk; ++t) sum += p[static_cast<size_t>(id[static_cast<size_t>(t)])];
  const size_t gu_row = static_cast<size_t>(H) / 256 * k::iq_block_bytes(w.gu), dn_row = static_cast<size_t>(I) / 256 * k::iq_block_bytes(w.dn);
  std::vector<float> wr(static_cast<size_t>(std::max(H, I))), h(static_cast<size_t>(std::max(I, S)));
  for (int t = 0; t < w.topk; ++t) {
    const size_t e = static_cast<size_t>(id[static_cast<size_t>(t)]);
    const float weight = p[e] / std::max(sum, w.route_floor) * w.route_scale;
    for (int j = 0; j < I; ++j) {
      k::iq_dequant_row(w.gu, w.gate + (e * I + j) * gu_row, wr.data(), H);
      const double g = dot(wr.data(), x, H);
      k::iq_dequant_row(w.gu, w.up + (e * I + j) * gu_row, wr.data(), H);
      h[static_cast<size_t>(j)] = swiglu(g, dot(wr.data(), x, H), w.act_clamp);
    }
    for (int n = 0; n < H; ++n) {
      k::iq_dequant_row(w.dn, w.down + (e * H + n) * dn_row, wr.data(), I);
      acc[static_cast<size_t>(n)] += weight * dot(wr.data(), h.data(), I);
    }
  }
  for (int j = 0; j < S; ++j)
    h[static_cast<size_t>(j)] = swiglu(dot(w.sh_gate + static_cast<size_t>(j) * H, x, H), dot(w.sh_up + static_cast<size_t>(j) * H, x, H), w.act_clamp);
  for (int n = 0; n < H; ++n) y[n] = static_cast<float>(acc[static_cast<size_t>(n)] + dot(w.sh_down + static_cast<size_t>(n) * S, h.data(), S));
}

}  // namespace

void mtp_ref_step(const MtpRefWeights &w, const float *embed, const float *hidden, MtpRefState &st, float *x_out, float *head_in) {
  const int H = w.hidden;
  const size_t Hs = static_cast<size_t>(H);
  std::vector<float> eh(2 * Hs), x(Hs), xn(Hs), y(Hs);
  rmsnorm(embed, w.enorm, H, w.eps, eh.data());
  rmsnorm(hidden, w.hnorm, H, w.eps, eh.data() + H);
  for (int n = 0; n < H; ++n) x[static_cast<size_t>(n)] = static_cast<float>(dot(w.eh_proj + static_cast<size_t>(n) * 2 * H, eh.data(), 2 * H));
  rmsnorm(x.data(), w.attn_norm, H, w.eps, xn.data());
  k::mla_ref_step(w.mla, xn.data(), st.mla, y.data());
  for (size_t i = 0; i < Hs; ++i) x[i] += y[i];
  rmsnorm(x.data(), w.ffn_norm, H, w.eps, xn.data());
  moe_ref(w, xn.data(), y.data());
  for (size_t i = 0; i < Hs; ++i) x_out[i] = x[i] + y[i];
  rmsnorm(x_out, w.head_norm, H, w.eps, head_in);
}

void mtp_ref_rollback(MtpRefState &st, int pos) {
  if (pos < 0 || pos > st.mla.n) throw std::invalid_argument("mtp_ref_rollback: pos outside [0, position]");
  st.mla.lat.resize(static_cast<size_t>(pos) * k::kMlaLat);
  st.mla.key.resize(static_cast<size_t>(pos) * k::kMlaIdxDim);
  st.mla.gate.resize(static_cast<size_t>(pos) * k::kMlaIdxDim);
  st.mla.pooled.resize(static_cast<size_t>(pos / k::kMlaPool) * k::kMlaIdxDim);
  st.mla.n = pos;
}

}  // namespace xenithium::arch::glm53
