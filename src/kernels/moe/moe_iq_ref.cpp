// Xenithium · host reference of the routed IQ expert math at TP (moe_iq.hpp) and the IQ dequantisers.
// The dequantisers give the values of llama.cpp's dequantize_row_iq2_xxs / iq2_xs / iq2_s / iq3_xxs / iq3_s / iq4_xs /
// iq1_m / q6_K / q4_K bit for bit: the same fp32 operations in the same order (layouts and tables: kernels/tile/iq_tile.hpp).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xenithium::kernels {
namespace {

inline uint32_t ld32(const uint8_t *p) {  // little endian (all targets of this engine)
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline uint16_t ld16(const uint8_t *p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
inline float half2f(uint16_t h) {  // IEEE fp16 -> fp32 (exact, as GGML_FP16_TO_FP32)
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {  // subnormal: normalise
      int ee = -1;
      uint32_t mm = m;
      do { ++ee; mm <<= 1; } while (!(mm & 0x400u));
      u = s | static_cast<uint32_t>(127 - 15 - ee) << 23 | (mm & 0x3ffu) << 13;
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | m << 13;
  } else {
    u = s | (e + 112u) << 23 | m << 13;
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float bf16_round(float f) {  // fp32 -> bf16 -> fp32, round to nearest even (NaN stays NaN)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) u |= 0x400000u;
  else u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float grid_byte(uint64_t g, int j) { return static_cast<float>((g >> (8 * j)) & 0xffu); }
inline float sgn(uint8_t signs, int j) { return (signs & iq::kmask_iq2xs[j]) ? -1.f : 1.f; }

void dq_iq2_xxs(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  for (int ib = 0; ib < 8; ++ib) {
    const uint8_t *q = b + iq::kIq2xxsQs + 8 * ib;
    const uint32_t a1 = ld32(q + 4);
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iq::iq2xxs_grid[q[l]];
      const uint8_t s = iq::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
      for (int j = 0; j < 8; ++j) y[j] = db * grid_byte(g, j) * sgn(s, j);
      y += 8;
    }
  }
}

void dq_iq2_xs(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  const uint8_t *sc = b + iq::kIq2xsScales;
  for (int ib = 0; ib < 8; ++ib) {
    const float db[2] = {d * (0.5f + static_cast<float>(sc[ib] & 0xf)) * 0.25f, d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const uint16_t q = ld16(b + iq::kIq2xsQs + 2 * (4 * ib + l));
      const uint64_t g = iq::iq2xs_grid[q & 511];
      const uint8_t s = iq::ksigns_iq2xs[q >> 9];
      for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid_byte(g, j) * sgn(s, j);
      y += 8;
    }
  }
}

void dq_iq1_s(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b + iq::kIq1sD));
  const uint8_t *qs = b + iq::kIq1sQs;
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t qh = ld16(b + iq::kIq1sQh + 2 * ib);
    const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? -iq::kIq1sDelta : iq::kIq1sDelta;
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iq::iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7) << 8)];
      for (int j = 0; j < 8; ++j) y[j] = dl * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xffu)) + delta);
      y += 8;
    }
    qs += 4;
  }
}

void dq_iq1_m(const uint8_t *b, float *y) {
  uint16_t sc[4];
  for (int i = 0; i < 4; ++i) sc[i] = ld16(b + iq::kIq1mScales + 2 * i);
  const float d = half2f(static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)));
  const uint8_t *qs = b + iq::kIq1mQs, *qh = b + iq::kIq1mQh;
  for (int ib = 0; ib < 8; ++ib) {
    const float dl[2] = {d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1),
                         d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1)};
    for (int l = 0; l < 4; ++l) {
      const int nib = (qh[l / 2] >> (4 * (l % 2))) & 0xf;
      const uint64_t g = iq::iq1s_grid[qs[l] | (nib & 7) << 8];
      const float delta = nib & 8 ? -iq::kIq1mDelta : iq::kIq1mDelta;
      for (int j = 0; j < 8; ++j) y[j] = dl[l / 2] * (static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xffu)) + delta);
      y += 8;
    }
    qs += 4;
    qh += 2;
  }
}

void dq_iq2_s(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  const uint8_t *qs = b + iq::kIq2sQs, *signs = b + iq::kIq2sSigns, *qh = b + iq::kIq2sQh, *sc = b + iq::kIq2sScales;
  for (int ib = 0; ib < 8; ++ib) {
    const float db[2] = {d * (0.5f + static_cast<float>(sc[ib] & 0xf)) * 0.25f, d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const float dl = db[l / 2];
      const uint64_t g = iq::iq2s_grid[qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
      const uint8_t s = signs[4 * ib + l];
      for (int j = 0; j < 8; ++j) y[j] = dl * grid_byte(g, j) * sgn(s, j);
      y += 8;
    }
  }
}

void dq_iq3_xxs(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  for (int ib = 0; ib < 8; ++ib) {
    const uint8_t *qs = b + iq::kIq3xxsQs + 8 * ib;
    const uint32_t a = ld32(b + iq::kIq3xxsSs + 4 * ib);
    const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t s = iq::ksigns_iq2xs[(a >> (7 * l)) & 127];
      const uint32_t g1 = iq::iq3xxs_grid[qs[2 * l]], g2 = iq::iq3xxs_grid[qs[2 * l + 1]];
      for (int j = 0; j < 4; ++j) {
        y[j] = db * static_cast<float>((g1 >> (8 * j)) & 0xffu) * sgn(s, j);
        y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xffu) * sgn(s, j + 4);
      }
      y += 8;
    }
  }
}

void dq_iq4_xs(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  const uint16_t sh = ld16(b + iq::kIq4xsScalesH);
  const uint8_t *sl = b + iq::kIq4xsScalesL, *qs = b + iq::kIq4xsQs;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j] = dl * static_cast<float>(iq::kvalues_iq4nl[qs[j] & 0xf]);
      y[j + 16] = dl * static_cast<float>(iq::kvalues_iq4nl[qs[j] >> 4]);
    }
    y += 32;
    qs += 16;
  }
}

void dq_iq3_s(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b));
  const uint8_t *qs = b + iq::kIq3sQs, *qh = b + iq::kIq3sQh, *signs = b + iq::kIq3sSigns, *sc = b + iq::kIq3sScales;
  for (int ib = 0; ib < 8; ++ib) {
    const float db = d * static_cast<float>(1 + 2 * ((sc[ib / 2] >> (4 * (ib % 2))) & 0xf));
    for (int l = 0; l < 4; ++l) {
      const uint32_t g1 = iq::iq3s_grid[qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)];
      const uint32_t g2 = iq::iq3s_grid[qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)];
      const uint8_t s = signs[4 * ib + l];
      for (int j = 0; j < 4; ++j) {
        y[j] = db * static_cast<float>((g1 >> (8 * j)) & 0xffu) * sgn(s, j);
        y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xffu) * sgn(s, j + 4);
      }
      y += 8;
    }
  }
}

void dq_q3_k(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b + 108));
  const uint8_t *sc = b + 96;
  for (int i = 0; i < 16; ++i) {
    const int lo = (sc[i % 8] >> (4 * (i / 8))) & 15;
    const int hi = (sc[8 + i % 4] >> (2 * (i / 4))) & 3;
    const float scale = d * ((lo | (hi << 4)) - 32);
    const int g = i / 2;
    for (int j = 0; j < 16; ++j) {
      const int lane = (i & 1) * 16 + j;
      const int low = (b[32 + 32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
      y[16 * i + j] = scale * (low - ((b[lane] >> g) & 1 ? 0 : 4));
    }
  }
}

void dq_q6_k(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b + iq::kQ6kD));
  const uint8_t *ql = b + iq::kQ6kQl, *qh = b + iq::kQ6kQh;
  const int8_t *sc = reinterpret_cast<const int8_t *>(b + iq::kQ6kScales);
  for (int n = 0; n < 2; ++n, y += 128, ql += 64, qh += 32, sc += 8) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int8_t q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l] = d * sc[is] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
  }
}

void dq_q4_k(const uint8_t *b, float *y) {
  const float d = half2f(ld16(b + iq::kQ4kD)), min = half2f(ld16(b + iq::kQ4kDmin));
  const uint8_t *s = b + iq::kQ4kScales, *q = b + iq::kQ4kQs;
  for (int g = 0; g < 8; ++g) {
    const uint8_t sc = g < 4 ? s[g] & 63 : (s[g + 4] & 0xF) | ((s[g - 4] >> 6) << 4);
    const uint8_t m = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const float dl = d * sc, ml = min * m;
    for (int l = 0; l < 32; ++l) y[32 * g + l] = dl * ((q[32 * (g / 2) + l] >> (4 * (g % 2))) & 0xF) - ml;
  }
}

}  // namespace

void iq_dequant_row(IqType t, const uint8_t *src, float *dst, int n) {
  const int block = iq_native_weights(t);
  if (n % block) throw std::invalid_argument("iq_dequant_row: incomplete weight block");
  void (*f)(const uint8_t *, float *) = nullptr;
  switch (t) {
    case IqType::iq2_xxs: f = dq_iq2_xxs; break;
    case IqType::iq2_xs: f = dq_iq2_xs; break;
    case IqType::iq2_s: f = dq_iq2_s; break;
    case IqType::iq3_xxs: f = dq_iq3_xxs; break;
    case IqType::iq3_s: f = dq_iq3_s; break;
    case IqType::iq4_xs: f = dq_iq4_xs; break;
    case IqType::q6_k: f = dq_q6_k; break;
    case IqType::q3_k: f = dq_q3_k; break;
    case IqType::mxfp4: f = DecMxfp4::block; break;
    case IqType::q4_k: f = dq_q4_k; break;
    case IqType::iq1_m: f = dq_iq1_m; break;
    case IqType::iq1_s: f = dq_iq1_s; break;
    default: throw std::invalid_argument("iq_dequant_row: unsupported type");
  }
  const int bs = iq_native_bytes(t);
  for (int i = 0; i < n / block; ++i) f(src + static_cast<size_t>(i) * bs, dst + static_cast<size_t>(i) * block);
}

// Dots accumulate in double (a float x float product is exact in double, so an FMA contraction gives the same bits).
// h: [rows][2 inter_c], card 0's columns first, then card 1's (the order of the k sum of y). A card's part of a down row
// has dn_k() weights: its inter_c columns start at c * h_pad (the other weights meet the zero h values of the card).
void moe_iq_ref(const IqBlobLayout &l, const IqExpertView &card0, const IqExpertView &card1, float act_clamp, int rows,
                const float *x, float *y) {
  if (l.cards != 2 || l.hidden <= 0 || l.hidden % 256 || l.inter <= 0 || l.inter % 256 || l.dn_k() != l.inter_c() + l.h_pad || rows < 0)
    throw std::invalid_argument("moe_iq_ref: needs cards == 2, hidden % 256 == 0, inter % 256 == 0, dn_k == inter_c + h_pad, rows >= 0");
  const int H = l.hidden, Ic = l.inter_c(), I2 = 2 * Ic, K = l.dn_k();
  const size_t gub = static_cast<size_t>(l.gu_row_bytes());
  const double c = act_clamp;
  std::vector<float> xb(static_cast<size_t>(rows) * H), h(static_cast<size_t>(rows) * I2), wg(H), wu(H), wd(I2), wk(K);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16_round(x[i]);
  const IqExpertView *v[2] = {&card0, &card1};
  for (int cd = 0; cd < 2; ++cd) {
    for (int j = 0; j < Ic; ++j) {
      iq_dequant_row(l.gu, v[cd]->gate + j * gub, wg.data(), H);
      iq_dequant_row(l.gu, v[cd]->up + j * gub, wu.data(), H);
      for (int r = 0; r < rows; ++r) {
        const float *xr = xb.data() + static_cast<size_t>(r) * H;
        double ag = 0, au = 0;
        for (int k = 0; k < H; ++k) {
          ag += static_cast<double>(xr[k]) * wg[k];
          au += static_cast<double>(xr[k]) * wu[k];
        }
        double g = bf16_round(static_cast<float>(ag)), u = bf16_round(static_cast<float>(au));
        if (c > 0) g = std::min(g, c), u = std::min(std::max(u, -c), c);
        h[static_cast<size_t>(r) * I2 + cd * Ic + j] = bf16_round(static_cast<float>(g / (1.0 + std::exp(-g)) * u));
      }
    }
  }
  for (int n = 0; n < H; ++n) {
    iq_dequant_row(l.dn, card0.down + static_cast<size_t>(n) * card0.dn_stride, wk.data(), K);
    std::copy(wk.begin(), wk.begin() + Ic, wd.begin());
    iq_dequant_row(l.dn, card1.down + static_cast<size_t>(n) * card1.dn_stride, wk.data(), K);
    std::copy(wk.begin() + l.h_pad, wk.begin() + l.h_pad + Ic, wd.begin() + Ic);
    for (int r = 0; r < rows; ++r) {
      const float *hr = h.data() + static_cast<size_t>(r) * I2;
      double a = 0;
      for (int k = 0; k < I2; ++k) a += static_cast<double>(hr[k]) * wd[k];
      y[static_cast<size_t>(r) * H + n] = static_cast<float>(a);
    }
  }
}

}  // namespace xenithium::kernels
