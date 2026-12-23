// Xenithium · fp32 decoders of the dense GGUF types: the arithmetic of llama.cpp's dequantize_row_* (ggml-quants.c),
// in the same order, so the values are equal bit for bit (no FMA contraction: -fp-model=precise / -ffp-contract=off).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "xenithium/kernels/moe/mxfp4.hpp"
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/model/gguf.hpp"

namespace xenithium::model {

namespace {

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
  if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (man << 13);
  } else if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal: normalise
      int e = -1;
      do {
        ++e;
        man <<= 1;
      } while ((man & 0x400u) == 0);
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
    }
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float h2f(const uint8_t *p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return fp16_to_fp32(h);
}

void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// block_q8_0: half d; int8 qs[32]
void row_q8_0(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 32; ++i, x += 34) {
    const float d = h2f(x);
    const auto *qs = reinterpret_cast<const int8_t *>(x + 2);
    for (int j = 0; j < 32; ++j) y[i * 32 + j] = qs[j] * d;
  }
}

// block_mxfp8: uint8 e (E8M0 scale); uint8 qs[32] (OCP FP8 E4M3FN)
void row_mxfp8(const uint8_t *x, float *y, int64_t k) {
  static constexpr uint32_t kSubBits[8] = {
      0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u,
      0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
  };
  for (int64_t i = 0; i < k / 32; ++i, x += 33) {
    const uint8_t e = x[0];
    const uint32_t dbits = (e == 0u) ? 0x00400000u : (e == 255u) ? 0x7fc00000u : (static_cast<uint32_t>(e) << 23);
    float d;
    std::memcpy(&d, &dbits, 4);
    for (int j = 0; j < 32; ++j) {
      const uint8_t q = x[1 + j];
      const uint32_t sgn = static_cast<uint32_t>(q & 0x80u) << 24;
      const uint32_t exp = (q >> 3) & 0x0Fu, man = q & 0x07u;
      uint32_t bits;
      if (exp == 0u) bits = sgn | kSubBits[man];
      else if (exp == 15u && man == 7u) bits = sgn | 0x7fc00000u;
      else bits = sgn | ((exp + 120u) << 23) | (man << 20);
      float v;
      std::memcpy(&v, &bits, 4);
      y[i * 32 + j] = v * d;
    }
  }
}

// block_q2_K: uint8 scales[16]; uint8 qs[64]; half d; half dmin
void row_q2_k(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 256; ++i, x += 84) {
    const uint8_t *scales = x, *q = x + 16;
    const float d = h2f(x + 80), min = h2f(x + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        uint8_t sc = scales[is++];
        float dl = d * (sc & 0xF), ml = min * (sc >> 4);
        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
        sc = scales[is++];
        dl = d * (sc & 0xF), ml = min * (sc >> 4);
        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
        shift += 2;
      }
      q += 32;
    }
  }
}

// block_q3_K: uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d
void row_q3_k(const uint8_t *x, float *y, int64_t k) {
  const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
  for (int64_t i = 0; i < k / 256; ++i, x += 110) {
    const float d_all = h2f(x + 108);
    const uint8_t *q = x + 32, *hm = x;
    uint8_t m = 1;
    uint32_t aux[4];
    std::memcpy(aux, x + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t scales[16];
    std::memcpy(scales, aux, 16);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
        dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
        shift += 2;
        m <<= 1;
      }
      q += 32;
    }
  }
}

// block_q4_K: half d; half dmin; uint8 scales[12]; uint8 qs[128]
void row_q4_k(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 256; ++i, x += 144) {
    const uint8_t *q = x + 16, *scales = x + 4;
    const float d = h2f(x), min = h2f(x + 2);
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      get_scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

// block_q5_K: half d; half dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]
void row_q5_k(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 256; ++i, x += 176) {
    const uint8_t *scales = x + 4, *qh = x + 16, *ql = x + 48;
    const float d = h2f(x), min = h2f(x + 2);
    int is = 0;
    uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      get_scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

// block_q6_K: uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d
void row_q6_k(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 256; ++i, x += 210) {
    const float d = h2f(x + 208);
    const uint8_t *ql = x, *qh = x + 128;
    const auto *sc = reinterpret_cast<const int8_t *>(x + 192);
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

}  // namespace

void gguf_dequant_row(GgmlType t, const void *src, float *dst, int64_t n) {
  const auto *x = static_cast<const uint8_t *>(src);
  const int be = ggml_block_elems(t);
  if (be == 0 || n % be != 0) throw std::runtime_error(std::string("gguf_dequant_row: ") + ggml_type_name(t) + " row of " + std::to_string(n));
  switch (t) {
    case GgmlType::f32: std::memcpy(dst, x, static_cast<size_t>(n) * 4); return;
    case GgmlType::f16:
      for (int64_t i = 0; i < n; ++i) dst[i] = h2f(x + 2 * i);
      return;
    case GgmlType::bf16:
      for (int64_t i = 0; i < n; ++i) {
        uint32_t b = static_cast<uint32_t>(x[2 * i]) << 16 | static_cast<uint32_t>(x[2 * i + 1]) << 24;
        std::memcpy(dst + i, &b, 4);
      }
      return;
    case GgmlType::mxfp4:
      for (int64_t i = 0; i < n / 32; ++i) kernels::DecMxfp4::block(x + 17 * i, dst + 32 * i);
      return;
    case GgmlType::mxfp8: row_mxfp8(x, dst, n); return;
    case GgmlType::q8_0: row_q8_0(x, dst, n); return;
    case GgmlType::q2_k: row_q2_k(x, dst, n); return;
    case GgmlType::q3_k: row_q3_k(x, dst, n); return;
    case GgmlType::q4_k: row_q4_k(x, dst, n); return;
    case GgmlType::q5_k: row_q5_k(x, dst, n); return;
    case GgmlType::q6_k: row_q6_k(x, dst, n); return;
    default: break;
  }
  throw std::runtime_error(std::string("gguf_dequant_row: no decoder for ") + ggml_type_name(t));
}

}  // namespace xenithium::model
