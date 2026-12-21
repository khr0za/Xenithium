// Host gate for moe_iq_rows signed INT8 XMX DPAS parity and unpadded TP8/TP4/TP2 Down-K chunk scheduling.
// No GPU device or queue required.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "../src/kernels/moe/moe_iq_dec.hpp"
#include "../src/kernels/moe/moe_iq_rows_int8.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace k = xenithium::kernels;
namespace iqk = xenithium::kernels::iqk;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

float bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t fp32_to_fp16_simple(float f) {
  // Exact for small binary fractions used in synthetic super-block headers (e.g. 0.0625, 0.125, 0.25, 0.5).
  if (f == 0.f) return 0;
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
  const uint16_t mant = static_cast<uint16_t>((u >> 13) & 0x3ffu);
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | mant);
}

float fp16_to_fp32_simple(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  if (exp == 0) return 0.f;
  const uint32_t u = sign | ((exp + 112u) << 23) | (mant << 13);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t rng_next(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

// Fill one valid GGUF super-block (256 weights) for any moe_iq_rows format.
void make_superblock(k::IqType t, uint8_t *dst, uint32_t &rng) {
  const int bx = k::iq_block_bytes(t);
  std::memset(dst, 0, static_cast<size_t>(bx));
  const float d_vals[4] = {0.0625f, 0.125f, 0.25f, 0.5f};
  const uint16_t dh = fp32_to_fp16_simple(d_vals[rng_next(rng) & 3u]);
  if (t == k::IqType::mxfp4) {
    for (int g = 0; g < 8; ++g) {
      dst[17 * g] = static_cast<uint8_t>(124 + (rng_next(rng) % 5));  // E8M0 exponents around 2^-3..2^1
      for (int i = 0; i < 16; ++i) dst[17 * g + 1 + i] = static_cast<uint8_t>(rng_next(rng) & 0xffu);
    }
    return;
  }
  for (int i = 0; i < bx; ++i) dst[i] = static_cast<uint8_t>(rng_next(rng) & 0xffu);
  if (t == k::IqType::q3_k) {
    std::memcpy(dst + 108, &dh, 2);
  } else if (t == k::IqType::q6_k) {
    std::memcpy(dst + k::iq::kQ6kD, &dh, 2);
    for (int i = 0; i < 16; ++i) {
      int8_t s = static_cast<int8_t>(static_cast<int>(rng_next(rng) % 31) - 15);
      if (s == 0) s = 1;
      std::memcpy(dst + k::iq::kQ6kScales + i, &s, 1);
    }
  } else if (t == k::IqType::iq1_m) {
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) {
      const uint16_t low12 = static_cast<uint16_t>(rng_next(rng) & 0x0fffu);
      const uint16_t nib = static_cast<uint16_t>((dh >> (4 * i)) & 0xfu);
      sc[i] = static_cast<uint16_t>(low12 | (nib << 12));
    }
    std::memcpy(dst + k::iq::kIq1mScales, sc, 8);
  } else {
    std::memcpy(dst, &dh, 2);
    if (t == k::IqType::q4_k) {
      const uint16_t dm = fp32_to_fp16_simple(0.125f);
      std::memcpy(dst + k::iq::kQ4kDmin, &dm, 2);
    }
  }
}

// Host equivalent of DEC::weights: decode 256 signed int8 weights + NS scales (and Q4_K minima).
void decode_superblock_q8(k::IqType t, const uint8_t *src, int8_t w[256], float sc[16], int &ns, float mn[8], int groups) {
  if (t == k::IqType::q3_k) {
    ns = 16;
    uint16_t dh;
    std::memcpy(&dh, src + 108, 2);
    for (int i = 0; i < 16; ++i) {
      const int lo = (src[96 + i % 8] >> (4 * (i / 8))) & 15;
      const int hi = (src[104 + i % 4] >> (2 * (i / 4))) & 3;
      sc[i] = fp16_to_fp32_simple(dh) * (lo + 16 * hi - 32);
    }
    for (int i = 0; i < 256; ++i) {
      const int lo = (src[32 + 32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4))) & 3;
      w[i] = static_cast<int8_t>(lo - ((src[i % 32] >> (i / 32)) & 1 ? 0 : 4));
    }
    return;
  }
  if (t == k::IqType::q4_k) {
    ns = 8;
    uint16_t dh, dm;
    std::memcpy(&dh, src, 2);
    std::memcpy(&dm, src + k::iq::kQ4kDmin, 2);
    const uint8_t *s = src + k::iq::kQ4kScales;
    for (int g = 0; g < 8; ++g) {
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minval = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      sc[g] = fp16_to_fp32_simple(dh) * scale;
      mn[g] = fp16_to_fp32_simple(dm) * minval;
      for (int i = 0; i < 32; ++i)
        w[g * 32 + i] = (src[k::iq::kQ4kQs + (g / 2) * 32 + i] >> (4 * (g & 1))) & 15;
    }
    return;
  }
  if (t == k::IqType::mxfp4) {
    ns = 8;
    for (int g = 0; g < groups; ++g) {
      const uint32_t sb = k::DecMxfp4::scale_bits(src[17 * g]);
      std::memcpy(&sc[g], &sb, 4);
      for (int i = 0; i < 16; ++i) {
        const uint8_t byte = src[17 * g + 1 + i];
        w[32 * g + i] = k::DecMxfp4::values[byte & 15u];
        w[32 * g + 16 + i] = k::DecMxfp4::values[byte >> 4];
      }
    }
    return;
  }
  if (t == k::IqType::iq4_xs) {
    ns = 8;
    uint16_t dh, sh;
    std::memcpy(&dh, src, 2);
    std::memcpy(&sh, src + 2, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = ((src[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
      sc[ib] = static_cast<float>(ls - 32) * d;
      for (int j = 0; j < 16; ++j) {
        const uint8_t byte = src[8 + 16 * ib + j];
        // Pair order matching DecIq4xs::weights
        w[32 * ib + 2 * j] = k::iq::kvalues_iq4nl[byte & 15u];
        w[32 * ib + 2 * j + 1] = k::iq::kvalues_iq4nl[byte >> 4];
      }
    }
    return;
  }
  if (t == k::IqType::iq1_s) {
    ns = 8;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      uint16_t qh;
      std::memcpy(&qh, src + 34 + 2 * ib, 2);
      sc[ib] = static_cast<float>(2 * ((qh >> 12) & 7) + 1) * (0.125f * d);
      const uint32_t bias = iqk::iq1s_bias(uint32_t{qh});
      for (int l = 0; l < 4; ++l) {
        const uint16_t idx = iqk::iq1s_index<uint16_t>(src[2 + 4 * ib + l], qh, static_cast<uint16_t>(3 * l));
        uint32_t lo = 0, hi = 0;
        iqk::iq1s_unpack(k::iq::iq1s_grid_gpu[idx], bias, lo, hi);
        for (int j = 0; j < 4; ++j) w[32 * ib + 8 * l + j] = static_cast<int8_t>((lo >> (8 * j)) & 0xffu);
        for (int j = 0; j < 4; ++j) w[32 * ib + 8 * l + 4 + j] = static_cast<int8_t>((hi >> (8 * j)) & 0xffu);
      }
    }
    return;
  }
  if (t == k::IqType::iq1_m) {
    ns = 16;
    uint16_t s4[4];
    std::memcpy(s4, src + 48, 8);
    const uint16_t dh = static_cast<uint16_t>((s4[0] >> 12) | ((s4[1] >> 8) & 0xf0u) | ((s4[2] >> 4) & 0xf00u) | (s4[3] & 0xf000u));
    const float d = fp16_to_fp32_simple(dh);
    for (int g = 0; g < 16; ++g) {
      const int ls = (s4[g / 4] >> (3 * (g % 4))) & 7;
      sc[g] = static_cast<float>(2 * ls + 1) * (0.125f * d);
    }
    for (int i = 0; i < 32; ++i) {
      const uint8_t nib = static_cast<uint8_t>((src[32 + i / 2] >> (4 * (i & 1))) & 15u);
      const uint16_t idx = static_cast<uint16_t>(src[i] | ((nib & 7u) << 8));
      const uint32_t g = k::iq::iq1s_grid_gpu[idx];
      const uint32_t bias = 0x79797979u - static_cast<uint32_t>(nib >> 3) * 0x02020202u;
      uint32_t lo = 0, hi = 0;
      iqk::iq1s_unpack(g, bias, lo, hi);
      for (int j = 0; j < 4; ++j) w[8 * i + j] = static_cast<int8_t>((lo >> (8 * j)) & 0xffu);
      for (int j = 0; j < 4; ++j) w[8 * i + 4 + j] = static_cast<int8_t>((hi >> (8 * j)) & 0xffu);
    }
    return;
  }
  if (t == k::IqType::iq2_xxs) {
    ns = 8;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      uint32_t aux;
      std::memcpy(&aux, src + 2 + 8 * ib + 4, 4);
      sc[ib] = (static_cast<float>(aux >> 28) + 0.5f) * (0.25f * d);
      for (int l = 0; l < 4; ++l) {
        const uint64_t g = k::iq::iq2xxs_grid[src[2 + 8 * ib + l]];
        const uint8_t signs = k::iq::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
        for (int j = 0; j < 8; ++j) {
          const int mag = static_cast<int>((g >> (8 * j)) & 0xffu);
          w[32 * ib + 8 * l + j] = static_cast<int8_t>((signs & k::iq::kmask_iq2xs[j]) ? -mag : mag);
        }
      }
    }
    return;
  }
  if (t == k::IqType::iq2_xs) {
    ns = 16;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      const uint8_t ls = src[66 + ib];
      sc[2 * ib] = (static_cast<float>(ls & 15u) + 0.5f) * (0.25f * d);
      sc[2 * ib + 1] = (static_cast<float>(ls >> 4) + 0.5f) * (0.25f * d);
      for (int l = 0; l < 4; ++l) {
        uint16_t qv;
        std::memcpy(&qv, src + 2 + 2 * (4 * ib + l), 2);
        const uint64_t g = k::iq::iq2xs_grid[qv & 511u];
        const uint8_t signs = k::iq::ksigns_iq2xs[qv >> 9];
        for (int j = 0; j < 8; ++j) {
          const int mag = static_cast<int>((g >> (8 * j)) & 0xffu);
          w[32 * ib + 8 * l + j] = static_cast<int8_t>((signs & k::iq::kmask_iq2xs[j]) ? -mag : mag);
        }
      }
    }
    return;
  }
  if (t == k::IqType::iq2_s) {
    ns = 16;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      const uint8_t ls = src[74 + ib];
      sc[2 * ib] = (static_cast<float>(ls & 15u) + 0.5f) * (0.25f * d);
      sc[2 * ib + 1] = (static_cast<float>(ls >> 4) + 0.5f) * (0.25f * d);
      const uint8_t qh = src[66 + ib];
      for (int l = 0; l < 4; ++l) {
        const uint16_t idx = static_cast<uint16_t>(src[2 + 4 * ib + l] | (((qh >> (2 * l)) & 3u) << 8));
        const uint64_t g = k::iq::iq2s_grid[idx];
        const uint8_t signs = src[34 + 4 * ib + l];
        for (int j = 0; j < 8; ++j) {
          const int mag = static_cast<int>((g >> (8 * j)) & 0xffu);
          w[32 * ib + 8 * l + j] = static_cast<int8_t>((signs & k::iq::kmask_iq2xs[j]) ? -mag : mag);
        }
      }
    }
    return;
  }
  if (t == k::IqType::iq3_xxs) {
    ns = 8;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      uint32_t aux;
      std::memcpy(&aux, src + 66 + 4 * ib, 4);
      sc[ib] = (static_cast<float>(aux >> 28) + 0.5f) * (0.5f * d);
      for (int l = 0; l < 4; ++l) {
        const uint8_t signs = k::iq::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
        const uint32_t g0 = k::iq::iq3xxs_grid[src[2 + 8 * ib + 2 * l]];
        const uint32_t g1 = k::iq::iq3xxs_grid[src[2 + 8 * ib + 2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
          const int m0 = static_cast<int>((g0 >> (8 * j)) & 0xffu);
          const int m1 = static_cast<int>((g1 >> (8 * j)) & 0xffu);
          w[32 * ib + 8 * l + j] = static_cast<int8_t>((signs & k::iq::kmask_iq2xs[j]) ? -m0 : m0);
          w[32 * ib + 8 * l + 4 + j] = static_cast<int8_t>((signs & k::iq::kmask_iq2xs[4 + j]) ? -m1 : m1);
        }
      }
    }
    return;
  }
  if (t == k::IqType::iq3_s) {
    ns = 8;
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = (src[106 + ib / 2] >> (4 * (ib & 1))) & 15;
      sc[ib] = static_cast<float>(2 * ls + 1) * d;
    }
    for (int g = 0; g < 64; ++g) {
      const uint16_t idx = static_cast<uint16_t>(src[2 + g] | (((src[66 + g / 8] >> (g % 8)) & 1u) << 8));
      const uint32_t grid = k::iq::iq3s_grid[idx];
      const uint8_t signs = src[74 + g / 2];
      const int shift = 4 * (g & 1);
      for (int j = 0; j < 4; ++j) {
        const int mag = static_cast<int>((grid >> (8 * j)) & 0xffu);
        w[4 * g + j] = static_cast<int8_t>((signs & (1u << (shift + j))) ? -mag : mag);
      }
    }
    return;
  }
  if (t == k::IqType::q6_k) {
    ns = 16;
    uint16_t dh;
    std::memcpy(&dh, src + 208, 2);
    const float d = fp16_to_fp32_simple(dh);
    for (int g = 0; g < 16; ++g) {
      int8_t s;
      std::memcpy(&s, src + 192 + g, 1);
      sc[g] = static_cast<float>(s) * d;
    }
    for (int n = 0; n < 2; ++n) {
      for (int l = 0; l < 32; ++l) {
        const uint8_t ql0 = src[64 * n + l], ql1 = src[64 * n + 32 + l], qh = src[128 + 32 * n + l];
        w[128 * n + l] = static_cast<int8_t>(((ql0 & 15) | ((qh & 3) << 4)) - 32);
        w[128 * n + 32 + l] = static_cast<int8_t>(((ql1 & 15) | (((qh >> 2) & 3) << 4)) - 32);
        w[128 * n + 64 + l] = static_cast<int8_t>(((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
        w[128 * n + 96 + l] = static_cast<int8_t>(((ql1 >> 4) | ((qh >> 6) << 4)) - 32);
      }
    }
    return;
  }
}

void dequant_superblock_ref(k::IqType t, const uint8_t *src, float dst[256]) {
  k::iq_dequant_row(t, src, dst, 256);
}

// Exercise every scale field and all eight Q3_K codes with an exactly representable d.
void check_q3_k_vectors() {
  constexpr int scales[] = {-32, 31, -1, 0, 1, -16, 15, 16, -31, 30, 14, -15, 17, -17, 2, -2};
  uint8_t block[110]{};
  block[109] = 0x3c;  // d = 1
  for (int g = 0; g < 16; ++g) {
    const int s = scales[g] + 32;
    block[96 + (g & 7)] |= (s & 15) << (4 * (g >> 3));
    block[104 + (g & 3)] |= (s >> 4) << (2 * (g >> 2));
  }
  for (int mask : {0, 255, 0x55, 0xaa}) {
    std::fill_n(block, 32, static_cast<uint8_t>(mask));
    for (int i = 0; i < 32; ++i) {
      block[32 + i] = static_cast<uint8_t>(0x55 * (i % 4));
      block[64 + i] = 0xe4;  // 0, 1, 2, 3 in successive 32-weight groups
    }
    float ref[256], sc[16], mn[8];
    int8_t w[256];
    int ns = 0;
    k::iq_dequant_row(k::IqType::q3_k, block, ref, 256);
    decode_superblock_q8(k::IqType::q3_k, block, w, sc, ns, mn, 8);
    bool exact = ns == 16;
    for (int i = 0; i < 256; ++i) {
      const int lo = i < 128 ? i % 4 : (i - 128) / 32;
      const int code = lo - ((mask & (1 << (i / 32))) ? 0 : 4);
      const float expected = static_cast<float>(scales[i / 16] * code);
      exact = exact && ref[i] == expected && w[i] == code && sc[i / 16] == scales[i / 16];
    }
    CHECK(exact, "Q3_K scale or code mismatch at mask 0x%02x", mask);
  }
}

// Host simulation of moe_iq_rows signed INT8 XMX DPAS GEMM over [0, rows) x [0, out_rows) with live K window [k_lo, k_hi).
void run_int8_dpas_gemm(k::IqType t, const uint8_t *blobs, int out_rows, int K, int k_lo, int k_hi,
                        const float *src, int src_ld, int rows, float *out) {
  const int nb = (K + 255) / 256;
  const int bx = k::iq_block_bytes(t);
  const int row_bytes = t == k::IqType::mxfp4 ? K / 32 * 17 : nb * bx;
  const bool il = (t == k::IqType::iq4_xs);
  std::fill_n(out, static_cast<size_t>(rows) * out_rows, 0.f);
  for (int r0 = 0; r0 < rows; r0 += 64) {
    const int n = std::min(64, rows - r0);
    const int nt = (n + 15) / 16;
    for (int sb = 0; sb < nb; ++sb) {
      const iqk::SbChunks ch = iqk::iq_sb_live_chunks(sb, k_lo, k_hi);
      if (!ch.any()) continue;
      // Stage active B tiles + scales into simulated SLM buffer (ONLY live chunks [ch.lo, ch.hi)).
      std::vector<uint8_t> slm(static_cast<size_t>(nt) * iqk::kInt8SbTileStride, 0);
      for (int r = 0; r < nt * 16; ++r) {
        const int src_r = r0 + (r < n ? r : n - 1);
        for (int jc = ch.lo; jc < ch.hi; ++jc) {
          float vf[32];
          for (int i = 0; i < 32; ++i) vf[i] = bf16_round(src[static_cast<size_t>(src_r) * src_ld + sb * 256 + jc * 32 + i]);
          int8_t q[32];
          float d1 = 0.f;
          iqk::iq_quant32_host(vf, il, q, d1);
          for (int kq = 0; kq < 8; ++kq) {
            const uint32_t off = iqk::iq_vnni4_byte_off(r, jc * 8 + kq);
            std::memcpy(slm.data() + off, q + kq * 4, 4);
          }
          const uint32_t doff = iqk::iq_scale_byte_off(r, jc);
          std::memcpy(slm.data() + doff, &d1, 4);
        }
      }
      // Execute 8-row weight halves against staged B tiles using s8 x s8 -> s32 DPAS.
      for (int m0 = 0; m0 < out_rows; m0 += 8) {
        int8_t wq[8][256];
        float ws[8][16], mn[8][8]{};
        int ns = 0;
        for (int m = 0; m < 8; ++m)
          decode_superblock_q8(t, blobs + static_cast<size_t>(m0 + m) * row_bytes + sb * bx, wq[m], ws[m], ns, mn[m], ch.hi);
        for (int jc = ch.lo; jc < ch.hi; ++jc) {
          int8_t a[8 * 32];
          for (int m = 0; m < 8; ++m) std::memcpy(a + m * 32, wq[m] + jc * 32, 32);
          for (int tile = 0; tile < nt; ++tile) {
            const uint32_t tb = static_cast<uint32_t>(tile) * iqk::kInt8SbTileStride;
            const uint8_t *b_vnni = slm.data() + tb + static_cast<uint32_t>(jc) * iqk::kInt8TileBytes;
            float sd[16];
            std::memcpy(sd, slm.data() + tb + iqk::kInt8SbBBytes + static_cast<uint32_t>(jc) * 64u, 64);
            int32_t ci[8 * 16], correction[8 * 16];
            iqk::iq_dpas_s8_host(a, b_vnni, ci);
            if (ns == 16 || t == k::IqType::q4_k) {
              int8_t other[8 * 32];
              std::fill_n(other, 8 * 32, int8_t{1});
              if (ns == 16) {
                std::memcpy(other, a, sizeof(a));
                for (int m = 0; m < 8; ++m) std::fill_n(other + m * 32 + 16, 16, int8_t{0});
              }
              iqk::iq_dpas_s8_host(other, b_vnni, correction);
            }
            for (int m = 0; m < 8; ++m) {
              for (int r = 0; r < 16; ++r) {
                if (tile * 16 + r >= n) break;
                const int out_r = r0 + tile * 16 + r;
                float &y = out[static_cast<size_t>(out_r) * out_rows + m0 + m];
                const int at = m * 16 + r;
                if (ns == 16) {
                  y += correction[at] * (sd[r] * ws[m][2 * jc]) + (ci[at] - correction[at]) * (sd[r] * ws[m][2 * jc + 1]);
                } else {
                  y += ci[at] * (sd[r] * ws[m][jc]);
                  if (t == k::IqType::q4_k) y -= (correction[at] * sd[r]) * mn[m][jc];
                }
              }
            }
          }
        }
      }
    }
  }
}

void check_down_k_schedule() {
  constexpr int H = 5120, I = 2304;
  for (int cards : {2, 4, 8}) {
    const auto lay = k::iq_tp_layout(H, I, cards, k::IqType::iq1_s, k::IqType::iq1_s);
    const int full_chunks = lay.dn_nb() * iqk::kInt8ChunksPerSb;
    const int expected_live = lay.inter_c() / iqk::kInt8DpasK;
    const auto mx = k::iq_tp_layout(H, I, cards, k::IqType::q3_k, k::IqType::mxfp4);
    CHECK(mx.dn_nb() == expected_live && mx.dn_k() == mx.inter_c() && mx.dn_row_bytes() == expected_live * 17 &&
              mx.dn_tiles() == (expected_live + 7) / 8 && mx.h_pad == 0 && k::iq_tp_down_runs(mx),
          "TP%d MXFP4 row must contain exactly %d native blocks", cards, expected_live);
    for (int c = 0; c < cards; ++c)
      CHECK(mx.dn_byte_offset(c) == c * expected_live * 17 && mx.h_off(c) == 0 && iqk::iq_down_live_chunks_total(mx, c) == expected_live,
            "TP%d card %d MXFP4 shard offset or live chunk count", cards, c);
    std::vector<int> covered(I / iqk::kInt8DpasK, 0);
    for (int c = 0; c < cards; ++c) {
      const int live = iqk::iq_down_live_chunks_total(lay, c);
      CHECK(live == expected_live, "TP%d card %d live chunks %d != %d", cards, c, live, expected_live);
      const int k_lo = lay.h_off(c), k_hi = k_lo + lay.inter_c();
      for (int sb = 0; sb < lay.dn_nb(); ++sb) {
        const iqk::SbChunks ch = iqk::iq_sb_live_chunks(sb, k_lo, k_hi);
        for (int jc = ch.lo; jc < ch.hi; ++jc) {
          const int global_chunk = (lay.dn_first(c) + sb) * iqk::kInt8ChunksPerSb + jc;
          CHECK(global_chunk >= 0 && global_chunk < static_cast<int>(covered.size()), "TP%d card %d global chunk OOB", cards, c);
          if (global_chunk >= 0 && global_chunk < static_cast<int>(covered.size())) ++covered[static_cast<size_t>(global_chunk)];
        }
      }
    }
    const bool exact_partition = std::all_of(covered.begin(), covered.end(), [](int n) { return n == 1; });
    CHECK(exact_partition, "TP%d live Down-K chunks must partition [0, %d) with multiplicity 1", cards, I);
    const double saved_pct = 100.0 * static_cast<double>(full_chunks - expected_live) / static_cast<double>(full_chunks);
    std::printf("Down-K TP%d: %d/%d live 32-col chunks per card (%.2f%% zero-column waste eliminated)\n",
                cards, expected_live, full_chunks, saved_pct);
    if (cards == 8) CHECK(full_chunks == 16 && expected_live == 9, "TP8 must cut 16 -> 9 chunks (43.75%% waste removed)");
  }
  for (auto t : {k::IqType::iq4_xs, k::IqType::q4_k, k::IqType::q6_k})
    CHECK(k::iq_tp_down_runs(k::iq_tp_layout(H, I, 2, k::IqType::q3_k, t)), "TP2 five-block down layout rejected");
  // GLM unpadded layout: all chunks live.
  const auto glm = k::iq_tp_layout(4096, 2048, 2, k::IqType::iq2_xxs, k::IqType::iq3_xxs);
  CHECK(iqk::iq_down_live_chunks_total(glm, 0) == 32 && iqk::iq_down_live_chunks_total(glm, 1) == 32, "GLM unpadded keeps all 32 chunks");
}

void check_slm_layout() {
  for (int nt : {1, 2, 4}) {
    const uint32_t buf_bytes = static_cast<uint32_t>(nt) * iqk::kInt8SbTileStride;
    // Double-buffered INT8 B + scales + 8 KiB IQ1_S/IQ1_M grid table must fit in 64 KiB SLM even at NT=4.
    CHECK(8192u + 2u * buf_bytes <= 65536u, "NT=%d SLM exceeds 64 KiB (%u B)", nt, 8192u + 2u * buf_bytes);
    std::vector<int> seen(buf_bytes / 4u, 0);
    for (int r = 0; r < nt * 16; ++r) {
      for (int dw = 0; dw < 64; ++dw) {
        const uint32_t off = iqk::iq_vnni4_byte_off(r, dw);
        CHECK(off % 4u == 0 && off + 4u <= buf_bytes, "VNNI4 byte off OOB");
        ++seen[off / 4u];
      }
      for (int jc = 0; jc < 8; ++jc) {
        const uint32_t off = iqk::iq_scale_byte_off(r, jc);
        CHECK(off % 4u == 0 && off + 4u <= buf_bytes, "scale byte off OOB");
        ++seen[off / 4u];
      }
    }
    const bool bijection = std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; });
    CHECK(bijection, "NT=%d SLM VNNI4 + scale layout must be an exact bijection with zero collisions", nt);
  }
  std::printf("SLM VNNI4+scale layout bijection passed for NT=1,2,4 (NT=4 double-buf + 8 KiB table = %u B <= 65536 B)\n",
              8192u + 2u * 4u * iqk::kInt8SbTileStride);
}

constexpr k::IqType types[] = {
    k::IqType::iq1_s, k::IqType::iq1_m, k::IqType::iq2_xxs, k::IqType::iq2_xs, k::IqType::iq2_s,
    k::IqType::iq3_xxs, k::IqType::iq3_s, k::IqType::iq4_xs, k::IqType::q6_k, k::IqType::mxfp4, k::IqType::q4_k, k::IqType::q3_k,
};
constexpr const char *names[] = {"iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs", "q6_k", "mxfp4", "q4_k", "q3_k"};

void check_int8_dpas_all_types() {
  constexpr int K = 512, M = 16;  // 2 super-blocks x 16 output rows
  uint32_t rng = 0x51a7beefu;
  // Test R=16, 32, 64, 256, 512, 1024 on IQ1_S & IQ1_M and R=64 on every type.
  const int batch_sizes[] = {16, 32, 64, 256, 512, 1024};
  for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
    const k::IqType t = types[ti];
    const int bx = k::iq_block_bytes(t);
    const int nb = K / 256;
    std::vector<uint8_t> blobs(static_cast<size_t>(M) * nb * bx);
    std::vector<float> w_ref(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
      for (int sb = 0; sb < nb; ++sb) {
        uint8_t *p = blobs.data() + (static_cast<size_t>(m) * nb + sb) * bx;
        make_superblock(t, p, rng);
        dequant_superblock_ref(t, p, w_ref.data() + static_cast<size_t>(m) * K + sb * 256);
      }
    }
    const int max_r = (t == k::IqType::iq1_s || t == k::IqType::iq1_m || t == k::IqType::iq4_xs) ? 1024 : 64;
    for (int R : batch_sizes) {
      if (R > max_r) continue;
      if (max_r == 64 && R != 64) continue;
      std::vector<float> x(static_cast<size_t>(R) * K);
      for (size_t i = 0; i < x.size(); ++i) {
        const int v = static_cast<int>(rng_next(rng) % 4096u) - 2048;
        x[i] = bf16_round(static_cast<float>(v) * 0.00125f);
      }
      std::vector<float> y_int8(static_cast<size_t>(R) * M);
      run_int8_dpas_gemm(t, blobs.data(), M, K, 0, K, x.data(), K, R, y_int8.data());
      double num = 0.0, den = 0.0;
      for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
          double ref = 0.0;
          for (int kk = 0; kk < K; ++kk) ref += static_cast<double>(x[static_cast<size_t>(r) * K + kk]) * w_ref[static_cast<size_t>(m) * K + kk];
          const double d = static_cast<double>(y_int8[static_cast<size_t>(r) * M + m]) - ref;
          num += d * d;
          den += ref * ref;
        }
      }
      const double nmse = den > 0.0 ? num / den : num;
      CHECK(std::isfinite(nmse) && nmse <= 2.5e-4, "%s R=%d INT8 DPAS NMSE %.3g > 2.5e-4", names[ti], R, nmse);
      if (R == 64 || R == 1024) std::printf("INT8 DPAS %-7s R=%4d NMSE=%.3g\n", names[ti], R, nmse);
    }
  }
}

// Compare the sum of the card results with the full row. Poison any unused activation columns.
void check_sharded_down(int cards) {
  constexpr int I = 2304, H_SUB = 16, NB_FULL = I / 256;
  uint32_t rng = 0xc0ffee11u;
  const int rows_list[] = {16, 32, 64, 256, 1024};
  for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
    const k::IqType t = types[ti];
    if (cards != 8 && t != k::IqType::mxfp4 && t != k::IqType::q3_k) continue;
    const auto lay = k::iq_tp_layout(5120, I, cards, k::IqType::q3_k, t);
    const int bx = k::iq_block_bytes(t);
    std::vector<uint8_t> full_w(static_cast<size_t>(H_SUB) * NB_FULL * bx);
    std::vector<float> w_ref(static_cast<size_t>(H_SUB) * I);
    for (int m = 0; m < H_SUB; ++m) {
      for (int sb = 0; sb < NB_FULL; ++sb) {
        uint8_t *p = full_w.data() + (static_cast<size_t>(m) * NB_FULL + sb) * bx;
        make_superblock(t, p, rng);
        dequant_superblock_ref(t, p, w_ref.data() + static_cast<size_t>(m) * I + sb * 256);
      }
    }
    const size_t row_bytes = lay.dn_row_bytes();
    std::vector<std::vector<uint8_t>> card_w(cards);
    for (int c = 0; c < cards; ++c) {
      card_w[c].resize(H_SUB * row_bytes);
      for (int m = 0; m < H_SUB; ++m)
        std::memcpy(card_w[c].data() + m * row_bytes, full_w.data() + static_cast<size_t>(m) * NB_FULL * bx + lay.dn_byte_offset(c), row_bytes);
      if (t == k::IqType::mxfp4) {
        std::vector<float> shard(lay.inter_c());
        k::iq_dequant_row(t, card_w[c].data(), shard.data(), lay.inter_c());
        CHECK(std::equal(shard.begin(), shard.end(), w_ref.begin() + c * lay.inter_c()), "TP%d MXFP4 card %d differs from full weights", cards, c);
      }
    }
    for (int R : rows_list) {
      if (ti > 1 && R != 64) continue;  // full R=16..1024 sweep on IQ1_S & IQ1_M; R=64 on all formats
      std::vector<float> h_full(static_cast<size_t>(R) * I);
      for (size_t i = 0; i < h_full.size(); ++i) {
        const int v = static_cast<int>(rng_next(rng) % 4096u) - 2048;
        h_full[i] = bf16_round(static_cast<float>(v) * 0.002f);
      }
      std::vector<float> y_sum(static_cast<size_t>(R) * H_SUB, 0.f);
      for (int c = 0; c < cards; ++c) {
        const int dn_k = lay.dn_k(), hoff = lay.h_off(c), ic = lay.inter_c();
        std::vector<float> h_card(static_cast<size_t>(R) * dn_k, std::numeric_limits<float>::quiet_NaN());
        for (int r = 0; r < R; ++r)
          std::memcpy(h_card.data() + static_cast<size_t>(r) * dn_k + hoff,
                      h_full.data() + static_cast<size_t>(r) * I + c * ic,
                      static_cast<size_t>(ic) * sizeof(float));
        std::vector<float> y_card(static_cast<size_t>(R) * H_SUB);
        run_int8_dpas_gemm(t, card_w[c].data(), H_SUB, dn_k, hoff, hoff + ic, h_card.data(), dn_k, R, y_card.data());
        for (size_t i = 0; i < y_card.size(); ++i) y_sum[i] += bf16_round(y_card[i]);
      }
      double num = 0.0, den = 0.0;
      bool all_finite = true;
      for (int r = 0; r < R; ++r) {
        for (int m = 0; m < H_SUB; ++m) {
          const float got = y_sum[static_cast<size_t>(r) * H_SUB + m];
          all_finite = all_finite && std::isfinite(got);
          double ref = 0.0;
          for (int kk = 0; kk < I; ++kk) ref += static_cast<double>(h_full[static_cast<size_t>(r) * I + kk]) * w_ref[static_cast<size_t>(m) * I + kk];
          const double d = static_cast<double>(got) - ref;
          num += d * d;
          den += ref * ref;
        }
      }
      const double nmse = den > 0.0 ? num / den : num;
      CHECK(all_finite, "TP%d Down-K %s R=%d touched NaN-poisoned pad column", cards, names[ti], R);
      CHECK(std::isfinite(nmse) && nmse <= 2.5e-4, "TP%d Down-K %s R=%d NMSE %.3g > 2.5e-4", cards, names[ti], R, nmse);
      if (R == 64 || R == 1024)
        std::printf("TP%d unpadded Down-K %-7s R=%4d NaN-pad-clean=%s NMSE=%.3g\n",
                    cards, names[ti], R, all_finite ? "yes" : "NO", nmse);
    }
  }
}

}  // namespace

int main() {
  check_q3_k_vectors();
  check_down_k_schedule();
  check_slm_layout();
  check_int8_dpas_all_types();
  for (int cards : {2, 4, 8}) check_sharded_down(cards);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
