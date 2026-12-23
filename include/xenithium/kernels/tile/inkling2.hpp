// Xenithium · Inkling 2 block-scaled weights: the device pack layouts, their host packers, inverse decoders and the host
// twins of the device kernels (gemm/block_scaled.hpp, moe/inkling2.hpp, head/inkling2.hpp). Host code only (no SYCL).
//
// The source formats (a .basalt pack, `experts` section and the Q8_0 tensors):
//   NVFP4 (type 40): a row is cols / 64 blocks of 36 bytes: 4 UE4M3 sub-block scales, then 32 code bytes. Sub-block s
//     keeps value 16 s + j in the low nibble of code byte 8 s + j and value 16 s + j + 8 in its high nibble. A code is
//     E2M1: magnitude {0, .5, 1, 1.5, 2, 3, 4, 6}, sign in bit 3. Decoded as ggml does: the doubled integer magnitude
//     times half the UE4M3 value. The FP32 scale of a matrix multiplies its dot product once.
//   Q8_0 (type 8): a row is cols / 32 blocks of 34 bytes: an FP16 scale, then 32 signed bytes.
//
// The packed layouts (codes and scales are the source's bits: nothing is quantized again):
//   NVFP4 matrix [rows][cols], cols % 64 == 0: row r at r * i2_nvfp4_packed_row_bytes(cols) =
//     [cols / 16 scale bytes: byte c / 16 scales values [16 (c / 16), + 16)]
//     [cols / 2 code bytes: in block b (32 bytes at 32 b), byte i has value 64 b + i in the low nibble and value
//      64 b + 32 + i in the high nibble]: a block's low nibbles meet 32 consecutive activations, its high ones the next 32.
//   Q8_0 matrix [rows][cols], cols % 32 == 0: row r at r * i2_q8_packed_row_bytes(cols) =
//     [cols / 32 FP16 scales][cols signed code bytes in column order].
//   Both row sizes equal the source's (36 / 64 and 34 / 32 bytes a value): the bytes a row dot reads do not grow.
//   Expert (gate [F][E], up [F][E], down [E][F]) =
//     [64-byte head: FP32 {s_gate, s_up, s_down, 0, ...} (Q8_0: 1, 1, 1)]
//     [gate: F rows of E][up: F rows of E][down: E rows of F], padded to a multiple of 64 bytes.
//     gate at kI2ExpertHead, up at kI2ExpertHead + F x row_bytes(E), down at kI2ExpertHead + 2 F x row_bytes(E).
//   A half-open range [f0, f1) of the F intermediate channels (the TP2 shard) packs alone as an expert of
//   F' = f1 - f0: gate / up rows [f0, f1) and columns [f0, f1) of every down row. f0 and f1 are multiples of 64
//   (NVFP4) or 32 (Q8_0): 576 is both.
// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace xenithium::kernels {

inline constexpr int kI2PackQ8 = 8, kI2PackNvfp4 = 40;  // the pack's tensor type ids
inline constexpr size_t kI2ExpertHead = 64;
inline constexpr int8_t kI2Fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};  // doubled E2M1

// Binary16 encoding of the doubled E2M1 value. T is an unsigned scalar or an ESIMD vector.
// Magnitudes 2..7 have consecutive half-exponent/mantissa fields from 0x4000 to 0x4a00.
// Magnitude 1 encodes 1.0 (0x3c00). Both zero codes produce positive zero.
template <class T>
inline T i2_fp4_half_bits(T code) {
  const T mag = code & 7;
  const T nonzero = (mag + 7) >> 3;
  const T normal = (mag + 6) >> 3;
  return (((mag + 29 + normal) << 9) | ((code & 8) << 12)) * nonzero;
}


// NVFP4's UE4M3 sub-block scale as ggml decodes it: half the value (the codes are doubled); 0 and 0x7F are 0, bit 7 is
// ignored.
inline float i2_e4m3_scale(uint8_t x) {
  const uint32_t v = x & 0x7Fu;
  if (v == 0 || v == 0x7F) return 0.f;
  const uint32_t e = v >> 3, m = v & 7;
  if (e == 0) return static_cast<float>(m) * (1.f / 1024.f);
  const uint32_t bits = ((e + 119) << 23) | (m << 20);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float i2_half_to_float(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FFu;
  uint32_t bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {  // subnormal
      int sh = 0;
      uint32_t mm = m;
      while (!(mm & 0x400u)) mm <<= 1, ++sh;
      bits = s | (static_cast<uint32_t>(113 - sh) << 23) | ((mm & 0x3FFu) << 13);
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// ---- NVFP4 -------------------------------------------------------------------------------------------------------
inline size_t i2_nvfp4_packed_row_bytes(int cols) { return static_cast<size_t>(cols / 64) * 36; }
inline size_t i2_nvfp4_packed_bytes(int rows, int cols) { return static_cast<size_t>(rows) * i2_nvfp4_packed_row_bytes(cols); }

// One source row (cols / 64 blocks of 36 bytes), columns [c0, c1) of it -> one packed row of c1 - c0 columns.
inline void i2_nvfp4_pack_row(const uint8_t *src, int c0, int c1, uint8_t *dst) {
  const int nb = (c1 - c0) / 64;
  uint8_t *sc = dst, *codes = dst + static_cast<size_t>(nb) * 4;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = src + static_cast<size_t>(c0 / 64 + b) * 36;
    std::memcpy(sc + 4 * b, blk, 4);
    uint8_t v[64];
    for (int s = 0; s < 4; ++s)
      for (int j = 0; j < 8; ++j) {
        const uint8_t byte = blk[4 + 8 * s + j];
        v[16 * s + j] = byte & 15, v[16 * s + j + 8] = byte >> 4;
      }
    for (int i = 0; i < 32; ++i) codes[32 * b + i] = static_cast<uint8_t>(v[i] | (v[32 + i] << 4));
  }
}
// src: the source matrix (rows x cols / 64 x 36 bytes). dst: i2_nvfp4_packed_bytes(rows, cols).
inline void i2_nvfp4_pack(const uint8_t *src, int rows, int cols, uint8_t *dst) {
  if (rows < 0 || cols <= 0 || cols % 64) throw std::invalid_argument("i2_nvfp4_pack: cols is not a multiple of 64");
  const size_t rb = i2_nvfp4_packed_row_bytes(cols);
  for (int r = 0; r < rows; ++r) i2_nvfp4_pack_row(src + r * rb, 0, cols, dst + r * rb);
}
// The decoded values of packed row `row` (without the matrix's FP32 scale).
inline void i2_nvfp4_unpack_row(const uint8_t *packed, int rows, int cols, int row, float *out) {
  if (row < 0 || row >= rows) throw std::out_of_range("i2_nvfp4_unpack_row: row");
  const uint8_t *p = packed + row * i2_nvfp4_packed_row_bytes(cols), *codes = p + cols / 16;
  for (int b = 0; b < cols / 64; ++b)
    for (int i = 0; i < 32; ++i) {
      const uint8_t byte = codes[32 * b + i];
      out[64 * b + i] = static_cast<float>(kI2Fp4[byte & 15]) * i2_e4m3_scale(p[4 * b + i / 16]);
      out[64 * b + 32 + i] = static_cast<float>(kI2Fp4[byte >> 4]) * i2_e4m3_scale(p[4 * b + 2 + i / 16]);
    }
}

// ---- Q8_0 --------------------------------------------------------------------------------------------------------
inline size_t i2_q8_packed_row_bytes(int cols) { return static_cast<size_t>(cols / 32) * 34; }
inline size_t i2_q8_packed_bytes(int rows, int cols) { return static_cast<size_t>(rows) * i2_q8_packed_row_bytes(cols); }

// Vocabulary GEMV reads eight output rows together. Each 272-byte K block
// holds eight FP16 scales followed by eight 32-byte vectors of signed codes.
inline constexpr int kI2HeadTile = 8;
inline constexpr int kI2HeadBlockBytes = kI2HeadTile * 34;
// Integer ordering for an FP32 maximum, then the lowest token ID on ties.
inline uint64_t i2_head_pick_key(float score, uint32_t id) {
  uint32_t bits = std::bit_cast<uint32_t>(score);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return ~id;
  if (bits == 0x80000000u) bits = 0;
  const uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  return (static_cast<uint64_t>(ordered) << 32) | ~id;
}

inline size_t i2_head_tile_bytes(int rows, int cols) {
  return static_cast<size_t>((rows + kI2HeadTile - 1) / kI2HeadTile) * (cols / 32) * kI2HeadBlockBytes;
}
inline void i2_head_pack(const uint8_t *src, int rows, int cols, uint8_t *dst) {
  if (rows < 1 || cols < 32 || cols % 32) throw std::invalid_argument("i2_head_pack: invalid shape");
  const int blocks = cols / 32;
  for (int r0 = 0; r0 < rows; r0 += kI2HeadTile) {
    for (int b = 0; b < blocks; ++b, dst += kI2HeadBlockBytes) {
      for (int r = 0; r < kI2HeadTile; ++r) {
        const int row = r0 + r < rows ? r0 + r : rows - 1;
        const uint8_t *block = src + (static_cast<size_t>(row) * blocks + b) * 34;
        std::memcpy(dst + 2 * r, block, 2);
        std::memcpy(dst + 2 * kI2HeadTile + r * 32, block + 2, 32);
      }
    }
  }
}

inline void i2_q8_pack_row(const uint8_t *src, int c0, int c1, uint8_t *dst) {
  const int nb = (c1 - c0) / 32;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = src + static_cast<size_t>(c0 / 32 + b) * 34;
    std::memcpy(dst + 2 * b, blk, 2);
    std::memcpy(dst + 2 * static_cast<size_t>(nb) + 32 * static_cast<size_t>(b), blk + 2, 32);
  }
}
// src: ggml Q8_0 rows (rows x cols / 32 x 34 bytes). dst: i2_q8_packed_bytes(rows, cols).
inline void i2_q8_pack(const uint8_t *src, int rows, int cols, uint8_t *dst) {
  if (rows < 0 || cols <= 0 || cols % 32) throw std::invalid_argument("i2_q8_pack: cols is not a multiple of 32");
  const size_t rb = i2_q8_packed_row_bytes(cols);
  for (int r = 0; r < rows; ++r) i2_q8_pack_row(src + r * rb, 0, cols, dst + r * rb);
}
inline void i2_q8_unpack_row(const uint8_t *packed, int rows, int cols, int row, float *out) {
  if (row < 0 || row >= rows) throw std::out_of_range("i2_q8_unpack_row: row");
  const uint8_t *p = packed + row * i2_q8_packed_row_bytes(cols);
  const int8_t *codes = reinterpret_cast<const int8_t *>(p) + cols / 16;
  for (int c = 0; c < cols; ++c) {
    uint16_t h;
    std::memcpy(&h, p + 2 * (c / 32), 2);
    out[c] = i2_half_to_float(h) * static_cast<float>(codes[c]);
  }
}

// ---- experts -----------------------------------------------------------------------------------------------------
inline size_t i2_packed_row_bytes(int type, int cols) { return type == kI2PackNvfp4 ? i2_nvfp4_packed_row_bytes(cols) : i2_q8_packed_row_bytes(cols); }
// The source expert: gate | up | down rows, then for NVFP4 the 16-byte FP32 tail {s_gate, s_up, s_down, 0}.
inline size_t i2_expert_native_bytes(int type, int F, int E) {
  return 2 * static_cast<size_t>(F) * i2_packed_row_bytes(type, E) + static_cast<size_t>(E) * i2_packed_row_bytes(type, F) + (type == kI2PackNvfp4 ? 16 : 0);
}
// The packed expert of F intermediate channels (the device stride of a layer's experts): a multiple of 64.
inline size_t i2_expert_packed_bytes(int type, int F, int E) {
  const size_t n = kI2ExpertHead + 2 * static_cast<size_t>(F) * i2_packed_row_bytes(type, E) + static_cast<size_t>(E) * i2_packed_row_bytes(type, F);
  return (n + 63) / 64 * 64;
}
inline size_t i2_expert_gate_off() { return kI2ExpertHead; }
inline size_t i2_expert_up_off(int type, int F, int E) { return kI2ExpertHead + static_cast<size_t>(F) * i2_packed_row_bytes(type, E); }
inline size_t i2_expert_down_off(int type, int F, int E) { return kI2ExpertHead + 2 * static_cast<size_t>(F) * i2_packed_row_bytes(type, E); }

// Intermediate channels [f0, f1) of the source expert (F channels) -> dst, i2_expert_packed_bytes(type, f1 - f0, E).
inline void i2_expert_pack(int type, const uint8_t *native, int F, int E, uint8_t *dst, int f0, int f1) {
  if (type != kI2PackNvfp4 && type != kI2PackQ8) throw std::invalid_argument("i2_expert_pack: the type is not NVFP4 (40) or Q8_0 (8)");
  const int blk = type == kI2PackNvfp4 ? 64 : 32;
  if (E % blk || F % blk || f0 < 0 || f1 > F || f0 >= f1 || f0 % blk || f1 % blk) throw std::invalid_argument("i2_expert_pack: shape or channel range");
  const int Fp = f1 - f0;
  const size_t rbE = i2_packed_row_bytes(type, E), rbF = i2_packed_row_bytes(type, F), rbFp = i2_packed_row_bytes(type, Fp);
  std::memset(dst, 0, i2_expert_packed_bytes(type, Fp, E));
  float head[4] = {1.f, 1.f, 1.f, 0.f};
  if (type == kI2PackNvfp4) std::memcpy(head, native + 2 * F * rbE + E * rbF, 16);
  std::memcpy(dst, head, 16);
  const uint8_t *gate = native, *up = native + F * rbE, *down = native + 2 * F * rbE;
  uint8_t *pg = dst + kI2ExpertHead, *pu = pg + Fp * rbE, *pd = pu + Fp * rbE;
  for (int r = 0; r < Fp; ++r) {
    if (type == kI2PackNvfp4) {
      i2_nvfp4_pack_row(gate + (f0 + r) * rbE, 0, E, pg + r * rbE);
      i2_nvfp4_pack_row(up + (f0 + r) * rbE, 0, E, pu + r * rbE);
    } else {
      i2_q8_pack_row(gate + (f0 + r) * rbE, 0, E, pg + r * rbE);
      i2_q8_pack_row(up + (f0 + r) * rbE, 0, E, pu + r * rbE);
    }
  }
  for (int r = 0; r < E; ++r) {
    if (type == kI2PackNvfp4) i2_nvfp4_pack_row(down + r * rbF, f0, f1, pd + r * rbFp);
    else i2_q8_pack_row(down + r * rbF, f0, f1, pd + r * rbFp);
  }
}
inline void i2_expert_pack(int type, const uint8_t *native, int F, int E, uint8_t *dst) { i2_expert_pack(type, native, F, E, dst, 0, F); }

// XMX tile of 16 output rows, 64 K columns per block. The 64 scale bytes are [scale][row].
// Codes follow in [K pair][row] order: two signed bytes (Q8) or low/even and high/odd nibbles (NVFP4).
inline constexpr size_t i2_dpas_block_bytes(int type) { return type == kI2PackNvfp4 ? 576 : 1088; }
inline void i2_pack_dpas_tile(int type, const uint8_t *const (&native_rows)[16], int c0, int cols, uint8_t *dst) {
  if ((type != kI2PackNvfp4 && type != kI2PackQ8) || c0 < 0 || c0 % 64 || cols < 64 || cols % 64)
    throw std::invalid_argument("i2_pack_dpas_tile: expected NVFP4 or Q8 and a 64-column block range");
  for (int c = 0; c < cols; c += 64, dst += i2_dpas_block_bytes(type)) {
    for (int r = 0; r < 16; ++r) {
      if (type == kI2PackNvfp4) {
        const uint8_t *b = native_rows[r] + static_cast<size_t>((c0 + c) / 64) * 36;
        for (int g = 0; g < 4; ++g) {
          dst[g * 16 + r] = b[g];
          const uint8_t *q = b + 4 + g * 8;
          for (int j = 0; j < 4; ++j) {
            const uint8_t a = q[2 * j], d = q[2 * j + 1];
            uint8_t *lo = dst + 64 + (g * 8 + j) * 16 + r;
            lo[0] = static_cast<uint8_t>((a & 15) | (d << 4));
            lo[4 * 16] = static_cast<uint8_t>((a >> 4) | (d & 240));
          }
        }
      } else {
        const uint8_t *b = native_rows[r] + static_cast<size_t>((c0 + c) / 32) * 34;
        for (int g = 0; g < 2; ++g, b += 34) {
          std::memcpy(dst + (g * 16 + r) * 2, b, 2);
          for (int j = 0; j < 16; ++j)
            std::memcpy(dst + 64 + ((g * 16 + j) * 16 + r) * 2, b + 2 + 2 * j, 2);
        }
      }
    }
  }
}

// Same size and matrix scales as the row pack. Each gate/up tile contains eight gate rows then eight up rows.
// A down tile contains sixteen output rows of the selected intermediate-channel shard.
inline void i2_expert_dpas_pack(int type, const uint8_t *native, int F, int E, uint8_t *dst, int f0, int f1) {
  if ((type != kI2PackQ8 && type != kI2PackNvfp4) || E < 64 || E % 64 || F % 64 ||
      f0 < 0 || f1 > F || f1 <= f0 || f0 % 64 || f1 % 64)
    throw std::invalid_argument("i2_expert_dpas_pack: invalid type, dimensions or shard");
  const size_t rbE = i2_packed_row_bytes(type, E), rbF = i2_packed_row_bytes(type, F);
  const uint8_t *up = native + F * rbE, *down = up + F * rbE;
  const float scale[4] = {1.f, 1.f, 1.f, 0.f};
  std::memset(dst, 0, kI2ExpertHead);
  std::memcpy(dst, type == kI2PackNvfp4 ? down + E * rbF : static_cast<const void *>(scale), sizeof(scale));
  dst += kI2ExpertHead;
  const uint8_t *rows[16];
  for (int i = f0; i < f1; i += 8, dst += rbE * 16) {
    for (int j = 0; j < 8; ++j) {
      rows[j] = native + (i + j) * rbE;
      rows[j + 8] = up + (i + j) * rbE;
    }
    i2_pack_dpas_tile(type, rows, 0, E, dst);
  }
  const size_t tile = 16 * i2_packed_row_bytes(type, f1 - f0);
  for (int i = 0; i < E; i += 16, dst += tile) {
    for (int j = 0; j < 16; ++j) rows[j] = down + (i + j) * rbF;
    i2_pack_dpas_tile(type, rows, f0, f1 - f0, dst);
  }
}

// ---- host twins of the device kernels (the packed layout, FP32, the kernels' lane sums) -----------------------------
// A device row dot keeps 32 lane sums (lane i: every value whose index is i mod 32) and adds the lanes at the end. The
// twins keep the same lane sums and add them in index order; the device's lane-add order is the compiler's, so a device
// result is compared with a tolerance, not bit for bit.
inline float i2_row_dot_ref(int type, const uint8_t *row, int cols, const float *x) {
  float lane[32] = {};
  if (type == kI2PackNvfp4) {
    const uint8_t *codes = row + cols / 16;
    for (int b = 0; b < cols / 64; ++b)
      for (int i = 0; i < 32; ++i) {
        const uint8_t byte = codes[32 * b + i];
        const float lo = static_cast<float>(kI2Fp4[byte & 15]) * i2_e4m3_scale(row[4 * b + i / 16]);
        const float hi = static_cast<float>(kI2Fp4[byte >> 4]) * i2_e4m3_scale(row[4 * b + 2 + i / 16]);
        lane[i] += lo * x[64 * b + i];
        lane[i] += hi * x[64 * b + 32 + i];
      }
  } else {
    const int8_t *codes = reinterpret_cast<const int8_t *>(row) + cols / 16;
    for (int b = 0; b < cols / 32; ++b) {
      uint16_t h;
      std::memcpy(&h, row + 2 * b, 2);
      const float d = i2_half_to_float(h);
      for (int i = 0; i < 32; ++i) lane[i] += (d * static_cast<float>(codes[32 * b + i])) * x[32 * b + i];
    }
  }
  float s = 0.f;
  for (int i = 0; i < 32; ++i) s += lane[i];
  return s;
}

// SiTU, Basalt's swiglu_softcap: h = ((4 tanh(g / 4)) x sigmoid(g)) x (25 tanh(u / 25)) in FP32.
inline float i2_situ_f32(float g, float u) {
  const float a = 4.f * std::tanh(g / 4.f), s = 1.f / (1.f + std::exp(-g)), b = 25.f * std::tanh(u / 25.f);
  return (a * s) * b;
}

// y[t][y_col0 + r] = W[row0 + r] . x[t] for r in [0, nrows), W a packed Q8_0 matrix of `cols` columns.
inline void i2_q8_gemv_ref(int T, const float *x, size_t x_stride, const uint8_t *W, int row0, int nrows, int cols, float *y, size_t y_stride,
                           int y_col0) {
  const size_t rb = i2_q8_packed_row_bytes(cols);
  for (int t = 0; t < T; ++t)
    for (int r = 0; r < nrows; ++r)
      y[t * y_stride + y_col0 + r] = i2_row_dot_ref(kI2PackQ8, W + (row0 + r) * rb, cols, x + t * x_stride);
}

// logits[t][col0 + r] = 30 tanh((W[row0 + r] . x[t]) / 30), W the packed Q8_0 head [vocab][E].
inline void i2_head_ref(int T, const float *x, const uint8_t *W, int row0, int nrows, int E, float *logits, size_t stride, int col0) {
  const size_t rb = i2_q8_packed_row_bytes(E);
  for (int t = 0; t < T; ++t)
    for (int r = 0; r < nrows; ++r)
      logits[t * stride + col0 + r] = 30.f * std::tanh(i2_row_dot_ref(kI2PackQ8, W + (row0 + r) * rb, E, x + static_cast<size_t>(t) * E) / 30.f);
}
// The first maximum of each row (the lowest id on ties).
inline void i2_head_argmax_ref(int T, const float *logits, size_t stride, int n, int32_t *ids, int32_t id0 = 0) {
  for (int t = 0; t < T; ++t) {
    int best = 0;
    for (int i = 1; i < n; ++i)
      if (logits[t * stride + i] > logits[t * stride + best]) best = i;
    ids[t] = id0 + best;
  }
}

// The router: s = sigmoid(W x) (FP32), rank by s + bias descending with ties to the lower id, the first topk in rank
// order; w = s / (sum of the selected s + 1e-20) x topk. scratch: i2_route_scratch_floats(T, experts, topk) floats.
// (per row: s and s + bias of every expert, then 8 slots of the selected s)
inline size_t i2_route_scratch_floats(int T, int experts, int topk) { return static_cast<size_t>(T) * (2 * static_cast<size_t>(experts) + (topk > 8 ? topk : 8)); }
inline void i2_route_ref(int T, const float *x, const float *router, const float *bias, int experts, int E, int topk, int32_t *ids, float *w,
                         float *scratch) {
  for (int t = 0; t < T; ++t) {
    float *s = scratch, *b = scratch + experts, *sel = scratch + 2 * experts;
    for (int e = 0; e < experts; ++e) {
      float lane[32] = {};
      for (int c = 0; c < E; ++c) lane[c % 32] += router[static_cast<size_t>(e) * E + c] * x[static_cast<size_t>(t) * E + c];
      float logit = 0.f;
      for (int i = 0; i < 32; ++i) logit += lane[i];
      s[e] = 1.f / (1.f + std::exp(-logit));
      b[e] = s[e] + bias[e];
    }
    for (int e = 0; e < experts; ++e) {
      if (!(b[e] >= -INFINITY)) continue;  // a NaN score is no candidate
      int rank = 0;
      for (int j = 0; j < experts; ++j) rank += (b[j] > b[e]) | ((b[j] == b[e]) & (j < e));
      if (rank < topk) sel[rank] = s[e], ids[t * topk + rank] = e;
    }
    float sum = 0.f;
    for (int r = 0; r < topk; ++r) sum += sel[r];
    const float denom = sum + 1e-20f;
    for (int r = 0; r < topk; ++r) w[t * topk + r] = sel[r] / denom * static_cast<float>(topk);
  }
}

// The routed experts of T rows: sum[t] = sum over ranks k, in rank order, of w[t][k] x (s_down x Wdown h), with
// h = SiTU(s_gate x Wgate x[t], s_up x Wup x[t]). layer: the layer's packed experts, expert e at e x expert_stride.
// scratch: i2_experts_scratch_floats(T, topk, F) floats (h of every (row, rank)).
inline size_t i2_experts_scratch_floats(int T, int topk, int F) { return static_cast<size_t>(T) * topk * F; }
// An expert has at most seven unused lanes in its final eight-row DPAS block.
inline int i2_expert_blocks(int pairs, int experts) { return (pairs + 7 * experts) / 8; }
inline size_t i2_experts_device_scratch_floats(int T, int topk, int F, int E, int experts) {
  const int pairs = T * topk;
  const size_t h = i2_experts_scratch_floats(T, topk, F);
  if (T < 16) return h;
  // h and down output in expert order, token and slot maps, and four ints per block plus the count.
  return h + static_cast<size_t>(pairs) * (E + 2) + 4 * i2_expert_blocks(pairs, experts) + 1;
}
inline void i2_experts_ref(int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer, size_t expert_stride, int type, int E,
                           int F, int topk, float *sum, float *scratch) {
  const size_t rbE = i2_packed_row_bytes(type, E), rbF = i2_packed_row_bytes(type, F);
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < topk; ++k) {
      const uint8_t *blob = layer + ids[t * topk + k] * expert_stride;
      float head[4];
      std::memcpy(head, blob, 16);
      float *h = scratch + (static_cast<size_t>(t) * topk + k) * F;
      for (int r = 0; r < F; ++r) {
        const float g = i2_row_dot_ref(type, blob + i2_expert_gate_off() + r * rbE, E, x + static_cast<size_t>(t) * E) * head[0];
        const float u = i2_row_dot_ref(type, blob + i2_expert_up_off(type, F, E) + r * rbE, E, x + static_cast<size_t>(t) * E) * head[1];
        h[r] = i2_situ_f32(g, u);
      }
    }
    for (int e = 0; e < E; ++e) {
      float acc = 0.f;
      for (int k = 0; k < topk; ++k) {
        const uint8_t *blob = layer + ids[t * topk + k] * expert_stride;
        float head[4];
        std::memcpy(head, blob, 16);
        const float d = i2_row_dot_ref(type, blob + i2_expert_down_off(type, F, E) + e * rbF, F, scratch + (static_cast<size_t>(t) * topk + k) * F) * head[2];
        acc += w[t * topk + k] * d;
      }
      sum[static_cast<size_t>(t) * E + e] = acc;
    }
  }
}

}  // namespace xenithium::kernels
