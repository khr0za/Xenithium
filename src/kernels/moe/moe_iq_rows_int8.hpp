// Xenithium · private tile geometry, unpadded Down-K chunk scheduling and host parity helpers for moe_iq_rows.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels::iqk {

// Signed INT8 XMX DPAS (s8 x s8 -> s32) tile geometry on Battlemage Xe2:
// 8 systolic depth x 4 int8 ops/channel = 32 K elements per DPAS call (8 calls per 256-weight super-block).
inline constexpr int kInt8DpasK = 32;
inline constexpr int kInt8ChunksPerSb = 256 / kInt8DpasK;  // 8
inline constexpr int kInt8TileBytes = kInt8DpasK * 16;     // 512 B: 32 k x 16 rows in VNNI4
inline constexpr int kInt8SbBBytes = kInt8ChunksPerSb * kInt8TileBytes;  // 4,096 B per 16-row tile
inline constexpr int kInt8SbDBytes = kInt8ChunksPerSb * 16 * 4;          // 512 B fp32 scales per 16-row tile
inline constexpr int kInt8SbTileStride = kInt8SbBBytes + kInt8SbDBytes;  // 4,608 B per 16-row tile

// A paired item owns 16 output columns. For two strips it owns eight
// columns, so 128 rows still need only 64 GRFs of FP32 accumulators.
// NT=16 owns four columns, which keeps 256 rows in the same 64 GRFs.
inline constexpr int iq_dp_nt_for_rows(int n) {
  return n <= 16 ? 1 : n <= 32 ? 2 : n <= 64 ? 4 : n <= 128 ? 8 : 16;
}
// NT=16 stages half a super-block at a time: 16 whole tiles need 73,728 B
// of SLM, above the 64 KiB limit. Half tiles need 36,864 B.
inline constexpr int kInt8WideChunks = kInt8ChunksPerSb / 2;
inline constexpr int kInt8WideBBytes = kInt8WideChunks * kInt8TileBytes;                   // 2,048 B
inline constexpr int kInt8WideTileStride = kInt8WideBBytes + kInt8WideChunks * 16 * 4;     // 2,304 B
inline constexpr int iq_gate_threads(int inter_c) { return inter_c == 288 ? 12 : 16; }
inline constexpr int kInt8HotThreshold = 65;
inline constexpr int kInt8HotBlkRows = 256;

// Number of 256-row hot blocks for an expert with `count` rows in a pass.
// Only the last entry can be partial. Up to 64 trailing rows go on
// the regular list. The number of hot entries cannot exceed picks / 65.
inline constexpr int iq_hot_blocks(int count) {
  return count >= kInt8HotThreshold ? (count + (kInt8HotBlkRows - kInt8HotThreshold)) / kInt8HotBlkRows : 0;
}

// Gate input, per 256 values: one contiguous block of 64 code words and eight FP32 scales.
// Down input, per live 32 values: eight code words and one FP32 scale, no TP padding.
inline constexpr int kInt8CompactWords = 9;
inline constexpr int kIqXWords = kInt8ChunksPerSb * kInt8CompactWords;
inline constexpr size_t iq_prequant_offset(int row, int blocks, int sb) {
  return (static_cast<size_t>(row) * blocks + sb) * kIqXWords;
}
inline constexpr size_t iq_compact_offset(int row, int groups, int group) {
  return (static_cast<size_t>(row) * groups + group) * kInt8CompactWords;
}
inline constexpr int iq_compact_pitch_bf16(int cols) {
  return static_cast<int>(iq_compact_offset(1, cols / kInt8DpasK, 0)) * 2;
}
inline void iq_compact_pack_host(const int8_t q[32], float scale, uint32_t rec[kInt8CompactWords]) {
  std::memcpy(rec, q, 32);
  std::memcpy(rec + 8, &scale, sizeof(float));
}

// Original padded records for host reference comparisons.
inline constexpr int kInt8HRecordBytes = 64;
inline constexpr int kInt8HRecordU32 = 16;

inline void iq_h_record_pack_host(const int8_t q[32], float scale, uint32_t rec[kInt8HRecordU32]) {
  std::memset(rec, 0, kInt8HRecordBytes);
  std::memcpy(rec, q, 32);
  std::memcpy(rec + 8, &scale, sizeof(float));
}

inline void iq_h_record_unpack_host(const uint32_t rec[kInt8HRecordU32], int8_t q[32], float &scale) {
  std::memcpy(q, rec, 32);
  std::memcpy(&scale, rec + 8, sizeof(float));
}

// Shared by the scalar parity test and the ESIMD K32 decoders. Each dword
// contains four independent lanes. Q6_K's bias cannot carry between bytes.
inline void iq_q4k_fields(const uint8_t *sc, int jc, uint32_t &scale, uint32_t &minimum) {
  const int j = jc & 3;
  const uint32_t x = sc[j], y = sc[j + 4], z = sc[j + 8];
  scale = jc < 4 ? x & 63u : (z & 15u) | ((x >> 6) << 4);
  minimum = jc < 4 ? y & 63u : (z >> 4) | ((y >> 6) << 4);
}

template <typename U32>
inline U32 iq_q4k_codes(U32 codes, int jc) {
  return (codes >> (4 * (jc & 1))) & 0x0f0f0f0fu;
}

template <typename U32>
inline U32 iq_q6k_codes(U32 ql, U32 qh, int jc) {
  const U32 code = ((ql >> (4 * ((jc >> 1) & 1))) & 0x0f0f0f0fu) |
                   (((qh >> (2 * (jc & 3))) & 0x03030303u) << 4);
  return (code + 0x60606060u) ^ 0x80808080u;
}

// Live 32-column K-chunks [lo, hi) inside super-block `sb` for active column window [k_lo, k_hi).
// Eliminates zero-padded Down-K columns (e.g. 224/512 = 43.75% waste on DeepSeek TP8).
struct SbChunks {
  int lo = 0, hi = 0;
  constexpr int count() const { return hi - lo; }
  constexpr bool any() const { return hi > lo; }
};

inline constexpr SbChunks iq_sb_live_chunks(int sb, int k_lo, int k_hi) {
  const int sb0 = sb * 256;
  const int lo = k_lo > sb0 ? (k_lo - sb0) / kInt8DpasK : 0;
  const int hi = k_hi < sb0 + 256 ? (k_hi - sb0) / kInt8DpasK : kInt8ChunksPerSb;
  if (lo >= hi || hi <= 0 || lo >= kInt8ChunksPerSb) return {0, 0};
  return {lo < 0 ? 0 : lo, hi > kInt8ChunksPerSb ? kInt8ChunksPerSb : hi};
}

inline int iq_down_live_chunks_total(const IqBlobLayout &l, int card) {
  const int k_lo = l.h_pad > 0 ? l.h_off(card) : 0;
  const int k_hi = k_lo + l.inter_c();
  int total = 0;
  for (int b = 0; b < l.dn_nb(); ++b) total += iq_sb_live_chunks(b, k_lo, k_hi).count();
  return total;
}

// Byte offset of dword `i` (0..63: chunk i / 8, k-quad i % 8) of row `r` inside one SLM super-block buffer.
inline constexpr uint32_t iq_vnni4_byte_off(int r, int dword_idx) {
  const uint32_t t = static_cast<uint32_t>(r / 16);
  const uint32_t rl = static_cast<uint32_t>(r % 16);
  return t * kInt8SbTileStride + static_cast<uint32_t>(dword_idx) * 64u + rl * 4u;
}

// Byte offset of the fp32 scale of (row r, chunk jc) inside one SLM super-block buffer.
inline constexpr uint32_t iq_scale_byte_off(int r, int jc) {
  const uint32_t t = static_cast<uint32_t>(r / 16);
  const uint32_t rl = static_cast<uint32_t>(r % 16);
  return t * kInt8SbTileStride + kInt8SbBBytes + static_cast<uint32_t>(jc) * 64u + rl * 4u;
}

// Symmetric per-32-group INT8 quantisation matching iq_quant_v / iq_quant32_esimd.
// `interleave` matches IQ4_XS pair order (v0, v16, v1, v17, ...).
inline void iq_quant32_host(const float v[32], bool interleave, int8_t q[32], float &scale) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
  scale = amax * (1.f / 127.f);
  const float inv = amax > 0.f ? 127.f / amax : 0.f;
  int8_t tmp[32];
  for (int i = 0; i < 32; ++i) {
    const float r = std::clamp(std::nearbyint(v[i] * inv), -127.f, 127.f);
    tmp[i] = static_cast<int8_t>(static_cast<int>(r));
  }
  if (interleave) {
    for (int i = 0; i < 16; ++i) {
      q[2 * i] = tmp[i];
      q[2 * i + 1] = tmp[16 + i];
    }
  } else {
    std::memcpy(q, tmp, 32);
  }
}

// Repack two 16-weight sub-groups (NS == 16 decoders: IQ1_M, IQ2_XS, IQ2_S, Q6_K) into one 32-element INT8 group.
inline void iq_requant32_ns16_host(const int8_t w[32], float s0, float s1, int8_t q[32], float &scale) {
  float wf[32];
  for (int i = 0; i < 16; ++i) wf[i] = static_cast<float>(w[i]) * s0;
  for (int i = 0; i < 16; ++i) wf[16 + i] = static_cast<float>(w[16 + i]) * s1;
  iq_quant32_host(wf, false, q, scale);
}

// Exact host model of one 8x16x32 signed INT8 XMX DPAS call on VNNI4 B tiles.
// a: [8][32] int8 (weight rows x k), b_vnni: 512 bytes ([8 k-quads][16 rows][4 int8]), c: [8][16] int32.
inline void iq_dpas_s8_host(const int8_t a[8 * 32], const uint8_t b_vnni[512], int32_t c[8 * 16]) {
  for (int m = 0; m < 8; ++m) {
    for (int r = 0; r < 16; ++r) {
      int32_t acc = 0;
      for (int kq = 0; kq < 8; ++kq) {
        const size_t boff = (static_cast<size_t>(kq) * 16u + static_cast<size_t>(r)) * 4u;
        for (int b = 0; b < 4; ++b) {
          const int8_t bv = static_cast<int8_t>(b_vnni[boff + static_cast<size_t>(b)]);
          acc += static_cast<int32_t>(a[m * 32 + kq * 4 + b]) * static_cast<int32_t>(bv);
        }
      }
      c[m * 16 + r] = acc;
    }
  }
}

// IEEE-754 binary16 -> binary32 conversion (host-only mirror of device half-to-float cast).
inline float iq_fp16_to_fp32_host(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t frac = h & 0x03ffu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (frac != 0u) {
      uint32_t f = frac;
      int e = -14;
      while ((f & 0x0400u) == 0u) {
        f <<= 1;
        --e;
      }
      f &= 0x03ffu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
    } else {
      u = sign;
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (frac << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

// Host mirrors of moe_iq_rows.cpp direct per-chunk decoders (MXFP4 packed/native, Q3_K native/compact,
// IQ3_S native/compact, IQ3_XXS) for bit-exact host verification against iq_dequant_row.
inline void iq_chunk_decode_mxfp4_host(const uint8_t *base, uint32_t row_bytes, bool packed, int row, int sb, int jc,
                                       int8_t w[32], float &sw) {
  uint8_t e = 0;
  uint8_t qbytes[16];
  if (packed) {
    const uint32_t blocks = row_bytes / 17u;
    const uint32_t width = static_cast<uint32_t>(mxgpu::width(static_cast<int>(blocks)));
    const uint32_t pidx = mxgpu::panel_index(static_cast<uint32_t>(row), blocks, static_cast<uint32_t>(sb));
    mxgpu::Entry entry{};
    std::memcpy(&entry, base + static_cast<size_t>(pidx) * sizeof(mxgpu::Entry), sizeof(entry));
    const uint8_t *codes = base + (entry.offset & ~mxgpu::kRaw);
    const uint8_t *scales = codes + static_cast<size_t>(16 * mxgpu::kRows) * width;
    const uint32_t bi = mxgpu::panel_block(static_cast<uint32_t>(row), blocks, static_cast<uint32_t>(sb)) +
                        static_cast<uint32_t>(jc);
    if (entry.offset & mxgpu::kRaw) {
      e = scales[bi];
    } else {
      const uint32_t code = (static_cast<uint32_t>(scales[bi >> 2]) >> ((bi & 3u) * 2u)) & 3u;
      e = static_cast<uint8_t>((entry.lut >> (code * 8u)) & 255u);
    }
    std::memcpy(qbytes, codes + static_cast<size_t>(bi) * 16u, 16u);
  } else {
    const uint8_t *bp = base + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb * 8 + jc) * 17u;
    e = bp[0];
    std::memcpy(qbytes, bp + 1, 16u);
  }
  sw = DecMxfp4::scale(e);
  for (int i = 0; i < 16; ++i) {
    w[i] = DecMxfp4::values[qbytes[i] & 15u];
    w[i + 16] = DecMxfp4::values[qbytes[i] >> 4];
  }
}

inline void iq_chunk_decode_q3k_host(const uint8_t *row_ptr, uint32_t row_bytes, bool compact, int sb, int jc,
                                     int8_t w[32], float &sw0, float &sw1) {
  if (compact) {
    const int first = row_ptr[0];
    const int header = row_bytes == 132u ? 6 : 8;
    const int gidx = sb * 8 + jc - first;
    uint16_t du = 0;
    std::memcpy(&du, row_ptr + 2 + 2 * sb, 2);
    const float d = iq_fp16_to_fp32_host(du);
    const uint8_t *p = row_ptr + header + 14 * gidx;
    uint32_t hm_s = 0, qs0_s = 0, qs1_s = 0;
    uint16_t ls = 0;
    std::memcpy(&hm_s, p, 4);
    std::memcpy(&qs0_s, p + 4, 4);
    std::memcpy(&qs1_s, p + 8, 4);
    std::memcpy(&ls, p + 12, 2);
    for (int lane = 0; lane < 8; ++lane) {
      const uint32_t qs = lane < 4 ? qs0_s : qs1_s;
      const uint32_t code =
          ((qs >> ((lane & 3) * 2)) & 0x03030303u) | (((hm_s >> lane) & 0x01010101u) << 2);
      const uint32_t signed_c = (code + 0x7c7c7c7cu) ^ 0x80808080u;
      std::memcpy(w + lane * 4, &signed_c, 4);
    }
    sw0 = (static_cast<float>(ls & 63u) - 32.f) * d;
    sw1 = (static_cast<float>(ls >> 8) - 32.f) * d;
    return;
  }
  const uint8_t *blk = row_ptr + static_cast<size_t>(sb) * 110u;
  uint16_t du = 0, lo_w = 0, hi_w = 0;
  std::memcpy(&du, blk + 108, 2);
  std::memcpy(&lo_w, blk + 96 + 2 * (jc & 3), 2);
  std::memcpy(&hi_w, blk + 104 + 2 * (jc & 1), 2);
  const float d = iq_fp16_to_fp32_host(du);
  const uint32_t ls = ((static_cast<uint32_t>(lo_w) >> (4 * (jc / 4))) & 0x0f0fu) |
                      (((static_cast<uint32_t>(hi_w) >> (2 * (jc / 2))) & 0x0303u) << 4);
  sw0 = (static_cast<float>(ls & 63u) - 32.f) * d;
  sw1 = (static_cast<float>((ls >> 8) & 63u) - 32.f) * d;
  for (int lane = 0; lane < 8; ++lane) {
    uint32_t hm = 0, qs = 0;
    std::memcpy(&hm, blk + lane * 4, 4);
    std::memcpy(&qs, blk + 32 + 32 * (jc / 4) + lane * 4, 4);
    const uint32_t code = ((qs >> (2 * (jc & 3))) & 0x03030303u) | (((hm >> jc) & 0x01010101u) << 2);
    const uint32_t signed_c = (code + 0x7c7c7c7cu) ^ 0x80808080u;
    std::memcpy(w + lane * 4, &signed_c, 4);
  }
}

inline void iq_chunk_decode_iq3s_host(const uint8_t *row_ptr, uint32_t row_bytes, bool compact, int sb, int jc,
                                      int8_t w[32], float &sw) {
  uint8_t qs[8], signs[4], qh = 0, ls = 0;
  uint16_t du = 0;
  if (compact) {
    const int first = row_ptr[0];
    const int header = row_bytes == 132u ? 6 : 8;
    const int gidx = sb * 8 + jc - first;
    std::memcpy(&du, row_ptr + 2 + 2 * sb, 2);
    const uint8_t *p = row_ptr + header + 14 * gidx;
    std::memcpy(qs, p, 8);
    std::memcpy(signs, p + 8, 4);
    qh = p[12];
    ls = p[13];
  } else {
    const uint8_t *blk = row_ptr + static_cast<size_t>(sb) * 110u;
    std::memcpy(&du, blk, 2);
    std::memcpy(qs, blk + 2 + 8 * jc, 8);
    qh = blk[66 + jc];
    std::memcpy(signs, blk + 74 + 4 * jc, 4);
    ls = static_cast<uint8_t>((blk[106 + (jc >> 1)] >> (4 * (jc & 1))) & 15u);
  }
  sw = (static_cast<float>(ls) * 2.f + 1.f) * iq_fp16_to_fp32_host(du);
  for (int lane = 0; lane < 8; ++lane) {
    const uint16_t idx = static_cast<uint16_t>(qs[lane]) | static_cast<uint16_t>(((qh >> lane) & 1u) << 8);
    const uint32_t grid = iq::iq3s_grid[idx];
    const uint32_t nib = (signs[lane >> 1] >> (4 * (lane & 1))) & 0xFu;
    const uint32_t b = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t signed_c = (grid ^ (b * 0xFFu)) + b;
    std::memcpy(w + lane * 4, &signed_c, 4);
  }
}

inline void iq_chunk_decode_iq3xxs_host(const uint8_t *row_ptr, int sb, int jc, int8_t w[32], float &sw) {
  const uint8_t *blk = row_ptr + static_cast<size_t>(sb) * 98u;
  uint16_t du = 0;
  uint32_t aux = 0;
  std::memcpy(&du, blk, 2);
  std::memcpy(&aux, blk + 66 + 4 * jc, 4);
  sw = (static_cast<float>(aux >> 28u) + 0.5f) * (0.5f * iq_fp16_to_fp32_host(du));
  uint8_t sbytes[4];
  for (int l = 0; l < 4; ++l) {
    const uint32_t s7 = (aux >> (7 * l)) & 127u;
    sbytes[l] = static_cast<uint8_t>(s7 | (static_cast<uint32_t>(__builtin_parity(s7)) << 7));
  }
  for (int lane = 0; lane < 8; ++lane) {
    const uint32_t grid = iq::iq3xxs_grid[blk[2 + 8 * jc + lane]];
    const uint32_t nib = (sbytes[lane >> 1] >> (4 * (lane & 1))) & 0xFu;
    const uint32_t b = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t signed_c = (grid ^ (b * 0xFFu)) + b;
    std::memcpy(w + lane * 4, &signed_c, 4);
  }
}

}  // namespace xenithium::kernels::iqk
