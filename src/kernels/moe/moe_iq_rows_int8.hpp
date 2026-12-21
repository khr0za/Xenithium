// Xenithium · private tile geometry, unpadded Down-K chunk scheduling and host parity helpers for moe_iq_rows.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels::iqk {

// Signed INT8 XMX DPAS (s8 x s8 -> s32) tile geometry on Battlemage Xe2:
// 8 systolic depth x 4 int8 ops/channel = 32 K elements per DPAS call (8 calls per 256-weight super-block).
inline constexpr int kInt8DpasK = 32;
inline constexpr int kInt8ChunksPerSb = 256 / kInt8DpasK;  // 8
inline constexpr int kInt8TileBytes = kInt8DpasK * 16;     // 512 B: 32 k x 16 rows in VNNI4
inline constexpr int kInt8SbBBytes = kInt8ChunksPerSb * kInt8TileBytes;  // 4,096 B per 16-row tile
inline constexpr int kInt8SbDBytes = kInt8ChunksPerSb * 16 * 4;          // 512 B fp32 scales per 16-row tile
inline constexpr int kInt8SbTileStride = kInt8SbBBytes + kInt8SbDBytes;  // 4,608 B per 16-row tile

// Hot-expert NT=8 tile scheduling: experts with >= 96 rows in a pass use 128-row hot blocks (single-buffered SLM).
inline constexpr int kInt8HotThreshold = 96;
inline constexpr int kInt8HotBlkRows = 128;

// Number of 128-row hot blocks for an expert with `count` rows in a pass.
// Covers [96, 223] with 1 hot block, [224, 351] with 2, etc., leaving rem = max(0, count - nh * 128)
// for regular blocks. Guarantees nh * 96 <= count (total hot blocks <= pass_picks / 96).
inline constexpr int iq_hot_blocks(int count) {
  return count >= kInt8HotThreshold ? (count + (kInt8HotBlkRows - kInt8HotThreshold)) / kInt8HotBlkRows : 0;
}

// Fused SwiGLU -> INT8 + scale record written in-place into each live 32-column BF16 slot of sc.h.
// Each 32-column slot is 32 * 2 = 64 bytes (16 u32 words):
//   words [0..7]  : 32 signed int8 codes (IQ4_XS pair-interleaved when dn_il is true)
//   word  [8]     : fp32 scale bits
//   words [9..15] : zero padding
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

}  // namespace xenithium::kernels::iqk
