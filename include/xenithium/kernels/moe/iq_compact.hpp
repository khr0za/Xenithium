// Device-only down packing for 2304 columns at TP4 or TP8. GGUF, cold
// CPU views and the full host slab retain their original 110-byte blocks.
#pragma once

#include <cstring>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels {

// src starts at dn_byte_offset(card) within a full native down row.
// Keep the first live group index and each original fp16 d. Each group
// then occupies 14 bytes. Write only live groups, in activation order.
inline void iq_pack_down_row(const IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  if (!l.compact_dn) {
    std::memcpy(dst, src, l.dn_row_bytes());
    return;
  }
  const int first = l.h_off(card) / 32;
  dst[0] = static_cast<uint8_t>(first);
  dst[1] = 0;
  for (int b = 0; b < l.dn_nb(); ++b)
    std::memcpy(dst + 2 + 2 * b, src + 110 * b + (l.dn == IqType::q3_k ? 108 : 0), 2);
  auto *p = dst + 2 + 2 * l.dn_nb();
  for (int j = first; j < first + l.inter_c() / 32; ++j, p += 14) {
    const auto *b = src + (j / 8) * 110;
    const int g = j % 8;
    if (l.dn == IqType::iq3_s) {
      std::memcpy(p, b + 2 + 8 * g, 8);
      std::memcpy(p + 8, b + 74 + 4 * g, 4);
      p[12] = b[66 + g];
      p[13] = (b[106 + g / 2] >> (4 * (g & 1))) & 15;
    } else {
      // Transpose eight four-weight groups into one dword of sign
      // masks and two dwords of low bits. Retain both six-bit scales.
      std::memset(p, 0, 12);
      for (int k = 0; k < 32; ++k) {
        p[k % 4] |= ((b[k] >> g) & 1) << (k / 4);
        p[4 + 4 * (k / 16) + k % 4] |= ((b[32 + 32 * (g / 4) + k] >> (2 * (g % 4))) & 3) << (2 * (k / 4 % 4));
      }
      for (int i = 2 * g; i < 2 * g + 2; ++i)
        p[12 + i % 2] = ((b[96 + i % 8] >> (4 * (i / 8))) & 15) | (((b[104 + i % 4] >> (2 * (i / 4))) & 3) << 4);
    }
  }
}

// Reassemble all cards into the same output row. Adjacent cards share
// source blocks. Merge the live bit planes only, even for a partial byte.
inline void iq_unpack_down_row(const IqBlobLayout &l, const uint8_t *src, uint8_t *dst) {
  if (!l.compact_dn) {
    std::memcpy(dst, src, l.dn_row_bytes());
    return;
  }
  auto put = [](uint8_t &out, int value, int shift, int mask) {
    out = static_cast<uint8_t>((out & ~(mask << shift)) | ((value & mask) << shift));
  };
  for (int b = 0; b < l.dn_nb(); ++b)
    std::memcpy(dst + 110 * b + (l.dn == IqType::q3_k ? 108 : 0), src + 2 + 2 * b, 2);
  const auto *p = src + 2 + 2 * l.dn_nb();
  for (int j = src[0]; j < src[0] + l.inter_c() / 32; ++j, p += 14) {
    auto *b = dst + (j / 8) * 110;
    const int g = j % 8;
    if (l.dn == IqType::iq3_s) {
      std::memcpy(b + 2 + 8 * g, p, 8);
      std::memcpy(b + 74 + 4 * g, p + 8, 4);
      b[66 + g] = p[12];
      put(b[106 + g / 2], p[13], 4 * (g & 1), 15);
    } else {
      for (int k = 0; k < 32; ++k) {
        put(b[k], p[k % 4] >> (k / 4), g, 1);
        put(b[32 + 32 * (g / 4) + k], p[4 + 4 * (k / 16) + k % 4] >> (2 * (k / 4 % 4)), 2 * (g % 4), 3);
      }
      for (int i = 2 * g; i < 2 * g + 2; ++i) {
        put(b[96 + i % 8], p[12 + i % 2], 4 * (i / 8), 15);
        put(b[104 + i % 4], p[12 + i % 2] >> 4, 2 * (i / 4), 3);
      }
    }
  }
}
}  // namespace xenithium::kernels
