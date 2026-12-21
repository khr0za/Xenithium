// Device MXFP4. A directory lets every 32-row panel use packed or raw
// E8M0 independently. Neither the GGUF nor the CPU cold view changes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels::mxgpu {

// One panel contains up to four 256-weight tiles per row. The 160
// gate/up blocks split into five panels of 32 blocks. A down row has
// nine or eighteen blocks. Every DPAS work-item stays inside one panel.
inline constexpr int kRows = 32;
inline constexpr uint32_t kRaw = 1u << 31;
struct Entry {
  uint32_t offset;  // from the matrix start, high bit for raw scales
  uint32_t lut;     // four E8M0 bytes, first occurrence first
};
static_assert(sizeof(Entry) == 8);

constexpr int width(int blocks) { return blocks == 160 ? 32 : blocks; }
// The gate and up panels each start at a multiple of four super-blocks.
// A down panel spans the entire card row, including its partial tile.
constexpr uint32_t panel_index(uint32_t row, uint32_t blocks, uint32_t sb) {
  return blocks == 160 ? (row / kRows) * 5 + sb / 4 : row / kRows;
}
constexpr uint32_t panel_block(uint32_t row, uint32_t blocks, uint32_t sb) {
  return (row % kRows) * width(blocks) + (blocks == 160 ? sb % 4 : sb) * 8;
}
constexpr size_t align64(size_t n) { return (n + 63) & ~size_t(63); }
constexpr size_t directory(int rows, int blocks) {
  return align64(size_t(rows / kRows) * (blocks / width(blocks)) * sizeof(Entry));
}
constexpr size_t packed_bytes(int rows, int blocks) {
  return directory(rows, blocks) + size_t(rows) * blocks * 65 / 4;
}

// A layer has one allocation size on every card, including the exchange
// slots. Reserve the largest measured section. Keep native GGUF if its
// size wins, including for entirely raw matrices.
inline void configure(IqBlobLayout &l, size_t gu, size_t dn) {
  if (l.hidden != 5120 || l.inter != 2304 || (l.cards != 4 && l.cards != 8)) return;
  const size_t native_gu = size_t(l.inter_c()) * l.gu_row_bytes();
  const size_t native_dn = size_t(l.hidden) * l.device_dn_row_bytes();
  l.mx_gu = l.gu == IqType::mxfp4 && gu && align64(gu) < native_gu;
  l.mx_dn = l.dn == IqType::mxfp4 && dn && dn < native_dn;
  l.up = align64(l.mx_gu ? gu : native_gu);
  l.down = 2 * l.up;
  l.bytes = l.down + (l.mx_dn ? dn : native_dn);
  l.stride = (l.bytes + 4095) / 4096 * 4096;
}

// Same low-two-bits-first indices as splitmoe::Mxfp4Palette. With a
// fifth value use raw scales, so GPU access never searches exceptions.
inline bool dictionary(const uint8_t *src, size_t stride, int w, uint8_t *lut) {
  int count = 0;
  for (int r = 0; r < kRows; ++r) {
    const uint8_t *row = src + r * stride;
    for (int i = 0; i < w; ++i) {
      const uint8_t e = row[17 * i];
      int j = 0;
      while (j < count && lut[j] != e) ++j;
      if (j == 4) return false;
      if (j == count) lut[count++] = e;
    }
  }
  return true;
}

// The directory is followed by each panel's contiguous E2M1 data and
// its scale stream. The measurements and writes use the same traversal.
inline size_t encode(const uint8_t *src, size_t stride, int rows, int blocks, uint8_t *dst, size_t capacity) {
  if (rows <= 0 || rows % kRows || (blocks != 160 && blocks != 9 && blocks != 18) || stride < size_t(blocks * 17))
    throw std::invalid_argument("invalid MXFP4 panel dimensions");
  size_t pos = directory(rows, blocks);
  const int w = width(blocks), n = kRows * w;
  if (dst) {
    if (capacity < pos) throw std::length_error("short MXFP4 directory");
    std::memset(dst, 0, pos);
  }
  int panel = 0;
  for (int r = 0; r < rows; r += kRows) {
    for (int k = 0; k < blocks; k += w, ++panel) {
      const auto *base = src + size_t(r) * stride + k * 17;
      uint8_t lut[4]{};
      const bool raw = !dictionary(base, stride, w, lut);
      const size_t next = pos + 16 * n + (raw ? n : n / 4);
      if (dst) {
        if (next > capacity || next >= kRaw) throw std::length_error("short MXFP4 panel buffer");
        Entry entry{static_cast<uint32_t>(pos) | (raw ? kRaw : 0u), 0};
        std::memcpy(&entry.lut, lut, 4);
        std::memcpy(dst + panel * sizeof(Entry), &entry, sizeof(entry));
        auto *scales = dst + pos + 16 * n;
        if (!raw) std::memset(scales, 0, n / 4);
        for (int j = 0; j < kRows; ++j) {
          const auto *p = base + j * stride;
          for (int i = 0; i < w; ++i, p += 17) {
            const int b = j * w + i;
            std::memcpy(dst + pos + b * 16, p + 1, 16);
            if (raw) scales[b] = *p;
            else {
              const int code = *p == lut[0] ? 0 : *p == lut[1] ? 1 : *p == lut[2] ? 2 : 3;
              scales[b / 4] |= static_cast<uint8_t>(code << (2 * (b % 4)));
            }
          }
        }
      }
      pos = next;
    }
  }
  if (dst) std::memset(dst + pos, 0, capacity - pos);
  return pos;
}

inline size_t measure(const uint8_t *src, size_t stride, int rows, int blocks) {
  return encode(src, stride, rows, blocks, nullptr, 0);
}

inline void pack(const uint8_t *src, size_t stride, int rows, int blocks, uint8_t *dst, size_t capacity) {
  encode(src, stride, rows, blocks, dst, capacity);
}

// Inverse for hot-to-cold exchange. Write only this card's interval.
inline void unpack(const uint8_t *src, int rows, int blocks, uint8_t *dst, size_t stride) {
  const int w = width(blocks);
  int panel = 0;
  for (int r = 0; r < rows; r += kRows) {
    for (int k = 0; k < blocks; k += w, ++panel) {
      Entry entry;
      std::memcpy(&entry, src + panel * sizeof(Entry), sizeof(entry));
      const auto *codes = src + (entry.offset & ~kRaw);
      const auto *scales = codes + 16 * kRows * w;
      for (int j = 0; j < kRows; ++j) {
        auto *p = dst + size_t(r + j) * stride + 17 * k;
        for (int i = 0; i < w; ++i, p += 17) {
          const int b = j * w + i;
          if (entry.offset & kRaw) *p = scales[b];
          else *p = static_cast<uint8_t>(entry.lut >> (8 * ((scales[b / 4] >> (2 * (b % 4))) & 3)));
          std::memcpy(p + 1, codes + 16 * b, 16);
        }
      }
    }
  }
}

}  // namespace xenithium::kernels::mxgpu
