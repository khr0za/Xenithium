// Xenithium · GGUF expert decoders and shared MoE device dispatch.
// DP4A and prefill decode super-blocks. Grouped decode gathers one DPAS group at a time.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#pragma once

#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels::iqk {

inline constexpr bool stream_iq(IqType type) {
  return type == IqType::iq3_xxs || type == IqType::iq3_s || type == IqType::q3_k || type == IqType::mxfp4;
}

inline constexpr bool iq_paired_type(IqType type) {
  return stream_iq(type) || type == IqType::q4_k || type == IqType::iq4_xs || type == IqType::q6_k;
}

// route_esimd emits input codes only for shapes up to eight rows.
// IQ4_XS always needs the separate interleaved quantizer.
inline constexpr bool iq_route_prequant(int kM, IqType gu) {
  return kM <= 8 && gu != IqType::iq4_xs;
}

// Keep the direct small kernels for their original formats. The paired
// kernel also handles interleaved IQ4_XS and the two Q6_K half scales.
inline constexpr bool iq_paired_shape(int cards, int rows, IqType gu, IqType dn) {
  return (cards == 4 || cards == 8) && rows >= 2 && rows <= 32 && iq_paired_type(gu) && iq_paired_type(dn) &&
         (rows > 8 || gu == IqType::iq4_xs || dn == IqType::iq4_xs || gu == IqType::q6_k || dn == IqType::q6_k);
}

// At most 2 KiB of IQ3 lookup data plus eight rows of split sums or
// three activation tiles. Shared groups use the same allocation.
inline constexpr int kPairedGateSlm = 2048 + 40 * 8 * 16 * 4;
inline constexpr int kPairedDownSlm = 2048 + 8 * 3 * (256 + 8 * 4);

// Check the logical down window before translating it to compact records.
// Standalone lists retain the padded BF16 pitch.
inline bool iq_dp_window_ok(const IqBlobLayout &l, int card) {
  if (card < 0 || card >= l.cards) return false;
  const int width = l.inter_c(), first = l.h_off(card);
  return width % 32 == 0 && first % 32 == 0 && first >= 0 && first <= l.h_pad &&
         l.dn_k() <= iq_h_cols(width) && l.dn_k() == width + l.h_pad;
}

inline constexpr int iq_pad_column(int z, int first, int width) { return z < first ? z : z + width; }

// Only the TP8 and TP4 packed rows have 14-byte K32 records.
inline constexpr bool iq_compact_down(IqType type, uint32_t stride) {
  return (type == IqType::q3_k || type == IqType::iq3_s) && (stride == 132 || stride == 260);
}

// IQ4_XS starts with two little-endian dwords. The first packs d and
// eight high scale pairs. The second packs eight low scale nibbles.
template <typename U32>
inline U32 iq4xs_scale_code(U32 d_hi, U32 lo, int group) {
  return ((lo >> (4 * group)) & 15u) | ((d_hi >> (12 + 2 * group)) & 48u);
}

// Scalar in the host parity check, ESIMD vectors in DecIq1s. One delta per 32 weights.
template <typename U32>
inline U32 iq1s_bias(U32 qh) {
  return 0x79797979u - (qh >> 15u) * 0x02020202u;
}

template <typename U16>
inline U16 iq1s_index(U16 qs, U16 qh, U16 shift) {
  return qs | (((qh >> shift) & uint16_t{7}) << uint16_t{8});
}

// Each byte holds grid + 1 for two weights. Adding the bias stays within a byte
// and flipping the sign bit gives 8 * grid +/- 1 (see DecIq1m).
template <typename U32>
inline void iq1s_unpack(U32 g, U32 bias, U32 &lo, U32 &hi) {
  lo = (((g << 3) & 0x78787878u) + bias) ^ 0x80808080u;
  hi = (((g >> 1) & 0x78787878u) + bias) ^ 0x80808080u;
}

}  // namespace xenithium::kernels::iqk

#if defined(SYCL_LANGUAGE_VERSION)
#include <functional>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

#include "iq_decode_pass.hpp"

#include "xenithium/kernels/moe/moe.hpp"

namespace xenithium::kernels::iqk {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kQK = 256;  // weights of one super-block

// N dwords from a 4-byte aligned address, at most 64 dwords per send.
// Stream marks data with one consumer. Only a whole 256-byte load bypasses
// L2 for it. The shorter parts of a split load share cache lines with each
// other and with the next item, and without L2 DRAM reads such a line twice
// (1.7 to 1.9 times the weight bytes for the 74- to 110-byte blocks).
template <int N, bool Stream = false>
inline simd<uint32_t, N> iq_load(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N >= 3 ? 3 : N >= 2 ? 2 : 1;
  simd<uint32_t, N> v;
  constexpr auto l2 = Stream && P >= 64 ? esimd::cache_hint::uncached : esimd::cache_hint::cached;
  v.template select<P, 1>(0) =
      esimd::block_load<uint32_t, P>(p, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<l2>});
  if constexpr (N > P) v.template select<N - P, 1>(P) = iq_load<N - P, Stream>(p + P);
  return v;
}

// N dwords of several rows, then PAD zeros. The loads write one array in
// place, without iq_load's nested results, which are too large to copy here.
template <int N, int PAD = 0>
inline simd<uint32_t, N + PAD> iq_load_rows(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int REST = N % 64;
  simd<uint32_t, N + PAD> v;
#pragma unroll
  for (int i = 0; i + 64 <= N; i += 64) v.template select<64, 1>(i) = iq_load<64>(p + i);
  if constexpr (REST > 0) v.template select<REST, 1>(N - REST) = iq_load<REST>(p + (N - REST));
  if constexpr (PAD > 0) v.template select<PAD, 1>(N) = 0u;
  return v;
}

// Compact MXFP4 down rows can start on any byte. Keep the aligned fast
// path and supply zeros for missing groups in the last 256-weight tile.
// Never round a memory transaction into the next row (or the next expert).
template <int NB, bool Stream = false>
inline simd<uint32_t, NB * 34> iq_load_mx(const uint8_t *p, uint32_t remaining) SYCL_ESIMD_FUNCTION {
  if (remaining >= NB * 136 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0)
    return iq_load<NB * 34, Stream>(reinterpret_cast<const uint32_t *>(p));
  if constexpr (NB == 1) {
    // A complete block before a TP4/8 tail has room for a dword-aligned
    // 136-byte load after the 1..3 byte prefix. No read before row zero.
    if (remaining >= 139u) {
      const int lead = 4 - static_cast<int>(reinterpret_cast<uintptr_t>(p) & 3u);
      auto head = esimd::gather<uint8_t, 8>(p, simd<uint32_t, 8>(0, 1));
      auto body = iq_load<34, Stream>(reinterpret_cast<const uint32_t *>(p + lead));
      // Literal byte regions avoid an indirect write across three GRFs.
      simd<uint8_t, 144> joined;
      joined.template select<8, 1>(0) = head;
      if (lead == 1) joined.template select<136, 1>(1) = body.template bit_cast_view<uint8_t>();
      else if (lead == 2) joined.template select<136, 1>(2) = body.template bit_cast_view<uint8_t>();
      else joined.template select<136, 1>(3) = body.template bit_cast_view<uint8_t>();
      simd<uint8_t, 136> bytes = joined.template select<136, 1>(0);
      return bytes.template bit_cast_view<uint32_t>();
    }
  }
  simd<uint8_t, NB * 136> raw(0);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int off = b * 136;
    if (remaining >= (b + 1) * 136u) {
#pragma unroll
      for (int j = 0; j < 128; j += 32)
        raw.template select<32, 1>(off + j) = esimd::gather<uint8_t, 32>(p + off + j, simd<uint32_t, 32>(0, 1));
      raw.template select<8, 1>(off + 128) = esimd::gather<uint8_t, 8>(p + off + 128, simd<uint32_t, 8>(0, 1));
    } else if (b == NB - 1) {  // only the last tile can be short
#pragma unroll
      for (int g = 0; g < 7; ++g) {
        const int at = off + g * 17;
        if (at + 17u <= remaining) {
          raw[at] = p[at];
          raw.template select<16, 1>(at + 1) = esimd::gather<uint8_t, 16>(p + at + 1, simd<uint32_t, 16>(0, 1));
        }
      }
    }
  }
  return raw.template bit_cast_view<uint32_t>();
}

// Native tiles hold a pointer to the first super-block. For MX panels
// retain the matrix base and logical row until the block is known.
struct IqTile {
  const uint8_t *p;
  uint32_t row;
  bool packed;

  IqTile block(int b, int bytes) const SYCL_ESIMD_FUNCTION {
    return {packed ? p : p + b * bytes, row, packed};
  }
};

template <typename DEC>
inline IqTile iq_tile(const uint8_t *base, int row, uint32_t stride, int sb, bool packed) SYCL_ESIMD_FUNCTION {
  if constexpr (DEC::kType == IqType::mxfp4)
    if (packed) return {base, static_cast<uint32_t>(row), true};
  return {base + static_cast<size_t>(row) * stride + sb * DEC::BX, 0, false};
}

// A DPAS item spans 16 aligned rows. All lanes use the same four-byte
// dictionary. DP4A consumes a single row and up to eight scale bytes.
struct MxPanel {
  const uint8_t *codes;
  const uint8_t *scales;
  uint32_t lut, first, width;
  bool raw;

  MxPanel block(int b) const SYCL_ESIMD_FUNCTION { return {codes, scales, lut, first + 8u * b, width, raw}; }
};

inline MxPanel mx_panel(IqTile tile, uint32_t stride, uint32_t sb) SYCL_ESIMD_FUNCTION {
  const uint32_t blocks = stride / 17, w = mxgpu::width(blocks);
  const auto *dir = reinterpret_cast<const uint32_t *>(tile.p) + 2 * mxgpu::panel_index(tile.row, blocks, sb);
  const uint32_t off = dir[0];
  const uint8_t *codes = tile.p + (off & ~mxgpu::kRaw);
  return {codes, codes + 16 * mxgpu::kRows * w, dir[1], mxgpu::panel_block(tile.row, blocks, sb), w,
          (off & mxgpu::kRaw) != 0};
}

// One 32-bit dictionary per panel, shared by the eight DP4A groups
// or by the sixteen rows in a DPAS column. Drop indices before E2M1.
template <int N>
inline simd<uint32_t, N> mx_scales(const MxPanel &panel, simd<uint32_t, N> index) SYCL_ESIMD_FUNCTION {
  if (panel.raw) return esimd::gather<uint8_t, N>(panel.scales, index);
  const simd<uint32_t, N> byte = esimd::gather<uint8_t, N>(panel.scales, index >> 2);
  const auto code = (byte >> ((index & 3u) * 2u)) & 3u;
  return (simd<uint32_t, N>(panel.lut) >> (code * 8u)) & 255u;
}

template <int N>
inline simd<float, N> mx_half_scales(simd<uint32_t, N> e) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, N> bits = (e - 1u) << 23;
  bits.merge(0x00200000u, e == 0u);
  bits.merge(0x00400000u, e == 1u);
  return bits.template bit_cast_view<float>().read();
}

// The low 4-bit code of every byte as its signed MXFP4 value (twice the E2M1
// weight, DecMxfp4::values), 64 weights per SIMD16 step. Codes 0 to 3 stay,
// 4 to 7 become 4, 6, 8, 12, bit 3 negates and -0 gives 0. The high nibbles
// are ignored and no carry crosses a byte. A table lookup (iselect) instead
// costs one register-indirect read per weight.
template <int N>
inline simd<uint32_t, N> mx_code_values(simd<uint32_t, N> x) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, N> mag = x & 0x07070707u;
  const simd<uint32_t, N> big = (x >> 2) & 0x01010101u;
  const simd<uint32_t, N> add = mag & (big | (big << 1));
  const simd<uint32_t, N> v = mag + add + ((add & (add >> 1)) << 1);
  const simd<uint32_t, N> neg = x & 0x08080808u;
  const simd<uint32_t, N> mask = (neg << 1) - (neg >> 3);  // 15 in each negative byte
  return (v + 0x80808080u - ((v & mask) << 1)) ^ 0x80808080u;
}

template <bool GateUp, bool Stream = false>
inline void mx_panel_load(const MxPanel &panel, uint32_t left, simd<uint32_t, 32> &codes,
                          simd<uint32_t, 8> &scales) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 8> lane(0, 1);
  auto index = lane + panel.first;
  if constexpr (!GateUp) index.merge(panel.first, lane >= left);
  scales = mx_scales<8>(panel, index);
  if constexpr (!GateUp) scales.merge(0u, lane >= left);
  const auto *p = reinterpret_cast<const uint32_t *>(panel.codes) + 4 * panel.first;
  if (left >= 8) codes = iq_load<32, Stream>(p);
  else {
    // The final TP8 and TP4 tiles contain exactly one and two groups.
    codes = 0u;
    if (left == 2) codes.template select<8, 1>(0) = iq_load<8>(p);
    else codes.template select<4, 1>(0) = iq_load<4>(p);
  }
}

// Gate/up rows contain whole, dword-aligned 136-byte blocks. Keep the
// down projection's unaligned loads and partial tiles out of that kernel.
template <bool GateUp = false>
inline simd<uint32_t, 34> iq_load_mx_tile(IqTile tile, int r, uint32_t stride, int sb) SYCL_ESIMD_FUNCTION {
  if (!tile.packed) {
    const auto *row = tile.p + static_cast<size_t>(r) * stride;
    if constexpr (GateUp) return iq_load<34>(reinterpret_cast<const uint32_t *>(row));
    else return iq_load_mx<1>(row, stride - sb * 136);
  }
  tile.row += r;
  simd<uint32_t, 32> codes;
  simd<uint32_t, 8> scales;
  mx_panel_load<GateUp>(mx_panel(tile, stride, sb), GateUp ? 8u : stride / 17 - sb * 8, codes, scales);
  simd<uint8_t, 136> raw;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    raw[17 * g] = static_cast<uint8_t>(scales[g]);
    raw.template select<16, 1>(17 * g + 1) = codes.template bit_cast_view<uint8_t>().template select<16, 1>(16 * g);
  }
  return raw.template bit_cast_view<uint32_t>();
}

// Q3_K and IQ3_S native rows are multiples of 110 bytes. The compact
// strides cannot alias them. Keep K, padding and the reduction tree native.
template <typename DEC>
inline bool iq_compact_down(uint32_t stride) SYCL_ESIMD_FUNCTION {
  return iq_compact_down(DEC::kType, stride);
}

// Expand only the super-blocks this item consumes. Padded activation lanes
// remain zero. The final gather includes the preceding halfword, never the
// next group, so the last group in the last row is safe.
template <typename DEC, int NB, int NW>
inline simd<uint32_t, NW> iq_load_3bit(const uint8_t *row, uint32_t stride, int sb, int offset) SYCL_ESIMD_FUNCTION {
  simd<uint8_t, NW * 4> raw(0);
  const int first = row[0], groups = stride == 132 ? 9 : 18, header = stride == 132 ? 6 : 8;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int base = offset + b * 110;
    const int d = base + (DEC::kType == IqType::q3_k ? 108 : 0);
    raw[d] = row[2 + 2 * (sb + b)];
    raw[d + 1] = row[3 + 2 * (sb + b)];
    simd<uint32_t, 8> hm(0), q0(0), q1(0);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int j = (sb + b) * 8 + g - first;
      if (j < 0 || j >= groups) continue;
      const auto *p = row + header + 14 * j;
      simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), simd<uint32_t, 8>(0, 2));
      auto bytes = data.template bit_cast_view<uint8_t>();
      if constexpr (DEC::kType == IqType::iq3_s) {
        raw.template select<8, 1>(base + 2 + 8 * g) = bytes.template select<8, 1>(2);
        raw.template select<4, 1>(base + 74 + 4 * g) = bytes.template select<4, 1>(10);
        raw[base + 66 + g] = bytes[14];
        const int at = base + 106 + g / 2;
        raw[at] = static_cast<uint8_t>(raw[at]) | (static_cast<uint8_t>(bytes[15]) << (4 * (g & 1)));
      } else {
        simd<uint16_t, 6> words = data.template select<6, 1>(1);
        auto planes = words.template bit_cast_view<uint32_t>();
        const simd<uint32_t, 8> lane(0, 1);
        const simd<uint32_t, 8> mask(static_cast<uint32_t>(planes[0]));
        hm |= ((mask >> lane) & 0x01010101u) << g;
        simd<uint32_t, 8> lo;
        lo.template select<4, 1>(0) = static_cast<uint32_t>(planes[1]);
        lo.template select<4, 1>(4) = static_cast<uint32_t>(planes[2]);
        auto codes = ((lo >> ((lane & 3u) * 2u)) & 0x03030303u) << (2 * (g % 4));
        if (g < 4) q0 |= codes;
        else q1 |= codes;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int i = g * 2 + t, low = base + 96 + i % 8, high = base + 104 + i % 4;
          const uint8_t scale = bytes[14 + t];
          raw[low] = static_cast<uint8_t>(raw[low]) | ((scale & 15) << (4 * (i / 8)));
          raw[high] = static_cast<uint8_t>(raw[high]) | ((scale >> 4) << (2 * (i / 4)));
        }
      }
    }
    if constexpr (DEC::kType == IqType::q3_k) {
      raw.template select<32, 1>(base) = hm.template bit_cast_view<uint8_t>();
      raw.template select<32, 1>(base + 32) = q0.template bit_cast_view<uint8_t>();
      raw.template select<32, 1>(base + 64) = q1.template bit_cast_view<uint8_t>();
    }
  }
  return raw.template bit_cast_view<uint32_t>();
}

template <typename DEC, int NB, int NW>
inline simd<uint32_t, NW> iq_load_down(const uint8_t *bp, uint32_t stride, int sb, int offset) SYCL_ESIMD_FUNCTION {
  if constexpr (DEC::kType == IqType::q3_k || DEC::kType == IqType::iq3_s) {
    if (iq_compact_down<DEC>(stride)) return iq_load_3bit<DEC, NB, NW>(bp - sb * 110, stride, sb, offset);
  }
  return iq_load<NW>(reinterpret_cast<const uint32_t *>(bp - offset));
}

template <int G, int W>
inline simd<float, G *W / 2> half_max(simd<float, G * W> v) SYCL_ESIMD_FUNCTION {
  auto v2 = v.template bit_cast_view<float, G, W>();
  const simd<float, G * W / 2> a = v2.template select<G, 1, W / 2, 1>(0, 0);
  const simd<float, G * W / 2> b = v2.template select<G, 1, W / 2, 1>(0, W / 2);
  return esimd::max<float>(a, b);
}
template <int G, int W>
inline simd<float, G *W / 2> half_sum(simd<float, G * W> v) SYCL_ESIMD_FUNCTION {
  auto v2 = v.template bit_cast_view<float, G, W>();
  const simd<float, G * W / 2> a = v2.template select<G, 1, W / 2, 1>(0, 0);
  const simd<float, G * W / 2> b = v2.template select<G, 1, W / 2, 1>(0, W / 2);
  return a + b;
}

// G groups of 32 values (bf16 values in fp32) -> int8 per 32-group (q, 4 per dword) and the group scales d (v = d q).
// IL: each 32-group in pair order (v0, v16, v1, v17, ...), the order of IQ4_XS's pair table.
// The one rule of every quantiser (iq_quant, gate_up's fused h record): the same expressions, so the same bits.
template <int G, bool IL>
inline void iq_quant_v(simd<float, G * 32> v, simd<int32_t, G * 8> &q, simd<float, G> &d) SYCL_ESIMD_FUNCTION {
  constexpr int N = G * 32;
  const simd<float, G> amax = half_max<G, 2>(half_max<G, 4>(half_max<G, 8>(half_max<G, 16>(half_max<G, 32>(esimd::abs(v))))));
  d = amax * (1.f / 127.f);
  simd<float, G> id = 127.f / amax;
  id.merge(0.f, amax == 0.f);
  simd<float, N> r = esimd::rnde<float, N>(v * id.template replicate_vs_w_hs<G, 1, 32, 0>(0));
  if constexpr (IL) {
    simd<float, N> p;
    auto s2 = r.template bit_cast_view<float, G, 32>();
    auto d2 = p.template bit_cast_view<float, G, 32>();
    d2.template select<G, 1, 16, 2>(0, 0) = s2.template select<G, 1, 16, 1>(0, 0);
    d2.template select<G, 1, 16, 2>(0, 1) = s2.template select<G, 1, 16, 1>(0, 16);
    r = p;
  }
  simd<int8_t, N> q8 = r;
  q = q8.template bit_cast_view<int32_t>();
}
// NB x 256 bf16 values at src.
template <int NB, bool IL>
inline void iq_quant(const bf16 *src, simd<int32_t, NB * 64> &q, simd<float, NB * 8> &d) SYCL_ESIMD_FUNCTION {
  constexpr int N = NB * kQK;
  simd<float, N> v;
#pragma unroll
  for (int i = 0; i < N / 128; ++i) v.template select<128, 1>(128 * i) = simd<float, 128>(esimd::block_load<bf16, 128>(src + 128 * i));
  iq_quant_v<NB * 8, IL>(v, q, d);
}

// One independent 256-weight block, with the same 32-value scales and
// rounding in the standalone and shared gate/up launches.
template <bool IL>
inline void quant_x_block(const bf16 *x, uint8_t *dst, int H, int r, int sb) SYCL_ESIMD_FUNCTION {
  const int col = sb * kQK;
  esimd::simd<int32_t, 64> codes;
  esimd::simd<float, 8> scales;
  iq_quant<1, IL>(x + static_cast<size_t>(r) * H + col, codes, scales);
  uint8_t *rp = dst + static_cast<size_t>(r) * (H + H / 8);
  esimd::block_store<uint32_t, 64>(reinterpret_cast<uint32_t *>(rp + col), codes.template bit_cast_view<uint32_t>().read());
  esimd::block_store<uint32_t, 8>(reinterpret_cast<uint32_t *>(rp + H + sb * 32), scales.template bit_cast_view<uint32_t>().read());
}

// Quantize only live 32-column groups in a compact activation row.
inline void iq_quant_mx(const bf16 *src, int remaining, simd<int32_t, 64> &q, simd<float, 8> &d) SYCL_ESIMD_FUNCTION {
  if (remaining >= kQK) {
    iq_quant<1, false>(src, q, d);
    return;
  }
  q = 0;
  d = 0.f;
#pragma unroll
  for (int g = 0; g < 7; ++g) {
    if (g * 32 < remaining) {
      simd<int32_t, 8> qg;
      simd<float, 1> dg;
      iq_quant_v<1, false>(simd<float, 32>(esimd::block_load<bf16, 32>(src + g * 32)), qg, dg);
      q.template select<8, 1>(g * 8) = qg;
      d[g] = dg[0];
    }
  }
}

// ---- decoders: one super-block -> 64 dwords of signed int8 weights + scales ------------------------------------------
// LK (lookup): 1 = global 32-bit gathers, 2 = global 64-bit gathers, 3 = the table in SLM at byte 0 (32-bit gathers),
// 4 = the table in SLM, 64-bit gathers (64-bit tables only), 5 = the table in registers (IqCtx tg, indexed register
// reads; iq2_xxs, iq3_xxs and iq3_s only: 2 KB, 1 KB and 2 KB).
// SG (signs): 1 = 16-entry register table, 2 = multiply / mask arithmetic.

struct IqCtx {
  simd<uint32_t, 16> m16;  // m16[n] = 0xFF in byte k where bit k of n is set (the signs of 4 values)
  simd<uint16_t, 256> t4;  // IQ4_XS: t4[byte] = kv[byte & 15] | kv[byte >> 4] << 8
  simd<uint32_t, 512> tg;  // LK 5: the grid table (iq_reg_table)
};
template <bool IQ4>
inline IqCtx iq_ctx() SYCL_ESIMD_FUNCTION {
  IqCtx c;
  simd<uint32_t, 16> n(0, 1);
  c.m16 = ((n & 1u) * 0xFFu) | (((n >> 1) & 1u) * 0xFF00u) | (((n >> 2) & 1u) * 0xFF0000u) | (((n >> 3) & 1u) * 0xFF000000u);
  if constexpr (IQ4) {
    simd<uint16_t, 16> lo;
#pragma unroll
    for (int i = 0; i < 16; ++i) lo[i] = static_cast<uint8_t>(iq::kvalues_iq4nl[i]);
#pragma unroll
    for (int h = 0; h < 16; ++h) c.t4.template select<16, 1>(16 * h) = lo | static_cast<uint16_t>(static_cast<uint8_t>(iq::kvalues_iq4nl[h]) << 8);
  }
  return c;
}

// The signs of 8 values per byte of sb (bit j = value j) onto 64 dwords of magnitudes.
template <int SG>
inline simd<int32_t, 64> iq_signs(simd<uint32_t, 64> g, simd<uint16_t, 32> sb, IqCtx &c) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> t;  // the sign nibble of each dword of 4 values
  t.template select<32, 2>(0) = sb & static_cast<uint16_t>(0xF);
  t.template select<32, 2>(1) = sb >> static_cast<uint16_t>(4);
  simd<uint32_t, 64> w;
  if constexpr (SG == 1) {
    simd<uint32_t, 64> m;
#pragma unroll
    for (int q = 0; q < 4; ++q) m.template select<16, 1>(16 * q) = c.m16.iselect(simd<uint16_t, 16>(t.template select<16, 1>(16 * q)));
    w = (g ^ m) + (m & 0x01010101u);
  } else {
    // bit k of the nibble -> bit 8 k (the four shifted copies do not overlap, so no carry)
    const simd<uint32_t, 64> b = (simd<uint32_t, 64>(t) * 0x00204081u) & 0x01010101u;
    w = (g ^ (b * 0xFFu)) + b;
  }
  return w.template bit_cast_view<int32_t>();
}

// N dwords from a table of 32-bit words, by index (N lanes).
template <int LK, int N>
inline simd<uint32_t, N> iq_lookup32(simd<uint16_t, N> idx, const uint32_t *tab) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, N> g;
#pragma unroll
  for (int q = 0; q < N / 16; ++q) {
    const simd<uint32_t, 16> offs = simd<uint32_t, 16>(idx.template select<16, 1>(16 * q)) * 4u;
    if constexpr (LK == 3) g.template select<16, 1>(16 * q) = esimd::slm_gather<uint32_t, 16>(offs);
    else g.template select<16, 1>(16 * q) = esimd::gather<uint32_t, 16>(tab, offs);
  }
  return g;
}
// 64 dwords from a table of 64-bit entries, by index (32 lanes): dwords 2i, 2i + 1 = entry idx[i].
template <int LK>
inline simd<uint32_t, 64> iq_lookup64(simd<uint16_t, 32> idx, const uint64_t *tab) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 64> g;
  if constexpr (LK == 2) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const simd<uint32_t, 16> offs = simd<uint32_t, 16>(idx.template select<16, 1>(16 * q)) * 8u;
      g.template bit_cast_view<uint64_t>().template select<16, 1>(16 * q) = esimd::gather<uint64_t, 16>(tab, offs);
    }
  } else if constexpr (LK == 4) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const simd<uint32_t, 16> offs = simd<uint32_t, 16>(idx.template select<16, 1>(16 * q)) * 8u;
      g.template bit_cast_view<uint64_t>().template select<16, 1>(16 * q) = esimd::slm_gather<uint64_t, 16>(offs);
    }
  } else {
    simd<uint16_t, 64> i2 = idx.template replicate_vs_w_hs<32, 1, 2, 0>(0);
    i2 = (i2 << static_cast<uint16_t>(1)) | (simd<uint16_t, 64>(0, 1) & static_cast<uint16_t>(1));
    g = iq_lookup32<LK>(i2, reinterpret_cast<const uint32_t *>(tab));
  }
  return g;
}

// 64 dwords from the register table tg by index (4 indexed reads of 16).
inline simd<uint32_t, 64> iq_reg_lookup32(simd<uint16_t, 64> idx, IqCtx &c) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 64> g;
#pragma unroll
  for (int q = 0; q < 4; ++q) g.template select<16, 1>(16 * q) = c.tg.iselect(simd<uint16_t, 16>(idx.template select<16, 1>(16 * q)));
  return g;
}
// 64 dwords from the register table tg of 64-bit entries (dwords 2i, 2i + 1 = entry idx[i]).
inline simd<uint32_t, 64> iq_reg_lookup64(simd<uint16_t, 32> idx, IqCtx &c) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> i2 = idx.template replicate_vs_w_hs<32, 1, 2, 0>(0);
  i2 = (i2 << static_cast<uint16_t>(1)) | (simd<uint16_t, 64>(0, 1) & static_cast<uint16_t>(1));
  return iq_reg_lookup32(i2, c);
}

// IQ2_XXS: d, then per 32 values 4 grid index bytes and a dword aux (4 x 7-bit sign index, 4-bit scale).
struct DecIq2xxs {
  static constexpr IqType kType = IqType::iq2_xxs;
  static constexpr int BX = 66, NS = 8, kTableBytes = 256 * 8;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint32_t *>(iq::iq2xxs_grid); }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    // 16-bit words of group ib: o / 2 + 1 + 4 ib + (0, 1) = grid bytes, + (2, 3) = aux
    const simd<uint32_t, 8> glo = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 1));
    const simd<uint32_t, 8> ghi = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 2));
    const simd<uint32_t, 8> alo = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 3));
    const simd<uint32_t, 8> ahi = simd<uint16_t, 8>(x16.template select<8, 4>(o / 2 + 4));
    simd<uint32_t, 8> gw = glo | (ghi << 16);
    simd<uint32_t, 8> aux = alo | (ahi << 16);
    const simd<uint32_t, 32> l4 = simd<uint32_t, 32>(0, 1) & 3u;
    const simd<uint32_t, 32> gwb = gw.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint16_t, 32> idx = (gwb >> (l4 * 8u)) & 255u;
    // sign index 4 ib + l = bits 7l..7l+6 of aux[ib]; bit 7 = parity (ksigns_iq2xs)
    const simd<uint32_t, 32> auxb = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> s7 = (auxb >> (l4 * 7u)) & 127u;
    const simd<uint16_t, 32> sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    sc = (simd<float, 8>(aux >> 28u) + 0.5f) * (0.25f * d);
    if constexpr (LK == 5) w = iq_signs<SG>(iq_reg_lookup64(idx, c), sb, c);
    else w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2xxs_grid), sb, c);
  }
};

// IQ2_XS: d, qs[32] u16 (9-bit grid index, 7-bit sign index), scales[8] (4 bits per 16 values).
struct DecIq2xs {
  static constexpr IqType kType = IqType::iq2_xs;
  static constexpr int BX = 74, NS = 16, kTableBytes = 512 * 8;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint32_t *>(iq::iq2xs_grid); }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    static_assert(LK != 5, "iq2_xs: the 4 KB table does not fit tg");
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const simd<uint16_t, 32> qv = x16.template select<32, 1>(o / 2 + 1);
    const simd<uint16_t, 32> idx = qv & static_cast<uint16_t>(511);
    const simd<uint32_t, 32> s7 = simd<uint32_t, 32>(qv >> static_cast<uint16_t>(9));
    const simd<uint16_t, 32> sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    const simd<uint32_t, 8> ls = simd<uint8_t, 8>(x8.template select<8, 1>(o + 66));
    sc.template select<8, 2>(0) = (simd<float, 8>(ls & 15u) + 0.5f) * (0.25f * d);
    sc.template select<8, 2>(1) = (simd<float, 8>(ls >> 4u) + 0.5f) * (0.25f * d);
    w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2xs_grid), sb, c);
  }
};

// IQ2_S: d, qs[32] grid index low bits, signs[32], qh[8] (2 high index bits each), scales[8] (4 bits per 16 values).
struct DecIq2s {
  static constexpr IqType kType = IqType::iq2_s;
  static constexpr int BX = 82, NS = 16, kTableBytes = 1024 * 8;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint32_t *>(iq::iq2s_grid); }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    simd<uint16_t, 32> idx = simd<uint8_t, 32>(x8.template select<32, 1>(o + 2));
    // index 4 ib + l gets bits 2l, 2l + 1 of qh[ib] as bits 8, 9
    simd<uint16_t, 8> qh = simd<uint8_t, 8>(x8.template select<8, 1>(o + 66));
    const simd<uint16_t, 32> qhb = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint16_t, 32> sh = (simd<uint16_t, 32>(0, 1) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(1);
    idx |= ((qhb >> sh) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(8);
    const simd<uint16_t, 32> sb = simd<uint8_t, 32>(x8.template select<32, 1>(o + 34));
    const simd<uint32_t, 8> ls = simd<uint8_t, 8>(x8.template select<8, 1>(o + 74));
    sc.template select<8, 2>(0) = (simd<float, 8>(ls & 15u) + 0.5f) * (0.25f * d);
    sc.template select<8, 2>(1) = (simd<float, 8>(ls >> 4u) + 0.5f) * (0.25f * d);
    w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2s_grid), sb, c);
  }
};

// Use the same explicit FMA in streamed DP4A and grouped DPAS.
template <int N>
inline simd<float, N> iq_mad(simd<float, N> dot, simd<float, N> scale, simd<float, N> acc) SYCL_ESIMD_FUNCTION {
  return simd<float, N>(__builtin_elementwise_fma(dot.data(), scale.data(), acc.data()));
}

// Finish the IQ3_S weight scale before multiplying by the activation scale.
// Otherwise a singleton tile can form (d * dy) * (2 * ls + 1), changing
// FP32 rounding. For finite FP16 d and a four-bit ls, both 2*d and the
// result (at most 16 significant bits) are exact in FP32.
template <int N>
inline simd<float, N> iq3s_scale(simd<float, N> ls, simd<float, N> d) SYCL_ESIMD_FUNCTION {
  return iq_mad<N>(ls, d + d, d);
}

// IQ3_XXS uses (2*ls + 1) * d/4. Finish the weight scale in one
// exact FP32 FMA before multiplying by the K32 activation scale.
template <int N>
inline simd<float, N> iq3xxs_scale(simd<float, N> ls, simd<float, N> d) SYCL_ESIMD_FUNCTION {
  return iq3s_scale<N>(ls, d * 0.25f);
}

// IQ3_XXS: d, qs[64] grid indices (4 values each), then per 32 values a dword aux (4 x 7-bit sign index, 4-bit scale).
struct DecIq3xxs {
  static constexpr IqType kType = IqType::iq3_xxs;
  static constexpr int BX = 98, NS = 8, kTableBytes = 256 * 4;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return iq::iq3xxs_grid; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const simd<uint16_t, 64> idx = simd<uint8_t, 64>(x8.template select<64, 1>(o + 2));
    const simd<uint32_t, 8> alo = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 33));
    const simd<uint32_t, 8> ahi = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 34));
    simd<uint32_t, 8> aux = alo | (ahi << 16);
    const simd<uint32_t, 32> auxb = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> sh = (simd<uint32_t, 32>(0, 1) & 3u) * 7u;
    const simd<uint32_t, 32> s7 = (auxb >> sh) & 127u;
    const simd<uint16_t, 32> sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    sc = iq3xxs_scale<8>(simd<float, 8>(aux >> 28u), simd<float, 8>(d));
    if constexpr (LK == 5) w = iq_signs<SG>(iq_reg_lookup32(idx, c), sb, c);
    else w = iq_signs<SG>(iq_lookup32<LK == 2 ? 1 : LK>(idx, iq::iq3xxs_grid), sb, c);
  }
};

// IQ4_XS: d, scales_h (2 bits per 32 values), scales_l[4] (4 bits per 32 values), qs[128] (two 4-bit codes per byte:
// value j and value j + 16 of a 32-group). One lookup of the pair table per byte gives both values: the weights come
// in pair order, the activations are put in the same order (iq_quant IL).
struct DecIq4xs {
  static constexpr IqType kType = IqType::iq4_xs;
  static constexpr int BX = 136, NS = 8, kTableBytes = 0;
  static constexpr bool kIL = true;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const uint32_t sh = static_cast<uint16_t>(x16[o / 2 + 1]);
    simd<uint32_t, 4> sl4 = simd<uint8_t, 4>(x8.template select<4, 1>(o + 4));
    const simd<uint32_t, 8> slb = sl4.template replicate_vs_w_hs<4, 1, 2, 0>(0);
    const simd<uint32_t, 8> ib(0, 1);
    const simd<uint32_t, 8> ls = ((slb >> ((ib & 1u) * 4u)) & 15u) | (((simd<uint32_t, 8>(sh) >> (ib * 2u)) & 3u) << 4);
    sc = (simd<float, 8>(ls) - 32.f) * d;
    simd<uint16_t, 128> pr;
#pragma unroll
    for (int q = 0; q < 8; ++q) pr.template select<16, 1>(16 * q) = c.t4.iselect(simd<uint16_t, 16>(x8.template select<16, 1>(o + 8 + 16 * q)));
    w = pr.template bit_cast_view<int32_t>();
  }
};

// Keep the two header words per output row across all live K32 groups.
struct Iq4xsHeader {
  simd<uint32_t, 8> d_hi, lo;
  simd<float, 8> d;
};

inline Iq4xsHeader iq4xs_header(IqTile w, uint32_t stride, size_t off) SYCL_ESIMD_FUNCTION {
  const auto *p = reinterpret_cast<const uint32_t *>(w.p + off);
  const simd<uint32_t, 8> offsets(0, stride);
  const auto d_hi = esimd::gather<uint32_t, 8>(p, offsets);
  const auto lo = esimd::gather<uint32_t, 8>(p + 1, offsets);
  simd<uint16_t, 8> bits = d_hi;
  const simd<float, 8> d = bits.template bit_cast_view<sycl::half>().read();
  return {d_hi, lo, d};
}

// Match iq_quant_v<..., true> pair order. Read only the 16 packed bytes
// for this K32 group. The nibble table occupies half a Xe2 GRF.
template <typename Chunk>
inline Chunk iq4xs_chunk(IqTile w, uint32_t stride, size_t off, int group, const Iq4xsHeader &h) SYCL_ESIMD_FUNCTION {
  const auto code = iq4xs_scale_code(h.d_hi, h.lo, group);
  const simd<float, 8> scale = (simd<float, 8>(code) - 32.f) * h.d;
  simd<int16_t, 16> lut;
#pragma unroll
  for (int i = 0; i < 16; ++i) lut[i] = iq::kvalues_iq4nl[i];
  simd<int8_t, 256> codes;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const auto *p = w.p + static_cast<size_t>(r) * stride + off + iq::kIq4xsQs + 16 * group;
    auto words = iq_load<4>(reinterpret_cast<const uint32_t *>(p));
    const simd<uint16_t, 16> q = simd<uint8_t, 16>(words.template bit_cast_view<uint8_t>());
    codes.template select<16, 2>(r * 32) = lut.iselect(simd<uint16_t, 16>(q & 15u));
    codes.template select<16, 2>(r * 32 + 1) = lut.iselect(simd<uint16_t, 16>(q >> 4));
  }
  return {codes, scale, simd<float, 8>(0.f)};
}

// IQ3_S: d, qs[64] grid index bits 0..7 (4 values each), qh[8] (bit g % 8 of qh[g / 8] = bit 8 of index g), signs[32]
// (bit j of byte i = value 8 i + j), scales[4] (4 bits per 32 values). The grid has 512 entries of 32 bits: LK 2 and 4
// (64-bit gathers) read it as LK 1 and 3.
struct DecIq3s {
  static constexpr IqType kType = IqType::iq3_s;
  static constexpr int BX = 110, NS = 8, kTableBytes = 512 * 4;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return iq::iq3s_grid; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    simd<uint16_t, 64> idx = simd<uint8_t, 64>(x8.template select<64, 1>(o + 2));
    simd<uint16_t, 8> qh = simd<uint8_t, 8>(x8.template select<8, 1>(o + 66));
    const simd<uint16_t, 64> qhb = qh.template replicate_vs_w_hs<8, 1, 8, 0>(0);
    const simd<uint16_t, 64> sh = simd<uint16_t, 64>(0, 1) & static_cast<uint16_t>(7);
    idx |= ((qhb >> sh) & static_cast<uint16_t>(1)) << static_cast<uint16_t>(8);
    const simd<uint16_t, 32> sb = simd<uint8_t, 32>(x8.template select<32, 1>(o + 74));
    simd<uint32_t, 4> s4 = simd<uint8_t, 4>(x8.template select<4, 1>(o + 106));
    const simd<uint32_t, 8> slb = s4.template replicate_vs_w_hs<4, 1, 2, 0>(0);
    const simd<uint32_t, 8> ls = (slb >> ((simd<uint32_t, 8>(0, 1) & 1u) * 4u)) & 15u;
    sc = iq3s_scale<8>(simd<float, 8>(ls), simd<float, 8>(d));
    if constexpr (LK == 5) w = iq_signs<SG>(iq_reg_lookup32(idx, c), sb, c);
    else w = iq_signs<SG>(iq_lookup32<LK >= 3 ? 3 : 1>(idx, iq::iq3s_grid), sb, c);
  }
};

// Q3_K: hmask[32], qs[64], scales[12], fp16 d. Each mask bit selects
// 0..3 instead of -4..-1. Each 16-weight half has its own signed scale.
struct DecQ3k {
  static constexpr IqType kType = IqType::q3_k;
  static constexpr int BX = 110, NS = 16, kTableBytes = 0;
  static constexpr int kQs = 32, kScales = 96, kD = 108;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }

  // Set i of four scales uses nibble i/2 of the low bytes and pair i of the high bytes.
  template <int N>
  static simd<uint32_t, N> scale_bits(simd<uint32_t, N> lo, simd<uint32_t, N> hi, int i) SYCL_ESIMD_FUNCTION {
    return ((lo >> (4 * (i / 2))) & 0x0f0f0f0fu) | (((hi >> (2 * i)) & 0x03030303u) << 4);
  }
  template <int N>
  static simd<uint32_t, N> unpack(simd<uint32_t, N> hm, simd<uint32_t, N> qs, int g) SYCL_ESIMD_FUNCTION {
    const auto code = ((qs >> (2 * (g & 3))) & 0x03030303u) | (((hm >> g) & 0x01010101u) << 2);
    // Subtract four in each byte without borrowing from its neighbor.
    return (code + 0x7c7c7c7cu) ^ 0x80808080u;
  }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[(o + kD) / 2])));
    const simd<uint32_t, 4> hi = simd<uint8_t, 4>(x8.template select<4, 1>(o + kScales + 8));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const simd<uint32_t, 4> lo = simd<uint8_t, 4>(x8.template select<4, 1>(o + kScales + 4 * (i & 1)));
      sc.template select<4, 1>(4 * i) = (simd<float, 4>(scale_bits(lo, hi, i)) - 32.f) * d;
    }
    simd<uint8_t, 32> mask = x8.template select<32, 1>(o);
    const simd<uint32_t, 8> hm = mask.template bit_cast_view<uint32_t>();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      simd<uint8_t, 32> bytes = x8.template select<32, 1>(o + kQs + 32 * n);
      const simd<uint32_t, 8> qs = bytes.template bit_cast_view<uint32_t>();
#pragma unroll
      for (int j = 0; j < 4; j += 2) {  // groups g and g + 1 in one SIMD16 step (unpack with a shift per half)
        const int g = 4 * n + j;
        const simd<uint32_t, 16> at = (simd<uint32_t, 16>(0, 1) >> 3) + static_cast<uint32_t>(j);
        const simd<uint32_t, 16> low = (qs.template replicate_w<2, 8>(0) >> (at * 2u)) & 0x03030303u;
        const simd<uint32_t, 16> top = (hm.template replicate_w<2, 8>(0) >> (at + static_cast<uint32_t>(4 * n))) & 0x01010101u;
        simd<uint32_t, 16> codes = ((low | (top << 2)) + 0x7c7c7c7cu) ^ 0x80808080u;
        w.template select<16, 1>(g * 8) = codes.template bit_cast_view<int32_t>();
      }
    }
  }
};

// Q6_K: ql[128] (bits 0..3 of the 6-bit codes), qh[64] (bits 4..5), scales[16] (int8, one per 16 values), d at byte 208.
// Half n (128 values): values l, 32 + l = the low nibbles of ql[64 n + l], ql[64 n + 32 + l] with bits 0-1, 2-3 of
// qh[32 n + l]; values 64 + l, 96 + l = the high nibbles with bits 4-5, 6-7. Weight = code - 32. No table (one form).
struct DecQ6k {
  static constexpr IqType kType = IqType::q6_k;
  static constexpr int BX = 210, NS = 16, kTableBytes = 0;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2 + 104])));
    simd<uint8_t, 16> su = x8.template select<16, 1>(o + 192);
    sc = simd<float, 16>(simd<int8_t, 16>(su.template bit_cast_view<int8_t>())) * d;
    simd<uint16_t, 256> v;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const simd<uint16_t, 64> ql = simd<uint8_t, 64>(x8.template select<64, 1>(o + 64 * n));
      const simd<uint16_t, 32> qh = simd<uint8_t, 32>(x8.template select<32, 1>(o + 128 + 32 * n));
      simd<uint16_t, 64> hb;
      hb.template select<32, 1>(0) = qh & static_cast<uint16_t>(3);
      hb.template select<32, 1>(32) = (qh >> static_cast<uint16_t>(2)) & static_cast<uint16_t>(3);
      v.template select<64, 1>(128 * n) = ((ql & static_cast<uint16_t>(15)) | (hb << static_cast<uint16_t>(4))) - static_cast<uint16_t>(32);
      hb.template select<32, 1>(0) = (qh >> static_cast<uint16_t>(4)) & static_cast<uint16_t>(3);
      hb.template select<32, 1>(32) = qh >> static_cast<uint16_t>(6);
      v.template select<64, 1>(128 * n + 64) = ((ql >> static_cast<uint16_t>(4)) | (hb << static_cast<uint16_t>(4))) - static_cast<uint16_t>(32);
    }
    simd<uint8_t, 256> q8 = v;  // the low byte: the signed 6-bit weight
    w = q8.template bit_cast_view<int32_t>();
  }
};

// Q4_K: d, dmin, scales[12] (a 6-bit scale and a 6-bit min per 32 values: iq_tile.hpp), qs[128]. 64-chunk j: values l =
// the low nibbles of qs[32 j + l], values 32 + l = the high nibbles. Weight = d sc q - dmin m with the code q = 0..15:
// weights() gives the codes and the scales d sc, mins() gives dmin m. A 32-group's dot is then
// scale x (codes . a) - min x sum(a): the launch that uses this decoder subtracts the min part (moe_iq.cpp, kIqMin).
// No table (one form).
struct DecQ4k {
  static constexpr IqType kType = IqType::q4_k;
  static constexpr int BX = 144, NS = 8, kTableBytes = 0;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }
  // The 6-bit scale and min of each 32-group (llama.cpp's get_scale_min_k4).
  template <typename V8>
  static void fields(V8 x8, int o, simd<uint32_t, 8> &sc, simd<uint32_t, 8> &mn) SYCL_ESIMD_FUNCTION {
    const simd<uint32_t, 4> a = simd<uint8_t, 4>(x8.template select<4, 1>(o + iq::kQ4kScales));
    const simd<uint32_t, 4> b = simd<uint8_t, 4>(x8.template select<4, 1>(o + iq::kQ4kScales + 4));
    const simd<uint32_t, 4> c = simd<uint8_t, 4>(x8.template select<4, 1>(o + iq::kQ4kScales + 8));
    sc.template select<4, 1>(0) = a & 63u;
    sc.template select<4, 1>(4) = (c & 15u) | ((a >> 6u) << 4u);
    mn.template select<4, 1>(0) = b & 63u;
    mn.template select<4, 1>(4) = (c >> 4u) | ((b >> 6u) << 4u);
  }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    simd<uint32_t, 8> s, m;
    fields(x8, o, s, m);
    sc = simd<float, 8>(s) * d;
    simd<uint16_t, 256> v;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const simd<uint16_t, 32> qs = simd<uint8_t, 32>(x8.template select<32, 1>(o + iq::kQ4kQs + 32 * j));
      v.template select<32, 1>(64 * j) = qs & static_cast<uint16_t>(15);
      v.template select<32, 1>(64 * j + 32) = qs >> static_cast<uint16_t>(4);
    }
    simd<uint8_t, 256> q8 = v;
    w = q8.template bit_cast_view<int32_t>();
  }
  template <typename V8, typename V16>
  static simd<float, 8> mins(V8 x8, V16 x16, int o) SYCL_ESIMD_FUNCTION {
    const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2 + 1])));
    simd<uint32_t, 8> s, m;
    fields(x8, o, s, m);
    return simd<float, 8>(m) * dmin;
  }
};

// IQ1_M: qs[32] (grid index bits 0-7 of each 8 values), qh[16] (a nibble per 8 values: index bits 8-10, bit 3 =
// delta sign), scales[8] as 4 u16 (3 bits per 16 values; the top nibbles of the 4 u16 = fp16 d). No sign bits.
// w = dl (grid + delta), grid in {-1, 0, 1}, delta +-1/8, dl = d (2 s + 1): the decoder gives the integer 8 (grid + delta)
// (8 grid +- 1, one of -9, -7, -1, 1, 7, 9) and the scale dl / 8, so the dot products stay exact. iq1s_grid_gpu holds
// grid + 1 as nibbles: values 0-3 in the low nibbles, 4-7 in the high nibbles. Per byte: 8 nibble + (0x79 or 0x77),
// then ^ 0x80 = 8 nibble - 7 or - 9 as int8, and no carry crosses a byte (8 nibble <= 16). LK: 1 (2 = 1), 3 (4 = 3).
struct DecIq1m {
  static constexpr IqType kType = IqType::iq1_m;
  static constexpr int BX = 56, NS = 16, kTableBytes = 2048 * 4;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return iq::iq1s_grid_gpu; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    static_assert(LK != 5, "iq1_m: the 8 KB table does not fit tg");
    const simd<uint32_t, 4> s4 = simd<uint16_t, 4>(x16.template select<4, 1>(o / 2 + iq::kIq1mScales / 2));
    const uint32_t du = (s4[0] >> 12) | ((s4[1] >> 8) & 0xF0u) | ((s4[2] >> 4) & 0xF00u) | (s4[3] & 0xF000u);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(du)));
    // scale of 16-group k: bits 3 (k % 4) of u16 k / 4
    const simd<uint32_t, 16> s16 = s4.template replicate_vs_w_hs<4, 1, 4, 0>(0);
    const simd<uint32_t, 16> ls = (s16 >> ((simd<uint32_t, 16>(0, 1) & 3u) * 3u)) & 7u;
    sc = (simd<float, 16>(ls) * 2.f + 1.f) * (0.125f * d);
    // 8-group i: index = qs[i] | (nibble & 7) << 8, nibble = qh[i / 2] >> 4 (i % 2)
    const simd<uint16_t, 32> qs = simd<uint8_t, 32>(x8.template select<32, 1>(o + iq::kIq1mQs));
    const simd<uint16_t, 16> qh = simd<uint8_t, 16>(x8.template select<16, 1>(o + iq::kIq1mQh));
    const simd<uint16_t, 32> qhb = qh.template replicate_vs_w_hs<16, 1, 2, 0>(0);
    const simd<uint16_t, 32> nib = (qhb >> ((simd<uint16_t, 32>(0, 1) & static_cast<uint16_t>(1)) << static_cast<uint16_t>(2))) & static_cast<uint16_t>(15);
    const simd<uint16_t, 32> idx = qs | ((nib & static_cast<uint16_t>(7)) << static_cast<uint16_t>(8));
    const simd<uint32_t, 32> g = iq_lookup32<LK == 3 || LK == 4 ? 3 : 1>(idx, iq::iq1s_grid_gpu);
    const simd<uint32_t, 32> c7 = 0x79797979u - simd<uint32_t, 32>(nib >> static_cast<uint16_t>(3)) * 0x02020202u;
    simd<uint32_t, 64> v;
    v.template select<32, 2>(0) = ((g << 3) & 0x78787878u) + c7;
    v.template select<32, 2>(1) = ((g >> 1) & 0x78787878u) + c7;
    v ^= 0x80808080u;
    w = v.template bit_cast_view<int32_t>();
  }
};

// IQ1_S, 50 bytes: d[2] | qs[32] | qh[8] (u16). Each 32-group ib = 0..7 has qh[ib]: bits 12..14 = 3-bit scale s,
// bit 15 = delta sign (-0.125f if set else +0.125f), bits 3 l .. 3 l + 2 = high 3 bits of the 11-bit iq1s_grid index.
struct DecIq1s {
  static constexpr IqType kType = IqType::iq1_s;
  static constexpr int BX = 50, NS = 8, kTableBytes = 2048 * 4;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return iq::iq1s_grid_gpu; }
  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16 x16, int o, IqCtx &c, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    static_assert(LK != 5, "iq1_s: the 8 KB table does not fit tg");
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2 + iq::kIq1sD / 2])));
    const simd<uint16_t, 8> qh = x16.template select<8, 1>(o / 2 + iq::kIq1sQh / 2);
    const simd<uint32_t, 8> ls = (simd<uint32_t, 8>(qh) >> 12u) & 7u;
    sc = (simd<float, 8>(ls) * 2.f + 1.f) * (0.125f * d);
    const simd<uint16_t, 32> qs = simd<uint8_t, 32>(x8.template select<32, 1>(o + iq::kIq1sQs));
    const simd<uint16_t, 32> qh32 = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint16_t, 32> sh = (simd<uint16_t, 32>(0, 1) & static_cast<uint16_t>(3)) * static_cast<uint16_t>(3);
    const simd<uint16_t, 32> idx = iq1s_index(qs, qh32, sh);
    const simd<uint32_t, 32> g = iq_lookup32<LK == 3 || LK == 4 ? 3 : 1>(idx, iq::iq1s_grid_gpu);
    const simd<uint32_t, 8> bias = iq1s_bias(simd<uint32_t, 8>(qh));
    const simd<uint32_t, 32> c7 = bias.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    simd<uint32_t, 32> lo, hi;
    iq1s_unpack(g, c7, lo, hi);
    simd<uint32_t, 64> v;
    v.template select<32, 2>(0) = lo;
    v.template select<32, 2>(1) = hi;
    w = v.template bit_cast_view<int32_t>();
  }
};

// Keep the two projections and all device launch forms on one type map.
struct DecMxfp4Device;

template <typename Launch>
sycl::event iq_dispatch(IqType type, Launch launch) {
  switch (type) {
    case IqType::iq1_s: return launch.template operator()<DecIq1s>();
    case IqType::iq1_m: return launch.template operator()<DecIq1m>();
    case IqType::iq2_xxs: return launch.template operator()<DecIq2xxs>();
    case IqType::iq2_xs: return launch.template operator()<DecIq2xs>();
    case IqType::iq2_s: return launch.template operator()<DecIq2s>();
    case IqType::iq3_xxs: return launch.template operator()<DecIq3xxs>();
    case IqType::iq3_s: return launch.template operator()<DecIq3s>();
    case IqType::iq4_xs: return launch.template operator()<DecIq4xs>();
    case IqType::q3_k: return launch.template operator()<DecQ3k>();
    case IqType::q4_k: return launch.template operator()<DecQ4k>();
    case IqType::q6_k: return launch.template operator()<DecQ6k>();
    case IqType::mxfp4: return launch.template operator()<DecMxfp4Device>();
    default: throw std::invalid_argument("moe_iq: unsupported expert type");
  }
}

// IQ3 grids fit beside the activation tile in SLM on either projection.
// Keep IQ2's 64-bit global lookups and IQ1's gate-only SLM staging.
template <typename DEC, bool GU>
inline constexpr int iq_lookup_mode() {
  constexpr auto t = DEC::kType;
  if constexpr (t == IqType::iq2_xxs || t == IqType::iq2_xs || t == IqType::iq2_s) return 2;
  if constexpr (t == IqType::iq3_xxs || t == IqType::iq3_s) return 3;
  return GU && DEC::kTableBytes ? 3 : 1;
}

// The grouped 9- to 64-row kernels also keep the IQ2 grids of gate/up in SLM
// (2, 4 and 8 KB). A lookup reads 16 random entries. From global memory that
// is up to 16 cache lines of L1 for 128 bytes, and it limits the gate at one
// row per expert: IQ3_XXS reads 1.2 to 1.5 times the bytes in less time.
template <typename DEC, bool GU>
inline constexpr int iq_grouped_lookup_mode() {
  constexpr int mode = iq_lookup_mode<DEC, GU>();
  return GU && mode == 2 ? 4 : mode;
}

// The directory entry of a packed tile, read once for all of its groups.
// The blocks of one tile always share a panel. Native tiles have none.
template <typename DEC>
inline MxPanel iq_tile_panel(IqTile tile, uint32_t stride, int sb) SYCL_ESIMD_FUNCTION {
  if constexpr (DEC::kType == IqType::mxfp4)
    if (tile.packed) return mx_panel(tile, stride, static_cast<uint32_t>(sb));
  return {};
}

// Request every cache line of a 16-column tile together. The groups are
// read in tree order, so the tile would else wait for DRAM at each new
// line. No request leaves the rows of the tile.
template <typename DEC, int NB>
inline void iq_tile_prefetch(IqTile tile, const MxPanel &panel, uint32_t stride) SYCL_ESIMD_FUNCTION {
  constexpr auto hints = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>};
  const uint8_t *p = tile.p;
  uint32_t pitch = stride, bytes = NB * DEC::BX;
  if (bytes > stride) bytes = stride;
  if constexpr (DEC::kType == IqType::mxfp4) {
    if (tile.packed) {
      p = panel.codes + static_cast<size_t>(panel.first) * 16;
      pitch = panel.width * 16;
      bytes = (panel.width < NB * 8u ? panel.width : NB * 8u) * 16;
    }
  }
  const simd<uint32_t, 16> offsets(0, pitch);
#pragma nounroll
  for (uint32_t off = 0; off < bytes; off += 64) esimd::prefetch<uint8_t, 16>(p + off, offsets, hints);
  esimd::prefetch<uint8_t, 16>(p + (bytes - 1), offsets, hints);
}

// Gather the same group from 16 output columns. Even 32-bit fields can be
// only halfword-aligned when the super-block stride is 2 mod 4.
struct DpasColumns {
  const uint8_t *base;
  simd<uint32_t, 16> offsets;
  uint32_t stride;

  simd<uint32_t, 16> byte(int pos) const SYCL_ESIMD_FUNCTION {
    return esimd::gather<uint8_t, 16>(base + pos, offsets);
  }
  simd<uint32_t, 16> word(int pos) const SYCL_ESIMD_FUNCTION {
    return esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(base + pos), offsets);
  }
  simd<uint32_t, 16> dword(int pos) const SYCL_ESIMD_FUNCTION {
    return word(pos) | (word(pos + 2) << 16);
  }

  // N dwords per column in one message (two for nine). Dword k of all
  // columns is at 16 k, which is also the VNNI order of the B operand.
  template <int N>
  simd<uint32_t, 16 * N> aligned(const uint8_t *p) const SYCL_ESIMD_FUNCTION {
    if constexpr (N == 9) {
      simd<uint32_t, 144> v;
      v.template select<128, 1>(0) = aligned<8>(p);
      v.template select<16, 1>(128) = aligned<1>(p + 32);
      return v;
    } else {
      return esimd::gather<uint32_t, 16 * N, N>(reinterpret_cast<const uint32_t *>(p), offsets);
    }
  }
  // The same for a field at any even position. A dword-aligned stride
  // gives all columns one offset, 0 or 2. At 2, load the N + 1 dwords
  // around the field and move the halfwords. A field that ends its row
  // is at 0, so no load leaves the row.
  template <int N>
  simd<uint32_t, 16 * N> dwords(int pos) const SYCL_ESIMD_FUNCTION {
    if (stride & 3u) {
      // Native TP4 rows of three blocks alternate between both offsets.
      simd<uint32_t, 16 * N> v;
#pragma unroll
      for (int k = 0; k < N; ++k) v.template select<16, 1>(16 * k) = dword(pos + 4 * k);
      return v;
    }
    const uint8_t *p = base + pos;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) return aligned<N>(p);
    simd<uint32_t, 16 * (N + 1)> raw = aligned<N + 1>(p - 2);
    simd<uint32_t, 16 * N> v;
    auto in = raw.template bit_cast_view<uint16_t>();
    auto out = v.template bit_cast_view<uint16_t>();
    out.template select<16 * N, 2>(0) = in.template select<16 * N, 2>(1).read();
    out.template select<16 * N, 2>(1) = in.template select<16 * N, 2>(32).read();
    return v;
  }
  // One 14-byte compact record per column, zero-extended to 16 bytes.
  // The last record of a row starts at offset 2 and ends the row.
  simd<uint32_t, 64> record(int pos) const SYCL_ESIMD_FUNCTION {
    const uint8_t *p = base + pos;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
      simd<uint32_t, 64> v = aligned<4>(p);
      const simd<uint32_t, 16> tail = v.template select<16, 1>(48);
      v.template select<16, 1>(48) = tail & 0xffffu;
      return v;
    }
    simd<uint32_t, 64> raw = aligned<4>(p - 2);
    simd<uint32_t, 64> v(0u);
    auto in = raw.template bit_cast_view<uint16_t>();
    auto out = v.template bit_cast_view<uint16_t>();
    out.template select<64, 2>(0) = in.template select<64, 2>(1).read();
    out.template select<48, 2>(1) = in.template select<48, 2>(32).read();
    return v;
  }
  simd<float, 16> scale(int pos) const SYCL_ESIMD_FUNCTION {
    simd<uint16_t, 16> bits = word(pos);
    return bits.template bit_cast_view<sycl::half>().read();
  }
};

inline simd<uint32_t, 16> iq_sign_byte(simd<uint32_t, 16> s7) SYCL_ESIMD_FUNCTION {
  return s7 | ((esimd::cbit(s7) & 1u) << 7);
}

// Decode one K=32 group directly into the eight VNNI dwords per column.
// extra is the second half's scale for NS=16, or the minimum for Q4_K.
// panel.first is the first group of this block in each packed row.
template <typename DEC, int LK, int SG>
inline simd<int8_t, 512> iq_dpas_b(const DpasColumns &col, int g, int compact, int sb, const MxPanel &panel, bool packed, IqCtx &ctx,
                                   simd<float, 16> &sc, simd<float, 16> &extra) SYCL_ESIMD_FUNCTION {
  constexpr IqType t = DEC::kType;
  simd<uint32_t, 128> bv;
  if constexpr (t == IqType::iq1_s || t == IqType::iq1_m) {
    constexpr bool m = t == IqType::iq1_m;
    const auto qs = col.dword((m ? iq::kIq1mQs : iq::kIq1sQs) + 4 * g);
    const auto qh = col.word((m ? iq::kIq1mQh : iq::kIq1sQh) + 2 * g);
    if constexpr (m) {
      constexpr int p = iq::kIq1mScales;
      simd<uint16_t, 16> bits = (col.word(p) >> 12) | ((col.word(p + 2) >> 8) & 0xf0u) |
                                ((col.word(p + 4) >> 4) & 0xf00u) | (col.word(p + 6) & 0xf000u);
      const simd<float, 16> d = bits.template bit_cast_view<sycl::half>().read();
      const auto ls = col.word(p + 2 * (g / 2)) >> (6 * (g & 1));
      sc = (simd<float, 16>(ls & 7u) * 2.f + 1.f) * (0.125f * d);
      extra = (simd<float, 16>((ls >> 3) & 7u) * 2.f + 1.f) * (0.125f * d);
    } else {
      sc = (simd<float, 16>((qh >> 12) & 7u) * 2.f + 1.f) * (0.125f * col.scale(iq::kIq1sD));
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const simd<uint16_t, 16> low = (qs >> (8 * l)) & 255u;
      const auto idx = iq1s_index(low, simd<uint16_t, 16>(qh), simd<uint16_t, 16>((m ? 4 : 3) * l));
      simd<uint32_t, 16> sign = qh;
      if constexpr (m) sign = ((qh >> (4 * l + 3)) & 1u) << 15;
      const auto bias = iq1s_bias(sign);
      simd<uint32_t, 16> lo, hi;
      iq1s_unpack(iq_lookup32<LK>(idx, iq::iq1s_grid_gpu), bias, lo, hi);
      bv.template select<16, 1>(iq_dpas_index(0, 2 * l)) = lo;
      bv.template select<16, 1>(iq_dpas_index(0, 2 * l + 1)) = hi;
    }
  } else if constexpr (t == IqType::iq2_xxs || t == IqType::iq2_xs || t == IqType::iq2_s) {
    simd<uint32_t, 16> qs, aux, qh;
    simd<uint32_t, 32> pair;
    const auto d = 0.25f * col.scale(0);
    if constexpr (t == IqType::iq2_xxs) {
      pair = col.dwords<2>(iq::kIq2xxsQs + 8 * g);
      qs = pair.template select<16, 1>(0);
      aux = pair.template select<16, 1>(16);
      sc = (simd<float, 16>(aux >> 28) + 0.5f) * d;
    } else {
      const auto ls = col.byte((t == IqType::iq2_s ? iq::kIq2sScales : iq::kIq2xsScales) + g);
      sc = (simd<float, 16>(ls & 15u) + 0.5f) * d;
      extra = (simd<float, 16>(ls >> 4) + 0.5f) * d;
      if constexpr (t == IqType::iq2_s) {
        qs = col.dwords<1>(iq::kIq2sQs + 4 * g);
        aux = col.dwords<1>(iq::kIq2sSigns + 4 * g);
        qh = col.byte(iq::kIq2sQh + g);
      } else {
        pair = col.dwords<2>(iq::kIq2xsQs + 8 * g);
      }
    }
#pragma unroll
    for (int l = 0; l < 4; l += 2) {
      simd<uint16_t, 32> idx, signs;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = l + j;
        if constexpr (t == IqType::iq2_xs) {
          const simd<uint32_t, 16> code = (pair.template select<16, 1>(16 * (k / 2)).read() >> (16 * (k % 2))) & 0xffffu;
          idx.template select<16, 1>(16 * j) = code & 511u;
          signs.template select<16, 1>(16 * j) = iq_sign_byte(code >> 9);
        } else if constexpr (t == IqType::iq2_s) {
          idx.template select<16, 1>(16 * j) = ((qs >> (8 * k)) & 255u) | (((qh >> (2 * k)) & 3u) << 8);
          signs.template select<16, 1>(16 * j) = (aux >> (8 * k)) & 255u;
        } else {
          idx.template select<16, 1>(16 * j) = (qs >> (8 * k)) & 255u;
          signs.template select<16, 1>(16 * j) = iq_sign_byte((aux >> (7 * k)) & 127u);
        }
      }
      const auto grid = iq_lookup64<LK>(idx, reinterpret_cast<const uint64_t *>(DEC::table32()));
      auto w = iq_signs<SG>(grid, signs, ctx);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        bv.template select<16, 1>(iq_dpas_index(0, 2 * l + j)) = w.template select<16, 2>((j / 2) * 32 + j % 2);
    }
  } else if constexpr (t == IqType::iq3_xxs || t == IqType::iq3_s) {
    constexpr bool xxs = t == IqType::iq3_xxs;
    simd<uint32_t, 32> index;  // eight index bytes per column
    simd<uint32_t, 16> aux, qh;
    if constexpr (xxs) {
      index = col.dwords<2>(iq::kIq3xxsQs + 8 * g);
      aux = col.dwords<1>(iq::kIq3xxsSs + 4 * g);
      sc = iq3xxs_scale<16>(simd<float, 16>(aux >> 28), col.scale(0));
    } else {
      simd<uint32_t, 16> ls;
      if (compact) {
        auto rec = col.record(compact);
        index = rec.template select<32, 1>(0);
        aux = rec.template select<16, 1>(32);
        const simd<uint32_t, 16> tail = rec.template select<16, 1>(48);
        qh = tail & 255u;
        ls = tail >> 8;
      } else {
        index = col.dwords<2>(iq::kIq3sQs + 8 * g);
        aux = col.dwords<1>(iq::kIq3sSigns + 4 * g);
        qh = col.byte(iq::kIq3sQh + g);
        ls = (col.byte(iq::kIq3sScales + g / 2) >> (4 * (g & 1))) & 15u;
      }
      sc = iq3s_scale<16>(simd<float, 16>(ls), col.scale(compact ? 2 + 2 * sb : 0));
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const simd<uint32_t, 16> qs = index.template select<16, 1>(16 * (l / 2)).read() >> (16 * (l % 2));
      const auto signs = xxs ? iq_sign_byte((aux >> (7 * l)) & 127u) : (aux >> (8 * l)) & 255u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = 2 * l + j;
        simd<uint16_t, 16> idx = (qs >> (8 * j)) & 255u;
        if constexpr (!xxs) idx |= simd<uint16_t, 16>(((qh >> k) & 1u) << 8);
        const auto grid = iq_lookup32<LK>(idx, DEC::table32());
        const auto bits = (((signs >> (4 * j)) & 15u) * 0x00204081u) & 0x01010101u;
        bv.template select<16, 1>(iq_dpas_index(0, k)) = (grid ^ (bits * 255u)) + bits;
      }
    }
  } else if constexpr (t == IqType::iq4_xs) {
    const auto lo = (col.byte(iq::kIq4xsScalesL + g / 2) >> (4 * (g & 1))) & 15u;
    const auto hi = (col.word(iq::kIq4xsScalesH) >> (2 * g)) & 3u;
    sc = (simd<float, 16>(lo | (hi << 4)) - 32.f) * col.scale(0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const auto q = col.word(iq::kIq4xsQs + 16 * g + 2 * k);
      const simd<uint32_t, 16> a = ctx.t4.iselect(simd<uint16_t, 16>(q & 255u));
      const simd<uint32_t, 16> b = ctx.t4.iselect(simd<uint16_t, 16>(q >> 8));
      bv.template select<16, 1>(iq_dpas_index(0, k)) = a | (b << 16);
    }
  } else if constexpr (t == IqType::q3_k) {
    if (compact) {
      auto rec = col.record(compact);
      const simd<uint32_t, 16> ls = rec.template select<16, 1>(48);
      const auto d = col.scale(2 + 2 * sb);
      sc = (simd<float, 16>(ls & 63u) - 32.f) * d;
      extra = (simd<float, 16>(ls >> 8) - 32.f) * d;
      const simd<uint32_t, 16> hm = rec.template select<16, 1>(0);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const simd<uint32_t, 16> qs = rec.template select<16, 1>(16 * (1 + k / 4));
        bv.template select<16, 1>(iq_dpas_index(0, k)) = DecQ3k::unpack(hm, qs, k);
      }
      return bv.template bit_cast_view<int8_t>();
    }
    const auto lo = col.word(DecQ3k::kScales + 2 * (g & 3));
    const auto hi = col.word(DecQ3k::kScales + 8 + 2 * (g & 1));
    const auto ls = DecQ3k::scale_bits(lo, hi, g / 2);
    const auto d = col.scale(DecQ3k::kD);
    sc = (simd<float, 16>(ls & 63u) - 32.f) * d;
    extra = (simd<float, 16>(ls >> 8) - 32.f) * d;
    // DecQ3k::unpack on all eight dwords. Keep only the mask bits in bv
    // before the low planes load, so one raw plane is live at a time.
    static_assert(iq_dpas_index(0, 1) == 16);
    bv = ((col.dwords<8>(0) >> g) & 0x01010101u) << 2;
    bv |= (col.dwords<8>(DecQ3k::kQs + 32 * (g / 4)) >> (2 * (g & 3))) & 0x03030303u;
    bv = (bv + 0x7c7c7c7cu) ^ 0x80808080u;
  } else if constexpr (t == IqType::q4_k) {
    const int pos = iq::kQ4kScales + (g & 3);
    auto s = col.byte(pos), m = col.byte(pos + 4);
    if (g >= 4) {
      const auto high = col.byte(pos + 8);
      s = (high & 15u) | ((s >> 6) << 4);
      m = (high >> 4) | ((m >> 6) << 4);
    }
    sc = simd<float, 16>(s & 63u) * col.scale(iq::kQ4kD);
    extra = simd<float, 16>(m & 63u) * col.scale(iq::kQ4kDmin);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const auto q = col.dword(iq::kQ4kQs + 32 * (g / 2) + 4 * k);
      bv.template select<16, 1>(iq_dpas_index(0, k)) = (q >> (4 * (g & 1))) & 0x0f0f0f0fu;
    }
  } else if constexpr (t == IqType::q6_k) {
    auto ls = col.word(iq::kQ6kScales + 2 * g);
    const auto d = col.scale(iq::kQ6kD);
    sc = simd<float, 16>(simd<int8_t, 16>(ls)) * d;
    extra = simd<float, 16>(simd<int8_t, 16>(ls >> 8)) * d;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const auto lo = col.dword(iq::kQ6kQl + 64 * (g / 4) + 32 * (g & 1) + 4 * k);
      const auto hi = col.dword(iq::kQ6kQh + 32 * (g / 4) + 4 * k);
      const auto code = ((lo >> (2 * (g & 2))) & 0x0f0f0f0fu) | (((hi >> (2 * (g & 3))) & 0x03030303u) << 4);
      // Bias by 128 - 32 before flipping each sign bit. No carry crosses a byte.
      bv.template select<16, 1>(iq_dpas_index(0, k)) = (code + 0x60606060u) ^ 0x80808080u;
    }
  } else {
    static_assert(t == IqType::mxfp4);
    simd<uint32_t, 16> e;
    simd<uint32_t, 64> codes(0u);
    if (packed) {
      // Both raw-scale and dictionary panels store codes on dword
      // boundaries. Native 17-byte GGUF blocks still need byte gathers.
      const uint32_t first = panel.first + g;
      e = mx_scales<16>(panel, simd<uint32_t, 16>(first, panel.width));
      codes = esimd::gather<uint32_t, 64, 4>(reinterpret_cast<const uint32_t *>(panel.codes + static_cast<size_t>(first) * 16),
                                             simd<uint32_t, 16>(0, panel.width * 16));
    } else {
      e = col.byte(17 * g);
    }
    sc = mx_half_scales(e);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      simd<uint32_t, 16> word = codes.template select<16, 1>(16 * k);
      if (!packed) {
#pragma unroll
        for (int j = 0; j < 4; ++j) word |= col.byte(17 * g + 1 + 4 * k + j) << (8 * j);
      }
      bv.template select<16, 1>(iq_dpas_index(0, k)) = mx_code_values<16>(word);
      bv.template select<16, 1>(iq_dpas_index(0, k + 4)) = mx_code_values<16>(word >> 4);
    }
  }
  return bv.template bit_cast_view<int8_t>();
}

template <typename DEC>
constexpr bool kStreamIq = stream_iq(DEC::kType);

// A single row left in a multi-row IQ3 pass must use the same DPAS
// specialization as a pair. iq_next_rows64 repeats the last input and
// the stores check the live count. A singleton expert still uses DP4A.
template <typename DEC>
constexpr int kDpasTailRows = DEC::kType == IqType::iq3_s || DEC::kType == IqType::iq3_xxs ? 2 : 1;

// A literal -0 lets the compiler fold fma(x, y, -0) to x*y and
// contract either half into the pair sum. Use the kernel's runtime
// zero to round the combined scale, then the product, in both layouts.
inline simd<float, 16> iq_q3_product(simd<float, 16> dot, simd<float, 16> sc, simd<float, 16> dy, float zero) SYCL_ESIMD_FUNCTION {
  const simd<float, 16> neg_zero(-zero);
  return iq_mad<16>(dot, iq_mad<16>(sc, dy, neg_zero), neg_zero);
}

// Q3_K has two independently rounded 16-weight products per group.
// Keep acc + (lo + hi) in that order even when DPAS produces separate
// vectors for the halves. A literal one lets the backend turn these
// FMAs back into three reassociable operands. The kernel supplies +0.
template <int N>
inline simd<float, N> iq_q3_accumulate(simd<float, N> acc, simd<float, N> lo, simd<float, N> hi, float zero) SYCL_ESIMD_FUNCTION {
  const simd<float, N> one(1.f + zero);
  const auto pair = iq_mad<N>(lo, one, hi);
  return iq_mad<N>(pair, one, acc);
}

// Q4_K applies the dot first and the minimum correction second.
// Keep the scale product rounded before the dot FMA for every tile width.
template <int N>
inline simd<float, N> iq_q4_dot(simd<float, N> dot, simd<float, N> sc, simd<float, N> dy,
                                simd<float, N> acc, float zero) SYCL_ESIMD_FUNCTION {
  return iq_mad<N>(dot, iq_mad<N>(sc, dy, simd<float, N>(-zero)), acc);
}

// acc [MR][R][8] (per 32-group partial sums) += block b of weight row r against the pass's MR activation rows.
template <typename DEC, int NB, int R, int MR>
inline void iq_dot(const simd<int32_t, 64> &w, const simd<float, DEC::NS> &sc, simd<int32_t, MR * NB * 64> &aq,
                   simd<float, MR * NB * 8> &ad, int r, int b, float zero, simd<float, MR * R * 8> &acc) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const simd<int32_t, 64> a = aq.template select<64, 1>((m * NB + b) * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), w, a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    simd<float, 8> dy = ad.template select<8, 1>((m * NB + b) * 8);
    auto dst = acc.template select<8, 1>((m * R + r) * 8);
    if constexpr (DEC::NS == 16) {
      const simd<float, 16> d = dy.template replicate_vs_w_hs<8, 1, 2, 0>(0);
      if constexpr (DEC::kType == IqType::q3_k) {
        auto t = iq_q3_product(simd<float, 16>(p4), sc, d, zero);
        dst = iq_q3_accumulate<8>(dst.read(), t.template select<8, 2>(0).read(), t.template select<8, 2>(1).read(), zero);
      } else {
        simd<float, 16> t = simd<float, 16>(p4) * (sc * d);
        dst += t.template select<8, 2>(0) + t.template select<8, 2>(1);
      }
    } else {
      const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
      if constexpr (kStreamIq<DEC>) dst = iq_mad<8>(simd<float, 8>(p8), sc * dy, dst.read());
      else if constexpr (DEC::kType == IqType::q4_k) dst = iq_q4_dot<8>(simd<float, 8>(p8), sc, dy, dst.read(), zero);
      else dst += simd<float, 8>(p8) * (sc * dy);
    }
  }
}

// Compact down stores a 14-byte record per live group. Decode it in
// place instead of rebuilding the GGUF bit planes and extracting them
// again. Missing groups match a zero-filled payload with the original
// block scale. The two leading bytes in the gather are always in-row.
template <typename DEC, int LK, int SG>
inline void iq_compact_weights(const uint8_t *row, uint32_t stride, int sb, IqCtx &ctx,
                                simd<int32_t, 64> &w, simd<float, DEC::NS> &sc) SYCL_ESIMD_FUNCTION {
  constexpr bool q3 = DEC::kType == IqType::q3_k;
  static_assert(q3 || DEC::kType == IqType::iq3_s);
  const int first = row[0], groups = stride == 132 ? 9 : 18, header = stride == 132 ? 6 : 8;
  const float d = static_cast<float>(sycl::bit_cast<sycl::half>(reinterpret_cast<const uint16_t *>(row)[1 + sb]));
  simd<uint16_t, 64> idx(0);
  simd<uint16_t, 32> signs(0);
  simd<uint16_t, DEC::NS> ls(0);
  if constexpr (q3) w = sycl::bit_cast<int32_t>(0xfcfcfcfcu);  // Four signed -4 codes.
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int j = sb * 8 + g - first;
    if (j < 0 || j >= groups) continue;
    const auto *p = row + header + 14 * j;
    simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), simd<uint32_t, 8>(0, 2));
    auto bytes = data.template bit_cast_view<uint8_t>();
    if constexpr (q3) {
      simd<uint16_t, 6> fields = data.template select<6, 1>(1);
      auto planes = fields.template bit_cast_view<uint32_t>();
      const simd<uint32_t, 8> lane(0, 1), mask(static_cast<uint32_t>(planes[0]));
      simd<uint32_t, 8> lo;
      lo.template select<4, 1>(0) = static_cast<uint32_t>(planes[1]);
      lo.template select<4, 1>(4) = static_cast<uint32_t>(planes[2]);
      const auto code = ((lo >> ((lane & 3u) * 2u)) & 0x03030303u) | (((mask >> lane) & 0x01010101u) << 2);
      simd<uint32_t, 8> packed = (code + 0x7c7c7c7cu) ^ 0x80808080u;
      w.template select<8, 1>(8 * g) = packed.template bit_cast_view<int32_t>();
      ls.template select<2, 1>(2 * g) = simd<uint16_t, 2>(simd<uint8_t, 2>(bytes.template select<2, 1>(14)));
    } else {
      const simd<uint16_t, 8> low = simd<uint8_t, 8>(bytes.template select<8, 1>(2));
      const simd<uint16_t, 8> high(static_cast<uint8_t>(bytes[14]));
      idx.template select<8, 1>(8 * g) = low | (((high >> simd<uint16_t, 8>(0, 1)) & uint16_t{1}) << uint16_t{8});
      signs.template select<4, 1>(4 * g) = simd<uint16_t, 4>(simd<uint8_t, 4>(bytes.template select<4, 1>(10)));
      ls[g] = static_cast<uint8_t>(bytes[15]);
    }
  }
  if constexpr (q3) {
    sc = (simd<float, 16>(ls) - 32.f) * d;
  } else {
    sc = iq3s_scale<8>(simd<float, 8>(ls), simd<float, 8>(d));
    if constexpr (LK == 5) w = iq_signs<SG>(iq_reg_lookup32(idx, ctx), signs, ctx);
    else w = iq_signs<SG>(iq_lookup32<LK >= 3 ? 3 : 1>(idx, DEC::table32()), signs, ctx);
  }
}

// One Q3_K K32 group of eight output columns, from the fields of its
// eight compact records: a high-bit mask and two low planes per column in
// iq_pack_down_row order, and both six-bit scales in one halfword.
inline void iq_q3k_columns(simd<uint32_t, 8> masks, simd<uint32_t, 8> lo0, simd<uint32_t, 8> lo1, simd<uint16_t, 8> meta,
                           simd<float, 8> d, simd<int32_t, 64> &w, simd<float, 16> &sc) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 16> ls;
  ls.template select<8, 2>(0) = meta & uint16_t{63};
  ls.template select<8, 2>(1) = meta >> uint16_t{8};
  sc = (simd<float, 16>(ls) - 32.f) * d.template replicate_vs_w_hs<8, 1, 2, 0>(0);
  const simd<uint32_t, 64> shift = simd<uint32_t, 64>(0, 1) & 7u;
  const auto mask = masks.template replicate_vs_w_hs<8, 1, 8, 0>(0);
  simd<uint32_t, 16> halves;
  halves.template select<8, 2>(0) = lo0;
  halves.template select<8, 2>(1) = lo1;
  const auto lo = halves.template replicate_vs_w_hs<16, 1, 4, 0>(0);
  const auto code = ((lo >> ((shift & 3u) * 2u)) & 0x03030303u) | (((mask >> shift) & 0x01010101u) << 2);
  simd<uint32_t, 64> packed = (code + 0x7c7c7c7cu) ^ 0x80808080u;
  w = packed.template bit_cast_view<int32_t>();
}

// Eight consecutive compact Q3_K down rows of a TP8 (NB = 2) or TP4
// (NB = 3) shard, in registers. The rows are contiguous and start on a
// dword, so a few block loads leave together. One gather per field and
// K32 group instead makes the thread wait for DRAM 3 times per group.
template <int NB>
struct Q3kDownRows {
  enum : int { kGroups = 9 * (NB - 1), kHeader = 2 + 2 * NB, kStride = kHeader + 14 * kGroups, kDwords = 2 * kStride };
  simd<uint32_t, kDwords + 8> raw;  // the last record is read with one halfword more
  simd<float, NB * 8> d;            // [super-block][column]

  void load(const uint8_t *rows) SYCL_ESIMD_FUNCTION {
    raw = iq_load_rows<kDwords, 8>(reinterpret_cast<const uint32_t *>(rows));
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      simd<uint16_t, 8> fp = raw.template bit_cast_view<uint16_t>().template select<8, kStride / 2>(1 + b);
      const simd<float, 8> scale = fp.template bit_cast_view<sycl::half>().read();
      d.template select<8, 1>(b * 8) = scale;
    }
  }

  // Live group j of every column. It belongs to super-block b.
  void group(int b, int j, simd<int32_t, 64> &w, simd<float, 16> &sc) SYCL_ESIMD_FUNCTION {
    const int at = kHeader / 2 + 7 * j;
    auto words = raw.template bit_cast_view<uint16_t>();
    simd<uint16_t, 64> rec;
#pragma unroll
    for (int r = 0; r < 8; ++r) rec.template select<8, 1>(8 * r) = words.template select<8, 1>(at + r * (kStride / 2));
    auto dw = rec.template bit_cast_view<uint32_t>();
    iq_q3k_columns(dw.template select<8, 4>(0).read(), dw.template select<8, 4>(1).read(), dw.template select<8, 4>(2).read(),
                   rec.template select<8, 8>(6).read(), d.template select<8, 1>(b * 8).read(), w, sc);
  }
};

// Sparse down transposes eight output columns into the eight lanes of
// iq_dot. A lane now holds one live K32 from one output column. The
// compact record is 14 bytes: two overlapping 8-byte halfword gathers
// stay within each record, even on the last row of the last expert.
template <typename DEC, int LK, int SG>
inline void iq_down_k32(const uint8_t *rows, uint32_t stride, int sb, int g, int live_index, IqCtx &ctx,
                        simd<int32_t, 64> &w, simd<float, DEC::NS> &sc) SYCL_ESIMD_FUNCTION {
  constexpr bool xxs = DEC::kType == IqType::iq3_xxs;
  static_assert(xxs || DEC::kType == IqType::q3_k || DEC::kType == IqType::iq3_s);
  const uint8_t *base = xxs ? rows + sb * DEC::BX : rows;
  const simd<uint32_t, 8> offsets(0, stride);
  const int dpos = xxs ? 0 : 2 + 2 * sb;
  simd<uint16_t, 8> fp = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(base + dpos), offsets);
  const simd<float, 8> d = fp.template bit_cast_view<sycl::half>().read();
  const simd<uint32_t, 32> lane(0, 1);
  const simd<uint32_t, 32> at = (lane >> 2) * stride + (lane & 3u) * 2u;
  const int pos = xxs ? 2 + 8 * g : (stride == 132 ? 6 : 8) + 14 * live_index;
  auto low = esimd::gather<uint16_t, 32>(reinterpret_cast<const uint16_t *>(base + pos), at);
  simd<uint16_t, 16> aux;
  simd<uint16_t, 8> meta;
  if constexpr (xxs) {
    const simd<uint32_t, 16> j(0, 1);
    aux = esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(base + 66 + 4 * g),
                                     (j >> 1) * stride + (j & 1u) * 2u);
  } else {
    auto high = esimd::gather<uint16_t, 32>(reinterpret_cast<const uint16_t *>(base + pos + 6), at);
    auto words = high.template bit_cast_view<uint16_t, 8, 4>();
    aux = words.template select<8, 1, 2, 1>(0, 1);
    meta = high.template select<8, 4>(3);
  }
  if constexpr (DEC::kType == IqType::q3_k) {
    auto planes = low.template bit_cast_view<uint32_t>();
    iq_q3k_columns(planes.template select<8, 2>(0).read(), planes.template select<8, 2>(1).read(),
                   aux.template bit_cast_view<uint32_t>().read(), meta, d, w, sc);
  } else {
    simd<uint16_t, 64> idx = low.template bit_cast_view<uint8_t>().read();
    simd<uint16_t, 32> signs;
    if constexpr (xxs) {
      const simd<uint32_t, 8> a = aux.template bit_cast_view<uint32_t>();
      sc = iq3xxs_scale<8>(simd<float, 8>(a >> 28u), d);
      const auto bits = a.template replicate_vs_w_hs<8, 1, 4, 0>(0);
      const simd<uint32_t, 32> s7 = (bits >> ((lane & 3u) * 7u)) & 127u;
      signs = s7 | ((esimd::cbit(s7) & 1u) << 7);
    } else {
      const simd<uint16_t, 64> hi = meta.template replicate_vs_w_hs<8, 1, 8, 0>(0);
      const simd<uint16_t, 64> sh = simd<uint16_t, 64>(0, 1) & uint16_t{7};
      idx |= ((hi >> sh) & uint16_t{1}) << uint16_t{8};
      signs = aux.template bit_cast_view<uint8_t>().read();
      sc = iq3s_scale<8>(simd<float, 8>(meta >> uint16_t{8}), d);
    }
    w = iq_signs<SG>(iq_lookup32<LK>(idx, DEC::table32()), signs, ctx);
  }
}

// Packed E2M1 planes hold the low 16 codes of each group in the low
// nibbles. Keep them in activation order. The zero-filled groups of a
// short last tile decode to zero.
inline simd<int32_t, 64> mx_panel_weights(simd<uint32_t, 32> raw) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 8> shift = simd<uint32_t, 8>(0, 1) & 4u;  // four dwords of low nibbles, then four of high
  simd<uint32_t, 64> w;
#pragma unroll
  for (int g = 0; g < 8; ++g) w.template select<8, 1>(8 * g) = raw.template replicate_w<2, 4>(4 * g) >> shift;
#pragma unroll
  for (int i = 0; i < 64; i += 16) w.template select<16, 1>(i) = mx_code_values<16>(w.template select<16, 1>(i).read());
  return w.template bit_cast_view<int32_t>().read();
}

// The widest gate/up pass that decodes a K512 pair per column and uses DP4A.
// Its cost is one block load per column plus a few steps per row. The DPAS
// tile gathers every field of every group from 16 rows, up to five gathers per
// K32 for Q3_K, and pays off at 8 rows. IQ2_XXS has short fields and keeps DPAS.
// The grouped kernels have a DP4A pass for 8 rows of some formats (kLaneGate8).
template <typename DEC>
constexpr int kDotGateRows = kStreamIq<DEC> || DEC::kType == IqType::iq2_xs || DEC::kType == IqType::iq2_s ? 4 : 0;

// The same limit in the grouped 9- to 64-row kernels, where IQ2_XXS also
// reads the K512 pairs of a one-row pass this way.
template <typename DEC>
constexpr int kGroupedGateRows = DEC::kType == IqType::iq2_xxs ? 1 : kDotGateRows<DEC>;

// SIMD16 lane order. iq_dot multiplies 64 dwords and then adds neighbours
// in pairs: three integer steps per row and block that do no DP4A. Here
// dword 8 g + 4 t + j of a K256 block (K32 group g, 16-weight half t) sits
// in lane (g, t) of register j. Four chained DP4A give the sum of each half
// with no further step. The integers, and so all FP32 steps, stay the same.
// Formats with a scale per half keep the eight t = 0 lanes first.
template <typename DEC>
constexpr bool kLaneGate = DEC::kType == IqType::iq3_xxs || DEC::kType == IqType::q3_k || DEC::kType == IqType::mxfp4 ||
                           DEC::kType == IqType::iq2_xs || DEC::kType == IqType::iq2_s;

// The codes of one row and block, permuted by the load itself.
template <typename DEC>
inline simd<int32_t, 64> iq_lane_codes(const int32_t *q) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 16> lane(0, 1);
  simd<uint32_t, 16> at;
  if constexpr (DEC::NS == 16) at = ((lane & 7u) << 5) | ((lane >> 3) << 4);
  else at = lane << 4;
  return esimd::gather<int32_t, 64, 4>(q, at);
}

// iq_signs in lane order: byte 16 jj + lane of sb signs registers 2 jj and 2 jj + 1.
inline simd<int32_t, 64> iq_lane_signs(simd<uint32_t, 64> g, simd<uint16_t, 32> sb) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> t;
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    t.template select<16, 1>(32 * jj) = sb.template select<16, 1>(16 * jj).read() & static_cast<uint16_t>(0xF);
    t.template select<16, 1>(32 * jj + 16) = sb.template select<16, 1>(16 * jj).read() >> static_cast<uint16_t>(4);
  }
  const simd<uint32_t, 64> b = (simd<uint32_t, 64>(t) * 0x00204081u) & 0x01010101u;
  simd<uint32_t, 64> w = (g ^ (b * 0xFFu)) + b;
  return w.template bit_cast_view<int32_t>();
}

// The weights of block b of one column in lane order. The scales are those
// of DEC::weights, with the eight t = 0 halves first if there are 16.
template <typename DEC, int LK>
inline void iq_lane_weights(simd<uint32_t, 64> &raw, int o, simd<int32_t, 64> &w, simd<float, DEC::NS> &sc) SYCL_ESIMD_FUNCTION {
  auto x8 = raw.template bit_cast_view<uint8_t>();
  auto x16 = raw.template bit_cast_view<uint16_t>();
  if constexpr (DEC::kType == IqType::iq3_xxs) {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    const simd<uint32_t, 8> alo = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 33));
    const simd<uint32_t, 8> ahi = simd<uint16_t, 8>(x16.template select<8, 2>(o / 2 + 34));
    simd<uint32_t, 8> aux = alo | (ahi << 16);
    const simd<uint32_t, 16> auxb = aux.template replicate_vs_w_hs<8, 1, 2, 0>(0);
    const simd<uint32_t, 16> half = (simd<uint32_t, 16>(0, 1) & 1u) * 14u;
    simd<uint16_t, 64> idx;
    simd<uint16_t, 32> sb;
#pragma unroll
    for (int j = 0; j < 4; ++j) idx.template select<16, 1>(16 * j) = simd<uint16_t, 16>(simd<uint8_t, 16>(x8.template select<16, 4>(o + 2 + j)));
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const simd<uint32_t, 16> s7 = (auxb >> (half + static_cast<uint32_t>(7 * jj))) & 127u;
      sb.template select<16, 1>(16 * jj) = simd<uint16_t, 16>(s7 | ((esimd::cbit(s7) & 1u) << 7));
    }
    sc = iq3xxs_scale<8>(simd<float, 8>(aux >> 28u), simd<float, 8>(d));
    w = iq_lane_signs(iq_lookup32<LK == 2 ? 1 : LK>(idx, iq::iq3xxs_grid), sb);
  } else if constexpr (DEC::kType == IqType::q3_k) {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[(o + DEC::kD) / 2])));
    const simd<uint32_t, 4> hi = simd<uint8_t, 4>(x8.template select<4, 1>(o + DEC::kScales + 8));
    simd<float, 16> set;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const simd<uint32_t, 4> lo = simd<uint8_t, 4>(x8.template select<4, 1>(o + DEC::kScales + 4 * (i & 1)));
      set.template select<4, 1>(4 * i) = (simd<float, 4>(DEC::scale_bits(lo, hi, i)) - 32.f) * d;
    }
    sc.template select<8, 1>(0) = set.template select<8, 2>(0);
    sc.template select<8, 1>(8) = set.template select<8, 2>(1);
    simd<uint8_t, 32> mask = x8.template select<32, 1>(o);
    simd<uint8_t, 64> low = x8.template select<64, 1>(o + DEC::kQs);
    const simd<uint32_t, 8> hm = mask.template bit_cast_view<uint32_t>();
    const simd<uint32_t, 16> qs = low.template bit_cast_view<uint32_t>();
    const simd<uint32_t, 16> g = simd<uint32_t, 16>(0, 1) & 7u;
    const simd<uint32_t, 8> shift = (simd<uint32_t, 8>(0, 1) & 3u) * 2u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simd<uint32_t, 16> two;
      two.template select<8, 1>(0) = qs.template replicate_vs_w_hs<2, 8, 4, 0>(j) >> shift;
      two.template select<8, 1>(8) = qs.template replicate_vs_w_hs<2, 8, 4, 0>(4 + j) >> shift;
      const simd<uint32_t, 16> top = (hm.template replicate_vs_w_hs<2, 4, 8, 0>(j) >> g) & 0x01010101u;
      simd<uint32_t, 16> codes = (((two & 0x03030303u) | (top << 2)) + 0x7c7c7c7cu) ^ 0x80808080u;
      w.template select<16, 1>(16 * j) = codes.template bit_cast_view<int32_t>();
    }
  } else {
    static_assert(DEC::kType == IqType::iq2_xs || DEC::kType == IqType::iq2_s);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[o / 2])));
    simd<uint16_t, 32> idx, sb;
    if constexpr (DEC::kType == IqType::iq2_xs) {
      simd<uint16_t, 32> qv;
#pragma unroll
      for (int l = 0; l < 4; ++l)  // entry l = 2 t + jj of every group
        qv.template select<8, 1>(16 * (l & 1) + 8 * (l >> 1)) = x16.template select<8, 4>(o / 2 + 1 + l);
      idx = qv & static_cast<uint16_t>(511);
      const simd<uint32_t, 32> s7 = simd<uint32_t, 32>(qv >> static_cast<uint16_t>(9));
      sb = s7 | ((esimd::cbit(s7) & 1u) << 7);
    } else {
      const simd<uint16_t, 8> qh = simd<uint8_t, 8>(x8.template select<8, 1>(o + 66));
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int at = 16 * (l & 1) + 8 * (l >> 1);
        const simd<uint16_t, 8> top = (qh >> static_cast<uint16_t>(2 * l)) & static_cast<uint16_t>(3);
        idx.template select<8, 1>(at) = simd<uint16_t, 8>(simd<uint8_t, 8>(x8.template select<8, 4>(o + 2 + l))) | (top << static_cast<uint16_t>(8));
        sb.template select<8, 1>(at) = simd<uint16_t, 8>(simd<uint8_t, 8>(x8.template select<8, 4>(o + 34 + l)));
      }
    }
    const simd<uint32_t, 8> ls = simd<uint8_t, 8>(x8.template select<8, 1>(o + (DEC::kType == IqType::iq2_xs ? 66 : 74)));
    sc.template select<8, 1>(0) = (simd<float, 8>(ls & 15u) + 0.5f) * (0.25f * d);
    sc.template select<8, 1>(8) = (simd<float, 8>(ls >> 4u) + 0.5f) * (0.25f * d);
    simd<uint32_t, 64> g;
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      // Both dwords of an entry: the first of all 16 lanes, then the second.
      const simd<uint32_t, 16> at = simd<uint32_t, 16>(idx.template select<16, 1>(16 * jj)) * 8u;
      if constexpr (LK >= 3) g.template select<32, 1>(32 * jj) = esimd::slm_gather<uint32_t, 32, 2>(at);
      else g.template select<32, 1>(32 * jj) = esimd::gather<uint32_t, 32, 2>(DEC::table32(), at);
    }
    w = iq_lane_signs(g, sb);
  }
}

// mx_panel_weights in lane order: the low nibbles of dword 4 g + j are half 0, the high nibbles half 1.
inline simd<int32_t, 64> mx_lane_weights(simd<uint32_t, 32> raw) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 16> shift = (simd<uint32_t, 16>(0, 1) & 1u) << 2;
  simd<uint32_t, 64> w;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const simd<uint32_t, 16> codes = raw.template replicate_vs_w_hs<8, 4, 2, 0>(j) >> shift;
    w.template select<16, 1>(16 * j) = mx_code_values<16>(codes);
  }
  return w.template bit_cast_view<int32_t>().read();
}

// iq_dot in lane order for one column. The partial sums of row m start at at + 8 m.
template <typename DEC, int NB, int MR, int NA>
inline void iq_lane_dot(simd<int32_t, 64> &w, const simd<float, DEC::NS> &sc, simd<int32_t, MR * NB * 64> &aq,
                        simd<float, MR * NB * 8> &ad, int b, float zero, simd<float, NA> &acc, int at) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const int base = (m * NB + b) * 64;
    simd<int32_t, 16> p(0);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(p, w.template select<16, 1>(16 * j).read(),
                                                              aq.template select<16, 1>(base + 16 * j).read());
    const simd<float, 8> dy = ad.template select<8, 1>((m * NB + b) * 8);
    auto dst = acc.template select<8, 1>(at + m * 8);
    if constexpr (DEC::NS == 16) {
      const simd<float, 16> d = dy.template replicate_w<2, 8>(0);
      if constexpr (DEC::kType == IqType::q3_k) {
        auto t = iq_q3_product(simd<float, 16>(p), sc, d, zero);
        dst = iq_q3_accumulate<8>(dst.read(), t.template select<8, 1>(0).read(), t.template select<8, 1>(8).read(), zero);
      } else {
        simd<float, 16> t = simd<float, 16>(p) * (sc * d);
        dst += t.template select<8, 1>(0) + t.template select<8, 1>(8);
      }
    } else {
      static_assert(kStreamIq<DEC>);
      const simd<int32_t, 8> p8 = p.template select<8, 2>(0) + p.template select<8, 2>(1);
      dst = iq_mad<8>(simd<float, 8>(p8), sc * dy, dst.read());
    }
  }
}

// The gate split is always two adjacent 256-weight blocks. Its start
// and stride are dword-aligned even for 98- and 110-byte formats. Load
// one pair per output column and feed all rows from the same decode, with
// the next two columns on their way. The input takes nine Xe2 GRFs per row.
// The rolled column loop keeps one raw pair (<=272 bytes) and eight partial
// sums per row at a time.
template <typename DEC, int LK, int SG, int MR, typename Pq>
inline simd<float, MR * 16> iq_sparse_gate(IqTile tile, uint32_t stride, IqCtx &ctx, const Pq &pq,
                                           const size_t (&src)[MR], int s, float zero) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  static_assert(MR <= kGroupedGateRows<DEC> && DEC::BX % 2 == 0);
  constexpr bool lanes = kLaneGate<DEC>;
  simd<int32_t, MR * 128> aq;
  simd<float, MR * 16> ad;
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const auto *p = pq.base + src[m] * pq.rstride;
    const auto *q = reinterpret_cast<const int32_t *>(p) + s * 128;
    if constexpr (lanes) {
      aq.template select<64, 1>(m * 128) = iq_lane_codes<DEC>(q);
      aq.template select<64, 1>(m * 128 + 64) = iq_lane_codes<DEC>(q + 64);
    } else {
      aq.template select<64, 1>(m * 128) = esimd::block_load<int32_t, 64>(q);
      aq.template select<64, 1>(m * 128 + 64) = esimd::block_load<int32_t, 64>(q + 64);
    }
    ad.template select<16, 1>(m * 16) = esimd::block_load<float, 16>(reinterpret_cast<const float *>(p + pq.doff) + s * 16);
  }

  MxPanel panel{};
  if constexpr (DEC::kType == IqType::mxfp4)
    if (tile.packed) panel = mx_panel(tile, stride, 2 * s);
  constexpr auto cached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  const uint8_t *first = tile.packed ? panel.codes + static_cast<size_t>(panel.first) * 16 : tile.p;
  const size_t pitch = tile.packed ? static_cast<size_t>(panel.width) * 16 : static_cast<size_t>(stride);
  esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(first + pitch), cached);
  simd<float, MR * 16> sums;
#pragma nounroll
  for (int col = 0; col < 16; ++col) {
    simd<float, MR * 8> acc(zero);
    const uint8_t *row = first + static_cast<size_t>(col) * pitch;
    if (col < 14) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(row + 2 * pitch), cached);
    if constexpr (DEC::kType == IqType::mxfp4) {
      if (tile.packed) {
        // Panel width is 32 groups. This aligned pair stays in one
        // panel, including its 16 raw scales or four dictionary bytes.
        const uint32_t i = panel.first + col * panel.width;
        // Every 32x32 panel starts on a cache line, including after
        // raw-scale panels. Each K512 pair starts 256 bytes apart.
        auto pair = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(row),
            esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                              esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>});
        simd<uint32_t, 16> e;
        if (panel.raw) {
          auto scales = iq_load<4>(reinterpret_cast<const uint32_t *>(panel.scales + i));
          e = scales.template bit_cast_view<uint8_t>().read();
        } else {
          const uint32_t codes = reinterpret_cast<const uint32_t *>(panel.scales)[i / 16];
          const simd<uint32_t, 16> shifts(0, 2);
          const auto index = (simd<uint32_t, 16>(codes) >> shifts) & 3u;
          e = (simd<uint32_t, 16>(panel.lut) >> (index * 8u)) & 255u;
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          auto w = mx_lane_weights(pair.template select<32, 1>(b * 32).read());
          const auto sc = mx_half_scales(e.template select<8, 1>(b * 8).read());
          iq_lane_dot<DEC, 2, MR>(w, sc, aq, ad, b, zero, acc, 0);
        }
      }
    }
    if (DEC::kType != IqType::mxfp4 || !tile.packed) {
      // One 256-byte load covers a pair of up to 220 bytes. The rest is the
      // next pair, or the matrix after this one: down follows gate and up.
      constexpr int NW = DEC::BX / 2 > 64 ? DEC::BX / 2 : 64;
      auto raw = iq_load<NW>(reinterpret_cast<const uint32_t *>(row));
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        simd<int32_t, 64> w;
        simd<float, DEC::NS> sc;
        if constexpr (lanes && DEC::kType != IqType::mxfp4) {
          iq_lane_weights<DEC, LK>(raw, b * DEC::BX, w, sc);
        } else {
          DEC::template weights<LK, SG>(raw.template bit_cast_view<uint8_t>(), raw.template bit_cast_view<uint16_t>(),
                                        b * DEC::BX, ctx, w, sc);
        }
        if constexpr (DEC::kType == IqType::mxfp4) {
          // Native blocks are not the packed launch format. Permute them here.
          simd<int32_t, 64> v;
#pragma unroll
          for (int j = 0; j < 4; ++j) v.template select<16, 1>(16 * j) = w.template select<16, 4>(j);
          w = v;
        }
        if constexpr (lanes) iq_lane_dot<DEC, 2, MR>(w, sc, aq, ad, b, zero, acc, 0);
        else iq_dot<DEC, 2, 1, MR>(w, sc, aq, ad, 0, b, zero, acc);
      }
    }
    const auto red = half_sum<MR, 2>(half_sum<MR, 4>(half_sum<MR, 8>(acc)));
#pragma unroll
    for (int m = 0; m < MR; ++m) sums[m * 16 + col] = red[m];
  }
  return sums;
}

// Formats whose grouped 5- to 8-row gate/up passes take iq_lane_gate8.
template <typename DEC>
constexpr bool kLaneGate8 = DEC::kType == IqType::iq3_xxs || DEC::kType == IqType::q3_k;

// Eight rows of iq_sparse_gate from one decode per column. The codes of
// eight rows and both blocks would fill 64 GRFs. This holds one block of
// codes (32 GRFs) and the partial sums of four columns (16) at a time and
// reads the codes again from L1 for the next four columns. The sums keep
// the order of iq_sparse_gate: block 0, block 1, then the tree. Row m of the
// 16 columns goes to SLM at out + 64 m, so no register holds the results.
template <typename DEC, int LK, typename Pq>
inline void iq_lane_gate8(IqTile tile, uint32_t stride, const Pq &pq, const size_t (&src)[8], int s, float zero,
                          uint32_t out) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr int MR = 8, C = 4;
  static_assert(kLaneGate<DEC> && DEC::BX <= 128 && DEC::BX % 2 == 0);
  constexpr auto cached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  const size_t pitch = stride;
#pragma unroll
  for (int c = 0; c < C; ++c) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(tile.p + c * pitch), cached);
#pragma nounroll
  for (int col = 0; col < 16; col += C) {
    const uint8_t *rows = tile.p + static_cast<size_t>(col) * pitch;
    simd<float, C * MR * 8> acc(zero);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      // This branch also ends the basic block of block 0. The scheduler
      // cannot move the codes of block 1 above it, beside those of block 0.
      if (b == 1 && col + C < 16) {
#pragma unroll
        for (int c = C; c < 2 * C; ++c) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(rows + c * pitch), cached);
      }
      simd<int32_t, MR * 64> aq;
      simd<float, MR * 8> ad;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const auto *p = pq.base + src[m] * pq.rstride;
        aq.template select<64, 1>(m * 64) = iq_lane_codes<DEC>(reinterpret_cast<const int32_t *>(p) + s * 128 + b * 64);
        ad.template select<8, 1>(m * 8) = esimd::block_load<float, 8>(reinterpret_cast<const float *>(p + pq.doff) + s * 16 + b * 8);
      }
#pragma unroll
      for (int c = 0; c < C; ++c) {
        simd<uint32_t, 64> raw = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(rows + c * pitch), cached);
        simd<int32_t, 64> w;
        simd<float, DEC::NS> sc;
        iq_lane_weights<DEC, LK>(raw, b * DEC::BX, w, sc);
        iq_lane_dot<DEC, 1, MR>(w, sc, aq, ad, 0, zero, acc, c * MR * 8);
      }
    }
    simd<float, MR * C> sums;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const simd<float, MR * 8> one = acc.template select<MR * 8, 1>(c * MR * 8);
      sums.template select<MR, C>(c) = half_sum<MR, 2>(half_sum<MR, 4>(half_sum<MR, 8>(one)));
    }
#pragma unroll
    for (int m = 0; m < MR; ++m)
      esimd::slm_block_store<float, C>(out + static_cast<uint32_t>(m * 64 + col * 4), sums.template select<C, 1>(m * C).read());
  }
}

template <int MR>
inline simd<int32_t, MR * 16> iq_dpas_dot(simd<int8_t, 512> b, simd<int8_t, MR * 32> a) SYCL_ESIMD_FUNCTION {
  namespace xmx = esimd::xmx;
  constexpr int N = MR * 16;
  return xmx::dpas<8, MR, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8,
                   xmx::dpas_argument_type::s8, N, 512, MR * 32>(simd<int32_t, N>(0), b, a);
}

template <typename DEC, int LK, int SG, int MR>
inline void iq_dpas_group(IqTile tile, const MxPanel &panel, simd<uint32_t, 16> offsets, int g, uint32_t stride, int sb, IqCtx &ctx,
                          simd<uint32_t, MR * 8> a, simd<float, MR> dy, float zero, simd<float, MR * 16> &sum) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<float, 16> sc, extra;
  const uint8_t *block = tile.p;
  int compact = 0;
  if (iq_compact_down<DEC>(stride)) {
    block -= sb * 110;
    const int j = sb * 8 + g - block[0];
    if (j < 0 || j >= (stride == 132 ? 9 : 18)) return;
    compact = (stride == 132 ? 6 : 8) + 14 * j;
  }
  auto bv = iq_dpas_b<DEC, LK, SG>({block, offsets, stride}, g, compact, sb, panel, tile.packed, ctx, sc, extra);
  simd<int8_t, MR * 32> av = a.template bit_cast_view<int8_t>();
  auto dot = iq_dpas_dot<MR>(bv, av);
  simd<int32_t, MR * 16> first;
  if constexpr (DEC::NS == 16) {
    // Two independent 16-weight scales. Integer subtraction recovers the
    // second half exactly without decoding B again.
    bv.template select<256, 1>(256) = 0;
    first = iq_dpas_dot<MR>(bv, av);
    dot -= first;
  }
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const float d = dy[m];
    const simd<float, 16> p = dot.template select<16, 1>(m * 16).read();
    if constexpr (DEC::NS == 16) {
#pragma clang fp contract(off)
      const simd<float, 16> q = first.template select<16, 1>(m * 16).read();
      if constexpr (DEC::kType == IqType::q3_k) {
        const simd<float, 16> dy16(d);
        auto dst = sum.template select<16, 1>(m * 16);
        dst = iq_q3_accumulate<16>(dst.read(), iq_q3_product(q, sc, dy16, zero), iq_q3_product(p, extra, dy16, zero), zero);
      } else {
        sum.template select<16, 1>(m * 16) += q * (sc * d) + p * (extra * d);
      }
    } else if constexpr (kStreamIq<DEC>) {
      auto dst = sum.template select<16, 1>(m * 16);
      dst = iq_mad<16>(p, sc * d, dst.read());
    } else if constexpr (DEC::kType == IqType::q4_k) {
      const simd<int32_t, 32> codes = av.template select<32, 1>(m * 32).read();
      const int32_t total = esimd::reduce<int32_t>(codes, std::plus<>());
      auto dst = sum.template select<16, 1>(m * 16);
      const auto added = iq_q4_dot<16>(p, sc, simd<float, 16>(d), dst.read(), zero);
      dst = iq_mad<16>(-extra, simd<float, 16>(static_cast<float>(total) * d), added);
    } else {
      sum.template select<16, 1>(m * 16) += p * (sc * d);
    }
  }
}

// LK 5: the grid table into IqCtx tg (iq2_xxs and iq3_s 512 dwords, iq3_xxs 256).
template <typename DEC>
inline void iq_reg_table(IqCtx &c) SYCL_ESIMD_FUNCTION {
  constexpr int NW = DEC::kTableBytes / 4;
  static_assert(NW % 64 == 0 && NW <= 512, "iq_reg_table: the table must fit tg");
  const uint32_t *t = DEC::table32();
#pragma unroll
  for (int i = 0; i < NW / 64; ++i) c.tg.template select<64, 1>(64 * i) = esimd::block_load<uint32_t, 64>(t + 64 * i, esimd::properties{esimd::alignment<4>});
}

// A caller can defer the barrier if it stages another disjoint SLM
// region and synchronizes the group before any lookup.
template <typename DEC, bool Sync = true>
inline void iq_slm_table(int lid, int items) SYCL_ESIMD_FUNCTION {
  constexpr int TB = DEC::kTableBytes;
  const uint32_t *t = DEC::table32();
  for (int off = lid * 256; off < TB; off += items * 256)
    esimd::slm_block_store<uint32_t, 64>(off, esimd::block_load<uint32_t, 64>(t + off / 4, esimd::properties{esimd::alignment<4>}));
  if constexpr (Sync) esimd::barrier();
}

}  // namespace xenithium::kernels::iqk
#endif
