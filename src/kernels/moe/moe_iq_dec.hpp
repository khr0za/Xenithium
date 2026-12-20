// Xenithium · the IQ super-block decoders of the MoE kernels (GGUF IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ1_M, Q6_K,
// Q4_K card blobs):
// private to the moe family. moe_iq.cpp (the decode launches and moe_rows' dp4a list path) and moe_iq_rows.cpp (moe_rows'
// DPAS path) use them.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#pragma once

#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels::iqk {

// moe_rows reserves iq_h_cols(inter_c) columns per list position. The gate
// tile and both zero regions must end on 32-column boundaries in that row.
inline bool iq_dp_window_ok(const IqBlobLayout &l, int card) {
  if (card < 0 || card >= l.cards) return false;
  const int width = l.inter_c(), first = l.h_off(card);
  return width % 32 == 0 && first % 32 == 0 && first >= 0 && first <= l.h_pad &&
         l.dn_k() == iq_h_cols(width) && l.dn_k() == width + l.h_pad;
}

inline constexpr int iq_pad_column(int z, int first, int width) { return z < first ? z : z + width; }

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
#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/moe/moe.hpp"

namespace xenithium::kernels::iqk {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kQK = 256;  // weights of one super-block

// N dwords from a 4-byte aligned address, as block loads of at most 64 dwords. The weights are read once per step:
// L1 streaming, L2 cached.
template <int N>
inline simd<uint32_t, N> iq_load(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N >= 3 ? 3 : N >= 2 ? 2 : 1;
  simd<uint32_t, N> v;
  v.template select<P, 1>(0) =
      esimd::block_load<uint32_t, P>(p, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
  if constexpr (N > P) v.template select<N - P, 1>(P) = iq_load<N - P>(p + P);
  return v;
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
    sc = (simd<float, 8>(aux >> 28u) + 0.5f) * (0.5f * d);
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
    sc = (simd<float, 8>(ls) * 2.f + 1.f) * d;
    if constexpr (LK == 5) w = iq_signs<SG>(iq_reg_lookup32(idx, c), sb, c);
    else w = iq_signs<SG>(iq_lookup32<LK >= 3 ? 3 : 1>(idx, iq::iq3s_grid), sb, c);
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

// LK 5: the grid table into IqCtx tg (iq2_xxs and iq3_s 512 dwords, iq3_xxs 256).
template <typename DEC>
inline void iq_reg_table(IqCtx &c) SYCL_ESIMD_FUNCTION {
  constexpr int NW = DEC::kTableBytes / 4;
  static_assert(NW % 64 == 0 && NW <= 512, "iq_reg_table: the table must fit tg");
  const uint32_t *t = DEC::table32();
#pragma unroll
  for (int i = 0; i < NW / 64; ++i) c.tg.template select<64, 1>(64 * i) = esimd::block_load<uint32_t, 64>(t + 64 * i, esimd::properties{esimd::alignment<4>});
}

template <typename DEC>
inline void iq_slm_table(int lid, int items) SYCL_ESIMD_FUNCTION {
  constexpr int TB = DEC::kTableBytes;
  const uint32_t *t = DEC::table32();
  for (int off = lid * 256; off < TB; off += items * 256)
    esimd::slm_block_store<uint32_t, 64>(off, esimd::block_load<uint32_t, 64>(t + off / 4, esimd::properties{esimd::alignment<4>}));
  esimd::barrier();
}

}  // namespace xenithium::kernels::iqk
#endif
