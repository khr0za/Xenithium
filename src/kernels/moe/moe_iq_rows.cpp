// Xenithium · moe_rows' routed experts over GGUF IQ card blobs on signed INT8 XMX DPAS (MoeShape::iq, prompts):
// gate_up and down of each block (MoeRowsScratch blk: <= 32, 64, or 128 list rows of one expert) or segment (seg: <= 16).
// Gate_up quantises x to signed int8 per 32-column group into SLM and fuses SwiGLU -> INT8 + fp32 scale directly into
// each live 32-column slot of sc.h (64-byte record: 32 B int8 codes + 4 B scale + 28 B zero pad), eliminating the
// redundant BF16 round-trip and re-quantisation in down. NT <= 4 uses double-buffered SLM; NT = 8 (128-row hot tiles)
// uses single-buffered SLM (45,056 B <= 64 KiB) to stay within hardware SLM and 256-GRF limits.
// Down skips every 32-column pad chunk outside [h_off(card), h_off(card) + inter_c), eliminating the 43.75% TP8
// zero-column waste (224 of 512 Down-K columns) in both SLM staging and XMX DPAS execution.
#include <stdexcept>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "moe/moe_iq_dec.hpp"
#include "moe/moe_iq_launch.hpp"
#include "moe/moe_iq_rows_int8.hpp"
#include "moe/moe_mxfp4_dec.hpp"

namespace xenithium::kernels {
namespace {

using namespace iqk;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kTi = 16;  // threads per work-group

struct IqDpArgs {
  const uint8_t *const *blobs;
  const int32_t *lst, *lst_n;  // blocks or segments: [u][4] = expert, first list position, rows, -
  const int32_t *rowmap;  // list position -> x row
  const bf16 *src;  // gate_up: x [m][H]; down: h [list position][HW]
  bf16 *out;  // gate_up: h [list position][HW]; down: y [list position][H]
  int K, src_ld, out_ld;  // k of the weights (gate_up: H; down: dn_k); row pitch of src and out
  bool packed;
  uint32_t row_bytes, off0, off1;  // gate_up: the gate and up rows; down: off0 = the down rows
  float clamp;
  int hoff, inter_c, pad;  // gate_up: live columns [hoff, hoff + inter_c), pad zeros split across the two ends
  int k_lo, k_hi;  // live K column window [k_lo, k_hi) (down skips zero-padded 32-column chunks outside this window)
  bool dn_il;  // gate_up: interleave fused INT8 sc.h codes for IQ4_XS down (DecIq4xs::kIL)
};

template <typename DEC, bool DOWN, int NT, bool ODD>
class IqDpK;

// Symmetric per-32-element signed INT8 quantiser (matches iq_quant_v<1, IL>).
template <bool IL>
inline void iq_quant32_esimd(simd<float, 32> v, simd<int32_t, 8> &q, float &d) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  d = amax * (1.f / 127.f);
  const float id = amax > 0.f ? 127.f / amax : 0.f;
  simd<float, 32> r = esimd::rnde<float, 32>(v * id);
  r = esimd::max(esimd::min(r, 127.f), -127.f);
  if constexpr (IL) {
    simd<float, 32> p;
    p.template select<16, 2>(0) = r.template select<16, 1>(0);
    p.template select<16, 2>(1) = r.template select<16, 1>(16);
    r = p;
  }
  simd<int8_t, 32> q8 = r;
  q = q8.template bit_cast_view<int32_t>();
}

// One super-block (256 k at sb * 256) of the work-group's NT x 16 rows into SLM buffer buf as VNNI4 INT8 B tiles
// [tile][chunk 0..7][k-quad 0..7][row 0..15] + fp32 scales [tile][chunk 0..7][row 0..15].
// For DOWN, loads pre-quantised 64-byte INT8 + scale records directly from sc.h and skips pad chunks outside [k_lo, k_hi).
template <bool IL, int NT, bool DOWN>
inline void iq_dp_stage(const bf16 *const (&rp)[(NT * 16 + kTi - 1) / kTi], int j, int sb, uint32_t buf, int n,
                        int k_lo, int k_hi) SYCL_ESIMD_FUNCTION {
  constexpr int kMine = (NT * 16 + kTi - 1) / kTi;
  static_assert(NT * 16 % kTi == 0, "every thread stages the same number of rows");
  const SbChunks ch = DOWN ? iq_sb_live_chunks(sb, k_lo, k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (!ch.any()) return;
  const int k0 = sb * kQK;
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    if (i * kTi >= n) break;
    const int r = j + i * kTi;
    const uint32_t t = static_cast<uint32_t>(r / 16), rl = static_cast<uint32_t>(r % 16);
    const uint32_t base_b = buf + t * kInt8SbTileStride + rl * 4u;
    const uint32_t base_d = buf + t * kInt8SbTileStride + kInt8SbBBytes + rl * 4u;
    // A sparse expert still uses 16 DPAS columns. Zero the unused columns in SLM
    // instead of loading the last activation once for each empty column.
    if (!DOWN || (ch.lo == 0 && ch.hi == kInt8ChunksPerSb)) {
      simd<uint32_t, 64> qu(0u);
      simd<float, 8> d(0.f);
      if (r < n) {
        if constexpr (DOWN) {
          // Fused gate_up epilogue wrote 8 x 64-byte INT8 + scale records in-place (already in DEC::kIL order).
          const uint32_t *h32 = reinterpret_cast<const uint32_t *>(rp[i] + k0);
          simd<uint32_t, 64> lo4 = esimd::block_load<uint32_t, 64>(h32);
          simd<uint32_t, 64> hi4 = esimd::block_load<uint32_t, 64>(h32 + 64);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            qu.template select<8, 1>(g * 8) = lo4.template select<8, 1>(g * kInt8HRecordU32);
            d[g] = sycl::bit_cast<float>(static_cast<uint32_t>(lo4[g * kInt8HRecordU32 + 8]));
            qu.template select<8, 1>((g + 4) * 8) = hi4.template select<8, 1>(g * kInt8HRecordU32);
            d[g + 4] = sycl::bit_cast<float>(static_cast<uint32_t>(hi4[g * kInt8HRecordU32 + 8]));
          }
        } else {
          simd<int32_t, 64> q;
          iq_quant<1, IL>(rp[i] + k0, q, d);
          qu = q.template bit_cast_view<uint32_t>();
        }
      }
      const simd<uint32_t, 16> step16(0, 64);
#pragma unroll
      for (int c = 0; c < 4; ++c)
        esimd::slm_scatter<uint32_t, 16>(step16 + (base_b + static_cast<uint32_t>(c) * 16u * 64u),
                                         simd<uint32_t, 16>(qu.template select<16, 1>(c * 16)));
      esimd::slm_scatter<float, 8>(simd<uint32_t, 8>(0, 64) + base_d, d);
    } else {
      const simd<uint32_t, 8> step8(0, 64);
      for (int jc = ch.lo; jc < ch.hi; ++jc) {
        simd<uint32_t, 8> q8u(0u);
        float d1 = 0.f;
        if (r < n) {
          const uint32_t *h32 = reinterpret_cast<const uint32_t *>(rp[i] + k0 + jc * kInt8DpasK);
          simd<uint32_t, kInt8HRecordU32> rec = esimd::block_load<uint32_t, kInt8HRecordU32>(h32);
          q8u = rec.template select<8, 1>(0);
          d1 = sycl::bit_cast<float>(static_cast<uint32_t>(rec[8]));
        }
        esimd::slm_scatter<uint32_t, 8>(step8 + (base_b + static_cast<uint32_t>(jc) * kInt8TileBytes), q8u);
        esimd::slm_scalar_store<float>(base_d + static_cast<uint32_t>(jc) * 64u, d1);
      }
    }
  }
}

// Aligned or 2-byte-shifted L1-cached 32-byte and 8-byte block loads for 110 B / 98 B super-blocks.
template <bool Misaligned2>
inline simd<uint32_t, 8> iq_load_u32x8(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
  if constexpr (!Misaligned2) {
    return esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(p), kAlign4);
  } else {
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p - 2);
    simd<uint32_t, 8> lo = esimd::block_load<uint32_t, 8>(p32, kAlign4);
    const uint32_t tail = p32[8];
    simd<uint32_t, 8> hi;
#pragma unroll
    for (int ii = 0; ii < 7; ++ii) hi[ii] = lo[ii + 1];
    hi[7] = tail;
    return (lo >> 16) | (hi << 16);
  }
}

template <bool Misaligned2>
inline simd<uint32_t, 2> iq_load_u32x2(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
  if constexpr (!Misaligned2) {
    return esimd::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t *>(p), kAlign4);
  } else {
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p - 2);
    simd<uint32_t, 2> lo = esimd::block_load<uint32_t, 2>(p32, kAlign4);
    const uint32_t w0 = static_cast<uint32_t>(lo[0]);
    const uint32_t w1 = static_cast<uint32_t>(lo[1]);
    const uint32_t w2 = p32[2];
    simd<uint32_t, 2> out;
    out[0] = (w0 >> 16) | (w1 << 16);
    out[1] = (w1 >> 16) | (w2 << 16);
    return out;
  }
}

// Multiply/mask sign application (SG=2, zero IqCtx registers) for 64 magnitude dwords and 32 sign bytes.
inline simd<int8_t, 256> iq_apply_signs_sg2(simd<uint32_t, 64> grid, simd<uint16_t, 32> sb32) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> sn;
  sn.template select<32, 2>(0) = sb32 & static_cast<uint16_t>(0xF);
  sn.template select<32, 2>(1) = sb32 >> static_cast<uint16_t>(4);
  const simd<uint32_t, 64> b = (simd<uint32_t, 64>(sn) * 0x00204081u) & 0x01010101u;
  simd<uint32_t, 64> w = (grid ^ (b * 0xFFu)) + b;
  return w.template bit_cast_view<int8_t>();
}

// Run one 32-column K chunk `jc` of 8 weight rows (A: 4 GRFs) against all NT staged VNNI4 B tiles in SLM.
template <typename DEC, int NT>
inline void iq_dp_chunk_dpas(simd<int8_t, 256> A, simd<float, 8> sw, simd<float, 8> sw2, uint32_t sb, int jc, int n,
                             simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  constexpr int NS = DEC::NS;
  simd<int8_t, 256> first_half;
  if constexpr (NS == 16) {
    simd<int32_t, 64> a_dw = A.template bit_cast_view<int32_t>();
#pragma unroll
    for (int m = 0; m < 8; ++m) a_dw.template select<4, 1>(m * 8 + 4) = 0;
    first_half = a_dw.template bit_cast_view<int8_t>();
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t * 16 >= n) break;  // no B tile staged for an empty part of this expert's block
    const uint32_t tb = sb + static_cast<uint32_t>(t) * kInt8SbTileStride;
    const uint32_t ob = tb + static_cast<uint32_t>(jc) * kInt8TileBytes;
    simd<uint32_t, 128> bv;
    bv.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(ob);
    bv.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(ob + 256u);
    const simd<int8_t, 512> B = bv.template bit_cast_view<int8_t>();
    const simd<float, 16> sd = esimd::slm_block_load<float, 16>(tb + kInt8SbBBytes + static_cast<uint32_t>(jc) * 64u);
    simd<int32_t, 128> ci =
        xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, A);
    simd<int32_t, 128> first;
    if constexpr (NS == 16) {
      first = xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, first_half);
      ci -= first;
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float s0 = static_cast<float>(sw[m]);
      const simd<float, 16> p = ci.template select<16, 1>(m * 16).read();
      auto dst = acc.template select<16, 1>(t * 128 + m * 16);
      if constexpr (NS == 16) {
#pragma clang fp contract(off) reassociate(off)
        const simd<float, 16> q = first.template select<16, 1>(m * 16).read();
        dst += q * (sd * s0) + p * (sd * static_cast<float>(sw2[m]));
      } else {
        dst += p * (sd * s0);
      }
    }
  }
}

// Direct per-chunk MXFP4 decoder (P8-B packed E8M0 palette or native GGUF):
// 1 mx_panel lookup per 8 rows (wbase.row % 8 == 0 fits one 32-row panel), 1 mx_scales<8> per chunk,
// zero wq[512]/IqCtx registers, and skips dead DOWN chunks on partial TP8/TP4/TP2 tiles.
template <int HB, int NT, bool DOWN>
inline void iq_dp_half_mxfp4(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb_slm, int n, SbChunks ch,
                             simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  const int sb_idx = b0 + HB;
  const int jc0 = DOWN ? ch.lo : 0;
  const int jc1 = DOWN ? ch.hi : kInt8ChunksPerSb;
  simd<int16_t, 16> lut;
#pragma unroll
  for (int i = 0; i < 16; ++i) lut[i] = DecMxfp4Device::values[i];
  MxPanel panel{};
  if (wbase.packed) panel = mx_panel(wbase, row_bytes, static_cast<uint32_t>(sb_idx));
#pragma unroll 1
  for (int jc = jc0; jc < jc1; ++jc) {
    simd<int8_t, 256> A;
    simd<uint32_t, 8> e;
    if (wbase.packed) {
      e = mx_scales<8>(panel, simd<uint32_t, 8>(panel.first + static_cast<uint32_t>(jc), panel.width));
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t bi = panel.first + static_cast<uint32_t>(r) * panel.width + static_cast<uint32_t>(jc);
        constexpr auto kMxLoad = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                   esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                                   esimd::alignment<4>};
        simd<uint32_t, 4> qw =
            esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(panel.codes + static_cast<size_t>(bi) * 16u), kMxLoad);
        const simd<uint16_t, 16> q = simd<uint8_t, 16>(qw.template bit_cast_view<uint8_t>());
        A.template select<16, 1>(r * 32) = lut.iselect(simd<uint16_t, 16>(q & 15u));
        A.template select<16, 1>(r * 32 + 16) = lut.iselect(simd<uint16_t, 16>(q >> 4));
      }
    } else {
      const size_t blk_off = static_cast<size_t>(sb_idx * 8 + jc) * 17u;
      const simd<uint32_t, 16> b16(0, 1);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint8_t *bp = wbase.p + static_cast<size_t>(r) * row_bytes + blk_off;
        e[r] = bp[0];
        const simd<uint16_t, 16> q = simd<uint8_t, 16>(esimd::gather<uint8_t, 16>(bp + 1, b16));
        A.template select<16, 1>(r * 32) = lut.iselect(simd<uint16_t, 16>(q & 15u));
        A.template select<16, 1>(r * 32 + 16) = lut.iselect(simd<uint16_t, 16>(q >> 4));
      }
    }
    simd<uint32_t, 8> sbits = (e - 1u) << 23;
    sbits.merge(0x00200000u, e == 0u);
    sbits.merge(0x00400000u, e == 1u);
    simd<float, 8> sw = sbits.template bit_cast_view<float>();
    iq_dp_chunk_dpas<DecMxfp4Device, NT>(A, sw, simd<float, 8>(0.f), sb_slm, jc, n, acc);
  }
}

// Direct per-chunk Q3_K decoder (compact 14 B DOWN or native 110 B GATE_UP/DOWN):
// Eliminates wq[512], IqCtx, and iq_load_3bit super-block reconstruction (0 B spills at NT=8).
template <int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half_q3k(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb_slm, int n, SbChunks ch,
                           simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  const int sb_idx = b0 + HB;
  const int jc0 = DOWN ? ch.lo : 0;
  const int jc1 = DOWN ? ch.hi : kInt8ChunksPerSb;
  if constexpr (DOWN) {
    if (iq_compact_down<DecQ3k>(row_bytes)) {
      const int first = wbase.p[0];
      const int groups = row_bytes == 132u ? 9 : 18;
      const int header = row_bytes == 132u ? 6 : 8;
      simd<float, 8> d8;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint8_t *row = wbase.p + static_cast<size_t>(r) * row_bytes;
        const uint16_t du = *reinterpret_cast<const uint16_t *>(row + 2 + 2 * sb_idx);
        d8[r] = static_cast<float>(sycl::bit_cast<sycl::half>(du));
      }
      const simd<uint32_t, 8> lane(0, 1);
      const simd<uint32_t, 8> off16(0, 2);
#pragma unroll 1
      for (int jc = jc0; jc < jc1; ++jc) {
        const int gidx = sb_idx * 8 + jc - first;
        if (gidx < 0 || gidx >= groups) continue;
        simd<int32_t, 64> a_dw;
        simd<float, 8> sw, sw2;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const uint8_t *p = wbase.p + static_cast<size_t>(r) * row_bytes + header + 14 * gidx;
          simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), off16);
          const uint32_t hm_s = static_cast<uint32_t>(static_cast<uint16_t>(data[1])) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(data[2])) << 16);
          const uint32_t qs0_s = static_cast<uint32_t>(static_cast<uint16_t>(data[3])) |
                                 (static_cast<uint32_t>(static_cast<uint16_t>(data[4])) << 16);
          const uint32_t qs1_s = static_cast<uint32_t>(static_cast<uint16_t>(data[5])) |
                                 (static_cast<uint32_t>(static_cast<uint16_t>(data[6])) << 16);
          simd<uint32_t, 8> qs_v;
          qs_v.template select<4, 1>(0) = qs0_s;
          qs_v.template select<4, 1>(4) = qs1_s;
          const simd<uint32_t, 8> code =
              ((qs_v >> ((lane & 3u) * 2u)) & 0x03030303u) | (((simd<uint32_t, 8>(hm_s) >> lane) & 0x01010101u) << 2);
          simd<uint32_t, 8> signed_c = (code + 0x7c7c7c7cu) ^ 0x80808080u;
          a_dw.template select<8, 1>(r * 8) = signed_c.template bit_cast_view<int32_t>();
          const uint16_t ls = static_cast<uint16_t>(data[7]);
          const float d = static_cast<float>(d8[r]);
          sw[r] = (static_cast<float>(ls & 63u) - 32.f) * d;
          sw2[r] = (static_cast<float>(ls >> 8) - 32.f) * d;
        }
        iq_dp_chunk_dpas<DecQ3k, NT>(a_dw.template bit_cast_view<int8_t>(), sw, sw2, sb_slm, jc, n, acc);
      }
      return;
    }
  }
  constexpr bool kBaseMis2 = ((HB * DecQ3k::BX) & 2) != 0;
  const size_t sb_off = static_cast<size_t>(sb_idx) * DecQ3k::BX;
  simd<uint32_t, 64> hm8;
  simd<float, 8> d8;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
    if constexpr (!ODD) hm8.template select<8, 1>(r * 8) = iq_load_u32x8<kBaseMis2>(blk);
    else if (r & 1) hm8.template select<8, 1>(r * 8) = iq_load_u32x8<!kBaseMis2>(blk);
    else hm8.template select<8, 1>(r * 8) = iq_load_u32x8<kBaseMis2>(blk);
    const uint16_t du = *reinterpret_cast<const uint16_t *>(blk + DecQ3k::kD);
    d8[r] = static_cast<float>(sycl::bit_cast<sycl::half>(du));
  }
  simd<uint32_t, 64> qs8;
#pragma unroll 1
  for (int jc = jc0; jc < jc1; ++jc) {
    if (jc == jc0 || jc == 4) {
      const size_t qoff = static_cast<size_t>(DecQ3k::kQs + 32 * (jc / 4));
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
        if constexpr (!ODD) qs8.template select<8, 1>(r * 8) = iq_load_u32x8<kBaseMis2>(blk + qoff);
        else if (r & 1) qs8.template select<8, 1>(r * 8) = iq_load_u32x8<!kBaseMis2>(blk + qoff);
        else qs8.template select<8, 1>(r * 8) = iq_load_u32x8<kBaseMis2>(blk + qoff);
      }
    }
    simd<int32_t, 64> a_dw;
    simd<float, 8> sw, sw2;
    const int lo_off = DecQ3k::kScales + 2 * (jc & 3);
    const int hi_off = DecQ3k::kScales + 8 + 2 * (jc & 1);
    const int lo_sh = 4 * (jc / 4);
    const int hi_sh = 2 * (jc / 2);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
      auto codes = DecQ3k::unpack(simd<uint32_t, 8>(hm8.template select<8, 1>(r * 8)),
                                  simd<uint32_t, 8>(qs8.template select<8, 1>(r * 8)), jc);
      a_dw.template select<8, 1>(r * 8) = codes.template bit_cast_view<int32_t>();
      const uint32_t lo_w = *reinterpret_cast<const uint16_t *>(blk + lo_off);
      const uint32_t hi_w = *reinterpret_cast<const uint16_t *>(blk + hi_off);
      const uint32_t ls = ((lo_w >> lo_sh) & 0x0f0fu) | (((hi_w >> hi_sh) & 0x0303u) << 4);
      const float d = static_cast<float>(d8[r]);
      sw[r] = (static_cast<float>(ls & 63u) - 32.f) * d;
      sw2[r] = (static_cast<float>((ls >> 8) & 63u) - 32.f) * d;
    }
    iq_dp_chunk_dpas<DecQ3k, NT>(a_dw.template bit_cast_view<int8_t>(), sw, sw2, sb_slm, jc, n, acc);
  }
}

// Direct per-chunk IQ3_S decoder (compact 14 B DOWN or native 110 B GATE_UP/DOWN):
// 4 SIMD16 SLM grid gathers + SG=2 signs per chunk, zero wq[512]/IqCtx/iq_load_3bit (0 B spills at NT=8).
template <int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half_iq3s(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb_slm, int n, SbChunks ch,
                            simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  const int sb_idx = b0 + HB;
  const int jc0 = DOWN ? ch.lo : 0;
  const int jc1 = DOWN ? ch.hi : kInt8ChunksPerSb;
  const simd<uint16_t, 8> sh8(0, 1);
  if constexpr (DOWN) {
    if (iq_compact_down<DecIq3s>(row_bytes)) {
      const int first = wbase.p[0];
      const int groups = row_bytes == 132u ? 9 : 18;
      const int header = row_bytes == 132u ? 6 : 8;
      simd<float, 8> d8;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint8_t *row = wbase.p + static_cast<size_t>(r) * row_bytes;
        const uint16_t du = *reinterpret_cast<const uint16_t *>(row + 2 + 2 * sb_idx);
        d8[r] = static_cast<float>(sycl::bit_cast<sycl::half>(du));
      }
      const simd<uint32_t, 8> off16(0, 2);
#pragma unroll 1
      for (int jc = jc0; jc < jc1; ++jc) {
        const int gidx = sb_idx * 8 + jc - first;
        if (gidx < 0 || gidx >= groups) continue;
        simd<uint16_t, 64> idx64;
        simd<uint16_t, 32> sb32;
        simd<float, 8> sw;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const uint8_t *p = wbase.p + static_cast<size_t>(r) * row_bytes + header + 14 * gidx;
          simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), off16);
          simd<uint8_t, 16> bytes = data.template bit_cast_view<uint8_t>();
          const simd<uint16_t, 8> q8 = simd<uint8_t, 8>(bytes.template select<8, 1>(2));
          const uint16_t qh = static_cast<uint16_t>(static_cast<uint8_t>(bytes[14]));
          idx64.template select<8, 1>(r * 8) =
              q8 | (((simd<uint16_t, 8>(qh) >> sh8) & static_cast<uint16_t>(1)) << static_cast<uint16_t>(8));
          sb32.template select<4, 1>(r * 4) = simd<uint8_t, 4>(bytes.template select<4, 1>(10));
          sw[r] = (static_cast<float>(static_cast<uint8_t>(bytes[15])) * 2.f + 1.f) * static_cast<float>(d8[r]);
        }
        const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3s_grid), sb32);
        iq_dp_chunk_dpas<DecIq3s, NT>(A, sw, simd<float, 8>(0.f), sb_slm, jc, n, acc);
      }
      return;
    }
  }
  constexpr bool kBaseBlkMis2 = ((HB * DecIq3s::BX) & 2) != 0;
  constexpr bool kBaseQsMis2 = !kBaseBlkMis2;
  const size_t sb_off = static_cast<size_t>(sb_idx) * DecIq3s::BX;
  simd<float, 8> d8;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
    const uint16_t du = *reinterpret_cast<const uint16_t *>(blk);
    d8[r] = static_cast<float>(sycl::bit_cast<sycl::half>(du));
  }
#pragma unroll 1
  for (int jc = jc0; jc < jc1; ++jc) {
    simd<uint16_t, 64> idx64;
    simd<uint16_t, 32> sb32;
    simd<float, 8> sw;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
      simd<uint32_t, 2> q2;
      if constexpr (!ODD) q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
      else if (r & 1) q2 = iq_load_u32x2<!kBaseQsMis2>(blk + 2 + 8 * jc);
      else q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
      const simd<uint16_t, 8> q8 = simd<uint8_t, 8>(q2.template bit_cast_view<uint8_t>());
      const uint16_t qh = blk[66 + jc];
      idx64.template select<8, 1>(r * 8) =
          q8 | (((simd<uint16_t, 8>(qh) >> sh8) & static_cast<uint16_t>(1)) << static_cast<uint16_t>(8));
      const uint16_t *sp = reinterpret_cast<const uint16_t *>(blk + 74 + 4 * jc);
      simd<uint16_t, 2> sw16;
      sw16[0] = sp[0];
      sw16[1] = sp[1];
      sb32.template select<4, 1>(r * 4) = simd<uint8_t, 4>(sw16.template bit_cast_view<uint8_t>());
      const uint32_t ls = (static_cast<uint32_t>(blk[106 + (jc >> 1)]) >> (4 * (jc & 1))) & 15u;
      sw[r] = (static_cast<float>(ls) * 2.f + 1.f) * static_cast<float>(d8[r]);
    }
    const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3s_grid), sb32);
    iq_dp_chunk_dpas<DecIq3s, NT>(A, sw, simd<float, 8>(0.f), sb_slm, jc, n, acc);
  }
}

// Direct per-chunk IQ3_XXS decoder: skips dead DOWN chunks, zero wq[512]/IqCtx, 4 SIMD16 SLM gathers per chunk.
template <int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half_iq3xxs(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb_slm, int n, SbChunks ch,
                              simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  constexpr bool kBaseBlkMis2 = ((HB * DecIq3xxs::BX) & 2) != 0;
  constexpr bool kBaseQsMis2 = !kBaseBlkMis2;
  const int sb_idx = b0 + HB;
  const int jc0 = DOWN ? ch.lo : 0;
  const int jc1 = DOWN ? ch.hi : kInt8ChunksPerSb;
  const size_t sb_off = static_cast<size_t>(sb_idx) * DecIq3xxs::BX;
  simd<float, 8> d8;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
    const uint16_t du = *reinterpret_cast<const uint16_t *>(blk);
    d8[r] = static_cast<float>(sycl::bit_cast<sycl::half>(du));
  }
  const simd<uint32_t, 32> sh7 = (simd<uint32_t, 32>(0, 1) & 3u) * 7u;
#pragma unroll 1
  for (int jc = jc0; jc < jc1; ++jc) {
    simd<uint16_t, 64> idx64;
    simd<uint32_t, 8> aux8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
      simd<uint32_t, 2> q2;
      if constexpr (!ODD) q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
      else if (r & 1) q2 = iq_load_u32x2<!kBaseQsMis2>(blk + 2 + 8 * jc);
      else q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
      idx64.template select<8, 1>(r * 8) = simd<uint8_t, 8>(q2.template bit_cast_view<uint8_t>());
      const uint16_t *ap = reinterpret_cast<const uint16_t *>(blk + 66 + 4 * jc);
      aux8[r] = static_cast<uint32_t>(ap[0]) | (static_cast<uint32_t>(ap[1]) << 16);
    }
    const simd<uint32_t, 32> auxb = aux8.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> s7 = (auxb >> sh7) & 127u;
    const simd<uint16_t, 32> sb32 = s7 | ((esimd::cbit(s7) & 1u) << 7);
    const simd<float, 8> sw = (simd<float, 8>(aux8 >> 28u) + 0.5f) * (0.5f * d8);
    const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3xxs_grid), sb32);
    iq_dp_chunk_dpas<DecIq3xxs, NT>(A, sw, simd<float, 8>(0.f), sb_slm, jc, n, acc);
  }
}

// Generic 8-weight-row half for remaining formats (IQ1_S, IQ1_M, IQ2_*, IQ4_XS, Q4_K, Q6_K).
template <typename DEC, int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb, int n, SbChunks ch,
                       IqCtx &c, simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  constexpr int NS = DEC::NS;
  constexpr bool kMin = DEC::kType == IqType::q4_k;
  constexpr int kStart = (HB * DEC::BX) & ~3, o = (HB * DEC::BX) & 3;
  constexpr int NW = ODD ? (2 + DEC::BX + 3) / 4 : (o + DEC::BX + 3) / 4;
  const size_t off = static_cast<size_t>(b0) * DEC::BX + kStart;
  simd<int32_t, 8 * 64> wq;  // [8 weight rows][64 dwords of signed int8 weights]
  simd<float, 8 * 8> ws;     // [8 weight rows][8 chunk scales]
  simd<float, 8 * 8> extra;  // Q4_K minima or the second scale of each 32-group
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int oo = ODD && (r & 1) ? (o + 2) & 3 : o;  // constant once unrolled
    const ptrdiff_t at = static_cast<ptrdiff_t>(r * row_bytes + off) + (o - oo);
    simd<uint32_t, NW> raw;
    if constexpr (DOWN) raw = iq_load_down<DEC, 1, NW>(wbase.p + at + oo, row_bytes, b0 + HB, oo);
    else raw = iq_load<NW>(reinterpret_cast<const uint32_t *>(wbase.p + at));
    auto x8 = raw.template bit_cast_view<uint8_t>();
    auto x16 = raw.template bit_cast_view<uint16_t>();
    simd<int32_t, 64> w;
    simd<float, NS> sc;
    DEC::template weights<DEC::kTableBytes ? 3 : 1, 2>(x8, x16, oo, c, w, sc);
    wq.template select<64, 1>(r * 64) = w;
    if constexpr (NS == 16) {
      ws.template select<8, 1>(r * 8) = sc.template select<8, 2>(0);
      extra.template select<8, 1>(r * 8) = sc.template select<8, 2>(1);
    } else {
      ws.template select<8, 1>(r * 8) = sc;
      if constexpr (kMin) extra.template select<8, 1>(r * 8) = DEC::mins(x8, x16, oo);
    }
  }
  const int jc0 = DOWN ? ch.lo : 0;
  const int jc1 = DOWN ? ch.hi : kInt8ChunksPerSb;
#pragma unroll 1
  for (int jc = jc0; jc < jc1; ++jc) {
    simd<int32_t, 64> a_dw;  // 8 weight rows x 32 int8 (row-major)
#pragma unroll
    for (int m = 0; m < 8; ++m)
      a_dw.template select<8, 1>(m * 8) = wq.template select<8, 1>(m * 64 + jc * 8);
    const simd<int8_t, 256> A = a_dw.template bit_cast_view<int8_t>();
    simd<int8_t, 256> first_half;
    if constexpr (NS == 16) {
      // Preserve both 16-weight scales without requantizing the weights.
#pragma unroll
      for (int m = 0; m < 8; ++m) a_dw.template select<4, 1>(m * 8 + 4) = 0;
      first_half = a_dw.template bit_cast_view<int8_t>();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (t * 16 >= n) break;  // no B tile staged for an empty part of this expert's block
      const uint32_t tb = sb + static_cast<uint32_t>(t) * kInt8SbTileStride;
      const uint32_t ob = tb + static_cast<uint32_t>(jc) * kInt8TileBytes;
      simd<uint32_t, 128> bv;
      bv.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(ob);
      bv.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(ob + 256u);
      const simd<int8_t, 512> B = bv.template bit_cast_view<int8_t>();
      const simd<float, 16> sd = esimd::slm_block_load<float, 16>(tb + kInt8SbBBytes + static_cast<uint32_t>(jc) * 64u);
      simd<float, 16> asum;
      if constexpr (kMin) {
        // One row of ones sums each activation column for all eight Q4_K weight rows.
        const simd<int32_t, 16> sums =
            xmx::dpas<8, 1, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, simd<int8_t, 32>(1));
        asum = simd<float, 16>(sums) * sd;
      }
      simd<int32_t, 128> ci =
          xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, A);
      simd<int32_t, 128> first;
      if constexpr (NS == 16) {
        first = xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, first_half);
        ci -= first;
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float sw = ws[m * 8 + jc];
        const simd<float, 16> p = ci.template select<16, 1>(m * 16).read();
        auto dst = acc.template select<16, 1>(t * 128 + m * 16);
        if constexpr (NS == 16) {
#pragma clang fp contract(off) reassociate(off)
          const simd<float, 16> q = first.template select<16, 1>(m * 16).read();
          dst += q * (sd * sw) + p * (sd * static_cast<float>(extra[m * 8 + jc]));
        } else {
          dst += p * (sd * sw);
          if constexpr (kMin) dst -= asum * static_cast<float>(extra[m * 8 + jc]);
        }
      }
    }
  }
}

struct EmptyIqCtx {};

template <typename DEC>
inline constexpr bool kDirectChunkDec = DEC::kType == IqType::mxfp4 || DEC::kType == IqType::q3_k ||
                                        DEC::kType == IqType::iq3_s || DEC::kType == IqType::iq3_xxs;

template <typename DEC, int HB, int NT, bool ODD, bool DOWN, typename CTX>
inline void iq_dp_sb(IqTile w0, IqTile w1, uint32_t row_bytes, int b0, uint32_t sb, int n,
                     int k_lo, int k_hi, CTX &c, simd<float, NT * 128> &acc0,
                     simd<float, NT * 128> &acc1) SYCL_ESIMD_FUNCTION {
  const SbChunks ch = DOWN ? iq_sb_live_chunks(b0 + HB, k_lo, k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (!ch.any()) return;
  if constexpr (DEC::kType == IqType::mxfp4) {
    iq_dp_half_mxfp4<HB, NT, DOWN>(w0, row_bytes, b0, sb, n, ch, acc0);
    iq_dp_half_mxfp4<HB, NT, DOWN>(w1, row_bytes, b0, sb, n, ch, acc1);
  } else if constexpr (DEC::kType == IqType::q3_k) {
    iq_dp_half_q3k<HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, acc0);
    iq_dp_half_q3k<HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, acc1);
  } else if constexpr (DEC::kType == IqType::iq3_s) {
    iq_dp_half_iq3s<HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, acc0);
    iq_dp_half_iq3s<HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, acc1);
  } else if constexpr (DEC::kType == IqType::iq3_xxs) {
    iq_dp_half_iq3xxs<HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, acc0);
    iq_dp_half_iq3xxs<HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, acc1);
  } else {
    iq_dp_half<DEC, HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, c, acc0);
    iq_dp_half<DEC, HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, c, acc1);
  }
}

template <typename DEC, bool DOWN, int NT, bool ODD>
sycl::event iq_dp(sycl::queue &q, const IqDpArgs a, int nl, int tiles) {
  constexpr int P = DEC::BX % 4 ? 2 : 1;  // super-blocks per step (b0 even: its first byte is dword-aligned)
  constexpr int kMine = (NT * 16 + kTi - 1) / kTi;
  constexpr bool kDoubleBuf = (NT <= 4);
  constexpr uint32_t kBuf = NT * kInt8SbTileStride;
  constexpr uint32_t kTab = DEC::kTableBytes;
  constexpr uint32_t kSlmRaw = kTab + (kDoubleBuf ? 2u : 1u) * kBuf;
  constexpr uint32_t kSlmBytes = kSlmRaw < 4096u ? 4096u : kSlmRaw;
  static_assert(kSlmBytes <= 65536u, "moe_iq_rows SLM exceeds 64 KiB hardware limit");
  static_assert(P * DEC::BX % 4 == 0, "a step must be whole dwords");
  static_assert(!ODD || P == 2, "ODD requires blocks of 4 k + 2 bytes");
  return q.parallel_for<IqDpK<DEC, DOWN, NT, ODD>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * kTi}, {1, static_cast<size_t>(kTi)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int u = static_cast<int>(it.get_group(0)), tile = static_cast<int>(it.get_group(1)), j = static_cast<int>(it.get_local_id(1));
        if (u >= a.lst_n[0]) return;  // the whole work-group
        const simd<int32_t, 4> lp = esimd::block_load<int32_t, 4>(a.lst + static_cast<size_t>(u) * 4);
        const int e = lp[0], p0 = lp[1], n = lp[2];
        const uint8_t *blob = a.blobs[e];
        if (!blob || n <= 0) return;  // the other pass of a split call (null blob); uniform per work-group
        // the staged rows of this thread
        const bf16 *rp[kMine];
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
          const int r = j + i * kTi;
          if (r >= n) break;
          const int pos = p0 + r;
          const int xr = DOWN ? pos : a.rowmap[pos];
          rp[i] = a.src + static_cast<size_t>(xr) * a.src_ld;
        }
        // this thread's 16 weight rows: gate_up 8 gate + 8 up rows of h columns cb..cb+7; down rows cb..cb+15
        const int cb = (tile * kTi + j) * (DOWN ? 16 : 8);
        // The final TP8 gate tile has only 32 columns. Its inactive threads
        // still stage B and participate in every work-group barrier.
        const bool live = DOWN || cb < a.inter_c;
        const auto w0 = iq_tile<DEC>(blob + a.off0, live ? cb : 0, a.row_bytes, 0, a.packed);
        const auto w1 = iq_tile<DEC>(blob + (DOWN ? a.off0 : a.off1), live ? cb + (DOWN ? 8 : 0) : 0, a.row_bytes, 0, a.packed);
        std::conditional_t<kDirectChunkDec<DEC>, EmptyIqCtx, IqCtx> c;
        if constexpr (!kDirectChunkDec<DEC>) c = iq_ctx<DEC::kIL>();
        simd<float, NT * 128> acc0(0.f), acc1(0.f);  // [tile][weight row m][list row]: rows 0-7, rows 8-15
        const int NB = (a.K + kQK - 1) / kQK;
        if constexpr (kDoubleBuf) {
          iq_dp_stage<DEC::kIL, NT, DOWN>(rp, j, 0, kTab, n, a.k_lo, a.k_hi);
          if constexpr (kTab) iq_slm_table<DEC>(j, kTi);  // includes the first B barrier
          else esimd::barrier();
          for (int b0 = 0; b0 < NB; b0 += P) {
            const uint32_t sb0 = kTab + (b0 & 1) * kBuf, sb1 = kTab + ((b0 + 1) & 1) * kBuf;
            if (b0 + 1 < NB) iq_dp_stage<DEC::kIL, NT, DOWN>(rp, j, b0 + 1, sb1, n, a.k_lo, a.k_hi);
            if (live) iq_dp_sb<DEC, 0, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb0, n, a.k_lo, a.k_hi, c, acc0, acc1);
            esimd::barrier();  // super-block b0's SLM reads are done and b0 + 1 is staged
            if constexpr (P == 2) {
              if (b0 + 1 < NB) {  // DeepSeek's down: NB 5, the last pair has one super-block (uniform)
                if (b0 + 2 < NB) iq_dp_stage<DEC::kIL, NT, DOWN>(rp, j, b0 + 2, sb0, n, a.k_lo, a.k_hi);
                if (live) iq_dp_sb<DEC, 1, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb1, n, a.k_lo, a.k_hi, c, acc0, acc1);
                esimd::barrier();
              }
            }
          }
        } else {
          // Single-buffered SLM for NT=8 hot tiles (kTab + 36,864 B <= 45,056 B <= 64 KiB).
          if constexpr (kTab) iq_slm_table<DEC>(j, kTi);
          for (int b0 = 0; b0 < NB; b0 += P) {
            iq_dp_stage<DEC::kIL, NT, DOWN>(rp, j, b0, kTab, n, a.k_lo, a.k_hi);
            esimd::barrier();
            if (live) iq_dp_sb<DEC, 0, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, kTab, n, a.k_lo, a.k_hi, c, acc0, acc1);
            esimd::barrier();
            if constexpr (P == 2) {
              if (b0 + 1 < NB) {
                iq_dp_stage<DEC::kIL, NT, DOWN>(rp, j, b0 + 1, kTab, n, a.k_lo, a.k_hi);
                esimd::barrier();
                if (live) iq_dp_sb<DEC, 1, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, kTab, n, a.k_lo, a.k_hi, c, acc0, acc1);
                esimd::barrier();
              }
            }
          }
        }
        // C [m][list row] -> out rows p0 + t * 16 + row
        if constexpr (DOWN) {
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            if (t * 16 >= n) break;
            simd<bf16, 128> y0 = acc0.template select<128, 1>(t * 128), y1 = acc1.template select<128, 1>(t * 128);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
              simd<bf16, 16> v;
              v.template select<8, 1>(0) = y0.template select<8, 16>(r);
              v.template select<8, 1>(8) = y1.template select<8, 16>(r);
              if (t * 16 + r < n)
                esimd::block_store<uint32_t, 8>(reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + t * 16 + r) * a.out_ld + cb),
                                                v.template bit_cast_view<uint32_t>().read());
            }
          }
        } else {
          // Fused SwiGLU -> INT8 + fp32 scale directly into sc.h (64 B record per live 32-col group).
          // All kTi threads stay active for the SLM transpose barriers (even on partial TP8 tile 2).
          const int tile_col0 = tile * (kTi * 8);
          const int tile_live_cols = a.inter_c - tile_col0 < (kTi * 8) ? a.inter_c - tile_col0 : (kTi * 8);
          const int tile_groups = tile_live_cols / kInt8DpasK;
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            if (t * 16 >= n) break;
            if (live) {
              simd<float, 128> gb = simd<bf16, 128>(acc0.template select<128, 1>(t * 128));
              simd<float, 128> ub = simd<bf16, 128>(acc1.template select<128, 1>(t * 128));
              if (a.clamp > 0.f) {
                gb = esimd::min<float>(gb, simd<float, 128>(a.clamp));
                ub = esimd::max<float>(esimd::min<float>(ub, simd<float, 128>(a.clamp)), simd<float, 128>(-a.clamp));
              }
              simd<bf16, 128> hv = gb * esimd::inv(simd<float, 128>(1.f) + esimd::exp(-gb)) * ub;
#pragma unroll
              for (int r = 0; r < 16; ++r) {
                if (t * 16 + r < n) {
                  simd<bf16, 8> v = hv.template select<8, 16>(r);
                  esimd::slm_block_store<uint32_t, 4>(static_cast<uint32_t>((r * 128 + j * 8) * 2),
                                                      v.template bit_cast_view<uint32_t>().read());
                }
              }
            }
            esimd::barrier();
            const int r_abs = t * 16 + j;
            if (r_abs < n) {
              uint32_t *dst_row = reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + r_abs) * a.out_ld + a.hoff + tile_col0);
              for (int g = 0; g < tile_groups; ++g) {
                const simd<float, 32> vf = simd<bf16, 32>(esimd::slm_block_load<bf16, 32>(static_cast<uint32_t>((j * 128 + g * 32) * 2)));
                simd<int32_t, 8> q8;
                float d1 = 0.f;
                if (a.dn_il) iq_quant32_esimd<true>(vf, q8, d1);
                else iq_quant32_esimd<false>(vf, q8, d1);
                simd<uint32_t, kInt8HRecordU32> rec(0u);
                rec.template select<8, 1>(0) = q8.template bit_cast_view<uint32_t>().read();
                rec[8] = sycl::bit_cast<uint32_t>(d1);
                esimd::block_store<uint32_t, kInt8HRecordU32>(dst_row + g * kInt8HRecordU32, rec);
              }
            }
            esimd::barrier();
          }
          // DeepSeek: tile 0 zeros the pad columns of its staged rows (disjoint from [a.hoff, a.hoff + a.inter_c)).
          if (a.pad > 0 && tile == 0) {
#pragma unroll
            for (int i = 0; i < kMine; ++i) {
              const int r = j + i * kTi;
              if (r < n)
                for (int z = 0; z < a.pad; z += 32) {
                  const int col = iq_pad_column(z, a.hoff, a.inter_c);
                  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + r) * a.out_ld + col), simd<uint32_t, 16>(0u));
                }
            }
          }
        }
      });
}

template <typename DEC, bool DOWN, bool ODD>
sycl::event iq_dp_nt(sycl::queue &q, const IqDpArgs &a, int nl, int tiles, bool blocks, int blk_rows) {
  if (blocks && blk_rows != 32 && blk_rows != 64 && blk_rows != 128)
    throw std::invalid_argument("moe_iq_rows dpas: blocks of 32, 64 or 128 rows");
  if (DEC::kType != IqType::mxfp4 && (a.row_bytes % 4 != 0) != ODD) throw std::invalid_argument("moe_iq_rows dpas: the row size does not fit this kernel (dword rows, or ODD rows of 4 k + 2 bytes)");
  return !blocks           ? iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles)
         : blk_rows == 128 ? iq_dp<DEC, DOWN, 8, ODD>(q, a, nl, tiles)
         : blk_rows == 64  ? iq_dp<DEC, DOWN, 4, ODD>(q, a, nl, tiles)
                           : iq_dp<DEC, DOWN, 2, ODD>(q, a, nl, tiles);
}

template <bool DOWN>
sycl::event iq_dp_dispatch(IqType type, sycl::queue &q, const IqDpArgs &a, int nl, int tiles, bool blocks, int blk_rows) {
  return iq_dispatch(type, [&]<typename DEC>() {
    if constexpr (DEC::BX % 4 != 0) {
      if (a.row_bytes % 4 != 0) return iq_dp_nt<DEC, DOWN, true>(q, a, nl, tiles, blocks, blk_rows);
    }
    return iq_dp_nt<DEC, DOWN, false>(q, a, nl, tiles, blocks, blk_rows);
  });
}

}  // namespace

sycl::event moe_iq_rows_gate_up_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n, a.rowmap = sc.row;
  a.src = x, a.out = sc.h, a.K = s.hidden, a.src_ld = s.hidden, a.out_ld = l.dn_k();  // h rows: dn_k columns (GLM: inter_c)
  a.packed = l.mx_gu;
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.off0 = static_cast<uint32_t>(l.gate), a.off1 = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  a.hoff = l.h_off(s.card), a.pad = l.h_pad, a.inter_c = l.inter_c();
  a.k_lo = 0, a.k_hi = s.hidden;
  a.dn_il = l.dn == IqType::iq4_xs;
  if (!iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_gate_up_dpas: the card's 32-column groups must fit in the down window");
  const int tiles = (a.inter_c + kTi * 8 - 1) / (kTi * 8);
  return iq_dp_dispatch<false>(l.gu, q, a, max_lst, tiles, blocks, blk_rows);
}

sycl::event moe_iq_rows_down_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const MoeWeights &w, const MoeRowsScratch &sc, bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n, a.rowmap = nullptr;
  a.src = sc.h, a.out = sc.y, a.K = l.dn_k(), a.src_ld = l.dn_k(), a.out_ld = s.hidden;  // GLM: dn_k = inter_c
  a.packed = l.mx_dn;
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), a.off0 = static_cast<uint32_t>(l.down), a.off1 = 0;
  if (l.h_pad > 0 && !iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_down_dpas: the card's 32-column groups must fit in the down window");
  a.k_lo = l.h_pad > 0 ? l.h_off(s.card) : 0;
  a.k_hi = a.k_lo + l.inter_c();
  if (s.hidden % (kTi * 16)) throw std::invalid_argument("moe_iq_rows_down_dpas: hidden must be a multiple of 256");
  const int tiles = s.hidden / (kTi * 16);
  return iq_dp_dispatch<true>(l.dn, q, a, max_lst, tiles, blocks, blk_rows);
}

}  // namespace xenithium::kernels
