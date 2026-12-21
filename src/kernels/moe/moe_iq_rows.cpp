// Xenithium · moe_rows' routed experts over GGUF IQ card blobs on signed INT8 XMX DPAS (MoeShape::iq, prompts):
// gate_up and down of each block (MoeRowsScratch blk: <= 32, 64, or 128 list rows of one expert) or segment (seg: <= 16).
// Dispatch quantises each source row once into the unused down output. Gate/up reuses these codes for
// all picks and fuses SwiGLU -> 32 signed codes + one FP32 scale per live K32 group. Standalone list
// calls can still stage from BF16. Hot lists reuse each K32 weight chunk across two 64-row strips.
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

template <typename DEC, bool DOWN, int NT, bool ODD>
class IqDpK;
template <bool IL>
class IqRowsPrequantK;

namespace {

using namespace iqk;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using esimd::simd;
using bf16 = moe_bf16;

template <typename DEC>
inline constexpr bool kDirectChunkDec = DEC::kType == IqType::mxfp4 || DEC::kType == IqType::q3_k ||
                                        DEC::kType == IqType::iq3_s || DEC::kType == IqType::iq3_xxs ||
                                        DEC::kType == IqType::iq4_xs || DEC::kType == IqType::q4_k ||
                                        DEC::kType == IqType::q6_k;

// NT=8 assigns both banks to the same projection, one per 64-row
// strip. Dual-scale Q3_K/Q6_K also split the 64-row block into two
// 32-row strips to leave room for the second DPAS result.
template <typename DEC, int NT>
inline constexpr bool kSingleProjection = NT >= 8 || (NT == 4 && kDirectChunkDec<DEC> && DEC::NS == 16);

// Formats with a four-row chunk decoder. One weight read serves 256 rows.
// The other direct formats run a 256-row block as two NT=8 slices.
template <typename DEC>
inline constexpr bool kWideChunkDec = DEC::kType == IqType::mxfp4 || DEC::kType == IqType::iq3_xxs ||
                                      DEC::kType == IqType::iq3_s;

// NT=16 has eight tiles of 4 columns x 16 rows in each bank.
template <typename DEC, int NT>
inline constexpr int kBank = NT == 16 ? 512 : (kSingleProjection<DEC, NT> ? NT / 2 : NT) * 128;

struct IqDpArgs {
  const uint8_t *const *blobs;
  const int32_t *lst, *lst_n;  // blocks or segments: [u][4] = expert, first list position, rows, -
  const int32_t *rowmap;  // list position -> x row
  const bf16 *src;  // gate_up: x [m][H]; down: h [list position][HW]
  bf16 *out;  // gate_up: h [list position][HW]; down: y [list position][H]
  int K, src_ld, out_ld;  // k of the weights (gate_up: H; down: dn_k); row pitch of src and out
  bool packed, prequant;
  uint32_t row_bytes, off0, off1;  // gate_up: the gate and up rows; down: off0 = the down rows
  float clamp;
  int hoff, inter_c, pad;  // gate_up: live columns [hoff, hoff + inter_c), pad zeros split across the two ends
  int k_lo, k_hi;  // live K column window [k_lo, k_hi) (down skips zero-padded 32-column chunks outside this window)
  float *direct_y;
  const int32_t *single;
  const float *topw;
  bool accumulate, bins;
  bool dn_il;  // gate_up: interleave fused INT8 sc.h codes for IQ4_XS down (DecIq4xs::kIL)
};

// Store one aligned K256 at a time. Use the very same reduction tree and
// conversion as inline BF16 staging, including IQ4_XS pair order.
template <bool IL>
void prequant_x(sycl::queue &q, int rows, int hidden, const bf16 *x, uint32_t *out) {
  const int blocks = hidden / kQK;
  const auto items = static_cast<size_t>(blocks);
  const sycl::nd_range<2> grid({static_cast<size_t>(rows), items}, {1, items});
  q.parallel_for<IqRowsPrequantK<IL>>(grid, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_group(0)), sb = static_cast<int>(it.get_local_id(1));
    simd<int32_t, 64> codes;
    simd<float, 8> scales;
    iq_quant<1, IL>(x + static_cast<size_t>(row) * hidden + sb * kQK, codes, scales);
    auto *dst = out + iq_prequant_offset(row, blocks, sb);
    constexpr auto align4 = esimd::properties{esimd::alignment<4>};
    esimd::block_store<uint32_t, 64>(dst, codes.template bit_cast_view<uint32_t>().read(), align4);
    esimd::block_store<uint32_t, 8>(dst + 64, scales.template bit_cast_view<uint32_t>().read(), align4);
  });
}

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
// For down, translate absolute K to the first live record. No reads from the padding on either side.
template <bool IL, bool DOWN, int Mine>
inline void iq_dp_stage(const bf16 *const (&rp)[Mine], int j, int items, int sb, uint32_t buf, int n,
                        int k_lo, int k_hi, bool prequant) SYCL_ESIMD_FUNCTION {
  constexpr auto align4 = esimd::properties{esimd::alignment<4>};
  const SbChunks ch = DOWN ? iq_sb_live_chunks(sb, k_lo, k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (!ch.any()) return;
  const int k0 = sb * kQK;
#pragma unroll
  for (int i = 0; i < Mine; ++i) {
    const int r = j + i * items;
    if (r >= ((n + 15) & ~15)) break;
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
          // All eight groups are live. Two contiguous loads cover exactly 288 bytes.
          const auto *src = reinterpret_cast<const uint32_t *>(rp[i]) + (k0 - k_lo) / 32 * kInt8CompactWords;
          simd<uint32_t, kIqXWords> words;
          words.template select<64, 1>(0) = esimd::block_load<uint32_t, 64>(src, align4);
          words.template select<8, 1>(64) = esimd::block_load<uint32_t, 8>(src + 64, align4);
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            qu.template select<8, 1>(g * 8) = words.template select<8, 1>(g * kInt8CompactWords);
            d[g] = sycl::bit_cast<float>(static_cast<uint32_t>(words[g * kInt8CompactWords + 8]));
          }
        } else if (prequant) {
          const auto *src = reinterpret_cast<const uint32_t *>(rp[i]) + sb * kIqXWords;
          qu = esimd::block_load<uint32_t, 64>(src, align4);
          simd<uint32_t, 8> bits = esimd::block_load<uint32_t, 8>(src + 64, align4);
          d = bits.template bit_cast_view<float>();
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
          const int group = (k0 - k_lo) / 32 + jc;
          const auto *src = reinterpret_cast<const uint32_t *>(rp[i]) + group * kInt8CompactWords;
          q8u = esimd::block_load<uint32_t, 8>(src, align4);
          d1 = sycl::bit_cast<float>(src[8]);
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
    simd<uint32_t, 9> raw;
    raw.template select<8, 1>(0) = esimd::block_load<uint32_t, 8>(p32, kAlign4);
    raw[8] = p32[8];
    simd<uint16_t, 16> h = raw.template bit_cast_view<uint16_t>().template select<16, 1>(1);
    return h.template bit_cast_view<uint32_t>().read();
  }
}

template <bool Misaligned2>
inline simd<uint32_t, 2> iq_load_u32x2(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
  if constexpr (!Misaligned2) {
    return esimd::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t *>(p), kAlign4);
  } else {
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p - 2);
    simd<uint32_t, 3> raw;
    raw.template select<2, 1>(0) = esimd::block_load<uint32_t, 2>(p32, kAlign4);
    raw[2] = p32[2];
    simd<uint16_t, 4> h = raw.template bit_cast_view<uint16_t>().template select<4, 1>(1);
    return h.template bit_cast_view<uint32_t>().read();
  }
}

// iq_dp_stage for NT=16: K32 chunks [4 Half, 4 Half + 4) of the super-block, in tiles of kInt8WideTileStride bytes.
// ch holds the live chunks of this half. The decoder reads no other chunk.
template <bool IL, bool DOWN, int Half, int Mine>
inline void iq_dp_stage_wide(const bf16 *const (&rp)[Mine], int j, int items, int sb, uint32_t buf, int n,
                             int k_lo, SbChunks ch, bool prequant) SYCL_ESIMD_FUNCTION {
  constexpr auto align4 = esimd::properties{esimd::alignment<4>};
  constexpr int c0 = Half * kInt8WideChunks;
#pragma unroll
  for (int i = 0; i < Mine; ++i) {
    const int r = j + i * items;
    if (r >= ((n + 15) & ~15)) break;
    const uint32_t base = buf + static_cast<uint32_t>(r / 16) * kInt8WideTileStride + static_cast<uint32_t>(r % 16) * 4u;
    simd<uint32_t, 32> qu(0u);
    simd<float, 4> d(0.f);
    if (r < n) {
      if constexpr (DOWN) {
        const auto *src = reinterpret_cast<const uint32_t *>(rp[i]);
        const int g0 = sb * kInt8ChunksPerSb - k_lo / kInt8DpasK;  // live record of chunk 0, negative before the window
        if (ch.count() == kInt8WideChunks) {
          const auto *p = src + (g0 + c0) * kInt8CompactWords;
          simd<uint32_t, 4 * kInt8CompactWords> words;
          words.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(p, align4);
          words.template select<4, 1>(32) = esimd::block_load<uint32_t, 4>(p + 32, align4);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            qu.template select<8, 1>(g * 8) = words.template select<8, 1>(g * kInt8CompactWords);
            d[g] = sycl::bit_cast<float>(static_cast<uint32_t>(words[g * kInt8CompactWords + 8]));
          }
        } else {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            if (c0 + g < ch.lo || c0 + g >= ch.hi) continue;
            const auto *p = src + (g0 + c0 + g) * kInt8CompactWords;
            qu.template select<8, 1>(g * 8) = esimd::block_load<uint32_t, 8>(p, align4);
            d[g] = sycl::bit_cast<float>(p[8]);
          }
        }
      } else if (prequant) {
        const auto *src = reinterpret_cast<const uint32_t *>(rp[i]) + sb * kIqXWords;
        qu = esimd::block_load<uint32_t, 32>(src + Half * 32, align4);
        simd<uint32_t, 4> bits = esimd::block_load<uint32_t, 4>(src + 64 + Half * 4, align4);
        d = bits.template bit_cast_view<float>();
      } else {
        simd<int32_t, 64> q;
        simd<float, 8> d8;
        iq_quant<1, IL>(rp[i] + sb * kQK, q, d8);
        qu = q.template bit_cast_view<uint32_t>().template select<32, 1>(Half * 32);
        d = d8.template select<4, 1>(Half * 4);
      }
    }
    esimd::slm_scatter<uint32_t, 32>(simd<uint32_t, 32>(0, 64) + base, qu);
    esimd::slm_scatter<float, 4>(simd<uint32_t, 4>(0, 64) + (base + kInt8WideBBytes), d);
  }
}

// Multiply/mask sign application (SG=2, zero IqCtx registers) for 64 magnitude dwords and 32 sign bytes.
template <int R>
inline simd<int8_t, R * 32> iq_apply_signs_sg2(simd<uint32_t, R * 8> grid, simd<uint16_t, R * 4> sb32) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, R * 8> sn;
  sn.template select<R * 4, 2>(0) = sb32 & static_cast<uint16_t>(0xF);
  sn.template select<R * 4, 2>(1) = sb32 >> static_cast<uint16_t>(4);
  const simd<uint32_t, R * 8> b = (simd<uint32_t, R * 8>(sn) * 0x00204081u) & 0x01010101u;
  simd<uint32_t, R * 8> w = (grid ^ (b * 0xFFu)) + b;
  return w.template bit_cast_view<int8_t>();
}

// Keep only one K32 of each eight-output half live. The two DPAS chains
// share the same 512-byte B operand and its 64 bytes of activation scales.
// R weight rows: eight, or four for NT=16.
template <int R>
struct IqChunkRows {
  simd<int8_t, R * 32> codes;
  simd<float, R> scale, extra;  // second scale (NS=16) or Q4_K minimum
};
using IqChunk = IqChunkRows<8>;

template <typename DEC, int NT, int R>
inline void iq_dp_accumulate(const IqChunkRows<R> &a, const simd<int8_t, 512> &B, simd<float, 16> sd,
                             simd<float, 16> asum, int t, simd<float, NT * R * 16> &acc) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  auto ci = xmx::dpas<8, R, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, a.codes);
  simd<int32_t, R * 16> first;
  if constexpr (DEC::NS == 16) {
    simd<int8_t, R * 32> low = a.codes;
#pragma unroll
    for (int m = 0; m < R; ++m) low.template select<16, 1>(m * 32 + 16) = 0;
    first = xmx::dpas<8, R, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, low);
    ci -= first;
  }
  if constexpr (DEC::NS == 8 && DEC::kType != IqType::q4_k) {
    // Two adjacent weight rows share sd. Issue a 32-lane conversion
    // and multiply-add, preserving the original FP32 scale product.
#pragma unroll
    for (int m = 0; m < R; m += 2) {
      simd<float, 32> scale;
      scale.template select<16, 1>(0) = sd * static_cast<float>(a.scale[m]);
      scale.template select<16, 1>(16) = sd * static_cast<float>(a.scale[m + 1]);
      const simd<float, 32> p = ci.template select<32, 1>(m * 16).read();
      acc.template select<32, 1>(t * R * 16 + m * 16) += p * scale;
    }
  } else {
#pragma unroll
    for (int m = 0; m < R; ++m) {
      const float s0 = static_cast<float>(a.scale[m]);
      const simd<float, 16> p = ci.template select<16, 1>(m * 16).read();
      auto dst = acc.template select<16, 1>(t * R * 16 + m * 16);
      if constexpr (DEC::NS == 16) {
#pragma clang fp contract(off) reassociate(off)
        const simd<float, 16> q = first.template select<16, 1>(m * 16).read();
        dst += q * (sd * s0) + p * (sd * static_cast<float>(a.extra[m]));
      } else {
        dst += p * (sd * s0);
        dst -= asum * static_cast<float>(a.extra[m]);
      }
    }
  }
}

// jc counts from the first chunk in the SLM tile. An NT=16 tile (R=4) holds four chunks.
template <typename DEC, int NT, bool SINGLE, int R>
inline void iq_dp_strip(const IqChunkRows<R> &lo, const IqChunkRows<R> &hi, uint32_t sb, int jc, int n,
                       simd<float, NT * R * 16> &acc0, simd<float, NT * R * 16> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr uint32_t stride = R == 4 ? kInt8WideTileStride : kInt8SbTileStride;
  constexpr uint32_t scales = R == 4 ? kInt8WideBBytes : kInt8SbBBytes;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t * 16 >= n) break;
    const uint32_t tb = sb + static_cast<uint32_t>(t) * stride;
    const uint32_t ob = tb + static_cast<uint32_t>(jc) * kInt8TileBytes;
    simd<uint32_t, 128> bv;
    bv.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(ob);
    bv.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(ob + 256u);
    const simd<int8_t, 512> B = bv.template bit_cast_view<int8_t>();
    const simd<float, 16> sd = esimd::slm_block_load<float, 16>(tb + scales + static_cast<uint32_t>(jc) * 64u);
    simd<float, 16> asum(0.f);
    if constexpr (DEC::kType == IqType::q4_k) {
      const auto sums = xmx::dpas<8, 1, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
          B, simd<int8_t, 32>(1));
      asum = simd<float, 16>(sums) * sd;
    }
    iq_dp_accumulate<DEC, NT>(lo, B, sd, asum, t, acc0);
    if constexpr (!SINGLE) iq_dp_accumulate<DEC, NT>(hi, B, sd, asum, t, acc1);
  }
}

template <typename DEC, int NT>
inline void iq_dp_pair(const IqChunk &lo, const IqChunk &hi, uint32_t sb, int jc, int n,
                       simd<float, kBank<DEC, NT>> &acc0, simd<float, kBank<DEC, NT>> &acc1) SYCL_ESIMD_FUNCTION {
  if constexpr (kSingleProjection<DEC, NT>) {
    constexpr int strip = NT / 2;
    iq_dp_strip<DEC, strip, true>(lo, lo, sb, jc, n, acc0, acc0);
    iq_dp_strip<DEC, strip, true>(lo, lo, sb + strip * kInt8SbTileStride, jc, n - strip * 16, acc1, acc1);
  } else {
    iq_dp_strip<DEC, NT, false>(lo, hi, sb, jc, n, acc0, acc1);
  }
}

template <int R = 8>
inline simd<float, R> iq_dp_scales(IqTile w, uint32_t stride, size_t off) SYCL_ESIMD_FUNCTION {
  simd<float, R> d;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const auto bits = *reinterpret_cast<const uint16_t *>(w.p + static_cast<size_t>(r) * stride + off);
    d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(bits));
  }
  return d;
}

// Each half stays within one 32-row MX panel, even on a partial down tile.
template <int R = 8>
inline IqChunkRows<R> iq_chunk_mx(IqTile wbase, const MxPanel &panel, uint32_t row_bytes, int sb_idx, int jc,
                           simd<int16_t, 16> lut) SYCL_ESIMD_FUNCTION {
  simd<int8_t, R * 32> A;
  simd<uint32_t, R> e;
  if (wbase.packed) {
    e = mx_scales<R>(panel, simd<uint32_t, R>(panel.first + static_cast<uint32_t>(jc), panel.width));
#pragma unroll
    for (int r = 0; r < R; ++r) {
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
    for (int r = 0; r < R; ++r) {
      const uint8_t *bp = wbase.p + static_cast<size_t>(r) * row_bytes + blk_off;
      e[r] = bp[0];
      const simd<uint16_t, 16> q = simd<uint8_t, 16>(esimd::gather<uint8_t, 16>(bp + 1, b16));
      A.template select<16, 1>(r * 32) = lut.iselect(simd<uint16_t, 16>(q & 15u));
      A.template select<16, 1>(r * 32 + 16) = lut.iselect(simd<uint16_t, 16>(q >> 4));
    }
  }
  return {A, mx_half_scales(e), simd<float, R>(0.f)};
}

// Compact Q3_K and IQ3_S store 14 bytes for each live group. The first
// two bytes of the load precede the group and always lie in the row.
inline IqChunk iq_compact_q3k(IqTile wbase, uint32_t row_bytes, int header, int gidx,
                              simd<float, 8> d8) SYCL_ESIMD_FUNCTION {
  const simd<uint16_t, 8> off16(0, 2);
  const simd<uint32_t, 8> lane(0, 1);
  simd<int32_t, 64> a_dw;
  simd<float, 8> sw, sw2;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint8_t *p = wbase.p + static_cast<size_t>(r) * row_bytes + header + 14 * gidx;
    simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), off16);
    simd<uint16_t, 6> words = data.template select<6, 1>(1);
    auto planes = words.template bit_cast_view<uint32_t>();
    const uint32_t hm_s = static_cast<uint32_t>(planes[0]);
    simd<uint32_t, 8> qs_v;
    qs_v.template select<4, 1>(0) = static_cast<uint32_t>(planes[1]);
    qs_v.template select<4, 1>(4) = static_cast<uint32_t>(planes[2]);
    const simd<uint32_t, 8> code =
        ((qs_v >> ((lane & 3u) * 2u)) & 0x03030303u) | (((simd<uint32_t, 8>(hm_s) >> lane) & 0x01010101u) << 2);
    simd<uint32_t, 8> signed_c = (code + 0x7c7c7c7cu) ^ 0x80808080u;
    a_dw.template select<8, 1>(r * 8) = signed_c.template bit_cast_view<int32_t>();
    const uint16_t ls = static_cast<uint16_t>(data[7]);
    const float d = static_cast<float>(d8[r]);
    sw[r] = (static_cast<float>(ls & 63u) - 32.f) * d;
    sw2[r] = (static_cast<float>(ls >> 8) - 32.f) * d;
  }
  return {a_dw.template bit_cast_view<int8_t>().read(), sw, sw2};
}

template <int R>
inline IqChunkRows<R> iq_compact_iq3s(IqTile wbase, uint32_t row_bytes, int header, int gidx,
                               simd<float, R> d8) SYCL_ESIMD_FUNCTION {
  const simd<uint16_t, 8> off16(0, 2);
  const simd<uint16_t, 8> sh8(0, 1);
  simd<uint16_t, R * 8> idx64;
  simd<uint16_t, R * 4> sb32;
  simd<float, R> levels;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint8_t *p = wbase.p + static_cast<size_t>(r) * row_bytes + header + 14 * gidx;
    simd<uint16_t, 8> data = esimd::gather<uint16_t, 8>(reinterpret_cast<const uint16_t *>(p - 2), off16);
    simd<uint8_t, 16> bytes = data.template bit_cast_view<uint8_t>();
    const simd<uint16_t, 8> q8 = simd<uint8_t, 8>(bytes.template select<8, 1>(2));
    const uint16_t qh = static_cast<uint16_t>(static_cast<uint8_t>(bytes[14]));
    idx64.template select<8, 1>(r * 8) =
        q8 | (((simd<uint16_t, 8>(qh) >> sh8) & static_cast<uint16_t>(1)) << static_cast<uint16_t>(8));
    sb32.template select<4, 1>(r * 4) = simd<uint8_t, 4>(bytes.template select<4, 1>(10));
    levels[r] = static_cast<float>(static_cast<uint8_t>(bytes[15]));
  }
  const simd<int8_t, R * 32> A = iq_apply_signs_sg2<R>(iq_lookup32<3, R * 8>(idx64, iq::iq3s_grid), sb32);
  return {A, iq3s_scale<R>(levels, d8), simd<float, R>(0.f)};
}

// A native Q3_K mask covers eight chunks. Refresh low bits only at
// the first live chunk and at the boundary between the two 128-value groups.
template <bool MIS2, bool ODD>
inline simd<uint32_t, 64> iq_dp_load8(IqTile w, uint32_t stride, size_t off) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 64> v;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const auto *src = w.p + static_cast<size_t>(r) * stride + off;
    if (ODD && (r & 1)) v.template select<8, 1>(r * 8) = iq_load_u32x8<!MIS2>(src);
    else v.template select<8, 1>(r * 8) = iq_load_u32x8<MIS2>(src);
  }
  return v;
}

inline IqChunk iq_chunk_q3k(IqTile wbase, uint32_t row_bytes, size_t sb_off, int jc, simd<float, 8> d8,
                            simd<uint32_t, 64> hm8, simd<uint32_t, 64> qs8) SYCL_ESIMD_FUNCTION {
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
  return {a_dw.template bit_cast_view<int8_t>().read(), sw, sw2};
}

template <int HB, bool ODD, int R>
inline IqChunkRows<R> iq_chunk_iq3s(IqTile wbase, uint32_t row_bytes, size_t sb_off, int jc,
                             simd<float, R> d8) SYCL_ESIMD_FUNCTION {
  constexpr bool kBaseQsMis2 = ((HB * DecIq3s::BX) & 2) == 0;
  const simd<uint16_t, 8> sh8(0, 1);
  simd<uint16_t, R * 8> idx64;
  simd<uint16_t, R * 4> sb32;
  simd<float, R> levels;
#pragma unroll
  for (int r = 0; r < R; ++r) {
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
    levels[r] = static_cast<float>(ls);
  }
  const simd<int8_t, R * 32> A = iq_apply_signs_sg2<R>(iq_lookup32<3, R * 8>(idx64, iq::iq3s_grid), sb32);
  return {A, iq3s_scale<R>(levels, d8), simd<float, R>(0.f)};
}

template <int HB, bool ODD, int R>
inline IqChunkRows<R> iq_chunk_iq3xxs(IqTile wbase, uint32_t row_bytes, size_t sb_off, int jc,
                               simd<float, R> d8) SYCL_ESIMD_FUNCTION {
  constexpr bool kBaseQsMis2 = ((HB * DecIq3xxs::BX) & 2) == 0;
  const simd<uint32_t, R * 4> sh7 = (simd<uint32_t, R * 4>(0, 1) & 3u) * 7u;
  simd<uint16_t, R * 8> idx64;
  simd<uint32_t, R> aux8;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint8_t *blk = wbase.p + static_cast<size_t>(r) * row_bytes + sb_off;
    simd<uint32_t, 2> q2;
    if constexpr (!ODD) q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
    else if (r & 1) q2 = iq_load_u32x2<!kBaseQsMis2>(blk + 2 + 8 * jc);
    else q2 = iq_load_u32x2<kBaseQsMis2>(blk + 2 + 8 * jc);
    idx64.template select<8, 1>(r * 8) = simd<uint8_t, 8>(q2.template bit_cast_view<uint8_t>());
    const auto *ap = reinterpret_cast<const uint16_t *>(blk + 66 + 4 * jc);
    simd<uint16_t, 2> pair;
    pair[0] = ap[0];
    pair[1] = ap[1];
    auto bits = pair.template bit_cast_view<uint32_t>();
    aux8[r] = static_cast<uint32_t>(bits[0]);
  }
  const simd<uint32_t, R * 4> auxb = aux8.template replicate_vs_w_hs<R, 1, 4, 0>(0);
  const simd<uint32_t, R * 4> s7 = (auxb >> sh7) & 127u;
  const simd<uint16_t, R * 4> sb32 = s7 | ((esimd::cbit(s7) & 1u) << 7);
  const simd<float, R> sw = (simd<float, R>(aux8 >> 28u) + 0.5f) * (0.5f * d8);
  const simd<int8_t, R * 32> A = iq_apply_signs_sg2<R>(iq_lookup32<3, R * 8>(idx64, iq::iq3xxs_grid), sb32);
  return {A, sw, simd<float, R>(0.f)};
}

// Q4_K shares packed bytes for adjacent K32 chunks. Extract the exact
// scale and minimum for the current chunk without expanding 256 weights.
inline IqChunk iq_chunk_q4k(IqTile w, uint32_t stride, size_t off, int jc) SYCL_ESIMD_FUNCTION {
  IqChunk a;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const auto *blk = w.p + static_cast<size_t>(r) * stride + off;
    const auto *d = reinterpret_cast<const uint16_t *>(blk);
    uint32_t scale, minval;
    iq_q4k_fields(blk + iq::kQ4kScales, jc, scale, minval);
    a.scale[r] = static_cast<float>(scale) * static_cast<float>(sycl::bit_cast<sycl::half>(d[0]));
    a.extra[r] = static_cast<float>(minval) * static_cast<float>(sycl::bit_cast<sycl::half>(d[1]));
    const auto codes = iq_load_u32x8<false>(blk + iq::kQ4kQs + 32 * (jc / 2));
    auto q = iq_q4k_codes(codes, jc);
    a.codes.template select<32, 1>(32 * r) = q.template bit_cast_view<int8_t>();
  }
  return a;
}

template <int HB, bool ODD>
inline IqChunk iq_chunk_q6k(IqTile w, uint32_t stride, size_t off, int jc) SYCL_ESIMD_FUNCTION {
  constexpr bool mis2 = ((HB * DecQ6k::BX) & 2) != 0;
  IqChunk a;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const auto *blk = w.p + static_cast<size_t>(r) * stride + off;
    const auto *lo = blk + iq::kQ6kQl + 64 * (jc / 4) + 32 * (jc & 1);
    const auto *hi = blk + iq::kQ6kQh + 32 * (jc / 4);
    simd<uint32_t, 8> ql, qh;
    if (ODD && (r & 1)) {
      ql = iq_load_u32x8<!mis2>(lo);
      qh = iq_load_u32x8<!mis2>(hi);
    } else {
      ql = iq_load_u32x8<mis2>(lo);
      qh = iq_load_u32x8<mis2>(hi);
    }
    auto q = iq_q6k_codes(ql, qh, jc);
    a.codes.template select<32, 1>(32 * r) = q.template bit_cast_view<int8_t>();
    const auto *sc = reinterpret_cast<const int8_t *>(blk + iq::kQ6kScales + 2 * jc);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t *>(blk + iq::kQ6kD)));
    a.scale[r] = static_cast<float>(sc[0]) * d;
    a.extra[r] = static_cast<float>(sc[1]) * d;
  }
  return a;
}

// Generic 8-weight-row half for remaining formats (IQ1_S, IQ1_M, IQ2_*).
template <typename DEC, int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half(IqTile wbase, uint32_t row_bytes, int b0, uint32_t sb, int n, SbChunks ch,
                       IqCtx &c, simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  constexpr int NS = DEC::NS;
  constexpr int kStart = (HB * DEC::BX) & ~3, o = (HB * DEC::BX) & 3;
  constexpr int NW = ODD ? (2 + DEC::BX + 3) / 4 : (o + DEC::BX + 3) / 4;
  const size_t off = static_cast<size_t>(b0) * DEC::BX + kStart;
  simd<int32_t, 8 * 64> wq;  // [8 weight rows][64 dwords of signed int8 weights]
  simd<float, 8 * 8> ws;     // [8 weight rows][8 chunk scales]
  simd<float, 8 * 8> extra;  // second scale of each 32-group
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
        }
      }
    }
  }
}

struct EmptyIqCtx {};

template <typename DEC, int HB, int NT, bool ODD, bool DOWN, typename CTX>
inline void iq_dp_sb(IqTile w0, IqTile w1, uint32_t row_bytes, int b0, uint32_t sb, int n,
                     int k_lo, int k_hi, CTX &c, simd<float, kBank<DEC, NT>> &acc0,
                     simd<float, kBank<DEC, NT>> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr bool paired = !kSingleProjection<DEC, NT>;
  const SbChunks ch = DOWN ? iq_sb_live_chunks(b0 + HB, k_lo, k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (!ch.any()) return;
  const int index = b0 + HB;
  const size_t off = static_cast<size_t>(index) * DEC::BX;
  if constexpr (DEC::kType == IqType::mxfp4) {
    simd<int16_t, 16> lut;
#pragma unroll
    for (int i = 0; i < 16; ++i) lut[i] = DecMxfp4Device::values[i];
    MxPanel p0{}, p1{};
    if (w0.packed) {
      p0 = mx_panel(w0, row_bytes, index);
      if constexpr (paired) p1 = mx_panel(w1, row_bytes, index);
    }
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      auto lo = iq_chunk_mx(w0, p0, row_bytes, index, j, lut);
      IqChunk hi;
      if constexpr (paired) hi = iq_chunk_mx(w1, p1, row_bytes, index, j, lut);
      iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
    }
  } else if constexpr (DEC::kType == IqType::iq4_xs) {
    const auto h0 = iq4xs_header(w0, row_bytes, off);
    Iq4xsHeader h1;
    if constexpr (paired) h1 = iq4xs_header(w1, row_bytes, off);
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      auto lo = iq4xs_chunk<IqChunk>(w0, row_bytes, off, j, h0);
      IqChunk hi;
      if constexpr (paired) hi = iq4xs_chunk<IqChunk>(w1, row_bytes, off, j, h1);
      iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
    }
  } else if constexpr (DEC::kType == IqType::q3_k || DEC::kType == IqType::iq3_s) {
    if constexpr (DOWN) {
      if (iq_compact_down<DEC>(row_bytes)) {
        const int first = w0.p[0], groups = row_bytes == 132u ? 9 : 18;
        const int header = row_bytes == 132u ? 6 : 8;
        const auto d0 = iq_dp_scales(w0, row_bytes, 2 + 2 * index);
        simd<float, 8> d1;
        if constexpr (paired) d1 = iq_dp_scales(w1, row_bytes, 2 + 2 * index);
#pragma unroll 1
        for (int j = ch.lo; j < ch.hi; ++j) {
          const int g = index * 8 + j - first;
          if (g < 0 || g >= groups) continue;
          if constexpr (DEC::kType == IqType::q3_k) {
            auto lo = iq_compact_q3k(w0, row_bytes, header, g, d0);
            IqChunk hi;
            if constexpr (paired) hi = iq_compact_q3k(w1, row_bytes, header, g, d1);
            iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
          } else {
            auto lo = iq_compact_iq3s(w0, row_bytes, header, g, d0);
            IqChunk hi;
            if constexpr (paired) hi = iq_compact_iq3s(w1, row_bytes, header, g, d1);
            iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
          }
        }
        return;
      }
    }
    if constexpr (DEC::kType == IqType::q3_k) {
      constexpr bool mis2 = ((HB * DEC::BX) & 2) != 0;
      const auto hm0 = iq_dp_load8<mis2, ODD>(w0, row_bytes, off);
      simd<uint32_t, 64> hm1;
      if constexpr (paired) hm1 = iq_dp_load8<mis2, ODD>(w1, row_bytes, off);
      const auto d0 = iq_dp_scales(w0, row_bytes, off + DecQ3k::kD);
      simd<float, 8> d1;
      if constexpr (paired) d1 = iq_dp_scales(w1, row_bytes, off + DecQ3k::kD);
      simd<uint32_t, 64> qs0, qs1;
#pragma unroll 1
      for (int j = ch.lo; j < ch.hi; ++j) {
        if (j == ch.lo || j == 4) {
          const size_t qs = off + DecQ3k::kQs + 32 * (j / 4);
          qs0 = iq_dp_load8<mis2, ODD>(w0, row_bytes, qs);
          if constexpr (paired) qs1 = iq_dp_load8<mis2, ODD>(w1, row_bytes, qs);
        }
        auto lo = iq_chunk_q3k(w0, row_bytes, off, j, d0, hm0, qs0);
        IqChunk hi;
        if constexpr (paired) hi = iq_chunk_q3k(w1, row_bytes, off, j, d1, hm1, qs1);
        iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
      }
    } else {
      const auto d0 = iq_dp_scales(w0, row_bytes, off);
      simd<float, 8> d1;
      if constexpr (paired) d1 = iq_dp_scales(w1, row_bytes, off);
#pragma unroll 1
      for (int j = ch.lo; j < ch.hi; ++j) {
        auto lo = iq_chunk_iq3s<HB, ODD>(w0, row_bytes, off, j, d0);
        IqChunk hi;
        if constexpr (paired) hi = iq_chunk_iq3s<HB, ODD>(w1, row_bytes, off, j, d1);
        iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
      }
    }
  } else if constexpr (DEC::kType == IqType::iq3_xxs) {
    const auto d0 = iq_dp_scales(w0, row_bytes, off);
    simd<float, 8> d1;
    if constexpr (paired) d1 = iq_dp_scales(w1, row_bytes, off);
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      auto lo = iq_chunk_iq3xxs<HB, ODD>(w0, row_bytes, off, j, d0);
      IqChunk hi;
      if constexpr (paired) hi = iq_chunk_iq3xxs<HB, ODD>(w1, row_bytes, off, j, d1);
      iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
    }
  } else if constexpr (DEC::kType == IqType::q4_k || DEC::kType == IqType::q6_k) {
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      if constexpr (DEC::kType == IqType::q4_k) {
        auto lo = iq_chunk_q4k(w0, row_bytes, off, j);
        IqChunk hi;
        if constexpr (paired) hi = iq_chunk_q4k(w1, row_bytes, off, j);
        iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
      } else {
        auto lo = iq_chunk_q6k<HB, ODD>(w0, row_bytes, off, j);
        IqChunk hi;
        if constexpr (paired) hi = iq_chunk_q6k<HB, ODD>(w1, row_bytes, off, j);
        iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
      }
    }
  } else {
    iq_dp_half<DEC, HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, c, acc0);
    iq_dp_half<DEC, HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, c, acc1);
  }
}

// One half of a super-block for NT=16: stage it, then run four weight rows against up to 256 activations.
// Only live items decode, but every item stages. An empty half is empty for the whole work-group.
template <typename DEC, int HB, bool ODD, bool DOWN, int Half, int Mine>
inline void iq_dp_wide_half(const bf16 *const (&rp)[Mine], int j, int items, const IqDpArgs &a, IqTile w, bool live,
                            int sb, uint32_t buf, int n, const MxPanel &panel, simd<int16_t, 16> lut, simd<float, 4> d,
                            simd<float, 512> &acc0, simd<float, 512> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr int c0 = Half * kInt8WideChunks;
  SbChunks ch = DOWN ? iq_sb_live_chunks(sb, a.k_lo, a.k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (ch.lo < c0) ch.lo = c0;
  if (ch.hi > c0 + kInt8WideChunks) ch.hi = c0 + kInt8WideChunks;
  if (!ch.any()) return;
  iq_dp_stage_wide<DEC::kIL, DOWN, Half>(rp, j, items, sb, buf, n, a.k_lo, ch, a.prequant);
  esimd::barrier();
  if (live) {
    const uint32_t rb = a.row_bytes, buf1 = buf + 8u * kInt8WideTileStride;
    const size_t off = static_cast<size_t>(sb) * DEC::BX;
#pragma unroll 1
    for (int jc = ch.lo; jc < ch.hi; ++jc) {
      IqChunkRows<4> x;
      if constexpr (DEC::kType == IqType::mxfp4) {
        x = iq_chunk_mx<4>(w, panel, rb, sb, jc, lut);
      } else if constexpr (DEC::kType == IqType::iq3_xxs) {
        x = iq_chunk_iq3xxs<HB, ODD>(w, rb, off, jc, d);
      } else {
        bool compact = false;
        if constexpr (DOWN) compact = iq_compact_down<DEC>(rb);
        if (compact) {
          const int g = sb * kInt8ChunksPerSb + jc - w.p[0];
          if (g < 0 || g >= (rb == 132u ? 9 : 18)) continue;
          x = iq_compact_iq3s(w, rb, rb == 132u ? 6 : 8, g, d);
        } else {
          x = iq_chunk_iq3s<HB, ODD>(w, rb, off, jc, d);
        }
      }
      iq_dp_strip<DEC, 8, true>(x, x, buf, jc - c0, n, acc0, acc0);
      iq_dp_strip<DEC, 8, true>(x, x, buf1, jc - c0, n - 128, acc1, acc1);
    }
  }
  esimd::barrier();
}

template <typename DEC, int HB, bool ODD, bool DOWN, int Mine>
inline void iq_dp_wide_sb(const bf16 *const (&rp)[Mine], int j, int items, const IqDpArgs &a, IqTile w, bool live,
                          int sb, uint32_t buf, int n, simd<float, 512> &acc0, simd<float, 512> &acc1) SYCL_ESIMD_FUNCTION {
  if constexpr (DOWN)
    if (!iq_sb_live_chunks(sb, a.k_lo, a.k_hi).any()) return;
  MxPanel panel{};
  simd<int16_t, 16> lut(0);
  simd<float, 4> d(0.f);
  if constexpr (DEC::kType == IqType::mxfp4) {
#pragma unroll
    for (int i = 0; i < 16; ++i) lut[i] = DecMxfp4Device::values[i];
    if (live && w.packed) panel = mx_panel(w, a.row_bytes, sb);
  } else if (live) {
    size_t at = static_cast<size_t>(sb) * DEC::BX;
    if constexpr (DOWN && DEC::kType == IqType::iq3_s)
      if (iq_compact_down<DEC>(a.row_bytes)) at = 2 + 2 * static_cast<size_t>(sb);
    d = iq_dp_scales<4>(w, a.row_bytes, at);
  }
  iq_dp_wide_half<DEC, HB, ODD, DOWN, 0>(rp, j, items, a, w, live, sb, buf, n, panel, lut, d, acc0, acc1);
  iq_dp_wide_half<DEC, HB, ODD, DOWN, 1>(rp, j, items, a, w, live, sb, buf, n, panel, lut, d, acc0, acc1);
}

// Keep the same BF16 rounding point as the staged combine. Only a row
// with one listed pick can have a single writer per output element.
template <int Width>
inline void iq_store_down(const IqDpArgs &a, int pos, int cb, simd<bf16, Width> v) SYCL_ESIMD_FUNCTION {
  if (a.direct_y) {
    const int pick = a.single[pos];
    if (pick >= 0) {
      float *dst = a.direct_y + static_cast<size_t>(a.rowmap[pos]) * a.out_ld + cb;
      simd<float, Width> prior(0.f);
      if (a.accumulate) prior = esimd::block_load<float, Width>(dst);
      const simd<float, Width> value = v;
      const simd<float, Width> sum = value * a.topw[pick] + prior;
      esimd::block_store<float, Width>(dst, sum);
      return;
    }
  }
  auto *dst = reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(pos) * a.out_ld + cb);
  esimd::block_store<uint32_t, Width / 2>(dst, v.template bit_cast_view<uint32_t>().read());
}

// For a hot strip, the upper half of the work-group supplies the up
// projection through a separate 4 KiB region of the retired B buffer.
template <bool DOWN, bool SINGLE, int Tiles>
inline void iq_dp_finish(const IqDpArgs &a, int p0, int n, int cb, int tile, int ti, int j,
                         simd<float, Tiles * 128> &acc0, simd<float, Tiles * 128> &acc1) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    if (t * 16 >= n) break;
    simd<bf16, 128> y0 = acc0.template select<128, 1>(t * 128);
    if constexpr (DOWN) {
      simd<bf16, 128> y1;
      if constexpr (!SINGLE) y1 = acc1.template select<128, 1>(t * 128);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (t * 16 + r >= n) break;
        simd<bf16, SINGLE ? 8 : 16> v;
        v.template select<8, 1>(0) = y0.template select<8, 16>(r);
        if constexpr (!SINGLE) v.template select<8, 1>(8) = y1.template select<8, 16>(r);
        iq_store_down<SINGLE ? 8 : 16>(a, p0 + t * 16 + r, cb, v);
      }
    } else {
      if constexpr (SINGLE) {
        if (j >= ti)
          esimd::slm_block_store<uint32_t, 64>(4096u + (j - ti) * 256u, y0.template bit_cast_view<uint32_t>().read());
        esimd::barrier();
      }
      if (j < ti && cb < a.inter_c) {
        simd<bf16, 128> y1;
        if constexpr (SINGLE) {
          auto raw = esimd::slm_block_load<uint32_t, 64>(4096u + j * 256u);
          y1 = raw.template bit_cast_view<bf16>();
        } else {
          y1 = acc1.template select<128, 1>(t * 128);
        }
        simd<float, 128> gb = y0, ub = y1;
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
      const int tile_col0 = tile * ti * 8;
      const int cols = a.inter_c - tile_col0;
      const int groups = (cols < ti * 8 ? cols : ti * 8) / 32;
      // Assign whole K32 records. With 12 items, 16 rows x 3 groups
      // divide evenly, including the last four rows of every tile.
      for (int i = j; i < 16 * groups; i += (SINGLE ? 2 * ti : ti)) {
        const int r = i & 15, g = i / 16;
        const int row = t * 16 + r;
        if (row >= n) continue;
        const simd<float, 32> vf = simd<bf16, 32>(esimd::slm_block_load<bf16, 32>((r * 128 + g * 32) * 2u));
        simd<int32_t, 8> q8;
        float d1;
        if (a.dn_il) iq_quant32_esimd<true>(vf, q8, d1);
        else iq_quant32_esimd<false>(vf, q8, d1);
        auto *dst_row = reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + row) * a.out_ld + a.hoff);
        auto *dst = dst_row + (tile_col0 / 32 + g) * kInt8CompactWords;
        constexpr auto align4 = esimd::properties{esimd::alignment<4>};
        esimd::block_store<uint32_t, 8>(dst, q8.template bit_cast_view<uint32_t>().read(), align4);
        dst[8] = sycl::bit_cast<uint32_t>(d1);
      }
      esimd::barrier();
    }
  }
}

// Four columns of one 16-row tile as dwords [column pair][row], ready for a row-major SLM scatter.
inline simd<uint32_t, 32> iq_wide_pack(simd<bf16, 64> y) SYCL_ESIMD_FUNCTION {
  simd<bf16, 64> z;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    z.template select<16, 2>(p * 32) = y.template select<16, 1>(p * 32);
    z.template select<16, 2>(p * 32 + 1) = y.template select<16, 1>(p * 32 + 16);
  }
  return z.template bit_cast_view<uint32_t>().read();
}

// iq_dp_finish for NT=16. An item has only four columns, so each round of four tiles (64 rows) goes through
// the retired B buffer and leaves as whole row pieces: 64 columns for down, K32 records for gate/up.
template <bool DOWN>
inline void iq_dp_finish_wide(const IqDpArgs &a, int p0, int n, int cb, int tile, int ti, int j, uint32_t buf,
                              simd<float, 512> &acc0, simd<float, 512> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr uint32_t pitch = DOWN ? 512u : 256u;  // bytes per row: 256 or 128 BF16 columns
  constexpr uint32_t up_off = 64u * 256u;         // gate/up: h in the first 16 KiB, then the up projection
  const int items = 4 * ti, half = 2 * ti;
  simd<uint32_t, 32> at;  // [column pair][row]
  at.template select<16, 1>(0) = simd<uint32_t, 16>(0u, pitch);
  at.template select<16, 1>(16) = simd<uint32_t, 16>(4u, pitch);
#pragma unroll
  for (int t0 = 0; t0 < 16; t0 += 4) {
    if (t0 * 16 >= n) break;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((t0 + i) * 16 >= n) break;
      simd<bf16, 64> y;
      if (t0 < 8) y = acc0.template select<64, 1>(((t0 + i) & 7) * 64);
      else y = acc1.template select<64, 1>(((t0 + i) & 7) * 64);
      const uint32_t tb = buf + static_cast<uint32_t>(i) * 16u * pitch;
      if constexpr (DOWN) {
        esimd::slm_scatter<uint32_t, 32>(at + (tb + static_cast<uint32_t>(j) * 8u), iq_wide_pack(y));
      } else if (j >= half) {
        esimd::slm_block_store<uint32_t, 32>(tb + up_off + static_cast<uint32_t>(j - half) * 128u,
                                             y.template bit_cast_view<uint32_t>().read());
      }
    }
    esimd::barrier();
    if constexpr (DOWN) {
      // 64 rows x 4 pieces over 64 items.
      for (int i = j; i < 256; i += items) {
        const int row = t0 * 16 + (i >> 2), g = i & 3;
        if (row >= n) break;
        auto raw = esimd::slm_block_load<uint32_t, 32>(buf + static_cast<uint32_t>(i >> 2) * pitch + static_cast<uint32_t>(g) * 128u);
        const simd<bf16, 64> v = raw.template bit_cast_view<bf16>().read();
        iq_store_down<64>(a, p0 + row, tile * 256 + g * 64, v);
      }
    } else {
      if (j < half && cb < a.inter_c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if ((t0 + i) * 16 >= n) break;
          const uint32_t tb = buf + static_cast<uint32_t>(i) * 16u * pitch;
          simd<bf16, 64> y0;
          if (t0 < 8) y0 = acc0.template select<64, 1>(((t0 + i) & 7) * 64);
          else y0 = acc1.template select<64, 1>(((t0 + i) & 7) * 64);
          auto raw = esimd::slm_block_load<uint32_t, 32>(tb + up_off + static_cast<uint32_t>(j) * 128u);
          const simd<bf16, 64> y1 = raw.template bit_cast_view<bf16>().read();
          simd<float, 64> gb = y0, ub = y1;
          if (a.clamp > 0.f) {
            gb = esimd::min<float>(gb, simd<float, 64>(a.clamp));
            ub = esimd::max<float>(esimd::min<float>(ub, simd<float, 64>(a.clamp)), simd<float, 64>(-a.clamp));
          }
          const simd<bf16, 64> hv = gb * esimd::inv(simd<float, 64>(1.f) + esimd::exp(-gb)) * ub;
          esimd::slm_scatter<uint32_t, 32>(at + (tb + static_cast<uint32_t>(j) * 8u), iq_wide_pack(hv));
        }
      }
      esimd::barrier();
      const int tile_col0 = tile * ti * 8;
      const int cols = a.inter_c - tile_col0;
      const int groups = (cols < ti * 8 ? cols : ti * 8) / 32;
      for (int i = j; i < 64 * groups; i += items) {
        const int r = i & 63, g = i / 64;
        const int row = t0 * 16 + r;
        if (row >= n) continue;
        const simd<float, 32> vf = simd<bf16, 32>(
            esimd::slm_block_load<bf16, 32>(buf + static_cast<uint32_t>(r) * pitch + static_cast<uint32_t>(g) * 64u));
        simd<int32_t, 8> q8;
        float d1;
        if (a.dn_il) iq_quant32_esimd<true>(vf, q8, d1);
        else iq_quant32_esimd<false>(vf, q8, d1);
        auto *dst_row = reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + row) * a.out_ld + a.hoff);
        auto *dst = dst_row + (tile_col0 / 32 + g) * kInt8CompactWords;
        constexpr auto align4 = esimd::properties{esimd::alignment<4>};
        esimd::block_store<uint32_t, 8>(dst, q8.template bit_cast_view<uint32_t>().read(), align4);
        dst[8] = sycl::bit_cast<uint32_t>(d1);
      }
    }
    esimd::barrier();
  }
}

template <typename DEC, bool DOWN, int NT, bool ODD>
sycl::event iq_dp(sycl::queue &q, const IqDpArgs a, int nl, int tiles, int slices, bool adaptive = false) {
  constexpr int P = DEC::BX % 4 ? 2 : 1;
  constexpr bool single = kSingleProjection<DEC, NT>;
  constexpr bool wide = NT == 16;
  static_assert(!wide || kWideChunkDec<DEC>);
  constexpr int min_items = (DOWN ? 16 : 12) * (wide ? 4 : single ? 2 : 1);
  constexpr int kMine = (NT * 16 + min_items - 1) / min_items;
  static_assert(2 * kBank<DEC, NT> * sizeof(float) <= 64 * 64);
  constexpr uint32_t kBuf = NT * (wide ? kInt8WideTileStride : kInt8SbTileStride);
  constexpr uint32_t kTab = DEC::kTableBytes;
  constexpr uint32_t kSlmBytes = kTab + (single ? 1u : 2u) * kBuf;
  static_assert(kSlmBytes <= 65536u && kSlmBytes >= 8192u);
  static_assert(!wide || kBuf >= 4u * 16u * 512u, "iq_dp_finish_wide keeps four tiles in the B buffer");
  static_assert(P * DEC::BX % 4 == 0, "a step must be whole dwords");
  static_assert(!ODD || P == 2, "ODD requires blocks of 4 k + 2 bytes");
  const int ti = DOWN ? 16 : iq_gate_threads(a.inter_c);
  const int items = ti * (wide ? 4 : single ? 2 : 1);
  const size_t wg = static_cast<size_t>(items);
  // A sorted list has boundaries [0, n1, n1+n2, total]. Keep the
  // work-group count bounded without reading the counts on the host.
  // The hot list (NT=8 and 16) has no such order. Each launch skips the
  // entries of the other one, so bound its groups too.
  const bool sorted = a.bins && adaptive && NT <= 4;
  const int limit = DOWN && NT <= 4 ? 32 : 128;
  const int groups = (sorted || (adaptive && NT >= 8)) && nl > limit ? limit : nl;
  constexpr int start_idx = NT == 2 ? 1 : 2;
  constexpr int end_idx = NT == 1 ? 1 : NT == 2 ? 2 : 0;
  return q.parallel_for<IqDpK<DEC, DOWN, NT, ODD>>(
      sycl::nd_range<3>({static_cast<size_t>(groups), static_cast<size_t>(slices), static_cast<size_t>(tiles) * wg}, {1, 1, wg}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int id = static_cast<int>(it.get_group(0)), first = static_cast<int>(it.get_group(1)) * NT * 16;
        const int tile = static_cast<int>(it.get_group(2)), j = static_cast<int>(it.get_local_id(2));
        const int begin = sorted && NT != 1 ? a.lst_n[start_idx] : 0;
        const int end = a.lst_n[sorted ? end_idx : 0];
        for (int u = begin + id; u < end && u < nl; u += groups) {
          const simd<int32_t, 4> lp = esimd::block_load<int32_t, 4>(a.lst + static_cast<size_t>(u) * 4);
          if (adaptive && !sorted) {
            const int nt = iq_dp_nt_for_rows(lp[2]);
            if ((NT == 8 && nt < 8 ? 8 : nt) != NT) continue;  // NT=8 also takes a short standalone entry
          }
          const int e = lp[0], p0 = static_cast<int>(lp[1]) + first, left = static_cast<int>(lp[2]) - first;
          const int n = left < NT * 16 ? left : NT * 16;
          const uint8_t *blob = a.blobs[e];
          if (!blob || n <= 0) continue;
          const bf16 *rp[kMine]{};
#pragma unroll
          for (int i = 0; i < kMine; ++i) {
            const int r = j + i * items;
            if (r >= n) break;
            const int pos = p0 + r;
            const int xr = DOWN ? pos : a.rowmap[pos];
            rp[i] = a.src + static_cast<size_t>(xr) * a.src_ld;
          }
          const bool up = single && !DOWN && j >= items / 2;
          const int jj = up ? j - items / 2 : j;
          const int cb = DOWN ? tile * 256 + j * (wide ? 4 : single ? 8 : 16) : tile * ti * 8 + jj * (wide ? 4 : 8);
          const bool live = DOWN || cb < a.inter_c;
          const auto w0 = iq_tile<DEC>(blob + (up ? a.off1 : a.off0), live ? cb : 0, a.row_bytes, 0, a.packed);
          IqTile w1{};
          if constexpr (!single)
            w1 = iq_tile<DEC>(blob + (DOWN ? a.off0 : a.off1), live ? cb + (DOWN ? 8 : 0) : 0, a.row_bytes, 0, a.packed);
          std::conditional_t<kDirectChunkDec<DEC>, EmptyIqCtx, IqCtx> c;
          if constexpr (!kDirectChunkDec<DEC>) c = iq_ctx<DEC::kIL>();
          simd<float, kBank<DEC, NT>> acc0(0.f), acc1(0.f);
          const int NB = (a.K + kQK - 1) / kQK;
          if constexpr (!single) iq_dp_stage<DEC::kIL, DOWN>(rp, j, items, 0, kTab, n, a.k_lo, a.k_hi, a.prequant);
          if constexpr (kTab) iq_slm_table<DEC, !single>(j, items);
          else if constexpr (!single) esimd::barrier();
          if constexpr (wide) {
            for (int b0 = 0; b0 < NB; b0 += P) {
              iq_dp_wide_sb<DEC, 0, ODD, DOWN>(rp, j, items, a, w0, live, b0, kTab, n, acc0, acc1);
              if constexpr (P == 2)
                if (b0 + 1 < NB) iq_dp_wide_sb<DEC, 1, ODD, DOWN>(rp, j, items, a, w0, live, b0 + 1, kTab, n, acc0, acc1);
            }
            iq_dp_finish_wide<DOWN>(a, p0, n, cb, tile, ti, j, kTab, acc0, acc1);
          } else {
            for (int b0 = 0; b0 < NB; b0 += P) {
              const uint32_t sb0 = kTab + (single ? 0 : (b0 & 1) * kBuf);
              const uint32_t sb1 = kTab + (single ? 0 : ((b0 + 1) & 1) * kBuf);
              if constexpr (single) {
                iq_dp_stage<DEC::kIL, DOWN>(rp, j, items, b0, sb0, n, a.k_lo, a.k_hi, a.prequant);
                esimd::barrier();
              } else if (b0 + 1 < NB) {
                iq_dp_stage<DEC::kIL, DOWN>(rp, j, items, b0 + 1, sb1, n, a.k_lo, a.k_hi, a.prequant);
              }
              if (live) iq_dp_sb<DEC, 0, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb0, n, a.k_lo, a.k_hi, c, acc0, acc1);
              esimd::barrier();
              if constexpr (P == 2) {
                if (b0 + 1 < NB) {
                  if constexpr (single) {
                    iq_dp_stage<DEC::kIL, DOWN>(rp, j, items, b0 + 1, sb1, n, a.k_lo, a.k_hi, a.prequant);
                    esimd::barrier();
                  } else if (b0 + 2 < NB) {
                    iq_dp_stage<DEC::kIL, DOWN>(rp, j, items, b0 + 2, sb0, n, a.k_lo, a.k_hi, a.prequant);
                  }
                  if (live) iq_dp_sb<DEC, 1, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb1, n, a.k_lo, a.k_hi, c, acc0, acc1);
                  esimd::barrier();
                }
              }
            }
            if constexpr (single) {
              constexpr int strip = NT / 2, rows = strip * 16;
              iq_dp_finish<DOWN, true, strip>(a, p0, n, cb, tile, ti, j, acc0, acc0);
              if (n > rows) iq_dp_finish<DOWN, true, strip>(a, p0 + rows, n - rows, cb, tile, ti, j, acc1, acc1);
            } else {
              iq_dp_finish<DOWN, false, NT>(a, p0, n, cb, tile, ti, j, acc0, acc1);
            }
          }
          if constexpr (!DOWN) {
            if (a.pad > 0 && tile == 0) {
              for (int r = j; r < n; r += items) {
                for (int z = 0; z < a.pad; z += 32) {
                  const int col = iq_pad_column(z, a.hoff, a.inter_c);
                  auto *dst = a.out + static_cast<size_t>(p0 + r) * a.out_ld + col;
                  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(dst), simd<uint32_t, 16>(0u));
                }
              }
            }
          }
        }
      });
}

template <typename DEC, bool DOWN, bool ODD>
sycl::event iq_dp_nt(sycl::queue &q, const IqDpArgs &a, int nl, int tiles, bool blocks, int blk_rows) {
  if (blocks && blk_rows != 32 && blk_rows != 64 && blk_rows != 128 && blk_rows != 256)
    throw std::invalid_argument("moe_iq_rows dpas: blocks of 32, 64, 128 or 256 rows");
  if (DEC::kType != IqType::mxfp4 && (a.row_bytes % 4 != 0) != ODD) throw std::invalid_argument("moe_iq_rows dpas: the row size does not fit this kernel (dword rows, or ODD rows of 4 k + 2 bytes)");
  if (!blocks) return iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles, 1);
  if constexpr (kDirectChunkDec<DEC>) {
    if (blk_rows == 256) {
      if constexpr (kWideChunkDec<DEC>) {
        iq_dp<DEC, DOWN, 8, ODD>(q, a, nl, tiles, 1, true);
        return iq_dp<DEC, DOWN, 16, ODD>(q, a, nl, tiles, 1, true);
      } else {
        return iq_dp<DEC, DOWN, 8, ODD>(q, a, nl, tiles, 2);
      }
    }
    if (blk_rows == 128) return iq_dp<DEC, DOWN, 8, ODD>(q, a, nl, tiles, 1);
    // Separate kernels let small blocks reserve only 9 or 18 KiB plus
    // the lookup table. Unsorted standalone lists filter on the device.
    iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles, 1, true);
    auto ev = iq_dp<DEC, DOWN, 2, ODD>(q, a, nl, tiles, 1, true);
    if (blk_rows == 32) return ev;
    return iq_dp<DEC, DOWN, 4, ODD>(q, a, nl, tiles, 1, true);
  } else {
    if (blk_rows >= 64) return iq_dp<DEC, DOWN, 4, ODD>(q, a, nl, tiles, blk_rows / 64);
    return iq_dp<DEC, DOWN, 2, ODD>(q, a, nl, tiles, 1);
  }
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

void moe_iq_rows_prequant(sycl::queue &q, int rows, int hidden, const moe_bf16 *x, IqType gu, uint32_t *out) {
  if (gu == IqType::iq4_xs) prequant_x<true>(q, rows, hidden, x, out);
  else prequant_x<false>(q, rows, hidden, x, out);
}

sycl::event moe_iq_rows_gate_up_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.bins = sc.iq_bins;
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n, a.rowmap = sc.row;
  a.src = x, a.out = sc.h, a.K = s.hidden, a.src_ld = s.hidden, a.out_ld = l.dn_k();  // h rows: dn_k columns (GLM: inter_c)
  a.packed = l.mx_gu;
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.off0 = static_cast<uint32_t>(l.gate), a.off1 = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  a.hoff = l.h_off(s.card), a.pad = l.h_pad, a.inter_c = l.inter_c();
  if (sc.iq_x32) {
    a.prequant = true;
    a.src = reinterpret_cast<const bf16 *>(sc.iq_x32);
    a.src_ld = iqk::iq_compact_pitch_bf16(s.hidden);
    a.out_ld = iqk::iq_compact_pitch_bf16(a.inter_c);
    a.hoff = a.pad = 0;
  }
  a.k_lo = 0, a.k_hi = s.hidden;
  a.dn_il = l.dn == IqType::iq4_xs;
  if (!iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_gate_up_dpas: the card's 32-column groups must fit in the down window");
  const int width = iq_gate_threads(a.inter_c) * 8;
  const int tiles = (a.inter_c + width - 1) / width;
  return iq_dp_dispatch<false>(l.gu, q, a, max_lst, tiles, blocks, blk_rows);
}

sycl::event moe_iq_rows_down_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const MoeWeights &w, const MoeRowsScratch &sc, bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.bins = sc.iq_bins;
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n;
  a.src = sc.h, a.out = sc.y, a.K = l.dn_k(), a.src_ld = l.dn_k(), a.out_ld = s.hidden;  // GLM: dn_k = inter_c
  a.packed = l.mx_dn;
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), a.off0 = static_cast<uint32_t>(l.down), a.off1 = 0;
  if (l.h_pad > 0 && !iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_down_dpas: the card's 32-column groups must fit in the down window");
  a.k_lo = l.h_pad > 0 ? l.h_off(s.card) : 0;
  a.k_hi = a.k_lo + l.inter_c();
  // Standalone callers retain their padded BF16 row pitch and pad sentinels.
  // The routed dispatch addresses the compact live records consecutively.
  if (sc.iq_x32) a.src_ld = iqk::iq_compact_pitch_bf16(l.inter_c());
  else a.src += a.k_lo;
  a.direct_y = sc.iq_direct_y;
  a.single = sc.iq_single;
  a.topw = sc.topw;
  a.rowmap = sc.row;
  a.accumulate = sc.iq_accumulate;
  if (s.hidden % 256) throw std::invalid_argument("moe_iq_rows_down_dpas: hidden must be a multiple of 256");
  const int tiles = s.hidden / 256;
  return iq_dp_dispatch<true>(l.dn, q, a, max_lst, tiles, blocks, blk_rows);
}

}  // namespace xenithium::kernels
