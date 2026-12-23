// Xenithium · moe_rows' routed experts over GGUF IQ card blobs on signed INT8 XMX DPAS (MoeShape::iq, prompts):
// gate_up and down of each block (MoeRowsScratch blk: <= 32, 64, or 128 list rows of one expert) or segment (seg: <= 16).
// Dispatch quantises each source row once into the unused down output. Gate/up reuses these codes for
// all picks and fuses SwiGLU -> 32 signed codes + one FP32 scale per live K32 group. Standalone list
// calls can still stage from BF16. Hot lists reuse each K32 weight chunk across two 64-row strips.
// Staging moves whole 512-byte parts of a B tile, and down stores 64 columns at a time, so that neither sends many small
// or widely strided messages.
// This file is compiled with -doubleGRF: a B70 Xe core then has 32 threads, so no work-group here has more than 32 items.
// The packed MXFP4, native Q3_K, native IQ3_XXS and IQ2_* decoders read the weight bytes of several K32 chunks in
// one load.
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

// Decoded per K32 chunk as above, but NT = 4 keeps gate and up in one item: the launch form does not change.
template <typename DEC>
inline constexpr bool kIq2Dec = DEC::kType == IqType::iq2_xxs || DEC::kType == IqType::iq2_xs || DEC::kType == IqType::iq2_s;

// NT=8 assigns both banks to the same projection, one per 64-row
// strip. Dual-scale Q3_K/Q6_K also split the 64-row block into two
// 32-row strips to leave room for the second DPAS result.
template <typename DEC, int NT>
inline constexpr bool kSingleProjection = NT == 8 || (NT == 4 && kDirectChunkDec<DEC> && DEC::NS == 16);

// A larger group never starts: its barriers need all of its threads in one core.
inline constexpr int kMaxXlGroup = 32;

template <typename DEC, int NT>
inline constexpr int kBank = (kSingleProjection<DEC, NT> ? NT / 2 : NT) * 128;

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
  if (blocks > kMaxXlGroup) throw std::invalid_argument("moe_iq_rows prequant: more than 32 items in a work-group");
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
// Gate/up without the prequantised records (standalone list calls): each item quantises its own BF16 rows.
template <bool IL, int Mine>
inline void iq_dp_stage_bf16(const bf16 *const (&rp)[Mine], int j, int items, int sb, uint32_t buf, int n) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < Mine; ++i) {
    const int r = j + i * items;
    if (r >= ((n + 15) & ~15)) break;
    const uint32_t t = static_cast<uint32_t>(r / 16), rl = static_cast<uint32_t>(r % 16);
    const uint32_t base_b = buf + t * kInt8SbTileStride + rl * 4u;
    const uint32_t base_d = buf + t * kInt8SbTileStride + kInt8SbBBytes + rl * 4u;
    // A sparse expert still uses 16 DPAS columns. Zero the unused columns in SLM.
    simd<uint32_t, 64> qu(0u);
    simd<float, 8> d(0.f);
    if (r < n) {
      simd<int32_t, 64> q;
      iq_quant<1, IL>(rp[i] + sb * kQK, q, d);
      qu = q.template bit_cast_view<uint32_t>();
    }
    const simd<uint32_t, 16> step16(0, 64);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      esimd::slm_scatter<uint32_t, 16>(step16 + (base_b + static_cast<uint32_t>(c) * 16u * 64u),
                                       simd<uint32_t, 16>(qu.template select<16, 1>(c * 16)));
    esimd::slm_scatter<float, 8>(simd<uint32_t, 8>(0, 64) + base_d, d);
  }
}

// Eight dwords of each of a tile's 16 rows as [dword][row], the VNNI order: one message, and whole blocks go to SLM. A
// store per row has a 64-byte stride instead, so all of its lanes can hit one SLM bank. Rows past n are zeros.
// A store waits for its data. So an item sends the reads of all of its units first, and they share one memory wait.
// A unit past the last tile has no live row: its read does nothing.
template <typename Off>
inline simd<uint32_t, 128> iq_dp_read_tile(const uint32_t *src, simd<Off, 16> off, int first, int n) SYCL_ESIMD_FUNCTION {
  const esimd::simd_mask<16> live = simd<int32_t, 16>(first, 1) < n;
  return esimd::gather<uint32_t, 128, 8>(src, off, live, simd<uint32_t, 128>(0u));
}

inline void iq_dp_store_tile(uint32_t at, simd<uint32_t, 128> v) SYCL_ESIMD_FUNCTION {
  esimd::slm_block_store<uint32_t, 64>(at, v.template select<64, 1>(0).read());
  esimd::slm_block_store<uint32_t, 64>(at + 256u, v.template select<64, 1>(64).read());
}

// Gate/up from the prequantised records. A row's record is eight K32 chunks of codes and then their eight scales: nine
// parts of eight dwords, which are the nine 512-byte parts of a tile in SLM. rows: the record offsets of each unit's tile.
inline constexpr int kGateParts = kInt8ChunksPerSb + 1;
static_assert(kGateParts * kInt8TileBytes == kInt8SbTileStride && kGateParts * 8 == kIqXWords);

template <int Units>
inline simd<uint32_t, Units * 128> iq_dp_read_gate(const uint32_t *x, simd<uint64_t, Units * 16> rows, int j, int items, int sb,
                                                   int n) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, Units * 128> v;
#pragma unroll
  for (int i = 0; i < Units; ++i) {
    const int u = j + i * items, t = u / kGateParts, part = u % kGateParts;
    v.template select<128, 1>(i * 128) =
        iq_dp_read_tile<uint64_t>(x + sb * kIqXWords + part * 8, rows.template select<16, 1>(i * 16).read(), t * 16, n);
  }
  return v;
}

template <int Units>
inline void iq_dp_store_gate(simd<uint32_t, Units * 128> v, int j, int items, uint32_t buf, int n) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < Units; ++i) {
    const int u = j + i * items, t = u / kGateParts, part = u % kGateParts;
    if (t * 16 >= n) break;
    iq_dp_store_tile(buf + static_cast<uint32_t>(t * kInt8SbTileStride + part * kInt8TileBytes),
                     v.template select<128, 1>(i * 128).read());
  }
}

// Down from gate/up's compact records: the live chunks only (translate absolute K to the first live record). No reads
// from the padding on either side.
template <int Units>
inline void iq_dp_stage_down(const IqDpArgs &a, int p0, int j, int items, int sb, uint32_t buf, int n) SYCL_ESIMD_FUNCTION {
  const SbChunks ch = iq_sb_live_chunks(sb, a.k_lo, a.k_hi);
  if (!ch.any()) return;
  const int width = ch.count(), group0 = (sb * kQK - a.k_lo) / kInt8DpasK;
  const simd<uint32_t, 16> off(0u, static_cast<uint32_t>(a.src_ld) * 2u);
  simd<uint32_t, Units * 128> v;
  simd<uint32_t, Units * 16> d;
#pragma unroll
  for (int i = 0; i < Units; ++i) {
    const int u = j + i * items, t = u / width, jc = ch.lo + u % width;
    const auto *src = reinterpret_cast<const uint32_t *>(a.src + static_cast<size_t>(p0 + t * 16) * a.src_ld) +
                      (group0 + jc) * kInt8CompactWords;
    v.template select<128, 1>(i * 128) = iq_dp_read_tile<uint32_t>(src, off, t * 16, n);
    const esimd::simd_mask<16> live = simd<int32_t, 16>(t * 16, 1) < n;
    d.template select<16, 1>(i * 16) = esimd::gather<uint32_t, 16, 1>(src + 8, off, live, simd<uint32_t, 16>(0u));
  }
#pragma unroll
  for (int i = 0; i < Units; ++i) {
    const int u = j + i * items, t = u / width, jc = ch.lo + u % width;
    if (t * 16 >= n) break;
    const uint32_t tb = buf + static_cast<uint32_t>(t * kInt8SbTileStride);
    iq_dp_store_tile(tb + static_cast<uint32_t>(jc * kInt8TileBytes), v.template select<128, 1>(i * 128).read());
    esimd::slm_block_store<uint32_t, 16>(tb + static_cast<uint32_t>(kInt8SbBBytes + jc * 64), d.template select<16, 1>(i * 16).read());
  }
}

template <bool IL, bool DOWN, int Units, int Mine>
inline void iq_dp_stage(const IqDpArgs &a, const bf16 *const (&rp)[Mine], simd<uint64_t, Units * 16> rows, int p0, int j,
                        int items, int sb, uint32_t buf, int n) SYCL_ESIMD_FUNCTION {
  if constexpr (DOWN) {
    iq_dp_stage_down<Units>(a, p0, j, items, sb, buf, n);
  } else if (a.prequant) {
    iq_dp_store_gate<Units>(iq_dp_read_gate<Units>(reinterpret_cast<const uint32_t *>(a.src), rows, j, items, sb, n), j, items, buf, n);
  } else {
    iq_dp_stage_bf16<IL>(rp, j, items, sb, buf, n);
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

// Multiply/mask sign application (SG=2, zero IqCtx registers) for 64 magnitude dwords and 32 sign bytes.
inline simd<int8_t, 256> iq_apply_signs_sg2(simd<uint32_t, 64> grid, simd<uint16_t, 32> sb32) SYCL_ESIMD_FUNCTION {
  simd<uint16_t, 64> sn;
  sn.template select<32, 2>(0) = sb32 & static_cast<uint16_t>(0xF);
  sn.template select<32, 2>(1) = sb32 >> static_cast<uint16_t>(4);
  const simd<uint32_t, 64> b = (simd<uint32_t, 64>(sn) * 0x00204081u) & 0x01010101u;
  simd<uint32_t, 64> w = (grid ^ (b * 0xFFu)) + b;
  return w.template bit_cast_view<int8_t>();
}

// Keep only one K32 of each eight-output half live. The two DPAS chains
// share the same 512-byte B operand and its 64 bytes of activation scales.
struct IqChunk {
  simd<int8_t, 256> codes;
  simd<float, 8> scale, extra;  // second scale (NS=16) or Q4_K minimum
};

// The codes that each DPAS of a chunk reads. NS = 16: the 16 weights of the second scale in codes and those of the first
// scale in low, zeros elsewhere. The split is the same for every 16-row tile, so it is made once per chunk.
struct IqSplit {
  simd<int8_t, 256> codes, low;
};

template <typename DEC>
inline IqSplit iq_dp_split(simd<int8_t, 256> codes) SYCL_ESIMD_FUNCTION {
  IqSplit s{codes, codes};
  if constexpr (DEC::NS == 16) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      s.codes.template select<16, 1>(m * 32) = 0;
      s.low.template select<16, 1>(m * 32 + 16) = 0;
    }
  }
  return s;
}

// a b + acc with one rounding, spelled out: from a plain `acc += a b` the compiler can fuse either product of the first two
// terms, differently per kernel (moe_rows_gu.cpp, fma_acc). Which kernel computes a row depends on timing.
template <int N>
inline simd<float, N> iq_fma(simd<float, N> a, simd<float, N> b, simd<float, N> acc) SYCL_ESIMD_FUNCTION {
  return simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), acc.data()));
}

template <typename DEC, int NT>
inline void iq_dp_accumulate(const IqChunk &a, const IqSplit &w, const simd<int8_t, 512> &B, simd<float, 16> sd,
                             simd<float, 16> asum, int t, simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<int32_t, 128> ci =
      xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, w.codes);
  simd<int32_t, 128> first;
  if constexpr (DEC::NS == 16)
    first = xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(B, w.low);
  if constexpr (DEC::NS == 8 && DEC::kType != IqType::q4_k) {
    // Two adjacent weight rows share sd. Issue a 32-lane conversion
    // and multiply-add, preserving the original FP32 scale product.
#pragma unroll
    for (int m = 0; m < 8; m += 2) {
      simd<float, 32> scale;
      scale.template select<16, 1>(0) = sd * static_cast<float>(a.scale[m]);
      scale.template select<16, 1>(16) = sd * static_cast<float>(a.scale[m + 1]);
      const simd<float, 32> p = ci.template select<32, 1>(m * 16).read();
      acc.template select<32, 1>(t * 128 + m * 16) = iq_fma<32>(p, scale, acc.template select<32, 1>(t * 128 + m * 16).read());
    }
  } else {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float s0 = static_cast<float>(a.scale[m]);
      const simd<float, 16> p = ci.template select<16, 1>(m * 16).read();
      auto dst = acc.template select<16, 1>(t * 128 + m * 16);
      if constexpr (DEC::NS == 16) {
#pragma clang fp contract(off) reassociate(off)
        const simd<float, 16> q = first.template select<16, 1>(m * 16).read();
        dst += q * (sd * s0) + p * (sd * static_cast<float>(a.extra[m]));
      } else {
        dst = iq_fma<16>(p, sd * s0, dst.read());
        dst = iq_fma<16>(asum, simd<float, 16>(-static_cast<float>(a.extra[m])), dst.read());
      }
    }
  }
}

template <typename DEC, int NT, bool SINGLE>
inline void iq_dp_strip(const IqChunk &lo, const IqChunk &hi, uint32_t sb, int jc, int n,
                       simd<float, NT * 128> &acc0, simd<float, NT * 128> &acc1) SYCL_ESIMD_FUNCTION {
  const IqSplit s0 = iq_dp_split<DEC>(lo.codes), s1 = iq_dp_split<DEC>(hi.codes);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (t * 16 >= n) break;
    const uint32_t tb = sb + static_cast<uint32_t>(t) * kInt8SbTileStride;
    const uint32_t ob = tb + static_cast<uint32_t>(jc) * kInt8TileBytes;
    simd<uint32_t, 128> bv;
    bv.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(ob);
    bv.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(ob + 256u);
    const simd<int8_t, 512> B = bv.template bit_cast_view<int8_t>();
    const simd<float, 16> sd = esimd::slm_block_load<float, 16>(tb + kInt8SbBBytes + static_cast<uint32_t>(jc) * 64u);
    simd<float, 16> asum(0.f);
    if constexpr (DEC::kType == IqType::q4_k) {
      const auto sums = xmx::dpas<8, 1, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
          B, simd<int8_t, 32>(1));
      asum = simd<float, 16>(sums) * sd;
    }
    iq_dp_accumulate<DEC, NT>(lo, s0, B, sd, asum, t, acc0);
    if constexpr (!SINGLE) iq_dp_accumulate<DEC, NT>(hi, s1, B, sd, asum, t, acc1);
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

inline simd<float, 8> iq_dp_scales(IqTile w, uint32_t stride, size_t off) SYCL_ESIMD_FUNCTION {
  simd<float, 8> d;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const auto bits = *reinterpret_cast<const uint16_t *>(w.p + static_cast<size_t>(r) * stride + off);
    d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(bits));
  }
  return d;
}

// The codes of K32 chunks [g0, g0 + 4) of eight panel rows, 64 contiguous bytes per row.
// The last down tile holds one (TP8) or two (TP4) chunks. Never read past its row there.
inline simd<uint32_t, 128> iq_mx_codes(const MxPanel &panel, int g0, int live) SYCL_ESIMD_FUNCTION {
  constexpr auto kMxLoad = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                             esimd::alignment<4>};
  simd<uint32_t, 128> v(0u);
  const uint8_t *base = panel.codes + (static_cast<size_t>(panel.first) + static_cast<size_t>(g0)) * 16u;
  const size_t pitch = static_cast<size_t>(panel.width) * 16u;
  if (live >= 4) {
#pragma unroll
    for (int r = 0; r < 8; ++r)
      v.template select<16, 1>(r * 16) =
          esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(r) * pitch), kMxLoad);
  } else {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (k >= live) break;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        v.template select<4, 1>(r * 16 + k * 4) =
            esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(r) * pitch + k * 16), kMxLoad);
    }
  }
  return v;
}

// Each half stays within one 32-row MX panel, even on a partial down tile.
// quad: iq_mx_codes of the four chunks that hold jc (packed only).
inline IqChunk iq_chunk_mx(IqTile wbase, const MxPanel &panel, uint32_t row_bytes, int sb_idx, int jc,
                           simd<uint32_t, 128> quad) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 32> raw;  // the 16 code bytes of each row
  simd<uint32_t, 8> e;
  if (wbase.packed) {
    e = mx_scales<8>(panel, simd<uint32_t, 8>(panel.first + static_cast<uint32_t>(jc), panel.width));
#pragma unroll
    for (int r = 0; r < 8; ++r)
      raw.template select<4, 1>(r * 4) = quad.template select<4, 1>(r * 16 + (jc & 3) * 4);
  } else {
    const size_t blk_off = static_cast<size_t>(sb_idx * 8 + jc) * 17u;
    const simd<uint32_t, 16> b16(0, 1);
    auto bytes = raw.template bit_cast_view<uint8_t>();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint8_t *bp = wbase.p + static_cast<size_t>(r) * row_bytes + blk_off;
      e[r] = bp[0];
      bytes.template select<16, 1>(r * 16) = esimd::gather<uint8_t, 16>(bp + 1, b16);
    }
  }
  simd<int32_t, 64> w = mx_signed_rows(raw);
  return {w.template bit_cast_view<int8_t>().read(), mx_half_scales(e), simd<float, 8>(0.f)};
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

inline IqChunk iq_compact_iq3s(IqTile wbase, uint32_t row_bytes, int header, int gidx,
                               simd<float, 8> d8) SYCL_ESIMD_FUNCTION {
  const simd<uint16_t, 8> off16(0, 2);
  const simd<uint16_t, 8> sh8(0, 1);
  simd<uint16_t, 64> idx64;
  simd<uint16_t, 32> sb32;
  simd<float, 8> levels;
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
    levels[r] = static_cast<float>(static_cast<uint8_t>(bytes[15]));
  }
  const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3s_grid), sb32);
  return {A, iq3s_scale<8>(levels, d8), simd<float, 8>(0.f)};
}

// One native block of weight row r: whole dwords from the aligned address at or two bytes before the block
// (blocks have 4 k + 2 bytes). The last dword can hold two bytes after the block, never a whole dword after it.
template <typename DEC, int HB, bool ODD>
inline constexpr int iq_block_lead(int r) {
  const int o = (HB * DEC::BX) & 2;
  return ODD && (r & 1) ? o ^ 2 : o;
}
template <typename DEC>
inline constexpr int kBlockWords = (DEC::BX + 2) / 4;

// The block of eight weight rows, two loads of 16 dwords per row that overlap: [r][0] = the block's first 16 dwords,
// [r][16] = its last 16. No load waits for another one, so that the rows share one memory wait.
template <typename DEC, int HB, bool ODD>
inline simd<uint32_t, 256> iq_block_rows(IqTile w, uint32_t stride, size_t off) SYCL_ESIMD_FUNCTION {
  static_assert(DEC::BX % 4 == 2 && kBlockWords<DEC> >= 16 && kBlockWords<DEC> <= 32);
  simd<uint32_t, 256> v;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint8_t *blk = w.p + static_cast<size_t>(r) * stride + off;
    const uint32_t *p = reinterpret_cast<const uint32_t *>(blk - iq_block_lead<DEC, HB, ODD>(r));
    v.template select<16, 1>(r * 32) = iq_load<16>(p);
    v.template select<16, 1>(r * 32 + 16) = iq_load<16>(p + (kBlockWords<DEC> - 16));
  }
  return v;
}
template <typename DEC>
inline simd<uint32_t, kBlockWords<DEC>> iq_block_row(simd<uint32_t, 256> v, int r) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, kBlockWords<DEC>> raw;
  raw.template select<16, 1>(0) = v.template select<16, 1>(r * 32).read();
  raw.template select<16, 1>(kBlockWords<DEC> - 16) = v.template select<16, 1>(r * 32 + 16).read();
  return raw;
}

// Eight weight rows of one Q3_K block: high-bit masks [r][8], low bits [r][2][8], scale bytes 96..107 [r][6], d [r].
struct Q3kRows {
  simd<uint32_t, 64> hm;
  simd<uint32_t, 128> qs;
  simd<uint16_t, 48> ls;
  simd<float, 8> d;
};

template <int HB, bool ODD>
inline Q3kRows iq_rows_q3k(simd<uint32_t, 256> blocks) SYCL_ESIMD_FUNCTION {
  Q3kRows v;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = iq_block_lead<DecQ3k, HB, ODD>(r) / 2;
    simd<uint32_t, 28> raw = iq_block_row<DecQ3k>(blocks, r);
    auto x16 = raw.template bit_cast_view<uint16_t>();
    simd<uint16_t, 16> hm = x16.template select<16, 1>(h);
    simd<uint16_t, 32> qs = x16.template select<32, 1>(h + DecQ3k::kQs / 2);
    v.hm.template select<8, 1>(r * 8) = hm.template bit_cast_view<uint32_t>();
    v.qs.template select<16, 1>(r * 16) = qs.template bit_cast_view<uint32_t>();
    v.ls.template select<6, 1>(r * 6) = x16.template select<6, 1>(h + DecQ3k::kScales / 2);
    v.d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[h + DecQ3k::kD / 2])));
  }
  return v;
}

inline IqChunk iq_chunk_q3k(Q3kRows v, int jc) SYCL_ESIMD_FUNCTION {
  simd<int32_t, 64> a_dw;
  const uint32_t lo_sh = 4u * (static_cast<uint32_t>(jc) / 4u), hi_sh = 2u * (static_cast<uint32_t>(jc) / 2u);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    auto codes = DecQ3k::unpack(simd<uint32_t, 8>(v.hm.template select<8, 1>(r * 8)),
                                simd<uint32_t, 8>(v.qs.template select<8, 1>(r * 16 + 8 * (jc / 4))), jc);
    a_dw.template select<8, 1>(r * 8) = codes.template bit_cast_view<int32_t>();
  }
  const simd<uint32_t, 8> lo_w = simd<uint16_t, 8>(v.ls.template select<8, 6>(jc & 3));
  const simd<uint32_t, 8> hi_w = simd<uint16_t, 8>(v.ls.template select<8, 6>(4 + (jc & 1)));
  const simd<uint32_t, 8> ls = ((lo_w >> lo_sh) & 0x0f0fu) | (((hi_w >> hi_sh) & 0x0303u) << 4);
  const simd<float, 8> sw = (simd<float, 8>(ls & 63u) - 32.f) * v.d;
  const simd<float, 8> sw2 = (simd<float, 8>((ls >> 8) & 63u) - 32.f) * v.d;
  return {a_dw.template bit_cast_view<int8_t>().read(), sw, sw2};
}

template <int HB, bool ODD>
inline IqChunk iq_chunk_iq3s(IqTile wbase, uint32_t row_bytes, size_t sb_off, int jc,
                             simd<float, 8> d8) SYCL_ESIMD_FUNCTION {
  constexpr bool kBaseQsMis2 = ((HB * DecIq3s::BX) & 2) == 0;
  const simd<uint16_t, 8> sh8(0, 1);
  simd<uint16_t, 64> idx64;
  simd<uint16_t, 32> sb32;
  simd<float, 8> levels;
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
    levels[r] = static_cast<float>(ls);
  }
  const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3s_grid), sb32);
  return {A, iq3s_scale<8>(levels, d8), simd<float, 8>(0.f)};
}

// Eight weight rows of one IQ3_XXS block: grid indices [r][chunk][8], signs and scale level [r][chunk], d [r].
struct Iq3xxsRows {
  simd<uint32_t, 128> qs;
  simd<uint32_t, 64> aux;
  simd<float, 8> d;
};

template <int HB, bool ODD>
inline Iq3xxsRows iq_rows_iq3xxs(simd<uint32_t, 256> blocks) SYCL_ESIMD_FUNCTION {
  Iq3xxsRows v;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = iq_block_lead<DecIq3xxs, HB, ODD>(r) / 2;
    simd<uint32_t, 25> raw = iq_block_row<DecIq3xxs>(blocks, r);
    auto x16 = raw.template bit_cast_view<uint16_t>();
    simd<uint16_t, 32> qs = x16.template select<32, 1>(h + 1);
    simd<uint16_t, 16> aux = x16.template select<16, 1>(h + 33);
    v.qs.template select<16, 1>(r * 16) = qs.template bit_cast_view<uint32_t>();
    v.aux.template select<8, 1>(r * 8) = aux.template bit_cast_view<uint32_t>();
    v.d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[h])));
  }
  return v;
}

inline IqChunk iq_chunk_iq3xxs(Iq3xxsRows v, int jc) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 32> sh7 = (simd<uint32_t, 32>(0, 1) & 3u) * 7u;
  simd<uint16_t, 64> idx64;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    simd<uint32_t, 2> q2 = v.qs.template select<2, 1>(r * 16 + 2 * jc);
    idx64.template select<8, 1>(r * 8) = simd<uint8_t, 8>(q2.template bit_cast_view<uint8_t>());
  }
  simd<uint32_t, 8> aux8 = v.aux.template select<8, 8>(jc);
  const simd<uint32_t, 32> auxb = aux8.template replicate_vs_w_hs<8, 1, 4, 0>(0);
  const simd<uint32_t, 32> s7 = (auxb >> sh7) & 127u;
  const simd<uint16_t, 32> sb32 = s7 | ((esimd::cbit(s7) & 1u) << 7);
  const simd<float, 8> sw = (simd<float, 8>(aux8 >> 28u) + 0.5f) * (0.5f * v.d);
  const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup32<3, 64>(idx64, iq::iq3xxs_grid), sb32);
  return {A, sw, simd<float, 8>(0.f)};
}

// Eight weight rows of one IQ2_* block: the 64 code bytes after d [r][16], the bytes after them [r][kIq2Tail], d [r].
// Codes: IQ2_XXS [chunk][4 index bytes, aux dword], IQ2_XS [chunk][4 words], IQ2_S [32 index bytes][32 sign bytes].
// Tail: IQ2_XS [8 scale bytes], IQ2_S [8 bytes of high index bits][8 scale bytes].
template <typename DEC>
inline constexpr int kIq2Tail = (DEC::BX - 66) / 2;  // 16-bit words

template <typename DEC>
struct Iq2Rows {
  simd<uint32_t, 128> qs;
  simd<uint16_t, 8 * (kIq2Tail<DEC> ? kIq2Tail<DEC> : 1)> tail;
  simd<float, 8> d;
};

template <typename DEC, int HB, bool ODD>
inline Iq2Rows<DEC> iq_rows_iq2(simd<uint32_t, 256> blocks) SYCL_ESIMD_FUNCTION {
  constexpr int TW = kIq2Tail<DEC>;
  Iq2Rows<DEC> v;
  if constexpr (TW == 0) v.tail = simd<uint16_t, 8>(static_cast<uint16_t>(0));
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = iq_block_lead<DEC, HB, ODD>(r) / 2;
    simd<uint32_t, kBlockWords<DEC>> raw = iq_block_row<DEC>(blocks, r);
    auto x16 = raw.template bit_cast_view<uint16_t>();
    simd<uint16_t, 32> qs = x16.template select<32, 1>(h + 1);
    v.qs.template select<16, 1>(r * 16) = qs.template bit_cast_view<uint32_t>();
    if constexpr (TW > 0) v.tail.template select<TW, 1>(r * TW) = x16.template select<TW, 1>(h + 33);
    v.d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(x16[h])));
  }
  return v;
}

// One K32 chunk of the eight rows. The 64-bit table lookup needs two messages, the 32-bit one needs four.
template <typename DEC>
inline IqChunk iq_chunk_iq2(Iq2Rows<DEC> v, int jc) SYCL_ESIMD_FUNCTION {
  const uint64_t *grid = reinterpret_cast<const uint64_t *>(DEC::table32());
  if constexpr (DEC::kType == IqType::iq2_xxs) {
    const simd<uint32_t, 32> sh7 = (simd<uint32_t, 32>(0, 1) & 3u) * 7u;
    simd<uint32_t, 8> q8 = v.qs.template select<8, 16>(2 * jc);
    simd<uint32_t, 8> aux8 = v.qs.template select<8, 16>(2 * jc + 1);
    const simd<uint16_t, 32> idx = simd<uint8_t, 32>(q8.template bit_cast_view<uint8_t>());
    const simd<uint32_t, 32> auxb = aux8.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    const simd<uint32_t, 32> s7 = (auxb >> sh7) & 127u;
    const simd<uint16_t, 32> sb32 = s7 | ((esimd::cbit(s7) & 1u) << 7);
    const simd<float, 8> sw = (simd<float, 8>(aux8 >> 28u) + 0.5f) * (0.25f * v.d);
    const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup64<4>(idx, grid), sb32);
    return {A, sw, simd<float, 8>(0.f)};
  } else {
    simd<uint16_t, 32> idx, sb32;
    simd<uint32_t, 8> ls;
    auto tail = v.tail.template bit_cast_view<uint8_t>();
    if constexpr (DEC::kType == IqType::iq2_xs) {
      simd<uint16_t, 32> qv;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        simd<uint32_t, 2> q2 = v.qs.template select<2, 1>(r * 16 + 2 * jc);
        qv.template select<4, 1>(r * 4) = q2.template bit_cast_view<uint16_t>();
      }
      idx = qv & static_cast<uint16_t>(511);
      const simd<uint32_t, 32> s7 = simd<uint32_t, 32>(qv >> static_cast<uint16_t>(9));
      sb32 = simd<uint16_t, 32>(s7 | ((esimd::cbit(s7) & 1u) << 7));
      ls = simd<uint32_t, 8>(simd<uint8_t, 8>(tail.template select<8, 8>(jc)));
    } else {
      simd<uint32_t, 8> q8 = v.qs.template select<8, 16>(jc);
      simd<uint32_t, 8> s8 = v.qs.template select<8, 16>(8 + jc);
      simd<uint16_t, 8> qh = simd<uint8_t, 8>(tail.template select<8, 16>(jc));
      const simd<uint16_t, 32> qhb = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
      const simd<uint16_t, 32> sh = (simd<uint16_t, 32>(0, 1) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(1);
      idx = simd<uint16_t, 32>(simd<uint8_t, 32>(q8.template bit_cast_view<uint8_t>()));
      idx |= ((qhb >> sh) & static_cast<uint16_t>(3)) << static_cast<uint16_t>(8);
      sb32 = simd<uint16_t, 32>(simd<uint8_t, 32>(s8.template bit_cast_view<uint8_t>()));
      ls = simd<uint32_t, 8>(simd<uint8_t, 8>(tail.template select<8, 16>(8 + jc)));
    }
    const simd<float, 8> d4 = 0.25f * v.d;
    const simd<float, 8> sw = (simd<float, 8>(ls & 15u) + 0.5f) * d4;
    const simd<float, 8> sw2 = (simd<float, 8>(ls >> 4u) + 0.5f) * d4;
    const simd<int8_t, 256> A = iq_apply_signs_sg2(iq_lookup64<4>(idx, grid), sb32);
    return {A, sw, sw2};
  }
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

// Generic 8-weight-row half for remaining formats (IQ1_S, IQ1_M).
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
          dst = iq_fma<16>(p, sd * sw, dst.read());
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
    MxPanel p0{}, p1{};
    if (w0.packed) {
      p0 = mx_panel(w0, row_bytes, index);
      if constexpr (paired) p1 = mx_panel(w1, row_bytes, index);
    }
    simd<uint32_t, 128> q0(0u), q1(0u);
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      if (w0.packed && (j == ch.lo || j == 4)) {
        const int g0 = j & ~3;
        q0 = iq_mx_codes(p0, g0, ch.hi - g0);
        if constexpr (paired) q1 = iq_mx_codes(p1, g0, ch.hi - g0);
      }
      auto lo = iq_chunk_mx(w0, p0, row_bytes, index, j, q0);
      IqChunk hi;
      if constexpr (paired) hi = iq_chunk_mx(w1, p1, row_bytes, index, j, q1);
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
      const auto v0 = iq_block_rows<DEC, HB, ODD>(w0, row_bytes, off);
      simd<uint32_t, 256> v1;
      if constexpr (paired) v1 = iq_block_rows<DEC, HB, ODD>(w1, row_bytes, off);
      const auto r0 = iq_rows_q3k<HB, ODD>(v0);
      Q3kRows r1;
      if constexpr (paired) r1 = iq_rows_q3k<HB, ODD>(v1);
#pragma unroll 1
      for (int j = ch.lo; j < ch.hi; ++j) {
        auto lo = iq_chunk_q3k(r0, j);
        IqChunk hi;
        if constexpr (paired) hi = iq_chunk_q3k(r1, j);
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
    const auto v0 = iq_block_rows<DEC, HB, ODD>(w0, row_bytes, off);
    simd<uint32_t, 256> v1;
    if constexpr (paired) v1 = iq_block_rows<DEC, HB, ODD>(w1, row_bytes, off);
    const auto r0 = iq_rows_iq3xxs<HB, ODD>(v0);
    Iq3xxsRows r1;
    if constexpr (paired) r1 = iq_rows_iq3xxs<HB, ODD>(v1);
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      auto lo = iq_chunk_iq3xxs(r0, j);
      IqChunk hi;
      if constexpr (paired) hi = iq_chunk_iq3xxs(r1, j);
      iq_dp_pair<DEC, NT>(lo, hi, sb, j, n, acc0, acc1);
    }
  } else if constexpr (kIq2Dec<DEC>) {
    static_assert(paired);
    const auto v0 = iq_block_rows<DEC, HB, ODD>(w0, row_bytes, off);
    const auto v1 = iq_block_rows<DEC, HB, ODD>(w1, row_bytes, off);
    const auto r0 = iq_rows_iq2<DEC, HB, ODD>(v0);
    const auto r1 = iq_rows_iq2<DEC, HB, ODD>(v1);
#pragma unroll 1
    for (int j = ch.lo; j < ch.hi; ++j) {
      const auto lo = iq_chunk_iq2<DEC>(r0, j);
      const auto hi = iq_chunk_iq2<DEC>(r1, j);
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

// Super-block b0 + HB of an IQ2_* gate/up kernel (two SLM buffers). The reads of the next super-block's x go out before
// this one's weight loads and go to SLM after its arithmetic, so that no thread waits for x alone. n_next: n, or 0 after
// the last super-block. The reads run without a branch: the 24 registers are then free outside this function.
template <typename DEC, int HB, int NT, bool ODD, int Units, int Mine, typename CTX>
inline void iq_dp_sb_ahead(const IqDpArgs &a, const bf16 *const (&rp)[Mine], simd<uint64_t, Units * 16> rows, IqTile w0, IqTile w1,
                           bool live, int b0, int j, int items, uint32_t buf, uint32_t buf_next, int n, int n_next, CTX &c,
                           simd<float, kBank<DEC, NT>> &acc0, simd<float, kBank<DEC, NT>> &acc1) SYCL_ESIMD_FUNCTION {
  const int next = b0 + HB + 1, n_x = a.prequant ? n_next : 0;
  if (!a.prequant) iq_dp_stage_bf16<DEC::kIL>(rp, j, items, next, buf_next, n_next);
  const auto x = iq_dp_read_gate<Units>(reinterpret_cast<const uint32_t *>(a.src), rows, j, items, next, n_x);
  if (live) iq_dp_sb<DEC, HB, NT, ODD, false>(w0, w1, a.row_bytes, b0, buf, n, a.k_lo, a.k_hi, c, acc0, acc1);
  iq_dp_store_gate<Units>(x, j, items, buf_next, n_x);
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

// The 256 output columns of one strip of rows. An item has 8 or 16 of the columns: collect whole rows in the retired B
// buffer (512 bytes per row), then store 64 columns at a time instead of 16 or 32 bytes.
template <bool SINGLE, int Tiles>
inline void iq_dp_finish_down(const IqDpArgs &a, int p0, int n, int tile, int j, uint32_t buf,
                              simd<float, Tiles * 128> &acc0, simd<float, Tiles * 128> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr int width = SINGLE ? 8 : 16, items = 256 / width, words = width / 2;
  const simd<uint32_t, 16> at = simd<uint32_t, 16>(0u, 512u) + (buf + static_cast<uint32_t>(j * width * 2));
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    if (t * 16 >= n) break;
    simd<uint16_t, width * 16> cols;  // bf16 [column][row]
    simd<bf16, 128> y0 = acc0.template select<128, 1>(t * 128);
    cols.template select<128, 1>(0) = y0.template bit_cast_view<uint16_t>().read();
    if constexpr (!SINGLE) {
      simd<bf16, 128> y1 = acc1.template select<128, 1>(t * 128);
      cols.template select<128, 1>(128) = y1.template bit_cast_view<uint16_t>().read();
    }
    simd<uint32_t, words * 16> z;  // [column pair][row]
    auto pairs = z.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int k = 0; k < words; ++k) {
      pairs.template select<16, 2>(k * 32) = cols.template select<16, 1>(k * 32);
      pairs.template select<16, 2>(k * 32 + 1) = cols.template select<16, 1>(k * 32 + 16);
    }
    esimd::slm_scatter<uint32_t, words * 16, words>(at + static_cast<uint32_t>(t * 16 * 512), z);
  }
  esimd::barrier();
  for (int r = j; r < n && r < Tiles * 16; r += items) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      simd<uint32_t, 32> raw = esimd::slm_block_load<uint32_t, 32>(buf + static_cast<uint32_t>(r * 512 + c * 128));
      iq_store_down<64>(a, p0 + r, tile * 256 + c * 64, raw.template bit_cast_view<bf16>().read());
    }
  }
  esimd::barrier();
}

// Gate/up: SwiGLU, then the INT8 records of h. For a hot strip, the upper half of the work-group supplies the up
// projection through a separate 4 KiB region of the retired B buffer.
template <bool SINGLE, int Tiles>
inline void iq_dp_finish_gate(const IqDpArgs &a, int p0, int n, int cb, int tile, int ti, int j,
                              simd<float, Tiles * 128> &acc0, simd<float, Tiles * 128> &acc1) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    if (t * 16 >= n) break;
    simd<bf16, 128> y0 = acc0.template select<128, 1>(t * 128);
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

template <typename DEC, bool DOWN, int NT, bool ODD>
sycl::event iq_dp(sycl::queue &q, const IqDpArgs a, int nl, int tiles, int slices, bool adaptive = false) {
  constexpr int P = DEC::BX % 4 ? 2 : 1;
  constexpr bool single = kSingleProjection<DEC, NT>;
  constexpr int min_items = (DOWN ? 16 : 12) * (single ? 2 : 1);
  static_assert(16 * (single ? 2 : 1) <= kMaxXlGroup);
  constexpr int kMine = (NT * 16 + min_items - 1) / min_items;
  // The 512-byte parts of a super-block that one item stages, at most.
  constexpr int kUnits = (NT * (DOWN ? kInt8ChunksPerSb : kGateParts) + min_items - 1) / min_items;
  constexpr bool ahead = !DOWN && kIq2Dec<DEC>;
  // Down collects its output rows in the B buffers.
  static_assert(!DOWN || (single ? NT / 2 : NT) * 16 * 512 <= (single ? 1 : 2) * NT * kInt8SbTileStride);
  static_assert(2 * kBank<DEC, NT> * sizeof(float) <= 64 * 64);
  constexpr uint32_t kBuf = NT * kInt8SbTileStride;
  constexpr uint32_t kTab = DEC::kTableBytes;
  constexpr uint32_t kSlmBytes = kTab + (single ? 1u : 2u) * kBuf;
  static_assert(kSlmBytes <= 65536u && kSlmBytes >= 8192u);
  static_assert(P * DEC::BX % 4 == 0, "a step must be whole dwords");
  static_assert(!ODD || P == 2, "ODD requires blocks of 4 k + 2 bytes");
  const int ti = DOWN ? 16 : iq_gate_threads(a.inter_c);
  const int items = ti * (single ? 2 : 1);
  const size_t wg = static_cast<size_t>(items);
  // A sorted list has boundaries [0, n1, n1+n2, total]. Keep the
  // work-group count bounded without reading the counts on the host.
  const bool sorted = a.bins && adaptive;
  const int limit = DOWN ? 32 : 128;
  const int groups = sorted && nl > limit ? limit : nl;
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
          if (adaptive && !sorted && iq_dp_nt_for_rows(lp[2]) != NT) continue;
          const int e = lp[0], p0 = static_cast<int>(lp[1]) + first, left = static_cast<int>(lp[2]) - first;
          const int n = left < NT * 16 ? left : NT * 16;
          const uint8_t *blob = a.blobs[e];
          if (!blob || n <= 0) continue;
          const bf16 *rp[kMine]{};
          simd<uint64_t, kUnits * 16> rows(static_cast<uint64_t>(0));
          if constexpr (!DOWN) {
            if (a.prequant) {
              simd<uint32_t, kUnits * 16> xr;
#pragma unroll
              for (int i = 0; i < kUnits; ++i) {
                const int r0 = (j + i * items) / kGateParts * 16;
                const esimd::simd_mask<16> some = simd<int32_t, 16>(r0, 1) < n;
                xr.template select<16, 1>(i * 16) = esimd::gather<uint32_t, 16, 1>(
                    reinterpret_cast<const uint32_t *>(a.rowmap) + p0 + r0, simd<uint32_t, 16>(0u, 4u), some, simd<uint32_t, 16>(0u));
              }
              rows = simd<uint64_t, kUnits * 16>(xr) * static_cast<uint64_t>(a.src_ld * 2);
            } else {
#pragma unroll
              for (int i = 0; i < kMine; ++i) {
                const int r = j + i * items;
                if (r >= n) break;
                rp[i] = a.src + static_cast<size_t>(a.rowmap[p0 + r]) * a.src_ld;
              }
            }
          }
          const bool up = single && !DOWN && j >= ti;
          const int cb = DOWN ? tile * 256 + j * (single ? 8 : 16) : (tile * ti + (up ? j - ti : j)) * 8;
          const bool live = DOWN || cb < a.inter_c;
          const auto w0 = iq_tile<DEC>(blob + (up ? a.off1 : a.off0), live ? cb : 0, a.row_bytes, 0, a.packed);
          IqTile w1{};
          if constexpr (!single)
            w1 = iq_tile<DEC>(blob + (DOWN ? a.off0 : a.off1), live ? cb + (DOWN ? 8 : 0) : 0, a.row_bytes, 0, a.packed);
          constexpr bool no_ctx = kDirectChunkDec<DEC> || kIq2Dec<DEC>;
          std::conditional_t<no_ctx, EmptyIqCtx, IqCtx> c;
          if constexpr (!no_ctx) c = iq_ctx<DEC::kIL>();
          simd<float, kBank<DEC, NT>> acc0(0.f), acc1(0.f);
          const int NB = (a.K + kQK - 1) / kQK;
          if constexpr (!single) iq_dp_stage<DEC::kIL, DOWN, kUnits>(a, rp, rows, p0, j, items, 0, kTab, n);
          if constexpr (kTab) iq_slm_table<DEC, !single>(j, items);
          else if constexpr (!single) esimd::barrier();
          for (int b0 = 0; b0 < NB; b0 += P) {
            const uint32_t sb0 = kTab + (single ? 0 : (b0 & 1) * kBuf);
            const uint32_t sb1 = kTab + (single ? 0 : ((b0 + 1) & 1) * kBuf);
            if constexpr (single) {
              iq_dp_stage<DEC::kIL, DOWN, kUnits>(a, rp, rows, p0, j, items, b0, sb0, n);
              esimd::barrier();
            } else if (!ahead && b0 + 1 < NB) {
              iq_dp_stage<DEC::kIL, DOWN, kUnits>(a, rp, rows, p0, j, items, b0 + 1, sb1, n);
            }
            if constexpr (ahead)
              iq_dp_sb_ahead<DEC, 0, NT, ODD, kUnits>(a, rp, rows, w0, w1, live, b0, j, items, sb0, sb1, n, b0 + 1 < NB ? n : 0, c, acc0, acc1);
            else if (live) iq_dp_sb<DEC, 0, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb0, n, a.k_lo, a.k_hi, c, acc0, acc1);
            esimd::barrier();
            if constexpr (P == 2) {
              if (b0 + 1 < NB) {
                if constexpr (single) {
                  iq_dp_stage<DEC::kIL, DOWN, kUnits>(a, rp, rows, p0, j, items, b0 + 1, sb1, n);
                  esimd::barrier();
                } else if (!ahead && b0 + 2 < NB) {
                  iq_dp_stage<DEC::kIL, DOWN, kUnits>(a, rp, rows, p0, j, items, b0 + 2, sb0, n);
                }
                if constexpr (ahead)
                  iq_dp_sb_ahead<DEC, 1, NT, ODD, kUnits>(a, rp, rows, w0, w1, live, b0, j, items, sb1, sb0, n, b0 + 2 < NB ? n : 0, c, acc0, acc1);
                else if (live) iq_dp_sb<DEC, 1, NT, ODD, DOWN>(w0, w1, a.row_bytes, b0, sb1, n, a.k_lo, a.k_hi, c, acc0, acc1);
                esimd::barrier();
              }
            }
          }
          if constexpr (single) {
            constexpr int strip = NT / 2, half = strip * 16;
            if constexpr (DOWN) {
              iq_dp_finish_down<true, strip>(a, p0, n, tile, j, kTab, acc0, acc0);
              if (n > half) iq_dp_finish_down<true, strip>(a, p0 + half, n - half, tile, j, kTab, acc1, acc1);
            } else {
              iq_dp_finish_gate<true, strip>(a, p0, n, cb, tile, ti, j, acc0, acc0);
              if (n > half) iq_dp_finish_gate<true, strip>(a, p0 + half, n - half, cb, tile, ti, j, acc1, acc1);
            }
          } else if constexpr (DOWN) {
            iq_dp_finish_down<false, NT>(a, p0, n, tile, j, kTab, acc0, acc1);
          } else {
            iq_dp_finish_gate<false, NT>(a, p0, n, cb, tile, ti, j, acc0, acc1);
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
  if (blocks && blk_rows != 32 && blk_rows != 64 && blk_rows != 128)
    throw std::invalid_argument("moe_iq_rows dpas: blocks of 32, 64 or 128 rows");
  if (DEC::kType != IqType::mxfp4 && (a.row_bytes % 4 != 0) != ODD) throw std::invalid_argument("moe_iq_rows dpas: the row size does not fit this kernel (dword rows, or ODD rows of 4 k + 2 bytes)");
  if (!blocks) return iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles, 1);
  if constexpr (kDirectChunkDec<DEC>) {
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
