// Xenithium · moe_rows' routed experts over GGUF IQ card blobs on signed INT8 XMX DPAS (MoeShape::iq, prompts):
// gate_up and down of each block (MoeRowsScratch blk: <= 32, 64, or 128 list rows of one expert) or segment (seg: <= 16).
// Gate_up quantises x to signed int8 per 32-column group into SLM and fuses SwiGLU -> INT8 + fp32 scale directly into
// each live 32-column slot of sc.h (64-byte record: 32 B int8 codes + 4 B scale + 28 B zero pad), eliminating the
// redundant BF16 round-trip and re-quantisation in down. NT <= 4 uses double-buffered SLM; NT = 8 (128-row hot tiles)
// uses single-buffered SLM (45,056 B <= 64 KiB) to stay within hardware SLM and 256-GRF limits.
// Down skips every 32-column pad chunk outside [h_off(card), h_off(card) + inter_c), eliminating the 43.75% TP8
// zero-column waste (224 of 512 Down-K columns) in both SLM staging and XMX DPAS execution.
#include <stdexcept>
#include <string>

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
  uint32_t row_bytes, off0, off1;  // gate_up: the gate and up rows; down: off0 = the down rows
  float clamp;
  int hoff, inter_c, pad;  // gate_up: live columns [hoff, hoff + inter_c), pad zeros split across the two ends
  int k_lo, k_hi;  // live K column window [k_lo, k_hi) (down skips zero-padded 32-column chunks outside this window)
  bool dn_il;  // gate_up: interleave fused INT8 sc.h codes for IQ4_XS down (DecIq4xs::kIL)
};

template <typename DEC, bool DOWN, int NT, bool ODD>
class IqDpK;

// INT8 B + scales use 4,608 B per 16-row tile (36 KiB double-buffered at NT=4), leaving room for 8 KiB SLM tables
// even on 64-row blocks.
template <typename DEC, int NT>
constexpr int kGridBytes = (DEC::kType == IqType::iq1_s || DEC::kType == IqType::iq1_m) ? DEC::kTableBytes : 0;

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

// One 8-weight-row half (w0 -> acc0, or w1 -> acc1) of super-block b = b0 + HB against the NT INT8 B tiles in SLM.
// Decodes one row at a time into 8-row wq/ws buffers to keep register pressure low, then runs 8-cycle s8 x s8 -> s32
// XMX DPAS across live 32-column chunks [ch.lo, ch.hi).
template <typename DEC, int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_half(const uint8_t *wbase, uint32_t row_bytes, int b0, uint32_t sb, int n, SbChunks ch,
                       IqCtx &c, simd<float, NT * 128> &acc) SYCL_ESIMD_FUNCTION {
  constexpr int NS = DEC::NS;
  constexpr int kStart = (HB * DEC::BX) & ~3, o = (HB * DEC::BX) & 3;
  constexpr int NW = ODD ? (2 + DEC::BX + 3) / 4 : (o + DEC::BX + 3) / 4;
  const size_t off = static_cast<size_t>(b0) * DEC::BX + kStart;
  simd<int32_t, 8 * 64> wq;  // [8 weight rows][64 dwords of signed int8 weights]
  simd<float, 8 * 8> ws;     // [8 weight rows][8 chunk scales]
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int oo = ODD && (r & 1) ? (o + 2) & 3 : o;  // constant once unrolled
    const ptrdiff_t at = static_cast<ptrdiff_t>(r * row_bytes + off) + (o - oo);
    simd<uint32_t, NW> raw = iq_load<NW>(reinterpret_cast<const uint32_t *>(wbase + at));
    auto x8 = raw.template bit_cast_view<uint8_t>();
    auto x16 = raw.template bit_cast_view<uint16_t>();
    simd<int32_t, 64> w;
    simd<float, NS> sc;
    DEC::template weights<kGridBytes<DEC, NT> ? 3 : 1, 1>(x8, x16, oo, c, w, sc);
    if constexpr (NS == 16) {
      auto w8 = w.template bit_cast_view<int8_t>();
      simd<int32_t, 64> w32(0);
      simd<float, 8> sc32(0.f);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if constexpr (DOWN) {
          if (g < ch.lo || g >= ch.hi) continue;
        }
        simd<float, 32> wf;
        wf.template select<16, 1>(0) = simd<float, 16>(w8.template select<16, 1>(32 * g)) * static_cast<float>(sc[2 * g]);
        wf.template select<16, 1>(16) = simd<float, 16>(w8.template select<16, 1>(32 * g + 16)) * static_cast<float>(sc[2 * g + 1]);
        simd<int32_t, 8> q8;
        float d1 = 0.f;
        iq_quant32_esimd<false>(wf, q8, d1);
        w32.template select<8, 1>(g * 8) = q8;
        sc32[g] = d1;
      }
      wq.template select<64, 1>(r * 64) = w32;
      ws.template select<8, 1>(r * 8) = sc32;
    } else {
      wq.template select<64, 1>(r * 64) = w;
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
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float sw = ws[m * 8 + jc];
        acc.template select<16, 1>(t * 128 + m * 16) += simd<float, 16>(ci.template select<16, 1>(m * 16)) * (sd * sw);
      }
    }
  }
}

template <typename DEC, int HB, int NT, bool ODD, bool DOWN>
inline void iq_dp_sb(const uint8_t *w0, const uint8_t *w1, uint32_t row_bytes, int b0, uint32_t sb, int n,
                     int k_lo, int k_hi, IqCtx &c, simd<float, NT * 128> &acc0,
                     simd<float, NT * 128> &acc1) SYCL_ESIMD_FUNCTION {
  const SbChunks ch = DOWN ? iq_sb_live_chunks(b0 + HB, k_lo, k_hi) : SbChunks{0, kInt8ChunksPerSb};
  if (!ch.any()) return;
  iq_dp_half<DEC, HB, NT, ODD, DOWN>(w0, row_bytes, b0, sb, n, ch, c, acc0);
  iq_dp_half<DEC, HB, NT, ODD, DOWN>(w1, row_bytes, b0, sb, n, ch, c, acc1);
}

template <typename DEC, bool DOWN, int NT, bool ODD>
sycl::event iq_dp(sycl::queue &q, const IqDpArgs a, int nl, int tiles) {
  constexpr int P = DEC::BX % 4 ? 2 : 1;  // super-blocks per step (b0 even: its first byte is dword-aligned)
  constexpr int kMine = (NT * 16 + kTi - 1) / kTi;
  constexpr bool kDoubleBuf = (NT <= 4);
  constexpr uint32_t kBuf = NT * kInt8SbTileStride;
  constexpr uint32_t kTab = kGridBytes<DEC, NT>;
  constexpr uint32_t kSlmRaw = kTab + (kDoubleBuf ? 2u : 1u) * kBuf;
  constexpr uint32_t kSlmBytes = kSlmRaw < 4096u ? 4096u : kSlmRaw;
  static_assert(kSlmBytes <= 65536u, "moe_iq_rows SLM exceeds 64 KiB hardware limit");
  static_assert(P * DEC::BX % 4 == 0, "a step must be whole dwords");
  static_assert(!ODD || (DOWN && P == 2), "ODD: down rows of super-blocks that are not whole dwords");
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
        const size_t row_off = live ? static_cast<size_t>(cb) * a.row_bytes : 0;
        const uint8_t *w0 = blob + a.off0 + row_off;
        const uint8_t *w1 = DOWN ? w0 + 8 * static_cast<size_t>(a.row_bytes) : blob + a.off1 + row_off;
        IqCtx c = iq_ctx<DEC::kIL>();
        simd<float, NT * 128> acc0(0.f), acc1(0.f);  // [tile][weight row m][list row]: rows 0-7, rows 8-15
        const int NB = a.K / kQK;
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

template <typename DEC, bool DOWN, bool ODD = false>
sycl::event iq_dp_nt(sycl::queue &q, const IqDpArgs &a, int nl, int tiles, bool blocks, int blk_rows) {
  if (blocks && blk_rows != 32 && blk_rows != 64 && blk_rows != 128)
    throw std::invalid_argument("moe_iq_rows dpas: blocks of 32, 64 or 128 rows");
  if ((a.row_bytes % 4 != 0) != ODD) throw std::invalid_argument("moe_iq_rows dpas: the row size does not fit this kernel (dword rows, or ODD rows of 4 k + 2 bytes)");
  return !blocks           ? iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles)
         : blk_rows == 128 ? iq_dp<DEC, DOWN, 8, ODD>(q, a, nl, tiles)
         : blk_rows == 64  ? iq_dp<DEC, DOWN, 4, ODD>(q, a, nl, tiles)
                           : iq_dp<DEC, DOWN, 2, ODD>(q, a, nl, tiles);
}

}  // namespace

sycl::event moe_iq_rows_gate_up_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n, a.rowmap = sc.row;
  a.src = x, a.out = sc.h, a.K = s.hidden, a.src_ld = s.hidden, a.out_ld = l.dn_k();  // h rows: dn_k columns (GLM: inter_c)
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.off0 = static_cast<uint32_t>(l.gate), a.off1 = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  a.hoff = l.h_off(s.card), a.pad = l.h_pad, a.inter_c = l.inter_c();
  a.k_lo = 0, a.k_hi = s.hidden;
  a.dn_il = l.dn == IqType::iq4_xs;
  if (!iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_gate_up_dpas: the card's 32-column groups must fit in the down window");
  const int tiles = (a.inter_c + kTi * 8 - 1) / (kTi * 8);
  switch (l.gu) {
    case IqType::iq2_xxs: return iq_dp_nt<DecIq2xxs, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq2_xs: return iq_dp_nt<DecIq2xs, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq2_s: return iq_dp_nt<DecIq2s, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq3_s: return iq_dp_nt<DecIq3s, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::mxfp4: return iq_dp_nt<DecMxfp4Device, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq4_xs: return iq_dp_nt<DecIq4xs, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq1_m: return iq_dp_nt<DecIq1m, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq1_s: return iq_dp_nt<DecIq1s, false>(q, a, max_lst, tiles, blocks, blk_rows);
    default:
      throw std::invalid_argument("moe_iq_rows_gate_up_dpas: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_xs, iq2_s, iq3_s, iq4_xs, iq1_m)");
  }
}

sycl::event moe_iq_rows_down_dpas(sycl::queue &q, const MoeShape &s, int max_lst, const MoeWeights &w, const MoeRowsScratch &sc, bool blocks, int blk_rows) {
  const IqBlobLayout &l = w.iq;
  IqDpArgs a{};
  a.blobs = w.blobs, a.lst = blocks ? sc.blk : sc.seg, a.lst_n = blocks ? sc.blk_n : sc.seg_n, a.rowmap = nullptr;
  a.src = sc.h, a.out = sc.y, a.K = l.dn_k(), a.src_ld = l.dn_k(), a.out_ld = s.hidden;  // GLM: dn_k = inter_c
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.off0 = static_cast<uint32_t>(l.down), a.off1 = 0;
  if (l.h_pad > 0 && !iq_dp_window_ok(l, s.card))
    throw std::invalid_argument("moe_iq_rows_down_dpas: the card's 32-column groups must fit in the down window");
  a.k_lo = l.h_pad > 0 ? l.h_off(s.card) : 0;
  a.k_hi = a.k_lo + l.inter_c();
  if (s.hidden % (kTi * 16)) throw std::invalid_argument("moe_iq_rows_down_dpas: hidden must be a multiple of 256");
  const int tiles = s.hidden / (kTi * 16);
  switch (l.dn) {
    case IqType::iq3_xxs: return (a.row_bytes % 4 != 0) ? iq_dp_nt<DecIq3xxs, true, true>(q, a, max_lst, tiles, blocks, blk_rows)
                                                        : iq_dp_nt<DecIq3xxs, true, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::mxfp4: return iq_dp_nt<DecMxfp4Device, true>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq4_xs: return iq_dp_nt<DecIq4xs, true>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::q6_k: return (a.row_bytes % 4 != 0) ? iq_dp_nt<DecQ6k, true, true>(q, a, max_lst, tiles, blocks, blk_rows)
                                                     : iq_dp_nt<DecQ6k, true, false>(q, a, max_lst, tiles, blocks, blk_rows);
    // DeepSeek: 5 or 3 super-blocks per card row (ODD), or 2 super-blocks on TP8 (even)
    case IqType::iq2_xxs: return (a.row_bytes % 4 != 0) ? iq_dp_nt<DecIq2xxs, true, true>(q, a, max_lst, tiles, blocks, blk_rows)
                                                        : iq_dp_nt<DecIq2xxs, true, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq2_xs: return (a.row_bytes % 4 != 0) ? iq_dp_nt<DecIq2xs, true, true>(q, a, max_lst, tiles, blocks, blk_rows)
                                                       : iq_dp_nt<DecIq2xs, true, false>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq1_m: return iq_dp_nt<DecIq1m, true>(q, a, max_lst, tiles, blocks, blk_rows);
    case IqType::iq1_s: return (a.row_bytes % 4 != 0) ? iq_dp_nt<DecIq1s, true, true>(q, a, max_lst, tiles, blocks, blk_rows)
                                                      : iq_dp_nt<DecIq1s, true, false>(q, a, max_lst, tiles, blocks, blk_rows);
    default:
      throw std::invalid_argument("moe_iq_rows_down_dpas: down type " + std::to_string(static_cast<int>(l.dn)) +
                                  " has no kernel (iq3_xxs, iq4_xs, q6_k; DeepSeek's odd rows: iq2_xxs, iq2_xs, iq1_m)");
  }
}

}  // namespace xenithium::kernels
