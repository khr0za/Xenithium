// Xenithium · moe_rows' routed experts over GGUF IQ card blobs on DPAS (MoeShape::iq, prompts): gate_up and down of
// each block (MoeRowsScratch blk: <= 32 list rows of one expert) or segment (seg: <= 16) of the expert list. Its own TU
// because it needs 256 GRF: built in xenithium_kernels_xl (-doubleGRF).
// Activations stay bf16 (no int8 rounding, unlike the decode path). Each thread decodes 16 weight rows of a super-block
// to int8 (the decoders of moe_iq_dec.hpp), and per DPAS call widens 8 rows x 16 k to bf16 with their scale (d times
// the 16- or 32-group scale: bf16 rounds it, 2^-9 relative, about 1e-6 in NMSE). DPAS: A = 8 weight rows x 16 k,
// B = 16 k x 16 list rows (VNNI), staged once per super-block in SLM by the work-group (double-buffered), C = fp32.
// gate_up: a thread = 8 gate and 8 up rows (8 h columns) over the whole hidden k. down: a thread = 16 down rows (16 y
// columns) over this card's k (inter_c).
// DeepSeek: gate_up places inter_c columns at h_off(card) and zeros the rest of each dn_k window.
// IQ1_S down rows have 5, 3 or 2 super-blocks on TP2, TP4 or TP8 (250, 150 or 100 bytes).
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "moe/moe_iq_dec.hpp"
#include "moe/moe_mxfp4_dec.hpp"
#include "moe/moe_iq_launch.hpp"

namespace xenithium::kernels {
namespace {

using namespace iqk;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kTi = 16;  // threads per work-group
constexpr int kTileBytes = 16 * 16 * 2;  // one B tile: 16 k x 16 rows of bf16
constexpr int kSbBytes = 16 * kTileBytes;  // the 16 B tiles (calls) of one super-block for 16 rows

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
};

template <typename DEC, bool DOWN, int NT, bool ODD>
class IqDpK;

// The 64-row kernel already uses all 64 KiB of SLM for B. Smaller tiles
// can share the IQ1_S grid across all 16 work-items and all super-blocks.
template <typename DEC, int NT>
constexpr int kGridBytes = DEC::kType == IqType::iq1_s && NT < 4 ? DEC::kTableBytes : 0;

// One super-block (256 k from k0) of the work-group's NT x 16 rows into SLM buffer buf as B tiles
// [tile][call][k pair][row] (dwords of 2 bf16). IL: each 32-group in pair order (v0, v16, v1, v17...), IQ4_XS's order.
template <bool IL, int NT>
inline void iq_dp_stage(const bf16 *const (&rp)[(NT * 16 + kTi - 1) / kTi], int j, int k0, uint32_t buf, int n) SYCL_ESIMD_FUNCTION {
  constexpr int kMine = (NT * 16 + kTi - 1) / kTi;
  static_assert(NT * 16 % kTi == 0, "every thread stages the same number of rows");
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    if (i * kTi >= n) break;
    const int r = j + i * kTi;
    // A sparse expert still uses 16 DPAS columns. Zero the unused columns in SLM
    // instead of loading the last activation once for each empty column.
    simd<uint32_t, 128> v(0u);
    if (r < n) {
      v.template select<64, 1>(0) = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(rp[i] + k0));
      v.template select<64, 1>(64) = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(rp[i] + k0 + 128));
    }
    if constexpr (IL) {
      simd<uint16_t, 256> a = v.template bit_cast_view<uint16_t>(), p;
      auto s2 = a.template bit_cast_view<uint16_t, 8, 32>();
      auto d2 = p.template bit_cast_view<uint16_t, 8, 32>();
      d2.template select<8, 1, 16, 2>(0, 0) = s2.template select<8, 1, 16, 1>(0, 0);
      d2.template select<8, 1, 16, 2>(0, 1) = s2.template select<8, 1, 16, 1>(0, 16);
      v = p.template bit_cast_view<uint32_t>();
    }
    // pair i of row r -> dword (r / 16) 2048 + 16 i + r % 16
    const uint32_t base = buf + static_cast<uint32_t>(((r / 16) * 2048 + r % 16) * 4);
    const simd<uint32_t, 16> step(0, 64);
#pragma unroll
    for (int c = 0; c < 8; ++c) esimd::slm_scatter<uint32_t, 16>(step + (base + c * 16 * 64), simd<uint32_t, 16>(v.template select<16, 1>(c * 16)));
  }
}

// Super-block b = b0 + HB (b0 even when a super-block is not whole dwords) of the thread's 16 weight rows (w0: rows
// 0-7, w1: rows 8-15) against the NT B tiles of SLM buffer sb: acc0 (rows 0-7), acc1 (rows 8-15) += A x B.
// The raw load starts at the dword that holds the super-block's first byte (o: its byte in the load).
// ODD (row_bytes % 4 == 2, w0 dword-aligned): odd rows start at byte 2 of a dword, so their o is (o + 2) % 4. An even
// row's last super-block reads 2 bytes of the next (odd) row; an odd row's reads end at its last byte.
template <typename DEC, int HB, int NT, bool ODD>
inline void iq_dp_sb(const uint8_t *w0, const uint8_t *w1, uint32_t row_bytes, int b0, uint32_t sb, int n, IqCtx &c, simd<float, NT * 128> &acc0,
                     simd<float, NT * 128> &acc1) SYCL_ESIMD_FUNCTION {
  constexpr int NS = DEC::NS;
  constexpr int kStart = (HB * DEC::BX) & ~3, o = (HB * DEC::BX) & 3;
  constexpr int NW = ODD ? (2 + DEC::BX + 3) / 4 : (o + DEC::BX + 3) / 4;  // HB 0 of a pair reads up to 2 bytes of super-block 1
  const size_t off = static_cast<size_t>(b0) * DEC::BX + kStart;
  simd<uint32_t, NW> raw[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int oo = ODD && (r & 1) ? (o + 2) & 3 : o;  // a constant once unrolled
    const ptrdiff_t at = static_cast<ptrdiff_t>((r % 8) * row_bytes + off) + (o - oo);  // an odd row's first load: 2 bytes before it
    raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>((r < 8 ? w0 : w1) + at));
  }
  simd<int32_t, 16 * 64> wq;  // [row][64 dwords of int8 weights]
  simd<float, 16 * NS> ws;  // [row][group scale]
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    auto x8 = raw[r].template bit_cast_view<uint8_t>();
    auto x16 = raw[r].template bit_cast_view<uint16_t>();
    simd<int32_t, 64> w;
    simd<float, NS> sc;
    const int oo = ODD && (r & 1) ? (o + 2) & 3 : o;
    DEC::template weights<kGridBytes<DEC, NT> ? 3 : 1, 1>(x8, x16, oo, c, w, sc);
    wq.template select<64, 1>(r * 64) = w;
    ws.template select<NS, 1>(r * NS) = sc;
  }
  constexpr int kGs = NS == 16 ? 1 : 2;  // calls per scale group
#pragma unroll
  for (int jc = 0; jc < 16; ++jc) {
    simd<bf16, 128> A0, A1;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const simd<float, 16> f0 = wq.template bit_cast_view<int8_t>().template select<16, 1>(m * 256 + jc * 16);
      const simd<float, 16> f1 = wq.template bit_cast_view<int8_t>().template select<16, 1>((8 + m) * 256 + jc * 16);
      const float s0 = ws[m * NS + jc / kGs], s1 = ws[(8 + m) * NS + jc / kGs];
      A0.template select<16, 1>(m * 16) = simd<bf16, 16>(f0 * s0);
      A1.template select<16, 1>(m * 16) = simd<bf16, 16>(f1 * s1);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (t * 16 >= n) break;  // no B tile staged for an empty part of this expert's block
      const uint32_t ob = sb + static_cast<uint32_t>((t * 16 + jc) * kTileBytes);
      simd<uint32_t, 128> bv;
      bv.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(ob);
      bv.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(ob + 256);
      const simd<bf16, 256> B = bv.template bit_cast_view<bf16>();
      simd<float, 128> c0 = acc0.template select<128, 1>(t * 128);
      c0 = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, B, A0);
      acc0.template select<128, 1>(t * 128) = c0;
      simd<float, 128> c1 = acc1.template select<128, 1>(t * 128);
      c1 = xmx::dpas<8, 8, float, float, bf16, bf16>(c1, B, A1);
      acc1.template select<128, 1>(t * 128) = c1;
    }
  }
}

template <typename DEC, bool DOWN, int NT, bool ODD>
sycl::event iq_dp(sycl::queue &q, const IqDpArgs a, int nl, int tiles) {
  constexpr int P = DEC::BX % 4 ? 2 : 1;  // super-blocks per step (b0 even: its first byte is dword-aligned)
  constexpr int kMine = (NT * 16 + kTi - 1) / kTi;
  constexpr uint32_t kBuf = NT * kSbBytes;
  constexpr uint32_t kTab = kGridBytes<DEC, NT>;
  static_assert(P * DEC::BX % 4 == 0, "a step must be whole dwords");
  static_assert(!ODD || (DOWN && P == 2), "ODD: down rows of super-blocks that are not whole dwords");
  return q.parallel_for<IqDpK<DEC, DOWN, NT, ODD>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(tiles) * kTi}, {1, static_cast<size_t>(kTi)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + 2 * kBuf>();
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
        iq_dp_stage<DEC::kIL, NT>(rp, j, 0, kTab, n);
        if constexpr (kTab) iq_slm_table<DEC>(j, kTi);  // includes the first B barrier
        else esimd::barrier();
        for (int b0 = 0; b0 < NB; b0 += P) {
          const uint32_t sb0 = kTab + (b0 & 1) * kBuf, sb1 = kTab + ((b0 + 1) & 1) * kBuf;
          if (b0 + 1 < NB) iq_dp_stage<DEC::kIL, NT>(rp, j, (b0 + 1) * kQK, sb1, n);
          if (live) iq_dp_sb<DEC, 0, NT, ODD>(w0, w1, a.row_bytes, b0, sb0, n, c, acc0, acc1);
          esimd::barrier();  // super-block b0's SLM reads are done and b0 + 1 is staged
          if constexpr (P == 2) {
            if (b0 + 1 < NB) {  // DeepSeek's down: NB 5, the last pair has one super-block (uniform)
              if (b0 + 2 < NB) iq_dp_stage<DEC::kIL, NT>(rp, j, (b0 + 2) * kQK, sb0, n);
              if (live) iq_dp_sb<DEC, 1, NT, ODD>(w0, w1, a.row_bytes, b0, sb1, n, c, acc0, acc1);
              esimd::barrier();
            }
          }
        }
        if (!live) return;
        // C [m][list row] -> out rows p0 + t 16 + row
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t * 16 >= n) break;
          if constexpr (DOWN) {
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
          } else {
            simd<float, 128> gb = simd<bf16, 128>(acc0.template select<128, 1>(t * 128)), ub = simd<bf16, 128>(acc1.template select<128, 1>(t * 128));
            if (a.clamp > 0.f) {
              gb = esimd::min<float>(gb, simd<float, 128>(a.clamp));
              ub = esimd::max<float>(esimd::min<float>(ub, simd<float, 128>(a.clamp)), simd<float, 128>(-a.clamp));
            }
            simd<bf16, 128> hv = gb * esimd::inv(simd<float, 128>(1.f) + esimd::exp(-gb)) * ub;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
              simd<bf16, 8> v = hv.template select<8, 16>(r);
              if (t * 16 + r < n)
                esimd::block_store<uint32_t, 4>(reinterpret_cast<uint32_t *>(a.out + static_cast<size_t>(p0 + t * 16 + r) * a.out_ld + a.hoff + cb),
                                                v.template bit_cast_view<uint32_t>().read());
            }
          }
        }
        if constexpr (!DOWN) {  // DeepSeek: tile 0 zeros the pad columns of its staged rows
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
  if (blocks && blk_rows != 32 && blk_rows != 64) throw std::invalid_argument("moe_iq_rows dpas: blocks of 32 or 64 rows");
  if ((a.row_bytes % 4 != 0) != ODD) throw std::invalid_argument("moe_iq_rows dpas: the row size does not fit this kernel (dword rows, or ODD rows of 4 k + 2 bytes)");
  return !blocks         ? iq_dp<DEC, DOWN, 1, ODD>(q, a, nl, tiles)
         : blk_rows == 64 ? iq_dp<DEC, DOWN, 4, ODD>(q, a, nl, tiles)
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
