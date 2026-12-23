// Xenithium · the decode MoE's routed experts over GGUF IQ card blobs (MoeShape::iq): gate_up and down.
// Decoders after our own ESIMD MoE GEMV for llama.cpp's SYCL backend (idea: tinygrad): one work-item computes R
// weight rows over NB super-blocks of k, decodes in registers and uses dp4a or signed DPAS on int8 activations (the Q8 rule of
// llama.cpp's quantize_q8_1: one scale per 32 values). Grid types put the signs on the weight bytes with
// (g ^ m) + (m & 1): grid values are never 0, so no carry crosses a byte.
// The activations (x for gate_up, h for down) are quantised once by a small launch first (iq_prequant); without room
// for its records, each work-item quantises those of its own k range for every row it computes. A slot's rows (its
// route mask) run in passes of MR rows: every pass decodes the weights again and reuses them for MR rows.
// gate_up work-group = one tile of R h columns of one slot: S work-items along k for the gate rows, S for the up rows;
// item 0 sums the parts through SLM and stores h. down work-group = G row groups of R output rows x S items along k.
// DeepSeek (IqBlobLayout h_pad > 0): a card's down rows hold 5 super-blocks (k = dn_k = inter_c + h_pad). gate_up writes
// h at column card x h_pad of a dn_k-column window and zeros the rest of the window. down runs NB 5, S 1.
// On 4 cards: 3 super-blocks, h at column h_off(card) (0, 64, 128, 192), down runs NB 3.
// On 8 cards: 2 super-blocks, 288 h columns starting at 32 x card, zero padding on both sides.
// Four launch forms have a switch each (default on; =0 gives the form before it, with the same bits): XEN_IQ_ROW2,
// XEN_IQ_GRID6, XEN_IQ_HPQ (below) and the groups field of XEN_IQ_DN (IqConfig).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "moe/moe_iq_launch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "moe/iq_decode_pass.hpp"
#include "moe/moe_iq_dec.hpp"
#include "moe/moe_mxfp4_dec.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

IqConfig iq_config_from_env(const char *name, IqConfig def) {
  const std::optional<std::string_view> e = util::env_text(name);
  if (!e || e->empty()) return def;
  IqConfig c = def;
  std::sscanf(e->data(), "%d,%d,%d,%d,%d", &c.lookup, &c.signs, &c.rows, &c.nb, &c.groups);  // the environment's text ends in NUL
  return c;
}

namespace {

using namespace iqk;
namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using bf16 = moe_bf16;

constexpr int kIqSMax = 16;  // gate_up: work-items along k of gate or up, at most (SLM sizing)
constexpr int kIqDnItems = 32;  // down: work-items of a work-group (groups x k items), at most (SLM sizing)

// ---- one row, the same bits in every kernel ----------------------------------------------------------------------------
// A row's h and partial must not depend on the kernel that computes it (the 1-row kernel, a 4-row pass, the 1-row pass
// inside the 4-row kernel, a list kernel): greedy decode at 1 row, at 4 rows and with MTP must give the same tokens.
// The build's fast floating point broke that: it regrouped the product (ls + 0.5) d dy p per call site, e.g.
// ((ls + 0.5) d) dy in the 1-row kernel and (d dy) (ls + 0.5) in the 1-row pass of the 4-row kernel (vISA, type
// iq2_xxs), a rounding difference. So:
// - this file compiles with -fno-associative-math (src/kernels/CMakeLists.txt): the products and sums below keep the
//   order they are written in. Contraction stays on (the mad of iq_dot).
// - iq_rows' accumulators start from IqGuArgs / IqDnArgs::zero, a kernel argument: every 8-float slice then starts as
//   mad(p, t, zero). From a literal 0 the compiler folded slice 0's first add away, and the add of the first two
//   products that remained could contract on either product.
// The written order is the one the fast build gave the 1-row kernel and the 4-row pass (iq2_xxs gate_up), so their
// bits stay. tests/test_moe_iq.cpp, "Passes by live row count", compares the bits on a card.

// A decoder with mins() (q4_k): a weight is scale x code - min, so a 32-group's dot is scale x (codes . a) - min x sum(a).
template <typename DEC>
constexpr bool kIqMin = std::is_same_v<DEC, DecQ4k>;

// The sum of each 32-group's activations (its int8 codes x its scale) of N super-blocks: [N][8].
template <int N>
inline simd<float, N * 8> iq_group_sums(simd<int32_t, N * 64> &aq, simd<float, N * 8> &ad) SYCL_ESIMD_FUNCTION {
  simd<float, N * 8> s;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const simd<int32_t, 64> a = aq.template select<64, 1>(i * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), simd<int32_t, 64>(0x01010101), a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
    s.template select<8, 1>(i * 8) = simd<float, 8>(p8) * ad.template select<8, 1>(i * 8);
  }
  return s;
}

// R weight rows x NB blocks (row stride rb) against MR activation rows -> sums [MR][R].
// NB x BX = 2 mod 4 (DeepSeek's 5-block down rows of 330 / 370 bytes): raw[r] of an odd row r starts 2 bytes before
// the row (iq_down), so its blocks are at byte 2 + b BX.
template <typename DEC, int LK, int SG, int NB, int R, int MR>
inline simd<float, MR * R> iq_rows(simd<uint32_t, (NB * DEC::BX + 3) / 4> (&raw)[R], IqCtx &c, simd<int32_t, MR * NB * 64> &aq,
                                   simd<float, MR * NB * 8> &ad, float zero) SYCL_ESIMD_FUNCTION {
  constexpr bool kOdd = NB * DEC::BX % 4 != 0;
  simd<float, MR * R * 8> acc(zero);
  simd<float, MR * NB * 8> asum;
  if constexpr (kIqMin<DEC>) asum = iq_group_sums<MR * NB>(aq, ad);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    auto x8 = raw[r].template bit_cast_view<uint8_t>();
    auto x16 = raw[r].template bit_cast_view<uint16_t>();
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      simd<int32_t, 64> w;
      simd<float, DEC::NS> sc;
      DEC::template weights<LK, SG>(x8, x16, b * DEC::BX + (kOdd && (r & 1) ? 2 : 0), c, w, sc);
      iq_dot<DEC, NB, R, MR>(w, sc, aq, ad, r, b, zero, acc);
      if constexpr (kIqMin<DEC>) {
        const simd<float, 8> mn = DEC::mins(x8, x16, b * DEC::BX + (kOdd && (r & 1) ? 2 : 0));
#pragma unroll
        for (int m = 0; m < MR; ++m) {
          auto dst = acc.template select<8, 1>((m * R + r) * 8);
          dst = iq_mad<8>(-mn, asum.template select<8, 1>((m * NB + b) * 8).read(), dst.read());
        }
      }
    }
  }
  return half_sum<MR * R, 2>(half_sum<MR * R, 4>(half_sum<MR * R, 8>(acc)));
}

template <int N>
inline simd<float, N> iq_sigmoid(simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(simd<float, N>(1.f) + esimd::exp(-x));
}

// ---- pre-quantised activations ---------------------------------------------------------------------------------------
// The int8 codes and 32-group scales of the activations, made once per launch by iq_prequant (the same iq_quant rule,
// so the same bits) instead of by every work-item: a gate_up work-group quantised all of x again (inter_c / 8 times
// per slot), a down work-item its h range (groups times per work-group). A row record: K codes (pair order when IL)
// at byte 0, K / 32 fp32 scales at byte doff. base null = the work-items quantise (XEN_IQ_PREQ=0).
struct IqPq {
  const uint8_t *base = nullptr;
  size_t rstride = 0;  // bytes from one row record to the next
  uint32_t doff = 0;
};

// N dwords, L1 cached (the activations: every work-group of the launch reads them).
template <int N>
inline simd<uint32_t, N> iq_load_c(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : 8;
  static_assert(N % 8 == 0, "iq_load_c: whole 8-dword blocks");
  simd<uint32_t, N> v;
  v.template select<P, 1>(0) = esimd::block_load<uint32_t, P>(p);
  if constexpr (N > P) v.template select<N - P, 1>(P) = iq_load_c<N - P>(p + P);
  return v;
}
template <int N>
inline void iq_store(uint32_t *p, simd<uint32_t, N> v) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : 8;
  static_assert(N % 8 == 0, "iq_store: whole 8-dword blocks");
  esimd::block_store<uint32_t, P>(p, v.template select<P, 1>(0).read());
  if constexpr (N > P) iq_store<N - P>(p + P, v.template select<N - P, 1>(P).read());
}

// The pass's activations of one work-item: NB super-blocks at super-block sb0 of record row `row`.
template <int NB>
inline void iq_pq_load(const IqPq &pq, size_t row, int sb0, simd<int32_t, NB * 64> &q, simd<float, NB * 8> &d) SYCL_ESIMD_FUNCTION {
  const uint8_t *rp = pq.base + row * pq.rstride;
  simd<uint32_t, NB * 64> qv = iq_load_c<NB * 64>(reinterpret_cast<const uint32_t *>(rp + static_cast<size_t>(sb0) * kQK));
  simd<uint32_t, NB * 8> dv = iq_load_c<NB * 8>(reinterpret_cast<const uint32_t *>(rp + pq.doff + static_cast<size_t>(sb0) * 32));
  q = qv.template bit_cast_view<int32_t>();
  d = dv.template bit_cast_view<float>();
}

// Entry of (slot u, row r) in sc.h / sc.partial: [slot][row] up to 32 rows, ranked (row, rank) at 64 rows.
inline size_t iq_slot_entry(const MoeRoute *rt, int u, int r, int kM, int topk) SYCL_ESIMD_FUNCTION {
  if (kM <= kStepRows32) return static_cast<size_t>(u) * kM + r;
  static_assert(kMoeMaxTopk == 16, "a row's slot list is one 16-lane load");
  const esimd::simd<int16_t, kMoeMaxTopk> list =
      esimd::block_load<int16_t, kMoeMaxTopk>(&rt->row_slot[r][0], esimd::properties{esimd::alignment<4>});
  const esimd::simd<int16_t, kMoeMaxTopk> lane(0, 1);
  const esimd::simd_mask<kMoeMaxTopk> before = (list < static_cast<int16_t>(u)) & (lane < static_cast<int16_t>(rt->row_n[r]));
  const int rank = static_cast<int>(esimd::cbit(esimd::pack_mask(before)));
  return static_cast<size_t>(r) * (topk + 1) + rank;
}

template <bool IL, bool ROUTE, int NB>
class IqPreQuantK;

// ROUTE false (x): work-group u = row u of src [n][sld]; record u. ROUTE true (h): work-group u = slot u of the route
// record, its masked rows (a null blob: none), row r of src at entry(u, r) x sld; record entry(u, r). A work-item: NB x 256 values
// (DeepSeek's down, K = 1280: NB 1).
template <bool IL, bool ROUTE, int NB = 2>
sycl::event iq_prequant(sycl::queue &q, const MoeRoute *rt, int n, const bf16 *src, size_t sld, int K, int kM, uint8_t *dst, size_t rstride,
                        uint32_t doff, int topk = 0) {
  const int items = (K + NB * kQK - 1) / (NB * kQK);
  return q.parallel_for<IqPreQuantK<IL, ROUTE, NB>>(
      sycl::nd_range<2>({static_cast<size_t>(n), static_cast<size_t>(items)}, {1, static_cast<size_t>(items)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int u = static_cast<int>(it.get_group(0)), sb0 = static_cast<int>(it.get_local_id(1)) * NB;
        uint32_t m_lo = 1u, m_hi = 0u;
        if constexpr (ROUTE) {
          if (u >= rt->count || rt->blob[u] == nullptr) return;
          m_lo = rt->mask[u];
          m_hi = kM > kStepRows32 ? rt->mask_hi[0][u] : 0u;
        }
        while (m_lo || m_hi) {
          size_t entry = static_cast<size_t>(u);
          if constexpr (ROUTE) {
            const bool in_lo = m_lo != 0u;
            const int row = in_lo ? __builtin_ctz(m_lo) : 32 + __builtin_ctz(m_hi);
            if (in_lo) m_lo &= m_lo - 1u;
            else m_hi &= m_hi - 1u;
            entry = iq_slot_entry(rt, u, row, kM, topk);
          } else {
            m_lo = 0u;
          }
          simd<int32_t, NB * 64> qv;
          simd<float, NB * 8> dv;
          const bf16 *input = src + entry * sld + static_cast<size_t>(sb0) * kQK;
          if constexpr (ROUTE && !IL && NB == 1) iq_quant_mx(input, K - sb0 * kQK, qv, dv);
          else iq_quant<NB, IL>(input, qv, dv);
          uint8_t *rp = dst + entry * rstride;
          iq_store<NB * 64>(reinterpret_cast<uint32_t *>(rp + static_cast<size_t>(sb0) * kQK), qv.template bit_cast_view<uint32_t>().read());
          iq_store<NB * 8>(reinterpret_cast<uint32_t *>(rp + doff + static_cast<size_t>(sb0) * 32), dv.template bit_cast_view<uint32_t>().read());
        }
      });
}

// XEN_IQ_PREQ=0 makes the work-items quantise their own activations, the fallback when the pre-quantised records do not
// fit; the tests use it to check that both forms give the same bits.
bool iq_preq_on() { return util::env_unless_zero("XEN_IQ_PREQ"); }

bool iq_env_on(const char *name) { return util::env_unless_zero(name); }
// XEN_IQ_ROW2=0: a pass with two live rows left runs the 4-row pass against copies of the second row; default: the
// 2-row pass (iq_pass_rows_n).
bool iq_row2_on() { return iq_env_on("XEN_IQ_ROW2"); }
// XEN_IQ_GRID6=0: one work-group row per route slot (rows x topk; a slot past the list or with a null blob returns at
// once); default: the work-group rows run over MoeRoute::hot on iq_grid_rows' capped grid. Needs IqConfig::hot.
// GLM at 12 rows: 72 work-group rows for 96, which were 24 x (64 gate_up + 128 down) work-groups that only returned.
int iq_grid_cap(const IqConfig &c, int nl, int rows) { return c.hot && iq_env_on("XEN_IQ_GRID6") ? iq_grid_rows(nl, rows) : 0; }
// Default (XEN_IQ_HPQ unset or 0): down's h is pre-quantised by iq_prequant's launch. XEN_IQ_HPQ=1 (GLM's h rows:
// iq_h_pq_fused): gate_up's epilogue writes the same record, so that launch does not run. Off by default: on 4 x B70 the
// separate launch was faster (GLM B4 MTP: +6 % output at depth 1, +18 % at depth 2). 0 = off, 1 = on, 2 = on with the
// codes in pair order (an iq4_xs down). moe_iq_gate_up and moe_iq_down take the same answer.
int iq_hq_mode(const IqBlobLayout &l, int HW) {
  if (!util::env_is_one("XEN_IQ_HPQ") || !iq_preq_on() || !iq_h_pq_fused(l, HW)) return 0;
  return l.dn == IqType::iq4_xs ? 2 : 1;
}

// A decode work-group's slot for entry hi of its list. cap <= 0: the work-group row itself. XEN_IQ_GRID6 (cap > 0):
// MoeRoute::hot[hi]; the slots ascend, so one >= nl ends the list. False = none.
inline bool iq_grid_slot(const MoeRoute *rt, int cap, int nl, int hi, int &u) SYCL_ESIMD_FUNCTION {
  if (cap <= 0) {
    u = hi;
    return true;
  }
  if (hi >= rt->hot_n) return false;
  u = rt->hot[hi];
  return u < nl;
}

// ---- gate_up ---------------------------------------------------------------------------------------------------------
// Two row sources. Decode (LIST false): work-group row 0 = slot u of the route record, rows = its mask, h at
// (u kM + row) HW, down's out = fp32 partial at (u kM + row) H. List (LIST true, moe_rows): work-group row 0 = segment
// u of moe_rows' expert list (expert, first list position, <= 16 rows), x row = rowmap[position], h at position x HW
// (HW = inter_local), down's out = bf16 y at position x H.
struct IqGuArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;  // list: the layer's blob table
  const int32_t *seg, *seg_n, *rowmap;  // list
  const bf16 *x;
  bf16 *h;
  int H, HW, kM, S;
  uint32_t row_bytes, gate_off, up_off;
  bool packed;
  float clamp;
  IqPq pq;  // decode: x pre-quantised (record = x row)
  int hoff = 0;  // decode: the h column of output column 0 (DeepSeek: card x h_pad)
  int h_pad = 0, pad_at = 0;  // decode: h_pad zero columns at column pad_at of every computed h row (DeepSeek, 2 cards)
  uint32_t pad64 = 0;  // decode, DeepSeek on 4 cards: bit z = columns [64 z, 64 z + 64) of every computed h row are zero
  uint32_t pad32 = 0;  // decode, TP8 padded: bit z = columns [32 z, 32 z + 32) of every computed h row are zero
  float zero = 0.f;  // 0, unknown to the device compiler: iq_rows' accumulators start from it ("one row, the same bits")
  int nl = 0, cap = 0;  // decode: the slots [0, nl); cap > 0 = the work-group rows of the hot list's grid (iq_grid_slot)
  int row2 = 0;  // decode: 1 = the 2-row pass (XEN_IQ_ROW2)
  int hq = 0, hK = 0;  // decode: iq_hq_mode and K = dn_k: the epilogue writes the h rows' pre-quantised records
  int topk = 0;  // decode: MoeShape::topk for ranked scratch at kM == 64
};

// The work-group's rows: blob, row count and (decode) the 64-bit mask. False = no work.
template <bool LIST>
inline bool iq_wg_rows(const MoeRoute *rt, const uint8_t *const *blobs, const int32_t *seg, const int32_t *seg_n, int u, int kM, const uint8_t *&blob,
                       uint32_t &m_lo, uint32_t &m_hi, int &first, int &n) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
    if (u >= seg_n[0]) return false;
    const simd<int32_t, 4> sp = esimd::block_load<int32_t, 4>(seg + static_cast<size_t>(u) * 4);
    blob = blobs[sp[0]], first = sp[1], n = sp[2], m_lo = 0, m_hi = 0;
  } else {
    if (u >= rt->count) return false;
    blob = rt->blob[u], m_lo = rt->mask[u], m_hi = kM > kStepRows32 ? rt->mask_hi[0][u] : 0u;
    first = 0, n = __builtin_popcount(m_lo) + __builtin_popcount(m_hi);
  }
  return blob != nullptr && n > 0;  // null = a host-pool expert (decode) or the other pass of a split call (list)
}
// The pass's MR rows: idx = the h / out row index (decode: the row; list: the list position), xr = the x row.
// Entries past the last row repeat it (computed, not stored).
template <bool LIST, int MR>
inline void iq_pass_rows(const int32_t *rowmap, uint32_t &m_lo, uint32_t &m_hi, int first, int n, int p0, int (&idx)[MR], int (&xr)[MR]) SYCL_ESIMD_FUNCTION {
  if constexpr (LIST) {
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      idx[m] = first + (p0 + m < n ? p0 + m : n - 1);
      xr[m] = rowmap ? rowmap[idx[m]] : idx[m];
    }
  } else {
    iq_next_rows64<MR>(m_lo, m_hi, idx);
#pragma unroll
    for (int m = 0; m < MR; ++m) xr[m] = idx[m];
  }
}

// Reduce gate and up in the same k order for both dp4a and DPAS.
template <int R, int PR, bool Fuse>
inline void iq_gu_store(const IqGuArgs &a, simd<float, PR * R> sums, const size_t (&dst_entry)[PR], int n, int p0, int lid, int t, int j,
                        int tab) SYCL_ESIMD_FUNCTION {
  constexpr int kT = 32 / R;
  const int t0 = t * 2 * a.S, qtab = tab + kT * 2 * a.S * PR * R * 4;  // the tile's first item; the tiles' h values
  esimd::slm_block_store<float, PR * R>(tab + lid * PR * R * 4, sums);
  esimd::barrier();
  if (lid == t0) {
    simd<float, PR * R> gs(0.f), us(0.f);
    for (int p = 0; p < a.S; ++p) {
      gs += esimd::slm_block_load<float, PR * R>(tab + (t0 + p) * PR * R * 4);
      us += esimd::slm_block_load<float, PR * R>(tab + (t0 + a.S + p) * PR * R * 4);
    }
    simd<float, PR * R> gb = simd<bf16, PR * R>(gs), ub = simd<bf16, PR * R>(us);
    if (a.clamp > 0.f) {
      gb = esimd::min<float>(gb, simd<float, PR * R>(a.clamp));
      ub = esimd::max<float>(esimd::min<float>(ub, simd<float, PR * R>(a.clamp)), simd<float, PR * R>(-a.clamp));
    }
    simd<bf16, PR * R> hv = gb * ub * iq_sigmoid<PR * R>(gb);  // (gate x up) x sigmoid: the order is part of the bits
#pragma unroll
    for (int m = 0; m < PR; ++m) {
      if (p0 + m >= n) break;
      bf16 *hp = a.h + dst_entry[m] * a.HW;
      simd<bf16, R> hr = hv.template select<R, 1>(m * R);
      esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(hp + a.hoff + j * R), hr.template bit_cast_view<uint32_t>().read());
      if (j == 0) {
        for (int z = 0; z < a.h_pad; z += 128) esimd::block_store<uint32_t, 64>(reinterpret_cast<uint32_t *>(hp + a.pad_at + z), simd<uint32_t, 64>(0u));
        for (uint32_t zm = a.pad64; zm; zm &= zm - 1u)
          esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t *>(hp + __builtin_ctz(zm) * 64), simd<uint32_t, 32>(0u));
        for (uint32_t zm = a.pad32; zm; zm &= zm - 1u)
          esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(hp + __builtin_ctz(zm) * 32), simd<uint32_t, 16>(0u));
      }
    }
    if constexpr (Fuse) {
      if (a.hq) esimd::slm_block_store<float, PR * R>(qtab + t * PR * R * 4, simd<float, PR * R>(hv));
    }
  }
  esimd::barrier();  // the SLM sums are free again
  if constexpr (Fuse) {
    if (a.hq) {  // uniform
      if (lid == 0) {
        simd<float, PR * 32> v;
#pragma unroll
        for (int tt = 0; tt < kT; ++tt) {
          simd<float, PR * R> blk = esimd::slm_block_load<float, PR * R>(qtab + tt * PR * R * 4);
#pragma unroll
          for (int m = 0; m < PR; ++m) v.template select<R, 1>(m * 32 + tt * R) = blk.template select<R, 1>(m * R);
        }
        simd<int32_t, PR * 8> qv;
        simd<float, PR> dv;
        if (a.hq == 2) iq_quant_v<PR, true>(v, qv, dv);
        else iq_quant_v<PR, false>(v, qv, dv);
#pragma unroll
        for (int m = 0; m < PR; ++m) {
          if (p0 + m >= n) break;
          uint8_t *rp = reinterpret_cast<uint8_t *>(a.h + dst_entry[m] * a.HW) + 2 * static_cast<size_t>(a.hK);
          const int col = j * R;  // the group's first column: item 0 is in its first tile
          esimd::block_store<int32_t, 8>(reinterpret_cast<int32_t *>(rp + col), qv.template select<8, 1>(m * 8).read());
          esimd::block_store<float, 1>(reinterpret_cast<float *>(rp + a.hK + col / 8), dv.template select<1, 1>(m).read(),
                                       esimd::properties{esimd::alignment<4>});
        }
      }
      esimd::barrier();  // the tiles' h values are free again
    }
  }
}

// Keep the weight tile in registers across passes for the small decoders.
// For IQ3, Q3_K and MXFP4 a fully unrolled tile can have 32 independent
// decodes in flight. Keep just the address across passes in those kernels.
template <typename DEC, int NB, int R>
struct IqRawTile {
  simd<uint32_t, (NB * DEC::BX + 3) / 4> row[R];
};

template <typename DEC, int NB, int R>
inline auto iq_tile_load(IqTile wp, uint32_t stride) SYCL_ESIMD_FUNCTION {
  if constexpr (kStreamIq<DEC>) {
    return wp;
  } else {
    constexpr int NW = (NB * DEC::BX + 3) / 4;
    constexpr bool odd = NB * DEC::BX % 4 != 0;
    IqRawTile<DEC, NB, R> raw;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint8_t *rp = wp.p + static_cast<size_t>(r) * stride - (odd && (r & 1) ? 2 : 0);
      raw.row[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(rp));
    }
    return raw;
  }
}

// Return one native block at byte zero, including blocks at a halfword
// boundary. A native IQ3/Q3_K tile starts and ends on a dword boundary
// (even R, and even NB for split K). Thus any extra halfword belongs to
// the same tile. Compact rows are decoded separately from the row base.
template <typename DEC, bool GU>
inline auto iq_stream_block(IqTile tile, int r, uint32_t stride, int sb, int b) SYCL_ESIMD_FUNCTION {
  constexpr int NW = (DEC::BX + 3) / 4;
  if constexpr (DEC::kType == IqType::mxfp4) {
    return iq_load_mx_tile<GU>(tile.block(b, DEC::BX), r, stride, sb + b);
  } else {
    const uint8_t *row = tile.p + static_cast<size_t>(r) * stride;
    const uint8_t *p = row + b * DEC::BX;
    const int offset = static_cast<int>(reinterpret_cast<uintptr_t>(p) & 2u);
    auto raw = iq_load<NW>(reinterpret_cast<const uint32_t *>(p - offset));
    if (offset) {
      auto words = raw.template bit_cast_view<uint16_t>();
      words.template select<DEC::BX / 2, 1>(0) = words.template select<DEC::BX / 2, 1>(1).read();
    }
    return raw;
  }
}

// One activation block per live row, reused across all R output rows.
// Bound the non-PQ quantizer to 64 floats at a time. Each pair of groups
// uses the same independent 32-value maxima, rounding and scales as iq_quant.
template <typename DEC, bool PQ, typename Args>
inline void iq_stream_activation(const Args &a, size_t src, int block, simd<int32_t, 64> &q, simd<float, 8> &d) SYCL_ESIMD_FUNCTION {
  if constexpr (PQ) {
    iq_pq_load<1>(a.pq, src, block, q, d);
  } else {
    constexpr bool gu = std::is_same_v<Args, IqGuArgs>;
    const bf16 *x;
    if constexpr (gu) x = a.x + src * a.H;
    else x = a.h + src * a.HW;
    x += block * kQK;
    if constexpr (!gu && DEC::kType == IqType::mxfp4) {
      const int live = static_cast<int>(a.row_bytes / 17) * 32 - block * kQK;
      if (live < kQK) {
        // A 9- or 18-group shard ends in one or two groups. Never
        // extend a block load into the following activation row.
        q = 0;
        d = 0.f;
#pragma nounroll
        for (int g = 0; g < live / 32; ++g) {
          simd<int32_t, 8> codes;
          simd<float, 1> scale;
          iq_quant_v<1, false>(simd<float, 32>(esimd::block_load<bf16, 32>(x + g * 32)), codes, scale);
          q.template select<8, 1>(g * 8) = codes;
          d[g] = scale[0];
        }
        return;
      }
    }
#pragma nounroll
    for (int i = 0; i < 4; ++i) {
      simd<int32_t, 16> codes;
      simd<float, 2> scales;
      iq_quant_v<2, false>(simd<float, 64>(esimd::block_load<bf16, 64>(x + i * 64)), codes, scales);
      q.template select<16, 1>(i * 16) = codes;
      d.template select<2, 1>(i * 2) = scales;
    }
  }
}

// Block-major traversal only permutes independent output rows. Each of
// their eight group sums still visits b in increasing order, with the
// original iq_dot (including the two Q3_K half scales) and half_sum tree.
// Keep both loops rolled: at PR=4, R=16 the accumulators use 32 Xe2 GRFs,
// Q8 codes and scales 18, packed weights at most 3, decoded weights 4.
// Only the PR dots sharing that decoded block are unrolled.
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool PQ, typename Args, typename Index>
inline simd<float, PR * R> iq_stream_rows(const Args &a, IqTile wp, IqCtx &ctx, const Index (&src)[PR], int s) SYCL_ESIMD_FUNCTION {
  constexpr bool gu = std::is_same_v<Args, IqGuArgs>;
  static_assert(kStreamIq<DEC> && !DEC::kIL && R % 2 == 0);
  simd<float, PR * R * 8> acc(a.zero);
#pragma nounroll
  for (int b = 0; b < NB; ++b) {
    simd<int32_t, PR * 64> aq;
    simd<float, PR * 8> ad;
#pragma unroll
    for (int m = 0; m < PR; ++m) {
      simd<int32_t, 64> q;
      simd<float, 8> d;
      iq_stream_activation<DEC, PQ>(a, static_cast<size_t>(src[m]), s * NB + b, q, d);
      aq.template select<64, 1>(m * 64) = q;
      ad.template select<8, 1>(m * 8) = d;
    }
#pragma nounroll
    for (int r = 0; r < R; ++r) {
      simd<int32_t, 64> w;
      simd<float, DEC::NS> sc;
      if constexpr (!gu && (DEC::kType == IqType::q3_k || DEC::kType == IqType::iq3_s)) {
        if (iq_compact_down<DEC>(a.row_bytes)) {
          const auto *row = wp.p - s * NB * DEC::BX + static_cast<size_t>(r) * a.row_bytes;
          iq_compact_weights<DEC, LK, SG>(row, a.row_bytes, s * NB + b, ctx, w, sc);
          iq_dot<DEC, 1, R, PR>(w, sc, aq, ad, r, 0, a.zero, acc);
          continue;
        }
      }
      auto raw = iq_stream_block<DEC, gu>(wp, r, a.row_bytes, s * NB, b);
      DEC::template weights<LK, SG>(raw.template bit_cast_view<uint8_t>(), raw.template bit_cast_view<uint16_t>(), 0, ctx, w, sc);
      iq_dot<DEC, 1, R, PR>(w, sc, aq, ad, r, 0, a.zero, acc);
    }
  }
  return half_sum<PR * R, 2>(half_sum<PR * R, 4>(half_sum<PR * R, 8>(acc)));
}

template <typename DEC, int LK, int SG, int NB, int R, int PR, bool PQ, typename Args, typename Tile, typename Index>
inline simd<float, PR * R> iq_tile_sums(const Args &a, Tile &tile, IqCtx &ctx, const Index (&src)[PR], int s) SYCL_ESIMD_FUNCTION {
  if constexpr (kStreamIq<DEC> && std::is_same_v<Args, IqGuArgs> && PQ && PR == 4 && R == 16) {
    // Keep 4 x 8 x 8 FP32 accumulators live instead of 4 x 16 x 8.
    // Packed MXFP4 addresses are relative to the matrix directory, so
    // advance the logical row and leave the directory pointer intact.
    simd<float, PR * R> sums;
#pragma nounroll
    for (int col = 0; col < R; col += 8) {
      IqTile half = tile;
      if (half.packed) half.row += col;
      else half.p += col * a.row_bytes;
      auto part = iq_stream_rows<DEC, LK, SG, NB, 8, PR, PQ>(a, half, ctx, src, s);
#pragma unroll
      for (int m = 0; m < PR; ++m)
        sums.template select<8, 1>(m * R + col) = part.template select<8, 1>(m * 8);
    }
    return sums;
  } else if constexpr (kStreamIq<DEC>) {
    return iq_stream_rows<DEC, LK, SG, NB, R, PR, PQ>(a, tile, ctx, src, s);
  } else {
    simd<int32_t, PR * NB * 64> aq;
    simd<float, PR * NB * 8> ad;
#pragma unroll
    for (int m = 0; m < PR; ++m) {
      const size_t row = static_cast<size_t>(src[m]);
      simd<int32_t, NB * 64> qm;
      simd<float, NB * 8> dm;
      if constexpr (PQ) iq_pq_load<NB>(a.pq, row, s * NB, qm, dm);
      else if constexpr (std::is_same_v<Args, IqGuArgs>) iq_quant<NB, DEC::kIL>(a.x + row * a.H + s * NB * kQK, qm, dm);
      else {
        // A five-block fp32 activation vector would consume 80 Xe2 GRFs by itself.
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          simd<int32_t, 64> qb;
          simd<float, 8> db;
          iq_quant<1, DEC::kIL>(a.h + (s * NB + b) * kQK + row * a.HW, qb, db);
          qm.template select<64, 1>(64 * b) = qb;
          dm.template select<8, 1>(8 * b) = db;
        }
      }
      aq.template select<NB * 64, 1>(m * NB * 64) = qm;
      ad.template select<NB * 8, 1>(m * NB * 8) = dm;
    }
    return iq_rows<DEC, LK, SG, NB, R, PR>(tile.row, ctx, aq, ad, a.zero);
  }
}

// One pass of a gate_up work-group: the slot's next PR rows (p0 rows are done). Every item: its part sums to SLM (at
// byte `tab`); its tile's first item sums the parts and stores h. PR = the instance's MR, or the pass's live rows (1, 2).
// t: the item's tile of the work-group (one tile; XEN_IQ_HPQ: the 32 / R tiles of 32 h columns). With IqGuArgs::hq the
// tiles' first items also leave their h values (after the bf16 rounding, as fp32) in SLM, and item 0 quantises the
// rows' 32-value groups with iq_quant_v (iq_prequant's rule on the same values: the same codes and scales) and stores
// them where iq_prequant does: codes at byte 2 K + column of the h row, the scale at byte 3 K + column / 8.
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool LIST, bool PQ, typename Tile>
inline void iq_gu_pass(const IqGuArgs &a, Tile &tile, IqCtx &c, uint32_t &m_lo, uint32_t &m_hi, int u, int first, int n,
                       int p0, int lid, int t, int s, int j, int tab) SYCL_ESIMD_FUNCTION {
  int idx[PR], xr[PR];
  iq_pass_rows<LIST, PR>(a.rowmap, m_lo, m_hi, first, n, p0, idx, xr);
  size_t dst_e[PR];
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    if constexpr (LIST) dst_e[m] = static_cast<size_t>(idx[m]);
    else dst_e[m] = iq_slot_entry(a.rt, u, idx[m], a.kM, a.topk);
  }
  auto sums = iq_tile_sums<DEC, LK, SG, NB, R, PR, PQ>(a, tile, c, xr, s);
  iq_gu_store<R, PR, !LIST>(a, sums, dst_e, n, p0, lid, t, j, tab);
}

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST, bool PQ>
class IqGateUpK;

// Decode (LIST false) with MR > 1: a pass takes the exact count of the live rows left when that is 1 (a slot of one row,
// or the last row of a longer mask) or 2 (XEN_IQ_ROW2), not MR rows with copies of the last one: one or two dots per
// weight block. A row's sums are the same expressions in the same order at every PR, and the build keeps that order
// ("one row, the same bits"), so its bits do not change.
// XEN_IQ_GRID6 (IqGuArgs::cap): the work-group rows run over the route's hot list; a work-group whose list entry has
// followers past the grid (entry + cap, ...) computes them in turn.
template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false, bool PQ = false>
sycl::event iq_gate_up(sycl::queue &q, const IqGuArgs a, int nl, int tiles) {
  constexpr int kTab = LK >= 3 ? DEC::kTableBytes : 0;
  static_assert(32 % R == 0, "the fused h record: whole tiles per 32 columns");
  constexpr int kRed = (LIST ? 2 * kIqSMax : 32 / R * (2 * kIqSMax + 1)) * MR * R * static_cast<int>(sizeof(float));
  static_assert(NB * DEC::BX % 4 == 0, "a work-item's row segment must be whole dwords");
  const int T = !LIST && a.hq ? 32 / R : 1;  // tiles per work-group
  const int tile_items = 2 * a.S, items = T * tile_items;
  const int wg = !LIST && a.cap > 0 ? a.cap : nl;
  return q.parallel_for<IqGateUpK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST, PQ>>(
      sycl::nd_range<2>({static_cast<size_t>(wg), static_cast<size_t>(tiles / T) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int g0 = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(1));
        const int t = lid / tile_items, li = lid - t * tile_items, j = static_cast<int>(it.get_group(1)) * T + t;
        int u = g0;
        if constexpr (!LIST) {
          if (!iq_grid_slot(a.rt, a.cap, a.nl, g0, u)) return;  // uniform per work-group
        }
        const uint8_t *blob = nullptr;
        uint32_t m_lo = 0, m_hi = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, a.kM, blob, m_lo, m_hi, first, n)) return;  // uniform per work-group
        if constexpr (LK >= 3) iq_slm_table<DEC>(lid, items);
        const int g = li >= a.S ? 1 : 0, s = li - g * a.S;
        IqCtx c = iq_ctx<DEC::kIL>();
        if constexpr (LK == 5) iq_reg_table<DEC>(c);
        for (int hi = g0;;) {
          const auto wp = iq_tile<DEC>(blob + (g ? a.up_off : a.gate_off), j * R, a.row_bytes, s * NB, a.packed);
          auto tile = iq_tile_load<DEC, NB, R>(wp, a.row_bytes);
          for (int p0 = 0; p0 < n;) {
            int pr = MR;
            if constexpr (MR > 1 && !LIST) {
              pr = iq_pass_rows_n(n - p0, MR, a.row2 != 0);  // uniform per work-group, as n
              if (pr == 1) iq_gu_pass<DEC, LK, SG, NB, R, 1, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
              else if (pr == 2) iq_gu_pass<DEC, LK, SG, NB, R, 2, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
              else iq_gu_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
            } else {
              iq_gu_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
            }
            p0 += pr;
          }
          if constexpr (LIST) {
            break;
          } else {
            if (a.cap <= 0) break;
            hi += a.cap;  // uniform per work-group
            if (!iq_grid_slot(a.rt, a.cap, a.nl, hi, u) || !iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, a.kM, blob, m_lo, m_hi, first, n)) break;
          }
        }
      });
}

// ---- down ------------------------------------------------------------------------------------------------------------
struct IqDnArgs {
  const MoeRoute *rt;
  const uint8_t *const *blobs;
  const int32_t *seg, *seg_n;
  const bf16 *h;
  float *partial;  // decode
  bf16 *y;  // list
  int H, HW, kM, S, G;
  uint32_t row_bytes, down_off;
  bool packed;
  IqPq pq;  // decode: h pre-quantised (record = h row u kM + row)
  float zero = 0.f;  // 0, unknown to the device compiler (IqGuArgs::zero)
  int nl = 0, cap = 0, row2 = 0, topk = 0;  // decode: as IqGuArgs
};

// One pass of a down work-group: the slot's next PR rows (p0 rows are done). With S > 1 the items' part sums go through
// SLM (at byte `tab`) and the row group's item 0 sums them; item 0 stores the rows. n0: the work-item's first output row.
// PR = the instance's MR, or the pass's live rows (1, 2).
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool LIST, bool PQ, typename Tile>
inline void iq_dn_pass(const IqDnArgs &a, Tile &tile, IqCtx &c, uint32_t &m_lo, uint32_t &m_hi, int u, int first, int n,
                       int p0, int lid, int s, int n0, int tab) SYCL_ESIMD_FUNCTION {
  int idx[PR], xr[PR];
  iq_pass_rows<LIST, PR>(nullptr, m_lo, m_hi, first, n, p0, idx, xr);  // (xr unused: no row map read)
  size_t dst_e[PR];
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    if constexpr (LIST) dst_e[m] = static_cast<size_t>(idx[m]);
    else dst_e[m] = iq_slot_entry(a.rt, u, idx[m], a.kM, a.topk);
  }
  auto sums = iq_tile_sums<DEC, LK, SG, NB, R, PR, PQ>(a, tile, c, dst_e, s);
  if (a.S > 1) {
    esimd::slm_block_store<float, PR * R>(tab + lid * PR * R * 4, sums);
    esimd::barrier();
    if (s == 0) {
      for (int p = 1; p < a.S; ++p) sums += esimd::slm_block_load<float, PR * R>(tab + (lid + p) * PR * R * 4);
    }
  }
  if (s == 0) {
#pragma unroll
    for (int m = 0; m < PR; ++m) {
      if (p0 + m >= n) break;
      const simd<float, R> v = sums.template select<R, 1>(m * R);
      if constexpr (LIST) {
        simd<bf16, R> yb = v;
        esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(a.y + dst_e[m] * a.H + n0),
                                            yb.template bit_cast_view<uint32_t>().read());
      } else {
        esimd::block_store<float, R>(a.partial + dst_e[m] * a.H + n0, v);
      }
    }
  }
  if (a.S > 1) esimd::barrier();
}

template <int T, int LK, int SG, int NB, int R, int MR, bool LIST, bool PQ>
class IqDownK;

// Decode with MR > 1: a pass with one or two live rows left runs as the 1-row or 2-row pass; XEN_IQ_GRID6: the
// work-group rows run over the hot list (both as iq_gate_up).
template <typename DEC, int LK, int SG, int NB, int R, int MR, bool LIST = false, bool PQ = false>
sycl::event iq_down(sycl::queue &q, const IqDnArgs a, int nl) {
  constexpr int kTab = LK >= 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = kIqDnItems * MR * R * static_cast<int>(sizeof(float));
  // NB x BX = 2 mod 4 (S 1, row_bytes = NB x BX): the rows of a row group are in turn dword aligned (even rows: n0 is
  // even) and 2 bytes past a dword (odd rows: read from 2 bytes before the row). The last row of a blob is odd, so no
  // read passes the blob's end.
  constexpr bool kOdd = NB * DEC::BX % 4 != 0;
  static_assert(!kOdd || (NB * DEC::BX % 4 == 2 && R % 2 == 0), "a work-item's row segment must be whole dwords, or half-dword rows in pairs");
  const int items = a.G * a.S, tiles = a.H / (R * a.G);
  const int wg = !LIST && a.cap > 0 ? a.cap : nl;
  return q.parallel_for<IqDownK<static_cast<int>(DEC::kType), LK, SG, NB, R, MR, LIST, PQ>>(
      sycl::nd_range<2>({static_cast<size_t>(wg), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int g0 = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
        int u = g0;
        if constexpr (!LIST) {
          if (!iq_grid_slot(a.rt, a.cap, a.nl, g0, u)) return;  // uniform per work-group
        }
        const uint8_t *blob = nullptr;
        uint32_t m_lo = 0, m_hi = 0;
        int first = 0, n = 0;
        if (!iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, a.kM, blob, m_lo, m_hi, first, n)) return;
        if constexpr (LK >= 3) iq_slm_table<DEC>(lid, items);
        const int g = lid / a.S, s = lid - g * a.S;
        const int n0 = (j * a.G + g) * R;
        IqCtx c = iq_ctx<DEC::kIL>();
        if constexpr (LK == 5) iq_reg_table<DEC>(c);
        for (int hi = g0;;) {
          const auto wp = iq_tile<DEC>(blob + a.down_off, n0, a.row_bytes, s * NB, a.packed);
          auto tile = iq_tile_load<DEC, NB, R>(wp, a.row_bytes);
          for (int p0 = 0; p0 < n;) {
            int pr = MR;
            if constexpr (MR > 1 && !LIST) {
              pr = iq_pass_rows_n(n - p0, MR, a.row2 != 0);
              if (pr == 1) iq_dn_pass<DEC, LK, SG, NB, R, 1, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
              else if (pr == 2) iq_dn_pass<DEC, LK, SG, NB, R, 2, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
              else iq_dn_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
            } else {
              iq_dn_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, tile, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
            }
            p0 += pr;
          }
          if constexpr (LIST) {
            break;
          } else {
            if (a.cap <= 0) break;
            hi += a.cap;
            if (!iq_grid_slot(a.rt, a.cap, a.nl, hi, u) || !iq_wg_rows<LIST>(a.rt, a.blobs, a.seg, a.seg_n, u, a.kM, blob, m_lo, m_hi, first, n)) break;
          }
        }
      });
}

// Walk the reduction tree in leaf order (0,4,2,6,1,5,3,7). This is
// iq_rows' three half sums with just one pending left operand per level.
// Read one 32-byte activation group per row, not a full super-block.
template <typename DEC, int LK, int SG, int NB, int MR>
inline simd<float, MR * 16> iq_dpas_rows(IqTile wp, uint32_t stride, IqCtx &ctx, const IqPq &pq,
                                         const size_t (&src_row)[MR], int s, float zero) SYCL_ESIMD_FUNCTION {
  constexpr int N = MR * 16;
  const simd<uint32_t, 16> offsets(0, stride);
  const auto panel = iqk::iq_tile_panel<DEC>(wp, stride, s * NB);
  iqk::iq_tile_prefetch<DEC, NB>(wp, panel, stride);
  simd<uint32_t, MR> row_at;
#pragma unroll
  for (int m = 0; m < MR; ++m) row_at[m] = static_cast<uint32_t>(src_row[m] * pq.rstride);
  simd<float, N> pair(0.f), quad(0.f), half(0.f), sum(0.f);
#pragma nounroll
  for (int i = 0; i < 8; ++i) {
    const int g = ((i & 1) << 2) | (i & 2) | (i >> 2);
    sum = zero;
#pragma nounroll
    for (int b = 0; b < NB; ++b) {
      const auto block = wp.block(b, DEC::BX);
      const int group = (s * NB + b) * 8 + g;
      if constexpr (DEC::kType == IqType::mxfp4) {
        if (static_cast<uint32_t>(group * 17) >= stride) continue;
      }
      simd<uint32_t, MR * 8> a;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const uint8_t *rp = pq.base + src_row[m] * pq.rstride;
        a.template select<8, 1>(m * 8) = iq_load_c<8>(reinterpret_cast<const uint32_t *>(rp + group * 32));
      }
      const auto *scales = reinterpret_cast<const float *>(pq.base + pq.doff);
      const simd<float, MR> dy = esimd::gather<float, MR, 1>(scales + group, row_at);
      iqk::iq_dpas_group<DEC, LK, SG, MR>(block, panel.block(b), offsets, g, stride, s * NB + b, ctx, a, dy, zero, sum);
    }
    if (!(i & 1)) {
      pair = sum;
    } else if (!(i & 2)) {
      quad = pair + sum;
    } else {
      sum = quad + (pair + sum);
      if (i == 3) half = sum;
    }
  }
  return half + sum;
}

template <typename DEC, int LK, int SG, int NB, int MR, typename Args>
inline void iq_group_pass(const Args &a, IqTile wp, IqCtx &ctx, uint32_t &m_lo, uint32_t &m_hi, int u,
                          int n, int p0, int lid, int s, int tile, int tab) SYCL_ESIMD_FUNCTION {
  constexpr bool gu = std::is_same_v<Args, IqGuArgs>;
  int idx[MR];
  iq_next_rows64<MR>(m_lo, m_hi, idx);
  size_t dst_e[MR], src_r[MR];
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    dst_e[m] = iq_slot_entry(a.rt, u, idx[m], a.kM, a.topk);
    src_r[m] = gu ? static_cast<size_t>(idx[m]) : dst_e[m];
  }
  simd<float, MR * 16> sums;
  if constexpr (gu && kStreamIq<DEC> && MR <= 2) {
    static_assert(NB == 2);
    sums = iq_sparse_gate<DEC, LK, SG, MR>(wp, a.row_bytes, ctx, a.pq, src_r, s, a.zero);
  } else {
    sums = iq_dpas_rows<DEC, LK, SG, NB, MR>(wp, a.row_bytes, ctx, a.pq, src_r, s, a.zero);
  }
  if constexpr (gu) {
    iq_gu_store<16, MR, false>(a, sums, dst_e, n, p0, lid, 0, tile, tab);
  } else {
#pragma unroll
    for (int m = 0; m < MR; ++m) {
      if (p0 + m >= n) break;
      esimd::block_store<float, 16>(a.partial + dst_e[m] * a.H + tile * 16, sums.template select<16, 1>(m * 16).read());
    }
  }
}

template <typename DEC>
constexpr bool kIq2 = std::is_same_v<DEC, DecIq2xxs> || std::is_same_v<DEC, DecIq2xs> || std::is_same_v<DEC, DecIq2s>;
template <typename DEC>
constexpr bool kIq3 = std::is_same_v<DEC, DecIq3s> || std::is_same_v<DEC, DecIq3xxs>;
// Two super-blocks per row. Keep the raw tile at most 8 x 2 x 144 bytes.
template <typename DEC>
constexpr int kIqTile = DEC::BX > DecQ4k::BX ? 4 : 8;

// The paired gate and DPAS both own 16 columns. Other formats retain
// the narrow singleton grid and use a fraction of it for shared experts.
template <typename DEC, int NB, typename Args>
struct IqGroupedK {
  static constexpr bool gu = std::is_same_v<Args, IqGuArgs>;
  static constexpr bool paired = gu && kStreamIq<DEC>;
  static constexpr int R = paired ? 16 : gu ? kIqTile<DEC> : NB == 2 ? 4 : 2;
  Args a;
  int nl, columns, items, wg;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr int LK = iq_lookup_mode<DEC, gu>();
    constexpr int SG = 2;
    constexpr int tab = LK == 3 ? DEC::kTableBytes : 0;
    constexpr int red = gu ? 2 * kIqSMax * 4 * 16 * sizeof(float) : 0;
    if constexpr (tab + red > 0) esimd::slm_init<tab + red>();
    const int lid = static_cast<int>(it.get_local_id(1)), j = static_cast<int>(it.get_group(1));
    const int tile = gu ? j : j * items + lid;
    const int s = gu ? lid % a.S : 0;
    IqCtx ctx = iq_ctx<DEC::kIL>();
    bool ready = false;
    for (int hi = static_cast<int>(it.get_group(0)); hi < nl; hi += wg) {
      int u, first, n;
      const uint8_t *blob;
      uint32_t m_lo, m_hi;
      if (!iq_grid_slot(a.rt, a.cap, nl, hi, u)) break;
      if (!iq_wg_rows<false>(a.rt, nullptr, nullptr, nullptr, u, a.kM, blob, m_lo, m_hi, first, n)) continue;
      // The table barrier must precede the per-item down tile check.
      if constexpr (LK == 3) {
        if (!ready) iq_slm_table<DEC>(lid, items);
        ready = true;
      }
      if (n > 1 && tile >= columns / 16) continue;
      if constexpr (gu) blob += (lid < a.S ? a.gate_off : a.up_off);
      else blob += a.down_off;
      const auto wp = iq_tile<DEC>(blob, tile * (n == 1 ? R : 16), a.row_bytes, s * NB, a.packed);
      if (!paired && n == 1) {
        auto weights = iq_tile_load<DEC, NB, R>(wp, a.row_bytes);
        int idx[1];
        iq_next_rows64<1>(m_lo, m_hi, idx);
        const size_t entry = iq_slot_entry(a.rt, u, idx[0], a.kM, a.topk);
        const size_t src[1] = {gu ? static_cast<size_t>(idx[0]) : entry};
        const auto sums = iq_tile_sums<DEC, LK, SG, NB, R, 1, true>(a, weights, ctx, src, s);
        if constexpr (gu) {
          size_t de[1] = {entry};
          iq_gu_store<R, 1, false>(a, sums, de, 1, 0, lid, 0, tile, tab);
        } else {
          esimd::block_store<float, R>(a.partial + entry * a.H + tile * R, sums);
        }
        continue;
      }
      for (int p0 = 0; p0 < n;) {
        const int pr = iq_decode_width(n - p0, a.row2 != 0);
        if (pr == 4) iq_group_pass<DEC, LK, SG, NB, 4>(a, wp, ctx, m_lo, m_hi, u, n, p0, lid, s, tile, tab);
        else if (pr == 2) iq_group_pass<DEC, LK, SG, NB, 2>(a, wp, ctx, m_lo, m_hi, u, n, p0, lid, s, tile, tab);
        else iq_group_pass<DEC, LK, SG, NB, paired ? 1 : kDpasTailRows<DEC>>(a, wp, ctx, m_lo, m_hi, u, n, p0, lid, s, tile, tab);
        p0 += pr;
      }
    }
  }
};

template <typename DEC, int NB, typename Args>
sycl::event iq_grouped(sycl::queue &q, const Args &a, int nl, int columns) {
  using Kernel = IqGroupedK<DEC, NB, Args>;
  int items;
  if constexpr (Kernel::gu) items = 2 * a.S;
  else items = a.G;
  const int wg = a.cap > 0 ? a.cap : nl;
  const int tiles = columns / Kernel::R / (Kernel::gu ? 1 : items);
  return q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(wg), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
                        Kernel{a, nl, columns, items, wg});
}

// ---- dispatch --------------------------------------------------------------------------------------------------------
// MXFP4 stores exact 32-column groups. Other DeepSeek formats may need
// an overlapping 256-weight block on TP2, TP4 or TP8.
void iq_check(const MoeShape &s, const MoeWeights &w, int kM) {
  const IqBlobLayout &l = w.iq;
  const int ic = l.inter_c(), ho = s.card >= 0 && s.card < l.cards ? l.h_off(s.card) : -1;
  const bool pad_ok = l.cards == 2 ? l.dn_tiles() == 5 && l.h_pad % 128 == 0
                    : l.cards == 4 ? l.dn_tiles() == 3 && ic % 64 == 0 && ho >= 0 && ho % 64 == 0 && ho + ic <= l.dn_k()
                                   : l.cards == 8 && l.dn_tiles() == 2 && ic % 32 == 0 && ho >= 0 && ho % 32 == 0 && ho + ic <= l.dn_k();
  const bool k_ok = l.h_pad == 0 ? ic % iq_native_weights(l.dn) == 0 : ic % 16 == 0 && pad_ok && l.dn_k() == ic + l.h_pad && l.dn_k() <= std::max(s.inter, s.shared_inter);
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16 || kM > kStepRows64 || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards ||
      s.hidden % 512 || s.hidden / 512 > kIqSMax || !k_ok)
    throw std::invalid_argument("moe_iq: needs MoeShape iq + tp (no rot / a8 / down_bf16), steps of up to 64 rows, MoeWeights::iq of this shape, "
                                "hidden a multiple of 512, whole native down blocks or padded windows with 5 down tiles on 2 cards, "
                                "3 on 4 cards, or 2 on 8 cards");
}

// Pre-quantised activations (PQ): every lookup and sign variant (IqConfig). Work-items quantise: the default variant
// only. The default lookup and signs: gate_up 2,2 (iq2_xxs, 1 row: 111 us against 187 us for 1,1; the same bits);
// down: iq3_xxs 3,2 (1 row: 55.1 us against 85.8 us for 1,1), iq4_xs its one form.
template <typename DEC, int NB, int R, int MR, bool PQ>
sycl::event gu_by_variant(sycl::queue &q, const IqGuArgs &a, int nl, int tiles, IqConfig c) {
  if constexpr (DEC::kTableBytes == 0) {
    return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
  } else if constexpr (std::is_same_v<DEC, DecIq1m> || std::is_same_v<DEC, DecIq1s>) {  // no signs. lookup 3 (SLM, the default with PQ) or 1 (global)
    // 1 row x 6 experts: 3,1 71.1 us, 1,1 87.3 us.
    if constexpr (PQ)
      if (c.lookup == 0 || c.lookup >= 3) return iq_gate_up<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
    return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
  } else {
    if constexpr (PQ) {
      if constexpr (kIq3<DEC>)
        if (c.lookup == 0) return iq_gate_up<DEC, 3, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 2 && c.signs == 1) return iq_gate_up<DEC, 2, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 3 && c.signs == 1) return iq_gate_up<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 3 && c.signs == 2) return iq_gate_up<DEC, 3, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if constexpr (!kIq3<DEC>)  // a 32-bit table: 4 = 3
        if (c.lookup == 4 && c.signs == 2) return iq_gate_up<DEC, 4, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if constexpr (std::is_same_v<DEC, DecIq2xxs> || kIq3<DEC>)
        if (c.lookup == 5 && c.signs == 2) return iq_gate_up<DEC, 5, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 1 && c.signs == 2) return iq_gate_up<DEC, 1, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 1 && c.signs == 1) return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
    }
    return iq_gate_up<DEC, 2, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
  }
}
template <typename DEC, int NB, int R, int MR, bool PQ>
sycl::event dn_by_variant(sycl::queue &q, const IqDnArgs &a, int nl, IqConfig c) {
  if constexpr (kIq3<DEC>) {
    if constexpr (PQ) {
      if (c.lookup == 3 && c.signs == 1) return iq_down<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 1 && c.signs == 1) return iq_down<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 1 && c.signs == 2) return iq_down<DEC, 1, 2, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 5 && c.signs == 1) return iq_down<DEC, 5, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 5 && c.signs == 2) return iq_down<DEC, 5, 2, NB, R, MR, false, PQ>(q, a, nl);
    }
    return iq_down<DEC, 3, 2, NB, R, MR, false, PQ>(q, a, nl);
  }
  if constexpr (std::is_same_v<DEC, DecIq1m> || std::is_same_v<DEC, DecIq1s>) {  // lookup 1 (the default) or 3
    if constexpr (PQ)
      if (c.lookup >= 3) return iq_down<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl);
    return iq_down<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl);
  }
  if constexpr (kIq2<DEC>) {  // default 2,2 (as gate_up)
    if constexpr (PQ) {
      if (c.lookup == 1 && c.signs == 1) return iq_down<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 1 && c.signs == 2) return iq_down<DEC, 1, 2, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 2 && c.signs == 1) return iq_down<DEC, 2, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 3 && c.signs == 1) return iq_down<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 3 && c.signs == 2) return iq_down<DEC, 3, 2, NB, R, MR, false, PQ>(q, a, nl);
      if (c.lookup == 4 && c.signs == 2) return iq_down<DEC, 4, 2, NB, R, MR, false, PQ>(q, a, nl);
    }
    return iq_down<DEC, 2, 2, NB, R, MR, false, PQ>(q, a, nl);
  }
  return iq_down<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl);
}

// The whole shard belongs to one work-item. For odd block counts this also keeps
// halfword-aligned rows in pairs, including the final row of the expert.
template <typename DEC, int NB>
sycl::event dn_ds(sycl::queue &q, IqDnArgs a, int nl, IqConfig c, int rows) {
  a.S = 1;
  constexpr int LK = iq_lookup_mode<DEC, false>(), SG = 2;
  if (!a.pq.base) {
    if constexpr (NB <= 3)
      if (rows > 1) return iq_down<DEC, LK, SG, NB, 2, 4, false, false>(q, a, nl);
    return iq_down<DEC, LK, SG, NB, 2, 1, false, false>(q, a, nl);
  }
  // Bound the raw tile for explicit lookup variants to 3 KiB (48 Xe2 GRFs).
  constexpr int tuned_r = NB * DEC::BX <= 384 ? 8 : NB * DEC::BX <= 768 ? 4 : 2;
  if (c.rows == 8 || c.lookup != 0) return dn_by_variant<DEC, NB, tuned_r, 1, true>(q, a, nl, c);
  if constexpr (NB <= 3) {
    constexpr int R = NB == 2 ? 4 : 2;
    if (c.rows == 0) {
      if (rows == 1) return iq_down<DEC, LK, SG, NB, R, 1, false, true>(q, a, nl);
      return iq_grouped<DEC, NB>(q, a, nl, a.H);
    }
  }
  if constexpr (tuned_r >= 4)
    if (c.rows == 4) return iq_down<DEC, LK, SG, NB, 4, 1, false, true>(q, a, nl);
  return iq_down<DEC, LK, SG, NB, 2, 1, false, true>(q, a, nl);
}

template <typename DEC>
sycl::event gu_by_type(sycl::queue &q, const IqGuArgs &a, int nl, const IqBlobLayout &l, int rows, IqConfig c) {
  const int inter_c = l.inter_c();
  if (rows > 1 && a.pq.base && !a.hq && !c.rows && !c.lookup && !c.signs && (l.cards == 4 || l.cards == 8))
    return iq_grouped<DEC, 2>(q, a, nl, inter_c);
  if constexpr (DEC::BX < DecQ4k::BX) {
    if (c.rows == 16) {
      if (!a.pq.base) throw std::invalid_argument("moe_iq_gate_up: rows 16 needs the pre-quantised x (XEN_IQ_PREQ)");
      if (rows == 1) return iq_gate_up<DEC, 2, 2, 2, 16, 1, false, true>(q, a, nl, inter_c / 16);
      return iq_gate_up<DEC, 2, 2, 2, 16, 4, false, true>(q, a, nl, inter_c / 16);
    }
  }
  constexpr int R = kIqTile<DEC>;
  if (a.pq.base) {
    if (rows == 1) return gu_by_variant<DEC, 2, R, 1, true>(q, a, nl, inter_c / R, c);
    return gu_by_variant<DEC, 2, R, 4, true>(q, a, nl, inter_c / R, c);
  }
  if (rows == 1) return gu_by_variant<DEC, 2, R, 1, false>(q, a, nl, inter_c / R, c);
  return gu_by_variant<DEC, 2, R, 4, false>(q, a, nl, inter_c / R, c);
}

template <typename DEC>
sycl::event dn_by_type(sycl::queue &q, IqDnArgs a, int nl, int dn_nb, int rows, IqConfig c) {
  if (dn_nb == 1) return dn_ds<DEC, 1>(q, a, nl, c, rows);
  if (dn_nb == 2) return dn_ds<DEC, 2>(q, a, nl, c, rows);
  if (dn_nb == 3) return dn_ds<DEC, 3>(q, a, nl, c, rows);
  if (dn_nb == 5) return dn_ds<DEC, 5>(q, a, nl, c, rows);
  if (dn_nb % 2) throw std::invalid_argument("moe_iq_down: odd card rows need 1, 3 or 5 super-blocks");

  constexpr int R = kIqTile<DEC>;
  if (c.nb == 4 && rows == 1 && dn_nb % 4 == 0) {
    a.S = dn_nb / 4;
    if (a.pq.base) return dn_by_variant<DEC, 4, R, 1, true>(q, a, nl, c);
    return dn_by_variant<DEC, 4, R, 1, false>(q, a, nl, c);
  }
  a.S = dn_nb / 2;
  if (a.pq.base) {
    if (rows == 1) return dn_by_variant<DEC, 2, R, 1, true>(q, a, nl, c);
    return dn_by_variant<DEC, 2, R, 4, true>(q, a, nl, c);
  }
  if (rows == 1) return dn_by_variant<DEC, 2, R, 1, false>(q, a, nl, c);
  return dn_by_variant<DEC, 2, R, 4, false>(q, a, nl, c);
}

// moe_rows (list rows): <= 16 rows per segment. Narrow the passes for the larger down shards.
template <typename DEC>
sycl::event gu_list(sycl::queue &q, const IqGuArgs &a, int segs, int inter_c) {
  constexpr int R = kIqTile<DEC>;
  return iq_gate_up<DEC, 1, 1, 2, R, 4, true>(q, a, segs, inter_c / R);
}
template <typename DEC>
sycl::event dn_list(sycl::queue &q, IqDnArgs a, int segs, int dn_nb) {
  constexpr int R = kIqTile<DEC>;
  a.S = 1;
  if (dn_nb == 1) return iq_down<DEC, 1, 1, 1, R, 4, true>(q, a, segs);
  if (dn_nb == 3) return iq_down<DEC, 1, 1, 3, 4, 2, true>(q, a, segs);
  if (dn_nb == 5) return iq_down<DEC, 1, 1, 5, 4, 1, true>(q, a, segs);
  if (dn_nb % 2) throw std::invalid_argument("moe_iq_rows_down: odd card rows need 1, 3 or 5 super-blocks");
  a.S = dn_nb / 2;
  return iq_down<DEC, 1, 1, 2, R, 4, true>(q, a, segs);
}

// XEN_IQ_ROWS=dp4a: moe_rows takes the decode kernels' list form (int8 activations); the tests compare the two paths.
bool iq_rows_dp4a() { return util::env_text("XEN_IQ_ROWS") == "dp4a"; }

// The DPAS path accepts padded windows on TP2/4/8. The dp4a list kernels require unpadded rows.
void iq_rows_check(const MoeShape &s, const MoeWeights &w, const MoeRowsScratch &sc) {
  const IqBlobLayout &l = w.iq;
  const int ic = l.inter_c();
  const bool k_ok = l.h_pad == 0 ? ic % iq_native_weights(l.dn) == 0 && 4 * std::max(1, ic / 512) <= kIqDnItems
                                 : iq_dp_window_ok(l, s.card);
  if (!s.iq || !s.tp || s.rot || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards || s.hidden % 512 || s.hidden / 512 > kIqSMax || !k_ok ||
      !w.blobs || !sc.seg || !sc.seg_n || !sc.row || !sc.h || !sc.y)
    throw std::invalid_argument("moe_iq_rows: needs MoeShape iq + tp (no rot), MoeWeights::iq of this shape and blobs, the segment list, h and y");
  if (l.h_pad > 0 && iq_rows_dp4a())
    throw std::invalid_argument("moe_iq_rows: XEN_IQ_ROWS=dp4a has no kernel for the DeepSeek down layout (h_pad > 0); unset it for the DPAS path");
}

}  // namespace

sycl::event moe_iq_rows_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                int max_blks) {
  iq_rows_check(s, w, sc);
  if (!iq_rows_dp4a()) {
    const bool blocks = max_blks > 0 && sc.blk && sc.blk_n;
    return moe_iq_rows_gate_up_dpas(q, s, blocks ? max_blks : max_segs, x, w, sc, blocks);
  }
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.rowmap = sc.row, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.S = s.hidden / (2 * kQK);
  a.packed = l.mx_gu;
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  return iqk::iq_dispatch(l.gu, [&]<typename DEC>() {
    return gu_list<DEC>(q, a, max_segs, l.inter_c());
  });
}

sycl::event moe_iq_rows_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc, int max_blks) {
  iq_rows_check(s, w, sc);
  if (!iq_rows_dp4a()) {
    const bool blocks = max_blks > 0 && sc.blk && sc.blk_n;
    return moe_iq_rows_down_dpas(q, s, blocks ? max_blks : max_segs, w, sc, blocks);
  }
  const IqBlobLayout &l = w.iq;
  IqDnArgs a{};
  a.blobs = w.blobs, a.seg = sc.seg, a.seg_n = sc.seg_n, a.h = sc.h, a.y = sc.y;
  a.H = s.hidden, a.HW = s.inter_local(), a.kM = 0, a.G = 4;
  a.packed = l.mx_dn;
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  return iqk::iq_dispatch(l.dn, [&]<typename DEC>() {
    return dn_list<DEC>(q, a, max_segs, l.dn_tiles());
  });
}

sycl::event moe_iq_gate_up(sycl::queue &q, const MoeShape &s, int kM, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int live,
                           IqConfig cfg, sycl::event *pre) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.rt = sc.route, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.S = s.hidden / (2 * kQK);
  a.packed = l.mx_gu;
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  a.hoff = l.h_off(s.card);
  if (l.cards == 2) {
    a.h_pad = l.h_pad, a.pad_at = s.card == 0 ? l.inter_c() : 0;
  } else if (l.h_pad > 0 && l.cards == 4) {  // 4 cards: 64-column zero chunks
    for (int z = 0; z < l.dn_k(); z += 64)
      if (z < a.hoff || z >= a.hoff + l.inter_c()) a.pad64 |= 1u << (z / 64);
  } else if (l.h_pad > 0) {  // 8 cards: 32-column zero chunks
    for (int z = 0; z < l.dn_k(); z += 32)
      if (z < a.hoff || z >= a.hoff + l.inter_c()) a.pad32 |= 1u << (z / 32);
  }
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  const IqConfig c = iq_config_from_env("XEN_IQ_GU", cfg);
  a.nl = nl, a.cap = iq_grid_cap(c, nl, std::min(rows, kM)), a.row2 = iq_row2_on() ? 1 : 0;
  a.hq = iq_hq_mode(l, a.HW), a.hK = l.dn_k(), a.topk = s.topk;
  if (!iq_block_bytes(l.gu)) throw std::invalid_argument("moe_iq_gate_up: unsupported IQ type");
  // x pre-quantised into the shared slot's partial rows (<= 32 rows) or past ranked entries (64 rows).
  sycl::event pe;
  const bool pq = iq_preq_on() && sc.partial;
  if (pq) {
    const size_t rec = static_cast<size_t>(s.hidden) + s.hidden / 8;
    const size_t pq_off = kM > kStepRows32
                              ? (static_cast<size_t>(kM) * (s.topk + 1) * s.hidden)
                              : (static_cast<size_t>(kM) * s.topk * kM * s.hidden);
    uint8_t *dst = reinterpret_cast<uint8_t *>(sc.partial + pq_off);
    a.pq = IqPq{dst, rec, static_cast<uint32_t>(s.hidden)};
    const int n = std::min(rows, kM);
    const size_t ld = static_cast<size_t>(s.hidden);
    pe = l.gu == IqType::iq4_xs ? iq_prequant<true, false>(q, nullptr, n, x, ld, s.hidden, kM, dst, rec, static_cast<uint32_t>(s.hidden))
                                : iq_prequant<false, false>(q, nullptr, n, x, ld, s.hidden, kM, dst, rec, static_cast<uint32_t>(s.hidden));
  }
  sycl::event e = iqk::iq_dispatch(l.gu, [&]<typename DEC>() {
    return gu_by_type<DEC>(q, a, nl, l, rows, c);
  });
  if (pre) *pre = pq ? pe : e;
  return e;
}

sycl::event moe_iq_down(sycl::queue &q, const MoeShape &s, int kM, int rows, const MoeWeights &w, const MoeScratch &sc, int live, IqConfig cfg,
                        sycl::event *pre) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  const IqConfig c = iq_config_from_env("XEN_IQ_DN", cfg);
  IqDnArgs a{};
  a.rt = sc.route, a.h = sc.h, a.partial = sc.partial;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.G = iq_dn_groups(l.inter_c(), l.h_pad, c.groups);
  a.packed = l.mx_dn;
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  const int dn_items = l.dn_tiles() % 2 ? 1 : l.dn_tiles() / 2;
  if (s.hidden % (8 * a.G) || a.G * dn_items > kIqDnItems)
    throw std::invalid_argument("moe_iq_down: hidden must be a multiple of 8 x groups, and groups x k items at most 32");
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  a.nl = nl, a.cap = iq_grid_cap(c, nl, std::min(rows, kM)), a.row2 = iq_row2_on() ? 1 : 0, a.topk = s.topk;
  if (!iq_block_bytes(l.dn)) throw std::invalid_argument("moe_iq_down: unsupported IQ type");
  // h pre-quantised into each h row's unused columns [K, HW) (a TP card's h row has max(inter, shared_inter) columns.
  // K = dn_tiles() * 256). Codes at byte 2 K, scales at byte 3 K. Needs HW >= 1.5625 K, else
  // the work-items quantise. XEN_IQ_HPQ: moe_iq_gate_up's epilogue wrote the records, no launch here.
  sycl::event pe;
  // The activation scratch record spans complete tiles, including a zero-filled tail.
  const size_t K = static_cast<size_t>(l.dn_tiles()) * 256, hrow = static_cast<size_t>(a.HW) * 2;
  const bool pq = iq_preq_on() && iq_h_pq_fits(static_cast<int>(K), a.HW);
  const bool pq_launch = pq && iq_hq_mode(l, a.HW) == 0;
  if (pq) a.pq = IqPq{reinterpret_cast<uint8_t *>(sc.h) + 2 * K, hrow, static_cast<uint32_t>(K)};
  if (pq_launch) {
    uint8_t *dst = reinterpret_cast<uint8_t *>(sc.h) + 2 * K;
    const int k = l.dn_k();
    const uint32_t doff = static_cast<uint32_t>(K);
    if (l.dn == IqType::iq4_xs && k % (2 * kQK)) pe = iq_prequant<true, true, 1>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else if (l.dn == IqType::iq4_xs) pe = iq_prequant<true, true>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else if (k % (2 * kQK)) pe = iq_prequant<false, true, 1>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else pe = iq_prequant<false, true>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
  }
  sycl::event e = iqk::iq_dispatch(l.dn, [&]<typename DEC>() {
    return dn_by_type<DEC>(q, a, nl, l.dn_tiles(), rows, c);
  });
  if (pre) *pre = pq_launch ? pe : e;
  return e;
}

}  // namespace xenithium::kernels
