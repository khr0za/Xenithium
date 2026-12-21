// Xenithium · the decode MoE's routed experts over GGUF IQ card blobs (MoeShape::iq): gate_up and down.
// Decoders after llama.cpp's ESIMD MoE GEMV v2 (ggml-sycl/moe-gemv-v2.cpp): one work-item computes R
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
// On 4 cards: 3 super-blocks, h at column h_off(card) (0, 64, 128, 192), down runs NB 3 (also q4_k, q6_k, iq4_xs: dn_pad).
// On 8 cards: 2 super-blocks, 288 h columns starting at 32 x card, zero padding on both sides.
// Four launch forms have a switch each (default on; =0 gives the form before it, with the same bits): XEN_IQ_ROW2,
// XEN_IQ_GRID6, XEN_IQ_HPQ (below) and the groups field of XEN_IQ_DN (IqConfig).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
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

// acc [MR][R][8] (per 32-group partial sums) += block b of weight row r against the pass's MR activation rows.
template <typename DEC, int NB, int R, int MR>
inline void iq_dot(const simd<int32_t, 64> &w, const simd<float, DEC::NS> &sc, simd<int32_t, MR * NB * 64> &aq, simd<float, MR * NB * 8> &ad, int r,
                   int b, simd<float, MR * R * 8> &acc) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const simd<int32_t, 64> a = aq.template select<64, 1>((m * NB + b) * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), w, a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    simd<float, 8> dy = ad.template select<8, 1>((m * NB + b) * 8);
    if constexpr (DEC::NS == 16) {
      simd<float, 16> t = simd<float, 16>(p4) * (sc * dy.template replicate_vs_w_hs<8, 1, 2, 0>(0));
      acc.template select<8, 1>((m * R + r) * 8) += t.template select<8, 2>(0) + t.template select<8, 2>(1);
    } else {
      const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
      acc.template select<8, 1>((m * R + r) * 8) += simd<float, 8>(p8) * (sc * dy);
    }
  }
}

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
      iq_dot<DEC, NB, R, MR>(w, sc, aq, ad, r, b, acc);
      if constexpr (kIqMin<DEC>) {
        const simd<float, 8> mn = DEC::mins(x8, x16, b * DEC::BX + (kOdd && (r & 1) ? 2 : 0));
#pragma unroll
        for (int m = 0; m < MR; ++m) acc.template select<8, 1>((m * R + r) * 8) -= mn * asum.template select<8, 1>((m * NB + b) * 8);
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
  const int items = K / (NB * kQK);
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
          iq_quant<NB, IL>(src + entry * sld + static_cast<size_t>(sb0) * kQK, qv, dv);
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
// iq_h_pq_fused): gate_up's epilogue writes the same record, so that launch does not run. Off by default: on core5 the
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

// One pass of a gate_up work-group: the slot's next PR rows (p0 rows are done). Every item: its part sums to SLM (at
// byte `tab`); its tile's first item sums the parts and stores h. PR = the instance's MR, or the pass's live rows (1, 2).
// t: the item's tile of the work-group (one tile; XEN_IQ_HPQ: the 32 / R tiles of 32 h columns). With IqGuArgs::hq the
// tiles' first items also leave their h values (after the bf16 rounding, as fp32) in SLM, and item 0 quantises the
// rows' 32-value groups with iq_quant_v (iq_prequant's rule on the same values: the same codes and scales) and stores
// them where iq_prequant does: codes at byte 2 K + column of the h row, the scale at byte 3 K + column / 8.
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool LIST, bool PQ>
inline void iq_gu_pass(const IqGuArgs &a, simd<uint32_t, (NB * DEC::BX + 3) / 4> (&raw)[R], IqCtx &c, uint32_t &m_lo, uint32_t &m_hi, int u, int first, int n,
                       int p0, int lid, int t, int s, int j, int tab) SYCL_ESIMD_FUNCTION {
  int idx[PR], xr[PR];
  iq_pass_rows<LIST, PR>(a.rowmap, m_lo, m_hi, first, n, p0, idx, xr);
  size_t dst_e[PR];
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    if constexpr (LIST) dst_e[m] = static_cast<size_t>(idx[m]);
    else dst_e[m] = iq_slot_entry(a.rt, u, idx[m], a.kM, a.topk);
  }
  simd<int32_t, PR * NB * 64> aq;
  simd<float, PR * NB * 8> ad;
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    simd<int32_t, NB * 64> qm;
    simd<float, NB * 8> dm;
    if constexpr (PQ) iq_pq_load<NB>(a.pq, static_cast<size_t>(xr[m]), s * NB, qm, dm);
    else iq_quant<NB, DEC::kIL>(a.x + static_cast<size_t>(xr[m]) * a.H + s * NB * kQK, qm, dm);
    aq.template select<NB * 64, 1>(m * NB * 64) = qm;
    ad.template select<NB * 8, 1>(m * NB * 8) = dm;
  }
  const simd<float, PR * R> sums = iq_rows<DEC, LK, SG, NB, R, PR>(raw, c, aq, ad, a.zero);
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
  constexpr int NW = NB * DEC::BX / 4;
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
          const uint8_t *wp = blob + (g ? a.up_off : a.gate_off) + static_cast<size_t>(j) * R * a.row_bytes + s * (NB * DEC::BX);
          simd<uint32_t, NW> raw[R];
#pragma unroll
          for (int r = 0; r < R; ++r) raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes));
          for (int p0 = 0; p0 < n;) {
            int pr = MR;
            if constexpr (MR > 1 && !LIST) {
              pr = iq_pass_rows_n(n - p0, MR, a.row2 != 0);  // uniform per work-group, as n
              if (pr == 1) iq_gu_pass<DEC, LK, SG, NB, R, 1, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
              else if (pr == 2) iq_gu_pass<DEC, LK, SG, NB, R, 2, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
              else iq_gu_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
            } else {
              iq_gu_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, t, s, j, kTab);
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
  IqPq pq;  // decode: h pre-quantised (record = h row u kM + row)
  float zero = 0.f;  // 0, unknown to the device compiler (IqGuArgs::zero)
  int nl = 0, cap = 0, row2 = 0, topk = 0;  // decode: as IqGuArgs
};

// One pass of a down work-group: the slot's next PR rows (p0 rows are done). With S > 1 the items' part sums go through
// SLM (at byte `tab`) and the row group's item 0 sums them; item 0 stores the rows. n0: the work-item's first output row.
// PR = the instance's MR, or the pass's live rows (1, 2).
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool LIST, bool PQ>
inline void iq_dn_pass(const IqDnArgs &a, simd<uint32_t, (NB * DEC::BX + 3) / 4> (&raw)[R], IqCtx &c, uint32_t &m_lo, uint32_t &m_hi, int u, int first, int n,
                       int p0, int lid, int s, int n0, int tab) SYCL_ESIMD_FUNCTION {
  int idx[PR], xr[PR];
  iq_pass_rows<LIST, PR>(nullptr, m_lo, m_hi, first, n, p0, idx, xr);  // (xr unused: no row map read)
  size_t dst_e[PR];
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    if constexpr (LIST) dst_e[m] = static_cast<size_t>(idx[m]);
    else dst_e[m] = iq_slot_entry(a.rt, u, idx[m], a.kM, a.topk);
  }
  simd<int32_t, PR * NB * 64> aq;
  simd<float, PR * NB * 8> ad;
#pragma unroll
  for (int m = 0; m < PR; ++m) {
    simd<int32_t, NB * 64> qm;
    simd<float, NB * 8> dm;
    if constexpr (PQ) iq_pq_load<NB>(a.pq, dst_e[m], s * NB, qm, dm);
    else iq_quant<NB, DEC::kIL>(a.h + s * NB * kQK + dst_e[m] * a.HW, qm, dm);
    aq.template select<NB * 64, 1>(m * NB * 64) = qm;
    ad.template select<NB * 8, 1>(m * NB * 8) = dm;
  }
  simd<float, PR * R> sums = iq_rows<DEC, LK, SG, NB, R, PR>(raw, c, aq, ad, a.zero);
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
  constexpr int NW = (NB * DEC::BX + 3) / 4;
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
          const uint8_t *wp = blob + a.down_off + static_cast<size_t>(n0) * a.row_bytes + s * (NB * DEC::BX);
          simd<uint32_t, NW> raw[R];
#pragma unroll
          for (int r = 0; r < R; ++r)
            raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + static_cast<size_t>(r) * a.row_bytes - (kOdd && (r & 1) ? 2 : 0)));
          for (int p0 = 0; p0 < n;) {
            int pr = MR;
            if constexpr (MR > 1 && !LIST) {
              pr = iq_pass_rows_n(n - p0, MR, a.row2 != 0);
              if (pr == 1) iq_dn_pass<DEC, LK, SG, NB, R, 1, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
              else if (pr == 2) iq_dn_pass<DEC, LK, SG, NB, R, 2, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
              else iq_dn_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
            } else {
              iq_dn_pass<DEC, LK, SG, NB, R, MR, LIST, PQ>(a, raw, c, m_lo, m_hi, u, first, n, p0, lid, s, n0, kTab);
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

// Each lane reads one output column. IQ1_S and IQ2_XXS blocks are only
// halfword aligned, including odd columns of a three-block down shard.
template <int N>
inline simd<uint16_t, N> iq_words(const uint8_t *p, simd<uint32_t, N> offsets) SYCL_ESIMD_FUNCTION {
  return esimd::gather<uint16_t, N>(reinterpret_cast<const uint16_t *>(p), offsets);
}

template <int N>
inline simd<uint32_t, N> iq_dwords(const uint8_t *p, simd<uint32_t, N> offsets) SYCL_ESIMD_FUNCTION {
  return simd<uint32_t, N>(iq_words(p, offsets)) | (simd<uint32_t, N>(iq_words(p + 2, offsets)) << 16);
}

// Decode only the 32 weights per column consumed by the next signed DPAS.
// The four grid lookups each supply two consecutive VNNI dwords.
template <typename DEC, int LK, int SG>
inline simd<int8_t, 512> iq_dpas_b(const uint8_t *block, simd<uint32_t, 16> offsets, int g, simd<float, 16> d, IqCtx &ctx,
                                   simd<float, 16> &sc) SYCL_ESIMD_FUNCTION {
  simd<uint32_t, 128> bv;
  if constexpr (std::is_same_v<DEC, DecIq1s>) {
    const auto qs = iq_dwords(block + iq::kIq1sQs + 4 * g, offsets);
    const auto qh = iq_words(block + iq::kIq1sQh + 2 * g, offsets);
    const auto bias = iq1s_bias(simd<uint32_t, 16>(qh));
    sc = (simd<float, 16>((simd<uint32_t, 16>(qh) >> 12u) & 7u) * 2.f + 1.f) * (0.125f * d);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const simd<uint16_t, 16> low = (qs >> (8 * l)) & 255u;
      const auto idx = iq1s_index(low, qh, simd<uint16_t, 16>(3 * l));
      simd<uint32_t, 16> lo, hi;
      iq1s_unpack(iq_lookup32<LK>(idx, iq::iq1s_grid_gpu), bias, lo, hi);
      bv.template select<16, 1>(iq_dpas_index(0, 2 * l)) = lo;
      bv.template select<16, 1>(iq_dpas_index(0, 2 * l + 1)) = hi;
    }
  } else {
    static_assert(std::is_same_v<DEC, DecIq2xxs>);
    const auto qs = iq_dwords(block + 2 + 8 * g, offsets);
    const auto aux = iq_dwords(block + 6 + 8 * g, offsets);
    sc = (simd<float, 16>(aux >> 28u) + 0.5f) * (0.25f * d);
#pragma unroll
    for (int l = 0; l < 4; l += 2) {
      simd<uint16_t, 32> idx, signs;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        idx.template select<16, 1>(16 * j) = (qs >> (8 * (l + j))) & 255u;
        const simd<uint32_t, 16> s7 = (aux >> (7 * (l + j))) & 127u;
        signs.template select<16, 1>(16 * j) = s7 | ((esimd::cbit(s7) & 1u) << 7);
      }
      auto w = iq_signs<SG>(iq_lookup64<LK>(idx, iq::iq2xxs_grid), signs, ctx);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        bv.template select<16, 1>(iq_dpas_index(0, 2 * l + j)) = w.template select<16, 2>((j / 2) * 32 + j % 2);
    }
  }
  return bv.template bit_cast_view<int8_t>();
}

// Walk the reduction tree in leaf order (0,4,2,6,1,5,3,7). This is
// iq_rows' three half sums with just one pending left operand per level.
// Read one 32-byte activation group per row, not a full super-block.
template <typename DEC, int LK, int SG, int NB, int MR>
inline simd<float, MR * 16> iq_dpas_rows(const uint8_t *wp, uint32_t stride, IqCtx &ctx, const IqPq &pq,
                                         const size_t (&src_row)[MR], int s, float zero) SYCL_ESIMD_FUNCTION {
  namespace xmx = esimd::xmx;
  constexpr int N = MR * 16;
  const simd<uint32_t, 16> offsets(0, stride);
  simd<float, N> pair(0.f), quad(0.f), half(0.f), sum(0.f);
#pragma nounroll
  for (int i = 0; i < 8; ++i) {
    const int g = ((i & 1) << 2) | (i & 2) | (i >> 2);
    sum = zero;
#pragma nounroll
    for (int b = 0; b < NB; ++b) {
      const uint8_t *block = wp + b * DEC::BX;
      auto bits = iq_words(block, offsets);
      const simd<float, 16> d = bits.template bit_cast_view<sycl::half>().read();
      simd<float, 16> sc;
      const auto bv = iq_dpas_b<DEC, LK, SG>(block, offsets, g, d, ctx, sc);
      const int group = (s * NB + b) * 8 + g;
      simd<uint32_t, MR * 8> a;
      simd<float, MR> dy;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const uint8_t *rp = pq.base + src_row[m] * pq.rstride;
        a.template select<8, 1>(m * 8) = iq_load_c<8>(reinterpret_cast<const uint32_t *>(rp + group * 32));
        dy[m] = reinterpret_cast<const float *>(rp + pq.doff)[group];
      }
      const simd<int8_t, MR * 32> av = a.template bit_cast_view<int8_t>();
      simd<int32_t, N> dot = xmx::dpas<8, MR, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8,
                                       xmx::dpas_argument_type::s8, N, 512, MR * 32>(simd<int32_t, N>(0), bv, av);
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const simd<float, 16> p = dot.template select<16, 1>(m * 16).read();
        sum.template select<16, 1>(m * 16) += p * (sc * static_cast<float>(dy[m]));
      }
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
inline void iq_group_pass(const Args &a, const uint8_t *wp, IqCtx &ctx, uint32_t &m_lo, uint32_t &m_hi, int u,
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
  auto sums = iq_dpas_rows<DEC, LK, SG, NB, MR>(wp, a.row_bytes, ctx, a.pq, src_r, s, a.zero);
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

// A slot already deduplicates the expert. Choose its tile on the device each replay.
// Keep the narrow dp4a grid for singleton masks. Shared experts use the first
// fraction of that grid, with 16 columns per item and no second launch or list.
template <typename DEC, int NB, typename Args>
struct IqGroupedK {
  static constexpr bool gu = std::is_same_v<Args, IqGuArgs>;
  static constexpr int R = gu ? 8 : NB == 2 ? 4 : 2;
  Args a;
  int nl, columns, items, wg;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }

  void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
    constexpr bool iq1 = std::is_same_v<DEC, DecIq1s>;
    constexpr int LK = iq1 ? (gu ? 3 : 1) : 2, SG = iq1 ? 1 : 2;
    constexpr int tab = LK == 3 ? DEC::kTableBytes : 0;
    constexpr int red = gu ? 2 * kIqSMax * 4 * 16 * sizeof(float) : 0;
    constexpr int NW = (NB * DEC::BX + 3) / 4;
    constexpr bool odd = NB * DEC::BX % 4 != 0;
    if constexpr (gu) esimd::slm_init<tab + red>();
    const int lid = static_cast<int>(it.get_local_id(1)), j = static_cast<int>(it.get_group(1));
    const int tile = gu ? j : j * items + lid;
    const int s = gu ? lid % a.S : 0;
    IqCtx ctx = iq_ctx<false>();
    bool ready = false;
    for (int hi = static_cast<int>(it.get_group(0)); hi < nl; hi += wg) {
      int u, first, n;
      const uint8_t *blob;
      uint32_t m_lo, m_hi;
      if (!iq_grid_slot(a.rt, a.cap, nl, hi, u)) break;
      if (!iq_wg_rows<false>(a.rt, nullptr, nullptr, nullptr, u, a.kM, blob, m_lo, m_hi, first, n)) continue;
      if (n > 1 && tile >= columns / 16) continue;
      if constexpr (LK == 3) {
        if (!ready) iq_slm_table<DEC>(lid, items);
        ready = true;
      }
      if constexpr (gu) blob += (lid < a.S ? a.gate_off : a.up_off) + s * (NB * DEC::BX);
      else blob += a.down_off;
      const uint8_t *wp = blob + static_cast<size_t>(tile) * (n == 1 ? R : 16) * a.row_bytes;
      if (n == 1) {
        simd<uint32_t, NW> raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
          raw[r] = iq_load<NW>(reinterpret_cast<const uint32_t *>(wp + r * a.row_bytes - (odd && (r & 1) ? 2 : 0)));
        int idx[1];
        iq_next_rows64<1>(m_lo, m_hi, idx);
        const size_t entry = iq_slot_entry(a.rt, u, idx[0], a.kM, a.topk);
        simd<int32_t, NB * 64> aq;
        simd<float, NB * 8> ad;
        iq_pq_load<NB>(a.pq, gu ? static_cast<size_t>(idx[0]) : entry, s * NB, aq, ad);
        const auto sums = iq_rows<DEC, LK, SG, NB, R, 1>(raw, ctx, aq, ad, a.zero);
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
        else iq_group_pass<DEC, LK, SG, NB, 1>(a, wp, ctx, m_lo, m_hi, u, n, p0, lid, s, tile, tab);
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
// inter_c: a multiple of 512 (GLM), or DeepSeek's padded down (h_pad > 0, inter_c a multiple of 16, the dn_k window
// inside an h row): 2 cards with 5 super-blocks per card row, or 4 cards with 3 (the card's columns start and end at a
// multiple of 64 of the window: IqGuArgs::pad64).
void iq_check(const MoeShape &s, const MoeWeights &w, int kM) {
  const IqBlobLayout &l = w.iq;
  const int ic = l.inter_c(), ho = s.card >= 0 && s.card < l.cards ? l.h_off(s.card) : -1;
  const bool pad_ok = l.cards == 2 ? l.dn_nb() == 5 && l.h_pad % 128 == 0
                    : l.cards == 4 ? l.dn_nb() == 3 && ic % 64 == 0 && ho >= 0 && ho % 64 == 0 && ho + ic <= l.dn_k()
                                   : l.cards == 8 && l.dn_nb() == 2 && ic % 32 == 0 && ho >= 0 && ho % 32 == 0 && ho + ic <= l.dn_k();
  const bool k_ok = l.h_pad == 0 ? ic % 256 == 0 : ic % 16 == 0 && pad_ok && l.dn_k() == ic + l.h_pad && l.dn_k() <= std::max(s.inter, s.shared_inter);
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16 || kM > kStepRows64 || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards ||
      s.hidden % 512 || s.hidden / 512 > kIqSMax || !k_ok)
    throw std::invalid_argument("moe_iq: needs MoeShape iq + tp (no rot / a8 / down_bf16), steps of up to 64 rows, MoeWeights::iq of this shape, "
                                "hidden a multiple of 512, inter / cards a multiple of 512 or (h_pad > 0) of 16 with 5 down super-blocks on 2 cards, "
                                "or of 64 with 3 on 4 cards, or of 32 with 2 on 8 cards");
}

// Pre-quantised activations (PQ): every lookup and sign variant (IqConfig). Work-items quantise: the default variant
// only. The default lookup and signs: gate_up 2,2 (iq2_xxs, 1 row: 111 us against 187 us for 1,1; the same bits);
// down: iq3_xxs 3,2 (1 row: 55.1 us against 85.8 us for 1,1), iq4_xs its one form.
template <typename DEC, int NB, int R, int MR, bool PQ>
sycl::event gu_by_variant(sycl::queue &q, const IqGuArgs &a, int nl, int tiles, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecMxfp4Device> || std::is_same_v<DEC, DecIq4xs>) return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);  // its one form
  if constexpr (std::is_same_v<DEC, DecIq1m> || std::is_same_v<DEC, DecIq1s>) {  // no signs. lookup 3 (SLM, the default with PQ) or 1 (global)
    // 1 row x 6 experts: 3,1 71.1 us, 1,1 87.3 us.
    if constexpr (PQ)
      if (c.lookup == 0 || c.lookup >= 3) return iq_gate_up<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
    return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
  } else {
    if constexpr (PQ) {
      // iq3_s's default: its 512-entry table in registers. Card 3, 2026-12-09, UD-IQ4_XS layer 3, 1 row x 8 experts:
      // 5,2 127.7 us, 3,2 125.2, 2,2 136.5; 4 rows x 8: 182.6, 219.2, 221.4; 4 rows x 32: 626.8, 748.6, 774.9.
      if constexpr (std::is_same_v<DEC, DecIq3s>)
        if (c.lookup == 0) return iq_gate_up<DEC, 5, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 2 && c.signs == 1) return iq_gate_up<DEC, 2, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 3 && c.signs == 1) return iq_gate_up<DEC, 3, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 3 && c.signs == 2) return iq_gate_up<DEC, 3, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if constexpr (!std::is_same_v<DEC, DecIq3s>)  // a 32-bit table: 4 = 3
        if (c.lookup == 4 && c.signs == 2) return iq_gate_up<DEC, 4, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if constexpr (std::is_same_v<DEC, DecIq2xxs> || std::is_same_v<DEC, DecIq3s>)
        if (c.lookup == 5 && c.signs == 2) return iq_gate_up<DEC, 5, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 1 && c.signs == 2) return iq_gate_up<DEC, 1, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
      if (c.lookup == 1 && c.signs == 1) return iq_gate_up<DEC, 1, 1, NB, R, MR, false, PQ>(q, a, nl, tiles);
    }
    return iq_gate_up<DEC, 2, 2, NB, R, MR, false, PQ>(q, a, nl, tiles);
  }
}
template <typename DEC, int NB, int R, int MR, bool PQ>
sycl::event dn_by_variant(sycl::queue &q, const IqDnArgs &a, int nl, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecIq3xxs>) {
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
  if constexpr (std::is_same_v<DEC, DecIq2xxs> || std::is_same_v<DEC, DecIq2xs>) {  // default 2,2 (as gate_up)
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

// DeepSeek's down types (5 super-blocks per card row; 3 on 4 cards). GLM's (iq3_xxs, iq4_xs) take an even count; the
// 4-bit types on DeepSeek's card rows: dn_pad.
template <typename DEC>
constexpr bool kDsDown = std::is_same_v<DEC, DecIq1m> || std::is_same_v<DEC, DecIq1s> || std::is_same_v<DEC, DecIq2xxs> || std::is_same_v<DEC, DecIq2xs>;

// S = 1. Keep the measured single-row tiles and explicit tuning variants.
// The 16-value scale formats stay on dp4a, with four live rows per pass on TP4/8.
// NB 5, card B, 00:49-00:53, 1 row x 6 experts, rows 2 / 4 / 8: iq2_xs 34 / 55 / 189-440 us, iq2_xxs 31 / 50 / 198-408 us,
// iq1_m 29 / 46 / 64-112 us (rows 8: two levels from run to run). NB 3: not timed.
template <typename DEC, int NB>
sycl::event dn_ds(sycl::queue &q, IqDnArgs a, int nl, IqConfig c, int rows) {
  a.S = 1;
  constexpr bool kNoSign = std::is_same_v<DEC, DecIq1m> || std::is_same_v<DEC, DecIq1s>;
  constexpr int LK = kNoSign ? 1 : 2, SG = kNoSign ? 1 : 2;
  if (!a.pq.base) {
    if constexpr (NB <= 3)
      if (rows > 1) return iq_down<DEC, LK, SG, NB, 2, 4, false, false>(q, a, nl);
    return iq_down<DEC, LK, SG, NB, 2, 1, false, false>(q, a, nl);
  }
  if (c.rows == 8 || c.lookup != 0) return dn_by_variant<DEC, NB, 8, 1, true>(q, a, nl, c);
  if constexpr (NB <= 3) {
    constexpr int R = NB == 2 ? 4 : 2;
    if (c.rows == 0) {
      if (rows == 1) return iq_down<DEC, LK, SG, NB, R, 1, false, true>(q, a, nl);
      if constexpr (std::is_same_v<DEC, DecIq1s> || std::is_same_v<DEC, DecIq2xxs>)
        return iq_grouped<DEC, NB>(q, a, nl, a.H);
      else
        return iq_down<DEC, LK, SG, NB, R, 4, false, true>(q, a, nl);
    }
  }
  if (c.rows == 4) return iq_down<DEC, LK, SG, NB, 4, 1, false, true>(q, a, nl);
  return iq_down<DEC, LK, SG, NB, 2, 1, false, true>(q, a, nl);
}

template <typename DEC>
sycl::event gu_by_type(sycl::queue &q, const IqGuArgs &a, int nl, const IqBlobLayout &l, int rows, IqConfig c) {
  const int inter_c = l.inter_c();
  if constexpr (std::is_same_v<DEC, DecIq1s> || std::is_same_v<DEC, DecIq2xxs>) {
    if (rows > 1 && a.pq.base && !a.hq && !c.rows && !c.lookup && !c.signs && (l.cards == 4 || l.cards == 8))
      return iq_grouped<DEC, 2>(q, a, nl, inter_c);
  }
  if (c.rows == 16) {  // the default lookup and signs; pre-quantised x only (the work-items' own quantising spilled)
    if (!a.pq.base) throw std::invalid_argument("moe_iq_gate_up: rows 16 needs the pre-quantised x (XEN_IQ_PREQ)");
    if (rows == 1) return iq_gate_up<DEC, 2, 2, 2, 16, 1, false, true>(q, a, nl, inter_c / 16);
    return iq_gate_up<DEC, 2, 2, 2, 16, 4, false, true>(q, a, nl, inter_c / 16);
  }
  if (a.pq.base) {
    if (rows == 1) return gu_by_variant<DEC, 2, 8, 1, true>(q, a, nl, inter_c / 8, c);
    return gu_by_variant<DEC, 2, 8, 4, true>(q, a, nl, inter_c / 8, c);
  }
  if (rows == 1) return gu_by_variant<DEC, 2, 8, 1, false>(q, a, nl, inter_c / 8, c);
  return gu_by_variant<DEC, 2, 8, 4, false>(q, a, nl, inter_c / 8, c);
}
template <typename DEC>
sycl::event dn_by_type(sycl::queue &q, IqDnArgs a, int nl, int dn_k, int dn_nb, int rows, IqConfig c) {
  if constexpr (std::is_same_v<DEC, DecQ6k>) {  // 4 weight rows per work-item
    if (dn_nb == 1) {
      a.S = 1;
      if (a.pq.base) return rows == 1 ? iq_down<DEC, 1, 1, 1, 4, 1, false, true>(q, a, nl) : iq_down<DEC, 1, 1, 1, 4, 4, false, true>(q, a, nl);
      return rows == 1 ? iq_down<DEC, 1, 1, 1, 4, 1, false, false>(q, a, nl) : iq_down<DEC, 1, 1, 1, 4, 4, false, false>(q, a, nl);
    }
    a.S = dn_k / (2 * kQK);
    if (a.pq.base) return rows == 1 ? iq_down<DEC, 1, 1, 2, 4, 1, false, true>(q, a, nl) : iq_down<DEC, 1, 1, 2, 4, 4, false, true>(q, a, nl);
    return rows == 1 ? iq_down<DEC, 1, 1, 2, 4, 1, false, false>(q, a, nl) : iq_down<DEC, 1, 1, 2, 4, 4, false, false>(q, a, nl);
  }
  if constexpr (kDsDown<DEC>) {
    if (dn_nb == 5) return dn_ds<DEC, 5>(q, a, nl, c, rows);
    if (dn_nb == 3) return dn_ds<DEC, 3>(q, a, nl, c, rows);
    if (dn_nb == 2) return dn_ds<DEC, 2>(q, a, nl, c, rows);
    if (dn_nb == 1) return dn_ds<DEC, 1>(q, a, nl, c, rows);
    throw std::invalid_argument("moe_iq_down: iq1_s / iq1_m / iq2_xxs / iq2_xs down needs 1, 2, 3 or 5 super-blocks per card row");
  } else {
  if (dn_nb == 1) {
    a.S = 1;
    if (a.pq.base) {
      if (rows == 1) return dn_by_variant<DEC, 1, 8, 1, true>(q, a, nl, c);
      return dn_by_variant<DEC, 1, 8, 4, true>(q, a, nl, c);
    }
    if (rows == 1) return dn_by_variant<DEC, 1, 8, 1, false>(q, a, nl, c);
    return dn_by_variant<DEC, 1, 8, 4, false>(q, a, nl, c);
  }
  if (c.nb == 4 && rows == 1 && dn_k % (4 * kQK) == 0) {  // 1-row steps only (4 rows x 4 blocks spill)
    a.S = dn_k / (4 * kQK);
    if (a.pq.base) return dn_by_variant<DEC, 4, 8, 1, true>(q, a, nl, c);
    return dn_by_variant<DEC, 4, 8, 1, false>(q, a, nl, c);
  }
  a.S = dn_k / (2 * kQK);
  if (a.pq.base) {
    if (rows == 1) return dn_by_variant<DEC, 2, 8, 1, true>(q, a, nl, c);
    return dn_by_variant<DEC, 2, 8, 4, true>(q, a, nl, c);
  }
  if (rows == 1) return dn_by_variant<DEC, 2, 8, 1, false>(q, a, nl, c);
  return dn_by_variant<DEC, 2, 8, 4, false>(q, a, nl, c);
  }
}

// q4_k (Q4_K_M) has no table: one form. gate / up: 8 rows per work-item (a row segment of 2 super-blocks is 72 dwords),
// as iq4_xs; XEN_IQ_GU's rows 16 is not built for it. down on GLM's card rows (h_pad 0): 2 super-blocks per work-item.
sycl::event gu_q4k(sycl::queue &q, const IqGuArgs &a, int nl, int inter_c, int rows) {
  if (a.pq.base) {
    if (rows == 1) return iq_gate_up<DecQ4k, 1, 1, 2, 8, 1, false, true>(q, a, nl, inter_c / 8);
    return iq_gate_up<DecQ4k, 1, 1, 2, 8, 4, false, true>(q, a, nl, inter_c / 8);
  }
  if (rows == 1) return iq_gate_up<DecQ4k, 1, 1, 2, 8, 1, false, false>(q, a, nl, inter_c / 8);
  return iq_gate_up<DecQ4k, 1, 1, 2, 8, 4, false, false>(q, a, nl, inter_c / 8);
}
sycl::event dn_q4k(sycl::queue &q, IqDnArgs a, int nl, int dn_k, int dn_nb, int rows) {
  if (dn_nb == 1) {
    a.S = 1;
    if (a.pq.base) return rows == 1 ? iq_down<DecQ4k, 1, 1, 1, 8, 1, false, true>(q, a, nl) : iq_down<DecQ4k, 1, 1, 1, 8, 4, false, true>(q, a, nl);
    return rows == 1 ? iq_down<DecQ4k, 1, 1, 1, 8, 1, false, false>(q, a, nl) : iq_down<DecQ4k, 1, 1, 1, 8, 4, false, false>(q, a, nl);
  }
  a.S = dn_k / (2 * kQK);
  if (a.pq.base) {
    if (rows == 1) return iq_down<DecQ4k, 1, 1, 2, 8, 1, false, true>(q, a, nl);
    return iq_down<DecQ4k, 1, 1, 2, 8, 4, false, true>(q, a, nl);
  }
  if (rows == 1) return iq_down<DecQ4k, 1, 1, 2, 8, 1, false, false>(q, a, nl);
  return iq_down<DecQ4k, 1, 1, 2, 8, 4, false, false>(q, a, nl);
}

// DeepSeek's padded card rows (h_pad > 0) for the 4-bit types (q4_k, q6_k, iq4_xs): 3 whole super-blocks per card row
// (4 cards), as dn_ds: one work-item per group of 2 rows (S 1), one row per pass; XEN_IQ_DN's rows 4: groups of 4 rows.
// q6_k's card row is 630 bytes = 2 mod 4: iq_down's half-dword row pairs. Not timed: no card run yet (2026-12-09).
template <typename DEC>
sycl::event dn_pad(sycl::queue &q, IqDnArgs a, int nl, int dn_nb, IqConfig c) {
  if (dn_nb != 3) throw std::invalid_argument("moe_iq_down: q4_k / q6_k / iq4_xs down on padded card rows (h_pad > 0) needs 3 super-blocks per card row (4 cards)");
  a.S = 1;
  if (!a.pq.base) return iq_down<DEC, 1, 1, 3, 2, 1, false, false>(q, a, nl);
  if (c.rows == 4) return iq_down<DEC, 1, 1, 3, 4, 1, false, true>(q, a, nl);
  return iq_down<DEC, 1, 1, 3, 2, 1, false, true>(q, a, nl);
}

// moe_rows (list rows): <= 16 rows per segment, passes of 4 rows, the default lookup and signs.
template <typename DEC>
sycl::event gu_list(sycl::queue &q, const IqGuArgs &a, int segs, int inter_c) {
  return iq_gate_up<DEC, 1, 1, 2, 8, 4, true>(q, a, segs, inter_c / 8);
}
template <typename DEC>
sycl::event dn_list(sycl::queue &q, IqDnArgs a, int segs, int inter_c) {
  if constexpr (std::is_same_v<DEC, DecMxfp4Device>) {
    if (inter_c == kQK) {
      a.S = 1;
      return iq_down<DEC, 1, 1, 1, 8, 4, true>(q, a, segs);
    }
  }
  a.S = inter_c / (2 * kQK);
  if constexpr (std::is_same_v<DEC, DecQ6k>) return iq_down<DEC, 1, 1, 2, 4, 4, true>(q, a, segs);
  return iq_down<DEC, 1, 1, 2, 8, 4, true>(q, a, segs);
}

// XEN_IQ_ROWS=dp4a: moe_rows takes the decode kernels' list form (int8 activations); the tests compare the two paths.
bool iq_rows_dp4a() { return util::env_text("XEN_IQ_ROWS") == "dp4a"; }

// The DPAS path accepts padded windows on TP2/4/8. The dp4a list kernels require unpadded rows.
void iq_rows_check(const MoeShape &s, const MoeWeights &w, const MoeRowsScratch &sc) {
  const IqBlobLayout &l = w.iq;
  const int ic = l.inter_c();
  const bool k_ok = l.h_pad == 0 ? ic % 256 == 0 && 4 * std::max(1, ic / 512) <= kIqDnItems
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
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp;
  switch (l.gu) {
    case IqType::iq2_xxs: return gu_list<DecIq2xxs>(q, a, max_segs, l.inter_c());
    case IqType::iq2_s: return gu_list<DecIq2s>(q, a, max_segs, l.inter_c());
    case IqType::iq3_s: return gu_list<DecIq3s>(q, a, max_segs, l.inter_c());
    case IqType::mxfp4: return gu_list<DecMxfp4Device>(q, a, max_segs, l.inter_c());
    case IqType::iq4_xs: return gu_list<DecIq4xs>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_s, iq3_s, iq4_xs)");
  }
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
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  switch (l.dn) {
    case IqType::iq3_xxs: return dn_list<DecIq3xxs>(q, a, max_segs, l.inter_c());
    case IqType::mxfp4: return dn_list<DecMxfp4Device>(q, a, max_segs, l.inter_c());
    case IqType::iq4_xs: return dn_list<DecIq4xs>(q, a, max_segs, l.inter_c());
    case IqType::q6_k: return dn_list<DecQ6k>(q, a, max_segs, l.inter_c());
    default: throw std::invalid_argument("moe_iq_rows_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs, q6_k)");
  }
}

sycl::event moe_iq_gate_up(sycl::queue &q, const MoeShape &s, int kM, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int live,
                           IqConfig cfg, sycl::event *pre) {
  iq_check(s, w, kM);
  const IqBlobLayout &l = w.iq;
  IqGuArgs a{};
  a.rt = sc.route, a.x = x, a.h = sc.h;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.S = s.hidden / (2 * kQK);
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
  if (l.gu != IqType::iq2_xxs && l.gu != IqType::iq2_s && l.gu != IqType::iq2_xs && l.gu != IqType::iq1_m && l.gu != IqType::iq1_s && l.gu != IqType::iq3_s && l.gu != IqType::iq4_xs &&
      l.gu != IqType::mxfp4 && l.gu != IqType::q4_k)
    throw std::invalid_argument("moe_iq_gate_up: gate / up type " + std::to_string(static_cast<int>(l.gu)) + " has no kernel (iq2_xxs, iq2_xs, iq2_s, iq3_s, iq4_xs, iq1_m, iq1_s, q4_k)");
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
  sycl::event e;
  switch (l.gu) {
    case IqType::iq2_xxs: e = gu_by_type<DecIq2xxs>(q, a, nl, l, rows, c); break;
    case IqType::iq2_s: e = gu_by_type<DecIq2s>(q, a, nl, l, rows, c); break;
    case IqType::iq2_xs: e = gu_by_type<DecIq2xs>(q, a, nl, l, rows, c); break;
    case IqType::iq3_s: e = gu_by_type<DecIq3s>(q, a, nl, l, rows, c); break;
    case IqType::mxfp4: e = gu_by_type<DecMxfp4Device>(q, a, nl, l, rows, c); break;
    case IqType::iq4_xs: e = gu_by_type<DecIq4xs>(q, a, nl, l, rows, c); break;
    case IqType::q4_k: e = gu_q4k(q, a, nl, l.inter_c(), rows); break;
    case IqType::iq1_m: e = gu_by_type<DecIq1m>(q, a, nl, l, rows, c); break;
    case IqType::iq1_s: e = gu_by_type<DecIq1s>(q, a, nl, l, rows, c); break;
    default: throw std::invalid_argument("moe_iq_gate_up: no decoder for this gate / up type");
  }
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
  a.row_bytes = static_cast<uint32_t>(l.dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  const int dn_items = (l.h_pad || l.dn_nb() == 1) ? 1 : l.inter_c() / (2 * kQK);
  if (s.hidden % (8 * a.G) || a.G * dn_items > kIqDnItems)
    throw std::invalid_argument("moe_iq_down: hidden must be a multiple of 8 x groups, and groups x k items at most 32");
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  a.nl = nl, a.cap = iq_grid_cap(c, nl, std::min(rows, kM)), a.row2 = iq_row2_on() ? 1 : 0, a.topk = s.topk;
  if (l.dn != IqType::iq3_xxs && l.dn != IqType::iq4_xs && l.dn != IqType::q6_k && l.dn != IqType::iq1_m && l.dn != IqType::iq1_s && l.dn != IqType::iq2_xxs && l.dn != IqType::iq2_xs &&
      l.dn != IqType::mxfp4 && l.dn != IqType::q4_k)
    throw std::invalid_argument("moe_iq_down: down type " + std::to_string(static_cast<int>(l.dn)) + " has no kernel (iq3_xxs, iq4_xs, q6_k, iq1_m, iq1_s, iq2_xxs, iq2_xs, q4_k)");
  // h pre-quantised into each h row's unused columns [K, HW) (a TP card's h row has max(inter, shared_inter) columns.
  // K = dn_k: inter_c, DeepSeek inter_c + h_pad): codes at byte 2 K, scales at byte 3 K. Needs HW >= 1.5625 K, else
  // the work-items quantise. XEN_IQ_HPQ: moe_iq_gate_up's epilogue wrote the records, no launch here.
  sycl::event pe;
  const size_t K = static_cast<size_t>(l.dn_k()), hrow = static_cast<size_t>(a.HW) * 2;
  const bool pq = iq_preq_on() && iq_h_pq_fits(l.dn_k(), a.HW);
  const bool pq_launch = pq && iq_hq_mode(l, a.HW) == 0;
  if (pq) a.pq = IqPq{reinterpret_cast<uint8_t *>(sc.h) + 2 * K, hrow, static_cast<uint32_t>(K)};
  if (pq_launch) {
    uint8_t *dst = reinterpret_cast<uint8_t *>(sc.h) + 2 * K;
    const int k = static_cast<int>(K);
    const uint32_t doff = static_cast<uint32_t>(K);
    if (l.dn == IqType::iq4_xs && K % (2 * kQK)) pe = iq_prequant<true, true, 1>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else if (l.dn == IqType::iq4_xs) pe = iq_prequant<true, true>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else if (K % (2 * kQK)) pe = iq_prequant<false, true, 1>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
    else pe = iq_prequant<false, true>(q, sc.route, nl, sc.h, a.HW, k, kM, dst, hrow, doff, s.topk);
  }
  sycl::event e;
  const bool use_pad3 = l.h_pad && l.dn_nb() == 3;
  switch (l.dn) {
    case IqType::iq3_xxs: e = dn_by_type<DecIq3xxs>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::mxfp4: e = dn_by_type<DecMxfp4Device>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::iq4_xs: e = use_pad3 ? dn_pad<DecIq4xs>(q, a, nl, l.dn_nb(), c) : dn_by_type<DecIq4xs>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::q6_k: e = use_pad3 ? dn_pad<DecQ6k>(q, a, nl, l.dn_nb(), c) : dn_by_type<DecQ6k>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::q4_k: e = use_pad3 ? dn_pad<DecQ4k>(q, a, nl, l.dn_nb(), c) : dn_q4k(q, a, nl, l.dn_k(), l.dn_nb(), rows); break;
    case IqType::iq1_m: e = dn_by_type<DecIq1m>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::iq1_s: e = dn_by_type<DecIq1s>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::iq2_xxs: e = dn_by_type<DecIq2xxs>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    case IqType::iq2_xs: e = dn_by_type<DecIq2xs>(q, a, nl, l.dn_k(), l.dn_nb(), rows, c); break;
    default: throw std::invalid_argument("moe_iq_down: no decoder for this down type");
  }
  if (pre) *pre = pq_launch ? pe : e;
  return e;
}

}  // namespace xenithium::kernels
