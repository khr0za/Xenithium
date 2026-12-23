// Changed by khr0za.
// Xenithium · two-card sum of fp32 partials (see wire.hpp).
#include "xenithium/kernels/comm/wire.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "comm/mailbox_esimd.hpp"
#include "comm/split_sum_esimd.hpp"
#include "comm/wire_hop3.hpp"
#include "residual/mhc_esimd.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kM = kPairRows;
constexpr int kCols = 64;  // columns per work-item
static_assert(kCols == split::kCols, "the split sum's operand width");

template <bool WIRE, bool B16, int COLS, bool QUAD>
class PairReduceK;

using mail::exchange;
using mail::exchange_quad;

// ---- the four-card exchange in three launches (mailbox_esimd.hpp: quad_split) ----
// exchange_quad's messages, slots and additions, as launches send / pair / finish over the same (row, chunk) grid. The
// partial is the only copy of an item's own operand and nothing holds the pair's sum between launches, so launch 2
// leaves the partner's hop-1 words in the slot and launch 3 reads them again, forms the pair's sum again (the same two
// operands: the same bits; opaque, so the build's fast floating point cannot regroup it with hop 2's add) and empties
// the slot. The slot layout is the caller's: [parity][rows_cap][n_cap] words per hop. wg: the launch's work-group items.
template <bool B16, int COLS, int LAUNCH>
class QuadSplitK;
// An item's hop-1 operand (B16: bf16(own), as the wire carries it) and the partner's from its hop-1 words.
template <bool B16, int COLS>
inline esimd::simd<float, COLS> hop1_own(esimd::simd<float, COLS> acc) SYCL_ESIMD_FUNCTION {
  if constexpr (B16) {
    const esimd::simd<bf16, COLS> mb = acc;
    return mb;
  } else {
    return acc;
  }
}
template <bool B16, int COLS>
inline esimd::simd<float, COLS> hop1_peer(esimd::simd<uint32_t, B16 ? COLS / 2 : COLS> got) SYCL_ESIMD_FUNCTION {
  if constexpr (B16) return esimd::simd<float, COLS>(mail::unpack_bf16<COLS>(got));
  else return got.template bit_cast_view<float>().read();
}
template <bool B16, int COLS>
void quad_split_send(sycl::queue &q, sycl::nd_range<2> range, int n, const float *part, mail::QuadPeers qp, uint64_t wait_cycles,
                     uint32_t *error, size_t base, int n_cap, size_t hop_words) {
  constexpr int W = B16 ? COLS / 2 : COLS;  // hop 1's words per item
  constexpr uint32_t kNan1 = B16 ? mail::kNanPairWord : mail::kNanWord;
  q.parallel_for<QuadSplitK<B16, COLS, 1>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
    esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);  // (bit_cast_view needs a non-const lvalue)
    uint32_t *to = qp.partner + (base + r) * n_cap + c0;
    if constexpr (B16) mail::mail_send_words<W>(to, mail::pack_bf16<COLS>(esimd::simd<bf16, COLS>(acc)), kPairMailEmpty, kNan1);
    else mail::mail_send_words<W>(to, acc.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, kNan1);
  });
  q.parallel_for<QuadSplitK<B16, COLS, 2>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
    const size_t at = (base + r) * n_cap + c0;
    const esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    const esimd::simd<uint32_t, W> got = mail::mail_wait_words<W>(qp.own + at, kPairMailEmpty, wait_cycles, error, kNan1);
    mail::quad_send2<COLS>(hop1_own<B16, COLS>(acc) + hop1_peer<B16, COLS>(got), qp, at, hop_words, kPairMailEmpty);
  });
}
template <bool B16, int COLS>
sycl::event reduce_quad_split(sycl::queue &q, int rows, int n, const float *part, const WireQuad &quad, uint64_t wait_cycles, uint32_t *error, int rows_cap,
                              int n_cap, size_t wg, int parity, bf16 *out) {
  constexpr int W = B16 ? COLS / 2 : COLS;  // hop 1's words per item
  const mail::QuadPeers qp = mail::quad_peers(quad);
  const size_t hop_words = 2ull * rows_cap * static_cast<size_t>(n_cap), base = static_cast<size_t>(parity) * rows_cap;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument the compiler cannot know (mail::opaque)
  const sycl::nd_range<2> range({static_cast<size_t>(rows), static_cast<size_t>(n / COLS)}, {1, wg});
  quad_split_send<B16, COLS>(q, range, n, part, qp, wait_cycles, error, base, n_cap, hop_words);
  return q.parallel_for<QuadSplitK<B16, COLS, 3>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
    const size_t at = (base + r) * n_cap + c0;
    const esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    const esimd::simd<uint32_t, W> got = mail::mail_drain_words<W>(qp.own + at, kPairMailEmpty);
    const esimd::simd<float, COLS> pair = mail::opaque<COLS>(hop1_own<B16, COLS>(acc) + hop1_peer<B16, COLS>(got), zero);
    const esimd::simd<bf16, COLS> o = mail::quad_take2<COLS>(pair, qp, at, hop_words, kPairMailEmpty, wait_cycles, error);
    o.copy_to(out + static_cast<size_t>(r) * n + c0);
  });
}
// The instance by the item's columns (pair_cols).
sycl::event reduce_quad_split_cols(sycl::queue &q, int rows, int n, const float *part, const WireQuad &quad, uint64_t wait_cycles, uint32_t *error, bool b16,
                                   int cols, int rows_cap, int n_cap, size_t wg, int parity, bf16 *out) {
  if (b16) {
    if (cols == 512) return reduce_quad_split<true, 512>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
    if (cols == 256) return reduce_quad_split<true, 256>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
    if (cols == 128) return reduce_quad_split<true, 128>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
    return reduce_quad_split<true, kCols>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
  }
  if (cols == 256) return reduce_quad_split<false, 256>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
  if (cols == 128) return reduce_quad_split<false, 128>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
  return reduce_quad_split<false, kCols>(q, rows, n, part, quad, wait_cycles, error, rows_cap, n_cap, wg, parity, out);
}

template <bool B16, int COLS>
inline esimd::simd<float, COLS> reduce_tile(esimd::simd<float, COLS> acc, mail::QuadPeers qp, size_t at, size_t hop_words,
                                           uint64_t wait_cycles, uint32_t *error, bool striped, uint32_t zero) SYCL_ESIMD_FUNCTION {
  if constexpr (COLS == mail::kMailMsgWords) {
    if (striped) return mail::striped_sum<B16, true>(acc, qp, at, hop_words, wait_cycles, error, zero);
  }
  return exchange_quad<B16, COLS>(acc, qp, at, hop_words, wait_cycles, error);
}

// One item per work-group (the peer stores want every core); B16 = the bf16
// wire: each card sends bf16(own) and both sum bf16(own) + bf16(peer) in fp32 (an all-reduce of bf16
// partials; half the bytes).
// COLS columns per item by the slot bytes an item sends (pair_cols): 64 columns at 1-2
// rows, 512 B at 3-5, 1 KiB from 6. Every element's sum is the same whatever COLS.
template <bool WIRE, bool B16, int COLS, bool QUAD = false>
sycl::event reduce(sycl::queue &q, int rows, int n, const float *part, PairWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const mail::QuadPeers qp = QUAD ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = pair_hop_words(n);  // (quad) hop 2's slot region after hop 1's
  const bool striped = mail::quad_striped(rows, n);
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  return q.parallel_for<PairReduceK<WIRE, B16, COLS, QUAD>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        // a (row, chunk) grid: the ids come from the launch, not from a division by the run-time chunk count in every item
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;
        esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
        if constexpr (QUAD) {
          const size_t at = pair_slot_at(parity, r, n, c0);
          acc = reduce_tile<B16, COLS>(acc, qp, at, hop_words, wire.wait_cycles, wire.error, striped, zero);
        } else if constexpr (WIRE) {
          const size_t at = pair_slot_at(parity, r, n, c0);
          acc = exchange<B16, COLS>(acc, wire.peer_inbox + at, wire.inbox + at, wire.wait_cycles, wire.error);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * n + c0);
      });
}

// The int8 wire (PairWire::i8). Per kI8Group columns a card rounds its partial to 8-bit codes
// c = rne(p / s) in [-127, 127] with s = bf16(absmax / 127), sends the codes (as c + 127: no word is the empty pattern)
// and the scales (one fp32 word each), and both cards sum c x s (own) + c x s (peer) in fp32. A code times a bf16 scale
// is exact in fp32 (7 + 8 mantissa bits), so both cards add the same two values: the same bits on both. An item's slot
// (COLS words of the fp32 layout) holds its COLS / 4 code words, then its COLS / kI8Group scale words: 72 bytes per 64
// columns against the bf16 wire's 128. COLS by the rows (pair_cols_i8).
constexpr int kI8Group = 32;
template <int COLS>
class PairReduceI8K;
template <int COLS>
sycl::event reduce_i8(sycl::queue &q, int rows, int n, const float *part, PairWire wire, int parity, bf16 *out) {
  constexpr int G = kI8Group, NG = COLS / G, CW = COLS / 4, P = CW < 128 ? CW : 128;
  const int chunks = n / COLS;
  return q.parallel_for<PairReduceI8K<COLS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
    const size_t row_off = static_cast<size_t>(r) * n + c0;
    const size_t at = (static_cast<size_t>(parity) * kM + r) * n + c0;
    // Stream G=32-float strips so PairReduceI8K<1024> holds only packed uint8 codes (16 GRFs each)
    // and scales (2 GRFs each) instead of 64-GRF fp32 acc + 32-GRF bf16 out (~46 GRFs peak, 0 B spill).
    esimd::simd<uint32_t, CW> own_codes, peer_codes;
    esimd::simd<float, NG> own_scales;
#pragma unroll 1
    for (int b = 0; b < NG; ++b) {
      const esimd::simd<float, G> v = esimd::block_load<float, G>(part + row_off + b * G);
      const esimd::simd<float, 8> s8(esimd::hmax<float>(esimd::abs(v)) * (1.f / 127.f));
      const esimd::simd<bf16, 8> sb = s8;
      const esimd::simd<float, 8> sf = sb;
      const float sc = sf[0] > 0.f ? static_cast<float>(sf[0]) : 1.f;  // (an all-zero group: codes 0)
      esimd::simd<float, G> c = esimd::rnde<float, G>(v * (1.f / sc));
      c = esimd::min<float, G>(esimd::max<float, G>(c, esimd::simd<float, G>(-127.f)), esimd::simd<float, G>(127.f));
      esimd::simd<uint8_t, G> cb = esimd::convert<uint8_t>(esimd::convert<int>(c) + 127);
      own_codes.template select<G / 4, 1>(b * (G / 4)) = cb.template bit_cast_view<uint32_t>().read();
      own_scales[b] = sc;
    }
    uint32_t *peer_slot = wire.peer_inbox + at, *slot = wire.inbox + at;
#pragma unroll
    for (int p = 0; p < CW / P; ++p)
      mail::mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(own_codes.template select<P, 1>(p * P)), kPairMailEmpty, mail::kNanWord);
    mail::mail_send<NG>(peer_slot + CW, own_scales.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
#pragma unroll
    for (int p = 0; p < CW / P; ++p)
      peer_codes.template select<P, 1>(p * P) = mail::mail_take<P>(slot + p * P, kPairMailEmpty, wire.wait_cycles, wire.error, mail::kNanWord);
    esimd::simd<uint32_t, NG> sw = mail::mail_take<NG>(slot + CW, kPairMailEmpty, wire.wait_cycles, wire.error, mail::kNanWord);
    const esimd::simd<float, NG> peer_scales = sw.template bit_cast_view<float>().read();
#pragma unroll 1
    for (int b = 0; b < NG; ++b) {
      esimd::simd<uint32_t, G / 4> ow = own_codes.template select<G / 4, 1>(b * (G / 4));
      esimd::simd<uint32_t, G / 4> pw = peer_codes.template select<G / 4, 1>(b * (G / 4));
      const esimd::simd<uint8_t, G> ob = ow.template bit_cast_view<uint8_t>().read();
      const esimd::simd<uint8_t, G> pb = pw.template bit_cast_view<uint8_t>().read();
      const esimd::simd<float, G> oc = esimd::convert<float>(esimd::convert<int>(ob) - 127);
      const esimd::simd<float, G> pc = esimd::convert<float>(esimd::convert<int>(pb) - 127);
      const esimd::simd<bf16, G> o = oc * static_cast<float>(own_scales[b]) + pc * static_cast<float>(peer_scales[b]);
      esimd::block_store<bf16, G>(out + row_off + b * G, o);
    }
  });
}

template <bool WIRE, bool B16, int COLS, bool QUAD>
class PairRowsK;

// B16 (PairRowsWire::bf16): each card sends bf16(own) packed two per word (half the mailbox words) and both
// sum bf16(own) + bf16(peer) in fp32, as the decode's bf16 wire.
// COLS by the slot bytes per item (pair_cols), one item per work-group.
template <bool WIRE, bool B16, int COLS, bool QUAD = false>
sycl::event reduce_rows(sycl::queue &q, int m, int n, const float *part, PairRowsWire wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const size_t wg = COLS == kCols && chunks % 8 == 0 ? 8 : 1;
  const mail::QuadPeers qp = QUAD ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = 2ull * wire.rows_max * static_cast<size_t>(wire.n_max);  // (quad) hop 2's slot region
  const bool striped = mail::quad_striped(m, n) && wire.n_max % (4 * mail::kMailMsgWords) == 0;
  const uint32_t zero = static_cast<uint32_t>(m < 0);
  return q.parallel_for<PairRowsK<WIRE, B16, COLS, QUAD>>(
      sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(chunks)}, {1, wg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
        esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
        if constexpr (QUAD) {
          const size_t at = (static_cast<size_t>(parity) * wire.rows_max + r) * wire.n_max + c0;
          acc = reduce_tile<B16, COLS>(acc, qp, at, hop_words, wire.wait_cycles, wire.error, striped, zero);
        } else if constexpr (WIRE) {
          const size_t at = (static_cast<size_t>(parity) * wire.rows_max + r) * wire.n_max + c0;  // bf16: the fp32 slot, its first half used
          acc = exchange<B16, COLS>(acc, wire.peer_inbox + at, wire.inbox + at, wire.wait_cycles, wire.error);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * n + c0);
      });
}

// ---- split ----
class PairFlagK;
class PairWaitK;
template <bool ADD, bool B16, int W>
class PairSumK;
template <bool ADD, bool B16, int W>
class QuadSumK;  // the four-card owner sum
class QuadWaitK;  // the wait for the other cards' flag lines
constexpr int kSumCols = 256;  // the split sum's columns per item
using split::kPeerLd;
class PairSendBf16K;
class QuadSendBf16K;

// One word of the peer's flag line = seq, after this queue's earlier copies (in order).
sycl::event flag_store(sycl::queue &q, uint32_t *peer_line, uint32_t seq) {
  return q.parallel_for<PairFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 4>(peer_line, esimd::simd<uint32_t, 4>(seq), mail::kUc);
  });
}
// One work-item spins until this card's flag line holds seq (bounded: error + give up), so the
// kernels after it on the in-order queue see the peer's copy (one item polls the line, not every
// item of the sum kernel). span (diagnostic): null, or [entry, exit] rdtsc of this wait.
sycl::event flag_wait(sycl::queue &q, const uint32_t *line, uint32_t seq, uint64_t wait_cycles, uint32_t *error, uint64_t *span = nullptr) {
  return q.parallel_for<PairWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 4> v = esimd::block_load<uint32_t, 4>(line, mail::kUc);
    const uint64_t t0 = esimd::rdtsc();
    while (v[0] != seq) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      v = esimd::block_load<uint32_t, 4>(line, mail::kUc);
      if (v[0] != seq && esimd::rdtsc() - t0 > wait_cycles) {
        error[0] = 1u;
        break;
      }
    }
    if (span) {
      esimd::simd<uint64_t, 2> s;
      s[0] = t0;
      s[1] = esimd::rdtsc();
      s.copy_to(span);
    }
  });
}

// Four cards: spin until every other card's flag line (base + 4 s, s != card) holds seq, one line after the
// other (bounded: error + give up); span: [entry, exit] of the whole wait.
sycl::event flag_wait_others(sycl::queue &q, const uint32_t *base, int card, int cards, uint32_t seq, uint64_t wait_cycles, uint32_t *error,
                             uint64_t *span = nullptr) {
  return q.parallel_for<QuadWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint64_t t0 = split::wait_flag_lines(base, card, cards, seq, wait_cycles, error);
    if (span) split::write_span(span, t0);
  });
}

class StampK;
}  // namespace

sycl::event stamp(sycl::queue &q, uint64_t *at) {
  return q.parallel_for<StampK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint64_t, 1> v(esimd::rdtsc());
    v.copy_to(at);
  });
}

class StampRateK;
sycl::event stamp_rate(sycl::queue &q, uint64_t *at, uint64_t ticks) {
  return q.parallel_for<StampRateK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const uint64_t t0 = esimd::rdtsc();
    uint64_t t1 = t0;
    while (t1 - t0 < ticks) t1 = esimd::rdtsc();
    esimd::simd<uint64_t, 2> v;
    v[0] = t0;
    v[1] = t1;
    v.copy_to(at);
  });
}

namespace {
// The most rows of a two-card split sum of up to rows_max rows that `card` owns. The halves hold the larger half on
// either card (an odd call's last row is card 1's), as these buffers always did.
int pair_owner_rows_max(int rows_max, int card, const rt::PairRows &rows) { return rows.even() ? (rows_max + 1) / 2 : rows.most(card, rows_max); }
}  // namespace

size_t pair_split_recv_elems(int rows_max, int n_max, int cards, int card, const rt::PairRows &rows) {
  if (cards <= 2) return static_cast<size_t>(pair_owner_rows_max(rows_max, card, rows)) * n_max;
  return static_cast<size_t>(cards) * ((rows_max + cards - 1) / cards) * n_max;  // a slot per source card
}
size_t pair_split_stage_elems(int rows_max, int n_max, int cards, int card, const rt::PairRows &rows) {
  if (cards <= 2) return static_cast<size_t>(pair_owner_rows_max(rows_max, 1 - card, rows)) * n_max;  // the peer's rows
  return static_cast<size_t>(rows_max) * n_max;  // (four: rows in place)
}

class PairSeqTabK;
sycl::event pair_split_seq_tab_init(sycl::queue &q, uint32_t *tab) {
  return q.parallel_for<PairSeqTabK>(sycl::range<1>(kPairSplitSeqs * 4), [=](sycl::id<1> i) { tab[i[0]] = static_cast<uint32_t>(i[0] / 4); });
}

RowRange pair_split_owner_rows(const PairSplit &sp, int card, int m) {
  if (sp.cards == kWireCardsMax) return {m * card / kWireCardsMax, m * (card + 1) / kWireCardsMax};
  const util::CardSpan own = sp.rows.of(card, m);
  return {own.start, own.end()};
}
void pair_split_owner_rows(int card, int m, int *lo, int *hi, int cards) {
  if (cards <= 2) {
    *lo = card == 0 ? 0 : m / 2;
    *hi = card == 0 ? m / 2 : m;
    return;
  }
  *lo = m * card / cards;
  *hi = m * (card + 1) / cards;
}

namespace {
void check_split(int m, int n, const PairSplit &sp) {
  if (m < 1 || n % kCols) throw std::invalid_argument("pair_split_rows: shape");
  if (sp.cards == kWireCardsMax) {
    bool named = sp.card >= 0 && sp.card < kWireCardsMax;
    for (int c = 0; c < kWireCardsMax; ++c) named = named && sp.recv_of[c] && sp.flags_of[c];
    if (!named || !sp.recv || !sp.flags || !sp.error || n > sp.n_max || m > sp.rows_max || (sp.bf16 && (!sp.stage || n % kSumCols)))
      throw std::invalid_argument("pair_split_rows: four-card split buffers (every card's recv and flags, this card's index)");
    if (!sp.rows.even()) throw std::invalid_argument("pair_split_rows: four cards own equal quarters of the rows (PairSplit::rows is the two-card split)");
    return;
  }
  if (sp.cards != 2) throw std::invalid_argument("pair_split_rows: two or four cards");
  if (!sp.recv || !sp.flags || !sp.peer_flags || !sp.peer_recv || !sp.error || n > sp.n_max || m > sp.rows_max || (sp.bf16 && (!sp.stage || n % kSumCols)))
    throw std::invalid_argument("pair_split_rows: split buffers");
}
// rows [lo, hi) of part as bf16 into the same rows of st (the bf16 wire's stage; n % 256 == 0)
sycl::event to_bf16(sycl::queue &q, const float *part, bf16 *st, int lo, int hi, int n) {
  const size_t items = static_cast<size_t>(hi - lo) * n / (4 * kCols);
  const float *src = part + static_cast<size_t>(lo) * n;
  bf16 *dst = st + static_cast<size_t>(lo) * n;
  return q.parallel_for<QuadSendBf16K>(sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t base = it.get_global_id(0) * (4 * kCols);
    esimd::simd<float, kCols> v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = esimd::block_load<float, kCols>(src + base + p * kCols);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const esimd::simd<bf16, kCols> w = v[p];
      w.copy_to(dst + base + p * kCols);
    }
  });
}
// a source card's slot in a four-card recv
size_t quad_slot(const PairSplit &sp, int src) { return static_cast<size_t>(src) * ((sp.rows_max + sp.cards - 1) / sp.cards) * sp.n_max; }

// A host flag can arrive before a copy into peer VRAM. Read back on the copy queue before publishing the flag.
void split_flush(sycl::queue &q, const PairSplit &sp, const void *dst, size_t bytes = sizeof(uint32_t)) {
  if (!sp.flush_scratch || !dst || bytes == 0) return;
  static const bool on = util::env_unless_zero("XEN_SPLIT_FLUSH");
  if (on) q.memcpy(sp.flush_scratch, dst, std::min(bytes, sizeof(*sp.flush_scratch)));
}
// The flag after a copy: on the side queue a 16-byte copy of the table's line (the copy engine, in
// order after the data's copy); on the compute queue the store kernel.
// after (side only): an event of another queue the copy follows.
sycl::event flag_after(sycl::queue &q, uint32_t *peer_line, uint32_t seq, bool side, const uint32_t *tab, const sycl::event *after = nullptr) {
  if (!side) return flag_store(q, peer_line, seq);
  return after ? q.memcpy(peer_line, tab + static_cast<size_t>(seq) * 4, 16, *after) : q.memcpy(peer_line, tab + static_cast<size_t>(seq) * 4, 16);
}

}  // namespace

sycl::event pair_split_send(sycl::queue &q, sycl::queue *side, int card, int m, int n, const float *part, const PairSplit &sp, uint32_t seq) {
  check_split(m, n, sp);
  if (seq == 0 || seq >= kPairSplitSeqs || (side && !sp.seq_tab)) throw std::invalid_argument("pair_split_send: seq / its table");
  if (sp.cards == kWireCardsMax) {  // every other card's rows into its recv slot `card`, then its flag line
    if (card != sp.card) throw std::invalid_argument("pair_split_send: the card is not the split's");
    const RowRange own = pair_split_owner_rows(sp, card, m);
    sycl::queue &cq = side ? *side : q;
    if (sp.bf16) {  // the other cards' rows as bf16 into the stage (same rows)
      if (own.lo > 0) to_bf16(q, part, sp.stage, 0, own.lo, n);
      if (own.hi < m) to_bf16(q, part, sp.stage, own.hi, m, n);
    }
    // The copies follow everything on q so far through the first copy's own wait list, not through a
    // barrier on the side queue: behind such a barrier q's next kernel does not start until the side queue has finished
    // its earlier copies, whatever they are, so a send submitted while the previous lane's copies are on the link
    // would stall the compute queue for their rest.
    sycl::event after;
    bool after_open = side != nullptr;
    if (side) after = q.ext_oneapi_submit_barrier();
    sycl::event e;
    // card + 1, + 2, + 3 (pair_split_send_order): no card is every sender's last
    for (int k = 1; k < sp.cards; ++k) {
      const int d = pair_split_send_order(card, k, sp.cards);
      const RowRange theirs = pair_split_owner_rows(sp, d, m);
      const int r0 = theirs.lo, r1 = theirs.hi;
      if (r1 > r0) {
        const void *src = sp.bf16 ? static_cast<const void *>(sp.stage + static_cast<size_t>(r0) * n) : static_cast<const void *>(part + static_cast<size_t>(r0) * n);
        void *dst = sp.bf16 ? static_cast<void *>(reinterpret_cast<bf16 *>(sp.recv_of[d]) + quad_slot(sp, card)) : static_cast<void *>(sp.recv_of[d] + quad_slot(sp, card));
        const size_t bytes = static_cast<size_t>(r1 - r0) * n * (sp.bf16 ? 2 : 4);
        e = after_open ? cq.memcpy(dst, src, bytes, after) : cq.memcpy(dst, src, bytes);
        split_flush(cq, sp, dst);
        after_open = false;
      }
      flag_after(cq, sp.flags_of[d] + kPairSplitRecvWord + 4 * card, seq, side != nullptr, sp.seq_tab, after_open ? &after : nullptr);
      after_open = false;
    }
    return e;
  }
  const RowRange peer = pair_split_owner_rows(sp, 1 - card, m);
  const int lo = peer.lo, hi = peer.hi;
  sycl::queue &cq = side ? *side : q;
  sycl::event e;
  if (side && !(sp.bf16 && hi > lo)) side->ext_oneapi_submit_barrier({q.ext_oneapi_submit_barrier()});  // after everything on q so far
  if (sp.bf16 && hi > lo) {  // the peer's rows as bf16 into the stage first (on q, after their producer), then half the bytes
    const size_t items = static_cast<size_t>(hi - lo) * n / (4 * kCols);  // 256 columns per item (n % 256 == 0: check_split)
    const float *src = part + static_cast<size_t>(lo) * n;
    bf16 *st = sp.stage;
    const sycl::event cv = q.parallel_for<PairSendBf16K>(sycl::nd_range<1>(items, items % 16 == 0 ? 16 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t base = it.get_global_id(0) * (4 * kCols);
      esimd::simd<float, kCols> v[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) v[p] = esimd::block_load<float, kCols>(src + base + p * kCols);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<bf16, kCols> w = v[p];
        w.copy_to(st + base + p * kCols);
      }
    });
    if (side) side->ext_oneapi_submit_barrier({cv});
  }
  if (hi > lo) {
    if (sp.bf16)
      e = cq.memcpy(sp.peer_recv, sp.stage, static_cast<size_t>(hi - lo) * n * 2);
    else
      e = cq.memcpy(sp.peer_recv, part + static_cast<size_t>(lo) * n, static_cast<size_t>(hi - lo) * n * 4);
    split_flush(cq, sp, sp.peer_recv);
  }
  flag_after(cq, sp.peer_flags + kPairSplitRecvWord, seq, side != nullptr, sp.seq_tab);
  return e;
}

namespace {
// Card sp.card's operands of the four-card owner sum (no checks: the callers make them).
QuadOwnerSum owner_sum_of(int m, int n, const float *part, bf16 *out, const PairSplit &sp, uint32_t seq, const PairSplitAdd *add) {
  const RowRange own = pair_split_owner_rows(sp, sp.card, m);
  const int r0 = own.lo, r1 = own.hi;
  QuadOwnerSum os;
  const size_t at = static_cast<size_t>(r0) * n;
  os.own = part + at;
  for (int s = 0; s < sp.cards; ++s)  // (bf16 wire: bf16 slots at the same element offsets, as the sender writes them)
    os.slot[s] = sp.bf16 ? reinterpret_cast<const float *>(reinterpret_cast<const bf16 *>(sp.recv) + quad_slot(sp, s)) : sp.recv + quad_slot(sp, s);
  os.recv_flags = sp.flags + kPairSplitRecvWord;
  if (add) os.add_p = add->p + at, os.add_scale = add->scale + r0;
  os.out = out + at;
  os.card = sp.card, os.rows = r1 - r0, os.n = n;
  os.seq = seq;
  os.bf16 = sp.bf16;
  os.wait_cycles = sp.wait_cycles;
  os.error = sp.error;
  os.wait_span = sp.wait_span;
  return os;
}

// pair_split_finish for four cards (PairSplit::cards 4).
PairSplitEvents quad_split_finish(sycl::queue *const q[], sycl::queue *const side[], int m, int n, const float *const part[], bf16 *const out[],
                                  const PairSplit sp[], uint32_t seq, const PairSplitAdd *add, SplitRows rows) {
  constexpr int C = kWireCardsMax;
  for (int c = 0; c < C; ++c) {
    check_split(m, n, sp[c]);
    if (sp[c].cards != C || sp[c].card != c) throw std::invalid_argument("pair_split_finish: four cards in order");
    if (seq == 0 || seq >= kPairSplitSeqs || (side && side[c] && !sp[c].seq_tab)) throw std::invalid_argument("pair_split_finish: seq / its table");
  }
  PairSplitEvents ev;
  for (int c = 0; c < C; ++c) {
    const RowRange own_rows = pair_split_owner_rows(sp[c], c, m);
    const int r0 = own_rows.lo, rn = own_rows.rows();
    ev.recv[c] = flag_wait_others(*q[c], sp[c].flags + kPairSplitRecvWord, c, C, seq, sp[c].wait_cycles, sp[c].error, sp[c].wait_span);
    sycl::queue &cq = side && side[c] ? *side[c] : *q[c];
    if (rn > 0) {
      const QuadOwnerSum os = owner_sum_of(m, n, part[c], out[c], sp[c], seq, add ? &add[c] : nullptr);
      const float *a = os.own;
      const float *b0 = os.slot[0], *b1 = os.slot[1], *b2 = os.slot[2], *b3 = os.slot[3];
      bf16 *o = os.out;
      const float *ap = os.add_p, *as = os.add_scale;
      const int own = c;
      const uint32_t opaque0 = static_cast<uint32_t>(m < 0);  // 0 (m >= 1): a kernel argument, unknown to the compiler
      // (p0 + p1) + (p2 + p3) per element, the four-card mailbox's order (bf16 wire: each p bf16, the sums fp32)
      auto body = [&](auto ADD, auto B16, auto WIDE) {
        constexpr bool kAdd = decltype(ADD)::value, kB16 = decltype(B16)::value;
        constexpr int kW = decltype(WIDE)::value ? kSumCols : kCols, kP = kW / kCols;
        const int wch = n / kW;
        const size_t items = static_cast<size_t>(rn) * wch;
        const size_t wg = items % 16 == 0 ? 16 : 1;
        ev.sum[c] = q[c]->parallel_for<QuadSumK<kAdd, kB16, kW>>(sycl::nd_range<1>(items, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t id = it.get_global_id(0);
          const int r = static_cast<int>(id / wch);
          const size_t base = static_cast<size_t>(r) * n + (id % wch) * kW;
          const float *const b[kWireCardsMax] = {b0, b1, b2, b3};
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const size_t off = base + p * kCols;
            const esimd::simd<bf16, kCols> v = split::owner_value<kAdd, kB16>(own, a, b, ap, kAdd ? as[r] : 0.f, off, opaque0);
            v.copy_to(o + off);
          }
        });
      };
      auto run = [&](auto ADD, auto B16) {
        if (n % kSumCols == 0) body(ADD, B16, std::true_type{});
        else body(ADD, B16, std::false_type{});
      };
      if (add) {
        sp[c].bf16 ? run(std::true_type{}, std::true_type{}) : run(std::true_type{}, std::false_type{});
      } else {
        sp[c].bf16 ? run(std::false_type{}, std::true_type{}) : run(std::false_type{}, std::false_type{});
      }
      if (rows == SplitRows::owner) continue;  // the sum stays with its owner
      if (&cq != q[c]) cq.ext_oneapi_submit_barrier({ev.sum[c]});
      for (int k = 1; k < C; ++k) {  // (rotated as the sends)
        const int d = pair_split_send_order(c, k, C);
        ev.back[c] = cq.memcpy(out[d] + static_cast<size_t>(r0) * n, o, static_cast<size_t>(rn) * n * 2);
        split_flush(cq, sp[c], out[d] + static_cast<size_t>(r0) * n);
      }
    } else if (rows == SplitRows::owner) {
      continue;
    } else if (&cq != q[c]) {
      cq.ext_oneapi_submit_barrier({q[c]->ext_oneapi_submit_barrier()});
    }
    for (int k = 1; k < C; ++k) flag_after(cq, sp[c].flags_of[pair_split_send_order(c, k, C)] + kPairSplitOutWord + 4 * c, seq, &cq != q[c], sp[c].seq_tab);
  }
  if (rows == SplitRows::all)
    for (int c = 0; c < C; ++c) ev.done[c] = pair_split_wait(*q[c], sp[c], seq);
  return ev;
}
}  // namespace

QuadOwnerSum pair_split_owner_sum(int m, int n, const float *part, bf16 *out, const PairSplit &sp, uint32_t seq, const PairSplitAdd *add) {
  check_split(m, n, sp);
  if (sp.cards != kWireCardsMax) throw std::invalid_argument("pair_split_owner_sum: four cards");
  if (seq == 0 || seq >= kPairSplitSeqs) throw std::invalid_argument("pair_split_owner_sum: seq");
  if (!part || !out || !sp.recv || !sp.flags || !sp.error || (add && (!add->p || !add->scale)))
    throw std::invalid_argument("pair_split_owner_sum: the partial, out, recv, flags, error word and the add term's buffers");
  if (reinterpret_cast<uintptr_t>(sp.flags + kPairSplitRecvWord) % 64)  // a consumer polls the four lines in one load
    throw std::invalid_argument("pair_split_owner_sum: the recv flag lines must start a 64-byte line");
  return owner_sum_of(m, n, part, out, sp, seq, add);
}

PairSplitEvents pair_split_finish(sycl::queue *const q[2], sycl::queue *const side[2], int m, int n, const float *const part[2], bf16 *const out[2], const PairSplit sp[2],
                                  uint32_t seq, const PairSplitAdd *add, SplitRows rows) {
  if (sp[0].cards == kWireCardsMax) return quad_split_finish(q, side, m, n, part, out, sp, seq, add, rows);
  for (int c = 0; c < 2; ++c) {
    check_split(m, n, sp[c]);
    if (seq == 0 || seq >= kPairSplitSeqs || (side && side[c] && !sp[c].seq_tab)) throw std::invalid_argument("pair_split_finish: seq / its table");
  }
  if (sp[0].rows != sp[1].rows) throw std::invalid_argument("pair_split_finish: the two cards' splits divide the rows differently (PairSplit::rows)");
  PairSplitEvents ev;
  // each card waits for the peer's rows, finishes its own (bf16(own + peer), then + add), copies them
  // into the peer's out and flags that
  for (int c = 0; c < 2; ++c) {
    const RowRange own_rows = pair_split_owner_rows(sp[c], c, m);
    const int r0 = own_rows.lo, rn = own_rows.rows();
    ev.recv[c] = flag_wait(*q[c], sp[c].flags + kPairSplitRecvWord, seq, sp[c].wait_cycles, sp[c].error, sp[c].wait_span);
    sycl::queue &cq = side && side[c] ? *side[c] : *q[c];
    if (rn > 0) {
      const float *a = part[c] + static_cast<size_t>(r0) * n, *b = sp[c].recv;
      bf16 *o = out[c] + static_cast<size_t>(r0) * n;
      const float *ap = add ? add[c].p + static_cast<size_t>(r0) * n : nullptr;
      const float *as = add ? add[c].scale + r0 : nullptr;
      // 256 columns per item in work-groups of 16, the peer's copy read past L1 only (it is
      // ordered after the flag wait's kernel boundary; the consumers read the peer-copied out rows through L2 too).
      auto body = [&](auto ADD, auto B16, auto WIDE) {
        constexpr bool kAdd = decltype(ADD)::value, kB16 = decltype(B16)::value;
        constexpr int kW = decltype(WIDE)::value ? kSumCols : kCols, kP = kW / kCols;
        const int wch = n / kW;
        const size_t items = static_cast<size_t>(rn) * wch;
        const size_t wg = items % 16 == 0 ? 16 : 1;
        ev.sum[c] = q[c]->parallel_for<PairSumK<kAdd, kB16, kW>>(sycl::nd_range<1>(items, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t id = it.get_global_id(0);
          const int r = static_cast<int>(id / wch);
          const size_t base = static_cast<size_t>(r) * n + (id % wch) * kW;
          esimd::simd<float, kCols> acc[kP];
#pragma unroll
          for (int p = 0; p < kP; ++p) acc[p] = esimd::block_load<float, kCols>(a + base + p * kCols);
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const size_t off = base + p * kCols;
            if constexpr (kB16) {  // bf16(own) + bf16(peer) in fp32, as the decode's bf16 wire (both rows' halves alike)
              const esimd::simd<bf16, kCols> mine = acc[p];
              const esimd::simd<uint32_t, kCols / 2> got = esimd::block_load<uint32_t, kCols / 2>(reinterpret_cast<const uint32_t *>(b) + off / 2, kPeerLd);
              acc[p] = esimd::simd<float, kCols>(mine) + esimd::simd<float, kCols>(mail::unpack_bf16<kCols>(got));
            } else {
              acc[p] = acc[p] + esimd::block_load<float, kCols>(b + off, kPeerLd);
            }
            if constexpr (kAdd) {
              const esimd::simd<float, kCols> pv = esimd::block_load<float, kCols>(ap + off);
              acc[p] = pv * as[r] + acc[p];
            }
          }
#pragma unroll
          for (int p = 0; p < kP; ++p) {
            const esimd::simd<bf16, kCols> v = acc[p];
            v.copy_to(o + base + p * kCols);
          }
        });
      };
      auto run = [&](auto ADD, auto B16) {
        if (n % kSumCols == 0) body(ADD, B16, std::true_type{});
        else body(ADD, B16, std::false_type{});
      };
      if (add) {
        sp[c].bf16 ? run(std::true_type{}, std::true_type{}) : run(std::true_type{}, std::false_type{});
      } else {
        sp[c].bf16 ? run(std::false_type{}, std::true_type{}) : run(std::false_type{}, std::false_type{});
      }
      if (rows == SplitRows::owner) continue;  // the sum stays with its owner
      if (&cq != q[c]) cq.ext_oneapi_submit_barrier({ev.sum[c]});
      ev.back[c] = cq.memcpy(out[1 - c] + static_cast<size_t>(r0) * n, o, static_cast<size_t>(rn) * n * 2);
      split_flush(cq, sp[c], out[1 - c] + static_cast<size_t>(r0) * n);
    } else if (rows == SplitRows::owner) {
      continue;
    } else if (&cq != q[c]) {
      cq.ext_oneapi_submit_barrier({q[c]->ext_oneapi_submit_barrier()});
    }
    flag_after(cq, sp[c].peer_flags + kPairSplitOutWord, seq, &cq != q[c], sp[c].seq_tab);
  }
  // the consumers of out wait for the peer's rows (or later: pair_split_wait)
  if (rows == SplitRows::all)
    for (int c = 0; c < 2; ++c) ev.done[c] = pair_split_wait(*q[c], sp[c], seq);
  return ev;
}

sycl::event pair_split_share(sycl::queue &q, sycl::queue *side, int card, int m, std::span<const SplitShare> sets, const PairSplit &sp, uint32_t seq,
                             const sycl::event *after, int tail) {
  const bool quad = sp.cards == kWireCardsMax;
  if (sp.cards != 2 && !quad) throw std::invalid_argument("pair_split_share: two or four cards");
  if (card < 0 || card >= sp.cards || (quad && card != sp.card)) throw std::invalid_argument("pair_split_share: the card is not the split's");
  if (m < 1 || m > sp.rows_max || sets.empty()) throw std::invalid_argument("pair_split_share: rows / buffer sets");
  if (seq == 0 || seq >= kPairSplitSeqs || (side && !sp.seq_tab)) throw std::invalid_argument("pair_split_share: seq / its table");
  for (const SplitShare &set : sets) {
    bool named = set.bufs != nullptr && set.row_bytes > 0;
    for (int c = 0; named && c < sp.cards; ++c) named = set.bufs[c] != nullptr;
    if (!named) throw std::invalid_argument("pair_split_share: every card's buffer and the row size");
  }
  const RowRange own = pair_split_owner_rows(sp, card, m);
  const int hi = own.hi, lo = tail > 0 ? std::max(own.lo, hi - tail) : own.lo;
  sycl::queue &cq = side ? *side : q;
  // (the first copy's wait list, not a barrier on the side queue: see pair_split_send)
  sycl::event dep;
  bool dep_open = side != nullptr;
  if (side) dep = after ? *after : q.ext_oneapi_submit_barrier();
  sycl::event last;
  for (int k = 1; k < sp.cards; ++k) {
    const int d = pair_split_send_order(card, k, sp.cards);
    const void *sent = nullptr;
    size_t sent_bytes = 0;
    for (const SplitShare &set : sets) {
      if (hi <= lo) break;
      const size_t at = static_cast<size_t>(lo) * set.row_bytes, bytes = static_cast<size_t>(hi - lo) * set.row_bytes;
      const std::byte *src = static_cast<const std::byte *>(set.bufs[card]) + at;
      std::byte *dst = static_cast<std::byte *>(set.bufs[d]) + at;
      last = dep_open ? cq.memcpy(dst, src, bytes, dep) : cq.memcpy(dst, src, bytes);
      sent = dst;
      sent_bytes = bytes;
      dep_open = false;
    }
    split_flush(cq, sp, sent, sent_bytes);
    uint32_t *line = quad ? sp.flags_of[d] + kPairSplitOutWord + 4 * card : sp.peer_flags + kPairSplitOutWord;
    if (!line) throw std::invalid_argument("pair_split_share: the destination card's flag line");
    last = flag_after(cq, line, seq, side != nullptr, sp.seq_tab, dep_open ? &dep : nullptr);
    dep_open = false;
  }
  return last;
}

sycl::event pair_split_wait(sycl::queue &q, const PairSplit &sp, uint32_t seq) {
  if (seq == 0 || seq >= kPairSplitSeqs || !sp.flags || !sp.error) throw std::invalid_argument("pair_split_wait: seq / flags");
  if (sp.cards == kWireCardsMax)  // every other card's rows
    return flag_wait_others(q, sp.flags + kPairSplitOutWord, sp.card, sp.cards, seq, sp.wait_cycles, sp.error, sp.wait_span ? sp.wait_span + 2 : nullptr);
  return flag_wait(q, sp.flags + kPairSplitOutWord, seq, sp.wait_cycles, sp.error, sp.wait_span ? sp.wait_span + 2 : nullptr);
}

PairSplitEvents pair_split_rows(sycl::queue *const q[2], int m, int n, const float *const part[2], bf16 *const out[2], const PairSplit sp[2], uint32_t seq,
                                const PairSplitAdd *add, sycl::queue *const side[2]) {
  const int C = sp[0].cards == kWireCardsMax ? kWireCardsMax : 2;
  sycl::event copy[kWireCardsMax];
  for (int c = 0; c < C; ++c) copy[c] = pair_split_send(*q[c], side ? side[c] : nullptr, c, m, n, part[c], sp[c], seq);
  PairSplitEvents ev = pair_split_finish(q, side, m, n, part, out, sp, seq, add);
  for (int c = 0; c < C; ++c) ev.copy[c] = copy[c];
  return ev;
}

namespace {

}  // namespace

size_t pair_rows_wire_words(int rows_max, int n_max, int cards) { return 2ull * rows_max * static_cast<size_t>(n_max) * wire_hops(cards); }
sycl::event pair_rows_wire_init(sycl::queue &q, int rows_max, int n_max, uint32_t *inbox, int cards) {
  return q.fill(inbox, kPairMailEmpty, pair_rows_wire_words(rows_max, n_max, cards));
}

namespace {
bool try_reduce_quad_ce(sycl::queue &q, int rows, int n, const float *part, const WireQuad &quad, uint64_t wait_cycles,
                        uint32_t *error, bool b16, int rows_cap, int n_cap, int parity, bf16 *out, sycl::event *ev_out,
                        int live_tokens = 0, int token_width = 0, const hop3::MhcPostPreArgs *mhc = nullptr,
                        const bf16 *fn_vnni = nullptr);

// The wire's instance by its slot columns (pair_cols): the two-card or the four-card exchange.
template <bool QUAD>
sycl::event reduce_rows_wire(sycl::queue &q, int m, int n, const float *part, const PairRowsWire &w, int p, bf16 *out) {
  const bool b16 = w.bf16;
  const int cols = QUAD ? mail::quad_cols(m, n, b16) : pair_cols(m, n, b16);
  const bool split = QUAD && mail::quad_split(m, static_cast<size_t>(m) * (n / cols));
  if (QUAD && (m >= hop3::kQuadCeMinRows || split)) {
    sycl::event ce_ev;
    if (try_reduce_quad_ce(q, m, n, part, w.quad, w.wait_cycles, w.error, b16, w.rows_max, w.n_max, p, out, &ce_ev))
      return ce_ev;
  }
  if (split) {  // reduce_rows' launch shape and slots
    hop3::ce_clean_dirty_inbox(q, w.quad, pair_rows_wire_words(w.rows_max, w.n_max, w.quad.cards), w.wait_cycles,
                               w.error);
    return reduce_quad_split_cols(q, m, n, part, w.quad, w.wait_cycles, w.error, b16, cols, w.rows_max, w.n_max,
                                  static_cast<size_t>(cols == kCols && (n / cols) % 8 == 0 ? 8 : 1), p, out);
  }
  if constexpr (QUAD)
    hop3::ce_clean_dirty_inbox(q, w.quad, pair_rows_wire_words(w.rows_max, w.n_max, w.quad.cards), w.wait_cycles,
                               w.error);
  if (b16) {
    if (cols == 512) return reduce_rows<true, true, 512, QUAD>(q, m, n, part, w, p, out);
    if (cols == 256) return reduce_rows<true, true, 256, QUAD>(q, m, n, part, w, p, out);
    if (cols == 128) return reduce_rows<true, true, 128, QUAD>(q, m, n, part, w, p, out);
    return reduce_rows<true, true, kCols, QUAD>(q, m, n, part, w, p, out);
  }
  if (cols == 256) return reduce_rows<true, false, 256, QUAD>(q, m, n, part, w, p, out);
  if (cols == 128) return reduce_rows<true, false, 128, QUAD>(q, m, n, part, w, p, out);
  return reduce_rows<true, false, kCols, QUAD>(q, m, n, part, w, p, out);
}
template <bool QUAD>
sycl::event reduce_wire(sycl::queue &q, int rows, int n, const float *part, const PairWire &w, int p, bf16 *out) {
  const bool b16 = w.bf16;
  const int cols = QUAD ? mail::quad_cols(rows, n, b16) : pair_cols(rows, n, b16);
  const bool split = QUAD && mail::quad_split(rows, static_cast<size_t>(rows) * (n / cols));
  if (QUAD && (rows >= hop3::kQuadCeMinRows || split) && !pair_sum_in_mixer(4, n, sum_wire(&w))) {
    sycl::event ce_ev;
    if (try_reduce_quad_ce(q, rows, n, part, w.quad, w.wait_cycles, w.error, b16, kM, n, p, out, &ce_ev)) return ce_ev;
  }
  if (split) {  // reduce's launch shape and slots
    hop3::ce_clean_dirty_inbox(q, w.quad, pair_wire_words(n, w.quad.cards), w.wait_cycles, w.error);
    return reduce_quad_split_cols(q, rows, n, part, w.quad, w.wait_cycles, w.error, b16, cols, kM, n, 1, p, out);
  }
  if constexpr (QUAD)
    hop3::ce_clean_dirty_inbox(q, w.quad, pair_wire_words(n, w.quad.cards), w.wait_cycles, w.error);
  if (b16) {
    if (cols == 512) return reduce<true, true, 512, QUAD>(q, rows, n, part, w, p, out);
    if (cols == 256) return reduce<true, true, 256, QUAD>(q, rows, n, part, w, p, out);
    if (cols == 128) return reduce<true, true, 128, QUAD>(q, rows, n, part, w, p, out);
    return reduce<true, true, kCols, QUAD>(q, rows, n, part, w, p, out);
  }
  if (cols == 256) return reduce<true, false, 256, QUAD>(q, rows, n, part, w, p, out);
  if (cols == 128) return reduce<true, false, 128, QUAD>(q, rows, n, part, w, p, out);
  return reduce<true, false, kCols, QUAD>(q, rows, n, part, w, p, out);
}
// A four-card wire names this card and all four inboxes.
void check_quad(const WireQuad &qd, const char *who) {
  if (!qd.complete())
    throw std::invalid_argument(std::string(who) + ": a four-card wire needs its card in 0..3 (got " + std::to_string(qd.card) + ") and every card's inbox");
}
}  // namespace

sycl::event pair_reduce_rows(sycl::queue &q, int m, int n, const float *part, const PairRowsWire *wire, int parity, bf16 *out) {
  if (m < 1 || n % kCols || (wire && (m > wire->rows_max || n > wire->n_max))) throw std::invalid_argument("pair_reduce_rows: shape");
  if (!wire) return reduce_rows<false, false, kCols>(q, m, n, part, PairRowsWire{}, 0, out);
  const int p = parity & 1;
  if (wire->quad.on()) {
    check_quad(wire->quad, "pair_reduce_rows");
    if (wire->split) throw std::invalid_argument("pair_reduce_rows: the split form is two-card only");
    return reduce_rows_wire<true>(q, m, n, part, *wire, p, out);
  }
  return reduce_rows_wire<false>(q, m, n, part, *wire, p, out);
}

size_t pair_wire_words(int n_max, int cards) { return 2ull * kM * static_cast<size_t>(n_max) * wire_hops(cards); }
sycl::event pair_wire_init(sycl::queue &q, int n_max, uint32_t *inbox, int cards) { return q.fill(inbox, kPairMailEmpty, pair_wire_words(n_max, cards)); }

int pair_cols_i8(int rows, int n) {
  int cols = rows <= 3 ? kCols : rows <= 5 ? 256 : rows < 20 ? 512 : 1024;
  while (cols > kCols && n % cols) cols /= 2;
  return cols;
}

// ---- a decode step's rows by owner (wire.hpp) -------------------------------------------------------------------------
namespace {
template <int COLS>
class OwnerSumK;
template <int WORDS>
class OwnerShareK;

// The owner sum as pair_reduce's launch: one item per (row, COLS columns), one item per work-group (the peer stores
// want every core, as the two-card sum's).
constexpr int kOwnerSumCols = 128;
template <int COLS>
sycl::event owner_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  const int chunks = n / COLS;
  const mail::OwnerBoxes boxes = mail::owner_boxes(wire.owner);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0 (rows >= 4): a kernel argument, unknown to the compiler
  return q.parallel_for<OwnerSumK<COLS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
    esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + static_cast<size_t>(r) * n + c0);
    if (!mail::owner_sum<COLS>(acc, boxes, r, rows, n, c0, parity, kPairMailEmpty, wait_cycles, error, zero)) return;
    const esimd::simd<bf16, COLS> o = acc;
    o.copy_to(out + static_cast<size_t>(r) * n + c0);
  });
}

// Shared rows: one item per (row, WORDS 32-bit words of it = 2 WORDS bf16 values), one item per work-group. The owner's
// items store into the three other cards' slots, the others' items take their slot into the buffer.
// The buffer is read and written as bf16 and packed for the mailbox: the same launch on uint32 loads of the buffer
// crashes the device compiler at 128 words per item (ocloc segfault, oneAPI 2026.2).
template <int WORDS>
sycl::event share_rows(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share, int parity) {
  constexpr int kVals = 2 * WORDS;
  const int row_words = n / 2, chunks = row_words / WORDS;
  const mail::OwnerBoxes boxes = mail::owner_boxes(share.mail);
  const uint64_t wait_cycles = share.wait_cycles;
  uint32_t *error = share.error;
  return q.parallel_for<OwnerShareK<WORDS>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), w0 = static_cast<int>(it.get_global_id(1)) * WORDS;  // a (row, chunk) grid
    bf16 *at = buf + static_cast<size_t>(r) * n + 2 * w0;
    const size_t slot = (static_cast<size_t>(parity) * kM + r) * row_words + w0;
    if (row_owner(r, rows) == boxes.card) {
      esimd::simd<bf16, kVals> mine;
      mine.copy_from(at);
      const esimd::simd<uint32_t, WORDS> words = mail::pack_bf16<kVals>(mine);
#pragma unroll
      for (int k = 1; k < kWireCardsMax; ++k)
        mail::mail_send_words<WORDS>(boxes.of[(boxes.card + k) % kWireCardsMax] + slot, words, kPairMailEmpty, mail::kNanPairWord);
      return;
    }
    const esimd::simd<uint32_t, WORDS> got = mail::mail_take_words<WORDS>(boxes.of[boxes.card] + slot, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord);
    const esimd::simd<bf16, kVals> theirs = mail::unpack_bf16<kVals>(got);
    theirs.copy_to(at);
  });
}
constexpr int kOwnerShareWideRows = 17;  // 256 words per item from here

// ---- the copy path (wire.hpp) ----
class OwnerCopyFlagK;
class OwnerCopyTakeK;
template <int COLS>
class OwnerSumCopyK;
constexpr auto kLineUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                           esimd::alignment<64>};
// This card's send count + 1, kept in its count line and stored to its flag line on the three other cards. In order
// behind the queue's copies: the count lands after the rows it announces (posted writes of one sender keep their order).
sycl::event owner_copy_flag(sycl::queue &q, int card, const OwnerFlags &fl) {
  uint32_t *sent = fl.count;
  uint32_t *l0 = fl.lines[static_cast<size_t>((card + 1) % kWireCardsMax)] + 16 * card, *l1 = fl.lines[static_cast<size_t>((card + 2) % kWireCardsMax)] + 16 * card,
           *l2 = fl.lines[static_cast<size_t>((card + 3) % kWireCardsMax)] + 16 * card;
  return q.parallel_for<OwnerCopyFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::simd<uint32_t, 16> v = esimd::block_load<uint32_t, 16>(sent);
    v += 1u;
    esimd::block_store<uint32_t, 16>(sent, v);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(l0, v, kLineUc);
    esimd::block_store<uint32_t, 16>(l1, v, kLineUc);
    esimd::block_store<uint32_t, 16>(l2, v, kLineUc);
  });
}
// The copy path's wait, inside the launch that reads the arrived rows (the share's take, the sum): each work-group
// waits for itself until this card's flag lines (one 64-byte line per source card) hold `want` - this card's own send
// count, so the sources' rows have landed - for every source in `from` (bit s = card s). One load of the four lines
// through L2 with a short backoff, as the prefill consumers poll (split::wait_flag_line_quad): a peer's store into this
// card's memory lands in L2, so the lines held there update, and polls that stay in L2 keep hundreds of polling
// work-groups off the memory. (A one-item wait launch ahead of the reader cost ~2 us a call in the step: its launch,
// its fenced polls past L2, and the reader's launch only after it.) A timed-out wait sets *error.
inline void wait_copy_sources(const uint32_t *lines, unsigned from, uint32_t want, uint64_t wait_cycles, uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr int kWords = static_cast<int>(kOwnerCopyLineBytes / sizeof(uint32_t)), kLineWords = kWords / kWireCardsMax;
  auto arrived = [&](esimd::simd<uint32_t, kWords> v) SYCL_ESIMD_FUNCTION {
    bool all = true;
#pragma unroll
    for (int s = 0; s < kWireCardsMax; ++s) all = all && (((from >> s) & 1u) == 0 || v[kLineWords * s] == want);
    return all;
  };
  const uint64_t t0 = esimd::rdtsc();
  esimd::simd<uint32_t, kWords> v = esimd::block_load<uint32_t, kWords>(lines, split::kPeerLd);
  while (!arrived(v)) {
    const uint64_t t1 = esimd::rdtsc();
    while (esimd::rdtsc() - t1 < split::kQuadPollBackoff) {
    }
    v = esimd::block_load<uint32_t, kWords>(lines, split::kPeerLd);
    if (!arrived(v) && esimd::rdtsc() - t0 > wait_cycles) {
      error[0] = 1u;
      break;
    }
  }
}
void check_flags(const OwnerFlags &fl, const char *who) {
  for (const uint32_t *l : fl.lines)
    if (!l) throw std::invalid_argument(std::string(who) + ": the copy path needs every card's flag lines");
}
// The share's take: each item waits for its row's owner (wait_copy_sources), then reads the row's KiB past L1 and
// stores it back (one item per row and KiB of the other owners' rows), so the rows are this card's own writes for every
// later reader, and warm for the next launch.
sycl::event owner_copy_take(sycl::queue &q, int card, int rows, size_t row_bytes, void *buf, const OwnerFlags &fl, uint32_t *error, uint64_t wait_cycles) {
  constexpr size_t kPiece = 1024;
  const RowRange own = owner_rows(card, rows);
  auto *base = static_cast<uint8_t *>(buf);
  const uint32_t *lines = fl.lines[static_cast<size_t>(card)], *sent = fl.count;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument, unknown to the compiler
  return q.parallel_for<OwnerCopyTakeK>(sycl::nd_range<2>({static_cast<size_t>(rows), row_bytes / kPiece}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0));
    if (r >= own.lo && r < own.hi) return;
    wait_copy_sources(lines, 1u << row_owner(r, rows), esimd::block_load<uint32_t, 16>(sent)[0], wait_cycles, error);
    uint32_t *at = reinterpret_cast<uint32_t *>(base + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(it.get_global_id(1)) * kPiece);
    esimd::simd<uint32_t, 64> v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = esimd::block_load<uint32_t, 64>(at + i * 64, kPeerLd);
#pragma unroll
    for (int i = 0; i < 4; ++i) esimd::block_store<uint32_t, 64>(at + i * 64, v[i] ^ zero);  // (zero: a runtime 0, so the store stays)
  });
}
sycl::event share_copy(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share) {
  const OwnerCopy &cp = share.copy;
  const int card = share.mail.card;
  check_flags(cp.flags, "owner_share");
  for (const bf16 *b : cp.buf)
    if (!b) throw std::invalid_argument("owner_share: the copy path needs every card's buffer");
  const size_t row_bytes = static_cast<size_t>(n) * sizeof(bf16);
  if (cp.buf[static_cast<size_t>(card)] != buf) throw std::invalid_argument("owner_share: the copy path's buffers name another buffer for this card");
  const RowRange own = owner_rows(card, rows);
  const size_t at = static_cast<size_t>(own.lo) * static_cast<size_t>(n), bytes = static_cast<size_t>(own.rows()) * row_bytes;
  for (int k = 1; k < kWireCardsMax; ++k) q.memcpy(cp.buf[static_cast<size_t>((card + k) % kWireCardsMax)] + at, buf + at, bytes);
  owner_copy_flag(q, card, cp.flags);
  return owner_copy_take(q, card, rows, row_bytes, buf, cp.flags, share.error, share.wait_cycles);
}

// The owner sum by copies. recv: [parity][source card][the owner's row][n].
inline size_t sum_copy_at(int parity, int src, int n) { return (static_cast<size_t>(parity) * kWireCardsMax + static_cast<size_t>(src)) * kOwnerRowsMax * static_cast<size_t>(n); }
template <int COLS>
sycl::event owner_reduce_copy(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  static_assert(COLS % kCols == 0, "the received partials are read in 64-column messages");
  const OwnerSumCopy &cp = wire.copy;
  const int card = wire.owner.card, chunks = n / COLS;
  check_flags(cp.flags, "pair_reduce");
  for (const float *r : cp.recv)
    if (!r) throw std::invalid_argument("pair_reduce: the copy path needs every card's receive buffer");
  for (int k = 1; k < kWireCardsMax; ++k) {
    const int d = (card + k) % kWireCardsMax;
    const RowRange theirs = owner_rows(d, rows);
    q.memcpy(cp.recv[static_cast<size_t>(d)] + sum_copy_at(parity, card, n), part + static_cast<size_t>(theirs.lo) * n, static_cast<size_t>(theirs.rows()) * n * sizeof(float));
  }
  owner_copy_flag(q, card, cp.flags);
  const RowRange own = owner_rows(card, rows);
  const float *rv = cp.recv[static_cast<size_t>(card)] + sum_copy_at(parity, 0, n);
  const float *mine = part + static_cast<size_t>(own.lo) * n;
  bf16 *o = out + static_cast<size_t>(own.lo) * n;
  const size_t src_stride = static_cast<size_t>(kOwnerRowsMax) * n;
  const uint32_t *lines = cp.flags.lines[static_cast<size_t>(card)], *sent = cp.flags.count;
  const unsigned others = ((1u << kWireCardsMax) - 1u) & ~(1u << card);
  uint32_t *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument, unknown to the compiler
  return q.parallel_for<OwnerSumCopyK<COLS>>(sycl::nd_range<2>({static_cast<size_t>(own.rows()), static_cast<size_t>(chunks)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const size_t at = it.get_global_id(0) * static_cast<size_t>(n) + it.get_global_id(1) * COLS;  // (the owner's row, chunk)
    wait_copy_sources(lines, others, esimd::block_load<uint32_t, 16>(sent)[0], wait_cycles, error);  // every source's rows
#pragma unroll
    for (int c = 0; c < COLS / kCols; ++c) {
      esimd::simd<float, kCols> p[kWireCardsMax];
#pragma unroll
      for (int s = 0; s < kWireCardsMax; ++s) {
        if (s == card) p[s] = esimd::block_load<float, kCols>(mine + at + c * kCols);
        else p[s] = esimd::block_load<float, kCols>(rv + static_cast<size_t>(s) * src_stride + at + c * kCols, kPeerLd);
      }
      // (p0 + p1) + (p2 + p3), operands by card index: the mailbox owner sum's order (mail::owner_sum)
      const esimd::simd<bf16, kCols> v = mail::opaque<kCols>(p[0] + p[1], zero) + mail::opaque<kCols>(p[2] + p[3], zero);
      v.copy_to(o + at + c * kCols);
    }
  });
}
}  // namespace

template <int COLS>
class OctIntraQuadK;
template <int COLS>
class OctQuantI8FullK;
class OctQuantI8RsK;
class OctQuantI8RsSliceK;
class OctGatherTakeK;
class OctGatherTakeSliceK;
class CeFlagNotifyWaitK;
class CeDeviceFlagK;
template <int COLS, bool I8>
class OctDmaWaitAddK;
template <bool I8>
class OctDmaWaitAddSliceK;
class OctDmaAddSendSliceK;
template <bool I8>
class OctDmaWaitAddCeK;
class OctCeAgTakeK;
template <int WG, bool NORM, bool LAG>
class OctCeAgMhcPostPreK;
template <int KC>
class OctCeAgMhcPostPreMpkK;
template <bool B16>
class QuadCeRsPackK;
template <bool B16>
class QuadCeRsSumK;
template <int BR, int WG, bool I8, bool LAG_MPK>
class OctDmaWaitAddMhcPostPreK;
template <int WG, bool NORM, bool LAG>
class OctDmaAgMhcPostPreSliceK;
template <int KC, bool I8, bool SMALL>
class OctDmaRsAgMhcPostPreMpkK;
template <int KC, bool B16, bool SMALL>
class QuadReduceMhcPostPreMpkK;

// Fallback intra-quad exchange (RS=0 or unsupported width). Always runs with wg=1
// (no SLM, no barriers) so tiles spread across all 32 Xe cores instead of packing
// 40 polling threads onto one Xe core. When format is INT8, writes FP32 sums into
// dst_buf (local L2) and leaves sent to the subsequent local quantisation launch.
template <int COLS>
void oct_intra_quad(sycl::queue &q, const hop3::Plan &plan, const float *part, mail::QuadPeers qp, uint64_t wait_cycles,
                    uint32_t *error, float *dst_buf, uint32_t *sent) {
  const int rows = plan.rows, n = plan.n, parity = plan.parity;
  const int chunks = n / COLS;
  const size_t hop_words = pair_hop_words(n);
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool packed = plan.format == hop3::Format::bf16;
  const bool bump_sent = plan.format != hop3::Format::i8;
  const bool split = mail::quad_split(plan.tokens(), static_cast<size_t>(rows) * chunks);
  const bool striped = !split && mail::quad_striped(rows, n) && plan.token_width == n;
  const bool b16 = hop3::policy().hop1_bf16;
  if (split) {
    const sycl::nd_range<2> grid({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1});
    const size_t base = static_cast<size_t>(parity) * kM;
    if (b16) quad_split_send<true, COLS>(q, grid, n, part, qp, wait_cycles, error, base, n, hop_words);
    else quad_split_send<false, COLS>(q, grid, n, part, qp, wait_cycles, error, base, n, hop_words);
  }
  const sycl::nd_range<2> range({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, 1});
  q.parallel_for<OctIntraQuadK<COLS>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
    const size_t row = static_cast<size_t>(r) * n;
    const int col = lane * COLS;
    auto sum = [&]<bool B16>() SYCL_ESIMD_FUNCTION {
      const size_t at = pair_slot_at(parity, 0, n, col) + row;
      const esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(part + row + col);
      if constexpr (COLS == mail::kMailMsgWords) {
        if (striped) {
          if (packed) return mail::striped_sum<B16, true>(acc, qp, at, hop_words, wait_cycles, error, zero);
          return mail::striped_sum<B16, false>(acc, qp, at, hop_words, wait_cycles, error, zero);
        }
      }
      if (!split) return exchange_quad<B16, COLS>(acc, qp, at, hop_words, wait_cycles, error);
      auto got = mail::mail_drain_words<B16 ? COLS / 2 : COLS>(qp.own + at, kPairMailEmpty);
      const auto pair = mail::opaque<COLS>(hop1_own<B16, COLS>(acc) + hop1_peer<B16, COLS>(got), zero);
      return mail::quad_take2<COLS>(pair, qp, at, hop_words, kPairMailEmpty, wait_cycles, error);
    };
    const auto quad = b16 ? sum.template operator()<true>() : sum.template operator()<false>();
    const size_t at = row + col;
    if (packed) {
      const esimd::simd<bf16, COLS> v = quad;
      v.copy_to(reinterpret_cast<bf16 *>(dst_buf) + at);
    } else {
      quad.copy_to(dst_buf + at);
    }
    // The in-order copy waits for this increment on every graph replay.
    if (bump_sent && r == 0 && lane == 0) {
      esimd::simd<uint32_t, 16> epoch = esimd::block_load<uint32_t, 16>(sent);
      epoch += 1u;
      esimd::block_store<uint32_t, 16>(sent, epoch);
    }
  });
}

// Local L2 INT8 quantisation for non-RS fallback (power-of-2 wg=32, zero P2P traffic).
template <int COLS>
sycl::event oct_quant_i8_full(sycl::queue &q, const hop3::Plan &plan, const float *src, float *send, uint32_t *sent) {
  constexpr int kWg = 32;
  const int group_cols = plan.token_width;
  const int chunks = group_cols / COLS;
  const size_t groups = static_cast<size_t>(plan.tokens());
  return q.parallel_for<OctQuantI8FullK<COLS>>(sycl::nd_range<2>({groups, kWg}, {1, kWg}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kWg * sizeof(float)>();
    const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_local_id(1));
    const size_t row = static_cast<size_t>(tok) * group_cols;
    float peak = 0.f;
    esimd::simd<float, COLS> v0(0.f), v1(0.f);
    if (chunks <= 2 * kWg) {
      if (lane < chunks) {
        v0 = esimd::block_load<float, COLS>(src + row + lane * COLS);
        peak = esimd::max(peak, esimd::hmax<float>(esimd::abs(v0)));
      }
      if (lane + kWg < chunks) {
        v1 = esimd::block_load<float, COLS>(src + row + (lane + kWg) * COLS);
        peak = esimd::max(peak, esimd::hmax<float>(esimd::abs(v1)));
      }
    } else {
      for (int c = lane; c < chunks; c += kWg) {
        v0 = esimd::block_load<float, COLS>(src + row + c * COLS);
        peak = esimd::max(peak, esimd::hmax<float>(esimd::abs(v0)));
      }
    }
    esimd::slm_scalar_store<float>(lane * sizeof(float), peak);
    esimd::barrier();
    const float amax = esimd::hmax<float>(esimd::slm_block_load<float, kWg>(0));
    if (lane == 0) plan.scales(send)[tok] = hop3::row_scale(amax);
    const float inv = amax > 0.f ? esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(amax))[0] : 0.f;
    if (chunks <= 2 * kWg) {
      if (lane < chunks) {
        const auto rounded = esimd::rnde<float, COLS>(v0 * inv);
        const esimd::simd<int8_t, COLS> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
        codes.copy_to(reinterpret_cast<int8_t *>(send) + row + lane * COLS);
      }
      if (lane + kWg < chunks) {
        const auto rounded = esimd::rnde<float, COLS>(v1 * inv);
        const esimd::simd<int8_t, COLS> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
        codes.copy_to(reinterpret_cast<int8_t *>(send) + row + (lane + kWg) * COLS);
      }
    } else {
      for (int c = lane; c < chunks; c += kWg) {
        const size_t at = row + c * COLS;
        v0 = esimd::block_load<float, COLS>(src + at);
        const auto rounded = esimd::rnde<float, COLS>(v0 * inv);
        const esimd::simd<int8_t, COLS> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
        codes.copy_to(reinterpret_cast<int8_t *>(send) + at);
      }
    }
    if (tok == 0 && lane == 0) {
      esimd::simd<uint32_t, 16> epoch = esimd::block_load<uint32_t, 16>(sent);
      epoch += 1u;
      esimd::block_store<uint32_t, 16>(sent, epoch);
    }
  });
}

sycl::event hop3::quant_i8_rs(sycl::queue &q, const Plan &plan, const float *src, float *send, uint32_t *sent) {
  constexpr int N = mail::kMailMsgWords;
  const size_t stripes = plan.width() / N;
  const size_t tokens = static_cast<size_t>(plan.tokens());
  return q.parallel_for<OctQuantI8RsK>(sycl::nd_range<2>({tokens, stripes}, {1, stripes}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<16 * sizeof(float)>();
    const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_local_id(1));
    const size_t at = (static_cast<size_t>(tok) * stripes + lane) * N;
    const esimd::simd<float, N> sum = esimd::block_load<float, N>(src + at);
    // Eight or ten stripes per token. Zero the unused SLM lanes.
    esimd::slm_scalar_store<float>(lane * sizeof(float), esimd::hmax<float>(esimd::abs(sum)));
    if (lane + stripes < 16) esimd::slm_scalar_store<float>((lane + stripes) * sizeof(float), 0.f);
    esimd::barrier();
    const float peak = esimd::hmax<float>(esimd::slm_block_load<float, 16>(0));
    if (lane == 0) plan.scales(send)[tok] = row_scale(peak);
    const float inv = peak > 0.f ? esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(peak))[0] : 0.f;
    const auto rounded = esimd::rnde<float, N>(sum * inv);
    const esimd::simd<int8_t, N> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
    codes.copy_to(reinterpret_cast<int8_t *>(send) + at);
    if (at == 0) {
      esimd::simd<uint32_t, 16> epoch = esimd::block_load<uint32_t, 16>(sent);
      epoch += 1u;
      esimd::block_store<uint32_t, 16>(sent, epoch);
    }
  });
}

sycl::event hop3::quant_i8_rs_slice(sycl::queue &q, const Plan &plan, int tok0, int ntok, const float *src,
                                    float *send_slice, uint32_t *epoch_ptr) {
  constexpr int N = mail::kMailMsgWords;
  const size_t stripes = plan.width() / N;
  return q.parallel_for<OctQuantI8RsSliceK>(
      sycl::nd_range<2>({static_cast<size_t>(ntok), stripes}, {1, stripes}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<16 * sizeof(float)>();
        const int local_tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_local_id(1));
        const size_t src_at = (static_cast<size_t>(tok0 + local_tok) * stripes + lane) * N;
        const size_t dst_at = (static_cast<size_t>(local_tok) * stripes + lane) * N;
        const esimd::simd<float, N> sum = esimd::block_load<float, N>(src + src_at);
        esimd::slm_scalar_store<float>(lane * sizeof(float), esimd::hmax<float>(esimd::abs(sum)));
        if (lane + stripes < 16) esimd::slm_scalar_store<float>((lane + stripes) * sizeof(float), 0.f);
        esimd::barrier();
        const float peak = esimd::hmax<float>(esimd::slm_block_load<float, 16>(0));
        if (lane == 0) plan.slice_scales(send_slice, ntok)[local_tok] = row_scale(peak);
        const float inv = peak > 0.f ? esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(peak))[0] : 0.f;
        const auto rounded = esimd::rnde<float, N>(sum * inv);
        const esimd::simd<int8_t, N> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
        codes.copy_to(reinterpret_cast<int8_t *>(send_slice) + dst_at);
        if (local_tok == 0 && lane == 0) {
          esimd::simd<uint32_t, 4> epoch = esimd::block_load<uint32_t, 4>(epoch_ptr);
          epoch += 1u;
          esimd::block_store<uint32_t, 4>(epoch_ptr, epoch);
        }
      });
}

sycl::event hop3::gather_take(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, uint64_t wait_cycles, uint32_t *error, bf16 *out) {
  constexpr int N = mail::kMailMsgWords;
  constexpr size_t kWg = 16;
  const size_t items = plan.elements() / N;
  const size_t global = (items + kWg - 1) / kWg * kWg;
  return q.parallel_for<OctGatherTakeK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    if (gid >= items) return;
    const size_t at = gid * N;
    hop3::gather_take_item(plan, qp, at, wait_cycles, error, out);
  });
}

sycl::event hop3::gather_take_slice(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, int tok0, int ntok,
                                    uint64_t wait_cycles, uint32_t *error, bf16 *out) {
  constexpr int N = mail::kMailMsgWords;
  constexpr size_t kWg = 16;
  const size_t stripes = plan.width() / N;
  const size_t items = static_cast<size_t>(ntok) * stripes;
  const size_t global = (items + kWg - 1) / kWg * kWg;
  const size_t base_at = static_cast<size_t>(tok0) * stripes * N;
  const GatherSlots slots = gather_slots(plan, plan.packed_gather());
  return q.parallel_for<OctGatherTakeSliceK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    if (gid >= items) return;
    const size_t at = base_at + gid * N;
    hop3::gather_take_item<true>(plan, qp, at, wait_cycles, error, out, slots);
  });
}

template <int WG, bool NORM, bool LAG>
sycl::event oct_dma_ag_mhc_post_pre_slice_launch(sycl::queue &q, const hop3::Plan &plan, mail::QuadPeers qp, int tok0,
                                                 int ntok, uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                                 const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni,
                                                 hop3::GatherSlots slots) {
  constexpr int kBr = 4;
  const int stripes = plan.width() / mail::kMailMsgWords;
  const MhcShape s = mhc.shape;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  const size_t rg = (static_cast<size_t>(ntok) + kBr - 1u) / kBr;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<OctDmaAgMhcPostPreSliceK<WG, NORM, LAG>>(
        sycl::nd_range<2>({rg, static_cast<size_t>(WG)}, {1, static_cast<size_t>(WG)}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<mhc_esimd::single_pass_slm_bytes<true, WG>()>();
          const int r0 = tok0 + static_cast<int>(it.get_group(0)) * kBr;
          const int live = (tok0 + ntok) - r0 < kBr ? (tok0 + ntok) - r0 : kBr;
          const int lid = static_cast<int>(it.get_local_id(1));
          mhc_esimd::single_pass_row_block<true, NORM, LAG, WG>(
              s, r0, live, lid, res, fn_vnni, base, scale, norm_w, x, mix, prev,
              [&](int /*rb*/, int row, int /*col128*/) SYCL_ESIMD_FUNCTION {
                const size_t slot = slots.at(static_cast<uint32_t>(row * stripes + lid / 4), lid & 3);
                return hop3::gather_take_128<true>(plan, qp, row, lid, (lid & 3) == qp.rank, wait_cycles, error, block_out, slot);
              });
        });
  });
}

sycl::event hop3::gather_take_mhc_post_pre_slice(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, int tok0, int ntok,
                                                 uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                                 const MhcPostPreArgs &mhc, const bf16 *fn_vnni, bool packed) {
  const GatherSlots slots = gather_slots(plan, packed);
  const bool wg40 = mhc.shape.hidden == 5120;
  const bool norm = mhc.norm_w != nullptr;
  const bool lag = mhc.shape.lag_pre;
  auto launch = [&]<int WG>() {
    if (norm) {
      return lag ? oct_dma_ag_mhc_post_pre_slice_launch<WG, true, true>(q, plan, qp, tok0, ntok, wait_cycles, error,
                                                                        block_out, mhc, fn_vnni, slots)
                 : oct_dma_ag_mhc_post_pre_slice_launch<WG, true, false>(q, plan, qp, tok0, ntok, wait_cycles, error,
                                                                         block_out, mhc, fn_vnni, slots);
    }
    return lag ? oct_dma_ag_mhc_post_pre_slice_launch<WG, false, true>(q, plan, qp, tok0, ntok, wait_cycles, error,
                                                                       block_out, mhc, fn_vnni, slots)
               : oct_dma_ag_mhc_post_pre_slice_launch<WG, false, false>(q, plan, qp, tok0, ntok, wait_cycles, error,
                                                                        block_out, mhc, fn_vnni, slots);
  };
  return wg40 ? launch.template operator()<mhc_esimd::kWgPipe5120>()
              : launch.template operator()<mhc_esimd::kWgPipe4096>();
}

// The copy is complete when this kernel starts. Elect the first scheduled
// group on this card, since waiting for a particular group can deadlock.
// Only the winner touches host RAM. Non-winner groups stay L2-warm polling
// done_ptr with short backoff and run prewarm() once while waiting.
template <typename PrewarmFn>
inline bool oct_notify_wait(uint32_t *epoch_ptr, uint32_t *claimed_ptr, uint32_t *done_ptr, uint32_t *peer_flag,
                            const uint32_t *own_flag, uint64_t wait_cycles, PrewarmFn &&prewarm) SYCL_ESIMD_FUNCTION {
  const uint32_t want = esimd::block_load<uint32_t, 4>(epoch_ptr)[0];
  const esimd::simd<uint32_t, 1> offset(0), value(want);
  const esimd::simd_mask<1> mask(1);
  // A cache hint selects LSC load instead of a read-modify-write with OR 0.
  constexpr auto local = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::write_back>};
  constexpr uint64_t kWinnerPollBackoff = hop3::kWinnerPollBackoff;
  constexpr uint64_t kL2SpinBackoff = hop3::kL2SpinBackoff;
  const auto old = esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(claimed_ptr, offset, value, mask);
  const bool winner = old[0] != want;
  if (winner) {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(peer_flag, esimd::simd<uint32_t, 16>(want), kLineUc);
  }
  bool warmed = false;
  const uint64_t t0 = esimd::rdtsc();
  do {
    if (winner) {
      if (hop3::ready(esimd::block_load<uint32_t, 16>(own_flag, kLineUc)[0], want)) {
        esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(done_ptr, offset, value, mask);
        return true;
      }
    } else if (esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(done_ptr, offset, mask, local)[0] == want) {
      return true;
    }
    if (!winner && !warmed) {
      prewarm();
      warmed = true;
    }
    const uint64_t t1 = esimd::rdtsc();
    const uint64_t backoff = winner ? kWinnerPollBackoff : kL2SpinBackoff;
    while (esimd::rdtsc() - t1 < backoff) {
    }
    if (winner) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  } while (esimd::rdtsc() - t0 <= wait_cycles);
  return false;
}

template <int COLS, bool I8 = false>
sycl::event oct_dma_wait_add(sycl::queue &q, const hop3::Plan &plan, const float *a_in, const float *peer_in,
                             bool local_is_lo, const uint32_t *own_flag, uint32_t *peer_flag, uint32_t *sent,
                             uint64_t wait_cycles, uint32_t *error, bf16 *b_out, mail::QuadPeers qp,
                             bool force_split_ag = false) {
  static_assert(COLS % kCols == 0, "oct_dma_wait_add columns");
  const size_t items = plan.elements() / COLS;
  const bool packed = plan.format == hop3::Format::bf16;
  const bool split_ag = plan.split_rs() || force_split_ag;
  const uint32_t zero = static_cast<uint32_t>(plan.rows < 0);
  const float *local_in = local_is_lo ? a_in : peer_in;
  const float *remote_in = local_is_lo ? peer_in : a_in;
  const size_t wg = plan.add_wg();
  const sycl::nd_range<1> range(plan.add_groups() * wg, wg);
  return q.parallel_for<OctDmaWaitAddK<COLS, I8>>(range, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<sizeof(uint32_t)>();
    const size_t gid = it.get_global_id(0);
    const size_t lid = it.get_local_id(0);
    const size_t at = gid * COLS;
    const bool active = gid < items;

    auto decode = [&]<bool Local>(const float *payload) SYCL_ESIMD_FUNCTION -> esimd::simd<float, COLS> {
      if constexpr (I8) {
        // Round both products before the add. Fusing just one product can
        // leave a residual even when opposite codes should cancel exactly.
        const uint32_t r = plan.scale_index(static_cast<uint32_t>(at));
        const float scale = [&]() SYCL_ESIMD_FUNCTION -> float {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.scales(payload) + r, props)[0]);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.scales(payload) + r, props)[0]);
          }
        }();
        auto words = [&]() SYCL_ESIMD_FUNCTION -> esimd::simd<uint32_t, COLS / 4> {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<64>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + at / 4, props);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + at / 4, props);
          }
        }();
        const esimd::simd<float, COLS> codes = words.template bit_cast_view<int8_t>().read();
        return mail::opaque<COLS>(codes * scale, zero);
      } else {
        if (packed) {
          const auto words = [&]() SYCL_ESIMD_FUNCTION {
            if constexpr (Local) {
              constexpr auto props = esimd::properties{esimd::alignment<128>};
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + at / 2, props);
            } else {
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + at / 2, kPeerLd);
            }
          }();
          return mail::unpack_bf16<COLS>(words);
        }
        constexpr int block = std::min(COLS, mail::kMailMsgWords);
        esimd::simd<float, COLS> v;
#pragma unroll
        for (int i = 0; i < COLS; i += block) {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<128>};
            v.template select<block, 1>(i) = esimd::block_load<float, block>(payload + at + i, props);
          } else {
            v.template select<block, 1>(i) = esimd::block_load<float, block>(payload + at + i, kPeerLd);
          }
        }
        return v;
      }
    };

    // L2-warm spin WGs: non-winners preload and decode the already-ready local operand while waiting on Hop 3 DMA.
    esimd::simd<float, COLS> local_v;
    bool have_local = false;
    bool ok = true;
    if (lid != 0) {
      if (active) {
        local_v = decode.template operator()<true>(local_in);
        have_local = true;
      }
    } else {
      ok = oct_notify_wait(sent + hop3::kSlice0EpochOff, sent + hop3::kSlice0ClaimOff,
                           sent + hop3::kSlice0DoneOff, peer_flag, own_flag, wait_cycles,
                           [&]() SYCL_ESIMD_FUNCTION {
                             if (active) {
                               local_v = decode.template operator()<true>(local_in);
                               have_local = true;
                             }
                           });
      if (!ok) error[0] = 1u;
      if (wg > 1) esimd::slm_scalar_store<uint32_t>(0, ok);
    }
    if (wg > 1) {
      esimd::barrier();
      ok = esimd::slm_scalar_load<uint32_t>(0) != 0u;
    }
    if (!ok || !active) return;
    if (!have_local) local_v = decode.template operator()<true>(local_in);
    const esimd::simd<float, COLS> remote_v = decode.template operator()<false>(remote_in);
    const esimd::simd<bf16, COLS> o = local_is_lo ? (local_v + remote_v) : (remote_v + local_v);
    if constexpr (COLS == mail::kMailMsgWords) {
      if (plan.rs) {
        if (split_ag) hop3::gather_send(plan, qp, at, o, b_out);
        else hop3::gather(plan, qp, at, o, wait_cycles, error, b_out);
        return;
      }
    }
    o.copy_to(b_out + at);
  });
}

template <bool I8>
sycl::event oct_dma_wait_add_rs_slice(sycl::queue &q, const hop3::Plan &plan, const PairWire &wire, int slice, int tok0,
                                      int ntok, float *send_slice, float *recv_slice, bf16 *out,
                                      bool force_split_ag = false) {
  constexpr int COLS = mail::kMailMsgWords;
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const bool local_is_lo = wire.quad.card < 4;
  const bool packed = plan.format == hop3::Format::bf16;
  const auto qp = mail::intra_quad_peers(wire.quad);
  const size_t stripes = plan.width() / COLS;
  const size_t items = static_cast<size_t>(ntok) * stripes;
  const size_t base_global_at = static_cast<size_t>(tok0) * stripes * COLS;
  const uint32_t zero = static_cast<uint32_t>(plan.rows < 0);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const uint32_t *own_flag = d.flags[card] + hop3::slice_flag_off(slice);
  uint32_t *peer_flag = d.flags[peer] + hop3::slice_flag_off(slice);
  uint32_t *epoch_ptr = d.sent + hop3::slice_epoch_off(slice);
  uint32_t *claimed_ptr = d.sent + hop3::slice_claim_off(slice);
  uint32_t *done_ptr = d.sent + hop3::slice_done_off(slice);
  const float *local_in = send_slice;
  const float *remote_in = recv_slice;
  const bool split_ag = force_split_ag || items > mail::kQuadSplitItems;
  const size_t wg = plan.slice_add_wg(ntok);
  const sycl::nd_range<1> range(plan.slice_add_groups(ntok) * wg, wg);
  return q.parallel_for<OctDmaWaitAddSliceK<I8>>(range, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<sizeof(uint32_t)>();
    const size_t gid = it.get_global_id(0);
    const size_t lid = it.get_local_id(0);
    const bool active = gid < items;
    const size_t local_at = gid * COLS;
    const size_t global_at = base_global_at + local_at;

    auto decode = [&]<bool Local>(const float *payload) SYCL_ESIMD_FUNCTION -> esimd::simd<float, COLS> {
      if constexpr (I8) {
        const uint32_t r = plan.scale_index(static_cast<uint32_t>(local_at));
        const float scale = [&]() SYCL_ESIMD_FUNCTION -> float {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.slice_scales(payload, ntok) + r, props)[0]);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.slice_scales(payload, ntok) + r, props)[0]);
          }
        }();
        auto words = [&]() SYCL_ESIMD_FUNCTION -> esimd::simd<uint32_t, COLS / 4> {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<128>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + local_at / 4, props);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<128>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + local_at / 4, props);
          }
        }();
        const esimd::simd<float, COLS> codes = words.template bit_cast_view<int8_t>().read();
        return mail::opaque<COLS>(codes * scale, zero);
      } else {
        if (packed) {
          const auto words = [&]() SYCL_ESIMD_FUNCTION {
            if constexpr (Local) {
              constexpr auto props = esimd::properties{esimd::alignment<128>};
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + local_at / 2, props);
            } else {
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + local_at / 2, kPeerLd);
            }
          }();
          return mail::unpack_bf16<COLS>(words);
        }
        if constexpr (Local) {
          constexpr auto props = esimd::properties{esimd::alignment<128>};
          return esimd::block_load<float, COLS>(payload + local_at, props);
        } else {
          return esimd::block_load<float, COLS>(payload + local_at, kPeerLd);
        }
      }
    };

    esimd::simd<float, COLS> local_v;
    bool have_local = false;
    bool ok = true;
    if (lid != 0) {
      if (active) {
        local_v = decode.template operator()<true>(local_in);
        have_local = true;
      }
    } else {
      ok = oct_notify_wait(epoch_ptr, claimed_ptr, done_ptr, peer_flag, own_flag, wait_cycles,
                           [&]() SYCL_ESIMD_FUNCTION {
                             if (active) {
                               local_v = decode.template operator()<true>(local_in);
                               have_local = true;
                             }
                           });
      if (!ok) error[0] = 1u;
      if (wg > 1) esimd::slm_scalar_store<uint32_t>(0, ok);
    }
    if (wg > 1) {
      esimd::barrier();
      ok = esimd::slm_scalar_load<uint32_t>(0) != 0u;
    }
    if (!ok || !active) return;
    if (!have_local) local_v = decode.template operator()<true>(local_in);
    const esimd::simd<float, COLS> remote_v = decode.template operator()<false>(remote_in);
    const esimd::simd<bf16, COLS> o = local_is_lo ? (local_v + remote_v) : (remote_v + local_v);
    if (split_ag) hop3::gather_send(plan, qp, global_at, o, out);
    else hop3::gather(plan, qp, global_at, o, wait_cycles, error, out);
  });
}

// A slice of a Plan::packed_gather sum: two tiles in a message, from hop3::kSendItems items.
sycl::event oct_dma_add_send_slice(sycl::queue &q, const hop3::Plan &plan, const PairWire &wire, int slice, int tok0,
                                   int ntok, const float *send_slice, const float *recv_slice, bf16 *out) {
  constexpr int N = mail::kMailMsgWords, COLS = 2 * N;
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const bool local_is_lo = wire.quad.card < 4;
  const auto qp = mail::intra_quad_peers(wire.quad);
  const uint32_t msgs = static_cast<uint32_t>(plan.slice_elements(ntok) / COLS);
  const uint32_t per_item = static_cast<uint32_t>(hop3::send_run(msgs));
  const uint32_t tile0 = static_cast<uint32_t>(plan.slice_elements(tok0) / N);
  const hop3::GatherSlots slots = hop3::gather_slots(plan, true);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const uint32_t *own_flag = d.flags[card] + hop3::slice_flag_off(slice);
  uint32_t *peer_flag = d.flags[peer] + hop3::slice_flag_off(slice);
  uint32_t *epoch_ptr = d.sent + hop3::slice_epoch_off(slice);
  uint32_t *claimed_ptr = d.sent + hop3::slice_claim_off(slice);
  uint32_t *done_ptr = d.sent + hop3::slice_done_off(slice);
  const uint32_t *local_in = reinterpret_cast<const uint32_t *>(send_slice);
  const uint32_t *remote_in = reinterpret_cast<const uint32_t *>(recv_slice);
  return q.parallel_for<OctDmaAddSendSliceK>(hop3::send_range(msgs, per_item), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr auto kLocal = esimd::properties{esimd::alignment<128>};
    esimd::slm_init<sizeof(uint32_t)>();
    if (it.get_local_id(0) == 0) {
      const bool arrived = oct_notify_wait(epoch_ptr, claimed_ptr, done_ptr, peer_flag, own_flag, wait_cycles,
                                           []() SYCL_ESIMD_FUNCTION {});
      if (!arrived) error[0] = 1u;
      esimd::slm_scalar_store<uint32_t>(0, arrived);
    }
    esimd::barrier();
    if (esimd::slm_scalar_load<uint32_t>(0) == 0u) return;
    const uint32_t first = static_cast<uint32_t>(it.get_global_id(0)) * per_item;
    const uint32_t last = first + per_item < msgs ? first + per_item : msgs;
#pragma unroll 1
    for (uint32_t m = first; m < last; ++m) {
      const esimd::simd<float, COLS> local_v = mail::unpack_bf16<COLS>(esimd::block_load<uint32_t, N>(local_in + static_cast<size_t>(m) * N, kLocal));
      const esimd::simd<float, COLS> remote_v = mail::unpack_bf16<COLS>(esimd::block_load<uint32_t, N>(remote_in + static_cast<size_t>(m) * N, kPeerLd));
      esimd::simd<bf16, COLS> sum = local_is_lo ? (local_v + remote_v) : (remote_v + local_v);
      const esimd::simd<uint32_t, N> words = mail::pack_bf16<COLS>(sum);
      const uint32_t tile = tile0 + 2 * m;
      const size_t at = static_cast<size_t>(tile) * N, slot = slots.at(tile, qp.rank);
#pragma unroll
      for (int k = 1; k <= 3; ++k)
        mail::mail_send<N>(qp.peer(k) + slot, words, kPairMailEmpty, mail::kNanPairWord);
      const esimd::simd<bf16, N> lo = sum.template select<N, 1>(0).read(), hi = sum.template select<N, 1>(N).read();
      lo.copy_to(out + plan.full_offset(at, qp.rank));
      hi.copy_to(out + plan.full_offset(at + N, qp.rank));
    }
  });
}

sycl::event hop3::wait_add_rs_slice(sycl::queue &q, const Plan &plan, const PairWire &wire, int slice, int tok0,
                                    int ntok, float *send_slice, float *recv_slice, bf16 *out, bool force_split_ag) {
  if (plan.packed_gather())
    return oct_dma_add_send_slice(q, plan, wire, slice, tok0, ntok, send_slice, recv_slice, out);
  if (plan.format == Format::i8)
    return oct_dma_wait_add_rs_slice<true>(q, plan, wire, slice, tok0, ntok, send_slice, recv_slice, out, force_split_ag);
  return oct_dma_wait_add_rs_slice<false>(q, plan, wire, slice, tok0, ntok, send_slice, recv_slice, out, force_split_ag);
}

// Copy-Engine AG variant of Hop-3 slice WaitAdd: skips shader kUc P2P stores (gather_send) and writes
// this rank's final BF16 stripes locally to both out (at full_offset) and compact ag_send_slice for bulk cq->memcpy.
template <bool I8>
sycl::event oct_dma_wait_add_ce_slice(sycl::queue &q, const hop3::Plan &plan, const PairWire &wire, int slice, int tok0,
                                      int ntok, float *send_slice, float *recv_slice, bf16 *out, bf16 *ag_send_slice) {
  constexpr int COLS = mail::kMailMsgWords;
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const bool local_is_lo = wire.quad.card < 4;
  const bool packed = plan.format == hop3::Format::bf16;
  const int own_rank = wire.quad.card & 3;
  const size_t stripes = static_cast<size_t>(plan.width() / COLS);
  const size_t items = static_cast<size_t>(ntok) * stripes;
  const size_t base_global_at = static_cast<size_t>(tok0) * stripes * COLS;
  const uint32_t zero = static_cast<uint32_t>(plan.rows < 0);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const uint32_t *own_flag = d.flags[card] + hop3::slice_flag_off(slice);
  uint32_t *peer_flag = d.flags[peer] + hop3::slice_flag_off(slice);
  uint32_t *epoch_ptr = d.sent + hop3::slice_epoch_off(slice);
  uint32_t *claimed_ptr = d.sent + hop3::slice_claim_off(slice);
  uint32_t *done_ptr = d.sent + hop3::slice_done_off(slice);
  const float *local_in = send_slice;
  const float *remote_in = recv_slice;
  const size_t wg = plan.slice_add_wg(ntok);
  const sycl::nd_range<1> range(plan.slice_add_groups(ntok) * wg, wg);
  return q.parallel_for<OctDmaWaitAddCeK<I8>>(range, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<sizeof(uint32_t)>();
    const size_t gid = it.get_global_id(0);
    const size_t lid = it.get_local_id(0);
    const bool active = gid < items;
    const size_t local_at = gid * COLS;
    const size_t global_at = base_global_at + local_at;

    auto decode = [&]<bool Local>(const float *payload) SYCL_ESIMD_FUNCTION -> esimd::simd<float, COLS> {
      if constexpr (I8) {
        const uint32_t r = plan.scale_index(static_cast<uint32_t>(local_at));
        const float scale = [&]() SYCL_ESIMD_FUNCTION -> float {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.slice_scales(payload, ntok) + r, props)[0]);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
            return static_cast<float>(esimd::block_load<float, 1>(plan.slice_scales(payload, ntok) + r, props)[0]);
          }
        }();
        auto words = [&]() SYCL_ESIMD_FUNCTION -> esimd::simd<uint32_t, COLS / 4> {
          if constexpr (Local) {
            constexpr auto props = esimd::properties{esimd::alignment<128>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + local_at / 4, props);
          } else {
            constexpr auto props = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<128>};
            return esimd::block_load<uint32_t, COLS / 4>(reinterpret_cast<const uint32_t *>(payload) + local_at / 4, props);
          }
        }();
        const esimd::simd<float, COLS> codes = words.template bit_cast_view<int8_t>().read();
        return mail::opaque<COLS>(codes * scale, zero);
      } else {
        if (packed) {
          const auto words = [&]() SYCL_ESIMD_FUNCTION -> esimd::simd<uint32_t, COLS / 2> {
            if constexpr (Local) {
              constexpr auto props = esimd::properties{esimd::alignment<128>};
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + local_at / 2, props);
            } else {
              return esimd::block_load<uint32_t, COLS / 2>(reinterpret_cast<const uint32_t *>(payload) + local_at / 2, kPeerLd);
            }
          }();
          return mail::unpack_bf16<COLS>(words);
        }
        if constexpr (Local) {
          constexpr auto props = esimd::properties{esimd::alignment<128>};
          return esimd::block_load<float, COLS>(payload + local_at, props);
        } else {
          return esimd::block_load<float, COLS>(payload + local_at, kPeerLd);
        }
      }
    };

    esimd::simd<float, COLS> local_v;
    bool have_local = false;
    bool ok = true;
    if (lid != 0) {
      if (active) {
        local_v = decode.template operator()<true>(local_in);
        have_local = true;
      }
    } else {
      ok = oct_notify_wait(epoch_ptr, claimed_ptr, done_ptr, peer_flag, own_flag, wait_cycles,
                           [&]() SYCL_ESIMD_FUNCTION {
                             if (active) {
                               local_v = decode.template operator()<true>(local_in);
                               have_local = true;
                             }
                           });
      if (!ok) error[0] = 1u;
      if (wg > 1) esimd::slm_scalar_store<uint32_t>(0, ok);
    }
    if (wg > 1) {
      esimd::barrier();
      ok = esimd::slm_scalar_load<uint32_t>(0) != 0u;
    }
    if (!ok || !active) return;
    if (!have_local) local_v = decode.template operator()<true>(local_in);
    const esimd::simd<float, COLS> remote_v = decode.template operator()<false>(remote_in);
    const esimd::simd<bf16, COLS> o = local_is_lo ? (local_v + remote_v) : (remote_v + local_v);
    const size_t own_off = plan.full_offset(global_at, own_rank);
    o.copy_to(out + own_off);
    o.copy_to(ag_send_slice + local_at);
  });
}

sycl::event hop3::wait_add_ce_slice(sycl::queue &q, const Plan &plan, const PairWire &wire, int slice, int tok0,
                                    int ntok, float *send_slice, float *recv_slice, bf16 *out, bf16 *ag_send_slice) {
  if (plan.format == Format::i8)
    return oct_dma_wait_add_ce_slice<true>(q, plan, wire, slice, tok0, ntok, send_slice, recv_slice, out, ag_send_slice);
  return oct_dma_wait_add_ce_slice<false>(q, plan, wire, slice, tok0, ntok, send_slice, recv_slice, out, ag_send_slice);
}

// Local Copy-Engine AG take: polls 3 L2-cached 64 B flags once per WG on lid==0, reads 3 peer BF16 buffers past L1/L2,
// and scatters each peer's 128-bf16 stripes into out (shared by TP8 and TP4 prefill).
sycl::event hop3::ce_ag_take_slice(sycl::queue &q, int own_rank, int tok0, int ntok, size_t stripes,
                                   const uint8_t *recv_base, size_t peer_stride_bytes, const uint32_t *ce_flags_own,
                                   uint32_t ag_seq, uint64_t wait_cycles, uint32_t *error, bf16 *out,
                                   const uint32_t *ag_cnt_ptr) {
  constexpr int N = mail::kMailMsgWords;
  const size_t items = static_cast<size_t>(ntok) * stripes;
  const size_t kWg = items <= 160u ? 4u : (items <= 320u ? 8u : 16u);
  const size_t global = (items + kWg - 1u) / kWg * kWg;
  const size_t base_tile = static_cast<size_t>(tok0) * stripes;
  return q.parallel_for<OctCeAgTakeK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<64>();
    const size_t gid = it.get_global_id(0);
    const size_t lid = it.get_local_id(0);
    if (lid == 0) {
      const uint32_t want = hop3::ce_resolve_want(ag_cnt_ptr, ag_seq);
      const bool ok = hop3::wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
      esimd::slm_scalar_store<uint32_t>(0u, ok ? 1u : 0u);
    }
    esimd::barrier();
    if (esimd::slm_scalar_load<uint32_t>(0u) == 0u || gid >= items) return;
    const size_t local_at = gid * N;
    const size_t full_stripe = (base_tile + gid) * (4u * N);
#pragma unroll 1
    for (int d = 1; d <= 3; ++d) {
      const uint32_t *src =
          reinterpret_cast<const uint32_t *>(recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes) + local_at / 2;
      const esimd::simd<uint32_t, N / 2> words = esimd::block_load<uint32_t, N / 2>(src, split::kPeerLdUc);
      const esimd::simd<bf16, N> v = mail::unpack_bf16<N>(words);
      v.copy_to(out + full_stripe + static_cast<size_t>(own_rank ^ d) * N);
    }
  });
}

// Fused intra-socket Copy-Engine AG + single-pass mhc_post_pre (shared by TP8 and TP4 prefill):
// polls 3 L2-cached 64 B flags once per WG on lid==0, loads each peer's 128-bf16 stripe past L1/L2,
// writes block_out, and fuses residual update + VNNI fn DPAS + lagged RMSNorm in one pass.
template <int WG, bool NORM, bool LAG>
sycl::event oct_ce_ag_mhc_post_pre_launch(sycl::queue &q, int own_rank, int tok0, int ntok, size_t stripes,
                                          const uint8_t *recv_base, size_t peer_stride_bytes,
                                          const uint32_t *ce_flags_own, uint32_t ag_seq, const uint32_t *ag_cnt_ptr,
                                          uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                          const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  constexpr int kBr = 4;
  constexpr uint32_t kMhcSlm = mhc_esimd::single_pass_slm_bytes<true, WG>();
  const MhcShape s = mhc.shape;
  const int H = s.hidden;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  const size_t rg = (static_cast<size_t>(ntok) + kBr - 1u) / kBr;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<OctCeAgMhcPostPreK<WG, NORM, LAG>>(
        sycl::nd_range<2>({rg, static_cast<size_t>(WG)}, {1, static_cast<size_t>(WG)}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kMhcSlm + 64u>();
          const int r0 = tok0 + static_cast<int>(it.get_group(0)) * kBr;
          const int live = (tok0 + ntok) - r0 < kBr ? (tok0 + ntok) - r0 : kBr;
          const int lid = static_cast<int>(it.get_local_id(1));
          if (lid == 0) {
            const uint32_t want = hop3::ce_resolve_want(ag_cnt_ptr, ag_seq);
            const bool ok = hop3::wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
            esimd::slm_scalar_store<uint32_t>(kMhcSlm, ok ? 1u : 0u);
          }
          esimd::barrier();
          if (esimd::slm_scalar_load<uint32_t>(kMhcSlm) == 0u) return;
          mhc_esimd::single_pass_row_block<true, NORM, LAG, WG>(
              s, r0, live, lid, res, fn_vnni, base, scale, norm_w, x, mix, prev,
              [&](int /*rb*/, int row, int /*col128*/) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, mail::kMailMsgWords> {
                constexpr int N = mail::kMailMsgWords;
                const size_t full = static_cast<size_t>(row) * static_cast<size_t>(H) + static_cast<size_t>(lid) * N;
                const int owner = lid & 3;
                if (owner == own_rank) return esimd::block_load<bf16, N>(block_out + full);
                const int d = owner ^ own_rank;
                const int lane = lid >> 2;
                const int local_tok = row - tok0;
                const size_t local_at = (static_cast<size_t>(local_tok) * stripes + static_cast<size_t>(lane)) * N;
                const uint32_t *src =
                    reinterpret_cast<const uint32_t *>(recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes) +
                    local_at / 2;
                const esimd::simd<uint32_t, N / 2> words = esimd::block_load<uint32_t, N / 2>(src, split::kPeerLdUc);
                const esimd::simd<bf16, N> v = mail::unpack_bf16<N>(words);
                v.copy_to(block_out + full);
                return v;
              });
        });
  });
}

sycl::event hop3::ce_ag_mhc_post_pre_slice(sycl::queue &q, int own_rank, int tok0, int ntok, size_t stripes,
                                           const uint8_t *recv_base, size_t peer_stride_bytes,
                                           const uint32_t *ce_flags_own, uint32_t ag_seq, uint64_t wait_cycles,
                                           uint32_t *error, bf16 *block_out, const MhcPostPreArgs &mhc,
                                           const bf16 *fn_vnni, const uint32_t *ag_cnt_ptr) {
  const bool wg40 = mhc.shape.hidden == 5120;
  const bool norm = mhc.norm_w != nullptr;
  const bool lag = mhc.shape.lag_pre;
  auto launch = [&]<int WG>() {
    if (norm) {
      return lag ? oct_ce_ag_mhc_post_pre_launch<WG, true, true>(q, own_rank, tok0, ntok, stripes, recv_base,
                                                                 peer_stride_bytes, ce_flags_own, ag_seq, ag_cnt_ptr,
                                                                 wait_cycles, error, block_out, mhc, fn_vnni)
                 : oct_ce_ag_mhc_post_pre_launch<WG, true, false>(q, own_rank, tok0, ntok, stripes, recv_base,
                                                                  peer_stride_bytes, ce_flags_own, ag_seq, ag_cnt_ptr,
                                                                  wait_cycles, error, block_out, mhc, fn_vnni);
    }
    return lag ? oct_ce_ag_mhc_post_pre_launch<WG, false, true>(q, own_rank, tok0, ntok, stripes, recv_base,
                                                                peer_stride_bytes, ce_flags_own, ag_seq, ag_cnt_ptr,
                                                                wait_cycles, error, block_out, mhc, fn_vnni)
               : oct_ce_ag_mhc_post_pre_launch<WG, false, false>(q, own_rank, tok0, ntok, stripes, recv_base,
                                                                 peer_stride_bytes, ce_flags_own, ag_seq, ag_cnt_ptr,
                                                                 wait_cycles, error, block_out, mhc, fn_vnni);
  };
  return wg40 ? launch.template operator()<mhc_esimd::kWgPipe5120>()
              : launch.template operator()<mhc_esimd::kWgPipe4096>();
}

// Fused Hop-3 DMA wait+add + mhc_post_pre single-launch kernel for non-RS R=1..8 decode:
// - Overlaps res preload, local_in preload (st==0 only -> 4x less L2 traffic), and prev.pre snapshot
//   with the cross-socket DMA spin wait.
// - Computes block = bf16(lo + hi) once per qtr (st==0) and broadcasts through SLM (zero intermediate DRAM read).
// - When LAG_MPK=true (DeepSeek-V4.1 H=5120, >=32 Xe2 cores), runs 32-core cooperative MPK Phase 2+3:
//   keeps kept[] in 2-4 GRFs directly from SLM res_new (0 global res re-read), parallelizes Sinkhorn across
//   `live` WGs, and writes normalized x across all 32 Xe2 cores in parallel.
template <int BR, int WG, bool I8, bool LAG_MPK>
sycl::event oct_dma_wait_add_mhc_post_pre_launch(sycl::queue &q, const hop3::Plan &plan, const float *a_in,
                                                 const float *peer_in, bool local_is_lo, const uint32_t *own_flag,
                                                 uint32_t *peer_flag, uint32_t *sent, uint64_t wait_cycles,
                                                 uint32_t *error, bf16 *block_out, const hop3::MhcPostPreArgs &mhc,
                                                 const bf16 *fn_vnni) {
  static_assert(BR == 1 || BR == 4 || BR == 8, "oct_dma_wait_add_mhc_post_pre: BR must be 1, 4, or 8");
  static_assert(WG == mhc_esimd::kWg || WG == mhc_esimd::kWg5120, "oct_dma_wait_add_mhc_post_pre: WG must be 16 or 20");
  static_assert(!LAG_MPK || WG == mhc_esimd::kWg5120, "oct_dma_wait_add_mhc_post_pre: LAG_MPK requires WG=20 (H=5120)");
  constexpr int kS = mhc_esimd::kS;
  constexpr int kChunk = mhc_esimd::kChunk;
  constexpr int kNP = mhc_esimd::kNP;
  constexpr int kQtr = WG / kS;
  constexpr int kKc = 32;
  constexpr int kOwned = (BR + kS - 1) / kS;  // 1 for BR=1,4; 2 for BR=8
  constexpr int kMaxC = (WG == mhc_esimd::kWg5120) ? 8 : mhc_esimd::kMaxCachedChunks;
  constexpr size_t kRowPartStride = 40 * kNP;
  constexpr size_t kRowSsOff = kKc * kNP;

  const MhcShape &s = mhc.shape;
  const int H = s.hidden, K = s.width(), KC = H / (kQtr * kChunk), iters = s.sinkhorn;
  [[maybe_unused]] const int nchunks = H / (WG * kChunk);
  const int live = plan.rows < BR ? plan.rows : BR;
  [[maybe_unused]] const bool lag = s.lag_pre;
  const bool packed = plan.format == hop3::Format::bf16;
  const float eps = s.eps, neps = s.norm_eps;
  const uint32_t zero = static_cast<uint32_t>(plan.rows < 0);
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  float *part = mhc.scratch.part;
  uint32_t *count = mhc.scratch.count;
  const float *local_in = local_is_lo ? a_in : peer_in;
  const float *remote_in = local_is_lo ? peer_in : a_in;

  constexpr uint32_t kSlmPostBytes = static_cast<uint32_t>(BR * WG * kChunk * sizeof(bf16));
  constexpr uint32_t kSlmDotsBytes = static_cast<uint32_t>(WG * BR * 32 * sizeof(float));
  constexpr uint32_t kSlmWorkBytes = kSlmPostBytes > kSlmDotsBytes ? kSlmPostBytes : kSlmDotsBytes;
  static_assert(kSlmPostBytes * 2u == kSlmWorkBytes, "oct_dma_wait_add_mhc_post_pre: double-buffered SLM layout");
  constexpr uint32_t kSlmLocal = kSlmWorkBytes;  // BR * kQtr * 32 floats (128 B/slot; reused for bf16 bv_b)
  constexpr uint32_t kSlmLocalBytes = static_cast<uint32_t>(BR * kQtr * kChunk * sizeof(float));
  constexpr uint32_t kSlmPre = kSlmLocal + kSlmLocalBytes;  // 128 B
  constexpr uint32_t kSlmSsRow = kSlmPre + 128u;            // 256 B (LAG_MPK per-(rb, qtr) ss_x)
  constexpr uint32_t kSlmFlag = kSlmSsRow + 256u;           // 64 B
  constexpr uint32_t kSlmTotal = kSlmFlag + 64u;

  constexpr auto kPubL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<16>};
  constexpr auto kRdL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
  constexpr auto kPeerLd16 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                               esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
  constexpr auto kUncached4 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<OctDmaWaitAddMhcPostPreK<BR, WG, I8, LAG_MPK>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          auto decode_chunk = [&](const float *payload, int rb) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kChunk> {
            const size_t off_elem = static_cast<size_t>(rb) * H + h0;
            if constexpr (I8) {
              const float sc = static_cast<float>(esimd::block_load<float, 1>(plan.scales(payload) + rb, kUncached4)[0]);
              auto words = esimd::block_load<uint32_t, kChunk / 4>(
                  reinterpret_cast<const uint32_t *>(payload) + off_elem / 4, kUncached4);
              const esimd::simd<float, kChunk> codes = words.template bit_cast_view<int8_t>().read();
              return mail::opaque<kChunk>(codes * sc, zero);
            } else {
              if (packed) {
                const auto words = esimd::block_load<uint32_t, kChunk / 2>(
                    reinterpret_cast<const uint32_t *>(payload) + off_elem / 2, kPeerLd16);
                return mail::unpack_bf16<kChunk>(words);
              }
              return esimd::block_load<float, kChunk>(payload + off_elem, kPeerLd16);
            }
          };

          // Overlap res preload, st==0 local_in preload, and prev.pre snapshot with the Hop-3 DMA wait.
          auto load_prewarm = [&]() SYCL_ESIMD_FUNCTION {
            if constexpr (LAG_MPK) {
              if (lid < live) {
                esimd::simd<float, 4> pv(0.f);
                if (prev) {
#pragma unroll
                  for (int i = 0; i < kS; ++i) pv[i] = prev[lid].pre[i];
                } else {
                  pv[0] = 1.f;
                }
                esimd::slm_block_store<float, 4>(kSlmPre + static_cast<uint32_t>(lid * 16), pv);
              }
            }
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
              if (st == 0) {
                const esimd::simd<float, kChunk> lv = decode_chunk(local_in, rb);
                esimd::slm_block_store<float, kChunk>(
                    kSlmLocal + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk * sizeof(float)), lv);
              }
            }
          };

          bool prewarmed = false;
          if (lid != 0) {
            load_prewarm();
            prewarmed = true;
          } else {
            const bool ready = oct_notify_wait(sent + hop3::kSlice0EpochOff, sent + hop3::kSlice0ClaimOff,
                                               sent + hop3::kSlice0DoneOff, peer_flag, own_flag, wait_cycles,
                                               [&]() SYCL_ESIMD_FUNCTION {
                                                 load_prewarm();
                                                 prewarmed = true;
                                               });
            if (!ready) error[0] = 1u;
            esimd::slm_scalar_store<uint32_t>(kSlmFlag, ready);
            if (ready && !prewarmed) load_prewarm();
          }
          esimd::barrier();
          if (!esimd::slm_scalar_load<uint32_t>(kSlmFlag)) return;

          // Only st == 0 decodes remote_in and computes block_out (4x fewer uncached-L1 L2 loads).
          if (st == 0) {
            for (int rb = 0; rb < live; ++rb) {
              const uint32_t loff = kSlmLocal + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk * sizeof(float));
              const esimd::simd<float, kChunk> lv = esimd::slm_block_load<float, kChunk>(loff);
              const esimd::simd<float, kChunk> rv = decode_chunk(remote_in, rb);
              const esimd::simd<bf16, kChunk> bv_b = local_is_lo ? (lv + rv) : (rv + lv);
              if (block_out != nullptr)
                esimd::block_store<bf16, kChunk>(block_out + static_cast<size_t>(rb) * H + h0, bv_b);
              esimd::slm_block_store<bf16, kChunk>(loff, bv_b);
            }
          }
          esimd::barrier();

          esimd::simd<bf16, BR * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
          esimd::simd<float, BR> ss(0.f);
          for (int rb = 0; rb < live; ++rb) {
            const size_t rbase = static_cast<size_t>(rb) * K;
            const uint32_t loff = kSlmLocal + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk * sizeof(float));
            const esimd::simd<float, kChunk> bv = esimd::slm_block_load<bf16, kChunk>(loff);
            const MhcMix &m = mix[rb];
            const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
            const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                  a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                  a3 * m.comb[st * kS + 3];
            esimd::simd<bf16, kChunk> rb_v = va;
            if constexpr (LAG_MPK) {
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
              esimd::slm_block_store<bf16, kChunk>(
                  kSlmPostBytes + static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
            } else {
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v, kPubL2);
            }
            r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
            r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
            const esimd::simd<float, kChunk> rf = rb_v;
            ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
          }

          if constexpr (LAG_MPK) {
            esimd::barrier();

            esimd::simd<float, kChunk> kept[kOwned];
#pragma unroll
            for (int k = 0; k < kOwned; ++k) {
              const int rb = k * kS + st;
              if (rb < live) {
                const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPre + static_cast<uint32_t>(rb * 16));
                const uint32_t sbase =
                    kSlmPostBytes + static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
                kept[k] = pv[0] * v0 + pv[1] * v1 + pv[2] * v2 + pv[3] * v3;
                esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>((rb * kQtr + qtr) * 4),
                                               esimd::reduce<float>(kept[k] * kept[k], std::plus<>()));
              }
            }

            esimd::simd<float, BR * 16> c0(0.f), c1(0.f);
            mhc_esimd::dpas_fn_dots<BR, true>(fn_vnni, K, kcol, r_lo, r_hi, c0, c1);

            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < WG; ++i)
                sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
              const size_t rpart = static_cast<size_t>(lid) * kRowPartStride;
              mhc_esimd::store_part25(part + rpart + static_cast<size_t>(kc) * kNP, sum, kPubPart);
              float ss_r = 0.f;
#pragma unroll
              for (int q_i = 0; q_i < kQtr; ++q_i)
                ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>((lid * kQtr + q_i) * 4));
              esimd::block_store<float, 1>(part + rpart + kRowSsOff + kc, esimd::simd<float, 1>(ss_r), kPubPart);
            }

            if (!mhc_esimd::coop_arrive_wait(lid, static_cast<uint32_t>(kKc), count, kSlmFlag, wait_cycles)) {
              if (lid == 0) error[0] = 1u;
              return;
            }

            if (kc < live) {
              const size_t rpart = static_cast<size_t>(kc) * kRowPartStride;
              if (lid < mhc_esimd::kWg) {
                const esimd::simd<float, 32> p0 = mhc_esimd::load_part25(part + rpart + static_cast<size_t>(2 * lid) * kNP, kRdPart);
                const esimd::simd<float, 32> p1 = mhc_esimd::load_part25(part + rpart + static_cast<size_t>(2 * lid + 1) * kNP, kRdPart);
                esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), p0 + p1);
              }
              esimd::barrier();
              if (lid == 0) {
                esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
#pragma unroll
                for (int i = 1; i < mhc_esimd::kWg; ++i)
                  co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
                (void)mhc_esimd::finish_mix_row(co, K, iters, false, eps, neps, base, scale, mix, nullptr, kc);
              }
            }

            if (lid < live) {
              const esimd::simd<float, kKc> sv =
                  esimd::block_load<float, kKc>(part + static_cast<size_t>(lid) * kRowPartStride + kRowSsOff, kRdPart);
              const float ss_tot = esimd::reduce<float>(sv, std::plus<>());
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(lid * 4), xr);
            }
            esimd::barrier();
            const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
#pragma unroll
            for (int k = 0; k < kOwned; ++k) {
              const int rb = k * kS + st;
              if (rb < live) {
                const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(rb * 4));
                esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(rb) * H + h0,
                                                 esimd::simd<bf16, kChunk>((kept[k] * xr) * nw));
              }
            }

            mhc_esimd::coop_depart_reset(lid, static_cast<uint32_t>(kKc), count);
          } else {
            esimd::simd<float, BR * 16> c0(0.f), c1(0.f);
            mhc_esimd::dpas_fn_dots<BR, true>(fn_vnni, K, kcol, r_lo, r_hi, c0, c1);

            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * BR + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < WG; ++i)
                sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * BR + lid) * 32 * sizeof(float)));
              mhc_esimd::store_part25(part + (static_cast<size_t>(lid) * KC + kc) * kNP, sum, kPubPart);
            }

            if (!i2dev::last_group(lid, KC, count, kSlmFlag)) return;

            if constexpr (BR == 1) {
              const int red_lanes = KC < mhc_esimd::kWg ? KC : mhc_esimd::kWg;
              if (lid < red_lanes) {
                const int kc0 = lid * KC / red_lanes, kc1 = (lid + 1) * KC / red_lanes;
                esimd::simd<float, 32> psum(0.f);
                for (int i = kc0; i < kc1; ++i)
                  psum += mhc_esimd::load_part25(part + static_cast<size_t>(i) * kNP, kRdPart);
                esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), psum);
              }
              esimd::barrier();
              if (lid == 0) {
                esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
                for (int i = 1; i < red_lanes; ++i)
                  co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
                const esimd::simd<float, 4> pre_use =
                    mhc_esimd::finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, 0);
                esimd::slm_block_store<float, 4>(kSlmPre, pre_use);
              }
            } else {
              if (lid < live) {
                esimd::simd<float, 32> co(0.f);
                for (int i = 0; i < KC; ++i)
                  co += mhc_esimd::load_part25(part + (static_cast<size_t>(lid) * KC + i) * kNP, kRdPart);
                const esimd::simd<float, 4> pre_use =
                    mhc_esimd::finish_mix_row(co, K, iters, lag, eps, neps, base, scale, mix, prev, lid);
                esimd::slm_block_store<float, 4>(kSlmPre + static_cast<uint32_t>(lid * 4 * sizeof(float)), pre_use);
              }
            }
            esimd::barrier();

#pragma unroll 1
            for (int r = 0; r < live; ++r) {
              if (r > 0) esimd::barrier();
              const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPre + static_cast<uint32_t>(r * 4 * sizeof(float)));
              const float p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3];
              const size_t rbase = static_cast<size_t>(r) * K;
              bf16 *xo = x + static_cast<size_t>(r) * H;
              esimd::simd<float, kChunk> kept[kMaxC];
              esimd::simd<float, kChunk> ss_v(0.f);
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase + off, kRdL2);
                const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H + off, kRdL2);
                const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H + off, kRdL2);
                const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H + off, kRdL2);
                kept[c] = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
                ss_v += kept[c] * kept[c];
              }
              esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4), esimd::reduce<float>(ss_v, std::plus<>()));
              esimd::barrier();
              const float ss_tot = mhc_esimd::sum_slm_floats<WG>(0u);
              const float xr = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                               esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0];
              for (int c = 0; c < nchunks; ++c) {
                const int off = (c * WG + lid) * kChunk;
                const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + off);
                esimd::block_store<bf16, kChunk>(xo + off, esimd::simd<bf16, kChunk>((kept[c] * xr) * nw));
              }
            }
          }
        });
  });
}

// Shared 16-thread x KC-WG (KC=40 for H=5120, KC=32 for H=4096; 128 cols/WG = 1:1 Wire AG/stripe match)
// cooperative MPK body for fused decode Wire + mhc_post_pre (TP8 striped R=2..32 and TP4 R=1..32).
// Keeps peak GRFs <= 56 (0 IGC spills at 128 GRF), double-buffers SLM rold/rnew, and never re-reads block_out.
namespace mpk128 {
inline constexpr int kWg = 16;
inline constexpr int kQtr = 4;
inline constexpr int kSub = 8;
inline constexpr int kChunk = mhc_esimd::kChunk;
inline constexpr int kS = mhc_esimd::kS;
inline constexpr int kNP = mhc_esimd::kNP;
inline constexpr uint32_t kSlmPostHalf = static_cast<uint32_t>(kSub * kWg * kChunk * sizeof(bf16));  // 8,192 B
inline constexpr uint32_t kSlmWorkBytes = static_cast<uint32_t>(kWg * kSub * 32 * sizeof(float));    // 16,384 B
static_assert(kSlmPostHalf * 2u == kSlmWorkBytes, "mpk128: double-buffered SLM layout");
inline constexpr uint32_t kSlmBv = kSlmWorkBytes;  // 8 * 128 bf16 = 2,048 B
inline constexpr uint32_t kSlmPrevPre = kSlmBv + 2048u;
inline constexpr uint32_t kSlmPrevPreBytes = static_cast<uint32_t>(hop3::kDecCeMaxTokens) * 16u;  // 64 * 16 = 1,024 B
inline constexpr uint32_t kSlmSsRow = kSlmPrevPre + kSlmPrevPreBytes;
inline constexpr uint32_t kSlmSsRowBytes = static_cast<uint32_t>(hop3::kDecCeMaxTokens * sizeof(float));  // 256 B
static_assert(kSub * kQtr <= hop3::kDecCeMaxTokens);
inline constexpr uint32_t kSlmFlag = kSlmSsRow + kSlmSsRowBytes;  // 64 B
inline constexpr uint32_t kSlmTotal = kSlmFlag + 64u;             // 19,776 B

struct NoPrewarm {
  inline void operator()() const SYCL_ESIMD_FUNCTION {}
};

inline void load_prewarm_r0(int lid, int rows, int live0, int st, int qtr, size_t H, size_t K, size_t h0,
                            const MhcMix *prev, const bf16 *res) SYCL_ESIMD_FUNCTION {
  for (int r = lid; r < rows; r += kWg) {
    esimd::simd<float, 4> pv(0.f);
    if (prev) {
#pragma unroll
      for (int i = 0; i < kS; ++i) pv[i] = prev[r].pre[i];
    } else {
      pv[0] = 1.f;
    }
    esimd::slm_block_store<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r) * 16u, pv);
  }
  const size_t st_off = static_cast<size_t>(st) * H + h0;
  for (int rb = 0; rb < live0; ++rb) {
    const size_t rbase = static_cast<size_t>(rb) * K;
    const esimd::simd<bf16, kChunk> rold = esimd::block_load<bf16, kChunk>(res + rbase + st_off);
    esimd::slm_block_store<bf16, kChunk>(
        static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk) * static_cast<uint32_t>(sizeof(bf16)), rold);
  }
}

inline void load_subblock_res(int rs, int live, int st, int qtr, size_t H, size_t K, size_t h0,
                              const bf16 *res) SYCL_ESIMD_FUNCTION {
  const size_t st_off = static_cast<size_t>(st) * H + h0;
  for (int rb = 0; rb < live; ++rb) {
    const size_t rbase = static_cast<size_t>(rs + rb) * K;
    const esimd::simd<bf16, kChunk> rold = esimd::block_load<bf16, kChunk>(res + rbase + st_off);
    esimd::slm_block_store<bf16, kChunk>(
        static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk) * static_cast<uint32_t>(sizeof(bf16)), rold);
  }
}

inline bool oct_notify_wait_prewarm_r0(uint32_t *epoch_ptr, uint32_t *claimed_ptr, uint32_t *done_ptr,
                                       uint32_t *peer_flag, const uint32_t *own_flag, uint64_t wait_cycles, int lid,
                                       int rows, int live0, int st, int qtr, size_t H, size_t K, size_t h0,
                                       const MhcMix *prev, const bf16 *res) SYCL_ESIMD_FUNCTION {
  const uint32_t want = static_cast<uint32_t>(esimd::block_load<uint32_t, 4>(epoch_ptr)[0]);
  const esimd::simd<uint32_t, 1> offset(0), value(want);
  const esimd::simd_mask<1> mask(1);
  constexpr auto local = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::write_back>};
  const auto old = esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(claimed_ptr, offset, value, mask);
  const bool winner = static_cast<uint32_t>(old[0]) != want;
  if (winner) {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(peer_flag, esimd::simd<uint32_t, 16>(want), kLineUc);
  }
  bool warmed = false;
  const uint64_t t0 = esimd::rdtsc();
  do {
    if (winner) {
      if (hop3::ready(static_cast<uint32_t>(esimd::block_load<uint32_t, 16>(own_flag, kLineUc)[0]), want)) {
        esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(done_ptr, offset, value, mask);
        if (!warmed) load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
        return true;
      }
    } else if (static_cast<uint32_t>(
                   esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(done_ptr, offset, mask, local)[0]) ==
               want) {
      if (!warmed) load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
      return true;
    }
    if (!winner && !warmed) {
      load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
      warmed = true;
    }
    const uint64_t t1 = esimd::rdtsc();
    const uint64_t backoff = winner ? hop3::kWinnerPollBackoff : hop3::kL2SpinBackoff;
    while (esimd::rdtsc() - t1 < backoff) {
    }
    if (winner) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  } while (esimd::rdtsc() - t0 <= wait_cycles);
  return false;
}

template <bool I8, bool Local>
inline esimd::simd<float, mail::kMailMsgWords> decode_hop3_stripe(const hop3::Plan &plan, const float *payload,
                                                                  int row, size_t at, bool packed,
                                                                  uint32_t zero) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  if constexpr (I8) {
    const float *sc_ptr = plan.scales(payload) + static_cast<size_t>(row);
    float sc = 0.f;
    esimd::simd<uint32_t, N / 4> words;
    if constexpr (Local) {
      constexpr auto p_sc = esimd::properties{esimd::alignment<4>};
      constexpr auto p_wd = esimd::properties{esimd::alignment<64>};
      sc = static_cast<float>(esimd::block_load<float, 1>(sc_ptr, p_sc)[0]);
      words = esimd::block_load<uint32_t, N / 4>(reinterpret_cast<const uint32_t *>(payload) + at / 4u, p_wd);
    } else {
      constexpr auto p_sc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
      constexpr auto p_wd = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
      sc = static_cast<float>(esimd::block_load<float, 1>(sc_ptr, p_sc)[0]);
      words = esimd::block_load<uint32_t, N / 4>(reinterpret_cast<const uint32_t *>(payload) + at / 4u, p_wd);
    }
    const esimd::simd<float, N> codes = words.template bit_cast_view<int8_t>().read();
    return mail::opaque<N>(codes * sc, zero);
  } else {
    if (packed) {
      esimd::simd<uint32_t, N / 2> words;
      if constexpr (Local) {
        constexpr auto props = esimd::properties{esimd::alignment<128>};
        words = esimd::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t *>(payload) + at / 2u, props);
      } else {
        words = esimd::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t *>(payload) + at / 2u, kPeerLd);
      }
      return esimd::simd<float, N>(mail::unpack_bf16<N>(words));
    }
    if constexpr (Local) {
      constexpr auto props = esimd::properties{esimd::alignment<128>};
      return esimd::block_load<float, N>(payload + at, props);
    } else {
      return esimd::block_load<float, N>(payload + at, kPeerLd);
    }
  }
}

template <bool I8>
inline void oct_dma_exchange_subblock(const hop3::Plan &plan, mail::QuadPeers qp, const float *local_in,
                                      const float *remote_in, bool local_is_lo, bool packed, uint32_t zero,
                                      bool is_owner, int kc, int lane, int lid, int rs, int live, size_t stripes,
                                      uint64_t wait_cycles, uint32_t *error, bf16 *block_out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  if (lid < live) {
    const int row = rs + lid;
    esimd::simd<bf16, N> bv128;
    if (is_owner) {
      const size_t at = (static_cast<size_t>(row) * stripes + static_cast<size_t>(lane)) * static_cast<size_t>(N);
      const esimd::simd<float, N> lv = decode_hop3_stripe<I8, true>(plan, local_in, row, at, packed, zero);
      const esimd::simd<float, N> rv = decode_hop3_stripe<I8, false>(plan, remote_in, row, at, packed, zero);
      bv128 = local_is_lo ? (lv + rv) : (rv + lv);
      hop3::gather_send(plan, qp, at, bv128, block_out);
    } else {
      bv128 = hop3::gather_take_stripe_128(plan, qp, row, kc, wait_cycles, error, block_out);
    }
    esimd::slm_block_store<bf16, N>(kSlmBv + static_cast<uint32_t>(lid) * static_cast<uint32_t>(N * sizeof(bf16)),
                                    bv128);
  }
}

template <bool B16>
inline void quad_exchange_subblock(int rows, size_t H, size_t col128, int parity, size_t hop_words, mail::QuadPeers qp,
                                   const float *part_in, uint64_t wait_cycles, uint32_t *error, uint32_t zero, int lid,
                                   int rs, int live, bf16 *block_out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  if (rows == 1) {
    if (lid < 2) {
      const size_t c0 = col128 + static_cast<size_t>(lid) * 64u;
      const size_t at = pair_slot_at(parity, 0, static_cast<int>(H), static_cast<int>(c0));
      esimd::simd<float, 64> acc = esimd::block_load<float, 64>(part_in + c0);
      acc = mail::exchange_quad<B16, 64>(acc, qp, at, hop_words, wait_cycles, error);
      const esimd::simd<bf16, 64> o = acc;
      if (block_out != nullptr) o.copy_to(block_out + c0);
      esimd::slm_block_store<bf16, 64>(kSlmBv + static_cast<uint32_t>(lid) * static_cast<uint32_t>(64 * sizeof(bf16)),
                                       o);
    }
  } else if (lid < live) {
    const int row = rs + lid;
    const size_t at = pair_slot_at(parity, row, static_cast<int>(H), static_cast<int>(col128));
    const size_t off = static_cast<size_t>(row) * H + col128;
    esimd::simd<float, N> acc = esimd::block_load<float, N>(part_in + off);
    acc = mail::striped_sum<B16, true, N>(acc, qp, at, hop_words, wait_cycles, error, zero);
    const esimd::simd<bf16, N> o = acc;
    if (block_out != nullptr) o.copy_to(block_out + off);
    esimd::slm_block_store<bf16, N>(kSlmBv + static_cast<uint32_t>(lid) * static_cast<uint32_t>(N * sizeof(bf16)), o);
  }
}

template <int KC>
inline void finish_subblock_wide(int kc, int lid, int st, int qtr, int rs, int live, size_t H, size_t K, size_t h0,
                                 size_t kcol, bf16 *res, const bf16 *fn_vnni, const MhcMix *mix, float *part,
                                 float *ss_buf, size_t ss_stride) SYCL_ESIMD_FUNCTION {
  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  const size_t st_off = static_cast<size_t>(st) * H + h0;
  esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
  esimd::simd<float, kSub> ss(0.f);
  for (int rb = 0; rb < live; ++rb) {
    const int row = rs + rb;
    const size_t rbase = static_cast<size_t>(row) * K;
    const esimd::simd<float, kChunk> bv = esimd::slm_block_load<bf16, kChunk>(
        kSlmBv + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk) * static_cast<uint32_t>(sizeof(bf16)));
    const MhcMix &m = mix[row];
    const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk) * static_cast<uint32_t>(sizeof(bf16));
    const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] + a1 * m.comb[st * kS + 1] +
                                          a2 * m.comb[st * kS + 2] + a3 * m.comb[st * kS + 3];
    esimd::simd<bf16, kChunk> rb_v = va;
    esimd::block_store<bf16, kChunk>(res + rbase + st_off, rb_v);
    esimd::slm_block_store<bf16, kChunk>(
        kSlmPostHalf +
            static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk) * static_cast<uint32_t>(sizeof(bf16)),
        rb_v);
    r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
    r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
    const esimd::simd<float, kChunk> rf = rb_v;
    ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
  }
  esimd::barrier();

#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int rb = k * kS + st;
    if (rb < live) {
      const int row = rs + rb;
      const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(row) * 16u);
      const uint32_t sbase =
          kSlmPostHalf + static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk) * static_cast<uint32_t>(sizeof(bf16));
      const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
      const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
      const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
      const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
      const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                            static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
      esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(rb * kQtr + qtr) * 4u,
                                     esimd::reduce<float>(mv * mv, std::plus<>()));
    }
  }

  esimd::simd<float, kSub * 16> c0(0.f), c1(0.f);
  mhc_esimd::dpas_fn_dots<kSub, true>(fn_vnni, static_cast<int>(K), kcol, r_lo, r_hi, c0, c1);

  esimd::barrier();
  for (int rb = 0; rb < live; ++rb) {
    esimd::simd<float, 32> my(0.f);
    my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
    my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
    my[kMhcMixes] = ss[rb];
    esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kSub + rb) * 32) * static_cast<uint32_t>(sizeof(float)),
                                      my);
  }
  esimd::barrier();

  if (lid < live) {
    esimd::simd<float, 32> sum =
        esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32) * static_cast<uint32_t>(sizeof(float)));
#pragma unroll
    for (int i = 1; i < kWg; ++i)
      sum += esimd::slm_block_load<float, 32>(
          static_cast<uint32_t>((i * kSub + lid) * 32) * static_cast<uint32_t>(sizeof(float)));
    const size_t rpart = static_cast<size_t>(rs + lid) * static_cast<size_t>(KC) * static_cast<size_t>(kNP);
    mhc_esimd::store_part25(part + rpart + static_cast<size_t>(kc) * static_cast<size_t>(kNP), sum, kPubPart);
    float ss_r = 0.f;
#pragma unroll
    for (int q_i = 0; q_i < kQtr; ++q_i)
      ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(lid * kQtr + q_i) * 4u);
    esimd::block_store<float, 1>(ss_buf + static_cast<size_t>(rs + lid) * ss_stride + static_cast<size_t>(kc),
                                 esimd::simd<float, 1>(ss_r), kPubPart);
  }
}

template <int KC>
inline void finish_subblock_small(int kc, int lid, int st, int qtr, int live, size_t H, size_t K, size_t h0,
                                  size_t kcol, bf16 *res, const bf16 *fn_vnni, const MhcMix *mix, float *part,
                                  float *ss_buf, size_t ss_stride, esimd::simd<float, kChunk> &kept0,
                                  esimd::simd<float, kChunk> &kept1) SYCL_ESIMD_FUNCTION {
  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  const size_t st_off = static_cast<size_t>(st) * H + h0;
  esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
  esimd::simd<float, kSub> ss(0.f);
  for (int rb = 0; rb < live; ++rb) {
    const size_t rbase = static_cast<size_t>(rb) * K;
    const esimd::simd<float, kChunk> bv = esimd::slm_block_load<bf16, kChunk>(
        kSlmBv + static_cast<uint32_t>((rb * kQtr + qtr) * kChunk) * static_cast<uint32_t>(sizeof(bf16)));
    const MhcMix &m = mix[rb];
    const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk) * static_cast<uint32_t>(sizeof(bf16));
    const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] + a1 * m.comb[st * kS + 1] +
                                          a2 * m.comb[st * kS + 2] + a3 * m.comb[st * kS + 3];
    esimd::simd<bf16, kChunk> rb_v = va;
    esimd::block_store<bf16, kChunk>(res + rbase + st_off, rb_v);
    esimd::slm_block_store<bf16, kChunk>(
        kSlmPostHalf +
            static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk) * static_cast<uint32_t>(sizeof(bf16)),
        rb_v);
    r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
    r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
    const esimd::simd<float, kChunk> rf = rb_v;
    ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
  }
  esimd::barrier();

  if (st < live) {
    const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(st) * 16u);
    const uint32_t sbase =
        kSlmPostHalf + static_cast<uint32_t>((st * kQtr + qtr) * kS * kChunk) * static_cast<uint32_t>(sizeof(bf16));
    const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                          static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
    kept0 = mv;
    esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(st * kQtr + qtr) * 4u,
                                   esimd::reduce<float>(mv * mv, std::plus<>()));
  }
  const int rb1 = kS + st;
  if (rb1 < live) {
    const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(rb1) * 16u);
    const uint32_t sbase =
        kSlmPostHalf + static_cast<uint32_t>((rb1 * kQtr + qtr) * kS * kChunk) * static_cast<uint32_t>(sizeof(bf16));
    const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
    const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                          static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
    kept1 = mv;
    esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(rb1 * kQtr + qtr) * 4u,
                                   esimd::reduce<float>(mv * mv, std::plus<>()));
  }

  esimd::simd<float, kSub * 16> c0(0.f), c1(0.f);
  mhc_esimd::dpas_fn_dots<kSub, true>(fn_vnni, static_cast<int>(K), kcol, r_lo, r_hi, c0, c1);

  esimd::barrier();
  for (int rb = 0; rb < live; ++rb) {
    esimd::simd<float, 32> my(0.f);
    my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
    my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
    my[kMhcMixes] = ss[rb];
    esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kSub + rb) * 32) * static_cast<uint32_t>(sizeof(float)),
                                      my);
  }
  esimd::barrier();

  if (lid < live) {
    esimd::simd<float, 32> sum =
        esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32) * static_cast<uint32_t>(sizeof(float)));
#pragma unroll
    for (int i = 1; i < kWg; ++i)
      sum += esimd::slm_block_load<float, 32>(
          static_cast<uint32_t>((i * kSub + lid) * 32) * static_cast<uint32_t>(sizeof(float)));
    const size_t rpart = static_cast<size_t>(lid) * static_cast<size_t>(KC) * static_cast<size_t>(kNP);
    mhc_esimd::store_part25(part + rpart + static_cast<size_t>(kc) * static_cast<size_t>(kNP), sum, kPubPart);
    float ss_r = 0.f;
#pragma unroll
    for (int q_i = 0; q_i < kQtr; ++q_i)
      ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(lid * kQtr + q_i) * 4u);
    esimd::block_store<float, 1>(ss_buf + static_cast<size_t>(lid) * ss_stride + static_cast<size_t>(kc),
                                 esimd::simd<float, 1>(ss_r), kPubPart);
  }
}

template <int KC>
inline bool epilogue_mix_and_xr(int kc, int lid, int rows, size_t H, size_t K, int iters, float eps, float neps,
                                const float *base, const float *scale, MhcMix *mix, float *part, const float *ss_buf,
                                size_t ss_stride, uint32_t *count, uint64_t wait_cycles,
                                uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
  if (!mhc_esimd::coop_arrive_wait(lid, static_cast<uint32_t>(KC), count, kSlmFlag, wait_cycles)) {
    if (lid == 0) error[0] = 1u;
    return false;
  }

  // Phase 2A: parallel Sinkhorn, row r on WG r % KC (rows <= 64: at most two rows per WG).
  for (int r = kc; r < rows; r += KC) {
    const size_t rpart = static_cast<size_t>(r) * static_cast<size_t>(KC) * static_cast<size_t>(kNP);
    const int kc0 = lid * KC / kWg;
    const int kc1 = (lid + 1) * KC / kWg;
    esimd::simd<float, 32> psum(0.f);
    for (int i = kc0; i < kc1; ++i)
      psum += mhc_esimd::load_part25(part + rpart + static_cast<size_t>(i) * static_cast<size_t>(kNP), kRdPart);
    esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32) * static_cast<uint32_t>(sizeof(float)), psum);
    esimd::barrier();
    if (lid == 0) {
      esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
#pragma unroll
      for (int i = 1; i < kWg; ++i)
        co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32) * static_cast<uint32_t>(sizeof(float)));
      (void)mhc_esimd::finish_mix_row(co, static_cast<int>(K), iters, false, eps, neps, base, scale, mix, nullptr, r);
    }
    if (r + KC < rows) esimd::barrier();
  }

  // Phase 2B: all KC WGs normalize and store x in parallel (kept0/kept1 for rows<=8, L1-resident res for rows=9..64).
  for (int r = lid; r < rows; r += kWg) {
    const float *rss = ss_buf + static_cast<size_t>(r) * ss_stride;
    float ss_tot = esimd::reduce<float>(esimd::block_load<float, 32>(rss, kRdPart), std::plus<>());
    if constexpr (KC == 40)
      ss_tot += esimd::reduce<float>(esimd::block_load<float, 8>(rss + 32u, kRdPart), std::plus<>());
    const float xr = static_cast<float>(
        esimd::div_ieee(esimd::simd<float, 1>(1.f),
                        esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0]);
    esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(r) * 4u, xr);
  }
  esimd::barrier();
  return true;
}

template <int KC>
inline void finish_epilogue_small(int kc, int lid, int st, int rows, size_t H, size_t K, size_t h0, int iters,
                                  float eps, float neps, const float *base, const float *scale, const float *norm_w,
                                  bf16 *x, MhcMix *mix, float *part, const float *ss_buf, size_t ss_stride,
                                  uint32_t *count, uint64_t wait_cycles, uint32_t *error,
                                  const esimd::simd<float, kChunk> kept0,
                                  const esimd::simd<float, kChunk> kept1) SYCL_ESIMD_FUNCTION {
  if (!epilogue_mix_and_xr<KC>(kc, lid, rows, H, K, iters, eps, neps, base, scale, mix, part, ss_buf, ss_stride, count,
                               wait_cycles, error))
    return;

  const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
  if (st < rows) {
    const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(st) * 4u);
    esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(st) * H + h0,
                                     esimd::simd<bf16, kChunk>((kept0 * xr) * nw));
  }
  const int rb1 = kS + st;
  if (rb1 < rows) {
    const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(rb1) * 4u);
    esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(rb1) * H + h0,
                                     esimd::simd<bf16, kChunk>((kept1 * xr) * nw));
  }

  mhc_esimd::coop_depart_reset(lid, static_cast<uint32_t>(KC), count);
}

template <int KC>
inline void finish_epilogue_wide(int kc, int lid, int st, int rows, size_t H, size_t K, size_t h0, int iters, float eps,
                                 float neps, const float *base, const float *scale, const float *norm_w,
                                 const bf16 *res, bf16 *x, MhcMix *mix, float *part, const float *ss_buf,
                                 size_t ss_stride, uint32_t *count, uint64_t wait_cycles,
                                 uint32_t *error) SYCL_ESIMD_FUNCTION {
  if (!epilogue_mix_and_xr<KC>(kc, lid, rows, H, K, iters, eps, neps, base, scale, mix, part, ss_buf, ss_stride, count,
                               wait_cycles, error))
    return;

  const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
  const size_t h2 = static_cast<size_t>(2) * H;
  const size_t h3 = static_cast<size_t>(3) * H;
  for (int r = st; r < rows; r += kS) {
    const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r) * 16u);
    const size_t rbase = static_cast<size_t>(r) * K + h0;
    const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase);
    const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
    const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + h2);
    const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + h3);
    const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                          static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
    const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(r) * 4u);
    esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(r) * H + h0, esimd::simd<bf16, kChunk>((mv * xr) * nw));
  }

  mhc_esimd::coop_depart_reset(lid, static_cast<uint32_t>(KC), count);
}
}  // namespace mpk128

// Fused 40-WG (H=5120) / 32-WG (H=4096) Copy-Engine intra-socket AG + mhc_post_pre cooperative MPK kernel
// for wide decode trees (R=12..32 on TP4 and R=16..32 on TP8). Saturates all 32 Xe2 cores, overlaps res and
// prev.pre preload with Copy-Engine AG flight, and keeps peak GRFs <= 56 (0 B IGC spill).
template <int KC>
sycl::event oct_ce_ag_mhc_post_pre_mpk_launch(sycl::queue &q, int own_rank, int rows, size_t stripes,
                                              const uint8_t *recv_base, size_t peer_stride_bytes,
                                              const uint32_t *ce_flags_own, uint32_t ag_seq, const uint32_t *ag_cnt_ptr,
                                              uint64_t wait_cycles, uint32_t *error, float *ss_buf, size_t ss_stride,
                                              bf16 *block_out, const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  static_assert(KC == 32 || KC == 40, "oct_ce_ag_mhc_post_pre_mpk: KC must be 32 (H=4096) or 40 (H=5120)");
  constexpr int N = mail::kMailMsgWords;
  const MhcShape s = mhc.shape;
  const size_t H = static_cast<size_t>(s.hidden), K = static_cast<size_t>(s.width());
  const int iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  float *part = mhc.scratch.part;
  uint32_t *count = mhc.scratch.count;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<OctCeAgMhcPostPreMpkK<KC>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * mpk128::kWg, mpk128::kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<mpk128::kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid >> 2, qtr = lid & 3;
          const size_t col128 = static_cast<size_t>(kc) * static_cast<size_t>(N);
          const size_t h0 = col128 + static_cast<size_t>(qtr) * static_cast<size_t>(mpk128::kChunk);
          const size_t kcol = static_cast<size_t>(st) * H + h0;
          const int owner = kc & 3;
          const int lane = kc >> 2;
          const bool is_owner = owner == own_rank;
          const int live0 = rows < mpk128::kSub ? rows : mpk128::kSub;

          // Overlap prev.pre snapshot and sub-block 0 res preload with Copy-Engine AG flight.
          mpk128::load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);

          if (lid == 0) {
            const uint32_t want = hop3::ce_resolve_want(ag_cnt_ptr, ag_seq);
            const bool ok = hop3::wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
            esimd::slm_scalar_store<uint32_t>(mpk128::kSlmFlag, ok ? 1u : 0u);
          }
          esimd::barrier();
          if (esimd::slm_scalar_load<uint32_t>(mpk128::kSlmFlag) == 0u) return;

#pragma unroll 1
          for (int rs = 0; rs < rows; rs += mpk128::kSub) {
            const int live = rows - rs < mpk128::kSub ? rows - rs : mpk128::kSub;
            if (rs > 0) {
              esimd::barrier();
              mpk128::load_subblock_res(rs, live, st, qtr, H, K, h0, res);
            }
            if (lid < live) {
              const int row = rs + lid;
              const size_t full = static_cast<size_t>(row) * H + col128;
              esimd::simd<bf16, N> bv128;
              if (is_owner) {
                bv128 = esimd::block_load<bf16, N>(block_out + full);
              } else {
                const int d = owner ^ own_rank;
                const size_t local_at =
                    (static_cast<size_t>(row) * stripes + static_cast<size_t>(lane)) * static_cast<size_t>(N);
                const uint32_t *src =
                    reinterpret_cast<const uint32_t *>(recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes) +
                    local_at / 2u;
                const esimd::simd<uint32_t, N / 2> words = esimd::block_load<uint32_t, N / 2>(src, split::kPeerLdUc);
                bv128 = mail::unpack_bf16<N>(words);
                bv128.copy_to(block_out + full);
              }
              esimd::slm_block_store<bf16, N>(
                  mpk128::kSlmBv + static_cast<uint32_t>(lid) * static_cast<uint32_t>(N * sizeof(bf16)), bv128);
            }
            esimd::barrier();
            mpk128::finish_subblock_wide<KC>(kc, lid, st, qtr, rs, live, H, K, h0, kcol, res, fn_vnni, mix, part,
                                             ss_buf, ss_stride);
          }

          mpk128::finish_epilogue_wide<KC>(kc, lid, st, rows, H, K, h0, iters, eps, neps, base, scale, norm_w, res, x,
                                           mix, part, ss_buf, ss_stride, count, wait_cycles, error);
        });
  });
}

sycl::event hop3::ce_ag_mhc_post_pre_mpk(sycl::queue &q, int own_rank, int rows, size_t stripes,
                                         const uint8_t *recv_base, size_t peer_stride_bytes,
                                         const uint32_t *ce_flags_own, uint32_t ag_seq, const uint32_t *ag_cnt_ptr,
                                         uint64_t wait_cycles, uint32_t *error, float *ss_buf, size_t ss_stride,
                                         bf16 *block_out, const MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  if (mhc.shape.hidden == 5120)
    return oct_ce_ag_mhc_post_pre_mpk_launch<40>(q, own_rank, rows, stripes, recv_base, peer_stride_bytes, ce_flags_own,
                                                 ag_seq, ag_cnt_ptr, wait_cycles, error, ss_buf, ss_stride, block_out,
                                                 mhc, fn_vnni);
  return oct_ce_ag_mhc_post_pre_mpk_launch<32>(q, own_rank, rows, stripes, recv_base, peer_stride_bytes, ce_flags_own,
                                               ag_seq, ag_cnt_ptr, wait_cycles, error, ss_buf, ss_stride, block_out,
                                               mhc, fn_vnni);
}

// The decode all-gather as the block of mhc_post_pre's 9..64-row kernel: this card's stripes from out, the other three
// cards' stripes from their copies in recv. take() also writes them to out.
struct hop3::CeBlockSource {
  int rank;
  size_t stripes;
  const uint8_t *recv;
  size_t peer_stride;
  const uint32_t *flags;
  uint32_t seq;
  const uint32_t *cnt;
  uint64_t wait_cycles;
  uint32_t *error;
  bf16 *out;
  size_t hidden;

  bool wait() const SYCL_ESIMD_FUNCTION {
    return wait_ce_flags(flags, rank, ce_resolve_want(cnt, seq), wait_cycles, error);
  }
  esimd::simd<bf16, 32> take(int row, int col) const SYCL_ESIMD_FUNCTION {
    constexpr int N = mail::kMailMsgWords;
    constexpr auto kLd = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
    const int stripe = col / N, owner = stripe & 3;
    bf16 *dst = out + static_cast<size_t>(row) * hidden + static_cast<size_t>(col);
    if (owner == rank) return esimd::block_load<bf16, 32>(dst);
    const size_t at = (static_cast<size_t>(row) * stripes + static_cast<size_t>(stripe >> 2)) * static_cast<size_t>(N) +
                      static_cast<size_t>(col % N);
    const uint32_t *from =
        reinterpret_cast<const uint32_t *>(recv + static_cast<size_t>((owner ^ rank) - 1) * peer_stride) + at / 2u;
    const esimd::simd<uint32_t, 16> words = esimd::block_load<uint32_t, 16>(from, kLd);
    const esimd::simd<bf16, 32> v = mail::unpack_bf16<32>(words);
    v.copy_to(dst);
    return v;
  }
};

sycl::event hop3::ce_ag_mhc_post_pre_mid(sycl::queue &q, int own_rank, int rows, size_t stripes,
                                         const uint8_t *recv_base, size_t peer_stride_bytes,
                                         const uint32_t *ce_flags_own, uint32_t ag_seq, const uint32_t *ag_cnt_ptr,
                                         uint64_t wait_cycles, uint32_t *error, bf16 *block_out,
                                         const MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  const CeBlockSource src{own_rank, stripes, recv_base, peer_stride_bytes, ce_flags_own, ag_seq, ag_cnt_ptr,
                          wait_cycles, error, block_out, static_cast<size_t>(mhc.shape.hidden)};
  return mhc_esimd::pre_esimd_lag_mpk_mid<true, true>(q, mhc.shape, rows, mhc.res, block_out, mhc.weights, fn_vnni,
                                                      mhc.scratch, mhc.norm_w, mhc.x, mhc.mix, mhc.prev, src);
}

// Fused 1-launch TP8 striped Hop-3 WaitAdd + intra-quad AG + mhc_post_pre cooperative MPK kernel (R=2..32).
// Eliminates the separate mhc_post_pre launch and block_out global round-trip, overlaps DMA wait with res preload.
template <int KC, bool I8, bool SMALL>
sycl::event oct_dma_rs_ag_mhc_post_pre_mpk_launch(sycl::queue &q, const hop3::Plan &plan, const PairWire &wire,
                                                  const float *local_in, const float *remote_in, bool local_is_lo,
                                                  float *ss_scratch, bf16 *block_out, const hop3::MhcPostPreArgs &mhc,
                                                  const bf16 *fn_vnni, bool wait_local_copy = false) {
  static_assert(KC == 32 || KC == 40, "oct_dma_rs_ag_mhc_post_pre_mpk: KC must be 32 (H=4096) or 40 (H=5120)");
  constexpr int N = mail::kMailMsgWords;
  constexpr size_t kSsStride = 64u;
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const mail::QuadPeers qp = mail::intra_quad_peers(wire.quad);
  const uint32_t *own_flag = d.flags[card];
  uint32_t *peer_flag = d.flags[peer];
  uint32_t *sent = d.sent;
  uint32_t *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const bool packed = plan.format == hop3::Format::bf16;
  const int rows = plan.tokens();
  const size_t stripes = static_cast<size_t>(plan.width() / N);
  const uint32_t zero = static_cast<uint32_t>(plan.rows < 0);

  const MhcShape s = mhc.shape;
  const size_t H = static_cast<size_t>(s.hidden), K = static_cast<size_t>(s.width());
  const int iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  float *part = mhc.scratch.part;
  uint32_t *count = mhc.scratch.count;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<OctDmaRsAgMhcPostPreMpkK<KC, I8, SMALL>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * mpk128::kWg, mpk128::kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<mpk128::kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid >> 2, qtr = lid & 3;
          const size_t col128 = static_cast<size_t>(kc) * static_cast<size_t>(N);
          const size_t h0 = col128 + static_cast<size_t>(qtr) * static_cast<size_t>(mpk128::kChunk);
          const size_t kcol = static_cast<size_t>(st) * H + h0;
          const bool is_owner = (kc & 3) == qp.rank;
          const int lane = kc >> 2;
          const int live0 = rows < mpk128::kSub ? rows : mpk128::kSub;

          if (wait_local_copy) {
            // Eager overlap: all KC WGs preload res and prev.pre into SLM in parallel with cross-socket cq->memcpy,
            // then is_owner lid==0 waits for the Copy Engine completion mirror sent[kCopyDoneOff] before notifying peer.
            mpk128::load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
            if (is_owner) {
              if (lid == 0) {
                constexpr auto kRdSentL2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                             esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                                             esimd::alignment<4>};
                const uint32_t want =
                    static_cast<uint32_t>(esimd::block_load<uint32_t, 1>(sent + hop3::kSlice0EpochOff, kRdSentL2)[0]);
                bool local_ok = hop3::ready(
                    static_cast<uint32_t>(esimd::block_load<uint32_t, 1>(sent + hop3::kCopyDoneOff, kRdSentL2)[0]),
                    want);
                if (!local_ok) {
                  const uint64_t t0 = esimd::rdtsc();
                  do {
                    const uint64_t t1 = esimd::rdtsc();
                    while (esimd::rdtsc() - t1 < hop3::kL2SpinBackoff) {
                    }
                    local_ok = hop3::ready(
                        static_cast<uint32_t>(esimd::block_load<uint32_t, 1>(sent + hop3::kCopyDoneOff, kRdSentL2)[0]),
                        want);
                  } while (!local_ok && esimd::rdtsc() - t0 <= wait_cycles);
                }
                const bool ready =
                    local_ok && oct_notify_wait(sent + hop3::kSlice0EpochOff, sent + hop3::kSlice0ClaimOff,
                                                sent + hop3::kSlice0DoneOff, peer_flag, own_flag, wait_cycles,
                                                mpk128::NoPrewarm{});
                if (!ready) error[0] = 1u;
                esimd::slm_scalar_store<uint32_t>(mpk128::kSlmFlag, ready);
              }
            } else if (lid == 0) {
              esimd::slm_scalar_store<uint32_t>(mpk128::kSlmFlag, 1u);
            }
          } else if (is_owner) {
            if (lid != 0) {
              mpk128::load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
            } else {
              const bool ready = mpk128::oct_notify_wait_prewarm_r0(
                  sent + hop3::kSlice0EpochOff, sent + hop3::kSlice0ClaimOff, sent + hop3::kSlice0DoneOff, peer_flag,
                  own_flag, wait_cycles, lid, rows, live0, st, qtr, H, K, h0, prev, res);
              if (!ready) error[0] = 1u;
              esimd::slm_scalar_store<uint32_t>(mpk128::kSlmFlag, ready);
            }
          } else {
            mpk128::load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);
            if (lid == 0) esimd::slm_scalar_store<uint32_t>(mpk128::kSlmFlag, 1u);
          }
          esimd::barrier();
          if (!esimd::slm_scalar_load<uint32_t>(mpk128::kSlmFlag)) return;

          if constexpr (SMALL) {
            esimd::simd<float, mpk128::kChunk> kept0(0.f), kept1(0.f);
            mpk128::oct_dma_exchange_subblock<I8>(plan, qp, local_in, remote_in, local_is_lo, packed, zero, is_owner,
                                                  kc, lane, lid, 0, rows, stripes, wait_cycles, error, block_out);
            esimd::barrier();
            mpk128::finish_subblock_small<KC>(kc, lid, st, qtr, rows, H, K, h0, kcol, res, fn_vnni, mix, part,
                                              ss_scratch, kSsStride, kept0, kept1);
            mpk128::finish_epilogue_small<KC>(kc, lid, st, rows, H, K, h0, iters, eps, neps, base, scale, norm_w, x,
                                              mix, part, ss_scratch, kSsStride, count, wait_cycles, error, kept0,
                                              kept1);
          } else {
#pragma unroll 1
            for (int rs = 0; rs < rows; rs += mpk128::kSub) {
              const int live = rows - rs < mpk128::kSub ? rows - rs : mpk128::kSub;
              if (rs > 0) {
                esimd::barrier();
                mpk128::load_subblock_res(rs, live, st, qtr, H, K, h0, res);
              }
              mpk128::oct_dma_exchange_subblock<I8>(plan, qp, local_in, remote_in, local_is_lo, packed, zero, is_owner,
                                                    kc, lane, lid, rs, live, stripes, wait_cycles, error, block_out);
              esimd::barrier();
              mpk128::finish_subblock_wide<KC>(kc, lid, st, qtr, rs, live, H, K, h0, kcol, res, fn_vnni, mix, part,
                                               ss_scratch, kSsStride);
            }
            mpk128::finish_epilogue_wide<KC>(kc, lid, st, rows, H, K, h0, iters, eps, neps, base, scale, norm_w, res, x,
                                             mix, part, ss_scratch, kSsStride, count, wait_cycles, error);
          }
        });
  });
}

// Fused 1-launch TP4 intra-socket AllReduce + mhc_post_pre cooperative MPK kernel (R=1..32, H=4096/5120).
// R=1 uses 64-col butterfly on lid=0..1 (80 threads, bit-exact with pair_reduce); R=2..32 runs 128-col striped_sum
// in <=8-row sub-blocks (<=320 <= 512 concurrent P2P threads -> 0 deadlock, 2x less P2P traffic at R=13..32).
template <int KC, bool B16, bool SMALL>
sycl::event quad_reduce_mhc_post_pre_mpk_launch(sycl::queue &q, int rows, int n, const float *part_in,
                                                const PairWire &wire, int parity, bf16 *block_out,
                                                const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  static_assert(KC == 32 || KC == 40, "quad_reduce_mhc_post_pre_mpk: KC must be 32 (H=4096) or 40 (H=5120)");
  constexpr int N = mail::kMailMsgWords;
  constexpr size_t kSsStride = static_cast<size_t>(KC);
  const mail::QuadPeers qp = mail::quad_peers(wire.quad);
  const size_t hop_words = pair_hop_words(n);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);

  const MhcShape s = mhc.shape;
  const size_t H = static_cast<size_t>(s.hidden), K = static_cast<size_t>(s.width());
  const int iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  float *part = mhc.scratch.part;
  // rows + mpk_spare_rows(rows) <= s.rows_cap guarantees trailing sc.part rows hold >= rows * KC floats for ss_x.
  float *ss_buf = part + static_cast<size_t>(rows) * static_cast<size_t>(KC) * static_cast<size_t>(mpk128::kNP);
  uint32_t *count = mhc.scratch.count;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<QuadReduceMhcPostPreMpkK<KC, B16, SMALL>>(
        sycl::nd_range<1>(static_cast<size_t>(KC) * mpk128::kWg, mpk128::kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<mpk128::kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid >> 2, qtr = lid & 3;
          const size_t col128 = static_cast<size_t>(kc) * static_cast<size_t>(N);
          const size_t h0 = col128 + static_cast<size_t>(qtr) * static_cast<size_t>(mpk128::kChunk);
          const size_t kcol = static_cast<size_t>(st) * H + h0;
          const int live0 = rows < mpk128::kSub ? rows : mpk128::kSub;

          mpk128::load_prewarm_r0(lid, rows, live0, st, qtr, H, K, h0, prev, res);

          if constexpr (SMALL) {
            esimd::simd<float, mpk128::kChunk> kept0(0.f), kept1(0.f);
            mpk128::quad_exchange_subblock<B16>(rows, H, col128, parity, hop_words, qp, part_in, wait_cycles, error,
                                                zero, lid, 0, rows, block_out);
            esimd::barrier();
            mpk128::finish_subblock_small<KC>(kc, lid, st, qtr, rows, H, K, h0, kcol, res, fn_vnni, mix, part, ss_buf,
                                              kSsStride, kept0, kept1);
            mpk128::finish_epilogue_small<KC>(kc, lid, st, rows, H, K, h0, iters, eps, neps, base, scale, norm_w, x,
                                              mix, part, ss_buf, kSsStride, count, wait_cycles, error, kept0, kept1);
          } else {
#pragma unroll 1
            for (int rs = 0; rs < rows; rs += mpk128::kSub) {
              const int live = rows - rs < mpk128::kSub ? rows - rs : mpk128::kSub;
              if (rs > 0) {
                esimd::barrier();
                mpk128::load_subblock_res(rs, live, st, qtr, H, K, h0, res);
              }
              mpk128::quad_exchange_subblock<B16>(rows, H, col128, parity, hop_words, qp, part_in, wait_cycles, error,
                                                  zero, lid, rs, live, block_out);
              esimd::barrier();
              mpk128::finish_subblock_wide<KC>(kc, lid, st, qtr, rs, live, H, K, h0, kcol, res, fn_vnni, mix, part,
                                               ss_buf, kSsStride);
            }
            mpk128::finish_epilogue_wide<KC>(kc, lid, st, rows, H, K, h0, iters, eps, neps, base, scale, norm_w, res, x,
                                             mix, part, ss_buf, kSsStride, count, wait_cycles, error);
          }
        });
  });
}

sycl::event reduce_quad_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire,
                                     int parity, bf16 *block_out, const hop3::MhcPostPreArgs &mhc) {
  check_quad(wire.quad, "pair_reduce_mhc_post_pre");
  const int p = parity & 1;
  const int H = mhc.shape.hidden;
  const int live_tok = wire.quad.dma.live_tokens;
  const bool valid_mhc = mhc.res && mhc.x && mhc.mix && mhc.weights.fn && mhc.weights.base && mhc.weights.scale &&
                         mhc.scratch.part && mhc.scratch.count && H > 0 && (n % H == 0);
  if (valid_mhc && block_out != nullptr && hop3::can_fuse_quad_prefill_ce_mhc(wire.quad.cards, rows, live_tok, mhc.shape) &&
      mhc_esimd::cache_enabled()) {
    const bf16 *fn_vnni = mhc_esimd::cached_fn_vnni(q, mhc.shape.width(), mhc.weights.fn);
    if (fn_vnni != nullptr) {
      const bool b16 = wire.bf16 || hop3::policy().quad_bf16(n);
      sycl::event ce_ev;
      if (try_reduce_quad_ce(q, rows, n, part, wire.quad, wire.wait_cycles, wire.error, b16, kM, n, p, block_out, &ce_ev,
                             live_tok, H, &mhc, fn_vnni))
        return ce_ev;
    }
  }
  const bool can_fuse = valid_mhc && n == H &&
                        hop3::can_fuse_quad_decode_mhc_mpk(wire.quad.cards, rows, mhc.shape, mhc.norm_w) &&
                        mhc_esimd::cache_enabled() && mhc_esimd::has_32_xe_cores(q);
  const bf16 *fn_vnni = can_fuse ? mhc_esimd::cached_fn_vnni(q, mhc.shape.width(), mhc.weights.fn) : nullptr;
  if (fn_vnni != nullptr) {
    hop3::ce_clean_dirty_inbox(q, wire.quad, pair_wire_words(n, wire.quad.cards), wire.wait_cycles, wire.error);
    const bool b16 = wire.bf16 || hop3::policy().quad_bf16(n);
    const bool small = rows <= mpk128::kSub;
    auto launch = [&]<int KC, bool B16>() {
      return small ? quad_reduce_mhc_post_pre_mpk_launch<KC, B16, true>(q, rows, n, part, wire, p, block_out, mhc, fn_vnni)
                   : quad_reduce_mhc_post_pre_mpk_launch<KC, B16, false>(q, rows, n, part, wire, p, block_out, mhc, fn_vnni);
    };
    if (mhc.shape.hidden == 5120) return b16 ? launch.template operator()<40, true>() : launch.template operator()<40, false>();
    return b16 ? launch.template operator()<32, true>() : launch.template operator()<32, false>();
  }
  pair_reduce(q, rows, n, part, &wire, p, block_out);
  const int max_tokens = rows * (n / H);
  const int tokens = (live_tok > 0 && live_tok < max_tokens) ? live_tok : max_tokens;
  return mhc_post_pre(q, mhc.shape, tokens, mhc.res, block_out, mhc.weights, mhc.scratch, mhc.norm_w, mhc.x, mhc.mix,
                      mhc.prev)
      .done;
}

// Per-(ze_context, ze_device) dedicated Level Zero hardware Copy Engine queue (matches Fabric::copy(c) ordinal).
// Immortal cache avoids destroying command lists after Fabric destroys ze_context at process exit.
namespace {
struct CopyQueueKey {
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  bool operator==(const CopyQueueKey &o) const = default;
};
struct CopyQueueKeyHash {
  size_t operator()(const CopyQueueKey &k) const noexcept {
    return (reinterpret_cast<uintptr_t>(k.ctx) * 11400714819323198485ull) ^
           (reinterpret_cast<uintptr_t>(k.dev) >> 4);
  }
};
struct CopyQueueEntry {
  sycl::context sctx;
  sycl::queue *queue = nullptr;
};
struct CopyQueueCache {
  std::mutex mu;
  std::unordered_map<CopyQueueKey, CopyQueueEntry, CopyQueueKeyHash> map;
};
CopyQueueCache &copy_queue_cache() {
  static auto *cache = new CopyQueueCache();
  return *cache;
}

template <typename Q>
bool queue_is_recording(Q &q) {
  if constexpr (requires { q.ext_oneapi_get_state(); }) {
    return q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
  } else {
    return false;
  }
}

sycl::event copy_add_mhc_post_pre_impl(sycl::queue &q, const hop3::Plan &plan, const PairWire &wire, float *send,
                                       bf16 *block_out, const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  if (fn_vnni != nullptr) {
    const OctDma &d = wire.quad.dma;
    const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
    const bool local_is_lo = wire.quad.card < 4;
    const bool i8 = plan.format == hop3::Format::i8;
    // The peer's VRAM address goes exclusively to the copy engine.
    hop3::copy_to_peer(q, plan.receive(d.buf[peer]), send, plan.bytes());
    const auto inputs = plan.add_inputs(send, plan.receive(d.buf[card]), wire.quad.card);
    const bool wg20 = mhc.shape.hidden == 5120;
    const bool lag_mpk = wg20 && mhc.shape.lag_pre && mhc.shape.rows_cap >= 2 && mhc_esimd::has_32_xe_cores(q);
    auto launch = [&]<int BR, int WG, bool LAG_MPK>() {
      if (i8)
        return oct_dma_wait_add_mhc_post_pre_launch<BR, WG, true, LAG_MPK>(
            q, plan, inputs.lo, inputs.hi, local_is_lo, d.flags[card], d.flags[peer], d.sent, wire.wait_cycles,
            wire.error, block_out, mhc, fn_vnni);
      return oct_dma_wait_add_mhc_post_pre_launch<BR, WG, false, LAG_MPK>(
          q, plan, inputs.lo, inputs.hi, local_is_lo, d.flags[card], d.flags[peer], d.sent, wire.wait_cycles,
          wire.error, block_out, mhc, fn_vnni);
    };
    if (plan.rows == 1) {
      if (lag_mpk) return launch.template operator()<1, mhc_esimd::kWg5120, true>();
      return wg20 ? launch.template operator()<1, mhc_esimd::kWg5120, false>()
                  : launch.template operator()<1, mhc_esimd::kWg, false>();
    }
    if (plan.rows <= 4) {
      if (lag_mpk) return launch.template operator()<4, mhc_esimd::kWg5120, true>();
      return wg20 ? launch.template operator()<4, mhc_esimd::kWg5120, false>()
                  : launch.template operator()<4, mhc_esimd::kWg, false>();
    }
    if (lag_mpk) return launch.template operator()<8, mhc_esimd::kWg5120, true>();
    return wg20 ? launch.template operator()<8, mhc_esimd::kWg5120, false>()
                : launch.template operator()<8, mhc_esimd::kWg, false>();
  }
  hop3::copy_add(q, plan, wire, send, block_out);
  return mhc_post_pre(q, mhc.shape, plan.rows, mhc.res, block_out, mhc.weights, mhc.scratch, mhc.norm_w, mhc.x,
                      mhc.mix, mhc.prev)
      .done;
}
}  // namespace

namespace {
// Prints one [WIREHOP] line for each folded eight-card sum. Its own thread polls the events, so no submission waits.
class HopReport {
 public:
  void add(int card, int tokens, bool mhc, hop3::HopLaunches launches) {
    std::lock_guard<std::mutex> lk(mu_);
    calls_[static_cast<size_t>(card)].push_back({tokens, mhc, std::move(launches)});
    if (!printer_.joinable()) printer_ = std::jthread([this](std::stop_token stop) { run(stop); });
  }

 private:
  struct Call {
    int tokens = 0;
    bool mhc = false;
    hop3::HopLaunches launches;
  };
  using Set = std::array<Call, kWireOctMax>;  // the same sum on every card
  using Times = std::array<double, hop3::kHops + 2>;  // us per token: the hops, the gaps between launches, the total

  void run(std::stop_token stop) {
    try {
      for (int index = 0;;) {
        Set set;
        if (take(set)) print(index++, set);
        else if (stop.stop_requested()) return;
        else std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "[KPROF] [WIREHOP] stopped: %s\n", e.what());
    }
  }

  bool take(Set &set) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &card : calls_)
      if (card.empty() || card.front().launches.back().second.get_info<sycl::info::event::command_execution_status>() !=
                              sycl::info::event_command_status::complete)
        return false;
    for (size_t c = 0; c < set.size(); ++c) {
      set[c] = std::move(calls_[c].front());
      calls_[c].pop_front();
    }
    return true;
  }

  void print(int index, const Set &set) {
    namespace ep = sycl::info::event_profiling;
    std::array<Times, kWireOctMax> us{};
    for (size_t c = 0; c < set.size(); ++c) {
      const auto &launches = set[c].launches;
      const double scale = 1e-3 / set[c].tokens;
      const uint64_t begin = launches.front().second.get_profiling_info<ep::command_start>();
      if (c == 0 && index == 0) begin_ = begin;
      if (c == 0) begin_ms_ = static_cast<double>(begin - begin_) * 1e-6;
      double busy = 0.0;
      for (const auto &[hop, ev] : launches) {
        const double t = scale * static_cast<double>(ev.get_profiling_info<ep::command_end>() -
                                                     ev.get_profiling_info<ep::command_start>());
        us[c][static_cast<size_t>(hop)] += t;
        busy += t;
      }
      const double total =
          scale * static_cast<double>(launches.back().second.get_profiling_info<ep::command_end>() - begin);
      us[c][hop3::kHops] = total - busy;
      us[c][hop3::kHops + 1] = total;
    }
    std::string line = "[KPROF] [WIREHOP] call=" + std::to_string(index) + " t_ms=" + std::to_string(begin_ms_) +
                       " tokens=" + std::to_string(set[0].tokens) + " mhc=" + std::to_string(set[0].mhc);
    const auto group = [&](const char *name, const Times &t) {
      char text[200];
      std::snprintf(text, sizeof text,
                    " | %s total_us_per_tok=%.2f hop1_rs=%.2f hop1_take=%.2f hop3_cross=%.2f add_ag_send=%.2f "
                    "ag_take_mhc=%.2f gap=%.2f",
                    name, t[6], t[0], t[1], t[2], t[3], t[4], t[5]);
      line += text;
    };
    const auto mean = [&](size_t lo, size_t hi) {
      Times t{};
      for (size_t c = lo; c < hi; ++c)
        for (size_t i = 0; i < t.size(); ++i) t[i] += us[c][i] / static_cast<double>(hi - lo);
      return t;
    };
    // The card that waits least shows the work in a stage. The mean less this value is mostly wait time.
    Times least = us[0];
    for (const Times &t : us)
      for (size_t i = 0; i < t.size(); ++i) least[i] = std::min(least[i], t[i]);
    group("mean", mean(0, 8));
    group("cards0-3", mean(0, 4));
    group("cards4-7", mean(4, 8));
    group("least", least);
    std::fprintf(stderr, "%s\n", line.c_str());
  }

  std::mutex mu_;
  std::array<std::deque<Call>, kWireOctMax> calls_;
  uint64_t begin_ = 0;     // card 0's clock at the first sum
  double begin_ms_ = 0.0;  // the start of the printed sum after it
  std::jthread printer_;   // last: it stops before the rest goes
};
}  // namespace

bool hop3::hop_profile(const sycl::queue &q) {
  static const bool on = util::env_flag("XEN_PF_PROFILE");
  return on && q.has_property<sycl::property::queue::enable_profiling>();
}

void hop3::hop_report(int card, int tokens, bool mhc, HopLaunches launches) {
  static HopReport report;
  report.add(card, tokens, mhc, std::move(launches));
}

sycl::queue *hop3::copy_queue(sycl::queue &q) {
  if (q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || queue_is_recording(q)) return nullptr;
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  const auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  const CopyQueueKey key{zctx, zdev};
  auto &cache = copy_queue_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  const auto it = cache.map.find(key);
  if (it != cache.map.end() && it->second.sctx == q.get_context()) return it->second.queue;
  const auto fam = l0::query_queue_families(zdev);
  if (fam.copy < 0 || fam.copy == fam.compute) {
    cache.map.insert_or_assign(key, CopyQueueEntry{q.get_context(), nullptr});
    return nullptr;
  }
  ze_command_queue_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  desc.ordinal = static_cast<uint32_t>(fam.copy);
  desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  ze_command_list_handle_t list{};
  if (zeCommandListCreateImmediate(zctx, zdev, &desc, &list) != ZE_RESULT_SUCCESS) return nullptr;
  auto *cq = new sycl::queue(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
      {list, q.get_device(), sycl::ext::oneapi::level_zero::ownership::transfer,
       sycl::property_list{sycl::property::queue::in_order()}},
      q.get_context()));
  cache.map.insert_or_assign(key, CopyQueueEntry{q.get_context(), cq});
  return cq;
}

namespace {
// Per-socket intra-socket Copy-Engine RS+AG flag & TP4 local staging cache.
// Keyed by (ze_context, 4 intra-socket inbox pointers) + alloc_ids; immortal cache matches CopyQueueCache.
constexpr size_t kCeFlagAllocBytes = 8192;  // 4,352 B used (RS + AG + reset 64 B lines), 4 KiB aligned
constexpr size_t kCeSeqTabBytes = hop3::kCeSeqs * hop3::kCeFlagLineStride * sizeof(uint32_t);  // 256 KiB

std::atomic<int> g_ce_dirty_count{0};

struct QuadCeKey {
  ze_context_handle_t ctx;
  const uint32_t *inboxes[kWireCardsMax];
  bool operator==(const QuadCeKey &o) const = default;
};
struct QuadCeKeyHash {
  size_t operator()(const QuadCeKey &k) const noexcept {
    size_t h = reinterpret_cast<uintptr_t>(k.ctx) * 11400714819323198485ull;
    for (int i = 0; i < kWireCardsMax; ++i)
      h ^= (reinterpret_cast<uintptr_t>(k.inboxes[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
    return h;
  }
};
struct QuadCeEntry {
  std::optional<sycl::context> card_sctx[kWireCardsMax];
  uint64_t alloc_ids[kWireCardsMax]{};
  ze_device_handle_t devs[kWireCardsMax]{};
  uint32_t *flags[kWireCardsMax]{};
  uint32_t *seq_tab[kWireCardsMax]{};
  uint8_t *dec_recv[kWireCardsMax]{};
  ze_ipc_mem_handle_t flag_ipc[kWireCardsMax]{};
  ze_ipc_mem_handle_t dec_recv_ipc[kWireCardsMax]{};
  uint8_t *tp4_stage[kWireCardsMax]{};
  size_t tp4_stage_bytes[kWireCardsMax]{};
  std::vector<uint8_t *> tp4_retired;
  uint32_t rs_seq[kWireCardsMax][2][hop3::kMaxDmaSlices]{};
  uint32_t ag_seq[kWireCardsMax][2][hop3::kMaxDmaSlices]{};
  uint32_t reset_seq[kWireCardsMax]{};
  bool ce_dirty[kWireCardsMax]{};
  size_t dirty_words[kWireCardsMax]{};
  sycl::event last_ce_ev[kWireCardsMax]{};
  bool has_last_ce_ev[kWireCardsMax]{};
};
struct QuadCeCache {
  std::mutex mu;
  std::unordered_map<QuadCeKey, std::unique_ptr<QuadCeEntry>, QuadCeKeyHash> map;
  std::unordered_set<ze_context_handle_t> prewarmed;  // contexts whose init is over (prewarm_quad_ce)
};
QuadCeCache &quad_ce_cache() {
  static auto *cache = new QuadCeCache();
  return *cache;
}

QuadCeEntry *find_quad_ce_locked(QuadCeCache &cache, ze_context_handle_t zctx, const WireQuad &quad) {
  const int sock = quad.card & ~3;
  QuadCeKey key{zctx, {quad.inbox[static_cast<size_t>(sock)], quad.inbox[static_cast<size_t>(sock + 1)],
                       quad.inbox[static_cast<size_t>(sock + 2)], quad.inbox[static_cast<size_t>(sock + 3)]}};
  const auto it = cache.map.find(key);
  return it != cache.map.end() ? it->second.get() : nullptr;
}

QuadCeEntry *lookup_or_init_quad_ce(sycl::queue &q, const WireQuad &quad, size_t inbox_words, bool mark_dirty,
                                    bool allow_recording = false, bool prewarm = false) {
  const bool recording = queue_is_recording(q);
  if (!quad.complete() || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || !q.is_in_order())
    return nullptr;
  if (recording && !allow_recording) return nullptr;
  if (!recording && !hop3::copy_queue(q)) return nullptr;
  const sycl::context sctx = q.get_context();
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sctx);
  const int sock = quad.card & ~3;
  const int rank = quad.card & 3;

  QuadCeKey key{zctx, {quad.inbox[static_cast<size_t>(sock)], quad.inbox[static_cast<size_t>(sock + 1)],
                       quad.inbox[static_cast<size_t>(sock + 2)], quad.inbox[static_cast<size_t>(sock + 3)]}};
  uint64_t alloc_ids[kWireCardsMax]{};
  ze_device_handle_t devs[kWireCardsMax]{};
  int copy_ords[kWireCardsMax]{};
  for (int r = 0; r < kWireCardsMax; ++r) {
    ze_memory_allocation_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    if (zeMemGetAllocProperties(zctx, key.inboxes[r], &props, &devs[r]) != ZE_RESULT_SUCCESS ||
        props.type != ZE_MEMORY_TYPE_DEVICE || props.id == 0 || !devs[r])
      return nullptr;
    alloc_ids[r] = props.id;
    const auto fam = l0::query_queue_families(devs[r]);
    if (fam.copy < 0 || fam.copy == fam.compute) return nullptr;
    copy_ords[r] = fam.copy;
  }
  for (int i = 0; i < kWireCardsMax; ++i)
    for (int j = i + 1; j < kWireCardsMax; ++j)
      if (devs[i] == devs[j]) return nullptr;

  auto &cache = quad_ce_cache();
  std::unique_lock<std::mutex> lk(cache.mu);
  if (prewarm) cache.prewarmed.insert(zctx);
  const auto it = cache.map.find(key);
  if (it != cache.map.end()) {
    QuadCeEntry *e = it->second.get();
    bool same = !e->card_sctx[rank].has_value() || *e->card_sctx[rank] == sctx;
    for (int r = 0; r < kWireCardsMax; ++r) same = same && (e->alloc_ids[r] == alloc_ids[r]);
    if (same) {
      if (!e->card_sctx[rank].has_value()) e->card_sctx[rank] = sctx;
      if (mark_dirty) {
        if (!e->ce_dirty[rank]) {
          e->ce_dirty[rank] = true;
          g_ce_dirty_count.fetch_add(1, std::memory_order_release);
        }
        if (inbox_words > e->dirty_words[rank]) e->dirty_words[rank] = inbox_words;
      }
      if (recording && e->has_last_ce_ev[rank]) {
        sycl::event pending_ev = e->last_ce_ev[rank];
        e->has_last_ce_ev[rank] = false;
        lk.unlock();
        pending_ev.wait();
      }
      return e;
    }
  }

  // The residency calls, IPC exports and copy probes below must not race traffic. After a prewarm, every card of the
  // socket misses here and takes the shader path.
  if (!prewarm && cache.prewarmed.contains(zctx)) {
    static std::once_flag once;
    std::call_once(once, [] { std::fprintf(stderr, "wire: a quad inbox set was not prewarmed, its copy-engine path is off\n"); });
    return nullptr;
  }

  auto entry = std::make_unique<QuadCeEntry>();
  entry->card_sctx[rank] = sctx;
  for (int r = 0; r < kWireCardsMax; ++r) {
    entry->alloc_ids[r] = alloc_ids[r];
    entry->devs[r] = devs[r];
  }
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  ze_command_list_handle_t sync_cmd[kWireCardsMax]{};
  bool ipc_ok[kWireCardsMax]{};
  bool dec_ipc_ok[kWireCardsMax]{};
  auto cleanup = [&]() {
    for (int r = 0; r < kWireCardsMax; ++r) {
      if (sync_cmd[r]) (void)zeCommandListDestroy(sync_cmd[r]);
      if (ipc_ok[r]) (void)zeMemPutIpcHandle(zctx, entry->flag_ipc[r]);
      if (dec_ipc_ok[r]) (void)zeMemPutIpcHandle(zctx, entry->dec_recv_ipc[r]);
      if (entry->flags[r]) (void)zeMemFree(zctx, entry->flags[r]);
      if (entry->seq_tab[r]) (void)zeMemFree(zctx, entry->seq_tab[r]);
      if (entry->dec_recv[r]) (void)zeMemFree(zctx, entry->dec_recv[r]);
    }
  };

  std::vector<uint32_t> host_seq(hop3::kCeSeqs * hop3::kCeFlagLineStride);
  for (uint32_t i = 0; i < hop3::kCeSeqs; ++i)
    for (size_t w = 0; w < hop3::kCeFlagLineStride; ++w) host_seq[static_cast<size_t>(i) * hop3::kCeFlagLineStride + w] = i;

  for (int r = 0; r < kWireCardsMax; ++r) {
    void *fp = nullptr, *sp = nullptr, *dp = nullptr;
    if (zeMemAllocDevice(zctx, &desc, kCeFlagAllocBytes, 4096, devs[r], &fp) != ZE_RESULT_SUCCESS || !fp ||
        zeMemAllocDevice(zctx, &desc, kCeSeqTabBytes, 4096, devs[r], &sp) != ZE_RESULT_SUCCESS || !sp ||
        zeMemAllocDevice(zctx, &desc, hop3::kDecCeRecvBytes, 4096, devs[r], &dp) != ZE_RESULT_SUCCESS || !dp) {
      if (fp) (void)zeMemFree(zctx, fp);
      if (sp) (void)zeMemFree(zctx, sp);
      if (dp) (void)zeMemFree(zctx, dp);
      cleanup();
      return nullptr;
    }
    entry->flags[r] = static_cast<uint32_t *>(fp);
    entry->seq_tab[r] = static_cast<uint32_t *>(sp);
    entry->dec_recv[r] = static_cast<uint8_t *>(dp);
    for (int o = 0; o < kWireCardsMax; ++o) {
      if (o == r) continue;
      if (zeContextMakeMemoryResident(zctx, devs[o], entry->flags[r], kCeFlagAllocBytes) != ZE_RESULT_SUCCESS ||
          zeContextMakeMemoryResident(zctx, devs[o], entry->dec_recv[r], hop3::kDecCeRecvBytes) != ZE_RESULT_SUCCESS) {
        cleanup();
        return nullptr;
      }
    }
    if (zeMemGetIpcHandle(zctx, entry->flags[r], &entry->flag_ipc[r]) != ZE_RESULT_SUCCESS) {
      cleanup();
      return nullptr;
    }
    ipc_ok[r] = true;
    if (zeMemGetIpcHandle(zctx, entry->dec_recv[r], &entry->dec_recv_ipc[r]) != ZE_RESULT_SUCCESS) {
      cleanup();
      return nullptr;
    }
    dec_ipc_ok[r] = true;
    ze_command_queue_desc_t qd{};
    qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = static_cast<uint32_t>(copy_ords[r]);
    qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    if (zeCommandListCreateImmediate(zctx, devs[r], &qd, &sync_cmd[r]) != ZE_RESULT_SUCCESS) {
      cleanup();
      return nullptr;
    }
    const uint8_t zero_byte = 0u;
    if (zeCommandListAppendMemoryFill(sync_cmd[r], entry->flags[r], &zero_byte, 1, kCeFlagAllocBytes, nullptr, 0,
                                      nullptr) != ZE_RESULT_SUCCESS ||
        zeCommandListAppendMemoryCopy(sync_cmd[r], entry->seq_tab[r], host_seq.data(), kCeSeqTabBytes, nullptr, 0,
                                      nullptr) != ZE_RESULT_SUCCESS) {
      cleanup();
      return nullptr;
    }
  }
  // Bind peer flag, decode-recv, and inbox pages into every sender's Copy Engine page table while idle.
  constexpr size_t kProbeScratchOff = kCeFlagAllocBytes / sizeof(uint32_t) - hop3::kCeFlagLineStride;
  for (int o = 0; o < kWireCardsMax; ++o) {
    for (int r = 0; r < kWireCardsMax; ++r) {
      if (o == r) continue;
      if (zeCommandListAppendMemoryCopy(sync_cmd[o], entry->flags[r] + static_cast<size_t>(o) * hop3::kCeFlagLineStride,
                                        entry->seq_tab[o], hop3::kCeFlagLineStride * sizeof(uint32_t), nullptr, 0,
                                        nullptr) != ZE_RESULT_SUCCESS ||
          zeCommandListAppendMemoryCopy(sync_cmd[o], entry->dec_recv[r], entry->seq_tab[o],
                                        hop3::kCeFlagLineStride * sizeof(uint32_t), nullptr, 0,
                                        nullptr) != ZE_RESULT_SUCCESS ||
          zeCommandListAppendMemoryCopy(sync_cmd[o], entry->flags[o] + kProbeScratchOff, key.inboxes[r],
                                        hop3::kCeFlagLineStride * sizeof(uint32_t), nullptr, 0,
                                        nullptr) != ZE_RESULT_SUCCESS) {
        cleanup();
        return nullptr;
      }
    }
  }
  for (int r = 0; r < kWireCardsMax; ++r) {
    (void)zeCommandListDestroy(sync_cmd[r]);
    sync_cmd[r] = nullptr;
  }

  if (it != cache.map.end()) {
    int stale_dirty = 0;
    for (int r = 0; r < kWireCardsMax; ++r)
      if (it->second->ce_dirty[r]) ++stale_dirty;
    if (stale_dirty > 0) g_ce_dirty_count.fetch_sub(stale_dirty, std::memory_order_release);
  }

  QuadCeEntry *out_ptr = entry.get();
  if (mark_dirty) {
    out_ptr->ce_dirty[rank] = true;
    out_ptr->dirty_words[rank] = inbox_words;
    g_ce_dirty_count.fetch_add(1, std::memory_order_release);
  }
  cache.map.insert_or_assign(key, std::move(entry));
  return out_ptr;
}

uint8_t *ensure_tp4_stage(QuadCeEntry *e, ze_context_handle_t zctx, int rank, size_t need_bytes) {
  auto &cache = quad_ce_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  if (e->tp4_stage_bytes[rank] >= need_bytes) return e->tp4_stage[rank];
  const size_t alloc_bytes = std::max(need_bytes, size_t(8) << 20);
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void *raw = nullptr;
  if (zeMemAllocDevice(zctx, &desc, alloc_bytes, 4096, e->devs[rank], &raw) != ZE_RESULT_SUCCESS || !raw) return nullptr;
  if (e->tp4_stage[rank]) e->tp4_retired.push_back(e->tp4_stage[rank]);
  e->tp4_stage[rank] = static_cast<uint8_t *>(raw);
  e->tp4_stage_bytes[rank] = alloc_bytes;
  return e->tp4_stage[rank];
}

// TP4 (cards == 4) Copy-Engine RS+AG kernels: local 3-peer stripe pack and local exact (p0+p1)+(p2+p3) sum.
template <bool B16>
sycl::event quad_ce_rs_pack(sycl::queue &q, int own_rank, const float *part, size_t base_row_elems, size_t items,
                            uint8_t *pack_base, size_t peer_stride_bytes, uint32_t zero) {
  constexpr int N = mail::kMailMsgWords;
  const size_t kWg = items <= 160u ? 4u : (items <= 320u ? 8u : 16u);
  const size_t global = (items + kWg - 1u) / kWg * kWg;
  return q.parallel_for<QuadCeRsPackK<B16>>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t gid = it.get_global_id(0);
    if (gid >= items) return;
    const size_t local_at = gid * N;
    const size_t full_stripe = base_row_elems + gid * (4u * N);
#pragma unroll 1
    for (int d = 1; d <= 3; ++d) {
      const esimd::simd<float, N> v =
          mail::opaque<N>(esimd::block_load<float, N>(part + full_stripe + static_cast<size_t>(own_rank ^ d) * N), zero);
      uint8_t *dst = pack_base + static_cast<size_t>(d - 1) * peer_stride_bytes;
      if constexpr (B16) {
        const esimd::simd<bf16, N> bv = v;
        bv.copy_to(reinterpret_cast<bf16 *>(dst) + local_at);
      } else {
        v.copy_to(reinterpret_cast<float *>(dst) + local_at);
      }
    }
  });
}

template <bool B16>
sycl::event quad_ce_rs_sum(sycl::queue &q, int own_rank, const float *part, size_t base_row_elems, size_t items,
                           const uint8_t *recv_base, size_t peer_stride_bytes, const uint32_t *ce_flags_own,
                           uint32_t rs_seq, uint64_t wait_cycles, uint32_t *error, bf16 *out, bf16 *ag_send_buf,
                           uint32_t zero, const uint32_t *rs_cnt_ptr = nullptr) {
  constexpr int N = mail::kMailMsgWords;
  const size_t kWg = items <= 160u ? 4u : (items <= 320u ? 8u : 16u);
  const size_t global = (items + kWg - 1u) / kWg * kWg;
  return q.parallel_for<QuadCeRsSumK<B16>>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<64>();
    const size_t gid = it.get_global_id(0);
    const size_t lid = it.get_local_id(0);
    if (lid == 0) {
      const uint32_t want = hop3::ce_resolve_want(rs_cnt_ptr, rs_seq);
      const bool ok = hop3::wait_ce_flags(ce_flags_own, own_rank, want, wait_cycles, error);
      esimd::slm_scalar_store<uint32_t>(0u, ok ? 1u : 0u);
    }
    esimd::barrier();
    if (esimd::slm_scalar_load<uint32_t>(0u) == 0u || gid >= items) return;
    const size_t local_at = gid * N;
    const size_t full_own = base_row_elems + gid * (4u * N) + static_cast<size_t>(own_rank) * N;
    esimd::simd<float, N> v_self = mail::opaque<N>(esimd::block_load<float, N>(part + full_own), zero);
    if constexpr (B16) v_self = esimd::simd<bf16, N>(v_self);
    auto load_peer = [&](int d) SYCL_ESIMD_FUNCTION -> esimd::simd<float, N> {
      const uint8_t *src = recv_base + static_cast<size_t>(d - 1) * peer_stride_bytes;
      if constexpr (B16) {
        const auto words =
            esimd::block_load<uint32_t, N / 2>(reinterpret_cast<const uint32_t *>(src) + local_at / 2, split::kPeerLdUc);
        return esimd::simd<float, N>(mail::unpack_bf16<N>(words));
      } else {
        return esimd::block_load<float, N>(reinterpret_cast<const float *>(src) + local_at, split::kPeerLdUc);
      }
    };
    const esimd::simd<float, N> p01 = mail::opaque<N>(v_self + load_peer(1), zero);
    const esimd::simd<float, N> p23 = mail::opaque<N>(load_peer(2) + load_peer(3), zero);
    const esimd::simd<bf16, N> o = p01 + p23;
    o.copy_to(out + full_own);
    o.copy_to(ag_send_buf + local_at);
  });
}

bool try_reduce_quad_ce(sycl::queue &q, int rows, int n, const float *part, const WireQuad &quad, uint64_t wait_cycles,
                        uint32_t *error, bool b16, int rows_cap, int n_cap, int parity, bf16 *out, sycl::event *ev_out,
                        int live_tokens, int token_width, const hop3::MhcPostPreArgs *mhc, const bf16 *fn_vnni) {
  constexpr int N = mail::kMailMsgWords;
  if (quad.cards != kWireCardsMax || rows < 1 || rows > rows_cap || n > n_cap || (n % (4 * N)) != 0 || !out)
    return false;
  const bool by_tok = token_width > 0 && (n % token_width == 0) && (token_width % (4 * N) == 0);
  const int unit_width = by_tok ? token_width : n;
  const int max_units = by_tok ? rows * (n / token_width) : rows;
  const int total_units = (by_tok && live_tokens > 0 && live_tokens < max_units) ? live_tokens : max_units;
  if (total_units < 2) return false;
  const size_t stripes_per_unit = static_cast<size_t>(unit_width / (4 * N));
  const int unit_rank_w = unit_width / 4;
  const size_t rs_full_b = hop3::ce_peer_stride_bytes(total_units, unit_rank_w, b16);
  const size_t ag_full_b = hop3::ce_peer_stride_bytes(total_units, unit_rank_w, true);
  const bool use_dec_recv = rows <= hop3::kWideRsMaxTokens && n <= hop3::kDecCeMaxN &&
                            total_units <= hop3::kWideRsMaxTokens && 3u * rs_full_b <= hop3::kDecCeRsParityBytes &&
                            3u * ag_full_b <= hop3::kDecCeAgParityBytes;

  if (use_dec_recv) {
    // Wide decode TP4 CE RS+AG (R=12..32): uses dedicated 2,880 KiB/card dec_recv (0 quad.inbox pollution ->
    // 100% StepGraph replay-safe with shader R=1..11 interleaving) and 40-WG OctCeAgMhcPostPreMpkK.
    const bool recording = queue_is_recording(q);
    QuadCeEntry *e = lookup_or_init_quad_ce(q, quad, 0, false, true);
    if (!e || !e->dec_recv[0]) return false;
    sycl::queue *cq = recording ? nullptr : hop3::copy_queue(q);
    if (!recording && !cq) return false;
    const int rank = quad.card & 3;
    const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    const size_t ss_off = (3u * rs_full_b + ag_full_b + 255u) & ~size_t(255u);
    const size_t need_stage = ss_off + static_cast<size_t>(total_units) * 64u * sizeof(float);
    uint8_t *stage_base = ensure_tp4_stage(e, zctx, rank, need_stage);
    if (!stage_base) return false;
    if (!recording) hop3::ce_wait_prev_stage(q, quad);
    const int p = parity & 1;
    const size_t r0_off = hop3::ce_dec_rs_off(p);
    const size_t r1_off = hop3::ce_dec_ag_off(p);
    const size_t items = static_cast<size_t>(total_units) * stripes_per_unit;
    const uint32_t zero = static_cast<uint32_t>(rows < 0);
    const bool fuse_mhc = mhc != nullptr && fn_vnni != nullptr && by_tok;
    const bool fuse_mpk = fuse_mhc && mhc->norm_w != nullptr && mhc->shape.lag_pre && mhc->scratch.part != nullptr &&
                          mhc->scratch.count != nullptr && total_units <= mhc->shape.rows_cap &&
                          mhc_esimd::has_32_xe_cores(q);
    bf16 *ag_send_s = reinterpret_cast<bf16 *>(stage_base + 3u * rs_full_b);
    float *ss_disjoint = reinterpret_cast<float *>(stage_base + ss_off);

    const sycl::event ev_pack =
        b16 ? quad_ce_rs_pack<true>(q, rank, part, 0, items, stage_base, rs_full_b, zero)
            : quad_ce_rs_pack<false>(q, rank, part, 0, items, stage_base, rs_full_b, zero);
    uint32_t rs_seq = 0;
    const uint32_t *own_rs_flags = nullptr;
    const uint32_t *rs_cnt_ptr = nullptr;
    if (recording) {
      for (int k = 1; k < kWireCardsMax; ++k) {
        const int peer_rank = hop3::ce_send_order(rank, k);
        const int d = peer_rank ^ rank;
        q.memcpy(e->dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_full_b,
                 stage_base + static_cast<size_t>(d - 1) * rs_full_b, rs_full_b);
      }
      const size_t fl_off = hop3::ce_graph_rs_flag_off(p);
      const size_t cnt_off = hop3::ce_graph_cnt_off(0, p);
      hop3::ce_device_flag(q, rank, e->flags, fl_off, cnt_off);
      own_rs_flags = e->flags[rank] + fl_off;
      rs_cnt_ptr = e->flags[rank] + cnt_off;
    } else {
      rs_seq = hop3::ce_next_rs_seq(q, quad, p, 0);
      const size_t rs_flag_off = hop3::ce_rs_flag_off(p, 0);
      for (int k = 1; k < kWireCardsMax; ++k) {
        const int peer_rank = hop3::ce_send_order(rank, k);
        const int d = peer_rank ^ rank;
        uint8_t *peer_r0 = e->dec_recv[peer_rank] + r0_off + static_cast<size_t>(d - 1) * rs_full_b;
        const uint8_t *local_p = stage_base + static_cast<size_t>(d - 1) * rs_full_b;
        if (k == 1) cq->memcpy(peer_r0, local_p, rs_full_b, ev_pack);
        else cq->memcpy(peer_r0, local_p, rs_full_b);
        cq->memcpy(e->flags[peer_rank] + rs_flag_off + static_cast<size_t>(rank) * hop3::kCeFlagLineStride,
                   e->seq_tab[rank] + static_cast<size_t>(rs_seq) * hop3::kCeFlagLineStride,
                   hop3::kCeFlagLineStride * sizeof(uint32_t));
      }
      own_rs_flags = e->flags[rank] + rs_flag_off;
    }
    const uint8_t *own_r0 = e->dec_recv[rank] + r0_off;
    const sycl::event ev_sum =
        b16 ? quad_ce_rs_sum<true>(q, rank, part, 0, items, own_r0, rs_full_b, own_rs_flags, rs_seq, wait_cycles, error,
                                   out, ag_send_s, zero, rs_cnt_ptr)
            : quad_ce_rs_sum<false>(q, rank, part, 0, items, own_r0, rs_full_b, own_rs_flags, rs_seq, wait_cycles,
                                    error, out, ag_send_s, zero, rs_cnt_ptr);
    uint32_t ag_seq = 0;
    const uint32_t *own_ag_flags = nullptr;
    const uint32_t *ag_cnt_ptr = nullptr;
    sycl::event last_ag_ev{};
    if (recording) {
      for (int k = 1; k < kWireCardsMax; ++k) {
        const int peer_rank = hop3::ce_send_order(rank, k);
        const int d = peer_rank ^ rank;
        q.memcpy(e->dec_recv[peer_rank] + r1_off + static_cast<size_t>(d - 1) * ag_full_b, ag_send_s, ag_full_b);
      }
      const size_t fl_off = hop3::ce_graph_ag_flag_off(p);
      const size_t cnt_off = hop3::ce_graph_cnt_off(1, p);
      hop3::ce_device_flag(q, rank, e->flags, fl_off, cnt_off);
      own_ag_flags = e->flags[rank] + fl_off;
      ag_cnt_ptr = e->flags[rank] + cnt_off;
    } else {
      ag_seq = hop3::ce_next_ag_seq(q, quad, p, 0);
      const size_t ag_flag_off = hop3::ce_ag_flag_off(p, 0);
      for (int k = 1; k < kWireCardsMax; ++k) {
        const int peer_rank = hop3::ce_send_order(rank, k);
        const int d = peer_rank ^ rank;
        uint8_t *peer_r1 = e->dec_recv[peer_rank] + r1_off + static_cast<size_t>(d - 1) * ag_full_b;
        if (k == 1) cq->memcpy(peer_r1, ag_send_s, ag_full_b, ev_sum);
        else cq->memcpy(peer_r1, ag_send_s, ag_full_b);
        last_ag_ev = cq->memcpy(e->flags[peer_rank] + ag_flag_off + static_cast<size_t>(rank) * hop3::kCeFlagLineStride,
                                e->seq_tab[rank] + static_cast<size_t>(ag_seq) * hop3::kCeFlagLineStride,
                                hop3::kCeFlagLineStride * sizeof(uint32_t));
      }
      own_ag_flags = e->flags[rank] + ag_flag_off;
    }
    const uint8_t *own_r1 = e->dec_recv[rank] + r1_off;
    sycl::event last_ev;
    if (fuse_mpk) {
      last_ev = hop3::ce_ag_mhc_post_pre_mpk(q, rank, total_units, stripes_per_unit, own_r1, ag_full_b, own_ag_flags,
                                             ag_seq, ag_cnt_ptr, wait_cycles, error, ss_disjoint, 64u, out, *mhc,
                                             fn_vnni);
    } else if (fuse_mhc) {
      last_ev = hop3::ce_ag_mhc_post_pre_slice(q, rank, 0, total_units, stripes_per_unit, own_r1, ag_full_b,
                                               own_ag_flags, ag_seq, wait_cycles, error, out, *mhc, fn_vnni,
                                               ag_cnt_ptr);
    } else {
      last_ev = hop3::ce_ag_take_slice(q, rank, 0, total_units, stripes_per_unit, own_r1, ag_full_b, own_ag_flags,
                                       ag_seq, wait_cycles, error, out, ag_cnt_ptr);
    }
    if (!recording) hop3::ce_record_last_event(q, quad, last_ag_ev);
    *ev_out = last_ev;
    return true;
  }

  const size_t inbox_parity_bytes = static_cast<size_t>(rows_cap) * static_cast<size_t>(n_cap) * sizeof(uint32_t);
  const size_t total_rs_bytes = 3u * rs_full_b;

  auto fits_ns = [&](int ns) -> bool {
    if (ns < 1 || ns > hop3::kMaxDmaSlices || total_units < ns) return false;
    if ((inbox_parity_bytes % static_cast<size_t>(ns)) != 0) return false;
    const size_t slot_b = inbox_parity_bytes / static_cast<size_t>(ns);
    if (ns > 1 && (slot_b % 4096u) != 0) return false;
    for (int s = 0; s < ns; ++s) {
      const int u0 = total_units * s / ns;
      const int nu = total_units * (s + 1) / ns - u0;
      if (nu < 1) return false;
      const size_t rs_b = hop3::ce_peer_stride_bytes(nu, unit_rank_w, b16);
      const size_t ag_b = hop3::ce_peer_stride_bytes(nu, unit_rank_w, true);
      if (3u * rs_b > slot_b || 3u * ag_b > slot_b) return false;
    }
    return true;
  };
  int nslices = 1;
  if (total_units >= 32 && total_rs_bytes >= 524288u && fits_ns(4)) nslices = 4;
  else if (total_units >= 16 && total_rs_bytes >= 262144u && fits_ns(2)) nslices = 2;
  else if (!fits_ns(1)) return false;

  const size_t inbox_words = 4ull * static_cast<size_t>(rows_cap) * static_cast<size_t>(n_cap);
  QuadCeEntry *e = lookup_or_init_quad_ce(q, quad, inbox_words, true);
  if (!e) return false;
  sycl::queue *cq = hop3::copy_queue(q);
  if (!cq) return false;
  const int rank = quad.card & 3;
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());

  size_t max_slot_stage = 0;
  for (int s = 0; s < nslices; ++s) {
    const int nu = total_units * (s + 1) / nslices - total_units * s / nslices;
    const size_t need = 3u * hop3::ce_peer_stride_bytes(nu, unit_rank_w, b16) +
                        hop3::ce_peer_stride_bytes(nu, unit_rank_w, true);
    if (need > max_slot_stage) max_slot_stage = need;
  }
  max_slot_stage = (max_slot_stage + 255u) & ~size_t(255u);
  uint8_t *stage_base = ensure_tp4_stage(e, zctx, rank, static_cast<size_t>(nslices) * max_slot_stage);
  if (!stage_base) return false;

  hop3::ce_wait_prev_stage(q, quad);
  const int p = parity & 1;
  const size_t inbox_slot_bytes = inbox_parity_bytes / static_cast<size_t>(nslices);
  const size_t r0_parity_off = static_cast<size_t>(p) * inbox_parity_bytes;
  const size_t r1_parity_off = (2u + static_cast<size_t>(p)) * inbox_parity_bytes;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool fuse_mhc = mhc != nullptr && fn_vnni != nullptr && by_tok;

  uint32_t rs_seqs[hop3::kMaxDmaSlices]{};
  for (int s = 0; s < nslices; ++s) {
    const int u0 = total_units * s / nslices;
    const int nu = total_units * (s + 1) / nslices - u0;
    const size_t items = static_cast<size_t>(nu) * stripes_per_unit;
    const size_t base_elems = static_cast<size_t>(u0) * static_cast<size_t>(unit_width);
    const size_t rs_b = hop3::ce_peer_stride_bytes(nu, unit_rank_w, b16);
    uint8_t *pack_s = stage_base + static_cast<size_t>(s) * max_slot_stage;
    const uint32_t rs_seq = hop3::ce_next_rs_seq(q, quad, p, s);
    rs_seqs[s] = rs_seq;
    const size_t rs_flag_off = hop3::ce_rs_flag_off(p, s);
    const sycl::event ev_pack =
        b16 ? quad_ce_rs_pack<true>(q, rank, part, base_elems, items, pack_s, rs_b, zero)
            : quad_ce_rs_pack<false>(q, rank, part, base_elems, items, pack_s, rs_b, zero);
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int peer_rank = hop3::ce_send_order(rank, k);
      const int d = peer_rank ^ rank;
      uint8_t *peer_r0 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(peer_rank)]) + r0_parity_off +
                         static_cast<size_t>(s) * inbox_slot_bytes + static_cast<size_t>(d - 1) * rs_b;
      const uint8_t *local_p = pack_s + static_cast<size_t>(d - 1) * rs_b;
      if (k == 1) cq->memcpy(peer_r0, local_p, rs_b, ev_pack);
      else cq->memcpy(peer_r0, local_p, rs_b);
      cq->memcpy(e->flags[peer_rank] + rs_flag_off + static_cast<size_t>(rank) * hop3::kCeFlagLineStride,
                 e->seq_tab[rank] + static_cast<size_t>(rs_seq) * hop3::kCeFlagLineStride,
                 hop3::kCeFlagLineStride * sizeof(uint32_t));
    }
  }
  sycl::event last_ev{};
  sycl::event last_ag_ev{};
  for (int s = 0; s < nslices; ++s) {
    const int u0 = total_units * s / nslices;
    const int nu = total_units * (s + 1) / nslices - u0;
    const size_t items = static_cast<size_t>(nu) * stripes_per_unit;
    const size_t base_elems = static_cast<size_t>(u0) * static_cast<size_t>(unit_width);
    const size_t rs_b = hop3::ce_peer_stride_bytes(nu, unit_rank_w, b16);
    const size_t ag_b = hop3::ce_peer_stride_bytes(nu, unit_rank_w, true);
    bf16 *ag_send_s = reinterpret_cast<bf16 *>(stage_base + static_cast<size_t>(s) * max_slot_stage + 3u * rs_b);
    const uint8_t *own_r0 =
        reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(rank)]) + r0_parity_off +
        static_cast<size_t>(s) * inbox_slot_bytes;
    const uint32_t *own_rs_flags = e->flags[rank] + hop3::ce_rs_flag_off(p, s);
    const sycl::event ev_sum =
        b16 ? quad_ce_rs_sum<true>(q, rank, part, base_elems, items, own_r0, rs_b, own_rs_flags, rs_seqs[s], wait_cycles,
                                   error, out, ag_send_s, zero)
            : quad_ce_rs_sum<false>(q, rank, part, base_elems, items, own_r0, rs_b, own_rs_flags, rs_seqs[s],
                                    wait_cycles, error, out, ag_send_s, zero);
    const uint32_t ag_seq = hop3::ce_next_ag_seq(q, quad, p, s);
    const size_t ag_flag_off = hop3::ce_ag_flag_off(p, s);
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int peer_rank = hop3::ce_send_order(rank, k);
      const int d = peer_rank ^ rank;
      uint8_t *peer_r1 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(peer_rank)]) + r1_parity_off +
                         static_cast<size_t>(s) * inbox_slot_bytes + static_cast<size_t>(d - 1) * ag_b;
      if (k == 1) cq->memcpy(peer_r1, ag_send_s, ag_b, ev_sum);
      else cq->memcpy(peer_r1, ag_send_s, ag_b);
      last_ag_ev = cq->memcpy(e->flags[peer_rank] + ag_flag_off + static_cast<size_t>(rank) * hop3::kCeFlagLineStride,
                              e->seq_tab[rank] + static_cast<size_t>(ag_seq) * hop3::kCeFlagLineStride,
                              hop3::kCeFlagLineStride * sizeof(uint32_t));
    }
    const uint8_t *own_r1 =
        reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(rank)]) + r1_parity_off +
        static_cast<size_t>(s) * inbox_slot_bytes;
    const uint32_t *own_ag_flags = e->flags[rank] + ag_flag_off;
    if (fuse_mhc) {
      last_ev = hop3::ce_ag_mhc_post_pre_slice(q, rank, u0, nu, stripes_per_unit, own_r1, ag_b, own_ag_flags, ag_seq,
                                               wait_cycles, error, out, *mhc, fn_vnni);
    } else {
      last_ev = hop3::ce_ag_take_slice(q, rank, u0, nu, stripes_per_unit, own_r1, ag_b, own_ag_flags, ag_seq,
                                       wait_cycles, error, out);
    }
  }
  hop3::ce_record_last_event(q, quad, last_ag_ev);
  *ev_out = last_ev;
  return true;
}
}  // namespace

bool prewarm_quad_ce(sycl::queue &q, const WireQuad &quad) {
  // One line per call, written step by step: if a copy never ends, the line stops at its card and step.
  std::fprintf(stderr, "wire: prewarm card %d: inbox", quad.card);
  const bool ready = lookup_or_init_quad_ce(q, quad, 0, false, false, true) != nullptr;
  std::fputs(ready ? " ok" : " off", stderr);
  if (!quad.complete() || quad.cards != kWireOctMax) {
    std::fprintf(stderr, "\n");
    return ready;
  }
  // Cross-socket Hop 3 runs on q.memcpy (UR-managed copy path, never the raw imported bcs copy_queue).
  const float *own = quad.dma.buf[static_cast<size_t>(quad.card)];
  float *peer = quad.dma.buf[static_cast<size_t>(quad.card ^ 4)];
  if (own && peer && !queue_is_recording(q)) {
    std::fprintf(stderr, ", copy to card %d", quad.card ^ 4);
    q.memcpy(peer, own, 64).wait();
    std::fprintf(stderr, " ok");
  }
  std::fprintf(stderr, "\n");
  return ready;
}

bool quad_ce_ready(sycl::queue &q, const WireQuad &quad) {
  return quad.cards == kWireCardsMax && lookup_or_init_quad_ce(q, quad, 0, false, true) != nullptr;
}

hop3::CeQuadInfo hop3::ce_prepare_tp8(sycl::queue &q, const WireQuad &quad, int n, int ring_slots) {
  CeQuadInfo info{};
  if (ring_slots < 1 || ring_slots > kMaxDmaSlices || (kPairRows % ring_slots) != 0) return info;
  QuadCeEntry *e = lookup_or_init_quad_ce(q, quad, pair_wire_words(n, quad.cards), true);
  if (!e) return info;
  info.cq = copy_queue(q);
  if (!info.cq) return info;
  const int rank = quad.card & 3;
  for (int r = 0; r < kWireCardsMax; ++r) {
    info.flags[r] = e->flags[r];
    info.dec_recv[r] = e->dec_recv[r];
  }
  info.seq_tab = e->seq_tab[rank];
  info.inbox_slot_bytes =
      (static_cast<size_t>(kPairRows) * static_cast<size_t>(n) / static_cast<size_t>(ring_slots)) * sizeof(uint32_t);
  return info;
}

hop3::CeQuadInfo hop3::ce_prepare_tp8_decode(sycl::queue &q, const WireQuad &quad) {
  CeQuadInfo info{};
  const bool recording = queue_is_recording(q);
  QuadCeEntry *e = lookup_or_init_quad_ce(q, quad, 0, false, true);
  if (!e) return info;
  info.recording = recording;
  if (!recording) {
    info.cq = copy_queue(q);
    if (!info.cq) return CeQuadInfo{};
    info.seq_tab = e->seq_tab[quad.card & 3];
  }
  for (int r = 0; r < kWireCardsMax; ++r) {
    info.flags[r] = e->flags[r];
    info.dec_recv[r] = e->dec_recv[r];
  }
  return info;
}

sycl::event hop3::ce_device_flag(sycl::queue &q, int own_rank, uint32_t *const flags[kWireCardsMax], size_t flag_off,
                                 size_t cnt_off) {
  uint32_t *cnt = flags[own_rank] + cnt_off;
  uint32_t *p0 = flags[(own_rank + 1) & 3] + flag_off + static_cast<size_t>(own_rank) * kCeFlagLineStride;
  uint32_t *p1 = flags[(own_rank + 2) & 3] + flag_off + static_cast<size_t>(own_rank) * kCeFlagLineStride;
  uint32_t *p2 = flags[(own_rank + 3) & 3] + flag_off + static_cast<size_t>(own_rank) * kCeFlagLineStride;
  return q.parallel_for<CeDeviceFlagK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    constexpr auto kCntRd = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<64>};
    constexpr auto kCntWr = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<64>};
    esimd::simd<uint32_t, kCeFlagLineStride> v = esimd::block_load<uint32_t, kCeFlagLineStride>(cnt, kCntRd);
    v += 1u;
    esimd::block_store<uint32_t, kCeFlagLineStride>(cnt, v, kCntWr);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, kCeFlagLineStride>(p0, v, kLineUc);
    esimd::block_store<uint32_t, kCeFlagLineStride>(p1, v, kLineUc);
    esimd::block_store<uint32_t, kCeFlagLineStride>(p2, v, kLineUc);
  });
}

uint32_t hop3::ce_next_rs_seq(sycl::queue &q, const WireQuad &quad, int parity, int slot) {
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  auto &cache = quad_ce_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  if (QuadCeEntry *e = find_quad_ce_locked(cache, zctx, quad)) {
    uint32_t &v = e->rs_seq[quad.card & 3][parity & 1][slot & (kMaxDmaSlices - 1)];
    v = ce_next_seq(v);
    return v;
  }
  return 1u;
}

uint32_t hop3::ce_next_ag_seq(sycl::queue &q, const WireQuad &quad, int parity, int slot) {
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  auto &cache = quad_ce_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  if (QuadCeEntry *e = find_quad_ce_locked(cache, zctx, quad)) {
    uint32_t &v = e->ag_seq[quad.card & 3][parity & 1][slot & (kMaxDmaSlices - 1)];
    v = ce_next_seq(v);
    return v;
  }
  return 1u;
}

void hop3::ce_wait_prev_stage(sycl::queue &q, const WireQuad &quad) {
  if (q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero || queue_is_recording(q)) return;
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  const int rank = quad.card & 3;
  sycl::event prev_ev;
  bool has_ev = false;
  {
    auto &cache = quad_ce_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    if (QuadCeEntry *e = find_quad_ce_locked(cache, zctx, quad); e && e->has_last_ce_ev[rank]) {
      prev_ev = e->last_ce_ev[rank];
      e->has_last_ce_ev[rank] = false;
      has_ev = true;
    }
  }
  if (has_ev) q.ext_oneapi_submit_barrier({prev_ev});
}

void hop3::ce_record_last_event(sycl::queue &q, const WireQuad &quad, const sycl::event &ev) {
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  auto &cache = quad_ce_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  if (QuadCeEntry *e = find_quad_ce_locked(cache, zctx, quad)) {
    const int rank = quad.card & 3;
    e->last_ce_ev[rank] = ev;
    e->has_last_ce_ev[rank] = true;
  }
}

void hop3::ce_clean_dirty_inbox(sycl::queue &q, const WireQuad &quad, size_t inbox_words, uint64_t wait_cycles,
                                uint32_t *error) {
  if (g_ce_dirty_count.load(std::memory_order_acquire) == 0) return;
  if (!quad.complete() || q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero) return;
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  const int rank = quad.card & 3;
  uint32_t *fl[kWireCardsMax]{};
  ze_device_handle_t zdev = nullptr;
  uint32_t rseq = 0;
  size_t clean_words = inbox_words;
  sycl::event prev_ev;
  bool has_ev = false;
  {
    auto &cache = quad_ce_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    QuadCeEntry *e = find_quad_ce_locked(cache, zctx, quad);
    if (!e || !e->ce_dirty[rank]) return;
    e->ce_dirty[rank] = false;
    g_ce_dirty_count.fetch_sub(1, std::memory_order_release);
    if (e->dirty_words[rank] > clean_words) clean_words = e->dirty_words[rank];
    e->dirty_words[rank] = 0;
    if (e->has_last_ce_ev[rank]) {
      prev_ev = e->last_ce_ev[rank];
      e->has_last_ce_ev[rank] = false;
      has_ev = true;
    }
    zdev = e->devs[rank];
    for (int r = 0; r < kWireCardsMax; ++r) fl[r] = e->flags[r];
    rseq = e->reset_seq[rank] = ce_next_seq(e->reset_seq[rank]);
  }
  uint32_t *own_inbox = quad.inbox[static_cast<size_t>(quad.card)];
  if (queue_is_recording(q)) {
    // Recording mode: restore mailbox synchronously outside the recorded graph so replays incur 0 extra ops.
    if (has_ev) prev_ev.wait();
    const auto fam = l0::query_queue_families(zdev);
    if (fam.copy >= 0) {
      ze_command_queue_desc_t qd{};
      qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      qd.ordinal = static_cast<uint32_t>(fam.copy);
      qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
      qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
      ze_command_list_handle_t cmd{};
      if (zeCommandListCreateImmediate(zctx, zdev, &qd, &cmd) == ZE_RESULT_SUCCESS) {
        const uint8_t empty_byte = 0xFFu;
        (void)zeCommandListAppendMemoryFill(cmd, own_inbox, &empty_byte, 1, clean_words * sizeof(uint32_t), nullptr, 0,
                                            nullptr);
        (void)zeCommandListDestroy(cmd);
      }
    }
    return;
  }
  if (has_ev) q.ext_oneapi_submit_barrier({prev_ev});
  q.fill(own_inbox, kPairMailEmpty, clean_words);
  const size_t roff = ce_reset_flag_off();
  uint32_t *p0 = fl[(rank + 1) & 3] + roff + static_cast<size_t>(rank) * kCeFlagLineStride;
  uint32_t *p1 = fl[(rank + 2) & 3] + roff + static_cast<size_t>(rank) * kCeFlagLineStride;
  uint32_t *p2 = fl[(rank + 3) & 3] + roff + static_cast<size_t>(rank) * kCeFlagLineStride;
  const uint32_t *own_fl = fl[rank] + roff;
  q.parallel_for<CeFlagNotifyWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    const esimd::simd<uint32_t, kCeFlagLineStride> v(rseq);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, kCeFlagLineStride>(p0, v, kLineUc);
    esimd::block_store<uint32_t, kCeFlagLineStride>(p1, v, kLineUc);
    esimd::block_store<uint32_t, kCeFlagLineStride>(p2, v, kLineUc);
    (void)hop3::wait_ce_flags(own_fl, rank, rseq, wait_cycles, error);
  });
}

// 3-stage split Copy-Engine RS+AG API for P17-B/P17-D dual-stream M0/M1 parity-slot overlap:
// M0 uses parity=0 (Slot 2/3 half 0, Hop-3 slice 0) while M1 uses parity=1 (Slot 2/3 half 1, Hop-3 slice 2).
hop3::CeReduceHandle hop3::ce_reduce_rs_start(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire,
                                              int parity, bf16 *out, bool dual_parity) {
  CeReduceHandle h{};
  h.wire = wire;
  h.part = part;
  h.out = out;
  const auto &quad = wire.quad;
  const int p = parity & 1;
  h.plan.rows = rows;
  h.plan.n = n;
  h.plan.parity = p;
  h.own_rank = quad.card & 3;
  h.oct = quad.cards == kWireOctMax && !wire.bf16 && quad.dma.on() && n <= quad.dma.n_max;
  if (h.oct) {
    check_dma(q, quad);
    const OctDma &d = quad.dma;
    const int token_width = d.token_width ? d.token_width : n;
    if (!policy().rs || !use_stripes(rows, n, token_width)) return h;
    const int max_tokens = rows * (n / token_width);
    const int tokens = (d.live_tokens > 0 && d.live_tokens < max_tokens) ? d.live_tokens : max_tokens;
    h.plan = Plan{rows, n, d.n_max, p, policy().format(tokens), token_width, true, tokens};
    h.b16 = policy().hop1_bf16;
    if (dual_parity ? !h.plan.ce_dual_parity_fits(h.b16) : !h.plan.ce_rs_ag_fits(1, h.b16)) return h;
    h.ce = ce_prepare_tp8(q, quad, n, 1);
    if (!h.ce.ok()) return h;
    if (!dual_parity) ce_wait_prev_stage(q, quad);
    const size_t card = static_cast<size_t>(quad.card), peer = card ^ 4;
    const int sock = quad.card & ~3;
    const size_t half = dual_parity ? (h.plan.slot() / 2u) : 0u;
    const size_t half_off = dual_parity ? (static_cast<size_t>(p) * half) : 0u;
    h.hop3_slot = dual_parity ? (p * 2) : 0;
    h.ce_slot = h.hop3_slot;
    h.send_buf = h.plan.send(d.buf[card], d.hold) + half_off;
    h.recv_peer = h.plan.receive(d.buf[peer]);
    h.recv_own = h.plan.receive(d.buf[card]);
    h.pack_base = reinterpret_cast<uint8_t *>(h.plan.scratch(d.buf[card]) + half_off);
    h.rs_peer_bytes = ce_peer_stride_bytes(tokens, h.plan.width(), h.b16);
    h.ag_peer_bytes = ce_peer_stride_bytes(tokens, h.plan.width(), true);
    h.ag_send_buf = reinterpret_cast<bf16 *>(h.pack_base + 3u * h.rs_peer_bytes);
    h.rs_seq = ce_next_rs_seq(q, quad, p, h.ce_slot);
    const size_t stripes = static_cast<size_t>(h.plan.width() / mail::kMailMsgWords);
    const uint32_t zero = static_cast<uint32_t>(rows < 0);
    const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
    auto in_fn = [=](int tok, int col) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<float, mail::kMailMsgWords>(part + static_cast<size_t>(tok) * token_width + col);
    };
    const sycl::event ev_pack =
        h.b16 ? q.parallel_for(qrange, OctRsPackBf16K<-2, true, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                 h.pack_base, h.rs_peer_bytes, in_fn})
              : q.parallel_for(qrange, OctRsPackBf16K<-2, false, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                  h.pack_base, h.rs_peer_bytes, in_fn});
    const size_t r0_off = pair_slot_at(p, 0, n, 0) * sizeof(uint32_t);
    const size_t rs_flag_off = ce_rs_flag_off(p, h.ce_slot);
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int peer_rank = ce_send_order(h.own_rank, k);
      const int d_xor = peer_rank ^ h.own_rank;
      uint8_t *peer_r0 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(sock + peer_rank)]) + r0_off +
                         static_cast<size_t>(d_xor - 1) * h.rs_peer_bytes;
      const uint8_t *local_p = h.pack_base + static_cast<size_t>(d_xor - 1) * h.rs_peer_bytes;
      if (k == 1) h.ce.cq->memcpy(peer_r0, local_p, h.rs_peer_bytes, ev_pack);
      else h.ce.cq->memcpy(peer_r0, local_p, h.rs_peer_bytes);
      h.ev_rs_ce = h.ce.cq->memcpy(h.ce.flags[peer_rank] + rs_flag_off + static_cast<size_t>(h.own_rank) * kCeFlagLineStride,
                                   h.ce.seq_tab + static_cast<size_t>(h.rs_seq) * kCeFlagLineStride,
                                   kCeFlagLineStride * sizeof(uint32_t));
    }
    h.active = true;
    return h;
  }
  if (quad.cards == kWireCardsMax && (n % (4 * mail::kMailMsgWords)) == 0 && rows >= 2) {
    h.b16 = wire.bf16;
    const size_t inbox_words = pair_wire_words(n, quad.cards);
    QuadCeEntry *e = lookup_or_init_quad_ce(q, quad, inbox_words, true);
    sycl::queue *cq = copy_queue(q);
    if (!e || !cq) return h;
    h.rows_cap = kM;
    h.n_cap = n;
    h.plan = Plan{rows, n, n, p, Format::bf16, n, true, rows};
    h.rs_peer_bytes = ce_peer_stride_bytes(rows, n / 4, h.b16);
    h.ag_peer_bytes = ce_peer_stride_bytes(rows, n / 4, true);
    const size_t parity_b = static_cast<size_t>(kM) * static_cast<size_t>(n) * sizeof(uint32_t);
    if (3u * h.rs_peer_bytes > parity_b || 3u * h.ag_peer_bytes > parity_b) return h;
    const size_t one_stage = (3u * h.rs_peer_bytes + h.ag_peer_bytes + 255u) & ~size_t(255u);
    const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    uint8_t *stage = ensure_tp4_stage(e, zctx, h.own_rank, (dual_parity ? 2u : 1u) * one_stage);
    if (!stage) return h;
    if (!dual_parity) ce_wait_prev_stage(q, quad);
    h.ce.cq = cq;
    for (int r = 0; r < kWireCardsMax; ++r) h.ce.flags[r] = e->flags[r];
    h.ce.seq_tab = e->seq_tab[h.own_rank];
    h.ce.inbox_slot_bytes = parity_b;
    h.pack_base = stage + (dual_parity ? static_cast<size_t>(p) * one_stage : 0u);
    h.ag_send_buf = reinterpret_cast<bf16 *>(h.pack_base + 3u * h.rs_peer_bytes);
    h.ce_slot = 0;
    h.rs_seq = ce_next_rs_seq(q, quad, p, 0);
    const size_t items = static_cast<size_t>(rows) * static_cast<size_t>(n / (4 * mail::kMailMsgWords));
    const uint32_t zero = static_cast<uint32_t>(rows < 0);
    const sycl::event ev_pack =
        h.b16 ? quad_ce_rs_pack<true>(q, h.own_rank, part, 0, items, h.pack_base, h.rs_peer_bytes, zero)
              : quad_ce_rs_pack<false>(q, h.own_rank, part, 0, items, h.pack_base, h.rs_peer_bytes, zero);
    const size_t r0_off = static_cast<size_t>(p) * parity_b;
    const size_t rs_flag_off = ce_rs_flag_off(p, 0);
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int peer_rank = ce_send_order(h.own_rank, k);
      const int d_xor = peer_rank ^ h.own_rank;
      uint8_t *peer_r0 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(peer_rank)]) + r0_off +
                         static_cast<size_t>(d_xor - 1) * h.rs_peer_bytes;
      const uint8_t *local_p = h.pack_base + static_cast<size_t>(d_xor - 1) * h.rs_peer_bytes;
      if (k == 1) cq->memcpy(peer_r0, local_p, h.rs_peer_bytes, ev_pack);
      else cq->memcpy(peer_r0, local_p, h.rs_peer_bytes);
      h.ev_rs_ce = cq->memcpy(e->flags[peer_rank] + rs_flag_off + static_cast<size_t>(h.own_rank) * kCeFlagLineStride,
                              e->seq_tab[h.own_rank] + static_cast<size_t>(h.rs_seq) * kCeFlagLineStride,
                              kCeFlagLineStride * sizeof(uint32_t));
    }
    h.active = true;
  }
  return h;
}

sycl::event hop3::ce_reduce_hop3_ag_start(sycl::queue &q, CeReduceHandle &h) {
  if (!h.active) return {};
  const auto &quad = h.wire.quad;
  const int p = h.plan.parity;
  const int sock = quad.card & ~3;
  const uint32_t zero = static_cast<uint32_t>(h.plan.rows < 0);
  h.ag_seq = ce_next_ag_seq(q, quad, p, h.ce_slot);
  const size_t rs_flag_off = ce_rs_flag_off(p, h.ce_slot);
  const size_t ag_flag_off = ce_ag_flag_off(p, h.ce_slot);
  if (h.oct) {
    const int tokens = h.plan.tokens();
    const int token_width = h.plan.token_width;
    const size_t stripes = static_cast<size_t>(h.plan.width() / mail::kMailMsgWords);
    const sycl::nd_range<2> qrange({static_cast<size_t>(tokens), stripes}, {1, stripes});
    const uint8_t *own_r0 =
        reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(quad.card)]) +
        pair_slot_at(p, 0, h.plan.n, 0) * sizeof(uint32_t);
    const uint32_t *own_rs_flags = h.ce.flags[h.own_rank] + rs_flag_off;
    uint32_t *epoch_s = quad.dma.sent + slice_epoch_off(h.hop3_slot);
    const float *part = h.part;
    auto in_fn = [=](int tok, int col) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<float, mail::kMailMsgWords>(part + static_cast<size_t>(tok) * token_width + col);
    };
    sycl::event ev_ready;
    if (h.plan.fuse_rs_i8()) {
      ev_ready =
          h.b16 ? q.parallel_for(qrange, OctRsTakeCeI8K<-2, true, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                   h.wire.wait_cycles, h.wire.error,
                                                                                   own_r0, h.rs_peer_bytes, own_rs_flags,
                                                                                   h.rs_seq, h.send_buf,
                                                                                   h.plan.slice_scales(h.send_buf, tokens),
                                                                                   epoch_s, in_fn})
                : q.parallel_for(qrange, OctRsTakeCeI8K<-2, false, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                    h.wire.wait_cycles, h.wire.error,
                                                                                    own_r0, h.rs_peer_bytes, own_rs_flags,
                                                                                    h.rs_seq, h.send_buf,
                                                                                    h.plan.slice_scales(h.send_buf, tokens),
                                                                                    epoch_s, in_fn});
    } else {
      ev_ready =
          h.b16 ? q.parallel_for(qrange, OctRsTakeCeK<-2, true, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                 h.wire.wait_cycles, h.wire.error,
                                                                                 own_r0, h.rs_peer_bytes, own_rs_flags,
                                                                                 h.rs_seq, h.send_buf, epoch_s,
                                                                                 h.plan.format, in_fn})
                : q.parallel_for(qrange, OctRsTakeCeK<-2, false, decltype(in_fn)>{h.own_rank, stripes, 0, zero,
                                                                                  h.wire.wait_cycles, h.wire.error,
                                                                                  own_r0, h.rs_peer_bytes, own_rs_flags,
                                                                                  h.rs_seq, h.send_buf, epoch_s,
                                                                                  h.plan.format, in_fn});
    }
    (void)ev_ready;
    h.ev_dma = hop3::copy_to_peer(q, h.recv_peer, h.send_buf, h.plan.slice_bytes(tokens));
    const sycl::event ev_add =
        wait_add_ce_slice(q, h.plan, h.wire, h.hop3_slot, 0, tokens, h.send_buf, h.recv_own, h.out, h.ag_send_buf);
    const size_t r1_off = (pair_hop_words(h.plan.n) + pair_slot_at(p, 0, h.plan.n, 0)) * sizeof(uint32_t);
    for (int k = 1; k < kWireCardsMax; ++k) {
      const int peer_rank = ce_send_order(h.own_rank, k);
      const int d_xor = peer_rank ^ h.own_rank;
      uint8_t *peer_r1 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(sock + peer_rank)]) + r1_off +
                         static_cast<size_t>(d_xor - 1) * h.ag_peer_bytes;
      if (k == 1) h.ce.cq->memcpy(peer_r1, h.ag_send_buf, h.ag_peer_bytes, ev_add);
      else h.ce.cq->memcpy(peer_r1, h.ag_send_buf, h.ag_peer_bytes);
      h.ev_ag_ce = h.ce.cq->memcpy(h.ce.flags[peer_rank] + ag_flag_off + static_cast<size_t>(h.own_rank) * kCeFlagLineStride,
                                   h.ce.seq_tab + static_cast<size_t>(h.ag_seq) * kCeFlagLineStride,
                                   kCeFlagLineStride * sizeof(uint32_t));
    }
    return h.ev_ag_ce;
  }
  const size_t parity_b = h.ce.inbox_slot_bytes;
  const size_t items = static_cast<size_t>(h.plan.rows) * static_cast<size_t>(h.plan.n / (4 * mail::kMailMsgWords));
  const uint8_t *own_r0 =
      reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(h.own_rank)]) + static_cast<size_t>(p) * parity_b;
  const uint32_t *own_rs_flags = h.ce.flags[h.own_rank] + rs_flag_off;
  const sycl::event ev_sum =
      h.b16 ? quad_ce_rs_sum<true>(q, h.own_rank, h.part, 0, items, own_r0, h.rs_peer_bytes, own_rs_flags, h.rs_seq,
                                   h.wire.wait_cycles, h.wire.error, h.out, h.ag_send_buf, zero)
            : quad_ce_rs_sum<false>(q, h.own_rank, h.part, 0, items, own_r0, h.rs_peer_bytes, own_rs_flags, h.rs_seq,
                                    h.wire.wait_cycles, h.wire.error, h.out, h.ag_send_buf, zero);
  const size_t r1_off = (2u + static_cast<size_t>(p)) * parity_b;
  for (int k = 1; k < kWireCardsMax; ++k) {
    const int peer_rank = ce_send_order(h.own_rank, k);
    const int d_xor = peer_rank ^ h.own_rank;
    uint8_t *peer_r1 = reinterpret_cast<uint8_t *>(quad.inbox[static_cast<size_t>(peer_rank)]) + r1_off +
                       static_cast<size_t>(d_xor - 1) * h.ag_peer_bytes;
    if (k == 1) h.ce.cq->memcpy(peer_r1, h.ag_send_buf, h.ag_peer_bytes, ev_sum);
    else h.ce.cq->memcpy(peer_r1, h.ag_send_buf, h.ag_peer_bytes);
    h.ev_ag_ce = h.ce.cq->memcpy(h.ce.flags[peer_rank] + ag_flag_off + static_cast<size_t>(h.own_rank) * kCeFlagLineStride,
                                 h.ce.seq_tab + static_cast<size_t>(h.ag_seq) * kCeFlagLineStride,
                                 kCeFlagLineStride * sizeof(uint32_t));
  }
  return h.ev_ag_ce;
}

sycl::event hop3::ce_reduce_finish(sycl::queue &q, CeReduceHandle &h, const MhcPostPreArgs *mhc) {
  if (!h.active) {
    if (mhc != nullptr) {
      return pair_reduce_mhc_post_pre(q, h.plan.rows, h.plan.n, h.part, h.wire, h.plan.parity, h.out, mhc->shape,
                                      mhc->res, mhc->weights, mhc->scratch, mhc->norm_w, mhc->x, mhc->mix, mhc->prev);
    }
    return pair_reduce(q, h.plan.rows, h.plan.n, h.part, &h.wire, h.plan.parity, h.out);
  }
  const auto &quad = h.wire.quad;
  const int p = h.plan.parity;
  const uint32_t *own_ag_flags = h.ce.flags[h.own_rank] + ce_ag_flag_off(p, h.ce_slot);
  const uint8_t *own_r1 =
      h.oct ? (reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(quad.card)]) +
               (pair_hop_words(h.plan.n) + pair_slot_at(p, 0, h.plan.n, 0)) * sizeof(uint32_t))
            : (reinterpret_cast<const uint8_t *>(quad.inbox[static_cast<size_t>(h.own_rank)]) +
               (2u + static_cast<size_t>(p)) * h.ce.inbox_slot_bytes);
  const int tokens = h.plan.tokens();
  const size_t stripes = static_cast<size_t>(h.plan.width() / mail::kMailMsgWords);
  sycl::event ev;
  if (mhc != nullptr && mhc_esimd::cache_enabled() && mhc->weights.fn != nullptr &&
      (mhc->shape.hidden == 4096 || mhc->shape.hidden == 5120) &&
      (h.oct ? (mhc->shape.hidden == h.plan.token_width) : (h.plan.n % mhc->shape.hidden == 0))) {
    const int H = mhc->shape.hidden;
    const int max_mhc_tok = h.oct ? tokens : (h.plan.rows * (h.plan.n / H));
    const int live_tok = h.wire.quad.dma.live_tokens;
    const int mhc_tokens = (!h.oct && live_tok > 0 && live_tok < max_mhc_tok) ? live_tok : max_mhc_tok;
    const size_t mhc_stripes = static_cast<size_t>(H / (4 * mail::kMailMsgWords));
    const bf16 *fn_vnni = mhc_esimd::cached_fn_vnni(q, mhc->shape.width(), mhc->weights.fn);
    if (fn_vnni != nullptr) {
      ev = ce_ag_mhc_post_pre_slice(q, h.own_rank, 0, mhc_tokens, mhc_stripes, own_r1, h.ag_peer_bytes, own_ag_flags,
                                    h.ag_seq, h.wire.wait_cycles, h.wire.error, h.out, *mhc, fn_vnni);
      ce_record_last_event(q, quad, h.ev_ag_ce);
      h.active = false;
      return ev;
    }
  }
  ev = ce_ag_take_slice(q, h.own_rank, 0, tokens, stripes, own_r1, h.ag_peer_bytes, own_ag_flags, h.ag_seq,
                        h.wire.wait_cycles, h.wire.error, h.out);
  ce_record_last_event(q, quad, h.ev_ag_ce);
  h.active = false;
  if (mhc != nullptr) {
    const int H = mhc->shape.hidden;
    const int max_mhc_tok = h.oct ? tokens : (h.plan.rows * (h.plan.n / H));
    const int live_tok = h.wire.quad.dma.live_tokens;
    const int mhc_tokens = (!h.oct && live_tok > 0 && live_tok < max_mhc_tok) ? live_tok : max_mhc_tok;
    return mhc_post_pre(q, mhc->shape, mhc_tokens, mhc->res, h.out, mhc->weights, mhc->scratch, mhc->norm_w, mhc->x,
                        mhc->mix, mhc->prev)
        .done;
  }
  return ev;
}

// The allocator may already have touched or bound this host page. Ask
// Linux to move existing pages too. Pinned pages, restricted policies
// and single-node hosts can refuse the hint without affecting the wire.
static void bind_socket_one(uint32_t *flag) {
#if defined(__linux__) && defined(SYS_mbind)
  static const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) return;
  const uintptr_t base = reinterpret_cast<uintptr_t>(flag) & ~static_cast<uintptr_t>(page - 1);
  // Two flag sets for four cards. No lock or syscall on subsequent submissions.
  static thread_local uintptr_t seen[8]{};
  static thread_local unsigned next = 0;
  for (auto addr : seen)
    if (addr == base) return;
  const unsigned long mask = 1ul << 1;
  syscall(SYS_mbind, reinterpret_cast<void *>(base), page, MPOL_BIND, &mask, sizeof mask * 8, MPOL_MF_MOVE);
  seen[next++ % 8] = base;
#else
  (void)flag;
#endif
}

void hop3::check_dma(sycl::queue &q, const WireQuad &quad) {
  const OctDma &d = quad.dma;
  const size_t card = static_cast<size_t>(quad.card), peer = card ^ 4;
  const auto ctx = q.get_context();
  if (!q.is_in_order() || sycl::get_pointer_type(d.flags[peer], ctx) != sycl::usm::alloc::host ||
      sycl::get_pointer_type(d.flags[card], ctx) != sycl::usm::alloc::host ||
      sycl::get_pointer_type(d.buf[card], ctx) != sycl::usm::alloc::device)
    throw std::invalid_argument("TP8 requires an in-order queue, host flags and VRAM payloads");
  if (card >= 4) bind_socket_one(d.flags[card]);
}

bool hop3::wide_rs_i8_enabled(sycl::queue &q) { return mhc_esimd::has_32_xe_cores(q); }

sycl::event hop3::copy_add_rs_ag_mhc_post_pre_mpk(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send,
                                                  float *ss_scratch, bf16 *block_out, const MhcPostPreArgs &mhc,
                                                  const bf16 *fn_vnni) {
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const bool local_is_lo = wire.quad.card < 4;
  const bool i8 = plan.format == Format::i8;
  const bool small = plan.tokens() <= mpk128::kSub;
  static_assert(kI8FusedMaxTokens == mpk128::kSub);
  if (i8 && !small) {
    copy_add(q, plan, wire, send, block_out, true);
    return gather_take_mhc_post_pre_slice(q, plan, mail::intra_quad_peers(wire.quad), 0, plan.tokens(),
                                          wire.wait_cycles, wire.error, block_out, mhc, fn_vnni);
  }
  // Cross-socket Hop 3 runs on q.memcpy (UR-managed copy path, never the raw imported bcs copy_queue).
  hop3::copy_to_peer(q, plan.receive(d.buf[peer]), send, plan.bytes());
  constexpr bool eager_copy = false;
  const float *recv_own = plan.receive(d.buf[card]);
  auto launch = [&]<int KC>() {
    if (i8)
      return oct_dma_rs_ag_mhc_post_pre_mpk_launch<KC, true, true>(q, plan, wire, send, recv_own, local_is_lo,
                                                                   ss_scratch, block_out, mhc, fn_vnni, eager_copy);
    return small ? oct_dma_rs_ag_mhc_post_pre_mpk_launch<KC, false, true>(q, plan, wire, send, recv_own, local_is_lo,
                                                                          ss_scratch, block_out, mhc, fn_vnni, eager_copy)
                 : oct_dma_rs_ag_mhc_post_pre_mpk_launch<KC, false, false>(q, plan, wire, send, recv_own, local_is_lo,
                                                                           ss_scratch, block_out, mhc, fn_vnni, eager_copy);
  };
  return mhc.shape.hidden == 5120 ? launch.template operator()<40>() : launch.template operator()<32>();
}

sycl::event hop3::copy_add(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send, bf16 *out,
                           bool force_split_ag) {
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card), peer = card ^ 4;
  const bool local_is_lo = wire.quad.card < 4;
  const auto qp = mail::intra_quad_peers(wire.quad);
  const bool i8 = plan.format == Format::i8;
  // The peer's VRAM address goes exclusively to the copy engine.
  hop3::copy_to_peer(q, plan.receive(d.buf[peer]), send, plan.bytes());
  const auto inputs = plan.add_inputs(send, plan.receive(d.buf[card]), wire.quad.card);
  auto add = [&]<int Cols>() {
    if (i8)
      return oct_dma_wait_add<Cols, true>(q, plan, inputs.lo, inputs.hi, local_is_lo, d.flags[card], d.flags[peer],
                                          d.sent, wire.wait_cycles, wire.error, out, qp, force_split_ag);
    return oct_dma_wait_add<Cols>(q, plan, inputs.lo, inputs.hi, local_is_lo, d.flags[card], d.flags[peer], d.sent,
                                  wire.wait_cycles, wire.error, out, qp, force_split_ag);
  };
  auto ev = plan.add_cols() == 256 ? add.template operator()<256>()
          : plan.add_cols() == 128 ? add.template operator()<128>()
                                   : add.template operator()<kCols>();
  if (plan.split_rs() && !force_split_ag) return gather_take(q, plan, qp, wire.wait_cycles, wire.error, out);
  return ev;
}

sycl::event hop3::copy_add_mhc_post_pre(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send,
                                        bf16 *block_out, const MhcPostPreArgs &mhc) {
  const bool valid_mhc = mhc.res && mhc.x && mhc.mix && mhc.weights.fn && mhc.weights.base && mhc.weights.scale &&
                         mhc.scratch.part && mhc.scratch.count && plan.rows <= mhc.shape.rows_cap;
  const bool can_fuse = valid_mhc && can_fuse_mhc_post_pre(plan, mhc.shape, plan.rows) && mhc.norm_w != nullptr &&
                        mhc_esimd::cache_enabled();
  const bf16 *fn_vnni = can_fuse ? mhc_esimd::cached_fn_vnni(q, mhc.shape.width(), mhc.weights.fn) : nullptr;
  return copy_add_mhc_post_pre_impl(q, plan, wire, send, block_out, mhc, fn_vnni);
}

sycl::event hop3::reduce_oct_dma_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire,
                                              int parity, bf16 *block_out, const MhcPostPreArgs &mhc) {
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card);
  const auto &pol = policy();
  const int token_width = d.token_width ? d.token_width : n;
  if (token_width <= 0 || token_width % kCols || n % token_width)
    throw std::invalid_argument("TP8 requires whole tokens aligned to 64 columns");
  const int p = parity & 1;
  if (pol.rs && use_stripes(rows, n, token_width)) {
    const int max_tokens = rows * (n / token_width);
    const int tokens = (d.live_tokens > 0 && d.live_tokens < max_tokens) ? d.live_tokens : max_tokens;
    const Plan plan{rows, n, d.n_max, p, pol.format(tokens), token_width, true, tokens};
    const bool valid_mhc = block_out != nullptr && mhc.res && mhc.x && mhc.mix && mhc.weights.fn &&
                           mhc.weights.base && mhc.weights.scale && tokens <= mhc.shape.rows_cap;
    const bool can_fuse = valid_mhc && can_fuse_striped_mhc_post_pre(plan, mhc.shape) && mhc_esimd::cache_enabled();
    const bf16 *fn_vnni = can_fuse ? mhc_esimd::cached_fn_vnni(q, mhc.shape.width(), mhc.weights.fn) : nullptr;
    if (part == nullptr) {
      // Deferred TP8 R=2..16 MoE path: oct_intra_quad_rs_only already produced send + sent[0].
      check_dma(q, wire.quad);
      float *send = plan.send(d.buf[card], d.hold);
      float *ss_scratch = plan.scratch(d.buf[card]);
      const bool fuse_mhc_mpk =
          fn_vnni != nullptr && can_fuse_striped_decode_mhc_mpk(plan, mhc.shape, mhc.norm_w) &&
          mhc.scratch.part != nullptr && mhc.scratch.count != nullptr && wide_rs_i8_enabled(q);
      if (fuse_mhc_mpk) return copy_add_rs_ag_mhc_post_pre_mpk(q, plan, wire, send, ss_scratch, block_out, mhc, fn_vnni);
      const sycl::event ev = copy_add(q, plan, wire, send, block_out, fn_vnni != nullptr);
      if (fn_vnni != nullptr) {
        const mail::QuadPeers qp = mail::intra_quad_peers(wire.quad);
        return gather_take_mhc_post_pre_slice(q, plan, qp, 0, tokens, wire.wait_cycles, wire.error, block_out, mhc,
                                              fn_vnni);
      }
      return mhc_post_pre(q, mhc.shape, tokens, mhc.res, block_out, mhc.weights, mhc.scratch, mhc.norm_w, mhc.x,
                          mhc.mix, mhc.prev)
          .done;
    }
    if (fn_vnni != nullptr) {
      return oct_intra_quad<-1>(
          q, rows, n, wire, p, block_out,
          [=](int tok, int col) SYCL_ESIMD_FUNCTION {
            return esimd::block_load<float, mail::kMailMsgWords>(part + static_cast<size_t>(tok) * token_width + col);
          },
          &mhc, fn_vnni);
    }
    oct_intra_quad<-1>(q, rows, n, wire, p, block_out, [=](int tok, int col) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<float, mail::kMailMsgWords>(part + static_cast<size_t>(tok) * token_width + col);
    });
    return mhc_post_pre(q, mhc.shape, tokens, mhc.res, block_out, mhc.weights, mhc.scratch, mhc.norm_w, mhc.x,
                        mhc.mix, mhc.prev)
        .done;
  }
  check_dma(q, wire.quad);
  const int tokens = rows * (n / token_width);
  const Plan plan{rows, n, d.n_max, p, pol.format(tokens), token_width};
  // Prepare VNNI weights before intra-quad exchange so cold packing never stalls between intra-quad and Hop-3 DMA.
  const bool valid_mhc = mhc.res && mhc.x && mhc.mix && mhc.weights.fn && mhc.weights.base && mhc.weights.scale &&
                         mhc.scratch.part && mhc.scratch.count && plan.rows <= mhc.shape.rows_cap;
  const bool can_fuse = valid_mhc && can_fuse_mhc_post_pre(plan, mhc.shape, plan.rows) && mhc.norm_w != nullptr &&
                        mhc_esimd::cache_enabled();
  const bf16 *fn_vnni = can_fuse ? mhc_esimd::cached_fn_vnni(q, mhc.shape.width(), mhc.weights.fn) : nullptr;
  float *qout = plan.scratch(d.buf[card]);
  float *send = plan.send(d.buf[card], qout);
  const mail::QuadPeers qp = mail::intra_quad_peers(wire.quad);
  const bool i8 = plan.format == Format::i8;
  float *dst_buf = i8 ? qout : send;
  const int ic = (rows == 1 && n == 5120) ? mail::kMailMsgWords : mail::quad_cols(rows, n, false);
  ce_clean_dirty_inbox(q, wire.quad, pair_wire_words(n, wire.quad.cards), wire.wait_cycles, wire.error);
  if (ic == 256) xenithium::kernels::oct_intra_quad<256>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  else if (ic == 128) xenithium::kernels::oct_intra_quad<128>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  else xenithium::kernels::oct_intra_quad<kCols>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  if (i8) {
    if (token_width % 128 == 0) oct_quant_i8_full<128>(q, plan, qout, send, d.sent);
    else oct_quant_i8_full<kCols>(q, plan, qout, send, d.sent);
  }
  return copy_add_mhc_post_pre_impl(q, plan, wire, send, block_out, mhc, fn_vnni);
}

bool oct_dma_mhc_post_pre_supported(const PairWire *wire, const MhcShape &s, int rows, const float *norm_w,
                                    bool own_partial) {
  if (!wire || wire->owner.on() || wire->i8 || !wire->quad.on()) return false;
  if (wire->quad.cards == kWireCardsMax) {
    if (!wire->quad.complete()) return false;
    if (!mhc_esimd::cache_enabled()) return false;
    // Accept both Attention (wire->inbox != nullptr) and deferred MoE decode (wire->inbox == nullptr,
    // wire->quad.complete() == true) for PP2 TP4 R=1..16, plus TP4 prefill CE RS+AG + mHC fusion.
    if (hop3::can_fuse_quad_decode_mhc_mpk(wire->quad.cards, rows, s, norm_w)) return true;
    return hop3::can_fuse_quad_prefill_ce_mhc(wire->quad.cards, rows, wire->quad.dma.live_tokens, s);
  }
  if (wire->bf16 || wire->quad.cards != kWireOctMax || !wire->quad.complete() || !wire->quad.dma.on() ||
      s.hidden > wire->quad.dma.n_max)
    return false;
  const OctDma &d = wire->quad.dma;
  const int token_width = d.token_width ? d.token_width : s.hidden;
  if (token_width != s.hidden) return false;
  const auto &pol = hop3::policy();
  if (d.token_width == s.hidden && d.n_max > s.hidden) {
    const int fold_max = d.n_max / s.hidden;
    const int tokens = d.live_tokens > 0 ? d.live_tokens : rows * fold_max;
    if (!pol.rs || rows < 2 || tokens < 2 || tokens > s.rows_cap) return false;
    const hop3::Plan plan{rows, d.n_max, d.n_max, 0, pol.format(tokens), token_width, true, tokens};
    return hop3::can_fuse_striped_mhc_post_pre(plan, s) && mhc_esimd::cache_enabled();
  }
  if (!norm_w || rows < 1 || rows > s.rows_cap) return false;
  if (pol.rs && hop3::use_stripes(rows, s.hidden, token_width)) {
    // Accept both Attention and deferred MoE decode (R=2..16) whenever wire->quad.complete() is true.
    if (rows < 2 || rows > hop3::kWideRsMaxTokens) return false;
    const hop3::Plan plan{rows, s.hidden, d.n_max, 0, pol.format(rows), token_width, true, rows};
    return (hop3::can_fuse_striped_decode_mhc_mpk(plan, s, norm_w) ||
            (own_partial && hop3::can_fuse_decode_ce_mhc(plan, s, norm_w))) &&
           mhc_esimd::cache_enabled();
  }
  if (rows > 8) return false;
  const hop3::Plan plan{rows, s.hidden, d.n_max, 0, pol.format(rows), token_width, false};
  return hop3::can_fuse_mhc_post_pre(plan, s, rows) && mhc_esimd::cache_enabled();
}

sycl::event pair_reduce_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                     bf16 *block_out, const MhcShape &s, bf16 *res, const MhcWeights &w,
                                     const MhcScratch &sc, const float *norm_w, bf16 *x, MhcMix *mix,
                                     const MhcMix *prev) {
  const hop3::MhcPostPreArgs mhc{s, res, w, sc, norm_w, x, mix, prev};
  if (wire.quad.cards == kWireCardsMax) return reduce_quad_mhc_post_pre(q, rows, n, part, wire, parity, block_out, mhc);
  return hop3::reduce_oct_dma_mhc_post_pre(q, rows, n, part, wire, parity, block_out, mhc);
}

sycl::event reduce_oct_dma(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  const OctDma &d = wire.quad.dma;
  const size_t card = static_cast<size_t>(wire.quad.card);
  const auto &policy = hop3::policy();
  const int token_width = d.token_width ? d.token_width : n;
  if (token_width <= 0 || token_width % kCols || n % token_width)
    throw std::invalid_argument("TP8 requires whole tokens aligned to 64 columns");
  if (policy.rs && hop3::use_stripes(rows, n, token_width)) {
    return hop3::oct_intra_quad<0>(q, rows, n, wire, parity, out, [=](int tok, int col) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<float, mail::kMailMsgWords>(part + static_cast<size_t>(tok) * token_width + col);
    });
  }
  hop3::check_dma(q, wire.quad);
  const int tokens = rows * (n / token_width);
  const hop3::Plan plan{rows, n, d.n_max, parity, policy.format(tokens), token_width};
  float *qout = plan.scratch(d.buf[card]);
  float *send = plan.send(d.buf[card], qout);
  // Only intra-socket inboxes reach the ESIMD exchange. The peer's VRAM
  // address goes exclusively to the copy engine, in either precision.
  const mail::QuadPeers qp = mail::intra_quad_peers(wire.quad);
  const bool i8 = plan.format == hop3::Format::i8;
  float *dst_buf = i8 ? qout : send;
  const int ic = (rows == 1 && n == 5120) ? mail::kMailMsgWords : mail::quad_cols(rows, n, false);
  hop3::ce_clean_dirty_inbox(q, wire.quad, pair_wire_words(n, wire.quad.cards), wire.wait_cycles, wire.error);
  if (ic == 256) oct_intra_quad<256>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  else if (ic == 128) oct_intra_quad<128>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  else oct_intra_quad<kCols>(q, plan, part, qp, wire.wait_cycles, wire.error, dst_buf, d.sent);
  if (i8) {
    if (token_width % 128 == 0) oct_quant_i8_full<128>(q, plan, qout, send, d.sent);
    else oct_quant_i8_full<kCols>(q, plan, qout, send, d.sent);
  }
  return hop3::copy_add(q, plan, wire, send, out);
}

int oct_dma_min_rows() {
  static const int v = [] {
    const char *e = util::env_value("XEN_TP8_DMA_MIN_ROWS");
    return e && *e ? std::atoi(e) : 1;
  }();
  return v;
}
size_t owner_sum_words(int n_max) { return 2ull * kWireCardsMax * kOwnerRowsMax * static_cast<size_t>(n_max); }
size_t owner_share_words(int n_max) { return 2ull * kM * static_cast<size_t>(n_max / 2); }
size_t owner_sum_copy_elems(int n_max) { return 2ull * kWireCardsMax * kOwnerRowsMax * static_cast<size_t>(n_max); }
sycl::event owner_mail_init(sycl::queue &q, uint32_t *inbox, size_t words) { return q.fill(inbox, kPairMailEmpty, words); }

sycl::event owner_share(sycl::queue &q, int rows, int n, bf16 *buf, const OwnerShare &share, int parity) {
  if (rows < kOwnerMinRows || rows > kM || n < 128 || n % 128) throw std::invalid_argument("owner_share: rows 4..kPairRows (32), n % 128 == 0");
  if (!share.mail.complete() || !share.error)
    throw std::invalid_argument("owner_share: the mailbox needs its card in 0..3 (got " + std::to_string(share.mail.card) + "), every card's inbox and an error word");
  if (share.copy.on() && rows >= kOwnerShareCopyMinRows && n % 512 == 0) return share_copy(q, rows, n, buf, share);  // (its take: rows of whole KiB)
  const int p = parity & 1;
  if (rows >= kOwnerShareWideRows && n % 512 == 0) return share_rows<256>(q, rows, n, buf, share, p);
  if (n % 256 == 0) return share_rows<128>(q, rows, n, buf, share, p);
  return share_rows<64>(q, rows, n, buf, share, p);
}

sycl::event pair_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire *wire, int parity, bf16 *out) {
  if (rows < 1 || rows > kM || n % kCols) throw std::invalid_argument("pair_reduce: rows 1..kPairRows (32), n % 64 == 0");
  if (!wire) return reduce<false, false, kCols>(q, rows, n, part, PairWire{}, 0, out);
  const int p = parity & 1;
  if (wire->owner.on()) {  // this card's own rows only
    if (!wire->owner.complete() || !wire->error)
      throw std::invalid_argument("pair_reduce: an owner sum needs its card in 0..3 (got " + std::to_string(wire->owner.card) + "), every card's inbox and an error word");
    if (rows < kOwnerMinRows || wire->bf16 || wire->i8) throw std::invalid_argument("pair_reduce: an owner sum takes 4+ rows of fp32 partials");
    if (wire->copy.on() && rows >= kOwnerCopyMinRows && n % kOwnerSumCols == 0) return owner_reduce_copy<kOwnerSumCols>(q, rows, n, part, *wire, p, out);
    return n % kOwnerSumCols == 0 ? owner_reduce<kOwnerSumCols>(q, rows, n, part, *wire, p, out) : owner_reduce<kCols>(q, rows, n, part, *wire, p, out);
  }
  if (wire->quad.on()) {
    check_quad(wire->quad, "pair_reduce");
    if (wire->i8) throw std::invalid_argument("pair_reduce: the int8 wire is two-card only");
    if (wire->quad.cards == kWireOctMax && !wire->bf16 && wire->quad.dma.on() && n <= wire->quad.dma.n_max)
      return reduce_oct_dma(q, rows, n, part, *wire, p, out);
    return reduce_wire<true>(q, rows, n, part, *wire, p, out);
  }
  if (wire->i8) {
    const int ci = pair_cols_i8(rows, n);
    if (ci == 1024) return reduce_i8<1024>(q, rows, n, part, *wire, p, out);
    if (ci == 512) return reduce_i8<512>(q, rows, n, part, *wire, p, out);
    if (ci == 256) return reduce_i8<256>(q, rows, n, part, *wire, p, out);
    if (ci == 128) return reduce_i8<128>(q, rows, n, part, *wire, p, out);
    return reduce_i8<kCols>(q, rows, n, part, *wire, p, out);
  }
  return reduce_wire<false>(q, rows, n, part, *wire, p, out);
}

// ---- a prompt's attention output by row owner (wire.hpp) ----
class SocketRowSendK;
class SocketRowTakeK;
class RowGatherSendK;
class RowGatherTakeK;
class RowOwnerSumK;
class RowOwnerTakeMhcK;
namespace {
constexpr int kScatterWords = 128, kScatterCols = 2 * kScatterWords;
// The slot of (the owner's row, the source's rank ^ the owner's, column) in the owner's inbox. The parity is inside the
// row index: a call with fewer rows then never writes a word that the call before it still has to take.
inline size_t scatter_slot(int own_row, int delta, int parity, int width, int col) SYCL_ESIMD_FUNCTION {
  return ((static_cast<size_t>(own_row) * 3 + (delta - 1)) * 2 + parity) * (width / 2) + col / 2;
}
}  // namespace

sycl::event socket_row_scatter(sycl::queue &q, int rows, int width, const bf16 *src, const OwnerMail &box, int parity,
                               uint32_t *error, uint64_t wait_cycles, bf16 *dst) {
  if (rows < 1 || width < kScatterCols || width % kScatterCols) throw std::invalid_argument("socket_row_scatter: rows >= 1, width % 256 == 0");
  if (!box.complete() || !error || !q.is_in_order())
    throw std::invalid_argument("socket_row_scatter: needs the rank in 0..3 (got " + std::to_string(box.card) + "), every inbox, an error word and an in-order queue");
  const mail::OwnerBoxes boxes = mail::owner_boxes(box);
  const int own = (rows + kWireCardsMax - 1) / kWireCardsMax, rank = box.card, p = parity & 1;
  const sycl::nd_range<2> range({static_cast<size_t>(own), static_cast<size_t>(width / kScatterCols)}, {1, 1});
  // Two launches, as quad_split: the sends wait for nothing, so no card's takes can keep a peer's sends from starting.
  q.parallel_for<SocketRowSendK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_global_id(0)), col = static_cast<int>(it.get_global_id(1)) * kScatterCols;
#pragma unroll
    for (int d = 1; d < kWireCardsMax; ++d) {
      const int owner = rank ^ d, r = owner * own + row;
      esimd::simd<uint32_t, kScatterWords> words(0u);
      if (r < rows) {
        esimd::simd<bf16, kScatterCols> v;
        v.copy_from(src + static_cast<size_t>(r) * width + col);
        words = mail::pack_bf16<kScatterCols>(v);
      }
      mail::mail_send_words<kScatterWords>(boxes.of[owner] + scatter_slot(row, d, p, width, col), words, kPairMailEmpty, mail::kNanPairWord);
    }
  });
  return q.parallel_for<SocketRowTakeK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_global_id(0)), col = static_cast<int>(it.get_global_id(1)) * kScatterCols;
#pragma unroll
    for (int d = 0; d < kWireCardsMax; ++d) {
      esimd::simd<uint32_t, kScatterWords> words(0u);
      if (d != 0) {
        words = mail::mail_take_words<kScatterWords>(boxes.of[rank] + scatter_slot(row, d, p, width, col), kPairMailEmpty, wait_cycles, error, mail::kNanPairWord);
      } else if (rank * own + row < rows) {
        esimd::simd<bf16, kScatterCols> v;
        v.copy_from(src + static_cast<size_t>(rank * own + row) * width + col);
        words = mail::pack_bf16<kScatterCols>(v);
      }
      mail::unpack_bf16<kScatterCols>(words).copy_to(dst + static_cast<size_t>((rank ^ d) * own + row) * width + col);
    }
  });
}

sycl::event socket_row_gather(sycl::queue &q, int rows, int own, int width, bf16 *buf, const OwnerMail &box, int parity,
                              uint32_t *error, uint64_t wait_cycles) {
  if (rows < 1 || own < 1 || rows > kWireCardsMax * own || width < kScatterCols || width % kScatterCols)
    throw std::invalid_argument("socket_row_gather: 1 <= rows <= 4 own, width % 256 == 0");
  if (!box.complete() || !error || !q.is_in_order())
    throw std::invalid_argument("socket_row_gather: needs the rank in 0..3 (got " + std::to_string(box.card) + "), every inbox, an error word and an in-order queue");
  const mail::OwnerBoxes boxes = mail::owner_boxes(box);
  const int rank = box.card, p = parity & 1;
  const sycl::nd_range<2> range({static_cast<size_t>(own), static_cast<size_t>(width / kScatterCols)}, {1, 1});
  // Two launches, as socket_row_scatter. Rows past the end go as zeros: each card then takes a message from every mate in
  // every call, and that keeps a later call of this parity from writing a slot that still waits for its take.
  q.parallel_for<RowGatherSendK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_global_id(0)), col = static_cast<int>(it.get_global_id(1)) * kScatterCols;
    const int r = rank * own + row;
    esimd::simd<uint32_t, kScatterWords> words(0u);
    if (r < rows) {
      esimd::simd<bf16, kScatterCols> v;
      v.copy_from(buf + static_cast<size_t>(r) * width + col);
      words = mail::pack_bf16<kScatterCols>(v);
    }
#pragma unroll
    for (int d = 1; d < kWireCardsMax; ++d)
      mail::mail_send_words<kScatterWords>(boxes.of[rank ^ d] + scatter_slot(row, d, p, width, col), words, kPairMailEmpty, mail::kNanPairWord);
  });
  return q.parallel_for<RowGatherTakeK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(it.get_global_id(0)), col = static_cast<int>(it.get_global_id(1)) * kScatterCols;
#pragma unroll
    for (int d = 1; d < kWireCardsMax; ++d) {
      const esimd::simd<uint32_t, kScatterWords> words =
          mail::mail_take_words<kScatterWords>(boxes.of[rank] + scatter_slot(row, d, p, width, col), kPairMailEmpty, wait_cycles, error, mail::kNanPairWord);
      const int r = (rank ^ d) * own + row;
      if (r < rows) mail::unpack_bf16<kScatterCols>(words).copy_to(buf + static_cast<size_t>(r) * width + col);
    }
  });
}

namespace {
int row_owner_tokens(int rows, int n, const OctDma &dma) {
  const int most = rows * (dma.token_width ? n / dma.token_width : 1);
  return dma.live_tokens > 0 && dma.live_tokens < most ? dma.live_tokens : most;
}

// The all-gather's take of every slice and mhc_post_pre's single pass, in one launch. The plan's rows are a multiple of 4,
// one work-group for each 4. The last group also takes the padding rows after `tokens`: their mailbox words must go.
sycl::event row_owner_take_mhc(sycl::queue &q, const hop3::Plan &plan, mail::QuadPeers qp, int tokens, int own,
                               const PairWire &wire, bf16 *out, const hop3::MhcPostPreArgs &mhc, const bf16 *fn_vnni) {
  constexpr int kBr = 4, WG = mhc_esimd::kWgPipe5120, N = mail::kMailMsgWords;
  static_assert(kBr == kWireCardsMax);
  const MhcShape s = mhc.shape;
  const float *base = mhc.weights.base, *scale = mhc.weights.scale, *norm_w = mhc.norm_w;
  bf16 *res = mhc.res, *x = mhc.x;
  MhcMix *mix = mhc.mix;
  const MhcMix *prev = mhc.prev;
  uint32_t *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const hop3::GatherSlots slots = hop3::gather_slots(plan, plan.packed_gather());
  const sycl::nd_range<2> range({static_cast<size_t>(own), static_cast<size_t>(WG)}, {1, static_cast<size_t>(WG)});
  return q.parallel_for<RowOwnerTakeMhcK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<mhc_esimd::single_pass_slm_bytes<true, WG>()>();
    const int r0 = static_cast<int>(it.get_group(0)) * kBr, lid = static_cast<int>(it.get_local_id(1));
    const int live = tokens - r0 < kBr ? tokens - r0 : kBr;
    const auto owner = [=](int row) SYCL_ESIMD_FUNCTION -> int { return (row >= own) + (row >= 2 * own) + (row >= 3 * own); };
    for (int row = r0 + live; row < r0 + kBr; ++row) {
      const int from = owner(row);
      const size_t slot = slots.at(static_cast<uint32_t>((row - from * own) * WG + lid), from);
      (void)hop3::gather_take_128<true>(plan, qp, row, lid, from == qp.rank, wait_cycles, error, out, slot);
    }
    mhc_esimd::single_pass_row_block<true, true, true, WG>(
        s, r0, live, lid, res, fn_vnni, base, scale, norm_w, x, mix, prev,
        [&](int /*rb*/, int row, int /*col128*/) SYCL_ESIMD_FUNCTION -> esimd::simd<bf16, N> {
          const int from = owner(row);
          const size_t slot = slots.at(static_cast<uint32_t>((row - from * own) * WG + lid), from);
          return hop3::gather_take_128<true>(plan, qp, row, lid, from == qp.rank, wait_cycles, error, out, slot);
        });
  });
}

// The folded shader ring (hop3::oct_intra_quad) without its hop 1: the same slices, flags, copies and all-gather, in the
// row-owner form of the plan. mhc: one launch after the last slice takes every slice's rows and mixes them. Each slice
// has its own mailbox rows, and no card's sum waits for another card's take.
sycl::event row_owner_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out,
                             const hop3::MhcPostPreArgs *mhc, const bf16 *fn_vnni) {
  constexpr int N = mail::kMailMsgWords;
  const WireQuad &quad = wire.quad;
  const OctDma &dma = quad.dma;
  check_quad(quad, "pair_reduce_row_owner");
  const int width = dma.token_width ? dma.token_width : n;
  if (quad.cards != kWireOctMax || !dma.on() || !wire.error || n > dma.n_max) throw std::invalid_argument("pair_reduce_row_owner: eight cards with the Hop 3 DMA wire");
  if (rows < 1 || rows > kM || width < 4 * N || width % (4 * N) || n % width) throw std::invalid_argument("pair_reduce_row_owner: rows 1..kPairRows, whole tokens of a multiple of 512 columns");
  hop3::check_dma(q, quad);
  const int tokens = row_owner_tokens(rows, n, dma);
  const int own = (tokens + kWireCardsMax - 1) / kWireCardsMax;
  const size_t block = static_cast<size_t>(own) * width;  // one rank's rows
  const hop3::Plan plan{rows, n, dma.n_max, parity & 1, hop3::Format::bf16, width, true, own * kWireCardsMax, block};
  const mail::QuadPeers qp = mail::intra_quad_peers(quad);
  const size_t card = static_cast<size_t>(quad.card), lanes = static_cast<size_t>(plan.width() / N);
  const int nslices = plan.dma_slices();
  const size_t stride = plan.slice_stride(nslices);
  float *send = plan.send(dma.buf[card], dma.hold);
  float *recv_peer = plan.receive(dma.buf[card ^ 4]), *recv_own = plan.receive(dma.buf[card]);
  const uint32_t zero = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument, unknown to the compiler

  // A slice's "tokens" are quarter rows here: runs of plan.width() values of this card's own rows.
  const auto submit = [&](int s) {
    const size_t slot = static_cast<size_t>(s & (hop3::kMaxDmaSlices - 1));
    const int ntok = plan.slice_ntok(s, nslices);
    const float *from = part + plan.slice_elements(plan.slice_tok0(s, nslices));
    bf16 *to = reinterpret_cast<bf16 *>(send + slot * stride);
    uint32_t *epoch_at = dma.sent + hop3::slice_epoch_off(static_cast<int>(slot));
    q.parallel_for<RowOwnerSumK>(sycl::nd_range<2>({static_cast<size_t>(ntok), lanes}, {1, lanes}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const size_t at = (it.get_global_id(0) * lanes + it.get_global_id(1)) * N;
      const esimd::simd<float, N> p0 = esimd::block_load<float, N>(from + at);
      const esimd::simd<float, N> p1 = esimd::block_load<float, N>(from + block + at);
      const esimd::simd<float, N> p2 = esimd::block_load<float, N>(from + 2 * block + at);
      const esimd::simd<float, N> p3 = esimd::block_load<float, N>(from + 3 * block + at);
      const esimd::simd<bf16, N> sum = mail::opaque<N>(p0 + p1, zero) + mail::opaque<N>(p2 + p3, zero);
      sum.copy_to(to + at);
      if (at == 0) {  // hop 3's epoch: wait_add_rs_slice raises and waits for this count
        esimd::simd<uint32_t, 4> epoch = esimd::block_load<uint32_t, 4>(epoch_at);
        epoch += 1u;
        esimd::block_store<uint32_t, 4>(epoch_at, epoch);
      }
    });
    hop3::copy_to_peer(q, recv_peer + slot * stride, to, plan.slice_bytes(ntok));
  };
  for (int s = 0; s < std::min(nslices, hop3::kMaxDmaSlices); ++s) submit(s);
  sycl::event last;
  for (int s = 0; s < nslices; ++s) {
    const int slot = s & (hop3::kMaxDmaSlices - 1), tok0 = plan.slice_tok0(s, nslices), ntok = plan.slice_ntok(s, nslices);
    const size_t at = static_cast<size_t>(slot) * stride;
    hop3::wait_add_rs_slice(q, plan, wire, slot, tok0, ntok, send + at, recv_own + at, out, true);
    if (s >= 1 && s + hop3::kMaxDmaSlices - 1 < nslices) submit(s + hop3::kMaxDmaSlices - 1);
    if (!mhc) last = hop3::gather_take_slice(q, plan, qp, tok0, ntok, wire.wait_cycles, wire.error, out);
  }
  return mhc ? row_owner_take_mhc(q, plan, qp, tokens, own, wire, out, *mhc, fn_vnni) : last;
}
}  // namespace

sycl::event pair_reduce_row_owner(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out) {
  return row_owner_reduce(q, rows, n, part, wire, parity, out, nullptr, nullptr);
}

sycl::event pair_reduce_row_owner_mhc(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity, bf16 *out,
                                      const MhcShape &s, bf16 *res, const MhcWeights &w, const MhcScratch &sc,
                                      const float *norm_w, bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const OctDma &dma = wire.quad.dma;
  const int tokens = row_owner_tokens(rows, n, dma);
  const bool fuse = s.hidden == 5120 && (dma.token_width ? dma.token_width : n) == s.hidden && s.streams == kMhcStreams &&
                    s.lag_pre && norm_w && res && x && mix && w.fn && w.base && w.scale && tokens <= s.rows_cap &&
                    mhc_esimd::cache_enabled();
  if (const bf16 *fn_vnni = fuse ? mhc_esimd::cached_fn_vnni(q, s.width(), w.fn) : nullptr) {
    const hop3::MhcPostPreArgs mhc{s, res, w, sc, norm_w, x, mix, prev};
    return row_owner_reduce(q, rows, n, part, wire, parity, out, &mhc, fn_vnni);
  }
  pair_reduce_row_owner(q, rows, n, part, wire, parity, out);
  return mhc_post_pre(q, s, tokens, res, out, w, sc, norm_w, x, mix, prev).done;
}

}  // namespace xenithium::kernels
