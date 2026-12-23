// Changed by khr0za.
// Xenithium · device side of the two-card mailbox (private to src/kernels).
//
// Every 32-bit word of a slot is its own flag: `empty` until the peer's (uncached) store lands. A
// receiver spins on its own inbox until no word is empty (time-bounded: on timeout it sets *error
// and returns NaN words), then empties the slot for the next call on this parity.
//
// The many-row sums use it as a reduce-scatter + all-gather. Per (row, 64-column chunk)
// one card owns the chunk (mail_owner): the other card sends its fp32 partial, the owner adds it to
// its own, finishes the row piece and sends the bf16 result back (32 words of bf16 pairs). fp32 addition
// commutes, so the result does not depend on which card owns a chunk; each card sends 64 + 32 words per 2 chunks.
#pragma once

#include <cstdint>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"  // WireQuad

namespace xenithium::kernels::mail {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr uint32_t kNanWord = 0x7fc00000u;      // fp32 quiet NaN: never the empty pattern
inline constexpr uint32_t kNanPairWord = 0x7fc07fc0u;  // two bf16 quiet NaNs

inline constexpr auto kUc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                              esimd::alignment<128>};

// The card that finishes chunk `chunk` (both cards agree; alternate chunks balance the work).
inline bool mail_owner(int chunk, int card) SYCL_ESIMD_FUNCTION { return (chunk & 1) == (card & 1); }

template <int N>
inline void mail_send(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  words.merge(esimd::simd<uint32_t, N>(nan_word), words == empty);
  esimd::block_store<uint32_t, N>(peer_slot, words, kUc);
}

// The first timed-out take's record (comm/wire.hpp, kWireCapAt). Only a timeout path calls it. It writes only where the
// host armed the error word. One atomic exchange on the armed word claims the record: of the takes that time out
// together on a card exactly one gets the armed value back, and only that one stores the record (whole, in one block
// store). (An exchange, not a compare-exchange: the ESIMD headers give both operand orders for cmpxchg.)
inline void mail_capture(uint32_t *error, const uint32_t *slot, uint32_t words, uint32_t first, uint32_t last) SYCL_ESIMD_FUNCTION {
  if (error[kWireCapAt] != kWireCapArmed) return;  // not armed (never written), or claimed
  const esimd::simd<uint32_t, 1> was = esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(
      error, esimd::simd<uint32_t, 1>(kWireCapAt * 4u), esimd::simd<uint32_t, 1>(kWireCapDone), esimd::simd_mask<1>(1));
  if (was[0] != kWireCapArmed) return;
  const uint64_t a = reinterpret_cast<uint64_t>(slot);
  esimd::simd<uint32_t, kWireCapWords> rec(0u);
  rec[0] = kWireCapDone, rec[1] = static_cast<uint32_t>(a), rec[2] = static_cast<uint32_t>(a >> 32), rec[3] = words, rec[4] = first, rec[5] = last;
  esimd::block_store<uint32_t, kWireCapWords>(error + kWireCapAt, rec, esimd::properties{esimd::alignment<4>});
}

// The wait of a take: the slot's N words once none is empty, left in the slot. On timeout: *error, the record, NaN words.
template <int N>
inline esimd::simd<uint32_t, N> mail_wait(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> got = esimd::block_load<uint32_t, N>(slot, kUc);
  bool ok = !(got == empty).any();
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      got = esimd::block_load<uint32_t, N>(slot, kUc);
      ok = !(got == empty).any();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
    }
  }
  if (!ok) {
    mail_capture(error, slot, N, got[0], got[N - 1]);
    error[0] = 1u;
    got = nan_word;
  }
  return got;
}
template <int N>
inline esimd::simd<uint32_t, N> mail_take(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, N> got = mail_wait<N>(slot, empty, wait_cycles, error, nan_word);
  esimd::block_store<uint32_t, N>(slot, esimd::simd<uint32_t, N>(empty), kUc);
  return got;
}

// bf16 values packed two per word (element 2i in the low half), and back.
template <int N>
inline esimd::simd<uint32_t, N / 2> pack_bf16(esimd::simd<sycl::ext::oneapi::bfloat16, N> v) SYCL_ESIMD_FUNCTION {
  return v.template bit_cast_view<uint32_t>().read();
}
template <int N>
inline esimd::simd<sycl::ext::oneapi::bfloat16, N> unpack_bf16(esimd::simd<uint32_t, N / 2> w) SYCL_ESIMD_FUNCTION {
  return w.template bit_cast_view<sycl::ext::oneapi::bfloat16>().read();
}

// N words of a slot, sent / taken in messages of at most 128 words (the LSC block limit).
inline constexpr int kMailMsgWords = 128;
inline constexpr size_t kQuadSplitItems = 512;
// Keep the whole grid resident while tiles wait for their owners. Each
// stripe has one 128-column tile per card in the local quad.
constexpr bool quad_striped(int rows, int n) {
  return rows >= 2 && (n == 4096 || n == 5120) && static_cast<size_t>(rows) * (n / kMailMsgWords) <= kQuadSplitItems;
}
constexpr int quad_cols(int rows, int n, bool bf16) {
  if (quad_striped(rows, n) || (!bf16 && n == 4096 && rows == 1)) return kMailMsgWords;
  return pair_cols(rows, n, bf16);
}

template <int N>
inline void mail_send_words(uint32_t *peer_slot, esimd::simd<uint32_t, N> words, uint32_t empty, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
#pragma unroll
  for (int p = 0; p < N / P; ++p) mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(words.template select<P, 1>(p * P)), empty, nan_word);
}
template <int N>
inline esimd::simd<uint32_t, N> mail_take_words(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  esimd::simd<uint32_t, N> got;
#pragma unroll
  for (int p = 0; p < N / P; ++p) got.template select<P, 1>(p * P) = mail_take<P>(slot + p * P, empty, wait_cycles, error, nan_word);
  return got;
}

// mail_take_words in two parts, for a take that two launches share: the wait (the words stay in the slot), then, in a
// later launch of the same card, the words as they are and the slot emptied.
template <int N>
inline esimd::simd<uint32_t, N> mail_wait_words(uint32_t *slot, uint32_t empty, uint64_t wait_cycles, uint32_t *error, uint32_t nan_word) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  esimd::simd<uint32_t, N> got;
#pragma unroll
  for (int p = 0; p < N / P; ++p) got.template select<P, 1>(p * P) = mail_wait<P>(slot + p * P, empty, wait_cycles, error, nan_word);
  return got;
}
template <int N>
inline esimd::simd<uint32_t, N> mail_drain_words(uint32_t *slot, uint32_t empty) SYCL_ESIMD_FUNCTION {
  constexpr int P = N < kMailMsgWords ? N : kMailMsgWords;
  esimd::simd<uint32_t, N> got;
#pragma unroll
  for (int p = 0; p < N / P; ++p) {
    got.template select<P, 1>(p * P) = esimd::block_load<uint32_t, P>(slot + p * P, kUc);
    esimd::block_store<uint32_t, P>(slot + p * P, esimd::simd<uint32_t, P>(empty), kUc);
  }
  return got;
}

// One hop of the four-card sum (TP4; comm/wire.hpp, WireQuad): this card's fp32 values to the peer's
// slot, the peer's from this card's slot, and their sum. fp32 addition commutes, so both cards of the hop hold the same
// bits; two hops (partner card ^ 1, then the other pair card ^ 2) give (p0 + p1) + (p2 + p3) on every card.
template <int N>
inline esimd::simd<float, N> quad_hop(esimd::simd<float, N> mine, uint32_t *peer_slot, uint32_t *slot, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error) SYCL_ESIMD_FUNCTION {
  mail_send_words<N>(peer_slot, mine.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
  esimd::simd<uint32_t, N> got = mail_take_words<N>(slot, empty, wait_cycles, error, kNanWord);  // (bit_cast_view needs a non-const lvalue)
  return mine + esimd::simd<float, N>(got.template bit_cast_view<float>().read());
}

// Resolve only same-socket inboxes on the host.
struct QuadPeers {
  uint32_t *own = nullptr, *partner = nullptr, *other = nullptr, *far = nullptr;  // card, ^1, ^2, ^4
  int hops = kQuadHops;
  uint32_t *diagonal = nullptr;  // ^3
  int rank = 0;

  uint32_t *peer(int delta) const { return delta == 1 ? partner : delta == 2 ? other : diagonal; }
};
inline QuadPeers intra_quad_peers(const WireQuad &qd) {
  const size_t c = static_cast<size_t>(qd.card);
  return QuadPeers{qd.inbox[c], qd.inbox[c ^ 1], qd.inbox[c ^ 2], nullptr, kQuadHops, qd.inbox[c ^ 3], qd.card & 3};
}
inline QuadPeers quad_peers(const WireQuad &qd) {
  // Never fall back to shader stores across sockets, even if DMA is disabled.
  if (qd.cards == kWireOctMax) throw std::invalid_argument("TP8 requires the Hop 3 DMA wire");
  return intra_quad_peers(qd);
}
// Hop 2 of the fp32 sum: the pair's sum `pair` with the other pair (slot region at + hop_words).
template <int N>
inline esimd::simd<float, N> quad_hop2(esimd::simd<float, N> pair, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                       uint32_t *error) SYCL_ESIMD_FUNCTION {
  return quad_hop<N>(pair, p.other + at + hop_words, p.own + at + hop_words, empty, wait_cycles, error);
}
template <int N>
inline esimd::simd<float, N> quad_butterfly(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                            uint32_t *error) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, N> pair = quad_hop<N>(v, p.partner + at, p.own + at, empty, wait_cycles, error);
  return quad_hop2<N>(pair, p, at, hop_words, empty, wait_cycles, error);
}

// ---- the decode sums' work-item (pair_reduce, and the consumer kernels that run the sum themselves) -------------------
// An item's slot words go to the peer in messages of at most 128 words (the LSC
// block limit) and come back the same way. The words are their own flags (mail_send / mail_take), so a wider item is
// the same protocol on a longer contiguous run of the slot.
template <bool B16, int COLS>
inline esimd::simd<float, COLS> exchange(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot, uint64_t wait_cycles, uint32_t *error) SYCL_ESIMD_FUNCTION {
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr int W = B16 ? COLS / 2 : COLS, P = W < 128 ? W : 128;
  const uint32_t nan_word = B16 ? kNanPairWord : kNanWord;
  esimd::simd<float, COLS> mine_f = acc;
  esimd::simd<uint32_t, W> mine;
  if constexpr (B16) {
    const esimd::simd<bf16, COLS> mb = acc;
    mine_f = mb;
    mine = pack_bf16<COLS>(mb);
  } else {
    mine = acc.template bit_cast_view<uint32_t>();
  }
#pragma unroll
  for (int p = 0; p < W / P; ++p) mail_send<P>(peer_slot + p * P, esimd::simd<uint32_t, P>(mine.template select<P, 1>(p * P)), kPairMailEmpty, nan_word);
  esimd::simd<uint32_t, W> got;
#pragma unroll
  for (int p = 0; p < W / P; ++p) got.template select<P, 1>(p * P) = mail_take<P>(slot + p * P, kPairMailEmpty, wait_cycles, error, nan_word);
  if constexpr (B16) return mine_f + esimd::simd<float, COLS>(unpack_bf16<COLS>(got));
  else return acc + got.template bit_cast_view<float>();
}

// The four-card exchange (TP4, WireQuad). Hop 1 at `at` with the partner, hop 2 at at + hop_words
// with the other pair. B16: hop 1 sends bf16(own) (the bf16 wire's operand), hop 2 the pair's fp32 sum.
template <bool B16, int COLS>
inline esimd::simd<float, COLS> exchange_quad(esimd::simd<float, COLS> acc, QuadPeers p, size_t at, size_t hop_words, uint64_t wait_cycles,
                                              uint32_t *error) SYCL_ESIMD_FUNCTION {
  using bf16 = sycl::ext::oneapi::bfloat16;
  if constexpr (B16) {
    const esimd::simd<bf16, COLS> mb = acc;
    mail_send_words<COLS / 2>(p.partner + at, pack_bf16<COLS>(mb), kPairMailEmpty, kNanPairWord);
    const esimd::simd<uint32_t, COLS / 2> got = mail_take_words<COLS / 2>(p.own + at, kPairMailEmpty, wait_cycles, error, kNanPairWord);
    const esimd::simd<float, COLS> pair = esimd::simd<float, COLS>(mb) + esimd::simd<float, COLS>(unpack_bf16<COLS>(got));
    return quad_hop2<COLS>(pair, p, at, hop_words, kPairMailEmpty, wait_cycles, error);
  } else {
    return quad_butterfly<COLS>(acc, p, at, hop_words, kPairMailEmpty, wait_cycles, error);
  }
}

// ---- the four-card sum in three launches -----------------------------------------------------------------------------
// The butterfly item sends and waits twice in one launch, and a running item keeps its hardware thread while it waits. A
// card runs only so many items at once (a B70: 32 Xe cores x 8 engines x 4 threads = 1,024 at 256 GRF, 8 threads = 2,048
// at 128; figures from the hardware's description, not measured here), and the cards do not start their items in the
// same order. A launch of more items than that can fill every card with items that wait for items no peer started yet:
// no card goes on until the wait bound ends. Seen at TP4 on 32 rows x 80 items (the MoE combine of DeepSeek's
// 3,555-token prompt: card 0 and card 2 each timed out on hop 2, on different items).
// A sum of more than kQuadSplitItems items on more than kQuadSplitRows rows therefore runs as three launches on each
// card's in-order queue, with the same messages in the same slots and the same two additions as the butterfly:
//   1  send     every item sends its values to the partner (card ^ 1). No wait: it ends whatever the peers do.
//   2  pair     every item waits for the partner's values, sends the pair's sum to the other pair (card ^ 2).
//   3  finish   every item waits for the other pair's sum and writes (p0 + p1) + (p2 + p3).
// A launch waits only for a launch that is earlier in this order on another card, so no cycle of waits exists at any
// item count. Every card must take the same form for a call (quad_split of the call's shape does that). The forms
// can follow each other on one inbox: a slot's next message (same parity, two calls later) leaves its sender only after
// that sender's take of this card's next call, which this card queues after all three launches.
// The 1-4-row steps (decode, the MTP verify) keep one launch at any width.
inline constexpr int kQuadSplitRows = 4;
inline bool quad_split(int rows, size_t items) { return rows > kQuadSplitRows && items > kQuadSplitItems; }
// Launch 2's send and launch 3's take of the fp32 pair sum `pair` (hop 2's slot region at + hop_words): quad_hop2's two halves.
template <int N>
inline void quad_send2(esimd::simd<float, N> pair, QuadPeers p, size_t at, size_t hop_words, uint32_t empty) SYCL_ESIMD_FUNCTION {
  mail_send_words<N>(p.other + at + hop_words, pair.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
}
template <int N>
inline esimd::simd<float, N> quad_take2(esimd::simd<float, N> pair, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                        uint32_t *error) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> got = mail_take_words<N>(p.own + at + hop_words, empty, wait_cycles, error, kNanWord);
  return pair + esimd::simd<float, N>(got.template bit_cast_view<float>().read());
}
template <int N>
inline void quad_send3(esimd::simd<float, N> quad, QuadPeers p, size_t at, size_t hop_words, uint32_t empty) SYCL_ESIMD_FUNCTION {
  mail_send_words<N>(p.far + at + 2 * hop_words, quad.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
}
template <int N>
inline esimd::simd<float, N> quad_take3(esimd::simd<float, N> quad, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                        uint32_t *error) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> got = mail_take_words<N>(p.own + at + 2 * hop_words, empty, wait_cycles, error, kNanWord);
  return quad + esimd::simd<float, N>(got.template bit_cast_view<float>().read());
}

// v unchanged, but opaque to the compiler's floating-point rewrites: an XOR of its bits with zero,
// a runtime zero the caller passes in as a kernel argument. The build's fast floating point may reassociate a
// four-operand sum and fold a later add into it; with this the four-card sums keep the mailbox's
// (p0 + p1) + (p2 + p3), then + the shared term, exactly, in every kernel that writes them.
template <int N>
inline esimd::simd<float, N> opaque(esimd::simd<float, N> v, uint32_t zero) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = v.template bit_cast_view<uint32_t>();
  b ^= zero;
  return b.template bit_cast_view<float>();
}

// In region 1, each owner receives one tile per source in the stripe.
// In region 2, all other ranks receive the result at its original offset.
// The two regions retain the existing parity and empty-word protocol.
struct QuadTile {
  size_t at;
  int owner() const { return (at / kMailMsgWords) & 3; }
  size_t partial(int src) const { return at - owner() * kMailMsgWords + src * kMailMsgWords; }
};

// Tile::partial(src): the word of the partial of rank src in the owner's inbox.
template <bool B16_IN, int N, typename Tile>
inline esimd::simd<float, N> take_stripe(esimd::simd<float, N> v, QuadPeers p, Tile tile, uint64_t wait_cycles,
                                        uint32_t *error, uint32_t zero) SYCL_ESIMD_FUNCTION {
  using bf16 = sycl::ext::oneapi::bfloat16;
  // Issue all three local reads before testing any of them. A missing
  // source shares one fence and one deadline with the other two.
  constexpr int W = B16_IN ? N / 2 : N;
  esimd::simd<uint32_t, W> words[3];
  uint32_t *src[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    src[i] = p.own + tile.partial(p.rank ^ (i + 1));
    words[i] = esimd::block_load<uint32_t, W>(src[i], kUc);
  }
  auto missing = [&]() SYCL_ESIMD_FUNCTION {
    return ((words[0] == kPairMailEmpty) | (words[1] == kPairMailEmpty) | (words[2] == kPairMailEmpty)).any();
  };
  if (missing()) {
    const uint64_t t0 = esimd::rdtsc();
    do {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
#pragma unroll
      for (int i = 0; i < 3; ++i)
        if ((words[i] == kPairMailEmpty).any()) words[i] = esimd::block_load<uint32_t, W>(src[i], kUc);
    } while (missing() && esimd::rdtsc() - t0 <= wait_cycles);
    if (missing()) {
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        if ((words[i] == kPairMailEmpty).any()) {
          mail_capture(error, src[i], W, words[i][0], words[i][W - 1]);
          words[i] = B16_IN ? kNanPairWord : kNanWord;
        }
      }
      error[0] = 1u;
    }
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) esimd::block_store<uint32_t, W>(src[i], esimd::simd<uint32_t, W>(kPairMailEmpty), kUc);
  auto take = [&](int d) SYCL_ESIMD_FUNCTION -> esimd::simd<float, N> {
    if constexpr (B16_IN) return unpack_bf16<N>(words[d - 1]);
    else return words[d - 1].template bit_cast_view<float>().read();
  };
  if constexpr (B16_IN) v = esimd::simd<bf16, N>(v);
  const auto pair = opaque<N>(v + take(1), zero);
  return pair + opaque<N>(take(2) + take(3), zero);
}

template <bool B16_IN, bool B16_OUT, int N>
inline esimd::simd<float, N> striped_sum(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words,
                                        uint64_t wait_cycles, uint32_t *error, uint32_t zero) SYCL_ESIMD_FUNCTION {
  static_assert(N == 64 || N == kMailMsgWords);
  const QuadTile tile{at};
  const int delta = tile.owner() ^ p.rank;
  const size_t result = hop_words + at;
  if (delta != 0) {
    uint32_t *dst = p.peer(delta) + tile.partial(p.rank);
    if constexpr (B16_IN) mail_send<N / 2>(dst, pack_bf16<N>(v), kPairMailEmpty, kNanPairWord);
    else mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, kNanWord);
    if constexpr (B16_OUT) {
      return unpack_bf16<N>(mail_take<N / 2>(p.own + result, kPairMailEmpty, wait_cycles, error, kNanPairWord));
    } else {
      auto words = mail_take<N>(p.own + result, kPairMailEmpty, wait_cycles, error, kNanWord);
      return words.template bit_cast_view<float>().read();
    }
  }
  auto sum = take_stripe<B16_IN>(v, p, tile, wait_cycles, error, zero);
  // The result already has its final precision for TP4 and BF16 Hop 3.
  // INT8 needs the full FP32 sum until all lanes know the token peak.
#pragma unroll
  for (int d = 1; d <= 3; ++d) {
    if constexpr (B16_OUT) mail_send<N / 2>(p.peer(d) + result, pack_bf16<N>(sum), kPairMailEmpty, kNanPairWord);
    else mail_send<N>(p.peer(d) + result, sum.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, kNanWord);
  }
  return sum;
}

// The fused MoE combine calls quad_sum with half a tile. Keep both
// halves at the same owner and return FP32 for the shared-expert add.
// Its split launches send and take the butterfly slots separately.
constexpr bool striped_combine(size_t hop_words) {
  return hop_words == pair_hop_words(4096) || hop_words == pair_hop_words(5120);
}
template <int N>
inline esimd::simd<float, N> quad_sum(esimd::simd<float, N> v, QuadPeers p, size_t at, size_t hop_words, uint32_t empty, uint64_t wait_cycles,
                                      uint32_t *error) SYCL_ESIMD_FUNCTION {
  if constexpr (N == 64) {
    if (striped_combine(hop_words) && empty == kPairMailEmpty)
      return striped_sum<false, false>(v, p, at, hop_words, wait_cycles, error, static_cast<uint32_t>(p.rank < 0));
  }
  return quad_butterfly<N>(v, p, at, hop_words, empty, wait_cycles, error);
}

// ---- a decode step's rows by owner (comm/wire.hpp) --------------------------------------------------------------------
// Every card's inbox of one use and this card's index, resolved on the host.
struct OwnerBoxes {
  uint32_t *of[kWireCardsMax] = {};
  int card = 0;
};
inline OwnerBoxes owner_boxes(const OwnerMail &m) {
  OwnerBoxes b;
  for (int c = 0; c < kWireCardsMax; ++c) b.of[c] = m.inbox[static_cast<size_t>(c)];
  b.card = m.card;
  return b;
}
// The owner sum's slot of (source card, the owner's row `own_row`) in the owner's inbox; n = the sum's columns.
inline size_t owner_sum_at(int parity, int src, int own_row, int n) SYCL_ESIMD_FUNCTION {
  return ((static_cast<size_t>(parity) * kWireCardsMax + src) * kOwnerRowsMax + own_row) * static_cast<size_t>(n);
}
// One item of an owner sum: this card's fp32 partial `acc` of row r, columns [c0, c0 + N) of n. A card that does not
// own the row sends it to the owner and returns false. The owner takes the three other cards' partials, leaves
// (p0 + p1) + (p2 + p3) in acc - the four-card mailbox's order, operands by card index, each pair's sum opaque so the
// build's fast floating point cannot reassociate the four - and returns true. zero: a runtime 0 (see opaque).
template <int N>
inline bool owner_sum(esimd::simd<float, N> &acc, const OwnerBoxes &b, int r, int rows, int n, int c0, int parity, uint32_t empty, uint64_t wait_cycles,
                      uint32_t *error, uint32_t zero) SYCL_ESIMD_FUNCTION {
  const int owner = row_owner(r, rows), own_row = r - rows * owner / kWireCardsMax;
  if (owner != b.card) {
    mail_send_words<N>(b.of[owner] + owner_sum_at(parity, b.card, own_row, n) + c0, acc.template bit_cast_view<uint32_t>().read(), empty, kNanWord);
    return false;
  }
  esimd::simd<float, N> p[kWireCardsMax];
#pragma unroll
  for (int s = 0; s < kWireCardsMax; ++s) {
    if (s == b.card) {
      p[s] = acc;
    } else {
      esimd::simd<uint32_t, N> got = mail_take_words<N>(b.of[b.card] + owner_sum_at(parity, s, own_row, n) + c0, empty, wait_cycles, error, kNanWord);
      p[s] = got.template bit_cast_view<float>().read();
    }
  }
  acc = opaque<N>(p[0] + p[1], zero) + opaque<N>(p[2] + p[3], zero);
  return true;
}

}  // namespace xenithium::kernels::mail
