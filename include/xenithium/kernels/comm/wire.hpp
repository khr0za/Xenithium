// Changed by khr0za.
// Xenithium · two-card sum of fp32 partials through the mailbox (generic all-reduce).
//
// out = bf16(p_self + p_peer) for `rows` x n columns. fp32 addition commutes, so both cards
// write the same bits. Protocol (same as the MoE combine): every word is its own flag. A card
// stores its partial into the peer's inbox (uncached), spins on its own inbox until no word is
// kPairMailEmpty (time-bounded: `error` is set and the words become NaN), then empties it.
// Slots are double-buffered by `parity`; alternate it per call on the same inbox.
//
// With wire == nullptr (one card) it only rounds: out = bf16(p_self).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/row_sum.hpp"  // kPairRows, pair_cols, the slot layout
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/launch_profile.hpp"  // wait_bound_cycles
#include "xenithium/rt/pair_rows.hpp"

namespace xenithium::kernels {

inline constexpr uint32_t kPairMailEmpty = 0xFFFFFFFFu;

// The four-card form of the mailbox sums (qwen38 TP4). A wire whose quad is on sums over four cards by
// recursive doubling: hop 1 with the partner (card ^ 1), hop 2 the pair's sum with the other pair (card ^ 2). Every card
// writes bf16((p0 + p1) + (p2 + p3)), the same bits on all four whatever the rows or the columns per item. An inbox then
// holds a slot region per hop (its words x kQuadHops, hop 2's region after hop 1's).
inline constexpr int kWireCardsMax = 4;
inline constexpr int kWireOctMax = 8;
inline constexpr int kQuadHops = 2;
inline constexpr int kOctHops = 3;

// The first timed-out take's record (diagnostics; no cost on a take that succeeds). A host that keeps 16 words at a
// wire's `error` arms it: error[kWireCapAt] = kWireCapArmed, the words between 0. The first take that times out on that
// error word then leaves kWireCapWords words at error + kWireCapAt: kWireCapDone, the slot's address (low, high), the
// message's words, its first and its last word as last read (the empty pattern = that word never came), 0, 0. An error
// word that is not armed gets no record (mailbox_esimd.hpp: mail_capture).
inline constexpr int kWireCapAt = 8, kWireCapWords = 8;
inline constexpr uint32_t kWireCapArmed = 0xca970a11u, kWireCapDone = 0xca97d0e5u;
struct OctDma {
  std::array<float *, kWireOctMax> buf{};       // [card]: 4 slots (2 parities recv + send + scratch) x kPairRows x n_max fp32 (ready_for_peer_copies)
  std::array<uint32_t *, kWireOctMax> flags{};  // [card]: 4 disjoint 64-byte cache lines (256 B host mailbox, zeroed once)
  float *hold = nullptr;                        // this card's [kPairRows][n_max] fp32 scratch
  uint32_t *sent = nullptr;                     // this card's 4-slot monotonic epoch/claim/done counters (256 B, zeroed once)
  int n_max = 0;
  int token_width = 0;                          // folded prefill packs several tokens in a wire row, zero means one
  int live_tokens = 0;                          // optional exact live tokens <= rows * (n / token_width); 0 = full folded rows
  bool on() const { return hold != nullptr && sent != nullptr && n_max > 0 && buf[0] != nullptr && flags[0] != nullptr; }
};
inline size_t oct_dma_buf_elems(int n_max) { return 4ull * kPairRows * static_cast<size_t>(n_max); }
inline constexpr size_t kOctDmaFlagBytes = 256;
int oct_dma_min_rows();

struct WireQuad {
  int card = -1;                                // this card in [0, cards); -1 = off (the two-card wire: peer_inbox)
  int cards = kWireCardsMax;                    // 4 (TP4, 2 hops) or 8 (TP8, 3 hops)
  std::array<uint32_t *, kWireOctMax> inbox{};  // every card's inbox, this card's included
  OctDma dma{};                                 // TP8 copy-engine DMA path (optional)
  bool on() const { return card >= 0; }
  // on, with this card in range and every card's inbox named (a null peer inbox would fault the device)
  bool complete() const {
    if (card < 0 || (cards != kWireCardsMax && cards != kWireOctMax) || card >= cards) return false;
    for (int c = 0; c < cards; ++c)
      if (!inbox[static_cast<size_t>(c)]) return false;
    return true;
  }
};
// The slot regions an inbox needs for `cards` cards (1 or 2: one; 4 or 8: 2 intra-socket hops, TP8 Hop 3 uses OctDma).
inline constexpr int wire_hops(int cards) { return cards >= kWireCardsMax ? kQuadHops : 1; }

// ---- a decode step's rows by owner (four cards) --------------------------------------------
// Work that is the same on every card (qwen38's residual mixers) runs each row of a step on one card,
// the row's owner: card c owns rows [rows c / 4, rows (c + 1) / 4) (owner_rows; a kernel finds a row's card with
// row_owner). Two mailbox launches carry it. Both are replay-safe, unlike the prefill's split (whose flag lines hold
// sequence numbers the host bakes into the launch): every word is its own flag, as in the sums above.
//   owner sum    pair_reduce on a wire whose `owner` is on (the decode MoE's combine likewise): a card stores its fp32
//                partial of each row it does not own into the owner's inbox slot [parity][source card][the owner's row],
//                the owner takes its three sources and writes bf16((p0 + p1) + (p2 + p3)) - the four-card mailbox's order
//                and bits - for its own rows only. One hop and 3/8 of the two-hop sum's bytes.
//   owner_share  the owner stores its rows of a bf16 buffer (a mixer's output, which every card needs as the next module's
//                input) into every other card's inbox slot [parity][row]; the others take them into the same rows of
//                their own buffer.
// The rows of a `rows`-row step card `card` owns (rows.hpp RowRange), and the card that owns row r (inverse of each other).
constexpr RowRange owner_rows(int card, int rows) { return {rows * card / kWireCardsMax, rows * (card + 1) / kWireCardsMax}; }
constexpr int row_owner(int r, int rows) { return (kWireCardsMax * r + kWireCardsMax - 1) / rows; }
// One use's mailbox on every card (a sum's, or one shared buffer's): each use needs its own, because a slot holds one
// pending message. Off by default (card -1).
struct OwnerMail {
  int card = -1;                                  // this card in [0, 4)
  std::array<uint32_t *, kWireCardsMax> inbox{};  // every card's inbox for this use, this card's included
  bool on() const { return card >= 0; }
  bool complete() const {  // on, this card in range, every inbox named (a null peer inbox would fault the device)
    if (card < 0 || card >= kWireCardsMax) return false;
    for (const uint32_t *ib : inbox)
      if (!ib) return false;
    return true;
  }
};

// ---- the copy path of the owner sums and shares ---------------------------------------------------------------------
// From kOwnerCopyMinRows rows (a sum) or kOwnerShareCopyMinRows rows (a share) an exchange moves faster as copies than
// through a mailbox (512-byte stores per item): a card copies the rows another card needs straight into that card's
// memory (three peer copies on its queue), then one launch stores its send count to its flag line on each of them
// (every card sends once per exchange of a use, so the counts agree). The launch that reads the arrived rows - the sum,
// or the share's take - waits in each work-group until the lines it needs hold this card's own send count, polling
// them through L2 (a separate one-item wait launch ahead of it cost ~2 us a call). The count is a device word, so a
// recorded step replays the launches; the lines are mailbox memory.
// Rows that arrived through the link are not in this card's L1 caches' view (a core may still hold the bytes it read
// there before): a kernel reads them past L1 once - the sum itself, or the share's take launch, which stores them
// back so every later reader sees them.
struct OwnerFlags {  // one use's
  std::array<uint32_t *, kWireCardsMax> lines{};  // every card's flag lines: kOwnerCopyLineBytes of mailbox memory, zeroed once
  uint32_t *count = nullptr;  // this card: kOwnerCopyCountBytes of device memory, zeroed once (its sends)
  bool on() const { return count != nullptr; }
};
// Measured in the step (sums and shares together): 16 rows +0.2 %, 20 rows -0.3 %, 24 rows -0.7 %, 28 rows -1.2 %, 64
// rows -3.1 %. With the waits inside the readers, sums by copies at 20 rows still gain nothing (+0.1 %), shares by
// copies gain from 12 rows (-0.3 % at 12, -0.8 % at 16, -1.1 % at 20 rows; at 8 rows they lose).
inline constexpr int kOwnerCopyMinRows = 24;
inline constexpr int kOwnerShareCopyMinRows = 12;
inline constexpr size_t kOwnerCopyLineBytes = kWireCardsMax * 64, kOwnerCopyCountBytes = 64;
// A share by copies. The owner writes its rows into the same rows of every other card's buffer, so the caller's order
// must keep a card from writing while a peer still reads the last share: between two shares into one buffer every card
// finishes an exchange that blocks on every peer after that peer's readers of it (the owner sum of the module that
// reads the buffer). Off by default.
struct OwnerCopy {
  std::array<sycl::ext::oneapi::bfloat16 *, kWireCardsMax> buf{};  // this call: every card's buffer, this card's included
  OwnerFlags flags{};
  bool on() const { return flags.on(); }
};
// An owner sum by copies: each card copies its partial's rows of another owner into that owner's receive buffer (a
// region per parity and source card: a card's next sum cannot land where its peer still reads), the owner sums its own
// rows with the three received ones in the mailbox's order: the same bits. Off by default.
struct OwnerSumCopy {
  std::array<float *, kWireCardsMax> recv{};  // every card's receive buffer of this use: owner_sum_copy_elems(n_max) fp32
  OwnerFlags flags{};
  bool on() const { return flags.on(); }
};
struct PairWire {
  uint32_t *inbox = nullptr;       // this card's (peer-written), 2 x 8 x n_max words
  uint32_t *peer_inbox = nullptr;  // the other card's
  uint32_t *error = nullptr;       // device word, 1 after a timed-out wait
  uint64_t wait_cycles = step_wait_ticks();
  // The bf16 wire: each card sends bf16(p_self) and both write bf16(bf16(p_self) + bf16(p_peer))
  // (fp32 add): an all-reduce of bf16 partials, half the bytes. Both cards must agree.
  // Four cards (quad): hop 1 sends bf16(p), hop 2 the pair's fp32 sum: bf16((bf16 p0 + bf16 p1) + (bf16 p2 + bf16 p3)).
  bool bf16 = false;
  // The int8 wire (pair_reduce only; it rules over bf16). Per 32 columns each card sends 8-bit
  // codes of its partial and their scale (bf16(absmax / 127)), and both write bf16(codes x scale (own) + codes x scale
  // (peer)): 72 bytes per 64 columns against the bf16 wire's 128. Lossy (each partial rounded to 8 bits per
  // 32-column group): opt-in. Both cards must agree. Two cards only (refused with quad).
  bool i8 = false;
  WireQuad quad{};  // four cards (inbox / peer_inbox unused)
  // On = the owner sum (above; it rules over quad): out gets this card's own rows only. fp32 partials
  // (bf16 / i8 refused); rows >= 4, so every card owns one. Each inbox: owner_sum_words(n_max), owner_mail_init.
  OwnerMail owner{};
  OwnerSumCopy copy{};  // on (with owner): sums of kOwnerCopyMinRows rows and more go by copies
};
// words of one card's inbox for `cards` cards (pair_wire_init fills them)
size_t pair_wire_words(int n_max, int cards = 2);
sycl::event pair_wire_init(sycl::queue &q, int n_max, uint32_t *inbox, int cards = 2);

// part fp32 [rows][n] (rows < `rows` read); out bf16 [rows][n]; rows 1..8. n % 64 == 0, n <= the inbox's n_max.
sycl::event pair_reduce(sycl::queue &q, int rows, int n, const float *part, const PairWire *wire, int parity,
                        sycl::ext::oneapi::bfloat16 *out);

// ---- a prompt's attention output by row owner (eight cards) ----------------------------------------------------------
// pair_reduce moves every card's fp32 partial [rows][n]. The attention's partial is a dense matrix times a narrow bf16
// row, and every card of a socket can hold the socket's four matrices. So the narrow rows move instead:
//   1  socket_row_scatter      every card gets its own rows of the socket's four narrow buffers
//   2  the caller              multiplies each source card's rows by that card's matrix: four fp32 partials
//   3  pair_reduce_row_owner   adds them, adds the other socket's sum and shares the result inside the socket
// The result has pair_reduce's bits (fp32 hop 1, bf16 hop 3). Steps 1 and 3 take the same rows of the prompt.
// Card `rank` of a socket owns rows [rank own, (rank + 1) own) of a call, own = ceil(rows / 4). Rows past the end are
// zero in step 1, and step 3 writes them, so `out` needs room for 4 own rows.

// Words of one card's inbox for socket_row_scatter calls of up to rows_max rows. Give this use its own inboxes, set up
// one card at a time while the queues are idle: resident on the socket's other cards and exported, as the sums' inboxes
// are, then owner_mail_init.
constexpr size_t socket_row_scatter_words(int rows_max, int width) {
  return 2ull * 3 * static_cast<size_t>((rows_max + kWireCardsMax - 1) / kWireCardsMax) * static_cast<size_t>(width / 2);
}
// src bf16 [rows][width] of this card. dst bf16 [4][own][width]: this card's own rows from each card of the socket, by
// rank. width % 256 == 0, the same on every call of an inbox. mail.card = the card's rank in its socket. Every card of
// the socket makes the same calls on one in-order queue, with the parity alternating. Only same-socket shader stores.
sycl::event socket_row_scatter(sycl::queue &q, int rows, int width, const sycl::ext::oneapi::bfloat16 *src,
                               const OwnerMail &mail, int parity, uint32_t *error, uint64_t wait_cycles,
                               sycl::ext::oneapi::bfloat16 *dst);
// The other direction, for rows that one card finished alone (a TP4 group's attention, all heads on the rows' owner): the
// card of rank r computed rows [r own, (r + 1) own) of buf bf16 [rows][width], and every card of the socket gets them all.
// rows <= 4 own. The rest is as in socket_row_scatter: width % 256 == 0, own inboxes, the parity alternates.
constexpr size_t socket_row_gather_words(int own_max, int width) { return 2ull * 3 * static_cast<size_t>(own_max) * static_cast<size_t>(width / 2); }
sycl::event socket_row_gather(sycl::queue &q, int rows, int own, int width, sycl::ext::oneapi::bfloat16 *buf, const OwnerMail &mail,
                              int parity, uint32_t *error, uint64_t wait_cycles);
// pair_reduce's arguments, inboxes and parity sequence (a call of either may follow the other), with dma.token_width
// (a multiple of 512) and dma.live_tokens. part fp32 [4][own][token_width]: this card's own rows from each card of the
// socket, by rank. The mHC mixer is a launch of its own after this call (or pair_reduce_row_owner_mhc). Shader ring only.
sycl::event pair_reduce_row_owner(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                  sycl::ext::oneapi::bfloat16 *out);

struct MhcShape;
struct MhcWeights;
struct MhcScratch;
struct MhcMix;
// Fused TP8 Hop-3 Copy-Engine DMA all-reduce + mhc_post_pre (R=1..8 non-RS Hop-3 DMA path; falls back cleanly otherwise).
// own_partial: the caller passes `part` to pair_reduce_mhc_post_pre (not a deferred MoE sum). Then also 52..64 rows on
// eight cards at hidden 5120. Every card must pass the same value.
bool oct_dma_mhc_post_pre_supported(const PairWire *wire, const MhcShape &s, int rows, const float *norm_w,
                                    bool own_partial = false);
sycl::event pair_reduce_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                     sycl::ext::oneapi::bfloat16 *block_out, const MhcShape &s,
                                     sycl::ext::oneapi::bfloat16 *res, const MhcWeights &w, const MhcScratch &sc,
                                     const float *norm_w, sycl::ext::oneapi::bfloat16 *x, MhcMix *mix,
                                     const MhcMix *prev = nullptr);
// pair_reduce_row_owner, then mhc_post_pre on its rows (out is the block). At hidden 5120 with lag_pre and norm_w, one
// launch takes the rows and mixes them. The bits are those of one mhc_post_pre over a range of 65 rows or more, also for
// a short last call of such a range. For a range of 64 rows or fewer, call the two functions: mhc_post_pre has another
// kernel there and its last bits can differ.
sycl::event pair_reduce_row_owner_mhc(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                      sycl::ext::oneapi::bfloat16 *out, const MhcShape &s,
                                      sycl::ext::oneapi::bfloat16 *res, const MhcWeights &w, const MhcScratch &sc,
                                      const float *norm_w, sycl::ext::oneapi::bfloat16 *x, MhcMix *mix,
                                      const MhcMix *prev = nullptr);
// Set up the copy-engine path of one inbox set for one card: peer residency, IPC exports and copy probes. Call it in a
// serial loop over every card, with that card's compute queue, after the inboxes are initialized and while all queues
// are idle. The first call sets up all four cards of the socket. On eight cards, each call also copies 64 bytes
// from the card's dma.buf to dma.buf[card ^ 4] on q, so call it before the first exchange. After the first call on a
// context, an inbox set of that context that has no prewarm uses the shader path. False: this set has no
// copy-engine path inside the socket.
bool prewarm_quad_ce(sycl::queue &q, const WireQuad &quad);
// True: a four-card sum of 12..64 rows on this inbox set takes the copy path (own receive buffers, no inbox slot). The
// answer is the same on every card of the set, also while q records a graph.
bool quad_ce_ready(sycl::queue &q, const WireQuad &quad);
// The exchange pair_reduce runs on a wire (row_sum.hpp).
inline SumWire sum_wire(const PairWire *w) {
  if (!w) return SumWire::none;
  if (w->owner.on()) return SumWire::owner;
  if (w->quad.on()) return w->bf16 ? SumWire::quad_bf16 : SumWire::quad;
  return w->i8 ? SumWire::pair_i8 : w->bf16 ? SumWire::pair_bf16 : SumWire::pair;
}
// pair_reduce's arguments, for a sum its producer leaves pending: qsa_decode / gdn_decode with `pending` set fill this
// and skip their pair_reduce. The launch that reads `out` then runs the sum itself and writes `out` as pair_reduce does
// (the mixer's combine + norm: residual/hc.hpp, HcPending), or the caller calls pair_reduce with these arguments.
struct PairSum {
  int rows = 0, n = 0;
  const float *part = nullptr;
  const PairWire *wire = nullptr;
  int parity = 0;
  sycl::ext::oneapi::bfloat16 *out = nullptr;
};

// Rows by owner (above). The fewest rows an owner launch takes: every card owns at least one.
inline constexpr int kOwnerMinRows = kWireCardsMax;
inline constexpr int kOwnerRowsMax = (kPairRows + kWireCardsMax - 1) / kWireCardsMax;  // the most rows one card owns
// words of one card's inbox for an owner sum of up to n_max columns / for shared rows of up to n_max bf16 values
size_t owner_sum_words(int n_max);
size_t owner_share_words(int n_max);
size_t owner_sum_copy_elems(int n_max);  // fp32 elements of an owner sum's receive buffer (OwnerSumCopy::recv)
sycl::event owner_mail_init(sycl::queue &q, uint32_t *inbox, size_t words);
struct OwnerShare {
  OwnerMail mail;             // inboxes of owner_share_words(n_max) each
  uint32_t *error = nullptr;  // device word, 1 after a timed-out wait
  uint64_t wait_cycles = step_wait_ticks();
  OwnerCopy copy{};           // on: shares of kOwnerShareCopyMinRows rows and more go by copies (the mailbox is not touched)
};
// buf bf16 [rows][n] on every card: this card's own rows (owner_rows) go to the other cards, their rows arrive in buf.
// rows kOwnerMinRows..kPairRows, n % 128 == 0. parity: alternate per call on the same mailbox (or leave a sum between two
// calls: a card's next owner sum completes only after every other card took the rows).
sycl::event owner_share(sycl::queue &q, int rows, int n, sycl::ext::oneapi::bfloat16 *buf, const OwnerShare &share, int parity);
int pair_cols_i8(int rows, int n);  // the int8 wire's (PairWire::i8): 64 columns to 3 rows, 256 to 5, 512 to 19, 1,024 from 20; halved while n is not a multiple

// ---- many rows (prefill) ---------------------------------------------------------------
// The same exchange for up to rows_max rows: inbox / peer_inbox 2 (parity) x rows_max x n_max words.
struct PairSplitSend;  // below
struct PairRowsWire {
  uint32_t *inbox = nullptr;
  uint32_t *peer_inbox = nullptr;
  uint32_t *error = nullptr;
  int rows_max = 0, n_max = 0;
  uint64_t wait_cycles = prompt_wait_ticks();
  bool split = false;  // see pair_reduce_rows
  const PairSplitSend *send = nullptr;  // (split only): see PairSplitSend
  // the bf16 wire (bf16(own) sent packed, bf16(own) + bf16(peer) summed in fp32), as
  // PairWire::bf16; both cards alike
  bool bf16 = false;
  WireQuad quad{};  // four cards, as PairWire::quad (split stays two-card)
};
size_t pair_rows_wire_words(int rows_max, int n_max, int cards = 2);
sycl::event pair_rows_wire_init(sycl::queue &q, int rows_max, int n_max, uint32_t *inbox, int cards = 2);
// part fp32 [m][n]; out bf16 [m][n]. n % 64 == 0, n <= n_max, m <= rows_max.
// split: the kernels that take this wire (gdn_rows, qsa_rows) leave their fp32 partial in
// their scratch and skip the sum; the caller finishes both cards with pair_split_rows.
sycl::event pair_reduce_rows(sycl::queue &q, int m, int n, const float *part, const PairRowsWire *wire, int parity,
                             sycl::ext::oneapi::bfloat16 *out);

// ---- many rows, split over the cards ---------------------------------------------------
// The mailbox above moves every partial word through uncached peer stores; a copy moves more bytes per
// second. Split: card 0 finishes rows [0, m/2), card 1 the rest (PairSplit::rows: or each card the share
// of its compute weight, where the cards differ). Each card copies the peer's rows of its fp32 partial
// into the peer's `recv`, the owner writes bf16(own + peer) (+ add) for its rows and copies them into the
// peer's `out`. Both cards end with every row, bit-identical to pair_reduce_rows (fp32 addition commutes,
// and a row's sum does not depend on which card finishes it). Cross-card order is by flag lines in the
// mailbox (sequence numbers, no reset): SYCL events from the other card's queue as dependencies fault the
// device. Slower than the mailbox for few rows (two copies and four small launches): use it from
// kPairSplitMinRows rows. That is the generic default; an arch may set its own threshold (qwen35 / qwen38 kPfSplitMinRows).
inline constexpr int kPairSplitMinRows = 64;
// The producers send (side queue, overlapped) from this many rows; under it the halved
// projections and the barriers cost more than the overlap hides.
inline constexpr int kPairSplitSendMinRows = 128;
// The consumer takes the peer's rows late (pair_split_finish without its wait) from this many
// rows; under it its mixer halves cost more than the back copy they hide.
inline constexpr int kPairSplitDeferMinRows = 256;
inline constexpr int kPairSplitRecvWord = 0, kPairSplitOutWord = 16;  // flag lines (words) in `flags`
inline constexpr size_t kPairSplitFlagBytes = 128;
inline constexpr uint32_t kPairSplitSeqs = 4096;  // seq in [1, kPairSplitSeqs): callers wrap (pair_split_next_seq)
inline uint32_t pair_split_next_seq(uint32_t seq) { return seq % (kPairSplitSeqs - 1) + 1; }
inline constexpr size_t kPairSplitSeqTabBytes = kPairSplitSeqs * 16;
sycl::event pair_split_seq_tab_init(sycl::queue &q, uint32_t *tab);
struct PairSplit {
  float *recv = nullptr;          // this card: pair_split_recv_elems fp32 (written by the peer's copy)
  uint32_t *flags = nullptr;      // this card's mailbox, kPairSplitFlagBytes, zeroed once (peer-written)
  float *peer_recv = nullptr;     // the other card's recv
  uint32_t *peer_flags = nullptr; // the other card's flags
  uint32_t *error = nullptr;      // device word, 1 after a timed-out wait
  // Side queues only: this card's table of flag lines (pair_split_seq_tab_init), line i
  // holds i. A flag on the side queue is a 16-byte copy from it: a fill there runs as a kernel and
  // stalls the compute queue behind the copy.
  const uint32_t *seq_tab = nullptr;
  int rows_max = 0, n_max = 0;
  uint64_t wait_cycles = prompt_wait_ticks();
  // Diagnostic: null, or 4 words per split sum for the waits' own spans, as
  // GT-clock cycles (rdtsc): [0, 1] the wait for the peer's partial (entry, exit), [2, 3] the wait for
  // the peer's rows (pair_split_wait). Written by the wait kernels themselves: no events, no barriers.
  uint64_t *wait_span = nullptr;
  // The bf16 wire. The peer's rows go as bf16 (a convert into `stage`, this card,
  // pair_split_recv_elems bf16, then half the bytes) and the owner sums bf16(own) + bf16(peer) in fp32, as the decode's
  // bf16 wire (PairWire::bf16). Both cards set it alike; recv then holds bf16.
  bool bf16 = false;
  sycl::ext::oneapi::bfloat16 *stage = nullptr;
  // cards 4 (TP4): card c owns rows [m c / 4, m (c + 1) / 4); each card copies every other card's rows of
  // its partial into that card's recv (a slot per source card), the owner writes bf16((p0 + p1) + (p2 + p3)) (+ add), the
  // four-card mailbox's order and bits (bf16 wire: each operand bf16), and copies its rows into every other card's out.
  // Flag lines per source card: recv at kPairSplitRecvWord + 4 s, out at kPairSplitOutWord + 4 s. recv_of / flags_of:
  // every card's (by the host); peer_recv / peer_flags unused. stage (bf16): pair_split_stage_elems.
  int cards = 2, card = 0;
  float *recv_of[kWireCardsMax] = {};
  uint32_t *flags_of[kWireCardsMax] = {};
  // Host-USM flag lines only: one caller-owned host USM word for peer copy readback.
  uint32_t *flush_scratch = nullptr;
  // Two cards: how a call's rows divide between them (rt/pair_rows.hpp); both cards carry the same value, the fabric's
  // (Fabric::pair_rows) or the halves. It sizes recv and stage and gives every reader its rows (pair_split_owner_rows):
  // no reader halves m itself. Four cards own equal quarters (anything else is refused).
  rt::PairRows rows{};
};
// Elements of card `card`'s recv (the other cards' partials of its own rows) and of its bf16 wire's stage (its partial
// of the other cards' rows) for sums of up to rows_max x n_max. Two cards: by `rows` (PairSplit::rows; the halves hold
// (rows_max + 1) / 2 rows on either card); four: a slot per source card, `rows` unused.
size_t pair_split_recv_elems(int rows_max, int n_max, int cards = 2, int card = 0, const rt::PairRows &rows = {});
size_t pair_split_stage_elems(int rows_max, int n_max, int cards = 2, int card = 0, const rt::PairRows &rows = {});
// out = bf16(p[r] x scale[r] + (own + peer)) per row: the MoE combine's shared-expert term.
struct PairSplitAdd {
  const float *p = nullptr;      // [m][n] (this card's copy)
  const float *scale = nullptr;  // [m]
};
struct PairSplitEvents {
  sycl::event sum[kWireCardsMax], done[kWireCardsMax];  // done: out complete on that card (its later kernels are ordered after)
  sycl::event copy[kWireCardsMax], recv[kWireCardsMax], back[kWireCardsMax];  // per card: its partial copy, its wait for the peer's, its rows' copy back
};
// Every card in one call (sp[0].cards of them): q[c], part[c], out[c], sp[c] per card; seq: a number never used before on
// these flags (pair_split_next_seq from 0, so it differs from the line's last value). add: null, or one per card.
// side: null, or per card a second in-order queue of the same device. The copies and their
// flags (fills) go there, behind a barrier on q's work so far, so they run on the copy engine beside
// q's next kernels (a peer copy on q runs on the compute engine and stalls it).
PairSplitEvents pair_split_rows(sycl::queue *const q[2], int m, int n, const float *const part[2], sycl::ext::oneapi::bfloat16 *const out[2],
                                const PairSplit sp[2], uint32_t seq, const PairSplitAdd *add = nullptr, sycl::queue *const side[2] = nullptr);
// The same in two halves, for a producer that finishes the peer's rows first and overlaps
// the copy with the rest of its work: pair_split_send on each card once its peer-owned rows of part are
// on q (returns the copy's event), then pair_split_finish for both. Rows: pair_split_owner_rows.
// The rows of an m-row split sum that card `card` owns: two cards by sp.rows (the halves [m c / 2, m (c + 1) / 2) unless
// the fabric's cards differ), four the quarters [m c / 4, m (c + 1) / 4). The one place a split's rows come from: the
// sends, the sums, the shares and every producer and consumer that orders its work by owner read it.
[[nodiscard]] RowRange pair_split_owner_rows(const PairSplit &sp, int card, int m);
// Equal shares [m c / cards, m (c + 1) / cards) for any card count (eight too), for rows that no PairSplit carries: the
// replicated shared expert's own rows (moe_rows_picks, deepseek41's prompt group).
void pair_split_owner_rows(int card, int m, int *lo, int *hi, int cards);
// A producer that sends (gdn_rows, qsa_rows out projection; moe_rows combine): it finishes the peer's
// rows of its partial first, calls pair_split_send, then its own rows while the copy runs; the caller
// then calls pair_split_finish.
struct PairSplitSend {
  sycl::queue *side = nullptr;  // the card's second queue (null: the copy on q, no overlap)
  const PairSplit *sp = nullptr;
  uint32_t seq = 0;
};
sycl::event pair_split_send(sycl::queue &q, sycl::queue *side, int card, int m, int n, const float *part, const PairSplit &sp, uint32_t seq);
// Four cards: the order a card sends its copies (and its rows back) in; the sum's bits do not depend on it.
inline int pair_split_send_order(int card, int k, int cards) { return (card + k) % cards; }  // k = 1 .. cards - 1
// What pair_split_finish leaves in `out` on each card.
enum class SplitRows : uint8_t {
  all,       // every row: the owners copy their rows to the other cards, and each card waits for them
  deferred,  // every row, later: the copies are sent, the caller waits (pair_split_wait) before it reads another owner's rows
  owner,     // the card's own rows only (pair_split_owner_rows): nothing is copied back
};
PairSplitEvents pair_split_finish(sycl::queue *const q[2], sycl::queue *const side[2], int m, int n, const float *const part[2],
                                  sycl::ext::oneapi::bfloat16 *const out[2], const PairSplit sp[2], uint32_t seq, const PairSplitAdd *add = nullptr,
                                  SplitRows rows = SplitRows::all);
// One card's four-card sum with SplitRows::owner, resolved for a consumer kernel that runs the wait for the other
// cards' partials and the sum of its own rows itself (hc_sum_combine_norm), instead of pair_split_finish's two launches
// (a wait kernel, then the sum kernel). The consumer writes bf16((p0 + p1) + (p2 + p3)) (+ the shared term) into `out`
// exactly as pair_split_finish does, so the sum's other readers find the same rows.
struct QuadOwnerSum {
  const float *own = nullptr;                           // this card's partial at its first own row (row stride n)
  const float *slot[kWireCardsMax] = {};                // each source card's recv slot at the same row (bf16 wire: bf16)
  const uint32_t *recv_flags = nullptr;                 // this card's recv flag lines (one per source card)
  const float *add_p = nullptr, *add_scale = nullptr;  // the shared term at the first own row, or null
  sycl::ext::oneapi::bfloat16 *out = nullptr;          // the sum at the first own row
  int card = 0, rows = 0, n = 0;                        // rows: the card's own rows of the m-row sum
  uint32_t seq = 0;
  bool bf16 = false;
  uint64_t wait_cycles = 0;
  uint32_t *error = nullptr;
  uint64_t *wait_span = nullptr;  // as PairSplit::wait_span: [0, 1] = the wait for the partials
};
// The QuadOwnerSum of card sp.card for the m-row sum pair_split_finish(..., SplitRows::owner) would finish with the
// same arguments; refuses what that call refuses, and recv flag lines that do not start a 64-byte line.
QuadOwnerSum pair_split_owner_sum(int m, int n, const float *part, sycl::ext::oneapi::bfloat16 *out, const PairSplit &sp, uint32_t seq,
                                  const PairSplitAdd *add = nullptr);
// With SplitRows::deferred, pair_split_finish leaves out's peer rows pending (done[] unset): a
// card may run its consumer on its own rows (pair_split_owner_rows) first, then must call this on
// its queue before anything reads the peer's rows. Its event is that card's done.
sycl::event pair_split_wait(sycl::queue &q, const PairSplit &sp, uint32_t seq);
// Rows shared by their owner: a card copies its own rows (pair_split_owner_rows) of each buffer set into the same rows
// of every other card's buffer, then raises its out flag line on that card (one flag per destination, after the last
// set). A card calls pair_split_wait(seq) on its queue before it reads another owner's rows. Use: work that is the same
// on every card (the residual mixers) runs each row on one card only, and its result goes to the others.
// side: null, or the card's second queue: the copies then run on the copy engine, beside q's next kernels, after
// `after` (the event of q's last kernel that writes the shared rows; null = after everything on q so far). The sends
// rotate as pair_split_send's. seq: as pair_split_finish's (never used before on these flags).
struct SplitShare {
  void *const *bufs = nullptr;  // every card's buffer, by card: [m] rows of row_bytes each
  size_t row_bytes = 0;
};
// tail > 0: only the last `tail` of the card's own rows go (the rows a neighbour's window reads; every row still flags).
sycl::event pair_split_share(sycl::queue &q, sycl::queue *side, int card, int m, std::span<const SplitShare> sets, const PairSplit &sp,
                             uint32_t seq, const sycl::event *after = nullptr, int tail = 0);
// Diagnostic: one work-item writes the card's GT-clock cycle counter (ESIMD
// rdtsc; it runs at the GT frequency, so convert with a calibration over a known span) into *at, in
// order on q. No event or barrier is needed to read it.
sycl::event stamp(sycl::queue &q, uint64_t *at);
// Diagnostic: the GT-clock counter's rate. One work-item reads the counter, spins until it has advanced by `ticks`, and
// writes [start, end] into at[0..1]; the launch's own event time over end - start is the ns per tick. Both reads are in
// one hardware thread (stamps from different kernels may run on different cores, whose counters need not agree).
sycl::event stamp_rate(sycl::queue &q, uint64_t *at, uint64_t ticks);

}  // namespace xenithium::kernels
