// Changed by khr0za.
// Xenithium · QSA (the full-attention layers): gated GQA over a sparse, indexer-selected set of
// tokens, decode (rows = 1..4 speculative tokens of one sequence), one card's heads.
//
// Semantics (qwen4_exp `full_attention` layers, from config.json and the checkpoint), per token at
// position p (rows r = 0..R-1 sit at p = pos + r):
//   [q_h | gate_h] (per q head), k, v = bf16(x . W^T)                         head_dim 256
//   q, k      = bf16(rope(bf16(gemma_rmsnorm(.))))   gemma: x rsqrt(mean x^2 + eps) (1 + w), fp32
//   rope      NeoX halves over the first 64 dims, cos | sin from the host table (bf16 values,
//             fp32 math, one bf16 rounding); text positions: M-RoPE sections collapse to 1-D. A position p
//             reads table row p + delta: delta = the segment record's word kSegRope (rows.hpp; a YaRN
//             tier's first row), 0 with a bare position word. qsa_rows with QsaRowsScratch::rope_rows: row r ropes
//             with its own row there instead (image input: per-axis (t, h, w) positions, M-RoPE interleaved)
//   index     [iq_0..3 | ik] = bf16(x . Widx^T)                               dim 128
//             iq = bf16(rope(bf16(gemma_rmsnorm(iq))))  (q_layernorm), position p
//             every 4th token (p % 4 == 3) closes block b = p / 4:
//             kc[b] = bf16(rope(bf16(gemma_rmsnorm(bf16(mean ik[4b .. 4b+3])))))  at position 4b
//   score(b)  = sum_h relu(iq_h . kc[b]) / sqrt(128) over the complete blocks b < (p + 1) / 4
//   select    the top 512 blocks (ties: lowest block; all of them when there are <= 512),
//             ascending, then the open block's tail tokens 4 nblk .. p: <= 2,051 tokens
//   attn      softmax(q . K_sel / 16) . V_sel per q head (fp32; q head h reads kv head h / G, G = q heads per kv head:
//             12 for Flash-Next, 8 for Qwen4-35B-A3B's 16 q / 2 kv heads); a card's work-group takes its q heads of one
//             kv head: G (one or two cards), 6 (Flash-Next on four cards: the kv head on two cards, each with 6 of its
//             q heads; the same bits per head)
//   out       bf16(bf16(attn) bf16(sigmoid(gate))) . Wo^T: per card a k slice -> fp32 partials,
//             two-card sum (wire.hpp).
//
// KV cache: pages of 64 tokens named by a per-sequence device page table (logical page ->
// physical page of the pools); selection works on logical positions, only cache reads / writes
// map through the table (an identity table = one contiguous cache). One page id names the K, V,
// scale and compressed-key rows of its 64 tokens / 16 blocks. KV dtype: int8 or bf16.
// int8: one fp32 scale per (token, kv head) over its 256 dims, s = amax / 127, code = rne(x (127 /
// amax)) clamped to +-127 (both divisions IEEE: fdiv_rn on the card, so codes are exact on host and
// card; an all-zero row stores s = 0). The codes widen to bf16 exactly, so attention runs the bf16
// DPAS path and applies the token's scale to its scores / probabilities in fp32.
// int8-v4: K as int8 (as above), V rotated per 32-dim block by the normalized Hadamard H32 / sqrt(32) (vrot.hpp: it
// spreads a block's outliers before the codes; the attention finish rotates the output row back), then as int4: one
// bf16 scale per (token, kv head, 32 dims), s =
// bf16(amax / 7), code = rne(x (1 / s)) clamped to +-7 (IEEE divisions), two codes per byte (dim 2j in the low nibble,
// 2j + 1 in the high one): a V row is 128 bytes + 16 bytes of scales (int8: 256 + 4). The codes widen to bf16 exactly;
// each attention item's 16 dims share one scale per token, folded into its P (fp32) before P's hi / lo split.
// Centred (QsaWeights::v_mean set): the row rotated and coded is v - mean (fp32), and the finish adds the mean back.
//
// The KV split by tokens (QsaShape::split = tokens; four cards over two kv heads): the two cards that hold a kv head
// (cards 2k and 2k + 1, kv_ways() 2) split its tokens instead of both storing all of them. The card with kv_side() s
// stores the positions p with p % 2 == s: a page keeps its 64-token id and page table, and holds page_tokens() = 32 of
// them per card, at row (p % 64) / 2. The compressed index keys stay on every card (the indexer is replicated, so the
// selection is the same on all four). The attention runs all 12 q heads of the kv head (attn_hq(): the card's own 6
// with their gates, the partner's 6 q heads from replicated rows) over the card's half of the selection; the merge
// sends the partner's heads' partial softmax state (max, sum, o) over this half to the partner through the pair's
// mailbox (QsaScratch::pair) and combines its own heads' two halves, side 0's first, before the gate. Draft-tree rows
// keep their K / V in a step area on both cards (QsaCache::tree_row0) and qsa_kv_move writes the accepted path into the
// owner's slots. The two-level merge rounds differently from one card's: the split is a numerics change.
// The prefill (qsa_rows) walks a row's half in one work-group (kQsaSplitPfTiles tiles, online softmax) that sends the
// states itself, one launch over the call's rows; a decode step folds its one-tile work-groups' partials (merge_send).
//
// Speculative rows need no accept word: everything is addressed by position, so a rejected row's
// K / V / raw index key / compressed key is rewritten when the real token at that position comes.
// Rows read only positions <= their own, all written before they are read (prep runs first).
//
// Draft trees (QsaStep::tree, records kSegTree / kSegTreeHi, rows.hpp): row j of a tree segment at
// p0 sits at the virtual position vp = p0 + depth(j) for every rope / count / block rule and writes its K / V / scales
// and raw index key at its ROW slot p0 + j (ring (p0 + j) % 16), so siblings never collide. It reads the committed
// positions (< p0) and its ancestors: position t >= p0 of its path is row anc(j, t - p0) (tree_anc_word), stored at row
// slot p0 + anc. A row with (vp + 1) % 4 == 0 closes block vp / 4 from its path's raw keys into QsaCache::tkc[row] (and
// a main-chain row, depth(j) == j, also into the pool, where a chain writes it); the score of a block closed inside
// the step (b >= p0 / 4) is taken per row from its closing ancestor's tkc. A tree row's output is, bit for bit, that of
// row depth(j) of a chain step of its own path; qsa_kv_move then moves the accepted path to the chain's slots. Segments
// without tree words in a tree step run as chains; QsaStep::tree false runs the chain kernels.
//
// Launches: qkv GEMM (int8), idx GEMM (bf16, replicated), prep (norms, rope, cache writes, block
// compression), score (DPAS, every complete block), select (radix top-k on a floor's candidates; a work-group per row up
// to kQsaSelWholeMax blocks, deeper rows in kQsaChunk-block chunks + one merge), attn (64-token tiles), merge (LSE over tiles, gate), o GEMM (int8, fp32
// partial), pair_reduce (unless the caller's next launch runs the sum: QsaScratch::pending).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/attention/qsa_parts.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/attention/qsa_shape.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/stage_trace.hpp"

namespace xenithium::kernels {

using qsa_bf16 = sycl::ext::oneapi::bfloat16;

struct QsaWeights {
  DenseWeights qkv;  // int8 [q|gate of each head | the partner's q heads (the split) | k | v] of this card's heads x hidden
  DenseWeights idx;  // bf16 [iq 4 x 128 | ik 128] x hidden (replicated)
  DenseWeights o;    // int8 [hidden][hq x 256]: this card's k slice of o_proj
  const qsa_bf16 *q_norm = nullptr, *k_norm = nullptr;    // [256]
  const qsa_bf16 *iq_norm = nullptr, *ik_norm = nullptr;  // [128]
  // int8-v4 V centring: fp32 [hkv][256], a fixed mean V row of each of this card's kv heads (null = off). The writer
  // stores the codes of v - mean (then rotated, as above); every attention finish adds the mean back after the rotation
  // back, before the bf16 rounding: the softmax weights sum to 1, so the output is the attention over v. The mean takes
  // the heads' common offset out of the int4 grid. The cards that hold one kv head carry the same bits.
  const float *v_mean = nullptr;
};

// ---- cache --------------------------------------------------------------------------------------
// The sequences' state for one layer on this card. Pools are indexed by physical page and shared
// by every slot; each slot (rows.hpp) has its own page table row and raw-key ring.
struct QsaCache {
  // 64 = page_tokens() (32 per card with the split by tokens)
  uint8_t *k = nullptr, *v = nullptr;   // [pages][hkv][64][256] x kv_elem bytes; v: [pages][hkv][64][v_row_bytes]
  float *ks = nullptr, *vs = nullptr;   // [pages][hkv][64] fp32 (8-bit KV scales; unused for bf16); int8-v4's vs holds
                                        // bf16 [pages][hkv][64][kQsaV4Scales] (one per 32 dims)
  qsa_bf16 *kc = nullptr;               // [pages][16][128] compressed index keys
  qsa_bf16 *ring = nullptr;             // [slots][16][128] raw index keys, slot position % 16
  const int32_t *pages = nullptr;       // [slots][slot_pages]: logical page -> physical page (device)
  int max_tokens = 0;                   // capacity per slot: logical pages x 64
  int slot_pages = 0;                   // page table ints per slot (0: one slot)
  // this layer's per-row compressed keys of a tree step, [kMaxRows][128] (kQsaTreeKcElems; a step
  // row's key of the block it closes, read by its descendants' scores and by qsa_kv_move); needed by tree steps only
  qsa_bf16 *tkc = nullptr;
  // The split by tokens, tree steps: the first token row (in k / v / ks / vs, past the pool's rows) of the step area,
  // kQsaTreeAreaRows rows per kv head: a tree row r's K / V / scales sit at row tree_row0 + r hkv + kv head on every card
  // (its path is read from there; qsa_kv_move writes the accepted path into the owner's slots). -1 = none.
  int tree_row0 = -1;
};
inline constexpr size_t kQsaTreeKcElems = static_cast<size_t>(kMaxRows) * kQsaIdxDim;
inline constexpr int kQsaTreeAreaRows = kMaxRows;  // step rows of QsaCache::tree_row0's area (per kv head)
// Rows a tree segment holds at most: its row slots p0 .. p0 + 12 keep the ring entries of p0 - 3 .. p0 - 1 (the
// committed raw keys a block straddling p0 reads) out of the 16-entry ring.
inline constexpr int kQsaTreeRows = kQsaRing - (kQsaCompress - 1);
// One page's bytes on this card (all hkv heads, page_tokens() tokens).
size_t qsa_page_kv_bytes(const QsaShape &s);  // K bytes of one page (all hkv heads)
size_t qsa_page_v_bytes(const QsaShape &s);   // V bytes of one page (== K's but with int8-v4)
size_t qsa_page_scale_floats(const QsaShape &s);   // K's scales of one page (and V's but with int8-v4)
size_t qsa_page_vscale_floats(const QsaShape &s);  // V's scales of one page, in floats (int8-v4: bf16 pairs)
size_t qsa_page_kc_elems();

// Decode scratch for R rows (a step's rows, every segment together; the GEMM
// buffers y / yi / attn / partial hold the row shape's rows).
// The pair's mailbox of the split by tokens: one slot of kQsaPairWords words per (parity, row, q head of the receiver)
// (o[256] | max, sum | padding: 128-byte aligned messages), every word its own flag (comm/wire.hpp's protocol).
inline constexpr int kQsaPairWords = 288;
// The pair's mailbox slot of (parity, row, q head h of the receiver's hq own heads), in words.
constexpr size_t qsa_pair_slot(int parity, int rows_max, int row, int hq, int h) {
  return ((static_cast<size_t>(parity) * rows_max + row) * hq + h) * kQsaPairWords;
}
struct QsaPairMail {
  uint32_t *inbox = nullptr;       // this card's (the partner writes it), qsa_pair_words(rows_max, hq) words
  uint32_t *peer_inbox = nullptr;  // the partner's (card ^ 1)
  uint32_t *error = nullptr;       // device word, 1 after a timed-out wait
  uint64_t wait_cycles = prompt_wait_ticks();  // a prefill call's partner may still be selecting
  int rows_max = 0;                // rows per parity
};
size_t qsa_pair_words(int rows_max, int hq);
size_t qsa_pair_floats(int rows_max, int hq);  // QsaScratch::pend
sycl::event qsa_pair_init(sycl::queue &q, uint32_t *inbox, int rows_max, int hq);

// The prefill attention's kernel at the 8-tile tiling (QsaScratch / QsaRowsScratch::prefill_attn; server
// --qsa-prefill).
//   simd  K and V codes widened to bf16 before the multiplies: every KV format and head group
//   xmx   integer XMX (src/kernels/attention/qsa_pf_xmx.cpp): q and P as 24-bit codes against the stored int8 K and
//         int8 / int4 V codes on s8 x s8 and u8 x s8 / u8 x s4 DPAS. int8 or int8-v4 KV at 6, 8 or 12 q heads per kv
//         head without the split by tokens (qsa_shape.hpp qsa_pf_xmx_fits); another rounding path than simd, not the same bits.
enum class QsaPrefillAttn : uint8_t { simd, xmx };

struct QsaScratch {
  float *y = nullptr;        // [R][qkv_n] projections
  float *yi = nullptr;       // [R][idx_n]
  qsa_bf16 *q = nullptr;     // [R][attn_hq][256] normed, roped
  qsa_bf16 *iq = nullptr;    // [R][4][128]
  int32_t *nblk = nullptr;   // [R] complete blocks per row (written by prep)
  uint32_t *score = nullptr; // [R][max_blocks] score bits (non-negative floats: bit order = order)
  uint32_t *cand_key = nullptr;  // [R][16][512] chunk candidates (chunked select only)
  int32_t *cand_id = nullptr;    // [R][16][512]
  int32_t *cand_n = nullptr;     // [R][16]
  int32_t *sel = nullptr;    // [R][512] selected blocks, ascending
  int32_t *sel_n = nullptr;  // [R]
  float *part = nullptr;     // [R][hkv][33][attn_grp][2 + 256]: tile max, sum, o
  qsa_bf16 *attn = nullptr;  // [R][hq x 256] gated attention = o_proj input
  float *partial = nullptr;  // [R][hidden]
  // Decode profiling (XEN_DEC_PROFILE, qsa_decode only): a cycle stamp (comm/wire.hpp stamp) after each stage before
  // QsaStage::out, word s for stage s (kQsaStamped words), so a profile splits the module into its stages; out (o_proj +
  // the cross-card sum) runs from the last stamp to the caller's next one. Null = no stamps.
  uint64_t *stamps = nullptr;
  // qsa_decode only: set = the cards' sum is left to the caller (comm/wire.hpp PairSum): qsa_decode fills *pending
  // instead of launching pair_reduce, and QsaEvents::reduce stays empty. The partial then stays in `partial` until the
  // launch that runs the sum (the next mixer's: residual/hc.hpp, HcPending).
  PairSum *pending = nullptr;
  // Four cards: with sel_share set and sel_hi > sel_lo (this card's owner_rows of
  // the step, comm/wire.hpp), score + select run for those rows only, then owner_share sends their sel rows to the other
  // cards (sel as bf16 rows of 2 x 512: its stride; the mailbox owner_share_words(1024), parity sel_parity) and every
  // row's sel_n is min(nblk, 512) - the same bits on every card as every card selecting every row (an exact top-k).
  int sel_lo = 0, sel_hi = 0;
  const OwnerShare *sel_share = nullptr;
  int sel_parity = 0;
  // The split by tokens (QsaShape::kv_ways() 2): this card's own heads' partial softmax states over its half of the
  // tokens, [rows][hq][kQsaPairWords] (qsa_pair_floats), and the pair's mailbox (the partner's states of the same heads
  // arrive in its inbox). pair_parity: alternate per call on the same mailbox.
  float *pend = nullptr;
  QsaPairMail pair{};
  int pair_parity = 0;
};
// The stages of a QSA decode layer in launch order (QsaScratch::stamps).
enum class QsaStage : int { projections, prep, score, select, attention, out, kCount };
inline constexpr int kQsaStamped = static_cast<int>(QsaStage::out);  // stamp words qsa_decode writes
const char *qsa_stage_name(QsaStage s);
// qsa_rows' launches by stage (QsaRowsScratch::trace): select includes the chunked select's merge, attention the
// tiles' merge, out the o_proj parts, the split's send and the sum.
using QsaTrace = StageTrace<static_cast<int>(QsaStage::kCount)>;
// Scratch sizes for a cache capacity (tokens), for `rows` rows.
size_t qsa_score_words(int max_tokens, int rows = kQsaRows);
size_t qsa_part_floats(const QsaShape &s, int rows = kQsaRows);
// The partials of `rows` rows at a tiling of tpw tiles per work-group (qsa_part_slots(tpw) per row and kv head):
// qsa_part_floats at tpw 1; the prefill's 8-tile tiling needs 5 / 33 of that.
size_t qsa_part_floats_tiles(const QsaShape &s, int rows, int tpw);

struct QsaStep {
  const int32_t *pos = nullptr;  // device word: position of row 0; or segment records (rows.hpp)
  int pos_bound = 0;             // host bound: every row's position < pos_bound <= cache.max_tokens (grid sizes)
  int stride = 0;                // ints between segment records (kSegRec), 0 = a bare position word
  int seg_rows = 0;              // rows per segment (0 = one segment)
  bool tree = false;  // some segment's record is a draft tree (needs records and cache.tkc)
  // the caller knows every row has at most kQsaTopBlocks complete blocks (pos_bound <= kQsaTopBlocks *
  // kQsaCompress): its selection is every block, which the attention reads from the position alone, so qsa_decode
  // launches no score and no select (score, sel and sel_n are not written)
  bool every = false;
};

struct QsaEvents {
  sycl::event qkv, idx, prep, score, select, merge_sel, attn, merge, o, reduce;
  sycl::event send;  // the split's peer copy (qsa_rows with a send)
};

// x bf16 [shape][hidden] (row_shape(rows) rows readable, rows.hpp); out bf16 [shape][hidden] (rows < `rows`
// written). Rows 1..8, in segments of any size.
// rope: device bf16 [>= cache.max_tokens + the largest kSegRope delta][64]. wire: null with one card. Several sequences
// (step.stride, step.seg_rows): row r reads its segment's position and slot; every row computes
// what a step of its own sequence alone computes for it, bit for bit.
QsaEvents qsa_decode(sycl::queue &q, const QsaShape &s, int rows, const qsa_bf16 *x, const QsaWeights &w, const QsaCache &c,
                     const qsa_bf16 *rope, const QsaStep &step, const QsaScratch &sc, const PairWire *wire, int wire_parity,
                     qsa_bf16 *out, int qkv_ks = 0, int o_ks = 0);
// After a tree step, the accepted path's per-position state to the chain's slots. With the split by tokens the K / V
// of every accepted position come from the step area (QsaCache::tree_row0, row r0 + from[x]) into this card's slot when
// it owns the position (p0 + x) % 2 == kv_side(), the path's main chain included. from[x] = the step
// row of accepted position p0 + x (from[0] = 0, strictly increasing, < kQsaTreeRows; the segment's first step row is
// r0). In each listed cache (one card's QSA layers, sequence slot `slot`), for every x with from[x] != x: K / V codes and
// their scales of every kv head of this card from slot p0 + from[x] to p0 + x, the raw index key ring (p0 + from[x]) % 16
// -> (p0 + x) % 16, and, when position p0 + x closes a block, the pool's compressed key of block (p0 + x) / 4 =
// tkc[r0 + from[x]]. x ascending: a destination p0 + x is only ever the source of an earlier x, so every source is read
// before it is overwritten. One launch per kQsaMoveCaches caches; a path that is rows 0 .. n - 1 launches nothing.
inline constexpr int kQsaMoveCaches = 16;
struct QsaMove {
  int n = 0;                  // accepted positions
  int from[kTreeRows] = {};   // step row (in the segment) of accepted position x
};
sycl::event qsa_kv_move(sycl::queue &q, const QsaShape &s, const QsaCache *caches, int n_caches, int slot, int p0, int r0, const QsaMove &mv);
// qsa_decode's cache writes only (the qkv / idx projections and prep: K / V,
// scales, the raw-key ring and compressed keys), bit for bit what qsa_decode stores for these rows;
// no attention, no output, no wire. For a pass whose output nobody reads (the drafter's pass 1 on a
// step that drafts nothing next) but whose KV later passes attend to. Refuses tree steps.
QsaEvents qsa_store(sycl::queue &q, const QsaShape &s, int rows, const qsa_bf16 *x, const QsaWeights &w, const QsaCache &c,
                    const qsa_bf16 *rope, const QsaStep &step, const QsaScratch &sc, int qkv_ks = 0);

// ---- many rows (prefill) ----------------------------------------------------------------
// The projections (qkv, idx, o) over the chunk's m rows on pf_dense and the two-card sum on the
// chunk-sized wire (stage A). The middle (stage B): one prep over all m rows (the raw-key ring is
// written afterwards from the chunk's last 16 rows: a row writing the ring inside prep could
// overwrite a slot the chunk's first block still reads), then per batch of kQsaRowsBatch rows score
// + select (only when a row of the batch has more than 512 complete blocks: below that the selection
// is every block, which attn / merge take directly) and attn + merge. Every row computes what the
// decode kernels compute for it, bit for bit. words: per 4-row slice a device word with the slice's
// first position, word_stride ints apart (slice 0's = pos0); pos0: the chunk's first position. With
// word_stride >= kSegRec the words are segment records (rows.hpp) and slice 0's names the slot. Chains only:
// the records' tree words are not read (its kernels are the chain instances), so a caller never passes a
// tree step's records here.
// bound: null = each 64-row batch's grid from its own last position (score / select only where a row passes 512 complete
// blocks); set = one host bound for every batch (>= pos0 + m, <= the cache capacity), so the launches depend on the
// bound, not on pos0, and a recorded graph of the call replays at any position under it. The same bits either way:
// the score's work-groups past a row's own blocks return at once, the select is an exact top-k, and the attention
// takes a row of <= 512 complete blocks whole without reading a selection.
inline constexpr int kQsaRowsBatch = 64;  // rows per score / select / attn batch (a multiple of 4)
struct QsaRowsScratch {
  float *y = nullptr;        // [rows_max + 4][qkv.n]
  float *yi = nullptr;       // [rows_max + 4][idx.n]
  qsa_bf16 *attn = nullptr;  // [rows_max + 4][o_k]
  float *partial = nullptr;  // [rows_max][hidden]
  qsa_bf16 *q = nullptr;     // [rows_max + 4][attn_hq][256]
  qsa_bf16 *iq = nullptr;    // [rows_max + 4][4][128]
  int32_t *nblk = nullptr;   // [rows_max + 4]
  int32_t *sel = nullptr;    // [rows_max + 4][512]
  int32_t *sel_n = nullptr;  // [rows_max + 4]
  // per batch (reused):
  uint32_t *score = nullptr;     // [kQsaRowsBatch][qsa_score_words(cap) / 4]
  // the words score holds (0 = unknown: 64-row batches). The prefill scores and selects as many 64-row batches at once
  // as fit at the call's stride (score rows are spaced by the call's blocks). Same bits.
  size_t score_words = 0;
  float *part = nullptr;         // >= qsa_part_floats_tiles(s, part_rows, kQsaPfTiles) and qsa_part_floats(s, kQsaRowsBatch)
  // The rows `part` holds (a multiple of kQsaRowsBatch; server --qsa-prefill-rows): the prefill attention's batch at the
  // 8-tile tiling without the split (score / select stay per kQsaRowsBatch rows). A launch of 64 rows fills about one
  // wave of the device's threads, so its time is the longest work-group's chain; more rows per launch amortise that
  // tail. The same bits.
  int part_rows = kQsaRowsBatch;
  // The 8-tile attention's kernel (xmx: one work-group per row ends the row, `part` unused); xmx: q's codes for
  // part_rows rows ([part_rows][hkv][qsa_pf_xmx_qcode_row_bytes(lgrp)]).
  QsaPrefillAttn prefill_attn = QsaPrefillAttn::simd;
  uint8_t *xmx_qcodes = nullptr;
  PfA8 a8;                       // set = the qkv and o GEMMs run W8A8 (pf_dense.hpp; idx stays bf16)
  QsaTrace *trace = nullptr;     // prefill profiling: every launch's event by stage (stage_trace.hpp); null = none
  // The indexer by owner rows. With `between` set and sel_hi > sel_lo,
  // score + select run for the call's rows [sel_lo, sel_hi) only (sel_lo a multiple of kQsaRows; every row's selection is
  // the same bits whichever rows share its batch: the select is an exact top-k), then `between` (the caller sends this
  // card's rows of sel / sel_n to the other cards and waits for theirs; its argument: the last select launch, null when
  // none ran), then attention for every row.
  int sel_lo = 0, sel_hi = 0;
  const std::function<void(const sycl::event *)> *between = nullptr;
  // The owner indexer in two calls per card (needs `between`): select, then rest (qsa_parts.hpp, with the order of the
  // calls over the cards).
  QsaRowsPart call_part = QsaRowsPart::all;
  // M-RoPE rows (image input): null = every row reads the table at position + kSegRope. Set: bf16 [m][64], row r's
  // own rope row (cos | sin) for its q, k and index query, composed by the caller from the table's rows at the row's
  // (t, h, w) positions; a block's compressed key ropes at its first token's row, rope_rows[4b - pos0], so the
  // pointer is readable from rope_rows[-(pos0 % 4)] (the rows before pos0 that open the call's first block).
  const qsa_bf16 *rope_rows = nullptr;
  // The split by tokens: as QsaScratch's, for the call's m rows (the attention sends every row's states, then one
  // combine); the mailbox's rows_max >= m.
  float *pend = nullptr;  // [rows_max][hq][kQsaPairWords]
  QsaPairMail pair{};
  int pair_parity = 0;
  // Calibration of QsaWeights::v_mean: set = fp32 [hkv][256] += the call's V rows as prep reads them (bf16 values),
  // rows in order (one launch after the projections); null = nothing launched.
  float *v_sum = nullptr;
};
QsaEvents qsa_rows(sycl::queue &q, const QsaShape &s, int m, const qsa_bf16 *x, const QsaWeights &w, const QsaCache &c, const qsa_bf16 *rope,
                   const int32_t *words, int word_stride, int64_t pos0, const QsaScratch &sc, const QsaRowsScratch &rs, const PairRowsWire *wire,
                   int wire_parity, qsa_bf16 *out, std::optional<int64_t> bound = std::nullopt);

// Prefill-only experimental native XMX score: 8 queries x 16 keys,
// with BF16 operands, FP32 accumulation and no post-scale. The caller
// provides round-up-to-16 K panels and round-up-to-8 Q panels (128 dims,
// four heads). Only complete causal IDs enter the existing top-k.
sycl::event qsa_trained_xmx_pack_k(sycl::queue &q, const float *pool, int nkeys, qsa_bf16 *packed);
sycl::event qsa_trained_xmx_pack_k(sycl::queue &q, const sycl::half *pool, int nkeys, sycl::ext::oneapi::bfloat16 *packed);
sycl::event qsa_trained_xmx_pack_q(sycl::queue &q, const float *query, int rows, qsa_bf16 *packed);
// (qsa.cpp): trained QSA decode tree scores on fp16 DPAS; see there.
sycl::event qsa_trained_dec_xmx_score(sycl::queue &q, const float *query, const sycl::half *pool16, const int32_t *rec, int stride,
                                      int layout, int rows, int pitch, int bound, uint32_t *scores, int32_t *eligible);
sycl::event qsa_trained_xmx_score(sycl::queue &q, const qsa_bf16 *query, const qsa_bf16 *keys, int rows, int pos, int nkeys,
                                 uint32_t *score, int pitch, int32_t *eligible);

// The select stage alone (decode steps, tests): rows' keys in score [rows][stride], nblk[r] keys per row (device
// words), top-512 -> sel / sel_n (candidate buffers sized for `rows`). bound = the largest nblk (grid size). The exact
// top-k of topk_wg.hpp's floor form (topk_long_wg): one launch of a work-group per row while bound <= the chunk (as
// qsa_select_rows), else a work-group per (row, chunk) keeps the chunk's top-512 and a merge launch takes the row's
// top-512 of those. `merge` gets the last launch's event.
sycl::event qsa_select(sycl::queue &q, int rows, const uint32_t *score, int stride, const int32_t *nblk, int bound, const QsaScratch &sc,
                       sycl::event *merge = nullptr, int chunk = 0);
// Blocks per select work-group for a bound: the whole row up to kQsaSelWholeMax or past kQsaMaxBlocks (one launch, no
// merge), else kQsaChunk.
// qsa_select's chunk 0 = this; a caller may ask for chunks of kQsaMinChunk .. kQsaChunk (at most kQsaMaxChunks a row).
int qsa_select_chunk(int bound);
// The prefill's select (qsa_rows' batches): the same selection as qsa_select (sel / sel_n only, no candidate buffers),
// one launch of a work-group per row at any bound: a provable floor of each row's 512th largest key from its items'
// maxima, the keys at or above it compacted to SLM, the exact top-k on those (topk_wg.hpp, topk_long_wg).
sycl::event qsa_select_rows(sycl::queue &q, int rows, const uint32_t *score, int stride, const int32_t *nblk, int bound, const QsaScratch &sc);

}  // namespace xenithium::kernels
