// Xenithium · DeepSeek-V4.1 CSA on the device: the compressor, the indexer and the selection, decode (rows
// 1..64 of one or more sequences, rows.hpp). The arch calls csa_index between csa_prep and csa_decode (csa.hpp).
//
// Semantics: csa_ref.hpp (the host reference, checked against llama.cpp's deepseek41 graph). Per row at position p:
//   [v | g | w] = x . Wx^T                      v = attn_compressor_kv (kv sources), g = attn_compressor_gate (kv
//                                               sources of ratio 2), w = indexer.proj (index sources); fp32
//   kv source, (p + 1) % ratio == 0:            the row closes compressed row b = p / ratio (positions b ratio .. p)
//     a[d]   = sum_j softmax_j(g_j[d]) v_j[d]   ratio 2 (fp32); ratio 1: a = v
//     c      = rmsnorm(a) c_norm                fp32, eps CsaShape::eps
//     k      = rmsnorm(Wik . c) ik_norm         Wik = indexer.attn_k [128][512] bf16, fp32 math
//     lat[b] = bf16(rope(c)), ik[b] = bf16(rope(k))   rope_comp row b ratio, on the last 64 dims
//   index source: the visible rows j < nv = (p + 1) / ratio of layer kv_src
//     iq     = bf16(rope(qr . Wiqb^T))          [32][128], rope_comp row p
//     score  = sum_h max(iq_h . ik[j], 0) iw_h  iw = w / 64; heads in order; DPAS (bf16 inputs, fp32 sums)
//     the candidate source (CsaShape::cand_src) keeps the top cand_blocks blocks of 8 rows by their best score, the
//       newest block always (ties: lowest block) -> CsaSel::blocks; it selects among every visible row
//     a later index source scores and selects among the rows of the candidate source's blocks only
//     the top 512 (ties: lowest row id), ascending -> CsaSel::ids; every candidate when there are 512 or fewer
// The compressor stays replicated. Optional TP4/8 shards the indexer without splitting a head sum.
// Rounding points (csa_ref with CsaRefOpts::bf16_points rounds at the same places): x and qr arrive as bf16; the
// stored latent and index key, and iq after the rope, round to bf16; the rest is fp32.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/csa.hpp"

namespace xenithium::kernels {

inline constexpr int kCsaTopK = 512;              // rows per selection (CsaShape::top_k)
inline constexpr int kCsaBlock = 8;               // rows per candidate block (CsaShape::cand_block)
inline constexpr int kCsaMaxCandBlocks = 2048;    // CsaShape::cand_blocks at most
inline constexpr int kCsaMaxBlocks = 65535;       // blocks the candidate source ranks (the select counts them in 16 bits)
inline constexpr float kCsaIdxScale = 0.015625f;  // 1 / sqrt(32 x 128): the indexer head weights' scale

// One layer's weights of this part (replicated on both cards; bf16 or int8). Empty where the role has none.
struct CsaIndexWeights {
  DenseWeights x;                   // [c_kv 512 | c_gate 512 (ratio 2) | proj 32 (index source)] x hidden
  DenseWeights iqb;                 // [32 x 128] x q_rank: indexer.attn_q_b (index sources)
  const csa_bf16 *ik = nullptr;     // [128][512] indexer.attn_k (kv sources)
  const float *c_norm = nullptr;    // [512] attn_compressor_norm (kv sources)
  const float *ik_norm = nullptr;   // [128] indexer.k_norm (kv sources)
  const float *rope = nullptr;      // [rope_positions][32 cos | 32 sin]: the rope_comp table (csa_rope_table)
  int rope_positions = 0;
};
// Rows of CsaIndexWeights::x for the layer's role (0 when the layer is no source).
int csa_index_x_rows(const CsaShape &s, int layer);

// Optional TP group. Use one shared host USM allocation of csa_index_mail_bytes(size)
// or four device inboxes per socket, each csa_index_mail_bytes(4) / 4 bytes.
// All buffers must be 128-byte aligned and initialized to 0xff before use.
// Each rank has its own error record. Repeat the same ordered submissions on
// all in-order queues, including graph replay. Null host mail runs replicated.
struct CsaIndexTp {
  int rank = 0, size = 1;
  uint32_t *mail = nullptr;
  uint32_t *error = nullptr;
  uint64_t wait_cycles = step_wait_ticks();
  bool host_mailbox = true;
  uint32_t *inbox[4]{};  // device mode: only this rank's four peers, in socket order
};
size_t csa_index_mail_bytes(int cards);

struct CsaIndexPlan {
  int rank, size, first, rows;
  bool by_row;
};

// Use the original TP width for the replication cutoff. Each socket has
// all the weights and keys, so it can independently cover the full query.
inline constexpr CsaIndexPlan csa_index_plan(int rows, int bound, int rank, int cards) {
  if (cards < 4 || (rows < cards && bound <= (cards == 8 ? 8192 : 4096)))
    return {0, 1, 0, rows, false};
  const int lane = rank % 4;
  if (rows < 4) return {lane, 4, 0, rows, false};
  const auto owned = owner_rows(lane, rows);
  return {lane, 4, owned.lo, owned.rows(), true};
}

// Decode scratch for up to 64 rows. One set serves each in-order queue.
// With fusion, cand_key/id hold ordered lists of up to 512 winners per
// 2048 scored rows. Only the owner needs these lists on a row split.
// Full scores are available only with keep_scores (diagnostic oracle).
struct CsaIndexScratch {
  float *yx = nullptr;           // [rows][1056] the x GEMM's output
  float *yiq = nullptr;          // [rows][4096] FP32 fallback and diagnostic projection
  uint32_t *score = nullptr;     // [rows][score_stride] order keys of the scored rows
  int score_stride = 0;          // >= every kv source's max_rows (csa_score_stride)
  int32_t *cnt = nullptr;        // [rows] scored rows of each row
  uint32_t *cand_key = nullptr;  // [rows][16][512] local top-k or chunked selection
  int32_t *cand_id = nullptr;    // [rows][16][512]
  int32_t *cand_n = nullptr;     // [rows][16]
  bool keep_scores = false;     // replicated original score + select, for parity testing
  CsaIndexTp tp{};
};
int csa_score_stride(int max_rows);  // max_rows rounded up to 64

struct CsaIndexEvents {
  sycl::event x, store, iqb, score, select, chunked, prepare, queries, candidates, share;
  std::optional<sycl::event> store_first, chunk_merge, queries_send, candidates_send, ids_send, ids_take, blocks_send;

  // The profiler supplies a duration function that returns zero for an empty event.
  double span_ms(auto duration) const {
    const auto extra = [&](const auto &event) { return event ? duration(*event) : 0.0; };
    return duration(x) + extra(store_first) + duration(store) + duration(iqb) + duration(prepare) +
           extra(queries_send) + duration(queries) + duration(score) + extra(candidates_send) +
           duration(candidates) + duration(select) + duration(chunked) + extra(chunk_merge) +
           extra(ids_send) + extra(ids_take) + extra(blocks_send) + duration(share);
  }
};

// Layer `layer` of a step: at a kv source, the compressor writes the rows that the step's rows close (kv[layer]); at an
// index source, the selection of every row (sel[layer]). Nothing at other layers. kv and sel are indexed by layer (null
// where the layer is no source). x bf16 [row_shape(rows)][hidden] and qr bf16 [rows][q_rank]: csa_prep's input and
// output (CsaScratch::qr). The step's compressed rows are written before any row reads them, and a row reads only the
// rows closed at positions <= its own.
CsaIndexEvents csa_index(sycl::queue &q, const CsaShape &s, int layer, int rows, const csa_bf16 *x, const csa_bf16 *qr,
                         const CsaIndexWeights &w, CsaKv *kv, CsaSel *sel, const CsaStep &step, const CsaIndexScratch &sc);

// Commit `rows` linear tokens at `step.pos` into the compressed KV cache of a kv_source layer (used after accepting a
// native speculative tree path whose verify pass skipped compressed KV mutation). Does not run indexing or selection.
CsaIndexEvents csa_index_store(sycl::queue &q, const CsaShape &s, int layer, int rows, const csa_bf16 *x,
                               const CsaIndexWeights &w, CsaKv *kv, const CsaStep &step, const CsaIndexScratch &sc);

// The exchange of a sharded prefill selection: card c selected the rows [first[c], first[c + 1]) into sel[c], and every
// card needs every row. Cards 0-3 are on one socket and cards 4-7 on the other. A card reads the rows of its own socket
// from the peers' sel, and the rows of the other socket from host memory. Both use its copy engine.
// Per card: csa_index_gather_stage, a host wait for q, a barrier of all cards, csa_index_gather.
// An owner must not write its rows again before its socket's cards have read them. A cross-card sum between the gather
// and that write is enough, because q's work after the gather waits for the copies.
// The first copy from a peer's buffer maps it and can block until the owner's queue is idle. Run one exchange for each
// sel at init, card by card, while all queues are idle.
struct CsaIndexGather {
  int card = 0, cards = 0;         // at most 8 cards
  std::array<int, 9> first{};      // [cards + 1] the shards' row bounds, ascending
  std::array<CsaSel, 8> sel{};     // [cards] every card's selection
  CsaSel host;                     // the same arrays in pinned host memory (more than 4 cards)
  int top_k = 0, cand_blocks = 0;  // CsaShape's. cand_blocks 0: no candidate source, ids and n only
};
void csa_index_gather_stage(sycl::queue &q, const CsaIndexGather &g);
sycl::event csa_index_gather(sycl::queue &q, const CsaIndexGather &g);

}  // namespace xenithium::kernels
