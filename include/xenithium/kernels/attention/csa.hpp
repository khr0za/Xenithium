// Xenithium · DeepSeek-V4.1 CSA attention on the device: decode / wide verify (rows 1..64 of one or more sequences),
// one card's q heads, optional native 64-bit causal tree bitmask with cross-row KV tile reuse, and BF16/FP8/FP4 KV.
//
// Semantics: csa_ref.hpp (the host reference of llama.cpp's deepseek41 graph). Per row at position p of layer l, with
// bf16() = round to nearest even at the points below (the reference's bf16 option rounds at the same points):
//   [qa | kv] = x . Wa^T                              q_a 1280 | kv 512 (int8, replicated); x bf16 (attn_norm applied)
//   qr        = bf16(rmsnorm(qa) q_norm)              fp32 math, eps CsaShape::eps
//   win row   = bf16(rope_p(rmsnorm(kv) kv_norm))     the key and value of position p (window ring, below)
//   q_h       = bf16(rope_p(qr . Wqb_h^T))            this card's heads h, 512 values each
//   keys      window positions max(0, p - 127) .. p, then (ratio > 0) the latents of the rows CsaSel of topk_src lists
//             for this row (ids[r][0 .. n[r]), rows of the CsaKv of kv_src)
//   o_h       = softmax([q_h . key_t / sqrt(512)]_t, sink_h) . key_t   fp32 (the sink logit is only in the denominator);
//               then the inverse rope_p
//   oa_g      = bf16(bf16(o_g) . Woa_g^T)             group g = heads 8g .. 8g + 7: 4096 -> 1024 (this card's groups)
//   out       = oa . Wob^T (this card's k slice) -> fp32 partial -> two-card sum (wire.hpp), bf16 on both cards
// rope_p rotates the adjacent pairs of dims 448 .. 511 by the cos | sin row p of the layer's table (csa_rope_table:
// rope_plain at ratio 0, rope_comp else); the inverse rotation is the transpose.
//
// TP2: card c owns q heads 32c .. 32c + 31 (its rows of attn_q_b, its sinks), groups 4c .. 4c + 3 of
// attn_output_a and columns 4096c .. 4096c + 4095 of attn_output_b. Wa, the window, the compressor, the indexer and every
// state are on both cards, with the same bits.
//
// One layer, three calls in this order (the arch makes them; no call waits on the host):
//   1. csa_prep    Wa GEMM; qr -> CsaScratch::qr; the window row of each step row
//   2. csa_index   (csa_index.hpp) kv source: the compressor's closed rows -> CsaKv. Index source: the scores and
//                  the selection -> CsaSel (reads x and CsaScratch::qr). Other layers: nothing
//   3. csa_decode  Wqb GEMM, attention, Woa, Wob, pair sum -> out
//
// States (device, on every card). A row reads only positions <= its own, all written before it reads them.
//   CsaWin  each layer: per slot a ring of kCsaRing window rows by position % kCsaRing. A step of up to 32 rows writes its
//           rows in csa_prep while its rows read positions down to p0 - 127: 160 >= 128 + 32 keeps them apart.
//   CsaKv   each kv source layer: pages of 64 compressed rows named by a per-slot page table (logical page -> physical
//           page), as QSA / MLA. Row i of slot s: page pages[s * slot_pages + i / 64], row i % 64. Row i stands for
//           positions i ratio .. i ratio + ratio - 1. One page id names the latents [64][512] and index keys [64][128].
//           The open block of a ratio-2 compressor: open[slot][(p / 2) % 32] = values | gate logits of even position p.
//   CsaSel  each index source layer: the selection of the current step's rows, written at that layer and read at every
//           layer whose topk_src it is, in the same step. ids ascending; all visible rows 0 .. nv - 1 when
//           nv = (p + 1) / ratio <= top_k. The candidate source also keeps its blocks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

using csa_bf16 = sycl::ext::oneapi::bfloat16;

// Storage format of CSA KV cache latents (CsaKv) and window rows (CsaWin).
// bf16: 1024 B/row (default, exact parity).
// fp8:  OCP E4M3FN codes (512 B/row) + 16 bf16 scales (one per 32 dims, 32 B/row) = 544 B/row (~1.88x smaller).
// fp4:  E2M1 packed nibbles (256 B/row) + 16 bf16 scales (one per 32 dims, 32 B/row) = 288 B/row (~3.56x smaller).
enum class CsaKvFmt : uint8_t { bf16 = 0, fp8 = 1, fp4 = 2 };

inline constexpr int kCsaRing = kCsaWin + kStepRows32;    // window rows per slot and layer for R <= 32 (160)
inline constexpr int kCsaRing64 = kCsaWin + kStepRows64;  // window rows per slot and layer for R <= 64 (192)
inline constexpr int kCsaMaxRows = kStepRows64;           // maximum rows per CSA decode/verify step (64)
inline constexpr int kCsaPage = 64;                       // compressed rows per cache page
inline constexpr int kCsaOpen = 32;                       // open-block entries per slot (ratio 2): [32][2][512] fp32
inline constexpr int kCsaTile = 64;                       // attention keys per work-group
inline constexpr int kCsaMaxKeys = kCsaWin + 512;         // linear keys of one row at most (window + top_k)
inline constexpr int kCsaMaxTiles = (kCsaMaxKeys + kStepRows64 + kCsaTile - 1) / kCsaTile;  // 11 (history + tree + top_k)
inline constexpr int kCsaQuantGroup = 32;                 // dims per FP8/FP4 block scale
inline constexpr int kCsaQuantScales = kCsaLat / kCsaQuantGroup;  // 16 bf16 scales per 512-dim latent row

inline CsaKvFmt csa_kv_fmt_from_env() {
  const auto v = util::env_text("XEN_CSA_KV_FMT");
  if (!v || v->empty() || *v == "bf16") return CsaKvFmt::bf16;
  if (*v == "fp8") return CsaKvFmt::fp8;
  if (*v == "fp4") return CsaKvFmt::fp4;
  throw std::invalid_argument("XEN_CSA_KV_FMT must be bf16, fp8, or fp4");
}

inline constexpr size_t csa_row_payload_bytes(CsaKvFmt fmt) {
  return fmt == CsaKvFmt::fp4 ? static_cast<size_t>(kCsaLat / 2)
       : fmt == CsaKvFmt::fp8 ? static_cast<size_t>(kCsaLat)
                              : static_cast<size_t>(kCsaLat) * 2;
}
inline constexpr size_t csa_row_scale_elems(CsaKvFmt fmt) {
  return fmt == CsaKvFmt::bf16 ? 0 : static_cast<size_t>(kCsaQuantScales);
}
inline constexpr size_t csa_page_lat_bytes(CsaKvFmt fmt) { return static_cast<size_t>(kCsaPage) * csa_row_payload_bytes(fmt); }
inline constexpr size_t csa_page_scale_elems(CsaKvFmt fmt) { return static_cast<size_t>(kCsaPage) * csa_row_scale_elems(fmt); }
inline constexpr size_t csa_win_bytes(int ring_rows, CsaKvFmt fmt) { return static_cast<size_t>(ring_rows) * csa_row_payload_bytes(fmt); }
inline constexpr size_t csa_win_scale_elems(int ring_rows, CsaKvFmt fmt) { return static_cast<size_t>(ring_rows) * csa_row_scale_elems(fmt); }

// Cross-row KV tile reuse width (4, 8, or 16 rows per WG) for tree / shared-KV attention: fills all 32 Xe cores
// while minimizing KV DRAM reads per verified row.
inline constexpr int csa_tree_row_block(int rows, int hgn, int tiles) {
  if (rows >= 16 && static_cast<long>((rows + 15) / 16) * hgn * tiles >= 32) return 16;
  if (rows >= 8 && static_cast<long>((rows + 7) / 8) * hgn * tiles >= 32) return 8;
  return 4;
}

// The card's part (TP2, above) and the scratch rows (up to kCsaMaxRows = 64).
struct CsaTp {
  int cards = 2, card = 0;
  int rows_cap = kStepRows32;
  int hq(const CsaShape &s) const { return s.heads / cards; }  // this card's q heads
};

struct CsaStep {
  const int32_t *pos = nullptr;       // device word: position of row 0; or segment records (rows.hpp)
  int pos_bound = 0;                  // host bound: every row's position < pos_bound (grid sizes)
  int stride = 0;                     // ints between segment records (kSegRec), 0 = a bare position word
  int seg_rows = 0;                   // rows per segment (0 = one segment)
  const uint64_t *tree_mask = nullptr;  // optional [rows] device causal ancestor bitmask (R <= 64, null = linear fast path)
  const int32_t *tree_pos = nullptr;    // optional [rows] device RoPE/window positions for tree rows (null = p0 + popcount(mask) - 1)
  bool shared_sel = false;            // true: every row in a segment shares sel->ids[r_seg0] / sel->n[r_seg0]
  bool reuse_kv = false;              // true with tree_mask == nullptr: cross-row KV tile reuse with lower-triangular causal mask
};

struct CsaWin {
  csa_bf16 *rows = nullptr;           // [slots][ring_rows][512] when fmt == bf16
  int ring_rows = kCsaRing;           // window ring rows per slot: kCsaRing (160) for R <= 32, kCsaRing64 (192) for R <= 64
  CsaKvFmt fmt = CsaKvFmt::bf16;      // storage format of window rows (bf16 default)
  uint8_t *qdata = nullptr;           // [slots][ring_rows][512 (fp8) or 256 (fp4)] when fmt != bf16
  csa_bf16 *qscale = nullptr;         // [slots][ring_rows][16] bf16 block scales when fmt != bf16
  csa_bf16 *step_rows = nullptr;      // optional [slots][64][512] bf16 tree step-row staging buffer (avoids mutating committed ring)
  uint8_t *step_qdata = nullptr;      // optional [slots][64][512|256] quantized tree step-row staging buffer
  csa_bf16 *step_qscale = nullptr;    // optional [slots][64][16] quantized tree step-row scales
};

struct CsaKv {
  csa_bf16 *lat = nullptr;         // [pages][64][512] roped latents of the compressed rows (key = value, fmt == bf16)
  csa_bf16 *ik = nullptr;          // [pages][64][128] roped index keys (always bf16; csa_index reads them)
  float *open = nullptr;           // [slots][open_rows][2][512] ratio 2: values | gate logits (csa_index)
  const int32_t *pages = nullptr;  // [slots][slot_pages]: logical page -> physical page (device)
  int max_rows = 0;                // compressed rows per slot, a multiple of 64
  int slot_pages = 0;              // page table ints per slot (0: one slot)
  CsaKvFmt fmt = CsaKvFmt::bf16;   // latent storage format (bf16 default)
  uint8_t *lat_q = nullptr;        // [pages][64][512 (fp8) or 256 (fp4)] when fmt != bf16
  csa_bf16 *lat_s = nullptr;       // [pages][64][16] bf16 block scales when fmt != bf16
  int open_rows = kCsaOpen;        // open-block ring entries per slot (default 32)
};

struct CsaSel {
  int32_t *ids = nullptr;      // [rows_cap][top_k] compressed-row ids of kv_src, ascending
  int32_t *n = nullptr;        // [rows_cap] count (every visible row when there are top_k or fewer)
  int32_t *blocks = nullptr;   // [rows_cap][cand_blocks] candidate source only: kept blocks, ascending
  int32_t *nblocks = nullptr;  // [rows_cap]
};

// Dense matrices are packed int8 tiles (pack.hpp, one fp32 scale per row), in the GGUF's [out][in] row order.
struct CsaWeights {
  DenseWeights a;       // [q_a 1280 | kv 512] x hidden (replicated)
  DenseWeights qb;      // [hq x 512] x q_rank: this card's heads of attn_q_b
  DenseWeights oa;      // [hq / 8 x o_rank] x 4096: this card's groups of attn_output_a; rows g o_rank .. = group g,
                        // which reads the 8 x 512 attended values of its own heads
  DenseWeights ob;      // [hidden] x [hq / 8 x o_rank]: this card's k slice of attn_output_b
  const float *q_norm = nullptr, *kv_norm = nullptr;  // [q_rank], [512]
  const float *sinks = nullptr;                       // [heads]: every head's sink logit (the card reads its own)
  const float *rope = nullptr;                        // [rope_positions][32 cos | 32 sin]: this layer's table
  int rope_positions = 0;
};

// Decode scratch for R = rows_cap rows (the GEMM inputs and outputs hold row_shape(rows) rows).
struct CsaScratch {
  float *ya = nullptr;        // [R][q_rank + 512]
  csa_bf16 *qr = nullptr;     // [R][q_rank] (csa_index's indexer reads it)
  float *yq = nullptr;        // [R][hq x 512]
  float *part = nullptr;      // csa_part_floats(s, tp, R): per (row, head group, tile) o[8][512] | max, sum
  csa_bf16 *ol = nullptr;     // [R][hq][512] attended values after the inverse rope
  csa_bf16 *oa = nullptr;     // [R][hq / 8 x o_rank]
  float *partial = nullptr;   // [R][hidden]
  bool defer_sum = false;     // grouped prefill reduces these FP32 rows together and writes out later
};
size_t csa_part_floats(const CsaShape &s, const CsaTp &tp, int rows);
size_t csa_win_elems();       // kCsaRing x 512 per slot
size_t csa_page_lat_elems();  // 64 x 512
size_t csa_page_ik_elems();   // 64 x 128

// The cos | sin rows of positions 0 .. positions - 1 (csa_rope_cs): [positions][64] fp32.
std::vector<float> csa_rope_table(const CsaRope &r, int positions);

struct CsaEvents {
  sycl::event a, prep, qb, attn, merge, oa, ob, reduce;
};

// x bf16 [row_shape(rows)][hidden]. rows 1..tp.rows_cap. Writes sc.qr and the rows' window rows of `layer`.
CsaEvents csa_prep(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int layer, int rows, const csa_bf16 *x, const CsaWeights &w,
                   const CsaWin &win, const CsaStep &step, const CsaScratch &sc);
// After csa_prep and csa_index of this layer in this step. kv: the CsaKv of layers[layer].kv_src, sel: the CsaSel of
// layers[layer].topk_src (both null at ratio 0). out bf16 [rows][hidden], the same bits on both cards. wire: null with
// one card. Each row computes what a step of its own sequence alone computes for it, bit for bit.
CsaEvents csa_decode(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int layer, int rows, const CsaWeights &w, const CsaWin &win,
                     const CsaKv *kv, const CsaSel *sel, const CsaStep &step, const CsaScratch &sc, const PairWire *wire, int wire_parity,
                     csa_bf16 *out);

}  // namespace xenithium::kernels
