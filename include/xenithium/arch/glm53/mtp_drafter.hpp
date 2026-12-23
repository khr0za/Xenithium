// Xenithium · glm53 MTP drafter: block 45 of GLM-5.3-Flash (the GGUF's MTP block) as a draft source.
//
// Block 45 is one transformer block with ONE residual stream (no mHC tensors): MLA + DSA indexer attention, a MoE FFN
// (288 routed experts, 1 shared), and the nextn tensors. One draft pass at position p takes the trunk's hidden h_p (after
// output_norm: the lm_head's input) and the token t_{p+1} (bf16 = round to nearest even on the cards; the host reference
// below is plain fp32):
//   e   = rmsnorm(embed[t]) x nextn.enorm        h' = rmsnorm(h) x nextn.hnorm          (eps = the trunk's rms_eps)
//         (at position 0 the embedding is zero: e = 0)
//   x0  = [e | h'] . eh_proj^T                   (eh_proj [hidden][2 hidden]: columns e first, then h)
//   x1  = x0 + MLA(rmsnorm(x0) x attn_norm)      (kernels/attention/mla.hpp, the drafter's own cache)
//   x2  = x1 + MoE(rmsnorm(x1) x ffn_norm)       (kernels/moe/moe.hpp, the trunk's route: sigmoid_norm, clamped SwiGLU)
//   hn  = rmsnorm(x2) x nextn.shared_head_norm   draft = argmax(lm_head . hn)           (lm_head = the trunk's output.weight)
// A chain's next pass takes hn as its hidden and the draft as its token, at position p + 1.
// These rules (e | h order, the normed hiddens in and out, the zero embedding at position 0) are those of vLLM's
// glm4_moe_mtp.py (Glm4MoeMultiTokenPredictorLayer.forward, read 2026-12-09). Not compared with a reference run yet.
//
// The sidecar (tools/glm53_mtp_pack: blueshift-glm53-mtp-pack), a folder beside the trunk's model folder:
//   mtp-00.safetensors        every non-expert tensor of block 45 under its GGUF name (matrices BF16, vectors F32)
//   native/mtp-experts.xiq    the routed experts as XIQ super-blocks: [gate][up][down], each expert-major as in a GGUF
//   native/XIQ.json           the expert manifest (spec 5.2, one layer: first_layer 45), read by common::IqExpertStore
// The GGUF stores block 45's routed experts as Q2_K / Q2_K / Q3_K (UD-IQ2_XXS) or Q3_K / Q3_K / Q4_K (UD-IQ4_XS): the
// engine has no kernel for those. The packer stores them again in types that have ESIMD kernels (--format, kMtpFormats):
//   iq4 (default)  gate and up IQ4_XS (lossy), down Q6_K (bit-exact from Q3_K, near-exact from Q4_K)
//   iq3            gate and up IQ3_S, down IQ4_XS        iq2   gate and up IQ2_XXS, down IQ3_XXS
// The drafter takes the types from the manifest: the three formats load with no option.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/kernels/attention/mla_ref.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/model/gguf.hpp"

namespace xenithium {
class Fabric;
namespace load {
class DenseStore;
}
}  // namespace xenithium

namespace xenithium::arch::glm53 {

inline constexpr int kMtpLayer = 45;
inline constexpr int kMtpStepRows = 8;  // the most rows of one draft_rows / draft_rows_head call
inline constexpr int kMtpSegRows = 4;   // the most rows of one sequence in a draft_segs call (a verify segment: kSpecRowsMax)
inline constexpr const char *kMtpDenseFile = "mtp-00.safetensors";
inline constexpr const char *kMtpExpertFile = "native/mtp-experts.xiq";
// The sidecar formats: the types of gate / up and of down.
struct MtpFormat {
  const char *name;
  kernels::IqType gu, dn;
};
inline constexpr MtpFormat kMtpFormats[3] = {{"iq4", kernels::IqType::iq4_xs, kernels::IqType::q6_k},
                                             {"iq3", kernels::IqType::iq3_s, kernels::IqType::iq4_xs},
                                             {"iq2", kernels::IqType::iq2_xxs, kernels::IqType::iq3_xxs}};

// ---- repack (host; src/arch/glm53/mtp_host.cpp) --------------------------------------------------------------------------

// Error of a repack against the source's fp32 values (llama.cpp's dequantize_row_*), summed over the calls.
struct MtpRepackStats {
  double err2 = 0, val2 = 0;  // sums of (repacked - source)^2 and source^2
  double max_abs = 0;         // largest |repacked - source|
  double max_val = 0;         // largest |source|
  int64_t n = 0, bad = 0;     // weights; repacked values that are not finite
  double rel_rms() const { return val2 > 0 ? std::sqrt(err2 / val2) : 0; }
  void add(const MtpRepackStats &o) {
    err2 += o.err2, val2 += o.val2, n += o.n, bad += o.bad;
    if (o.max_abs > max_abs) max_abs = o.max_abs;
    if (o.max_val > max_val) max_val = o.max_val;
  }
};

// One super-block of 256 fp32 weights to a Q6_K block (210 bytes). d_hint: fp16 bits of a block scale to try first (0 =
// none): when every weight is d_hint x (int8 scale) x (code in -32..31) in fp32, the block is bit-exact (a Q3_K source
// with its own d). Else: d = the largest sub-block step / 127, each sub-block's scale by least squared error.
void mtp_q6k_encode(const float *v, uint16_t d_hint, uint8_t *out);
// One super-block of 256 fp32 weights to an IQ4_XS block (136 bytes): per 32 weights the scale (both signs) and the
// codes of least squared error, then the 6-bit scales against one block scale.
void mtp_iq4xs_encode(const float *v, uint8_t *out);
// One super-block of 256 fp32 weights to an IQ3_S (110 bytes), IQ3_XXS (98 bytes) or IQ2_XXS (66 bytes) block. Per 32
// weights: the real scale, then the 4-bit scale code, of least squared error with every group of 4 (IQ2_XXS: 8) weights
// on its nearest grid entry (all 512 / 256 / 256 entries compared); the block scale puts the largest real scale at
// code 15. IQ3_XXS and IQ2_XXS store 7 sign bits per 8 weights (even parity): an odd sign byte flips the weight of
// smallest magnitude.
void mtp_iq3s_encode(const float *v, uint8_t *out);
void mtp_iq3xxs_encode(const float *v, uint8_t *out);
void mtp_iq2xxs_encode(const float *v, uint8_t *out);
// One super-block to the sidecar type dst (iq4_xs, q6_k with no d_hint, iq3_s, iq3_xxs, iq2_xxs).
void mtp_encode_block(kernels::IqType dst, const float *v, uint8_t *out);
// The name of a sidecar type in XIQ.json ("gu" / "dn", as common::IqExpertStore reads them).
const char *mtp_type_name(kernels::IqType t);
// A row of n weights (n % 256 == 0) of GGUF type src (q2_k, q3_k, q4_k) to the XIQ type dst (a sidecar type): `out` gets
// n / 256 x iq_block_bytes(dst) bytes. st (may be null) adds the row's error.
void mtp_repack_row(model::GgmlType src, const uint8_t *row, int n, kernels::IqType dst, uint8_t *out, MtpRepackStats *st = nullptr);

// ---- host reference of one draft pass (plain fp32, double sums; src/arch/glm53/mtp_host.cpp) --------------------------------
// Weights as fp32 in the safetensors order ([out][in]); the routed experts as XIQ super-blocks.
struct MtpRefWeights {
  int hidden = 0, experts = 0, topk = 0, inter = 0, shared_inter = 0;
  float eps = 1e-5f, route_scale = 1, route_floor = 0, act_clamp = 0;  // act_clamp 0 = no clamp
  const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;  // [hidden] nextn.enorm, .hnorm, .shared_head_norm
  const float *eh_proj = nullptr;                                        // [hidden][2 hidden]
  const float *attn_norm = nullptr, *ffn_norm = nullptr;                 // [hidden]
  kernels::MlaRefWeights mla;
  const float *router = nullptr;      // [experts][hidden] ffn_gate_inp
  const float *route_bias = nullptr;  // [experts] exp_probs_b
  const float *sh_gate = nullptr, *sh_up = nullptr;  // [shared_inter][hidden]
  const float *sh_down = nullptr;                    // [hidden][shared_inter]
  kernels::IqType gu = kernels::IqType::none, dn = kernels::IqType::none;
  const uint8_t *gate = nullptr, *up = nullptr;  // [experts][inter] rows of hidden / 256 super-blocks
  const uint8_t *down = nullptr;                 // [experts][hidden] rows of inter / 256 super-blocks
};

struct MtpRefState {
  kernels::MlaRefState mla;
  int position() const { return mla.n; }
};

// One pass at position st.position(): embed = the token's embedding row [hidden] (the caller gives zeros at position 0),
// hidden [hidden]. x_out [hidden] = x2; head_in [hidden] = rmsnorm(x2) x shared_head_norm (the lm_head's input and a
// chain's next hidden).
void mtp_ref_step(const MtpRefWeights &w, const float *embed, const float *hidden, MtpRefState &st, float *x_out, float *head_in);
// Keeps positions [0, pos): the next pass runs at `pos`. pos <= st.position().
void mtp_ref_rollback(MtpRefState &st, int pos);

// ---- the drafter on the cards (src/arch/glm53/mtp_drafter.cpp) -----------------------------------------------------------
class Head;  // src/arch/glm53/head.hpp

struct MtpDrafterOptions {
  int context = 8192;  // positions of the drafter's MLA cache (rounded up to 64)
  int threads = 8;     // loader threads
  int states = 1;      // sequences the drafter holds: each its own MLA cache, ring, position and kept row
};

// One sequence's rows of a GlmMtpDrafter::draft_segs call.
struct MtpSeg {
  int state = 0;       // the sequence
  int64_t pos = 0;     // the position of its first row (<= the state's position: the rows from there go, as rollback)
  int rows = 1;        // 1..kMtpSegRows consecutive positions
  int head_row = -1;   // the row of the trunk head's `out` that holds the first row's hidden; -1 = the state's kept row (rows 1)
  const int32_t *tok = nullptr;  // [rows]: the token after each row
  bool draft = false;  // drafts after its last row
};

// What a prefix-cache snapshot holds of a state beside the bytes of GlmMtpDrafter::snap_copy.
struct MtpCursor {
  int64_t pos = 0;
  int64_t ring_pos[16] = {};
};

// ---- a draft_segs call's graph: the host side (the launches: mtp_drafter.cpp) ------------------------------------------

// The MLA bound of a block whose rows end before position `need`, in a graph: a bucket at or above the eager bound
// (`need` rounded up to a page) and on its side of kMlaMaxSel (mla_decode selects only past it). The kernels read the
// true positions on the card: a bucket changes the score grid's size and no result. cap: a multiple of a page.
inline int64_t mtp_bound_bucket(int64_t need, int64_t cap) {
  const int64_t page = kernels::kMlaPage, eager = std::min(cap, (need + page - 1) / page * page);
  if (eager <= kernels::kMlaMaxSel) return std::min(cap, kernels::kMlaMaxSel / page * page);
  return std::min(cap, (need + 65535) / 65536 * 65536);
}

// The key of a draft_segs call's recorded graph: every host value that its launches hold. What else a call changes is
// read again by a replay: the segment records (positions, states), the embeddings and the row map (mtp_seg_map).
struct MtpGraphKey {
  int segs = 0;      // the segments
  int seg_rows = 0;  // the longest segment's rows: the others are padded to it
  int drafting = 0;  // the segments that draft
  int depth = 0;     // the drafts of each (0 with no drafting segment)
  int pair_parity = 0, moe_parity = 0;  // the wires' parities before the first block
  std::vector<int64_t> bounds;          // each block's mtp_bound_bucket: the first pass, then the depth - 1 chain passes
  // The parities after the call: a block's attention uses the pair wire once and its MoE the MoE wire once.
  int end_pair() const { return pair_parity ^ static_cast<int>(bounds.size() & 1); }
  int end_moe() const { return moe_parity ^ static_cast<int>(bounds.size() & 1); }
  bool operator<(const MtpGraphKey &o) const {
    return std::tie(segs, seg_rows, drafting, depth, pair_parity, moe_parity, bounds) <
           std::tie(o.segs, o.seg_rows, o.drafting, o.depth, o.pair_parity, o.moe_parity, o.bounds);
  }
};

// segs, depth: a draft_segs call's (depth >= 0). cap: the drafter's cache positions.
inline MtpGraphKey mtp_graph_key(const std::vector<MtpSeg> &segs, int depth, int pair_parity, int moe_parity, int64_t cap) {
  MtpGraphKey key;
  key.segs = static_cast<int>(segs.size());
  for (const MtpSeg &g : segs) key.seg_rows = std::max(key.seg_rows, g.rows), key.drafting += g.draft && depth > 0;
  key.depth = key.drafting > 0 ? depth : 0;
  key.pair_parity = pair_parity, key.moe_parity = moe_parity;
  int64_t need = 0;
  for (const MtpSeg &g : segs) need = std::max(need, g.pos + key.seg_rows);
  key.bounds.push_back(mtp_bound_bucket(need, cap));
  for (int i = 1; i < key.depth; ++i) {  // chain pass i: one row per drafting segment, i positions after its last row
    need = 0;
    for (const MtpSeg &g : segs)
      if (g.draft) need = std::max(need, g.pos + g.rows + i);
    key.bounds.push_back(mtp_bound_bucket(need, cap));
  }
  return key;
}

// The row map of a draft_segs call (kMtpMapInts ints, copied to every card before the launches):
//   [r], r < segments x seg_rows   the source of the first pass's hidden row r: a row of the head's `out`, or
//                                  -1 - state = that state's kept row. A padding row repeats its segment's last row.
//   [kMtpMapLast + j]              the row of the first pass that is the j-th drafting segment's last row; its normed
//                                  hidden goes to row j of the head's `out`, its pick to entry j of the tokens
inline constexpr int kMtpMapLast = 32, kMtpMapInts = 64;
inline void mtp_seg_map(const std::vector<MtpSeg> &segs, int seg_rows, bool drafts, int32_t *map) {
  int j = 0;
  for (int g = 0; g < static_cast<int>(segs.size()); ++g) {
    const MtpSeg &sg = segs[static_cast<size_t>(g)];
    for (int r = 0; r < seg_rows; ++r) map[g * seg_rows + r] = sg.head_row < 0 ? -1 - sg.state : sg.head_row + std::min(r, sg.rows - 1);
    if (drafts && sg.draft) map[kMtpMapLast + j++] = g * seg_rows + sg.rows - 1;
  }
}

// Block 45 on the trunk's cards (TP2 or TP4, as the trunk): every routed expert in VRAM as a card blob, the dense
// tensors split as the trunk's MLA / MoE layers, its own MLA cache (one sequence) and its own wires. The embedding
// table and the lm_head are the trunk's: a pass writes the head's `out` rows and runs Head::lm_pick, so the trunk's
// tokens of the last step must be read before a draft call.
// MtpDrafterOptions::states sequences, each with its own cache (the trunk's layout: state s owns the pages [s P, s P + P)),
// ring, position and kept row. use(state) names the sequence of the one-sequence calls (reset .. last_hidden); draft_segs
// runs rows of several sequences in one step. With one state every launch is the one-sequence drafter's.
// The cache holds one row per position. A pass at position p reads positions <= p. The caller runs a pass at every
// position of the text in order (a rejected draft's positions again with the real hidden and token, after rollback).
class GlmMtpDrafter {
 public:
  // trunk: the trunk's dense store (token_embd.weight on the host). head: the trunk's head. cfg: the trunk's config.
  // sidecar_dir: the folder blueshift-glm53-mtp-pack wrote. Throws std::runtime_error on a sidecar that does not fit.
  GlmMtpDrafter(Fabric &fab, const load::DenseStore &trunk, Head &head, const Config &cfg, const std::string &sidecar_dir,
                const MtpDrafterOptions &opt = {});
  GlmMtpDrafter(const GlmMtpDrafter &) = delete;
  GlmMtpDrafter &operator=(const GlmMtpDrafter &) = delete;
  ~GlmMtpDrafter();

  int states() const;
  // The sequence of the calls below, up to last_hidden (0 at the start).
  void use(int state);
  // A new sequence: the next pass runs at position 0.
  void reset();
  // The next pass runs at `pos` (0 <= pos <= position()). Always possible when pos % 4 == 0. Inside a pool of 4 positions
  // (mla.hpp: the pool's earlier index rows come from a ring of the last 16 positions written) only while those rows are
  // still in the ring: a chain of up to 12 drafts can always be taken back. Else it throws: go back to pos & ~3 and run
  // the passes of pos & ~3 .. pos - 1 again.
  void rollback(int64_t pos);
  int64_t position() const;

  // One pass at `pos` (= position()): hidden = the trunk's normed hidden of position pos (the lm_head's input, the row
  // of Head::card(c).out), bf16 bits [hidden] on the host; token_id = token pos + 1. Returns the draft of token pos + 2.
  int32_t draft_step(const uint16_t *hidden, int32_t token_id, int64_t pos);
  // A chain of k passes at pos .. pos + k - 1: pass 1 as draft_step, then draft_chain(k - 1).
  // Returns the k drafts. position() = pos + k after it: rollback(pos + 1) before the next real pass.
  std::vector<int32_t> draft_k(const uint16_t *hidden, int32_t token_id, int64_t pos, int k);
  // k more passes after a pass, each from the last pass's normed hidden and draft (no host copy of either: they are
  // read from the trunk head's `out` and tokens on the cards, so no trunk step between the pass and the chain). The
  // passes are queued one behind the other and waited for once.
  // Returns the k drafts. Throws with no pass since the last reset / rollback.
  std::vector<int32_t> draft_chain(int k);
  // `rows` passes of consecutive positions pos .. pos + rows - 1 in one step (rows <= 8), each from its own real hidden
  // (bf16 [rows][hidden]) and token: fills the cache after a verify step. Returns each row's draft.
  std::vector<int32_t> draft_rows(const uint16_t *hidden, const int32_t *token_ids, int64_t pos, int rows);
  // As draft_rows, the hiddens from the cards: rows first_row .. first_row + rows - 1 of the trunk head's `out` (the
  // trunk's last step, before anything else writes the head). No host copy of the hidden. The pass writes its own
  // normed hiddens to rows 0 .. rows - 1 of `out`: a step of more than 8 rows goes in calls of rising first_row.
  // pick false: the pass fills the cache only (no lm_head, no drafts returned, no draft_chain after it).
  std::vector<int32_t> draft_rows_head(int first_row, const int32_t *token_ids, int64_t pos, int rows, bool pick = true);
  // The serving draft in one wait: the pass of draft_rows_head with the lm_head and the pick on its last row alone, then
  // depth - 1 chain passes, each from the pick before it, read on the cards (no host round trip between the passes).
  // Returns the `depth` drafts: the last row's, then the chain's. position() = pos + rows + depth - 1 after it.
  // The picks go to the head's tokens[0 .. depth - 1].
  std::vector<int32_t> draft_head_chain(int first_row, const int32_t *token_ids, int64_t pos, int rows, int depth);
  // The normed hidden of the last pass's last row: bf16 bits [hidden]. Valid until the next step of the trunk's head.
  void last_hidden(uint16_t *dst) const;
  // Rows of several sequences in one step and one wait: segment g = segs[g].rows passes of its sequence at consecutive
  // positions, the hiddens from the head's rows or the state's kept row, read before the step writes the head. Segments
  // of fewer rows than the longest run padding rows (their cache rows are past the sequence's position: written again
  // later). depth > 0: the segments with `draft` get `depth` drafts each: the pick of the last row, then depth - 1 chain
  // passes of one row per drafting sequence. Returns the drafts per segment (none where draft is false). A state's
  // position is the one after its real rows: the chain's rows are past it, no rollback needed. The drafting passes write
  // the head's `out`, logits and tokens rows 0 .. (drafting segments) - 1; with depth 0 the head stays as it is.
  std::vector<std::vector<int32_t>> draft_segs(const std::vector<MtpSeg> &segs, int depth);
  // The row `head_row` of the head's `out` becomes the state's kept row (queued on the cards: read before a later launch
  // writes the head).
  void keep(int state, int head_row);
  // A prefix-cache snapshot of a state: the ring and the kept row (snap_bytes() bytes per card: snap_copy to or from
  // `host`, queued, no wait) and the cursor. fork: state dst gets src's cache pages of positions [0, pos).
  size_t snap_bytes() const;
  void snap_copy(int state, int card, void *host, bool save);
  MtpCursor cursor(int state) const;
  void set_cursor(int state, const MtpCursor &c);
  void fork(int dst, int src, int64_t pos);
  int64_t vram_bytes(int card) const;   // the sidecar's dense tensors + expert blobs + caches on `card`
  int64_t state_bytes(int card) const;  // of them, one state's cache, ring and kept row

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xenithium::arch::glm53
