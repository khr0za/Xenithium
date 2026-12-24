// Changed by khr0za.
// Xenithium · qwen38 runtime VRAM: the bytes of every buffer the model's load allocates beside its weights, the KV
// pages and the hot experts, from the config, the options and the card count alone (no device, no weights).
//
// Each group of buffers has one size function returning a struct of named byte counts. The allocating code (Model's
// constructor, load_mtp, Head) allocates from that struct's fields and the memory plan (model_vram, cold_vram in
// model.hpp) sums the same fields, so the plan and the load cannot drift apart. A field of 0 is a buffer the options
// leave out. Fields are per card; counts of how many such buffers a card holds are named in each struct.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/embed/ple.hpp"
#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/pair_rows.hpp"

namespace xenithium::arch::qwen38 {

struct ModelOptions;

// A dense matrix holds whole 16-row tiles (kernels::DenseWeights::ok): the dense store pads its rows to them, so a
// matrix's n is its rows padded (the weight sets check it at load).
inline constexpr int kDenseRowTile = 16;
[[nodiscard]] constexpr int dense_rows_padded(int rows) { return (rows + kDenseRowTile - 1) / kDenseRowTile * kDenseRowTile; }

// The least bytes of an allocation. kBufFloorBytes: the step and prompt buffers (a buffer an option sizes to 0 still
// gets an address the kernels may be handed). kPageFloorBytes: the head's buffers and the side buffers (the drafter's
// prompt rows, the snapshot stage, the cold-expert tables, the owner copy lines). Every allocation with a floor and
// the plan's sums go through floored().
inline constexpr size_t kBufFloorBytes = 64;
inline constexpr size_t kPageFloorBytes = 4096;
[[nodiscard]] constexpr size_t floored(size_t bytes, size_t floor) { return std::max(bytes, floor); }

// The step's segment records on the card (Model::Card::seg, the host's seg_words_).
inline constexpr size_t kStepSegBytes = static_cast<size_t>(kernels::kMaxSegs) * kernels::kSegRec * sizeof(int32_t);
// The QSA decode's chunked select: candidate chunks per row (QsaScratch::cand_key [rows][16][512]).
inline constexpr int kQsaSelectChunks = 16;
// The prompt-call graphs' split flag sets: one aligned slice each (Model::Card::Pf::flag_lines).
inline constexpr size_t kPfFlagSetStride = 4096;
// A prompt call runs in slices of this many rows (a segment record each); a chunk buffer holds one more slice of
// padding (a short last slice's kernels read and write past the chunk's rows).
inline constexpr int kPfSliceRows = 4;
// The MTP checkpoint's int2 draft head: one scale per (row, group of this many k) (kernels::quantize_i2_groups).
inline constexpr int kDraftHeadScaleGroup = 128;
// The decode MoE CPU path's state words per card (kernels::moe_cpu_state_init).
inline constexpr size_t kMoeCpuStateBytes = 4096;

// ---- the sizes a load derives ----------------------------------------------------------------------------------

// Rows a sequence's verify segment may carry: kGdnRows, or kGdnMaxRows with the DFlash drafter (its 7 drafts' verify:
// the GDN pending logs hold 8 rows).
[[nodiscard]] int seg_rows_max_of(const ModelOptions &opt);
// Rows of a prompt chunk buffer: the chunk and a short last slice's 4-row padding (its 4-row kernels write past the
// chunk's rows into finite padding).
[[nodiscard]] int prefill_buffer_rows(const ModelOptions &opt);
// The YaRN tiers below the context's own (ModelOptions::yarn_tiers): their positions, ascending (the trained positions
// doubled until the context); empty = one factor for every request.
[[nodiscard]] std::vector<int64_t> yarn_tier_limits(const Config &cfg, const ModelOptions &opt);
// The rope table's rows: one per position of the context, and of every lower tier.
[[nodiscard]] int64_t rope_table_rows(const Config &cfg, const ModelOptions &opt);
// The MoE shape a load runs (MoeSet's, with the options' numerics, the step's rows and, under moe_tp, the options'
// expert spans: ModelDims::moe and every size function's shape carry the load's own table).
[[nodiscard]] kernels::MoeShape model_moe_shape(const Config &cfg, const ModelOptions &opt, int cards);
// This card count runs prompt calls by owner rows (Model::pf_owner_cards): four cards, or two with
// ModelOptions::prefill_owner_rows_tp2.
[[nodiscard]] bool prefill_owner_rows(const ModelOptions &opt, int cards);
// This load takes prefix-cache snapshots from inside a prompt call (ModelOptions::snap_inside): its lanes and the
// recurrence's scan reach the position.
[[nodiscard]] bool snap_inside_on(const ModelOptions &opt, int cards);
// The GDN in_proj_qkv matrices load as int8 under these options (no bf16_tensors, gdn_w4 or w4_tensors override
// reaches them: dense_plan_of).
[[nodiscard]] bool gdn_qkvz_int8(const Config &cfg, const ModelOptions &opt);
// The GDN layers' attention input by owner (Model::pf_gdn_owner_init): rows by owner, expert TP, W8A8 per row and an
// int8 qkvz (an int4 or bf16 qkvz reads bf16 x).
[[nodiscard]] bool pf_gdn_owner_on(const Config &cfg, const ModelOptions &opt, int cards);

// Every derived size the buffers below take, for one load. Shapes are card 0's (card_of sets another card).
struct ModelDims {
  int cards{};
  size_t slots{};
  int64_t capacity{};     // tokens per slot (slot_capacity)
  int step_rows{};        // the widest step (step_capacity)
  int buf_rows{};         // rows of a decode buffer (step_buffer_rows)
  int seg_rows_max{};     // rows of a sequence's verify segment (seg_rows_max_of)
  int prefill_rows{};     // rows of a prompt chunk buffer (prefill_buffer_rows)
  int gdn_layers{}, qsa_layers{};
  int64_t rope_rows{};    // rope_table_rows
  kernels::HcShape hc{};
  int lora_ld{};          // a mixer's down output row (Head::lora_ld_of)
  int vocab_per_card{};   // Head::vocab_per_card_of
  kernels::MoeShape moe{};
  int router_n{};         // the router's rows (moe_router_n)
  kernels::GdnShape gdn{};
  int gdn_qkvz_n{};       // in_proj_qkv | z rows on a card (gdn_qkvz_n)
  kernels::QsaShape qsa{};
  kernels::PleShape ple{};
  int ple_kv_n{};         // key_proj | value_proj rows (ple_kv_n)
  int expert_table_entries{};  // the blob table's entries per layer (MoeShape::per_card)
  // Two cards: how a prompt call's rows divide between them (kernels::PairSplit::rows); it sizes each card's split
  // buffers. The halves unless a load passes its fabric's (Fabric::pair_rows): a plan made without the cards books the
  // halves, and unlike cards then move a share of the split buffers from the smaller card to the larger.
  rt::PairRows pair_rows{};
};
[[nodiscard]] ModelDims model_dims(const Config &cfg, const ModelOptions &opt, int cards, const rt::PairRows &pair_rows = {});

// ---- one card's buffers ------------------------------------------------------------------------------------------
// Fields named *_inbox / *_flags are mailboxes (Fabric::alloc_mailbox: their bytes as they are); the others are
// allocated floored to kBufFloorBytes unless the struct says otherwise.

// The decode step's buffers (buf_rows rows) and the slots' states (Model's constructor).
struct DecodeBytes {
  static constexpr int kActBuffers = 4;   // xa, ya, xm, ym
  static constexpr int kWireErrors = 2;   // the pair and MoE wires' error words
  static constexpr int kParities = 2;     // a GDN layer's windows and pending logs per parity
  static constexpr int kVMeanBuffers = 2;  // qsa_v_mean: the means and the calibration's sums
  size_t act{}, seg{}, lp{}, wire_error{};
  size_t pair_inbox{}, moe_inbox{};
  size_t moe_logits{}, moe_route{}, moe_h{}, moe_partial{}, moe_xr{};
  size_t moe_xq{}, moe_xs{}, moe_hq{}, moe_hs{};  // the W4A8 decode's activations (0: W4A16)
  size_t hits{};  // card 0's decode reads per (layer, expert): reads_counted (the ranking or a serving feature)
  size_t gdn_core{}, gdn_partial{}, gdn_y{};
  size_t gdn_tree_S{}, qsa_tkc{};  // DFlash trees: the tree verifies' GDN states, per QSA layer the rows' keys
  size_t qsa_y{}, qsa_yi{}, qsa_q{}, qsa_iq{}, qsa_nblk{}, qsa_cand_key{}, qsa_cand_id{}, qsa_cand_n{}, qsa_sel{}, qsa_sel_n{};
  size_t qsa_part{}, qsa_attn{}, qsa_partial{};
  // the KV split by tokens (0: off): the pair's merge states and its mailbox, a region of kv_pair_region_words per
  // QSA layer and one for the MTP layer
  size_t kv_pair_region_words{};
  int kv_pair_regions{};
  size_t qsa_pend{}, qsa_pair_inbox{};
  // int8-v4 V centring (ModelOptions::kv_v_mean; 0: off): the QSA layers' V means and the calibration's sums, each
  // [qsa layers][hkv][256] fp32 (kernels::QsaWeights::v_mean, QsaRowsScratch::v_sum)
  size_t qsa_v_mean{};
  size_t ple_emb{}, ple_kv{}, ple_gated{};
  size_t expert_table{};  // expert_table_bytes
  // the slots' states (state_bytes); the GDN's per slot in elements, as kernels::GdnState carries them
  size_t rope{};
  size_t gdn_slot_S{}, gdn_slot_win{}, gdn_slot_y{}, gdn_slot_ab{};
  size_t gdn_S{}, gdn_win{}, gdn_log_y{}, gdn_log_ab{};  // per linear layer; win, y, ab per parity
  size_t kv_table{};
  size_t qsa_ring_slot{}, qsa_ring{};  // per QSA layer: one slot's raw indexer keys, every slot's
  size_t qsa_score{};                  // the indexer's score grid (scales with the capacity)
  size_t ple_slot_elems{}, ple_ring{};
  int gdn_layers{}, qsa_layers{};
  [[nodiscard]] size_t state_bytes() const;
  [[nodiscard]] size_t scratch_bytes() const;
  // One slot's state outside its KV pages, the target's part of a prefix-cache snapshot (Model::snap_pieces: every GDN
  // layer's S and windows, every QSA ring, the PLE ring).
  [[nodiscard]] size_t snapshot_bytes() const;
  // A snapshot from inside a prompt call (Model::snap_take): per GDN layer S and one window, then the PLE ring.
  static constexpr size_t kCaptureAlign = 64;
  [[nodiscard]] size_t capture_layer_bytes() const;
  [[nodiscard]] size_t capture_bytes() const;
};
[[nodiscard]] DecodeBytes decode_bytes(const Config &cfg, const ModelOptions &opt, const ModelDims &d, int card);
// The routed experts' blob table on a card ([layer][per card] pointers; allocated as it is once the experts load).
[[nodiscard]] size_t expert_table_bytes(const Config &cfg, const ModelDims &d);

// The prompt chunk's buffers (prefill_rows rows) and the split sums' lanes (Model's constructor).
struct PrefillBytes {
  static constexpr int kStateBuffers = 2;   // res and lora, double-buffered
  static constexpr int kActBuffers = 4;     // xa, ya, xm, ym
  static constexpr int kMoeRowLists = 3;    // the MoE's ids, topw and slot
  static constexpr int kGdnQk = 2;          // the GDN's qn and kn
  static constexpr int kScanWk = 4;         // the scan's wk, qg, kt and kt_lo
  static constexpr int kGdnOut = 2;         // the GDN's o and y
  int rows{};
  size_t res{}, lora{}, act{}, ids{}, calib_tmp{}, words{}, lane_words{};
  size_t hc_xn{}, hc_s{}, hc_gate{}, hc_part{};
  size_t a8_q{}, a8_s{};  // ModelOptions::prefill_dense_a8 (0: off)
  // the many-row MoE (expert TP; 0: EP)
  size_t moe_logits{}, moe_ids{}, moe_sg{}, moe_row{}, moe_seg{}, moe_seg_n{}, moe_blk{}, moe_blk_n{};
  size_t moe_h{}, moe_y{}, moe_sgu{}, moe_sh{}, moe_sy{}, moe_xr{}, moe_part{};
  size_t moe_xq{}, moe_xs{}, moe_hq{}, moe_hs{};  // ModelOptions::prefill_moe_a8 (0: W4A16)
  int lp_rows{};  // the many-row head's rows per group (0: none)
  size_t lp_tgt{}, lp_xt{}, lp_rec{};
  size_t moe_inbox{};
  size_t gdn_yq{}, gdn_ab{}, gdn_cv{}, gdn_qk{}, gdn_gate{}, gdn_lgate{};
  size_t scan_wk{}, scan_mt{}, scan_uv{}, scan_gc{};
  size_t gdn_o{}, gdn_partial{};
  size_t pair_inbox{};
  // the split sums (more than one card; 0: one card): per lane its recv, flag lines and bf16 stage (lane 0 = pf.split),
  // the sums' sequence table, the prompt-call graphs' flag sets; four cards: per lane the QSA selection's flag lines
  int lanes{};
  size_t split_recv{}, split_flags{}, split_stage{}, split_seq_tab{}, graph_flag_sets{};
  int sel_lanes{};
  size_t sel_flags{};
  size_t qsa_y{}, qsa_yi{}, qsa_attn{}, qsa_partial{}, qsa_q{}, qsa_iq{}, qsa_nblk{}, qsa_sel{}, qsa_sel_n{};
  size_t qsa_score{};  // the batch's score grid (scales with the capacity: state_bytes)
  int qsa_part_rows{};  // the prefill attention's batch rows
  size_t qsa_part{}, qsa_xmx_qcodes{};
  int qsa_pair_rows{};  // the KV split by tokens (0: off)
  size_t qsa_pend{}, qsa_pair_inbox{};
  size_t ple_emb{}, ple_kv{}, ple_gated{}, ple_x{};
  [[nodiscard]] size_t state_bytes() const;
  [[nodiscard]] size_t scratch_bytes() const;
};
[[nodiscard]] PrefillBytes prefill_bytes(const Config &cfg, const ModelOptions &opt, const ModelDims &d, int card);

// A decode step's rows by owner (four cards, Model::dec_owner_init): the owner sums' and shares' mailboxes, the copy
// path's flag and count lines per use (floored to kPageFloorBytes), the sums' receive buffers and the MoE's row sums.
struct DecOwnerBytes {
  static constexpr int kSums = 2;          // the attention and MoE owner sums
  static constexpr int kHiddenShares = 4;  // xa, xm, out, feat
  static constexpr int kCopyShares = 5;    // the shares with a copy path: xa, xm, out, res, feat
  size_t sum_inbox{}, hidden_share_inbox{}, res_share_inbox{}, sel_share_inbox{};
  size_t copy_flags{}, copy_count{};  // per copy use (kCopyShares + kSums)
  size_t sum_recv{};                  // per owner sum
  size_t moe_acc{};
  [[nodiscard]] size_t card_bytes() const;
};
[[nodiscard]] DecOwnerBytes dec_owner_bytes(const ModelDims &d);

// The GDN layers' attention input by owner (pf_gdn_owner_on; allocated as they are, no floor).
struct GdnOwnerBytes {
  static constexpr int kAbMatrices = 2;  // in_proj_a and in_proj_b
  size_t x_q{}, x_s{}, x_ab{};
  size_t ab_weights{};  // per linear layer: every card's a | b
  int layers{};
  [[nodiscard]] size_t card_bytes() const;
};
[[nodiscard]] GdnOwnerBytes gdn_owner_bytes(const ModelDims &d);

// The DFlash drafter's prompt context pass on a card: its fp32 rows of a chunk, hidden wide (part) and k | v wide
// (ykv: 2 x the drafter's kv heads per card x its head dim). Each allocated floored to kPageFloorBytes.
struct DFlashRowBytes {
  size_t part{}, ykv{};
};
[[nodiscard]] DFlashRowBytes dflash_row_bytes(const Config &cfg, const ModelOptions &opt, int cards, int kv_heads, int head_dim);
// The prefix cache's fork page pairs on a card (ModelOptions::snap_gib), floored to kPageFloorBytes.
[[nodiscard]] size_t fork_pages_bytes(const ModelDims &d);

// What the load sets aside out of the hot experts once some stay cold (Model's constructor, after the KV pool), per
// card: the prompt reads' cold-expert stage (blobs + its blob table and staged list), the live exchange's spare blobs,
// the layer-ahead fetch's buffers (fetch_bufs x fetch_blobs blobs + a blob table and cold flags each); and the cold
// flags and the CPU path's state. Tables floored to kPageFloorBytes (the stage's to kBufFloorBytes). The blob counts
// and the tables are every card's alike; a blob's bytes are the card's own.
struct ColdBytes {
  std::vector<size_t> blob{};  // [card]: one expert blob on the card (expert_card_strides: its span's blob)
  int stage_blobs{}, spare_blobs{}, fetch_blobs{};  // 0: off
  int fetch_bufs{};                                  // pf_fetch_bufs_of(cards)
  size_t stage_table{}, stage_list{};
  size_t fetch_table{}, fetch_flags{};  // per fetch buffer
  size_t cold_flags{};                  // when cold_flags_on
  size_t cpu_state{};                   // ModelOptions::moe_cpu not off (its other checks may still refuse it)
  [[nodiscard]] int64_t blobs() const;
};
[[nodiscard]] ColdBytes cold_bytes(const Config &cfg, const ModelOptions &opt, int cards);
// ModelOptions::prefill_fetch as the load takes it: a count as given; auto (-1) on one card with expert TP and no MoE CPU
// path: what covers a layer's cold experts beside the cold-expert stage (cold_total over every layer of the card), see
// kPfFetchAutoMargin; else 0.
[[nodiscard]] int prefill_fetch_blobs(const Config &cfg, const ModelOptions &opt, int cards, int64_t cold_total);
// The cards hold cold flags (Card::cold): for the prompt stage, the fetch or the CPU path.
[[nodiscard]] bool cold_flags_on(const ModelOptions &opt, bool staged, bool fetched);

// The MTP drafter's per-pass buffers and its KV ring (Model::load_mtp; Model::mtp_pass_bytes sizes them), floored to
// kBufFloorBytes but the blob table.
struct MtpPassBytes {
  static constexpr int kStateBuffers = 2;  // res and lora, double-buffered
  size_t res{}, lora{}, e{}, en{}, hn{}, fe_y{}, fh_y{}, out{}, ids{}, gh{}, gid{}, tok{}, logits{}, seg{}, noise{}, route{};
  size_t ring{};  // every slot's raw indexer keys (state)
  size_t tab{};   // its routed experts' blob table
  [[nodiscard]] size_t state_bytes() const;
  [[nodiscard]] size_t scratch_bytes() const;
};

// The int2 draft head of an MTP checkpoint that has one (`mtp.draft_head.codes`; load_mtp): a weight, one card's
// vocabulary slice: the packed codes and the scales.
struct MtpDraftHeadBytes {
  size_t codes{}, scales{};
};
[[nodiscard]] MtpDraftHeadBytes mtp_draft_head_bytes(const Config &cfg, int cards);

}  // namespace xenithium::arch::qwen38
