// Xenithium · glm53 (GLM-5.3-Flash) whole model on two cards (TP2) or four (TP4: every matrix and expert in quarters,
// the four-card sums of comm/wire.hpp): the load, one sequence's state and one decode step through every layer.
//
// A step carries 1..32 rows of one sequence at consecutive positions pos .. pos + rows - 1 (prompt or decode rows; all
// final, no speculative rows):
//
//   embed                                         ids -> the 4 residual streams (Head)
//   per layer l:
//     mHC pre (hc_attn, attn_norm) -> x           KDA (34 layers) or MLA + DSA (11 layers) on x -> y   two-card sum inside
//     mHC post + pre (hc_ffn, ffn_norm) -> x      dense SwiGLU (layers 0-2) or MoE (3-44) on x -> y    two-card sum inside
//     mHC post (one launch with the next layer's pre)
//   mean of the streams -> output_norm -> lm_head -> greedy pick       (Head)
//
// 91 mailbox exchanges per step (45 attention sums, 45 FFN sums, 1 pick); every wait is bounded.
//
// Placement: the arch's dense plan, the states, the MLA caches and the scratch come first, then the MTP drafter
// (ModelOptions::mtp_dir); the hot experts get the VRAM that is left (ModelOptions::hot_bytes_per_card). Cold experts
// stay in the GGUF page cache (IqExpertStore) and the MoE CPU pool computes every cold expert a row routes to: no kernel
// reads a cold expert.
//
// The MTP drafter (mtp_drafter.hpp). Its cache needs a pass at every position in order, each from the trunk's normed
// hidden of that position (the head's `out` row) and the token after it. A step's last row has that token only when the
// next rows come, so the passes of a step's rows run late: before the sequence's next step, between a prompt group's
// chunks, or in draft() / draft_slots(). mtp_slots.hpp holds the bookkeeping (MtpTrack).
//   one drafter state (one slot, or ModelOptions::mtp_batch_depth 0): the drafter follows the sequence that started last
//     (a step at position 0); a step of one row of each of several sequences ends the drafting until a sequence starts.
//   batched (more slots, mtp_batch_depth != 0): a drafter state, a KDA copy (spec_save) and a kept hidden row per slot.
//     A verify step carries a segment of each decoding sequence (step_segs: its token + its drafts), each slot recovers
//     its own kept rows (spec_recover), and one drafter call drafts for all of them (draft_slots).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/glm53/arch.hpp"
#include "xenithium/arch/glm53/mtp_slots.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::load {
class DenseStore;
}
namespace xenithium::arch::common {
class IqExpertStore;
}

namespace xenithium::arch::glm53 {

class Head;

// The most cards the model runs on (TP4); per-card arrays hold this many entries, only [0, cards()) are used.
inline constexpr int kMaxCards = 8;
// The most sequences the model holds (ModelOptions::slots): each one has its own KDA states and its own part of every
// MLA cache; a decode step carries one row of each sequence that decodes.
inline constexpr int kMaxSlots = 16;
// The most rows of a speculative verify step: the token + 3 drafts. A step of up to 12 rows that starts again at its
// first position keeps the MLA ring's condition (mla.hpp); 4 is what the drafter's depth needs.
inline constexpr int kSpecRowsMax = 4;
static_assert(kMtpSegRows == kSpecRowsMax, "a verify segment's rows are one drafter segment");
// The most drafts per sequence in a verify step of several sequences (batched drafting): 4 sequences x (1 + 2) rows = 12.
inline constexpr int kBatchDepthMax = 2;

// The MoE CPU pool for the cold experts (kernels/moe/moe_cpu.hpp). A cold expert has no copy a card can read, so the
// pool computes all of them: pct must be 100 and min_cold 1.
struct MoeCpuOptions {
  std::string mode = "auto";  // auto, avx512, avx2 (the IQ kernels give the same bits on every path)
  int threads = 8;            // per card, the poller included
  int pct = 100;
  int min_cold = 1;
  int timeout_ms = 100;       // the card's wait bound per MoE layer (in ticks at the lowest GT clock); a timeout stops the model
};

// The prompt group pass (model_group.cpp): the model's defaults, all off. Each XEN_PROMPT_* env value that is set and not
// empty overrides its field (XEN_PROMPT_GROUP=0 turns the group off). The glm53 server sets its own defaults (serve.cpp).
struct PromptGroupOptions {
  int rows = 0;                 // XEN_PROMPT_GROUP: prompt rows per group call; 0 = off (the step path)
  bool stream_experts = false;  // XEN_PROMPT_STREAM_EXPERTS: expert passes (else row passes)
  bool stream_overlap = false;  // XEN_PROMPT_STREAM_OVERLAP: ring copies on the copy engine
  bool stream_xchg = false;     // XEN_PROMPT_STREAM_XCHG: keep the stream path on with the live exchange
  int stream_few = 0;           // XEN_PROMPT_STREAM_FEW: cold experts with fewer pairs go to the CPU pool; 0 = off
};

struct ModelOptions {
  int64_t context = 4096;            // tokens of the sequence (rounded up to 64)
  int step_rows_cap = 32;            // rows a step may carry, 1..32
  int64_t hot_bytes_per_card = -1;   // VRAM for hot expert blobs per card; -1 = the free VRAM after the rest, minus reserve_gib
  double reserve_gib = 3.5;          // VRAM kept free per card (caps hot_bytes_per_card): step graphs, the driver and
                                     // any other user of the card
  std::string rank_file;             // XRC1 route counts [layers][experts] (dense layers: zero rows): the hot set's order
  MoeCpuOptions moe_cpu;
  bool graphs = true;                // record each step shape once, replay it after
  std::string dump_dir;              // per-layer f32 dumps of every step (llama.cpp tensor names); turns graphs off
  int threads = 16;                  // dense load threads and the expert store's readers
  // The live expert exchange (arch/common/exchange.hpp): off unless exchange.on. On: card 0 counts the experts each
  // decode step reads (one row, one row of each of several sequences, or a verify step's shape; the exchange sees each
  // as a 1-row step), and the store keeps ExpertExchange::spares_for(limit) spare blobs out of hot_bytes_per_card.
  common::ExchangeOptions exchange;
  PromptGroupOptions prompt_group;
  int slots = 1;  // sequences (1..kMaxSlots), each with the whole context; more than one: no prompt group (the step path)
  // Speculative verify steps (Model::spec_save): the most rows of one (the token + its drafts), 2..kSpecRowsMax; 0 = off
  // (no snapshot buffers).
  int spec_rows = 0;
  // The prefix cache's snapshot store (Model::snap_save): pinned host memory for the snapshots, GiB; 0 = none.
  double snap_gib = 0;
  // Drafts per sequence while more than one decodes (slots > 1, spec_rows > 1): -1 = up to kBatchDepthMax, the engine
  // picks (StepModel::depth_probe); 1..kBatchDepthMax = that many, fixed; 0 = none (one drafter state, one row of each
  // sequence). Never more than spec_rows - 1.
  int mtp_batch_depth = -1;
  std::string mtp_dir;      // the block-45 sidecar's folder (mtp_drafter.hpp): Model::draft drafts with it; empty = no drafter
  bool test_draft = false;  // test only: Model::draft repeats the token (no block-45 pass)
  bool retain_layer_routes = true;  // retain per-layer picks for route_ids(); the server only needs them for MTP profiling
};

struct ModelLoadStats {
  double dense_s = 0, experts_s = 0, total_s = 0;
  std::array<uint64_t, kMaxCards> dense_bytes{};   // [card] VRAM of the dense store
  std::array<int64_t, kMaxCards> hot_bytes{};      // [card] VRAM of the hot expert blobs
  std::array<int64_t, kMaxCards> mtp_bytes{};      // [card] VRAM of the MTP drafter (no drafter: 0)
  int64_t hot_budget = 0;                  // VRAM per card given to the store: the hot blobs and the exchange's spares
  int64_t hot_experts = 0, cold_experts = 0;  // (slot, expert) pairs; hot on every card or cold on every card
  uint64_t cold_bytes = 0;                 // the cold experts' bytes in the GGUF
  double free_after_dense_gib = 0;         // the tighter card, before the experts
  std::string moe_cpu;                     // "off (why)" or the pool's setup
  std::string prompt_group;                // XEN_PROMPT_GROUP: "off" or the group's size and bytes
  std::string exchange = "off";            // the expert exchange's setup line
};

// Wall-clock pieces of the last step (host side), ms.
struct StepTimes {
  double submit = 0;      // host submission of every launch
  double wait = 0;        // waiting for both cards after the submission
  double record = 0;      // recording + finalizing a new step graph (first use of a shape)
  bool replayed = false;  // the step ran as a recorded graph
};

class Model {
  // The first member: the GPU-side waits of this process take the floor defaults (500 ms at 1.2 GHz,
  // kernels/comm/wait_bound.hpp) before another member builds a kernel option struct.
  struct WaitFloor {
    WaitFloor() { kernels::wait_floor_defaults(); }
  } wait_floor_;

 public:
  // loader: the one the fabric was opened from (live free VRAM per card for the hot fit).
  Model(const l0::Loader &loader, Fabric &fab, const std::string &model_dir, const ModelOptions &opt);
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  ~Model();
  // Waits until each card's compute queue and copy queue (the expert exchange's and the prompt stream's copies) are idle.
  // No call may run. The destructor calls it before it frees anything.
  void drain();

  const Config &config() const { return cfg_; }
  const ModelLoadStats &load_stats() const { return ls_; }
  int64_t capacity() const { return cap_; }
  int cards() const { return nc_; }  // 2 = TP2, 4 = TP4
  int slots() const { return slots_; }
  int64_t position(int slot = 0) const { return pos_[slot]; }
  int step_rows_cap() const { return step_cap_; }

  // A fresh sequence on the slot: KDA states zero, position 0 (the MLA cache is rewritten as the positions come).
  void begin_sequence(int slot = 0);
  // After a step or prompt call threw on a CPU-pool timeout (the server's request then ends with an error): waits for the
  // cards' queues and for each pool to answer the card's last request (the late job writes y and done; no step reads them
  // after this wait), clears the group serve and the mailboxes' timeouts words (counted on in moe_cpu_stats), then
  // begin_sequence. false = it cannot recover (a wire error, a device error, no pool timeout, or a pool still busy after
  // wait_ms): the caller stops.
  bool recover_after_pool_timeout(int wait_ms);
  uint64_t pool_recoveries() const { return recoveries_; }  // successful recover_after_pool_timeout calls
  // `rows` tokens of the slot's sequence at positions pos .. pos + rows - 1; waits for the cards. Throws on a wire or
  // CPU-pool timeout.
  void step(const int32_t *tokens, int rows, int slot = 0);
  // One token of each of n different sequences (1..slots()): row r is slot[r]'s next token. tokens() and logits() then
  // read row r for slot[r]. Each row gets what a 1-row step of its own sequence gives (the kernels' segments, rows.hpp).
  void step_slots(const int *slot, const int32_t *tokens, int n);
  // seg_rows consecutive tokens of each of n different sequences: rows [g x seg_rows, + seg_rows) are slot[g]'s. With
  // seg_rows > 1 (batched drafting): a verify step, each slot after its own spec_save.
  void step_segs(const int *slot, const int32_t *tokens, int n, int seg_rows);
  // The most drafts per sequence in a verify step of `sequences` (> 1) sequences; 0 = one row of each (step_slots).
  int batch_depth(int sequences) const;
  bool batch_depth_fixed() const { return batch_on_ && opt_.mtp_batch_depth > 0; }

  // Speculative rows of one sequence (ModelOptions::spec_rows > 0). spec_save copies the slot's KDA states (S and the
  // conv tail of every KDA layer, on each card) and its position. The next step of the slot's rows is the verify step
  // (2..spec_rows rows). spec_recover(slot, kept) then keeps the step's first `kept` rows (1 <= kept < its rows): the
  // sequence is where a step of those rows alone leaves it, bit for bit, and no layer of the trunk runs again (the KDA
  // states go back to the copy and each KDA layer's recurrence runs the kept rows again from the step's projections).
  // The MLA caches need no copy: a row's cache entries are rewritten when the real token at its position comes, and a
  // row reads only positions up to its own (mla.hpp). The head keeps the step's rows: tokens() / logits() rows
  // 0 .. kept - 1 are the kept rows'. One snapshot: spec_recover takes the slot of the last spec_save. Batched drafting:
  // a snapshot per slot; the step after the spec_saves is the verify step of every saved slot in it (step_segs), and
  // each slot recovers on its own (the head's rows of its segment stay).
  void spec_save(int slot = 0);
  void spec_recover(int slot, int kept);
  int spec_rows() const { return opt_.spec_rows; }
  // The prefix cache's snapshots (ModelOptions::snap_gib; snap_capacity() 0 = none). A snapshot holds what a slot's
  // sequence state is beside its MLA pages: each KDA layer's S and conv tail and each MLA layer's ring, on each card,
  // and the position. With the MTP drafter also the drafter's state at the boundary where the next token is not known:
  // its ring, its cursor and the trunk's normed hidden of the last row (the pass of that row waits for the next token;
  // snap_save runs the passes of the rows before it). A sequence continued from the snapshot drafts as the first one.
  // It lives in pinned host memory (an id's buffers are allocated at its first use): no VRAM, and
  // nothing shared with the verify step's KDA copy on the cards (spec_save). The copies are launched on the cards'
  // in-order queues and not waited for: the next step runs after them.
  //   snap_save(slot)           the slot's state at its position: an id, or -1 when the store is full
  //   snap_restore(slot, id)    the slot back at the snapshot's position; its pages below that position must be the
  //                             ones the snapshot was taken over (the same slot, no write below it since)
  //   snap_fork(dst, src, id)   slot dst gets src's MLA pages below the snapshot's position (the drafter's too) and the
  //                             snapshot's state (src may be decoding: it writes only at or past its own position)
  //   snap_live(slot)           the slot holds a sequence that a step can continue at its position with any token
  //                             (with the drafter: the pass of its last row has not run)
  int snap_capacity() const { return static_cast<int>(psnap_.size()); }
  size_t snap_bytes(int card) const;  // one snapshot's bytes of the card's state (the drafter's part included)
  // The most pinned host bytes the snapshot store takes (every id of ModelOptions::snap_gib in use, the drafter's part
  // included). It needs the layer sets and the drafter only: the constructor has it before it loads the expert store.
  size_t snap_host_max() const;
  int snap_save(int slot);
  void snap_restore(int slot, int id);
  void snap_fork(int dst, int src, int id);
  void snap_free(int id);
  bool snap_live(int slot) const;

  // Up to `depth` draft tokens after `next`, the token that follows row `row`, the last row of the slot's last step
  // (fewer where the verify step would pass the context). The MTP drafter's passes of that step's rows, then its chain.
  // They write the head: read tokens() and logits() of the step before the call. None without a drafter, and none for a
  // sequence the drafter does not follow. With ModelOptions::test_draft: `next` repeated (a wrong draft most times, a
  // right one where the text repeats a token: both paths of the verify run on the cards).
  std::vector<int32_t> draft(int slot, int row, int32_t next, int depth);
  // draft() for n sequences after a step_segs verify, in one drafter call: out[g] = depth[g] drafts for slot[g] (0:
  // none), next[g] after row[g], the last kept row of its segment. The sequences that draft get one depth: the smallest
  // of theirs, and of what their contexts leave.
  std::vector<std::vector<int32_t>> draft_slots(const int *slot, const int *row, const int32_t *next, const int *depth, int n);
  bool mtp_on() const { return mtp_ != nullptr; }
  bool mtp_batched() const { return batch_on_; }
  int64_t mtp_slot_bytes(int card) const;  // VRAM of one slot's batched drafting state on the card (0: not batched)

  // The greedy token of each row of the last step (both cards agree; card 0's copy).
  std::vector<int32_t> tokens(int rows);
  // The last step's logits, fp32 sums, [rows][vocab] (both cards' halves joined).
  void logits(int rows, std::vector<float> &out);
  // The last step's routing (card 0): ids [MoE slot][rows][topk], descending weight.
  void route_ids(int rows, std::vector<int32_t> &ids);
  // Do both cards hold bit-identical streams and head inputs now?
  bool cards_agree();
  // Mailbox timeouts on any wire (pick, pair sums, MoE), OR over both cards; 0 = none.
  uint32_t wire_errors();
  // Each card's first timed-out take per wire since the load (comm/wire.hpp's record: slot, words, the first and last
  // words seen), as text with the step named by pos (its first position; < 0 = none) and rows (0 = no step); "" = none.
  // Also prints the text to stderr. Reads the cards: call it only after wire_errors() returned an error.
  std::string wire_captures(int64_t pos, int rows);
  // Card 0's kernel time of the last step, embed start to pick end (ms); -1 when the step was a graph replay (no events).
  double gpu_span_ms() const;
  const StepTimes &times() const { return t_; }
  struct MoeCpuStats {
    uint64_t requests = 0, experts = 0, timeouts = 0;
    double busy_us = 0, max_us = 0;
  };
  MoeCpuStats moe_cpu_stats() const;
  bool moe_cpu_on() const { return cpu_on_; }
  // The live expert exchange; null when ModelOptions::exchange.on is false.
  common::ExpertExchange *exchange() { return exchange_.get(); }

  // The routed-expert picks of the steps (rows x top-k per MoE layer), hot (a card computes it) or cold (the CPU pool
  // does). A step of 1 row counts as decode, a step of more rows as prompt. Exact, from two sources:
  //   1-row steps: cold picks = the experts card 0's CPU pool computed during the step (a row picks an expert once, and
  //     the pool computes every cold pick). Host counters only: no device read.
  //   more rows: the step's top-k ids, read back from card 0 after the step's own wait (ids only, 42 x rows x 8 ints),
  //     against the hot set.
  struct HitStats {
    uint64_t decode_steps = 0, decode_picks = 0, decode_hot = 0;
    uint64_t prompt_steps = 0, prompt_picks = 0, prompt_hot = 0;
  };
  const HitStats &hit_stats() const { return hit_; }
  void reset_hit_stats() { hit_ = HitStats{}; }
  static HitStats hit_delta(const HitStats &now, const HitStats &before);
  // "hit rate decode 61.2 % (hot 105,000 of 172,032 picks, 512 steps), prompt 58.0 % (hot ... of ... picks, 119 steps)"
  static std::string hit_line(const HitStats &h);

  // The prompt-time split (probe --profile-prompt). On: every step runs eagerly with a barrier on card 0's in-order queue
  // after each part; the device time between two barriers goes to that part (card 0's time: its waits for card 1 in the
  // exchanges are in the part that exchanges). Needs a profiling Fabric. The parts:
  enum Part : int { kPartMoe, kPartDenseFfn, kPartMla, kPartKda, kPartMhc, kPartRest, kParts };
  struct PartProfile {
    int steps = 0;
    int64_t rows = 0;
    double ms[kParts] = {};  // device ms per part, summed over the steps
    // of ms[kPartMoe], card 0's launch spans: router + route; the shared expert (with IQ experts moe_decode's gate_up
    // and down launches run the shared slot only, moe.cpp decode_shape); the wait launch for the CPU pool (the part of
    // the cold experts' time the card's own work did not hide); combine (with the card exchange). The routed hot experts
    // (moe_iq launches, no events) = ms[kPartMoe] less these four.
    double moe_route = 0, moe_shared = 0, moe_cpu_wait = 0, moe_combine = 0;
    double total = 0;  // the first barrier to the last, summed over the steps
  };
  void set_part_profile(bool on);
  // full = only the steps of step_rows_cap rows; else every profiled step
  const PartProfile &part_profile(bool full) const { return full ? prof_full_ : prof_all_; }
  void reset_part_profile() { prof_full_ = PartProfile{}, prof_all_ = PartProfile{}; }
  static const char *part_name(int part);
  // Profiling: eager steps (no graph), so gpu_span_ms has its events.
  void set_profiling(bool on) { profiling_ = on; }
  void set_graphs(bool on) { graphs_on_ = on && opt_.dump_dir.empty(); }
  int graphs_recorded() const { return graphs_n_; }
  // Records the step graph of `rows` rows (1..step_rows_cap) for a step that ends at position need - 1 (the graph of its
  // MLA bound bucket). The graph does not run, so the first step of that shape replays it at once (the serving
  // warm-up). Returns 1 when it recorded a graph. Returns 0 when that graph exists, when graphs are off or profiling is
  // on, or when the finalize failed (that shape then records on its first use).
  int record_graph(int rows, int64_t need);

  // The MoE stage alone (probe --moe-bench). MoE slot m runs on its own rows: x = host bf16 bits [moe_layers][rows][hidden];
  // out (null = not read back) = the layers' outputs, the same layout. Eager and profiled. The sequence (KDA states, MLA
  // caches, position) is not touched. The routing after the call: route_ids. Throws on a wire or CPU-pool timeout.
  struct MoeOnlyTimes {
    double wall_ms = 0;      // host: first submission to both cards done
    double span_ms = 0;      // card 0: the first router launch's start to the last combine's end
    double cpu_wait_ms = 0;  // card 0: the time its wait launches waited for the CPU pool (the cold experts)
  };
  MoeOnlyTimes moe_only(const uint16_t *x, int rows, uint16_t *out);
  bool expert_hot(int slot, int expert) const;
  // Server --wait-warm: waits up to max_s seconds for the store's warm read and cold pre-warm (IqExpertStore::wait_warm).
  bool wait_warm(double max_s) const;

  // The prompt group pass (ModelOptions::prompt_group.rows, or env XEN_PROMPT_GROUP=<rows>; 0 = off, the step path). prompt_group_rows: the group's
  // size in rows (whole steps of step_rows_cap, lowered to fit the VRAM budget XEN_PROMPT_GROUP_MIB, default 400 MiB per
  // card), 0 = off. prefill_group runs n tokens (1..prompt_group_rows) at the position of the sequence in `slot`,
  // layer by layer over their chunks of step_rows_cap rows: per layer, every chunk's attention and router
  // (moe_route_group: the chunk's cold list into its own mailbox), then ONE pool request per card with all the chunks'
  // rows (MoeCpuGroup), then every chunk's moe_decode, whose pool requests are answered from that group's store. The
  // results are the step path's bits. each(i, rows) is called after the head of the chunk at prompt row i ran (tokens()
  // and logits() then read that chunk, as after a step of `rows` rows); all_heads false: the last chunk's head only.
  // Throws on a wire or CPU-pool timeout, as step does.
  // Without the CPU pool (every expert in VRAM) each MoE layer runs the group's rows on the hot tables (moe_rows_picks:
  // an expert's weights decoded about once per pass, not once per row), then pair_reduce per chunk: the stream path's
  // sums, so its rows differ from the step path's by the fp32 summation order. XEN_PROMPT_GROUP_HOT=0: the step path.
  int prompt_group_rows() const { return group_rows_; }
  void prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot = 0);
  struct GroupStats {
    int calls = 0, chunks = 0;
    double pass_a_ms = 0, pool_ms = 0, pass_b_ms = 0, head_ms = 0, total_ms = 0;  // host wall time, summed over the calls
    uint64_t cold_pairs = 0, served = 0, missed = 0;  // card 0's pool: (row, expert) pairs computed in groups; requests answered from the store / not
    size_t dev_bytes = 0, pinned_bytes = 0, store_bytes = 0;  // per card: VRAM and pinned host of the group buffers; the pool store (pageable)
    // The path of each MoE layer of each call: stream (the cold experts to the card) or pool; card 0's streamed blobs and bytes,
    // the host's time in the stream layers (after pass A: fills, copies and the card's picks), the pool's fill time
    uint64_t stream_layers = 0, pool_layers = 0, streamed = 0, stream_bytes = 0;
    double stream_ms = 0, fill_ms = 0;
    // card 0's streamed experts by their pairs in the call: [1, 4), [4, 8), [8, 16), [16, 32), [32, ...): experts, pairs
    uint64_t few_experts[5] = {}, few_pairs[5] = {};
    // XEN_PROMPT_STREAM_FEW: card 0's cold experts and pairs the pool computed in stream layers; the host ms of those runs
    uint64_t few_pool_experts = 0, few_pool_pairs = 0;
    double few_pool_ms = 0;
  };
  const GroupStats &group_stats() const { return gst_; }
  // The counters only: the buffer sizes stay.
  void reset_group_stats() {
    gst_.calls = gst_.chunks = 0;
    gst_.pass_a_ms = gst_.pool_ms = gst_.pass_b_ms = gst_.head_ms = gst_.total_ms = 0;
    gst_.cold_pairs = gst_.served = gst_.missed = 0;
    gst_.stream_layers = gst_.pool_layers = gst_.streamed = gst_.stream_bytes = 0;
    gst_.stream_ms = gst_.fill_ms = 0;
    for (int i = 0; i < 5; ++i) gst_.few_experts[i] = gst_.few_pairs[i] = 0;
    gst_.few_pool_experts = gst_.few_pool_pairs = 0;
    gst_.few_pool_ms = 0;
  }

 private:
  struct Card;
  struct Sets;
  struct Graphs;
  struct PartRun;
  struct StepProf;
  void submit_step(int rows, int64_t bound, int seg_rows = 0);  // seg_rows 1..: that many rows per sequence (step_slots, step_segs)
  void run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows);  // from the token ids to the waits and checks
  void count_hits(int rows, uint64_t pool_picks, bool decode);  // pool_picks: card 0's pool's row_picks before the step
  // A step whose reads train the exchange and count as decode: one row, one row of each of several sequences, or a
  // verify step's shape.
  bool decode_reads(int rows, int seg_rows) const { return rows == 1 || seg_rows != 0 || rows <= opt_.spec_rows; }
  // A barrier after the launches of one part, on card c or (c < 0) on every card; only card 0 has marks outside a step
  // of XEN_PROFILE_STEP. wire, moe: the part's card exchange launch, its moe_decode events.
  void part_mark(int part, int c = -1, const sycl::event *wire = nullptr, const kernels::MoeEvents *moe = nullptr);
  void part_collect(int rows);
  bool step_prof_begin(int rows, int seg_rows);
  void step_prof_collect();
  void record_step_graph(int rows, int64_t bound, int seg_rows = 0);
  void run_graph(int rows, int64_t bound, int seg_rows = 0);
  int64_t bound_bucket(int64_t need) const;
  void setup_moe_cpu();
  void setup_group(const l0::Loader &loader);  // loader: the free VRAM per card (the floor XEN_PROMPT_GROUP_FLOOR_GIB)
  void release_group();
  void stream_layer(int m, int n);  // the prompt group's stream path for MoE slot m (model_group.cpp)
  // XEN_PROMPT_STREAM_FEW: before stream_layer, the pool computes each card's few-row cold experts (pe: per card, the
  // layer's cold experts and their pairs)
  void few_split(int m, int chunks, int cap, const std::vector<std::pair<uint64_t, int>> *pe);
  void setup_exchange(const std::vector<double> &rank);
  void cpu_timeout_check() const;
  std::string wire_capture_text(int c, const uint32_t *w, const uint32_t *hw) const;
  struct PrefixSnap {
    // per card: [KDA layer](S | conv tail), then [MLA layer] ring, then the drafter's ring and kept row; null = not allocated yet
    void *host[kMaxCards] = {};
    int64_t pos = 0;
    bool used = false;
    MtpTrack<GlmMtpDrafter>::Snap mtp;  // the drafter's cursor (on false: none)
    MtpCursor mtp_ring;
  };
  std::vector<PrefixSnap> psnap_;  // the prefix cache's snapshots, by id
  void snap_copy(int slot, int id, bool save);  // the slot's KDA states and MLA rings to the snapshot's buffers, or back
  void slot_replaced(int slot);  // the slot's sequence is another one now: nothing saved of the old one applies
  void spec_copy(int slot, int kept);  // kept 0: the slot's KDA states to each card's snapshot; else back, + the kept rows' cores
  size_t snap_trunk_bytes(int card) const;  // snap_bytes without the drafter's part
  bool kda_keep(int rows, int seg_rows) const;
  void mtp_profile_print();
  void mtp_profile_routes(int rows);
  // The MTP drafter's bookkeeping (model.cpp). mtp_before: before rows of the slot's sequence run, the passes of the
  // head's rows, `next` = the first of the new rows. mtp_after: the head now holds `rows` rows of the slot from `pos`.
  void mtp_before(int slot, int32_t next);
  void mtp_after(int slot, int64_t pos, const int32_t *tokens, int rows);
  void mtp_feed(int slot, int32_t next);  // the passes of the slot's rows the head holds, `next` after the last one
  void mtp_count(uint64_t calls0, double ms);
  bool mtp_follows(int slot) const;       // the drafter follows the slot's sequence
  // dumps (dump_dir): card 0's values as fp32, appended to <dump_dir>/<name>-<layer>.f32 (layer < 0: <name>.f32)
  void dump_dev(const std::string &name, int layer, const void *dev, size_t n, bool is_bf16);
  void dump_host(const std::string &name, int layer, const float *v, size_t n);
  void dump_attn(int layer, int rows);
  void dump_ffn(int layer, int rows);

  Fabric &fab_;
  ModelOptions opt_;
  Config cfg_;
  model::Checkpoint ck_;
  ModelLoadStats ls_;
  StepTimes t_;
  int nc_ = 2;
  int slots_ = 1;
  int64_t cap_ = 0, pos_[kMaxSlots] = {};  // pos_[slot]: the sequence's next position
  int step_cap_ = 32;
  // per slot: its position at its spec_save; the rows of its verify step (the one step since the spec_save; 0 = not
  // run yet, -1 = no copy to recover from); its segment in that step
  int64_t spec_pos_[kMaxSlots] = {};
  int spec_run_[kMaxSlots];
  int spec_seg_[kMaxSlots] = {};
  bool batch_on_ = false;  // batched drafting: a KDA copy and a drafter state per slot
  int keep_rows_ = 4;      // rows per KDA layer of Card::kproj / klr (a verify step's projections)
  bool spec_eager_ = false;  // a spec copy graph's finalize failed: the copies run as single launches
  std::unique_ptr<load::DenseStore> dense_;
  std::unique_ptr<Head> head_;
  std::unique_ptr<Sets> sets_;
  std::unique_ptr<common::IqExpertStore> experts_;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> set_mem_;  // device buffers the layer sets made (KDA lr, conv)
  int32_t *seg_pin_ = nullptr;   // pinned: the step's segment record (position); the step's first command copies it
  int pair_parity_ = 0, moe_parity_ = 0;
  // the MoE CPU pool
  bool cpu_on_ = false;
  std::vector<kernels::IqBlobLayout> iq_lay_;  // [slot]: MoeCpuShape::iq's table
  std::unique_ptr<kernels::MoeCpuPool> cpu_pool_[kMaxCards];
  kernels::MoeCpuLink cpu_link_[kMaxCards];
  uint64_t timeouts_cleared_ = 0;  // mailbox timeouts words cleared by recover_after_pool_timeout
  uint64_t recoveries_ = 0;        // successful recover_after_pool_timeout calls
  std::string test_stall_file_;    // XEN_GLM_TEST_POOL_STALL_FILE (test only; empty = off)
  // the live expert exchange
  uint32_t *hits_ = nullptr;  // card 0 [slot][experts]: the reads of the decode steps (decode_reads; MoeScratch::hits); null = off
  std::unique_ptr<common::ExpertExchange> exchange_;
  // step graphs
  bool graphs_on_ = true, profiling_ = false;
  std::unique_ptr<Graphs> graphs_;
  int graphs_n_ = 0, graphs_eager_ = 0;
  std::set<std::string> dumped_;  // dump files written by this model (the first write truncates)
  // hit counts and the prompt-time split
  HitStats hit_;
  std::vector<int32_t> ids_host_;
  bool part_prof_ = false;
  std::unique_ptr<PartRun> prun_;  // the marks of the step being profiled (null: not marking)
  std::unique_ptr<StepProf> sprof_;  // XEN_PROFILE_STEP; null = off (run_step tests it once per step)
  PartProfile prof_all_, prof_full_;
  // the prompt group pass
  struct Group;
  std::unique_ptr<Group> group_;
  int group_rows_ = 0;
  GroupStats gst_;
  // the MTP drafter (declared last: it goes before the head and the dense store it reads)
  std::unique_ptr<GlmMtpDrafter> mtp_;
  std::unique_ptr<MtpTrack<GlmMtpDrafter>> track_;  // which rows of each slot the drafter ran (mtp_slots.hpp)
  // XEN_MTP_PROFILE=1 (unset: no clock read, no wait and no card read for it): one sequence's speculative step parts,
  // printed to stderr when the next sequence starts and when the model goes. The recovery and the drafter calls are
  // waited for to time them.
  struct MtpProf {
    bool on = false;
    uint64_t verifies = 0, verify_rows = 0, recovers = 0, recover_rows = 0, drafts = 0;
    uint64_t experts = 0, experts_one = 0;  // the verify steps' routed experts (per MoE layer); those with one live row
    double verify_ms = 0, recover_ms = 0, draft_ms = 0;
  } mprof_;
};

}  // namespace xenithium::arch::glm53
