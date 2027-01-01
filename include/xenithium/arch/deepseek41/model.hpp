// Xenithium · deepseek41 (DeepSeek-V4.1-Flash) whole model on two or four cards (TP2, TP4): the load, the sequences' states and one
// decode step through every layer.
//
// A step carries 1..32 rows of one sequence at consecutive positions pos .. pos + rows - 1, or one row of each of
// 2..kMaxSlots sequences (step_slots: each row at its own sequence's position, the kernels' segments, rows.hpp):
//
//   embed                                          ids -> the 4 residual streams (Head); the step's n-gram rows (host)
//   per layer l:
//     l = 1, 14: n-gram add to the streams          engram_add (both cards, no exchange)
//     mHC pre (hc_attn, prev = F_{l-1}, attn_norm)  -> x; CSA attention on x -> y                  two-card sum inside
//     mHC post (A_l) + pre (hc_ffn, prev = A_l)     -> x; MoE (6 routed + shared) on x -> y         two-card sum inside
//     mHC post (F_l)
//   mhc_collapse (prev = F_39, output_norm) -> lm_head -> greedy pick       (Head)
//
// Attention runs on the device (csa_prep, csa_index, csa_decode) or, with ModelOptions::host_attention, as the fp32
// host reference csa_ref (attn_host.hpp): one row per step, card 0's x read back at each layer, the output written to
// both cards. The host path checks the device kernels on the whole model.
//
// Placement: the arch's dense plan, the states, the attention caches and the scratch come first; the hot experts get the
// VRAM that is left. Cold experts stay in the GGUF page cache (IqExpertStore) and the MoE CPU pool computes every cold
// expert a row routes to: no kernel reads a cold expert.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/arch.hpp"
#include "../../../../src/arch/deepseek41/dspark_batch.hpp"
#include "../../../../src/arch/deepseek41/dspark_gpu_markov.hpp"
#include "../../../../src/arch/deepseek41/step_graph.hpp"
#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/kernels/attention/csa.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/kv_bytes.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::kernels {
struct CsaSel;
}

namespace xenithium::load {
class DenseStore;
}
namespace xenithium::arch::common {
class IqExpertStore;
}

namespace xenithium::arch::deepseek41 {

inline constexpr int kMaxCards = 8;
// The most sequences the model holds (ModelOptions::slots): each one has its own attention state (every layer's window
// ring, the kv sources' compressed rows and open blocks) and its own token history for the n-gram rows.
inline constexpr int kMaxSlots = 16;

class Head;
class HostAttn;
class EngramTable;
class CsaKvTierRuntime;
struct BatchWindow;

// Default to 12 CPU MoE threads per card on >= 96-core hosts (96 cores across 8 cards), else 8.
inline int default_moe_cpu_threads() { return std::thread::hardware_concurrency() >= 96u ? 12 : 8; }

// The MoE CPU pool for the cold experts (kernels/moe/moe_cpu.hpp). A cold expert has no copy a card can read, so the
// pool computes all of them: pct must be 100 and min_cold 1.
struct MoeCpuOptions {
  std::string mode = "auto";                // auto, avx512, avx2 (the IQ kernels give the same bits on every path)
  int threads = default_moe_cpu_threads();  // per card, the poller included (12 on >= 96-core hosts)
  int pct = 100;
  int min_cold = 1;
  int timeout_ms = 100;       // the card's wait bound per MoE layer (alone: the step bound does not cut it); a timeout stops the model
};

class DSpark;

struct ModelOptions {
  int64_t context = 4096;            // tokens of each sequence (rounded up to 64)
  int slots = 1;                     // sequences (1..kMaxSlots), each with the whole context (host_attention: 1)
  int64_t kv_pool_tokens = 0;        // KV pages shared by the slots, in tokens (needs the prefix cache; all of it in VRAM,
                                     // no RAM tier); 0 = slots x context
  int step_rows_cap = 32;            // rows a step may carry, 1..64 (host_attention: 1)
  int64_t hot_bytes_per_card = -1;   // VRAM for hot expert blobs per card; -1 = the free VRAM after the rest, minus reserve_gib
  double reserve_gib = 3.5;          // VRAM kept free per card (caps hot_bytes_per_card)
  std::string rank_file;             // XRC1 route counts [layers][experts]: the hot set's order
  MoeCpuOptions moe_cpu;
  // The live expert exchange (arch/common/exchange.hpp): off unless exchange.on. On: card 0 counts the experts each
  // 1-row step reads, and the store keeps ExpertExchange::spares_for(limit) spare blobs out of hot_bytes_per_card.
  common::ExchangeOptions exchange;
  bool host_attention = false;       // attention through the host reference csa_ref (slow; about 20 GB of fp32 weights)
  std::string dump_dir;              // per-layer f32 dumps of every step (llama.cpp names)
  int threads = 16;                  // dense load threads, the expert store's readers, the host attention's readers
  double warm_gib = 61;              // cold experts read into the page cache after load, on a background thread
                                     // (buffered pread, 8 threads, about 3.6 GB/s); no populate at load. 0 = off
  int layers = 0;                    // run only the first n layers, then the head (Config::truncated); 0 = all.
                                     // For a check on a pack that holds only some layers
  int dense_bytes = 1;               // 2 = bf16 dense matrices (q_a | kv, q_b, Wob, head, engram kv) in place of int8;
                                     // Woa and the shared expert stay int8 (their kernels take int8 only)
  double min_mem_avail_gib = 60;     // refuse to load below this MemAvailable: the cold experts are read through the page
                                     // cache, and with less room most of them come from the drive at every step. 0 = no check
  bool step_graphs = false;
  bool pp2_tp4 = false;              // eight cards, two separate four-rank stages
  bool tree = false;
  std::string dspark_path;           // optional 1017 GGUF drafter
};

struct ModelLoadStats {
  double dense_s = 0, experts_s = 0, total_s = 0;
  std::array<uint64_t, kMaxCards> dense_bytes{};   // [card] VRAM of the dense store
  std::array<int64_t, kMaxCards> hot_bytes{};      // [card] VRAM of the hot expert blobs
  int64_t hot_experts = 0, cold_experts = 0;  // (slot, expert) pairs; hot on both cards or cold on both
  uint64_t cold_bytes = 0;                 // the cold experts' bytes in the GGUF
  uint64_t slot_bytes = 0;                 // VRAM per card of one sequence's attention state (slot_state_bytes)
  double free_after_dense_gib = 0;         // the tighter card, before the experts
  std::string moe_cpu;                     // "off (why)" or the pool's setup
  std::string attention;                   // "device" or "host (csa_ref)"
  std::string exchange = "off";            // the expert exchange's setup line
  std::string prompt_group = "off";        // the prompt group pass: "off (why)" or the group's size and bytes
};

// Wall-clock pieces of the last step (host side), ms.
struct StepTimes {
  double submit = 0;      // host submission of every launch (host attention: with the host's attention time)
  double wait = 0;        // waiting for both cards after the submission
  double table = 0;       // the n-gram rows: ids + read + decode
};

class Model {
  // The first member: the GPU-side waits of this process take the floor defaults (500 ms at 1.2 GHz, a
  // TP8 step 5000 ms, kernels/comm/wait_bound.hpp) before another member builds a kernel option struct.
  struct WaitFloor {
    explicit WaitFloor(uint64_t step_ms) { kernels::wait_floor_defaults(step_ms); }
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
  int cards() const { return nc_; }
  int slots() const { return slots_; }
  int64_t position(int slot = 0) const { return pos_[slot]; }
  int draft_depth() const;
  std::vector<int32_t> draft(int32_t anchor, int depth);
  std::vector<DraftRow> draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth);
  void submit_draft_async(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                          const std::vector<int64_t> &positions, int depth);
  std::vector<DraftRow> take_draft_async(const std::vector<int> &slots, int depth);
  bool tree_enabled() const { return opt_.tree; }
  bool beam_tree_enabled() const;
  bool two_handoffs() const { return aba_; }  // XEN_DS41_PP2_LAYERS
  spark::MarkovBeamTree draft_beam_tree(int slot, int32_t anchor, int depth, int budget);
  void verify_tree_mask(int slot, const int32_t *tokens, const NativeTreeMask &mask);
  void accept_tree_path(int slot, const int *path, int n);
  void verify_tree(int slot, const int32_t *tokens, int rows, int parent, int parent2 = -1);
  void accept_tree(int slot, int keep, int leaf);
  void preview_verify(int depth, float cutoff, std::vector<int> lengths, int width);
  void begin_verify() { recorded_ = false; }
  bool step_recorded() const { return recorded_; }
  int verify_rows_cap(int width) const;
  void verify_batch(const std::vector<int> &slots, const int32_t *tokens, int rows_per_slot);
  void verify_window(const BatchWindow &win);
  void discard_suffix(int rows, int slot = 0);
  int step_rows_cap() const { return step_cap_; }

  // A fresh sequence on the slot: position 0, no tokens (the attention states are rewritten as the positions come).
  void begin_sequence(int slot = 0);
  // Full prompt length for multi-chunk prefill (BatchEngine::place): enables PromptSkipPlan across chunks.
  void note_prompt(int slot, int64_t total, int64_t restored);
  // After a step or prompt call threw on a CPU-pool timeout (the server's request then ends with an error): waits for the
  // cards' queues and for each pool to answer the card's last request (the late job writes y and done; no step reads them
  // after this wait), clears the group serve and the mailboxes' timeouts words, then begin_sequence on every slot. false = it cannot
  // recover (a wire error, a device error, or a pool still busy after wait_ms): the caller stops.
  bool recover_after_pool_timeout(int wait_ms);
  uint64_t pool_recoveries() const { return recoveries_; }  // successful recover_after_pool_timeout calls
  // `rows` tokens of the slot's sequence at positions pos .. pos + rows - 1; waits for the cards. Throws on a wire or
  // CPU-pool timeout.
  void step(const int32_t *tokens, int rows, int slot = 0);
  // One token of each of n different sequences (1..slots()): row r is slot[r]'s next token. tokens() and logits() then
  // read row r for slot[r]. Each row gets what a 1-row step of its own sequence gives (csa.hpp). n = 1 is step().
  void step_slots(const int *slot, const int32_t *tokens, int n);
  // A prompt of n tokens at the position of the slot's sequence: the prompt group pass when it is on (below), else steps
  // of step_rows_cap rows. each(i, rows) is called after the head of the chunk at prompt row i ran (tokens() and logits()
  // then read that chunk, as after a step of `rows` rows); all_heads false: only for the last chunk.
  void prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot = 0);
  // The prompt group pass (as glm53's, model_group.cpp). On by default; env XEN_DS_PROMPT_GROUP=0 turns it off (the
  // step path). Also off with host attention, a dump or no CPU pool unless using resident TP8 or PP2 streaming.
  // XEN_DS_PROMPT_GROUP_ROWS (1024 on PP2, otherwise 4096): the group's
  // rows, lowered to whole steps that fit XEN_DS_PROMPT_GROUP_MIB (512) of VRAM per card above the floor
  // XEN_DS_PROMPT_GROUP_FLOOR_GIB (3.0). Per layer: every chunk's attention and router (moe_route_group: the chunk's cold list into its own mailbox),
  // ONE pool request per card with all the chunks' rows (MoeCpuGroup), then every chunk's moe_decode, whose pool requests
  // are answered from that store. Streaming uses bf16 DPAS on eligible layers. prefill_group takes 1..prompt_group_rows tokens.
  int prompt_group_rows() const { return group_rows_; }
  void prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot = 0);
  struct GroupStats {
    int calls = 0, chunks = 0;
    double pass_a_ms = 0, pool_ms = 0, pass_b_ms = 0, head_ms = 0, total_ms = 0;  // host wall time, summed over the calls
    uint64_t cold_pairs = 0, served = 0, missed = 0;  // card 0's pool: pairs computed in groups; requests from the store / not
    size_t dev_bytes = 0, pinned_bytes = 0, store_bytes = 0;  // per card
    // The stream path (XEN_DS_PROMPT_STREAM=1, prompt_stream.hpp): layers that streamed / that used the pool, card 0's
    // streamed experts and bytes, the stream's host wall time and the pool's fill time; the ring's VRAM per card.
    int stream_layers = 0, pool_layers = 0;
    uint64_t streamed = 0, stream_bytes = 0;
    double stream_ms = 0, fill_ms = 0;
    size_t ring_bytes = 0;
  };
  const GroupStats &group_stats() const { return gst_; }

  // The greedy token of each row of the last step (both cards agree; card 0's copy).
  std::vector<int32_t> tokens(int rows);
  // The last step's logits, fp32 sums, [rows][vocab] (both cards' halves joined).
  void logits(int rows, std::vector<float> &out);
  // Top-T candidate tiles per part/card for host sampling without full-vocab D2H copy.
  int cand_tiles() const;
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals);
  // The last step's routing (card 0): ids [MoE slot][rows][topk], descending weight.
  void route_ids(int rows, std::vector<int32_t> &ids);
  // Do both cards hold bit-identical streams and head inputs now?
  bool cards_agree();
  // Mailbox timeouts on any wire (pick, pair sums, MoE), OR over both cards; 0 = none.
  uint32_t wire_errors();
  // Each card's first timed-out take per wire since the load (comm/wire.hpp's record: slot, words, the words seen), as
  // text; "" = none. Reads the cards: call it where wire_errors() is called.
  std::string wire_captures();
  // Card 0's kernel time of the last step, embed start to pick end (ms); -1 when profiling is off.
  double gpu_span_ms() const;
  const StepTimes &times() const { return t_; }
  struct MoeCpuStats {
    uint64_t requests = 0, experts = 0, timeouts = 0;
    uint64_t slow = 0;  // requests above 3 ms (MoeCpuPool::slow)
    uint64_t late = 0;  // requests above 100 ms (MoeCpuPool::late)
    uint64_t stolen = 0;  // work stealing (XEN_MOE_CPU_STEAL=1): jobs a helper finished first
    bool steal = false;
    double busy_us = 0, max_us = 0;
  };
  MoeCpuStats moe_cpu_stats() const;
  bool moe_cpu_on() const { return cpu_on_; }
  // The live expert exchange; null when ModelOptions::exchange.on is false.
  common::ExpertExchange *exchange() { return exchange_.get(); }

  // The routed-expert picks of the steps (rows x top-k per MoE layer), hot (a card computes it) or cold (the CPU pool
  // does). A step of 1 row or of one row of each of several sequences counts as decode, a step of more rows of one
  // sequence as prompt (as glm53::Model).
  struct HitStats {
    uint64_t decode_steps = 0, decode_picks = 0, decode_hot = 0;
    uint64_t prompt_steps = 0, prompt_picks = 0, prompt_hot = 0;
  };
  const HitStats &hit_stats() const { return hit_; }
  void reset_hit_stats() { hit_ = HitStats{}; }
  static HitStats hit_delta(const HitStats &now, const HitStats &before);
  static std::string hit_line(const HitStats &h);

  // The prompt-time split (probe --profile-prompt), as glm53::Model: every step runs eagerly with a barrier on card 0's
  // queue after each part. The parts:
  enum Part : int { kPartMoe, kPartAttn, kPartMhc, kPartTable, kPartHead, kParts };
  struct PartProfile {
    int steps = 0;
    int64_t rows = 0;
    double ms[kParts] = {};  // device ms per part, summed over the steps
    // of ms[kPartMoe], card 0's launch spans: router + route; the shared expert; the wait for the CPU pool; combine
    double moe_route = 0, moe_shared = 0, moe_cpu_wait = 0, moe_combine = 0;
    double total = 0;  // the first barrier to the last, summed over the steps
  };
  void set_part_profile(bool on);
  const PartProfile &part_profile(bool full) const { return full ? prof_full_ : prof_all_; }
  void reset_part_profile() { prof_full_ = PartProfile{}, prof_all_ = PartProfile{}; }
  static const char *part_name(int part);
  void set_profiling(bool on) { profiling_ = on; }

  // Bench: the MoE stage alone. MoE slot m runs on its own rows: x = host bf16 bits [moe_layers][rows][hidden];
  // out (null = not read back) = the layers' outputs, the same layout. Eager and profiled. The sequence is not touched.
  // The routing after the call: route_ids. The hit counts count these picks. Throws on a wire or CPU-pool timeout.
  struct MoeOnlyTimes {
    double wall_ms = 0;      // host: first submission to both cards done
    double span_ms = 0;      // card 0: the first router launch's start to the last combine's end
    double cpu_wait_ms = 0;  // card 0: the time its wait launches waited for the CPU pool (the cold experts)
  };
  MoeOnlyTimes moe_only(const uint16_t *x, int rows, uint16_t *out);
  bool expert_hot(int slot, int expert) const;
  // Server --wait-warm: waits up to max_s seconds for the store's warm read and cold pre-warm (IqExpertStore::wait_warm).
  bool wait_warm(double max_s) const;
  // Bytes read off the step path so far: the n-gram table's drive reads + the expert store's background reads.
  uint64_t background_read_bytes() const;
  // The expert store's direct cache (IqExpertStore::direct_stats); on = false without one.
  common::IqDirectStats direct_stats(bool take_max = false) const;

  // Prefix cache & paged CSA KV pool (src/arch/deepseek41/prefix.cpp).
  void enable_prefix_cache(double host_gib);
  int64_t kv_pool_tokens() const;
  int64_t kv_free_tokens() const;
  bool kv_reserve(int slot, int64_t tokens);
  void kv_release(int slot);
  void kv_trim(int slot, int64_t tokens);
  int64_t kv_held_tokens(int slot) const;
  bool kv_fork_shares() const;
  int snap_capacity() const;
  uint64_t snap_host_bytes() const;
  int snap_save(int slot);
  void snap_restore(int slot, int id);
  void snap_fork(int dst, int src, int id);
  void snap_free(int id);
  bool snap_live(int slot) const;
  int64_t snap_prompt_min(int id) const;  // the shortest prompt that may continue from it (0: any, a full snapshot)
  void resume_sequence(int slot);
  int ram_prefix_capacity() const;
  bool ram_prefix_save(int slot, int64_t pos, std::span<const int32_t> tokens);
  int ram_prefix_find(std::span<const int32_t> tokens, int64_t min_tokens, int64_t &pos) const;
  void ram_prefix_restore(int dst, int entry_id);
  // The KV store (core::StepModel::store_*; docs/kv-store.md). stage: 0 .. store_stages() - 1.
  bool store_ready();  // the prefix cache is on and no KV page has a tier in RAM
  int store_stages() const;
  std::string store_layout();
  size_t store_page_bytes(int stage);  // of 64 tokens
  size_t store_state_bytes(int stage);
  std::vector<model::KvRun> store_runs(int stage, int slot, int page0, int n);
  std::function<void()> store_fence();
  void store_read(int stage, const std::vector<model::KvRun> &from, char *to);
  void store_write(int stage, const std::vector<model::KvRun> &to, const char *from);
  void store_close();  // the end of the server: the store copies nothing any more
  static size_t snap_meta_bytes();
  model::SnapBytes snap_bytes_of(int id);
  model::SnapBytes snap_new();
  void snap_set_meta(int id, const std::string &meta);
  void note_restored(int slot, const int32_t *tokens, int64_t n);  // the tokens of a prefix that came from the store

 private:
  Model(const l0::Loader &loader, Fabric &parent, const std::string &dir, const ModelOptions &opt, bool encoder);
  struct Pipeline;
  std::unique_ptr<Pipeline> pp_;
  void commit_native_tree_stage(int slot, int64_t p0, const int *path, int n, bool wait_cards = true,
                                bool prepare_tier = true);
  NativeTreeMask native_tree_{}, native_tree_pending_{};
  int native_tree_slot_ = -1;
  int64_t native_tree_pos0_ = 0;
  bool native_tree_linear_ = false;
  uint64_t *tree_mask_pin_ = nullptr;
  int32_t *tree_pos_pin_ = nullptr;
  kernels::CsaKvFmt kv_fmt_ = kernels::CsaKvFmt::bf16;
  int tree_rows_ = 0, tree_fork_ = 0, tree_fork2_ = 0;
  void run_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot, bool project);
  void pipeline_groups(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot);
  void pipeline_step(const int32_t *tokens, int n, const int *slots, int seg_rows, bool prompt = false,
                     bool all_heads = true, const std::function<void(int, int)> &each = {});
  void pipeline_window(const BatchWindow &win);
  std::vector<DraftRow> gpu_draft(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                                  int depth, const int64_t *positions);
  void drain_async_draft();
  bool async_draft_pending_ = false;
  std::vector<int> async_draft_slots_;
  int async_draft_depth_ = 0;
  struct Card;
  struct Sets;
  struct PartRun;
  struct StepGraph;
  std::unique_ptr<StepGraph> graph_;
  // The A, B, A layout (pp2::Layout). aba_: this model is one of its two groups. Group A (the model with pp_) runs its
  // layers in two parts, which are two stages to run_step, run_window and run_group: a Turn gives them the layers, the
  // positions, the recorded graphs and the residual rows of one part. Between two calls both parts have the same position.
  enum class Span : uint8_t { all, front, back };
  struct Turn;
  Span part_ = Span::all;
  bool aba_ = false;
  bool group_skip_ = true;  // run_group may leave out rows that no later layer reads: both groups can, or neither does
  int64_t front_pos_[kMaxSlots] = {};
  std::unique_ptr<StepGraph> front_graph_;
  void aba_step(const int32_t *tokens, int n, const int *slots, int seg_rows, bool prompt, bool all_heads,
                const std::function<void(int, int)> &each, const BatchWindow *win);
  void aba_groups(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot);
  int64_t group_end_ = -1;      // >= 0: the prompt end that run_group uses (group_target of group A)
  int group_row0_ = 0;          // the first row that the last run_group handed to the next stage
  int back_row0_ = 0;           // the second part of group A: the first row that it got
  bool feeds_drafter_ = false;  // group B with a drafter on group A: the skip keeps the drafter's rows
  struct GroupMode {
    bool fast_hw = false, resident = false, cold_fast = false, parallel = false, drain_b = false, batch_csa = false;
    int chk = 0;
  };
  GroupMode group_mode(int n) const;
  int64_t group_target(int slot, int64_t pos0, int n, bool project) const;
  bool embeds() const { return cfg_.owns(0); }
  bool keeps_tokens() const { return !pp_ || table_; }  // the n-gram ids read the sequence's last tokens
  EngramTable *step_table() const;  // the n-gram table, null on a stage or a part without an n-gram layer
  std::unique_ptr<DSpark> dspark_;
  bool recorded_ = false;
  float *features_ = nullptr;
  void capture(int layer, int rows, int pos, const sycl::ext::oneapi::bfloat16 *res, int seg_rows = 0);
  void replay_one(int64_t need);
  uint32_t check_queues(bool pick);
  void submit_step(int rows, int64_t bound, int seg_rows, bool pending, bool project = true);
  void run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows, bool project = true, const std::function<void()> &lookahead = {});
  void run_window(const BatchWindow &win, bool project = true);
  void submit_attention(int l, int rows, int64_t bound, int seg_rows, bool defer_reduce = false);
  void submit_attention(int l, int rows, int64_t bound, sycl::ext::oneapi::bfloat16 *const *x, sycl::ext::oneapi::bfloat16 *const *y,
                        int32_t *const *seg, kernels::CsaSel *const *sel, int seg_rows = 0);
  void setup_group(const l0::Loader &loader);
  void release_group();
  void stream_layer(int m, int n);
  void host_attention(int l);
  // The n-gram rows: table_ids = the ids of `rows` tokens of the slot's sequence at pos, into eng_ids_ from row0;
  // table_finish consumes the pending gather. table_rows runs both for one sequence.
  void table_ids(const int32_t *tokens, int rows, int64_t pos, int slot, int row0);
  void table_finish(int rows, uint16_t *dst, int ld_rows);
  void table_rows(const int32_t *tokens, int rows, int64_t pos, uint16_t *dst, int ld_rows = 32, int slot = 0);
  void count_hits(int rows, uint64_t pool0, bool decode);
  void part_mark(int part);
  void part_collect(int rows);
  void setup_moe_cpu();
  void cpu_timeout_check() const;
  std::string wire_capture_text(int c, const uint32_t *w, const uint32_t *hw) const;
  void dump_dev(const std::string &name, int layer, const void *dev, size_t n, bool is_bf16);
  void dump_host(const std::string &name, int layer, const float *v, size_t n, const char *ext = ".f32");

  Fabric &fab_;
  ModelOptions opt_;
  Config cfg_;
  model::Checkpoint ck_;
  ModelLoadStats ls_;
  StepTimes t_;
  int nc_ = 2;
  int slots_ = 1;
  int64_t pool_cap_ = 0;  // ModelOptions::kv_pool_tokens rounded to kPrefixAlign, at least cap_ (0: slots x cap_)
  int64_t cap_ = 0, pos_[kMaxSlots] = {};  // pos_[slot]: the sequence's next position
  int64_t prompt_end_[kMaxSlots] = {};     // noted full prompt end per slot for multi-chunk PromptSkipPlan
  bool prompt_skipped_[kMaxSlots] = {};    // true while upper layers were skipped on an interior prefill chunk
  int64_t upper_from_[kMaxSlots] = {};     // > 0: the slot continued a lower-only snapshot taken at this position
  int64_t upper_span() const;              // rows after such a position until the upper windows are exact again
  bool upper_ready(int slot) const { return !prompt_skipped_[slot] && (upper_from_[slot] == 0 || pos_[slot] >= upper_from_[slot] + upper_span()); }
  int step_cap_ = 32;
  std::unique_ptr<load::DenseStore> dense_;
  std::unique_ptr<Head> head_;
  std::unique_ptr<Sets> sets_;
  std::unique_ptr<common::IqExpertStore> experts_;
  std::unique_ptr<HostAttn> hattn_;
  std::unique_ptr<EngramTable> table_;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> set_mem_;    // device buffers the layer sets made (rope tables)
  int32_t *seg_pin_ = nullptr;     // pinned: the step's segment records (position, slot); the step's first command copies them
  uint16_t *eng_pin_ = nullptr;    // pinned: the step's n-gram rows, [table layer][rows][6144] bf16
  std::vector<int32_t> seq_[kMaxSlots];  // each sequence's tokens from position 0 (the n-gram ids read back 3 tokens)
  std::vector<int64_t> eng_ids_;   // [rows][48]
  std::vector<uint16_t> eng_rows_; // [rows][2][6144] (EngramTable::finish)
  int pair_parity_ = 0, moe_parity_ = 0;
  // the MoE CPU pool
  bool cpu_on_ = false;
  uint32_t *hits_ = nullptr;  // card 0, device [slots][experts]: the decode steps' reads (the exchange's ranking)
  std::unique_ptr<common::ExpertExchange> exchange_;
  void setup_exchange(const std::vector<double> &rank);
  std::vector<kernels::IqBlobLayout> iq_lay_;  // [slot]: MoeCpuShape::iq's table
  std::unique_ptr<kernels::MoeCpuPool> cpu_pool_[kMaxCards];
  kernels::MoeCpuLink cpu_link_[kMaxCards];
  std::string test_stall_file_;  // XEN_DS_TEST_POOL_STALL_FILE (test only; empty = off)
  uint64_t timeouts_cleared_ = 0;  // mailbox timeouts words cleared by recover_after_pool_timeout
  uint64_t recoveries_ = 0;        // successful recover_after_pool_timeout calls
  bool profiling_ = false;
  std::set<std::string> dumped_;
  HitStats hit_;
  bool part_prof_ = false;
  std::unique_ptr<PartRun> prun_;
  PartProfile prof_all_, prof_full_;
  // the prompt group pass
  struct Group;
  std::unique_ptr<Group> group_;
  int group_rows_ = 0;
  double warm_hold_ms_ = 0;      // XEN_DS_WARM_STOP_DECODE (warm_hold.hpp): pause of the warm read per decode step; 0 = off
  bool in_prompt_ = false;       // inside prompt(): its steps are not decode steps
  bool warm_held_ = false;       // the first pause was logged
  int64_t stream_reserve_ = 0;  // the VRAM per card the load kept out of the hot set for the stream (0: stream off)
  GroupStats gst_;
  struct PrefixCache;
  void kv_tier_prepare_write(int slot, int64_t pos0, int64_t tokens);
  // Throws when positions [pos0, pos0 + tokens) of the slot have no KV pages: the kernels would write them to page 0.
  void kv_check_held(int slot, int64_t pos0, int64_t tokens) const;
  void prefix_upload_pages();
  const int32_t *prefix_page_row(int layer, int slot) const;  // the slot's row of the host page table. nullptr = fixed layout
  void prefix_copy_stage_state(int slot, std::vector<uint8_t> &buf, bool save);
  void prefix_copy_stage_kv_ram(int slot, int64_t pos, std::vector<uint8_t> &buf, bool save);
  struct StoreBuf {  // one paged buffer of a card
    void *base;
    size_t page_bytes;
    int ratio;  // tokens per compressed row
  };
  std::vector<StoreBuf> store_bufs(int card) const;
  Model &store_stage(int stage);
  std::shared_ptr<PrefixCache> prefix_;
  std::shared_ptr<CsaKvTierRuntime> kv_tier_;
};

}  // namespace xenithium::arch::deepseek41
