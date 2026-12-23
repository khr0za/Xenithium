// Changed by khr0za.
// Xenithium · Mistral 5 NemoChonk-Nano-95B-A7B-Preview multi-card model (TP=2 or 4 on Arc Pro B70).
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/common/side_copy.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/kernels.hpp"
#include "xenithium/arch/nemochonk/kv_extents.hpp"
#include "xenithium/arch/nemochonk/kv_pins.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/model/kv_bytes.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::nemochonk {

class ImageStore;  // vision.hpp

inline constexpr int kMaxCards = 4;  // two or four cards

enum class DraftHead { shared, int8, int4 };

struct ModelOptions {
  int64_t context = 32768;
  int slots = 2;
  int64_t kv_pool_tokens = -1;  // KV that the slots share, in tokens; -1 = what fits beside every expert, at least one context
  int prefill_chunk = 4096;
  int threads = 16;
  bool dense_int8 = true;    // per-row INT8 quantization for dense trunk GEMMs (halves dense VRAM & BW)
  bool lm_head_int8 = true;  // per-row INT8 quantization for LM head (halves LM head VRAM & BW)
  DraftHead draft_head = DraftHead::shared;  // independent draft-only output rows
  bool kv_int8 = true;       // per-token INT8 DSA KV + indexer K cache (~5.1 KiB/tok vs 10 KiB/tok BF16)
  bool wire_bf16 = true;     // BF16 all-reduce wire (halves PCIe exchange bytes)
  bool graphs = true;        // SYCL command_graph replay for decode/verify steps
  bool mtp = true;           // load and enable 1-layer depth-3 MTP speculative drafter if present in checkpoint
  int mtp_depth = 3;         // speculative draft depth (1..3)
  int64_t hot_experts = 0;   // total routed experts in VRAM across all MoE layers (0 = auto: fit as many as possible)
  double reserve_gib = 0.75; // per-card VRAM headroom kept free when auto-sizing hot experts
  bool store = false;        // the KV store copies pages and snapshots beside the step loop
  size_t later_bytes = 0;    // per card, for what the caller loads after the model (the image encoder)
  double snap_gib = 0.0;     // host RAM budget for prefix-cache recurrent-state snapshots (0 = off)
};

struct LoadStats {
  double total_s = 0;
  double dense_s = 0;
  double experts_s = 0;
  double vram_per_card_gib = 0;
  int64_t hot_experts = 0;
  int64_t total_experts = 0;
  double host_experts_gib = 0;
};

class Model {
 public:
  Model(const l0::Loader &loader, Fabric &fab, const std::string &model_dir, const ModelOptions &opt);
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  ~Model();
  void drain();  // waits until every queue on every card is idle

  const Config &config() const { return cfg_; }
  const LoadStats &load_stats() const { return stats_; }
  int slots() const { return slots_; }
  int64_t capacity() const { return cap_; }
  // The KV pool (KvExtents). kv_reserve may move the ranges of other slots.
  int64_t kv_pool_tokens() const { return kv_.pages() * KvExtents::kPage; }
  int64_t kv_free_tokens() const { return kv_.free() * KvExtents::kPage; }
  int64_t kv_held_tokens(int slot) const { return kv_.held(slot) * KvExtents::kPage; }
  bool kv_reserve(int slot, int64_t tokens);
  void kv_trim(int slot, int64_t tokens) { kv_.trim(slot, (tokens + KvExtents::kPage - 1) / KvExtents::kPage); }
  int prefill_chunk() const { return chunk_; }
  int cards() const { return nc_; }
  bool has_mtp() const { return mtp_loaded_; }
  int mtp_depth() const { return mtp_loaded_ ? mtp_depth_ : 0; }
  int max_verify_rows() const { return kMaxVerifyRows; }
  static constexpr int kMaxVerifyRows = 16;

  struct VerifySeg {
    int slot = 0;
    const int32_t *tokens = nullptr;
    int rows = 1;
  };
  struct AcceptSeg {
    int keep = 1;
    const int32_t *next = nullptr;
    int depth = 0;
  };

  void begin_sequence(int slot);
  // Prompts may name images after this: their ids map to rows of the store.
  void set_images(ImageStore *images) { images_ = images; }
  ImageStore *images() const { return images_; }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next_tok = -1);
  // The same call in parts: prefill_begin, then prefill_advance(blocks) until it returns true. Steps of other slots may
  // run between the parts. One block hands only R to the next, and a step writes only R's first kMaxVerifyRows rows:
  // each part keeps those.
  void prefill_begin(int slot, const int32_t *tokens, int n, int32_t next_tok);
  bool prefill_advance(int blocks);
  void prefill_abort() { pf_.slot = -1; }
  int32_t prefill_pick();
  void prefill_logits(std::vector<float> &row);

  void step(const std::vector<int> &slots, const int32_t *tokens);
  void picks(int rows, int32_t *out);
  void logits(int rows, std::vector<float> &out);
  int cand_tiles() const { return arch::HeadCands::max_tiles(); }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals);

  // MTP speculative decoding API (active when has_mtp() == true).
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t);
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth);
  void verify_batch(const std::vector<VerifySeg> &segs);
  std::vector<std::vector<int32_t>> accept_batch(const std::vector<AcceptSeg> &acc);

  // Prefix cache API (snapshots of GDP recurrent state + MTP last_h; DSA KV stays in-place or D2D-forked).
  int snap_capacity() const { return snap_cap_; }
  size_t snap_card_bytes() const { return snap_card_bytes_; }
  int snap_save(int slot);
  void snap_restore(int slot, int id);
  void snap_fork(int dst, int src, int id);
  void snap_free(int id);
  // The KV store's bytes (kv_store.cpp); only with ModelOptions::store.
  bool store_on() const { return pins_ != nullptr; }
  std::string store_layout() const;
  size_t kv_page_bytes() const;
  std::vector<model::KvRun> store_runs(int card, int slot, int page0, int n) const;
  std::function<void()> store_fence() { return side_copy_->fence(); }
  void store_read(const std::vector<model::KvRun> &from, char *to);
  void store_write(const std::vector<model::KvRun> &to, const char *from);
  model::SnapBytes snap_bytes_of(int id);
  model::SnapBytes snap_new();  // for bytes from the store; snap_set_meta() once they are there
  static constexpr size_t kSnapMetaBytes = sizeof(int64_t);
  void snap_set_meta(int id, const std::string &meta);
  bool snap_live(int slot) const;
  void resume(int slot);

 private:
  struct CardMem;
  struct LayerWeights;
  struct MtpWeights;
  struct Scratch;

  void load_weights(const l0::Loader &loader, const std::string &model_dir, DraftHead draft_head);
  void alloc_state_and_scratch();
  void alloc_kv(const l0::Loader &loader, size_t expert_bytes);
  size_t kv_base(int slot) const { return static_cast<size_t>(kv_.base(slot) * KvExtents::kPage); }  // the slot's row of position 0
  int32_t kv_page(int slot) const { return static_cast<int32_t>(kv_.base(slot)); }
  void exchange_index_rows(int rows, bool decode);
  void run_blocks(int rows, bool is_prefill, int prefill_slot, int64_t pos0,
                  int64_t decode_grid_len, int verify_n_segs = 0, int verify_seg_rows = 0,
                  size_t first = 0, size_t count = SIZE_MAX);
  size_t part_state_bytes() const { return static_cast<size_t>(kMaxVerifyRows) * cfg_.num_residuals * cfg_.hidden * sizeof(bf16); }
  void run_head(int rows, int last_row_only, bool save_prefill_h = false, int save_last_slot = -1, bool save_verify_h = false);
  void run_mtp_prefill_kv(int slot, int64_t pos0, int rows, const int32_t *next_tokens, bool from_last_h = false);
  void run_mtp_step(int rows, bool kv_only, int lm_rows, const int32_t *const d_lm_gather[kMaxCards],
                    const bf16 *const h_in[kMaxCards], const int32_t *const tok_in[kMaxCards],
                    int out_buf, int64_t decode_grid_len, int draft_pass, int fixed_slot, bool use_noise);
  void gemm_card(int c, int rows, const bf16 *x, const kernels::DenseWeights &w, float *y_f32, bf16 *y_b16 = nullptr);
  sycl::event gemm_card_ev(int c, int rows, const bf16 *x, const kernels::DenseWeights &w, float *y_f32, bf16 *y_b16 = nullptr);
  void ensure_index_scores();
  std::pair<sycl::event, sycl::event> run_experts(int c, int rows, const uint8_t *const *w1_data, const uint8_t *const *w1_scale,
                                                  const uint8_t *const *w2_data, const uint8_t *const *w2_scale, float *out);
  // out = the cards' sum of part, on every card; the members name each card's buffers.
  void graph_room();
  sycl::event all_reduce(int rows, int n, float *CardMem::*part, bf16 *CardMem::*out);
  struct SplitSum;  // one sum over the cards of a prompt's rows: every card's queues, partial, result and lane
  SplitSum split_sum(int rows, int n, float *CardMem::*part, bf16 *CardMem::*out);
  void pack_experts(int c, int rows);
  sycl::event sum_experts(int c, int rows, const uint8_t *const *w2_data, const uint8_t *const *w2_scale);
  void route_experts(int c, int rows, const LayerWeights &lw);
  void write_mixer_read_ffn(int c, int rows, const LayerWeights &lw);
  void shared_expert(int c, int rows, const LayerWeights &lw, float *out);
  void run_moe_beside_sums(int rows, size_t block);
  void link_cards(int max_rows);
  void mtp_fuse(int rows, const int32_t *const tok_in[kMaxCards], const bf16 *const h_in[kMaxCards]);
  void wait_meta_evs();

  bool prof_ = false;
  struct ProfBucket {
    const char *name;
    double ms = 0.0;
    int calls = 0;
  };
  void prof_rec(int bucket, sycl::event ev);
  void prof_flush(const char *tag, int rows, int64_t pos, std::chrono::steady_clock::time_point t0);
  std::vector<std::pair<int, sycl::event>> prof_evs_;
  LaunchLog prof_log_;

  const l0::Loader &loader_;
  Fabric &fab_;
  Config cfg_;
  int nc_ = 2;
  int slots_ = 2;
  int64_t cap_ = 32768;
  int chunk_ = 256;
  int threads_ = 16;
  LoadStats stats_;

  // Host-pinned token embeddings [vocab][hidden] BF16 (read by embed_gather over PCIe: tiny per step)
  bf16 *embed_host_ = nullptr;
  // Host-pinned step/prefill metadata (event-tracked so host never overwrites in-flight H2D copies)
  int32_t *h_prefill_tokens_[2] = {};
  int32_t *h_mtp_tokens_[2] = {};
  int prefill_tok_parity_ = 0;
  int mtp_prefill_tok_parity_ = 0;
  std::vector<sycl::event> h_prefill_tok_evs_[2];
  std::vector<sycl::event> h_mtp_tok_evs_[2];
  std::vector<sycl::event> h_meta_evs_;
  int32_t *h_tokens_ = nullptr;
  int32_t *h_slots_ = nullptr;
  int32_t *h_kv_pages_ = nullptr;  // each row's slot as its first KV page: the kernels address page x kPage + position
  int64_t *h_positions_ = nullptr;
  int32_t *h_seg_slots_ = nullptr;
  int32_t *h_seg_keep_ = nullptr;
  int32_t *h_gather_rows_ = nullptr;
  int32_t *h_lm_gather_ = nullptr;
  int32_t *h_slots_chain_ = nullptr;
  int32_t *h_kv_pages_chain_ = nullptr;
  int64_t *h_positions_chain_ = nullptr;  // [8 * kMaxVerifyRows] (per chained MTP depth)
  int32_t *h_seg_recs_ = nullptr;         // [kMaxVerifyRows * kSegRec] for coupled draft_gumbel
  kernels::DraftNoiseRec *h_noise_ = nullptr;
  float *h_logits_ = nullptr;             // pinned [kMaxVerifyRows * vocab] for fast full-row D2H copy
  bool noise_any_ = false;
  std::unique_ptr<arch::HeadCands> cands_;

  std::vector<int64_t> pos_;  // [slots]
  struct {
    int slot = -1;  // -1: no call in parts
    std::vector<int32_t> tokens;
    int32_t next = -1;
    size_t block = 0;  // the next one
    std::chrono::steady_clock::time_point t0;
  } pf_;
  KvExtents kv_;
  int64_t kv_pool_opt_ = -1, kv_moves_ = 0;
  std::vector<bool> mtp_needs_prev_;  // [slots] refresh MTP KV row (pos-1) on next prefill after cache resume/restore
  struct SnapEntry {
    bool used = false;
    int64_t pos = 0;
    uint8_t *host_buf[kMaxCards] = {};
    std::shared_ptr<void> lease = std::make_shared<char>();  // the KV store holds a copy while it reads the buffers
  };
  int snap_slot();  // a snapshot id that nothing uses, with its buffers; -1 = none
  struct KvBuf {
    uint8_t *at;
    size_t row_bytes;
    bool mtp;
  };
  std::array<std::vector<KvBuf>, kMaxCards> kv_bufs_;  // [card]: every KV buffer, [kv_pool_tokens] rows each
  void kv_move(const std::vector<KvExtents::Move> &moves);  // submits the copies
  template <class F>
  void with_runs(const std::vector<model::KvRun> &named, F &&copy);
  std::unique_ptr<SideCopy> side_copy_;
  std::unique_ptr<KvPins> pins_;
  std::vector<SnapEntry> snaps_;
  int snap_cap_ = 0;
  size_t snap_card_bytes_ = 0;
  double snap_gib_ = 0.0;
  std::vector<int> verify_slots_;
  std::vector<int64_t> verify_pos0_;
  int verify_seg_rows_ = 0;
  int last_rows_ = 0;
  int last_pick_row_ = 0;

  std::unique_ptr<CardMem> card_[kMaxCards];
  int wire_parity_ = 0;
  int rows_wire_parity_ = 0;
  uint32_t split_seq_ = 0;
  uint32_t index_seq_ = 0;  // advances only on exchanges of replicated indexer rows

  struct Graphs;
  std::unique_ptr<Graphs> graphs_;
  bool dense_int8_ = true;
  bool lm_head_int8_ = true;
  bool kv_int8_ = true;
  bool wire_bf16_ = true;
  bool use_graphs_ = true;
  bool mtp_opt_ = true;
  bool mtp_loaded_ = false;
  int mtp_depth_ = 3;
  int64_t hot_experts_opt_ = 0;
  double reserve_gib_ = 0.75;
  size_t later_bytes_ = 0;
  bool store_ = false;
  ImageStore *images_ = nullptr;
};

}  // namespace xenithium::arch::nemochonk
