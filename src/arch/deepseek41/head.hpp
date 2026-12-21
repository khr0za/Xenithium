// Xenithium · deepseek41 ends of a decode step on each card: the embedding into the 4 residual streams, and the head
// (the lagged collapse: the streams weighted by the last FFN mix's pre -> output_norm; lm_head; greedy
// pick over both cards' vocabulary halves).
#pragma once

#include "dspark_gpu.hpp"
#include <array>
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::deepseek41 {

// Host-side bit-exact BF16 row gather from Socket-1 pinned token_embd.weight into contiguous staging (defined in arch.cpp).
void gather_stage1_embed_rows(const uint16_t *table, int64_t vocab, int hidden,
                              const int32_t *ids, int rows, uint16_t *dst);

class Head {
 public:
  static constexpr int kRows = kernels::kStepRows64;  // rows of every per-step buffer
  static constexpr int kLanes = 2;                    // PP2 double-buffered microbatch lanes
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    bf16 *res = nullptr;      // [kRows][streams][hidden]: the residual streams (the model's mHC state)
    bf16 *out = nullptr;      // [kRows][hidden]: the normed collapse, lm_head's input
    float *logits = nullptr;  // [kRows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    kernels::PickWire wire;
  };
  struct Events {  // the last launch of each stage, per card (profiling)
    sycl::event embed, norm, lm, chunks, pick;
  };

  Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, bool drafter = false);
  Head(const Head &) = delete;
  Head &operator=(const Head &) = delete;
  ~Head();
  friend class DSparkGpu;
  std::unique_ptr<DSparkGpu> spark;

  // The caller must have completed the previous embed before reusing these pinned ids.
  void set_ids(const int32_t *ids, int rows);
  // Each stage submits on both cards and returns without waiting.
  void embed(int rows);
  // ids stay pinned through completion. Group rows go directly into the layer-major residual.
  void embed_group(int c, const int32_t *ids, int rows, bf16 *res);
  // out = rmsnorm(sum_s prev[c].pre[s] x stream s) x output_norm (mhc_collapse); prev[c]: card c's mix of the last FFN
  void final_norm(int rows, const kernels::MhcShape &shape, const kernels::MhcMix *const *prev);
  std::vector<float> embedding(int id) const;
  bool stage1_host_embed() const { return stage1_host_embed_; }
  const bf16 *embed_stage_host() const { return embed_stage_host_; }
  void gather_stage1_embed(const int32_t *ids, int rows) const;
  void project_draft(const std::vector<std::vector<float>> &rows);
  void lm_pick(int rows, bool exact_full = false);
  void wait();
  std::vector<int32_t> tokens(int card, int rows);
  // Pointer to Model::in_prompt_ so 1-arg lm_pick callers (e.g. prompt groups) stay full-vocab exact during prompts.
  void set_exact_flag(const bool *flag) { exact_flag_ = flag; }
  bool screen_enabled() const { return screen_.enabled; }
  int screen_max_rows() const { return screen_.enabled ? screen_.max_rows : 0; }
  int screen_tiles_per_part() const { return screen_.tiles_per_part; }
  int max_cand_tiles() const { return screen_.enabled ? screen_.tiles_per_part : cand_.max_t; }
  bool will_screen(int rows, bool exact_full = false) const;
  bool lane_screened(int ln) const { return cand_.lane_screened[static_cast<size_t>(ln & 1)]; }
  int lane_rows(int ln) const { return cand_.lane_rows[static_cast<size_t>(ln & 1)]; }
  int lane_tiles_per_row(int ln) const { return cand_.lane_tiles[static_cast<size_t>(ln & 1)]; }
  void note_lane_step(int ln, int rows, bool screened, int tiles_per_row);
  void reset_lanes();
  // Read logits for single-stage (prefix_rows == 0) or PP2 two-microbatch steps (lane 0 prefix + active lane suffix).
  // Screened lanes scatter already-pinned rescored candidates with zero GPU stall; unscreened lanes use parallel pinned DMA.
  void read_logits(int rows, int prefix_rows, const float *const *prefix_dev, std::vector<float> &out);
  // Sampled top-T candidate tiles per part and card (bf16-rounded values, global ids), zero-stall on screened lanes.
  int cand_tiles(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals,
                 const float *const *dev_logits = nullptr, int ln = -1);
  int cand_tiles_pp2(int rows, int prefix_rows, const float *const *prefix_dev, int T,
                     std::vector<int32_t> &ids, std::vector<float> &vals);
  // The pick wire's error word; capture: the first timed-out pick's record (comm/wire.hpp, kWireCapWords words), read
  // with it.
  uint32_t wire_error(int c, uint32_t *capture = nullptr);

  int lane = 0;
  bf16 *res(int c) const { return cards_[c].res + lane * lane_stride_; }
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  int vocab_per_card() const { return vpc_; }
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }

 private:
  struct ScreenCard {
    kernels::DenseWeights lm2;
    void *codes = nullptr;
    float *scales = nullptr;
  };
  struct ScreenState {
    bool enabled = false;
    int tiles_per_part = 0;
    int parts = 1;
    int max_rows = kernels::kStepRows32;
    std::vector<ScreenCard> cards;
  };
  struct CandCard {
    void *sel_scratch = nullptr;
    std::array<int32_t *, kLanes> tiles{};
    std::array<float *, kLanes> vals{};
  };
  struct CandState {
    int parts = 1;
    int max_t = kernels::kHeadTilesMax;
    int max_per_row = 0;
    std::vector<CandCard> cards;
    int32_t *host_tiles = nullptr;  // pinned [kLanes][cards][kRows][max_per_row]
    float *host_vals = nullptr;     // pinned [kLanes][cards][kRows][max_per_row][16]
    std::array<bool, kLanes> lane_screened{};
    std::array<int, kLanes> lane_rows{};
    std::array<int, kLanes> lane_tiles{};
  };

  int32_t *cand_host_tiles(int ln, size_t c) const;
  float *cand_host_vals(int ln, size_t c) const;
  void read_dev_parallel(int dst_r0, int n_rows, const float *const *dev_ptrs, std::vector<float> &out);
  int cand_tiles_into(int ln, int rows, int T, const float *const *dev_logits, int dst_r0,
                      std::vector<int32_t> &ids, std::vector<float> &vals);

  size_t lane_stride_ = 0;
  Fabric &fab_;
  int hidden_ = 0, streams_ = 0, vpc_ = 0;
  int64_t vocab_ = 0;
  bool stage1_host_embed_ = false;
  std::vector<const bf16 *> embed_;   // [card]: pinned host table (Socket 0 on Stage 0/TP8, Socket 1 on PP2 Stage 1 DSpark)
  bf16 *embed_stage_host_ = nullptr;  // Socket-1 pinned host staging [kRows][hidden] for PP2 Stage 1 DSpark DMA
  std::vector<const float *> norm_;   // [card]: output_norm fp32 [hidden]
  std::vector<kernels::DenseWeights> lm_;  // [card]: this card's vocabulary rows
  std::vector<Card> cards_;
  std::vector<Events> ev_;
  int32_t *ids_host_ = nullptr;
  uint64_t *socket_keys_ = nullptr;  // after the IDs in the same pinned page
  const bool *exact_flag_ = nullptr;
  ScreenState screen_;
  CandState cand_;
  float *full_host_ = nullptr;        // lazily allocated pinned [cards][kRows][vpc_] for unscreened read_logits
};

}  // namespace xenithium::arch::deepseek41
