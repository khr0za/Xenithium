// Xenithium · glm_dsa (GLM-5.3 744B) device model on 2, 4, or 8 cards (TP2 / TP4 / TP8):
// load, sequence states, and decode / prompt steps through all 78 trunk layers.
//
// A step carries 1..32 rows of one sequence at consecutive positions, or one row of each of 2..kMaxSlots sequences
// (step_slots):
//   embed                                   ids -> single residual stream res[rows][6144] (LmHead)
//   per layer l = 0..77:
//     x = rmsnorm(res, attn_norm) -> MLA + DSA attention -> y (all-reduced across TP cards)
//     res += y; x = rmsnorm(res, ffn_norm) -> dense SwiGLU (l < 3) or MoE + shared (l >= 3) -> y (all-reduced)
//     res += y
//   out = rmsnorm(res, output_norm) -> vocab-parallel lm_head -> cross-card greedy pick (LmHead)
//
// Every routed expert has one resident GGUF IQ shard per rank. Reject a partial load.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::load {
class DenseStore;
}

namespace xenithium::arch::glm_dsa {

inline constexpr int kMaxCards = 8;
inline constexpr int kMaxSlots = 16;

class LmHead;

struct ModelOptions {
  int64_t context = 4096;          // tokens per sequence slot (rounded up to 64)
  int slots = 1;                   // concurrent sequence slots (1..kMaxSlots)
  int step_rows_cap = 32;          // max rows per step (1..32)
  int64_t hot_bytes_per_card = -1; // VRAM budget for hot routed experts per card (-1 = free - reserve)
  double reserve_gib = 0.25;
  bool graphs = true;
  int threads = 16;
  int layers = 0;                  // 0 = all 78 trunk layers; > 0 = truncated development load
  int dense_bytes = 1;             // 1 = int8 per-row dense weights, 2 = bf16
  double min_mem_avail_gib = 0;    // 0 = no check (TP8 fits most or all of UD-IQ1_M in VRAM)
};

struct ModelLoadStats {
  double dense_s = 0, experts_s = 0, total_s = 0;
  std::array<uint64_t, kMaxCards> dense_bytes{};
  std::array<int64_t, kMaxCards> hot_bytes{};
  int64_t hot_experts = 0, cold_experts = 0;
  uint64_t cold_bytes = 0;
  uint64_t slot_bytes = 0;
  double free_after_dense_gib = 0;
};

struct StepTimes {
  double submit = 0;
  double wait = 0;
};

class Model {
  struct WaitFloor {
    WaitFloor() { kernels::wait_floor_defaults(); }
  } wait_floor_;

 public:
  Model(const l0::Loader &loader, Fabric &fab, const std::string &model_dir, const ModelOptions &opt);
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  ~Model();

  void drain();

  const Config &config() const { return cfg_; }
  const ModelLoadStats &load_stats() const { return ls_; }
  int64_t capacity() const { return cap_; }
  int cards() const { return nc_; }
  int slots() const { return slots_; }
  int64_t position(int slot = 0) const { return pos_[slot]; }
  int step_rows_cap() const { return step_cap_; }

  void begin_sequence(int slot = 0);
  void step(const int32_t *tokens, int rows, int slot = 0);
  void step_slots(const int *slot, const int32_t *tokens, int n);
  void prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot = 0);

  std::vector<int32_t> tokens(int rows);
  void logits(int rows, std::vector<float> &out);

  bool cards_agree();
  uint32_t wire_errors() const;
  const StepTimes &times() const { return t_; }

  struct HitStats {
    uint64_t decode_steps = 0, decode_picks = 0, decode_hot = 0;
    uint64_t prompt_steps = 0, prompt_picks = 0, prompt_hot = 0;
  };
  const HitStats &hit_stats() const { return hit_; }
  void reset_hit_stats() { hit_ = HitStats{}; }
  static HitStats hit_delta(const HitStats &now, const HitStats &before);
  static std::string hit_line(const HitStats &h);

 private:
  struct Card;
  struct Sets;
  void submit_step(int rows, int64_t bound, int seg_rows = 0, bool output = true);
  void run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows, bool output = true);
  void run_graph(int64_t need);
  struct Graphs;
  std::unique_ptr<Graphs> graphs_;

  Fabric &fab_;
  ModelOptions opt_;
  Config cfg_;
  model::Checkpoint ck_;
  ModelLoadStats ls_;
  StepTimes t_;
  int nc_ = 8;
  int slots_ = 1;
  int64_t cap_ = 0, pos_[kMaxSlots] = {};
  int step_cap_ = 32;
  std::unique_ptr<load::DenseStore> dense_;
  std::unique_ptr<LmHead> head_;
  std::unique_ptr<Sets> sets_;
  std::unique_ptr<common::IqExpertStore> experts_;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> set_mem_;
  int32_t *seg_pin_ = nullptr;
  int pair_parity_ = 0, moe_parity_ = 0;
  HitStats hit_;
};

}  // namespace xenithium::arch::glm_dsa
