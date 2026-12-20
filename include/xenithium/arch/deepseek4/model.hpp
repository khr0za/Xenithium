// Xenithium · deepseek4 (DeepSeek-V4-Flash-0731) whole model on 2, 4, or 8 cards (TP2/TP4/TP8): the load, the
// sequences' states and one decode step through every layer.
//
//   embed                                            ids -> 4 residual streams (Head)
//   per layer l = 0..42:
//     mHC pre (hc_attn, non-lagged, attn_norm)       -> x; DS4 attention (SWA / CSA-4+LID / HCA-128) -> y
//     mHC post (A_l) + pre (hc_ffn, ffn_norm)        -> x; MoE (6 routed + 1 shared) -> y
//     mHC post (F_l)
//   hc_head (output_hc_*) + output_norm -> lm_head -> greedy pick (Head)
//
// Attention: host_attention defaults to true (exact fp32 reference of SWA / overlap CSA-4+LID / HCA-128 with per-head
// Q RMSNorm). Device CSA-4/HCA-128 kernels are tracked under TODO(deepseek4-device-attn).
// Hash routing: layers 0..2 use ffn_gate_tid2eid; device moe_decode override is tracked under TODO(deepseek4-hash-route).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::load {
class DenseStore;
}
namespace xenithium::arch::common {
class IqExpertStore;
}

namespace xenithium::arch::deepseek4 {

inline constexpr int kMaxCards = 8;
inline constexpr int kMaxSlots = 16;

class Head;
class HostAttn;

struct MoeCpuOptions {
  std::string mode = "auto";
  int threads = 8;
  int pct = 100;
  int min_cold = 1;
  int timeout_ms = 100;
};

struct ModelOptions {
  int64_t context = 4096;
  int slots = 1;
  int step_rows_cap = 32;
  int64_t hot_bytes_per_card = -1;
  double reserve_gib = 3.5;
  std::string rank_file;
  MoeCpuOptions moe_cpu;
  common::ExchangeOptions exchange;
  // Default true until device CSA-4/HCA-128 + per-head Q RMSNorm kernels are implemented.
  bool host_attention = true;
  std::string dump_dir;
  int threads = 16;
  double warm_gib = 61;
  int layers = 0;       // 0 = all 43 layers
  int dense_bytes = 1;  // 1 = int8, 2 = bf16
  double min_mem_avail_gib = 60;
};

struct ModelLoadStats {
  double dense_s = 0, experts_s = 0, total_s = 0;
  std::array<uint64_t, kMaxCards> dense_bytes{};
  std::array<int64_t, kMaxCards> hot_bytes{};
  int64_t hot_experts = 0, cold_experts = 0;
  uint64_t cold_bytes = 0;
  uint64_t slot_bytes = 0;
  double free_after_dense_gib = 0;
  std::string moe_cpu;
  std::string attention;
  std::string exchange = "off";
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
  bool recover_after_pool_timeout(int wait_ms);
  uint64_t pool_recoveries() const { return recoveries_; }
  void step(const int32_t *tokens, int rows, int slot = 0);
  void step_slots(const int *slot, const int32_t *tokens, int n);
  void prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot = 0);

  std::vector<int32_t> tokens(int rows);
  void logits(int rows, std::vector<float> &out);
  void route_ids(int rows, std::vector<int32_t> &ids);
  bool cards_agree();
  uint32_t wire_errors();
  std::string wire_captures();
  double gpu_span_ms() const;
  const StepTimes &times() const { return t_; }

  struct MoeCpuStats {
    uint64_t requests = 0, experts = 0, timeouts = 0;
    uint64_t slow = 0, late = 0, stolen = 0;
    bool steal = false;
    double busy_us = 0, max_us = 0;
  };
  MoeCpuStats moe_cpu_stats() const;
  bool moe_cpu_on() const { return cpu_on_; }
  common::ExpertExchange *exchange() { return exchange_.get(); }

  struct HitStats {
    uint64_t decode_steps = 0, decode_picks = 0, decode_hot = 0;
    uint64_t prompt_steps = 0, prompt_picks = 0, prompt_hot = 0;
  };
  const HitStats &hit_stats() const { return hit_; }
  void reset_hit_stats() { hit_ = HitStats{}; }
  static HitStats hit_delta(const HitStats &now, const HitStats &before);
  static std::string hit_line(const HitStats &h);

  void set_profiling(bool on) { profiling_ = on; }
  bool expert_hot(int slot, int expert) const;
  bool wait_warm(double max_s) const;
  uint64_t background_read_bytes() const;
  common::IqDirectStats direct_stats(bool take_max = false) const;

 private:
  struct Card;
  struct Sets;
  void submit_step(int rows, int64_t bound, int seg_rows = 0);
  void run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows);
  void submit_attention(int l, int rows, int64_t bound, int seg_rows);
  void host_attention(int l);
  void count_hits(int rows, uint64_t pool0, bool decode);
  void setup_moe_cpu();
  void setup_exchange(const std::vector<double> &rank);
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
  int64_t cap_ = 0, pos_[kMaxSlots] = {};
  int step_cap_ = 32;
  std::unique_ptr<load::DenseStore> dense_;
  std::unique_ptr<Head> head_;
  std::unique_ptr<Sets> sets_;
  std::unique_ptr<common::IqExpertStore> experts_;
  std::unique_ptr<HostAttn> hattn_;
  std::vector<std::unique_ptr<Card>> cards_;
  int32_t *seg_pin_ = nullptr;
  int pair_parity_ = 0, moe_parity_ = 0;
  bool cpu_on_ = false;
  uint32_t *hits_ = nullptr;
  std::unique_ptr<common::ExpertExchange> exchange_;
  std::vector<kernels::IqBlobLayout> iq_lay_;
  std::unique_ptr<kernels::MoeCpuPool> cpu_pool_[kMaxCards];
  kernels::MoeCpuLink cpu_link_[kMaxCards];
  uint64_t timeouts_cleared_ = 0;
  uint64_t recoveries_ = 0;
  bool profiling_ = false;
  std::set<std::string> dumped_;
  HitStats hit_;
  std::vector<int32_t> ids_host_;
  bool in_prompt_ = false;
};

}  // namespace xenithium::arch::deepseek4
