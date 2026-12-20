// Xenithium · deepseek4 attention on the host: exact fp32 reference of DeepSeek-V4-Flash-0731 attention
// (llama.cpp src/models/deepseek4.cpp): per-head Q RMSNorm, ratio-0 raw SWA (128), ratio-4 overlap CSA + 64-head LID
// indexer with APE, ratio-128 HCA with APE, inverse RoPE, grouped wo_a + wo_b.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::deepseek4 {

class HostAttn {
 public:
  HostAttn(const model::Checkpoint &ck, const Config &cfg, int threads);
  void reset();
  // One position of `layer`: x fp32 [hidden] (attn_norm applied) -> out fp32 [hidden].
  void step(int layer, const float *x, float *out);
  double load_s() const { return load_s_; }
  size_t weight_bytes() const { return bytes_; }

 private:
  struct LayerW {
    const float *q_a = nullptr, *q_norm = nullptr, *q_b = nullptr;
    const float *kv = nullptr, *kv_norm = nullptr, *sinks = nullptr;
    const float *o_a = nullptr, *o_b = nullptr;
    const float *c_kv = nullptr, *c_gate = nullptr, *c_ape = nullptr, *c_norm = nullptr;
    const float *iq_b = nullptr, *iproj = nullptr;
    const float *ic_kv = nullptr, *ic_gate = nullptr, *ic_ape = nullptr, *ic_norm = nullptr;
  };
  struct LayerState {
    int n = 0;
    std::vector<float> win;        // [128][512] roped raw KV window (ring by pos % 128)
    std::vector<float> comp_kv;    // [n_comp][512] roped compressed KV rows (CSA or HCA)
    std::vector<float> comp_ik;    // [n_comp][128] roped compressed LID keys (CSA only)
    // Overlap / open-block buffers
    std::vector<float> open_kv, open_sc;    // CSA: [4][1024], HCA: [128][512]
    std::vector<float> prev_kv, prev_sc;    // CSA: [4][512] (first half of previous 4-token block)
    std::vector<float> iopen_kv, iopen_sc;  // LID: [4][256]
    std::vector<float> iprev_kv, iprev_sc;  // LID: [4][128]
    bool has_prev = false;
  };

  void load_layer(int layer);
  const float *tensor(int layer, const std::string &rest, size_t numel);

  const model::Checkpoint &ck_;
  Config cfg_;
  kernels::CsaRope rope_plain_, rope_comp_;
  int threads_ = 8;
  std::vector<std::vector<std::vector<float>>> buf_;
  std::vector<LayerW> w_;
  std::vector<bool> loaded_;
  std::vector<LayerState> st_;
  double load_s_ = 0;
  size_t bytes_ = 0;
};

}  // namespace xenithium::arch::deepseek4
