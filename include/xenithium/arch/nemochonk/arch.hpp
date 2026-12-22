// Xenithium · arch module "nemochonk": Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
// Hybrid Gated DeltaProduct (GDP) linear attention + DeepSeek Sparse MQA (DSA, NoPE) +
// 3-stream Wide Residual + Clamped Squared-ReLU Dense FFN / Latent Shortcut MXFP4 MoE.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::nemochonk {

struct BlockSpec {
  int block_idx = 0;
  int mixer_sublayer = 0;  // sublayer index in consolidated safetensors (layers.<idx>.*)
  int ffn_sublayer = -1;   // sublayer index for FFN/MoE weights (-1 if none)
  bool is_linear = false;  // true = GDP ('M'), false = DSA MQA ('*')
  bool has_ffn = false;
  bool is_moe = false;     // true = Latent Shortcut MoE ('E'), false = Dense FFN ('-')
  bool has_indexer = false;
  int linear_idx = -1;     // index among GDP layers (0..31)
  int attn_idx = -1;       // index among DSA attention layers (0..7)
  int moe_idx = -1;        // index among MoE layers (0..27)
};

struct Config {
  int hidden = 0;          // dim = 3072
  int n_sublayers = 0;     // n_layers = 72
  int head_dim = 0;        // 256
  int dense_inter = 0;     // hidden_dim = 12288
  int q_heads = 0;         // n_heads = 16
  int kv_heads = 0;        // n_kv_heads = 1
  double norm_eps = 1e-5;
  int64_t vocab = 0;       // 262144
  int64_t max_positions = 1048576;
  bool tied_embeddings = false;
  double clamp_scale = 16.0;  // squared_relu_tanh_clamp_scale

  // Wide residual
  int num_residuals = 3;
  double max_forget = 0.1;

  // GDP linear attention
  int gdp_qk_heads = 24;
  int gdp_v_heads = 24;
  int gdp_qk_dim = 128;
  int gdp_v_dim = 64;
  int gdp_conv_kernel = 4;
  int gdp_householder = 3;

  // DSA sparse MQA
  int dsa_topk = 2048;
  int dsa_idx_heads = 4;
  int dsa_idx_dim = 128;
  double dsa_norm_eps = 1e-6;

  // Latent Shortcut MoE (MXFP4)
  int num_experts = 512;
  int topk = 10;
  double routed_scale = 3.16;
  int moe_inter = 4096;
  int shared_inter = 4096;
  int latent_dim = 768;
  bool router_bias_score = true;

  std::string hybrid_pattern;
  std::vector<BlockSpec> blocks;
  int n_linear = 0;
  int n_attn = 0;
  int n_moe = 0;
  int n_dense_ffn = 0;

  // MTP speculative drafter (1-layer DSA + MXFP4 Shortcut MoE)
  bool has_mtp = false;
  int mtp_depth = 3;

  int64_t bos = 1;
  std::vector<int64_t> eos = {2};

  static bool is_nemochonk(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);
};

model::ArchEntry entry();

}  // namespace xenithium::arch::nemochonk
