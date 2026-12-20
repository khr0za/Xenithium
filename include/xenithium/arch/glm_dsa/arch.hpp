// Xenithium · arch module "glm_dsa": GLM-5.3 (GGUF arch glm-dsa), served from GGUF UD-IQ1_M / IQ shards.
//
// The model folder (`xenithium-bake gguf-pack-glmdsa`): config.json, trunk-NN.safetensors with every non-expert
// tensor of trunk blocks 0..77 + token_embd, output, output_norm under their GGUF names (shape = GGUF dims reversed
// = [out][in]; matrices BF16, vectors F32), and native/XIQ.json, the manifest of the routed experts
// (layers 3..77), which stay in the GGUF shards. Block 78 (MTP) is not loaded in this build.
//
// Model: 78 trunk layers, hidden 6144, vocab 154,880, plain pre-norm residual (RMSNorm, eps 1e-5).
// Attention (every layer): MLA (64 heads, q_lora_rank 2048, kv_lora_rank 512, qk_nope 192, qk_rope 64, v_dim 256,
// RoPE base 8,000,000, normal paired RoPE) + DSA lightning indexer (32 heads x 128, LayerNorm, RoPE + Walsh-Hadamard,
// top-2048, full indexer on layers 0, 1, 2, 6, 10, ..., 74 and shared top-k on the rest).
// FFN: dense SwiGLU (inner 12,288) on layers 0..2, MoE on layers 3..77 (256 routed experts, top-8, inner 2,048,
// 1 ungated shared expert, sigmoid router with selection bias exp_probs_b, normalized weights x 2.5, unclamped SwiGLU).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::glm_dsa {

struct MoeDims {
  int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
  float route_scale = 0, route_floor = 0, act_clamp = 0;
  bool route_bias = true;
  bool shared_gate = false;
};

struct MlaDsaDims {
  int hidden = 0, heads = 0, q_rank = 0, latent = 0, qk_dim = 0, v_dim = 0, rope_dims = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0;
  float eps = 1e-5f, idx_eps = 0, rope_base = 8000000.0f;
  int qk_nope() const { return qk_dim - rope_dims; }
};

struct Config {
  // trunk
  int hidden = 0;
  int layers = 0;  // trunk layers (78; MTP block 78 is not counted)
  int64_t vocab = 0;
  double rms_eps = 0;
  double idx_ln_eps = 0;
  int dense_layers = 0;  // first_k_dense_replace (3)
  int inter = 0;         // dense SwiGLU intermediate size (12,288)

  // MoE
  int experts = 0, topk = 0, moe_inter = 0, shared_experts = 0;
  double route_scale = 0;  // routed_scaling_factor (2.5)
  double route_floor = 0;  // router_norm_floor (6.103515625e-5)

  // MLA + DSA
  int heads = 0, q_rank = 0, latent = 0, qk_dim = 0, v_dim = 0, rope_dims = 0;
  double rope_base = 0;
  int64_t max_position_embeddings = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0;
  std::vector<bool> indexer_full;  // [layers]: true = full indexer layer, false = reuses previous full layer's top-k

  int64_t bos = -1, eos = -1, eot = -1, eom = -1;

  bool is_indexer_full(int layer) const { return layer >= 0 && layer < layers && indexer_full[static_cast<size_t>(layer)]; }
  int full_indexer_layers() const;
  int moe_slot(int layer) const { return layer >= dense_layers && layer < layers ? layer - dense_layers : -1; }
  int moe_layers() const { return layers - dense_layers; }
  int shared_inter() const { return shared_experts * moe_inter; }
  int qk_nope() const { return qk_dim - rope_dims; }
  int q_width() const { return heads * qk_dim; }       // attn_q_b rows (16,384)
  int v_width() const { return heads * v_dim; }        // attn_output columns (16,384)
  int kv_a_width() const { return latent + rope_dims; }  // attn_kv_a_mqa rows (576)

  MoeDims moe_dims() const;
  MlaDsaDims mla_dims() const;

  static Config parse(const model::ModelConfig &mc);
  static Config from_text(const json::Value &t);
  Config truncated(int n) const;
};

std::vector<model::DenseSpec> dense_plan(const Config &c, const model::Checkpoint &ck, const model::DeployParams &p);

// Per-card KV + indexer cache bytes for one sequence slot of `context` tokens.
int64_t slot_state_bytes(const Config &c, int64_t context);

std::string block_name(int layer, const std::string &rest);

inline constexpr const char *kXiqManifest = "native/XIQ.json";

struct LayerTypes {
  std::string gu, dn;
};
std::vector<LayerTypes> read_layer_types(const std::string &dir, int moe_layers);

int64_t expert_bytes_per_card(const Config &c, const std::string &dir, int cards);

model::ArchEntry entry();

}  // namespace xenithium::arch::glm_dsa
