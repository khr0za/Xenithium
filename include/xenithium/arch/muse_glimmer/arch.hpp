// Changed by khr0za.
// Xenithium · arch module "muse_glimmer": Muse Glimmer 1.5 (HF model_type muse_glimmer), a dense decoder; text only.
//
// Served checkpoint: Muse-Glimmer-1.5-30B: 52 layers, hidden 6656, vocab 202048, 1,048,576 positions, every tensor BF16.
//   x = rms(embed[id])                                          (no weight)
//   x = x + post_attention_layernorm(attn(input_layernorm(x)))
//   x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))
//   logits = cap tanh(mult lm_head(norm(x)) / cap)              (final_logit_softcapping, output_multiplier)
// The four layer norms weigh by (1 + w), the final norm by w. The post norms have an eps of their own (post_norm_eps).
// Attention: 32 q / 2 kv heads x 128, q and k through a weightless RMS norm, q scaled by qk_scale_factor, out =
// o_proj(attn x sigmoid(gate_proj(x))). `layer_types`: a sliding layer attends the current token and sliding_window - 1
// before it with rotary over all 128 dims, a full layer attends everything without positions (layer_rope_theta 0).
// MLP: SwiGLU, inter 19968. Untied lm_head. The vision tower is vision_tower.hpp, loaded with XEN_VISION=1.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/arch.hpp"

namespace xenithium::arch::muse_glimmer {

struct Config {
  int hidden = 0;
  int layers = 0;
  int64_t vocab = 0;
  int64_t max_positions = 0;
  double rms_eps = 0, post_eps = 0;

  int q_heads = 0, kv_heads = 0, head_dim = 0;
  std::vector<bool> sliding;  // per layer: true = sliding window with rotary, false = everything, no positions
  int window = 0;             // tokens a sliding layer attends: the current one and window - 1 before it
  double rope_theta = 0;
  double q_scale = 1;

  int inter = 0;

  double logit_mult = 1, logit_cap = 0;

  int64_t bos = -1, pad = -1;
  std::vector<int64_t> eos;

  int full_layers() const;
  int sliding_layers() const { return layers - full_layers(); }
  int q_dim() const { return q_heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
};

inline constexpr const char *kPrefix = "model.language_model.";

// Tokens of KV a sliding layer keeps per slot when a call writes up to `rows` rows (AttnSet::ring_pages' pages).
int64_t ring_tokens(const Config &c, int rows);

model::ArchEntry entry();

// The runtime's configuration (arch::qwen35::Model serves this arch: Config::muse and its fields) from config.json.
qwen35::Config runtime_config(const model::ModelConfig &mc);

}  // namespace xenithium::arch::muse_glimmer
