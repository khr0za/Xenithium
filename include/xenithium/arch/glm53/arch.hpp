// Xenithium · arch module "glm53": GLM-5.3-Flash (model_type glm53), served from the GGUF UD-IQ2_XXS files.
//
// The model folder (`blueshift-bake gguf-pack`): config.json (the keys Config::parse reads), trunk-NN.safetensors with
// every non-expert tensor of blocks 0-44 + token_embd, output, output_norm under their GGUF names (shape = the GGUF dims
// reversed = [out][in]; matrices BF16, vectors and small tables F32), and native/XIQ.json, the manifest of the routed experts,
// which stay in the GGUF shards. Block 45 (MTP) is not loaded.
//
// Model: 45 layers, hidden 4096, vocab 154,880. Residual: mHC, 4 streams. Attention: MLA + DSA indexer at layers 3, 7, ...,
// 43 (11 layers), KDA at the other 34; no RoPE. FFN: dense SwiGLU (inner 12,288) at layers 0-2, MoE at 3-44 (288 experts,
// top-8, inner 2,048, 1 ungated shared expert; sigmoid router with a selection bias; clamped SwiGLU).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::glm53 {

// The kernels' shape fields (MoE, KDA, MLA, mHC) as plain values. Field names = the kernel structs' names. The
// deployment fields (cards, card, rows_cap, tp) are not here: the model code sets them.
struct MoeDims {
  int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
  float route_scale = 0, route_floor = 0, act_clamp = 0;
  bool route_bias = true;    // MoeShape::route_bias: select by p + exp_probs_b
  bool shared_gate = false;  // MoeShape::shared_gate: the shared expert has weight 1 (the router has `experts` rows)
  // MoeShape::route = MoeRouteMode::sigmoid_norm, MoeShape::iq = true for every GLM MoE layer.
};
struct KdaDims {
  int hidden = 0, heads = 0, dim = 0, taps = 0, rank = 0;  // rank = the f_a / g_a width (= dim in this model)
  float gate_lower_bound = 0;
};
struct MlaDims {
  int hidden = 0, heads = 0, q_rank = 0, latent = 0, qk_dim = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_pool = 0;
};
struct MhcDims {
  int hidden = 0, streams = 0, sinkhorn = 0;
  float eps = 0;
};

struct Config {
  // trunk
  int hidden = 0;
  int layers = 0;  // trunk layers (the MTP block is not counted)
  int64_t vocab = 0;
  double rms_eps = 0;
  std::vector<bool> mla;  // per layer: true = MLA + DSA indexer, false = KDA
  int dense_layers = 0;   // first_k_dense_replace: layers [0, dense_layers) have the dense SwiGLU, the rest MoE
  int inter = 0;          // the dense SwiGLU's inner size

  // MoE
  int experts = 0, topk = 0, moe_inter = 0, shared_experts = 0;
  double route_scale = 0;  // routed_scaling_factor
  double route_floor = 0;  // router_norm_floor: weight = p / max(sum of the top-k p, floor) x route_scale
  double act_clamp = 0;    // swiglu_clamp: h = silu(min(g, c)) x clamp(u, -c, c)

  // mHC residual
  int hc = 0, hc_sinkhorn = 0;
  double hc_eps = 0;

  // KDA (linear attention)
  int kda_heads = 0, kda_dim = 0, kda_taps = 0;
  double kda_gate_lower = 0;

  // MLA + DSA indexer
  int mla_heads = 0, q_rank = 0, latent = 0, qk_dim = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_pool = 0;

  int64_t bos = -1, eos = -1, eot = -1, eom = -1;

  bool is_mla(int layer) const { return layer >= 0 && layer < layers && mla[static_cast<size_t>(layer)]; }
  // The MoE slot of a layer (m = layer - first_k_dense_replace), -1 for a dense-FFN layer.
  int moe_slot(int layer) const { return layer >= dense_layers && layer < layers ? layer - dense_layers : -1; }
  int moe_layers() const { return layers - dense_layers; }
  int mla_layers() const;
  int kda_layers() const { return layers - mla_layers(); }
  int shared_inter() const { return shared_experts * moe_inter; }
  int kda_width() const { return kda_heads * kda_dim; }       // q, k, v rows (8,192)
  int mla_q_width() const { return mla_heads * qk_dim; }       // attn_q_b rows = attn_output columns (16,384)
  int hc_width() const { return hc * hidden; }                 // the streams as one vector (16,384)
  int hc_mixes() const { return hc * (hc + 2); }               // hc_*_fn rows: pre (hc) + post (hc) + comb (hc x hc) = 24

  MoeDims moe_dims() const;
  KdaDims kda_dims() const;
  MlaDims mla_dims() const;
  MhcDims mhc_dims() const;

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
};

// GGUF tensor name of block `layer`: "blk.<layer>.<rest>".
std::string block_name(int layer, const std::string &rest);

// The expert manifest of the model folder, relative to the folder.
inline constexpr const char *kXiqManifest = "native/XIQ.json";

model::ArchEntry entry();

}  // namespace xenithium::arch::glm53
