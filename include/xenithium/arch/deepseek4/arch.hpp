// Xenithium · arch module "deepseek4": DeepSeek-V4-Flash-0731 (model_type deepseek4), served from GGUF files.
//
// The model folder (`blueshift-bake gguf-pack-ds4`): config.json, trunk-NN.safetensors with every non-expert
// tensor under its GGUF name (shape = the GGUF dims reversed = [out][in]; matrices BF16, vectors and APE tables F32,
// hash-route lookup tables I32), and native/XIQ.json: the 43 layers' routed expert ranges and packed types.
//
// Model: 43 layers, all MoE, hidden 4096, vocab 129,280. Residual: standard (non-lagged) mHC, 4 streams, dedicated
// output_hc_* head collapse. Attention: 64 heads x 512 on one latent row per token with per-head Q RMSNorm and window
// 128; layers 0-1 raw SWA, even layers 2..42 overlap CSA (ratio 4) + 64-head LID indexer, odd layers 3..41 HCA (ratio
// 128). FFN: 256 experts top-6, inner 2048, 1 ungated shared expert; layers 0-2 hash-routed via ffn_gate_tid2eid,
// layers 3-42 sqrt(softplus) router + exp_probs_b. No Engram / PLE table.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa_ref.hpp"  // CsaRope, kCsaLat, kCsaRot, kCsaWin, kCsaHeadGroup
#include "xenithium/model/arch.hpp"
#include "xenithium/model/gguf.hpp"

namespace xenithium::arch::deepseek4 {

inline constexpr int kCsaRatio = 4;
inline constexpr int kHcaRatio = 128;
inline constexpr int kIdxHeads = 64;
inline constexpr int kIdxDim = 128;

// The kernels' shape fields as plain values. Field names match the kernel structs' names.
struct MoeDims {
  int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
  float route_scale = 0, route_floor = 0, act_clamp = 0;
  bool route_bias = true;    // layers >= hash_layers select by s + exp_probs_b
  bool shared_gate = false;  // the shared expert has weight 1 (the router has `experts` rows)
};

struct MhcDims {
  int hidden = 0, streams = 0, sinkhorn = 0;
  float eps = 0;       // Sinkhorn / pre eps (hc_eps)
  float norm_eps = 0;  // RMSNorm epsilon of the block input (rms_norm_eps)
  bool lag_pre = false;  // false for DeepSeek-V4-0731: each sublayer uses its own pre weights immediately
};

struct Config {
  // trunk
  int hidden = 0, layers = 0, max_position_embeddings = 0;
  int64_t vocab = 0;
  double rms_eps = 0;

  // MoE (every layer; MoE slot m = layer)
  int experts = 0, topk = 0, moe_inter = 0, shared_experts = 0;
  int hash_layers = 0;  // leading layers using ffn_gate_tid2eid instead of exp_probs_b (3)
  double route_scale = 0, route_floor = 0, act_clamp = 0;

  // mHC residual (standard non-lagged + dedicated output_hc_* head)
  int hc = 0, hc_sinkhorn = 0;
  double hc_eps = 0;
  bool hc_lag_pre = false;

  // attention (raw SWA on 0..1, overlap CSA ratio-4 + LID on even 2..42, HCA ratio-128 on odd 3..41)
  int heads = 0, kv_heads = 0, head_dim = 0, q_rank = 0, o_groups = 0, o_rank = 0, window = 0;
  int rope_dims = 0;
  double rope_base = 0, comp_rope_base = 0, yarn_factor = 0, yarn_beta_fast = 0, yarn_beta_slow = 0;
  int yarn_orig_ctx = 0;
  std::vector<int> ratios;  // per layer: 0 window only, 4 overlap CSA + LID, 128 HCA
  int idx_heads = 0, idx_dim = 0, idx_topk = 0;

  int64_t bos = -1, eos = -1;

  int moe_slot(int layer) const { return layer >= 0 && layer < layers ? layer : -1; }
  int moe_layers() const { return layers; }
  int shared_inter() const { return shared_experts * moe_inter; }
  int q_width() const { return heads * head_dim; }       // attn_q_b rows (32,768)
  int o_width() const { return o_groups * o_rank; }      // attn_output_a rows = attn_output_b columns (8,192)
  int hc_width() const { return hc * hidden; }           // the streams as one vector (16,384)
  int hc_mixes() const { return hc * (hc + 2); }         // hc_*_fn rows: pre (hc) + post (hc) + comb (hc x hc) = 24
  int ratio_of(int layer) const { return layer >= 0 && layer < static_cast<int>(ratios.size()) ? ratios[static_cast<size_t>(layer)] : 0; }
  bool is_hash_layer(int layer) const { return layer >= 0 && layer < hash_layers; }
  bool is_csa(int layer) const { return ratio_of(layer) == kCsaRatio; }
  bool is_hca(int layer) const { return ratio_of(layer) == kHcaRatio; }
  bool has_compressor(int layer) const { return ratio_of(layer) != 0; }

  MoeDims moe_dims() const;
  MhcDims mhc_dims() const;
  kernels::CsaRope rope_plain() const;
  kernels::CsaRope rope_comp() const;

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
  static Config parse(const json::Value &root);
  // First n layers only (layers and ratios cut; hash_layers clamped to n).
  Config truncated(int n) const;
};

// One schema for the packer and the checkpoint loader. Shapes are in safetensors order.
struct TensorSpec {
  std::string name;
  model::Component comp;
  model::DType dtype;
  std::vector<int64_t> shape;
  int layer = -1;
};
std::vector<TensorSpec> tensor_specs(const Config &c);

// The dense tensors of `c`.
std::vector<model::DenseSpec> dense_plan(const Config &c, const model::Checkpoint &ck, const model::DeployParams &p);

inline constexpr int kSlotPage = 64;
// Per-card attention state bytes for one sequence at `context` tokens.
int64_t slot_state_bytes(const Config &c, int64_t context);

// GGUF tensor name of block `layer`: "blk.<layer>.<rest>".
std::string block_name(int layer, const std::string &rest);

// The expert manifest of the model folder, relative to the folder.
inline constexpr const char *kXiqManifest = "native/XIQ.json";

struct LayerTypes {
  std::string gu, dn;  // XIQ types of the fused gate/up matrix and the down matrix
};
void validate_gguf(const Config &cfg, const std::vector<model::GgufTensor> &tensors);
std::vector<LayerTypes> parse_layer_types(const json::Value &root, int layers);
// Validate all XIQ1 ranges, including those beyond a truncated model's last active layer.
std::vector<LayerTypes> read_layer_types(const std::string &dir, int layers);

model::ArchEntry entry();

}  // namespace xenithium::arch::deepseek4
