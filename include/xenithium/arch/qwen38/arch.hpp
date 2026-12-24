// Changed by khr0za.
// Xenithium · arch module "qwen38": the Qwen4-Exp network: Qwen3.8-Flash-Next (HF model_type qwen4_exp)
// and Qwen4-35B-A3B (qwen4_moe, the same network at hidden 2048 with its MTP layer in the checkpoint).
//
// The typed configuration, read from config.json and checked for the invariants the
// engine relies on. Semantics follow the model's own configuration and checkpoint.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::qwen38 {

struct Config {
  // The checkpoint family: Flash-Next (qwen4_exp) or Qwen4 (qwen4_moe). Only names differ (describe(), the chat
  // format's key); every dimension comes from config.json, so the runtime never reads it.
  enum class Family : uint8_t { flash_next, qwen4 };
  Family family = Family::flash_next;

  // trunk
  int hidden = 0;
  int layers = 0;
  int64_t vocab = 0;
  int64_t max_positions = 0;
  double rms_eps = 0;
  bool tie_embeddings = false;
  std::vector<bool> full_attention;  // per layer: true = QSA (softmax), false = GDN (linear)
  int full_interval = 0;

  // full attention (QSA): gated GQA + a block indexer
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  double partial_rotary = 0;  // fraction of head_dim that is rotated
  double rope_theta = 0;
  // M-RoPE (rope_parameters, the multimodal checkpoints): [t, h, w] frequency sections, interleaved. Text rows take one
  // position on every axis (the 1-D rope); image rows their (t, h, w) (Model::set_vision). Empty = text-only rope.
  std::vector<int> mrope_section;
  bool mrope_interleaved = false;
  std::string output_gate;    // "sigmoid"
  int idx_heads = 0, idx_kv_heads = 0, idx_head_dim = 0;
  int idx_compress = 0;       // tokens per compressed key block
  int idx_budget = 0;         // tokens attended per query (selected blocks x compress)

  // linear attention (Gated DeltaNet)
  int lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_kernel = 0;

  // MoE
  int experts = 0, topk = 0, moe_inter = 0, shared_inter = 0;

  // hyper-connections
  int hc = 0, hc_lowrank = 0;

  // per-layer n-gram embedding (PLE)
  std::vector<int> ple_layer_ids;  // as written in config.json
  int ple_layer = -1;              // the decoder layer that holds the block (from the checkpoint)
  int ngram = 0, heads_per_ngram = 0, ple_dim = 0, ple_conv_kernel = 0, ple_split_parts = 0;
  int64_t ngram_vocab_base = 0;
  int64_t ple_seed = 0;            // config `seed` (hash multipliers); 1234 when absent
  int64_t ple_divisor = 0;         // make_ngram_vocab_size_divisible_by (table rows padded to it)

  // speculative drafter
  int mtp_layers = 0;

  // quantisation of the routed experts
  // How the checkpoint stores them (the expert store, the MoE kernels and validate() follow it):
  //   int4  GPTQ / AutoRound sym int4, group 128, auto_gptq packing (qweight / qzeros / scales): the served format.
  //   fp8   quantization_config.quant_method "fp8" (the published Qwen4 FP8 checkpoint): every routed expert, the MTP
  //         layer's too, as F8_E4M3 [out][in] + F32 weight_scale_inv [out / 128][in / 128] (value = code x scale, one
  //         scale per kernels::kFp8Block square), the trunk BF16; the W8A16 kernels (kernels/moe/moe_fp8.hpp) serve
  //         it as the quality reference: tensor-parallel experts, no W4A8, no rotation, steps of at most 32 rows.
  //   int8  quantization_config.quant_method "xenithium-int8-row" (blueshift-bake rtn --bits 8): every routed expert,
  //         the MTP layer's too, as I8 [out][in] + F32 weight_scale [out] (value = code x scale, one scale per output
  //         row, scale = max|row| / 127; kernels/moe/i8_experts.hpp), the trunk BF16; the int8 kernels
  //         (kernels/moe/moe_i8.hpp) serve it under FP8's limits, on W8A16 or (prompt reads, opt-in) W8A8.
  //   int8g32  quantization_config.quant_method "xenithium-int8-group" (blueshift-bake rtn --bits 8 --group 32): int8's codes
  //         with BF16 weight_scale [out][in / 32], one scale per 32 consecutive inputs of a row (kernels/moe/i8g32_experts.hpp);
  //         FP8's limits, W8A16 only.
  //   nvfp4  quantization_config.quant_method "modelopt" (NVIDIA's NVFP4 checkpoint; blueshift-bake rtn --format nvfp4): every
  //         routed expert as U8 [out][in / 2] E2M1 codes + F8_E4M3 weight_scale [out][in / 16] + one F32 weight_scale_2
  //         (kernels/moe/nvfp4_experts.hpp), the trunk BF16; FP8's limits, W4A16 only.
  //   bf16  no quantization_config: fused BF16 experts, the bake's input (validate() checks the fused tensors).
  enum class ExpertFormat : uint8_t { int4, fp8, bf16, int8, int8g32, nvfp4 };
  ExpertFormat experts_format = ExpertFormat::int4;
  int w_bits = 0, w_group = 0;  // int4: 4 / 128; nvfp4: 4 / 128, the 8-bit formats: 8 / 128 (the kernels' block; the group checks hold for all)
  bool w_sym = false;
  std::string w_packing;
  // quantization_config.act_bits: 8 = the experts were tuned for int8 activations (the AutoRound W4A8
  // bake); 16 (absent) = bf16 activations (the GPTQ / AutoRound W4A16 export). Picks the decode MoE numerics by default.
  int act_bits = 16;
  bool w_rotate = false;  // quantization_config.xenithium_rotation == "hadamard-x128-h64"
  bool fp8_experts() const { return experts_format == ExpertFormat::fp8; }
  bool int8_experts() const { return experts_format == ExpertFormat::int8; }
  bool int8g32_experts() const { return experts_format == ExpertFormat::int8g32; }
  bool nvfp4_experts() const { return experts_format == ExpertFormat::nvfp4; }
  // an 8-bit format or nvfp4: per-card TP blobs, its own kernels
  bool w8_experts() const { return fp8_experts() || int8_experts() || int8g32_experts() || nvfp4_experts(); }

  int64_t bos = -1;
  std::vector<int64_t> eos;

  int full_layers() const;
  int ple_heads() const { return (ngram - 1) * heads_per_ngram; }
  int ple_head_dim() const { return ple_heads() > 0 ? ple_dim / ple_heads() : 0; }
  int lin_qkv() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &cfg);
};

// Tensor-name prefix of the language model in this checkpoint family.
inline constexpr const char *kPrefix = "model.language_model.";

model::ArchEntry entry();

}  // namespace xenithium::arch::qwen38
