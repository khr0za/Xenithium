// Xenithium · arch module "deepseek41": DeepSeek-V4.1-Flash (model_type deepseek41), served from the GGUF IQ2_XXS files.
//
// The model folder (`blueshift-bake gguf-pack-ds41`): config.json, trunk-NN.safetensors with every non-expert
// tensor under its GGUF name (shape = the GGUF dims reversed = [out][in]; matrices BF16, vectors and small tables F32),
// engram_token_map.bin (int32 x vocab), and native/XIQ.json: the manifest of the routed experts and of the n-gram table,
// which both stay in the GGUF shards.
//
// Model: 40 layers, all MoE, hidden 5120, vocab 129,280. Residual: mHC, 4 streams, the collapse lags one sublayer.
// Attention (every layer): CSA, 64 heads x 512 on one latent row per token, window 128; layers 2-39 add up to 512
// selected compressed rows. FFN: 384 experts top-6, inner 2,304, 1 ungated shared expert; router s = sqrt(softplus).
// The n-gram table ("Engram") adds to the 4 streams before layers 1 and 14.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa_ref.hpp"  // CsaShape (host-only header)
#include "xenithium/model/arch.hpp"

namespace xenithium::arch::deepseek41 {

// The kernels' shape fields as plain values. Field names = the kernel structs' names. The deployment fields (cards,
// card, rows_cap, tp) are not here: the model code sets them.
struct MoeDims {
  int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
  float route_scale = 0, route_floor = 0, act_clamp = 0;
  bool route_bias = true;    // select by s + exp_probs_b
  bool shared_gate = false;  // the shared expert has weight 1 (the router has `experts` rows)
  // MoeShape::route = MoeRouteMode::sqrt_softplus_norm, MoeShape::iq = true for every layer.
};
struct MhcDims {
  int hidden = 0, streams = 0, sinkhorn = 0;
  float eps = 0;       // Sinkhorn / pre eps (hc_eps)
  float norm_eps = 0;  // the RMSNorm of the block input (rms_norm_eps)
  bool lag_pre = true;  // the block input uses the pre weights of the mix before it (the lagged collapse)
};
struct EngramDims {
  std::vector<int> layers;     // the layers whose input gets the table (1, 14)
  int ngram = 0, heads = 0, dim = 0;  // orders 2..ngram, heads per order, values per row
  int64_t pad_id = 0;          // the mapped id before the first token
  std::vector<int64_t> multipliers;   // [ngram x 2]: the rolling-hash constants
  std::vector<int64_t> head_offsets;  // [layers x (ngram - 1) x heads]: the first table row of each head
  std::vector<int64_t> head_sizes;    // the same shape: the rows of each head (the hash modulus)
  int rows_per_token() const { return static_cast<int>(head_offsets.size()); }                 // 48
  int64_t rows_of_layer(int i) const;                                                           // table rows of engram layer i
  int width() const { return (ngram - 1) * heads * dim; }                                       // e of one layer: 6,144
};

struct Config {
  // trunk
  int hidden = 0, layers = 0;
  int64_t vocab = 0;
  double rms_eps = 0;

  // MoE (every layer; MoE slot m = layer)
  int experts = 0, topk = 0, moe_inter = 0, shared_experts = 0;
  double route_scale = 0, route_floor = 0, act_clamp = 0;

  // mHC residual
  int hc = 0, hc_sinkhorn = 0;
  double hc_eps = 0;
  bool hc_lag_pre = false;

  // attention (CSA)
  int heads = 0, head_dim = 0, q_rank = 0, o_groups = 0, o_rank = 0, window = 0;
  int rope_dims = 0;
  double rope_base = 0, comp_rope_base = 0, yarn_factor = 0, yarn_beta_fast = 0, yarn_beta_slow = 0;
  int yarn_orig_ctx = 0;
  std::vector<int> ratios;                      // per layer: 0 window only, 1 or 2 tokens per compressed row
  std::vector<int> kv_sources, index_sources;  // the layers that write compressed rows / make the selection
  int idx_heads = 0, idx_dim = 0, idx_topk = 0;
  int cand_src = -1, cand_blocks = 0, cand_block = 0;

  EngramDims engram;
  std::string engram_token_map;  // file in the model folder: int32 x vocab

  int64_t bos = -1, eos = -1;

  int dense_layers = 0;  // no dense-FFN layer: the GLM-shaped code (probe, server) reads it
  // Keep global layer numbers for CSA sources and MoE slots. A zero end selects the whole remaining trunk.
  // Group A of the A, B, A layout (pp2::Layout) has layers on both sides of group B's [gap_first, gap_end).
  int first_layer = 0, end_layer = 0;
  int gap_first = 0, gap_end = 0;
  int layer_end() const { return end_layer ? end_layer : layers; }
  int owned_layers() const { return layer_end() - first_layer - (gap_end - gap_first); }
  bool in_gap(int l) const { return gap_first <= l && l < gap_end; }
  bool owns(int l) const { return first_layer <= l && l < layer_end() && !in_gap(l); }
  // The last layer that keeps state of every prompt row (a KV source or an n-gram layer). Later layers run only the rows
  // that the prompt's last tokens need.
  int last_state_layer() const {
    int last = -1;
    for (const int l : kv_sources) last = std::max(last, l);
    for (const int l : engram.layers) last = std::max(last, l);
    return last;
  }
  // Truncated test packs still need the complete table. Only a pipeline boundary can split its weights.
  bool owns_engram(int l) const { return first_layer <= l && (!end_layer || l < end_layer) && !in_gap(l); }
  int moe_slot(int layer) const { return layer >= 0 && layer < layers ? layer : -1; }
  int moe_layers() const { return layers; }
  int shared_inter() const { return shared_experts * moe_inter; }
  int q_width() const { return heads * head_dim; }       // attn_q_b rows (32,768)
  int o_width() const { return o_groups * o_rank; }      // attn_output_a rows = attn_output_b columns (8,192)
  int hc_width() const { return hc * hidden; }           // the streams as one vector (20,480)
  int hc_mixes() const { return hc * (hc + 2); }         // hc_*_fn rows: pre (hc) + post (hc) + comb (hc x hc) = 24
  bool is_kv_source(int layer) const;
  bool is_index_source(int layer) const;
  bool is_engram(int layer) const;
  // True when `layer` is a KV / index source whose state must be allocated on this stage (either owned by this stage
  // or consumed by an owned layer across a shifted PP2 split). Equals `is_*_source(l) && owns(l)` at split <= 20.
  bool needs_kv_cache(int layer) const;
  bool needs_index_sel(int layer) const;

  MoeDims moe_dims() const;
  MhcDims mhc_dims() const;
  kernels::CsaShape csa_shape() const;  // every layer's role (kernels::csa_layers), both ropes

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
  // The first n layers only (layers, ratios, kv and index sources cut; engram.layers kept). For a check of the first
  // blocks on a pack with only those trunk layers. The head then reads layer n-1's streams.
  Config truncated(int n) const;
};

// The dense tensors of `c` (DeepseekArch::dense_plan for the parsed config; the model passes a truncated one).
std::vector<model::DenseSpec> dense_plan(const Config &c, const model::Checkpoint &ck, const model::DeployParams &p);

// One sequence's attention state on a card. The sizes are the kernels' (csa.hpp kCsaRing, kCsaPage, kCsaOpen: the model
// asserts them): the window rows of a layer, the compressed rows of a cache page, the open-block entries of a ratio-2
// compressor.
inline constexpr int kSlotRing = 160, kSlotPage = 64, kSlotOpen = 32;
// Its VRAM per card in bytes at `context` tokens: every layer's window ring (bf16 rows of 512) and, at each kv source,
// the pages of its compressed rows (bf16 rows of 512 + 128, one per `ratio` tokens) and a ratio-2 compressor's open
// block (fp32, 2 x 512 per entry). The model holds one for each slot (ModelOptions::slots), all taken before the hot
// experts fill the VRAM that is left.
int64_t slot_state_bytes(const Config &c, int64_t context);

// The socket mates' attn_output_b slices on a card (CsaSet::copy_mate_ob). A TP8 prompt group can then run its socket's
// four slices on its own quarter of the rows, so the socket exchanges bf16 attn_output_a rows (1,024 values per token and
// card) in place of fp32 partial sums. The first layers get the copies: layers 0-19 run all rows of a group, and the later
// ones only the rows that the prompt's last token needs. Each copied layer gives its gain without the others.
inline constexpr int64_t kMateObMargin = int64_t{64} << 20;  // stays free above the floor, as with the prompt group
// One int8 slice of n rows and k columns: the codes, then the fp32 row scales, each on whole 4 KiB pages.
inline constexpr int64_t mate_ob_slice_bytes(int64_t n, int64_t k) {
  return (n * k + 4095) / 4096 * 4096 + (n * 4 + 4095) / 4096 * 4096;
}
// What the load knows once the prompt group has its buffers.
struct MateObRoom {
  int cards = 0;
  int resident_layers = 0;      // layers 0 .. resident_layers - 1 have every expert in VRAM
  bool int8_dense = false;      // ModelOptions::dense_bytes == 1
  int64_t free_bytes = -1;      // free VRAM of the fullest card, -1 = unknown
  int64_t floor_bytes = 0;      // what the load must leave free
  int64_t exchange_bytes = 0;   // the row exchange's own buffers per card
};
// The layers to copy: 0 .. N - 1 for the most resident layers that fit above the floor and the margin. 0 unless TP8.
int mate_ob_layers(const Config &c, const MateObRoom &room);

// XEN_DS_ATTN_OWN_ROWS: every card of a TP4 group holds attn_q_b, attn_output_a and attn_output_b whole for the group's
// layers that run all prompt rows (CsaSet::join_cards). own_row_scales gives the column slices of attn_output_b the scales of
// their whole rows, so that the four slices make one matrix. own_row_bytes: the VRAM per card for one layer.
std::vector<int> own_row_layers(const Config &c);
void own_row_scales(const Config &c, std::vector<model::DenseSpec> &plan);
int64_t own_row_bytes(const Config &c);

// GGUF tensor name of block `layer`: "blk.<layer>.<rest>".
std::string block_name(int layer, const std::string &rest);

// The expert and table manifest of the model folder, relative to the folder.
inline constexpr const char *kXiqManifest = "native/XIQ.json";

// One layer's expert types, from XIQ.json (the pack writes them from the GGUF; no table in the code).
struct LayerTypes {
  std::string gu, dn;  // "iq1_m", "iq2_xxs", "iq2_xs", "iq3_s", "iq4_xs", "q4_k", "q6_k" (Q4_K_M: q4_k, and q6_k for half of the down tensors)
};
// Reads `layers` entries of XIQ.json in the folder `dir`. Throws naming the file and the key.
std::vector<LayerTypes> read_layer_types(const std::string &dir, int layers);

// Exact 4 KiB-aligned per-card dense bytes on `cards` cards (matches load::dense_card_bytes).
// `layer_dense` holds one entry per trunk layer (including Engram weights on its layers); `lm_head` holds
// output.weight + output_norm.weight; `dspark_embed` holds replicated BF16 token_embd.weight when `drafter` is true.
void card_dense_bytes_by_layer(const Config &c, int cards, int dense_bytes, bool drafter,
                               std::vector<uint64_t> &layer_dense, uint64_t &lm_head, uint64_t &dspark_embed);

// Exact per-card routed-expert bytes per layer on `cards` cards from LayerTypes (compact Q3_K/IQ3_S down and optional
// MXFP4 E8M0 GPU palette packing).
std::vector<uint64_t> card_expert_bytes_by_layer(const Config &c, const std::vector<LayerTypes> &types,
                                                 int cards, bool compact_dn = true, bool mxfp4_palette = true);

model::ArchEntry entry();

}  // namespace xenithium::arch::deepseek41
