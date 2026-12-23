// Xenithium · a LoRA adapter on the cards of the qwen35 runtime: the device side of lora_plan.hpp.
// Reads the adapter's A / B once (model::Adapter, F32 -> bf16), pads the rank to the plan's rank16, cuts each card's
// slice as its placement says, packs it in the dense bf16 layout (kernels::pack_dense_bf16) and uploads one buffer per
// card. What a layer's kernels need comes out as their own structs: the attention layer's kernels::GqaLora, the Gated
// DeltaNet's kernels::GdnLora, the MLP's MlpLora (all pointing at the card's one scratch); a layer without a module gets
// null and runs as without adapter. The GDN's in_proj_a / in_proj_b, which its core reads raw, take their delta merged
// into a per-layer copy of the card's rows instead (merge_gdn_ab).
// One adapter per load, on every request: nothing here is per slot or per row.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/arch/qwen35/lora_plan.hpp"
#include "xenithium/arch/qwen35/mlp.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/gemm/lora.hpp"
#include "xenithium/kernels/linear_attention/gdn.hpp"

namespace xenithium {
class Fabric;

namespace arch::qwen35 {

class LoraSet {
 public:
  // Loads the adapter in `dir` for cfg onto fab's cards and reserves each card's scratch for calls of up to m_max rows
  // (a prompt chunk; never under a decode step's largest shape). mlp_columns: the load's MLP columns per card
  // (ModelOptions::mlp_columns). Throws what model::Adapter::open and lora_plan throw.
  LoraSet(Fabric &fab, const Config &cfg, const std::string &dir, const util::CardSpans &mlp_columns, int m_max);
  ~LoraSet();
  LoraSet(const LoraSet &) = delete;
  LoraSet &operator=(const LoraSet &) = delete;

  // The layer's deltas on a card; null when the adapter has none there.
  const kernels::GqaLora *attn(int card, int layer) const;
  const kernels::GdnLora *gdn(int card, int layer) const;
  const MlpLora *mlp(int card, int layer) const;
  // Whether a layer's deltas read the attention input (q / k / v) or the MLP input (gate / up) as bf16 values: the
  // norm before them must then write its bf16 rows (the prompt path's int8-code-only norms do not). A Gated DeltaNet
  // layer's in_proj_qkv deltas need no such answer: its input norm always writes bf16 rows.
  bool reads_attn_input(int layer) const;
  bool reads_mlp_input(int layer) const;
  // A GDN layer's in_proj_a / in_proj_b deltas, merged: the card's copy of the base rows w.a / w.b ([vh / C][hidden]
  // bf16, read from the card) becomes bf16(W + scale B A), the delta summed in fp32 in rank order, and w.a / w.b point at
  // the copies (booked with the adapter's weights). A matrix the adapter does not touch keeps its pointer. Once per
  // (card, layer), at load; a second call throws.
  void merge_gdn_ab(int card, int layer, kernels::GdnWeights &w);

  const std::string &name() const { return name_; }
  const std::string &base_model() const { return base_model_; }
  const LoraPlan &plan() const { return plan_; }
  size_t bytes_per_card() const { return plan_.weight_bytes() + plan_.scratch_bytes(m_max_); }

 private:
  size_t at(int card, int layer) const { return static_cast<size_t>(card) * static_cast<size_t>(layers_) + static_cast<size_t>(layer); }

  Fabric &fab_;
  LoraPlan plan_;
  std::string name_, base_model_;
  int layers_ = 0, m_max_ = 0;
  std::vector<kernels::GqaLora> attn_;       // [card * layers + layer]
  std::vector<kernels::GdnLora> gdn_;        // [card * layers + layer]
  std::vector<MlpLora> mlp_;                 // [card * layers + layer]
  // The merged slots (in_proj_a / in_proj_b): the adapter's A [r][in] and B [out][r] as bf16 bits, kept on the host for
  // merge_gdn_ab, and each card's copy of the base rows.
  struct Merge {
    int layer = 0;
    LoraSlot slot = LoraSlot::gdn_a;
    int n = 0, k = 0;  // a card's rows, hidden
    std::vector<uint16_t> a, b;
    std::vector<uint16_t *> copy;  // [card]
    std::vector<bool> done;        // [card]
  };
  std::vector<Merge> merges_;
  std::vector<kernels::LoraScratch> scratch_;  // [card]
  std::vector<void *> owned_;                // every device allocation (released in the destructor)
};

}  // namespace arch::qwen35
}  // namespace xenithium
