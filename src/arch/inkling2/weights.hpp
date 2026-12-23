// Xenithium · arch "inkling2": the pack's target tensors bound to typed views (host only).
//
// One binder serves both backends: the host reference reads the views directly, the device model uploads from them.
// Every tensor is checked for its type and dims against the geometry in gguf_kv before a view of it exists.
//
// TP2 / hybrid split points, kept as ranges so a shard binds the same views:
//   attention   query heads [0, 24) and key/value heads [0, 8): a rank takes 12 / 4, with the matching rows of
//               attn_q / attn_rel / attn_gate / attn_sink / attn_k / attn_v and columns of attn_output
//   experts     intermediate rows [0, 1152) of gate / up and columns of down: a rank takes 576 (9 NVFP4 blocks of 64,
//               18 Q8_0 blocks of 32)
//   head        vocabulary rows [0, 200058): a rank takes half
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "xenithium/kernels/moe/inkling2_ref.hpp"
#include "xenithium/model/basalt.hpp"

namespace xenithium::arch::inkling2 {

struct RowRange {
  int64_t begin = 0, end = 0;
  int64_t count() const { return end - begin; }
};

// The part of the model one card serves. single_card() is the whole model.
struct Shard {
  RowRange q_heads, kv_heads, expert_inter, vocab;
};

struct BoundWeights {
  kernels::RefDims dims;
  kernels::RefWeights ref;  // views into the pack's mapping and into the owned arrays below
  Shard single_card() const;

  // Owned: what the pack stores in another format.
  std::vector<std::vector<float>> widened;  // the loop controllers' BF16 matrices as FP32
  std::vector<uint8_t> head_q8;             // output.weight's BF16 rows as Q8_0 rows (ggml's quantiser, as Basalt loads it)
};

// Reads the geometry from gguf_kv and binds every target tensor. Throws std::runtime_error naming the tensor and the
// rule it breaks. The pack must outlive the result. `threads`: workers for the head's quantisation (0 = all cores).
std::unique_ptr<BoundWeights> bind_weights(const model::BasaltFile &pack, int threads = 0);

}  // namespace xenithium::arch::inkling2
