// Xenithium · deepseek4 per-layer weight sets: standard (non-lagged) mHC mixers and hash-routing tid2eid tables.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::deepseek4 {

struct MhcSet {
  kernels::MhcShape shape;                                      // lag_pre = false (standard DeepSeek-V4 mHC)
  std::vector<std::vector<kernels::MhcWeights>> attn, ffn;      // [card][layer]
  std::vector<std::vector<const float *>> attn_norm, ffn_norm;  // [card][layer]
  static MhcSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

// Host copy of blk.{0..hash_layers-1}.ffn_gate_tid2eid.weight [vocab][topk] int32.
struct HashRouteSet {
  int hash_layers = 0;
  int64_t vocab = 0;
  int topk = 0;
  std::vector<std::vector<int32_t>> tid2eid;  // [layer][vocab * topk]
  static HashRouteSet from(const model::Checkpoint &ck, const Config &cfg);
};

}  // namespace xenithium::arch::deepseek4
