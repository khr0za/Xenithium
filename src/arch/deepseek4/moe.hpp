// Xenithium · deepseek4 MoE layers' dense weights (router, selection bias, shared expert) and kernel shape.
// Slot m = layer. Hash layers select by the current token's expert list. Later layers use exp_probs_b.
#pragma once

#include <functional>
#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::deepseek4 {

struct MoeSet {
  kernels::MoeShape shape;
  std::vector<std::vector<kernels::MoeWeights>> w;  // [card][slot]
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

// One reusable set per rank. The same in-order queue owns every layer.
class MoePrompt {
 public:
  void init(const kernels::MoeShape &shape, int max_rows, const std::function<void *(size_t)> &alloc);
  void run(sycl::queue &q, const kernels::MoeShape &shape, int rows, const kernels::moe_bf16 *x,
           const kernels::MoeWeights &w, const kernels::PairWire *wire, int parity, kernels::moe_bf16 *out,
           kernels::MoeRoute *route) const;

 private:
  kernels::MoeRowsScratch sc_;
  int capacity_ = 0;
};

}  // namespace xenithium::arch::deepseek4
