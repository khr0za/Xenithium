// Xenithium · deepseek41 MoE layers' dense weights (router, selection bias, shared expert) and the kernel shape.
// Every layer is MoE: slot m = layer. The routed experts (GGUF IQ card blobs) come from the IqExpertStore: the model sets
// MoeWeights::blobs, ::iq and ::cold per slot.
#pragma once

#include <vector>

#include "moe_layout.hpp"

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::deepseek41 {

struct MoeSet {
  MoeLayout layout;
  kernels::MoeShape shape;                          // card = 0; use shape_of(c)
  std::vector<std::vector<kernels::MoeWeights>> w;  // [card][slot]
  kernels::MoeShape shape_of(int card) const {
    kernels::MoeShape s = shape;
    s.card = card;
    return s;
  }
  kernels::MoeShape prefill_shape(int card) const {
    auto s = shape_of(card);
    s.inter *= layout.groups();
    return s;
  }
  kernels::MoeEvents decode(sycl::queue &q, int card, int layer, int rows, const kernels::moe_bf16 *x, const kernels::MoeScratch &sc,
                            const kernels::MoeWire &wire, int parity, kernels::moe_bf16 *out, const kernels::MoeCpuLink *cpu) const;
  static MoeSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

}  // namespace xenithium::arch::deepseek41
