// Xenithium · glm_dsa dense SwiGLU FFN (layers 0..2), split over TP cards.
// Unclamped SwiGLU (matching llama.cpp glm-dsa LLM_FFN_SILU):
//   [g | u] = x . [Wgate_c | Wup_c]^T   dense_gemm (int8 or bf16), inter / cards columns each
//   h       = bf16(silu(bf16(g)) * bf16(u))
//   part    = h . Wdown_c^T             dense_gemm on this card's k slice -> fp32 partial
//   out     = bf16(sum_c part_c)        pair_reduce (TP2 / TP4 / TP8)
#pragma once

#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::glm_dsa {

struct FfnWeights {
  kernels::DenseWeights gu;    // [gate_c | up_c][hidden]: n = 2 * inter_c
  kernels::DenseWeights down;  // [hidden][inter_c]
};

struct FfnScratch {
  float *gu = nullptr;                       // [rows][2 * inter_c]
  sycl::ext::oneapi::bfloat16 *h = nullptr;  // [rows][inter_c]
  float *partial = nullptr;                  // [rows][hidden]
};

struct FfnSet {
  int inter_c = 0;
  std::vector<std::vector<FfnWeights>> w;  // [card][layer]
  static FfnSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

sycl::event ffn_decode(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const FfnWeights &w, int inter_c,
                       const FfnScratch &sc, const kernels::PairWire *wire, int parity, sycl::ext::oneapi::bfloat16 *out);

}  // namespace xenithium::arch::glm_dsa
