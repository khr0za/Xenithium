// DeepSeek-V4-Flash 0731. Each TP rank owns whole groups of eight query heads.
// Its raw window, compressor states, compressed rows and LID selection are local
// replicas. Only the partial output projection needs an all-reduce.
#pragma once

#include <functional>
#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::deepseek4 {

class DeviceAttn {
  using bf16 = sycl::ext::oneapi::bfloat16;
  using Matrix = kernels::DenseWeights;

 public:
  DeviceAttn(sycl::queue &q, const load::DenseStore &dense, const Config &cfg, int cards, int card, int capacity,
             const std::function<void *(size_t)> &alloc);

  // One sequence, in position order. Position zero starts a new sequence. All
  // reads refer only to rows already written by this sequence, even on reuse.
  void step(sycl::queue &q, int layer, int pos, const bf16 *x, bf16 *out, const kernels::PairWire *wire, int parity);

 private:
  struct Compressor {
    Matrix kv, gate;
    const float *ape = nullptr, *norm = nullptr;
    float *values = nullptr, *scores = nullptr;
    bf16 *rows = nullptr;
  };
  struct Layer {
    int ratio = 0;
    Matrix qa, kv, qb, oa, ob, iqb, proj;
    const float *qn = nullptr, *kvn = nullptr, *sinks = nullptr, *rope = nullptr;
    bf16 *window = nullptr;
    Compressor attn, indexer;
  };

  void compress(sycl::queue &q, const Layer &l, const Compressor &c, int pos, int dim, const bf16 *x);
  void select(sycl::queue &q, const Layer &l, int pos, const bf16 *x);
  void attend(sycl::queue &q, const Layer &l, int pos);

  std::vector<Layer> layers_;
  int capacity_, heads_, groups_, rank_, o_rank_, hidden_;
  float eps_;

  // The card owns and releases every allocation. All layers reuse these buffers
  // on the card's in-order compute queue. GEMMs need at least four rows.
  bf16 *qr_, *attended_, *oa_;
  float *query_, *value_, *gate_, *iq_, *iw_, *logits_, *partial_;
  kernels::QsaScratch top_;
};

}  // namespace xenithium::arch::deepseek4
