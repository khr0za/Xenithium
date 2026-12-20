// DeepSeek-V4-Flash 0731. Each TP rank owns whole groups of eight query heads.
// Its raw window, compressor states, compressed rows and LID selection are local
// replicas. Only the partial output projection needs an all-reduce.
#pragma once

#include <functional>
#include <vector>

#include "batch.hpp"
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
             int slots, const int32_t *pages, const std::function<void *(size_t)> &alloc, bool fp8);

  // A contiguous prompt, a verify chain, or one token per slot. pos_bound is
  // exclusive, shared by all rows in a replay bucket. Positions live on device.
  void step(sycl::queue &q, int layer, int rows, const StepRow *meta, bool prompt, const bf16 *x, bf16 *out,
            const kernels::PairWire *wire, int parity, int pos_bound = 0, bool verify = false);

 private:
  struct AttentionStep;
  struct Compressor {
    Matrix kv, gate;
    const float *ape = nullptr, *norm = nullptr;
    float *values = nullptr, *scores = nullptr;
    void *rows = nullptr;
  };
  struct Layer {
    int ratio = 0;
    Matrix qa, kv, qb, oa, ob, iqb, proj;
    const float *qn = nullptr, *kvn = nullptr, *sinks = nullptr, *rope = nullptr;
    bf16 *window = nullptr;
    Compressor attn, indexer;
  };

  template <class Stored>
  void compress(sycl::queue &q, const Layer &l, const Compressor &c, AttentionStep batch, int dim, const bf16 *x);
  template <class Stored>
  void select(sycl::queue &q, const Layer &l, AttentionStep batch, const bf16 *x);
  template <class Stored>
  void attend(sycl::queue &q, const Layer &l, AttentionStep batch);

  std::vector<Layer> layers_;
  int capacity_, heads_, groups_, rank_, o_rank_, hidden_;
  float eps_;
  bool fp8_;
  int extra_;
  const int32_t *pages_;

  // The card owns and releases every allocation. All layers reuse these buffers
  // on the card's in-order compute queue.
  bf16 *qr_, *raw_, *attended_, *oa_;
  float *query_, *value_, *gate_, *pooled_, *iq_, *iw_, *logits_, *partial_;
  kernels::QsaScratch top_;
};

}  // namespace xenithium::arch::deepseek4
