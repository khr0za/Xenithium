// Xenithium · deepseek41 ends of a decode step on each card: the embedding into the 4 residual streams, and the head
// (the lagged collapse: the streams weighted by the last FFN mix's pre -> output_norm; lm_head; greedy
// pick over both cards' vocabulary halves).
#pragma once

#include "dspark_gpu.hpp"
#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::deepseek41 {

class Head {
 public:
  static constexpr int kRows = kernels::kStepRows32;  // rows of every per-step buffer
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    bf16 *res = nullptr;      // [kRows][streams][hidden]: the residual streams (the model's mHC state)
    bf16 *out = nullptr;      // [kRows][hidden]: the normed collapse, lm_head's input
    float *logits = nullptr;  // [kRows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    kernels::PickWire wire;
  };
  struct Events {  // the last launch of each stage, per card (profiling)
    sycl::event embed, norm, lm, chunks, pick;
  };

  Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, bool drafter = false);
  Head(const Head &) = delete;
  Head &operator=(const Head &) = delete;
  ~Head();
  friend class DSparkGpu;
  std::unique_ptr<DSparkGpu> spark;

  // The caller must have completed the previous embed before reusing these pinned ids.
  void set_ids(const int32_t *ids, int rows);
  // Each stage submits on both cards and returns without waiting.
  void embed(int rows);
  // ids stay pinned through completion. Group rows go directly into the layer-major residual.
  void embed_group(int c, const int32_t *ids, int rows, bf16 *res);
  // out = rmsnorm(sum_s prev[c].pre[s] x stream s) x output_norm (mhc_collapse); prev[c]: card c's mix of the last FFN
  void final_norm(int rows, const kernels::MhcShape &shape, const kernels::MhcMix *const *prev);
  std::vector<float> embedding(int id) const;
  void project_draft(const std::vector<std::vector<float>> &rows);
  void lm_pick(int rows);
  void wait();
  std::vector<int32_t> tokens(int card, int rows);
  // The pick wire's error word; capture: the first timed-out pick's record (comm/wire.hpp, kWireCapWords words), read
  // with it.
  uint32_t wire_error(int c, uint32_t *capture = nullptr);

  int lane = 0;
  bf16 *res(int c) const { return cards_[c].res + lane * lane_stride_; }
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  int vocab_per_card() const { return vpc_; }
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }

 private:
  size_t lane_stride_ = 0;
  Fabric &fab_;
  int hidden_ = 0, streams_ = 0, vpc_ = 0;
  std::vector<const bf16 *> embed_;   // [card]: pinned host table or the local PP2 draft table
  std::vector<const float *> norm_;   // [card]: output_norm fp32 [hidden]
  std::vector<kernels::DenseWeights> lm_;  // [card]: this card's vocabulary rows
  std::vector<Card> cards_;
  std::vector<Events> ev_;
  int32_t *ids_host_ = nullptr;
  uint64_t *socket_keys_ = nullptr;  // after the IDs in the same pinned page
};

}  // namespace xenithium::arch::deepseek41
