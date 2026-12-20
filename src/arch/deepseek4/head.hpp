// Xenithium · deepseek4 ends of a decode step on each card: the embedding into the 4 residual streams, and the head
// (output_hc_* collapse -> output_norm -> lm_head -> greedy pick over the cards' vocabulary slices).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <vector>

#include "batch.hpp"
#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::deepseek4 {

struct HashRouteSet;

sycl::event launch_hc_head_norm(sycl::queue &q, const kernels::MhcShape &shape, int rows,
                                const sycl::ext::oneapi::bfloat16 *res, const sycl::ext::oneapi::bfloat16 *hc_fn,
                                const float *hc_base, const float *hc_scale, const float *out_norm, sycl::ext::oneapi::bfloat16 *out);

class Head {
 public:
  static constexpr int kRows = kernels::kMaxRows;
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    int32_t *tid2eid = nullptr;  // [hash layer][vocab][topk]
    int32_t *selected = nullptr;  // [hash layer][kRows][topk]
    bf16 *res = nullptr;      // [kRows][streams][hidden]
    bf16 *out = nullptr;      // [kRows][hidden]: hc_head collapsed + output_norm
    float *logits = nullptr;  // [kRows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    kernels::PickWire wire;
  };
  struct Events {
    sycl::event embed, norm, lm, chunks, pick;
  };

  Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, const HashRouteSet &hash);
  Head(const Head &) = delete;
  Head &operator=(const Head &) = delete;
  ~Head();

  friend class DSparkGpu;
  std::vector<float> embedding(int id);
  std::vector<float> project_draft(const std::vector<std::vector<float>> &rows);

  void embed(int c, int rows, const StepRow *meta);
  const int32_t *selected_experts(int c, int layer) const {
    return card(c).selected + static_cast<size_t>(layer) * kRows * topk_;
  }
  // DeepSeek-V4 output_hc head collapse (llama.cpp build_hc_head) + output_norm.
  void final_norm(int rows, const kernels::MhcShape &shape, int first = 0);
  void lm_pick(int rows);
  // Queue the serving rank's picks before the step wait. Other ranks are diagnostic reads.
  void copy_tokens(int rows);
  void wait();
  std::vector<int32_t> tokens(int card, int rows);
  void copy_error(int c, uint32_t *dst);
  uint32_t wire_error(int c, uint32_t *capture = nullptr);

  bf16 *res(int c) const { return cards_[static_cast<size_t>(c)].res; }
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  int vocab_per_card() const { return vpc_; }
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }

 private:
  Fabric &fab_;
  int hidden_ = 0, streams_ = 0, vpc_ = 0, hash_layers_ = 0, topk_ = 0;
  std::vector<const bf16 *> embed_;
  std::vector<const float *> norm_;
  std::vector<const bf16 *> hc_fn_;     // [card]: output_hc_fn [streams][streams * hidden] bf16
  std::vector<const float *> hc_base_;  // [card]: output_hc_base [streams] fp32
  std::vector<const float *> hc_scale_; // [card]: output_hc_scale [1] fp32
  std::vector<kernels::DenseWeights> lm_;
  std::vector<Card> cards_;
  std::vector<Events> ev_;
  int32_t *picks_ = nullptr;
  int pick_rows_ = 0;
};

}  // namespace xenithium::arch::deepseek4
