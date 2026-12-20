// Xenithium · glm_dsa step endpoints on each card: plain 1-stream embedding gather, final RMSNorm (F32 weight),
// vocab-parallel LM head, and cross-card greedy pick (TP2 / TP4 / TP8).
#pragma once

#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::glm_dsa {

class LmHead {
 public:
  static constexpr int kRows = kernels::kStepRows32;
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    bf16 *res = nullptr;      // [kRows][hidden]: single residual stream
    bf16 *out = nullptr;      // [kRows][hidden]: normed output, lm_head input
    float *logits = nullptr;  // [kRows][vocab / cards]
    int32_t *tokens = nullptr;
    void *scratch = nullptr;
    kernels::PickWire wire;
  };

  LmHead(Fabric &fab, const load::DenseStore &dense, const Config &cfg);
  LmHead(const LmHead &) = delete;
  LmHead &operator=(const LmHead &) = delete;
  ~LmHead();

  void set_ids(const int32_t *ids, int rows);
  void embed(int rows);
  void final_norm(int rows, float eps);
  void lm_pick(int rows);
  void wait();
  std::vector<int32_t> tokens(int card, int rows);
  uint32_t wire_error(int c, uint32_t *capture = nullptr);

  bf16 *res(int c) const { return cards_[static_cast<size_t>(c)].res; }
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  int vocab_per_card() const { return vpc_; }

 private:
  Fabric &fab_;
  int hidden_ = 0, vpc_ = 0;
  std::vector<const bf16 *> embed_;
  std::vector<const float *> norm_;
  std::vector<kernels::DenseWeights> lm_;
  std::vector<Card> cards_;
  int32_t *ids_host_ = nullptr;
};

}  // namespace xenithium::arch::glm_dsa
