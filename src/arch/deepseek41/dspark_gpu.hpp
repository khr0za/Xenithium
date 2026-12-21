#pragma once

#include <memory>
#include <sycl/sycl.hpp>
#include "dspark_batch.hpp"
#include "dspark_gpu_markov.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::deepseek41 {

class Head;
class DSparkGpu {
 public:
  DSparkGpu(Fabric &fab, Head &head, const std::string &path, bool graphs, int slots);
  ~DSparkGpu();
  void reset(int slot) { end_[slot] = 0; }
  int committed(int slot) const { return end_[slot]; }
  void accept_leaf(int slot, int from, int to);
  void prompt_slot(int slot) { prompt_slot_ = slot; }
  void capture(int card, int tap, int rows, int pos, const int32_t *seg, const sycl::ext::oneapi::bfloat16 *res,
               int seg_rows = 0);
  bool submit(Head &head, const std::array<const kernels::PairWire *, 8> &wires, const int64_t *positions,
              const int *slots, const int32_t *anchors, int count, int depth);
  bool result(DraftRow *out, const int *slots, int count, int depth) const;
  bool beam_tree_enabled() const;
  bool beam_result(spark::MarkovBeamTree &out, int slot) const;

 private:
  struct Card;
  struct Plan;
  struct Output;
  Fabric &fab_;
  std::array<std::unique_ptr<Card>, 8> cards_;
  std::array<int, 16> end_{};
  int prompt_slot_ = 0;
  std::array<Plan *, 2> plan_{};
  std::array<Output *, 2> output_{};
  bool ep2_ = false;
  bool ep2_screen_ = false;
  std::array<float *, 8> ep2_logits_host_{};
  std::array<int32_t *, 8> ep2_tiles_host_{};
  std::array<float *, 8> ep2_vals_host_{};
  mutable std::vector<DraftRow> ep2_staged_;
  int group(int slot) const;
  bool launch(Head &head, const std::array<const kernels::PairWire *, 8> &wires, int socket,
              int rows, int depth, int accepted);
  bool launch_ep2(Head &head, const std::array<const kernels::PairWire *, 8> &wires,
                  int rows, int depth, int accepted);
  bool collect_ep2(DraftRow *out, int count, int depth) const;
  bool graphs_;
};

}  // namespace xenithium::arch::deepseek41
