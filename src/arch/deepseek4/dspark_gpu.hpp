#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::deepseek4 {

class Head;
struct StepRow;
class DSparkGpu {
 public:
  DSparkGpu(Fabric &fab, const std::string &path, bool graphs);
  ~DSparkGpu();
  void reset() { end_ = 0; }
  void capture(int card, int tap, int rows, const StepRow *meta, const sycl::ext::oneapi::bfloat16 *res);
  void submit(Head &head, const std::array<const kernels::PairWire *, 8> &wires, int end, int anchor, int depth);
  std::vector<int32_t> result(int depth) const { return {ids_, ids_ + depth}; }

 private:
  struct Card;
  Fabric &fab_;
  std::array<std::unique_ptr<Card>, 8> cards_;
  int end_ = 0;
  int32_t *ids_ = nullptr;
  bool graphs_;
};

}  // namespace xenithium::arch::deepseek4
