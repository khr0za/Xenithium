// qwen38: activation steering (ModelOptions::steering, an OpenCAST bundle): the bundle's tensors on the card, the
// step's records, and what a decode step submits after a layer. The rules are model/ocast.hpp's (host), the arithmetic
// kernels/residual/hc_steer.hpp's. One card: a step's rows all run on it.
#pragma once

#include <memory>
#include <vector>

#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/kernels/residual/hc_steer.hpp"
#include "xenithium/model/ocast.hpp"

namespace xenithium::arch::qwen38 {

struct Model::Steer {
  using bf16 = sycl::ext::oneapi::bfloat16;
  static constexpr int kRows = kernels::kMaxRows;
  // What the host writes before a step; the step's graph copies it to the card.
  struct Records {
    kernels::SteerRow row[kRows];
    kernels::SteerRowBias bias[kRows];
  };

  Steer(Fabric &fab, const std::string &path, const Config &cfg, const kernels::HcShape &shape, int cards, int slots, int step_rows);
  ~Steer();
  Steer(const Steer &) = delete;
  Steer &operator=(const Steer &) = delete;

  // Anything happens between layer l's end and layer l + 1's first mixer.
  [[nodiscard]] bool after(int l) const { return l >= 0 && l < static_cast<int>(acts.size()) && acts[static_cast<size_t>(l)]; }
  // Those launches, in a step of `rows` rows. block: layer l's pending block, added to the streams by the first launch.
  sycl::event submit(sycl::queue &q, int l, int rows, kernels::HcState &st, const bf16 *block);
  void submit_records(sycl::queue &q);  // the step's first copy
  void submit_readback(sycl::queue &q);  // its last
  // The prompt rows: after the mixer of this layer combined the router layer's block, row `row` goes to the host.
  [[nodiscard]] bool routes_at(int l) const { return o.routes > 0 && l == o.router_layer + 1; }
  void submit_route_row(sycl::queue &q, const bf16 *res, int row);

  Fabric &fab;
  kernels::HcShape shape;
  model::Ocast o;
  model::SteerTracker track;
  std::vector<uint8_t> acts;                                  // [layers]
  std::vector<kernels::SteerLayer> layer;                     // [layers]
  std::vector<uint32_t> read_mask;                            // [layers] the gates read after it
  kernels::SteerGates gates;
  Records *dev = nullptr, *pin = nullptr;
  float *alpha = nullptr;                                     // [kRows][kSteerMaxGates]
  kernels::SteerGateOut *out = nullptr, *out_pin = nullptr;   // [kRows][kSteerMaxGates]
  uint16_t *route_pin = nullptr;                              // [streams * hidden]
  size_t card_bytes = 0;

 private:
  template <class T>
  T *upload(const std::vector<T> &v);
  std::vector<void *> mem_;
};

}  // namespace xenithium::arch::qwen38
