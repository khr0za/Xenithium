// Xenithium · deepseek4 Model internals (model.cpp). Not a public header.
#pragma once

#include <vector>

#include "attn.hpp"
#include "batch.hpp"
#include "dspark.hpp"
#include "dspark_gpu.hpp"
#include "layers.hpp"
#include "moe.hpp"
#include "pages.hpp"
#include "xenithium/arch/deepseek4/model.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"

namespace xenithium::arch::deepseek4 {

namespace sx = sycl::ext::oneapi::experimental;

struct DecodeGraph {
  int bound = 0;
  std::vector<sx::command_graph<sx::graph_state::executable>> exec;
};

Propose enable_dspark(Model &m, const std::string &path, bool host_reference);

struct Model::Sets {
  MhcSet mhc;
  HashRouteSet hash;
  MoeSet moe;
  Batch batch{};
  model::KvPages pages{};
  int32_t *host_pages = nullptr;
  StepRow *host = nullptr;
  int rows = 0;
  int outputs = 0;
  int prompt_limit = kPromptRows;
  bool graphs = false;
  std::array<std::array<DecodeGraph, 2>, 5> cache{};

  std::unique_ptr<DSparkGpu> gpu{};
  std::unique_ptr<DSpark> reference{};
  float *features = nullptr;

  bool drafting() const { return gpu || reference; }
  void capture(Model &m, int layer, int card);
  void check_wires(Model &m);
  std::vector<int32_t> propose(Model &m, int rejected, int32_t anchor, int depth);
  static Propose attach(Model &m, const std::string &path, bool host_reference);
  friend Propose enable_dspark(Model &m, const std::string &path, bool host_reference) {
    return attach(m, path, host_reference);
  }

  void run(Model &m, const int *slots, const int32_t *tokens, int n, int heads);
  void replay(Model &m, int need);
};

struct Model::Card {
  using bf16 = sycl::ext::oneapi::bfloat16;
  std::vector<void *> mem;
  StepRow *meta = nullptr;
  int32_t *pages = nullptr;
  uint32_t *status = nullptr;
  MoePrompt prompt_moe;
  kernels::PairWire prompt_mw;
  bf16 *x = nullptr;
  bf16 *y = nullptr;
  kernels::MhcMix *mix = nullptr;
  kernels::MhcScratch hsc;
  std::unique_ptr<DeviceAttn> d_attn;
  uint32_t *err = nullptr;
  kernels::PairWire pw;
  kernels::MoeScratch msc;
  kernels::MoeWire mw;
  const uint8_t **tab = nullptr;
  uint8_t *cold = nullptr;
};

}  // namespace xenithium::arch::deepseek4
