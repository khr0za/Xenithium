// Xenithium · deepseek4 Model internals (model.cpp). Not a public header.
#pragma once

#include <vector>

#include "layers.hpp"
#include "moe.hpp"
#include "xenithium/arch/deepseek4/model.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"

namespace xenithium::arch::deepseek4 {

struct Model::Sets {
  MhcSet mhc;
  HashRouteSet hash;
  MoeSet moe;
};

struct Model::Card {
  using bf16 = sycl::ext::oneapi::bfloat16;
  std::vector<void *> mem;
  bf16 *x = nullptr;
  bf16 *y = nullptr;
  kernels::MhcMix *mix = nullptr;
  kernels::MhcScratch hsc;
  int32_t *seg = nullptr;
  uint32_t *err = nullptr;
  float *zero_bias = nullptr;  // [experts] zero bias for hash-routed layers (< hash_layers)
  kernels::PairWire pw;
  kernels::MoeScratch msc;
  kernels::MoeWire mw;
  const uint8_t **tab = nullptr;
  uint8_t *cold = nullptr;
};

}  // namespace xenithium::arch::deepseek4
