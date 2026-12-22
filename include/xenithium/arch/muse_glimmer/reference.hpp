// Xenithium · Muse Glimmer 1.5's text model on the CPU, in double from the checkpoint's own values: the reference the
// device's layers are checked against, itself checked against transformers' states (tests/data/muse_glimmer_tiny.json).
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/muse_glimmer/arch.hpp"

namespace xenithium::arch::muse_glimmer {

struct RefTensor {
  std::vector<int64_t> shape;
  std::vector<float> v;  // row-major
};
using RefTensors = std::map<std::string, RefTensor, std::less<>>;  // by checkpoint name

struct RefStates {
  std::vector<double> embed;                // [T][hidden] the normed embedding rows
  std::vector<std::vector<double>> layers;  // [layer][T][hidden] the residual after each layer
  std::vector<double> final;                // [T][hidden]
  std::vector<double> raw_logits, logits;   // [T][vocab] before / after the cap
};

// The whole sequence in one pass from an empty cache. Throws when a tensor is missing or has another shape.
RefStates forward_ref(const Config &c, const RefTensors &w, std::span<const int32_t> ids);

}  // namespace xenithium::arch::muse_glimmer
