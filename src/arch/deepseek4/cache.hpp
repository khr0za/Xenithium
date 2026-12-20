#pragma once

#include <stdexcept>
#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch::deepseek4 {

inline bool fp8_cache(const model::ModelConfig &mc) {
  const auto format = model::ModelConfig::str_or(mc.text(), "compressed_kv_dtype", "bf16");
  if (format == "bf16") return false;
  if (format == "fp8") return true;
  throw std::invalid_argument("deepseek4: compressed_kv_dtype must be bf16 or fp8");
}

int64_t cache_bytes(const Config &cfg, int64_t context, bool fp8);

}  // namespace xenithium::arch::deepseek4
