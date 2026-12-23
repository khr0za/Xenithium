// Xenithium · a target's final logit cap (output_multiplier, final_logit_softcapping), host and device, without SYCL.
#pragma once

#include <cmath>

namespace xenithium::kernels {

// cap x tanh(x x mult / cap); cap 0 = x x mult
inline float capped_logit(float x, float mult, float cap) { return cap > 0.f ? cap * std::tanh(x * mult / cap) : x * mult; }

}  // namespace xenithium::kernels
