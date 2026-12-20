// Compare the host MXFP4 tile kernels on an expert-ordered row list and on individual picks.
// The TP8 down projection spans one super-block. Each expert gets a full 32-row block and a tail.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"

namespace k = xenithium::kernels;

int main() {
  constexpr int rows = 49, experts = 8, topk = 6, hidden = 512;
  const auto layout = k::iq_tp_layout(hidden, 2048, 8, k::IqType::mxfp4, k::IqType::mxfp4);
  const auto isa = k::moe_cpu_detect();
  const int width = layout.inter_c();
  std::vector<uint16_t> x(rows * hidden);
  for (size_t i = 0; i < x.size(); ++i) {
    const float f = (static_cast<int>(i * 17 % 97) - 48) / 32.f;
    x[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
  }
  std::vector<uint8_t> blob(layout.stride);
  std::vector<uint16_t> h(rows * width), single_h(width);
  std::vector<float> grouped(rows * topk * hidden, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> single(grouped.size());
  for (int e = 0; e < experts; ++e) {
    for (size_t p = 0; p < layout.bytes; p += 17) {
      blob[p] = static_cast<uint8_t>(119 + (p + e) % 6);
      for (int j = 1; j <= 16; ++j) blob[p + j] = static_cast<uint8_t>(31 * e + p * j + 7 * j);
    }
    const auto view = k::iq_view(layout, blob.data());
    std::vector<const uint16_t *> xr;
    std::vector<uint16_t *> hr;
    std::vector<float *> yr;
    for (int r = rows - 1; r >= 0; --r) {
      for (int j = 0; j < topk; ++j) {
        if ((3 * r + j) % experts != e) continue;
        const int at = (r * topk + j) * hidden;
        xr.push_back(x.data() + r * hidden);
        hr.push_back(h.data() + r * width);
        yr.push_back(grouped.data() + at);
        k::moe_cpu_iq_gate_up(k::MoeCpuIsa::none, layout, view, 10.f, xr.back(), hidden, 1, 0, width / 16, single_h.data());
        k::moe_cpu_iq_down(k::MoeCpuIsa::none, layout, view, single_h.data(), 1, 0, hidden / 16, single.data() + at, hidden);
      }
    }
    const int n = static_cast<int>(xr.size());
    k::moe_cpu_iq_gate_up_rows(isa, layout, view, 10.f, xr.data(), n, 0, width / 16, hr.data());
    k::moe_cpu_iq_down_rows(isa, layout, view, hr.data(), n, 0, hidden / 16, yr.data());
  }
  float max_diff = 0.f, peak = 0.f;
  for (size_t i = 0; i < single.size(); ++i) {
    if (!std::isfinite(grouped[i]) || !std::isfinite(single[i])) return 1;
    peak = std::max(peak, std::abs(single[i]));
    max_diff = std::max(max_diff, std::abs(grouped[i] - single[i]));
  }
  std::printf("MXFP4 host grouped vs scalar, %d picks, peak=%g max_abs_diff=%g\n", rows * topk, peak, max_diff);
  return max_diff == 0.f && peak > 0.f ? 0 : 1;
}
