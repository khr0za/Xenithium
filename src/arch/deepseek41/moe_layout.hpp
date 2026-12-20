#pragma once

#include <stdexcept>
#include <string_view>

#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

struct MoeLayout {
  int cards, tp;

  static MoeLayout parse(std::string_view name, int cards) {
    if (name.empty() || name == "tp8") return {cards, cards};
    if (name != "tp4ep2" && name != "ep8")
      throw std::invalid_argument("XEN_DS41_MOE_LAYOUT must be tp8, tp4ep2 or ep8");
    if (cards != 8) throw std::invalid_argument("deepseek41 expert parallelism requires eight cards");
    return {cards, name == "ep8" ? 1 : 4};
  }

  static MoeLayout from_env(int cards, int experts, int inter) {
    const auto layout = parse(util::env_text("XEN_DS41_MOE_LAYOUT").value_or(""), cards);
    if (layout.ep() && (experts != 384 || inter != 2304))
      throw std::invalid_argument("deepseek41 expert parallelism requires 384 experts of width 2304");
    return layout;
  }

  static bool xmx_types(const kernels::IqBlobLayout &iq) {
    auto supported = [](kernels::IqType t) { return t == kernels::IqType::iq1_s || t == kernels::IqType::iq2_xxs; };
    return supported(iq.gu) && supported(iq.dn);
  }
  void check_types(const kernels::IqBlobLayout &iq) const {
    if (ep() && !xmx_types(iq))
      throw std::invalid_argument("deepseek41 expert parallelism requires IQ1_S or IQ2_XXS experts");
  }

  bool ep() const { return cards != tp; }
  int groups() const { return cards / tp; }
  int count() const { return 384 / groups(); }
  int group(int card) const { return card / tp; }
  int first(int card) const { return group(card) * count(); }
  int lane(int card) const { return card % tp; }

  // Keep the global rank for the shared expert and wire. The GGUF store
  // cuts one physical TP group. Concatenation only changes the logical
  // axis, since 2304 columns span exactly nine down super-blocks.
  kernels::IqBlobLayout kernel_layout(kernels::IqBlobLayout physical) const {
    physical.cards = cards;
    physical.inter *= groups();
    return physical;
  }
};

// One output column. row_slot lists only local hits, in expert order.
// An empty row never reads the previous step's scratch.
template <class Route>
inline float ep_sum(const Route &route, int row, const float *partial, size_t slot_stride, float shared) {
  float value = 0.f;
  for (int j = 0; j < route.row_n[row]; ++j) {
    const int u = route.row_slot[row][j];
    value += route.weight[row][u] * partial[u * slot_stride];
  }
  return value + route.shared_gate[row] * shared;
}

}  // namespace xenithium::arch::deepseek41
