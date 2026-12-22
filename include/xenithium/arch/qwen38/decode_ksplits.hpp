// Xenithium · qwen38's decode k-split tuning switches (XEN_MOE_DEC_KS, XEN_HC_DEC_KS, XEN_GDN_DEC_KS): their text read
// into the model's options in one place (serve.cpp's model_options), a value the kernels cannot take refused with its
// setting named. Host-only.
#pragma once

#include <charconv>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace xenithium::arch::qwen38 {

// The largest k split a decode GEMM launches (kernels::kW4MaxKSplit, the dense and MoE kernels' instances).
inline constexpr int kMaxDecodeKSplit = 16;

// `text` of setting `key` as two k splits "a,b" (named `names`, e.g. "gate_up,down"): each 0 (the kernel's own split)
// or a power of two up to kMaxDecodeKSplit. Unset or empty = {0, 0}. Throws std::invalid_argument naming the setting,
// its value and what it takes.
[[nodiscard]] inline std::pair<int, int> parse_decode_ksplits(std::string_view key, std::optional<std::string_view> text, std::string_view names) {
  if (!text || text->empty()) return {0, 0};
  auto refused = [&] {
    return std::invalid_argument(std::string(key) + "=" + std::string(*text) + ": two k splits as " + std::string(names) +
                                 ", each 0 (the kernel's own) or 1, 2, 4, 8 or " + std::to_string(kMaxDecodeKSplit));
  };
  const size_t comma = text->find(',');
  if (comma == std::string_view::npos) throw refused();
  auto split_of = [&](std::string_view s) {
    int v = -1;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    const bool power_of_two = v > 0 && (v & (v - 1)) == 0;
    if (ec != std::errc{} || end != s.data() + s.size() || (v != 0 && !power_of_two) || v > kMaxDecodeKSplit) throw refused();
    return v;
  };
  return {split_of(text->substr(0, comma)), split_of(text->substr(comma + 1))};
}

}  // namespace xenithium::arch::qwen38
