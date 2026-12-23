// Xenithium · --tp-split / XEN_TP_SPLIT: how two cards share the parts of a model that can follow unequal card
// weights (serve::Options::tp_split). The value is parsed here and nowhere else: the settings check judges its form
// with parse_tp_split, and the arch's serving backend turns the parsed request into each part's legal split
// (util::card_spans rounds the weights to the part's pieces). `even` is every setup's default and the split every
// part had before the setting.
// Header-only, host-only and constexpr: the server, the settings library, the probe and the host tests read it.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace xenithium::serve {

inline constexpr int kTpSplitCards = 2;  // the cards a list of weights names: an uneven split is built for a pair
// The largest card weight: far past any ratio of two cards' memory or speed, and small enough that a part's size
// times a weight stays inside util::card_spans' 64-bit products.
inline constexpr uint32_t kTpSplitWeightMax = 65535;
// The forms the setting takes, in the words a refusal shows.
inline constexpr std::string_view kTpSplitForms = "even, auto, or A:B (two whole card weights from 1 to 65535, card 0's first)";

struct TpSplit {
  enum class Mode : uint8_t {
    even,     // every card the same share
    by_part,  // auto: each part's own target on the setup's cards (cards that are alike: even)
    weights,  // A:B: the given card weights, rounded to each part's nearest legal split
  };
  Mode mode = Mode::even;
  std::array<uint32_t, kTpSplitCards> weights{1, 1};  // Mode::weights: card 0's and card 1's, in the server's card order
  constexpr bool operator==(const TpSplit &) const = default;
};

namespace tp_split_detail {

// A whole number from 1 to kTpSplitWeightMax in plain digits (no sign, no blanks, no leading zero).
[[nodiscard]] constexpr std::optional<uint32_t> card_weight(std::string_view digits) {
  if (digits.empty() || digits.size() > 5 || digits.front() == '0') return std::nullopt;
  uint32_t weight = 0;
  for (const char ch : digits) {
    if (ch < '0' || ch > '9') return std::nullopt;
    weight = weight * 10 + static_cast<uint32_t>(ch - '0');
  }
  if (weight > kTpSplitWeightMax) return std::nullopt;
  return weight;
}

}  // namespace tp_split_detail

// The setting's value as a request; nullopt for a text that is none of kTpSplitForms.
[[nodiscard]] constexpr std::optional<TpSplit> parse_tp_split(std::string_view text) {
  if (text == "even") return TpSplit{};
  if (text == "auto") return TpSplit{.mode = TpSplit::Mode::by_part};
  const size_t colon = text.find(':');
  if (colon == std::string_view::npos) return std::nullopt;
  const std::optional<uint32_t> first = tp_split_detail::card_weight(text.substr(0, colon));
  const std::optional<uint32_t> second = tp_split_detail::card_weight(text.substr(colon + 1));
  if (!first || !second) return std::nullopt;
  return TpSplit{.mode = TpSplit::Mode::weights, .weights = {*first, *second}};
}

// "--tp-split 0:3: even, auto, or A:B (...)": the refusal of a text parse_tp_split does not take.
[[nodiscard]] inline std::string tp_split_form_refusal(std::string_view text) {
  return "--tp-split " + std::string(text) + ": " + std::string(kTpSplitForms);
}

namespace tp_split_detail {

static_assert(parse_tp_split("even") == TpSplit{});
static_assert(parse_tp_split("auto")->mode == TpSplit::Mode::by_part);
static_assert(parse_tp_split("4:3") == TpSplit{.mode = TpSplit::Mode::weights, .weights = {4, 3}});
static_assert(parse_tp_split("65535:1")->weights[0] == kTpSplitWeightMax);
static_assert(!parse_tp_split("") && !parse_tp_split("Even") && !parse_tp_split("3") && !parse_tp_split("3:") && !parse_tp_split(":2"));
static_assert(!parse_tp_split("0:1") && !parse_tp_split("03:2") && !parse_tp_split("3:2:1") && !parse_tp_split("3 : 2") && !parse_tp_split("-3:2"));
static_assert(!parse_tp_split("65536:1") && !parse_tp_split("1.5:1") && !parse_tp_split("384:256 ") && !parse_tp_split("12GiB:8GiB"));

}  // namespace tp_split_detail

}  // namespace xenithium::serve
