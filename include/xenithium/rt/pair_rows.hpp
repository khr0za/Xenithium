// Xenithium · how the rows of a two-card call divide between the cards: the launch rule `pair-rows`.
// Where a call's rows are split between two cards (the split sums of kernels/comm/wire.hpp, a prompt call's rows by
// owner) a row's work is the same on whichever card runs it, so the boundary moves no bit, only how much each card
// does. Cards that are alike halve the rows (`even`: card 0 takes m / 2); unlike cards share them by compute weight
// (`by-card`: Xe cores x clock, util::compute_weight), so work that runs whole on one card is paced by both cards and
// not by the smaller one alone. A fabric resolves the rule once (rt::resolve_fabric_profile) into a PairRows; the
// split's own struct carries it to every reader (kernels::PairSplit::rows), and XEN_LAUNCH_FORMS=pair-rows=<form>
// forces a form for an A/B.
// Host-only (no SYCL).
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/rt/launch_rules.hpp"
#include "xenithium/util/card_spans.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::rt {

enum class PairRowsForm : uint8_t {
  even,  // card 0 owns rows [0, m / 2), card 1 the rest (the form every pair ran before the rule)
  by_card,  // each card owns the share of its compute weight
};

// In the order of the form names XEN_LAUNCH_FORMS takes (rt::kPairRowsFormNames).
inline constexpr std::array kPairRowsForms = {PairRowsForm::even, PairRowsForm::by_card};
static_assert(kPairRowsForms.size() == launch_rule_info(LaunchRule::pair_rows).forms.size());

// No card of a pair owns less than this part of a call's rows: a quarter, what a card of four owns. Every row-count
// assumption the rows-by-owner paths make for four cards (a card's rows hold a neighbour's window) then holds for a
// pair of any weights.
inline constexpr int kPairRowsLeastPart = 4;

// The rows of a two-card call by card: the cards' weights, equal for the halves.
struct PairRows {
  std::array<uint32_t, 2> weight{1, 1};

  [[nodiscard]] constexpr bool even() const { return weight[0] == weight[1]; }
  // Card `card`'s rows of an m-row call. The two spans cover the call; equal weights give card 0 [0, m / 2).
  [[nodiscard]] constexpr util::CardSpan of(int card, int m) const { return util::card_spans(m, 1, m / kPairRowsLeastPart, weight)[card]; }
  // The most rows `card` owns of a call of up to rows_max rows: what a buffer of its own rows holds (a card's rows
  // never shrink when the call grows: tests/test_card_spans.cpp).
  [[nodiscard]] constexpr int most(int card, int rows_max) const { return of(card, rows_max).len; }
  constexpr bool operator==(const PairRows &) const = default;

  // The load log's text: "even", or the shares and the weights behind them.
  [[nodiscard]] std::string describe() const {
    if (even()) return "even";
    const double whole = static_cast<double>(weight[0]) + static_cast<double>(weight[1]);
    char text[160];
    std::snprintf(text, sizeof text, "by-card, card 0 %.1f %% and card 1 %.1f %% of a call's rows (compute weights %u : %u, Xe cores x MHz)",
                  100.0 * weight[0] / whole, 100.0 * weight[1] / whole, static_cast<unsigned>(weight[0]), static_cast<unsigned>(weight[1]));
    return text;
  }
};

// The form for a pair of cards of these compute weights: by-card when they differ. XEN_LAUNCH_FORMS=pair-rows=<form>
// forces one (`forced`).
[[nodiscard]] constexpr PairRowsForm pair_rows_form(const LaunchForms &forced, uint32_t weight0, uint32_t weight1) {
  if (const auto f = forced.forced(LaunchRule::pair_rows)) return kPairRowsForms[*f];
  return weight0 != weight1 ? PairRowsForm::by_card : PairRowsForm::even;
}

// The rows of a pair of cards of these compute weights. The halves have one value (PairRows{}): equal weights give it
// under either form, and so does a card whose weight is unknown (0).
[[nodiscard]] constexpr PairRows pair_rows(const LaunchForms &forced, uint32_t weight0, uint32_t weight1) {
  if (weight0 == 0 || weight1 == 0 || weight0 == weight1 || pair_rows_form(forced, weight0, weight1) == PairRowsForm::even) return {};
  return {.weight = {weight0, weight1}};
}

namespace pair_rows_detail {

inline constexpr uint32_t kB70 = util::compute_weight(*util::card_by_key("b70")), kB60 = util::compute_weight(*util::card_by_key("b60"));
constexpr LaunchForms forced_form(PairRowsForm form) {
  LaunchForms forced;
  forced.by_rule[static_cast<size_t>(LaunchRule::pair_rows)] = static_cast<uint8_t>(form);
  return forced;
}
inline constexpr LaunchForms kForcedEven = forced_form(PairRowsForm::even), kForcedByCard = forced_form(PairRowsForm::by_card);

// Cards that are alike keep the halves, forced or not: card 0 owns m / 2 rows of an odd call too.
static_assert(pair_rows({}, kB70, kB70) == PairRows{} && pair_rows(kForcedByCard, kB70, kB70).of(0, 4095) == util::CardSpan{0, 2047} &&
              pair_rows({}, kB70, kB70).of(1, 4095) == util::CardSpan{2047, 2048});
// A B70 beside a B60 (32 x 2,800 against 20 x 2,400): 2,667 and 1,429 rows of a 4,096-row call; forced even, the halves.
static_assert(pair_rows({}, kB70, kB60).of(0, 4096) == util::CardSpan{0, 2667} && pair_rows({}, kB70, kB60).of(1, 4096) == util::CardSpan{2667, 1429} &&
              pair_rows({}, kB60, kB70).of(0, 4096) == util::CardSpan{0, 1429} && pair_rows(kForcedEven, kB70, kB60) == PairRows{});

}  // namespace pair_rows_detail

}  // namespace xenithium::rt
