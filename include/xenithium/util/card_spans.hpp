// Xenithium · one contiguous span per card of something a setup divides between its cards (a call's rows, a weight's
// columns), resolved from the cards' weights in one place.
// card_spans turns (size, piece, minimum, per-card weights) into a {start, len} per card: the lengths are multiples of
// `piece`, at least `minimum`, add up to `size`, and are the nearest such to the weights' shares (a boundary exactly
// between two pieces goes to the side of the equal split). Equal weights give the equal split itself, card c's units
// [units c / cards, units (c + 1) / cards): what every split over the cards was before weights, so cards that are
// alike keep their spans by construction.
// A reader takes its card's span from the one place that resolved it (a shape or plan struct's field); it never
// divides by the card count itself.
// Header-only, host-only and constexpr (no SYCL / Level Zero): the kernels' shapes, the loader, the memory plan and
// the host tests (tests/test_card_spans.cpp) read the same function.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace xenithium::util {

inline constexpr int kCardSpansMax = 4;  // the most cards a setup runs on

struct CardSpan {
  int start = 0, len = 0;
  [[nodiscard]] constexpr int end() const { return start + len; }
  constexpr bool operator==(const CardSpan &) const = default;
};

// One span per card, in card order; the entries past `cards` are empty.
struct CardSpans {
  std::array<CardSpan, kCardSpansMax> of{};
  int cards = 0;
  [[nodiscard]] constexpr const CardSpan &operator[](int card) const { return of[static_cast<size_t>(card)]; }
  constexpr bool operator==(const CardSpans &) const = default;
};

[[nodiscard]] constexpr bool card_weights_equal(std::span<const uint32_t> weights) {
  for (const uint32_t w : weights)
    if (w != weights.front()) return false;
  return true;
}

namespace card_spans_detail {

// Boundary `card` (the units before it) of the equal split of `units` over `cards`.
[[nodiscard]] constexpr int64_t equal_boundary(int64_t units, int card, int cards) { return units * card / cards; }

// units x part / whole to the nearest unit; exactly between two, the one nearer `towards`.
[[nodiscard]] constexpr int64_t nearest_boundary(int64_t units, uint64_t part, uint64_t whole, int64_t towards) {
  const uint64_t scaled = static_cast<uint64_t>(units) * part;
  const int64_t below = static_cast<int64_t>(scaled / whole);
  const uint64_t rest = scaled % whole;
  if (2 * rest > whole) return below + 1;
  if (2 * rest < whole) return below;
  return towards <= below ? below : below + 1;
}

}  // namespace card_spans_detail

// The spans of `size` over weights.size() cards (1 .. kCardSpansMax) in pieces of `piece`, each card at least
// `minimum` (rounded up to whole pieces). Throws std::invalid_argument for a size that is not whole pieces, a weight
// of 0, or a size too small to give every card its minimum.
[[nodiscard]] constexpr CardSpans card_spans(int size, int piece, int minimum, std::span<const uint32_t> weights) {
  namespace d = card_spans_detail;
  const int cards = static_cast<int>(weights.size());
  if (cards < 1 || cards > kCardSpansMax) throw std::invalid_argument("card_spans: 1 to 4 cards");
  if (size < 0 || piece < 1 || size % piece != 0 || minimum < 0) throw std::invalid_argument("card_spans: a size of whole pieces, a minimum of 0 or more");
  const int64_t units = size / piece, least = (int64_t{minimum} + piece - 1) / piece;
  if (least * cards > units) throw std::invalid_argument("card_spans: the size does not hold every card's minimum");
  uint64_t whole = 0;
  for (const uint32_t w : weights) {
    if (w == 0) throw std::invalid_argument("card_spans: a card weight of 0");
    whole += w;
  }
  // boundary[c] = the units before card c; boundary[cards] = units
  std::array<int64_t, kCardSpansMax + 1> boundary{};
  boundary[static_cast<size_t>(cards)] = units;
  const bool equal = card_weights_equal(weights);
  uint64_t before = 0;
  for (int c = 1; c < cards; ++c) {
    before += weights[static_cast<size_t>(c - 1)];
    const int64_t even = d::equal_boundary(units, c, cards);
    boundary[static_cast<size_t>(c)] = equal ? even : d::nearest_boundary(units, before, whole, even);
  }
  // every card its minimum: push the boundaries up from the first card, then down from the last (the equal split
  // already holds it: units / cards >= least)
  for (int c = 1; c < cards && !equal; ++c)
    if (boundary[static_cast<size_t>(c)] < boundary[static_cast<size_t>(c - 1)] + least) boundary[static_cast<size_t>(c)] = boundary[static_cast<size_t>(c - 1)] + least;
  for (int c = cards - 1; c >= 1 && !equal; --c)
    if (boundary[static_cast<size_t>(c)] > boundary[static_cast<size_t>(c + 1)] - least) boundary[static_cast<size_t>(c)] = boundary[static_cast<size_t>(c + 1)] - least;
  CardSpans out;
  out.cards = cards;
  for (int c = 0; c < cards; ++c) {
    const int64_t lo = boundary[static_cast<size_t>(c)], hi = boundary[static_cast<size_t>(c + 1)];
    out.of[static_cast<size_t>(c)] = {.start = static_cast<int>(lo * piece), .len = static_cast<int>((hi - lo) * piece)};
  }
  return out;
}

// The equal split of `size` over `cards` cards in pieces of `piece`: card_spans with every weight alike.
[[nodiscard]] constexpr CardSpans even_card_spans(int size, int piece, int cards) {
  if (cards < 1 || cards > kCardSpansMax) throw std::invalid_argument("even_card_spans: 1 to 4 cards");
  constexpr std::array<uint32_t, kCardSpansMax> alike{1, 1, 1, 1};
  return card_spans(size, piece, 0, std::span<const uint32_t>(alike.data(), static_cast<size_t>(cards)));
}

// A card's part [begin, end) of the dimension its spans divide. Every reader of a divided dimension (a loader's rows
// and columns, a kernel shape's width, a row or column offset) takes it from here.
struct CardRange {
  int64_t begin = 0, end = 0;
  [[nodiscard]] constexpr int64_t size() const { return end - begin; }
  constexpr bool operator==(const CardRange &) const = default;
};
[[nodiscard]] constexpr CardRange card_range(const CardSpans &spans, int card) {
  if (card < 0 || card >= spans.cards) throw std::invalid_argument("card_range: a card outside the spans");
  return {.begin = spans[card].start, .end = spans[card].end()};
}

// Whether the spans cut [0, size) into one part per card, in card order, with no gap or overlap, each a whole
// number of `piece` and none empty.
[[nodiscard]] constexpr bool card_spans_tile(const CardSpans &spans, int64_t size, int piece) {
  if (spans.cards < 1 || spans.cards > kCardSpansMax || piece < 1) return false;
  int64_t next = 0;
  for (int c = 0; c < spans.cards; ++c) {
    if (spans[c].start != next || spans[c].len < 1 || spans[c].len % piece != 0) return false;
    next = spans[c].end();
  }
  return next == size;
}

// Whether every card holds the same length (the equal split of a size that divides by the cards).
[[nodiscard]] constexpr bool card_spans_alike(const CardSpans &spans) {
  for (int c = 1; c < spans.cards; ++c)
    if (spans[c].len != spans[0].len) return false;
  return true;
}

// The longest span of the table (what a buffer shared by the cards' shapes is sized for).
[[nodiscard]] constexpr int widest_card_span(const CardSpans &spans) {
  int widest = 0;
  for (int c = 0; c < spans.cards; ++c)
    if (spans[c].len > widest) widest = spans[c].len;
  return widest;
}

namespace card_spans_detail {

inline constexpr uint32_t kEqualPair[] = {1, 1};
inline constexpr uint32_t kEqualFour[] = {7, 7, 7, 7};
inline constexpr uint32_t kThreeToTwo[] = {3, 2};
inline constexpr uint32_t kNineToOne[] = {9, 1};
inline constexpr uint32_t kThreeToFive[] = {3, 5};

// Equal weights are the equal split, odd sizes included: card 0 of two takes size / 2, card c of four
// [size c / 4, size (c + 1) / 4).
static_assert(card_spans(7, 1, 0, kEqualPair) == CardSpans{.of = {{{0, 3}, {3, 4}}}, .cards = 2});
static_assert(card_spans(5, 1, 0, kEqualFour) == CardSpans{.of = {{{0, 1}, {1, 1}, {2, 1}, {3, 2}}}, .cards = 4});
static_assert(card_spans(640, 64, 0, kEqualPair) == CardSpans{.of = {{{0, 320}, {320, 320}}}, .cards = 2});
// Unequal weights: the nearest whole pieces (640 columns in 64-column pieces at 3 : 2 are 384 : 256).
static_assert(card_spans(640, 64, 0, kThreeToTwo) == CardSpans{.of = {{{0, 384}, {384, 256}}}, .cards = 2});
static_assert(card_spans(10, 1, 0, kThreeToTwo) == CardSpans{.of = {{{0, 6}, {6, 4}}}, .cards = 2});
// A boundary exactly between two pieces goes to the equal split's side (4 x 3 / 8 = 1.5 -> 2).
static_assert(card_spans(4, 1, 0, kThreeToFive) == CardSpans{.of = {{{0, 2}, {2, 2}}}, .cards = 2});
// The minimum holds against the weights (128 at 9 : 1 would be 115 : 13).
static_assert(card_spans(128, 1, 32, kNineToOne) == CardSpans{.of = {{{0, 96}, {96, 32}}}, .cards = 2});
static_assert(card_spans(128, 64, 1, kNineToOne) == CardSpans{.of = {{{0, 64}, {64, 64}}}, .cards = 2});
// The equal split by name, a card's range of it, and what tiles: 17,408 columns in 128-column groups.
static_assert(even_card_spans(17408, 128, 2) == CardSpans{.of = {{{0, 8704}, {8704, 8704}}}, .cards = 2});
static_assert(even_card_spans(17408, 128, 1) == CardSpans{.of = {{{0, 17408}}}, .cards = 1});
static_assert(card_range(even_card_spans(17408, 128, 2), 1) == CardRange{8704, 17408});
inline constexpr CardSpans kWideNarrow{.of = {{{0, 10752}, {10752, 6656}}}, .cards = 2};
static_assert(card_range(kWideNarrow, 1).size() == 6656 && widest_card_span(kWideNarrow) == 10752);
static_assert(card_spans_tile(kWideNarrow, 17408, 128) && !card_spans_alike(kWideNarrow));
static_assert(card_spans_alike(even_card_spans(17408, 128, 2)));
static_assert(!card_spans_tile(kWideNarrow, 17408, 256 * 128));  // 6,656 is not a whole piece
static_assert(!card_spans_tile(CardSpans{.of = {{{0, 10752}, {8704, 6656}}}, .cards = 2}, 17408, 128));  // an overlap
static_assert(!card_spans_tile(CardSpans{.of = {{{0, 8704}, {8704, 8576}}}, .cards = 2}, 17408, 128));  // short of the end
static_assert(!card_spans_tile(CardSpans{}, 17408, 128));  // no table

}  // namespace card_spans_detail

}  // namespace xenithium::util
