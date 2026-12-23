// Xenithium · how many pieces a setup's cards hold when every card keeps its own part of each piece: a routed
// expert under expert TP is one blob per card, and the cards' blobs differ in bytes once their column spans do. One
// rule for the load (qwen38 Model: the hot experts, the expert cache's slots) and its plan (memory::fit), so --plan
// counts the pieces the load places.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace xenithium::memory {

// One card's room for the pieces and the bytes its part of one piece takes.
struct CardRoom {
  double room_bytes = 0;
  double bytes_each = 0;
};

// The pieces one card's room holds, from 0 to `most`.
[[nodiscard]] constexpr int64_t pieces_card_holds(const CardRoom &card, int64_t most) {
  return std::clamp<int64_t>(static_cast<int64_t>(std::max(0.0, card.room_bytes) / card.bytes_each), 0, most);
}

// The pieces every card holds: the least over the cards of (the card's room / its bytes of one piece), from 0 to
// `most`. A piece is whole only when every card holds its part, so the card with the least count bounds them all;
// cards whose parts are one size are bounded by the card with the least room. No cards (no reading): `most`.
[[nodiscard]] constexpr int64_t pieces_every_card_holds(std::span<const CardRoom> cards, int64_t most) {
  int64_t pieces = most;
  for (const CardRoom &c : cards) pieces = std::min(pieces, pieces_card_holds(c, most));
  return pieces;
}

// The card that bounds them: the first whose own count is the least (0 without cards).
[[nodiscard]] constexpr int card_bounding_pieces(std::span<const CardRoom> cards, int64_t most) {
  size_t bound = 0;
  for (size_t c = 1; c < cards.size(); ++c)
    if (pieces_card_holds(cards[c], most) < pieces_card_holds(cards[bound], most)) bound = c;
  return static_cast<int>(bound);
}

}  // namespace xenithium::memory
