// Xenithium · the routed experts' per-card blob under expert TP: span legality, the layout, the cut from a full blob.
#include "xenithium/kernels/moe/tp_blob.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"  // kW4BlockBytes

namespace xenithium::kernels {
namespace {

std::string span_text(util::CardSpan span, int inter) {
  return "columns [" + std::to_string(span.start) + ", " + std::to_string(span.end()) + ") of " + std::to_string(inter);
}

}  // namespace

std::optional<std::string> moe_span_fault(util::CardSpan span, int inter, int piece) {
  const bool inside = span.start >= 0 && span.len > 0 && span.end() <= inter;
  if (inside && span.start % piece == 0 && span.len % piece == 0) return std::nullopt;
  return "a card's span of the expert columns is " + span_text(span, inter) + "; it must start and end on whole " + std::to_string(piece) +
         "-column pieces inside the expert (take a split of the cards in " + std::to_string(piece) + "-column pieces)";
}

std::optional<std::string> moe_spans_fault(const util::CardSpans &spans, int inter, int piece) {
  if (spans.cards < 1 || spans.cards > util::kCardSpansMax)
    return "the expert columns are split over " + std::to_string(spans.cards) + " cards; a setup has 1 to " + std::to_string(util::kCardSpansMax) +
           " (set the cards' spans: moe_even_spans is the equal split)";
  int next = 0;
  for (int c = 0; c < spans.cards; ++c) {
    if (auto fault = moe_span_fault(spans[c], inter, piece)) return fault;
    if (spans[c].start != next)
      return "card " + std::to_string(c) + "'s span of the expert columns is " + span_text(spans[c], inter) + " but the cards before it end at column " +
             std::to_string(next) + "; the cards' spans must follow each other from column 0";
    next = spans[c].end();
  }
  if (next != inter)
    return "the cards' spans of the expert columns end at column " + std::to_string(next) + " of " + std::to_string(inter) + "; together they must cover every column";
  return std::nullopt;
}

void moe_check_span(util::CardSpan span, int inter, int piece, std::string_view who) {
  if (const auto fault = moe_span_fault(span, inter, piece)) throw std::invalid_argument(std::string(who) + ": " + *fault);
}

void moe_check_spans(const util::CardSpans &spans, int inter, int piece, std::string_view who) {
  if (const auto fault = moe_spans_fault(spans, inter, piece)) throw std::invalid_argument(std::string(who) + ": " + *fault);
}

util::CardSpans moe_even_spans(int inter, int cards) {
  if (cards < 1 || cards > util::kCardSpansMax || inter < 0 || inter % kMoeSpanTile)
    throw std::invalid_argument("moe_even_spans: " + std::to_string(inter) + " expert columns over " + std::to_string(cards) + " cards; whole " +
                                std::to_string(kMoeSpanTile) + "-column tiles over 1 to " + std::to_string(util::kCardSpansMax) + " cards");
  std::array<uint32_t, util::kCardSpansMax> alike;
  alike.fill(1);
  return util::card_spans(inter, kMoeSpanTile, 0, std::span<const uint32_t>(alike.data(), static_cast<size_t>(cards)));
}

MoeBlobLayout moe_tp_layout(int hidden, int inter, util::CardSpan span, size_t *stride) {
  if (hidden <= 0 || hidden % kMoeSpanGroup) throw std::invalid_argument("moe_tp_layout: hidden " + std::to_string(hidden) + " must be a multiple of 128");
  moe_check_span(span, inter, kMoeSpanQuarter, "moe_tp_layout");
  const size_t H = static_cast<size_t>(hidden), Ic = static_cast<size_t>(span.len);
  MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = H * 2 * Ic / 2;
  l.gu_scales = l.dn_codes + Ic * H / 2;
  l.dn_scales = l.gu_scales + (H / kMoeSpanGroup) * 2 * Ic * 2;
  if (stride) *stride = (moe_tp_content_bytes(l, hidden, span) + 1023) / 1024 * 1024;  // 1 KiB: every block stays 1024-aligned
  return l;
}

size_t moe_tp_stride(int hidden, int inter, util::CardSpan span) {
  size_t stride = 0;
  (void)moe_tp_layout(hidden, inter, span, &stride);
  return stride;
}

size_t moe_tp_content_bytes(const MoeBlobLayout &tp_lay, int hidden, util::CardSpan span) {
  return tp_lay.dn_scales + static_cast<size_t>(moe_tp_scale_rows(span)) * static_cast<size_t>(hidden) * 2;
}

void moe_split_tp(const MoeBlobLayout &fl, int hidden, int inter, util::CardSpan span, const uint8_t *full, const MoeBlobLayout &tl, uint8_t *out) {
  moe_check_span(span, inter, kMoeSpanQuarter, "moe_split_tp");
  constexpr int kW = kMoeSpanTile, kGroup = kMoeSpanGroup;
  const int H = hidden, I = inter, Ic = span.len, G = H / kGroup, ti = I / kW, tic = Ic / kW, tile0 = span.start / kW, tiles = H / kW;
  const int PK = moe_tp_piece(span), NP = Ic / PK, PG = kGroup / PK, piece0 = span.start / PK;
  const size_t PB = static_cast<size_t>(PK) * kW4BlockBytes / kGroup;  // a piece's bytes
  // gate|up codes: per k group, this card's gate tiles then its up tiles (whole blocks: the s4 order is kept).
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic) * kW4BlockBytes,
                  full + fl.gu_codes + (static_cast<size_t>(g) * 2 * ti + proj * ti + tile0) * kW4BlockBytes, static_cast<size_t>(tic) * kW4BlockBytes);
  // gate|up scales: [g][2 I] -> [g][2 Ic].
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_scales + (static_cast<size_t>(g) * 2 * Ic + proj * Ic) * 2, full + fl.gu_scales + (static_cast<size_t>(g) * 2 * I + proj * I + span.start) * 2,
                  static_cast<size_t>(Ic) * 2);
  // down: local piece h = global piece piece0 + h = piece (gp % PG) of the full block gp / PG (contiguous bytes: a
  // block's k rows are in order, 16 bytes per k pair).
  for (int h = 0; h < NP; ++h) {
    const int gp = piece0 + h, g = gp / PG;
    const size_t off = static_cast<size_t>(gp % PG) * PB;
    for (int t = 0; t < tiles; ++t)
      std::memcpy(out + tl.dn_codes + (static_cast<size_t>(h) * tiles + t) * PB, full + fl.dn_codes + (static_cast<size_t>(g) * tiles + t) * kW4BlockBytes + off, PB);
  }
  // down scales: local row r = the full expert's row of group group0 + r (callers rely on the split writing every
  // byte up to moe_tp_content_bytes).
  const int group0 = span.start / kGroup;
  std::memcpy(out + tl.dn_scales, full + fl.dn_scales + static_cast<size_t>(group0) * H * 2, static_cast<size_t>(moe_tp_scale_rows(span)) * H * 2);
}

}  // namespace xenithium::kernels
