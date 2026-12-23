// Xenithium · the routed experts' per-card blob under expert TP (MoeShape::tp): a card holds one contiguous span of
// every expert's intermediate columns (its gate / up output columns, down's k), cut from the full int4 blob.
// Host-only (no SYCL): the kernels' shape (moe.hpp), the loader, the bake tools and the host tests share these
// definitions.
//
// A span is a util::CardSpan {start, len} in intermediate columns. The cards' spans are resolved once for a setup
// (util::card_spans; moe_even_spans is the equal split) and carried by the shape and layout structs: a reader takes
// its card's span from there and never divides the columns by the card count itself. What a span must start and end
// on depends on who reads it (the kMoeSpan* pieces below); moe_span_fault is the one legality check.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "xenithium/util/card_spans.hpp"

namespace xenithium::kernels {

// Byte offsets of the sections inside one expert blob (the qwen38 ExpertLayout):
// gate|up codes W4 [hidden/128][2 inter/16][1024] in the s4 operand order (pack.hpp w4_blocks_to_s4)
// down codes W4 [inter/128][hidden/16][1024] in pack_w4_gptq's nibble order
// gate|up scales fp16 [hidden/128][2 inter]
// down scales fp16 [inter/128][hidden]
struct MoeBlobLayout {
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;
};

// The column pieces a card's span starts and ends on, by what reads the span.
inline constexpr int kMoeSpanTile = 16;     // gate / up columns come in 16-column tiles: the unit of the equal split
inline constexpr int kMoeSpanQuarter = 32;  // the int4 per-card blob: its down codes are cut in 32-k quarter blocks at the least
inline constexpr int kMoeSpanHalf = 64;     // W4A8 decode (h's int8 groups), the rotated basis (H_64 blocks of h), the CPU path (64-k halves)
inline constexpr int kMoeSpanGroup = 128;   // a down scale row's k group; FP8 experts' 128 x 128 scale blocks, which no span may cut

// Why `span` cannot be a card's span of an expert's `inter` columns for a reader of `piece`-column pieces: the span
// and what it has to be. nullopt = legal (it starts and ends on whole pieces inside the expert and is not empty).
[[nodiscard]] std::optional<std::string> moe_span_fault(util::CardSpan span, int inter, int piece);
// The same for every card's span of a setup, which must also tile [0, inter) in card order.
[[nodiscard]] std::optional<std::string> moe_spans_fault(const util::CardSpans &spans, int inter, int piece);
// Throw std::invalid_argument("<who>: <fault>") for a span / a setup's spans with a fault.
void moe_check_span(util::CardSpan span, int inter, int piece, std::string_view who);
void moe_check_spans(const util::CardSpans &spans, int inter, int piece, std::string_view who);

// The equal split of `inter` columns over `cards` cards (1 .. util::kCardSpansMax): card c's columns
// [c inter / cards, (c + 1) inter / cards) when that is whole tiles, which every setup ran before spans. Whether a
// reader can take the result is moe_span_fault's question, per piece.
[[nodiscard]] util::CardSpans moe_even_spans(int inter, int cards);

// The down codes' k piece of a card's blob: 64-k half blocks while the span starts and ends on halves (one card, two
// cards), 32-k quarter blocks otherwise (four cards of 640 columns: 160 columns a card).
[[nodiscard]] constexpr int moe_tp_piece(util::CardSpan span) {
  return span.start % kMoeSpanHalf == 0 && span.len % kMoeSpanHalf == 0 ? kMoeSpanHalf : kMoeSpanQuarter;
}
// The 128-k groups a card's span touches = the down scale rows its blob holds (a span that starts or ends inside a
// group holds that group's row too: 320 columns from column 320 touch groups 2, 3 and 4).
[[nodiscard]] constexpr int moe_tp_scale_rows(util::CardSpan span) { return (span.end() - 1) / kMoeSpanGroup - span.start / kMoeSpanGroup + 1; }

// Per-card blob of an expert under MoeShape:tp, for the card's span of inter_c = span.len columns:
// gate|up codes W4 [hidden/128][2 inter_c/16][1024] (this card's gate tiles, then its up tiles)
// down codes W4 [inter_c/P][hidden/16][P x 8] (P-k pieces of the full 128-k blocks, P = moe_tp_piece)
// gate|up scales fp16 [hidden/128][2 inter_c]
// down scales fp16 [moe_tp_scale_rows][hidden] (the 128-k groups the card's pieces touch, in k order)
// The offsets depend on the span's length, the scale rows on where it starts too. Throws unless the span is legal in
// 32-column pieces. stride: bytes rounded up to 1 KiB (every block stays 1024-aligned).
[[nodiscard]] MoeBlobLayout moe_tp_layout(int hidden, int inter, util::CardSpan span, size_t *stride);
// That layout's stride alone: the bytes between two blobs of a card with this span.
[[nodiscard]] size_t moe_tp_stride(int hidden, int inter, util::CardSpan span);
// The bytes moe_split_tp writes of a card's blob: everything up to the end of its last down scale row.
[[nodiscard]] size_t moe_tp_content_bytes(const MoeBlobLayout &tp_lay, int hidden, util::CardSpan span);
// A card's blob (tp_lay = moe_tp_layout of its span) from a full blob (`full` in `full_lay, the qwen38 / pack_w4_gptq
// layout): the span's gate and up tiles and their scales, down's k pieces from the span's first, and the scale rows
// of the groups the span touches. Every byte of moe_tp_content_bytes is written.
void moe_split_tp(const MoeBlobLayout &full_lay, int hidden, int inter, util::CardSpan span, const uint8_t *full, const MoeBlobLayout &tp_lay, uint8_t *out);

}  // namespace xenithium::kernels
