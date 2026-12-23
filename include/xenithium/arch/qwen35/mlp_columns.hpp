// Xenithium · the dense MLP's intermediate columns per card in the qwen35 runtime (it also runs arch llama and flint).
//
// The MLP is split between the cards by intermediate column: a card holds gate's and up's rows and down's k columns of
// its span. ONE table of spans, in columns, is fixed per load (ModelOptions::mlp_columns: the serving backend sets it,
// a load given none takes the equal split) and every reader takes its card's part from that table through
// util::card_range: the dense store's plan (stamp_mlp_columns), Mlp's widths and buffers, the LoRA placement, the
// model's scratch sizes and the memory plan. Nothing else divides the intermediate size by the card count.
// Host only (no SYCL): the placement code, the memory plan and the host tests read the same functions.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/card_spans.hpp"

namespace xenithium::arch::qwen35 {

// A card's span is whole groups of this many columns: one scale group of down's k (kernels::kW4Group), which is also
// whole 16-row tiles of gate and of up.
inline constexpr int kMlpColumnGroup = 128;

// The equal split: card c holds columns [I c / cards, I (c + 1) / cards). Throws std::invalid_argument when the
// intermediate size is not whole groups on every card.
[[nodiscard]] util::CardSpans mlp_even_columns(const Config &cfg, int cards);

// Throws std::invalid_argument naming the table and the fix unless `columns` holds one span per card of `cards` and
// the spans tile [0, cfg.inter) in whole groups.
void check_mlp_columns(const Config &cfg, const util::CardSpans &columns, int cards);

// The table a load runs: `given` checked for `cards`, or the equal split when none was given (cards 0).
[[nodiscard]] util::CardSpans mlp_columns_of(const Config &cfg, const util::CardSpans &given, int cards);

// "8704:8704": the cards' column counts in card order, for refusals and logs.
[[nodiscard]] std::string mlp_columns_text(const util::CardSpans &columns);

// "84:52 of 136 MLP column groups": the table as a load log and the memory plan name it (--tp-split's effective split).
[[nodiscard]] std::string mlp_split_text(const Config &cfg, const util::CardSpans &columns);

// The narrowest span a card takes when two cards' weights divide the columns (--tp-split): the narrowest the uneven
// tables were run at on the cards (the whole-matrix reference of the probe's mlp35split, and the whole model's KL and
// identity gates at 84:52 of the 27B's 136 groups). At 52 groups and more a card's gate | up stays past every width
// the many-row kernels switch their form or route at (8,192 and 6,144 output columns against 2 x 6,656), and down's
// decode k split follows its output width alone (the hidden size), so it is the same on both cards.
inline constexpr int kMlpLeastColumnGroups = 52;

// The table nearest two card weights (card 0's first): whole groups, no card under kMlpLeastColumnGroups, a boundary
// exactly between two groups to the equal split's side; equal weights give mlp_even_columns itself. Throws
// std::invalid_argument for an intermediate size that is not whole groups or holds no two least spans.
[[nodiscard]] util::CardSpans mlp_columns_by_weights(const Config &cfg, std::span<const uint32_t, 2> weights);

// What two cards hold of a dense store, by whether it follows the MLP's table.
struct DenseBytesByPart {
  std::array<double, 2> other{};  // per card: every slice but the dense MLP's split matrices
  double mlp = 0;                 // both cards' dense-MLP matrices together (a card's part grows with its columns)
};
// The parts of `plan` (a two-card dense plan stamped with any table) from the checkpoint's tensor headers.
[[nodiscard]] DenseBytesByPart dense_bytes_by_part(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan);

// The table at which the two cards take the same time to read their dense bytes once, each at its own bandwidth
// (read_gbs, GB/s): a decode step reads every resident weight once, so this balances the step's read between the
// cards. Card c then holds bytes in proportion to its bandwidth: other[c] + its share of the MLP. Cards of one
// bandwidth take the equal split itself; the result is rounded and bounded as mlp_columns_by_weights.
[[nodiscard]] util::CardSpans mlp_columns_balancing_reads(const Config &cfg, const DenseBytesByPart &bytes, std::array<double, 2> read_gbs);

// Gives the table to every dense-MLP matrix of a dense plan that is split over the cards: gate (with up appended) by
// rows, down by columns.
void stamp_mlp_columns(std::vector<model::DenseSpec> &plan, const util::CardSpans &columns);

// The load's guard against a gate, up or down slice that names other columns than its card's span (a shape check
// cannot see it: every slice would still have the right size). Throws std::runtime_error naming the tensor and the two
// ranges (load::check_slices_follow over the plan's dense-MLP matrices).
void check_mlp_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, const Config &cfg, const util::CardSpans &columns);

}  // namespace xenithium::arch::qwen35
