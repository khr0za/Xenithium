// Xenithium · the dense MLP's intermediate columns per card (arch/qwen35/mlp_columns.hpp).
#include "xenithium/arch/qwen35/mlp_columns.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/dense_layout.hpp"

namespace xenithium::arch::qwen35 {

static_assert(kMlpColumnGroup == kernels::kW4Group, "a card's MLP columns are whole scale groups of down's k");

namespace {

bool split_mlp_matrix(const model::DenseSpec &sp) {
  return sp.comp == model::Component::dense_mlp && (sp.split == model::DenseSpec::Split::rows || sp.split == model::DenseSpec::Split::cols);
}

}  // namespace

util::CardSpans mlp_even_columns(const Config &cfg, int cards) {
  if (cards < 1 || cards > util::kCardSpansMax || cfg.inter < 1 || cfg.inter % (cards * kMlpColumnGroup))
    throw std::invalid_argument("qwen35 mlp: intermediate size " + std::to_string(cfg.inter) + " does not split over " + std::to_string(cards) +
                                " card(s) in whole " + std::to_string(kMlpColumnGroup) + "-column groups");
  return util::even_card_spans(cfg.inter, kMlpColumnGroup, cards);
}

std::string mlp_columns_text(const util::CardSpans &columns) {
  std::string text;
  for (int c = 0; c < columns.cards; ++c) text += (c ? ":" : "") + std::to_string(columns[c].len);
  return text.empty() ? "(none)" : text;
}

std::string mlp_split_text(const Config &cfg, const util::CardSpans &columns) {
  std::string groups;
  for (int c = 0; c < columns.cards; ++c) groups += (c ? ":" : "") + std::to_string(columns[c].len / kMlpColumnGroup);
  return groups + " of " + std::to_string(cfg.inter / kMlpColumnGroup) + " MLP column groups";
}

util::CardSpans mlp_columns_by_weights(const Config &cfg, std::span<const uint32_t, 2> weights) {
  if (cfg.inter < 1 || cfg.inter % kMlpColumnGroup || cfg.inter < 2 * kMlpLeastColumnGroups * kMlpColumnGroup)
    throw std::invalid_argument("qwen35 mlp: intermediate size " + std::to_string(cfg.inter) + " does not give two cards " + std::to_string(kMlpLeastColumnGroups) +
                                " groups of " + std::to_string(kMlpColumnGroup) + " columns each (an uneven split needs them; the equal split does not)");
  if (util::card_weights_equal(weights)) return mlp_even_columns(cfg, static_cast<int>(weights.size()));
  return util::card_spans(cfg.inter, kMlpColumnGroup, kMlpLeastColumnGroups * kMlpColumnGroup, weights);
}

DenseBytesByPart dense_bytes_by_part(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan) {
  DenseBytesByPart bytes;
  for (const load::DenseSlice &slice : load::dense_slices(ck, plan, static_cast<int>(bytes.other.size()))) {
    const model::DenseSpec &spec = plan[slice.spec];
    if (spec.split == model::DenseSpec::Split::host) continue;  // host RAM: no card reads it (load::dense_card_bytes leaves it out too)
    if (split_mlp_matrix(spec)) bytes.mlp += static_cast<double>(slice.bytes);
    else bytes.other[static_cast<size_t>(slice.card)] += static_cast<double>(slice.bytes);
  }
  return bytes;
}

util::CardSpans mlp_columns_balancing_reads(const Config &cfg, const DenseBytesByPart &bytes, std::array<double, 2> read_gbs) {
  if (read_gbs[0] == read_gbs[1] || read_gbs[0] <= 0 || read_gbs[1] <= 0 || bytes.mlp <= 0) return mlp_even_columns(cfg, static_cast<int>(read_gbs.size()));
  // Card 0 reads other[0] + share x mlp in the time card 1 reads other[1] + (1 - share) x mlp when its bytes are its
  // bandwidth's part of all the bytes.
  const double all_bytes = bytes.other[0] + bytes.other[1] + bytes.mlp;
  const double share = (all_bytes * read_gbs[0] / (read_gbs[0] + read_gbs[1]) - bytes.other[0]) / bytes.mlp;
  // The share as two whole weights for the one rounding rule (util::card_spans); a share outside (0, 1) is a card that
  // would hold no MLP at all, which the least span bounds.
  constexpr double kShareUnits = 65536;
  const auto card0 = static_cast<uint32_t>(std::clamp(std::lround(share * kShareUnits), 1L, static_cast<long>(kShareUnits) - 1));
  const std::array<uint32_t, 2> weights = {card0, static_cast<uint32_t>(kShareUnits) - card0};
  return mlp_columns_by_weights(cfg, weights);
}

void check_mlp_columns(const Config &cfg, const util::CardSpans &columns, int cards) {
  if (columns.cards != cards)
    throw std::invalid_argument("qwen35 mlp: the MLP's columns " + mlp_columns_text(columns) + " name " + std::to_string(columns.cards) + " card(s), the load runs on " +
                                std::to_string(cards) + " (ModelOptions::mlp_columns: mlp_even_columns for the load's cards, or none for the equal split)");
  if (!util::card_spans_tile(columns, cfg.inter, kMlpColumnGroup))
    throw std::invalid_argument("qwen35 mlp: the MLP's columns " + mlp_columns_text(columns) + " do not tile the intermediate size " + std::to_string(cfg.inter) +
                                " in whole " + std::to_string(kMlpColumnGroup) + "-column groups from column 0 (take spans that add up to it, each a multiple of " +
                                std::to_string(kMlpColumnGroup) + ")");
}

util::CardSpans mlp_columns_of(const Config &cfg, const util::CardSpans &given, int cards) {
  if (given.cards == 0) return mlp_even_columns(cfg, cards);
  check_mlp_columns(cfg, given, cards);
  return given;
}

void stamp_mlp_columns(std::vector<model::DenseSpec> &plan, const util::CardSpans &columns) {
  for (model::DenseSpec &sp : plan)
    if (split_mlp_matrix(sp)) sp.spans = columns;
}

void check_mlp_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, const Config &cfg, const util::CardSpans &columns) {
  std::vector<size_t> mlp_specs;
  for (size_t i = 0; i < plan.size(); ++i)
    if (split_mlp_matrix(plan[i])) mlp_specs.push_back(i);
  load::check_slices_follow(plan, load::dense_slices(ck, plan, columns.cards), mlp_specs, columns, cfg.inter, kMlpColumnGroup);
}

}  // namespace xenithium::arch::qwen35
