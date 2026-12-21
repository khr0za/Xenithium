// One plan per card, indexed by (local layer * experts_per_layer + expert).
// Give every rank the same routing counts. Reserve storage before publishing a plan.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels::splitmoe {

// Strip overlapping XIQ down columns at 32-weight boundaries. Source is a
// card view (down already starts at dn_first). Gate and up remain contiguous.
// MXFP4 output is ready for pack_mxfp4. Each proxy down row holds dn_nb()
// fp16 scales followed by 8-byte IQ2 or 12-byte IQ3 groups. Scale index for
// group j is (h_off(card)/32 + j)/8. No weights are requantized here.
inline std::vector<uint8_t> compact_expert(const IqBlobLayout &l, const IqExpertView &v, int card) {
  const bool mx = l.dn == IqType::mxfp4;
  if (card < 0 || card >= l.cards || l.gu != l.dn || l.hidden <= 0 || l.hidden % 256 ||
      (!mx && l.dn != IqType::iq2_xxs && l.dn != IqType::iq3_xxs) ||
      !iq_tp_split_ok(l.inter, l.cards) || l.inter_c() % 32 || l.h_off(card) < 0 ||
      l.h_off(card) + l.inter_c() > l.dn_k() || v.dn_stride < unsigned(l.dn_row_bytes()))
    throw std::invalid_argument("Invalid compact expert slice");
  const size_t gu = size_t(l.gu_row_bytes()) * l.inter_c();
  const int first = l.h_off(card) / 32, groups = l.inter_c() / 32;
  const int block = iq_block_bytes(l.dn);
  const int width = mx ? 17 : (block - 2) / 8;
  const int scales = mx ? 0 : 2 * l.dn_nb();
  const size_t row = scales + size_t(groups) * width;
  std::vector<uint8_t> out(2 * gu + l.hidden * row);
  std::memcpy(out.data(), v.gate, gu);
  std::memcpy(out.data() + gu, v.up, gu);
  for (int i = 0; i < l.hidden; ++i) {
    const auto *src = v.down + size_t(i) * v.dn_stride;
    auto *dst = out.data() + 2 * gu + i * row;
    if (mx) {
      std::memcpy(dst, src + 17 * first, row);
      continue;
    }
    for (int b = 0; b < l.dn_nb(); ++b) std::memcpy(dst + 2 * b, src + b * block, 2);
    for (int j = 0; j < groups; ++j) {
      const auto *b = src + (first + j) / 8 * block;
      const int q = (first + j) % 8;
      auto *group = dst + scales + j * width;
      std::memcpy(group, b + 2 + 8 * q, 8);
      if (l.dn == IqType::iq3_xxs) std::memcpy(group + 8, b + 66 + 4 * q, 4);
    }
  }
  return out;
}

struct HobbitOptions {
  bool enabled = false;
  unsigned native_percent = 85;
  IqType proxy = IqType::iq2_xxs;
  float threshold = 0;  // Require an explicit, calibrated threshold when enabled.
};

// Sizes include alignment. Native VRAM can use a palette. DDR keeps the
// original GGML weights for the card's share of all three projections.
struct ExpertBytes {
  uint64_t hits;
  size_t native_vram, native_ddr, proxy_vram;
};

struct Placement {
  bool hot;
  size_t vram_offset, ddr_offset;
};

struct ExpertDispatch {
  bool cpu;
  IqType format;
  size_t offset;
};

class HobbitPolicy {
 public:
  HobbitPolicy(HobbitOptions options, std::span<const ExpertBytes> experts, size_t per_layer,
               size_t available_vram, size_t available_ddr) : options_(options) {
    if (!per_layer || experts.empty() || experts.size() % per_layer || options.native_percent > 100)
      throw std::invalid_argument("Invalid expert placement dimensions");
    if (options.enabled && (!(options.threshold > 0) || !std::isfinite(options.threshold) ||
        (options.proxy != IqType::iq2_xxs && options.proxy != IqType::iq3_xxs)))
      throw std::invalid_argument("HOBBIT requires a positive threshold and IQ2_XXS or IQ3_XXS");

    const size_t hot = (per_layer * options.native_percent + 50) / 100;
    std::vector<size_t> rank(per_layer);
    placements_.resize(experts.size());
    for (size_t base = 0; base < experts.size(); base += per_layer) {
      std::iota(rank.begin(), rank.end(), base);
      std::stable_sort(rank.begin(), rank.end(), [&](size_t a, size_t b) { return experts[a].hits > experts[b].hits; });
      for (size_t i = 0; i < per_layer; ++i) {
        const auto &e = experts[rank[i]];
        placements_[rank[i]] = {i < hot, vram_, ddr_};
        if (i < hot) {
          reserve(vram_, e.native_vram, available_vram);
        } else {
          reserve(ddr_, e.native_ddr, available_ddr);
          if (options.enabled) reserve(vram_, e.proxy_vram, available_vram);
        }
      }
    }
  }

  size_t vram_bytes() const { return vram_; }
  size_t ddr_bytes() const { return ddr_; }
  const Placement &placement(size_t id) const { return placements_.at(id); }

  // Decide per token before grouping row masks. Equality, invalid weights,
  // and a missing proxy always use the full native copy.
  ExpertDispatch route(size_t id, float weight, bool proxy_ready) const {
    const auto &p = placement(id);
    if (p.hot) return {false, IqType::mxfp4, p.vram_offset};
    if (options_.enabled && proxy_ready && weight >= 0 && weight < options_.threshold)
      return {false, options_.proxy, p.vram_offset};
    return {true, IqType::mxfp4, p.ddr_offset};
  }

 private:
  static void reserve(size_t &used, size_t bytes, size_t capacity) {
    if (!bytes || bytes > capacity - used) throw std::length_error("Missing expert storage or capacity exceeded");
    used += bytes;
  }

  HobbitOptions options_;
  std::vector<Placement> placements_;
  size_t vram_ = 0, ddr_ = 0;
};

}  // namespace xenithium::kernels::splitmoe
