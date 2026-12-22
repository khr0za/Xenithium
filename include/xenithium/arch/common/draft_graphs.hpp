#pragma once
// The block drafter's recorded pass graphs (dflash.hpp): how many are kept, and which ones a server records before its
// first request. No SYCL: the host tests read it.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace xenithium::arch {

inline constexpr int kDraftGraphs = 96;           // XEN_DRAFT_GRAPHS unset
inline constexpr int kDraftGraphsWithSteps = 72;  // with XEN_STEP_GRAPHS: they share the same ~1 GiB per card
inline constexpr int kDraftGraphsLarge = 160;     // qwen38 on cards of kLargeCardGiB and more (DFlashOptions::graphs_large)
inline constexpr double kLargeCardGiB = 28;       // a 32 GB card reports about 30.3 GiB

// The most pass graphs kept (each about 10 MiB per card). env: XEN_DRAFT_GRAPHS; large: DFlashOptions::graphs_large
// (0 = the default on every card); card_gib: the smallest card's memory.
inline std::size_t draft_graph_cap(std::optional<long long> env, bool step_graphs, int large, double card_gib) {
  if (env) return static_cast<std::size_t>(std::max<long long>(4, *env));
  if (step_graphs) return kDraftGraphsWithSteps;
  return static_cast<std::size_t>(large > 0 && card_gib >= kLargeCardGiB ? large : kDraftGraphs);
}

// A pass shape: DFlash::pass's segments, context rows and block rows per segment, and the step's sequences.
struct DraftPassShape {
  int ns = 1, ctx_rows = 0, block_rows = 0, step_seqs = 1;
  bool operator==(const DraftPassShape &) const = default;
};

inline constexpr int kPrewarmSeqs = 4;  // steps of up to this many sequences: a TP2 replica's share of 16 streams

// The shapes that steps of 1..min(slots, kPrewarmSeqs) sequences run at depth_of(sequences) drafts each. shallow false:
// the first drafts after a prompt (one segment, no context rows) and the steady step (every segment verified and drafts
// again at full depth). shallow true: a lone sequence's shorter verifies (the confidence cut) and the shallower depths
// of two and more, deepest first.
inline std::vector<DraftPassShape> draft_prewarm_shapes(int slots, const std::function<int(int)> &depth_of, bool shallow) {
  std::vector<DraftPassShape> out;
  auto add = [&](const DraftPassShape &p) {
    if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
  };
  for (int s = 1; s <= std::min(slots, kPrewarmSeqs); ++s) {
    const int rows = depth_of(s) + 1;  // the anchor and its drafts
    if (rows < 2) continue;
    if (!shallow) {
      add({1, 0, rows, s});
      add({s, rows, rows, s});
      continue;
    }
    for (int r = rows - 1; r >= (s == 1 ? 1 : 2); --r) add({s, r, s == 1 ? rows : r, s});
  }
  return out;
}

}  // namespace xenithium::arch
