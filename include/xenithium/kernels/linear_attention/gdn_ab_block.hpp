// Changed by khr0za.
// Xenithium · the GDN a | b dots' sub-group block (gdn_rows_ab): how many rows and heads one 16-lane sub-group takes,
// as a pure function of the launch profile and the call. Each dot keeps the one-dot form's order whatever the block, so
// the choice moves no bit, only how often x and the weights are re-read. gdn_rows_ab launches by it, and the sweep
// tool (blueshift-probe tune) and the host tests read the same rule. Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

enum class GdnAbBlock {
  one_dot,  // 1 row x 1 head (the heads not a multiple of kGdnAbHeads)
  one_row,  // 1 row x kGdnAbHeads heads
  four_rows,  // kGdnAbManyRowsBlock rows x kGdnAbHeads heads
  big,  // kGdnAbBigRowsBlock rows x kGdnAbBigHeads heads
};

inline constexpr int kGdnAbHeads = 4;  // a | b heads per sub-group (1 if it does not divide the heads)
inline constexpr int kGdnAbManyRowsBlock = 4;
inline constexpr int kGdnAbBigRowsBlock = 8;
inline constexpr int kGdnAbBigHeads = 8;
inline constexpr int kGdnAbDotsPerHead = 2;  // a and b: two dots per v head and row (GdnShape::ab_n)

constexpr int gdn_ab_block_rows(GdnAbBlock block) {
  switch (block) {
    case GdnAbBlock::one_dot:
    case GdnAbBlock::one_row: return 1;
    case GdnAbBlock::four_rows: return kGdnAbManyRowsBlock;
    case GdnAbBlock::big: return kGdnAbBigRowsBlock;
  }
  return 1;
}

constexpr int gdn_ab_block_heads(GdnAbBlock block) {
  switch (block) {
    case GdnAbBlock::one_dot: return 1;
    case GdnAbBlock::one_row:
    case GdnAbBlock::four_rows: return kGdnAbHeads;
    case GdnAbBlock::big: return kGdnAbBigHeads;
  }
  return 1;
}

// Whether `block` can run a call of `v_heads` v heads a card (its heads per sub-group divide them).
constexpr bool gdn_ab_block_fits(GdnAbBlock block, int v_heads) { return v_heads % gdn_ab_block_heads(block) == 0; }

// Hardware threads a call of `rows` rows launches with `block`: one 16-lane sub-group (one thread) per block.
[[nodiscard]] constexpr int64_t gdn_ab_threads(GdnAbBlock block, int rows, int v_heads) {
  const int64_t row_blocks = (rows + gdn_ab_block_rows(block) - 1) / gdn_ab_block_rows(block);
  return row_blocks * (int64_t{kGdnAbDotsPerHead} * v_heads / gdn_ab_block_heads(block));
}

// The blocks of 4 or more heads, from the fewest dots a sub-group to the most: each larger one re-reads x and the
// weights less often and launches fewer threads.
inline constexpr GdnAbBlock kGdnAbBlocksBySize[] = {GdnAbBlock::one_row, GdnAbBlock::four_rows, GdnAbBlock::big};

// The block gdn_rows_ab takes for `rows` rows of `v_heads` v heads a card on a card of profile `p`: the smallest block
// whose launch fits one wave of the card's thread slots, else the largest that divides the heads. Why whole waves:
// swept over 128-1,536 rows at 12 / 24 / 48 v heads a card (both models' hidden sizes) on a B70 and on a B70 held to
// 1,280 / 1,024 thread slots, this block was the fastest at every shape; a smaller block spilling into a second wave
// ran up to 2.8x its time, a larger one leaving the card part idle up to 1.12x.
[[nodiscard]] constexpr GdnAbBlock gdn_ab_block(const rt::LaunchProfile &p, int rows, int v_heads) {
  if (v_heads % kGdnAbHeads) return GdnAbBlock::one_dot;
  GdnAbBlock widest = GdnAbBlock::one_row;
  for (GdnAbBlock block : kGdnAbBlocksBySize) {
    if (!gdn_ab_block_fits(block, v_heads)) continue;
    widest = block;
    if (gdn_ab_threads(block, rows, v_heads) <= p.thread_slots) return block;
  }
  return widest;
}

}  // namespace xenithium::kernels
