// Index maths of the GQA kernels (gqa.hpp), without SYCL: the kernels and the host test (test_gqa_muse_host.cpp) use the
// same functions.
#pragma once

namespace xenithium::kernels {

inline constexpr int kGqaSplits = 64;  // most context splits per (row, kv head)
inline constexpr int kGqaWinSplits = 16;  // a windowed layer's splits (GqaShape::window)
inline constexpr int kGqaIndexTile = 64;  // tokens per tile = per KV page (kTile, kPage)

// Tiles that `rows` consecutive rows of a windowed layer can touch, at any position: also the pages a KV ring needs.
constexpr int gqa_win_tiles(int window, int rows) { return (window + rows - 2) / kGqaIndexTile + 2; }
// The splits of arch muse's windowed layers (window 2048: 34 tiles for up to 16 rows); never fewer than the other shapes'.
constexpr int gqa_wide_win_splits(int window) {
  const int t = gqa_win_tiles(window, 16);
  return t > kGqaWinSplits ? t : kGqaWinSplits;
}
// The first tile that the row at position pos reads.
constexpr int gqa_win_lo_tile(int pos, int window) { return (pos + 1 > window ? pos + 1 - window : 0) / kGqaIndexTile; }
// Split sp's tile: the one tile t in [lo0, lo0 + splits) with t % splits == sp.
constexpr int gqa_win_split_tile(int lo0, int sp, int splits) { return lo0 + ((sp - lo0 % splits) % splits + splits) % splits; }
// The logical page of a position (GqaCache::ring_pages; 0 = no ring).
constexpr int gqa_ring_page(int pos, int ring) { return ring > 0 ? (pos / kGqaIndexTile) % ring : pos / kGqaIndexTile; }

// Columns of q head h in the q | gate | k | v projection. Interleaved: [q_0 | gate_0 | q_1 | gate_1 ..]; block (arch
// muse): [q_0 .. q_hq-1 | gate_0 .. gate_hq-1].
constexpr int gqa_q_stride(bool gate, bool gate_block, int head_dim) { return (gate && !gate_block ? 2 : 1) * head_dim; }
constexpr int gqa_gate_col(bool gate_block, int hq, int h, int head_dim) { return gate_block ? (hq + h) * head_dim : (2 * h + 1) * head_dim; }

}  // namespace xenithium::kernels
