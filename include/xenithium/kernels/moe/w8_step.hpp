// Xenithium · the 8-bit routed experts' decode launches (moe_fp8.cpp, moe_i8.cpp) as plain integer code: the grid of a
// gate_up / down launch, the rows a work-group computes and the size of gate_up's shared local memory. The kernels and
// the host gate (moe-w8-host) call the same functions.
#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/rows.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::w8 {

inline constexpr int kW = 16;  // columns per tile
inline constexpr int kR = 8;   // rows per DPAS chain at the most: a slot's rows run in blocks of 8

// A decode launch's work-group rows (grid dimension 0). The shared slot leads with one grid row per 8-row block of the
// step's rows (none when the shared slot has its own launches). Then the routed slots: up to the 32-row shape a grid row
// per (slot, 8-row block of the shape); on the 64-row shape one grid row per slot, whose work-group runs the slot's
// blocks one after the other (256 experts x 8 blocks were 2,048 grid rows, and a slot has 2 rows on average).
struct StepGrid {
  int shared_rows = 0;
  int slot_rows = 1;
  int live = 0;       // routed slots launched
  bool wide = false;  // the 64-row shape: two mask words, the h / partial rows by (row, rank) (moe.cpp's ranked scratch)
  [[nodiscard]] int rows0() const { return shared_rows + live * slot_rows; }
};
[[nodiscard]] inline StepGrid step_grid(int shape, int step_rows, int live, bool shared) {
  StepGrid g;
  g.wide = shape > kStepRows32;
  g.shared_rows = shared ? (step_rows + kR - 1) / kR : 0;
  g.slot_rows = g.wide ? 1 : (shape + kR - 1) / kR;
  g.live = live;
  return g;
}

// The M rows of a slot after its first `skip` rows, ascending (lo: rows 0-31, hi: rows 32-63, MoeRoute::mask and
// mask_hi[0]). Past the slot's last row the last row repeats (computed, never stored).
template <int M>
inline void mask_rows(uint32_t lo, uint32_t hi, int skip, int (&rows)[M]) {
  for (int i = 0; i < skip && (lo | hi) != 0u; ++i) {
    const bool in_lo = lo != 0u;
    lo &= lo - 1u;                // 0 stays 0
    hi &= in_lo ? ~0u : hi - 1u;  // hi's turn only once lo is empty
  }
  int last = 0;
#pragma unroll
  for (int i = 0; i < M; ++i) {
    const bool in_lo = lo != 0u;
    last = in_lo ? __builtin_ctz(lo) : hi != 0u ? 32 + __builtin_ctz(hi) : last;
    rows[i] = last;
    lo &= lo - 1u;
    hi &= in_lo ? ~0u : hi - 1u;
  }
}

// gate_up's shared local memory: one fp32 [rows][16] sum per (k part, gate | up). `rows` is the most rows a block of
// the launch holds: 8, or 1 for a 1-row step, whose 8 parts then take 1 KiB and not 8 KiB per work-group (the cards
// run as many work-groups at a time as their shared local memory holds).
[[nodiscard]] constexpr size_t gu_slm_bytes(int parts, int rows) { return 2 * static_cast<size_t>(parts) * rows * kW * sizeof(float); }

// ---- the 2048-byte weight blocks a decode item reads -------------------------------------------------------------
// A slot of c rows is single-use when its rows are one 8-row block: each of its tiles then has one reader in the launch
// and is read past L2 (tile/w8_load.hpp). A slot of more rows has several blocks on the same tiles: through L2.
[[nodiscard]] constexpr bool single_use(int c) { return c <= kR; }

// Block numbers in a blob's gate | up section (TI gate tiles, then TI up tiles per 128-k group) and its down section.
[[nodiscard]] constexpr ptrdiff_t gu_block(int TI, int j, int g, int up) { return (static_cast<ptrdiff_t>(g) * 2 + up) * TI + j; }
[[nodiscard]] constexpr ptrdiff_t dn_block(int T, int t, int g) { return static_cast<ptrdiff_t>(g) * T + t; }
// The block an item reads after the one named, -1 after its last. gate_up: gate g, up g, gate g + 1, ... below g1.
// down: tiles t0 .. t0 + TW - 1 of group g, then of g + 1, ... below CB.
[[nodiscard]] constexpr ptrdiff_t gu_next(int TI, int j, int g, int up, int g1) {
  return up == 0 ? gu_block(TI, j, g, 1) : g + 1 < g1 ? gu_block(TI, j, g + 1, 0) : -1;
}
[[nodiscard]] constexpr ptrdiff_t dn_next(int T, int t0, int TW, int g, int tw, int CB) {
  return tw + 1 < TW ? dn_block(T, t0 + tw + 1, g) : g + 1 < CB ? dn_block(T, t0, g + 1) : -1;
}

// XEN_W8_STREAM=1: a decode step's single-use experts stream past L2 on their row tier, two down tiles per item (default:
// 0, they read through L2 on 8 rows, one tile per item).
[[nodiscard]] inline bool stream_slots() {
  static const bool on = util::env_flag("XEN_W8_STREAM");
  return on;
}

// Output tiles per down item: 2 (they share each h load) while the routed slots still give two items per hardware
// thread of a card, else 1: a small step needs its items spread over the threads. T is a multiple of 8.
inline constexpr int kCardThreads = 2048;
[[nodiscard]] constexpr int dn_item_tiles(int live, int T) { return static_cast<int64_t>(live) * (T / 2) >= 2 * kCardThreads ? 2 : 1; }

// The W8A8 prompt gate_up (moe_rows_i8_gate_up_a8): item gid of a segment's 2 x TI (8-row half, 16-column tile)
// items. With the h quantiser in the launch a work-group is kA8QuantTiles items in gid order: the tiles of one
// 64-column scale group of one (segment, half), so its exits and barriers are uniform (TI is a multiple of 8: the
// int8 experts' per-card inter is whole 128-column blocks).
inline constexpr int kA8QuantTiles = 64 / kW;
struct A8Item {
  int seg, half, tile;
};
[[nodiscard]] constexpr size_t a8_seg_items(int TI) { return 2 * static_cast<size_t>(TI); }
[[nodiscard]] constexpr A8Item a8_item(size_t gid, int TI) {
  const size_t in_seg = gid % a8_seg_items(TI);
  return {static_cast<int>(gid / a8_seg_items(TI)), static_cast<int>(in_seg) / TI, static_cast<int>(in_seg) % TI};
}

}  // namespace xenithium::kernels::w8
