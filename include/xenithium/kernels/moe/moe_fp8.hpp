// Xenithium · the routed experts as FP8 E4M3 with 128 x 128 block scales (MoeShape::fp8), W8A16: every code is widened to
// bf16 exactly inside the DPAS tile (tile/fp8_tile.hpp, which yields w x 2^-8), each 128-k group's fp32 sum takes its
// block's scale x 2^8, and the gate / up / h / y rounding points are the int4 path's (moe.hpp): g, u, h bf16, y fp32
// (decode, bf16 under MoeShape::down_bf16) or bf16 (moe_rows). The blob is fp8_experts.hpp's per-card TP layout.
//
// moe_decode and moe_rows call these for the routed slots when MoeShape::fp8; routing, the combine and the wires are
// the int4 path's launches, and so is the shared expert unless the decode launches carry it (MoeShape::w8_fused). A
// slot's / segment's rows are packed in ascending order into blocks of 8;
// a block of 1, 2, 3-4 or 5-8 rows computes on a DPAS repeat count of 1, 2, 4 or 8 (the row tiers of w8_rows.hpp; a
// short tier's tail repeats the last row and is never stored). A row's sums do not depend on its tier: the same bits
// as the 8-row body. No W4A8, no rotation. Host reference: fp8_gate_up_ref / fp8_down_ref (fp8_experts.hpp).
#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

// fp8_expert_layout's sections as the MoeWeights::blob offsets (stride: its blob stride, optional).
MoeBlobLayout moe_fp8_blob(int hidden, int inter, int cards, size_t *stride = nullptr);

// Decode: gate_up of routed slots [0, live) of the route record -> sc.h (moe.cpp's entries: [slot x shape + row] up to
// the 32-row shape, by (row, rank) on the 64-row shape; max(inter, shared_inter) columns), h = bf16(silu(bf16 g) bf16 u);
// ksplit work-items per tile share k (1, 2, 4 or 8; parts summed in order). shape: 4, 8, 16, 32 or 64 rows.
// step_rows: the step's rows (0: not known, up to `shape`); a 1-row step takes the launch with 1 KiB of shared local
// memory per work-group at ksplit 8 (8 KiB else). shared: the shared expert's work-groups lead the grid (moe.cpp's
// shared sums at this ksplit, in the order written: this file is compiled precise) -> sc.h's shared entries.
sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                            int ksplit = 8, int step_rows = 0, bool shared = false);
// Decode: down of routed slots [0, live) -> sc.partial ([entry][hidden] fp32: this card's k part of y_e).
// shared_parts 1, 2 or 4: the shared expert's work-groups lead the grid, its k in that many parts (0: not in this launch).
sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc, int step_rows = 0,
                         int shared_parts = 0);

// moe_rows: gate_up of the segments -> sc.h ([list row][inter_local]); down -> sc.y ([list row][hidden], bf16).
sycl::event moe_rows_fp8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_fp8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc);

// moe_rows with the block list (MoeRowsScratch::blk): a work-group per block of <= kMoeBlkRows list rows of one expert
// (moe_rows_fp8_blk.cpp), each FP8 tile loaded and widened once per block.
// blk_rows: the block list's most rows per block, kMoeBlkRows or kMoeFp8BlkRows (the same bits).
inline constexpr int kMoeFp8BlkRows = 64;
[[nodiscard]] bool moe_rows_fp8_blk_shape(const MoeShape &s);
// 64 with 256 columns per card (two cards), else 32: 64 rows take two threads per 16 columns, and a core has 32.
[[nodiscard]] int moe_rows_fp8_blk_rows_max(const MoeShape &s);
sycl::event moe_rows_fp8_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc,
                                     int blk_rows);
sycl::event moe_rows_fp8_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc, int blk_rows);

}  // namespace xenithium::kernels
