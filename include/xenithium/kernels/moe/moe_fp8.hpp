// Changed by khr0za.
// Xenithium · the routed experts as FP8 E4M3 with 128 x 128 block scales (MoeShape::fp8), W8A16: every code is widened to
// bf16 exactly inside the DPAS tile (tile/fp8_tile.hpp, which yields w x 2^-8), each 128-k group's fp32 sum takes its
// block's scale x 2^8, and the gate / up / h / y rounding points are the int4 path's (moe.hpp): g, u, h bf16, y fp32
// (decode, bf16 under MoeShape::down_bf16) or bf16 (moe_rows). The blob is fp8_experts.hpp's per-card TP layout.
//
// The other weight form of the same kernels, MoeShape::i8g32: signed int8 codes with one bf16 scale per (output column,
// 32 k), in i8g32_experts.hpp's blob (tile/i8_tile.hpp's chain_g32). Each 32-k group is its own DPAS chain from zero, then
// acc = fma(sum, scale, acc) in k order. Host reference: i8g32_gate_up_ref / i8g32_down_ref.
//
// The third, MoeShape::nvfp4: 4-bit floats with one E4M3 scale per (output column, 16 k) in nvfp4_experts.hpp's blob. Code x
// scale is exact in the bf16 weight operand, so a k part's sum is one DPAS chain over all its k, then x the matrix's
// multiplier. Host reference: nvfp4_gate_up_ref / nvfp4_down_ref.
//
// Every function below takes each form, by MoeShape::format.
//
// moe_decode and moe_rows call these for the routed slots when MoeShape::fp8; routing, the combine and the wires are
// the int4 path's launches, and so is the shared expert unless the decode launches carry it (MoeShape::w8_fused). A
// slot's / segment's rows are packed in ascending order into blocks of 8
// (a short block's tail repeats the last row and is never stored). A decode block computes on a DPAS repeat count of 8, or
// of 1 in a 1-row step; a moe_rows block of 1, 2, 3-4 or 5-8 rows on 1, 2, 4 or 8 (the row tiers of w8_rows.hpp). A row's sums do not depend on its tier: the same bits
// as the 8-row body. No W4A8, no rotation. Host reference: fp8_gate_up_ref / fp8_down_ref (fp8_experts.hpp).
#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/i8g32_experts.hpp"
#include "xenithium/kernels/moe/nvfp4_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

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

// moe_rows with the block list (MoeRowsScratch::blk): the same outputs with the same bits, a work-group per block of
// <= kMoeBlkRows list rows of one expert, each weight tile loaded and widened once per block (moe_rows_fp8_blk.cpp).
// moe_rows_fp8_blk_shape: this card's columns are 16 or 32 tiles in whole 128-k scale groups, hidden a multiple of 256.
[[nodiscard]] bool moe_rows_fp8_blk_shape(const MoeShape &s);
sycl::event moe_rows_fp8_gate_up_blk(sycl::queue &q, const MoeShape &s, int max_blks, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_fp8_down_blk(sycl::queue &q, const MoeShape &s, int max_blks, const MoeWeights &w, const MoeRowsScratch &sc);

}  // namespace xenithium::kernels
