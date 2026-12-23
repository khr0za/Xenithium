// Xenithium · the routed experts as signed int8 with one scale per output row (MoeShape::i8; the "w8r1" blobs of
// i8_experts.hpp, the FP8 blob's sections and code order).
//
// W8A16 (decode and moe_rows): every code is widened to bf16 exactly inside the DPAS tile (tile/i8_tile.hpp). gate / up:
// k is cut into kI8Parts fixed parts, each one DPAS chain from zero; the parts are added in order and the total takes
// the output row's scale. down: one chain over the card's k, times the row's scale. Rounding points: g, u, h bf16, y
// fp32 (decode; bf16 under MoeShape::down_bf16) or bf16 (moe_rows).
//
// A row's g, u and h depend on no other row and on no launch shape: the decode k split only says which item computes
// which fixed part, the row tiers (w8_rows.hpp) only how many rows a DPAS call carries, and moe_rows computes the same
// parts in the same order. This file is compiled with -fp-model=precise, so the part sum and silu keep their written
// order. A token keeps these bits whatever shares its step or its prompt call.
//
// W8A8 (moe_rows only, MoeRowsScratch::xq / xs / hq / hs; moe_rows' a8 with MoeShape::i8): x and h as int8 with one
// scale per (row, 128 k) / (row, 64 k) (row_quant.hpp), s8 x s8 DPAS into int32 (exact), acc = fma(dot, activation
// scale, acc) over the groups in order, times the output row's scale. Always 8 rows per call (the tail repeats the
// last row). Host references: i8_experts.hpp.
#pragma once

#include <cstddef>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::kernels {

// i8_expert_layout's sections for a card's span as the MoeWeights::blob offsets (stride: its blob stride, optional).
MoeBlobLayout moe_i8_blob(int hidden, int inter, util::CardSpan span, size_t *stride = nullptr);

// Decode: gate_up of routed slots [0, live) of the route record -> sc.h, and down -> sc.partial: moe_fp8.hpp's
// arguments (shape, step_rows, shared, shared_parts) and scratch entries. ksplit work-items per tile share the
// kI8Parts k parts (1, 2, 4 or 8): the same bits at every ksplit.
sycl::event moe_i8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                           int ksplit = 8, int step_rows = 0, bool shared = false);
sycl::event moe_i8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc, int step_rows = 0,
                        int shared_parts = 0);

// moe_rows, W8A16: gate_up of the segments -> sc.h ([list row][inter_local]); down -> sc.y ([list row][hidden], bf16).
sycl::event moe_rows_i8_gate_up(sycl::queue &q, const MoeShape &s, int max_segs, const moe_bf16 *x, const MoeWeights &w, const MoeRowsScratch &sc);
sycl::event moe_rows_i8_down(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc);

// moe_rows, W8A8: gate_up reads sc.xq / sc.xs and writes sc.h (bf16); down reads sc.hq / sc.hs (sc.h quantised by the
// caller per 64 k) and writes sc.y. quant: gate_up writes sc.hq / sc.hs itself and leaves sc.h (the bits of
// quant_rows<64> on its bf16 h: one launch fewer per call, and no bf16 h through memory).
sycl::event moe_rows_i8_gate_up_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc, bool quant = false);
sycl::event moe_rows_i8_down_a8(sycl::queue &q, const MoeShape &s, int max_segs, const MoeWeights &w, const MoeRowsScratch &sc);

}  // namespace xenithium::kernels
