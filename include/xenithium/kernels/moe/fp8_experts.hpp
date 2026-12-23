// Xenithium · FP8 E4M3 routed experts with 128 x 128 block scales (the Qwen4 FP8 checkpoint): the per-card blob under
// expert TP, its packer from the checkpoint tensors, the dequantisation, and the kernels' host reference with their
// rounding points (moe_fp8.hpp). Host-only (no SYCL): the loader, the tests and the device kernels share these
// definitions.
//
// Checkpoint: gate / up weight F8_E4M3 [inter][hidden], down [hidden][inter], each with weight_scale_inv F32
// [rows / 128][cols / 128]; value = e4m3(code) x scale[row / 128][col / 128].
//
// A card holds one contiguous span of every expert's intermediate columns (tp_blob.hpp: gate / up rows
// [span.start, span.end()), down's k range the same); the span starts and ends on multiples of 128, so no scale block
// straddles two cards. With inter_c = span.len and b0 = span.start / 128, one card's blob:
//   gate|up codes   e4m3 [hidden / 128][2 inter_c / 16][2048]: tile t < inter_c / 16 holds gate columns span.start + 16 t ..,
//                   tile inter_c / 16 + t the same up columns
//   down codes      e4m3 [inter_c / 128][hidden / 16][2048]: k group g = intermediate rows span.start + 128 g ..
//   gate|up scales  f32 [hidden / 128][2 inter_c / 128]: (k group g, column block b) = weight_scale_inv[b0 + b][g],
//                   the gate blocks, then the up blocks
//   down scales     f32 [inter_c / 128][hidden / 128]: (k group g, column block b) = weight_scale_inv[b][b0 + g]
// A (128-k group, 16-column tile) block is 8 DPAS calls of 16 k x 16 columns; element (kin, lane) of call j sits at byte
// j * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1) (pack_dense_i8's order): the bf16 VNNI B operand once fp8t::widen has
// widened the bytes. stride = bytes rounded up to 1 KiB (every block stays 1024-aligned).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/util/card_spans.hpp"

namespace xenithium::kernels {

inline constexpr int kFp8Block = 128;       // weight_block_size, both dimensions
inline constexpr int kFp8TileBytes = 2048;  // one (128-k group, 16-column tile) block

// One card's blob: the expert's dims, the card's span of its intermediate columns, the sections that follow from it.
struct Fp8ExpertLayout {
  int hidden = 0, inter = 0;
  util::CardSpan span{};
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;  // section offsets
  size_t bytes = 0, stride = 0;
};
// Throws unless hidden is a multiple of 128 and the span is legal in 128-column pieces (moe_span_fault).
Fp8ExpertLayout fp8_expert_layout(int hidden, int inter, util::CardSpan span);

// One expert's checkpoint tensors (row-major, as stored).
struct Fp8ExpertSrc {
  const uint8_t *gate = nullptr, *up = nullptr;  // [inter][hidden]
  const uint8_t *down = nullptr;                 // [hidden][inter]
  const float *gate_s = nullptr, *up_s = nullptr;  // [inter / 128][hidden / 128]
  const float *down_s = nullptr;                   // [hidden / 128][inter / 128]
};

// The blob of one expert on the card whose layout `lay` is, into out (lay.stride bytes; the padding zeroed).
void fp8_pack_expert(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, uint8_t *out);

// The dequantised expert for the host reference (MoeRefExpert's orientation): gate, up [hidden][inter] (k-major), down
// [inter][hidden]; each value e4m3_value(code) x scale in float.
void fp8_dequant_expert(int hidden, int inter, const Fp8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down);

// ---- the host reference with the FP8 kernels' rounding points (moe_fp8.hpp) ---------------------------------------
// One expert on the card whose layout `lay` is (the gate / up columns of lay.span, its k of down), from the checkpoint
// tensors. Each 128-k group's sum of activation x e4m3(code) is formed exactly and rounded to fp32 once (the kernels'
// DPAS chain over the group), times the block scale in fp32, and the groups are accumulated in fp32 in k order.
// Where a sum's terms allow other orders to round differently, these are one valid order's bits: order_free says
// whether every sum formed was exact in fp32 in any order (then the device must match bit for bit).

// Silu's sigmoid as the kernels write it, 1 / (1 + exp(-g)) in fp32. The device's exp is not the host's, so h is
// determined bit for bit only where this is exact on both: g = 0 (0.5) or g >= kFp8SigmoidOneFrom (1: exp(-g) is
// below half an fp32 ulp of 1).
inline constexpr float kFp8SigmoidOneFrom = 17.f;

struct Fp8GateUpRef {
  std::vector<float> g, u, h;  // [rows][inter_c]: g, u in fp32 before their bf16 rounding; h a bf16 value
  bool order_free = true;
};
// x: [rows][hidden] (bf16 values). ksplit: the decode kernel's k split (moe_fp8_gate_up's ksplit; 1 for moe_rows):
// part p accumulates groups [G p / ksplit, G (p + 1) / ksplit) from zero, then the parts are added in order.
// h = bf16(bf16(g) * sigmoid(bf16(g)) * bf16(u)), evaluated left to right in fp32.
[[nodiscard]] Fp8GateUpRef fp8_gate_up_ref(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, const float *x, int rows, int ksplit);

struct Fp8DownRef {
  std::vector<float> y;  // [rows][hidden]: this card's k part of y (fp32; a bf16 value when round_y)
  bool order_free = true;
};
// h: [rows][inter_c] (bf16 values, this card's k range). round_y: y rounded to bf16 (MoeShape::down_bf16, moe_rows).
[[nodiscard]] Fp8DownRef fp8_down_ref(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, const float *h, int rows, bool round_y);

}  // namespace xenithium::kernels
