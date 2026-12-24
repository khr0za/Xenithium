// Changed by khr0za.
// Xenithium · signed int8 routed experts with one bf16 scale per (output row, 32 consecutive k) (format "w8g32";
// blueshift-bake rtn --bits 8 --group 32): the per-card blob under expert TP, its packer, the dequantisation, and the
// kernels' host references with their rounding points (moe_fp8.hpp, MoeWeightFormat::i8g32). Host-only (no SYCL).
//
// Checkpoint: gate / up weight I8 [inter][hidden], down I8 [hidden][inter], each with weight_scale BF16 [out][in / 32].
// The quantiser is pack.hpp's quantize_i8g32_rows (scale = bf16(max|w| / 127) of 32 k, code = rne(w / scale) in
// [-127, 127]): a dense DenseKind::i8g32 matrix and an expert of this format hold the same numbers.
//
// One card's blob is the FP8 blob (fp8_experts.hpp: the sections, the code order, the span rule) with other scales. Block
// (128-k group g, 16-column tile t) of a section with T tiles has its codes at (g T + t) x 2048 bytes and its scales at
// ((g T + t) x 4 + i) x 16 bf16 values, i = 0..3 the block's 32-k groups, one value per column of the tile
// (dense i8g32's rule: a scale's element = its codes' byte / 32):
//   gate|up codes   int8 [hidden / 128][2 inter_c / 16][2048]
//   down codes      int8 [inter_c / 128][hidden / 16][2048]
//   gate|up scales  bf16 [hidden / 128][2 inter_c / 16][4][16]
//   down scales     bf16 [inter_c / 128][hidden / 16][4][16]
// stride = bytes rounded up to 1 KiB. Qwen4-35B-A3B on two cards: 1,572,864 + 98,304 = 1,671,168 bytes per card per expert.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"

namespace xenithium::kernels {

inline constexpr int kI8g32K = 32;                         // k per scale
inline constexpr int kI8g32PerBlock = kFp8Block / kI8g32K;  // scales per column of a 128-k block

using I8g32ExpertLayout = Fp8ExpertLayout;  // the same sections; the scale sections hold bf16
// Throws unless hidden is a multiple of 128 and the span is legal in 128-column pieces (moe_span_fault).
I8g32ExpertLayout i8g32_expert_layout(int hidden, int inter, util::CardSpan span);

// One expert's checkpoint tensors (row-major, as stored; scales as bf16 bits).
struct I8g32ExpertSrc {
  const int8_t *gate = nullptr, *up = nullptr;         // [inter][hidden]
  const int8_t *down = nullptr;                        // [hidden][inter]
  const uint16_t *gate_s = nullptr, *up_s = nullptr;  // [inter][hidden / 32]
  const uint16_t *down_s = nullptr;                    // [hidden][inter / 32]
};

// The blob of one expert on the card whose layout `lay` is, into out (lay.stride bytes; the padding zeroed).
void i8g32_pack_expert(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, uint8_t *out);

// The dequantised expert (MoeRefExpert's orientation): gate, up [hidden][inter] (k-major), down [inter][hidden].
void i8g32_dequant_expert(int hidden, int inter, const I8g32ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down);

// The host references, from the checkpoint tensors, with fp8_gate_up_ref / fp8_down_ref's contract. Rounding points:
// each 32-k group's sum of activation x code is formed exactly and rounded to fp32 once (two chained DPAS calls from
// zero), then acc = fma(sum, scale, acc) in fp32 over the groups in k order. ksplit: part p accumulates the 128-k groups
// [G p / ksplit, G (p + 1) / ksplit) from zero, the parts are added in order. h and y as the FP8 kernels'.
[[nodiscard]] Fp8GateUpRef i8g32_gate_up_ref(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, const float *x, int rows, int ksplit);
[[nodiscard]] Fp8DownRef i8g32_down_ref(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, const float *h, int rows, bool round_y);

}  // namespace xenithium::kernels
