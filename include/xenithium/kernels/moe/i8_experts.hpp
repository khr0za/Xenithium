// Xenithium · signed int8 routed experts with one scale per output row (format "w8r1"; blueshift-bake rtn --bits 8):
// the quantiser, the per-card blob under expert TP, its packer, the dequantisation, and the kernels' host references
// with their rounding points (moe_i8.hpp). Host-only (no SYCL): the bake, the loader, the tests and the device kernels
// share these definitions.
//
// Checkpoint: gate / up weight I8 [inter][hidden], down I8 [hidden][inter], each with weight_scale F32 [out];
// value = code x scale[output row]; scale = max|row| / 127, code = round-to-nearest-even(w / scale) in [-127, 127].
//
// A card holds its span of every expert's intermediate columns (gate / up rows [span.start, span.end()), down's k range
// the same; inter_c = span.len); hidden and the span's start and length are multiples of 128. One card's blob has
// the FP8 blob's sections (fp8_experts.hpp) with the same code order, so the W8A16 kernels are the FP8 kernels with
// another widening and scale rule:
//   gate|up codes   int8 [hidden / 128][2 inter_c / 16][2048]: tile t < inter_c / 16 holds gate columns span.start + 16 t ..,
//                   tile inter_c / 16 + t the same up columns
//   down codes      int8 [inter_c / 128][hidden / 16][2048]: k group g = intermediate rows span.start + 128 g ..
//   gate|up scales  f32 [2 inter_c]: this card's gate rows, then its up rows
//   down scales     f32 [hidden]: every output row (each card multiplies its k part by it)
// A (128-k group, 16-column tile) block is 8 bf16 DPAS calls of 16 k x 16 columns; element (kin, lane) of call j sits at
// byte j * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1). stride = bytes rounded up to 1 KiB.
// Qwen4-35B-A3B on two cards: 1,048,576 + 524,288 + 2,048 + 8,192 = 1,583,104 bytes per card per expert, 15.10 GiB
// per card for its 10,240 experts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"

namespace xenithium::kernels {

inline constexpr int kI8Block = kFp8Block;  // k per DPAS group
// gate / up: k is cut into this many parts whatever the launch (decode's k split, the prefill's one item per tile).
// Part p holds groups [G p / kI8Parts, G (p + 1) / kI8Parts) of the G = hidden / 128 groups (i8_part_begin).
inline constexpr int kI8Parts = 8;
[[nodiscard]] constexpr int i8_part_begin(int groups, int part) { return groups * part / kI8Parts; }
// W8A8 (int8 activations): x has one scale per (row, kI8XGroup k), h one per (row, kI8HGroup k).
inline constexpr int kI8XGroup = 128, kI8HGroup = 64;

using I8ExpertLayout = Fp8ExpertLayout;  // the same sections; the scale sections are per output row
// Throws unless hidden is a multiple of 128 and the span is legal in 128-column pieces (moe_span_fault).
I8ExpertLayout i8_expert_layout(int hidden, int inter, util::CardSpan span);

// One expert's checkpoint tensors (row-major, as stored).
struct I8ExpertSrc {
  const int8_t *gate = nullptr, *up = nullptr;    // [inter][hidden]
  const int8_t *down = nullptr;                   // [hidden][inter]
  const float *gate_s = nullptr, *up_s = nullptr;  // [inter]
  const float *down_s = nullptr;                   // [hidden]
};

// The quantiser: `rows` output rows of `cols` weights each (row-major fp32) -> codes [rows][cols] and scales [rows].
// An all-zero row gets scale 0 and zero codes. Returns the sum of squared errors; *ref2 (optional) the sum of squares.
double i8_quantize_rows(const float *w, int rows, int cols, int8_t *codes, float *scales, double *ref2 = nullptr);

// The blob of one expert on the card whose layout `lay` is, into out (lay.stride bytes; the padding zeroed).
void i8_pack_expert(const I8ExpertLayout &lay, const I8ExpertSrc &src, uint8_t *out);

// The dequantised expert for the host reference (MoeRefExpert's orientation): gate, up [hidden][inter] (k-major), down
// [inter][hidden]; each value code x scale in float.
void i8_dequant_expert(int hidden, int inter, const I8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down);

// ---- the host references with the int8 kernels' rounding points (moe_i8.hpp) --------------------------------------
// One expert on the card whose layout `lay` is, from the checkpoint tensors. A row's values depend on no other row and on no
// launch shape: that is the kernels' contract (a token keeps its bits whatever shares its step or its prompt call).
//
// W8A16 (bf16 activations, the codes widened to bf16 exactly):
//   gate / up  each of the kI8Parts k parts is one DPAS chain from zero (its sum formed exactly, rounded to fp32 once);
//              the parts are added in fp32 in order; the total times the row's scale in fp32.
//   h          bf16(bf16(g) * sigmoid(bf16(g)) * bf16(u)), left to right in fp32 (kFp8SigmoidOneFrom applies).
//   down       one DPAS chain over the card's k from zero, times the output row's scale in fp32.
// order_free says whether every chain's sum was exact in fp32 in any order (then the device must match bit for bit).
struct I8GateUpRef {
  std::vector<float> g, u, h;  // [rows][inter_c]: g, u in fp32 before their bf16 rounding; h a bf16 value
  bool order_free = true;
};
// x: [rows][hidden] (bf16 values).
[[nodiscard]] I8GateUpRef i8_gate_up_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *x, int rows);

struct I8DownRef {
  std::vector<float> y;  // [rows][hidden]: this card's k part of y (fp32; a bf16 value when round_y)
  bool order_free = true;
};
// h: [rows][inter_c] (bf16 values, this card's k range). round_y: y rounded to bf16 (MoeShape::down_bf16, moe_rows).
[[nodiscard]] I8DownRef i8_down_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *h, int rows, bool round_y);

// W8A8 (int8 activations, moe_rows only): every sum of products is an int32 (exact), so these are the device's bits
// (but for sigmoid, as above).
//   x, h       per (row, group): s = amax / 127, q = rne(v * (127 / amax)) clamped to [-127, 127] (row_quant.hpp).
//   gate / up  acc = fma(float(int32 dot of the group), s_group, acc) over the k groups in order, from zero; times the
//              row's weight scale in fp32.
//   down       the same over h's groups; y rounded to bf16.
// The activation quantiser on the host: `rows` rows of `cols` values, one scale per `group` values.
void i8_quantize_act(const float *v, int rows, int cols, int group, int8_t *q, float *scales);
[[nodiscard]] I8GateUpRef i8_gate_up_a8_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *x, int rows);
[[nodiscard]] I8DownRef i8_down_a8_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *h, int rows);

}  // namespace xenithium::kernels
