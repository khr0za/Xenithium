// Changed by khr0za.
// Xenithium · NVFP4 routed experts (ModelOpt's form: E2M1 codes, one E4M3 scale per 16 consecutive k of an output row, one
// fp32 multiplier per matrix; blueshift-bake rtn --format nvfp4): the per-card blob under expert TP, its packer, the
// dequantisation, and the kernels' host references with their rounding points (moe_fp8.hpp, MoeWeightFormat::nvfp4).
// Host-only (no SYCL).
//
// Checkpoint: gate / up weight U8 [inter][hidden / 2] (element 2 j in the low nibble of byte j), down U8 [hidden][inter / 2],
// each with weight_scale F8_E4M3 [out][in / 16] and weight_scale_2 F32: value = e2m1(code) x e4m3(scale) x weight_scale_2.
//
// One card's blob is the FP8 blob (fp8_experts.hpp: the sections, the span rule) with pack.hpp's dense NVFP4 blocks: block
// (128-k group g, 16-column tile t) of a section with T tiles has its codes at (g T + t) x 1024 bytes (pack_nvfp4_rows) and
// its scales at (g T + t) x 128 bytes behind the section's 64-byte head (pack_nvfp4_scales); the head holds the multipliers:
//   gate|up codes   [hidden / 128][2 inter_c / 16][1024]
//   down codes      [inter_c / 128][hidden / 16][1024]
//   gate|up scales  fp32 {gate, up, 0 ..} [16], e4m3 [hidden / 128][2 inter_c / 16][8][16]
//   down scales     fp32 {down, 0 ..} [16], e4m3 [inter_c / 128][hidden / 16][8][16]
// stride = bytes rounded up to 1 KiB. Qwen4-35B-A3B on two cards: 786,432 + 98,304 + 128 -> 885,760 bytes per card per expert.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"

namespace xenithium::kernels {

inline constexpr int kNvfp4ExpertK = 16;                // k per scale
inline constexpr size_t kNvfp4ExpertHead = 64;          // bytes before a scale section's scales
inline constexpr int kNvfp4ExpertBlock = 1024, kNvfp4ExpertBlockScales = 128;  // bytes of a (128 k, 16 columns) block

using Nvfp4ExpertLayout = Fp8ExpertLayout;  // the same sections
// Throws unless hidden is a multiple of 128 and the span is legal in 128-column pieces (moe_span_fault).
Nvfp4ExpertLayout nvfp4_expert_layout(int hidden, int inter, util::CardSpan span);

// One expert's checkpoint tensors (row-major, as stored).
struct Nvfp4ExpertSrc {
  const uint8_t *gate = nullptr, *up = nullptr;      // [inter][hidden / 2]
  const uint8_t *down = nullptr;                     // [hidden][inter / 2]
  const uint8_t *gate_s = nullptr, *up_s = nullptr;  // [inter][hidden / 16]
  const uint8_t *down_s = nullptr;                   // [hidden][inter / 16]
  float gate_m = 1.f, up_m = 1.f, down_m = 1.f;      // weight_scale_2
};

// The blob of one expert on the card whose layout `lay` is, into out (lay.stride bytes; the padding zeroed). Throws on a
// multiplier or a scale that is not a finite positive number (a scale may be 0). Returns how many scales the kernels do not
// hold (E4M3's subnormal codes: they become 0; quant/nvfp4.hpp writes none).
size_t nvfp4_pack_expert(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, uint8_t *out);

// The dequantised expert (MoeRefExpert's orientation): gate, up [hidden][inter] (k-major), down [inter][hidden]; a
// subnormal scale code reads as 0, as in the blob.
void nvfp4_dequant_expert(int hidden, int inter, const Nvfp4ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down);

// The host references, from the checkpoint tensors, with fp8_gate_up_ref / fp8_down_ref's contract. Rounding points: a part's
// sum of activation x e2m1 x e4m3 over all its k is one DPAS chain, formed exactly here and rounded to fp32 once; the parts are
// added in order in fp32, then the sum takes the multiplier. h and y as the FP8 kernels'.
[[nodiscard]] Fp8GateUpRef nvfp4_gate_up_ref(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, const float *x, int rows, int ksplit);
[[nodiscard]] Fp8DownRef nvfp4_down_ref(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, const float *h, int rows, bool round_y);

}  // namespace xenithium::kernels
