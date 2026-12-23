#pragma once
// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 256-GRF (-doubleGRF) Chunk-16 (C=16 tokens, U=48 rank-1 updates) WY-representation
// XMX BF16-DPAS (with hi/lo FP32-grade splitting) prefill kernels for NemoChonk 32-layer GDP.

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::nemo_gdp {

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kChunk = 16;
constexpr int kUpdates = 3;
constexpr int kSteps = kChunk * kUpdates;  // 48
constexpr int kKeyDim = 128;
constexpr int kValDim = 64;

struct GdpXmxScratch {
  bf16 *wk = nullptr;     // [units, 48 * 128]
  bf16 *qg = nullptr;     // [units, 16 * 128]
  bf16 *kt = nullptr;     // [units, 48 * 128]
  bf16 *kt_lo = nullptr;  // [units, 48 * 128]
  bf16 *mt = nullptr;     // [units, 16 * 48]
  float *uv = nullptr;    // [units, 64 * 48]
  float *gcv = nullptr;   // [units]
};

inline size_t max_units(int rows_max, int lh) {
  return static_cast<size_t>((rows_max + kChunk - 1) / kChunk) * static_cast<size_t>(lh);
}

// Runs the Chunk-16 WY XMX prefill recurrence + fused 1/sqrt(128) scale, SiLU gate, and per-head RMSNorm -> result_bf16.
// Requires cout, decay, beta already populated by the parallel conv+norm kernel (rows > 4).
void gdp_chunk16_xmx(sycl::queue &q, int lh, int rows, const float *qkvg, const float *cout, const float *decay,
                     const float *beta, const float *norm, float *state, const GdpXmxScratch &sc, bf16 *result_bf16, float *res_scratch = nullptr);

}  // namespace xenithium::kernels::nemo_gdp
