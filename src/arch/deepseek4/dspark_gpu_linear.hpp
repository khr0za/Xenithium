#pragma once

#include "xenithium/kernels/moe/mxfp4.hpp"
#include "dspark_weights.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include "../../kernels/moe/moe_mxfp4_dec.hpp"
#include "xenithium/kernels/gemm/block_scaled.hpp"
#endif

namespace xenithium::arch::deepseek4::spark {

// One subgroup per output. Lane i consumes columns i and i+16 in every block.
inline float down_lane(const uint8_t *w, const float *x, int lane) {
  using MX = kernels::DecMxfp4;
  float sum = 0;
  for (int b = 0; b < inter / 32; ++b) {
    const float scale = MX::scale(w[b * 17]);
    const uint8_t pair = w[b * 17 + 1 + lane];
    sum += scale * MX::values[pair & 15] * x[b * 32 + lane];
    sum += scale * MX::values[pair >> 4] * x[b * 32 + lane + 16];
  }
  return sum;
}

#if defined(SYCL_LANGUAGE_VERSION)
class DSparkGateUp;
inline constexpr int top_k = 6;

inline void q8(sycl::queue &q, const uint8_t *w, const float *x, float *out, int rows, int N, int K) {
  kernels::i2_q8_gemv(q, rows, x, K, w, 0, N, K, out, N, 0);
}

// Reuse the XIQ decoder. The host reference retains FP32 activations, so
// requantising them for the usual dp4a expert kernel would change routing.
inline float gate_dot(const uint8_t *row, const float *x) SYCL_ESIMD_FUNCTION {
  using namespace kernels::iqk;
  simd<float, 32> sum(0.f);
  IqCtx context;
  for (int k = 0; k < H; k += 256) {
    auto raw = iq_load<34>(reinterpret_cast<const uint32_t *>(row + k / 32 * 17));
    simd<int32_t, 64> packed;
    simd<float, 8> scales;
    DecMxfp4Device::weights<1, 1>(raw.bit_cast_view<uint8_t>(), raw.bit_cast_view<uint16_t>(), 0, context, packed, scales);
    auto codes = packed.bit_cast_view<int8_t>();
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const simd<int8_t, 32> bytes = codes.select<32, 1>(b * 32);
      const simd<float, 32> weights = simd<float, 32>(bytes) * float(scales[b]);
      sum += weights * esimd::block_load<float, 32>(x + k + b * 32);
    }
  }
  return esimd::reduce<float>(sum, std::plus<>());
}

// gate/up [256,inter,H], down [256,H,inter], ids and weights [rows,6].
// The destination already contains the shared expert's TP contribution.
inline void experts(sycl::queue &q, const uint8_t *gate, const uint8_t *up, const uint8_t *down, const float *x,
                    const int *ids, const float *weights, float *scratch, float *out, int rows) {
  q.parallel_for<DSparkGateUp>(sycl::nd_range<1>(size_t(rows) * top_k * inter, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    namespace es = sycl::ext::intel::esimd;
    const int i = it.get_global_id(0);
    const int offset = (ids[i / inter] * inter + i % inter) * (H / 32 * 17);
    const float *input = x + i / (top_k * inter) * H;
    const float g = gate_dot(gate + offset, input);
    const float u = gate_dot(up + offset, input);
    const float v = g < 10.f ? g : 10.f;
    const float clamped = u < -10.f ? -10.f : u > 10.f ? 10.f : u;
    const es::simd<float, 1> e = es::exp(es::simd<float, 1>(-v));
    scratch[i] = v / (1.f + float(e[0])) * clamped;
  });
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * H * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int i = it.get_global_linear_id() / 16;
    float sum = 0.f;
    for (int j = 0; j < top_k; ++j) {
      const int route = i / H * top_k + j;
      const auto *w = down + (ids[route] * H + i % H) * (inter / 32 * 17);
      const float part = down_lane(w, scratch + route * inter, sg.get_local_linear_id());
      sum += weights[route] * sycl::reduce_over_group(sg, part, sycl::plus<float>());
    }
    if (sg.leader()) out[i] += sum;
  });
}
#endif

}  // namespace xenithium::arch::deepseek4::spark
