// Compact down rows contain nine 32-value blocks on TP8 and eighteen on TP4.
#pragma once

#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include "../../kernels/moe/moe_mxfp4_dec.hpp"
#include "xenithium/kernels/gemm/block_scaled.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

// One subgroup per output. Lane i consumes columns i and i+16 in every block.
template <bool Q8>
inline float down_lane(const uint8_t *w, const float *x, int lane, int blocks) {
  using MX = kernels::DecMxfp4;
  float sum = 0;
  for (int b = 0; b < blocks; ++b) {
    float scale;
    int lo, hi;
    if constexpr (Q8) {
#if defined(__SYCL_DEVICE_ONLY__)
      scale = reinterpret_cast<const sycl::half *>(w)[b];
#else
      scale = kernels::i2_half_to_float(w[2 * b] | w[2 * b + 1] << 8);
#endif
      const auto *codes = reinterpret_cast<const int8_t *>(w + 2 * blocks + b * 32);
      lo = codes[lane];
      hi = codes[lane + 16];
    } else {
      scale = MX::scale(w[b * 17]);
      const uint8_t pair = w[b * 17 + 1 + lane];
      lo = MX::values[pair & 15];
      hi = MX::values[pair >> 4];
    }
    sum += scale * lo * x[b * 32 + lane];
    sum += scale * hi * x[b * 32 + lane + 16];
  }
  return sum;
}

#if defined(SYCL_LANGUAGE_VERSION)
class DSparkGateUp;

inline void q8(sycl::queue &q, const uint8_t *w, const float *x, float *out, int rows, int N, int K) {
  if (K != 288 && K != 576) {
    kernels::i2_q8_gemv(q, rows, x, K, w, 0, N, K, out, N, 0);
    return;
  }
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * N * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int i = it.get_global_linear_id() / 16;
    const float part = down_lane<true>(w + i % N * (K / 32 * 34), x + i / N * K, sg.get_local_linear_id(), K / 32);
    const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
    if (sg.leader()) out[i] = dot;
  });
}

// Reuse the XIQ decoder. The host reference retains FP32 activations, so
// requantising them for the usual dp4a expert kernel would change routing.
inline float gate_dot(const uint8_t *row, const float *x) SYCL_ESIMD_FUNCTION {
  using namespace kernels::iqk;
  simd<float, 32> sum(0.f);
  IqCtx context;
  for (int k = 0; k < 5120; k += 256) {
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

// gate/up [128,inter,5120], down [128,5120,inter], ids and weights [rows,3].
// The destination already contains the shared expert's TP contribution.
inline void experts(sycl::queue &q, const uint8_t *gate, const uint8_t *up, const uint8_t *down, const float *x,
                    const int *ids, const float *weights, float *scratch, float *out, int rows, int inter) {
  q.parallel_for<DSparkGateUp>(sycl::nd_range<1>(size_t(rows) * 3 * inter, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    namespace es = sycl::ext::intel::esimd;
    const int i = it.get_global_id(0);
    const int offset = (ids[i / inter] * inter + i % inter) * (5120 / 32 * 17);
    const float *input = x + i / (3 * inter) * 5120;
    const float g = gate_dot(gate + offset, input);
    const float u = gate_dot(up + offset, input);
    const float v = g < 10.f ? g : 10.f;
    const float clamped = u < -10.f ? -10.f : u > 10.f ? 10.f : u;
    const es::simd<float, 1> e = es::exp(es::simd<float, 1>(-v));
    scratch[i] = v / (1.f + float(e[0])) * clamped;
  });
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 5120 * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const auto sg = it.get_sub_group();
    const int i = it.get_global_linear_id() / 16;
    float sum = 0.f;
    for (int j = 0; j < 3; ++j) {
      const int route = i / 5120 * 3 + j;
      const auto *w = down + (ids[route] * 5120 + i % 5120) * (inter / 32 * 17);
      const float part = down_lane<false>(w, scratch + route * inter, sg.get_local_linear_id(), inter / 32);
      sum += weights[route] * sycl::reduce_over_group(sg, part, sycl::plus<float>());
    }
    if (sg.leader()) out[i] += sum;
  });
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
