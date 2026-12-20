// EP8 decode: each expert has nine whole 256-column down blocks.
#pragma once

#include <algorithm>
#include <stdexcept>

#include "xenithium/kernels/moe/moe.hpp"
#include "../../kernels/moe/moe_iq_dec.hpp"

namespace xenithium::arch::deepseek41 {
namespace ep_down {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
namespace iq = kernels::iqk;

template <class Dec>
class Down;

template <class Dec>
inline sycl::event launch(sycl::queue &q, const kernels::MoeShape &s, int rows, const kernels::MoeWeights &w,
                          const kernels::MoeScratch &sc) {
  constexpr int blocks = 9, cols = 4, groups = 2, items = blocks * groups;
  constexpr int words = (Dec::BX + 3) / 4;
  static_assert(Dec::BX % 4 == 2 && Dec::NS == 8);
  const int hidden = s.hidden, stride = kernels::row_shape(rows);
  const int grid = std::min(s.experts / 8, (rows * s.topk + 7) / 8);
  const auto *rt = sc.route;
  const auto *h = sc.h;
  float *out = sc.partial;
  const size_t down = w.iq.down;
  const size_t tiles = hidden / (cols * groups);
  return q.parallel_for<Down<Dec>>(
      sycl::nd_range<2>({static_cast<size_t>(grid), tiles * items}, {1, items}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<items * cols * sizeof(float)>();
        const int lid = static_cast<int>(it.get_local_id(1)), block = lid % blocks;
        const int col = (static_cast<int>(it.get_group(1)) * groups + lid / blocks) * cols;
        auto ctx = iq::iq_ctx<false>();
        // The grid covers the mean assignment count. A skewed route can
        // assign all the rank's experts, including several to one row.
        for (int u = static_cast<int>(it.get_group(0)); u < rt->count; u += grid) {
          const auto *base = rt->blob[u] + down;
          simd<uint32_t, words> raw[cols];
#pragma unroll
          for (int j = 0; j < cols; ++j) {
            // Every odd block starts two bytes past a dword. The final
            // block of the final row is odd, so the load ends at the blob end.
            const int index = (col + j) * blocks + block;
            raw[j] = iq::iq_load<words>(reinterpret_cast<const uint32_t *>(base + index * Dec::BX - 2 * (index & 1)));
          }
          for (uint32_t mask = rt->mask[u]; mask; mask &= mask - 1) {
            const size_t row = u * stride + __builtin_ctz(mask);
            simd<int32_t, 64> a;
            simd<float, 8> scale;
            iq::iq_quant<1, false>(h + (row * blocks + block) * iq::kQK, a, scale);
            simd<float, cols * 8> acc;
#pragma unroll
            for (int j = 0; j < cols; ++j) {
              simd<int32_t, 64> weight;
              simd<float, 8> d;
              constexpr int lookup = Dec::kType == kernels::IqType::iq1_s ? 1 : 2;
              Dec::template weights<lookup, lookup>(raw[j].template bit_cast_view<uint8_t>(), raw[j].template bit_cast_view<uint16_t>(),
                                                     2 * ((j + block) & 1), ctx, weight, d);
              simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), weight, a);
              simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
              simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
              simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
              acc.template select<8, 1>(j * 8) = simd<float, 8>(p8) * (d * scale);
            }
            auto sum = iq::half_sum<cols, 2>(iq::half_sum<cols, 4>(iq::half_sum<cols, 8>(acc)));
            esimd::slm_block_store<float, cols>(lid * cols * sizeof(float), sum);
            esimd::barrier();
            if (block == 0) {
              for (int b = 1; b < blocks; ++b)
                sum += esimd::slm_block_load<float, cols>((lid + b) * cols * sizeof(float));
              esimd::block_store<float, cols>(out + row * hidden + col, sum);
            }
            esimd::barrier();
          }
        }
      });
}

}  // namespace ep_down

inline sycl::event ep8_down(sycl::queue &q, const kernels::MoeShape &s, int rows, const kernels::MoeWeights &w,
                            const kernels::MoeScratch &sc) {
  switch (w.iq.dn) {
    case kernels::IqType::iq1_s: return ep_down::launch<kernels::iqk::DecIq1s>(q, s, rows, w, sc);
    case kernels::IqType::iq2_xxs: return ep_down::launch<kernels::iqk::DecIq2xxs>(q, s, rows, w, sc);
    default: throw std::invalid_argument("deepseek41 EP8 down requires IQ1_S or IQ2_XXS");
  }
}

}  // namespace xenithium::arch::deepseek41
