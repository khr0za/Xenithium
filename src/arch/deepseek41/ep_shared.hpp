// The shared expert keeps TP8's 16-column tile range and DPAS reduction order
// even when the routed experts belong to smaller groups.
#pragma once

#include "../../kernels/moe/moe_dev.hpp"

namespace xenithium::arch::deepseek41 {

template <class Fn>
inline sycl::event ep_shared_rows(int rows, Fn submit) {
  if (rows == 1) return submit.template operator()<1>();
  if (rows == 2) return submit.template operator()<2>();
  if (rows <= 4) return submit.template operator()<4>();
  if (rows == 5) return submit.template operator()<5>();
  if (rows == 6) return submit.template operator()<6>();
  if (rows == 7) return submit.template operator()<7>();
  return submit.template operator()<8>();
}

template <int R>
class EpSharedGu;
template <int R>
class EpSharedDown;

inline sycl::event ep_shared_gu(sycl::queue &q, const kernels::MoeShape &s, int rows, const kernels::moe_bf16 *x,
                                const kernels::MoeWeights &w, kernels::moe_bf16 *h) {
  namespace e = sycl::ext::intel::esimd;
  using e::simd;
  using bf16 = kernels::moe_bf16;
  constexpr int KS = 8;
  const int H = s.hidden, I = s.shared_inter, tiles = I / 16, local = tiles / 8, first = s.card * local;
  const float clamp = s.act_clamp;
  const auto *weights = static_cast<const int8_t *>(w.shared_gu.w);
  const float *scale = w.shared_gu.scale;
  return ep_shared_rows(rows, [&]<int R>() {
    constexpr int N = R * 16, bytes = N * sizeof(float);
    const sycl::nd_range<2> range({static_cast<size_t>((rows + R - 1) / R), static_cast<size_t>(local * 2 * KS)}, {1, 2 * KS});
    return q.parallel_for<EpSharedGu<R>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      e::slm_init<2 * KS * bytes>();
      const int row = it.get_group(0) * R, tile = first + it.get_group(1);
      const int lid = it.get_local_id(1), part = lid % KS, calls = H / 16;
      const auto acc = kernels::moed::i8_dot<R>(weights, 2 * tiles, tile + (lid / KS) * tiles, x + row * H, H,
                                                part * calls / KS, (part + 1) * calls / KS);
      e::slm_block_store<float, N>(lid * bytes, acc);
      e::barrier();
      if (lid != 0) return;
      simd<float, N> g(0.f), u(0.f);
#pragma unroll
      for (int p = 0; p < KS; ++p) {
        g += e::slm_block_load<float, N>(p * bytes);
        u += e::slm_block_load<float, N>((p + KS) * bytes);
      }
      const auto gs = e::block_load<float, 16>(scale + tile * 16);
      const auto us = e::block_load<float, 16>(scale + (tiles + tile) * 16);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        g.template select<16, 1>(r * 16) *= gs;
        u.template select<16, 1>(r * 16) *= us;
      }
      simd<float, N> gb = simd<bf16, N>(g), ub = simd<bf16, N>(u);
      if (clamp > 0.f) {
        gb = e::min(gb, simd<float, N>(clamp));
        ub = e::max(e::min(ub, simd<float, N>(clamp)), simd<float, N>(-clamp));
      }
      simd<bf16, N> y = gb * e::inv(simd<float, N>(1.f) + e::exp(-gb)) * ub;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const simd<bf16, 16> v = y.template select<16, 1>(r * 16);
        v.copy_to(h + (row + r) * I + tile * 16);
      }
    });
  });
}

inline sycl::event ep_shared_down(sycl::queue &q, const kernels::MoeShape &s, int rows, const kernels::moe_bf16 *h,
                                  const kernels::MoeWeights &w, float *out) {
  namespace e = sycl::ext::intel::esimd;
  const int H = s.hidden, I = s.shared_inter, local = I / 16 / 8, first = s.card * local;
  const auto *weights = static_cast<const int8_t *>(w.shared_down.w);
  const float *scale = w.shared_down.scale;
  return ep_shared_rows(rows, [&]<int R>() {
    const sycl::nd_range<2> range({static_cast<size_t>((rows + R - 1) / R), static_cast<size_t>(H / 16)}, {1, 1});
    return q.parallel_for<EpSharedDown<R>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int row = it.get_group(0) * R, tile = it.get_group(1);
      auto acc = kernels::moed::i8_dot<R>(weights, H / 16, tile, h + row * I, I, first, first + local);
      const auto sc = e::block_load<float, 16>(scale + tile * 16);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const e::simd<float, 16> v = acc.template select<16, 1>(r * 16) * sc;
        v.copy_to(out + (row + r) * H + tile * 16);
      }
    });
  });
}

}  // namespace xenithium::arch::deepseek41
