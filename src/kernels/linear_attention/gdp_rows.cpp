// The Gated DeltaProduct recurrence of a prompt (gdp_rows.hpp).
#include "xenithium/kernels/linear_attention/gdp_rows.hpp"

#include <functional>

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
constexpr auto kAlign16 = esimd::properties{esimd::alignment<16>};

}  // namespace

sycl::event gdp_rows(sycl::queue &q, int rows, int heads, int v_dim, int n_hh, const bf16 *qkv, const float *coef, float *state,
                     bf16 *out) {
  constexpr int VR = 2;  // state rows an item owns (4: 20 % slower)
  constexpr int K = 128;
  const int k_base = heads * K, v_base = k_base + heads * n_hh * K, total = v_base + heads * n_hh * v_dim;
  const int parts = v_dim / VR;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(heads) * parts, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_global_id(0));
    const int hd = g / parts, v0 = (g % parts) * VR;
    float *sp = state + (static_cast<size_t>(hd) * v_dim + v0) * K;
    esimd::simd<float, VR * K> s;
#pragma unroll
    for (int r = 0; r < VR; ++r) s.select<K, 1>(r * K) = esimd::block_load<float, K>(sp + r * K);
    // S . x for the item's rows, x scaled by f; the rows' sums run side by side
    const auto dots = [&](esimd::simd<float, K> x) SYCL_ESIMD_FUNCTION {
      esimd::simd<float, VR * 32> a;  // two chains per row: one leaves the thread waiting on its own sums
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < VR; ++r) a.select<16, 1>((i * VR + r) * 16) = s.select<16, 1>(r * K + i * 16) * x.select<16, 1>(i * 16);
#pragma unroll
      for (int i = 2; i < K / 16; ++i)
#pragma unroll
        for (int r = 0; r < VR; ++r) a.select<16, 1>((i % 2 * VR + r) * 16) += s.select<16, 1>(r * K + i * 16) * x.select<16, 1>(i * 16);
      a.select<VR * 16, 1>(0) += a.select<VR * 16, 1>(VR * 16);
      esimd::simd<float, VR> d;
#pragma unroll
      for (int r = 0; r < VR; ++r) d[r] = esimd::reduce<float>(a.select<16, 1>(r * 16).read(), std::plus<>());
      return d;
    };
    const auto key = [=](int t, int p) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<bf16, K>(qkv + static_cast<size_t>(t) * total + k_base + (hd * n_hh + p) * K, kAlign16);
    };
    const auto query = [=](int t) SYCL_ESIMD_FUNCTION {
      return esimd::block_load<bf16, K>(qkv + static_cast<size_t>(t) * total + hd * K, kAlign16);
    };
    // the next token's operands load while this one computes
    esimd::simd<bf16, 4 * K> cur, nxt;
    esimd::simd<float, 8> cc, cn;
    const auto fetch = [&](int t) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int p = 0; p < 3; ++p) nxt.select<K, 1>(p * K) = key(t, p);
      nxt.select<K, 1>(3 * K) = query(t);
      cn = esimd::block_load<float, 8>(coef + (static_cast<size_t>(t) * heads + hd) * 8, kAlign16);
    };
    fetch(0);
    for (int t = 0; t < rows; ++t) {
      cur = nxt;
      cc = cn;
      if (t + 1 < rows) fetch(t + 1);
      s *= esimd::simd<float, VR * K>(static_cast<float>(cc[0]));
#pragma unroll
      for (int p = 0; p < 3; ++p) {
        esimd::simd<float, K> k = cur.select<K, 1>(p * K);
        k *= static_cast<float>(cc[1 + p]);
        esimd::simd<uint32_t, VR / 2> vw = esimd::block_load<uint32_t, VR / 2>(
            reinterpret_cast<const uint32_t *>(qkv + static_cast<size_t>(t) * total + v_base + (hd * n_hh + p) * v_dim + v0), kAlign4);
        esimd::simd<bf16, VR> vb = vw.bit_cast_view<bf16>().read();
        esimd::simd<float, VR> d = (esimd::simd<float, VR>(vb) - dots(k)) * static_cast<float>(cc[4 + p]);
#pragma unroll
        for (int i = 0; i < K / 16; ++i)
#pragma unroll
          for (int r = 0; r < VR; ++r) s.select<16, 1>(r * K + i * 16) += k.select<16, 1>(i * 16) * static_cast<float>(d[r]);
      }
      esimd::simd<float, K> x = cur.select<K, 1>(3 * K);
      esimd::simd<bf16, VR> o = esimd::simd<bf16, VR>(dots(x) * static_cast<float>(cc[7]));
      esimd::block_store<uint32_t, VR / 2>(reinterpret_cast<uint32_t *>(out + (static_cast<size_t>(t) * heads + hd) * v_dim + v0),
                                      o.bit_cast_view<uint32_t>().read(), kAlign4);
    }
#pragma unroll
    for (int r = 0; r < VR; ++r) esimd::block_store<float, K>(sp + r * K, s.select<K, 1>(r * K).read());
  });
}

}  // namespace xenithium::kernels
