#pragma once

#include <type_traits>
#include <vector>
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include "../../kernels/moe/moe_mxfp4_dec.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

// Keep the narrow shared down rows in native GGUF order. The fused expert
// kernel consumes exactly 9 or 18 blocks, including the last partial tile.
inline void pack_q8_tiles(std::vector<uint8_t> &native, int rows, int cols) {
  if (cols == 288 || cols == 576) return;
  if (rows % 16) throw std::invalid_argument("DSpark: expected complete XMX output tiles");
  const size_t stride = kernels::i2_q8_packed_row_bytes(cols);
  std::vector<uint8_t> tile(16 * stride);
  for (int n = 0; n < rows; n += 16) {
    const uint8_t *src[16];
    for (int j = 0; j < 16; ++j) src[j] = native.data() + (n + j) * stride;
    kernels::i2_pack_dpas_tile(kernels::kI2PackQ8, src, 0, cols, tile.data());
    std::memcpy(native.data() + n * stride, tile.data(), tile.size());
  }
}

// Adjacent work-groups reuse one output tile across the batch. Output-A
// has two independent projections in each activation row.
struct Q8Tile {
  static constexpr int height(int rows) { return rows <= 4 ? 4 : 8; }
  int row, group, col;

  Q8Tile(int index, int bands, int width, int m)
      : row(index % bands * m), group(index / bands / (width / 16)), col(index / bands % (width / 16) * 16) {}
};

// Sweep the same columns of every route together. At 32 rows this
// bounds a gate/up sweep to 96 * 16 * 2 * 2720 bytes, so repeated
// experts can reuse their weights in cache.
template <int Width, int Tile>
inline int expert_index(int i, int rows) {
  static_assert(Width % Tile == 0);
  const int band = i / Tile;
  return band % rows * Width + band / rows * Tile + i % Tile;
}

#if defined(SYCL_LANGUAGE_VERSION)
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
template <bool Gate, int M, class T> class DSparkQ8;
template <int TP> class DSparkGateUp;
template <int TP> class DSparkDown;

// As in Inkling's packed_dpas_rows, the second DPAS accumulates the low
// component of the FP32 input. The int8 codes are exact in both half tiles.
template <bool Gate, int M, class T>
inline void project_rows(sycl::queue &q, const uint8_t *w, const uint8_t *up, const T *x, float *out,
                         int current, int N, int K, int groups, const float *accepted, int count) {
  constexpr int tile = M * 16;
  constexpr int matrices = Gate ? 2 : 1;
  constexpr int bytes = kernels::i2_dpas_block_bytes(kernels::kI2PackQ8);
  const int rows = current + count;
  const int bands = (rows + M - 1) / M, tiles = bands * groups * (N / 16);
  // Preserve the four-row kernel's FP32 summation order on both shapes.
  const int splits = (rows + 3) / 4 * groups * (N / 16) < 256 ? 8 : 4;
  const int wg = matrices * splits;
  q.parallel_for<DSparkQ8<Gate, M, T>>(sycl::nd_range<1>(size_t(tiles) * wg, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<matrices * 8 * tile * sizeof(float)>();
    const Q8Tile t(it.get_group(0), bands, N, M);
    const int lid = it.get_local_id(0);
    const int blocks = K / 64, split = lid % splits;
    const auto *weights = (lid < splits ? w : up) + (t.group * N + t.col) / 16 * blocks * bytes;
    es::simd<float, tile> acc(0.f);
    for (int b = blocks * split / splits; b < blocks * (split + 1) / splits; ++b) {
      const auto *p = weights + b * bytes;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const es::simd<float, 16> scale = es::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(p) + s * 16);
        es::simd<float, tile> dot(0.f);
#pragma unroll
        for (int j = 0; j < 32; j += 16) {
          const int k = s * 32 + j;
          const auto code = es::block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(p + 64 + k * 16));
          const es::simd<sycl::half, 256> right(code);
          es::simd<sycl::half, tile> hi, lo;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const int r = t.row + m < rows ? t.row + m : rows - 1;
            const int offset = b * 64 + k;
            es::simd<float, 16> v;
            if constexpr (std::is_same_v<T, bf16> && !Gate) {
              // A short commit shares the draft KV tile. Keep the encoded
              // rows in FP32 and the mHC rows in their native BF16.
              if (r >= current) v = es::block_load<float, 16>(accepted + (r - current) * K + offset);
              else v = es::block_load<bf16, 16>(x + r * K + offset);
            } else {
              v = es::block_load<T, 16>(x + (r * groups + t.group) * K + offset);
            }
            const es::simd<sycl::half, 16> main(v);
            hi.template select<16, 1>(m * 16) = main;
            lo.template select<16, 1>(m * 16) = es::simd<sycl::half, 16>(v - es::simd<float, 16>(main));
          }
          dot = es::xmx::dpas<8, M, float, float, sycl::half, sycl::half>(dot, right, hi);
          dot = es::xmx::dpas<8, M, float, float, sycl::half, sycl::half>(dot, right, lo);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc.template select<16, 1>(16 * m) += dot.template select<16, 1>(16 * m) * scale;
      }
    }
    es::slm_block_store<float, tile>(lid * tile * sizeof(float), acc);
    es::barrier();
    for (int m = lid; m < M && t.row + m < rows; m += wg) {
      es::simd<float, 16> v(0.f), u(0.f);
      for (int i = 0; i < splits; ++i) {
        const int addr = (i * tile + m * 16) * sizeof(float);
        v += es::slm_block_load<float, 16>(addr);
        if constexpr (Gate) u += es::slm_block_load<float, 16>(addr + splits * tile * sizeof(float));
      }
      if constexpr (Gate) {
        v = es::min<float>(v, 10.f);
        u = es::max<float>(-10.f, es::min<float>(u, 10.f));
        v = v / (1.f + es::exp(-v)) * u;
      }
      es::block_store<float, 16>(out + ((t.row + m) * groups + t.group) * N + t.col, v);
    }
  });
}

template <bool Gate, class T>
inline void project(sycl::queue &q, const uint8_t *w, const uint8_t *up, const T *x, float *out,
                    int rows, int N, int K, int groups, const float *accepted = nullptr, int count = 0) {
  if (Q8Tile::height(rows + count) == 8) project_rows<Gate, 8>(q, w, up, x, out, rows, N, K, groups, accepted, count);
  else project_rows<Gate, 4>(q, w, up, x, out, rows, N, K, groups, accepted, count);
}

template <class T>
inline void q8(sycl::queue &q, const uint8_t *w, const T *x, float *out, int rows, int N, int K, int groups = 1,
               const float *accepted = nullptr, int count = 0) {
  project<false>(q, w, nullptr, x, out, rows, N, K, groups, accepted, count);
}

inline void shared_gate_up(sycl::queue &q, const uint8_t *gate, const uint8_t *up, const bf16 *x, float *out, int rows, int width) {
  project<true>(q, gate, up, x, out, rows, width, 5120, 1);
}

// MXFP4 block starts are byte aligned. Explicit alignment avoids an
// implicit DWORD alignment promise on the ninth block and odd rows.
template <bool Q8>
inline float down_dot(const uint8_t *w, const float *x, int cols) SYCL_ESIMD_FUNCTION {
  es::simd<float, 32> sum(0.f);
  es::simd<int16_t, 16> lut;
  if constexpr (!Q8) {
#pragma unroll
    for (int i = 0; i < 16; ++i) lut[i] = kernels::DecMxfp4::values[i];
  }
  for (int k = 0; k < cols; k += 32, w += Q8 ? 34 : 17) {
    float scale;
    es::simd<float, 32> values;
    if constexpr (Q8) {
      scale = float(*reinterpret_cast<const sycl::half *>(w));
      values = es::block_load<int8_t, 32>(reinterpret_cast<const int8_t *>(w + 2), es::properties{es::alignment<2>});
    } else {
      scale = sycl::bit_cast<float>(kernels::DecMxfp4::scale_bits(w[0]));
      const es::simd<uint16_t, 16> codes = es::block_load<uint8_t, 16>(w + 1, es::properties{es::alignment<1>});
      values.select<16, 1>(0) = lut.iselect(es::simd<uint16_t, 16>(codes & 15u));
      values.select<16, 1>(16) = lut.iselect(es::simd<uint16_t, 16>(codes >> 4));
    }
    sum += (values * scale) * es::block_load<float, 32>(x + k);
  }
  return es::reduce<float>(sum, std::plus<>());
}

inline float routed_gate_up(const uint8_t *gate, const uint8_t *up, const bf16 *x) SYCL_ESIMD_FUNCTION {
  using namespace kernels::iqk;
  simd<float, 32> sum[] = {simd<float, 32>(0.f), simd<float, 32>(0.f)};
  IqCtx context;
  for (int k = 0; k < 5120; k += 256) {
    simd<int32_t, 64> packed[2];
    simd<float, 8> scales[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const auto *row = m ? up : gate;
      auto raw = iq_load<34>(reinterpret_cast<const uint32_t *>(row + k / 32 * 17));
      DecMxfp4Device::weights<1, 1>(raw.bit_cast_view<uint8_t>(), raw.bit_cast_view<uint16_t>(), 0, context, packed[m], scales[m]);
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const simd<float, 32> v = esimd::block_load<bf16, 32>(x + k + b * 32);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const simd<int8_t, 32> bytes = packed[m].bit_cast_view<int8_t>().select<32, 1>(b * 32);
        sum[m] += (simd<float, 32>(bytes) * float(scales[m][b])) * v;
      }
    }
  }
  const float g = esimd::reduce<float>(sum[0], std::plus<>());
  const float u = esimd::reduce<float>(sum[1], std::plus<>());
  const float v = g < 10.f ? g : 10.f;
  const float clamped = u < -10.f ? -10.f : u > 10.f ? 10.f : u;
  const simd<float, 1> e = esimd::exp(simd<float, 1>(-v));
  return v / (1.f + float(e[0])) * clamped;
}

// The three routed and one shared down projections share the output
// accumulator, so the shared projection needs no intermediate buffer.
template <int TP = 8>
inline void experts(sycl::queue &q, const uint8_t *gate, const uint8_t *up, const uint8_t *down, const bf16 *x,
                    const int *ids, const float *weights, float *scratch, float *out, int rows,
                    const uint8_t *shared_down, const float *shared) {
  static_assert(TP == 8 || TP == 4);
  constexpr int width = 2304 / TP, hidden = 5120;
  q.parallel_for<DSparkGateUp<TP>>(sycl::nd_range<1>(size_t(rows) * 3 * width, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int work = it.get_global_id(0);
    const int i = rows < 8 ? work : expert_index<width, 16>(work, 3 * rows);
    const int offset = (ids[i / width] * width + i % width) * (hidden / 32 * 17);
    const bf16 *input = x + i / (3 * width) * hidden;
    scratch[i] = routed_gate_up(gate + offset, up + offset, input);
  });
  q.parallel_for<DSparkDown<TP>>(sycl::nd_range<1>(size_t(rows) * hidden, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int work = it.get_global_id(0);
    const int i = rows < 8 ? work : expert_index<hidden, 64>(work, rows);
    const int r = i / hidden, col = i % hidden;
    float sum = 0.f;
    for (int j = 0; j < 3; ++j) {
      const int route = r * 3 + j;
      const auto *w = down + (ids[route] * hidden + col) * (width / 32 * 17);
      sum += weights[route] * down_dot<false>(w, scratch + route * width, width);
    }
    out[i] = sum + down_dot<true>(shared_down + col * (width / 32 * 34), shared + r * width, width);
  });
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
