#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "xenithium/kernels/moe/moe_rows.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

inline constexpr size_t mxfp4_dpas_block_bytes = 544;  // 32 E8M0 scale bytes + 512 VNNI nibble bytes (16 rows x 64 K)

// Pack Q8_0 matrices into 16x64 XMX DPAS tiles. TP4 shared_down (5120x576)
// has nine complete 64-K blocks and uses the same packed format.
inline void pack_q8_tiles(std::vector<uint8_t> &native, int rows, int cols) {
  if (cols == 288 || (cols == 576 && rows % 16 != 0)) return;
  if (rows % 16 || cols % 64) throw std::invalid_argument("DSpark: expected complete XMX output tiles");
  const size_t stride = kernels::i2_q8_packed_row_bytes(cols);
  std::vector<uint8_t> tile(16 * stride);
  for (int n = 0; n < rows; n += 16) {
    const uint8_t *src[16];
    for (int j = 0; j < 16; ++j) src[j] = native.data() + (n + j) * stride;
    kernels::i2_pack_dpas_tile(kernels::kI2PackQ8, src, 0, cols, tile.data());
    std::memcpy(native.data() + n * stride, tile.data(), tile.size());
  }
}

// Pack 16 native GGML MXFP4 rows across cols (multiple of 64) into 544-byte
// XMX DPAS blocks: [2][16] E8M0 scales, then four 128-byte VNNI nibble slices
// where byte (pair * 16 + row) holds even-k in the low nibble and odd-k in high.
inline void pack_mxfp4_dpas_tile(const uint8_t *const (&native_rows)[16], int cols, uint8_t *dst) {
  if (cols < 64 || cols % 64) throw std::invalid_argument("DSpark: MXFP4 DPAS tile requires 64-column blocks");
  for (int c = 0; c < cols; c += 64, dst += mxfp4_dpas_block_bytes) {
    for (int r = 0; r < 16; ++r) {
      for (int g = 0; g < 2; ++g) {
        const uint8_t *b = native_rows[r] + static_cast<size_t>(c / 32 + g) * 17;
        dst[g * 16 + r] = b[0];
        for (int p = 0; p < 8; ++p) {
          const uint8_t a = b[1 + 2 * p], d = b[1 + 2 * p + 1];
          dst[32 + (g * 16 + p) * 16 + r] = static_cast<uint8_t>((a & 15u) | ((d & 15u) << 4));
          dst[32 + (g * 16 + 8 + p) * 16 + r] = static_cast<uint8_t>((a >> 4) | (d & 240u));
        }
      }
    }
  }
}

inline void pack_mxfp4_tiles(std::vector<uint8_t> &native, int rows, int cols) {
  if (rows % 16 || cols % 64) throw std::invalid_argument("DSpark: expected complete MXFP4 DPAS tiles");
  const size_t stride = static_cast<size_t>(cols / 32) * 17;
  std::vector<uint8_t> tile(16 * stride);
  for (int n = 0; n < rows; n += 16) {
    const uint8_t *src[16];
    for (int j = 0; j < 16; ++j) src[j] = native.data() + static_cast<size_t>(n + j) * stride;
    pack_mxfp4_dpas_tile(src, cols, tile.data());
    std::memcpy(native.data() + static_cast<size_t>(n) * stride, tile.data(), tile.size());
  }
}

// Interleave 8 gate rows and 8 up rows into each 16-row MXFP4 DPAS tile so
// gate and up share one activation load and fuse SiLU directly in registers.
inline void pack_mxfp4_gate_up_tiles(const uint8_t *gate, const uint8_t *up, int experts, int width, int hidden,
                                     uint8_t *dst) {
  if (width % 8 || hidden % 64) throw std::invalid_argument("DSpark: invalid MXFP4 gate/up tile shape");
  const size_t row_bytes = static_cast<size_t>(hidden / 32) * 17;
  const size_t expert_bytes = static_cast<size_t>(width) * row_bytes;
  const size_t tile_bytes = static_cast<size_t>(hidden / 64) * mxfp4_dpas_block_bytes;
  for (int e = 0; e < experts; ++e) {
    const uint8_t *g = gate + static_cast<size_t>(e) * expert_bytes;
    const uint8_t *u = up + static_cast<size_t>(e) * expert_bytes;
    for (int t = 0; t < width; t += 8, dst += tile_bytes) {
      const uint8_t *src[16];
      for (int j = 0; j < 8; ++j) {
        src[j] = g + static_cast<size_t>(t + j) * row_bytes;
        src[j + 8] = u + static_cast<size_t>(t + j) * row_bytes;
      }
      pack_mxfp4_dpas_tile(src, hidden, dst);
    }
  }
}

// Adjacent work-groups reuse one output tile across the batch. Output-A
// has two independent projections in each activation row.
struct Q8Tile {
  static constexpr int height(int rows) { return rows <= 4 ? 4 : rows <= 8 ? 8 : 16; }
  int row, group, col;

  Q8Tile(int index, int bands, int width, int m)
      : row(index % bands * m), group(index / bands / (width / 16)), col(index / bands % (width / 16) * 16) {}
};

#if defined(SYCL_LANGUAGE_VERSION)
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
template <bool Gate, bool Combine, int M, class T> class DSparkQ8;
template <int Splits> class DSparkGateUp;
class DSparkDown;

struct ExpertScratch {
  float *h, *down;
  int32_t *rows, *slots, *blocks, *count;
};

// Single-pass FP16 XMX DPAS for Q8_0 projections across M = 4, 8, or 16 (2x8) rows.
// Int8 weight codes widen to FP16 in one instruction and reuse across all M rows.
template <bool Gate, bool Combine, int M, class T>
inline void project_rows(sycl::queue &q, const uint8_t *w, const uint8_t *up, const T *x, float *out,
                         int current, int N, int K, int groups, const float *accepted, int count,
                         const float *down_out = nullptr, const int32_t *grp_slots = nullptr,
                         const float *route_weights = nullptr) {
  constexpr int H = M > 8 ? 2 : 1;
  constexpr int Rm = M / H;
  constexpr int half_tile = Rm * 16;
  constexpr int tile = M * 16;
  constexpr int matrices = Gate ? 2 : 1;
  constexpr int bytes = kernels::i2_dpas_block_bytes(kernels::kI2PackQ8);
  const int rows = current + count;
  const int bands = (rows + M - 1) / M, tiles = bands * groups * (N / 16);
  const int blocks = K / 64;
  const int splits = blocks == 9 ? 3 : (tiles * matrices < 256 ? 8 : 4);
  const int wg = matrices * splits;
  q.parallel_for<DSparkQ8<Gate, Combine, M, T>>(sycl::nd_range<1>(size_t(tiles) * wg, wg),
                                                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<matrices * (Combine ? 3 : 8) * tile * sizeof(float)>();
    constexpr auto w_hint = es::properties{
        es::cache_hint_L1<es::cache_hint::streaming>,
        es::cache_hint_L2<M <= 8 ? es::cache_hint::uncached : es::cache_hint::cached>,
        es::alignment<32>};
    const Q8Tile t(it.get_group(0), bands, N, M);
    const int lid = it.get_local_id(0);
    const int split = lid % splits;
    const auto *weights = (lid < splits ? w : up) + (t.group * N + t.col) / 16 * blocks * bytes;
    es::simd<float, half_tile> acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.f;
    for (int b = blocks * split / splits; b < blocks * (split + 1) / splits; ++b) {
      const auto *p = weights + b * bytes;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const es::simd<float, 16> scale = es::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(p) + s * 16, w_hint);
        es::simd<float, half_tile> dot[H];
#pragma unroll
        for (int h = 0; h < H; ++h) dot[h] = 0.f;
#pragma unroll
        for (int j = 0; j < 32; j += 16) {
          const int k = s * 32 + j;
          const auto code = es::block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(p + 64 + k * 16), w_hint);
          const es::simd<sycl::half, 256> right(code);
#pragma unroll
          for (int h = 0; h < H; ++h) {
            es::simd<sycl::half, half_tile> a;
#pragma unroll
            for (int m = 0; m < Rm; ++m) {
              const int mr = h * Rm + m;
              const int r = t.row + mr < rows ? t.row + mr : rows - 1;
              const int offset = b * 64 + k;
              es::simd<float, 16> v;
              if constexpr (std::is_same_v<T, bf16> && !Gate && !Combine) {
                if (r >= current) v = es::block_load<float, 16>(accepted + (r - current) * K + offset);
                else v = es::block_load<bf16, 16>(x + r * K + offset);
              } else {
                v = es::block_load<T, 16>(x + (r * groups + t.group) * K + offset);
              }
              a.template select<16, 1>(m * 16) = es::simd<sycl::half, 16>(v);
            }
            dot[h] = es::xmx::dpas<8, Rm, float, float, sycl::half, sycl::half>(dot[h], right, a);
          }
        }
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
          for (int m = 0; m < Rm; ++m) acc[h].template select<16, 1>(16 * m) += dot[h].template select<16, 1>(16 * m) * scale;
      }
    }
#pragma unroll
    for (int h = 0; h < H; ++h)
      es::slm_block_store<float, half_tile>((lid * tile + h * half_tile) * sizeof(float), acc[h]);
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
      if constexpr (Combine) {
        const int base = (t.row + m) * 3;
#pragma unroll
        for (int j = 0; j < 3; ++j)
          v += es::block_load<float, 16>(down_out + size_t(grp_slots[base + j]) * N + t.col) * route_weights[base + j];
      }
      es::block_store<float, 16>(out + ((t.row + m) * groups + t.group) * N + t.col, v);
    }
  });
}

template <bool Gate, bool Combine = false, class T>
inline void project(sycl::queue &q, const uint8_t *w, const uint8_t *up, const T *x, float *out,
                    int rows, int N, int K, int groups, const float *accepted = nullptr, int count = 0,
                    const float *down_out = nullptr, const int32_t *grp_slots = nullptr,
                    const float *route_weights = nullptr) {
  const int height = Q8Tile::height(rows + count);
  if (height == 16)
    project_rows<Gate, Combine, 16>(q, w, up, x, out, rows, N, K, groups, accepted, count, down_out, grp_slots, route_weights);
  else if (height == 8)
    project_rows<Gate, Combine, 8>(q, w, up, x, out, rows, N, K, groups, accepted, count, down_out, grp_slots, route_weights);
  else
    project_rows<Gate, Combine, 4>(q, w, up, x, out, rows, N, K, groups, accepted, count, down_out, grp_slots, route_weights);
}

template <class T>
inline void q8(sycl::queue &q, const uint8_t *w, const T *x, float *out, int rows, int N, int K, int groups = 1,
               const float *accepted = nullptr, int count = 0) {
  project<false, false>(q, w, nullptr, x, out, rows, N, K, groups, accepted, count);
}

inline void shared_gate_up(sycl::queue &q, const uint8_t *gate, const uint8_t *up, const bf16 *x, float *out, int rows, int width) {
  project<true, false>(q, gate, up, x, out, rows, width, 5120, 1);
}

// Decode one 544-byte packed MXFP4 DPAS block (16 output rows x 64 K) and
// accumulate M activation rows via single-pass FP16 XMX DPAS.
template <int M, class T>
inline void mxfp4_dpas_block(const uint8_t *blk, const T *const (&xp)[M], int k0,
                             es::simd<float, M * 16> &acc) SYCL_ESIMD_FUNCTION {
  constexpr auto s_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                         es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<16>};
  constexpr auto c_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                         es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<32>};
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const es::simd<uint32_t, 16> e = es::block_load<uint8_t, 16>(blk + g * 16, s_hint);
    es::simd<uint32_t, 16> bits = (e - 1u) << 23;
    bits.merge(0x00200000u << e, e < 2u);
    const es::simd<float, 16> scale = bits.template bit_cast_view<float>();
    es::simd<float, M * 16> dot(0.f);
#pragma unroll
    for (int j = 0; j < 32; j += 16) {
      const int c = g * 32 + j;
      const es::simd<uint16_t, 128> code = es::block_load<uint8_t, 128>(blk + 32 + c * 8, c_hint);
      es::simd<uint16_t, 128> lo = kernels::i2_fp4_half_bits(code);
      es::simd<uint16_t, 128> hi = kernels::i2_fp4_half_bits(es::simd<uint16_t, 128>(code >> 4));
      es::simd<sycl::half, 256> b;
      b.template select<128, 2>(0) = lo.template bit_cast_view<sycl::half>();
      b.template select<128, 2>(1) = hi.template bit_cast_view<sycl::half>();
      es::simd<sycl::half, M * 16> a;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const es::simd<float, 16> v = es::block_load<T, 16>(xp[m] + k0 + c);
        a.template select<16, 1>(m * 16) = es::simd<sycl::half, 16>(v);
      }
      dot = es::xmx::dpas<8, M, float, float, sycl::half, sycl::half>(dot, b, a);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
      acc.template select<16, 1>(m * 16) += dot.template select<16, 1>(m * 16) * scale;
  }
}

template <int Splits>
inline void launch_gate_up(sycl::queue &q, int max_blocks, const uint8_t *gate_up, const bf16 *x,
                           const ExpertScratch &sc) {
  constexpr int width = 576, hidden = 5120, tiles = width / 8, blocks_k = hidden / 64;
  constexpr size_t tile_bytes = blocks_k * mxfp4_dpas_block_bytes;
  constexpr size_t expert_bytes = tiles * tile_bytes;
  q.parallel_for<DSparkGateUp<Splits>>(sycl::nd_range<2>({size_t(max_blocks), size_t(tiles) * Splits}, {1, size_t(Splits)}),
                                       [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    if constexpr (Splits > 1) es::slm_init<Splits * 8 * 16 * sizeof(float)>();
    const int block = it.get_group(0), tile = it.get_group(1), split = it.get_local_id(1);
    if (block >= *sc.count) return;
    const int32_t *blk = sc.blocks + size_t(block) * 4;
    const int e = blk[0], pos = blk[1], n = blk[2];
    const uint8_t *tw = gate_up + size_t(e) * expert_bytes + size_t(tile) * tile_bytes;
    const int b0 = blocks_k * split / Splits, b1 = blocks_k * (split + 1) / Splits;
    auto run = [&]<int M>() SYCL_ESIMD_FUNCTION {
      const bf16 *xp[M];
#pragma unroll
      for (int m = 0; m < M; ++m)
        xp[m] = x + size_t(sc.rows[pos + (m < n ? m : n - 1)]) * hidden;
      es::simd<float, M * 16> acc(0.f);
      for (int b = b0; b < b1; ++b)
        mxfp4_dpas_block<M, bf16>(tw + size_t(b) * mxfp4_dpas_block_bytes, xp, b * 64, acc);
      if constexpr (Splits == 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          if (m >= n) break;
          es::simd<float, 16> v = acc.template select<16, 1>(m * 16);
          es::simd<float, 8> g = es::min<float>(es::simd<float, 8>(v.template select<8, 1>(0)), 10.f);
          es::simd<float, 8> u = es::max<float>(-10.f, es::min<float>(es::simd<float, 8>(v.template select<8, 1>(8)), 10.f));
          es::block_store<float, 8>(sc.h + size_t(pos + m) * width + tile * 8, g / (1.f + es::exp(-g)) * u);
        }
      } else {
        es::slm_block_store<float, M * 16>(split * M * 16 * sizeof(float), acc);
        es::barrier();
        for (int m = split; m < n; m += Splits) {
          es::simd<float, 16> v(0.f);
#pragma unroll
          for (int s = 0; s < Splits; ++s)
            v += es::slm_block_load<float, 16>((s * M + m) * 16 * sizeof(float));
          es::simd<float, 8> g = es::min<float>(es::simd<float, 8>(v.template select<8, 1>(0)), 10.f);
          es::simd<float, 8> u = es::max<float>(-10.f, es::min<float>(es::simd<float, 8>(v.template select<8, 1>(8)), 10.f));
          es::block_store<float, 8>(sc.h + size_t(pos + m) * width + tile * 8, g / (1.f + es::exp(-g)) * u);
        }
      }
    };
    if (n == 1) run.template operator()<1>();
    else if (n <= 4) run.template operator()<4>();
    else run.template operator()<8>();
  });
}

// Group routed expert assignments across active draft rows so each expert's
// MXFP4 weights load once per <= 8 rows via XMX DPAS, then fuse shared_down
// Q8_0 XMX DPAS with the weighted routed combine.
template <int TP = 4>
inline void experts(sycl::queue &q, const uint8_t *gate_up, const uint8_t *down, const bf16 *x,
                    const int *ids, const float *weights, const ExpertScratch &sc, float *out, int rows,
                    const uint8_t *shared_down, const float *shared) {
  static_assert(TP == 4);
  constexpr int width = 2304 / TP, hidden = 5120, blocks_k = width / 64, tiles = hidden / 16;
  constexpr size_t tile_bytes = blocks_k * mxfp4_dpas_block_bytes;
  constexpr size_t expert_bytes = tiles * tile_bytes;
  const int max_blocks = rows * 3;
  kernels::moe_group_blocks(q, rows, 128, 3, ids, 8, sc.rows, sc.slots, sc.blocks, sc.count);
  if (rows <= 6) launch_gate_up<4>(q, max_blocks, gate_up, x, sc);
  else if (rows <= 12) launch_gate_up<2>(q, max_blocks, gate_up, x, sc);
  else launch_gate_up<1>(q, max_blocks, gate_up, x, sc);

  q.parallel_for<DSparkDown>(sycl::nd_range<2>({size_t(max_blocks), size_t(tiles)}, {1, 16}),
                             [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int block = it.get_global_id(0), tile = it.get_global_id(1);
    if (block >= *sc.count) return;
    const int32_t *blk = sc.blocks + size_t(block) * 4;
    const int e = blk[0], pos = blk[1], n = blk[2];
    const uint8_t *tw = down + size_t(e) * expert_bytes + size_t(tile) * tile_bytes;
    auto run = [&]<int M>() SYCL_ESIMD_FUNCTION {
      const float *xp[M];
#pragma unroll
      for (int m = 0; m < M; ++m)
        xp[m] = sc.h + size_t(pos + (m < n ? m : n - 1)) * width;
      es::simd<float, M * 16> acc(0.f);
#pragma unroll
      for (int b = 0; b < blocks_k; ++b)
        mxfp4_dpas_block<M, float>(tw + size_t(b) * mxfp4_dpas_block_bytes, xp, b * 64, acc);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if (m >= n) break;
        es::block_store<float, 16>(sc.down + size_t(pos + m) * hidden + tile * 16, acc.template select<16, 1>(m * 16));
      }
    };
    if (n == 1) run.template operator()<1>();
    else if (n <= 4) run.template operator()<4>();
    else run.template operator()<8>();
  });

  project<false, true>(q, shared_down, nullptr, shared, out, rows, hidden, width, 1, nullptr, 0,
                       sc.down, sc.slots, weights);
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
