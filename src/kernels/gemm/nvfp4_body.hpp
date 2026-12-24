// The parts that the bodies of nvfp4.cpp (128 registers) and nvfp4_pf_xl.cpp (256) share. Private to those two files. The
// launches are w8g32_body.hpp's, with the weights from Fp4Src; the expansion is tile/nvfp4_tile.hpp's.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "w8g32_body.hpp"
#include "xenithium/kernels/gemm/nvfp4.hpp"
#include "xenithium/kernels/tile/nvfp4_tile.hpp"

namespace xenithium::kernels {

template <int M, int CH, int HS, int KS>
class Nvfp4Rows;
template <int M, int CH, int KS>
class Nvfp4Glu;
template <int NT>
class Nvfp4PfA8;
template <bool GLU>
class Nvfp4PfA8Xl;

namespace {

constexpr int kFp4Calls = kGroup / kFp4Group;       // 8 calls of 16 k per block
constexpr int kFp4Load = kFp4BlockBytes / 2;        // codes per load: 512 bytes, 64 k of a tile
constexpr int kFp4LoadCalls = kFp4Load / kFp4CallBytes;  // 4

// Choices that only a measurement settles (none was measured yet).
constexpr int kFp4StreamRows = 8;                   // calls of at most this many rows read a large matrix past L2
constexpr size_t kFp4StreamBytes = kStreamBytes;    // "large": as the int8 matrices

// J.w = the packed codes (bytes), J.scale stays null.
struct Fp4Job : Job {
  const uint8_t *scale8 = nullptr;  // pack_nvfp4_scales
  const float *mul = nullptr;       // one fp32 per output row
  float unit = 1.f;                 // what the kernel's sums lack beside mul: fp4t::kSumFactor on bf16 activations, 1 on int8 ones
};

template <int N>
inline esimd::simd<uint8_t, N> load_fp4(const Fp4Job &J, const uint8_t *p) SYCL_ESIMD_FUNCTION {
  if (J.stream) return esimd::block_load<uint8_t, N>(p, kStream);
  return esimd::block_load<uint8_t, N>(p);
}
inline const uint8_t *codes_at(const Fp4Job &J, int g, int t, int call) SYCL_ESIMD_FUNCTION {
  return reinterpret_cast<const uint8_t *>(J.w) + (static_cast<size_t>(g) * J.tiles + t) * kFp4BlockBytes + static_cast<size_t>(call) * kFp4CallBytes;
}
inline const uint8_t *scales_at(const Fp4Job &J, int g, int t, int call) SYCL_ESIMD_FUNCTION {
  return J.scale8 + (static_cast<size_t>(g) * J.tiles + t) * kFp4BlockScales + static_cast<size_t>(call) * kW;
}

inline esimd::simd<float, kW> finish(const Fp4Job &J, int tile, esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kW> m = esimd::block_load<float, kW>(J.mul + static_cast<size_t>(tile) * kW);
  const esimd::simd<float, kW> f = m * J.unit;  // exact: unit is a power of two
  return v * f;
}

// Part `part` of KS of the k chain: rows [m0, m0 + R) of tile t, one DPAS chain in k order (dense.cpp's bf16 kernel). The next
// 64 k's codes and the next block's scales are on their way while the present ones compute. Registers (modeled, R = 16 / 32):
// acc 16 / 32, A 16 / 32, codes 8 + 8, scales 2 + 2 + 8, operand 8, expansion 8 = 76 / 108.
template <int R, int KS>
inline esimd::simd<float, R * kW> fp4_sums(const Fp4Job &J, int t, int m0, int part) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, R * kW> acc(0.f);
  const int g0 = part * J.full / KS, g1 = (part + 1) * J.full / KS;
  esimd::simd<uint8_t, kFp4Load> c = load_fp4<kFp4Load>(J, codes_at(J, g0, t, 0));
  esimd::simd<uint8_t, kFp4BlockScales> sb = load_fp4<kFp4BlockScales>(J, scales_at(J, g0, t, 0));
  for (int g = g0; g < g1; ++g) {
    const bool more = g + 1 < g1;
    if (!J.stream && more) {
#pragma unroll
      for (int j = 0; j < kFp4BlockBytes / 256; ++j)
        esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(codes_at(J, g + 1, t, 0)) + j * 64, kCached);
    }
    esimd::simd<uint8_t, kFp4BlockScales> sn;
    if (more) sn = load_fp4<kFp4BlockScales>(J, scales_at(J, g + 1, t, 0));
    esimd::simd<fp4t::ScaleT<>, kFp4BlockScales> s = fp4t::call_scales<kFp4BlockScales>(sb);
#pragma unroll
    for (int l = 0; l < kFp4Calls / kFp4LoadCalls; ++l) {
      esimd::simd<uint8_t, kFp4Load> cn;
      if (l == 0) cn = load_fp4<kFp4Load>(J, codes_at(J, g, t, kFp4LoadCalls));
      else if (more) cn = load_fp4<kFp4Load>(J, codes_at(J, g + 1, t, 0));
#pragma unroll
      for (int i = 0; i < kFp4LoadCalls / 2; ++i) {
        const int call = l * kFp4LoadCalls + 2 * i;
        esimd::simd<bf16, 2 * R * kKCall> a = fp4t::shift_a<2 * R * kKCall>(load_a<R>(J, m0, g * kGroup + call * kKCall));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const esimd::simd<bf16, kCall> b = fp4t::expand_call(c.template select<kFp4CallBytes, 1>((2 * i + j) * kFp4CallBytes).read(),
                                                              s.template select<kW, 1>((call + j) * kW).read());
          dpas_rows<R>(acc, b, a.template select<R * kKCall, 1>(j * R * kKCall).read());
        }
      }
      c = cn;
    }
    sb = sn;
  }
  return acc;
}

// The NVFP4 weights as w8g32_body.hpp's launches read them.
struct Fp4Src {
  using JobT = Fp4Job;
  using Codes = esimd::simd<uint8_t, fp4t::kS8Codes + fp4t::kS8Scales>;  // a 32-k group and tile: the codes, then the scales
  template <int M, int CH, int HS, int KS>
  using RowsK = Nvfp4Rows<M, CH, HS, KS>;
  template <int M, int CH, int KS>
  using GluK = Nvfp4Glu<M, CH, KS>;
  template <int NT>
  using PfA8K = Nvfp4PfA8<NT>;
  template <bool GLU>
  using PfA8XlK = Nvfp4PfA8Xl<GLU>;

  template <int R, int KS>
  static inline esimd::simd<float, R * kW> sums(const Fp4Job &J, int t, int m0, int part) SYCL_ESIMD_FUNCTION { return fp4_sums<R, KS>(J, t, m0, part); }
  static inline Codes load(const Fp4Job &J, int g, int t, int i) SYCL_ESIMD_FUNCTION {
    Codes c;
    c.template select<fp4t::kS8Codes, 1>(0) = load_fp4<fp4t::kS8Codes>(J, codes_at(J, g, t, 2 * i));
    c.template select<fp4t::kS8Scales, 1>(fp4t::kS8Codes) = load_fp4<fp4t::kS8Scales>(J, scales_at(J, g, t, 2 * i));
    return c;
  }
  static inline esimd::simd<int8_t, kPair> operand(Codes c) SYCL_ESIMD_FUNCTION {
    return fp4t::s8_operand(c.template select<fp4t::kS8Codes, 1>(0).read(), c.template select<fp4t::kS8Scales, 1>(fp4t::kS8Codes).read());
  }
  static inline esimd::simd<float, kW> scale(const Fp4Job &J, int g, int t, int i) SYCL_ESIMD_FUNCTION {
    return fp4t::s8_units(load_fp4<fp4t::kS8Scales>(J, scales_at(J, g, t, 2 * i)));
  }
  static inline esimd::simd<float, kFp4Calls / 2 * kW> block_scales(const Fp4Job &J, int g, int t) SYCL_ESIMD_FUNCTION {
    esimd::simd<uint8_t, kFp4BlockScales> b = load_fp4<kFp4BlockScales>(J, scales_at(J, g, t, 0));
    esimd::simd<float, kFp4Calls / 2 * kW> u;
#pragma unroll
    for (int i = 0; i < kFp4Calls / 2; ++i) u.template select<kW, 1>(i * kW) = fp4t::s8_units(b.template select<fp4t::kS8Scales, 1>(i * fp4t::kS8Scales).read());
    return u;
  }
};

inline Fp4Job fp4_job_of(const DenseWeights &w, const bf16 *a, int lda, int m, bool a8 = false) {
  if (!w.valid() || w.kind != DenseKind::nvfp4) throw std::invalid_argument("nvfp4: nvfp4 weights");
  Fp4Job J;
  J.w = static_cast<const int8_t *>(w.w);
  J.scale8 = w.scale8;
  J.mul = w.scale;
  J.unit = a8 ? 1.f : fp4t::kSumFactor;
  J.n = w.n;
  J.tiles = w.n / kW;
  J.full = w.k / kGroup;
  J.a = a;
  J.lda = lda;
  J.m = m;
  J.a2d = reinterpret_cast<uintptr_t>(a) % 64 == 0 && lda * 2 % 16 == 0;
  J.stream = m <= kFp4StreamRows && reinterpret_cast<uintptr_t>(w.w) % 16 == 0 && reinterpret_cast<uintptr_t>(w.scale8) % 16 == 0 &&
             (w.l2 == DenseL2::stream || w.bytes() >= kFp4StreamBytes);
  return J;
}

}  // namespace

// nvfp4_pf_xl.cpp: nvfp4_pf's bits on >= kPfXlMinRows rows whose activations allow 2D loads. tab + h: the matrix is [gate | up]
// and h [m][out.ld] = its swiglu, bit for bit kernels::swiglu of nvfp4_pf's bf16 sums.
sycl::event nvfp4_pf_xl(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const PfOut &out,
                        const float *tab = nullptr, sycl::ext::oneapi::bfloat16 *h = nullptr);
// The same on int8 activations (a8 holds the call's codes; its q is 64-byte aligned).
sycl::event nvfp4_pf_a8_xl(sycl::queue &q, int m, const DenseWeights &w, const PfA8 &a8, const PfOut &out, const float *tab = nullptr,
                           sycl::ext::oneapi::bfloat16 *h = nullptr);

}  // namespace xenithium::kernels
