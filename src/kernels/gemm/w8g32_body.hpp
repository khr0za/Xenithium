// The parts that the bodies of w8g32.cpp (128 registers) and w8g32_pf_xl.cpp (256) share. Private to those two files.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "xenithium/util/dec_ab.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kW = 16;                       // columns per tile = DPAS exec width
constexpr int kKCall = 16;                   // k per bf16 DPAS call
constexpr int kCall = kDenseCallElems;       // 256 codes of one call
constexpr int kPair = 2 * kCall;             // the codes of one 32-k group and tile
constexpr int kGroup = 128;
constexpr int kBlock = kDenseCalls * kCall;  // the codes of one 128-k group and tile
constexpr size_t kStreamBytes = 2ull << 20;  // as dense.cpp: a 1-8-row call reads a matrix this large past L2
constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
constexpr auto kCached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};

struct Job {
  const int8_t *w = nullptr;
  const bf16 *scale = nullptr;
  int n = 0, tiles = 0, full = 0, tail = 0;  // full 128-k groups, then `tail` 32-k groups
  const bf16 *a = nullptr;
  int lda = 0, m = 0;
  float *f32 = nullptr;
  bf16 *b16 = nullptr;
  int ld = 0;
  bool a2d = false;     // `a` allows the 2D loads
  bool stream = false;  // weight loads past L2
};

// Where the codes and scales of 32-k group i of block (g, t) start; g == full is the tail.
inline size_t code_at(const Job &J, int g, int t, int i) SYCL_ESIMD_FUNCTION {
  if (g < J.full) return (static_cast<size_t>(g) * J.tiles + t) * kBlock + static_cast<size_t>(i) * kPair;
  return static_cast<size_t>(J.full) * J.tiles * kBlock + (static_cast<size_t>(t) * J.tail + i) * kPair;
}

inline esimd::simd<int8_t, kPair> load_codes(const Job &J, size_t at) SYCL_ESIMD_FUNCTION {
  if (J.stream) return esimd::block_load<int8_t, kPair>(J.w + at, kStream);
  return esimd::block_load<int8_t, kPair>(J.w + at);
}

inline esimd::simd<bf16, kCall> widen(esimd::simd<int8_t, kCall> c) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kCall> b;
  const esimd::simd<float, kCall / 2> lo = c.template select<kCall / 2, 1>(0);
  b.template select<kCall / 2, 1>(0) = lo;
  const esimd::simd<float, kCall / 2> hi = c.template select<kCall / 2, 1>(kCall / 2);
  b.template select<kCall / 2, 1>(kCall / 2) = hi;
  return b;
}

// Rows [m0, m0 + M) at k0..k0 + 31 as two [M][16] DPAS operands; rows past J.m are 0.
template <int M>
inline esimd::simd<bf16, 2 * M * kKCall> load_a(const Job &J, int m0, int k0) SYCL_ESIMD_FUNCTION {
  if constexpr (M > 1)
    if (J.a2d) {
      const unsigned pitch = static_cast<unsigned>(J.lda * 2 - 1);
      esimd::simd<uint16_t, 2 * M * kKCall> u =
          esimd::load_2d<uint16_t, kKCall, M, 2>(reinterpret_cast<const uint16_t *>(J.a), pitch, static_cast<unsigned>(J.m - 1), pitch, k0, m0);
      return u.template bit_cast_view<bf16>().read();
    }
  esimd::simd<uint16_t, 2 * M * kKCall> u(uint16_t{0});
#pragma unroll
  for (int r = 0; r < M; ++r)
    if (m0 + r < J.m) {
      esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t *>(J.a) + static_cast<size_t>(m0 + r) * J.lda + k0);
      u.template select<kKCall, 1>(r * kKCall) = v.template select<kKCall, 1>(0);
      u.template select<kKCall, 1>((M + r) * kKCall) = v.template select<kKCall, 1>(kKCall);
    }
  return u.template bit_cast_view<bf16>().read();
}

// sum (R rows) += one DPAS call per chain of up to 8 rows.
template <int R>
inline void dpas_rows(esimd::simd<float, R * kW> &sum, esimd::simd<bf16, kCall> b, esimd::simd<bf16, R * kKCall> a) SYCL_ESIMD_FUNCTION {
  constexpr int M = R < 8 ? R : 8;
#pragma unroll
  for (int c = 0; c < R / M; ++c) {
    esimd::simd<float, M * kW> s = sum.template select<M * kW, 1>(c * M * kW);
    sum.template select<M * kW, 1>(c * M * kW) =
        xmx::dpas<8, M, float, float, bf16, bf16>(s, b, a.template select<M * kKCall, 1>(c * M * kKCall).read());
  }
}

// acc[r] = fma(sum[r], s, acc[r]): one 32-k group folded into the rows' fp32 sums.
template <int R, int N>
inline void fold(esimd::simd<float, N> &acc, int at, esimd::simd<float, R * kW> sum, esimd::simd<float, kW> s) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const esimd::simd<float, kW> x = sum.template select<kW, 1>(r * kW), y = acc.template select<kW, 1>(at + r * kW);
    acc.template select<kW, 1>(at + r * kW) = xesimd::fma(x, s, y);
  }
}

constexpr float kMagic = 12582912.f;
constexpr int32_t kMagicBits = 0x4B400000;

// The two stored 16-k VNNI-2 blocks of a 32-k group as one VNNI-4 s8 operand (pf_dense.cpp's to_s8_operand_dw).
inline esimd::simd<int8_t, kPair> s8_operand(esimd::simd<int8_t, kPair> codes) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, kPair / 2> raw = codes.template bit_cast_view<uint16_t>().read();
  esimd::simd<uint32_t, kPair / 4> out;
#pragma unroll
  for (int k4 = 0; k4 < 8; ++k4) {
    const esimd::simd<uint32_t, 16> lo = raw.template select<16, 1>(2 * k4 * 16);
    const esimd::simd<uint32_t, 16> hi = raw.template select<16, 1>((2 * k4 + 1) * 16);
    out.template select<16, 1>(k4 * 16) = lo | (hi << 16);
  }
  return out.template bit_cast_view<int8_t>().read();
}

inline void store_row(const Job &J, int row, int t, esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
  const size_t at = static_cast<size_t>(row) * J.ld + static_cast<size_t>(t) * kW;
  if (J.f32) v.copy_to(J.f32 + at);
  if (J.b16) {
    const esimd::simd<bf16, kW> b = v;
    b.copy_to(J.b16 + at);
  }
}

inline Job job_of(const DenseWeights &w, const bf16 *a, int lda, int m) {
  if (!w.valid() || w.kind != DenseKind::i8g32) throw std::invalid_argument("w8g32: i8g32 weights");
  Job J;
  J.w = static_cast<const int8_t *>(w.w);
  J.scale = w.scale16;
  J.n = w.n;
  J.tiles = w.n / kW;
  J.full = w.k / kGroup;
  J.tail = w.k % kGroup / kI8G32;
  J.a = a;
  J.lda = lda;
  J.m = m;
  J.a2d = reinterpret_cast<uintptr_t>(a) % 64 == 0 && lda * 2 % 16 == 0;
  J.stream = m <= 8 && reinterpret_cast<uintptr_t>(w.w) % 16 == 0 && (w.l2 == DenseL2::stream || (w.bytes() >= kStreamBytes && !util::dec_ab(2)));
  return J;
}

}  // namespace

// w8g32_pf_xl.cpp. The bits of launch_pf on >= kPfXlMinRows rows (J.tail == 0, J.a2d). tab + h: J is a [gate | up] matrix and
// h [m][J.ld] = its swiglu, bit for bit kernels::swiglu of launch_pf's bf16 sums.
inline constexpr int kPfXlMinRows = 256;
sycl::event w8g32_pf_xl(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const PfOut &out,
                        const float *tab = nullptr, sycl::ext::oneapi::bfloat16 *h = nullptr);
// The same for launch_pf_a8 (a8 holds the call's codes; its q is 64-byte aligned).
sycl::event w8g32_pf_a8_xl(sycl::queue &q, int m, const DenseWeights &w, const PfA8 &a8, const PfOut &out, const float *tab = nullptr,
                           sycl::ext::oneapi::bfloat16 *h = nullptr);

}  // namespace xenithium::kernels
