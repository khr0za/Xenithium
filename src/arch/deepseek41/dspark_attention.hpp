#pragma once

#include <stdexcept>

#include "xenithium/arch/deepseek41/dspark.hpp"

namespace xenithium::arch::deepseek41::spark {

void attention_ref(DSpark::Row &q, const DSpark::Block &kv, const DSpark::Row &sinks, int pos);

struct Position {
  int slot, pos;

  int feature() const { return slot * DSpark::feature_rows + pos % DSpark::feature_rows; }
  int key() const { return slot * DSpark::window + pos % DSpark::window; }
  int history() const { return pos < DSpark::window ? pos : DSpark::window; }
  int past(int t) const { return Position{slot, pos - history() + t}.key(); }
};

#if defined(SYCL_LANGUAGE_VERSION)
class DSparkAttention;

// One work-group takes one row and 8 heads. The heads share the row's keys, so each key loads once for all 8.
// The 16 items stage the (optionally forward-rotated) queries once in SLM, score eight keys each, then sum their
// own 32 value channels and optionally apply the inverse rotation in registers before storing. Draft keys are
// noncausal. Only the denominator sees the sink. Never write draft keys to the ring.
inline void attention(sycl::queue &q, int rows, int heads, int depth, const Position *positions,
                      float *query, const float *cache, const float *draft, const float *sinks,
                      const float *rope_draft = nullptr) {
  namespace es = sycl::ext::intel::esimd;
  constexpr int D = 512, items = 16, window = DSpark::window, share = 8;
  constexpr uint32_t kHeadSlm = 576u;  // one head's scores: 64-byte aligned >= (window + 8) * sizeof(float)
  constexpr uint32_t kQSlm = share * kHeadSlm;
  static_assert(window == items * 8 && DSpark::max_depth < 8 && kHeadSlm >= (window + 8) * sizeof(float));
  if (heads % share) throw std::invalid_argument("DSpark: attention takes 8 heads per work-group");
  const int groups = heads / share;
  q.parallel_for<DSparkAttention>(sycl::nd_range<1>(size_t(rows) * groups * items, items),
                                  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<kQSlm + share * D * sizeof(float)>();
    const int g = it.get_group(0), lane = it.get_local_id(0);
    const int row = g / groups, head0 = g % groups * share, first = row / depth * depth;
    const Position p = positions[first];
    auto *x = query + (size_t(row) * heads + head0) * D + lane * 32;
    const auto *tmp = draft + first * D;
    es::simd<float, 16> rc(1.f), rs(0.f);
    const bool rotate = rope_draft && lane >= 14;
    if (rotate) {
      const int off = (lane - 14) * 16;
      rc = es::block_load<float, 16>(rope_draft + size_t(row) * 64 + off);
      rs = es::block_load<float, 16>(rope_draft + size_t(row) * 64 + 32 + off);
    }
    for (int h = 0; h < share; ++h) {
      es::simd<float, 32> q_slice = es::block_load<float, 32>(x + h * D);
      if (rotate) {
        const es::simd<float, 16> a = q_slice.select<16, 2>(0);
        const es::simd<float, 16> b = q_slice.select<16, 2>(1);
        q_slice.select<16, 2>(0) = a * rc - b * rs;
        q_slice.select<16, 2>(1) = a * rs + b * rc;
      }
      es::slm_block_store<float, 32>(kQSlm + static_cast<uint32_t>((h * D + lane * 32) * 4), q_slice);
    }
    es::barrier();
    // One key against the 8 queries. The key stays in 32 registers, each head's sum takes 4.
    auto dots = [&](const float *v) SYCL_ESIMD_FUNCTION {
      es::simd<float, D> key;
#pragma unroll
      for (int i = 0; i < D; i += 64) key.template select<64, 1>(i) = es::block_load<float, 64>(v + i);
      es::simd<float, share> out;
#pragma unroll 1
      for (int h = 0; h < share; ++h) {
        es::simd<float, 64> acc(0.f);
#pragma unroll
        for (int i = 0; i < D; i += 64)
          acc += es::slm_block_load<float, 64>(kQSlm + static_cast<uint32_t>((h * D + i) * 4)) *
                 key.template select<64, 1>(i);
        out[h] = es::reduce<float>(acc, std::plus<>()) * 0.04419417382415922f;
      }
      return out;
    };
    es::simd<float, share * 8> scores(-INFINITY);
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      if (lane * 8 + j >= p.history()) break;
      scores.select<share, 8>(j) = dots(cache + p.past(lane * 8 + j) * D);
    }
#pragma unroll
    for (int h = 0; h < share; ++h)
      es::slm_block_store<float, 8>(h * kHeadSlm + static_cast<uint32_t>(lane * 32), scores.select<8, 1>(h * 8));
    if (lane < 8) {
      es::simd<float, share> v(-INFINITY);
      if (lane < depth) v = dots(tmp + lane * D);
      else if (lane == 7) v = es::block_load<float, share>(sinks + head0, es::properties{es::alignment<4>});
#pragma unroll
      for (int h = 0; h < share; ++h)
        es::slm_scalar_store<float>(h * kHeadSlm + static_cast<uint32_t>((window + lane) * 4), float(v[h]));
    }
    es::barrier();
    if (lane < share) {
      const uint32_t at = static_cast<uint32_t>(lane) * kHeadSlm;
      auto a = es::slm_block_load<float, window>(at);
      auto b = es::slm_block_load<float, 8>(at + window * 4);
      const float ma = es::hmax<float>(a), mb = es::hmax<float>(b), peak = ma > mb ? ma : mb;
      a = es::exp(a - peak);
      b = es::exp(b - peak);
      const float inv = 1.f / (es::reduce<float>(a, std::plus<>()) + es::reduce<float>(b, std::plus<>()));
      es::slm_block_store<float, window>(at, a * inv);
      es::slm_block_store<float, 8>(at + window * 4, b * inv);
    }
    es::barrier();
    es::simd<float, share * 32> sum(0.f);
    // Eight keys' weights for every head, then each key's 32 channels once for all heads.
    auto add = [&](int at, int count, auto key) SYCL_ESIMD_FUNCTION {
      es::simd<float, share * 8> w;
#pragma unroll
      for (int h = 0; h < share; ++h)
        w.template select<8, 1>(h * 8) = es::slm_block_load<float, 8>(h * kHeadSlm + static_cast<uint32_t>(at * 4));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < count) {
          const es::simd<float, 32> v = es::block_load<float, 32>(key(j) + lane * 32);
#pragma unroll
          for (int h = 0; h < share; ++h) sum.template select<32, 1>(h * 32) += v * float(w[h * 8 + j]);
        }
      }
    };
    for (int i = 0; i < p.history(); i += 8)
      add(i, p.history() - i, [&](int j) SYCL_ESIMD_FUNCTION { return cache + p.past(i + j) * D; });
    add(window, depth, [&](int j) SYCL_ESIMD_FUNCTION { return tmp + j * D; });
    for (int h = 0; h < share; ++h) {
      es::simd<float, 32> o = sum.select<32, 1>(h * 32);
      if (rotate) {
        const es::simd<float, 16> a = o.select<16, 2>(0);
        const es::simd<float, 16> b = o.select<16, 2>(1);
        o.select<16, 2>(0) = a * rc + b * rs;
        o.select<16, 2>(1) = -a * rs + b * rc;
      }
      es::block_store<float, 32>(x + h * D, o);
    }
  });
}
#endif
}  // namespace xenithium::arch::deepseek41::spark
