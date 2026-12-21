#pragma once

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

// The 16 items stage the (optionally forward-rotated) query once in SLM,
// produce eight scores each reading query from SLM (zero global query reloads),
// consume all scores for their own 32 value channels, and optionally apply the
// inverse rotation in registers before storing. Draft keys are noncausal.
// Only the denominator sees the sink. Never write draft keys to the ring.
inline void attention(sycl::queue &q, int rows, int heads, int depth, const Position *positions,
                      float *query, const float *cache, const float *draft, const float *sinks,
                      const float *rope_draft = nullptr) {
  namespace es = sycl::ext::intel::esimd;
  constexpr int D = 512, items = 16, window = DSpark::window;
  constexpr uint32_t kQSlm = 576u;  // 64-byte aligned >= (window + 8) * sizeof(float)
  static_assert(window == items * 8 && DSpark::max_depth < 8 && kQSlm >= (window + 8) * sizeof(float));
  q.parallel_for<DSparkAttention>(sycl::nd_range<1>(size_t(rows) * heads * items, items),
                                  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<kQSlm + D * sizeof(float)>();
    const int g = it.get_group(0), lane = it.get_local_id(0);
    const int row = g / heads, first = row / depth * depth;
    const Position p = positions[first];
    auto *x = query + g * D;
    const auto *tmp = draft + first * D;
    es::simd<float, 32> q_slice = es::block_load<float, 32>(x + lane * 32);
    es::simd<float, 16> rc(1.f), rs(0.f);
    if (rope_draft && lane >= 14) {
      const int off = (lane - 14) * 16;
      rc = es::block_load<float, 16>(rope_draft + size_t(row) * 64 + off);
      rs = es::block_load<float, 16>(rope_draft + size_t(row) * 64 + 32 + off);
      const es::simd<float, 16> a = q_slice.select<16, 2>(0);
      const es::simd<float, 16> b = q_slice.select<16, 2>(1);
      q_slice.select<16, 2>(0) = a * rc - b * rs;
      q_slice.select<16, 2>(1) = a * rs + b * rc;
    }
    es::slm_block_store<float, 32>(kQSlm + static_cast<uint32_t>(lane * 128), q_slice);
    es::barrier();
    auto dot = [&](const float *v) SYCL_ESIMD_FUNCTION {
      es::simd<float, 64> acc(0.f);
#pragma unroll
      for (int i = 0; i < D; i += 64)
        acc += es::slm_block_load<float, 64>(kQSlm + static_cast<uint32_t>(i * 4)) * es::block_load<float, 64>(v + i);
      return es::reduce<float>(acc, std::plus<>()) * 0.04419417382415922f;
    };
    es::simd<float, 8> scores(-INFINITY);
    for (int j = 0; j < 8 && lane * 8 + j < p.history(); ++j)
      scores[j] = dot(cache + p.past(lane * 8 + j) * D);
    es::slm_block_store<float, 8>(lane * 32, scores);
    if (lane < 8) {
      const float v = lane < depth ? dot(tmp + lane * D) : lane == 7 ? sinks[g % heads] : -INFINITY;
      es::slm_scalar_store<float>((window + lane) * 4, v);
    }
    es::barrier();
    if (!lane) {
      auto a = es::slm_block_load<float, window>(0);
      auto b = es::slm_block_load<float, 8>(window * 4);
      const float ma = es::hmax<float>(a), mb = es::hmax<float>(b), peak = ma > mb ? ma : mb;
      a = es::exp(a - peak);
      b = es::exp(b - peak);
      const float inv = 1.f / (es::reduce<float>(a, std::plus<>()) + es::reduce<float>(b, std::plus<>()));
      es::slm_block_store<float, window>(0, a * inv);
      es::slm_block_store<float, 8>(window * 4, b * inv);
    }
    es::barrier();
    es::simd<float, 32> sum(0.f);
    for (int i = 0; i < p.history(); i += 8) {
      const auto weights = es::slm_block_load<float, 8>(i * 4);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (i + j < p.history())
          sum += es::block_load<float, 32>(cache + p.past(i + j) * D + lane * 32) * float(weights[j]);
    }
    const auto weights = es::slm_block_load<float, 8>(window * 4);
    for (int j = 0; j < depth; ++j)
      sum += es::block_load<float, 32>(tmp + j * D + lane * 32) * float(weights[j]);
    if (rope_draft && lane >= 14) {
      const es::simd<float, 16> a = sum.select<16, 2>(0);
      const es::simd<float, 16> b = sum.select<16, 2>(1);
      sum.select<16, 2>(0) = a * rc + b * rs;
      sum.select<16, 2>(1) = -a * rs + b * rc;
    }
    es::block_store<float, 32>(x + lane * 32, sum);
  });
}
#endif
}  // namespace xenithium::arch::deepseek41::spark
