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

// The 16 items each produce eight scores in shared memory, then consume
// all scores for their own 32 value channels. Draft keys are noncausal.
// Only the denominator sees the sink. Never write draft keys to the ring.
inline void attention(sycl::queue &q, int rows, int heads, int depth, const Position *positions,
                      float *query, const float *cache, const float *draft, const float *sinks) {
  namespace es = sycl::ext::intel::esimd;
  constexpr int D = 512, items = 16, window = DSpark::window;
  static_assert(window == items * 8 && DSpark::max_depth < 8);
  q.parallel_for<DSparkAttention>(sycl::nd_range<1>(size_t(rows) * heads * items, items),
                                  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<(window + 8) * sizeof(float)>();
    const int g = it.get_group(0), lane = it.get_local_id(0);
    const int row = g / heads, first = row / depth * depth;
    const Position p = positions[first];
    auto *x = query + g * D;
    const auto *tmp = draft + first * D;
    auto dot = [&](const float *v) SYCL_ESIMD_FUNCTION {
      es::simd<float, 64> acc(0.f);
#pragma unroll
      for (int i = 0; i < D; i += 64)
        acc += es::block_load<float, 64>(x + i) * es::block_load<float, 64>(v + i);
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
    es::block_store<float, 32>(x + lane * 32, sum);
  });
}
#endif
}  // namespace xenithium::arch::deepseek41::spark
