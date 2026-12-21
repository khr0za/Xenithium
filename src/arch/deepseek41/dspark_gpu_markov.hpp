// Replicate W1 to read the anchor locally. Quantize W2 to L2-resident
// per-row INT8 (8.27 MB per TP4 card) so dependent Markov steps hit L2.
// Only the two winning keys cross the wire at each Markov step.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "dspark_weights.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "../../kernels/comm/mailbox_esimd.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

inline constexpr int markov_width = 256;
inline constexpr int markov_groups = 64;
inline constexpr int markov_prefilter_max = 64;  // 64 tiles x 16 = 1,024 tokens per TP4 card

// Token zero must also avoid the 0xffffffff empty mailbox word.
inline uint64_t markov_key(float score, uint32_t id) {
  return kernels::i2_head_pick_key(score, id) - 1;
}

inline uint32_t markov_order_f32(float score) {
  uint32_t bits = std::bit_cast<uint32_t>(score);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;
  if (bits == 0x80000000u) bits = 0u;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline int32_t markov_token(uint32_t inverted) {
  const uint32_t id = 0xfffffffeu - inverted;
  // The next step reads W1 before the host can observe a wire error.
  return id < DSpark::vocab ? int32_t(id) : 0;
}

inline int markov_previous(int row, int step, const int32_t *anchors, const int32_t *tokens) {
  return step ? tokens[row - 1] : anchors[row];
}

inline int markov_row(int slot, int slots, int depth, int step) {
  return (slot < slots ? slot : slots - 1) * depth + step;
}

inline size_t markov_i8_tile(int tile) { return static_cast<size_t>(tile) * 4096; }

// Quantize BF16 markov_w2 [count][256] to per-row INT8 and pack into
// contiguous 4096-byte VNNI tiles [tile][16 calls][8 K-pairs][16 lanes][2 int8].
inline void quantize_pack_markov_w2(const uint16_t *bf16_rows, int count,
                                    std::vector<int8_t> &packed, std::vector<float> &scale) {
  if (count < 16 || count % 16) throw std::invalid_argument("DSpark: markov_w2 rows must be a multiple of 16");
  std::vector<int8_t> codes(static_cast<size_t>(count) * markov_width);
  scale.resize(static_cast<size_t>(count));
  kernels::quantize_i8_rows(bf16_rows, count, markov_width, codes.data(), scale.data());
  packed.resize(codes.size());
  for (int t = 0; t < count / 16; ++t) {
    int8_t *dst = packed.data() + markov_i8_tile(t);
    for (int c = 0; c < 16; ++c)
      for (int p = 0; p < 8; ++p)
        for (int lane = 0; lane < 16; ++lane) {
          const int8_t *src = codes.data() + static_cast<size_t>(t * 16 + lane) * markov_width + c * 16 + 2 * p;
          dst[(c * 8 + p) * 32 + lane * 2 + 0] = src[0];
          dst[(c * 8 + p) * 32 + lane * 2 + 1] = src[1];
        }
  }
}

// Host twin of the exact tile-max top-K prefilter (16 tokens per tile).
inline void prefilter_markov_tiles_ref(const float *logits, int vocab, int top_tiles, int32_t *out) {
  const int tiles = vocab / 16;
  top_tiles = std::clamp(top_tiles, 1, tiles);
  std::vector<std::pair<uint32_t, int32_t>> keys(static_cast<size_t>(tiles));
  for (int t = 0; t < tiles; ++t) {
    uint32_t best = 0u;
    for (int j = 0; j < 16; ++j) best = std::max(best, markov_order_f32(logits[t * 16 + j]));
    keys[t] = {best, t};
  }
  std::partial_sort(keys.begin(), keys.begin() + top_tiles, keys.end(),
                    [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  for (int i = 0; i < top_tiles; ++i) out[i] = keys[i].second;
}

#if defined(SYCL_LANGUAGE_VERSION)
template <int M> class DSparkMarkov;
class DSparkMarkovPrefilter;
class DSparkMarkovTopK;
class DSparkMerge;
class DSparkConfidence;
constexpr size_t markov_scratch_bytes = kernels::kSegs16 * 4 * markov_groups * sizeof(uint32_t);

namespace markov_detail {
namespace es = sycl::ext::intel::esimd;
using Pair = es::simd<uint32_t, 4>;
using bf16 = sycl::ext::oneapi::bfloat16;

// The first two words hold ordered scores. The last two hold inverted
// token IDs, so equal scores select the smaller ID even across shards.
template <int N>
inline Pair top2(es::simd<uint32_t, N> scores, es::simd<uint32_t, N> ids) SYCL_ESIMD_FUNCTION {
  Pair keys;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t peak = es::hmax<uint32_t>(scores);
    auto tied = ids;
    tied.merge(0u, scores != peak);
    const uint32_t winner = es::hmax<uint32_t>(tied);
    keys[i] = peak;
    keys[i + 2] = winner;
    scores.merge(0u, ids == winner);
    ids.merge(0u, ids == winner);
  }
  return keys;
}

inline Pair combine(Pair a, Pair b) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 4> scores, ids;
  scores.select<2, 1>(0) = a.select<2, 1>(0);
  scores.select<2, 1>(2) = b.select<2, 1>(0);
  ids.select<2, 1>(0) = a.select<2, 1>(2);
  ids.select<2, 1>(2) = b.select<2, 1>(2);
  return top2(scores, ids);
}

inline es::simd<uint32_t, 16> order_scores(es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 16> bits = v.bit_cast_view<uint32_t>().read();
  bits.merge(0u, bits == 0x80000000u);
  es::simd<uint32_t, 16> scores = bits | 0x80000000u;
  scores.merge(~bits, (bits & 0x80000000u) != 0u);
  scores.merge(0u, (bits & 0x7fffffffu) > 0x7f800000u);
  return scores;
}

// Compute M x 16 INT8 tile dot products over K = 256 reading activations from SLM.
template <int M>
inline es::simd<float, M * 16> dot_tile_i8(const int8_t *tile_w, uint32_t w1_slm) SYCL_ESIMD_FUNCTION {
  constexpr auto l2_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                          es::cache_hint_L2<es::cache_hint::cached>, es::alignment<32>};
  es::simd<float, M * 16> dot(0.f);
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    es::simd<int8_t, 256> raw = es::block_load<int8_t, 256>(tile_w + c * 256, l2_hint);
    es::simd<bf16, 256> b;
    b.template select<128, 1>(0) = es::simd<float, 128>(raw.template select<128, 1>(0));
    b.template select<128, 1>(128) = es::simd<float, 128>(raw.template select<128, 1>(128));
    es::simd<bf16, M * 16> a;
#pragma unroll
    for (int m = 0; m < M; ++m)
      a.template select<16, 1>(m * 16) = es::slm_block_load<bf16, 16>(w1_slm + static_cast<uint32_t>((m * markov_width + c * 16) * 2));
    dot = es::xmx::dpas<8, M, float, float, bf16, bf16>(dot, b, a);
  }
  return dot;
}

// Full-vocab L2-resident INT8 Markov scoring. Stages W1[prev] once in SLM
// per work-group and reuses each 4 KB W2 tile across M = 1, 4, or 8 slots.
template <int M>
inline void score(sycl::queue &q, int slots, int depth, int r, const int32_t *anchor, const int32_t *tokens,
                  const bf16 *w1, const int8_t *w2, const float *w2_scale, const float *logits, int card,
                  uint32_t *partial) {
  constexpr int groups = markov_groups, items = 16;
  constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16;
  constexpr uint32_t best_slm_bytes = M * 4 * items * sizeof(uint32_t);
  constexpr uint32_t w1_slm_bytes = M * markov_width * sizeof(bf16);
  const int base = card * vocab, batches = (slots + M - 1) / M;
  q.parallel_for<DSparkMarkov<M>>(sycl::nd_range<1>(size_t(batches) * groups * items, items),
                                  [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<best_slm_bytes + w1_slm_bytes>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int group = it.get_group(0), lane = it.get_local_id(0);
    const int first = group / groups * M;
    int row[M], prev[M];
    Pair best[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      row[m] = markov_row(first + m, slots, depth, r);
      prev[m] = markov_previous(row[m], r, anchor, tokens);
      best[m] = Pair(0u);
      const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + prev[m] * markov_width + lane * 16);
      es::slm_block_store<bf16, 16>(best_slm_bytes + static_cast<uint32_t>((m * markov_width + lane * 16) * 2), lat);
    }
    es::barrier();
    for (int t = group % groups * items + lane; t < tiles; t += groups * items) {
      es::simd<float, M * 16> dot = dot_tile_i8<M>(w2 + markov_i8_tile(t), best_slm_bytes);
      const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const es::simd<float, 16> v = dot.template select<16, 1>(m * 16) * sc +
                                      es::block_load<float, 16>(logits + row[m] * vocab + t * 16);
        const es::simd<uint32_t, 16> scores = order_scores(v);
        const es::simd<uint32_t, 16> ids = 0xfffffffeu - es::simd<uint32_t, 16>(base + t * 16, 1);
        const Pair pair = top2(scores, ids);
        best[m] = t < groups * items ? pair : combine(best[m], pair);
      }
    }
    constexpr auto align = es::properties{es::alignment<8>};
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const int at = (2 * m * items + lane) * 8;
      es::slm_block_store<uint32_t, 2>(at, best[m].template select<2, 1>(0), align);
      es::slm_block_store<uint32_t, 2>(at + items * 8, best[m].template select<2, 1>(2), align);
    }
    es::barrier();
    if (lane >= M || first + lane >= slots) return;
    const int at = 2 * lane * items * 8;
    Pair pair = top2(es::slm_block_load<uint32_t, 2 * items>(at),
                     es::slm_block_load<uint32_t, 2 * items>(at + items * 8));
    auto *dst = partial + (first + lane) * 4 * groups + group % groups * 2;
    es::block_store<uint32_t, 2>(dst, pair.select<2, 1>(0), align);
    es::block_store<uint32_t, 2>(dst + 2 * groups, pair.select<2, 1>(2), align);
  });
}

// Select the exact top-prefilter_tiles (up to 64 tiles = 1,024 tokens per card)
// by per-tile max target logit once per draft forward pass.
inline void prefilter(sycl::queue &q, int rows, const float *logits, int prefilter_tiles, int32_t *cand_tiles) {
  constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16, items = 64;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> keys(sycl::range<1>(tiles), h);
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
    sycl::local_accessor<uint32_t, 1> state(sycl::range<1>(4), h);
    h.parallel_for<DSparkMarkovPrefilter>(sycl::nd_range<1>(size_t(rows) * items, items),
                                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      using LA = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                  sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
      const int row = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const float *src = logits + static_cast<size_t>(row) * vocab;
      for (int t = lid; t < tiles; t += items) {
        uint32_t best = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          uint32_t bits = sycl::bit_cast<uint32_t>(src[t * 16 + j]);
          uint32_t ord = 0u;
          if ((bits & 0x7fffffffu) <= 0x7f800000u) {
            if (bits == 0x80000000u) bits = 0u;
            ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
          }
          if (ord > best) best = ord;
        }
        keys[t] = best;
      }
      if (lid == 0) {
        state[0] = 0u;
        state[1] = static_cast<uint32_t>(prefilter_tiles);
        state[2] = 0u;
      }
      sycl::group_barrier(it.get_group());
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
        for (int b = lid; b < 256; b += items) hist[b] = 0u;
        sycl::group_barrier(it.get_group());
        const uint32_t prefix = state[0];
        for (int t = lid; t < tiles; t += items) {
          const uint32_t k = keys[t];
          if ((k & mask) == prefix) LA(hist[(k >> shift) & 0xffu]).fetch_add(1u);
        }
        sycl::group_barrier(it.get_group());
        if (lid == 0) {
          const uint32_t remain = state[1];
          uint32_t acc = 0u;
          for (int b = 255; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (acc + c >= remain) {
              state[0] = prefix | (static_cast<uint32_t>(b) << shift);
              state[1] = remain - acc;
              break;
            }
            acc += c;
          }
        }
        sycl::group_barrier(it.get_group());
      }
      const uint32_t th = state[0];
      int32_t *dst = cand_tiles + static_cast<size_t>(row) * prefilter_tiles;
      for (int t = lid; t < tiles; t += items) {
        if (keys[t] > th) {
          const uint32_t p = LA(state[2]).fetch_add(1u);
          if (p < static_cast<uint32_t>(prefilter_tiles)) dst[p] = t;
        }
      }
      sycl::group_barrier(it.get_group());
      for (int t = lid; t < tiles; t += items) {
        if (keys[t] == th) {
          const uint32_t p = LA(state[2]).fetch_add(1u);
          if (p < static_cast<uint32_t>(prefilter_tiles)) dst[p] = t;
        }
      }
    });
  });
}

// Score only the prefiltered candidate tiles (up to 64 tiles = 1,024 tokens per card).
// Emits 64 partial pairs per slot in the exact layout consumed by DSparkMerge.
inline void score_prefiltered(sycl::queue &q, int slots, int depth, int r, const int32_t *anchor,
                              const int32_t *tokens, const bf16 *w1, const int8_t *w2, const float *w2_scale,
                              const float *logits, const int32_t *cand_tiles, int prefilter_tiles, int card,
                              uint32_t *partial) {
  constexpr int groups = markov_groups, vocab = DSpark::vocab / 4;
  const int base = card * vocab;
  q.parallel_for<DSparkMarkovTopK>(sycl::nd_range<1>(size_t(slots) * groups, groups),
                                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<markov_width * sizeof(bf16)>();
    constexpr auto sc_hint = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                            es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
    const int slot = it.get_group(0), lane = it.get_local_id(0);
    const int row = slot * depth + r;
    const int prev = markov_previous(row, r, anchor, tokens);
    if (lane < 16) {
      const es::simd<bf16, 16> lat = es::block_load<bf16, 16>(w1 + prev * markov_width + lane * 16);
      es::slm_block_store<bf16, 16>(static_cast<uint32_t>(lane * 32), lat);
    }
    es::barrier();
    Pair pair(0u);
    if (lane < prefilter_tiles) {
      const int t = cand_tiles[row * prefilter_tiles + lane];
      const es::simd<float, 16> dot = dot_tile_i8<1>(w2 + markov_i8_tile(t), 0);
      const es::simd<float, 16> sc = es::block_load<float, 16>(w2_scale + size_t(t) * 16, sc_hint);
      const es::simd<float, 16> v = dot * sc + es::block_load<float, 16>(logits + row * vocab + t * 16);
      const es::simd<uint32_t, 16> scores = order_scores(v);
      const es::simd<uint32_t, 16> ids = 0xfffffffeu - es::simd<uint32_t, 16>(base + t * 16, 1);
      pair = top2(scores, ids);
    }
    constexpr auto align = es::properties{es::alignment<8>};
    auto *dst = partial + slot * 4 * groups + lane * 2;
    es::block_store<uint32_t, 2>(dst, pair.select<2, 1>(0), align);
    es::block_store<uint32_t, 2>(dst + 2 * groups, pair.select<2, 1>(2), align);
  });
}
}  // namespace markov_detail

inline void markov(sycl::queue &q, int card, int rows, int depth, const int32_t *anchor,
                   const sycl::ext::oneapi::bfloat16 *w1, const int8_t *w2, const float *w2_scale,
                   const float *logits, const kernels::PickWire &wire, int32_t *tokens, void *scratch,
                   const sycl::ext::oneapi::bfloat16 *res, const kernels::MhcMix *mix, const float *conf_proj,
                   float *confidence, int32_t *runner_up, int32_t *cand_tiles = nullptr,
                   int prefilter_tiles = 0) {
  namespace es = sycl::ext::intel::esimd;
  namespace mail = kernels::mail;
  using bf16 = sycl::ext::oneapi::bfloat16;
  static constexpr int groups = markov_groups, width = markov_width;
  static constexpr int half = kernels::kPickWireWords / 2, peers = half / 32;
  static_assert(peers * 2 >= kernels::kSegs16);
  const int slots = rows / depth;
  auto *partial = static_cast<uint32_t *>(scratch);
  if (prefilter_tiles > 0 && cand_tiles)
    markov_detail::prefilter(q, rows, logits, prefilter_tiles, cand_tiles);
  for (int r = 0; r < depth; ++r) {
    if (prefilter_tiles > 0 && cand_tiles) {
      markov_detail::score_prefiltered(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits,
                                       cand_tiles, prefilter_tiles, card, partial);
    } else if (slots >= 5) {
      markov_detail::score<8>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial);
    } else if (slots >= 2) {
      markov_detail::score<4>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial);
    } else {
      markov_detail::score<1>(q, slots, depth, r, anchor, tokens, w1, w2, w2_scale, logits, card, partial);
    }

    // One work-group owns the draft pick parity. Each 128-byte mailbox
    // message carries one or two slots, so 16 slots fit in a single hop.
    const size_t active = std::min(slots, peers);
    q.parallel_for<DSparkMerge>(sycl::nd_range<1>(active, active),
        [wire, slots, partial, tokens, runner_up, depth, r](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int item = it.get_local_id(0);
      const int offset = (*wire.step & 1) * half + item * 32;
      es::simd<uint32_t, 32> best(0u);
      for (int s = item; s < slots; s += peers) {
        const auto *p = partial + s * 4 * groups;
        best.select<4, 1>(s / peers * 4) = markov_detail::top2(es::block_load<uint32_t, 2 * groups>(p),
                                                                 es::block_load<uint32_t, 2 * groups>(p + 2 * groups));
      }
      auto hop = [&](uint32_t *peer, int region) SYCL_ESIMD_FUNCTION {
        const int at = offset + region;
        mail::mail_send<32>(peer + at, best, kernels::kMailEmpty, 0u);
        auto got = mail::mail_take<32>(wire.inbox + at, kernels::kMailEmpty, wire.wait_cycles, wire.error, 0u);
        for (int s = item; s < slots; s += peers) {
          const int j = s / peers * 4;
          best.select<4, 1>(j) = markov_detail::combine(best.select<4, 1>(j), got.select<4, 1>(j));
        }
      };
      hop(wire.peer_inbox, 0);
      hop(wire.peer2_inbox, kernels::kPickWireWords);
      for (int s = item; s < slots; s += peers) {
        tokens[s * depth + r] = markov_token(best[s / peers * 4 + 2]);
        runner_up[s * depth + r] = markov_token(best[s / peers * 4 + 3]);
      }
      es::barrier();
      if (item == 0) ++*wire.step;
    });
  }

  // conf_proj consumes the pre-normalization collapse and the previous
  // latent. Neither input is vocabulary-sharded.
  if (card != 0) return;
  constexpr int lanes = 32;
  q.parallel_for<DSparkConfidence>(sycl::nd_range<1>(size_t(rows) * lanes, lanes), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<lanes * sizeof(float)>();
    const int row = it.get_group(0), lane = it.get_local_id(0);
    es::simd<float, 32> sum(0.f);
    for (int j = lane * 32; j < H; j += lanes * 32) {
      es::simd<float, 32> hidden(0.f);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const es::simd<float, 32> x = es::block_load<bf16, 32>(res + (row * 4 + s) * H + j);
        hidden += x * mix[row].pre[s];
      }
      sum += hidden * es::block_load<float, 32>(conf_proj + j);
    }
    if (lane < width / 32) {
      const int prev = markov_previous(row, row % depth, anchor, tokens);
      const es::simd<float, 32> latent = es::block_load<bf16, 32>(w1 + prev * width + lane * 32);
      sum += latent * es::block_load<float, 32>(conf_proj + H + lane * 32);
    }
    es::slm_scalar_store<float>(lane * sizeof(float), es::reduce<float>(sum, std::plus<>()));
    es::barrier();
    if (lane != 0) return;
    const float logit = es::reduce<float>(es::slm_block_load<float, lanes>(0), std::plus<>());
    const es::simd<float, 1> e = es::exp(es::simd<float, 1>(-logit));
    confidence[row] = 1.f / (1.f + float(e[0]));
  });
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
