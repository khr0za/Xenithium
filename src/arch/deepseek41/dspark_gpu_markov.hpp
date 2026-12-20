// Replicate W1 to read the anchor locally. Only the two winning keys cross
// the wire at each dependent Markov step, never the 512-byte latent.
#pragma once

#include <algorithm>

#include "dspark_weights.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/kernels/tile/bf16_tile.hpp"
#include "../../kernels/comm/mailbox_esimd.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

// Token zero must also avoid the 0xffffffff empty mailbox word.
inline uint64_t markov_key(float score, uint32_t id) {
  return kernels::i2_head_pick_key(score, id) - 1;
}

inline int32_t markov_token(uint32_t inverted) {
  const uint32_t id = 0xfffffffeu - inverted;
  // The next step reads W1 before the host can observe a wire error.
  return id < DSpark::vocab ? int32_t(id) : 0;
}

inline int markov_previous(int row, int step, const int32_t *anchors, const int32_t *tokens) {
  return step ? tokens[row - 1] : anchors[row];
}

inline int markov_tile(int tiles, int group, int tile) {
  return (group * tiles + tile) * 128 * 16;
}

inline void pack_markov_w2(uint8_t *rows, int count) {
  std::vector<uint16_t> packed(count * 256);
  kernels::pack_dense_bf16(reinterpret_cast<const uint16_t *>(rows), count, 256, packed.data());
  std::memcpy(rows, packed.data(), packed.size() * sizeof(uint16_t));
}

#if defined(SYCL_LANGUAGE_VERSION)
class DSparkMarkov;
class DSparkMerge;
class DSparkConfidence;
constexpr int markov_groups = 64;
constexpr size_t markov_scratch_bytes = kernels::kSegs16 * 4 * markov_groups * sizeof(uint32_t);

namespace markov_detail {
namespace es = sycl::ext::intel::esimd;
using Pair = es::simd<uint32_t, 4>;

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
}  // namespace markov_detail

inline void markov(sycl::queue &q, int card, int rows, int depth, const int32_t *anchor,
                   const sycl::ext::oneapi::bfloat16 *w1, const sycl::ext::oneapi::bfloat16 *w2,
                   const float *logits, const kernels::PickWire &wire, int32_t *tokens, void *scratch,
                   const sycl::ext::oneapi::bfloat16 *res, const kernels::MhcMix *mix, const float *conf_proj,
                   float *confidence, int32_t *runner_up) {
  namespace es = sycl::ext::intel::esimd;
  namespace mail = kernels::mail;
  using bf16 = sycl::ext::oneapi::bfloat16;
  using markov_detail::Pair;
  static constexpr int groups = markov_groups, items = 16, width = 256;
  static constexpr int half = kernels::kPickWireWords / 2, peers = half / 32;
  static_assert(peers * 2 >= kernels::kSegs16);
  static constexpr int vocab = DSpark::vocab / 4, tiles = vocab / 16;
  const int slots = rows / depth;
  const int base = card * vocab;
  auto *partial = static_cast<uint32_t *>(scratch);
  for (int r = 0; r < depth; ++r) {
    q.parallel_for<DSparkMarkov>(sycl::nd_range<1>(size_t(slots) * groups * items, items),
        [depth, r, anchor, tokens, w1, w2, logits, base, partial](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      es::slm_init<4 * items * sizeof(uint32_t)>();
      const int group = it.get_group(0), lane = it.get_local_id(0);
      const int row = group / groups * depth + r;
      const int prev = markov_previous(row, r, anchor, tokens);
      Pair best(0u);
      for (int t = group % groups * items + lane; t < tiles; t += groups * items) {
        es::simd<float, 16> dot(0.f);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const auto a = es::block_load<bf16, 128>(w1 + prev * width + g * 128);
          const auto *b = w2 + markov_tile(tiles, g, t);
          dot += kernels::bf16t::dot<1>(reinterpret_cast<const uint8_t *>(b), a);
        }
        dot += es::block_load<float, 16>(logits + row * vocab + t * 16);
        es::simd<uint32_t, 16> scores, ids;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint64_t key = markov_key(dot[j], base + t * 16 + j);
          scores[j] = uint32_t(key >> 32);
          ids[j] = uint32_t(key);
        }
        const Pair pair = markov_detail::top2(scores, ids);
        best = t < groups * items ? pair : markov_detail::combine(best, pair);
      }
      constexpr auto align = es::properties{es::alignment<8>};
      es::slm_block_store<uint32_t, 2>(lane * 8, best.select<2, 1>(0), align);
      es::slm_block_store<uint32_t, 2>((items + lane) * 8, best.select<2, 1>(2), align);
      es::barrier();
      if (lane != 0) return;
      Pair pair = markov_detail::top2(es::slm_block_load<uint32_t, 2 * items>(0),
                                      es::slm_block_load<uint32_t, 2 * items>(items * 8));
      auto *dst = partial + group / groups * 4 * groups + group % groups * 2;
      es::block_store<uint32_t, 2>(dst, pair.select<2, 1>(0), align);
      es::block_store<uint32_t, 2>(dst + 2 * groups, pair.select<2, 1>(2), align);
    });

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
