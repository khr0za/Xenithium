// The predicted token selects the next Markov latent. Carry that 512-byte
// W1 row with the winning key so both tables can stay vocabulary-sharded.
#pragma once

#include "dspark_weights.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"

#if defined(SYCL_LANGUAGE_VERSION)
#include "xenithium/kernels/head/head.hpp"
#include "../../kernels/comm/mailbox_esimd.hpp"
#endif

namespace xenithium::arch::deepseek41::spark {

// Token zero must also avoid the 0xffffffff empty mailbox word.
inline uint64_t markov_key(float score, uint32_t id) {
  return kernels::i2_head_pick_key(score, id) - 1;
}

#if defined(SYCL_LANGUAGE_VERSION)
class DSparkMerge;
constexpr int markov_groups = 128;
constexpr size_t markov_scratch_bytes = 256 * 2 + 2 * markov_groups * sizeof(uint32_t);

inline void markov(sycl::queue &q, int card, int cards, int depth, const int32_t *anchor, const sycl::ext::oneapi::bfloat16 *w1,
                   const sycl::ext::oneapi::bfloat16 *w2, const float *logits, const kernels::PickWire &wire,
                   int32_t *tokens, void *scratch) {
  namespace es = sycl::ext::intel::esimd;
  namespace mail = kernels::mail;
  const int vocab = DSpark::vocab / cards;
  constexpr int groups = markov_groups, width = 256;
  constexpr int half = kernels::kPickWireWords / 2;
  static_assert(32 + width / 2 <= half);
  auto *latent = static_cast<sycl::ext::oneapi::bfloat16 *>(scratch);
  auto *scores = reinterpret_cast<uint32_t *>(latent + width);
  auto *ids = scores + groups;
  const int base = card * vocab;
  for (int r = -1; r < depth; ++r) {
    if (r >= 0) {
      // A subgroup dots a W2 row against the previous winner's W1 row.
      q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        uint64_t best = 0;
        for (int i = it.get_global_linear_id() / 16; i < vocab; i += groups * 16) {
          float part = 0.f;
#pragma unroll
          for (int j = 0; j < width; j += 16) {
            const int k = j + sg.get_local_linear_id();
            part += float(w2[i * width + k]) * float(latent[k]);
          }
          const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
          const auto key = markov_key(dot + logits[r * vocab + i], base + i);
          if (key > best) best = key;
        }
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        if (it.get_local_linear_id() == 0) {
          scores[it.get_group_linear_id()] = uint32_t(best >> 32);
          ids[it.get_group_linear_id()] = uint32_t(best);
        }
      });
    }
    // Use the target pick's hop regions and parity counter. A fast peer
    // cannot reuse a slot until it consumes the next parity from this card.
    q.parallel_for<DSparkMerge>(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
      uint64_t best = 0;
      if (r < 0) {
        if (*anchor / vocab == card) best = 0xfffffffeu - uint32_t(*anchor);
      } else {
        const auto high = es::block_load<uint32_t, groups>(scores);
        auto low = es::block_load<uint32_t, groups>(ids);
        const uint32_t peak = es::hmax<uint32_t>(high);
        low.merge(0u, high != peak);
        best = (uint64_t(peak) << 32) | es::hmax<uint32_t>(low);
      }
      const bool next = r + 1 < depth;
      es::simd<uint32_t, 128> payload(0u);
      if (next && best) {
        const int local = int(0xfffffffeu - uint32_t(best)) - base;
        payload = es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(w1 + local * width));
      }
      const int offset = (*wire.step & 1) * half;
      auto hop = [&](uint32_t *peer, int region) SYCL_ESIMD_FUNCTION {
        const int slot = region + offset;
        es::simd<uint32_t, 32> key(0u);
        key[0] = uint32_t(best >> 32);
        key[1] = uint32_t(best);
        mail::mail_send<32>(peer + slot, key, kernels::kMailEmpty, 0u);
        if (next) mail::mail_send<128>(peer + slot + 32, payload, kernels::kMailEmpty, mail::kNanPairWord);
        const auto got = mail::mail_take<32>(wire.inbox + slot, kernels::kMailEmpty, wire.wait_cycles, wire.error, 0u);
        const uint64_t other = (uint64_t(uint32_t(got[0])) << 32) | uint32_t(got[1]);
        if (next) {
          const auto row = mail::mail_take<128>(wire.inbox + slot + 32, kernels::kMailEmpty, wire.wait_cycles, wire.error, 0u);
          if (other > best) payload = row;
        }
        if (other > best) best = other;
      };
      hop(wire.peer_inbox, 0);
      hop(wire.peer2_inbox, kernels::kPickWireWords);
      if (cards == 8) hop(wire.peer3_inbox, 2 * kernels::kPickWireWords);
      if (next) es::block_store<uint32_t, 128>(reinterpret_cast<uint32_t *>(latent), payload);
      if (r >= 0) tokens[r] = int32_t(0xfffffffeu - uint32_t(best));
      ++*wire.step;
    });
  }
}
#endif

}  // namespace xenithium::arch::deepseek41::spark
