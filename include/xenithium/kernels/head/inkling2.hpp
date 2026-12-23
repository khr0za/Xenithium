// Xenithium · Inkling 2 head: the Q8_0 output projection with the softcap, logits = 30 tanh((W x) / 30) in FP32 for every
// vocabulary row, and the greedy pick on the FP32 logits (the first maximum: the lowest id on ties).
// W is the packed Q8_0 head (tile/inkling2.hpp: i2_q8_pack of [vocab][E]). Host twins: i2_head_ref, i2_head_argmax_ref.
// Not run on a card yet: compare with the twins to a tolerance.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// logits[t][col0 + r] = 30 tanh((W[row0 + r] . x[t]) / 30) for r in [0, nrows). x: FP32 [T][E]. logits: FP32 [T][stride].
// The row range is the hook of a vocabulary shard (TP2): a card computes its rows [row0, row0 + nrows).
sycl::event i2_head(sycl::queue &q, int T, const float *x, const uint8_t *W, int row0, int nrows, int E, float *logits, size_t stride, int col0);
// The whole vocabulary: logits FP32 [T][vocab].
inline sycl::event i2_head(sycl::queue &q, int T, const float *x, const uint8_t *W, int vocab, int E, float *logits) {
  return i2_head(q, T, x, W, 0, vocab, E, logits, static_cast<size_t>(vocab), 0);
}

// Project a local vocabulary shard packed by i2_head_pack. No padded row is returned.
sycl::event i2_head_tiled(sycl::queue &q, int T, const float *x, const uint8_t *weights, int rows, int cols, float *logits,
                          int32_t id0, int32_t excluded, uint64_t *tile_winners);
sycl::event i2_head_merge(sycl::queue &q, int T, int tiles, const uint64_t *tile_winners, int32_t *ids);

// ids[t] = id0 + the index of the first maximum of logits[t][0, n). n >= 32. logits: FP32 [T][stride].
sycl::event i2_head_argmax(sycl::queue &q, int T, const float *logits, size_t stride, int n, int32_t *ids, int32_t id0 = 0);
inline sycl::event i2_head_argmax(sycl::queue &q, int T, const float *logits, int vocab, int32_t *ids) {
  return i2_head_argmax(q, T, logits, static_cast<size_t>(vocab), vocab, ids, 0);
}

}  // namespace xenithium::kernels
