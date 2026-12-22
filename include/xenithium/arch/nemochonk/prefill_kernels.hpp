// Xenithium · nemochonk's kernels for a prompt chunk: work that decode does per row, shared over the chunk's rows.
//
// Routed experts: an expert's rows go in tiles of 8, its tiles in blocks of <= kMoeBlockTiles; an item reads and widens
// each weight once per block. The rows and the hidden values are kept as DPAS tiles, so an operand is one load.
// Index score and attention run on bf16 XMX against the int8 codes (exact in bf16): one key load serves 16 queries, one
// K / V load all 8 heads. P goes in as two bf16 terms. The sums' order differs from decode's, so results match decode
// to fp32 rounding, not bit for bit.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/arch/nemochonk/kernels.hpp"

namespace xenithium::arch::nemochonk {

inline constexpr int kMoeBlockTiles = 4;
inline constexpr int kAttnMinRows = 8;  // fewer rows: the one-launch SIMT kernel
inline constexpr int kAttnBatch = 256;  // rows per pass of dsa_attn_rows (its scratch)

constexpr int moe_max_tiles(int rows, int topk, int experts) { return (rows * topk < experts ? rows * topk : experts) + rows * topk / 8; }
constexpr int moe_max_blocks(int rows, int topk, int experts) {
  return (rows * topk < experts ? rows * topk : experts) + rows * topk / (8 * kMoeBlockTiles);
}

// z_in's rows as ts.z_pack [tile][latent / 32][2][8 rows][16]; slots a tile leaves free are zero.
sycl::event moe_pack_rows(sycl::queue &q, int max_tiles, int latent, const bf16 *z_in, const MoeTileScratch &ts);
// W1 and the clamped ReLU^2 of every block: ts.h_pack [tile][inter_local / 16][8 rows][16].
sycl::event moe_w1_rows(sycl::queue &q, int max_blocks, int inter_local, int latent, float clamp_scale,
                        const uint8_t *const *w1_data, const uint8_t *const *w1_scale, const MoeTileScratch &ts);
// W2 of every block, times the route's weight: ts.z_exp [row][k][latent].
sycl::event moe_w2_rows(sycl::queue &q, int max_blocks, int topk, int inter_local, int latent, const float *topk_weights,
                        const uint8_t *const *w2_data, const uint8_t *const *w2_scale, const MoeTileScratch &ts);

// z_part [row][latent] = the sum of a row's routes in k order.
sycl::event moe_sum_routes(sycl::queue &q, int rows, int topk, int latent, const float *z_exp, float *z_part);

// The recurrence at k 128, 3 householder steps, v_dim a multiple of 4. coef [rows][heads][8] (gdp_recurrence_coef):
// decay, the 3 keys' 1 / norm, the 3 betas, the query's scale / norm.
sycl::event gdp_recurrence_coef(sycl::queue &q, int rows, int heads, int n_hh, int v_dim, const bf16 *qkv, const float *decay_beta,
                                const float *a_log, const float *dt_bias, float *coef);
sycl::event gdp_recurrence_rows(sycl::queue &q, int rows, int heads, int v_dim, int n_hh, const bf16 *qkv, const float *coef,
                                float *state, bf16 *out);

// scores [rows][stride] for keys 0 .. stride - 1 (a multiple of 16; keys past a row's position get a score too: the
// selection stops at the row's own length). 4 index heads x 128. qpack: [ceil(rows / 4)][2048] bf16.
sycl::event index_score_rows(sycl::queue &q, int rows, int64_t stride, const float *query, const float *weights, int w_stride,
                             float scale, const int8_t *keys, const float *key_scale, bf16 *qpack, float *scores);

struct AttnRowsScratch {
  bf16 *q = nullptr;     // [kAttnBatch][4096]
  float *s = nullptr;    // [kAttnBatch][8][2048]
  float *max = nullptr;  // [kAttnBatch][64][8]
  float *sum = nullptr;  // [kAttnBatch][8][8]
};

// Several passes make several launches: each but the last is handed to `log` (null: none).
// heads: 8 or 4 on this card (two or four cards), 256 dims each; int8 KV, 2,048 selected positions per row (topk_pos null: the prefix, <= 2,048 tokens).
sycl::event dsa_attn_rows(sycl::queue &q, int rows, int heads, int64_t pos0, const float *query, int q_stride, const int8_t *k_codes,
                          const float *k_scale, const int8_t *v_codes, const float *v_scale, const int32_t *topk_pos,
                          const AttnRowsScratch &sc, bf16 *out, void (*log)(const sycl::queue &, const sycl::event &) = nullptr);

}  // namespace xenithium::arch::nemochonk
