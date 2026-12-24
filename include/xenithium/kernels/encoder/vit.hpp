// Changed by khr0za.
// Xenithium · the vision encoder's ops (the Qwen3-VL family's ViT: 27 pre-norm blocks of bidirectional attention +
// gelu-tanh MLP over an image's patches, then a 2 x 2 patch merger into the language model's hidden size).
//
// Own kernels (vit.cpp, compiled -fp-model=precise; bit-exact against the host references in vit_ref.cpp):
//   vit_pos_add:  x[p] = bf16(x[p] + bf16(((e0 + e1) + e2) + e3)),  e_k = bf16(table[idx[p][k]] x w[p][k])
//                 (the learned position grid sampled bilinearly: 4 rows, bf16 weights, each product rounded to bf16,
//                 the sum in fp32)
//   vit_rope:     the q and k heads of qkv rows [n][3][heads][hd] rotated into q [n][heads][hd] and the first half of kv
//                 [n][2][heads][hd], the v heads copied to kv's second half (VitRows views; in place, v left where it
//                 is, when q and kv are views of the qkv rows), NeoX halves over the whole head (hd / 2 angles per
//                 patch: hd / 4 row frequencies, then hd / 4 column ones; cos / sin from the host, fp32):
//                   x'[i]        = bf16(fma(x[i], c[i], -(x[i + hd/2] x s[i])))
//                   x'[i + hd/2] = bf16(fma(x[i + hd/2], c[i], x[i] x s[i]))
//   vit_layer_norm: y = bf16(fma((x - mean) x rstd, gamma, beta)), two passes in fp32 (mean, then the mean of
//                 (x - mean)^2: no cancellation on the tower's large-activation tokens), rstd = 1 / sqrt(var + eps)
//                 IEEE; each row's 16 lanes sum the columns c = lane + 16 j in order, then lane 0 the 16 partials in order
//                 (width 1,152, the tower's, with 16-byte aligned x, y, gamma, beta moves by sub-group block
//                 messages; any other the same sums by per-lane loads)
//   What the towers keep out of bf16 (Qwen4's image rows were 3% off an fp32 tower's, which alone moved its answers by
//   0.007 to 0.041 nats per token; the share of each rounding alone, in an fp32 tower, in brackets):
//     - the state the blocks add to: vit_layer_norm takes fp32 x, vit_linear with fp32_out adds to it;
//     - the pixels (1.3% on a photo): vit_pixels turns the normalised bf16 values back to 0 .. 255, which bf16 holds
//       exactly; vit_embed_add then applies x = x scale + shift + position with shift = bias - the weights' row sums;
//     - q, k, v before the rope (1.5%): vit_rope from an fp32 projection rounds once, after the rotation;
//     - the keys' common part (2.0% -> 1.1%): a vector taken off every key adds the same to all of a query's scores, so
//       the softmax does not change, and the smaller keys and scores round finer (vit_key_centre).
// oneDNN (vit_onednn.cpp, the XL library beside the dnnl link; not bit-exact against a host loop: the gate is the
// whole tower against golden outputs, tests/test_vision.cpp):
//   vit_linear:     out = bf16(act(a . w^T + bias) [+ res]): bf16 inputs, fp32 accumulation and post-ops, one rounding
//                   (none between the bias and the activation / residual add); w is the
//                   checkpoint's own [n][k] rows (read as a k x n column-major matrix: no repack, one stored copy)
//   vit_attention:  one image's bidirectional attention, oneDNN Graph's fused SDPA: s = (q . k^T) x hd^-0.5 in fp32,
//                   softmax -> bf16 p, o = p . v (bf16); q, k, v strided views (VitRows), o [seq][heads][hd]; scale is
//                   one fp32 on the device holding hd^-0.5, the caller's (oneDNN 3.9 takes host scalars only as s32,
//                   and a buffer the per-queue cache owned would be freed by a static destructor after the runtime)
// The attention on the matrix units (vit_attn_xmx.cpp, the XL library; over twice the fused SDPA's rate on a B70,
// any seq without a per-shape build):
//   vit_attention_xmx: the same attention for the heads vit_attention_xmx_takes (head_dim 72), query rows
//                   [row0, row0 + rows) only; o holds just those rows (o[0] is row row0's output), so a card that
//                   owns a slice of the image's rows keeps an output of that slice's size. A caller may cut one
//                   image's attention into several launches: the rows' bits do not depend on the cut.
//                   Flash-style over 16-token steps, per query row and head:
//                     s_t = q . k_t in fp32 (the DPAS sum over hd),
//                     p_t = bf16(exp2((s_t - m) x log2(e) x hd^-0.5)), m the running max over the steps so far
//                           (the earlier sums rescaled by exp2 of the max's move),
//                     o   = bf16((sum_t p_t x v_t) x (1 / sum_t p_t)), fp32 sums, the reciprocal IEEE
//                   Not bit-exact against a host loop (the DPAS sum order and exp2 are the device's): exact on
//                   exact inputs (one-hot and uniform p), bounded against vit_attention_ref, bit-identical run to
//                   run. q and kv 64-byte aligned with rows of whole 64-byte lines, o 16-byte aligned.
// The attention's inputs: q rows of the query rows only (q[0] is the first asked-for row's), k / v rows of every token
// (one kv row: the k heads, then the v heads). A one-buffer qkv [seq][3][heads][hd] is q = {qkv, 3 heads hd} and
// kv = {qkv + heads hd, 3 heads hd}; a tower card keeps q of its own rows apart from the image's k / v, so the k / v
// rows the cards copy to each other are contiguous.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/encoder/vit_ref.hpp"

namespace xenithium::kernels {

using vit_bf16 = sycl::ext::oneapi::bfloat16;

// Rows of bf16 in device memory: row r starts at data + r x row_words (bf16 elements).
template <class T>
struct VitRows {
  T *data = nullptr;
  int row_words = 0;
  // the same rows, read-only
  operator VitRows<const T>() const
    requires(!std::is_const_v<T>)
  {
    return {.data = data, .row_words = row_words};
  }
};

sycl::event vit_pos_add(sycl::queue &q, int n, int hidden, const vit_bf16 *table, const int32_t *idx, const vit_bf16 *w, vit_bf16 *x);
sycl::event vit_rope(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, VitRows<const vit_bf16> qkv, VitRows<vit_bf16> q_out,
                     VitRows<vit_bf16> kv_out);
// patches[i] = the pixel 0 .. 255 of the normalised value (p - 127.5) / 127.5 it holds (mean and std 0.5).
sycl::event vit_pixels(sycl::queue &q, size_t count, vit_bf16 *patches);
// x[p][h] = x[p][h] scale + shift[h] + sum over 4 taps of table[idx[p][k]][h] w[p][k], in fp32
sycl::event vit_embed_add(sycl::queue &q, int n, int hidden, float scale, const float *shift, const vit_bf16 *table, const int32_t *idx, const vit_bf16 *w, float *x);
sycl::event vit_embed_add(sycl::queue &q, int n, int hidden, float scale, const float *shift, const vit_bf16 *table, const int32_t *idx, const float *w, float *x);
// centre [heads][hd]: the mean rotated key of kCentreRows rows spread over the n (any vector would do, vit_rope's note).
sycl::event vit_key_centre(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, float *centre);
// vit_rope from fp32 rows [n][3][heads][hd] (row stride row_words), each output rounded once; centre (null: none) is
// taken off every key. Every key of an attention needs the same centre.
sycl::event vit_rope(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, const float *centre,
                     VitRows<vit_bf16> q_out, VitRows<vit_bf16> kv_out);
sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const vit_bf16 *x, const float *gamma, const float *beta, float eps, vit_bf16 *y);
sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const float *x, const float *gamma, const float *beta, float eps, vit_bf16 *y);
sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const float *x, const float *gamma, const float *beta, float eps, float *y);

enum class VitAct : int { none = 0, gelu_tanh = 1, gelu_erf = 2 };

// One linear layer's shape, all but its rows: out [m][n] (row stride ldo) from a [m][k] (row stride lda); a residual
// res has out's layout.
struct VitLinearShape {
  int n = 0, k = 0;
  int lda = 0, ldo = 0;
  VitAct act = VitAct::none;
  bool bias = false, residual = false;  // whether the call passes a bias / a residual
  bool fp32_out = false;                // out and res are fp32: the call takes float pointers
};

// m rows of `s`; bias and res non-null exactly where s says (refused by name otherwise).
sycl::event vit_linear(sycl::queue &q, int m, const VitLinearShape &s, const vit_bf16 *a, const vit_bf16 *w, const vit_bf16 *bias, const vit_bf16 *res,
                       vit_bf16 *out);
sycl::event vit_linear(sycl::queue &q, int m, const VitLinearShape &s, const vit_bf16 *a, const vit_bf16 *w, const vit_bf16 *bias, const float *res, float *out);

// Makes vit_linear's later calls of `shapes` on q's card, at any rows 1 .. max_rows, build no GPU kernel: oneDNN keeps
// the kernels it generates, and one kernel serves a range of row counts, so building (and dropping) each shape's
// primitive at a ladder of row counts generates every kernel those calls pick. A call then makes its primitive in
// ~0.04 ms instead of 3-60 ms. The kernel oneDNN picks for a row count does not depend on what it generated before, so
// the calls' bits do not change. Returns the host ms; not counted in vit_build_totals. Any thread: the cards'
// queues can prepare at once (the generation runs on the host, one card's alone took ~0.9 s for 12,288 rows).
double vit_linear_prepare(sycl::queue &q, std::span<const VitLinearShape> shapes, int max_rows);
// `rows` query rows (qr) over the `seq` tokens of kvr.
sycl::event vit_attention(sycl::queue &q, int rows, int seq, int heads, int hd, VitRows<const vit_bf16> qr, VitRows<const vit_bf16> kvr, const float *scale, vit_bf16 *o);

// Whether vit_attention_xmx is built for a tower's heads; it refuses the others by name (vit_attention takes any).
[[nodiscard]] bool vit_attention_xmx_takes(int heads, int hd);
sycl::event vit_attention_xmx(sycl::queue &q, int seq, int heads, int hd, VitRows<const vit_bf16> qr, VitRows<const vit_bf16> kvr, vit_bf16 *o, int row0, int rows);

// Host time vit_linear / vit_attention spent building oneDNN primitives and compiling attention partitions, over the
// process's life and every queue (a new image size builds its own: generating kernels unless vit_linear_prepare did;
// a size seen before builds nothing). The tower reads it before and after an encode to say how much of that encode
// was building.
struct VitBuildTotals {
  double ms = 0;
  uint64_t builds = 0;
};
[[nodiscard]] VitBuildTotals vit_build_totals();

}  // namespace xenithium::kernels
