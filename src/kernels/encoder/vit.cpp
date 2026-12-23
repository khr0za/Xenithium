// Changed by khr0za.
// Xenithium · the vision encoder's own kernels (xenithium/kernels/encoder/vit.hpp): position-grid sampling, the
// 2-D rope and the layer norm. Compiled -fp-model=precise (src/kernels/CMakeLists.txt): the rounding points of the
// header hold on the card.
#include <sycl/ext/intel/math.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

#include "xenithium/kernels/encoder/vit.hpp"

namespace xenithium::kernels {

namespace {
class VitPosAddK;
class VitPixelsK;
template <class W>
class VitEmbedAddK;
template <int Lanes>
class VitKeyCentreK;
template <int Lanes>
class VitRopeFp32K;
template <int Lanes>
class VitRopeK;
template <class X, class Y>
class VitLnK;
template <int Chunks, class X, class Y>
class VitLnBlocksK;

// bf16 <-> fp32 as a bfloat16 converts: fp32 holds the bf16 bits in its high half; back rounds to nearest even
inline float bf16_to_f32(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f32_to_bf16(float f) { return sycl::bit_cast<uint16_t>(vit_bf16(f)); }

// The words a block message moves for a bf16 or an fp32 row, and their values.
template <class T>
using Word = std::conditional_t<std::is_same_v<T, vit_bf16>, uint16_t, float>;
inline float word_value(uint16_t w) { return bf16_to_f32(w); }
inline float word_value(float w) { return w; }
template <class T>
inline Word<T> word_of(float f) {
  if constexpr (std::is_same_v<T, vit_bf16>) return f32_to_bf16(f);
  else return f;
}

[[nodiscard]] bool aligned_to(const void *p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// The rope over items of `Lanes` consecutive angles of one head (one load / store of Lanes bf16 per half head). An
// item reads its words before it writes them, so q_out / kv_out may be views of the qkv rows; move_v false: kv_out's v
// half already is the qkv rows' v (in place), nothing to copy.
template <int Lanes>
sycl::event rope_items(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, VitRows<const vit_bf16> qkv, VitRows<vit_bf16> q_out,
                       VitRows<vit_bf16> kv_out, bool move_v) {
  using Words = sycl::vec<uint16_t, Lanes>;
  using Floats = sycl::vec<float, Lanes>;
  const int half = hd / 2;
  const auto *in_words = reinterpret_cast<const uint16_t *>(qkv.data);
  auto *q_words = reinterpret_cast<uint16_t *>(q_out.data), *kv_words = reinterpret_cast<uint16_t *>(kv_out.data);
  const int in_row = qkv.row_words, q_row = q_out.row_words, kv_row_words = kv_out.row_words;
  const sycl::range<3> items(static_cast<size_t>(n), static_cast<size_t>(2 * heads), static_cast<size_t>(half / Lanes));
  return q.parallel_for<VitRopeK<Lanes>>(items, [=](sycl::id<3> id) {
    const size_t p = id[0], h = id[1], i = id[2] * Lanes, H = static_cast<size_t>(heads), D = static_cast<size_t>(hd), hf = static_cast<size_t>(half);
    // h: the q heads, then the k heads (consecutive in [3][heads][hd])
    const uint16_t *in = in_words + p * static_cast<size_t>(in_row);
    uint16_t *kv_row = kv_words + p * static_cast<size_t>(kv_row_words);
    uint16_t *out = h < H ? q_words + p * static_cast<size_t>(q_row) + h * D : kv_row + (h - H) * D;
    const Words x1 = *reinterpret_cast<const Words *>(in + h * D + i), x2 = *reinterpret_cast<const Words *>(in + h * D + i + hf);
    const Floats c = *reinterpret_cast<const Floats *>(cs + p * hf + i), s = *reinterpret_cast<const Floats *>(sn + p * hf + i);
    Words y1, y2;
#pragma unroll
    for (int l = 0; l < Lanes; ++l) {
      const float a = bf16_to_f32(x1[l]), b = bf16_to_f32(x2[l]);
      y1[l] = f32_to_bf16(sycl::fma(a, c[l], -(b * s[l])));
      y2[l] = f32_to_bf16(sycl::fma(b, c[l], a * s[l]));
    }
    *reinterpret_cast<Words *>(out + i) = y1;
    *reinterpret_cast<Words *>(out + i + hf) = y2;
    if (move_v) {  // a share of v: q head h's items copy the first half of v head h, k head h's the second half of v head
                   // h - H (from [2][j] of the qkv row to [1][j] of the kv row)
      const size_t v_head = h < H ? h : h - H, v_at = (h < H ? 0 : hf) + i;
      *reinterpret_cast<Words *>(kv_row + (H + v_head) * D + v_at) = *reinterpret_cast<const Words *>(in + (2 * H + v_head) * D + v_at);
    }
  });
}

// The rope from fp32 rows: items of `Lanes` angles of one q or k head, or 2 x Lanes values of one v head.
template <int Lanes>
sycl::event rope_fp32_items(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, const float *centre,
                            VitRows<vit_bf16> q_out, VitRows<vit_bf16> kv_out) {
  using Words = sycl::vec<uint16_t, Lanes>;
  using Floats = sycl::vec<float, Lanes>;
  auto *q_words = reinterpret_cast<uint16_t *>(q_out.data), *kv_words = reinterpret_cast<uint16_t *>(kv_out.data);
  const int q_row = q_out.row_words, kv_row = kv_out.row_words;
  const sycl::range<3> items(static_cast<size_t>(n), static_cast<size_t>(3 * heads), static_cast<size_t>(hd / 2 / Lanes));
  return q.parallel_for<VitRopeFp32K<Lanes>>(items, [=](sycl::id<3> id) {
    const size_t p = id[0], h = id[1], i = id[2] * Lanes, H = static_cast<size_t>(heads), D = static_cast<size_t>(hd), hf = D / 2;
    const float *in = qkv + p * static_cast<size_t>(row_words) + h * D + i;
    uint16_t *out = (h < H ? q_words + p * static_cast<size_t>(q_row) + h * D : kv_words + p * static_cast<size_t>(kv_row) + (h - H) * D) + i;
    const Floats x1 = *reinterpret_cast<const Floats *>(in), x2 = *reinterpret_cast<const Floats *>(in + hf);
    Words y1, y2;
    if (h < 2 * H) {
      const Floats c = *reinterpret_cast<const Floats *>(cs + p * hf + i), s = *reinterpret_cast<const Floats *>(sn + p * hf + i);
      Floats o1(0.f), o2(0.f);
      if (centre && h >= H) {
        const float *at = centre + (h - H) * D + i;
        o1 = *reinterpret_cast<const Floats *>(at), o2 = *reinterpret_cast<const Floats *>(at + hf);
      }
#pragma unroll
      for (int l = 0; l < Lanes; ++l) {
        y1[l] = f32_to_bf16(sycl::fma(x1[l], c[l], -(x2[l] * s[l])) - o1[l]);
        y2[l] = f32_to_bf16(sycl::fma(x2[l], c[l], x1[l] * s[l]) - o2[l]);
      }
    } else {
#pragma unroll
      for (int l = 0; l < Lanes; ++l) y1[l] = f32_to_bf16(x1[l]), y2[l] = f32_to_bf16(x2[l]);
    }
    *reinterpret_cast<Words *>(out) = y1;
    *reinterpret_cast<Words *>(out + hf) = y2;
  });
}

// Rows the key centre is the mean of: more rows move it less than the keys' own spread.
constexpr int kCentreRows = 128;
template <int Lanes>
sycl::event key_centre_items(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, float *centre) {
  using Floats = sycl::vec<float, Lanes>;
  const int rows = sycl::min(n, kCentreRows);
  return q.parallel_for<VitKeyCentreK<Lanes>>(sycl::range<2>(static_cast<size_t>(heads), static_cast<size_t>(hd / 2 / Lanes)), [=](sycl::id<2> id) {
    const size_t h = id[0], i = id[1] * Lanes, D = static_cast<size_t>(hd), hf = D / 2;
    Floats s1(0.f), s2(0.f);
    for (int r = 0; r < rows; ++r) {
      const size_t p = static_cast<size_t>(r) * static_cast<size_t>(n) / static_cast<size_t>(rows);
      const float *in = qkv + p * static_cast<size_t>(row_words) + (static_cast<size_t>(heads) + h) * D + i;
      const Floats x1 = *reinterpret_cast<const Floats *>(in), x2 = *reinterpret_cast<const Floats *>(in + hf);
      const Floats c = *reinterpret_cast<const Floats *>(cs + p * hf + i), s = *reinterpret_cast<const Floats *>(sn + p * hf + i);
      s1 += x1 * c - x2 * s, s2 += x2 * c + x1 * s;
    }
    *reinterpret_cast<Floats *>(centre + h * D + i) = s1 / static_cast<float>(rows);
    *reinterpret_cast<Floats *>(centre + h * D + i + hf) = s2 / static_cast<float>(rows);
  });
}

template <class W>
sycl::event embed_add(sycl::queue &q, int n, int hidden, float scale, const float *shift, const vit_bf16 *table, const int32_t *idx, const W *w, float *x) {
  return q.parallel_for<VitEmbedAddK<W>>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const size_t p = id[0], h = id[1];
    float s = 0.f;
    for (int k = 0; k < 4; ++k) s += static_cast<float>(table[static_cast<size_t>(idx[p * 4 + k]) * hidden + h]) * static_cast<float>(w[p * 4 + k]);
    float &o = x[p * hidden + h];
    o = sycl::fma(o, scale, shift[h]) + s;
  });
}

// Angles per rope item where the rows allow 8-byte loads (the tower's head_dim 72: 36 angles a head). Measured on a
// B70, one-word items moved ~235 GB/s.
constexpr int kRopeWideLanes = 4;

// The layer norm's arithmetic (the host reference, vit_ref.cpp): a row's kLnLanes lanes each sum the columns
// c = lane + kLnLanes j in order, then the lanes' partials are summed in lane order, for the mean and then the
// variance. Both forms below keep it, so their bits are the same.
constexpr int kLnLanes = 16;
// Words of each lane one sub-group block message moves: 8 x 16 lanes = 128 columns, lane l holding the columns
// l + 16 i (the striped placement is the lanes' own column order).
constexpr int kLnChunkWords = 8;
constexpr int kLnChunkColumns = kLnChunkWords * kLnLanes;
// A block store's address alignment (bytes); the loads need less.
constexpr size_t kLnBlockAlign = 16;

// The partials of every lane, lane 0's first: the host reference's sum of the lanes' partials.
inline float lanes_sum(sycl::sub_group sg, float partial) {
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < kLnLanes; ++k) sum += sycl::select_from_group(sg, partial, k);
  return sum;
}

// Any width: per lane one-value loads and stores, three passes over the row. Message-bound: each lane's 432
// messages at width 1,152, not the bytes, set the time (28 us a call up to ~1,900 rows on a B70, with the partials
// summed through SLM).
template <class X, class Y>
sycl::event layer_norm_any(sycl::queue &q, int m, int n, const X *x, const float *gamma, const float *beta, float eps, Y *y) {
  return q.parallel_for<VitLnK<X, Y>>(sycl::nd_range<1>(static_cast<size_t>(m) * kLnLanes, kLnLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLnLanes)]] {
    const size_t r = it.get_group(0);
    const int l = static_cast<int>(it.get_local_id(0));
    const sycl::sub_group sg = it.get_sub_group();
    const X *xr = x + r * n;
    float s = 0.f;
    for (int c = l; c < n; c += kLnLanes) s += static_cast<float>(xr[c]);
    namespace imf = sycl::ext::intel::math;  // IEEE division / sqrt (the plain operators are approximate on the card)
    const float mean = imf::fdiv_rn(lanes_sum(sg, s), static_cast<float>(n));
    s = 0.f;
    for (int c = l; c < n; c += kLnLanes) {
      const float d = static_cast<float>(xr[c]) - mean;
      s += d * d;
    }
    const float rstd = imf::fdiv_rn(1.f, imf::fsqrt_rn(imf::fdiv_rn(lanes_sum(sg, s), static_cast<float>(n)) + eps));
    for (int c = l; c < n; c += kLnLanes) y[r * n + c] = Y(sycl::fma((static_cast<float>(xr[c]) - mean) * rstd, gamma[c], beta[c]));
  });
}

// A width of Chunks x kLnChunkColumns: the row read once into registers, and the row, gamma, beta and the output
// moved by sub-group block messages (Chunks each); 2.5x the any-width form's rate on a B70 (11 us a call to ~1,900
// rows, 127 us at 12,288). x, y, gamma and beta kLnBlockAlign-aligned.
template <int Chunks, class X, class Y>
sycl::event layer_norm_blocks(sycl::queue &q, int m, const X *x, const float *gamma, const float *beta, float eps, Y *y) {
  constexpr int n = Chunks * kLnChunkColumns, per_lane = Chunks * kLnChunkWords;
  return q.parallel_for<VitLnBlocksK<Chunks, X, Y>>(sycl::nd_range<1>(static_cast<size_t>(m) * kLnLanes, kLnLanes), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kLnLanes)]] {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr auto striped = sx::properties{sx::data_placement_striped, sx::full_group};
    const auto global = [](auto *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p); };
    const sycl::sub_group sg = it.get_sub_group();
    const size_t r = it.get_group(0);
    const auto *xr = reinterpret_cast<const Word<X> *>(x) + r * n;
    float v[per_lane];  // v[j]: column lane + kLnLanes j
#pragma unroll
    for (int k = 0; k < Chunks; ++k) {
      Word<X> w[kLnChunkWords];
      sx::group_load(sg, global(xr + k * kLnChunkColumns), sycl::span<Word<X>, kLnChunkWords>(w), striped);
#pragma unroll
      for (int i = 0; i < kLnChunkWords; ++i) v[k * kLnChunkWords + i] = word_value(w[i]);
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < per_lane; ++j) s += v[j];
    namespace imf = sycl::ext::intel::math;
    const float mean = imf::fdiv_rn(lanes_sum(sg, s), static_cast<float>(n));
    s = 0.f;
#pragma unroll
    for (int j = 0; j < per_lane; ++j) {
      const float d = v[j] - mean;
      s += d * d;
    }
    const float rstd = imf::fdiv_rn(1.f, imf::fsqrt_rn(imf::fdiv_rn(lanes_sum(sg, s), static_cast<float>(n)) + eps));
    auto *yr = reinterpret_cast<Word<Y> *>(y) + r * n;
#pragma unroll
    for (int k = 0; k < Chunks; ++k) {
      float g[kLnChunkWords], b[kLnChunkWords];
      sx::group_load(sg, global(gamma + k * kLnChunkColumns), sycl::span<float, kLnChunkWords>(g), striped);
      sx::group_load(sg, global(beta + k * kLnChunkColumns), sycl::span<float, kLnChunkWords>(b), striped);
      Word<Y> o[kLnChunkWords];
#pragma unroll
      for (int i = 0; i < kLnChunkWords; ++i) o[i] = word_of<Y>(sycl::fma((v[k * kLnChunkWords + i] - mean) * rstd, g[i], b[i]));
      sx::group_store(sg, sycl::span<const Word<Y>, kLnChunkWords>(o), global(yr + k * kLnChunkColumns), striped);
    }
  });
}

// The width with a block-message instance: the hidden size of every vision tower the archs here load (1,152).
constexpr int kLnBlocksTower = 9;  // chunks of kLnChunkColumns

template <class X, class Y>
sycl::event layer_norm(sycl::queue &q, int m, int n, const X *x, const float *gamma, const float *beta, float eps, Y *y) {
  const bool aligned = aligned_to(x, kLnBlockAlign) && aligned_to(y, kLnBlockAlign) && aligned_to(gamma, kLnBlockAlign) && aligned_to(beta, kLnBlockAlign);
  if (aligned && n == kLnBlocksTower * kLnChunkColumns) return layer_norm_blocks<kLnBlocksTower>(q, m, x, gamma, beta, eps, y);
  return layer_norm_any(q, m, n, x, gamma, beta, eps, y);
}
}  // namespace

sycl::event vit_pos_add(sycl::queue &q, int n, int hidden, const vit_bf16 *table, const int32_t *idx, const vit_bf16 *w, vit_bf16 *x) {
  return q.parallel_for<VitPosAddK>(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const size_t p = id[0], h = id[1];
    float s = 0.f;
    for (int k = 0; k < 4; ++k) {
      const float e = static_cast<float>(vit_bf16(static_cast<float>(table[static_cast<size_t>(idx[p * 4 + k]) * hidden + h]) * static_cast<float>(w[p * 4 + k])));
      s = k == 0 ? e : s + e;
    }
    vit_bf16 &o = x[p * hidden + h];
    o = vit_bf16(static_cast<float>(o) + static_cast<float>(vit_bf16(s)));
  });
}

sycl::event vit_pixels(sycl::queue &q, size_t count, vit_bf16 *patches) {
  return q.parallel_for<VitPixelsK>(sycl::range<1>(count), [=](sycl::id<1> i) {
    patches[i] = vit_bf16(sycl::rint(static_cast<float>(patches[i]) * 127.5f + 127.5f));  // off by a quarter at most before rint
  });
}

sycl::event vit_embed_add(sycl::queue &q, int n, int hidden, float scale, const float *shift, const vit_bf16 *table, const int32_t *idx, const vit_bf16 *w, float *x) {
  return embed_add(q, n, hidden, scale, shift, table, idx, w, x);
}
sycl::event vit_embed_add(sycl::queue &q, int n, int hidden, float scale, const float *shift, const vit_bf16 *table, const int32_t *idx, const float *w, float *x) {
  return embed_add(q, n, hidden, scale, shift, table, idx, w, x);
}

sycl::event vit_key_centre(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, float *centre) {
  if ((hd / 2) % kRopeWideLanes == 0) return key_centre_items<kRopeWideLanes>(q, n, heads, hd, cs, sn, qkv, row_words, centre);
  return key_centre_items<1>(q, n, heads, hd, cs, sn, qkv, row_words, centre);
}

sycl::event vit_rope(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, const float *qkv, int row_words, const float *centre,
                     VitRows<vit_bf16> q_out, VitRows<vit_bf16> kv_out) {
  if ((hd / 2) % kRopeWideLanes == 0) return rope_fp32_items<kRopeWideLanes>(q, n, heads, hd, cs, sn, qkv, row_words, centre, q_out, kv_out);
  return rope_fp32_items<1>(q, n, heads, hd, cs, sn, qkv, row_words, centre, q_out, kv_out);
}

sycl::event vit_rope(sycl::queue &q, int n, int heads, int hd, const float *cs, const float *sn, VitRows<const vit_bf16> qkv, VitRows<vit_bf16> q_out,
                     VitRows<vit_bf16> kv_out) {
  constexpr size_t kWords = kRopeWideLanes * sizeof(uint16_t), kFloats = kRopeWideLanes * sizeof(float);
  const bool wide = (hd / 2) % kRopeWideLanes == 0 && qkv.row_words % kRopeWideLanes == 0 && q_out.row_words % kRopeWideLanes == 0 &&
                    kv_out.row_words % kRopeWideLanes == 0 && aligned_to(qkv.data, kWords) && aligned_to(q_out.data, kWords) && aligned_to(kv_out.data, kWords) &&
                    aligned_to(cs, kFloats) && aligned_to(sn, kFloats);
  const bool move_v = kv_out.data != qkv.data + static_cast<size_t>(heads) * hd || kv_out.row_words != qkv.row_words;
  if (wide) return rope_items<kRopeWideLanes>(q, n, heads, hd, cs, sn, qkv, q_out, kv_out, move_v);
  return rope_items<1>(q, n, heads, hd, cs, sn, qkv, q_out, kv_out, move_v);
}

sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const vit_bf16 *x, const float *gamma, const float *beta, float eps, vit_bf16 *y) {
  return layer_norm(q, m, n, x, gamma, beta, eps, y);
}
sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const float *x, const float *gamma, const float *beta, float eps, vit_bf16 *y) {
  return layer_norm(q, m, n, x, gamma, beta, eps, y);
}
sycl::event vit_layer_norm(sycl::queue &q, int m, int n, const float *x, const float *gamma, const float *beta, float eps, float *y) {
  return layer_norm(q, m, n, x, gamma, beta, eps, y);
}

}  // namespace xenithium::kernels
