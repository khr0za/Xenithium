// Changed by khr0za.
#pragma once
// Pure-host tree metadata helpers & exact CPU reference for tree-aware NemoChonk GDP recurrence.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::arch::nemochonk {

inline constexpr int kMaxTreeVerifyRows = 16;

// Validate a preorder tree parent array (parent == nullptr => linear chain) and populate:
//   out_parent[r]: parent index (-1 for r=0, 0 <= out_parent[r] < r for r>0)
//   out_mask[r]:   bit j set iff node j (0 <= j <= r) is an ancestor of r (including self)
//   out_depth[r]:  root-to-node depth (0 for r=0, out_depth[parent[r]] + 1 for r>0)
// Returns max depth across 0..rows-1.
inline int build_tree_masks(const int *parent, int rows, int32_t *out_parent, uint32_t *out_mask, int *out_depth) {
  if (rows < 1 || rows > kMaxTreeVerifyRows)
    throw std::invalid_argument("NemoChonk tree verify: rows must be in 1..16");
  int max_d = 0;
  for (int r = 0; r < rows; ++r) {
    const int pr = parent ? parent[r] : (r - 1);
    if (r == 0) {
      if (pr != -1)
        throw std::invalid_argument("NemoChonk tree verify: parent[0] must be -1");
      out_parent[0] = -1;
      out_mask[0] = 1u;
      out_depth[0] = 0;
    } else {
      if (pr < 0 || pr >= r)
        throw std::invalid_argument("NemoChonk tree verify: parent[" + std::to_string(r) + "] out of preorder range");
      out_parent[r] = pr;
      out_mask[r] = out_mask[pr] | (1u << r);
      out_depth[r] = out_depth[pr] + 1;
      if (out_depth[r] > max_d)
        max_d = out_depth[r];
    }
  }
  for (int r = rows; r < kMaxTreeVerifyRows; ++r) {
    out_parent[r] = r - 1;
    out_mask[r] = (1u << (r + 1)) - 1u;
    out_depth[r] = r;
  }
  return max_d;
}

// In-place compaction map for accepted tree paths (0 = src[0] < src[1] < ... < src[n-1] < 16).
struct TreeCompactMap {
  int n = 0;
  int src[kMaxTreeVerifyRows]{};
};

// Pure-CPU exact reference of tree-aware GDP recurrence (matching k_gdp_verify_tape bit-for-bit).
inline void gdp_tree_step_ref(int lh, int key_dim, int val_dim, int updates, int rows, const int32_t *tree_parent,
                              const float *qkvg, const float *ab_in, int ab_stride, const float *conv_w,
                              const float *a_param, const float *dt_bias, const float *norm_w, float *history,
                              float *state, float *hist_tape, float *state_tape, float *out_res) {
  auto sig = [](float x) -> float { return 1.f / (1.f + std::exp(-x)); };
  const int q_w = lh * key_dim;
  const int v_w = lh * val_dim;
  const int ch = (1 + updates) * q_w + updates * v_w;
  const int stride_qkvg = ch + v_w;
  const int v_off = (1 + updates) * q_w;
  const size_t hist_sz = 3 * static_cast<size_t>(ch);
  const size_t state_sz = static_cast<size_t>(v_w) * static_cast<size_t>(key_dim);

  std::vector<float> cout(static_cast<size_t>(rows) * ch, 0.f);
  // 1. Tree-aware Conv1d + SiLU + hist_tape
  for (int i = 0; i < ch; ++i) {
    float h0 = history[i], h1 = history[ch + i], h2 = history[2 * ch + i];
    const float *cw = conv_w + static_cast<size_t>(i) * 4;
    for (int r = 0; r < rows; ++r) {
      if (tree_parent && r > 0) {
        const int pr = tree_parent[r];
        if (pr != r - 1) {
          const float *ph = hist_tape + static_cast<size_t>(pr) * hist_sz;
          h0 = ph[i];
          h1 = ph[ch + i];
          h2 = ph[2 * ch + i];
        }
      }
      const float cur = qkvg[static_cast<size_t>(r) * stride_qkvg + i];
      const float s = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
      cout[static_cast<size_t>(r) * ch + i] = s * sig(s);
      h0 = h1;
      h1 = h2;
      h2 = cur;
      float *ht = hist_tape + static_cast<size_t>(r) * hist_sz;
      ht[i] = h0;
      ht[ch + i] = h1;
      ht[2 * ch + i] = h2;
    }
    history[i] = h0;
    history[ch + i] = h1;
    history[2 * ch + i] = h2;
  }

  // 2. L2-norm on Q and K
  for (int r = 0; r < rows; ++r) {
    for (int seg = 0; seg < 1 + updates; ++seg) {
      for (int hh = 0; hh < lh; ++hh) {
        float *p = cout.data() + static_cast<size_t>(r) * ch + static_cast<size_t>(seg) * q_w +
                   static_cast<size_t>(hh) * key_dim;
        float ss = 0.f;
        for (int k = 0; k < key_dim; ++k) ss += p[k] * p[k];
        const float inv = 1.f / std::sqrt(ss + 1e-5f);
        for (int k = 0; k < key_dim; ++k) p[k] *= inv;
      }
    }
  }

  // 3. Decay & beta
  std::vector<float> decay(static_cast<size_t>(rows) * lh, 0.f);
  std::vector<float> beta(static_cast<size_t>(rows) * updates * lh, 0.f);
  for (int r = 0; r < rows; ++r) {
    for (int hh = 0; hh < lh; ++hh) {
      const float u = ab_in[static_cast<size_t>(r) * ab_stride + hh] + dt_bias[hh];
      const float sp = std::fmax(u, 0.f) + std::log1p(std::exp(-std::fabs(u)));
      decay[static_cast<size_t>(r) * lh + hh] = std::exp(a_param[hh] * sp);
      for (int upd = 0; upd < updates; ++upd)
        beta[(static_cast<size_t>(r) * updates + upd) * lh + hh] =
            sig(ab_in[static_cast<size_t>(r) * ab_stride + lh + upd * lh + hh]);
    }
  }

  // 4. Tree-aware recurrent state update + gated output
  std::vector<float> raw_res(static_cast<size_t>(rows) * v_w, 0.f);
  for (int col = 0; col < v_w; ++col) {
    const int h = col / val_dim;
    std::vector<float> acc(static_cast<size_t>(key_dim));
    for (int k = 0; k < key_dim; ++k) acc[k] = state[static_cast<size_t>(col) * key_dim + k];
    for (int r = 0; r < rows; ++r) {
      if (tree_parent && r > 0) {
        const int pr = tree_parent[r];
        if (pr != r - 1) {
          const float *ps = state_tape + static_cast<size_t>(pr) * state_sz + static_cast<size_t>(col) * key_dim;
          for (int k = 0; k < key_dim; ++k) acc[k] = ps[k];
        }
      }
      const float dec = decay[static_cast<size_t>(r) * lh + h];
      for (int k = 0; k < key_dim; ++k) acc[k] *= dec;
      const float *row_c = cout.data() + static_cast<size_t>(r) * ch;
      for (int u = 0; u < updates; ++u) {
        const float *kp = row_c + q_w + u * q_w + h * key_dim;
        float dot = 0.f;
        for (int k = 0; k < key_dim; ++k) dot += acc[k] * kp[k];
        const float delta = (row_c[v_off + u * v_w + col] - dot) * beta[(static_cast<size_t>(r) * updates + u) * lh + h];
        for (int k = 0; k < key_dim; ++k) acc[k] += delta * kp[k];
      }
      const float *qp = row_c + h * key_dim;
      float out = 0.f;
      for (int k = 0; k < key_dim; ++k) out += acc[k] * qp[k];
      const float gv = qkvg[static_cast<size_t>(r) * stride_qkvg + ch + col];
      raw_res[static_cast<size_t>(r) * v_w + col] = (out * 0.08838834764831845f) * (gv * sig(gv));
      float *st = state_tape + static_cast<size_t>(r) * state_sz + static_cast<size_t>(col) * key_dim;
      for (int k = 0; k < key_dim; ++k) st[k] = acc[k];
    }
    for (int k = 0; k < key_dim; ++k) state[static_cast<size_t>(col) * key_dim + k] = acc[k];
  }

  // 5. Per-head RMSNorm
  for (int r = 0; r < rows; ++r) {
    for (int hh = 0; hh < lh; ++hh) {
      float ss = 0.f;
      for (int j = 0; j < val_dim; ++j) {
        const float v = raw_res[static_cast<size_t>(r) * v_w + hh * val_dim + j];
        ss += v * v;
      }
      const float inv = 1.f / std::sqrt(ss / static_cast<float>(val_dim) + 1e-5f);
      for (int j = 0; j < val_dim; ++j) {
        const int idx = hh * val_dim + j;
        out_res[static_cast<size_t>(r) * v_w + idx] = raw_res[static_cast<size_t>(r) * v_w + idx] * inv * norm_w[idx];
      }
    }
  }
}

} // namespace xenithium::arch::nemochonk
