#include "attn_host.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

namespace {

void read_at(const std::string &path, uint64_t offset, size_t bytes, void *dst) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("deepseek4 host attention: cannot open " + path);
  auto *p = static_cast<uint8_t *>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
    if (n <= 0) {
      ::close(fd);
      throw std::runtime_error("deepseek4 host attention: short read of " + path);
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
}

void matvec(const float *w, int out_n, int in_n, const float *x, float *y) {
  for (int r = 0; r < out_n; ++r) {
    const float *wr = w + static_cast<size_t>(r) * in_n;
    double acc = 0.0;
    for (int c = 0; c < in_n; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
    y[r] = static_cast<float>(acc);
  }
}

void rms_norm(float *v, int n, const float *w, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
  const float s = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
  if (w) {
    for (int i = 0; i < n; ++i) v[i] = v[i] * s * w[i];
  } else {
    for (int i = 0; i < n; ++i) v[i] *= s;
  }
}

void apply_rope(float *v, int n_nope, const float *cos32, const float *sin32, bool inverse) {
  float *r = v + n_nope;
  for (int i = 0; i < k::kCsaRot / 2; ++i) {
    const float x0 = r[2 * i], x1 = r[2 * i + 1];
    const float c = cos32[i], s = inverse ? -sin32[i] : sin32[i];
    r[2 * i] = x0 * c - x1 * s;
    r[2 * i + 1] = x0 * s + x1 * c;
  }
}

void compress_overlap(const std::vector<float> &prev_kv, const std::vector<float> &prev_sc, bool has_prev,
                      const std::vector<float> &cur_kv, const std::vector<float> &cur_sc, int ratio, int dim,
                      const float *norm_w, float eps, const k::CsaRope &rope, int block_pos, std::vector<float> &out) {
  const int n_win = 2 * ratio;
  const size_t base = out.size();
  out.resize(base + static_cast<size_t>(dim));
  float *dst = out.data() + base;
  std::vector<float> vals(static_cast<size_t>(n_win)), sc(static_cast<size_t>(n_win));
  for (int d = 0; d < dim; ++d) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < ratio; ++j) {
      if (has_prev) {
        vals[static_cast<size_t>(j)] = prev_kv[static_cast<size_t>(j) * dim + d];
        sc[static_cast<size_t>(j)] = prev_sc[static_cast<size_t>(j) * dim + d];
      } else {
        vals[static_cast<size_t>(j)] = 0.0f;
        sc[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity();
      }
      mx = std::max(mx, sc[static_cast<size_t>(j)]);
    }
    for (int j = 0; j < ratio; ++j) {
      vals[static_cast<size_t>(ratio + j)] = cur_kv[static_cast<size_t>(j) * (2 * dim) + dim + d];
      sc[static_cast<size_t>(ratio + j)] = cur_sc[static_cast<size_t>(j) * (2 * dim) + dim + d];
      mx = std::max(mx, sc[static_cast<size_t>(ratio + j)]);
    }
    double denom = 0.0, num = 0.0;
    for (int j = 0; j < n_win; ++j) {
      const double w = std::isfinite(sc[static_cast<size_t>(j)]) ? std::exp(static_cast<double>(sc[static_cast<size_t>(j)] - mx)) : 0.0;
      denom += w;
      num += w * static_cast<double>(vals[static_cast<size_t>(j)]);
    }
    dst[d] = denom > 0.0 ? static_cast<float>(num / denom) : 0.0f;
  }
  rms_norm(dst, dim, norm_w, eps);
  float c32[32], s32[32];
  k::csa_rope_cs(rope, block_pos, c32, s32);
  apply_rope(dst, dim - k::kCsaRot, c32, s32, false);
}

void compress_hca(const std::vector<float> &open_kv, const std::vector<float> &open_sc, int ratio, int dim,
                  const float *norm_w, float eps, const k::CsaRope &rope, int block_pos, std::vector<float> &out) {
  const size_t base = out.size();
  out.resize(base + static_cast<size_t>(dim));
  float *dst = out.data() + base;
  for (int d = 0; d < dim; ++d) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < ratio; ++j) mx = std::max(mx, open_sc[static_cast<size_t>(j) * dim + d]);
    double denom = 0.0, num = 0.0;
    for (int j = 0; j < ratio; ++j) {
      const double w = std::exp(static_cast<double>(open_sc[static_cast<size_t>(j) * dim + d] - mx));
      denom += w;
      num += w * static_cast<double>(open_kv[static_cast<size_t>(j) * dim + d]);
    }
    dst[d] = static_cast<float>(num / denom);
  }
  rms_norm(dst, dim, norm_w, eps);
  float c32[32], s32[32];
  k::csa_rope_cs(rope, block_pos, c32, s32);
  apply_rope(dst, dim - k::kCsaRot, c32, s32, false);
}

}  // namespace

HostAttn::HostAttn(const model::Checkpoint &ck, const Config &cfg, int threads)
    : ck_(ck), cfg_(cfg), rope_plain_(cfg.rope_plain()), rope_comp_(cfg.rope_comp()), threads_(std::clamp(threads, 1, 64)) {
  buf_.resize(static_cast<size_t>(cfg.layers));
  w_.resize(static_cast<size_t>(cfg.layers));
  loaded_.assign(static_cast<size_t>(cfg.layers), false);
  reset();
}

void HostAttn::reset() {
  st_.assign(static_cast<size_t>(cfg_.layers), LayerState{});
  for (int l = 0; l < cfg_.layers; ++l) {
    LayerState &s = st_[static_cast<size_t>(l)];
    s.win.assign(static_cast<size_t>(cfg_.window) * cfg_.head_dim, 0.0f);
    const int r = cfg_.ratio_of(l);
    if (r == kCsaRatio) {
      s.open_kv.assign(static_cast<size_t>(r) * 2 * cfg_.head_dim, 0.0f);
      s.open_sc.assign(static_cast<size_t>(r) * 2 * cfg_.head_dim, 0.0f);
      s.prev_kv.assign(static_cast<size_t>(r) * cfg_.head_dim, 0.0f);
      s.prev_sc.assign(static_cast<size_t>(r) * cfg_.head_dim, 0.0f);
      s.iopen_kv.assign(static_cast<size_t>(r) * 2 * cfg_.idx_dim, 0.0f);
      s.iopen_sc.assign(static_cast<size_t>(r) * 2 * cfg_.idx_dim, 0.0f);
      s.iprev_kv.assign(static_cast<size_t>(r) * cfg_.idx_dim, 0.0f);
      s.iprev_sc.assign(static_cast<size_t>(r) * cfg_.idx_dim, 0.0f);
    } else if (r == kHcaRatio) {
      s.open_kv.assign(static_cast<size_t>(r) * cfg_.head_dim, 0.0f);
      s.open_sc.assign(static_cast<size_t>(r) * cfg_.head_dim, 0.0f);
    }
  }
}

const float *HostAttn::tensor(int layer, const std::string &rest, size_t numel) {
  const std::string name = block_name(layer, rest);
  const model::TensorInfo &t = ck_.at(name);
  if (static_cast<size_t>(t.numel()) != numel || (t.dtype != model::DType::bf16 && t.dtype != model::DType::f32))
    throw std::runtime_error("deepseek4 host attention: " + name + " is not BF16 or F32 of " + std::to_string(numel) + " values");
  auto &v = buf_[static_cast<size_t>(layer)].emplace_back(numel);
  const std::string &path = ck_.shards().at(t.shard).path;
  if (t.dtype == model::DType::f32) {
    read_at(path, t.offset, numel * 4, v.data());
  } else {
    const size_t per = (numel + static_cast<size_t>(threads_) - 1) / static_cast<size_t>(threads_);
    std::vector<std::thread> th;
    std::vector<std::exception_ptr> err(static_cast<size_t>(threads_));
    for (int i = 0; i < threads_; ++i) {
      const size_t a = std::min(numel, per * static_cast<size_t>(i)), b = std::min(numel, a + per);
      if (a == b) break;
      th.emplace_back([&, i, a, b] {
        try {
          std::vector<uint16_t> raw(b - a);
          read_at(path, t.offset + a * 2, (b - a) * 2, raw.data());
          for (size_t j = 0; j < b - a; ++j) {
            const uint32_t u = static_cast<uint32_t>(raw[j]) << 16;
            std::memcpy(&v[a + j], &u, 4);
          }
        } catch (...) {
          err[static_cast<size_t>(i)] = std::current_exception();
        }
      });
    }
    for (auto &x : th) x.join();
    for (auto &e : err)
      if (e) std::rethrow_exception(e);
  }
  bytes_ += numel * 4;
  return v.data();
}

void HostAttn::load_layer(int l) {
  const auto t0 = std::chrono::steady_clock::now();
  const size_t H = static_cast<size_t>(cfg_.hidden), D = static_cast<size_t>(cfg_.head_dim), R = static_cast<size_t>(cfg_.q_rank);
  const size_t QW = static_cast<size_t>(cfg_.q_width()), OW = static_cast<size_t>(cfg_.o_width());
  const size_t IH = static_cast<size_t>(cfg_.idx_heads), ID = static_cast<size_t>(cfg_.idx_dim);
  LayerW &w = w_[static_cast<size_t>(l)];
  w.q_a = tensor(l, "attn_q_a.weight", R * H);
  w.q_norm = tensor(l, "attn_q_a_norm.weight", R);
  w.q_b = tensor(l, "attn_q_b.weight", QW * R);
  w.kv = tensor(l, "attn_kv.weight", D * H);
  w.kv_norm = tensor(l, "attn_kv_a_norm.weight", D);
  w.sinks = tensor(l, "attn_sinks.weight", static_cast<size_t>(cfg_.heads));
  w.o_a = tensor(l, "attn_output_a.weight", OW * k::kCsaHeadGroup * D);
  w.o_b = tensor(l, "attn_output_b.weight", H * OW);
  const int ratio = cfg_.ratio_of(l);
  if (ratio != 0) {
    const size_t coff = ratio == kCsaRatio ? 2 : 1;
    w.c_kv = tensor(l, "attn_compressor_kv.weight", coff * D * H);
    w.c_gate = tensor(l, "attn_compressor_gate.weight", coff * D * H);
    w.c_ape = tensor(l, "attn_compressor_ape.weight", static_cast<size_t>(ratio) * coff * D);
    w.c_norm = tensor(l, "attn_compressor_norm.weight", D);
    if (ratio == kCsaRatio) {
      w.iq_b = tensor(l, "indexer.attn_q_b.weight", IH * ID * R);
      w.iproj = tensor(l, "indexer.proj.weight", IH * H);
      w.ic_kv = tensor(l, "indexer_compressor_kv.weight", 2 * ID * H);
      w.ic_gate = tensor(l, "indexer_compressor_gate.weight", 2 * ID * H);
      w.ic_ape = tensor(l, "indexer_compressor_ape.weight", static_cast<size_t>(ratio) * 2 * ID);
      w.ic_norm = tensor(l, "indexer_compressor_norm.weight", ID);
    }
  }
  loaded_[static_cast<size_t>(l)] = true;
  load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void HostAttn::step(int layer, const float *x, float *out) {
  if (layer < 0 || layer >= cfg_.layers) throw std::invalid_argument("deepseek4 host attention: layer");
  if (!loaded_[static_cast<size_t>(layer)]) load_layer(layer);
  const LayerW &w = w_[static_cast<size_t>(layer)];
  LayerState &st = st_[static_cast<size_t>(layer)];
  const int H = cfg_.hidden, D = cfg_.head_dim, R = cfg_.q_rank, NH = cfg_.heads;
  const int n_nope = D - k::kCsaRot;
  const int pos = st.n;
  const int ratio = cfg_.ratio_of(layer);
  const float eps = static_cast<float>(cfg_.rms_eps);
  const k::CsaRope &rope = ratio == 0 ? rope_plain_ : rope_comp_;
  float c32[32], s32[32];
  k::csa_rope_cs(rope, pos, c32, s32);

  // 1. Q and KV projections + DeepSeek-V4 per-head Q RMSNorm + RoPE
  std::vector<float> qr(static_cast<size_t>(R));
  matvec(w.q_a, R, H, x, qr.data());
  rms_norm(qr.data(), R, w.q_norm, eps);

  std::vector<float> q(static_cast<size_t>(NH) * D);
  matvec(w.q_b, NH * D, R, qr.data(), q.data());
  for (int h = 0; h < NH; ++h) {
    float *qh = q.data() + static_cast<size_t>(h) * D;
    rms_norm(qh, D, nullptr, eps);  // DeepSeek-V4-0731 unweighted per-head Q RMSNorm
    apply_rope(qh, n_nope, c32, s32, false);
  }

  float *win_row = st.win.data() + static_cast<size_t>(pos % cfg_.window) * D;
  matvec(w.kv, D, H, x, win_row);
  rms_norm(win_row, D, w.kv_norm, eps);
  apply_rope(win_row, n_nope, c32, s32, false);

  // 2. Compressors (CSA ratio 4 or HCA ratio 128)
  if (ratio == kCsaRatio) {
    const int off_in_blk = pos % kCsaRatio;
    const int dim2 = 2 * D;
    float *ckv = st.open_kv.data() + static_cast<size_t>(off_in_blk) * dim2;
    float *csc = st.open_sc.data() + static_cast<size_t>(off_in_blk) * dim2;
    matvec(w.c_kv, dim2, H, x, ckv);
    matvec(w.c_gate, dim2, H, x, csc);
    const float *ape = w.c_ape + static_cast<size_t>(off_in_blk) * dim2;
    for (int i = 0; i < dim2; ++i) csc[i] += ape[i];

    const int idim = cfg_.idx_dim, idim2 = 2 * idim;
    float *ikv = st.iopen_kv.data() + static_cast<size_t>(off_in_blk) * idim2;
    float *isc = st.iopen_sc.data() + static_cast<size_t>(off_in_blk) * idim2;
    matvec(w.ic_kv, idim2, H, x, ikv);
    matvec(w.ic_gate, idim2, H, x, isc);
    const float *iape = w.ic_ape + static_cast<size_t>(off_in_blk) * idim2;
    for (int i = 0; i < idim2; ++i) isc[i] += iape[i];

    if (off_in_blk == kCsaRatio - 1) {
      const int block_pos = pos - (kCsaRatio - 1);
      compress_overlap(st.prev_kv, st.prev_sc, st.has_prev, st.open_kv, st.open_sc, kCsaRatio, D, w.c_norm, eps, rope_comp_, block_pos, st.comp_kv);
      compress_overlap(st.iprev_kv, st.iprev_sc, st.has_prev, st.iopen_kv, st.iopen_sc, kCsaRatio, idim, w.ic_norm, eps, rope_comp_, block_pos, st.comp_ik);
      for (int j = 0; j < kCsaRatio; ++j) {
        std::memcpy(st.prev_kv.data() + static_cast<size_t>(j) * D, st.open_kv.data() + static_cast<size_t>(j) * dim2, static_cast<size_t>(D) * 4);
        std::memcpy(st.prev_sc.data() + static_cast<size_t>(j) * D, st.open_sc.data() + static_cast<size_t>(j) * dim2, static_cast<size_t>(D) * 4);
        std::memcpy(st.iprev_kv.data() + static_cast<size_t>(j) * idim, st.iopen_kv.data() + static_cast<size_t>(j) * idim2, static_cast<size_t>(idim) * 4);
        std::memcpy(st.iprev_sc.data() + static_cast<size_t>(j) * idim, st.iopen_sc.data() + static_cast<size_t>(j) * idim2, static_cast<size_t>(idim) * 4);
      }
      st.has_prev = true;
    }
  } else if (ratio == kHcaRatio) {
    const int off_in_blk = pos % kHcaRatio;
    float *ckv = st.open_kv.data() + static_cast<size_t>(off_in_blk) * D;
    float *csc = st.open_sc.data() + static_cast<size_t>(off_in_blk) * D;
    matvec(w.c_kv, D, H, x, ckv);
    matvec(w.c_gate, D, H, x, csc);
    const float *ape = w.c_ape + static_cast<size_t>(off_in_blk) * D;
    for (int i = 0; i < D; ++i) csc[i] += ape[i];
    if (off_in_blk == kHcaRatio - 1) {
      compress_hca(st.open_kv, st.open_sc, kHcaRatio, D, w.c_norm, eps, rope_comp_, pos - (kHcaRatio - 1), st.comp_kv);
    }
  }

  // 3. Collect attended key rows: raw SWA window + (top-512 CSA rows OR all HCA rows)
  std::vector<const float *> keys;
  const int win_start = std::max(0, pos - cfg_.window + 1);
  keys.reserve(static_cast<size_t>(pos - win_start + 1 + cfg_.idx_topk));
  for (int p = win_start; p <= pos; ++p) keys.push_back(st.win.data() + static_cast<size_t>(p % cfg_.window) * D);

  const int n_comp = static_cast<int>(st.comp_kv.size() / static_cast<size_t>(D));
  if (ratio == kCsaRatio && n_comp > 0) {
    if (n_comp <= cfg_.idx_topk) {
      for (int j = 0; j < n_comp; ++j) keys.push_back(st.comp_kv.data() + static_cast<size_t>(j) * D);
    } else {
      const int IH = cfg_.idx_heads, ID = cfg_.idx_dim;
      std::vector<float> iq(static_cast<size_t>(IH) * ID), iw(static_cast<size_t>(IH));
      matvec(w.iq_b, IH * ID, R, qr.data(), iq.data());
      for (int h = 0; h < IH; ++h) apply_rope(iq.data() + static_cast<size_t>(h) * ID, ID - k::kCsaRot, c32, s32, false);
      matvec(w.iproj, IH, H, x, iw.data());
      const float iw_scale = 1.0f / std::sqrt(static_cast<float>(IH * ID));
      for (float &v : iw) v *= iw_scale;
      std::vector<float> scores(static_cast<size_t>(n_comp), 0.0f);
      for (int j = 0; j < n_comp; ++j) {
        const float *ik = st.comp_ik.data() + static_cast<size_t>(j) * ID;
        double total = 0.0;
        for (int h = 0; h < IH; ++h) {
          const float *iqh = iq.data() + static_cast<size_t>(h) * ID;
          double dot = 0.0;
          for (int d = 0; d < ID; ++d) dot += static_cast<double>(iqh[d]) * static_cast<double>(ik[d]);
          if (dot > 0.0) total += dot * static_cast<double>(iw[static_cast<size_t>(h)]);
        }
        scores[static_cast<size_t>(j)] = static_cast<float>(total);
      }
      const std::vector<int> sel = k::csa_ref_topk(scores.data(), n_comp, cfg_.idx_topk);
      for (const int idx : sel) keys.push_back(st.comp_kv.data() + static_cast<size_t>(idx) * D);
    }
  } else if (ratio == kHcaRatio && n_comp > 0) {
    for (int j = 0; j < n_comp; ++j) keys.push_back(st.comp_kv.data() + static_cast<size_t>(j) * D);
  }

  // 4. Multi-head attention (K == V) with learned sinks + inverse RoPE
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> attn_out(static_cast<size_t>(NH) * D, 0.0f);
  std::vector<float> logits(keys.size());
  for (int h = 0; h < NH; ++h) {
    const float *qh = q.data() + static_cast<size_t>(h) * D;
    float mx = w.sinks[h];
    for (size_t j = 0; j < keys.size(); ++j) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(keys[j][d]);
      logits[j] = static_cast<float>(dot) * kq_scale;
      mx = std::max(mx, logits[j]);
    }
    double denom = std::exp(static_cast<double>(w.sinks[h] - mx));
    std::vector<double> acc(static_cast<size_t>(D), 0.0);
    for (size_t j = 0; j < keys.size(); ++j) {
      const double p = std::exp(static_cast<double>(logits[j] - mx));
      denom += p;
      for (int d = 0; d < D; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(keys[j][d]);
    }
    float *oh = attn_out.data() + static_cast<size_t>(h) * D;
    for (int d = 0; d < D; ++d) oh[d] = static_cast<float>(acc[static_cast<size_t>(d)] / denom);
    apply_rope(oh, n_nope, c32, s32, true);
  }

  // 5. Grouped output projection wo_a -> wo_b
  const int G = cfg_.o_groups, o_rank = cfg_.o_rank, g_dim = k::kCsaHeadGroup * D;
  std::vector<float> oa(static_cast<size_t>(G) * o_rank);
  for (int g = 0; g < G; ++g) {
    const float *wg = w.o_a + static_cast<size_t>(g) * o_rank * g_dim;
    matvec(wg, o_rank, g_dim, attn_out.data() + static_cast<size_t>(g) * g_dim, oa.data() + static_cast<size_t>(g) * o_rank);
  }
  matvec(w.o_b, H, G * o_rank, oa.data(), out);
  st.n = pos + 1;
}

}  // namespace xenithium::arch::deepseek4
