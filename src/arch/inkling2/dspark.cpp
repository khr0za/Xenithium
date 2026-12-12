// Xenithium · Inkling 2 Mini's DSpark drafter on the host (src/arch/inkling2/dspark.hpp).
#include "arch/inkling2/dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::inkling2 {

namespace {

void learned_rms(const float *x, const float *w, float *out) {
  float ss = 0.f;
  for (int c = 0; c < ds::kWidth; ++c) ss += x[c] * x[c];
  const float inv = 1.f / std::sqrt(ss / static_cast<float>(ds::kWidth) + ds::kEps);
  for (int c = 0; c < ds::kWidth; ++c) out[c] = x[c] * inv * w[c];
}

void store_f16(const float *x, int n, uint16_t *out) {
  for (int i = 0; i < n; ++i) out[i] = ds::f32_to_f16(x[i]);
}

DsparkTensorView f32_view(const std::vector<float> &v, int64_t rows, int64_t cols) {
  return {v.data(), ds::DType::F32, rows, cols};
}

}  // namespace

bool DsparkHostDrafter::init(const DsparkWeightsDesc &w, const DsparkConfig &cfg, std::string &err) {
  if (w.rnn_w.rows != ds::kRnn || w.rnn_w.cols != ds::kRnnIn || w.w1.cols != ds::kRank || w.head.cols != ds::kWidth ||
      w.head.rows < cfg.n_vocab || w.out_w.rows != ds::kWidth || w.out_w.cols != ds::kRank || cfg.context <= 0) {
    err = "dspark: the weights do not match the Inkling 2 Mini drafter geometry";
    return false;
  }
  w_ = w;
  cfg_ = cfg;
  q8_.clear();
  if (cfg.block_quant == DsparkBlockQuant::Q8_0) {   // as the device packs them: BF16 values, then ggml Q8_0 rows
    std::vector<float> row;
    auto quant = [&](DsparkTensorView &m) {
      const size_t rb = static_cast<size_t>(m.cols / 32) * ds::kQ8Block;
      std::vector<uint8_t> &buf = q8_.emplace_back(static_cast<size_t>(m.rows) * rb);
      row.resize(static_cast<size_t>(m.cols));
      for (int64_t r = 0; r < m.rows; ++r) {
        for (int64_t c = 0; c < m.cols; ++c) row[static_cast<size_t>(c)] = ds::bf16_to_f32(ds::f32_to_bf16(ds::view_at(m, r, c)));
        ds::quantize_q8_0(row.data(), m.cols, buf.data() + static_cast<size_t>(r) * rb);
      }
      m = {buf.data(), ds::DType::Q8_0, m.rows, m.cols};
    };
    q8_.reserve(ds::kLayers * 9);
    for (DsparkLayerDesc &L : w_.layer)
      for (DsparkTensorView *m : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.k_ctx, &L.v_ctx}) quant(*m);
  }
  ds::fuse_coeffs(w.fuse_weight, coeff_);
  for (int l = 0; l < ds::kLayers; ++l) {
    cache_[static_cast<size_t>(l)].cap = l == 1 ? cfg.context + ds::kBlock : ds::kLocalCells;
    cache_[static_cast<size_t>(l)].k.assign(static_cast<size_t>(cache_[static_cast<size_t>(l)].cap) * ds::kKV, 0);
    cache_[static_cast<size_t>(l)].v.assign(static_cast<size_t>(cache_[static_cast<size_t>(l)].cap) * ds::kKV, 0);
  }
  ring_.assign(static_cast<size_t>(ds::kMarkovRing) * ds::kWidth, 0.f);
  w_sp_.resize(static_cast<size_t>(ds::kRnn) * 2 * ds::kRank);
  w_h_.resize(static_cast<size_t>(ds::kRnn) * ds::kWidth);
  w_f_.resize(static_cast<size_t>(ds::kRnn) * ds::kWidth);
  for (int o = 0; o < ds::kRnn; ++o)
    for (int c = 0; c < ds::kRnnIn; ++c) {
      const float v = ds::view_at(w.rnn_w, o, c);
      if (c < 2 * ds::kRank) w_sp_[static_cast<size_t>(o) * 2 * ds::kRank + c] = v;
      else if (c < 2 * ds::kRank + ds::kWidth) w_h_[static_cast<size_t>(o) * ds::kWidth + c - 2 * ds::kRank] = v;
      else w_f_[static_cast<size_t>(o) * ds::kWidth + c - 2 * ds::kRank - ds::kWidth] = v;
    }
  w_sp_v_ = f32_view(w_sp_, ds::kRnn, 2 * ds::kRank);
  w_h_v_ = f32_view(w_h_, ds::kRnn, ds::kWidth);
  w_f_v_ = f32_view(w_f_, ds::kRnn, ds::kWidth);
  DsparkTensorView head = w.head;
  head.rows = cfg.n_vocab;   // the working vocabulary: padded rows never fold or score
  ds::fold_ref(head, w.out_w, w.out_b, fold_q8_, fold_b_);
  head_.head = head;
  head_.fold = {fold_q8_.data(), ds::DType::Q8_0, cfg.n_vocab, ds::kRank};
  head_.fold_b = fold_b_.data();
  head_.n_vocab = cfg.n_vocab;
  head_.screen_keep = cfg.screen_keep;
  head_.screen_max = cfg.screen_max;
  head_.screen_margin = cfg.screen_margin;
  if (cfg.head_mode == DsparkHeadMode::Screen) {
    head_sc_ = ds::screen_pack(head);
    fold_sc_ = ds::screen_pack(head_.fold);
    head_.head_sc = &head_sc_;
    head_.fold_sc = &fold_sc_;
  }
  hi_ = 0;
  return true;
}

void DsparkHostDrafter::commit(const float *const taps[ds::kTaps], int rows, int64_t pos0) {
  std::vector<float> mix(ds::kWidth), k(ds::kKV), v(ds::kKV);
  for (int r = 0; r < rows; ++r) {
    const int64_t p = pos0 + r;
    const float *row_taps[ds::kTaps];
    for (int i = 0; i < ds::kTaps; ++i) row_taps[i] = taps[i] + static_cast<size_t>(r) * ds::kWidth;
    for (int j = 0; j < ds::kMixes; ++j) {
      const float *gamma = j < ds::kLayers ? w_.layer[static_cast<size_t>(j)].dflare_norm : w_.markov_dflare_norm;
      if (j == ds::kMixes - 1) {
        ds::mix_ref(row_taps, coeff_ + j * ds::kTaps, gamma, ring_.data() + static_cast<size_t>(p % ds::kMarkovRing) * ds::kWidth);
        continue;
      }
      ds::mix_ref(row_taps, coeff_ + j * ds::kTaps, gamma, mix.data());
      const DsparkLayerDesc &L = w_.layer[static_cast<size_t>(j)];
      ds::matvec_ref(L.k_ctx, mix.data(), k.data());
      ds::matvec_ref(L.v_ctx, mix.data(), v.data());
      ds::head_rms_ref(k.data(), ds::kKvHeads, L.k_ctx_norm);
      ds::rope_neox_ref(k.data(), ds::kKvHeads, p);
      Cache &c = cache_[static_cast<size_t>(j)];
      store_f16(k.data(), ds::kKV, c.k.data() + static_cast<size_t>(p % c.cap) * ds::kKV);
      store_f16(v.data(), ds::kKV, c.v.data() + static_cast<size_t>(p % c.cap) * ds::kKV);
    }
  }
  hi_ = pos0 + rows;
}

void DsparkHostDrafter::rollback(int64_t end) { hi_ = std::min(hi_, end); }

void DsparkHostDrafter::layer_forward(int l, int64_t pos, std::vector<float> &x) {
  const DsparkLayerDesc &L = w_.layer[static_cast<size_t>(l)];
  Cache &c = cache_[static_cast<size_t>(l)];
  constexpr int B = ds::kBlock;
  std::vector<float> y(ds::kWidth), q(static_cast<size_t>(B) * ds::kQ), k(ds::kKV), v(ds::kKV);
  for (int i = 0; i < B; ++i) {
    float *xi = x.data() + static_cast<size_t>(i) * ds::kWidth;
    learned_rms(xi, L.attn_norm, y.data());
    float *qi = q.data() + static_cast<size_t>(i) * ds::kQ;
    ds::matvec_ref(L.wq, y.data(), qi);
    ds::matvec_ref(L.wk, y.data(), k.data());
    ds::matvec_ref(L.wv, y.data(), v.data());
    ds::head_rms_ref(qi, ds::kHeads, L.q_norm);
    ds::head_rms_ref(k.data(), ds::kKvHeads, L.k_norm);
    ds::rope_neox_ref(qi, ds::kHeads, pos + i);
    ds::rope_neox_ref(k.data(), ds::kKvHeads, pos + i);
    // the block's speculative cells: the next commit of these positions overwrites them
    store_f16(k.data(), ds::kKV, c.k.data() + static_cast<size_t>((pos + i) % c.cap) * ds::kKV);
    store_f16(v.data(), ds::kKV, c.v.data() + static_cast<size_t>((pos + i) % c.cap) * ds::kKV);
  }
  std::vector<float> att(static_cast<size_t>(B) * ds::kQ), o(ds::kWidth), z(ds::kWidth), g(ds::kFfn), u(ds::kFfn);
  ds::block_attn_ref(q.data(), c.k.data(), c.v.data(), c.cap, l, pos, att.data());
  for (int i = 0; i < B; ++i) {
    float *xi = x.data() + static_cast<size_t>(i) * ds::kWidth;
    ds::matvec_ref(L.wo, att.data() + static_cast<size_t>(i) * ds::kQ, o.data());
    for (int e = 0; e < ds::kWidth; ++e) xi[e] += o[static_cast<size_t>(e)];
    learned_rms(xi, L.post_norm, z.data());
    ds::matvec_ref(L.gate, z.data(), g.data());
    ds::matvec_ref(L.up, z.data(), u.data());
    for (int f = 0; f < ds::kFfn; ++f) {
      const float a = g[static_cast<size_t>(f)];
      g[static_cast<size_t>(f)] = a / (1.f + std::exp(-a)) * u[static_cast<size_t>(f)];
    }
    ds::matvec_ref(L.down, g.data(), o.data());
    for (int e = 0; e < ds::kWidth; ++e) xi[e] += o[static_cast<size_t>(e)];
  }
}

bool DsparkHostDrafter::draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, std::string &err) {
  if (k < 0 || k > ds::kMaxDrafts) {
    err = "dspark: 0 to 7 drafts";
    return false;
  }
  if (pos < 1 || pos > hi_ || pos - 1 < hi_ - ds::kMarkovRing || pos + ds::kBlock > cfg_.context + ds::kBlock) {
    err = "dspark: the features before the block are not committed";
    return false;
  }
  constexpr int B = ds::kBlock;
  std::vector<float> x(static_cast<size_t>(B) * ds::kWidth), emb(ds::kWidth);
  for (int c = 0; c < ds::kWidth; ++c) emb[static_cast<size_t>(c)] = ds::view_at(w_.token_embd, anchor, c);
  learned_rms(emb.data(), w_.token_embd_norm, x.data());
  for (int i = 1; i < B; ++i) std::memcpy(x.data() + static_cast<size_t>(i) * ds::kWidth, w_.mask_embed, sizeof(float) * ds::kWidth);
  for (int l = 0; l < ds::kLayers; ++l) layer_forward(l, pos, x);
  std::vector<float> h(static_cast<size_t>(B) * ds::kWidth);
  for (int i = 0; i < B; ++i) learned_rms(x.data() + static_cast<size_t>(i) * ds::kWidth, w_.norm, h.data() + static_cast<size_t>(i) * ds::kWidth);
  out.h.assign(h.begin() + ds::kWidth, h.end());

  const float *f = ring_.data() + static_cast<size_t>((pos - 1) % ds::kMarkovRing) * ds::kWidth;
  std::vector<float> ctx_f(ds::kRnn), ctx(ds::kRnn), state(ds::kRank, 0.f), latent(ds::kRank), w1_row(ds::kRank);
  ds::matvec_ref(w_f_v_, f, ctx_f.data());
  int32_t prev = anchor;
  out.n = k;
  for (int i = 0; i < k; ++i) {
    const float *hi = h.data() + static_cast<size_t>(i + 1) * ds::kWidth;
    ds::matvec_ref(w_h_v_, hi, ctx.data());
    for (int o = 0; o < ds::kRnn; ++o) ctx[static_cast<size_t>(o)] += ctx_f[static_cast<size_t>(o)] + w_.rnn_b[o];
    for (int c = 0; c < ds::kRank; ++c) w1_row[static_cast<size_t>(c)] = ds::view_at(w_.w1, prev, c);
    ds::markov_step_ref(ctx.data(), w_sp_v_, w1_row.data(), state.data(), latent.data());
    const ds::DsparkPick p = cfg_.head_mode == DsparkHeadMode::Screen ? ds::head_screen_ref(head_, hi, latent.data())
                                                                      : ds::head_exact_ref(head_, hi, latent.data(), nullptr);
    out.ids[static_cast<size_t>(i)] = p.id;
    out.conf[static_cast<size_t>(i)] = p.conf;
    prev = p.id;   // the next step reads the w1 row of this pick
  }
  return true;
}

DsparkVerifyResult dspark_accept(const int32_t *drafts, int k, const int32_t *target, const DsparkVerifyPolicy &policy) {
  DsparkVerifyResult r;
  while (r.accepted < k && drafts[r.accepted] == target[r.accepted]) ++r.accepted;
  for (int j = 0; j <= r.accepted; ++j) {
    if (r.emit >= policy.budget) {
      r.budget_end = true;
      break;
    }
    r.tokens[static_cast<size_t>(r.emit++)] = target[j];
    if (std::find(policy.eos_ids.begin(), policy.eos_ids.end(), target[j]) != policy.eos_ids.end()) {
      r.eos = true;
      break;
    }
  }
  if (!r.eos && r.emit == policy.budget) r.budget_end = true;
  r.advance = r.emit;
  r.next_anchor = r.emit > 0 ? r.tokens[static_cast<size_t>(r.emit - 1)] : 0;
  return r;
}

namespace {
constexpr double kEwma = 0.2;
double ewma(double old, double v) { return old == 0.0 ? v : old + kEwma * (v - old); }
}  // namespace

void DsparkDepthPolicy::observe_verify(int T, double seconds) {
  if (T >= 1 && T <= ds::kBlock) verify_[static_cast<size_t>(T)] = ewma(verify_[static_cast<size_t>(T)], seconds);
}

void DsparkDepthPolicy::observe_draft(double seconds) { draft_ = ewma(draft_, seconds); }

void DsparkDepthPolicy::observe_accept(const float *conf, int k, int m) {
  for (int i = 0; i < k && i <= m; ++i) {
    pred_[static_cast<size_t>(i)] = ewma(pred_[static_cast<size_t>(i)], conf[i]);
    seen_[static_cast<size_t>(i)] = ewma(seen_[static_cast<size_t>(i)], i < m ? 1.0 : 0.0);
  }
}

double DsparkDepthPolicy::verify_time(int T) const {
  if (verify_[static_cast<size_t>(T)] > 0.0) return verify_[static_cast<size_t>(T)];
  // unseen: the nearest seen window, scaled by rows past it at 5% each (a window is bandwidth bound)
  for (int d = 1; d <= ds::kBlock; ++d)
    for (const int t : {T - d, T + d})
      if (t >= 1 && t <= ds::kBlock && verify_[static_cast<size_t>(t)] > 0.0)
        return verify_[static_cast<size_t>(t)] * (1.0 + 0.05 * (T - t));
  return 1.0 + 0.05 * (T - 1);
}

double DsparkDepthPolicy::expected_tokens(const float *conf, int k) const {
  double e = 1.0, reach = 1.0;   // the target's own pick always commits
  for (int i = 0; i < k; ++i) {
    const double scale = pred_[static_cast<size_t>(i)] > 0.0 ? seen_[static_cast<size_t>(i)] / pred_[static_cast<size_t>(i)] : 1.0;
    reach *= std::min(1.0, conf[i] * scale);
    e += reach;
  }
  return e;
}

int DsparkDepthPolicy::choose(const float *conf, int n, int room) const {
  const int top = std::max(0, std::min({n, room, ds::kMaxDrafts}));
  int best = 0;
  double best_rate = -1.0;
  for (int k = 0; k <= top; ++k) {
    const double rate = expected_tokens(conf, k) / (draft_ + verify_time(k + 1));
    if (rate > best_rate) {
      best_rate = rate;
      best = k;
    }
  }
  return best;
}

#if defined(SYCL_LANGUAGE_VERSION)
// ---- the drafter on the device --------------------------------------------------------------------------------------------

DsparkDeviceDrafter::~DsparkDeviceDrafter() {
  if (q_ == nullptr) return;
  q_->wait();
  for (void *p : allocs_) sycl::free(p, *q_);
}

template <class T>
T *DsparkDeviceDrafter::alloc(size_t n) {
  T *p = sycl::malloc_device<T>(n, *q_);
  if (p == nullptr) throw std::runtime_error("dspark: device allocation of " + std::to_string(n * sizeof(T)) + " bytes failed");
  allocs_.push_back(p);
  bytes_ += n * sizeof(T);
  return p;
}

const uint16_t *DsparkDeviceDrafter::upload_bf16(const DsparkTensorView &m) {
  const size_t n = static_cast<size_t>(m.rows) * m.cols;
  uint16_t *d = alloc<uint16_t>(n);
  if (m.type == ds::DType::BF16) {
    q_->memcpy(d, m.data, n * 2).wait();
  } else {   // a test's F32 weights: rounded as the pack would store them
    std::vector<uint16_t> b(n);
    for (int64_t r = 0; r < m.rows; ++r)
      for (int64_t c = 0; c < m.cols; ++c) b[static_cast<size_t>(r * m.cols + c)] = ds::f32_to_bf16(ds::view_at(m, r, c));
    q_->memcpy(d, b.data(), n * 2).wait();
  }
  return d;
}

ds::DsMat8 DsparkDeviceDrafter::pack_slice(const uint16_t *src, int64_t ld, int64_t col0, int n_out, int k, ds::DType type) {
  ds::DsMat8 m;
  m.type = type;
  m.n_out = n_out;
  m.k = k;
  m.w = alloc<uint8_t>(ds::mat8_weight_bytes(type, n_out, k));
  if (type == ds::DType::Q8_0) m.scales = alloc<sycl::half>(ds::mat8_scale_count(type, n_out, k));
  ds::pack_mat8(*q_, src + col0, ld, m);
  return m;
}

ds::DsMat8 DsparkDeviceDrafter::upload_mat8(const DsparkTensorView &m, ds::DType type) {
  const uint16_t *tmp = upload_bf16(m);
  const ds::DsMat8 out = pack_slice(tmp, m.cols, 0, static_cast<int>(m.rows), static_cast<int>(m.cols), type);
  q_->wait();
  auto *p = const_cast<uint16_t *>(tmp);   // the temporary BF16 copy leaves the owned list
  allocs_.erase(std::find(allocs_.begin(), allocs_.end(), static_cast<void *>(p)));
  bytes_ -= static_cast<uint64_t>(m.rows) * m.cols * 2;
  sycl::free(p, *q_);
  return out;
}

const float *DsparkDeviceDrafter::upload_f32(const float *v, size_t n) {
  float *d = alloc<float>(n);
  q_->memcpy(d, v, n * sizeof(float)).wait();
  return d;
}

bool DsparkDeviceDrafter::init(sycl::queue &q, const DsparkWeightsDesc &w, const DsparkDeviceShared &shared, const DsparkConfig &cfg,
                               std::string &err) {
  if (!q.is_in_order()) {
    err = "dspark: the device drafter needs an in-order queue";
    return false;
  }
  if (w.rnn_w.rows != ds::kRnn || w.rnn_w.cols != ds::kRnnIn || w.w1.cols != ds::kRank || w.out_w.rows != ds::kWidth ||
      w.out_w.cols != ds::kRank || cfg.context <= 0 || shared.head == nullptr || shared.token_embd == nullptr) {
    err = "dspark: the weights do not match the Inkling 2 Mini drafter geometry";
    return false;
  }
  q_ = &q;
  cfg_ = cfg;
  shared_ = shared;
  try {
    float coeff[ds::kMixes * ds::kTaps];
    ds::fuse_coeffs(w.fuse_weight, coeff);
    coeff_ = upload_f32(coeff, ds::kMixes * ds::kTaps);
    const float *gam[ds::kMixes];
    for (int l = 0; l < ds::kLayers; ++l) {
      const DsparkLayerDesc &d = w.layer[static_cast<size_t>(l)];
      Layer &L = L_[static_cast<size_t>(l)];
      const ds::DType bt = cfg.block_quant == DsparkBlockQuant::Q8_0 ? ds::DType::Q8_0 : ds::DType::BF16;
      L.wq = upload_mat8(d.wq, bt);
      L.wk = upload_mat8(d.wk, bt);
      L.wv = upload_mat8(d.wv, bt);
      L.wo = upload_mat8(d.wo, bt);
      L.gate = upload_mat8(d.gate, bt);
      L.up = upload_mat8(d.up, bt);
      L.down = upload_mat8(d.down, bt);
      L.k_ctx = upload_mat8(d.k_ctx, bt);
      L.v_ctx = upload_mat8(d.v_ctx, bt);
      L.attn_norm = upload_f32(d.attn_norm, ds::kWidth);
      L.post_norm = upload_f32(d.post_norm, ds::kWidth);
      gam[l] = upload_f32(d.dflare_norm, ds::kWidth);
      L.q_norm = upload_f32(d.q_norm, ds::kHeadDim);
      L.k_norm = upload_f32(d.k_norm, ds::kHeadDim);
      L.k_ctx_norm = upload_f32(d.k_ctx_norm, ds::kHeadDim);
      L.cap = l == 1 ? cfg.context + ds::kBlock : ds::kLocalCells;
      L.kc = alloc<sycl::half>(static_cast<size_t>(L.cap) * ds::kKV);
      L.vc = alloc<sycl::half>(static_cast<size_t>(L.cap) * ds::kKV);
    }
    gam[3] = upload_f32(w.markov_dflare_norm, ds::kWidth);
    gamma_ = alloc<const float *>(ds::kMixes);
    q.memcpy(gamma_, gam, sizeof(gam)).wait();
    norm_ = upload_f32(w.norm, ds::kWidth);
    mask_ = upload_f32(w.mask_embed, ds::kWidth);
    rnn_w_ = upload_bf16(w.rnn_w);
    w_h_ = pack_slice(rnn_w_, ds::kRnnIn, 2 * ds::kRank, ds::kRnn, ds::kWidth, ds::DType::BF16);
    w_f_ = pack_slice(rnn_w_, ds::kRnnIn, 2 * ds::kRank + ds::kWidth, ds::kRnn, ds::kWidth, ds::DType::BF16);
    rnn_b_ = upload_f32(w.rnn_b, ds::kRnn);
    DsparkTensorView w1 = w.w1;
    w1.rows = cfg.n_vocab;
    w1_ = upload_bf16(w1);
    const uint16_t *out_w = upload_bf16(w.out_w);
    const float *out_b = upload_f32(w.out_b, ds::kWidth);

    const int64_t V = cfg.n_vocab, tiles = (V + 31) / 32, rows = tiles * 32;
    hd_.head = shared.head;
    hd_.head_type = shared.head_type;
    hd_.n_vocab = V;
    hd_.tiles = tiles;
    uint8_t *fold = alloc<uint8_t>(static_cast<size_t>(V) * (ds::kRank / 32) * ds::kQ8Block);
    float *fold_b = alloc<float>(static_cast<size_t>(V));
    ds::fold(q, shared.head, shared.head_type, V, out_w, out_b, fold, fold_b);
    hd_.fold = fold;
    hd_.fold_b = fold_b;
    if (cfg.head_mode == DsparkHeadMode::Screen) {
      uint8_t *hc = alloc<uint8_t>(static_cast<size_t>(rows) * (ds::kWidth / 32) * 8);
      uint16_t *hs = alloc<uint16_t>(static_cast<size_t>(rows) * (ds::kWidth / 32));
      uint8_t *fc = alloc<uint8_t>(static_cast<size_t>(rows) * (ds::kRank / 32) * 8);
      uint16_t *fs = alloc<uint16_t>(static_cast<size_t>(rows) * (ds::kRank / 32));
      ds::screen_pack(q, shared.head, shared.head_type, V, ds::kWidth, hc, hs);
      ds::screen_pack(q, fold, ds::DType::Q8_0, V, ds::kRank, fc, fs);
      hd_.head_codes = hc;
      hd_.head_scales = hs;
      hd_.fold_codes = fc;
      hd_.fold_scales = fs;
      base_ = alloc<float>(static_cast<size_t>(ds::kMaxDrafts) * rows);
      approx_ = alloc<float>(static_cast<size_t>(rows));
      cand_ = alloc<ds::float2_t>(static_cast<size_t>(tiles) * ds::kScreenKeep);
      part_ = alloc<ds::float2_t>(static_cast<size_t>(tiles));
      xrec_h_ = alloc<int32_t>(static_cast<size_t>(ds::kMaxDrafts) * (ds::kWidth / 32) * ds::kXRec);
      xrec_l_ = alloc<int32_t>(static_cast<size_t>(ds::kRank / 32) * ds::kXRec);
    } else {
      logits_ = alloc<float>(static_cast<size_t>(V));
    }
    constexpr size_t B = ds::kBlock;
    ring_ = alloc<float>(static_cast<size_t>(ds::kMarkovRing) * ds::kWidth);
    mix_ = alloc<float>(3 * B * ds::kWidth);
    kb_ = alloc<float>(B * ds::kKV);
    vb_ = alloc<float>(B * ds::kKV);
    x_ = alloc<float>(B * ds::kWidth);
    y_ = alloc<float>(B * ds::kWidth);
    h_ = alloc<float>(B * ds::kWidth);
    qb_ = alloc<float>(B * ds::kQ);
    att_ = alloc<float>(B * ds::kQ);
    kbb_ = alloc<float>(B * ds::kKV);
    vbb_ = alloc<float>(B * ds::kKV);
    g_ = alloc<float>(B * ds::kFfn);
    u_ = alloc<float>(B * ds::kFfn);
    att_scr_ = alloc<float>(ds::block_attn_scratch_floats(cfg.context + ds::kBlock));
    ctx_h_ = alloc<float>(static_cast<size_t>(ds::kMaxDrafts) * ds::kRnn);
    ctx_f_ = alloc<float>(ds::kRnn);
    state_ = alloc<float>(2 * ds::kRank);
    latent_ = alloc<float>(ds::kRank);
    pos_ = alloc<int32_t>(B);
    posb_ = alloc<int32_t>(B);
    prev_ = alloc<int32_t>(1);
    ids_ = alloc<int32_t>(ds::kMaxDrafts);
    conf_ = alloc<float>(ds::kMaxDrafts);
    w1_row_ = alloc<uint16_t>(ds::kRank);
    ids_h_ = sycl::malloc_host<int32_t>(ds::kMaxDrafts, q);
    conf_h_ = sycl::malloc_host<float>(ds::kMaxDrafts, q);
    allocs_.push_back(ids_h_);
    allocs_.push_back(conf_h_);
    q.memset(ring_, 0, static_cast<size_t>(ds::kMarkovRing) * ds::kWidth * sizeof(float));
    q.wait();
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
  hi_ = 0;
  return true;
}

void DsparkDeviceDrafter::commit(const float *taps, int64_t tap_stride, int rows, int64_t pos0) {
  sycl::queue &q = *q_;
  for (int c = 0; c < rows; c += ds::kBlock) {
    const int n = std::min(ds::kBlock, rows - c);
    ds::iota_pos(q, pos_, pos0 + c, n);
    ds::mix(q, taps + static_cast<int64_t>(c) * ds::kWidth, tap_stride, n, coeff_, gamma_, mix_,
            static_cast<int64_t>(ds::kBlock) * ds::kWidth, pos_, ring_, ds::kMarkovRing);
    for (int j = 0; j < ds::kLayers; ++j) {
      const Layer &L = L_[static_cast<size_t>(j)];
      const float *m = mix_ + static_cast<size_t>(j) * ds::kBlock * ds::kWidth;
      ds::gemm8(q, L.k_ctx, m, ds::kWidth, n, kb_, ds::kKV, false);
      ds::gemm8(q, L.v_ctx, m, ds::kWidth, n, vb_, ds::kKV, false);
      ds::qk_prepare(q, nullptr, nullptr, kb_, L.k_ctx_norm, vb_, pos_, n, L.kc, L.vc, L.cap);
    }
  }
  hi_ = pos0 + rows;
}

bool DsparkDeviceDrafter::run_draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, bool want_h, std::string &err) {
  if (k < 0 || k > ds::kMaxDrafts) {
    err = "dspark: 0 to 7 drafts";
    return false;
  }
  if (pos < 1 || pos > hi_ || pos - 1 < hi_ - ds::kMarkovRing || pos > cfg_.context) {
    err = "dspark: the features before the block are not committed";
    return false;
  }
  sycl::queue &q = *q_;
  constexpr int B = ds::kBlock;
  ds::block_inputs(q, shared_.token_embd, anchor, shared_.token_embd_norm, mask_, x_);
  ds::iota_pos(q, posb_, pos, B);
  for (int l = 0; l < ds::kLayers; ++l) {
    const Layer &L = L_[static_cast<size_t>(l)];
    ds::rms_rows(q, x_, L.attn_norm, y_, B);
    ds::gemm8(q, L.wq, y_, ds::kWidth, B, qb_, ds::kQ, false);
    ds::gemm8(q, L.wk, y_, ds::kWidth, B, kbb_, ds::kKV, false);
    ds::gemm8(q, L.wv, y_, ds::kWidth, B, vbb_, ds::kKV, false);
    ds::qk_prepare(q, qb_, L.q_norm, kbb_, L.k_norm, vbb_, posb_, B, L.kc, L.vc, L.cap);
    ds::block_attn(q, qb_, L.kc, L.vc, L.cap, l, pos, att_scr_, att_);
    ds::gemm8(q, L.wo, att_, ds::kQ, B, x_, ds::kWidth, true);
    ds::rms_rows(q, x_, L.post_norm, y_, B);
    ds::gemm8(q, L.gate, y_, ds::kWidth, B, g_, ds::kFfn, false);
    ds::gemm8(q, L.up, y_, ds::kWidth, B, u_, ds::kFfn, false);
    ds::swiglu(q, g_, u_, static_cast<int64_t>(B) * ds::kFfn);
    ds::gemm8(q, L.down, g_, ds::kFfn, B, x_, ds::kWidth, true);
  }
  ds::rms_rows(q, x_, norm_, h_, B);
  const float *h1 = h_ + ds::kWidth;
  if (k > 0) {
    // the recurrence's context terms: W_h for every draft row at once, W_f for f at pos - 1 (columns 512.. and 2816..)
    ds::gemm8(q, w_h_, h1, ds::kWidth, k, ctx_h_, ds::kRnn, false);
    ds::gemm8(q, w_f_, ring_ + static_cast<size_t>((pos - 1) % ds::kMarkovRing) * ds::kWidth, ds::kWidth, 1, ctx_f_, ds::kRnn, false);
    q.memcpy(w1_row_, w1_ + static_cast<size_t>(anchor) * ds::kRank, ds::kRank * sizeof(uint16_t));
    q.memset(state_, 0, ds::kRank * sizeof(float));
    const bool screen = cfg_.head_mode == DsparkHeadMode::Screen;
    if (screen) {
      ds::screen_quant(q, h1, ds::kWidth, k, ds::kWidth, xrec_h_);
      ds::head_screen_base(q, hd_, xrec_h_, k, base_);
    }
    for (int i = 0; i < k; ++i) {
      const float *st_in = state_ + (i & 1) * ds::kRank;
      float *st_out = state_ + ((i + 1) & 1) * ds::kRank;
      ds::markov_step(q, ctx_h_ + static_cast<size_t>(i) * ds::kRnn, ctx_f_, rnn_b_, rnn_w_, ds::kRnnIn, w1_row_, st_in, st_out, latent_);
      const float *hi = h1 + static_cast<size_t>(i) * ds::kWidth;
      if (screen) {
        ds::screen_quant(q, latent_, ds::kRank, 1, ds::kRank, xrec_l_);
        ds::head_screen_step(q, hd_, base_ + static_cast<size_t>(i) * hd_.tiles * 32, xrec_l_, approx_, cand_, part_);
        ds::head_rescore_pick(q, hd_, cand_, part_, hi, latent_, prev_, ids_, conf_, i, w1_, w1_row_);
      } else {
        ds::head_exact(q, hd_, hi, latent_, logits_);
        ds::head_pick(q, logits_, hd_.n_vocab, prev_, ids_, conf_, i, w1_, w1_row_);
      }
    }
    q.memcpy(ids_h_, ids_, sizeof(int32_t) * k);
    q.memcpy(conf_h_, conf_, sizeof(float) * k);
  }
  if (want_h) {
    out.h.resize(static_cast<size_t>(ds::kMaxDrafts) * ds::kWidth);
    q.memcpy(out.h.data(), h1, out.h.size() * sizeof(float));
  }
  q.wait();   // the one host sync of a draft
  out.n = k;
  for (int i = 0; i < k; ++i) {
    out.ids[static_cast<size_t>(i)] = ids_h_[i];
    out.conf[static_cast<size_t>(i)] = conf_h_[i];
  }
  return true;
}

bool DsparkDeviceDrafter::draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, std::string &err) {
  try {
    return run_draft(anchor, pos, k, out, false, err);
  } catch (const sycl::exception &e) {
    err = std::string("dspark: ") + e.what();
    return false;
  }
}

bool DsparkDeviceDrafter::commit_and_draft(const float *taps, int64_t tap_stride, int rows, int64_t pos0, int32_t anchor, int k,
                                           DsparkDraftResult &out, std::string &err) {
  commit(taps, tap_stride, rows, pos0);
  return draft(anchor, pos0 + rows, k, out, err);
}

DsparkDeviceDrafter::Check DsparkDeviceDrafter::verify_against_host(DsparkHostDrafter &host, const float *const taps_host[ds::kTaps],
                                                                    int rows, int64_t pos0, int32_t anchor, int k) {
  Check c;
  const int64_t stride = static_cast<int64_t>(rows) * ds::kWidth;
  float *taps = sycl::malloc_device<float>(static_cast<size_t>(ds::kTaps) * stride, *q_);
  for (int i = 0; i < ds::kTaps; ++i) q_->memcpy(taps + i * stride, taps_host[i], static_cast<size_t>(stride) * sizeof(float));
  DsparkDraftResult dev, ref;
  commit(taps, stride, rows, pos0);
  host.commit(taps_host, rows, pos0);
  std::string err;
  try {
    if (!run_draft(anchor, pos0 + rows, k, dev, true, err)) c.err = err;
  } catch (const sycl::exception &e) {
    c.err = e.what();
  }
  sycl::free(taps, *q_);
  if (!c.err.empty()) return c;
  if (!host.draft(anchor, pos0 + rows, k, ref, err)) {
    c.err = err;
    return c;
  }
  c.n = k;
  while (c.ids_equal < k && dev.ids[static_cast<size_t>(c.ids_equal)] == ref.ids[static_cast<size_t>(c.ids_equal)]) ++c.ids_equal;
  for (int i = 0; i < c.ids_equal; ++i)
    c.max_conf_diff = std::max(c.max_conf_diff, std::fabs(dev.conf[static_cast<size_t>(i)] - ref.conf[static_cast<size_t>(i)]));
  float hmax = 0.f, dmax = 0.f;
  for (size_t i = 0; i < ref.h.size(); ++i) {
    hmax = std::max(hmax, std::fabs(ref.h[i]));
    dmax = std::max(dmax, std::fabs(dev.h[i] - ref.h[i]));
  }
  c.max_h_rel = hmax > 0.f ? dmax / hmax : dmax;
  return c;
}
#endif

}  // namespace xenithium::arch::inkling2
