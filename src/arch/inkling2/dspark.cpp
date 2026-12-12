// Xenithium · Inkling 2 Mini's DSpark drafter on the host (src/arch/inkling2/dspark.hpp).
#include "arch/inkling2/dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

}  // namespace xenithium::arch::inkling2
