#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dspark_batch.hpp"
#include "dspark_gpu_markov.hpp"
#include "step_graph.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

struct DSparkOptions {
  int tree = 0, tree_seqs = 2, lookup = 0;
  float cutoff = 0.02f;
  std::vector<int> depths{};
  // -1: auto (unpadded B=1 + NNLS when tree > 0 or XEN_DSPARK_VARLEN=1),
  //  0: legacy fixed-bucket padding, 1: unpadded B=1 + NNLS DraftCost.
  int varlen = -1;
};

// Select up to max_leaves distinct fork positions maximizing exact expected
// accepted-token gain reach[j] * p_alt[j], where reach[j] = prod_{i < j} p_top1[i].
inline std::vector<int> select_expected_gain_forks(const std::vector<int32_t> &ids,
                                                   const std::vector<int32_t> &alternate,
                                                   const std::vector<float> &p_top1,
                                                   int max_leaves,
                                                   const std::vector<float> *p_alt = nullptr) {
  if (max_leaves <= 0) return {};
  const int n = static_cast<int>(std::min({ids.size(), alternate.size(), p_top1.size()}));
  std::vector<std::pair<float, int>> scored;
  scored.reserve(static_cast<size_t>(n));
  float reach = 1.f;
  for (int j = 0; j < n; ++j) {
    const float p1 = std::clamp(p_top1[j], 0.f, 1.f);
    const float pa = (p_alt && j < static_cast<int>(p_alt->size()))
                         ? std::clamp((*p_alt)[j], 0.f, 1.f - p1)
                         : (1.f - p1);
    const float gain = reach * pa;
    reach *= p1;
    if (alternate[j] != ids[j]) scored.push_back({gain, j});
  }
  std::stable_sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<int> chosen;
  const int take = std::min(max_leaves, static_cast<int>(scored.size()));
  chosen.reserve(static_cast<size_t>(take));
  for (int k = 0; k < take; ++k) chosen.push_back(scored[k].second);
  return chosen;
}

// Temperature-aware sampling parameters for stochastic DSpark + Leviathan/Chen verification.
struct SamplingConfig {
  float temperature = 0.0f;  // <= 0 => bit-exact greedy
  int top_k = 0;
  float top_p = 1.0f;
  float min_p = 0.0f;
  uint64_t seed = 0;
};

inline int32_t greedy_pick_logits(const float *logits, int vocab) {
  int32_t best_id = 0;
  float best_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab; ++v) {
    if (logits[v] > best_v) {
      best_v = logits[v];
      best_id = v;
    }
  }
  return best_id;
}

inline void softmax_distribution(const float *logits, int vocab, const SamplingConfig &cfg,
                                 std::vector<float> &prob) {
  prob.assign(static_cast<size_t>(vocab), 0.f);
  if (vocab <= 0) return;
  if (cfg.temperature <= 0.f) {
    prob[static_cast<size_t>(greedy_pick_logits(logits, vocab))] = 1.f;
    return;
  }
  const float inv_t = 1.f / cfg.temperature;
  float max_v = -std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab; ++v) {
    const float sv = logits[v] * inv_t;
    if (sv > max_v) max_v = sv;
  }
  const float floor_v = cfg.min_p > 0.f ? (max_v + std::log(cfg.min_p)) : -std::numeric_limits<float>::infinity();
  std::vector<std::pair<float, int>> kept;
  kept.reserve(static_cast<size_t>(vocab));
  for (int v = 0; v < vocab; ++v) {
    const float sv = logits[v] * inv_t;
    if (sv >= floor_v && std::isfinite(sv)) kept.push_back({sv, v});
  }
  if (kept.empty()) {
    prob[static_cast<size_t>(greedy_pick_logits(logits, vocab))] = 1.f;
    return;
  }
  auto better = [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  if (cfg.top_k > 0 && cfg.top_k < static_cast<int>(kept.size())) {
    std::partial_sort(kept.begin(), kept.begin() + cfg.top_k, kept.end(), better);
    kept.resize(static_cast<size_t>(cfg.top_k));
  } else if (cfg.top_p < 1.f) {
    std::sort(kept.begin(), kept.end(), better);
  }
  std::vector<double> w(kept.size());
  double z = 0.0;
  for (size_t i = 0; i < kept.size(); ++i) {
    w[i] = std::exp(static_cast<double>(kept[i].first) - static_cast<double>(max_v));
    z += w[i];
  }
  if (cfg.top_p < 1.f && kept.size() > 1) {
    const double need = static_cast<double>(cfg.top_p) * z;
    double acc = 0.0;
    size_t keep = 0;
    while (keep < kept.size() && (keep == 0 || acc < need)) acc += w[keep++];
    kept.resize(keep);
    w.resize(keep);
    z = acc;
  }
  const double inv_z = z > 0.0 ? (1.0 / z) : 0.0;
  for (size_t i = 0; i < kept.size(); ++i)
    prob[static_cast<size_t>(kept[i].second)] = static_cast<float>(w[i] * inv_z);
}

inline double rejection_uniform(uint64_t seed, uint64_t pos, uint64_t salt) {
  const uint64_t h = spark::markov_mix64(seed ^ spark::markov_mix64(pos * 0x9e3779b97f4a7c15ull ^ salt));
  return (static_cast<double>(h >> 11) + 0.5) * 0x1p-53;
}

inline int32_t sample_categorical(const float *prob, int vocab, double u) {
  double total = 0.0;
  for (int v = 0; v < vocab; ++v)
    if (prob[v] > 0.f) total += static_cast<double>(prob[v]);
  if (!(total > 0.0)) return 0;
  double r = std::clamp(u, 0.0, 1.0 - 1e-15) * total;
  int32_t last = 0;
  for (int v = 0; v < vocab; ++v) {
    if (!(prob[v] > 0.f)) continue;
    last = v;
    r -= static_cast<double>(prob[v]);
    if (r < 0.0) return v;
  }
  return last;
}

struct RejectionStep {
  bool accepted = false;
  int32_t token = 0;
  float accept_prob = 0.f;
};

// Exact single-token Leviathan / Chen speculative rejection sampling:
// accepts draft_tok with prob min(1, p_target(x) / q_draft(x)), else draws
// from the exact residual norm(max(0, p_target - q_draft)).
inline RejectionStep leviathan_chen_step(const float *p_target, const float *q_draft, int vocab,
                                         int32_t draft_tok, double u_accept, double u_residual) {
  const double p_x = (draft_tok >= 0 && draft_tok < vocab) ? static_cast<double>(std::max(0.f, p_target[draft_tok])) : 0.0;
  const double q_x = (draft_tok >= 0 && draft_tok < vocab) ? static_cast<double>(std::max(0.f, q_draft[draft_tok])) : 0.0;
  const double alpha = q_x > 0.0 ? std::min(1.0, p_x / q_x) : (p_x > 0.0 ? 1.0 : 0.0);
  if (u_accept < alpha) return {true, draft_tok, static_cast<float>(alpha)};
  std::vector<float> res(static_cast<size_t>(vocab), 0.f);
  double z = 0.0;
  for (int v = 0; v < vocab; ++v) {
    const double d = std::max(0.0, static_cast<double>(p_target[v]) - static_cast<double>(q_draft[v]));
    res[static_cast<size_t>(v)] = static_cast<float>(d);
    z += d;
  }
  if (z > 0.0) {
    const double inv_z = 1.0 / z;
    for (float &rv : res) rv = static_cast<float>(rv * inv_z);
    return {false, sample_categorical(res.data(), vocab, u_residual), static_cast<float>(alpha)};
  }
  return {false, sample_categorical(p_target, vocab, u_residual), static_cast<float>(alpha)};
}

struct TreeRejectionResult {
  std::vector<int> path;
  std::vector<int32_t> emitted;
  int accepted_drafts = 0;
};

// Lossless chain/tree speculative verification.
// At temperature <= 0: exact greedy argmax walk (bit-exact parity with greedy target).
// At temperature > 0: sequential Leviathan/Chen residual tree rejection sampling.
inline TreeRejectionResult verify_tree_rejection(const int32_t *tokens, const int *parents, int rows,
                                                 const float *target_logits, const float *draft_probs, int vocab,
                                                 const SamplingConfig &cfg, uint64_t base_pos) {
  TreeRejectionResult res;
  if (rows < 1 || !tokens || !target_logits || vocab < 1) return res;
  if (cfg.temperature > 0.f && rows > 1 && !draft_probs)
    throw std::invalid_argument("DSpark rejection verify requires draft_probs when temperature > 0");
  res.path.push_back(0);
  int cur = 0;
  if (cfg.temperature <= 0.f) {
    while (true) {
      const int32_t pick = greedy_pick_logits(target_logits + static_cast<size_t>(cur) * vocab, vocab);
      res.emitted.push_back(pick);
      int next = -1;
      for (int r = cur + 1; r < rows; ++r) {
        const int p = parents ? parents[r] : (r - 1);
        if (p == cur && tokens[r] == pick) {
          next = r;
          break;
        }
      }
      if (next < 0) break;
      res.path.push_back(next);
      ++res.accepted_drafts;
      cur = next;
    }
    return res;
  }
  std::vector<float> p_cur(static_cast<size_t>(vocab)), q_cur(static_cast<size_t>(vocab));
  std::vector<float> tmp(static_cast<size_t>(vocab));
  uint64_t step = 0;
  while (true) {
    softmax_distribution(target_logits + static_cast<size_t>(cur) * vocab, vocab, cfg, p_cur);
    std::vector<int> children;
    for (int r = cur + 1; r < rows; ++r) {
      const int p = parents ? parents[r] : (r - 1);
      if (p == cur) children.push_back(r);
    }
    if (children.empty()) {
      const double u_bonus = rejection_uniform(cfg.seed, base_pos + step, 0x243f6a8885a308d3ull);
      res.emitted.push_back(sample_categorical(p_cur.data(), vocab, u_bonus));
      break;
    }
    const float *q_src = draft_probs + static_cast<size_t>(cur) * vocab;
    std::copy_n(q_src, vocab, q_cur.begin());
    int accepted_child = -1;
    for (size_t ci = 0; ci < children.size(); ++ci) {
      const int c = children[ci];
      const int32_t tok = tokens[c];
      const double p_x = (tok >= 0 && tok < vocab) ? static_cast<double>(std::max(0.f, p_cur[static_cast<size_t>(tok)])) : 0.0;
      const double q_x = (tok >= 0 && tok < vocab) ? static_cast<double>(std::max(0.f, q_cur[static_cast<size_t>(tok)])) : 0.0;
      const double alpha = q_x > 0.0 ? std::min(1.0, p_x / q_x) : 0.0;
      const double u_acc = rejection_uniform(cfg.seed, base_pos + step, static_cast<uint64_t>(c) * 2ull + 1ull);
      if (u_acc < alpha) {
        accepted_child = c;
        res.emitted.push_back(tok);
        res.path.push_back(c);
        ++res.accepted_drafts;
        break;
      }
      // Update residual target p_cur <- norm(max(0, p_cur - q_cur)).
      double zp = 0.0;
      for (int v = 0; v < vocab; ++v) {
        const double d = std::max(0.0, static_cast<double>(p_cur[static_cast<size_t>(v)]) -
                                           static_cast<double>(q_cur[static_cast<size_t>(v)]));
        tmp[static_cast<size_t>(v)] = static_cast<float>(d);
        zp += d;
      }
      if (zp > 0.0) {
        const double inv_zp = 1.0 / zp;
        for (int v = 0; v < vocab; ++v) p_cur[static_cast<size_t>(v)] = static_cast<float>(tmp[static_cast<size_t>(v)] * inv_zp);
      }
      // Condition q_cur on != tok for next without-replacement sibling draw.
      if (ci + 1 < children.size() && tok >= 0 && tok < vocab) {
        q_cur[static_cast<size_t>(tok)] = 0.f;
        double zq = 0.0;
        for (int v = 0; v < vocab; ++v) zq += static_cast<double>(std::max(0.f, q_cur[static_cast<size_t>(v)]));
        if (zq > 0.0) {
          const double inv_zq = 1.0 / zq;
          for (int v = 0; v < vocab; ++v) q_cur[static_cast<size_t>(v)] = static_cast<float>(q_cur[static_cast<size_t>(v)] * inv_zq);
        }
      }
    }
    if (accepted_child < 0) {
      const double u_res = rejection_uniform(cfg.seed, base_pos + step, 0x9e3779b97f4a7c15ull);
      res.emitted.push_back(sample_categorical(p_cur.data(), vocab, u_res));
      break;
    }
    cur = accepted_child;
    ++step;
  }
  return res;
}

// Online exact 2-parameter non-negative least squares (NNLS) fit of per-step
// target verify latency c(R) = c_0 + c_1 * R (c_0 >= 0, c_1 >= 0) with
// exponential decay, used to pick optimal unpadded draft depth / tree size.
class DraftCostNNLS {
 public:
  explicit DraftCostNNLS(double decay = 0.95, double default_c0 = 10.0, double default_c1 = 0.40)
      : decay_(std::clamp(decay, 0.5, 1.0)), c0_(std::max(0.0, default_c0)), c1_(std::max(0.0, default_c1)) {}

  void observe(int rows, double ms) {
    if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
    const double r = static_cast<double>(rows);
    s0_ = s0_ * decay_ + 1.0;
    sr_ = sr_ * decay_ + r;
    srr_ = srr_ * decay_ + r * r;
    st_ = st_ * decay_ + ms;
    srt_ = srt_ * decay_ + r * ms;
    stt_ = stt_ * decay_ + ms * ms;
    if (n_ == 0) {
      min_r_ = max_r_ = rows;
    } else {
      min_r_ = std::min(min_r_, rows);
      max_r_ = std::max(max_r_, rows);
    }
    ++n_;
    solve();
  }

  bool calibrated() const { return n_ >= 2 && min_r_ < max_r_; }
  int samples() const { return n_; }
  double c0() const { return c0_; }
  double c1() const { return c1_; }
  double predict_ms(int rows) const { return std::max(1e-6, c0_ + c1_ * static_cast<double>(std::max(1, rows))); }

  int pick_chain_depth(const float *accept_probs, int max_depth, double draft_ms = 0.0) const {
    if (max_depth <= 0 || !accept_probs) return 0;
    int best_d = 0;
    double best_tps = 1.0 / predict_ms(1);
    double reach = 1.0, expected = 1.0;
    for (int d = 1; d <= max_depth; ++d) {
      reach *= static_cast<double>(std::clamp(accept_probs[d - 1], 0.f, 1.f));
      expected += reach;
      const double cost = predict_ms(1 + d) + draft_ms;
      const double tps = expected / cost;
      if (tps > best_tps) {
        best_tps = tps;
        best_d = d;
      }
    }
    return best_d;
  }

  int pick_tree_nodes(const float *cum_probs, int max_nodes, double draft_ms = 0.0) const {
    if (max_nodes <= 1 || !cum_probs) return 1;
    int best_r = 1;
    double expected = static_cast<double>(std::max(0.f, cum_probs[0]));
    if (!(expected > 0.0)) expected = 1.0;
    double best_tps = expected / predict_ms(1);
    for (int r = 2; r <= max_nodes; ++r) {
      expected += static_cast<double>(std::max(0.f, cum_probs[r - 1]));
      const double cost = predict_ms(r) + draft_ms;
      const double tps = expected / cost;
      if (tps > best_tps) {
        best_tps = tps;
        best_r = r;
      }
    }
    return best_r;
  }

 private:
  void solve() {
    auto loss = [&](double a, double b) {
      return a * a * s0_ + 2.0 * a * b * sr_ + b * b * srr_ - 2.0 * a * st_ - 2.0 * b * srt_ + stt_;
    };
    const double det = s0_ * srr_ - sr_ * sr_;
    if (!(det > 1e-9)) {
      // Single distinct R observed: scale prior smoothly to match observed mean latency.
      const double r_mean = sr_ / s0_;
      const double pred = c0_ + c1_ * r_mean;
      const double obs = st_ / s0_;
      if (pred > 1e-9 && obs > 0.0) {
        const double scale = obs / pred;
        c0_ *= scale;
        c1_ *= scale;
      }
      return;
    }
    // Evaluate all 4 exact active-set KKT candidates for 2-variable NNLS.
    double best_a = 0.0, best_b = 0.0, best_l = loss(0.0, 0.0);
    auto consider = [&](double a, double b) {
      if (a < 0.0 || b < 0.0 || !std::isfinite(a) || !std::isfinite(b)) return;
      const double l = loss(a, b);
      if (l < best_l) {
        best_l = l;
        best_a = a;
        best_b = b;
      }
    };
    consider((srr_ * st_ - sr_ * srt_) / det, (s0_ * srt_ - sr_ * st_) / det);
    if (s0_ > 0.0) consider(std::max(0.0, st_ / s0_), 0.0);
    if (srr_ > 0.0) consider(0.0, std::max(0.0, srt_ / srr_));
    c0_ = best_a;
    c1_ = best_b;
  }

  double decay_ = 0.95;
  double s0_ = 0.0, sr_ = 0.0, srr_ = 0.0, st_ = 0.0, srt_ = 0.0, stt_ = 0.0;
  int n_ = 0, min_r_ = 0, max_r_ = 0;
  double c0_ = 10.0, c1_ = 0.40;
};

// BatchEngine owns sampling and lookup after prefill. A logical batch
// may need several physical target steps.
template <class M>
class DSparkSchedule {
  using SpecSeg = core::StepModel::SpecSeg;
  using SpecAccept = core::StepModel::SpecAccept;
  struct Slot {
    std::vector<int32_t> prompt;
    int requested = 0;
    std::vector<float> confidence;
    std::vector<int> parents;
    SamplingConfig sampling{};
    bool host = false;
  };
  struct Segment {
    int slot, offset, rows, width;
    int branch = -1, branch2 = -1;
    bool native_tree = false;
    NativeTreeMask native_mask{};
  };
  static constexpr bool kTree1 = requires(M &m, const int32_t *t) {
    m.verify_tree(0, t, 7, 0);
    m.accept_tree(0, 2, true);
  };
  static constexpr bool kTree2 = requires(M &m, const int32_t *t) {
    m.verify_tree(0, t, 8, 0, 1);
    m.accept_tree(0, 2, 1);
  };
  static constexpr bool kTreeNative = requires(M &m, const int32_t *t, const NativeTreeMask &mask, const int *path) {
    m.verify_tree_mask(0, t, mask);
    m.accept_tree_path(0, path, 2);
  };
  static constexpr bool kTreeBeamDraft = requires(M &m) {
    { m.draft_beam_tree(0, int32_t{0}, 5, 16) } -> std::same_as<spark::MarkovBeamTree>;
  };

 public:
  DSparkSchedule(M &model, int slots, DSparkOptions opt)
      : m_(model), opt_(std::move(opt)), slots_(slots), varlen_env_(util::env_flag("XEN_DSPARK_VARLEN")) {}

  int limit() const {
    if constexpr (requires { m_.draft_depth(); }) return m_.draft_depth();
    return 0;
  }
  bool trees() const {
    if constexpr (requires { m_.tree_enabled(); })
      return opt_.tree > 0 && opt_.tree_seqs > 0 && m_.tree_enabled();
    return false;
  }
  bool beam_draft_enabled() const {
    if constexpr (requires { m_.beam_tree_enabled(); }) return m_.beam_tree_enabled();
    return true;
  }
  bool varlen_b1() const {
    return opt_.varlen > 0 || (opt_.varlen < 0 && (opt_.tree > 0 || varlen_env_));
  }
  int tree_leaves() const {
    if (!trees()) return 0;
    if constexpr (kTree2) {
      if (opt_.tree == 2 || opt_.tree >= 8) return 2;
    }
    return 1;
  }
  int max_tree_nodes() const {
    if (!trees()) return 0;
    if constexpr (kTreeNative) {
      const int req = opt_.tree <= 2 ? (1 + limit() + opt_.tree) : opt_.tree;
      return std::min({req, NativeTreeMask::kMarkovTreeMax, m_.step_rows_cap()});
    }
    return std::min(m_.step_rows_cap(), 1 + limit() + tree_leaves());
  }
  int max_width() const {
    int w = 1 + limit() + tree_leaves();
    if constexpr (kTreeNative) w = std::max(w, max_tree_nodes());
    return std::min(m_.step_rows_cap(), w);
  }
  const auto &parents(int slot) const { return slots_[slot].parents; }
  const NativeTreeMask &last_tree_mask() const { return last_tree_mask_; }
  const DraftCostNNLS &cost_model() const { return cost_model_; }
  DraftCostNNLS &cost_model() { return cost_model_; }
  void set_sampling(int slot, const SamplingConfig &cfg) { slots_[slot].sampling = cfg; }
  const SamplingConfig &sampling(int slot) const { return slots_[slot].sampling; }
  int optimal_depth(const std::vector<float> &accept_probs, double draft_ms = 0.0) const {
    const int cap = std::min(static_cast<int>(accept_probs.size()), limit());
    return cost_model_.pick_chain_depth(accept_probs.data(), cap, draft_ms);
  }
  int optimal_tree_nodes(const std::vector<float> &cum_probs, double draft_ms = 0.0) const {
    const int cap = std::min(static_cast<int>(cum_probs.size()), max_width());
    return cost_model_.pick_tree_nodes(cum_probs.data(), cap, draft_ms);
  }
  int depth(int sequences) const {
    if (sequences < 1) return 0;
    const int k = sequences <= int(opt_.depths.size()) ? opt_.depths[sequences - 1]
                  : sequences == 1 ? 5 : sequences <= 4 ? 4 : sequences <= 8 ? 3 : large_depth_;
    return std::min(k, limit());
  }
  void begin(int slot) {
    slots_[slot] = {};
    verified_.clear();
  }
  void prompt(int slot, const int32_t *tokens, int n) {
    last_ = slot;
    auto &p = slots_[slot].prompt;
    if (opt_.lookup && depth(1)) p.insert(p.end(), tokens, tokens + n);
  }
  void host_logits() { slots_[last_].host = true; }
  const auto &confidence(int slot) const { return slots_[slot].confidence; }

  std::vector<int32_t> first(int slot, int32_t anchor, int count, int sequences) {
    auto &s = slots_[slot];
    auto prompt = std::move(s.prompt);
    count = std::min(count, depth(sequences));
    if (count <= 0) return {};
    // The engine's lookup starts only after the first verify. Search
    // the completed prompt once, including matches across prefill chunks.
    if (opt_.lookup > 0 && prompt.size() >= static_cast<size_t>(opt_.lookup)) {
      prompt.push_back(anchor);
      const auto suffix = prompt.end() - opt_.lookup;
      auto match = std::find_end(prompt.begin(), prompt.end() - 1, suffix, prompt.end());
      if (match != prompt.end() - 1) {
        match += opt_.lookup;
        return {match, match + std::min<std::ptrdiff_t>(count, prompt.end() - match)};
      }
    }
    if constexpr (kTreeBeamDraft && kTreeNative) {
      if (sequences == 1 && trees() && max_tree_nodes() > 1 && beam_draft_enabled()) {
        return beam_proposals(s, slot, anchor, count);
      }
    }
    auto rows = m_.draft_batch({slot}, {anchor}, count);
    return proposals(s, std::move(rows.front()), count, sequences);
  }

  void verify(const std::vector<SpecSeg> &segs) {
    if (segs.empty() || !depth(1)) throw std::invalid_argument("DSpark requires a nonempty batch");
    verified_.clear();
    tokens_.clear();
    uint32_t seen = 0;
    bool host = false;
    const int k = depth(int(segs.size()));
    const bool unpad = segs.size() == 1 && varlen_b1();
    int bucket = (!unpad && opt_.lookup) ? 1 + k : 1;
    for (const auto &s : segs) {
      if (s.slot < 0 || size_t(s.slot) >= slots_.size() || (seen >> s.slot & 1u) || !s.tokens ||
          s.rows < 1 || s.rows > max_width())
        throw std::invalid_argument("DSpark invalid verify segment");
      seen |= 1u << s.slot;
      host |= slots_[s.slot].host;
      // A shortened tree may have lost one or more trailing alternate rows.
      if (s.parent) {
        if (segs.size() != 1 || !trees() || s.parent[0] != -1)
          throw std::invalid_argument("DSpark invalid tree root");
        if constexpr (kTreeNative) {
          const NativeTreeMask mask = NativeTreeMask::from_parents(s.parent, s.rows);
          last_tree_mask_ = mask;
          if (!mask.is_chain()) {
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree_mask(s.slot, s.tokens, mask);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, -1, -1, true, mask});
            picks_ = m_.tokens(s.rows);
            single_ = true;
            return;
          }
        }
        int chain = 1;
        while (chain < s.rows && s.parent[chain] == chain - 1) ++chain;
        const int leaves = s.rows - chain;
        if (leaves > tree_leaves()) throw std::invalid_argument("DSpark invalid main path");
        for (int i = 0; i < leaves; ++i) {
          const int p = s.parent[chain + i];
          if (p < 0 || p >= chain - 1) throw std::invalid_argument("DSpark invalid tree leaf");
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parent, s.rows);
        if (leaves == 1) {
          if constexpr (kTree1) {
            const int parent = s.parent[chain];
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree(s.slot, s.tokens, s.rows, parent);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, parent, -1});
            picks_ = m_.tokens(s.rows);
            single_ = true;
            return;
          }
        } else if (leaves == 2) {
          if constexpr (kTree2) {
            const int p0 = s.parent[chain], p1 = s.parent[chain + 1];
            const auto t0 = std::chrono::steady_clock::now();
            m_.verify_tree(s.slot, s.tokens, s.rows, p0, p1);
            observe_step_time(s.rows, t0);
            verified_.push_back({s.slot, 0, s.rows, s.rows, p0, p1});
            picks_ = m_.tokens(s.rows);
            single_ = true;
            return;
          }
        }
      }
      if (unpad) {
        bucket = s.rows;
      } else {
        bucket = std::max({bucket, s.rows, 1 + std::min(k, slots_[s.slot].requested)});
      }
      verified_.push_back({s.slot, int(tokens_.size()), s.rows, 0});
      tokens_.insert(tokens_.end(), s.tokens, s.tokens + s.rows);
    }
    // Unpadded B=1 varlen verifies only active tokens (s.rows). Multi-sequence
    // or legacy padded runs keep a shared bucket width bounded by context.
    for (auto &s : verified_) {
      s.width = unpad ? s.rows : int(std::min<int64_t>(bucket, m_.capacity() - m_.position(s.slot)));
      if (s.width < s.rows || static_cast<int64_t>(s.width) > m_.capacity() - m_.position(s.slot))
        throw std::invalid_argument("DSpark verify exceeds context");
    }
    run(host);
  }

  bool verified() const { return !verified_.empty(); }
  void picks(int rows, int32_t *out) const {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark pick count");
    std::copy(picks_.begin(), picks_.end(), out);
  }
  void logits(int rows, std::vector<float> &out) {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark logits count");
    if (single_) {
      const int width = verified_.front().width;
      if (rows == int(verified_.size()) * width || verified_.size() == 1) return m_.logits(rows, out);
      std::vector<float> padded;
      m_.logits(int(verified_.size()) * width, padded);
      const size_t vocab = m_.config().vocab;
      out.resize(rows * vocab);
      for (size_t i = 0; i < verified_.size(); ++i) {
        const auto &s = verified_[i];
        std::copy_n(padded.data() + i * width * vocab, s.rows * vocab, out.data() + s.offset * vocab);
      }
      return;
    }
    if (logits_.empty()) {
      // Only a switch to host logits after a split device-only verify
      // needs the chunks whose logits the last step replaced.
      for (const auto &s : verified_) m_.discard_suffix(s.width, s.slot);
      run(true);
    }
    out = logits_;
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) {
    if (a.empty() || a.size() != verified_.size()) throw std::invalid_argument("DSpark accept batch mismatch");
    std::vector<int> slots, selected;
    std::vector<int32_t> anchors;
    std::vector<std::vector<int32_t>> result(a.size());
    int count = 0, offered = 0, kept = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto &s = verified_[i];
      const auto &p = a[i];
      if (!p.next || p.n < 1 || p.n > s.rows) throw std::invalid_argument("DSpark invalid accepted prefix");
      if (s.native_tree) {
        if constexpr (kTreeNative) {
          std::vector<int> default_path;
          const int *path = p.path;
          if (!path) {
            default_path.resize(static_cast<size_t>(p.n));
            std::iota(default_path.begin(), default_path.end(), 0);
            path = default_path.data();
          }
          if (path[0] != 0) throw std::invalid_argument("DSpark invalid native tree root path");
          for (int j = 1; j < p.n; ++j) {
            if (path[j] <= path[j - 1] || path[j] >= s.rows ||
                s.native_mask.parent[path[j]] != path[j - 1])
              throw std::invalid_argument("DSpark invalid native tree path");
          }
          m_.accept_tree_path(s.slot, path, p.n);
        }
      } else {
        const int chain = s.branch >= 0 ? s.rows - (s.branch2 >= 0 ? 2 : 1) : s.rows;
        int leaf = 0;
        if (s.branch >= 0 && p.path) {
          const int last = p.path[p.n - 1];
          if (last == chain) leaf = 1;
          else if (s.branch2 >= 0 && last == chain + 1) leaf = 2;
        }
        if (s.branch >= 0) {
          const int expected = leaf == 1 ? s.branch + 2 : leaf == 2 ? s.branch2 + 2 : 0;
          if ((leaf == 0 && p.n > chain) || (leaf > 0 && p.n != expected))
            throw std::invalid_argument("DSpark invalid accepted branch");
        }
        for (int j = 0; p.path && j < p.n - int(leaf > 0); ++j)
          if (p.path[j] != j) throw std::invalid_argument("DSpark invalid accepted path");
        if (s.branch >= 0) {
          if (s.branch2 >= 0) {
            if constexpr (kTree2) m_.accept_tree(s.slot, p.n, leaf);
          } else if constexpr (kTree1) {
            m_.accept_tree(s.slot, p.n, leaf == 1);
          }
        } else {
          m_.discard_suffix(s.width - p.n, s.slot);
        }
      }
      if (!slots_[s.slot].confidence.empty()) {
        offered += s.rows - 1;
        kept += p.n - 1;
      }
      slots_[s.slot].requested = 0;
      slots_[s.slot].confidence.clear();
      slots_[s.slot].parents.clear();
      if (p.depth <= 0) continue;  // finished or the engine supplied lookup drafts
      selected.push_back(int(i));
      slots.push_back(s.slot);
      anchors.push_back(p.next[p.n - 1]);
      count = std::max(count, p.depth);
    }
    // Above eight streams, try a third proposal when at least three
    // quarters of the last batch survived. Explicit depths take priority.
    if (a.size() > 8 && offered) large_depth_ = 4 * kept >= 3 * offered ? 3 : 2;
    verified_.clear();
    if (!slots.empty()) {
      count = std::min(count, depth(int(slots.size())));
      if constexpr (kTreeBeamDraft && kTreeNative) {
        if (slots.size() == 1 && trees() && max_tree_nodes() > 1 && beam_draft_enabled()) {
          const int i = selected[0];
          result[i] = beam_proposals(slots_[slots[0]], slots[0], anchors[0], std::min(a[i].depth, count));
          return result;
        }
      }
      auto rows = m_.draft_batch(slots, anchors, count);
      for (size_t j = 0; j < slots.size(); ++j) {
        const int i = selected[j];
        result[i] = proposals(slots_[slots[j]], std::move(rows[j]), std::min(a[i].depth, count), int(slots.size()));
      }
    }
    return result;
  }

 private:
  void observe_step_time(int rows, std::chrono::steady_clock::time_point t0) {
    bool recorded = false;
    if constexpr (requires { m_.step_recorded(); }) recorded = m_.step_recorded();
    if (recorded) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cost_model_.observe(rows, ms);
  }

  std::vector<int32_t> beam_proposals(Slot &s, int slot, int32_t anchor, int count) {
    s.requested = count;
    if constexpr (kTreeBeamDraft && kTreeNative) {
      const int budget = max_tree_nodes();
      const auto tree = m_.draft_beam_tree(slot, anchor, count, budget);
      int keep = tree.count;
      if (keep > 1 && varlen_b1() && cost_model_.calibrated() && opt_.depths.empty()) {
        keep = std::max(2, cost_model_.pick_tree_nodes(tree.cum_prob, keep));
      }
      s.parents.clear();
      s.confidence.clear();
      std::vector<int32_t> out;
      if (keep > 1) {
        s.parents.reserve(static_cast<size_t>(keep));
        s.confidence.reserve(static_cast<size_t>(keep - 1));
        out.reserve(static_cast<size_t>(keep - 1));
        for (int r = 0; r < keep; ++r) s.parents.push_back(static_cast<int>(tree.parent[r]));
        for (int r = 1; r < keep; ++r) {
          out.push_back(tree.ids[r]);
          s.confidence.push_back(tree.step_prob[r]);
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parents.data(), keep);
      }
      return out;
    } else {
      (void)slot;
      (void)anchor;
      return {};
    }
  }

  std::vector<int32_t> proposals(Slot &s, DraftRow row, int count, int sequences) {
    s.requested = count;
    count = std::min(count, int(row.ids.size()));
    for (int j = 0; j < count && j < int(row.confidence.size()); ++j)
      if (opt_.cutoff > 0 && !(row.confidence[j] >= opt_.cutoff)) count = j;
    if (sequences == 1 && varlen_b1() && cost_model_.calibrated() && opt_.depths.empty() &&
        !row.confidence.empty() && count > 0) {
      const int opt_d = cost_model_.pick_chain_depth(row.confidence.data(),
                                                     std::min(count, static_cast<int>(row.confidence.size())));
      count = std::min(count, opt_d);
    }
    row.ids.resize(count);
    if (row.confidence.size() > row.ids.size()) row.confidence.resize(count);
    s.confidence = std::move(row.confidence);
    // Put siblings last so every truncated prefix remains a valid chain or smaller tree.
    const int leaves = sequences == 1 ? std::min(tree_leaves(), max_width() - (count + 1)) : 0;
    if (leaves > 0) {
      auto chosen = select_expected_gain_forks(row.ids, row.alternate, s.confidence, leaves);
      const int found = static_cast<int>(chosen.size());
      // Put the deeper fork first so legacy TreeMask keeps the trailing segment inside row_shape 16.
      if (found == 2 && chosen[0] < chosen[1]) std::swap(chosen[0], chosen[1]);
      if (found > 0) {
        for (int i = 0; i <= count; ++i) s.parents.push_back(i - 1);
        for (int k = 0; k < found; ++k) {
          s.parents.push_back(chosen[k]);
          row.ids.push_back(row.alternate[chosen[k]]);
        }
        last_tree_mask_ = NativeTreeMask::from_parents(s.parents.data(), static_cast<int>(s.parents.size()));
      }
    }
    return std::move(row.ids);
  }

  int verify_cap(int width) const {
    if constexpr (requires { m_.verify_rows_cap(width); }) return m_.verify_rows_cap(width);
    return m_.step_rows_cap();
  }

  void run(bool host) {
    const size_t vocab = m_.config().vocab;
    const int width = verified_.front().width;
    single_ = int(verified_.size()) * width <= verify_cap(width) &&
              std::all_of(verified_.begin(), verified_.end(), [&](const auto &s) { return s.width == width; });
    picks_.resize(tokens_.size());
    logits_.clear();
    if (!single_ && host) logits_.resize(tokens_.size() * vocab);
    std::vector<float> logits;
    std::vector<int> slots;
    std::vector<int32_t> input;
    for (size_t first = 0; first < verified_.size();) {
      const int w = verified_[first].width;
      const int cap = verify_cap(w);
      slots.clear();
      input.clear();
      size_t end = first;
      while (end < verified_.size() && verified_[end].width == w && int(input.size()) + w <= cap) {
        const auto &s = verified_[end++];
        slots.push_back(s.slot);
        input.insert(input.end(), tokens_.begin() + s.offset, tokens_.begin() + s.offset + s.rows);
        input.insert(input.end(), w - s.rows, tokens_[s.offset]);
      }
      const int n = int(input.size());
      if constexpr (requires { m_.preview_verify(0, 0.f, std::vector<int>{}, 1); }) {
        if (single_ && !host && slots.size() > 1) {
          std::vector<int> lengths;
          int requested = 0;
          for (const auto &s : verified_) {
            lengths.push_back(s.rows);
            requested = std::max(requested, slots_[s.slot].requested);
          }
          // The engine may cap depth below the model's policy. Follow
          // its last request. Lookup can still force a wider graph.
          const int policy = depth(int(slots.size()));
          const int next = std::min(requested, policy);
          m_.preview_verify(next, opt_.cutoff, std::move(lengths), opt_.lookup ? policy + 1 : next + 1);
        }
      }
      const auto t0 = std::chrono::steady_clock::now();
      m_.verify_batch(slots, input.data(), w);
      if (slots.size() == 1) observe_step_time(w, t0);
      const auto ids = m_.tokens(n);
      if (!logits_.empty()) m_.logits(n, logits);
      for (size_t i = first; i < end; ++i) {
        const auto &s = verified_[i];
        const auto start = (i - first) * w;
        std::copy_n(ids.data() + start, s.rows, picks_.data() + s.offset);
        if (!logits_.empty())
          std::copy_n(logits.data() + start * vocab, s.rows * vocab, logits_.data() + s.offset * vocab);
      }
      first = end;
    }
  }

  M &m_;
  DSparkOptions opt_;
  std::vector<Slot> slots_;
  bool varlen_env_ = false;
  int last_ = 0, large_depth_ = 2;
  std::vector<Segment> verified_;
  std::vector<int32_t> tokens_, picks_;
  std::vector<float> logits_;
  bool single_ = false;
  NativeTreeMask last_tree_mask_{};
  DraftCostNNLS cost_model_{};
};

}  // namespace xenithium::arch::deepseek41
