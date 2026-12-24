// Changed by khr0za.
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/step_model.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace xenithium::core {

namespace {
using dsec = std::chrono::duration<double>;
constexpr int kTreePathMax = 64;  // a tree row's path tokens (a segment holds <= max_rows rows)

// The leading rows of a draft tree that are a chain: row r's parent is row r - 1 (parents[0] = -1 is the fed token's
// row). At most `rows`, at least 1.
int first_path_rows(const std::vector<int> &parents, int rows) {
  int n = 1;
  while (n < rows && static_cast<size_t>(n) < parents.size() && parents[static_cast<size_t>(n)] == n - 1) ++n;
  return n;
}

void merge(Histogram &to, const Histogram &from) {
  for (int i = 0; i <= Histogram::kBounds; ++i) to.bucket[i] += from.bucket[i];
  to.sum += from.sum;
  to.count += from.count;
}

// Prefill cost per call before the engine has its own samples: a fixed part and a part per row (ms).
constexpr double kPfFixedMs = 29.0, kPfRowMs = 0.32;
constexpr int kPfSamples = 32;
constexpr int kPfQuantum = 64;        // budget rows are a multiple of this
constexpr int kMixedPrefillCap = 256; // hard mixed-load prefill chunk cap while any decode slot is active

// Per-engine cross-session host-RAM REST / SuffixDecoding corpus + ACL 2025 Token Recycling matrix
// (zero VRAM, shared across every request served by the engine, isolated across engine instances).
std::mutex g_corpus_mu;
std::unordered_map<const BatchEngine *, std::shared_ptr<GlobalRamCorpus>> g_engine_corpora;
std::unordered_map<const BatchEngine *, std::shared_ptr<SuffixPrefetcher>> g_engine_prefetchers;

std::shared_ptr<GlobalRamCorpus> engine_corpus(const BatchEngine *eng, bool create) {
  std::lock_guard<std::mutex> lk(g_corpus_mu);
  auto it = g_engine_corpora.find(eng);
  if (it != g_engine_corpora.end()) return it->second;
  if (!create) return nullptr;
  auto c = GlobalRamCorpus::create(GlobalRamCorpus::default_config());
  g_engine_corpora.emplace(eng, c);
  return c;
}

void drop_engine_corpus(const BatchEngine *eng) {
  std::lock_guard<std::mutex> lk(g_corpus_mu);
  g_engine_corpora.erase(eng);
}

std::shared_ptr<SuffixPrefetcher> engine_prefetcher(const BatchEngine *eng, bool create) {
  std::lock_guard<std::mutex> lk(g_corpus_mu);
  auto it = g_engine_prefetchers.find(eng);
  if (it != g_engine_prefetchers.end()) return it->second;
  if (!create) return nullptr;
  auto pf = std::make_shared<SuffixPrefetcher>();
  g_engine_prefetchers.emplace(eng, pf);
  return pf;
}

void drop_engine_prefetcher(const BatchEngine *eng) {
  std::shared_ptr<SuffixPrefetcher> pf;
  {
    std::lock_guard<std::mutex> lk(g_corpus_mu);
    auto it = g_engine_prefetchers.find(eng);
    if (it != g_engine_prefetchers.end()) {
      pf = std::move(it->second);
      g_engine_prefetchers.erase(it);
    }
  }
  if (pf) pf->cancel_and_wait(0);
}

void trim_proposal_to_nodes(SuffixProposal &p, int max_drafts) {
  if (max_drafts <= 0) {
    p = {};
    return;
  }
  const size_t keep = static_cast<size_t>(max_drafts);
  if (p.tokens.size() > keep) p.tokens.resize(keep);
  if (p.scores.size() > keep) p.scores.resize(keep);
  if (p.is_tree()) {
    if (p.parents.size() > keep + 1) p.parents.resize(keep + 1);
    bool chain = true;
    for (size_t j = 1; j < p.parents.size(); ++j)
      if (p.parents[j] != static_cast<int>(j) - 1) {
        chain = false;
        break;
      }
    if (chain) p.parents.clear();
  }
}

struct VerifyPrefetchGuard {
  std::shared_ptr<SuffixPrefetcher> pf;
  uint64_t req_id = 0;
  uint64_t gen = 0;

  void disarm() {
    gen = 0;
    pf.reset();
  }
  ~VerifyPrefetchGuard() {
    if (pf && gen != 0) pf->cancel_and_wait(req_id);
  }
};

// Capability handshake without altering StepModel's vtable in batch_engine.hpp:
// models supporting zero-pad arbitrary per-slot heterogeneous BatchWindow segments (#49)
// return a single zeroed RowClasses sentinel for conf_layouts(0).
bool het_window_supported(const StepModel &m) {
  if (!m.unequal_segments()) return false;
  const auto cap = m.conf_layouts(0);
  return cap.size() == 1 && cap[0].b == 0 && cap[0].k == 0 && cap[0].b2 == 0;
}

// Capability handshake without altering StepModel's vtable in batch_engine.hpp:
// models supporting exact draftless target verify/accept for lookup speculation (XEN_LOOKUP > 0
// without --mtp) return a single sentinel RowClasses{max_verify_rows, 0, tree_flag} for
// conf_layouts(-1), where max_verify_rows >= 2 and tree_flag is 0 (chains only) or 1 (trees too).
int lookup_verify_rows_cap(const StepModel &m) {
  const auto cap = m.conf_layouts(-1);
  if (cap.size() == 1 && cap[0].b >= 2 && cap[0].k == 0 && (cap[0].b2 == 0 || cap[0].b2 == 1))
    return std::min(cap[0].b, 128);
  return 0;
}

bool lookup_verify_tree_supported(const StepModel &m) {
  const auto cap = m.conf_layouts(-1);
  return cap.size() == 1 && cap[0].b >= 2 && cap[0].k == 0 && cap[0].b2 == 1;
}

int lookup_only_rows_for(const StepModel &m, const BatchConfig &cfg) {
  return (cfg.lookup > 0 && m.draft_depth(1) == 0) ? lookup_verify_rows_cap(m) : 0;
}

int lookup_only_seg_cap(const StepModel &m, int lk_rows) {
  const int sm = m.seg_rows_max();
  return sm >= 2 ? std::min(lk_rows, sm) : lk_rows;
}

int64_t lookup_only_kv_ahead(const StepModel &m, int lk_rows) {
  const int lim = lookup_verify_tree_supported(m) ? kTreePathMax : Event::kMaxTokens;
  return static_cast<int64_t>(std::min(lim, lookup_only_seg_cap(m, lk_rows)));
}

int lookup_only_min_match(const BatchConfig &cfg, const SuffixDrafter &sam) {
  const int floor_m = sam.observations() == 0 ? SuffixDrafter::kDraftlessColdMatch : SuffixDrafter::kLongOrder;
  return std::max(cfg.lookup, floor_m);
}

bool lookup_only_rate_ok(const SuffixDrafter &sam, const SuffixProposal &p) {
  if (p.tokens.empty() || p.from_recycling) return false;
  if (sam.observations() < 2) return true;
  if (sam.rate() >= 0.50f) return true;
  return p.from_cursor && p.match_len >= SuffixDrafter::kLaunchSkipMatch && sam.rate() >= 0.35f;
}

int lookup_only_bound_cap(int seg_cap, int64_t pos, int64_t capacity) {
  const int64_t cap_room = std::max<int64_t>(1, capacity - pos);
  const int64_t bound_room = std::max<int64_t>(1, csa_graph_bound(pos + 1) - pos);
  return static_cast<int>(std::min<int64_t>({static_cast<int64_t>(std::max(1, seg_cap)), cap_room, bound_room}));
}

bool trim_draftless_proposal(SuffixProposal &p, int row_cap, bool allow_tree) {
  if (p.tokens.empty()) return false;
  const int max_rows = std::min(row_cap, (allow_tree && p.is_tree()) ? kTreePathMax : Event::kMaxTokens);
  const int raw_rows = 1 + static_cast<int>(p.tokens.size());
  const int q_rows = b1_draftless_verify_rows(raw_rows, max_rows);
  if (q_rows < 2) {
    p = {};
    return false;
  }
  const size_t keep = static_cast<size_t>(q_rows - 1);
  if (p.tokens.size() > keep) p.tokens.resize(keep);
  if (p.scores.size() > keep) p.scores.resize(keep);
  if (allow_tree && p.is_tree()) {
    if (p.parents.size() > keep + 1) p.parents.resize(keep + 1);
    bool chain = true;
    for (size_t j = 1; j < p.parents.size(); ++j)
      if (p.parents[j] != static_cast<int>(j) - 1) {
        chain = false;
        break;
      }
    if (chain) p.parents.clear();
  } else {
    p.parents.clear();
  }
  return !p.tokens.empty();
}

// Grammar-aware draft pruning (#31): inspect an allowed-token bitset in O(1) when
// legal, prune dead drafts before verification, and substitute/chain uniquely forced
// syntax tokens when popcount(allowed) == 1.
struct MaskCheck {
  bool unconstrained = false;
  bool allowed = false;
  int32_t forced = -1;
};

MaskCheck inspect_constraint_mask(const uint64_t *mask, int64_t vocab, int32_t tok) {
  MaskCheck res;
  if (!mask || vocab <= 0) {
    res.unconstrained = true;
    res.allowed = true;
    return res;
  }
  if (tok >= 0 && tok < vocab) {
    const uint64_t word = mask[static_cast<size_t>(tok) >> 6];
    if (((word >> static_cast<unsigned>(tok & 63)) & 1ull) != 0ull) {
      res.allowed = true;
      return res;
    }
  }
  const size_t nwords = static_cast<size_t>((vocab + 63) / 64);
  const unsigned rem = static_cast<unsigned>(vocab & 63);
  const uint64_t last_mask = rem == 0u ? ~0ull : ((1ull << rem) - 1ull);
  int count = 0;
  int32_t only = -1;
  for (size_t w = 0; w < nwords; ++w) {
    uint64_t bits = mask[w];
    if (w + 1 == nwords) bits &= last_mask;
    if (!bits) continue;
    const int pc = std::popcount(bits);
    if (count + pc >= 2) {
      res.forced = -1;
      return res;
    }
    only = static_cast<int32_t>((w << 6) + static_cast<size_t>(std::countr_zero(bits)));
    count += pc;
  }
  if (count == 0) {
    res.unconstrained = true;
    res.allowed = true;
    return res;
  }
  res.forced = only;
  return res;
}

template <class IsStop>
void prune_constrained_drafts(std::vector<int32_t> &drafts, std::vector<int> &tree, std::vector<float> &conf,
                              int &lk_tail, bool &lk_used, TokenConstraint &live, const ConstraintSpec *spec,
                              const std::vector<int32_t> &emitted, int64_t vocab, int max_forced, IsStop &&is_stop_fn) {
  // Constrained requests verify as chains (spec_step disables trees when r.constraint is set):
  // trim any trailing sibling leaves so illegal tree branches are never fed as linear chain rows.
  if (!tree.empty()) {
    const int chain = std::max(0, first_path_rows(tree, 1 + static_cast<int>(drafts.size())) - 1);
    if (chain < static_cast<int>(drafts.size())) drafts.resize(static_cast<size_t>(chain));
    tree.clear();
    if (static_cast<int>(conf.size()) > chain) conf.resize(static_cast<size_t>(chain));
  }
  const int orig = static_cast<int>(drafts.size());
  if (orig == 0 && max_forced <= 0) return;

  auto shrink_meta = [&](int keep, bool clear_all) {
    if (clear_all) {
      conf.clear();
      lk_tail = 0;
      lk_used = false;
      return;
    }
    if (static_cast<int>(conf.size()) > keep) conf.resize(static_cast<size_t>(keep));
    if (lk_tail > 0) {
      const int neural_len = std::max(0, orig - lk_tail);
      lk_tail = keep > neural_len ? (keep - neural_len) : 0;
    }
    if (keep == 0) lk_used = false;
  };

  const int32_t tok0 = orig > 0 ? drafts[0] : -1;
  const MaskCheck m0 = inspect_constraint_mask(live.allowed(), vocab, tok0);
  if (m0.unconstrained) return;

  auto append_forced = [&](TokenConstraint &probe, int32_t first_tok) {
    if (is_stop_fn(first_tok)) return;
    while (static_cast<int>(drafts.size()) < max_forced) {
      const MaskCheck mf = inspect_constraint_mask(probe.allowed(), vocab, -1);
      if (mf.unconstrained || mf.forced < 0) break;
      drafts.push_back(mf.forced);
      probe.accept(mf.forced);
      if (is_stop_fn(mf.forced)) break;
    }
  };

  if (orig == 0) {
    if (m0.forced < 0 || max_forced <= 0) return;
    drafts.push_back(m0.forced);
    if (spec && max_forced > 1 && !is_stop_fn(m0.forced) && emitted.size() <= 4096) {
      auto probe = spec->start();
      for (int32_t t : emitted) probe->accept(t);
      probe->accept(m0.forced);
      append_forced(*probe, m0.forced);
    }
    return;
  }

  if (!m0.allowed) {
    if (m0.forced >= 0 && max_forced > 0) {
      drafts.assign(1, m0.forced);
      shrink_meta(0, true);
      if (spec && max_forced > 1 && !is_stop_fn(m0.forced) && emitted.size() <= 4096) {
        auto probe = spec->start();
        for (int32_t t : emitted) probe->accept(t);
        probe->accept(m0.forced);
        append_forced(*probe, m0.forced);
      }
      return;
    }
    drafts.clear();
    shrink_meta(0, true);
    return;
  }

  if (orig == 1 || !spec || emitted.size() > 4096) return;
  if (is_stop_fn(drafts[0])) {
    drafts.resize(1);
    shrink_meta(1, false);
    return;
  }
  auto probe = spec->start();
  for (int32_t t : emitted) probe->accept(t);
  probe->accept(drafts[0]);
  int keep = 1;
  for (int j = 1; j < orig; ++j) {
    const int32_t dj = drafts[static_cast<size_t>(j)];
    const MaskCheck mj = inspect_constraint_mask(probe->allowed(), vocab, dj);
    if (mj.unconstrained) return;
    if (mj.allowed) {
      probe->accept(dj);
      ++keep;
      if (is_stop_fn(dj)) {
        drafts.resize(static_cast<size_t>(keep));
        shrink_meta(keep, false);
        return;
      }
      continue;
    }
    drafts.resize(static_cast<size_t>(keep));
    shrink_meta(keep, false);
    if (mj.forced >= 0 && keep < max_forced) {
      lk_tail = 0;  // trailing forced grammar tokens must not be attributed to SAM tail stats
      drafts.push_back(mj.forced);
      probe->accept(mj.forced);
      append_forced(*probe, mj.forced);
    }
    return;
  }
}
}  // namespace

// Sampling workers: run fn(i) for i < n on the engine thread plus the workers; returns when all ran.
// An index is claimed together with the job's generation (one atomic word), so a worker that wakes
// late can never run a finished job's function on the next job's indices.
struct BatchEngine::Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, done_cv;
  const std::function<void(size_t)> *fn = nullptr;
  size_t n = 0;
  std::atomic<uint64_t> ticket{0};  // generation << 32 | next index
  size_t done = 0;
  uint64_t gen = 0;
  bool quit = false;

  explicit Pool(int workers) {
    for (int w = 0; w < workers; ++w)
      th.emplace_back([this] {
        uint64_t seen = 0;
        while (true) {
          const std::function<void(size_t)> *f;
          size_t cnt;
          uint64_t g;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = g = gen;
            f = fn;
            cnt = n;
          }
          if (f) run(f, cnt, g);
        }
      });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    for (auto &t : th) t.join();
  }
  void run(const std::function<void(size_t)> *f, size_t cnt, uint64_t g) {
    size_t mine = 0;
    while (true) {
      uint64_t cur = ticket.load();
      if ((cur >> 32) != (g & 0xffffffffu) || (cur & 0xffffffffu) >= cnt) break;
      if (!ticket.compare_exchange_weak(cur, cur + 1)) continue;
      (*f)(static_cast<size_t>(cur & 0xffffffffu));
      ++mine;
    }
    if (mine) {
      std::lock_guard<std::mutex> lk(mu);
      done += mine;
      if (done == n) done_cv.notify_all();
    }
  }
  void operator()(size_t cnt, const std::function<void(size_t)> &f) {
    uint64_t g;
    {
      std::lock_guard<std::mutex> lk(mu);
      fn = &f;
      n = cnt;
      done = 0;
      g = ++gen;
      ticket = (g & 0xffffffffu) << 32;
    }
    cv.notify_all();
    run(&f, cnt, g);
    std::unique_lock<std::mutex> lk(mu);
    done_cv.wait(lk, [&] { return done == n; });
    fn = nullptr;
  }
};

BatchEngine::BatchEngine(StepModel &m, BatchConfig cfg) : m_(m), cfg_(std::move(cfg)) {
  if (cfg_.model.max_model_len <= 0 || cfg_.model.max_model_len > m_.capacity())
    cfg_.model.max_model_len = static_cast<int32_t>(m_.capacity());
  cfg_.model.prompt_logprobs = m_.prompt_logprobs();
  cfg_.model.steering = m_.steering_profiles();
  for (auto &row : step_n_)  // each shape's first steps record its graphs, untimed
    for (int &n : row) n = -kWarmSteps;
  for (auto &a : ver_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : pass_n_)
    for (int &n : a) n = -kWarmSteps;
  for (auto &a : deep_n_)
    for (int &n : a) n = -kWarmSteps;
  for (int &k : cur_k_) k = -1;  // no held layout / depth yet at any sequence count
  for (auto &row : conf_p_)
    for (float &p : row) p = -1.f;
  for (int &d : cur_depth_) d = -1;
  const int slots = std::min(m_.slots(), m_.max_rows());
  stats_.slots = static_cast<uint32_t>(slots);
  for (int s = slots - 1; s >= 0; --s) free_slots_.push_back(s);
  kv_shared_ = m_.kv_pool_tokens() > 0;
  kv_stats();
  pc_.assign(static_cast<size_t>(m_.slots()), SlotCache{});
  pc_on_ = cfg_.prefix_cache && m_.snap_capacity() > 0;  // 
  if (pc_on_) snap_host_bytes_ = m_.snap_host_bytes();
  pc_stats();
  // the snapshot policy switches (BatchConfig::prefix_mark_last ...)
  if (pc_on_ && (cfg_.prefix_mark_last || cfg_.prefix_slot_reserve || cfg_.prefix_fork_unshared) && util::env_flag("XEN_PF_LOG"))
    std::fprintf(stderr, "engine: prefix cache policy: mark at the last call start %d, slot reserve %d, forks reserve unshared pages %d\n",
                 int(cfg_.prefix_mark_last), int(cfg_.prefix_slot_reserve), int(cfg_.prefix_fork_unshared));
  tiers_ = std::max(1, m_.rope_tiers());
  if (cfg_.sample_threads > 1) pool_ = std::make_unique<Pool>(std::min(cfg_.sample_threads, m_.max_rows()) - 1);
}

BatchEngine::~BatchEngine() {
  stop();
  drop_engine_prefetcher(this);
  drop_engine_corpus(this);
  store_.reset();  // its queued copies read the model's memory
  // the prefix cache's snapshots go back to the model (a later engine over the same model would
  // otherwise find its snapshot pool held by this one's)
  if (pc_on_)
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) pc_free_snaps(s);
}

void BatchEngine::start(EventSink *sink) {
  sink_ = sink;
  kv_shared_ = m_.kv_pool_tokens() > 0;  // the pool may have been re-sized since the constructor (kv_fit)
  kv_stats();
  if (!warming_ && !store_) store_open();
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = false;
  }
  thread_ = std::thread([this] { loop(); });
}

// The stop's wait for the KV store's writes (the server ends a stop after 30 s).
constexpr double kStoreFlushS = 20;

void BatchEngine::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (!thread_.joinable()) return;  // stopped before
  thread_.join();
  if (store_ && !store_->flush(kStoreFlushS))
    std::fprintf(stderr, "engine: KV store: the last writes did not end in %.0f s: they are lost\n", kStoreFlushS);
}

void BatchEngine::submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams &params) {
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.waiting++;
  }
  Submit s;
  s.id = id;
  s.prompt = std::move(prompt);
  s.params = params;
  s.t_submit = clock::now();
  if (store_) store_prepare(s);
  {
    std::lock_guard<std::mutex> lk(mu_);
    submits_.push_back(std::move(s));
  }
  cv_.notify_one();
}

void BatchEngine::cancel(uint64_t id) {
  if (cfg_.lookup > 0) {
    if (auto pf = engine_prefetcher(this, false)) pf->cancel(id);
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
  }
  cv_.notify_one();
}

Stats BatchEngine::stats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  Stats s = stats_;
  s.loop_s = loop_clock_.read();
  if (store_) s.kv_store = store_->stats();
  return s;
}

std::vector<SlotInfo> BatchEngine::slots() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return slots_pub_;
}

BatchEngine::ItlStats BatchEngine::itl_stats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return itl_stats_;
}

void BatchEngine::observe_decode_gap(double step_ms) {
  const auto now = clock::now();
  if (last_step_end_ != clock::time_point{}) {
    const double gap_ms = dsec(now - last_step_end_).count() * 1e3;
    const double pf_ms = gap_prefill_ms_;
    const double rs_ms = gap_restore_ms_;
    const bool warn = cfg_.itl_gap_warn_ms > 0 && gap_ms > cfg_.itl_gap_warn_ms;
    const char *cause = "decode";
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++itl_stats_.decode_gaps;
      if (gap_ms > itl_stats_.max_gap_ms) itl_stats_.max_gap_ms = gap_ms;
      if (warn) {
        ++itl_stats_.warnings;
        const double non_step = std::max(0.0, gap_ms - step_ms);
        if (pf_ms >= rs_ms && pf_ms > 0.5 * non_step && pf_ms > 1.0) {
          ++itl_stats_.warn_prefill;
          cause = "prefill";
        } else if (rs_ms > pf_ms && rs_ms > 0.5 * non_step && rs_ms > 1.0) {
          ++itl_stats_.warn_restore;
          cause = "restore";
        } else {
          ++itl_stats_.warn_decode;
          cause = "decode";
        }
      }
    }
    if (warn && cfg_.itl_guard && util::env_flag("XEN_PF_LOG"))
      std::fprintf(stderr, "engine: ITL gap warning %.1f ms (cause=%s, prefill=%.1f ms, restore=%.1f ms, step=%.1f ms)\n",
                   gap_ms, cause, pf_ms, rs_ms, step_ms);
  }
  gap_prefill_ms_ = 0;
  gap_restore_ms_ = 0;
  last_step_end_ = now;
}

LoopClock::Phase BatchEngine::switch_phase(LoopClock::Phase p) {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return loop_clock_.switch_to(p);
}

void BatchEngine::publish_slots() {
  slots_pub_.clear();
  for (const auto &r : active_)
    slots_pub_.push_back({.slot = r->slot,
                          .request_id = r->id,
                          .state = r->prefilled < r->prompt.size() ? SlotState::prefill : SlotState::decode,
                          .context_tokens = r->pos,
                          .prompt_tokens = static_cast<int64_t>(r->prompt_len),
                          .prefilled_tokens = static_cast<int64_t>(std::min(r->prefilled, r->prompt_len))});
  sessions_pub_.clear();
  if (!pc_on_) return;
  const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  for (const auto &r : active_)
    if (!r->params.session_id.empty() && !r->forget)
      sessions_pub_.push_back({.id = r->params.session_id, .tokens = r->pos, .level = CacheSource::cards, .branches = 1, .agent = r->params.agent, .last_used_at_ms = unix_ms});
  for (int slot : free_slots_)
    if (const SlotCache &c = pc_[static_cast<size_t>(slot)]; !c.session.empty() && !c.hist.empty())
      sessions_pub_.push_back({.id = c.session, .tokens = static_cast<int64_t>(c.hist.size()), .level = CacheSource::cards, .branches = 1, .agent = c.agent, .last_used_at_ms = c.last_used_ms});
}

double BatchEngine::warm_up(const std::vector<std::vector<WarmRequest>> &waves) {
  struct Sink final : EventSink {
    std::mutex mu;
    std::condition_variable cv;
    size_t done = 0;
    std::string error;
    void on_events(const Event *e, size_t n) override {
      std::lock_guard<std::mutex> lk(mu);
      for (size_t i = 0; i < n; ++i)
        if (e[i].finish != Finish::none) {
          ++done;
          if (e[i].finish != Finish::length && e[i].finish != Finish::stop && error.empty())
            error = std::string("request ended with ") + finish_name(e[i].finish) + (e[i].error.empty() ? "" : ": " + e[i].error);
        }
      cv.notify_all();
    }
  } sink;
  const auto t0 = clock::now();
  warming_ = true;
  start(&sink);
  uint64_t id = 0;
  size_t want = 0;
  for (const auto &wave : waves) {
    for (const auto &r : wave) submit(++id, r.prompt, r.params);
    want += wave.size();
    std::unique_lock<std::mutex> lk(sink.mu);
    sink.cv.wait(lk, [&] { return sink.done >= want; });
  }
  stop();
  warming_ = false;
  sink_ = nullptr;
  pc_clear();  // the scratch requests' sequences are not kept (the pool may be re-sized next: kv_fit)
  if (auto corpus = engine_corpus(this, false)) corpus->clear();
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    const uint32_t slots = stats_.slots;
    stats_ = Stats{};
    stats_.slots = slots;
    itl_stats_ = ItlStats{};
    loop_clock_ = LoopClock{};  // the warm-up's time is not serving time
    slots_pub_.clear();
  }
  kv_stats();
  pc_stats();
  pf_samples_.clear();
  pf_skipped_ = false;
  pf_credit_ms_ = 0;
  pf_loop_t_ = clock::time_point{};
  last_step_end_ = clock::time_point{};
  gap_prefill_ms_ = 0;
  gap_restore_ms_ = 0;
  cohort_prefill_ = false;
  cohort_max_id_ = 0;
  last_lone_id_ = 0;
  step_ms_.clear();
  recent_steps_ = 0;
  log_prefill_tokens_ = 0;
  log_prefill_s_ = 0;
  log_prefill_calls_ = 0;
  // The adaptive depth learns from the served requests only: back to the constructor's state (the EMAs with their counts).
  for (auto &row : step_n_) std::ranges::fill(row, -kWarmSteps);
  for (auto &row : ver_n_) std::ranges::fill(row, -kWarmSteps);
  for (auto &row : pass_n_) std::ranges::fill(row, -kWarmSteps);
  for (auto &row : deep_n_) std::ranges::fill(row, -kWarmSteps);
  for (auto &row : spec_ms_) std::ranges::fill(row, 0.0);
  for (auto &row : ver_ms_) std::ranges::fill(row, 0.0);
  for (auto &row : pass_ms_) std::ranges::fill(row, 0.0);
  for (auto &row : deep_ms_) std::ranges::fill(row, 0.0);
  for (auto &row : conf_p_) std::ranges::fill(row, -1.f);
  std::ranges::fill(glob_p_, -1.f);
  std::ranges::fill(cur_depth_, -1);
  std::ranges::fill(cur_k_, -1);
  std::ranges::fill(cur_d_, 0);
  std::ranges::fill(cur_k2_, 0);
  std::ranges::fill(cur_d2_, 0);
  if (!sink.error.empty()) throw std::runtime_error("warm-up: " + sink.error);
  return dsec(clock::now() - t0).count() * 1e3;
}

void BatchEngine::parallel(size_t n, const std::function<void(size_t)> &fn) {
  if (n == 0) return;
  if (!pool_ || n == 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  (*pool_)(n, fn);
}

void BatchEngine::record_prefill(int rows, double ms) {
  // A call over 3x its prediction is a first use (a shape's first launch, a page fault), not the cost: one such sample
  // stays out of the fit (as spec_step's step times). The next one is taken whatever it is, so a cost that did change
  // is learnt from its second call.
  if (!pf_samples_.empty() && !pf_skipped_) {
    const auto [a, b] = pf_fit();
    if (ms > 3 * (a + b * rows)) {
      pf_skipped_ = true;
      return;
    }
  }
  pf_skipped_ = false;
  pf_samples_.push_back({rows, ms});
  if (pf_samples_.size() > kPfSamples) pf_samples_.pop_front();
}

int BatchEngine::budget_rows() const {
  const int chunk = m_.prefill_chunk();
  if (cfg_.prefill_stall_ms <= 0) return chunk;
  const auto [a, b] = pf_fit();
  const double rows = (cfg_.prefill_stall_ms - a) / b;
  int r = static_cast<int>(rows) / kPfQuantum * kPfQuantum;
  return std::clamp(r, std::min(kPfQuantum, chunk), chunk);
}

void BatchEngine::note_step_ms(double ms) {
  recent_step_ms_[recent_steps_ % kRecentSteps] = ms;
  ++recent_steps_;
}

double BatchEngine::recent_step_ms() const {
  const size_t n = std::min(recent_steps_, kRecentSteps);
  if (n == 0) return 0;
  std::array<double, kRecentSteps> v = recent_step_ms_;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n / 2), v.begin() + static_cast<std::ptrdiff_t>(n));
  return v[n / 2];
}

double BatchEngine::prefill_part_budget_ms(double share) const {
  if (cfg_.prefill_part_ms <= 0) return 0;
  const double part = std::max(cfg_.prefill_part_ms, recent_step_ms());
  // One decode step runs between two parts, so a share above a half needs parts longer than a step.
  return cfg_.prefill_share_max > 0 && share > 0.5 && share < 1 ? part * share / (1 - share) : part;
}

std::pair<double, double> BatchEngine::pf_fit() const {
  // fit ms = a + b rows to the recent calls (least squares); one distinct size scales the defaults
  double a = kPfFixedMs, b = kPfRowMs;
  if (!pf_samples_.empty()) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int lo = std::numeric_limits<int>::max(), hi = 0;
    for (const auto &[r, t] : pf_samples_) {
      sx += r, sy += t, sxx += static_cast<double>(r) * r, sxy += r * t;
      lo = std::min(lo, r), hi = std::max(hi, r);
    }
    const double n = static_cast<double>(pf_samples_.size());
    const double var = sxx - sx * sx / n;
    if (hi - lo >= kPfQuantum && var > 0) {
      b = (sxy - sx * sy / n) / var;
      a = (sy - b * sx) / n;
    }
    if (!(hi - lo >= kPfQuantum && var > 0) || b <= 0.01 || a < 0) {
      // one size seen: the default per-row cost, scaled to the observed calls when they are large
      // enough to say something about it; the fixed part is what is left of the mean call
      const double mr = sx / n, mt = sy / n;
      b = kPfRowMs * (mr >= 2 * kPfQuantum ? mt / (kPfFixedMs + kPfRowMs * mr) : 1.0);
      a = std::max(0.0, mt - b * mr);
    }
  }
  return {a, b};
}

bool BatchEngine::is_stop(const Req &r, int32_t tok) const {
  const auto &st = r.params.stop_token_ids;
  if (std::find(st.begin(), st.end(), tok) != st.end()) return true;
  if (r.params.ignore_eos) return false;
  return std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), tok) != cfg_.eos_ids.end();
}

Finish BatchEngine::emit(Req &r, int32_t tok, TokenLogprob *lp, Event &ev) {
  if (lp) ev.logprobs.push_back(std::move(*lp));
  if (r.sampler) r.sampler->accept(tok);
  if (r.constraint) r.constraint->accept(tok);
  if (ev.n >= Event::kMaxTokens) throw std::logic_error("batch engine: a step kept more tokens than Event::kMaxTokens");
  ev.tokens[ev.n++] = tok;
  if (r.sam) {
    sam_sync(r);
    r.sam->push(tok);
  }
  if (kv_shared_ || pc_on_ || tiers_ > 1 || r.constraint) r.out.push_back(tok);  // a preempted request re-prefills them; the parked history / grammar replay
  if (r.generated == 0) r.t_first = clock::now();
  ++r.generated;
  r.next = tok;
  if (is_stop(r, tok)) {
    ev.stop_token = true;
    return Finish::stop;
  }
  if (r.generated >= r.params.max_tokens) return Finish::length;
  if (r.pos >= m_.capacity()) return Finish::length;  // no position left to feed it
  return Finish::none;
}

void BatchEngine::publish_early(std::vector<Event> &evs) {
  if (evs.empty()) return;
  if (sink_) sink_->on_events(evs.data(), evs.size());
}

void BatchEngine::device_lps(const std::vector<const Req *> &reqs, const int32_t *toks, std::vector<TokenLogprob> &lps) {
  std::vector<int32_t> t(reqs.size(), -1);
  int top = -1;
  for (size_t i = 0; i < reqs.size(); ++i)
    if (reqs[i]) {
      t[i] = toks[i];
      top = std::max(top, reqs[i]->params.logprobs);
    }
  lps.assign(reqs.size(), TokenLogprob{});
  if (top < 0) return;
  m_.row_logprobs(static_cast<int>(reqs.size()), t.data(), top, lps.data());
  for (size_t i = 0; i < reqs.size(); ++i)  // each request its own count (a prefix of the best first list)
    if (reqs[i] && lps[i].top.size() > static_cast<size_t>(reqs[i]->params.logprobs)) lps[i].top.resize(static_cast<size_t>(reqs[i]->params.logprobs));
}

void BatchEngine::sample_rows(std::vector<Pick> &picks) {
  parallel(picks.size(), [&](size_t i) {
    Pick &p = picks[i];
    Req &r = *p.r;
    if (p.cn > 0) {  // candidates (no mask, no logprobs); -1 = nothing finite kept: the full row decides below
      p.tok = r.sampler->sample_cands(p.cid, p.cval, p.cn);
      return;
    }
    const uint64_t *allowed = r.constraint ? r.constraint->allowed() : nullptr;
    if (r.sampler) p.tok = r.sampler->sample(p.row, m_.vocab(), nullptr, 0, allowed);
    if (r.params.logprobs >= 0) {
      Sampler::raw_logprobs(p.row, m_.vocab(), p.tok, r.params.logprobs, p.lp);
      p.has_lp = true;
    }
  });
}

int BatchEngine::cands_for(const std::vector<const Req *> &reqs) const {
  const int tmax = m_.cand_tiles();
  if (tmax <= 0) return 0;
  int T = 0;
  for (const Req *r : reqs) {
    if (!r->host) continue;
    // logprobs of a candidate row come from the model's records (device_logprobs)
    const bool lp_ok = r->params.logprobs < 0 || (m_.device_logprobs() && r->params.logprobs <= kDevLpTop);
    if (!r->sampler || r->constraint || !lp_ok || !r->sampler->cands_ok(tmax)) return 0;
    T = std::max(T, r->params.top_k);
  }
  return T;
}

void BatchEngine::spec_step(const std::vector<size_t> &dec_in, std::vector<std::pair<size_t, Finish>> &done, uint64_t &gen_add) {
  const int N = static_cast<int>(dec_in.size());
  const auto t_step = clock::now();  // the step's time per (sequences, rows per sequence)
  for (size_t i : dec_in) ++active_[i]->dec_steps, active_[i]->dec_peers += static_cast<uint64_t>(N - 1);
  std::vector<size_t> dec = dec_in;
  std::vector<int> rr(static_cast<size_t>(N)), off(static_cast<size_t>(N));  // rows and first row of each segment
  int sr = 1;
  const bool uneq = unequal_on();
  const bool het_win = uneq && het_window_supported(m_);
  const int lk_only_rows = lookup_only_rows_for(m_, cfg_);
  const bool lk_only = lk_only_rows >= 2;
  const bool lk_only_tree = lk_only && lookup_verify_tree_supported(m_);
  const int lk_only_seg_max = lk_only ? lookup_only_seg_cap(m_, lk_only_rows) : 0;
  if (!uneq) {
    if (lk_only) {
      // Draftless lookup-only verification (XEN_LOOKUP > 0 without --mtp): pack up to the
      // shortest held lookup chain (or B=1 exact canonical zero-pad verify shape).
      const int row_lim = std::min(lk_only_seg_max, std::max(1, lk_only_rows / N));
      sr = std::min(row_lim, N == 1 && lk_only_tree ? kTreePathMax : Event::kMaxTokens);
      for (size_t i : dec) {
        const Req &r = *active_[i];
        const int req_lim = r.tree.empty() ? std::min(sr, Event::kMaxTokens) : sr;
        sr = std::min<int>(req_lim, 1 + static_cast<int>(r.drafts.size()));
        sr = static_cast<int>(std::min<int64_t>(sr, std::max<int64_t>(1, m_.capacity() - r.pos)));
      }
      sr = std::max(1, sr);
      if (N == 1 && sr > 1) {
        const Req &r0 = *active_[dec[0]];
        const int lim = lookup_only_bound_cap(row_lim, r0.pos, m_.capacity());
        sr = b1_draftless_verify_rows(sr, lim);
      }
      std::fill(rr.begin(), rr.end(), sr);
    } else {
      // rows per segment: the fed token + the drafts the step's shape allows, as many as every request
      // has (segments are the same size) and as fit in each one's capacity
      sr = 1 + (N == 1 ? std::max(eff_draft_depth(1), m_.wide_depth()) : eff_draft_depth(N));  // a held wide block
      for (size_t i : dec) {
        const Req &r = *active_[i];
        sr = std::min<int>(sr, 1 + static_cast<int>(r.drafts.size()));
        sr = static_cast<int>(std::min<int64_t>(sr, std::max<int64_t>(1, m_.capacity() - r.pos)));
      }
      sr = std::max(1, std::min(sr, m_.step_rows_at(N) / N));
      std::fill(rr.begin(), rr.end(), sr);
    }
  } else if (het_win) {
    // Zero-pad heterogeneous per-slot BatchWindow (#49): each slot packs its exact held
    // valid drafts (1 + d[k]) with zero inter-slot padding instead of demoting shorter
    // segments to 1 row. When total rows exceed R = step_rows_at(N) (<= 64), trim one
    // draft at a time from the lowest marginal expected-token gain (exact concave dual).
    const int R = lk_only ? lk_only_rows : m_.step_rows_at(N);
    const int seg_cap = std::min(R, lk_only ? lk_only_seg_max : m_.seg_rows_max());
    int total = 0;
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      const int r_cap = r.tree.empty() ? std::min(seg_cap, Event::kMaxTokens) : seg_cap;
      const int room = static_cast<int>(std::min<int64_t>(r_cap, std::max<int64_t>(1, m_.capacity() - r.pos)));
      const int d = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(r.drafts.size()), std::max<int64_t>(0, room - 1)));
      rr[static_cast<size_t>(k)] = 1 + d;
      total += rr[static_cast<size_t>(k)];
    }
    // Below R the cut goes on (several requests, not on an exploring step) and the rows with the most expected
    // tokens per ms run: drafts of every source (the drafter, a suffix match) pay for their rows here.
    const bool gate = N > 1 && N <= kSeqMax && !lk_only && !explore_now_ && !m_.depth_fixed(N) && m_.spec_cost_rows(N, N, true) > 0;
    bool drafting = false;
    double tok = N, best_tps = -1;
    std::vector<int> best_rr;
    for (int k = 0; k < N && gate; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      drafting |= !r.lk_used && !r.drafts.empty();
      for (int d = 1; d < rr[static_cast<size_t>(k)]; ++d) tok += row_gain(r, d, r.lk_used);
    }
    for (;;) {
      if (gate && total <= R)
        if (const double ms = het_step_ms(N, total, drafting); ms > 0 && tok / ms > best_tps) best_tps = tok / ms, best_rr = rr;
      if (total <= (gate ? N : R)) break;
      int w = -1;
      double w_gain = 0.0;
      for (int k = 0; k < N; ++k) {
        if (rr[static_cast<size_t>(k)] <= 1) continue;
        const Req &r = *active_[dec[static_cast<size_t>(k)]];
        const int cur_d = rr[static_cast<size_t>(k)] - 1;
        const double g = row_gain(r, cur_d, r.lk_used);
        if (w < 0 || g < w_gain) {
          w = k;
          w_gain = g;
        }
      }
      if (w < 0) break;
      --rr[static_cast<size_t>(w)];
      --total;
      tok -= w_gain;
    }
    if (!best_rr.empty()) rr = std::move(best_rr);
    // Keep active slot ordering stable across steps in zero-pad BatchWindow mode so PP2 microbatch 0
    // retains stable slot membership when draft lengths vary across slots.
    // Keep B=1 variable lookup proposals on exact canonical zero-pad verify buckets (and quantized draftless buckets).
    if (N == 1 && lk_only && rr[0] > 1) {
      const Req &r0 = *active_[dec[0]];
      rr[0] = b1_draftless_verify_rows(rr[0], lookup_only_bound_cap(seg_cap, r0.pos, m_.capacity()));
    } else if (N == 1 && active_[dec[0]]->lk_used && rr[0] > 6) {
      rr[0] = b1_verify_rows_floor(rr[0], seg_cap);
    }
    sr = *std::max_element(rr.begin(), rr.end());
  } else {
    // Unequal segments. A request carries its drafts (the layout pick_layout chose at the last accept: B - 1 drafts
    // or none); the drafting ones first with B rows each, the rest one row (StepModel::unequal_segments); a request
    // with fewer drafts than B - 1 (its capacity, a fresh prompt's first drafts) runs one row, and the lowest-yield
    // drafting requests drop theirs while the rows exceed step_rows_at(N).
    // Two classes (StepModel::unequal_classes; pick_deep's layouts): the rest B2 rows each, 1 <= B2 < B.
    std::vector<int> d(static_cast<size_t>(N)), room(static_cast<size_t>(N));
    const int R = lk_only ? lk_only_rows : m_.step_rows_at(N);
    const int seg_lim = lk_only ? std::min(R, lk_only_seg_max) : R;
    int B = 1;
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      const int r_cap = (lk_only && r.tree.empty()) ? std::min(seg_lim, Event::kMaxTokens) : seg_lim;
      room[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(r_cap, std::max<int64_t>(1, m_.capacity() - r.pos)));  // rows its capacity takes
      d[static_cast<size_t>(k)] = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(r.drafts.size()), std::max<int64_t>(0, room[static_cast<size_t>(k)] - 1)));
      B = std::max(B, 1 + d[static_cast<size_t>(k)]);
    }
    B = std::min(B, seg_lim);
    // rows per request at segment sizes (b, b2): b for those holding b - 1 drafts or more (a request's drafts are a chain:
    // it may run fewer of them), b2 for the rest (one row; two classes: a request holding fewer than b2 - 1 drafts pads
    // its rows with its fed token, drafts like any other that are right by chance only); while the rows exceed
    // R, the b-row request with the fewest expected tokens runs b2 rows. -1: b2 rows do not fit (the step's rows
    // or a request's capacity).
    auto lay = [&](int b, int b2, std::vector<int> &out) {
      int total = 0;
      for (int k = 0; k < N; ++k) {
        total += out[static_cast<size_t>(k)] = d[static_cast<size_t>(k)] >= b - 1 && b > 1 ? b : b2;
        if (out[static_cast<size_t>(k)] > room[static_cast<size_t>(k)]) return -1;
      }
      while (total > R) {
        int w = -1;
        double wv = 0;
        for (int k = 0; k < N; ++k)
          if (out[static_cast<size_t>(k)] > b2) {
            const double v = expected_tokens(*active_[dec[static_cast<size_t>(k)]], b - 1);
            if (w < 0 || v < wv) w = k, wv = v;
          }
        if (w < 0) return b2 > 1 ? -1 : total;
        total -= out[static_cast<size_t>(w)] - b2;
        out[static_cast<size_t>(w)] = b2;
      }
      return total;
    };
    lay(B, 1, rr);
    // rows by the drafts' confidence (BatchConfig::conf_rows): the model's layout of the most expected tokens per ms;
    // else the cost search below
    const bool by_conf = cfg_.conf_rows && conf_layout(dec, d, rr);
    // B = the most drafts any request holds demotes the requests holding fewer to one row (a request that
    // joined at another sequence count, 1 x 8 + 1 x 1 at 2 streams). With the model's cost, (B, B2) are the segment
    // sizes among the held draft counts with the most expected tokens per ms of the verify (the drafter pass follows
    // either way).
    if (!by_conf && B > 2 && m_.spec_cost_rows(N, N, true) > 0) {
      auto value = [&](const std::vector<int> &x, int total) {
        double tok = 0;
        for (int k = 0; k < N; ++k) tok += expected_tokens(*active_[dec[static_cast<size_t>(k)]], std::min(d[static_cast<size_t>(k)], x[static_cast<size_t>(k)] - 1));
        const double ms = m_.spec_cost_rows(N, total, true);
        return ms > 0 ? tok / ms : 0.0;
      };
      int tb = 0;
      for (int k = 0; k < N; ++k) tb += rr[static_cast<size_t>(k)];
      double best = value(rr, tb);
      std::vector<int> x(static_cast<size_t>(N));
      const bool classes = m_.unequal_classes();
      for (int k = -1; k < N; ++k) {  // b: B, then each held count below it
        const int b = k < 0 ? B : 1 + d[static_cast<size_t>(k)];
        if (b < 2 || (k >= 0 && b >= B)) continue;
        for (int b2 = 1; b2 < (classes ? b : 2); ++b2) {  // b2: one row, then (two classes) every size below b
          if (k < 0 && b2 == 1) continue;  // (B, 1): rr
          const int t = lay(b, b2, x);
          if (t < 0) continue;
          const double v = value(x, t);
          if (v > best * (1 + 1e-9)) best = v, rr = x;
        }
      }
    }
    // the widest segments first (stable: the others keep their order)
    const int rmax = *std::max_element(rr.begin(), rr.end());
    std::vector<int> ord(static_cast<size_t>(N));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_partition(ord.begin(), ord.end(), [&](int k) { return rr[static_cast<size_t>(k)] == rmax && rmax > 1; });
    std::vector<size_t> dec2;
    std::vector<int> rr2;
    for (int k : ord) dec2.push_back(dec[static_cast<size_t>(k)]), rr2.push_back(rr[static_cast<size_t>(k)]);
    dec = std::move(dec2), rr = std::move(rr2);
    if (lk_only && N == 1 && rr[0] > 1) {
      const Req &r0 = *active_[dec[0]];
      rr[0] = b1_draftless_verify_rows(rr[0], lookup_only_bound_cap(seg_lim, r0.pos, m_.capacity()));
    }
    sr = rr[0];
  }
  int rows = 0;
  for (int k = 0; k < N; ++k) off[static_cast<size_t>(k)] = rows, rows += rr[static_cast<size_t>(k)];
  // a segment's rows that carry its request's drafts (a padded segment of the second class has fewer than its rows)
  std::vector<int> rv(static_cast<size_t>(N));
  for (int k = 0; k < N; ++k) rv[static_cast<size_t>(k)] = std::min(rr[static_cast<size_t>(k)], 1 + static_cast<int>(active_[dec[static_cast<size_t>(k)]]->drafts.size()));
  // where the model cannot verify trees in this step (StepModel::verifies_trees), a request's tree
  // goes as its first path: the rows past it are padding, as a padded segment's
  bool held_tree = false;
  for (int k = 0; k < N; ++k) held_tree |= !active_[dec[static_cast<size_t>(k)]]->tree.empty();
  bool step_trees = true;
  if (held_tree) {
    std::vector<int> step_slots(static_cast<size_t>(N));
    for (int k = 0; k < N; ++k) step_slots[static_cast<size_t>(k)] = active_[dec[static_cast<size_t>(k)]]->slot;
    step_trees = m_.verifies_trees(step_slots, rr);
  }
  if (!step_trees) {
    bool shrunk = false;
    for (int k = 0; k < N; ++k) {
      const std::vector<int> &parents = active_[dec[static_cast<size_t>(k)]]->tree;
      if (!parents.empty()) {
        rv[static_cast<size_t>(k)] = first_path_rows(parents, rv[static_cast<size_t>(k)]);
        if ((het_win || lk_only) && rr[static_cast<size_t>(k)] != rv[static_cast<size_t>(k)]) {
          rr[static_cast<size_t>(k)] = rv[static_cast<size_t>(k)];
          shrunk = true;
        }
      }
    }
    if (shrunk) {
      if (N == 1 && lk_only && rr[0] > 1) {
        const Req &r0 = *active_[dec[0]];
        rr[0] = b1_draftless_verify_rows(rr[0], lookup_only_bound_cap(rr[0], r0.pos, m_.capacity()));
        rv[0] = rr[0];
      } else if (N == 1 && het_win && rr[0] > 6) {
        rr[0] = b1_verify_rows_floor(rr[0], rr[0]);
        rv[0] = rr[0];
      }
      rows = 0;
      for (int k = 0; k < N; ++k) off[static_cast<size_t>(k)] = rows, rows += rr[static_cast<size_t>(k)];
      sr = *std::max_element(rr.begin(), rr.end());
    }
  }
  std::vector<int32_t> toks(static_cast<size_t>(rows));
  std::vector<StepModel::SpecSeg> segs;
  bool host = false;
  // a request whose drafts are a tree verifies it as one, in a step of any number of sequences (the model drafts
  // trees only where it verifies them): a greedy request, and a sampled one too (the walk takes the sampler's draw
  // at each row: the draws a chain would make along the same tokens); constrained requests and the lookup's drafts
  // verify as a chain (exact either way, the rows of a chain follow the tokens before them)
  std::vector<uint8_t> is_tree(static_cast<size_t>(N), 0);
  std::vector<int> paths(static_cast<size_t>(rows), 0);
  for (int k = 0; k < N; ++k) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    t[0] = r.next;
    for (int j = 1; j < rr[static_cast<size_t>(k)]; ++j) t[j] = j < rv[static_cast<size_t>(k)] ? r.drafts[static_cast<size_t>(j - 1)] : t[0];
    const bool tree = step_trees && rr[static_cast<size_t>(k)] > 1 && !r.constraint &&
                      r.tree.size() >= static_cast<size_t>(rr[static_cast<size_t>(k)]);  // (a prefix of the tree's rows)
    is_tree[static_cast<size_t>(k)] = tree;
    segs.push_back({r.slot, t, rr[static_cast<size_t>(k)], tree ? r.tree.data() : nullptr});
    host |= r.host;
  }
  // Zero-exposed-latency host GlobalRamCorpus prefetch overlapped with GPU target verify (13-24 ms).
  VerifyPrefetchGuard pf_guard;
  if (cfg_.lookup > 0 && N == 1 && !lk_only && rr[0] >= 1 && rr[0] <= VerifyPrefetchJob::kMaxRows) {
    Req &r0 = *active_[dec[0]];
    if (r0.sam && !r0.constraint) {
      sam_sync(r0);
      const auto &corp = r0.sam->corpus();
      const auto &hist = r0.sam->history();
      if (corp && !hist.empty()) {
        VerifyPrefetchJob job;
        job.request_id = r0.id;
        job.base_pos = r0.pos;
        const size_t tlen = std::min<size_t>(hist.size(), static_cast<size_t>(GlobalRamCorpus::kMaxMatch));
        job.tail_len = static_cast<int>(tlen);
        std::copy_n(hist.data() + (hist.size() - tlen), tlen, job.tail.data());
        job.rows = rr[0];
        const int32_t *t0 = toks.data() + off[0];
        for (int r = 0; r < rr[0]; ++r) {
          job.seg_tokens[static_cast<size_t>(r)] = t0[r];
          job.seg_parents[static_cast<size_t>(r)] =
              static_cast<int8_t>(is_tree[0] ? r0.tree[static_cast<size_t>(r)] : (r - 1));
        }
        job.min_match = sam_min_match();
        job.max_cont = SuffixDrafter::kBeamFusionMaxNodes - 1;
        job.vocab_limit = static_cast<int32_t>(m_.vocab());
        job.corpus = corp;
        if (auto pf = engine_prefetcher(this, true)) {
          const uint64_t g = pf->submit(std::move(job));
          if (g != 0) {
            pf_guard.pf = std::move(pf);
            pf_guard.req_id = r0.id;
            pf_guard.gen = g;
          }
        }
      }
    }
  }
  m_.verify(segs);
  std::vector<int32_t> dev(static_cast<size_t>(rows));
  m_.picks(rows, dev.data());
  // when every host request reads only its top_k, each row's candidates (both cards' top T tiles) instead of the
  // whole rows; cn = candidates per row, 0 = full rows in logits_
  int cn = 0;
  if (host) {
    std::vector<const Req *> hr;
    for (int k = 0; k < N; ++k) hr.push_back(active_[dec[static_cast<size_t>(k)]].get());
    if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(rows, T, cand_ids_, cand_vals_);
    else m_.logits(rows, logits_);
  }
  // device logprobs: every row of a greedy request that wants them (its token there is the pick)
  std::vector<TokenLogprob> dlp;
  bool any_dlp = false;
  {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    for (int k = 0; k < N; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      if (!r.host && r.params.logprobs >= 0)
        for (int j = 0; j < rr[static_cast<size_t>(k)]; ++j) lr[static_cast<size_t>(off[static_cast<size_t>(k)] + j)] = &r, any_dlp = true;
    }
    if (any_dlp) device_lps(lr, dev.data(), dlp);
  }
  const auto V = static_cast<size_t>(m_.vocab());
  // every verify row of a sampled request is prepared at once (its kept set, as if the drafts before it were
  // accepted: the only case in which the chain below reads it) instead of one row after the other; the draws stay
  // in order on its RNG (the same tokens). A row that a constraint limits keeps the row-by-row path (its mask follows the
  // grammar state). The token-independent half of a host row's logprobs too.
  std::vector<uint8_t> prepared(static_cast<size_t>(N), 0), lp_ready(static_cast<size_t>(N), 0);
  auto prepare_all = [&] {
    std::vector<std::pair<int, int>> jobs;
    for (int k = 0; k < N; ++k) {
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      prepared[static_cast<size_t>(k)] = lp_ready[static_cast<size_t>(k)] = 0;
      if (!r.host) continue;
      prepared[static_cast<size_t>(k)] = r.sampler && !(r.constraint && r.constraint->allowed());
      lp_ready[static_cast<size_t>(k)] = r.params.logprobs >= 0;
      if (!prepared[static_cast<size_t>(k)] && !lp_ready[static_cast<size_t>(k)]) continue;
      const int rk = rr[static_cast<size_t>(k)];
      if (r.prep.size() < static_cast<size_t>(rk)) r.prep.resize(static_cast<size_t>(rk));
      if (r.prep_lp.size() < static_cast<size_t>(rk)) r.prep_lp.resize(static_cast<size_t>(rk));
      for (int j = 0; j < rk; ++j) jobs.push_back({k, j});
    }
    parallel(jobs.size(), [&](size_t q) {
      const auto [k, j] = jobs[q];
      Req &r = *active_[dec[static_cast<size_t>(k)]];
      const size_t row_i = static_cast<size_t>(off[static_cast<size_t>(k)]) + static_cast<size_t>(j);
      if (cn > 0) {  // every host request here is a plain top_k sampler (cands_for)
        r.sampler->prepare_cands(cand_ids_.data() + row_i * cn, cand_vals_.data() + row_i * cn, cn, r.prep[static_cast<size_t>(j)]);
        return;
      }
      const float *row = logits_.data() + row_i * V;
      const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
      if (prepared[static_cast<size_t>(k)] && is_tree[static_cast<size_t>(k)]) {  // a tree row follows its path's tokens
        int32_t path[kTreePathMax];
        int d = 0;
        for (int x = j; x > 0 && d < kTreePathMax; x = r.tree[static_cast<size_t>(x)]) path[d++] = t[x];
        std::reverse(path, path + d);
        r.sampler->prepare_row(row, m_.vocab(), path, d, r.prep[static_cast<size_t>(j)]);
      } else if (prepared[static_cast<size_t>(k)]) {
        r.sampler->prepare_row(row, m_.vocab(), t + 1, j, r.prep[static_cast<size_t>(j)]);
      }
      if (lp_ready[static_cast<size_t>(k)]) Sampler::raw_logprob_stats(row, m_.vocab(), r.params.logprobs, r.prep_lp[static_cast<size_t>(j)]);
    });
  };
  if (host && (rows > N || cn > 0)) prepare_all();
  if (cn > 0) {  // a kept set left empty (every candidate -inf) is decided on the full row: fetch it and prepare again
    bool empty = false;
    for (int k = 0; k < N && !empty; ++k) {
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      for (int j = 0; r.host && j < rr[static_cast<size_t>(k)]; ++j) empty |= r.prep[static_cast<size_t>(j)].idx.empty() && r.prep[static_cast<size_t>(j)].pick < 0;
    }
    if (empty) {
      cn = 0;
      m_.logits(rows, logits_);
      if (rows > N) prepare_all();
      else std::fill(prepared.begin(), prepared.end(), 0);
    }
  }
  std::vector<int32_t> next(static_cast<size_t>(rows));
  std::vector<StepModel::SpecAccept> acc(static_cast<size_t>(N));
  std::vector<Finish> fin(static_cast<size_t>(N), Finish::none);
  std::vector<Event> evs(static_cast<size_t>(N));
  std::vector<std::vector<Event>> overflow_evs(static_cast<size_t>(N));
  // a candidate row's logprobs, scored once its token is drawn: (event packet index, event index, row, token)
  struct LpLater {
    int ev_idx;
    size_t at;
    size_t row;
    int32_t tok;
  };
  std::vector<std::vector<LpLater>> lp_later(static_cast<size_t>(N));
  // the requests' rows: independent of each other (own sampler / constraint), so in parallel
  parallel(static_cast<size_t>(N), [&](size_t k) {
    Req &r = *active_[dec[k]];
    const int rk = rr[k];
    const int32_t *t = toks.data() + off[k];
    int32_t *nx = next.data() + off[k];
    Event &e = evs[k];
    e.id = r.id;
    int keep = 0;
    Finish f = Finish::none;
    if (is_tree[k]) {  // from the root, the child whose token is the row's pick (greedy: the device picks)
      const int *par = r.tree.data();
      int *path = paths.data() + off[k];
      for (int j = 0;;) {
        if (e.n >= Event::kMaxTokens) {
          overflow_evs[k].push_back(std::move(e));
          e = Event{};
          e.id = r.id;
        }
        const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
        int32_t tok = dev[row_i];
        if (r.sampler) {  // the sampler's draw at this row (prepared along the row's path)
          const float *srow = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          tok = prepared[k] ? r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], srow, m_.vocab(), -1) : r.sampler->speculate(srow, m_.vocab(), -1);
        }
        TokenLogprob lp;
        if (r.params.logprobs >= 0) {  // a greedy request's logprobs: the device's, or the host's from the row (as a chain's)
          const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
          if (r.host && cn > 0)
            lp_later[k].push_back({static_cast<int>(overflow_evs[k].size()), e.logprobs.size(), row_i, tok});
          else if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
          else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
          else lp = dlp[row_i];
        }
        path[keep] = j;
        nx[keep++] = tok;
        r.pos += 1;
        f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e);
        int c = -1;
        for (int x = j + 1; x < rk && c < 0; ++x)
          if (par[x] == j && t[x] == tok) c = x;
        if (f != Finish::none || c < 0) break;
        j = c;
      }
      fin[k] = f;
      acc[k].n = keep;
      acc[k].next = nx;
      acc[k].path = path;
      return;
    }
    for (int j = 0; j < rk; ++j) {
      // row j's distribution gives the token after t[j]; the draft there is t[j + 1]
      const size_t row_i = static_cast<size_t>(off[k]) + static_cast<size_t>(j);
      const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;  // candidates = prepared rows
      const int32_t draft = j + 1 < rk ? t[j + 1] : -1;
      int32_t tok = dev[row_i];
      const uint64_t *allowed = r.constraint ? r.constraint->allowed() : nullptr;  // a prepared row has no mask
      if (r.sampler)
        tok = prepared[k] && !allowed ? r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], row, m_.vocab(), draft)
                                      : r.sampler->speculate(row, m_.vocab(), draft, allowed);
      TokenLogprob lp;
      if (r.params.logprobs >= 0 && r.host && cn > 0) {
        lp_later[k].push_back({0, e.logprobs.size(), row_i, tok});  // from the model's records after the walk
      } else if (r.params.logprobs >= 0) {
        if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
        else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
        else lp = dlp[row_i];
      }
      nx[keep++] = tok;
      r.pos += 1;
      f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e);
      if (f != Finish::none || tok != draft) break;  // finished, or the draft was not this token
    }
    fin[k] = f;
    acc[k].n = keep;
    acc[k].next = nx;
  });
  if (std::any_of(lp_later.begin(), lp_later.end(), [](const auto &v) { return !v.empty(); })) {
    std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
    std::vector<int32_t> lt(static_cast<size_t>(rows), -1);
    for (int k = 0; k < N; ++k)
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) lr[x.row] = active_[dec[static_cast<size_t>(k)]].get(), lt[x.row] = x.tok;
    std::vector<TokenLogprob> lps;
    device_lps(lr, lt.data(), lps);
    for (int k = 0; k < N; ++k) {
      auto &ov = overflow_evs[static_cast<size_t>(k)];
      for (const LpLater &x : lp_later[static_cast<size_t>(k)]) {
        Event &dst_ev = (x.ev_idx >= 0 && static_cast<size_t>(x.ev_idx) < ov.size()) ? ov[static_cast<size_t>(x.ev_idx)]
                                                                                      : evs[static_cast<size_t>(k)];
        dst_ev.logprobs[x.at] = std::move(lps[x.row]);
      }
    }
  }
  // ACL 2025 Token Recycling: capture target top-k candidates (accepted and rejected verify rows)
  // into the shared in-RAM [vocab_id][k=8] adjacency matrix at negligible CPU cost.
  if (cfg_.lookup > 0) {
    if (auto corpus = engine_corpus(this, false)) {
      int32_t top_buf[GlobalRamCorpus::kRecycleK];
      for (int k = 0; k < N; ++k) {
        const Req &r = *active_[dec[static_cast<size_t>(k)]];
        const int rk = rr[static_cast<size_t>(k)];
        const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
        for (int j = 0; j < rk; ++j) {
          const size_t row_i = static_cast<size_t>(off[static_cast<size_t>(k)]) + static_cast<size_t>(j);
          const int32_t prev = t[j];
          if (prev < 0) continue;
          int cnt = 0;
          if (r.host && cn > 0) {
            const int take = std::min(cn, GlobalRamCorpus::kRecycleK);
            const int32_t *cids = cand_ids_.data() + row_i * static_cast<size_t>(cn);
            for (int c = 0; c < take; ++c)
              if (cids[c] >= 0) top_buf[cnt++] = cids[c];
          } else if (r.host && prepared[static_cast<size_t>(k)] && j < static_cast<int>(r.prep.size()) &&
                     !r.prep[static_cast<size_t>(j)].idx.empty()) {
            const auto &idx = r.prep[static_cast<size_t>(j)].idx;
            const size_t take = std::min<size_t>(idx.size(), GlobalRamCorpus::kRecycleK);
            for (size_t c = 0; c < take; ++c)
              if (idx[c] >= 0) top_buf[cnt++] = idx[c];
          } else if (r.host && lp_ready[static_cast<size_t>(k)] && j < static_cast<int>(r.prep_lp.size()) &&
                     !r.prep_lp[static_cast<size_t>(j)].top.empty()) {
            const auto &top = r.prep_lp[static_cast<size_t>(j)].top;
            const size_t take = std::min<size_t>(top.size(), GlobalRamCorpus::kRecycleK);
            for (size_t c = 0; c < take; ++c)
              if (top[c] >= 0) top_buf[cnt++] = top[c];
          }
          if (cnt > 0) corpus->observe_candidates(prev, std::span<const int32_t>(top_buf, static_cast<size_t>(cnt)));
          else if (dev[row_i] >= 0) corpus->observe_transition(prev, dev[row_i]);
        }
      }
    }
  }
  // the drafts a segment's rows confirmed (a chain: the leading drafts equal to the tokens emitted at their rows;
  // a tree: the walked rows past the root)
  auto confirmed = [&](int k) {
    const auto &a = acc[static_cast<size_t>(k)];
    if (is_tree[static_cast<size_t>(k)]) return a.n - 1;
    const int rk = rr[static_cast<size_t>(k)];
    const int32_t *t = toks.data() + off[static_cast<size_t>(k)];
    int accepted = 0;
    while (accepted < a.n && accepted + 1 < rk && a.next[accepted] == t[accepted + 1]) ++accepted;
    return accepted;
  };
  std::vector<size_t> going_i;
  for (int k = 0; k < N; ++k)
    if (fin[static_cast<size_t>(k)] == Finish::none) going_i.push_back(dec[static_cast<size_t>(k)]);
  const int going = static_cast<int>(going_i.size());
  // the acceptance of this step first (it informs the depth of the next)
  int wide_acc = -1;  // the lone going request's accepted drafts this step
  for (int k = 0; k < N; ++k) {
    const int rk = rv[static_cast<size_t>(k)];  // the rows of its drafts (padded rows are not the drafter's)
    Req &r = *active_[dec[static_cast<size_t>(k)]];
    const uint64_t graft_mask = r.sam ? r.sam->last_graft_mask() : 0ull;
    const int graft_cnt = r.sam ? r.sam->last_graft_count() : 0;
    if (r.sam) r.sam->clear_graft_state();
    if (rk < 2) continue;
    auto &a = acc[static_cast<size_t>(k)];
    if (fin[static_cast<size_t>(k)] != Finish::none) continue;  // a stop cuts the row walk short: not an acceptance
    const int accepted = confirmed(k);
    if (r.lk_used) continue;  // SAM's drafts: the neural drafter's acceptance is not observed
    if (graft_mask != 0ull && graft_cnt > 0 && is_tree[static_cast<size_t>(k)] && a.path && a.n >= 1) {
      int graft_acc = 0;
      int neural_walked = 0;
      for (int p_i = 1; p_i < a.n; ++p_i) {
        const int node_id = a.path[p_i];
        if (node_id >= 0 && node_id < 64 && ((graft_mask >> static_cast<unsigned>(node_id)) & 1ull) != 0ull)
          ++graft_acc;
        else
          ++neural_walked;
      }
      const int last_node = a.path[a.n - 1];
      bool reached_graft = graft_acc > 0;
      if (!reached_graft && r.tree.size() >= static_cast<size_t>(rk)) {
        for (int x = last_node + 1; x < rk; ++x) {
          if (x < 64 && ((graft_mask >> static_cast<unsigned>(x)) & 1ull) != 0ull &&
              r.tree[static_cast<size_t>(x)] == last_node) {
            reached_graft = true;
            break;
          }
        }
      }
      if (reached_graft && r.sam) r.sam->observe(std::max(1, graft_cnt), graft_acc);
      if (graft_acc > 0) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookup_steps++;
        stats_.lookup_accepted_tokens += static_cast<uint64_t>(graft_acc);
      }
      const int neural_drafted = std::max(0, (rk - 1) - graft_cnt);
      const int neural_acc = std::min(neural_walked, neural_drafted);
      wide_acc = neural_acc;
      if (neural_drafted > 0) {
        depth_observe(r, neural_drafted, neural_acc);
        if (cfg_.lookup > 0) {
          ++r.df_obs;
          const float alpha = r.df_obs <= 3 ? 0.5f : kLkAlpha;
          r.df_yield += (static_cast<float>(neural_acc + 1) - r.df_yield) * alpha;
        }
      }
      continue;
    }
    if (r.lk_branch && is_tree[static_cast<size_t>(k)] && a.path && a.n >= 2 && a.path[a.n - 1] == rr[static_cast<size_t>(k)] - 1) {
      // Target selected the SAM-injected sibling leaf: credit SAM and observe neural acceptance up to divergence.
      const int branch_depth = a.n - 2;
      if (r.sam) r.sam->observe(1, 1);
      {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookup_steps++;
        stats_.lookup_accepted_tokens++;
      }
      const int neural_d = std::max(0, rk - 2);
      if (neural_d > 0) {
        depth_observe(r, neural_d, std::min(branch_depth, neural_d));
        if (cfg_.lookup > 0) {
          ++r.df_obs;
          const float alpha = r.df_obs <= 3 ? 0.5f : kLkAlpha;
          r.df_yield += (static_cast<float>(std::min(branch_depth, neural_d) + 1) - r.df_yield) * alpha;
        }
      }
      continue;
    }
    const int neural_drafted = r.lk_tail > 0 ? std::max(0, (rk - 1) - r.lk_tail) : (rk - 1);
    const int neural_acc = std::min(accepted, neural_drafted);
    wide_acc = neural_acc;
    if (neural_drafted > 0) {
      depth_observe(r, neural_drafted, neural_acc);
      if (cfg_.conf_rows) conf_observe(r, neural_drafted, neural_acc);
      if (cfg_.lookup > 0) {
        ++r.df_obs;
        const float alpha = r.df_obs <= 3 ? 0.5f : kLkAlpha;
        r.df_yield += (static_cast<float>(neural_acc + 1) - r.df_yield) * alpha;
      }
    }
    if (r.lk_tail > 0 && accepted >= neural_drafted) {
      const int tail_acc = std::min(accepted - neural_drafted, r.lk_tail);
      if (r.sam) r.sam->observe(r.lk_tail, tail_acc);
      if (tail_acc > 0) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookup_steps++;
        stats_.lookup_accepted_tokens += static_cast<uint64_t>(tail_acc);
      }
    }
  }
  // one depth for all (pick_depth); where that is no drafts and the model takes unequal segments, each going
  // request its own depth (pick_layout: some draft, the rest run one row)
  std::vector<int> req_depth;
  const bool het_fill = !lk_only && het_win && going > 1 && going <= kSeqMax && !m_.depth_fixed(going) &&
                        m_.spec_cost_rows(going, going, true) > 0;  // the water-fill below sets each request's depth
  bool plain_probe = false;  // the next step runs one row per request, to time it
  int depth = (!lk_only && !het_fill && going > 0) ? pick_depth(going_i, eff_draft_depth(going)) : 0;
  // one going request that accepted wide_from() or more drafts drafts the wide block next
  int wide = lk_only ? 0 : m_.wide_depth();
  if (cfg_.batch_depth_cap.size() > 1 && cfg_.batch_depth_cap[1] >= 0) wide = std::min(wide, eff_draft_depth(1));
  if (going == 1 && depth > 0 && m_.wide_from() > 0 && wide > depth && wide_acc >= m_.wide_from()) depth = wide;
  explore_now_ = false;
  lay_steady_ = true;  // every request drafting after this step drafted after the last one too
  if (lk_only) {
    if (uneq) req_depth.assign(static_cast<size_t>(going), 0);
  } else if (het_fill) {
    // Global multi-slot draft budget allocation (#50): marginal-gain water-filling across concurrent slots up to
    // step_rows_at(going) (<= 64), by the measured step times (het_step_ms). No drafts at all is one of its layouts:
    // a plain step is timed midway between two exploring steps (with poor drafts, every 4th step until it has a time).
    const int R = std::min(m_.step_rows_at(going), kHetRows);
    int dcap = std::min({kDepthMax, m_.layout_depth(going), m_.seg_rows_max() - 1, std::max(0, R - going)});
    if (!cfg_.batch_depth_cap.empty()) {
      const size_t idx = std::min<size_t>(static_cast<size_t>(going), cfg_.batch_depth_cap.size() - 1);
      if (cfg_.batch_depth_cap[idx] >= 0) dcap = std::min(dcap, cfg_.batch_depth_cap[idx]);
    }
    req_depth.assign(static_cast<size_t>(going), 0);
    if (dcap > 0) {
      const uint64_t ex = static_cast<uint64_t>(std::max(0, cfg_.depth_explore));
      int &held = cur_k_[going];  // the requests that draft (0: a plain layout)
      bool seen = true;
      double first_ok = 0;  // the mean acceptance of a first draft
      for (const size_t i : going_i) {
        seen &= active_[i]->acc_n[0] >= kGainObs;
        first_ok += (expected_tokens(*active_[i], 1) - 1.0) / going;
      }
      // Good drafts need no plain time early: a wide step costs no more per row than a plain one.
      const bool probe_early = ver_n_[going][going] < 3 && spec_steps_ % 4 == 2 && first_ok < 0.8;
      if (ex > 0 && spec_steps_ % (held == 0 && seen ? 4 * ex : ex) == 0) {
        explore_now_ = true;
        int rem = std::max(0, R - going);
        const int base_e = std::min(dcap, rem / going);
        std::fill(req_depth.begin(), req_depth.end(), base_e);
        rem -= base_e * going;
        const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(going));
        for (int j = 0; j < going && rem > 0; ++j) {
          const size_t idx = static_cast<size_t>((first + j) % going);
          const int add = std::min(dcap - req_depth[idx], rem);
          req_depth[idx] += add;
          rem -= add;
        }
      } else if (ex > 1 && held != 0 && (spec_steps_ % ex == ex / 2 || probe_early)) {
        plain_probe = true;
      } else {
        std::vector<int> cur(static_cast<size_t>(going), 0);
        std::vector<double> next_g(static_cast<size_t>(going), 0.0);
        for (int j = 0; j < going; ++j) {
          const Req &r = *active_[going_i[static_cast<size_t>(j)]];
          next_g[static_cast<size_t>(j)] = row_gain(r, 1, false);
        }
        double expected = static_cast<double>(going);
        const double ms0 = het_step_ms(going, going, false);
        double best_tps = ms0 > 0 ? expected / ms0 : 0.0;
        const double plain_tps = best_tps;
        // drafting starts again only by a margin: its first pass also reads the context rows deferred meanwhile
        if (held == 0) best_tps *= 1 + kLayMargin;
        const int max_extra = std::max(0, R - going);
        for (int k = 1; k <= max_extra; ++k) {
          int best_j = -1;
          double best_g = 0.0;
          for (int j = 0; j < going; ++j) {
            if (cur[static_cast<size_t>(j)] < dcap && next_g[static_cast<size_t>(j)] > best_g) {
              best_g = next_g[static_cast<size_t>(j)];
              best_j = j;
            }
          }
          if (best_j < 0) break;
          const size_t bj = static_cast<size_t>(best_j);
          const int nd = ++cur[bj];
          expected += best_g;
          if (nd < dcap) {
            const Req &r = *active_[going_i[bj]];
            next_g[bj] = row_gain(r, nd + 1, false);
          } else {
            next_g[bj] = 0.0;
          }
          const double ms = het_step_ms(going, going + k, true);
          if (ms > 0 && expected / ms > best_tps) {
            best_tps = expected / ms;
            req_depth = cur;
          }
        }
        const int k = static_cast<int>(std::count_if(req_depth.begin(), req_depth.end(), [](int d) { return d > 0; }));
        static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
        if (trace && (k == 0) != (held == 0))
          std::fprintf(stderr, "engine: window at %d sequences: %d draft, %d before (plain %.4f, best %.4f tokens per ms)\n",
                       going, k, held, plain_tps, best_tps);
        held = k;
      }
    }
  } else if (uneq && going > 0 && depth == 0) {
    req_depth = pick_layout(going_i);
    for (size_t j = 0; j < going_i.size(); ++j) {
      Req &r = *active_[going_i[j]];
      lay_steady_ &= req_depth[j] == 0 || r.lay_draft;
      if (!explore_now_) r.lay_draft = req_depth[j] > 0;
    }
  } else if (uneq) {
    req_depth.assign(static_cast<size_t>(going), depth);
    // where that depth leaves rows free, some requests draft deeper (two classes)
    if (depth > 0 && going > 1 && m_.unequal_classes()) pick_deep(going_i, depth, req_depth);
  }
  if (uneq) depth = 0;  // the per-request depths rule (req_depth)
  // Dual-order SAM suffix drafting (BatchConfig::lookup): per-slot decision without all-or-nothing batch gating
  // or cold-start hysteresis. Slots with high-confidence suffix matches skip the neural drafter independently
  // (and when every going slot skips, the entire drafter launch is skipped). Slots that still run the neural
  // drafter can extend their chain via propose_after() or inject a SAM sibling branch after accept().
  VerifyPrefetchResult pf_res;
  bool pf_ready = false;
  int pf_last_row = -1;
  if (pf_guard.pf && pf_guard.gen != 0) {
    if (going == 1 && fin[0] == Finish::none) {
      pf_ready = pf_guard.pf->take(pf_guard.gen, pf_res);
      pf_last_row = is_tree[0] && acc[0].path && acc[0].n >= 1 ? acc[0].path[acc[0].n - 1] : (acc[0].n - 1);
    } else {
      pf_guard.pf->cancel_and_wait(pf_guard.req_id);
    }
    pf_guard.disarm();
  }
  std::vector<SuffixProposal> sam_props(static_cast<size_t>(N));
  std::vector<uint8_t> sam_replace(static_cast<size_t>(N), 0);
  std::vector<int> sam_caps(static_cast<size_t>(N), 0);
  if (cfg_.lookup > 0 && going > 0 && !plain_probe) {
    const int min_m = sam_min_match();
    const int step_rows = lk_only ? lk_only_rows : m_.step_rows_at(going);
    const int model_seg_max = lk_only ? lk_only_seg_max : m_.seg_rows_max();
    const int seg_max = std::min(kDepthMax, std::max(0, model_seg_max - 1));
    const int tree_seg_max = std::min(kTreePathMax - 1, std::max(0, model_seg_max - 1));
    const int fair_cap = std::max(0, step_rows / going - 1);
    const int deep_cap = going == 1
                             ? std::min(seg_max, std::max(0, step_rows - 1))
                             : (uneq ? std::min(seg_max, std::max(fair_cap, step_rows - going)) : std::min(seg_max, fair_cap));
    std::vector<int> req_d_by_k(static_cast<size_t>(N), 0);
    for (size_t k = 0, gj = 0; k < static_cast<size_t>(N); ++k) {
      if (fin[k] != Finish::none) continue;
      req_d_by_k[k] = uneq ? req_depth[gj] : depth;
      ++gj;
    }
    auto query_slot = [&](size_t k) {
      if (fin[k] != Finish::none) return;
      Req &r = *active_[dec[k]];
      if (!r.sam) return;
      sam_sync(r);
      sam_score(r);
      const int base_d = req_d_by_k[k];
      int cap = lk_only ? (cfg_.lookup_deep ? deep_cap : std::min(deep_cap, std::max(cfg_.lookup, 7)))
                        : (cfg_.lookup_deep ? std::max(base_d, deep_cap) : std::min(base_d, seg_max));
      cap = static_cast<int>(std::min<int64_t>(cap, std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
      sam_caps[k] = cap;
      if (cap <= 0) return;
      bool native_tree_ok = false;
      int tree_cap = cap;
      if (going == 1 && !r.constraint && m_.supports_native_tree() && (lk_only ? lk_only_tree : het_win)) {
        const int one_slot[1] = {r.slot};
        const int one_rows[1] = {std::min(tree_seg_max + 1, std::max(2, step_rows))};
        native_tree_ok = m_.verifies_trees(one_slot, one_rows);
        if (native_tree_ok) {
          tree_cap = static_cast<int>(std::min<int64_t>(
              std::min(tree_seg_max, std::max(0, step_rows - 1)), std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
        }
      }
      const bool beam_tree_active =
          !lk_only && going == 1 && !r.constraint && m_.supports_native_tree() && (!r.tree.empty() || native_tree_ok);
      if (beam_tree_active && !native_tree_ok) {
        tree_cap = static_cast<int>(std::min<int64_t>(
            std::min({SuffixDrafter::kBeamFusionMaxNodes - 1, seg_max, std::max(0, step_rows - 1)}),
            std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
      }
      const int slot_min_m = lk_only ? lookup_only_min_match(cfg_, *r.sam) : min_m;
      const bool build_tree = (native_tree_ok || beam_tree_active) && tree_cap >= 4;
      const int max_tree_depth =
          beam_tree_active ? std::min(tree_cap, SuffixDrafter::kBeamFusionMaxNodes - 1) : (Event::kMaxTokens - 1);
      const int depth_cap = std::min(build_tree ? std::max(cap, std::min(tree_cap, max_tree_depth)) : cap,
                                     build_tree ? max_tree_depth : (Event::kMaxTokens - 1));
      if (k == 0 && pf_ready && pf_res.request_id == r.id && pf_last_row >= 0 && pf_last_row < pf_res.rows) {
        sam_props[k] = r.sam->propose_from_prefetch(pf_res, pf_last_row, r.next, build_tree ? tree_cap : cap,
                                                    depth_cap, slot_min_m, static_cast<int32_t>(m_.vocab()),
                                                    build_tree);
      } else if (build_tree) {
        // Build a REST / SuffixDecoding candidate tree up to R <= 64 with root-to-leaf path depth <= Event::kMaxTokens - 1.
        sam_props[k] = r.sam->propose_tree(tree_cap, depth_cap, slot_min_m, static_cast<int32_t>(m_.vocab()), false);
      } else {
        sam_props[k] = r.sam->propose(cap, slot_min_m, static_cast<int32_t>(m_.vocab()));
      }
      if (sam_props[k].tokens.empty()) return;
      bool replace = false;
      if (lk_only) {
        if (lookup_only_rate_ok(*r.sam, sam_props[k])) {
          if (going == 1) {
            const int row_lim = lookup_only_bound_cap(
                native_tree_ok && sam_props[k].is_tree() ? (tree_cap + 1) : (cap + 1), r.pos, m_.capacity());
            replace = trim_draftless_proposal(sam_props[k], row_lim, native_tree_ok);
          } else {
            replace = true;
          }
        }
      } else if (uneq || going <= 1 || static_cast<int>(sam_props[k].tokens.size()) >= base_d) {
        // On uniform-segment models with > 1 stream, do not replace with a shorter chain than the batch depth.
        const bool base_skip = r.sam->replaces_launch(sam_props[k]);
        const bool beam_skip = beam_tree_active && r.sam->replaces_beam_launch(sam_props[k]);
        const float sam_exp = r.sam->expected_yield(sam_props[k]);
        replace = base_skip || beam_skip || sam_exp > r.df_yield;
        if (replace && beam_skip && !base_skip) {
          trim_proposal_to_nodes(sam_props[k], SuffixDrafter::kBeamFusionMaxNodes - 1);
        }
      }
      if (replace) {
        sam_replace[k] = 1;
      } else if (!sam_props[k].tokens.empty() && r.sam_pend.size() < 64) {
        if (sam_props[k].is_tree()) {
          const int plen = std::max(
              0, first_path_rows(sam_props[k].parents, static_cast<int>(sam_props[k].parents.size())) - 1);
          if (plen > 0)
            r.sam_pend.push_back(
                {r.sam->size(), std::vector<int32_t>(sam_props[k].tokens.begin(), sam_props[k].tokens.begin() + plen)});
        } else {
          r.sam_pend.push_back({r.sam->size(), sam_props[k].tokens});
        }
      }
    };
    if (going > 1 && pool_) parallel(static_cast<size_t>(N), query_slot);
    else
      for (size_t k = 0; k < static_cast<size_t>(N); ++k) query_slot(k);
  }
  size_t gi = 0;  // the going requests in order (req_depth)
  for (int k = 0; k < N; ++k) {
    auto &a = acc[static_cast<size_t>(k)];
    const bool goes = fin[static_cast<size_t>(k)] == Finish::none;
    a.depth = (!lk_only && goes && !sam_replace[static_cast<size_t>(k)]) ? (uneq ? req_depth[gi] : depth) : 0;
    gi += goes;
    gen_add += static_cast<uint64_t>(a.n);
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1) {
      const int accepted = confirmed(k);  // drafts equal to the token emitted at their row
      const int got = std::min(accepted, rk - 1);
      Event &e = evs[static_cast<size_t>(k)];  // what the step did for this request (the trace of a reply)
      e.drafted = static_cast<uint8_t>(rk - 1);
      e.accepted = static_cast<uint8_t>(got);
      e.draft_source = active_[dec[static_cast<size_t>(k)]]->lk_used ? DraftSource::lookup : DraftSource::drafter;
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.spec_drafts++;
      stats_.spec_draft_tokens += static_cast<uint64_t>(rk - 1);
      stats_.spec_accepted_tokens += static_cast<uint64_t>(got);
      for (int j = 0; j < got && j < Stats::kSpecPositions; ++j) stats_.spec_accepted_at[j]++;
    }
  }
  if (!lk_only) {
    for (int k = 0; k < N; ++k) {  // coupled drafts for sampled requests (argmax for the rest)
      const Req &r = *active_[dec[static_cast<size_t>(k)]];
      const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
      m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
    }
  }
  {  // the going requests' tokens go to the client here, before the drafter pass below
    std::vector<Event> now;
    for (int k = 0; k < N; ++k) {
      if (fin[static_cast<size_t>(k)] == Finish::none) {
        for (auto &oe : overflow_evs[static_cast<size_t>(k)]) now.push_back(std::move(oe));
        now.push_back(std::move(evs[static_cast<size_t>(k)]));
      }
    }
    publish_early(now);
  }
  const auto t_acc0 = clock::now();
  auto drafts = m_.accept(acc);
  const auto t_acc1 = clock::now();
  bool drafts_after = false;  // the accept ran a drafting pass
  for (const auto &a : acc) drafts_after |= a.depth > 0;
  for (int k = 0; k < N; ++k) {
    const size_t i = dec[static_cast<size_t>(k)];
    Req &r = *active_[i];
    const int rk = rv[static_cast<size_t>(k)];
    if (rk > 1 && r.lk_used) {  // the step's drafts were SAM/REST/Recycle's: record accepted tokens and update rate
      const int accepted = confirmed(k);
      const int got = std::min(accepted, rk - 1);
      const int prop_n =
          is_tree[static_cast<size_t>(k)] ? std::max(got, first_path_rows(r.tree, rk) - 1) : (rk - 1);
      if (r.sam) r.sam->observe(prop_n, got);
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.lookup_steps++;
      stats_.lookup_accepted_tokens += static_cast<uint64_t>(got);
    }
    r.lk_tail = 0;
    r.lk_branch = false;
    r.lk_used = sam_replace[static_cast<size_t>(k)] && fin[static_cast<size_t>(k)] == Finish::none;
    if (r.lk_used) {
      r.drafts = std::move(sam_props[static_cast<size_t>(k)].tokens);
      r.tree = std::move(sam_props[static_cast<size_t>(k)].parents);
      r.conf.clear();
    } else if (lk_only) {
      r.drafts.clear();
      r.tree.clear();
      r.conf.clear();
    } else {
      r.drafts = k < static_cast<int>(drafts.size()) ? std::move(drafts[static_cast<size_t>(k)]) : std::vector<int32_t>{};
      r.tree = m_.draft_parents(r.slot);
      r.conf = (cfg_.conf_rows || cfg_.draft_conf_cut > 0.0f || cfg_.lookup > 0) && r.tree.empty() && !r.drafts.empty()
                   ? m_.draft_probs(r.slot)
                   : std::vector<float>{};
      trim_drafts_by_conf(r);
      if (cfg_.lookup > 0 && fin[static_cast<size_t>(k)] == Finish::none && r.sam)
        sam_extend_or_branch(r, sam_props[static_cast<size_t>(k)], going, sam_caps[static_cast<size_t>(k)]);
    }
    if (fin[static_cast<size_t>(k)] == Finish::none && r.constraint) {
      const int rem_tok = std::max(0, r.params.max_tokens - r.generated - 1);
      const int rem_cap = static_cast<int>(std::max<int64_t>(0, m_.capacity() - r.pos - 1));
      const int max_d = std::max(acc[static_cast<size_t>(k)].depth, static_cast<int>(r.drafts.size()));
      const int seg_max = lk_only ? lk_only_seg_max : m_.seg_rows_max();
      const int max_forced = std::min({kDepthMax, std::max(0, seg_max - 1), rem_cap, rem_tok, max_d});
      prune_constrained_drafts(r.drafts, r.tree, r.conf, r.lk_tail, r.lk_used, *r.constraint,
                               r.params.constraint.get(), r.out, m_.vocab(), max_forced,
                               [&](int32_t tok) { return is_stop(r, tok); });
    }
    if (fin[static_cast<size_t>(k)] != Finish::none) {  // a finishing event at the iteration's end (the going ones went above)
      for (auto &oe : overflow_evs[static_cast<size_t>(k)]) events_.push_back(std::move(oe));
      Event &e = evs[static_cast<size_t>(k)];
      e.finish = fin[static_cast<size_t>(k)];
      events_.push_back(std::move(e));
      done.push_back({i, fin[static_cast<size_t>(k)]});
    }
  }
  const bool recorded = m_.step_recorded();  // a step that recorded a graph is not timed
  if (uneq && N <= kSeqMax && rows <= kHetRows && !recorded) {  // the verify per (sequences, rows), the accept per drafts after
    const double pass = std::chrono::duration<double, std::milli>(t_acc1 - t_acc0).count();
    const double ver = std::chrono::duration<double, std::milli>(clock::now() - t_step).count() - pass;
    auto ema = [](double ms, double &e, int &n) {
      if (n < 0) {
        ++n;
      } else if (n == 0 || ms < 3 * e) {
        e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
        ++n;
      }
    };
    ema(ver, ver_ms_[N][rows], ver_n_[N][rows]);
    // a drafting pass is timed only when its requests drafted the last step too: one that starts drafting also reads
    // the context rows deferred while it ran plain, once per stint.
    // The accept per deepest draft after it (pick_deep's cost) is timed on steps whose requests all drafted before
    // and after (no deferred rows to catch up in the pass); a step of two classes stays out of pick_layout's average
    int dmax = 0, dmin = kDepthMax + 1;
    bool all = true;
    for (int k = 0; k < N; ++k) {
      const int dk = acc[static_cast<size_t>(k)].depth;
      dmax = std::max(dmax, dk), all &= dk > 0 && rv[static_cast<size_t>(k)] > 1;
      if (dk > 0) dmin = std::min(dmin, dk);
    }
    if (!explore_now_ && (!drafts_after || lay_steady_) && dmax <= dmin) ema(pass, pass_ms_[N][drafts_after], pass_n_[N][drafts_after]);
    if (all && dmax <= kDepthMax) ema(pass, deep_ms_[N][dmax], deep_n_[N][dmax]);
  }
  if (rows == N * sr && N <= kSeqMax && sr <= kDepthMax + 1 && !recorded) {  // this shape's step time (verify, rows, pass 1, chains)
    // The first steps of a shape record its graphs: kWarmSteps are not timed, and a step over 3x the
    // average (a recording on a new segment layout, a page fault) is dropped.
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t_step).count();
    double &e = spec_ms_[N][sr];
    int &n = step_n_[N][sr];
    if (n < 0) {
      ++n;
    } else if (n == 0 || ms < 3 * e) {
      e = n == 0 ? ms : e + (ms - e) * (n < 8 ? 1.0 / (n + 1) : 0.125);
      ++n;
    }
  }
  ++spec_steps_;
}

// Position j's acceptance given j - 1 accepted, per request (recent steps) and over every request
// (the prior of a request's unseen positions).
void BatchEngine::depth_observe(Req &r, int drafted, int accepted) {
  // Running means that start from a prior worth kPriorN observations (the engine's mean for a request, 0.6 for the
  // engine), then follow the last ~20 (requests) / ~50 (engine) observations: one early rejection must not zero a
  // position (a request at depth 0 sees its positions only on the exploring steps).
  constexpr float kPriorN = 4.f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax; ++j) {
    const float x = j < accepted ? 1.f : 0.f;
    float &g = glob_p_[j], &p = r.acc_p[j];
    if (g < 0) g = 0.6f;
    if (p < 0) p = g, r.acc_n[j] = 0;
    const float a = std::max(0.05f, 1.f / (kPriorN + static_cast<float>(++r.acc_n[j])));
    p += (x - p) * a;
    g += (x - g) * 0.02f;
  }
}

// Dual-order SAM suffix drafting helpers (BatchConfig::lookup).
int BatchEngine::sam_min_match() const {
  if (cfg_.lookup >= 5) return cfg_.lookup;
  return std::min(cfg_.lookup, SuffixDrafter::kShortOrder);
}

void BatchEngine::sam_sync(Req &r) {
  if (r.sam_ready.valid()) r.sam_ready.get();
}

void BatchEngine::sam_score(Req &r) {
  if (!r.sam) return;
  const auto &hist = r.sam->history();
  const size_t L = hist.size();
  while (!r.sam_pend.empty()) {
    const auto &pend = r.sam_pend.front();
    size_t a = 0;
    while (a < pend.prop.size() && pend.pos + a < L && pend.prop[a] == hist[pend.pos + a]) ++a;
    if (a < pend.prop.size() && pend.pos + a >= L) break;  // undecided: tokens after pend.pos are not all emitted yet
    r.sam->observe(static_cast<int>(pend.prop.size()), static_cast<int>(a));
    r.sam_pend.pop_front();
  }
}

void BatchEngine::sam_extend_or_branch(Req &r, const SuffixProposal &direct, int going, int seg_cap) {
  if (!r.sam) return;
  sam_sync(r);
  const int max_drafts = static_cast<int>(std::min<int64_t>(
      std::min(kDepthMax, std::max(0, seg_cap)), std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
  if (max_drafts <= 0) return;

  // 1. Clean SAM / Global REST / Token Recycling fallback when neural drafter produced zero drafts
  //    (e.g. DICE confidence cutoff at pos 0) or in draftless lookup-only mode (XEN_LOOKUP > 0 without --mtp).
  const int lk_only_rows = lookup_only_rows_for(m_, cfg_);
  const bool lk_only = lk_only_rows >= 2;
  const bool lk_only_tree = lk_only && lookup_verify_tree_supported(m_);
  const bool het_win = unequal_on() && het_window_supported(m_);
  if (r.drafts.empty()) {
    const int one_slot[1] = {r.slot};
    const int max_one_rows = lk_only ? std::min(kTreePathMax, lookup_only_seg_cap(m_, lk_only_rows))
                                     : std::min(kTreePathMax, std::min(m_.seg_rows_max(), m_.step_rows_at(1)));
    const int one_rows[1] = {max_one_rows};
    const bool native_tree =
        going == 1 && !r.constraint && one_rows[0] >= 2 && m_.supports_native_tree() &&
        (lk_only ? lk_only_tree : het_win) && m_.verifies_trees(one_slot, one_rows);
    if (!direct.tokens.empty()) {
      if (direct.is_tree() && native_tree) {
        const int tree_cap = static_cast<int>(std::min<int64_t>(
            one_rows[0] - 1, std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
        const size_t take = std::min(direct.tokens.size(), static_cast<size_t>(std::max(0, tree_cap)));
        if (take > 0) {
          r.drafts.assign(direct.tokens.begin(), direct.tokens.begin() + static_cast<std::ptrdiff_t>(take));
          r.tree.assign(direct.parents.begin(), direct.parents.begin() + static_cast<std::ptrdiff_t>(take + 1));
          r.conf.clear();
          r.lk_used = true;
          return;
        }
      }
      const size_t take = std::min(direct.tokens.size(), static_cast<size_t>(max_drafts));
      r.drafts.assign(direct.tokens.begin(), direct.tokens.begin() + static_cast<std::ptrdiff_t>(take));
      r.tree.clear();
      r.conf.clear();
      r.lk_used = true;
      return;
    }
    // Between several streams each row must pay: a recycled token (one token of context) seldom does, and its misses
    // would lower the rate that the suffix matches are valued by.
    if (going > 1 && !lk_only) return;
    // Zero-cost ACL 2025 Token Recycling fallback when no suffix/REST match exists.
    const int rec_nodes = native_tree
                              ? static_cast<int>(std::min<int64_t>(one_rows[0] - 1, std::max<int64_t>(0, m_.capacity() - r.pos - 1)))
                              : max_drafts;
    SuffixProposal rec =
        r.sam->propose_recycle(rec_nodes, std::min(max_drafts, Event::kMaxTokens - 1), static_cast<int32_t>(m_.vocab()));
    if (!rec.tokens.empty()) {
      if (native_tree && rec.is_tree()) {
        r.drafts = std::move(rec.tokens);
        r.tree = std::move(rec.parents);
      } else {
        const int plen = rec.is_tree() ? std::max(0, first_path_rows(rec.parents, static_cast<int>(rec.parents.size())) - 1)
                                       : static_cast<int>(rec.tokens.size());
        const size_t take = std::min<size_t>(static_cast<size_t>(plen), static_cast<size_t>(max_drafts));
        r.drafts.assign(rec.tokens.begin(), rec.tokens.begin() + static_cast<std::ptrdiff_t>(take));
        r.tree.clear();
      }
      r.conf.clear();
      r.lk_used = !r.drafts.empty();
    }
    return;
  }

  // 2. Non-empty beam-tree fusion (P14-B / P18-B): when DSpark emitted a beam8/beam16/beam32
  //    or 2-pass depth-10 tree, fuse GlobalRamCorpus (3/5/8-gram RAM-REST + Token Recycling) and
  //    local SAM continuations into r.tree inside R <= 32 (extending depth-5/10 leaves by 4..20
  //    tokens while preserving Beam-0 spine and Beam-1 side-branch protection). Leaves r.drafts/r.tree
  //    bit-identical on miss.
  if (!r.tree.empty()) {
    if (going == 1 && !r.constraint && m_.supports_native_tree() && r.tree.size() == r.drafts.size() + 1) {
      const int model_rows = std::min(m_.seg_rows_max(), m_.step_rows_at(1));
      const int max_nodes = static_cast<int>(std::min<int64_t>({
          static_cast<int64_t>(SuffixDrafter::kBeamFusionMaxNodes),
          static_cast<int64_t>(model_rows),
          std::max<int64_t>(0, m_.capacity() - r.pos),
      }));
      const int max_depth = static_cast<int>(std::min<int64_t>({
          static_cast<int64_t>(SuffixDrafter::kBeamFusionMaxNodes - 1),
          static_cast<int64_t>(std::max(0, max_nodes - 1)),
          std::max<int64_t>(0, m_.capacity() - r.pos - 1),
      }));
      if (max_nodes >= 2 && max_depth >= 1) {
        const int min_leaf_m = std::max(SuffixDrafter::kBeamSkipMatch, sam_min_match());
        (void)r.sam->fuse_beam_tree(r.drafts, r.tree, direct, max_nodes, max_depth, min_leaf_m,
                                    static_cast<int32_t>(m_.vocab()));
      }
    }
    return;
  }

  // 3. Hybrid neural-to-suffix/REST tail extension (propose_after) behind a high-confidence neural chain.
  if (r.tree.empty()) {
    const bool conf_ok = r.conf.empty() ||
                         std::all_of(r.conf.begin(), r.conf.end(), [](float p) { return p >= SuffixDrafter::kNeuralTailConf; });
    const int extra = max_drafts - static_cast<int>(r.drafts.size());
    if (conf_ok && extra > 0) {
      const SuffixProposal tail =
          r.sam->propose_after(r.drafts, extra, SuffixDrafter::kDefaultTailMatch, static_cast<int32_t>(m_.vocab()));
      if (!tail.tokens.empty()) {
        int take_tail = static_cast<int>(tail.tokens.size());
        if (going == 1 && (het_win || lk_only)) {
          const int base_rows = 1 + static_cast<int>(r.drafts.size());
          const int want_rows = base_rows + take_tail;
          if (want_rows > 6) {
            const int snapped = b1_verify_rows_floor(want_rows, 1 + max_drafts);
            take_tail = std::max(0, snapped - base_rows);
          }
        }
        if (take_tail > 0) {
          r.drafts.insert(r.drafts.end(), tail.tokens.begin(), tail.tokens.begin() + take_tail);
          if (!r.conf.empty()) r.conf.insert(r.conf.end(), static_cast<size_t>(take_tail), r.sam->tail_confidence());
          r.lk_tail = take_tail;
          return;
        }
      }
    }
  }

  // 3. Opt-in SAM / REST / Token Recycling sibling branch injection on lone verify steps when supported.
  if (going == 1 && m_.supports_sam_branch() && !r.constraint && r.tree.empty()) {
    const int M = static_cast<int>(r.drafts.size());
    const int rows = 1 + M + 1;
    if (M >= 1 && rows <= m_.seg_rows_max() && rows <= m_.step_rows_at(1) && r.pos + rows <= m_.capacity()) {
      int branch = -1;
      int32_t branch_tok = -1;
      if (!direct.tokens.empty()) {
        const int lim = std::min(M, static_cast<int>(direct.tokens.size()));
        for (int j = 0; j < lim; ++j)
          if (r.drafts[static_cast<size_t>(j)] != direct.tokens[static_cast<size_t>(j)]) {
            branch = j;
            branch_tok = direct.tokens[static_cast<size_t>(j)];
            break;
          }
      } else if (const auto &corp = r.sam->corpus(); corp && !r.sam->empty()) {
        int32_t rec_ids[2];
        const int rn = corp->read_recycled(r.sam->history().back(), rec_ids, 2);
        for (int j = 0; j < rn; ++j)
          if (rec_ids[j] >= 0 && (m_.vocab() <= 0 || rec_ids[j] < m_.vocab()) && rec_ids[j] != r.drafts[0]) {
            branch = 0;
            branch_tok = rec_ids[j];
            break;
          }
      }
      if (branch >= 0 && branch_tok >= 0) {
        r.tree.resize(static_cast<size_t>(rows));
        for (int i = 0; i <= M; ++i) r.tree[static_cast<size_t>(i)] = i - 1;
        r.tree[static_cast<size_t>(M + 1)] = branch;
        r.drafts.push_back(branch_tok);
        r.conf.clear();
        r.lk_branch = true;
      }
    }
  }
}

// The step's depth: the one in [0, depth_max] with the most expected tokens per ms over the going requests. Expected tokens
// of a request at depth d: 1 + p1 + p1 p2 + ... (its own averages, the engine's for positions it has not seen, 0.6 before
// any); ms per step: this engine's measured time of the shape, else a measured neighbour scaled by the model's relative
// cost (StepModel::spec_cost), else no change. Held unless another depth wins by depth_margin; every depth_explore-th step
// drafts depth_max (StepModel::depth_probe: each depth in turn). StepModel::depth_fixed: always depth_max.
int BatchEngine::eff_draft_depth(int n) const {
  const int md = m_.draft_depth(n);
  if (md <= 0 || n < 1 || cfg_.batch_depth_cap.empty()) return md;
  const size_t idx = std::min<size_t>(static_cast<size_t>(n), cfg_.batch_depth_cap.size() - 1);
  const int cap = cfg_.batch_depth_cap[idx];
  return cap >= 0 ? std::min(md, cap) : md;
}

void BatchEngine::trim_drafts_by_conf(Req &r) const {
  if (!std::isfinite(cfg_.draft_conf_cut) || cfg_.draft_conf_cut <= 0.0f || !r.tree.empty() || r.drafts.empty() || r.conf.empty()) return;
  size_t keep = 0;
  while (keep < r.drafts.size() && keep < r.conf.size() && r.conf[keep] >= cfg_.draft_conf_cut) ++keep;
  if (keep < r.drafts.size()) {
    r.drafts.resize(keep);
    if (r.conf.size() > keep) r.conf.resize(keep);
  }
}

int BatchEngine::pick_depth(const std::vector<size_t> &going, int depth_max) {
  const int N = static_cast<int>(going.size());
  if (!cfg_.adaptive_depth || depth_max <= 0 || N > kSeqMax || m_.depth_fixed(N)) return depth_max;
  depth_max = std::min(depth_max, kDepthMax);
  int &cur = cur_depth_[N];
  if (cfg_.depth_reset_on_new_req && N == 1) {
    const uint64_t lone_id = active_[going[0]]->id;
    if (lone_id != last_lone_id_) {
      last_lone_id_ = lone_id;
      cur = depth_max;
      // Allow ~8 steps for the new request to observe its own acceptance before permitting a drop.
      const uint64_t hold = static_cast<uint64_t>(std::max(0, cfg_.depth_hold));
      depth_since_[1] = hold > 8 ? (spec_steps_ > hold - 8 ? spec_steps_ - (hold - 8) : 0) : spec_steps_;
    }
  }
  if (cur < 0 || cur > depth_max) cur = depth_max;
  if (const uint64_t ex = static_cast<uint64_t>(std::max(0, cfg_.depth_explore)); ex > 0) {
    if (m_.depth_probe(N)) {  // StepModel::depth_probe: each depth in turn, two steps in a row
      if (ex > 2 && spec_steps_ % ex < 2) return static_cast<int>(spec_steps_ / ex % static_cast<uint64_t>(depth_max + 1));
    } else if (spec_steps_ % ex == 0) {
      return depth_max;
    }
  }
  auto ms_of = [&](int d) -> double {
    const int rows = 1 + d;
    if (step_n_[N][rows] >= 3) return spec_ms_[N][rows];
    // a measured neighbour at this N, scaled by the model's relative cost
    for (int dd = 0; dd <= kDepthMax; ++dd) {
      const int r2 = 1 + dd;
      if (step_n_[N][r2] < 3) continue;
      const double a = m_.spec_cost(N, rows), b = m_.spec_cost(N, r2);
      if (a > 0 && b > 0) return spec_ms_[N][r2] * a / b;
    }
    return 0;
  };
  double best_v = 0, cur_v = 0;
  int best = cur;
  for (int d = 0; d <= depth_max; ++d) {
    const double ms = ms_of(d);
    if (ms <= 0) continue;
    double tok = 0;
    for (size_t i : going) {
      const Req &r = *active_[i];
      double e = 1, run = 1;
      for (int j = 0; j < d; ++j) {
        const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
        run *= p;
        e += run;
      }
      tok += e;
    }
    const double v = tok / ms;
    if (d == cur) cur_v = v;
    if (v > best_v) best_v = v, best = d;
  }
  if (best != cur && spec_steps_ - depth_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + cfg_.depth_margin))) {
    depth_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace) std::fprintf(stderr, "engine: draft depth at %d sequences %d -> %d (%.4f -> %.4f tokens per ms)\n", N, cur, best, cur_v, best_v);
    cur = best;
  }
  return cur;
}

double BatchEngine::expected_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  for (int j = 0; j < d && j < kDepthMax; ++j) {
    const float p = r.acc_p[j] >= 0 ? r.acc_p[j] : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    run *= p;
    e += run;
  }
  return e;
}

// Rows by the drafts' confidence (BatchConfig::conf_rows). A draft's chance is the acceptance learned for its position
// and the bin of its probability under the drafter (the position's engine-wide mean until that bin is seen). The bins:
// q in 10 linear bins, or with BatchConfig::conf_logit_bins logit(q) in 16 (conf_rows.hpp). With conf_fit_ the chance is
// conf::Fit's instead, and a token of SAM's tail has the chance that SAM gives it.
double BatchEngine::conf_tokens(const Req &r, int d) const {
  double e = 1, run = 1;
  const int neural = static_cast<int>(r.drafts.size()) - r.lk_tail;
  for (int j = 0; j < d && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    if (conf_fit_) {
      const float q = r.conf[static_cast<size_t>(j)];
      run *= j < neural ? fit_.chance(j, q) : q;
      e += run;
      continue;
    }
    const float c = conf_p_[j][conf::bin_of(r.conf[static_cast<size_t>(j)], cfg_.conf_logit_bins)];
    run *= c >= 0 ? c : glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    e += run;
  }
  return e;
}

// Running means per (position, bin), each starting from the position's engine-wide mean and following the last ~100
// outcomes (kConfAlpha): at 16 streams a bin sees many a second, so a slower drift than a request's own acc_p.
void BatchEngine::conf_observe(const Req &r, int drafted, int accepted) {
  constexpr float kConfAlpha = 0.01f;
  for (int j = 0; j < drafted && j <= accepted && j < kDepthMax && j < static_cast<int>(r.conf.size()); ++j) {
    if (conf_fit_) {
      fit_.observe(j, r.conf[static_cast<size_t>(j)], j < accepted);
      continue;
    }
    float &p = conf_p_[j][conf::bin_of(r.conf[static_cast<size_t>(j)], cfg_.conf_logit_bins)];
    if (p < 0) p = glob_p_[j] >= 0 ? glob_p_[j] : 0.6f;
    p += ((j < accepted ? 1.f : 0.f) - p) * kConfAlpha;
  }
}

// The step's rows per request (dec's order) from the model's layout set at N requests: for each layout (k requests b
// rows, the rest b2), the k requests whose expected tokens gain most from b rows over b2 take b; among the layouts
// that fit every request's capacity and replay a recorded step graph (StepModel::conf_replays, checked in the order
// the verify lays them out: the widest first), the one of the most expected tokens per ms of its update (conf::pick).
// A request's expected tokens come from its drafts' probabilities (conf_tokens), or from its acceptance history when it
// has none (a fresh prompt's drafts). drafts_held[k]: the drafts request k may verify. false: no request holds
// probabilities (a lookup step) or no layout qualifies; rr stays.
bool BatchEngine::conf_layout(const std::vector<size_t> &dec, const std::vector<int> &drafts_held, std::vector<int> &rr) const {
  const int N = static_cast<int>(dec.size());
  const std::vector<StepModel::RowClasses> set = m_.conf_layouts(N);
  if (set.empty()) return false;
  bool any_probs = false;
  for (size_t i : dec) {
    if (!active_[i]->tree.empty()) return false;  // a tree verifies on its own key (the set's graphs are chains)
    any_probs |= !active_[i]->conf.empty();
  }
  if (!any_probs) return false;
  auto value = [&](int k, int rows) {
    const Req &r = *active_[dec[static_cast<size_t>(k)]];
    const int d = std::min(drafts_held[static_cast<size_t>(k)], rows - 1);
    return r.conf.empty() ? expected_tokens(r, d) : conf_tokens(r, d);
  };
  std::vector<int> slots, rows;
  return conf::pick(
      set, N, value, [&](const StepModel::RowClasses &L) { return m_.conf_update_ms(N, L.rows(N)); },
      [&](int k, int r) { return r <= m_.capacity() - active_[dec[static_cast<size_t>(k)]]->pos; },
      [&](const std::vector<int> &cand, const StepModel::RowClasses &L) {
        slots.clear(), rows.clear();
        for (const bool wide : {true, false})  // spec_step's verify order: the widest segments first, stable
          for (int k = 0; k < N; ++k)
            if ((cand[static_cast<size_t>(k)] == L.b) == wide) slots.push_back(active_[dec[static_cast<size_t>(k)]]->slot), rows.push_back(cand[static_cast<size_t>(k)]);
        return m_.conf_replays(slots, rows);
      },
      rr);
}

double BatchEngine::ver_est(int N, int rows) const {
  if (N < 1 || N > kSeqMax) return 0;
  const int R = std::min(m_.step_rows_at(N), kHetRows);
  if (rows < N || rows > R) return 0;
  if (ver_n_[N][rows] >= 3) return ver_ms_[N][rows];
  const double a = m_.spec_cost_rows(N, rows, false);
  if (a <= 0) return 0;
  for (int off = 1; off <= R - N; ++off)  // the nearest measured count, the lower one first
    for (const int r2 : {rows - off, rows + off}) {
      if (r2 < N || r2 > R || ver_n_[N][r2] < 3) continue;
      if (const double b = m_.spec_cost_rows(N, r2, false); b > 0) return ver_ms_[N][r2] * a / b;
    }
  return 0;
}

// ms of a window step: the measured verify plus the model's drafting pass, else the model's whole cost.
double BatchEngine::het_step_ms(int N, int rows, bool drafting) const {
  const double m = m_.spec_cost_rows(N, rows, drafting), v = ver_est(N, rows);
  return v > 0 ? v + m - m_.spec_cost_rows(N, rows, false) : m;
}

// The tokens the d-th draft row of r is expected to give. A request the drafter was seldom tried on counts as a good
// one: its first steps draft, and the acceptance they show decides the later ones.
double BatchEngine::row_gain(const Req &r, int d, bool lookup) const {
  if (lookup) return lookup_row_gain(r.sam ? r.sam->rate() : 0.90f, d);
  if (r.acc_n[0] < kGainObs) return lookup_row_gain(0.90f, d);
  return expected_tokens(r, d) - expected_tokens(r, d - 1);
}

// Two classes. The one depth for all (pick_depth, d > 0) leaves max_rows - N (1 + d) rows free; k of the N going
// requests draft dhi > d, the k with the most expected tokens gained (the product of their acceptance through
// position dhi). Every (k, dhi) with N (1 + d) + k (dhi - d) <= max_rows and dhi <= StepModel::deep_depth is valued
// by expected tokens per ms: the verify of its rows (ver_est) + the accept at its deepest draft (measured per
// (sequences, depth), else a measured depth plus the model's difference, else the model's). Held unless another
// wins by kLayMargin, one change per depth_hold steps; pick_depth's exploring step keeps the one depth (its times
// stay measured), and midway between two of those the deeper class goes to the requests in turn (every request's
// position dhi keeps being observed).
void BatchEngine::pick_deep(const std::vector<size_t> &going, int d, std::vector<int> &depth) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  auto none = [&] {
    for (size_t i : going) active_[i]->lay_deep = false;
  };
  if (N < 2 || N > kSeqMax || d < 1) return none();
  const int dcap = std::min(kDepthMax, m_.deep_depth(N)), base = N * (1 + d);
  if (dcap <= d || base >= R || m_.draft_pass_ms(N, d) <= 0) return none();
  if (cfg_.depth_explore > 0 && spec_steps_ % static_cast<uint64_t>(cfg_.depth_explore) == 0) return;  // (the classes keep their requests)
  auto pass_of = [&](int x) -> double {
    if (deep_n_[N][x] >= 3) return deep_ms_[N][x];
    for (int off = 1; off <= kDepthMax; ++off)
      for (int y : {x - off, x + off})
        if (y >= 1 && y <= kDepthMax && deep_n_[N][y] >= 3) return std::max(0.0, deep_ms_[N][y] + m_.draft_pass_ms(N, x) - m_.draft_pass_ms(N, y));
    return m_.draft_pass_ms(N, x);
  };
  auto ms_of = [&](int rows, int x) -> double {
    double v = ver_est(N, rows);
    if (v <= 0) v = m_.spec_cost_rows(N, rows, false);
    return v > 0 ? v + pass_of(x) : 0.0;
  };
  // the requests by the tokens depth dhi adds to the one depth (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto gain = [&](int i, int dhi) {
    const Req &r = *active_[going[static_cast<size_t>(i)]];
    return expected_tokens(r, dhi) - expected_tokens(r, d);
  };
  auto rank = [&](int dhi) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) { return gain(i, dhi) * (active_[going[static_cast<size_t>(i)]]->lay_deep ? kLayStick : 1.0); };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  double tok0 = 0;
  for (size_t i : going) tok0 += expected_tokens(*active_[i], d);
  auto value = [&](int k, int dhi) -> double {
    if (k < 0 || k > N || (k > 0 && (dhi <= d || dhi > dcap)) || base + k * (dhi - d) > R) return -1;
    const double ms = ms_of(k > 0 ? base + k * (dhi - d) : base, k > 0 ? dhi : d);
    if (ms <= 0) return -1;
    double tok = tok0;
    if (k > 0) {
      rank(dhi);
      for (int i = 0; i < k; ++i) tok += gain(ord[static_cast<size_t>(i)], dhi);
    }
    return tok / ms;
  };
  int &ck = cur_k2_[N], &cd = cur_d2_[N];
  if (ck > 0 && value(ck, cd) < 0) ck = cd = 0;  // the held class does not fit this depth
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int dhi = d + 1; dhi <= dcap; ++dhi)
    for (int k = 1; k <= N && base + k * (dhi - d) <= R; ++k) {
      const double v = value(k, dhi);
      if (v > best_v) best_v = v, bk = k, bdp = dhi;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - deep_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    deep_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace)
      std::fprintf(stderr, "engine: deeper class at %d sequences (depth %d) %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, d, ck, cd, bk, bdp, cur_v,
                   best_v);
    ck = bk, cd = bdp;
  }
  // in turn (the class's requests are not changed by it); without a held class every 4th of those steps runs the widest
  // one at d + 1, so its accept's time and position d + 1 stay measured
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore);
  if (ex >= 2 && spec_steps_ % ex == ex / 2 && (ck > 0 ? ck < N : (spec_steps_ / ex) % 4 == 0)) {
    const int tk = ck > 0 ? ck : std::min(N - 1, R - base), td = ck > 0 ? cd : d + 1;
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < tk; ++i) depth[static_cast<size_t>((first + i) % N)] = td;
    return;
  }
  if (ck <= 0) return none();
  rank(cd);
  for (int i = 0; i < N; ++i) {
    const int j = ord[static_cast<size_t>(i)];
    active_[going[static_cast<size_t>(j)]]->lay_deep = i < ck;
    if (i < ck) depth[static_cast<size_t>(j)] = cd;
  }
}

// The next step's layout with unequal segments. k of the N going requests draft d tokens each
// (the k with the most expected tokens at d), the rest none; the (k, d), N + k d <= max_rows, with the most expected
// tokens per ms. ms = the verify of N + k d rows + the accept (a drafting pass or the context-only one), each this
// engine's measured time at N (the step's time split at the accept), else scaled from a measured neighbour by
// StepModel::spec_cost_rows, else the model's cost. The layout is held unless another wins by depth_margin, at most one
// change per depth_hold steps at a sequence count; every depth_explore-th step drafts for the requests in turn (each
// request's positions keep being observed), or under a drafting layout runs plain. The drafting requests themselves
// follow the expected tokens every step (the same cost). Called where pick_depth's one depth is 0.
std::vector<int> BatchEngine::pick_layout(const std::vector<size_t> &going) {
  const int N = static_cast<int>(going.size()), R = std::min(m_.step_rows_at(N), kHetRows);
  std::vector<int> out(static_cast<size_t>(N), 0);
  const int dcap = std::min({kDepthMax, m_.layout_depth(N), R - N});  // the model's cap at N
  if (N < 1 || N > kSeqMax || dcap <= 0) return out;
  explore_now_ = false;
  // under a drafting layout every depth_explore-th step runs plain: the plain verify's and the context accept's times
  // come from steady steps, not only from those around an admission. Under a plain layout every 4th of those drafts
  // for some requests in turn: such a pass also reads every context row deferred since the request last drafted,
  // so it is not timed and runs a quarter as often.
  const uint64_t ex = static_cast<uint64_t>(cfg_.depth_explore) * (cur_k_[N] > 0 ? 1 : 4);
  if (cfg_.depth_explore > 0 && spec_steps_ % ex == 0) {
    if (cur_k_[N] > 0) return out;
    explore_now_ = true;
    const int d = std::min(dcap, std::max(1, R / N - 1)), k = std::min(N, (R - N) / d);
    const int first = static_cast<int>((spec_steps_ / ex) % static_cast<uint64_t>(N));
    for (int i = 0; i < k; ++i) out[static_cast<size_t>((first + i) % N)] = d;
    return out;
  }
  // ms of a layout = its verify (rows) + its accept (drafts after it or not): measured, else a measured neighbour scaled
  // by the model's relative verify cost / the other accept plus the model's difference, else the model's whole cost
  auto ver_of = [&](int rows) -> double { return ver_est(N, rows); };
  auto pass_of = [&](bool dr) -> double {
    if (pass_n_[N][dr] >= 3) return pass_ms_[N][dr];
    const double md = m_.spec_cost_rows(N, N, dr) - m_.spec_cost_rows(N, N, !dr);
    return pass_n_[N][!dr] >= 3 ? std::max(0.0, pass_ms_[N][!dr] + md) : -1;
  };
  auto ms_of = [&](int rows, bool dr) -> double {
    const double v = ver_of(rows), p = pass_of(dr);
    if (v > 0 && p >= 0) return v + p;
    return m_.spec_cost_rows(N, rows, dr);
  };
  // the requests by expected tokens at depth d (best first)
  std::vector<int> ord(static_cast<size_t>(N));
  auto rank = [&](int d) {
    std::iota(ord.begin(), ord.end(), 0);
    auto key = [&](int i) {
      const Req &r = *active_[going[static_cast<size_t>(i)]];
      return expected_tokens(r, d) * (r.lay_draft ? kLayStick : 1.0);
    };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) > key(b); });
  };
  auto value = [&](int k, int d) -> double {
    if (k < 0 || k > N || (k > 0 && (d < 1 || d > dcap)) || N + k * d > R) return -1;
    const double ms = ms_of(N + k * d, k > 0);
    if (ms <= 0) return -1;
    double tok = N - k;
    if (k > 0) {
      rank(d);
      for (int i = 0; i < k; ++i) tok += expected_tokens(*active_[going[static_cast<size_t>(ord[static_cast<size_t>(i)])]], d);
    }
    return tok / ms;
  };
  int &ck = cur_k_[N], &cd = cur_d_[N];
  if (ck < 0 || value(ck, cd) < 0) {  // start from one depth for all (as without unequal segments), else no drafts
    const int d0 = std::min(dcap, R / N - 1);
    ck = d0 > 0 ? N : 0, cd = d0 > 0 ? d0 : 0;
  }
  double best_v = value(0, 0), cur_v = value(ck, cd);
  int bk = 0, bdp = 0;
  for (int d = 1; d <= dcap; ++d)
    for (int k = 1; k <= N && N + k * d <= R; ++k) {
      const double v = value(k, d);
      if (v > best_v) best_v = v, bk = k, bdp = d;
    }
  if ((bk != ck || (bk > 0 && bdp != cd)) && spec_steps_ - lay_since_[N] >= static_cast<uint64_t>(cfg_.depth_hold) &&
      (cur_v <= 0 || best_v > cur_v * (1 + kLayMargin))) {
    lay_since_[N] = spec_steps_;
    static const bool trace = util::env_starts_with_one("XEN_DEPTH_TRACE");
    if (trace) std::fprintf(stderr, "engine: layout at %d sequences %d x depth %d -> %d x depth %d (%.4f -> %.4f tokens per ms)\n", N, ck, cd, bk, bdp, cur_v, best_v);
    ck = bk, cd = bdp;
  }
  if (ck > 0) {
    rank(cd);
    for (int i = 0; i < ck; ++i) out[static_cast<size_t>(ord[static_cast<size_t>(i)])] = cd;
  }
  return out;
}

void BatchEngine::retire(size_t i, Finish f) {
  Req &r = *active_[i];
  if (cfg_.lookup > 0) {
    if (auto pf = engine_prefetcher(this, false)) pf->cancel_and_wait(r.id);
  }
  if (r.sam) {
    sam_sync(r);
    if (f != Finish::error && r.generated > 0) {
      if (const auto &corpus = r.sam->corpus()) {
        // Publish prompt-tail overlap + generated output into the cross-session RAM REST corpus.
        const auto &hist = r.sam->history();
        const size_t start = r.prompt_len > static_cast<size_t>(SuffixDrafter::kMaxMatch)
                                 ? (r.prompt_len - static_cast<size_t>(SuffixDrafter::kMaxMatch))
                                 : 0;
        if (hist.size() > start)
          corpus->ingest(std::span<const int32_t>(hist.data() + start, hist.size() - start));
      }
    }
  }
  static const bool req_log = util::env_flag("XEN_REQ_LOG");
  if (req_log) {
    const auto now = clock::now();
    const bool any = r.generated > 0 && r.t_first != clock::time_point{};
    const double ttft = any ? dsec(r.t_first - r.t_submit).count() : -1.0, dec_s = any ? dsec(now - r.t_first).count() : 0.0;
    std::fprintf(stderr, "REQ_DONE id=%llu slot=%d prompt=%zu cached=%zu gen=%d ttft_s=%.2f decode_s=%.2f tok_s=%.1f steps=%u tok_per_step=%.2f peers=%.2f finish=%d\n",
                 static_cast<unsigned long long>(r.id), r.slot, r.prompt_len, r.cached, r.generated, ttft, dec_s,
                 dec_s > 0 && r.generated > 1 ? (r.generated - 1) / dec_s : 0.0, r.dec_steps,
                 r.dec_steps ? static_cast<double>(r.generated) / r.dec_steps : 0.0,
                 r.dec_steps ? static_cast<double>(r.dec_peers) / r.dec_steps : 0.0, static_cast<int>(f));
  }
  if (r.slot >= 0) {
    m_.steer_end(r.slot, false);
    if (pc_on_) {  // the slot keeps its sequence (pages, live state, snapshots)
      if (f != Finish::error) store_commit(r);
      pc_park(r, f);
    } else if (kv_shared_) {
      m_.kv_release(r.slot);  // the pages back to the pool
    }
    free_slots_.push_back(r.slot);
  }
  ended_ = true;
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.finished_by[static_cast<int>(f)]++;
    stats_.e2e.observe(dsec(clock::now() - r.t_submit).count());
    if (f != Finish::cancelled) stats_.requests_finished++;
    stats_.running = static_cast<uint32_t>(running_now() - 1);
  }
  active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
}

// The model recovered from an error (StepModel::recover): every running request ends with Finish::error (one finish
// event each, on the last event this loop made for it, so its tokens so far still go out), the slots' states are dropped
// (a fresh sequence at the next admission) and the queue goes on.
void BatchEngine::fail_active(const std::string &what) {
  std::fprintf(stderr, "engine: model error, %zu running request(s) end with an error, the engine goes on: %s\n", active_.size(), what.c_str());
  pf_pend_ = PfPending{};
  if (in_pend_) inputs_drop(in_pend_->id);
  for (size_t i = active_.size(); i-- > 0;) {
    Req &r = *active_[i];
    r.aborted = true;
    auto ev = std::find_if(events_.rbegin(), events_.rend(), [&](const Event &e) { return e.id == r.id; });
    if (ev == events_.rend()) {
      Event e;
      e.id = r.id;
      events_.push_back(std::move(e));
      ev = events_.rbegin();
    }
    ev->finish = Finish::error;
    ev->error = "model error: " + what;
    retire(i, Finish::error);
  }
  while (!loading_.empty()) {
    const std::unique_ptr<Req> r = store_unload(loading_.size() - 1);
    Event e;
    e.id = r->id;
    e.finish = Finish::error;
    e.error = "model error: " + what;
    events_.push_back(std::move(e));
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.finished_by[static_cast<int>(Finish::error)]++;
    stats_.running = static_cast<uint32_t>(running_now());
  }
  const int slots = std::min(m_.slots(), m_.max_rows());
  if (pc_on_)
    for (int s = 0; s < slots; ++s) pc_evict(s, false);
  free_slots_.clear();  // also a slot that an admission took before the throw
  for (int s = slots - 1; s >= 0; --s) free_slots_.push_back(s);
  if (!events_.empty() && sink_) sink_->on_events(events_.data(), events_.size());
  events_.clear();
}

void BatchEngine::kv_stats() {
  const int64_t pool = m_.kv_pool_tokens();
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.kv_pool_tokens = pool;
  stats_.kv_used_tokens = pool > 0 ? pool - m_.kv_free_tokens() : 0;
  stats_.kv_full_speed_tokens = pool > 0 ? m_.kv_full_speed_tokens() : 0;
}

// Every member's first token of a finished call for several requests, read before anything reuses the head
// (the first member's first drafts, a decode step): the logits row of a sampled request, the device's pick, the
// logprobs of a greedy one.
void BatchEngine::pf_group_read() {
  for (auto &mb : pf_pend_.group) {
    if (mb.read) continue;
    const auto it = std::find_if(active_.begin(), active_.end(), [&](const auto &q) { return q->id == mb.id; });
    if (it == active_.end()) throw std::logic_error("batch engine: a merged prefill call lost a request");
    Req &r = **it;
    m_.prefill_result(r.slot);
    if (r.host) m_.prefill_logits(mb.row);
    mb.tok = m_.prefill_pick();
    if (!r.host && r.params.logprobs >= 0) {
      m_.prefill_logprobs(mb.tok, r.params.logprobs, mb.lp);
      mb.has_lp = true;
    }
    mb.read = true;
  }
}

// A request leaves (cancelled, preempted) while the call it shares is in parts: the call runs to its end now (an abort
// would break every member's slot), the others' first tokens are read and they complete in the loop's prefill stage.
// True when id was a member.
bool BatchEngine::pf_group_leave(uint64_t id) {
  if (!pf_pend_.active || pf_pend_.group.empty()) return false;
  const auto it = std::find_if(pf_pend_.group.begin(), pf_pend_.group.end(), [&](const auto &mb) { return mb.id == id; });
  if (it == pf_pend_.group.end()) return false;
  if (!pf_pend_.finished) {
    const auto ta = clock::now();
    while (!m_.prefill_advance(std::max(1, m_.prefill_layers()))) {
    }
    pf_pend_.ms += std::chrono::duration<double, std::milli>(clock::now() - ta).count();
    ++pf_pend_.parts;
    pf_pend_.finished = true;
  }
  pf_pend_.group.erase(it);
  pf_group_read();
  if (pf_pend_.group.empty()) pf_pend_.active = false;
  return true;
}

bool BatchEngine::inputs_wait(Req &r, double budget_ms) {
  if (r.inputs_ready) return false;
  const int rest = static_cast<int>(r.prompt.size() - r.prefilled);
  if (!m_.prefill_inputs_begin(r.slot, r.prompt.data() + r.prefilled, rest)) {
    r.inputs_ready = true;
    return false;
  }
  in_pend_ = InputsPending{.id = r.id};
  inputs_part(budget_ms);
  return budget_ms > 0;
}

void BatchEngine::inputs_part(double budget_ms) {
  const auto t0 = clock::now();
  bool done = m_.prefill_inputs_advance(budget_ms);
  while (!done && budget_ms <= 0) done = m_.prefill_inputs_advance(budget_ms);
  const double ms = dsec(clock::now() - t0).count() * 1e3;
  in_pend_->ms += ms;
  ++in_pend_->parts;
  static const bool part_log = util::env_flag("XEN_PF_LOG");  // each part of a prompt's input work
  if (part_log)
    std::fprintf(stderr, "pf-inputs at %.1f took %.1f ms%s\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), ms,
                 done ? std::format(" (last; {} parts, {:.1f} ms)", in_pend_->parts, in_pend_->ms).c_str() : "");
  if (!done) return;
  for (auto &a : active_)
    if (a->id == in_pend_->id) a->inputs_ready = true;
  in_pend_.reset();
}

void BatchEngine::inputs_drop(uint64_t id) {
  if (!in_pend_ || in_pend_->id != id) return;
  m_.prefill_inputs_abort();
  in_pend_.reset();
}

void BatchEngine::preempt_now(size_t i) {
  Req &r = *active_[i];
  inputs_drop(r.id);
  if (pf_group_leave(r.id)) {
  } else if (pf_pend_.active && pf_pend_.id == r.id) {  // its split prefill call ends here
    m_.prefill_abort();
    pf_pend_.active = false;
  }
  if (store_) {  // it comes back from host RAM instead of reading its prompt again
    store_commit(r);
    store_settle(r.slot);
  }
  m_.kv_release(r.slot);
  if (pc_on_) pc_free_snaps(r.slot);  // its pages are gone, and every snapshot over them
  r.preempt = true;
}

std::vector<size_t> BatchEngine::kv_ensure(const std::vector<size_t> &cand0, std::vector<std::pair<size_t, Finish>> &done) {
  std::vector<size_t> cand = cand0;
  auto in_done = [&](size_t i) { return std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; }); };
  if (tiers_ > 1) {  // a step past its YaRN tier's positions: it resumes (re-prefills) in the tier that holds it
    const int lk_rows = lookup_only_rows_for(m_, cfg_);
    const int64_t ahead = lk_rows >= 2 ? lookup_only_kv_ahead(m_, lk_rows)
                                       : m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth()));  // + the wide step
    bool any = false;
    for (size_t i : cand) {
      Req &r = *active_[i];
      if (r.preempt || in_done(i) || r.tier + 1 >= tiers_ || r.pos + ahead <= m_.rope_tier_limit(r.tier)) continue;
      preempt_now(i);
      any = true;
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.yarn_retiers++;
    }
    if (any) {
      std::vector<size_t> keep;
      for (size_t i : cand)
        if (!active_[i]->preempt) keep.push_back(i);
      cand.swap(keep);
    }
  }
  if (!kv_shared_) return cand;
  // requests that ended in this loop's prefill: their pages are free now (the prefix cache: they keep them until
  // retire parks them, unless a reservation below needs them)
  if (!pc_on_)
    for (const auto &d : done)
      if (active_[d.first]->slot >= 0) m_.kv_release(active_[d.first]->slot);
  // pages for a step come from parked sequences first, then from the requests that just ended
  auto free_cached = [&]() -> bool {
    if (!pc_on_) return false;
    if (pc_evict_lru(-1, -1)) return true;
    for (const auto &d : done) {
      Req &q = *active_[d.first];
      if (q.slot >= 0 && !q.pc_dropped && m_.kv_held_tokens(q.slot) > 0) {
        if (store_) {
          store_commit(q);
          store_settle(q.slot);
        }
        m_.kv_release(q.slot);
        pc_free_snaps(q.slot);
        q.pc_dropped = true;
        return true;
      }
    }
    if (!loading_.empty()) {  // a request whose cache is still on its way waits again, before a running one is preempted
      resume_.push_front(store_unload(loading_.size() - 1));
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.waiting++;
      stats_.running = static_cast<uint32_t>(running_now());
      return true;
    }
    return false;
  };
  // the positions a step writes: its rows (1 + drafts) and the drafter passes after it (up to the next drafts)
  const int lk_rows = lookup_only_rows_for(m_, cfg_);
  const int64_t ahead = lk_rows >= 2 ? lookup_only_kv_ahead(m_, lk_rows)
                                     : m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth()));  // the wide step's rows too
  std::vector<size_t> order = cand;  // oldest admitted first: the youngest are the ones preempted
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return active_[a]->t_admit < active_[b]->t_admit; });
  for (size_t i : order) {
    Req &r = *active_[i];
    if (r.preempt) continue;
    const int64_t need = std::min<int64_t>(m_.capacity(), r.pos + ahead);
    lend_pressure(r.slot, need, -1, -1);
    while (!m_.kv_reserve(r.slot, need)) {
      if (free_cached()) continue;  // 
      // the youngest request still holding pages, this one included (an older request never yields to a younger)
      size_t victim = active_.size();
      int holders = 0;
      for (size_t k = 0; k < active_.size(); ++k) {
        const Req &v = *active_[k];
        if (v.preempt || in_done(k)) continue;
        ++holders;
        if (victim == active_.size() || v.t_admit > active_[victim]->t_admit) victim = k;
      }
      if (holders <= 1) {  // alone and still short: a pool smaller than this request's need (the model forbids it)
        Event e;
        e.id = r.id;
        e.finish = Finish::length;
        events_.push_back(std::move(e));
        done.push_back({i, Finish::length});
        break;
      }
      preempt_now(victim);
      if (victim == i) break;
    }
  }
  std::vector<size_t> dec;
  for (size_t i : cand)
    if (!active_[i]->preempt && !in_done(i)) dec.push_back(i);
  return dec;
}

// ----: the prefix cache ----
//
// Every slot's cache entry (pc_[slot]) describes what a new request may continue from it:
//   - while a request runs on the slot: its snapshots (taken after its prefill calls, positions <= what it prefilled);
//     the tokens behind them are the request's own (prompt, then output);
//   - once it finished (parked): hist = the tokens behind the slot's state plus the one after them (the drafter's KV row
//     before a position was written from the token at that position), live = the position its live state stands at,
//     and the snapshots. The slot keeps its KV pages until it is evicted (a request needs them) or taken.
// A state at position R serves a prompt T when T[0, R) == hist[0, R), R < |T| (one token is left to prefill: its row
// gives the first output) and, for a model with a drafter (prefix_strict), T[R] == hist[R] too.

namespace {
// the length of the common prefix of a and the concatenation b1 ++ b2
int64_t lcp2(const std::vector<int32_t> &a, const int32_t *b1, size_t n1, const std::vector<int32_t> &b2) {
  const size_t n = std::min(a.size(), n1 + b2.size());
  size_t i = 0;
  for (; i < n; ++i)
    if (a[i] != (i < n1 ? b1[i] : b2[i - n1])) break;
  return static_cast<int64_t>(i);
}
}  // namespace

const BatchEngine::Req *BatchEngine::busy(int slot) const {
  for (const auto &r : active_)
    if (r->slot == slot) return r.get();
  return nullptr;
}

bool BatchEngine::is_free(int slot) const { return std::find(free_slots_.begin(), free_slots_.end(), slot) != free_slots_.end(); }

// Where a request's prefill call is cut so a snapshot exists for the conversation's next turn: its prefix_mark rounded
// down to snap_align, and at least snap_align rows before the prompt's end (on the dense 27B the rows of a call under 64
// rows differ in the last bits from the same rows inside a longer call; 64+ rows at multiples of 64 are bit-identical),
// so both sides of the cut keep a cold prefill's numerics. -1: no cut.
// A cold prompt without a mark that fits one call leaves no snapshot at all: with StepModel::snap_unmarked its end is the mark.
int64_t BatchEngine::pc_cut(const Req &r) const {
  if (!pc_on_) return -1;
  const int64_t al = std::max(1, m_.snap_align()), TN = static_cast<int64_t>(r.prompt.size());
  const bool unmarked = r.params.prefix_mark < 0 && r.cached == 0 && TN <= m_.prefill_chunk() && m_.snap_unmarked();
  const int64_t mark = unmarked ? TN : r.params.prefix_mark;
  if (mark < 0 || mark < cfg_.prefix_mark_min || (al == 1 && mark >= TN)) return -1;  // (al 1: the last call's end is a snapshot)
  const int64_t mk = std::min<int64_t>(mark, TN - 1);
  const int64_t a = std::min<int64_t>(mark / al * al, (TN - al) / al * al);
  // prefix_mark_last: the mark's aligned position when it is the cold run's last call start (a call ends there anyway)
  if (cfg_.prefix_mark_last) {
    const int64_t ch = std::max(1, m_.prefill_chunk()), a2 = mk / al * al;
    if (a2 > a && a2 > 0 && a2 == (TN - 1) / ch * ch) return a2;
  }
  return a > 0 && TN - al >= 0 ? a : -1;
}

// The rows of r's next prefill call when nothing decodes. Up to prefill_chunk rows, ending at the request's cut (pc_cut)
// and never leaving fewer than snap_align rows to a later call, except the one a cold prefill has too: from position 0
// that is the schedule (calls at multiples of the chunk, the last one possibly short); from a cached prefix R (a
// multiple of snap_align) every boundary is a multiple of snap_align and every call has snap_align+ rows or is the cold
// run's own short last call, so the rows keep a cold prefill's numerics.
bool BatchEngine::pc_inside(const Req &r) const {
  return cfg_.prefix_inside && m_.snap_inside() && !(r.params.prompt_logprobs >= 0 && !r.resumed);
}

int BatchEngine::pf_call_rows(const Req &r) const {
  const int64_t p = static_cast<int64_t>(r.prefilled), TN = static_cast<int64_t>(r.prompt.size());
  const int64_t ch = std::max(1, m_.prefill_chunk()), al = std::max(1, m_.snap_align());
  int64_t t = TN;  // the next boundary every run has
  // a cut the model snapshots inside a call ends no call
  if (const int64_t a = pc_cut(r); a > p && !pc_inside(r)) t = std::min(t, a);
  if (const int64_t h = r.share_cut; h > p && !pc_inside(r)) t = std::min(t, h);  // a waiting request continues from there (pc_leader)
  if (const int64_t c_last = (TN - 1) / ch * ch; TN - c_last < al && c_last > p) t = std::min(t, c_last);
  int64_t n = std::min(ch, t - p);
  if (const int64_t rest = t - p - n; rest > 0 && rest < al) n = (t - p - al) / al * al;
  return static_cast<int>(std::max<int64_t>(n, 1));
}

int64_t BatchEngine::pc_tip(int slot) const {
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  int64_t t = c.live;
  if (!c.snaps.empty()) t = std::max(t, c.snaps.back().pos);
  return t;
}

void BatchEngine::pc_stats() {
  std::lock_guard<std::mutex> lk(stats_mu_);
  stats_.prefix_snapshots = static_cast<uint32_t>(pc_count_);
  if (snap_host_bytes_) stats_.prefix_host_bytes = static_cast<uint64_t>(pc_count_) * *snap_host_bytes_;
}

void BatchEngine::pc_free_snaps(int slot) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  for (const Snap &s : c.snaps) m_.snap_free(s.id);
  pc_count_ -= static_cast<int>(c.snaps.size());
  c.snaps.clear();
}

void BatchEngine::pc_drop(int slot, int64_t above) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  while (!c.snaps.empty() && c.snaps.back().pos > above) {
    m_.snap_free(c.snaps.back().id);
    c.snaps.pop_back();
    --pc_count_;
  }
}

void BatchEngine::pc_evict(int slot, bool archive) {
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (archive && !store_ && m_.ram_prefix_capacity() > 0 && !c.hist.empty()) {  // (the store has its copy already)
    const int64_t al = std::max(1, m_.snap_align());
    // Archive the newest marked boundary (shared system prompt / turn prefix) as well as the deepest
    // aligned snapshot so both sibling prompts and exact next-turn continuations hit host-RAM cache.
    int64_t mark_pos = -1;
    for (auto it = c.snaps.rbegin(); it != c.snaps.rend(); ++it)
      if (it->mark) {
        mark_pos = it->pos;
        break;
      }
    int64_t top_pos = !c.snaps.empty() ? c.snaps.back().pos : -1;
    if (c.live >= cfg_.prefix_min_tokens && c.live % al == 0 && c.live > top_pos) top_pos = c.live;
    if (mark_pos >= cfg_.prefix_min_tokens && static_cast<size_t>(mark_pos) <= c.hist.size())
      m_.ram_prefix_save(slot, mark_pos, std::span<const int32_t>(c.hist.data(), static_cast<size_t>(mark_pos)));
    if (top_pos >= cfg_.prefix_min_tokens && top_pos != mark_pos && static_cast<size_t>(top_pos) <= c.hist.size())
      m_.ram_prefix_save(slot, top_pos, std::span<const int32_t>(c.hist.data(), static_cast<size_t>(top_pos)));
  }
  store_settle(slot);
  pc_free_snaps(slot);
  c.hist.clear();
  c.hist.shrink_to_fit();
  c.live = -1;
  c.pend = -1;
  c.session.clear();
  if (kv_shared_) m_.kv_release(slot);
}

void BatchEngine::pc_clear() {
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    if (busy(s)) continue;
    pc_evict(s, false);
  }
  pc_stats();
}

void BatchEngine::pc_park(Req &r, Finish f) {
  SlotCache &c = pc_[static_cast<size_t>(r.slot)];
  c.tick = ++pc_tick_;
  c.parked = clock::now();
  if (r.pc_dropped || f == Finish::error || r.forget) {  // its pages went to a decode step this loop (or its state is not trusted)
    pc_evict(r.slot, !r.forget);
    return;
  }
  c.session = r.params.session_id;
  c.agent = r.params.agent;
  c.last_used_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  c.hist.clear();
  c.pend = static_cast<int64_t>(r.prefilled == r.prompt.size() ? r.prompt_len : r.prefilled);
  if (r.prefilled == r.prompt.size()) {  // the prompt, then every emitted token (the last one not fed yet)
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prompt_len));
    c.hist.insert(c.hist.end(), r.out.begin(), r.out.end());
  } else {  // inside its prompt: the tokens fed and the next one
    c.hist.assign(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(std::min(r.prompt.size(), r.prefilled + 1)));
  }
  // a live state whose rows past the prompt came from decode steps continues only with prefix_live: the cold run would
  // prefill those tokens (other numerics); one made of prefill rows only, at the alignment, always. Decode rows written
  // under activation steering continue nothing: a prompt is read unsteered, so no request's cold run gives those rows
  const bool exact = r.pos <= static_cast<int64_t>(r.prompt.size()) && r.pos % std::max(1, m_.snap_align()) == 0;
  const bool decode_rows_continue = cfg_.prefix_live && !r.params.steer.on;
  c.live = !r.aborted && r.pos >= cfg_.prefix_min_tokens && (exact || decode_rows_continue) && m_.snap_live(r.slot) ? r.pos : -1;
  if (c.live < 0 && c.snaps.empty()) pc_evict(r.slot);  // nothing to continue from: the pages go back
}

// The snapshot of slot c the store gives up first: not the newest one and not the newest two marks; of the rest, the one
// whose removal leaves the smallest gap relative to its distance from the newest (so snapshots thin out geometrically
// away from where the sequence is: an edit near its end recomputes little, one near its start up to about its distance).
size_t BatchEngine::pc_victim(const SlotCache &c) const {
  const size_t n = c.snaps.size();
  if (n <= 1) return 0;
  std::vector<bool> keep(n, false);
  keep[n - 1] = true;
  for (size_t i = n, marks = 0; i-- > 0 && marks < 2;)
    if (c.snaps[i].mark) keep[i] = true, ++marks;
  const double tip = static_cast<double>(c.snaps[n - 1].pos);
  size_t best = n;
  double cost = 1e300;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (keep[i]) continue;
    const double lo = i > 0 ? static_cast<double>(c.snaps[i - 1].pos) : 0.0, hi = static_cast<double>(c.snaps[i + 1].pos);
    const double v = (hi - lo) / (tip - lo + 1.0);
    if (v < cost) cost = v, best = i;
  }
  return best < n ? best : 0;  // every one kept: the oldest
}

// prefix_slot_reserve: another slot's newest snapshot (the furthest point its sequence continues from: on a parked slot
// with prefix_mark_last its prompt's last aligned call end, where the next turn resumes) is kept; one per slot, so a
// store of more than twice the slots always leaves the asking slot room. Its own snapshots are never reserved against it.
bool BatchEngine::pc_reserved(int slot, size_t k, int current) const {
  if (!cfg_.prefix_slot_reserve || slot == current) return false;
  const SlotCache &c = pc_[static_cast<size_t>(slot)];
  size_t j = c.snaps.size();
  if (!busy(slot) && c.pend > 0) {  // (a drafter: a state at p continues only a prompt that matches token p too)
    const bool strict = m_.prefix_strict();
    while (j > 0 && (strict ? c.snaps[j - 1].pos >= c.pend : c.snaps[j - 1].pos > c.pend)) --j;
  }
  return j > 0 && k == j - 1;
}

bool BatchEngine::pc_free_one(int current, bool mark) {
  // a full store gives up a plain (unmarked) snapshot first: of the least recently used slot (the asking slot last), not
  // a slot's newest unless no other is left. A plain snapshot never displaces a marked one (the next turns' resume points)
  {
    int vs = -1;
    size_t vk = 0;
    int vlevel = 9;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      for (size_t k = 0; k < c.snaps.size(); ++k) {
        if (c.snaps[k].mark || pc_reserved(s, k, current)) continue;
        const int level = (k + 1 == c.snaps.size() ? 2 : 0) + (s == current ? 1 : 0);
        const bool better = vs < 0 || level < vlevel || (level == vlevel && c.tick < pc_[static_cast<size_t>(vs)].tick);
        if (better) vs = s, vk = k, vlevel = level;
      }
    }
    if (vs >= 0) {
      SlotCache &c = pc_[static_cast<size_t>(vs)];
      m_.snap_free(c.snaps[vk].id);
      c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(vk));
      --pc_count_;
      if (c.snaps.empty() && c.live < 0 && !busy(vs)) pc_evict(vs);
      return true;
    }
  }
  if (!mark) return false;
  // the snapshot slot s gives up (pc_victim; with prefix_slot_reserve the oldest unreserved one when that is reserved);
  // n = none it may give
  auto pick = [&](int s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    size_t k = pc_victim(c);
    if (!pc_reserved(s, k, current)) return k;
    for (k = 0; k < c.snaps.size(); ++k)
      if (!pc_reserved(s, k, current)) return k;
    return c.snaps.size();
  };
  int victim = -1;
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (c.snaps.empty() || pick(s) >= c.snaps.size()) continue;
    // the least recently used slot; the slot asking only when no other holds a snapshot
    const bool better = victim < 0 || (s != current && (victim == current || c.tick < pc_[static_cast<size_t>(victim)].tick));
    if (better) victim = s;
  }
  if (victim < 0) return false;
  SlotCache &c = pc_[static_cast<size_t>(victim)];
  const size_t k = pick(victim);
  m_.snap_free(c.snaps[k].id);
  c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
  --pc_count_;
  if (c.snaps.empty() && c.live < 0 && !busy(victim)) pc_evict(victim);
  return true;
}

void BatchEngine::pc_snapshot(int slot, int64_t pos, bool mark, bool inside) {
  constexpr size_t kSlotSnaps = 8;  // per slot: what pc_victim thins down to
  SlotCache &c = pc_[static_cast<size_t>(slot)];
  if (!c.snaps.empty() && c.snaps.back().pos >= pos) pc_drop(slot, pos - 1);  // the same position again: the newer state
  auto save = [&] { return inside ? m_.snap_take() : m_.snap_save(slot); };
  int id = save();
  if (id == -2) return;  // nothing captured inside the call
  while (id < 0) {
    if (!pc_free_one(slot, mark)) return;  // nothing it may displace
    id = save();
  }
  c.snaps.push_back({pos, id, mark, m_.snap_prompt_min(id)});
  ++pc_count_;
  while (c.snaps.size() > kSlotSnaps) {
    const size_t k = pc_victim(c);
    m_.snap_free(c.snaps[k].id);
    c.snaps.erase(c.snaps.begin() + static_cast<std::ptrdiff_t>(k));
    --pc_count_;
  }
}

bool BatchEngine::pc_evict_lru(int keep_a, int keep_b) {
  int victim = -1;
  for (int s : free_slots_) {
    if (s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0) continue;
    if (victim < 0 || pc_[static_cast<size_t>(s)].tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
  }
  if (victim < 0) return false;
  pc_evict(victim);
  return true;
}

// ---- KV lending vs the prefix cache (BatchConfig::lend_park_s / lend_pressure) ----

void BatchEngine::lend_park_timeout() {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return;
  const auto now = clock::now();
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s) || dsec(now - c.parked).count() < cfg_.lend_park_s) continue;
    std::fprintf(stderr, "engine: KV lending: a parked sequence (slot %d, %lld tokens) dropped after %.0f s parked: its pages go back to the lent experts\n",
                 s, static_cast<long long>(m_.kv_held_tokens(s)), dsec(now - c.parked).count());
    pc_evict(s);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_park_drops++;
  }
  pc_stats();
}

double BatchEngine::lend_park_wait_s() const {
  if (!pc_on_ || !kv_shared_ || cfg_.lend_park_s <= 0) return -1;
  const auto now = clock::now();
  double w = -1;
  for (int s : free_slots_) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    if (m_.kv_held_tokens(s) <= 0 || !m_.kv_blocks_lend(s)) continue;
    const double left = std::max(0.0, cfg_.lend_park_s - dsec(now - c.parked).count());
    w = w < 0 ? left : std::min(w, left);
  }
  return w;
}

void BatchEngine::lend_pressure(int slot, int64_t tokens, int keep_a, int keep_b) {
  const bool full_speed = cfg_.kv_admit_full_speed;  // parked sequences leave before the experts do
  if (!pc_on_ || !kv_shared_ || (cfg_.lend_pressure == "kv" && !full_speed)) return;
  const bool idle_only = cfg_.lend_pressure == "idle" && !full_speed;
  const auto now = clock::now();
  while (m_.kv_reserve_lends(slot, tokens)) {
    int victim = -1;
    for (int s : free_slots_) {
      if (s == slot || s == keep_a || s == keep_b || m_.kv_held_tokens(s) <= 0 || (!full_speed && !m_.kv_blocks_lend(s))) continue;
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      if (idle_only && dsec(now - c.parked).count() < cfg_.lend_grace_s) continue;
      if (victim < 0 || c.tick < pc_[static_cast<size_t>(victim)].tick) victim = s;
    }
    if (victim < 0) return;
    pc_evict(victim);
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.lend_pressure_drops++;
  }
}

int BatchEngine::tier_for(int64_t n, int64_t rem) const {
  const int lk_rows = lookup_only_rows_for(m_, cfg_);
  const int64_t ahead = lk_rows >= 2 ? lookup_only_kv_ahead(m_, lk_rows)
                                     : m_.kv_ahead(std::max(m_.draft_depth(1), m_.wide_depth()));
  const int64_t margin = std::max<int64_t>(64, 2 * ahead);
  for (int t = 0; t + 1 < tiers_; ++t) {
    const int64_t L = m_.rope_tier_limit(t);
    if (n + std::max(margin, std::min(rem, L / 4)) <= L) return t;
  }
  return tiers_ - 1;
}

// The longest usable cached prefix of T: a parked slot's live state or any slot's snapshot (src -1: none).
BatchEngine::PcCand BatchEngine::pc_find(const std::vector<int32_t> &T, int tier) const {
  PcCand best;
  const bool strict = m_.prefix_strict();
  const int64_t TN = static_cast<int64_t>(T.size());
  const int64_t al = std::max(1, m_.snap_align()), chunk = std::max(1, m_.prefill_chunk());
  for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
    const SlotCache &c = pc_[static_cast<size_t>(s)];
    const Req *b = busy(s);
    if (tiers_ > 1 && c.tier != tier) continue;  // another YaRN tier's rows
    if (b ? c.snaps.empty() : (c.hist.empty() || (c.live < 0 && c.snaps.empty()))) continue;
    const int64_t L = b ? lcp2(T, b->prompt.data(), b->prompt_len, b->out) : lcp2(T, c.hist.data(), c.hist.size(), {});
    // the calls from R keep a cold prefill's numerics (pf_call_rows) unless fewer than snap_align rows are left and
    // the cold run's last call does not start at R
    auto continues = [&](int64_t R) { return R >= cfg_.prefix_min_tokens && R < TN && (strict ? R < L : R <= L); };
    auto usable = [&](int64_t R) { return continues(R) && (TN - R >= al || R == (TN - 1) / chunk * chunk); };
    // prefix_live gives up a cold prefill's numerics for the live state already (its rows past the prompt came from
    // decode steps), so it continues a prompt however few rows follow it; refusing a short follow-up turn re-reads
    // it from an older snapshot, or from position 0 once a full store has given the slot's snapshots up
    auto live_usable = [&](int64_t R) { return cfg_.prefix_live ? continues(R) : usable(R); };
    // ties: a parked slot's live state (nothing to copy), then its snapshot, then a running slot's snapshot
    auto better = [&](int64_t R, int rank) { return best.src < 0 || R > best.R || (R == best.R && rank > best.rank); };
    if (!b && c.live >= 0 && live_usable(c.live) && better(c.live, 2)) best = {s, c.live, -1, 2};
    for (size_t k = c.snaps.size(); k-- > 0;)
      if (TN >= c.snaps[k].min_prompt && usable(c.snaps[k].pos)) {
        if (better(c.snaps[k].pos, b ? 0 : 1)) best = {s, c.snaps[k].pos, static_cast<int>(k), b ? 0 : 1};
        break;
      }
  }
  return best;
}

// In-flight prefix sharing (BatchConfig::prefix_share). A waiting request whose prompt starts like the prompt a running
// request is still prefilling would be placed before that prefill has left a snapshot, and prefill the common part
// again (N requests on one document: N prefills of it). pc_leader names the running request to wait for and the
// position `cut` (a multiple of snap_align both prompts can be cut at): the leader's snapshot is taken there
// (Req::share_cut: inside its call when the model can, StepModel::snap_inside, so the leader's calls and rows are the
// ones it runs alone; else its call ends there), then the waiting request is placed as any other and forks from it.
// A request arriving while the leader's call over `cut` is already running continues from the call end before it. It
// waits only while that
// saves it at least prefix_min_tokens the leader has not prefilled yet, and only when no cached state would take it
// further than the leader is now (prefill calls run one at a time, so the wait is the time of rows it would have
// prefilled itself). Null: place it now.
BatchEngine::Req *BatchEngine::pc_leader(const std::vector<int32_t> &T, int tier, int64_t &cut) const {
  cut = -1;
  if (!pc_on_ || !cfg_.prefix_share) return nullptr;
  const int64_t TN = static_cast<int64_t>(T.size()), al = std::max(1, m_.snap_align());
  const int64_t gain = std::max(1, cfg_.prefix_min_tokens), strict = m_.prefix_strict() ? 1 : 0;
  Req *lead = nullptr;
  for (const auto &up : active_) {
    Req &b = *up;
    const int64_t TB = static_cast<int64_t>(b.prompt.size()), pb = static_cast<int64_t>(b.prefilled);
    if (pb >= TB || b.aborted || (tiers_ > 1 && b.tier != tier)) continue;
    if (std::min(TN, TB) - al - pb < gain) continue;  // nothing to gain whatever they share
    const int64_t L = lcp2(T, b.prompt.data(), b.prompt_len, b.out);
    const int64_t c = std::min({L - strict, TN - al, TB - al}) / al * al;
    if (c < cfg_.prefix_min_tokens || c - pb < gain) continue;
    if (c > cut) lead = &b, cut = c;
  }
  if (lead && pc_find(T, tier).R > static_cast<int64_t>(lead->prefilled)) lead = nullptr;
  if (!lead) cut = -1;
  return lead;
}

int BatchEngine::place(const std::vector<int32_t> &T, int64_t need, bool use_cache, int64_t reply, const KvChain *chain, Placed &out, int tier) {
  int64_t &start = out.start;
  start = 0;
  if (free_slots_.empty()) return -1;
  if (!pc_on_) {  // the last free slot, a fresh sequence
    const int slot = free_slots_.back();
    if (kv_shared_ && !m_.kv_reserve(slot, need)) return -1;
    free_slots_.pop_back();
    m_.begin(slot);  // a fresh sequence (it drops the slot's pages) ...
    if (tiers_ > 1) m_.set_rope_tier(slot, tier);
    if (kv_shared_ && !m_.kv_reserve(slot, need)) throw std::logic_error("batch engine: pages taken between reserve and begin");  // ... taken again
    m_.note_prompt(slot,static_cast<int64_t>(T.size()),0);
    return slot;
  }
  // 1. the longest usable cached prefix: a parked slot's live state, any slot's snapshot, or host-RAM archive
  PcCand best = use_cache ? pc_find(T, tier) : PcCand{};
  const int64_t TN = static_cast<int64_t>(T.size());
  int ram_id = -1;
  int64_t ram_R = 0;
  if (use_cache && m_.ram_prefix_capacity() > 0 && tiers_ <= 1) {
    const int64_t al = std::max(1, m_.snap_align()), chunk = std::max(1, m_.prefill_chunk());
    const int cand = m_.ram_prefix_find(T, cfg_.prefix_min_tokens, ram_R);
    if (cand >= 0 && ram_R >= cfg_.prefix_min_tokens && ram_R < TN &&
        (TN - ram_R >= al || ram_R == (TN - 1) / chunk * chunk) && ram_R > best.R) {
      ram_id = cand;
    } else {
      ram_R = 0;
    }
  }
  std::optional<KvHit> hit;  // the KV store's
  if (use_cache && store_ && chain) hit = store_find(T, *chain, tier, std::max(best.R, ram_R));
  // XEN_PC_LCP_LOG=1 (diagnostic): per placement, every slot's common prefix with the prompt and its snapshots
  // (position, m = a mark), so a re-prefill can be told apart: the snapshot gone (evicted) or the prompt differing earlier
  static const bool lcp_log = util::env_flag("XEN_PC_LCP_LOG");
  if (lcp_log && use_cache) {
    std::string line;
    for (int s = 0; s < static_cast<int>(pc_.size()); ++s) {
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const Req *b = busy(s);
      if (b ? c.snaps.empty() : c.hist.empty()) continue;
      const int64_t L = b ? lcp2(T, b->prompt.data(), b->prompt_len, b->out) : lcp2(T, c.hist.data(), c.hist.size(), {});
      line += " | slot " + std::to_string(s) + (b ? " running" : " parked") + " lcp=" + std::to_string(L) + " hist=" +
              std::to_string(b ? static_cast<int64_t>(b->prompt_len) : static_cast<int64_t>(c.hist.size())) + " live=" + std::to_string(c.live) + " snaps=";
      for (const Snap &sn : c.snaps) line += std::to_string(sn.pos) + (sn.mark ? "m" : "") + (m_.prefix_tracked(s, sn.id) ? "" : "u") + ",";
    }
    std::fprintf(stderr, "PC_LCP prompt=%lld chosen_src=%d chosen_R=%lld store=%d%s\n", static_cast<long long>(TN), best.src,
                 static_cast<long long>(best.R), pc_count_, line.c_str());
  }
  // 2. where it runs: in place on a parked source when that keeps at least half of what the slot could continue (or no
  //    other slot is free); else a copy into another slot (an empty one first, else the least recently used parked one)
  auto pick_free = [&](int not_this) {
    int pick = -1;
    for (int s : free_slots_) {
      if (s == not_this) continue;
      const SlotCache &c = pc_[static_cast<size_t>(s)];
      const bool empty = c.hist.empty() && c.snaps.empty() && c.live < 0;
      if (pick < 0) {
        pick = s;
        continue;
      }
      const SlotCache &p = pc_[static_cast<size_t>(pick)];
      const bool pempty = p.hist.empty() && p.snaps.empty() && p.live < 0;
      if (empty != pempty) {
        if (empty) pick = s;
      } else if (!empty && c.tick < p.tick) {
        pick = s;
      }
    }
    return pick;
  };
  bool in_place = false, fork = false;
  int dst = -1;
  if (hit || ram_id >= 0) {
    if (hit) ram_id = -1, ram_R = 0;
    best = PcCand{};
    dst = pick_free(-1);
  } else if (best.src >= 0) {
    const bool parked = is_free(best.src);
    if (parked && (2 * best.R >= pc_tip(best.src) || pick_free(best.src) < 0)) in_place = true;
    else if (best.snap >= 0 && pick_free(best.src) >= 0) fork = true;
    else if (parked) in_place = true;
    if (in_place) dst = best.src;
    else if (fork) dst = pick_free(best.src);
  }
  if (dst < 0) {  // no usable prefix: a fresh sequence on an empty slot, else on the least recently used parked one
    best = PcCand{};
    ram_id = -1;
    ram_R = 0;
    dst = pick_free(-1);
  }
  // 3. pages: positions [0, need) on dst, evicting other parked sequences while the pool is short (the source's too, when
  //    it is not dst); first check that it can work at all, so nothing is evicted for a request that waits anyway. A fork
  //    keeps its source's pages: when that is what the pool lacks, the request runs in place on a parked source or from
  //    position 0 instead (with nothing running, waiting would never end)
  // prefix_fork_unshared: a fork whose pages below R the model shares with the source (StepModel:kv_fork_shares) needs
  // free pages for [R, need) only, and takes them after the fork (today: the whole [0, need) first, then the share lets
  // [0, R) go again - a transient that can evict parked sequences or turn the fork into a cold prefill)
  const bool fork_share = kv_shared_ && cfg_.prefix_fork_unshared && m_.kv_fork_shares();
  // kv_admit_full_speed: beside other requests it also needs room for its reply and theirs, below the KV that the model
  // holds at full speed
  const bool guard = kv_shared_ && cfg_.kv_admit_full_speed && running_now() > 0;
  int64_t others = 0;
  if (guard) {
    others = m_.kv_pool_tokens() - m_.kv_full_speed_tokens();
    for (const auto &r : active_) others += admit_reserve(*r);
    for (const auto &l : loading_) others += admit_reserve(*l->req);
  }
  auto fits = [&](bool ip, int d, int keep) {
    if (!kv_shared_) return true;
    const int64_t P = std::max(1, m_.kv_page_tokens());
    auto up = [&](int64_t t) { return (t + P - 1) / P * P; };
    const int64_t want = guard ? std::max(need, std::min(m_.capacity(), TN + std::min<int64_t>(reply, cfg_.kv_admit_reply))) : need;
    int64_t avail = m_.kv_free_tokens() - others;
    for (int s : free_slots_) {
      if (s == keep) continue;
      const int64_t h = m_.kv_held_tokens(s);
      avail += s == d && ip ? std::max<int64_t>(0, h - up(best.R)) : h;
    }
    const int64_t shared = fork_share && keep >= 0 && best.R % P == 0 ? std::min(best.R, up(want)) : 0;  // (keep >= 0: the fork)
    return avail >= up(want) - (ip ? std::min(up(best.R), m_.kv_held_tokens(d)) : shared);
  };
  if (!fits(in_place, dst, fork ? best.src : -1)) {
    if (fork && is_free(best.src) && fits(true, best.src, -1)) {
      fork = false, in_place = true, dst = best.src;
    } else if (best.src >= 0) {
      best = PcCand{};
      fork = in_place = false;
      dst = pick_free(-1);
      if (!fits(false, dst, -1)) return -1;
      if (use_cache && store_ && chain) hit = store_find(T, *chain, tier, 0);  // the source gives up its pages: from the store then
    } else {
      return -1;
    }
  }
  const int keep_src = fork ? best.src : -1;
  free_slots_.erase(std::find(free_slots_.begin(), free_slots_.end(), dst));
  SlotCache &dc = pc_[static_cast<size_t>(dst)];
  if (in_place) {
    store_settle(dst);  // it writes past best.R, where the last answer's copies may still read
    if (kv_shared_) m_.kv_trim(dst, best.R);
    pc_drop(dst, best.R);  // it writes from R on: later snapshots are over pages it overwrites
  } else {
    pc_evict(dst, ram_id < 0 || m_.ram_prefix_capacity() > 1);
    m_.begin(dst);
    if (tiers_ > 1) m_.set_rope_tier(dst, tier);  // a fork's snapshot brings the same tier
  }
  dc.tier = tier;
  dc.hist.clear();
  dc.hist.shrink_to_fit();
  dc.live = -1;
  dc.pend = -1;
  dc.session.clear();
  dc.tick = ++pc_tick_;
  lend_pressure(dst, need, dst, keep_src);
  // (prefix_fork_unshared: a sharing fork maps [0, R) onto the source's pages first, then reserves the rest)
  const bool late = fork && fork_share && best.R % std::max(1, m_.kv_page_tokens()) == 0;
  if (late) {
    const auto tr0 = clock::now();
    {
      const PhaseScope restoring(*this, LoopClock::Phase::restore);
      m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
    }
    gap_restore_ms_ += dsec(clock::now() - tr0).count() * 1e3;
  }
  while (kv_shared_ && !m_.kv_reserve(dst, need))
    if (!pc_evict_lru(dst, keep_src)) {  // counted free above, so not expected: the slot goes back empty, the request waits
      pc_evict(dst, false);
      if (late) m_.begin(dst);  // the forked state is dropped with its pages
      free_slots_.push_back(dst);
      return -1;
    }
  if (hit && (out.load = store_load(dst, *hit))) {
    start = hit->state.pos;
  } else if (ram_id >= 0) {
    out.source = CacheSource::ram;
    const auto tr0 = clock::now();
    {
      const PhaseScope restoring(*this, LoopClock::Phase::restore);
      m_.ram_prefix_restore(dst, ram_id);
    }
    gap_restore_ms_ += dsec(clock::now() - tr0).count() * 1e3;
    start = ram_R;
    if (ram_R % std::max(1, m_.snap_align()) == 0) pc_snapshot(dst, ram_R, true);
  } else if (best.src >= 0) {
    const auto tr0 = clock::now();
    {
      const PhaseScope restoring(*this, LoopClock::Phase::restore);
      if (in_place && best.snap < 0) m_.resume(dst);
      else if (in_place) m_.snap_restore(dst, pc_[static_cast<size_t>(dst)].snaps[static_cast<size_t>(best.snap)].id);
      else if (!late) m_.snap_fork(dst, best.src, pc_[static_cast<size_t>(best.src)].snaps[static_cast<size_t>(best.snap)].id);
    }
    gap_restore_ms_ += dsec(clock::now() - tr0).count() * 1e3;
    pc_[static_cast<size_t>(best.src)].tick = pc_tick_;
    start = best.R;
    out.source = CacheSource::cards;
  }
  if (out.load) {  // the rest once the cache is there (store_finish_loads)
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_queries += static_cast<uint64_t>(TN);
    return dst;
  }
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_queries += static_cast<uint64_t>(TN);
    stats_.prefix_hits += static_cast<uint64_t>(start);
    if (ram_id >= 0) stats_.prefix_restores++;
    else if (best.src >= 0) (in_place ? (best.snap < 0 ? stats_.prefix_live : stats_.prefix_restores) : stats_.prefix_forks)++;
  }
  static const bool pc_log = util::env_flag("XEN_PF_LOG");
  if (pc_log && best.src >= 0)
    std::fprintf(stderr, "prefix: %lld of %lld prompt tokens from slot %d (%s) into slot %d\n", static_cast<long long>(start),
                 static_cast<long long>(TN), best.src, in_place ? (best.snap < 0 ? "live state" : "snapshot, in place") : "snapshot, copied", dst);
  m_.note_prompt(dst,TN,start);
  if (start > 0) m_.note_restored(dst, T.data(), start);
  return dst;
}

void BatchEngine::loop() {
  std::vector<Submit> submits;
  std::vector<uint64_t> cancels;
  std::vector<std::string> forgets;
  auto *pp2_pipe = dynamic_cast<Pp2DecodePipeline *>(&m_);
  const bool pp2_2mb_on = pp2_pipe != nullptr && pp2_pipe->pp2_2mb_enabled();
  const int pp2_mb_cap = pp2_2mb_on ? std::max(1, pp2_pipe->pp2_mb_row_cap()) : 0;
  // The streams of a half share the rows of its uniform step by their drafts' confidence (pp2_share_rows).
  const bool pp2_het = pp2_2mb_on && unequal_on() && het_window_supported(m_);
  conf_fit_ = pp2_het;
  const int pp2_deep = std::max(1, std::min({m_.seg_rows_max(), Event::kMaxTokens, kDepthMax + 1}));  // most rows of one
  // SAM's drafts in a half of unequal segments: a copied chain may run past the drafter's depth (lookup_deep).
  const bool pp2_sam = pp2_het && cfg_.lookup > 0;
  const int pp2_sam_rows = cfg_.lookup_deep ? std::min(Event::kMaxTokens, kDepthMax + 1) : pp2_deep;
  const bool pp2_auto = pp2_het && cfg_.batch_depth_cap.empty() && pp2_pipe->pp2_auto_rows();
  Pp2RowBudget pp2_rows;
  struct Pp2Mb {
    bool active = false;
    bool spec = false;
    int lane = 0;
    int width = 1;  // rows of each segment, 0 = segments of unequal rows
    int budget = 0;  // then the rows a stream on average
    int total_b = 0;
    std::vector<uint64_t> req_ids;
    std::vector<int> slots;
    std::vector<int32_t> toks;  // the segments' rows, one after the other
    std::vector<int> at;        // the first row of each segment, then the row count (a spec step)
    std::vector<int> rv;        // valid non-padded rows per segment
    bool host = false;
  };
  Pp2Mb inflight;

  // XEN_DEPTH_TRACE=1: the mean stage times of the overlapped PP2 cycles of one shape, a line every 64 cycles and
  // the rest when the engine goes idle. Cycles that recorded a step graph are left out.
  // cycle = start + stage1 + accept + dspark + s1_wait. gap = the time between two cycles (prefill calls included).
  const bool pp2_trace = pp2_2mb_on && util::env_starts_with_one("XEN_DEPTH_TRACE");
  struct Pp2Times {
    int n = 0, gaps = 0, split = 0;
    double start = 0, stage0 = 0, stage1 = 0, finish = 0, dspark = 0, join = 0, cycle = 0, gap = 0;
  };
  Pp2Times pp2_now;                                // the running cycle
  std::map<std::array<int, 5>, Pp2Times> pp2_sum;  // by streams, then Stage 0's and Stage 1's streams and rows
  clock::time_point pp2_end{};                     // the last cycle's end, unset after a drain
  auto pp2_timed = [&](double &ms, auto &&fn) {
    if (!pp2_trace) return fn();
    const auto t = clock::now();
    fn();
    ms = dsec(clock::now() - t).count() * 1e3;
  };
  auto pp2_print = [](const std::array<int, 5> &key, const Pp2Times &s) {
    const double n = s.n;
    std::fprintf(stderr,
                 "engine: PP2 mean of %d cycles: stage0_ms=%.2f stage1_ms=%.2f accept_ms=%.2f dspark_ms=%.2f cycle_ms=%.2f "
                 "s0_idle_ms=%.2f s1_wait_ms=%.2f start_ms=%.2f gap_ms=%.2f split=%d active_seqs=%d step_rows=%d "
                 "(stage 0: %d seqs %d rows, stage 1: %d seqs %d rows)\n",
                 s.n, s.stage0 / n, s.stage1 / n, (s.finish - s.stage1 - s.dspark) / n, s.dspark / n, s.cycle / n,
                 (s.cycle - s.stage0) / n, s.join / n, s.start / n, s.gap / std::max(1, s.gaps), s.split, key[0], key[4], key[1],
                 key[2], key[3], key[4]);
  };
  auto pp2_observe = [&](const std::array<int, 5> &key) {
    Pp2Times &s = pp2_sum[key];
    const auto info = pp2_pipe->pp2_stage_info();
    s.split = info.split;
    s.stage0 += info.stage0_ms;
    s.start += pp2_now.start;
    s.stage1 += pp2_now.stage1;
    s.finish += pp2_now.finish;
    s.dspark += pp2_now.dspark;
    s.join += pp2_now.join;
    s.cycle += pp2_now.cycle;
    s.gap += pp2_now.gap;
    s.gaps += pp2_now.gaps;
    if (++s.n < 64) return;
    pp2_print(key, s);
    s = {};
  };

  auto find_active_idx = [&](uint64_t id) -> size_t {
    for (size_t i = 0; i < active_.size(); ++i)
      if (active_[i]->id == id) return i;
    return active_.size();
  };
  auto build_pp2_segs = [](const Pp2Mb &mb) {
    std::vector<StepModel::SpecSeg> segs;
    segs.reserve(mb.slots.size());
    for (size_t k = 0; k < mb.slots.size(); ++k)
      segs.push_back({mb.slots[k], mb.toks.data() + mb.at[k], mb.at[k + 1] - mb.at[k], nullptr});
    return segs;
  };
  auto build_pp2_mb = [&](const std::vector<size_t> &idxs, bool spec, int lane, int total_b) -> Pp2Mb {
    Pp2Mb mb;
    mb.active = true;
    mb.spec = spec;
    mb.lane = lane & 1;
    mb.total_b = total_b;
    const int M = static_cast<int>(idxs.size());
    mb.req_ids.reserve(idxs.size());
    mb.slots.reserve(idxs.size());
    mb.rv.reserve(idxs.size());
    if (!spec) {
      mb.width = 1;
      mb.toks.reserve(idxs.size());
      for (size_t i : idxs) {
        const Req &r = *active_[i];
        mb.req_ids.push_back(r.id);
        mb.slots.push_back(r.slot);
        mb.toks.push_back(r.next);
        mb.rv.push_back(1);
        mb.host |= r.host;
      }
      return mb;
    }
    const int d_policy = eff_draft_depth(total_b);
    const int seg_lim = std::min({1 + d_policy, m_.seg_rows_max(), std::max(1, pp2_mb_cap / std::max(1, M)), Event::kMaxTokens});
    // the drafts a stream may verify in a segment of at most `room` rows
    auto held_of = [&](const Req &r, int room) {
      int dh = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(r.drafts.size()), std::max(0, room - 1)));
      if (!r.tree.empty() && dh > 0) dh = std::max(0, first_path_rows(r.tree, 1 + dh) - 1);
      return dh;
    };
    auto room_of = [&](const Req &r, int most) {
      return static_cast<int>(std::min<int64_t>(most, std::max<int64_t>(1, m_.capacity() - r.pos)));
    };
    std::vector<int> rows;  // the rows of each segment
    if (pp2_het && M > 1 && seg_lim > 1) {
      std::vector<std::vector<double>> gain(idxs.size());
      std::vector<int> cap(idxs.size());
      for (size_t k = 0; k < idxs.size(); ++k) {
        const Req &r = *active_[idxs[k]];
        cap[k] = room_of(r, pp2_sam && (r.lk_used || r.lk_tail > 0) ? pp2_sam_rows : pp2_deep);
        if (kv_shared_) cap[k] = static_cast<int>(std::clamp<int64_t>(m_.kv_held_tokens(r.slot) - r.pos, 1, cap[k]));
        const int dh = std::min(held_of(r, cap[k]), std::max(0, r.params.max_tokens - r.generated - 1));
        double before = 1;
        for (int d = 1; d <= dh; ++d) {
          const double e = conf_tokens(r, d);
          gain[k].push_back(r.conf.empty() ? row_gain(r, d, r.lk_used) : e - before);
          before = e;
        }
      }
      int budget = seg_lim;
      if (pp2_auto) {
        const int hi = std::min({pp2_deep, pp2_mb_cap / M, Pp2RowBudget::kMax});
        for (int w = Pp2RowBudget::kMin; w <= hi; ++w) {
          const auto s = pp2_share_rows(gain, cap, M * w);
          if (s.rows.empty()) break;
          double tokens = M;
          for (size_t k = 0; k < gain.size(); ++k)
            tokens = std::accumulate(gain[k].begin(), gain[k].begin() + (s.valid[k] - 1), tokens);
          pp2_rows.expect(w, tokens / M);
        }
        budget = pp2_rows.width(seg_lim, hi);
      }
      auto share = pp2_share_rows(gain, cap, M * budget);
      if (!share.rows.empty()) {
        mb.width = 0;
        mb.budget = budget;
        mb.rv = std::move(share.valid);
        rows = std::move(share.rows);
      }
    }
    if (rows.empty()) {
      int min_room = seg_lim;
      int max_d_held = 0;
      std::vector<int> held(idxs.size(), 0);
      for (size_t k = 0; k < idxs.size(); ++k) {
        const Req &r = *active_[idxs[k]];
        const int room = room_of(r, seg_lim);
        min_room = std::min(min_room, room);
        held[k] = held_of(r, room);
        max_d_held = std::max(max_d_held, held[k]);
      }
      mb.width = std::max(1, std::min(min_room, 1 + max_d_held));
      rows.assign(idxs.size(), mb.width);
      for (const int h : held) mb.rv.push_back(std::min(mb.width, 1 + h));
    }
    mb.at.push_back(0);
    for (size_t k = 0; k < idxs.size(); ++k) {
      const Req &r = *active_[idxs[k]];
      mb.req_ids.push_back(r.id);
      mb.slots.push_back(r.slot);
      mb.host |= r.host;
      for (int j = 0; j < rows[k]; ++j) mb.toks.push_back(j > 0 && j < mb.rv[k] ? r.drafts[static_cast<size_t>(j - 1)] : r.next);
      mb.at.push_back(static_cast<int>(mb.toks.size()));
    }
    return mb;
  };
  auto kv_ready_without_preempt = [&](const std::vector<size_t> &idxs, bool spec, int total_b) -> bool {
    if (!kv_shared_ && tiers_ <= 1) return true;
    const int d = eff_draft_depth(total_b);
    const int64_t ahead = spec ? m_.kv_ahead(std::max(1, pp2_het && d > 0 ? std::max(pp2_deep, pp2_sam ? pp2_sam_rows : 0) - 1 : d)) : 1;
    int64_t need_free = 0;
    const int64_t page = std::max<int64_t>(1, m_.kv_page_tokens());
    for (size_t i : idxs) {
      const Req &r = *active_[i];
      if (tiers_ > 1 && r.tier + 1 < tiers_ && r.pos + ahead > m_.rope_tier_limit(r.tier)) return false;
      if (!kv_shared_) continue;
      const int64_t want = std::min(m_.capacity(), r.pos + ahead);
      const int64_t held = m_.kv_held_tokens(r.slot);
      if (want > held) need_free += ((want - held + page - 1) / page) * page;
    }
    if (!kv_shared_) return true;
    if (need_free > m_.kv_free_tokens()) return false;
    for (size_t i : idxs) {
      const Req &r = *active_[i];
      const int64_t want = std::min(m_.capacity(), r.pos + ahead);
      if (want > m_.kv_held_tokens(r.slot) && !m_.kv_reserve(r.slot, want)) return false;
    }
    return true;
  };
  auto finish_pp2_mb = [&](Pp2Mb &mb, std::vector<std::pair<size_t, Finish>> &done_out, uint64_t &gen_out) {
    const int M = static_cast<int>(mb.req_ids.size());
    std::vector<size_t> dec_mb(static_cast<size_t>(M));
    for (int k = 0; k < M; ++k) {
      const size_t idx = find_active_idx(mb.req_ids[static_cast<size_t>(k)]);
      if (idx == active_.size()) throw std::logic_error("batch engine: PP2 2-microbatch lost active request");
      dec_mb[static_cast<size_t>(k)] = idx;
    }
    if (!mb.spec) {
      pp2_timed(pp2_now.stage1, [&] { pp2_pipe->pp2_stage1_step_finish(mb.lane, mb.slots, mb.toks.data()); });
      std::vector<int32_t> dev(static_cast<size_t>(M));
      m_.picks(M, dev.data());
      int cn = 0;
      if (mb.host) {
        std::vector<const Req *> hr;
        hr.reserve(static_cast<size_t>(M));
        for (size_t idx : dec_mb) hr.push_back(active_[idx].get());
        if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(M, T, cand_ids_, cand_vals_);
        else m_.logits(M, logits_);
      }
      std::vector<Pick> pk(static_cast<size_t>(M));
      std::vector<Pick> hp;
      for (int k = 0; k < M; ++k) {
        Pick &p = pk[static_cast<size_t>(k)];
        p.r = active_[dec_mb[static_cast<size_t>(k)]].get();
        p.tok = dev[static_cast<size_t>(k)];
        if (p.r->host && cn > 0) {
          p.cid = cand_ids_.data() + static_cast<size_t>(k) * static_cast<size_t>(cn);
          p.cval = cand_vals_.data() + static_cast<size_t>(k) * static_cast<size_t>(cn);
          p.cn = cn;
        } else if (p.r->host) {
          p.row = logits_.data() + static_cast<size_t>(k) * static_cast<size_t>(m_.vocab());
        }
      }
      for (auto &p : pk)
        if (p.r->host) hp.push_back(std::move(p));
      sample_rows(hp);
      if (cn > 0 && std::any_of(hp.begin(), hp.end(), [](const Pick &p) { return p.tok < 0; })) {
        m_.logits(M, logits_);
        std::vector<Pick> again;
        std::vector<size_t> at;
        for (size_t h = 0, k = 0; k < pk.size(); ++k) {
          if (!pk[k].r->host) continue;
          if (hp[h].tok < 0) {
            Pick p = std::move(hp[h]);
            p.cn = 0;
            p.row = logits_.data() + k * static_cast<size_t>(m_.vocab());
            again.push_back(std::move(p));
            at.push_back(h);
          }
          ++h;
        }
        sample_rows(again);
        for (size_t i = 0; i < at.size(); ++i) hp[at[i]] = std::move(again[i]);
      }
      for (size_t k = 0, h = 0; k < pk.size(); ++k)
        if (pk[k].r->host) pk[k] = std::move(hp[h++]);
      {
        std::vector<const Req *> lr(pk.size(), nullptr);
        std::vector<int32_t> lt(dev);
        bool any = false;
        for (size_t k = 0; k < pk.size(); ++k)
          if (pk[k].r->params.logprobs >= 0 && (!pk[k].r->host || (pk[k].cn > 0 && !pk[k].has_lp)))
            lr[k] = pk[k].r, lt[k] = pk[k].tok, any = true;
        if (any) {
          std::vector<TokenLogprob> lps;
          device_lps(lr, lt.data(), lps);
          for (size_t k = 0; k < pk.size(); ++k)
            if (lr[k]) {
              pk[k].lp = std::move(lps[k]);
              pk[k].has_lp = true;
            }
        }
      }
      std::vector<Event> now;
      auto rec_corpus = cfg_.lookup > 0 ? engine_corpus(this, false) : nullptr;
      for (int k = 0; k < M; ++k) {
        Pick &p = pk[static_cast<size_t>(k)];
        Req &r = *p.r;
        ++r.dec_steps;
        r.dec_peers += static_cast<uint64_t>(std::max(0, mb.total_b - 1));
        if (rec_corpus && mb.toks[static_cast<size_t>(k)] >= 0 && p.tok >= 0)
          rec_corpus->observe_transition(mb.toks[static_cast<size_t>(k)], p.tok);
        r.pos += 1;
        Event e;
        e.id = r.id;
        const Finish f = emit(r, p.tok, p.has_lp ? &p.lp : nullptr, e);
        ++gen_out;
        e.finish = f;
        if (f == Finish::none) {
          now.push_back(std::move(e));
        } else {
          events_.push_back(std::move(e));
          done_out.push_back({dec_mb[static_cast<size_t>(k)], f});
        }
      }
      publish_early(now);
      mb.active = false;
      return;
    }

    // Speculative PP2 Stage 1 finish + host verify/sample/emit + Socket-1 DSpark accept.
    const int rows = mb.at.back();
    for (size_t idx : dec_mb) {
      ++active_[idx]->dec_steps;
      active_[idx]->dec_peers += static_cast<uint64_t>(std::max(0, mb.total_b - 1));
    }
    const auto segs = build_pp2_segs(mb);
    pp2_timed(pp2_now.stage1, [&] { pp2_pipe->pp2_stage1_verify_finish(mb.lane, segs, mb.width); });
    std::vector<int32_t> dev(static_cast<size_t>(rows));
    m_.picks(rows, dev.data());
    int cn = 0;
    if (mb.host) {
      std::vector<const Req *> hr;
      hr.reserve(static_cast<size_t>(M));
      for (size_t idx : dec_mb) hr.push_back(active_[idx].get());
      if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(rows, T, cand_ids_, cand_vals_);
      else m_.logits(rows, logits_);
    }
    std::vector<TokenLogprob> dlp;
    bool any_dlp = false;
    {
      std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
      for (int k = 0; k < M; ++k) {
        const Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
        if (!r.host && r.params.logprobs >= 0) {
          for (int j = 0; j < mb.rv[static_cast<size_t>(k)]; ++j)
            lr[static_cast<size_t>(mb.at[static_cast<size_t>(k)] + j)] = &r, any_dlp = true;
        }
      }
      if (any_dlp) device_lps(lr, dev.data(), dlp);
    }
    const auto V = static_cast<size_t>(m_.vocab());
    std::vector<uint8_t> prepared(static_cast<size_t>(M), 0), lp_ready(static_cast<size_t>(M), 0);
    auto prepare_all = [&] {
      std::vector<std::pair<int, int>> jobs;
      for (int k = 0; k < M; ++k) {
        Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
        prepared[static_cast<size_t>(k)] = lp_ready[static_cast<size_t>(k)] = 0;
        if (!r.host) continue;
        prepared[static_cast<size_t>(k)] = r.sampler && !(r.constraint && r.constraint->allowed());
        lp_ready[static_cast<size_t>(k)] = r.params.logprobs >= 0;
        if (!prepared[static_cast<size_t>(k)] && !lp_ready[static_cast<size_t>(k)]) continue;
        const int rk = mb.rv[static_cast<size_t>(k)];
        if (r.prep.size() < static_cast<size_t>(rk)) r.prep.resize(static_cast<size_t>(rk));
        if (r.prep_lp.size() < static_cast<size_t>(rk)) r.prep_lp.resize(static_cast<size_t>(rk));
        for (int j = 0; j < rk; ++j) jobs.push_back({k, j});
      }
      parallel(jobs.size(), [&](size_t q) {
        const auto [k, j] = jobs[q];
        Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
        const size_t row_i = static_cast<size_t>(mb.at[static_cast<size_t>(k)] + j);
        if (cn > 0) {
          r.sampler->prepare_cands(cand_ids_.data() + row_i * static_cast<size_t>(cn),
                                   cand_vals_.data() + row_i * static_cast<size_t>(cn), cn, r.prep[static_cast<size_t>(j)]);
          return;
        }
        const float *row = logits_.data() + row_i * V;
        const int32_t *t = mb.toks.data() + mb.at[static_cast<size_t>(k)];
        if (prepared[static_cast<size_t>(k)])
          r.sampler->prepare_row(row, m_.vocab(), t + 1, j, r.prep[static_cast<size_t>(j)]);
        if (lp_ready[static_cast<size_t>(k)])
          Sampler::raw_logprob_stats(row, m_.vocab(), r.params.logprobs, r.prep_lp[static_cast<size_t>(j)]);
      });
    };
    if (mb.host && (rows > M || cn > 0)) prepare_all();
    if (cn > 0) {
      bool empty = false;
      for (int k = 0; k < M && !empty; ++k) {
        const Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
        for (int j = 0; r.host && j < mb.rv[static_cast<size_t>(k)]; ++j)
          empty |= r.prep[static_cast<size_t>(j)].idx.empty() && r.prep[static_cast<size_t>(j)].pick < 0;
      }
      if (empty) {
        cn = 0;
        m_.logits(rows, logits_);
        if (rows > M) prepare_all();
        else std::fill(prepared.begin(), prepared.end(), 0);
      }
    }
    std::vector<int32_t> next(static_cast<size_t>(rows));
    std::vector<StepModel::SpecAccept> acc(static_cast<size_t>(M));
    std::vector<Finish> fin(static_cast<size_t>(M), Finish::none);
    std::vector<Event> evs(static_cast<size_t>(M));
    struct LpLater {
      size_t at;
      size_t row;
      int32_t tok;
    };
    std::vector<std::vector<LpLater>> lp_later(static_cast<size_t>(M));
    parallel(static_cast<size_t>(M), [&](size_t k) {
      Req &r = *active_[dec_mb[k]];
      const int rk = mb.rv[k];
      const int32_t *t = mb.toks.data() + mb.at[k];
      int32_t *nx = next.data() + mb.at[k];
      Event &e = evs[k];
      e.id = r.id;
      int keep = 0;
      Finish f = Finish::none;
      for (int j = 0; j < rk; ++j) {
        const size_t row_i = static_cast<size_t>(mb.at[k] + j);
        const float *row = r.host && cn == 0 ? logits_.data() + row_i * V : nullptr;
        const int32_t draft = j + 1 < rk ? t[j + 1] : -1;
        int32_t tok = dev[row_i];
        const uint64_t *allowed = r.constraint ? r.constraint->allowed() : nullptr;  // a prepared row has no mask
        if (r.sampler)
          tok = prepared[k] && !allowed ? r.sampler->speculate_row(r.prep[static_cast<size_t>(j)], row, m_.vocab(), draft)
                                        : r.sampler->speculate(row, m_.vocab(), draft, allowed);
        TokenLogprob lp;
        if (r.params.logprobs >= 0 && r.host && cn > 0) {
          lp_later[k].push_back({e.logprobs.size(), row_i, tok});
        } else if (r.params.logprobs >= 0) {
          if (r.host && lp_ready[k]) Sampler::raw_logprobs_from(row, m_.vocab(), tok, r.prep_lp[static_cast<size_t>(j)], lp);
          else if (r.host) Sampler::raw_logprobs(row, m_.vocab(), tok, r.params.logprobs, lp);
          else lp = dlp[row_i];
        }
        nx[keep++] = tok;
        r.pos += 1;
        f = emit(r, tok, r.params.logprobs >= 0 ? &lp : nullptr, e);
        if (f != Finish::none || tok != draft) break;
      }
      fin[k] = f;
      acc[k].n = keep;
      acc[k].next = nx;
    });
    if (std::any_of(lp_later.begin(), lp_later.end(), [](const auto &v) { return !v.empty(); })) {
      std::vector<const Req *> lr(static_cast<size_t>(rows), nullptr);
      std::vector<int32_t> lt(static_cast<size_t>(rows), -1);
      for (int k = 0; k < M; ++k)
        for (const LpLater &x : lp_later[static_cast<size_t>(k)])
          lr[x.row] = active_[dec_mb[static_cast<size_t>(k)]].get(), lt[x.row] = x.tok;
      std::vector<TokenLogprob> lps;
      device_lps(lr, lt.data(), lps);
      for (int k = 0; k < M; ++k)
        for (const LpLater &x : lp_later[static_cast<size_t>(k)])
          evs[static_cast<size_t>(k)].logprobs[x.at] = std::move(lps[x.row]);
    }
    if (cfg_.lookup > 0) {
      if (auto corpus = engine_corpus(this, false)) {
        int32_t top_buf[GlobalRamCorpus::kRecycleK];
        for (int k = 0; k < M; ++k) {
          const Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
          const int rk = mb.rv[static_cast<size_t>(k)];
          const int32_t *t = mb.toks.data() + mb.at[static_cast<size_t>(k)];
          for (int j = 0; j < rk; ++j) {
            const size_t row_i = static_cast<size_t>(mb.at[static_cast<size_t>(k)] + j);
            const int32_t prev = t[j];
            if (prev < 0) continue;
            int cnt = 0;
            if (r.host && cn > 0) {
              const int take = std::min(cn, GlobalRamCorpus::kRecycleK);
              const int32_t *cids = cand_ids_.data() + row_i * static_cast<size_t>(cn);
              for (int c = 0; c < take; ++c)
                if (cids[c] >= 0) top_buf[cnt++] = cids[c];
            } else if (r.host && prepared[static_cast<size_t>(k)] && j < static_cast<int>(r.prep.size()) &&
                       !r.prep[static_cast<size_t>(j)].idx.empty()) {
              const auto &idx = r.prep[static_cast<size_t>(j)].idx;
              const size_t take = std::min<size_t>(idx.size(), GlobalRamCorpus::kRecycleK);
              for (size_t c = 0; c < take; ++c)
                if (idx[c] >= 0) top_buf[cnt++] = idx[c];
            } else if (r.host && lp_ready[static_cast<size_t>(k)] && j < static_cast<int>(r.prep_lp.size()) &&
                       !r.prep_lp[static_cast<size_t>(j)].top.empty()) {
              const auto &top = r.prep_lp[static_cast<size_t>(j)].top;
              const size_t take = std::min<size_t>(top.size(), GlobalRamCorpus::kRecycleK);
              for (size_t c = 0; c < take; ++c)
                if (top[c] >= 0) top_buf[cnt++] = top[c];
            }
            if (cnt > 0) corpus->observe_candidates(prev, std::span<const int32_t>(top_buf, static_cast<size_t>(cnt)));
            else if (dev[row_i] >= 0) corpus->observe_transition(prev, dev[row_i]);
          }
        }
      }
    }
    auto confirmed = [&](int k) {
      const auto &a = acc[static_cast<size_t>(k)];
      const int rk = mb.rv[static_cast<size_t>(k)];
      const int32_t *t = mb.toks.data() + mb.at[static_cast<size_t>(k)];
      int accepted = 0;
      while (accepted < a.n && accepted + 1 < rk && a.next[accepted] == t[accepted + 1]) ++accepted;
      return accepted;
    };
    std::vector<size_t> going_i;
    for (int k = 0; k < M; ++k)
      if (fin[static_cast<size_t>(k)] == Finish::none) going_i.push_back(dec_mb[static_cast<size_t>(k)]);
    for (int k = 0; k < M; ++k) {
      const int rk = mb.rv[static_cast<size_t>(k)];
      Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
      if (r.sam) r.sam->clear_graft_state();
      if (rk < 2 || fin[static_cast<size_t>(k)] != Finish::none) continue;
      const int accepted = confirmed(k);
      if (r.lk_used) continue;
      // the step may have cut SAM's tail behind the neural drafts
      const int neural_drafted = std::clamp(static_cast<int>(r.drafts.size()) - r.lk_tail, 0, rk - 1);
      const int neural_acc = std::min(accepted, neural_drafted);
      if (neural_drafted > 0) {
        depth_observe(r, neural_drafted, neural_acc);
        if (cfg_.conf_rows || pp2_het) conf_observe(r, neural_drafted, neural_acc);
      }
      const int tail = rk - 1 - neural_drafted;
      if (tail > 0 && accepted >= neural_drafted) {
        if (r.sam) r.sam->observe(tail, accepted - neural_drafted);
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookup_steps++;
        stats_.lookup_accepted_tokens += static_cast<uint64_t>(accepted - neural_drafted);
      }
    }
    const int d_cap = std::min({eff_draft_depth(mb.total_b), m_.seg_rows_max() - 1,
                                std::max(0, pp2_mb_cap / std::max(1, M) - 1), Event::kMaxTokens - 1});
    int next_d = 0;
    if (!going_i.empty() && d_cap > 0) {
      if (pp2_het && M > 1) next_d = pp2_deep - 1;  // the model caps it, and build_pp2_mb shares the rows
      else next_d = (m_.depth_fixed(mb.total_b) || !cfg_.adaptive_depth) ? d_cap : pick_depth(going_i, d_cap);
    }
    for (int k = 0; k < M; ++k) {
      auto &a = acc[static_cast<size_t>(k)];
      const bool goes = fin[static_cast<size_t>(k)] == Finish::none;
      a.depth = goes ? next_d : 0;
      gen_out += static_cast<uint64_t>(a.n);
      const int rk = mb.rv[static_cast<size_t>(k)];
      if (rk > 1) {
        const int accepted = confirmed(k);
        const int got = std::min(accepted, rk - 1);
        Event &e = evs[static_cast<size_t>(k)];
        e.drafted = static_cast<uint8_t>(rk - 1);
        e.accepted = static_cast<uint8_t>(got);
        e.draft_source = active_[dec_mb[static_cast<size_t>(k)]]->lk_used ? DraftSource::lookup : DraftSource::drafter;
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.spec_drafts++;
        stats_.spec_draft_tokens += static_cast<uint64_t>(rk - 1);
        stats_.spec_accepted_tokens += static_cast<uint64_t>(got);
        for (int j = 0; j < got && j < Stats::kSpecPositions; ++j) stats_.spec_accepted_at[j]++;
      }
    }
    for (int k = 0; k < M; ++k) {
      const Req &r = *active_[dec_mb[static_cast<size_t>(k)]];
      const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
      m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
    }
    {
      std::vector<Event> now;
      for (int k = 0; k < M; ++k)
        if (fin[static_cast<size_t>(k)] == Finish::none) now.push_back(std::move(evs[static_cast<size_t>(k)]));
      publish_early(now);
    }
    // SAM proposes for every going stream. The drafter still runs for all of them (its step graph depends on the number of
    // streams), and below each stream keeps the chain that is worth more.
    std::vector<SuffixProposal> sam_props(static_cast<size_t>(M));
    if (pp2_sam && M > 1 && next_d > 0) {
      parallel(static_cast<size_t>(M), [&](size_t k) {
        Req &r = *active_[dec_mb[k]];
        if (fin[k] != Finish::none || !r.sam) return;
        sam_sync(r);
        sam_score(r);
        const int cap = static_cast<int>(std::min<int64_t>(pp2_sam_rows - 1, m_.capacity() - r.pos - 1));
        if (cap > 0) sam_props[k] = r.sam->propose(cap, sam_min_match(), static_cast<int32_t>(m_.vocab()));
      });
    }
    std::vector<std::vector<int32_t>> drafts;
    pp2_timed(pp2_now.dspark, [&] { drafts = m_.accept(acc); });
    for (int k = 0; k < M; ++k) {
      const size_t idx = dec_mb[static_cast<size_t>(k)];
      Req &r = *active_[idx];
      const int rk = mb.rv[static_cast<size_t>(k)];
      if (rk > 1 && r.lk_used) {
        const int got = std::min(confirmed(k), rk - 1);
        if (r.sam) r.sam->observe(rk - 1, got);
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.lookup_steps++;
        stats_.lookup_accepted_tokens += static_cast<uint64_t>(got);
      }
      r.lk_tail = 0;
      r.lk_branch = false;
      r.lk_used = false;
      r.drafts = k < static_cast<int>(drafts.size()) ? std::move(drafts[static_cast<size_t>(k)]) : std::vector<int32_t>{};
      r.tree.clear();
      r.conf = (cfg_.conf_rows || pp2_het || cfg_.draft_conf_cut > 0.0f || cfg_.lookup > 0) && !r.drafts.empty()
                   ? m_.draft_probs(r.slot)
                   : std::vector<float>{};
      trim_drafts_by_conf(r);
      if (pp2_sam && M > 1 && next_d > 0 && fin[static_cast<size_t>(k)] == Finish::none && r.sam) {
        SuffixProposal &p = sam_props[static_cast<size_t>(k)];
        const int n = static_cast<int>(r.drafts.size()), pn = static_cast<int>(p.tokens.size());
        const double neural = r.conf.empty() ? expected_tokens(r, n) : conf_tokens(r, n);
        if (n > 0 && pn > 0 && !p.from_recycling && !p.is_tree() &&
            r.sam->expected_yield(p.match_len, std::min(n, pn)) > neural) {  // worth more on the same rows
          r.drafts = std::move(p.tokens);
          r.conf.clear();
          r.lk_used = true;
        } else {
          if (pn > 0 && r.sam_pend.size() < 64) r.sam_pend.push_back({r.sam->size(), p.tokens});
          sam_extend_or_branch(r, p, std::max(2, static_cast<int>(going_i.size())), pp2_sam_rows - 1);
        }
      }
      if (fin[static_cast<size_t>(k)] == Finish::none && r.constraint) {
        const int rem_tok = std::max(0, r.params.max_tokens - r.generated - 1);
        const int rem_cap = static_cast<int>(std::max<int64_t>(0, m_.capacity() - r.pos - 1));
        const int max_d = std::max(acc[static_cast<size_t>(k)].depth, static_cast<int>(r.drafts.size()));
        const int max_forced = std::min({kDepthMax, std::max(0, m_.seg_rows_max() - 1), rem_cap, rem_tok, max_d});
        prune_constrained_drafts(r.drafts, r.tree, r.conf, r.lk_tail, r.lk_used, *r.constraint,
                                 r.params.constraint.get(), r.out, m_.vocab(), max_forced,
                                 [&](int32_t tok) { return is_stop(r, tok); });
      }
      if (fin[static_cast<size_t>(k)] != Finish::none) {
        Event &e = evs[static_cast<size_t>(k)];
        e.finish = fin[static_cast<size_t>(k)];
        events_.push_back(std::move(e));
        done_out.push_back({idx, fin[static_cast<size_t>(k)]});
      }
    }
    ++spec_steps_;
    mb.active = false;
  };
  auto drain_pp2_inflight = [&](std::vector<std::pair<size_t, Finish>> &done_out, uint64_t &gen_out,
                                StepHistogram &step_out, bool retire_now) {
    if (!inflight.active) return;
    pp2_end = {};
    const PhaseScope draining(*this, LoopClock::Phase::decode);
    const auto t0 = clock::now();
    finish_pp2_mb(inflight, done_out, gen_out);
    const double ms = dsec(clock::now() - t0).count() * 1e3;
    step_ms_.push_back(ms);
    step_out.observe(ms * 1e-3);
    observe_decode_gap(ms);
    if (retire_now && !done_out.empty()) {
      std::sort(done_out.begin(), done_out.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      for (const auto &[idx, f] : done_out) retire(idx, f);
      done_out.clear();
    }
  };
  auto start_pp2_stage0 = [&](const Pp2Mb &mb, bool async, bool defer_dst0_copy) {
    if (!mb.spec) {
      pp2_pipe->pp2_stage0_step_start(mb.lane, mb.slots, mb.toks.data(), async, defer_dst0_copy);
    } else {
      const auto segs = build_pp2_segs(mb);
      pp2_pipe->pp2_stage0_verify_start(mb.lane, segs, mb.width, async, defer_dst0_copy);
    }
  };

  log_at_ = clock::now();
  while (true) {
    const bool idle = active_.empty() && waiting_.empty() && resume_.empty() && loading_.empty() && !inflight.active;
    const bool only_loads = active_.empty() && !inflight.active && !loading_.empty() && !ended_;  // nothing to compute until a cache is on its slot
    ended_ = false;
    if (idle) switch_phase(LoopClock::Phase::idle);
    if (only_loads) switch_phase(LoopClock::Phase::restore);
    if (idle && !pp2_sum.empty()) {
      for (const auto &[key, s] : pp2_sum)
        if (s.n > 0) pp2_print(key, s);
      pp2_sum.clear();
      pp2_end = {};
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      if (idle) {
        // the model's idle work (KV lending's refills) until it is done or a request arrives;
        // parked sequences past lend_park_s are dropped first (their pages become lendable), and the wait wakes for the next
        bool more = true;
        while (more) {
          lk.unlock();
          lend_park_timeout();
          int n = 0;
          do {
            n = m_.idle_work(kIdleBudget);
            std::lock_guard<std::mutex> l2(mu_);
            if (stop_ || !submits_.empty() || !cancels_.empty() || !forgets_.empty()) break;
          } while (n > 0);
          const double w = lend_park_wait_s();
          lk.lock();
          auto wake = [&] { return stop_ || !submits_.empty() || !cancels_.empty() || !forgets_.empty(); };
          if (w < 0) {
            cv_.wait(lk, wake);
            more = false;
          } else {
            more = !cv_.wait_for(lk, std::chrono::duration<double>(w + 0.05), wake);
          }
        }
      }
      if (only_loads)
        cv_.wait(lk, [&] { return stop_ || store_event_ || !submits_.empty() || !cancels_.empty() || !forgets_.empty(); });
      if (stop_) {
        lk.unlock();
        if (inflight.active && pp2_pipe) {
          pp2_pipe->pp2_stage0_drain();
          inflight.active = false;
        }
        if (store_) store_stop();
        return;
      }
      submits.swap(submits_);
      cancels.swap(cancels_);
      forgets.swap(forgets_);
      store_event_ = false;
    }
    if (idle || only_loads) switch_phase(LoopClock::Phase::decode);
    events_.clear();
    try {  // a model error the model recovers from (StepModel::recover) ends the running requests; body not re-indented
    Histogram ttft_add, prefill_add;
    StepHistogram step_add;
    uint64_t prompt_add = 0, gen_add = 0, computed_add = 0;
    std::vector<std::pair<size_t, Finish>> done;  // (active index, reason), applied after the step
    for (auto &s : submits) waiting_.push_back(std::move(s));
    submits.clear();

    // Drain any in-flight PP2 Stage 0 microbatch before cancelling one of its active requests.
    if (inflight.active && !cancels.empty()) {
      const bool touches_inflight = std::any_of(cancels.begin(), cancels.end(), [&](uint64_t cid) {
        return std::find(inflight.req_ids.begin(), inflight.req_ids.end(), cid) != inflight.req_ids.end();
      });
      if (touches_inflight) drain_pp2_inflight(done, gen_add, step_add, /*retire_now=*/true);
    }

    // 1. cancels: waiting ones never run; running ones free their slot now.
    for (uint64_t id : cancels) {
      const auto w = std::find_if(waiting_.begin(), waiting_.end(), [&](const Submit &s) { return s.id == id; });
      bool found = false;
      if (w != waiting_.end()) {
        waiting_.erase(w);
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
        found = true;
      } else {
        for (size_t i = 0; i < active_.size(); ++i)
          if (active_[i]->id == id) {
            inputs_drop(id);
            if (pf_group_leave(id)) {
            } else if (pf_pend_.active && pf_pend_.id == id) {  // its split prefill call ends here
              m_.prefill_abort();
              pf_pend_.active = false;
              active_[i]->aborted = true;  // its live state is undefined (its snapshots stay valid)
            }
            retire(i, Finish::cancelled);
            found = true;
            break;
          }
        // a preempted request waiting to resume
        for (auto it = resume_.begin(); !found && it != resume_.end(); ++it)
          if ((*it)->id == id) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.waiting--;
            stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
            stats_.e2e.observe(dsec(clock::now() - (*it)->t_submit).count());
            resume_.erase(it);
            found = true;
            break;
          }
        for (size_t i = 0; !found && i < loading_.size(); ++i)  // its cache is on its way
          if (loading_[i]->req->id == id) {
            const std::unique_ptr<Req> r = store_unload(i);
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.running = static_cast<uint32_t>(running_now());
            stats_.finished_by[static_cast<int>(Finish::cancelled)]++;
            stats_.e2e.observe(dsec(clock::now() - r->t_submit).count());
            found = true;
          }
      }
      if (found) {
        Event e;
        e.id = id;
        e.finish = Finish::cancelled;
        events_.push_back(std::move(e));
      }
    }
    cancels.clear();
    if (!forgets.empty()) store_forgets(forgets);
    forgets.clear();
    if (!loading_.empty()) store_finish_loads();

    // 2. queue deadline, then admission into free slots
    {
      const auto now = clock::now();
      const auto late = admission_expired(waiting_, cfg_.admission, [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      for (auto it = late.rbegin(); it != late.rend(); ++it) {
        Event e;
        e.id = waiting_[*it].id;
        e.finish = Finish::expired;
        e.error = "queue deadline exceeded";
        events_.push_back(std::move(e));
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(*it));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.finished_by[static_cast<int>(Finish::expired)]++;
      }
    }
    // Drain in-flight PP2 Stage 0 before admission touches begin_sequence / prefix restore on free slots.
    if (inflight.active && !free_slots_.empty() && (!resume_.empty() || !waiting_.empty())) {
      drain_pp2_inflight(done, gen_add, step_add, /*retire_now=*/true);
    }
    // a shared KV pool admits a request only when its prompt's pages (+ headroom for its first token and
    // drafts) are free; preempted requests resume first, oldest preemption first. place() picks the slot and
    // continues a cached prefix of the prompt (prefilled = pos = the tokens already on the slot).
    auto pf_need = [&](size_t prompt) { return std::min<int64_t>(m_.capacity(), static_cast<int64_t>(prompt) + m_.max_rows()); };
    bool kv_blocked = false;
    while (!resume_.empty() && !free_slots_.empty()) {
      Req &r = *resume_.front();
      Placed at;
      const bool lps = !r.resumed && r.params.prompt_logprobs >= 0;  // preempted inside its prompt: every row's logprobs again
      const int tier = tier_for(static_cast<int64_t>(r.prompt.size()), r.params.max_tokens - r.generated);
      const int slot = place(r.prompt, pf_need(r.prompt.size()), !lps, r.params.max_tokens - r.generated, r.chain.get(), at, tier);
      if (slot < 0) {
        kv_blocked = true;
        break;
      }
      r.slot = slot;
      r.tier = tier;
      if (at.load) {
        at.load->req = std::move(resume_.front());
        loading_.push_back(std::move(at.load));
      } else {
        r.prefilled = static_cast<size_t>(at.start);
        r.pos = at.start;
        m_.steer_begin(slot, r.id, r.params, r.resumed ? std::span<const int32_t>(r.out) : std::span<const int32_t>());
        if (!r.resumed) r.cached = static_cast<size_t>(at.start), r.source = at.source;  // preempted inside its prompt: its first token comes from this prefill
        active_.push_back(std::move(resume_.front()));
      }
      resume_.pop_front();
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.waiting--;
      stats_.running = static_cast<uint32_t>(running_now());
    }
    // In-flight prefix sharing (pc_leader): the requests still waiting for a running request's prefix keep waiting (a
    // free slot stays theirs), the others are released; each leader's next cut is the nearest one waited for.
    size_t nheld = 0;
    for (auto &a : active_) a->share_cut = -1;
    for (Submit &w : waiting_) {
      if (!w.held) continue;
      Req *b = nullptr;
      for (auto &a : active_)
        if (a->id == w.hold_id) b = a.get();
      if (b && !b->aborted && static_cast<int64_t>(b->prefilled) < w.hold_len) {
        b->share_cut = b->share_cut < 0 ? w.hold_len : std::min(b->share_cut, w.hold_len);
        ++nheld;
      } else if (std::any_of(loading_.begin(), loading_.end(), [&](const auto &l) { return l->req->id == w.hold_id; })) {
        ++nheld;
      } else {
        w.held = false;
      }
    }
    // the waiting requests admission picks from (queue order): the ones not held
    struct Elig {
      const std::deque<Submit> &q;
      std::vector<size_t> idx;
      const Submit &operator[](size_t i) const { return q[idx[i]]; }
      size_t size() const { return idx.size(); }
    } elig{waiting_, {}};
    for (size_t i = 0; i < waiting_.size(); ++i)
      if (!waiting_[i].held) elig.idx.push_back(i);
    while (!kv_blocked && resume_.empty() && elig.size() > 0 && free_slots_.size() > nheld) {
      const auto now = clock::now();
      const size_t ke = admission_pick(
          elig, cfg_.admission, [](const Submit &s) { return s.params.max_tokens; },
          [&](const Submit &s) { return dsec(now - s.t_submit).count(); });
      const size_t k = elig.idx[ke];
      int slot = -1, tier = 0;
      Placed at;
      {
        Submit &w = waiting_[k];
        const bool bad_w = w.prompt.empty() || static_cast<int64_t>(w.prompt.size()) >= m_.capacity() || w.params.max_tokens <= 0 ||
                           (w.params.prompt_logprobs >= 0 && !m_.prompt_logprobs());
        if (!bad_w) {
          // prompt logprobs need every prompt row's logits: no cached prefix
          tier = tier_for(static_cast<int64_t>(w.prompt.size()), w.params.max_tokens);
          int64_t cut = -1;
          if (Req *b = w.params.prompt_logprobs < 0 ? pc_leader(w.prompt, tier, cut) : nullptr) {
            w.held = true;  // it waits for b's prefill to pass `cut`; the requests behind it go on
            w.hold_id = b->id;
            w.hold_len = cut;
            b->share_cut = b->share_cut < 0 ? cut : std::min(b->share_cut, cut);
            ++nheld;
            elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
            static const bool hold_log = util::env_flag("XEN_PF_LOG");
            if (hold_log)
              std::fprintf(stderr, "prefix: request %llu waits for request %llu's prefill to reach %lld of its %zu prompt tokens (at %zu)\n",
                           static_cast<unsigned long long>(w.id), static_cast<unsigned long long>(b->id), static_cast<long long>(cut), w.prompt.size(), b->prefilled);
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefix_holds++;
            continue;
          }
          // the same cache is on its way to another slot: it continues from there
          if (const auto l = std::find_if(loading_.begin(), loading_.end(),
                                          [&](const auto &q) {
                                            const int64_t p = q->state.pos;
                                            return w.chain && w.params.prompt_logprobs < 0 && w.chain->tokens() >= p && w.chain->at(p) == q->req->chain->at(p) &&
                                                   q->req->tier == tier && !store_find(w.prompt, *w.chain, tier, p);
                                          });
              l != loading_.end()) {
            w.held = true;
            w.hold_id = (*l)->req->id;
            w.hold_len = (*l)->state.pos;
            ++nheld;
            elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
            continue;
          }
          slot = place(w.prompt, pf_need(w.prompt.size()), w.params.prompt_logprobs < 0, w.params.max_tokens, w.chain.get(), at, tier);
          if (slot < 0) break;  // waits for pages (the pick stays first)
        }
      }
      Submit s = std::move(waiting_[k]);
      waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(k));
      elig.idx.erase(elig.idx.begin() + static_cast<std::ptrdiff_t>(ke));
      for (size_t &x : elig.idx) x -= x > k;
      {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.waiting--;
        stats_.queue_time.observe(dsec(now - s.t_submit).count());
      }
      if (slot < 0) {  // a request that cannot run
        Event e;
        e.id = s.id;
        e.finish = s.params.max_tokens <= 0 ? Finish::length : Finish::error;
        if (e.finish == Finish::error)
          e.error = s.params.prompt_logprobs >= 0 && !m_.prompt_logprobs() ? "this engine cannot return prompt logprobs"
                                                                             : "the prompt does not fit the model's context";
        events_.push_back(std::move(e));
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.finished_by[static_cast<int>(e.finish)]++;
        continue;
      }
      auto r = std::make_unique<Req>();
      r->id = s.id;
      r->prompt = std::move(s.prompt);
      r->params = s.params;
      // greedy requests with logprobs stay on the device's pick when the model computes logprobs itself
      r->host = !r->params.greedy() || (r->params.logprobs >= 0 && !m_.device_logprobs());
      if (!r->params.greedy()) {
        const int64_t V = m_.vocab();
        if (std::any_of(r->prompt.begin(), r->prompt.end(), [V](int32_t t) { return t >= V; })) {  // image ids
          std::vector<int32_t> ids;
          ids.reserve(r->prompt.size());
          for (const int32_t t : r->prompt)
            if (t < V) ids.push_back(t);
            else if (const int32_t mt = media_lp(t); mt >= 0) ids.push_back(mt);
          r->sampler = std::make_unique<Sampler>(r->params, ids, m_.couples_filtered());
        } else {
          r->sampler = std::make_unique<Sampler>(r->params, r->prompt, m_.couples_filtered());
        }
      }
      if (r->params.constraint) r->constraint = r->params.constraint->start();
      if (r->params.prompt_logprobs >= 0) {
        r->prompt_lps.resize(r->prompt.size());
        r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
      }
      r->slot = slot;
      r->tier = tier;
      r->chain = std::move(s.chain);
      r->store_end = s.store_end;
      r->forget = s.forget;
      if (!at.load) {
        r->prefilled = static_cast<size_t>(at.start);
        r->cached = static_cast<size_t>(at.start);
        r->source = at.source;
        r->pos = at.start;
        m_.steer_begin(slot, r->id, r->params, {});  // (with a load: store_finish_loads)
      }
      r->prompt_len = r->prompt.size();
      if (cfg_.lookup > 0) {  // dual-order SAM + cross-session RAM REST corpus (overlapped with GPU prefill)
        const int min_ord = std::min(cfg_.lookup, SuffixDrafter::kShortOrder);
        auto corpus = engine_corpus(this, true);
        const size_t sam_buckets = r->prompt.size() > 8192 ? 16384 : SuffixDrafter::kDefaultBuckets;
        r->sam = std::make_unique<SuffixDrafter>(min_ord, sam_buckets, corpus);
        r->sam_pend.clear();
        r->df_yield = 2.5f;
        r->df_obs = 0;
        r->lk_used = false;
        r->lk_tail = 0;
        r->lk_branch = false;
        if (r->prompt.size() >= 512) {
          SuffixDrafter *sam_ptr = r->sam.get();
          const int32_t *pdata = r->prompt.data();
          const size_t plen = r->prompt.size();
          r->sam_ready = std::async(std::launch::async, [sam_ptr, corpus, pdata, plen] {
            sam_ptr->push(pdata, plen);
            corpus->ingest(std::span<const int32_t>(pdata, plen));
          });
        } else {
          r->sam->push(r->prompt.data(), r->prompt.size());
          corpus->ingest(std::span<const int32_t>(r->prompt.data(), r->prompt.size()));
        }
      }
      r->t_submit = s.t_submit;
      r->t_admit = now;
      if (at.load) {
        at.load->req = std::move(r);
        loading_.push_back(std::move(at.load));
      } else {
        active_.push_back(std::move(r));
      }
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.running = static_cast<uint32_t>(running_now());
    }

    // 3. one prefill call: the request with the fewest prompt tokens left (ties: the earliest
    //    admitted); sized to the stall budget while other requests decode
    bool cohort_hold_decode = false;
    {
      const PhaseScope prefilling(*this, LoopClock::Phase::prefill);
      size_t best = active_.size();
      bool decoding = false;
      bool any_cohort_pf = false;
      int pf_waiting = 0, n_decoding = 0;
      bool short_tails = true;  // every waiting prompt's rest fits one call beside decode
      uint64_t max_pf_id = 0;
      int64_t pf_rows_left = 0;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        if (r.prefilled == r.prompt.size()) {
          decoding |= r.next >= 0;
          n_decoding += r.next >= 0;
          continue;
        }
        ++pf_waiting;
        pf_rows_left += static_cast<int64_t>(r.prompt.size() - r.prefilled);
        short_tails &= r.prompt.size() - r.prefilled <= static_cast<size_t>(kMixedPrefillCap);
        max_pf_id = std::max(max_pf_id, r.id);
        if (cohort_prefill_ && r.id <= cohort_max_id_) any_cohort_pf = true;
      }
      if (cfg_.prefill_cohort) {
        if (cohort_prefill_ && !any_cohort_pf) cohort_prefill_ = false;
        // The tails of a burst of cached prompts drain together also when its first requests decode already: the few
        // wait for the many, one short call each, and the batch decodes full.
        if ((!decoding || (short_tails && pf_waiting > n_decoding)) && pf_waiting >= 2 && !cohort_prefill_ &&
            (cfg_.prefill_cohort_rows <= 0 || pf_rows_left <= cfg_.prefill_cohort_rows)) {
          cohort_prefill_ = true;
          cohort_max_id_ = max_pf_id;
        }
      }
      const auto rank_now = clock::now();
      auto prompt_rank = [&](const Req &r) {
        return static_cast<double>(r.prompt.size() - r.prefilled) - cfg_.prefill_age_rows_s * dsec(rank_now - r.t_admit).count();
      };
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        if (r.prefilled == r.prompt.size()) continue;
        if (cohort_prefill_ && r.id > cohort_max_id_) continue;
        if (best == active_.size()) best = i;
        else {
          const Req &b = *active_[best];
          const double lr = prompt_rank(r), lb = prompt_rank(b);
          if (lr < lb || (lr == lb && r.t_admit < b.t_admit)) best = i;
        }
      }
      const bool pf_decoding = decoding && !cohort_prefill_;
      if (!decoding) {
        recent_steps_ = 0;  // the part length follows the steps of the current decoding streams only
        // No request is decoding across this iteration, so clear ITL gap tracking to prevent
        // idle unthrottled prefills from polluting mixed-load decode gap warnings or max_gap_ms.
        last_step_end_ = clock::time_point{};
        gap_prefill_ms_ = 0.0;
        gap_restore_ms_ = 0.0;
      }
      // The call's tail: the prompt's position advances; the last prompt row gives the first token.
      // ms: the model's call alone (the parts' sum of a split call). The first token's sampling and the first drafts
      // below are not prefill rows, so they stay out of the fit.
      // pre: a member of a call for several requests - its first token was read with the other members'
      // (pf_group_read), before the first member's first drafts reuse the head; such a call's time is not a sample of the fit.
      auto complete = [&](size_t i, int n, size_t depth, bool rows_lp, std::pair<double, double> fit, clock::time_point t0, double ms, int parts,
                          PfPending::Member *pre = nullptr) {
        const auto t_tail = clock::now();
        Req &r = *active_[i];
        r.prefilled += static_cast<size_t>(n);
        r.inputs_ready = false;  // the images that the last look ahead had no room for: the next look takes them
        r.pos += n;
        computed_add += static_cast<uint64_t>(n);
        // the cut's snapshot captured inside this call (before the call end's: positions ascend)
        if (r.snap_armed > 0) {
          if (pc_on_ && r.snap_armed >= cfg_.prefix_min_tokens) pc_snapshot(r.slot, r.snap_armed, r.snap_armed == pc_cut(r), true);
          r.snap_armed = -1;
        }
        // a snapshot of the sequence state after every call that ends at a multiple of the model's snap_align
        // (the prefix cache keeps the useful ones); a mark when the call ends at the request's cut (pc_cut) or ends its
        // prompt
        if (const int64_t e = static_cast<int64_t>(r.prefilled), al = std::max(1, m_.snap_align());
            pc_on_ && e >= cfg_.prefix_min_tokens && e % al == 0)
          pc_snapshot(r.slot, e, r.prefilled == r.prompt.size() || e == pc_cut(r) ||
                                     (cfg_.prefix_mark_last && e == (static_cast<int64_t>(r.prompt.size()) - 1) / al * al));
        if (store_ && r.chain && !r.forget) store_blocks(r, r.prompt, std::min(static_cast<int64_t>(r.prefilled), r.store_end));
        // prompt tokens counted once (a recompute after a preemption is not new prompt input)
        if (const size_t hi = std::min(r.prefilled, r.prompt_len); hi > r.prompt_counted) {
          prompt_add += static_cast<uint64_t>(hi - r.prompt_counted);
          r.prompt_counted = hi;
        }
        if (r.prefilled == r.prompt.size()) {  // the prompt's last row gives the first token
          Event e;
          e.id = r.id;
          std::vector<float> row;
          if (pre) row = std::move(pre->row);
          else if (r.host) m_.prefill_logits(row);
          std::vector<Pick> pk(1);
          pk[0].r = &r;
          pk[0].row = r.host ? row.data() : nullptr;
          pk[0].tok = pre ? pre->tok : m_.prefill_pick();  // greedy requests keep the device's pick (a sampler overrides it)
          if (r.host) sample_rows(pk);
          else if (pre && pre->has_lp) {
            pk[0].lp = std::move(pre->lp);
            pk[0].has_lp = true;
          } else if (!pre && r.params.logprobs >= 0) {
            m_.prefill_logprobs(pk[0].tok, r.params.logprobs, pk[0].lp);
            pk[0].has_lp = true;
          }
          if (!r.prompt_lps.empty()) e.prompt_logprobs = std::move(r.prompt_lps);
          if (!r.resumed) {
            e.cached_tokens = static_cast<int32_t>(r.cached);
            e.cache_source = r.cached > 0 ? r.source : CacheSource::none;
            e.queue_s = static_cast<float>(dsec(r.t_admit - r.t_submit).count());
          }
          const Finish f = emit(r, pk[0].tok, pk[0].has_lp ? &pk[0].lp : nullptr, e);
          if (cfg_.lookup > 0 && !r.prompt.empty() && r.prompt.back() >= 0 && pk[0].tok >= 0) {
            if (auto corpus = engine_corpus(this, false)) corpus->observe_transition(r.prompt.back(), pk[0].tok);
          }
          // a first token that does not finish its request goes to the client here (before its first
          // drafts and the other requests' step); TTFT is taken when it is handed over
          const auto t1 = clock::now();
          if (!r.resumed) {
            ttft_add.observe(dsec(t1 - r.t_submit).count());
            prefill_add.observe(dsec(t1 - r.t_admit).count());
          }
          if (f == Finish::none) {
            std::vector<Event> now(1);
            now[0] = std::move(e);
            publish_early(now);
          }
          const int lk_only_rows = lookup_only_rows_for(m_, cfg_);
          const bool lk_only = lk_only_rows >= 2;
          if (f == Finish::none && (m_.draft_depth(1) > 0 || lk_only)) {
            // the drafts for the step it joins: as many as a step of the decoding requests allows
            int dec_n = 0;
            for (const auto &q : active_) dec_n += q->prefilled == q->prompt.size();
            int target_n = std::max(1, dec_n);
            if (cohort_prefill_) {
              int cohort_n = 0;
              for (const auto &q : active_)
                if (q->id <= cohort_max_id_) ++cohort_n;
              target_n = std::max(target_n, cohort_n);
            }
            const int base_d = lk_only ? 0 : eff_draft_depth(target_n);
            const int lk_only_seg = lk_only ? lookup_only_seg_cap(m_, lk_only_rows) : 0;
            const bool lk_only_tree = lk_only && lookup_verify_tree_supported(m_);
            r.lk_used = false;
            r.lk_tail = 0;
            r.lk_branch = false;
            SuffixProposal sam_first;
            int first_cap = base_d;
            if (cfg_.lookup > 0 && r.sam) {
              sam_sync(r);
              const int model_rows = lk_only ? lk_only_rows : m_.step_rows_at(target_n);
              const int model_seg_max = lk_only ? lk_only_seg : m_.seg_rows_max();
              const int seg_max = std::min(kDepthMax, std::max(0, model_seg_max - 1));
              const int fair_cap = std::max(0, model_rows / target_n - 1);
              const int deep_cap = target_n == 1
                                       ? std::min(seg_max, std::max(0, model_rows - 1))
                                       : (lk_only ? (unequal_on() ? std::min(seg_max, std::max(fair_cap, model_rows - target_n))
                                                                  : std::min(seg_max, fair_cap))
                                                  : std::min(seg_max, base_d));
              const int raw_cap = lk_only ? (cfg_.lookup_deep ? deep_cap : std::min(deep_cap, std::max(cfg_.lookup, 7)))
                                          : (cfg_.lookup_deep ? std::max(base_d, deep_cap) : base_d);
              first_cap = static_cast<int>(std::min<int64_t>(raw_cap, std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
              bool native_tree_first = false;
              int tree_cap_first = first_cap;
              if (first_cap > 0) {
                const int one_rows_first = 1 + first_cap;
                native_tree_first =
                    target_n == 1 && !r.constraint && m_.supports_native_tree() &&
                    (lk_only ? lk_only_tree : (unequal_on() && het_window_supported(m_))) &&
                    m_.verifies_trees(std::span<const int>(&r.slot, 1),
                                      std::span<const int>(&one_rows_first, 1));
                const int first_min_m = lk_only ? lookup_only_min_match(cfg_, *r.sam) : sam_min_match();
                if (native_tree_first) {
                  tree_cap_first = static_cast<int>(std::min<int64_t>(
                      std::min({kTreePathMax - 1, std::max(0, model_seg_max - 1), std::max(0, model_rows - 1)}),
                      std::max<int64_t>(0, m_.capacity() - r.pos - 1)));
                  sam_first = r.sam->propose_tree(
                      std::max(first_cap, tree_cap_first),
                      std::min(lk_only ? first_cap : std::max(first_cap, tree_cap_first), Event::kMaxTokens - 1),
                      first_min_m, static_cast<int32_t>(m_.vocab()), false);
                } else {
                  sam_first = r.sam->propose(first_cap, first_min_m, static_cast<int32_t>(m_.vocab()));
                }
              }
              bool first_replace = false;
              if (!sam_first.tokens.empty()) {
                if (lk_only) {
                  if (lookup_only_rate_ok(*r.sam, sam_first)) {
                    if (target_n == 1) {
                      const int row_lim = lookup_only_bound_cap(
                          native_tree_first && sam_first.is_tree() ? (std::max(first_cap, tree_cap_first) + 1)
                                                                   : (first_cap + 1),
                          r.pos, m_.capacity());
                      first_replace = trim_draftless_proposal(sam_first, row_lim, native_tree_first);
                    } else {
                      first_replace = true;
                    }
                  }
                } else {
                  const bool base_first = r.sam->replaces_launch(sam_first);
                  const bool beam_first =
                      target_n == 1 && !r.constraint && native_tree_first && r.sam->replaces_beam_launch(sam_first);
                  first_replace = base_first || beam_first ||
                                  (target_n == 1 && !sam_first.from_recycling &&
                                   sam_first.match_len >= std::max(cfg_.lookup, 6));
                  if (first_replace && beam_first && !base_first) {
                    trim_proposal_to_nodes(sam_first, SuffixDrafter::kBeamFusionMaxNodes - 1);
                  }
                }
              }
              if (!first_replace && !sam_first.tokens.empty() && r.sam_pend.size() < 64) {
                if (sam_first.is_tree()) {
                  const int plen = std::max(
                      0, first_path_rows(sam_first.parents, static_cast<int>(sam_first.parents.size())) - 1);
                  if (plen > 0)
                    r.sam_pend.push_back({r.sam->size(), std::vector<int32_t>(sam_first.tokens.begin(),
                                                                              sam_first.tokens.begin() + plen)});
                } else {
                  r.sam_pend.push_back({r.sam->size(), sam_first.tokens});
                }
              }
              if (first_replace) {
                r.drafts = std::move(sam_first.tokens);
                r.tree = std::move(sam_first.parents);
                r.conf.clear();
                r.lk_used = true;
              }
            }
            if (!r.lk_used) {
              if (lk_only) {
                r.drafts.clear();
                r.tree.clear();
                r.conf.clear();
              } else {
                const auto dn = r.sampler ? r.sampler->draft_noise() : Sampler::DraftNoise{};
                m_.draft_sampling(r.slot, dn.key, dn.pos, dn.inv_t);
                r.drafts = m_.first_drafts(r.slot, pk[0].tok, base_d, target_n);
                r.tree = m_.draft_parents(r.slot);
                r.conf = (cfg_.conf_rows || cfg_.draft_conf_cut > 0.0f || cfg_.lookup > 0) && r.tree.empty() && !r.drafts.empty()
                             ? m_.draft_probs(r.slot)
                             : std::vector<float>{};
                trim_drafts_by_conf(r);
                if (cfg_.lookup > 0 && r.sam) sam_extend_or_branch(r, sam_first, target_n, first_cap);
              }
            }
            if (r.constraint) {
              const int rem_tok = std::max(0, r.params.max_tokens - r.generated - 1);
              const int rem_cap = static_cast<int>(std::max<int64_t>(0, m_.capacity() - r.pos - 1));
              const int max_seg = lk_only ? lk_only_seg : m_.seg_rows_max();
              const int max_forced = std::min({kDepthMax, std::max(0, max_seg - 1), rem_cap, rem_tok,
                                               std::max(base_d, static_cast<int>(r.drafts.size()))});
              prune_constrained_drafts(r.drafts, r.tree, r.conf, r.lk_tail, r.lk_used, *r.constraint,
                                       r.params.constraint.get(), r.out, m_.vocab(), max_forced,
                                       [&](int32_t tok) { return is_stop(r, tok); });
            }
          }
          r.resumed = false;
          ++gen_add;
          if (f != Finish::none) {
            e.finish = f;
            events_.push_back(std::move(e));
            done.push_back({i, f});
          }
        }
        // XEN_PF_LOG=1 (diagnostic): every prefill call, its prediction, the decode gap and the call's tail (the
        // snapshots, the first token and the first drafts)
        static const bool pf_log = util::env_flag("XEN_PF_LOG");
        if (pf_log)
          std::fprintf(stderr, "pf-call at %.1f rows %d depth %zu decoding %d predicted %.1f took %.1f ms in %d parts; since the last decode step %.1f ms; tail %.1f ms\n",
                       std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), n, depth, decoding ? 1 : 0, fit.first + fit.second * n, ms, parts,
                       dsec(clock::now() - last_step_end_).count() * 1e3, dsec(clock::now() - t_tail).count() * 1e3);
        if (!rows_lp && !pre) record_prefill(n, ms);
        log_prefill_tokens_ += static_cast<uint64_t>(n);
        log_prefill_s_ += ms * 1e-3;
        ++log_prefill_calls_;
      };
      // the members of a call for several requests complete in the call's order: every first token was read
      // first (pf_group_read), then each member's snapshots, first token and first drafts
      auto finish_group = [&]() {
        pf_group_read();
        bool first = true;
        for (auto &mb : pf_pend_.group) {
          size_t i = active_.size();
          for (size_t k = 0; k < active_.size(); ++k)
            if (active_[k]->id == mb.id) i = k;
          if (i == active_.size()) throw std::logic_error("batch engine: a merged prefill call lost a request");
          complete(i, mb.n, mb.depth, false, pf_pend_.fit, pf_pend_.t0, first ? pf_pend_.ms : 0.0, pf_pend_.parts, &mb);
          first = false;
        }
        pf_pend_.group.clear();
      };
      // XEN_PREFILL_SHARE=s (0<s<1) or BatchConfig::itl_guard / prefill_share: while other requests decode,
      // enforce a hard 256-token prefill chunk cap, debit credit per chunk cleanly, and interleave decode steps
      // so mixed-load worst-case ITL stays < 60 ms while idle cold prefill keeps full chunks (>9,000 tok/s).
      static const double env_pf_share = util::env_real_or("XEN_PREFILL_SHARE", 0.0);
      double pf_share = cfg_.prefill_share > 0 && cfg_.prefill_share < 1 ? cfg_.prefill_share : env_pf_share;
      if (cfg_.itl_guard && !(pf_share > 0 && pf_share < 1)) pf_share = 0.5;
      if (cfg_.prefill_share_max > pf_share && n_decoding > 0)  // each session gets its part: those that wait and those that decode
        pf_share = std::clamp(static_cast<double>(pf_waiting) / (pf_waiting + n_decoding), pf_share, cfg_.prefill_share_max);
      const bool pf_shared = pf_decoding && pf_share > 0 && pf_share < 1;
      const bool pf_waiting_now = pf_pend_.active || best < active_.size();
      const auto pf_now = clock::now();
      const double part_ms = prefill_part_budget_ms(pf_share);
      const double credit_cap = cfg_.prefill_part_ms > 0
                                    ? std::max(std::clamp(cfg_.prefill_part_ms, 10.0, 60.0), cfg_.prefill_share_max > 0 ? part_ms : 0.0)
                                    : (cfg_.itl_guard ? std::clamp(cfg_.prefill_stall_ms > 0 ? cfg_.prefill_stall_ms : 60.0, 25.0, 60.0) : 60.0);
      if (!pf_shared) {
        pf_credit_ms_ = 0;
      } else if (!pf_waiting_now) {
        // Pure decode phase: heal residual prefill debt toward 0, never bank burst prefill credit.
        if (pf_credit_ms_ < 0 && pf_loop_t_ != clock::time_point{})
          pf_credit_ms_ = std::min(0.0, pf_credit_ms_ + pf_share * dsec(pf_now - pf_loop_t_).count() * 1e3);
        else if (pf_credit_ms_ > 0)
          pf_credit_ms_ = 0.0;
      } else if (pf_loop_t_ != clock::time_point{}) {
        pf_credit_ms_ = std::min(pf_credit_ms_ + pf_share * dsec(pf_now - pf_loop_t_).count() * 1e3, credit_cap);
      }
      pf_loop_t_ = pf_now;
      bool pf_hold = pf_shared && pf_waiting_now && pf_credit_ms_ < 0;
      bool pf_ran = false;
      if (inflight.active && !pf_hold && (pf_pend_.active || best < active_.size())) {
        drain_pp2_inflight(done, gen_add, step_add, /*retire_now=*/false);
      }
      // a prompt's input work runs in parts of about part_ms while others decode, else whole
      const double inputs_budget_ms = pf_decoding ? part_ms : 0;
      if (pf_hold) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++itl_stats_.pf_holds;
      } else if (in_pend_) {
        pf_ran = true;
        inputs_part(inputs_budget_ms);  // the next part of a prompt's input work (the call starts in a later loop)
      } else if (pf_pend_.active && !pf_pend_.group.empty()) {
        pf_ran = true;
        if (!pf_pend_.finished) {  // the next part (all the rest once nothing decodes)
          const auto ta = clock::now();
          pf_pend_.finished = m_.prefill_advance(pf_decoding ? pf_pend_.layers : m_.prefill_layers());
          pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
          ++pf_pend_.parts;
        }
        if (pf_pend_.finished) {
          pf_pend_.active = false;
          finish_group();
        }
      } else if (pf_pend_.active) {
        pf_ran = true;
        // the next part of a split call (all the rest once nothing decodes)
        size_t i = active_.size();
        for (size_t k = 0; k < active_.size(); ++k)
          if (active_[k]->id == pf_pend_.id) i = k;
        if (i == active_.size()) throw std::logic_error("batch engine: a split prefill call lost its request");
        const auto ta = clock::now();
        const bool fin = m_.prefill_advance(pf_decoding ? pf_pend_.layers : m_.prefill_layers());
        pf_pend_.ms += dsec(clock::now() - ta).count() * 1e3;
        static const bool part_log = util::env_flag("XEN_PF_LOG");  // each part of a split call
        if (part_log)
          std::fprintf(stderr, "pf-part at %.1f took %.1f ms%s\n", std::chrono::duration<double, std::milli>(ta.time_since_epoch()).count(),
                       dsec(clock::now() - ta).count() * 1e3, fin ? " (last)" : "");
        ++pf_pend_.parts;
        if (fin) {
          pf_pend_.active = false;
          complete(i, pf_pend_.n, pf_pend_.depth, false, pf_pend_.fit, pf_pend_.t0, pf_pend_.ms, pf_pend_.parts);
        }
      } else if (best < active_.size() && inputs_wait(*active_[best], inputs_budget_ms)) {
        pf_ran = true;  // its prompt's input work began in parts: the call starts once it is done
      } else if (best < active_.size()) {
        const size_t i = best;
        Req &r = *active_[i];
        const bool rows_lp = r.params.prompt_logprobs >= 0 && !r.resumed;  // a resumed prompt sent them already
        const int L = m_.prefill_layers();
        // whole calls in parts for every prompt (StepModel:prefill_long_parts)
        const bool long_parts = pf_decoding && !rows_lp && part_ms > 0 && L > 1 && m_.prefill_long_parts();
        // Hard 256-token prefill chunk cap whenever any decode slot is active and ITL guard,
        // XEN_PREFILL_SHARE, or non-layer-split prefill_part_ms is enabled. Cold idle prefill
        // (!pf_decoding) stays uncapped at full prefill_chunk() (1024..4096 rows).
        const bool mixed_itl_cap = cfg_.itl_guard || pf_shared || (cfg_.prefill_part_ms > 0 && L <= 1);
        // the next call of a request: its rows (the call it runs alone: who else waits changes nothing)
        bool itl_clamped = false;
        auto call_rows = [&](const Req &q, bool lp_rows) {
        const bool lp_long = pf_decoding && !lp_rows && part_ms > 0 && L > 1 && m_.prefill_long_parts();
        int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(m_.prefill_chunk()), q.prompt.size() - q.prefilled));
        if (lp_long && n > m_.prefill_long_rows() + kPfQuantum) n = m_.prefill_long_rows();
        if (pf_decoding && !lp_long) n = std::min(n, budget_rows());
        if (pf_decoding && !lp_long) {
          // a budgeted call keeps the model's alignment rule too (a multiple of it, no tail under it left behind): the model's
          // calls of fewer rows run another GDN path (the chunked scan needs 64-row chunks), which gives other bits than
          // one call. With mixed_itl_cap active, enforce the hard 256-token prefill chunk cap and never let large
          // alignment (e.g. PP2 align=2048) or tail absorption inflate a mixed-load prefill call past 256 rows.
          const int64_t al = std::max(1, m_.prefill_budget_align()), rem = static_cast<int64_t>(q.prompt.size() - q.prefilled);
          int64_t nn = n;
          if (mixed_itl_cap) {
            const int64_t cfg_cap = (cfg_.itl_guard && cfg_.itl_max_prefill_rows > 0)
                                        ? std::min<int64_t>(cfg_.itl_max_prefill_rows, kMixedPrefillCap)
                                        : int64_t{kMixedPrefillCap};
            const int64_t chunk_lim = std::max<int64_t>(1, m_.prefill_chunk());
            const int64_t itl_cap = std::max<int64_t>(std::min<int64_t>(kPfQuantum, chunk_lim),
                                                      std::min<int64_t>(chunk_lim, cfg_cap));
            int64_t unguarded = nn;
            if (al > 1 && unguarded < rem) {
              unguarded = std::max(al, unguarded / al * al);
              if (unguarded >= rem) unguarded = rem;
              else if (rem - unguarded < al) unguarded = rem - al >= al ? (rem - al) / al * al : rem;
            }
            int64_t eff_al = al <= 1 ? 1 : (al <= itl_cap ? al : std::gcd(al, int64_t{128}));
            if (eff_al > itl_cap) eff_al = std::gcd(al, itl_cap);
            nn = std::min(nn, itl_cap);
            if (eff_al > 1 && nn < rem) {
              nn = std::min(itl_cap, std::max(eff_al, nn / eff_al * eff_al));
              if (nn >= rem) nn = rem;
              else if (rem - nn < eff_al)
                nn = rem <= itl_cap ? rem : (rem - eff_al >= eff_al ? std::min(itl_cap, (rem - eff_al) / eff_al * eff_al) : nn);
            }
            if (nn < unguarded) itl_clamped = true;
          } else if (al > 1 && nn < rem) {
            nn = std::max(al, nn / al * al);
            if (nn >= rem) nn = rem;
            else if (rem - nn < al) nn = rem - al >= al ? (rem - al) / al * al : rem;
          }
          n = static_cast<int>(nn);
        }
        if (!pf_decoding) {
          n = pf_call_rows(q);
        } else {
          const int64_t p = static_cast<int64_t>(q.prefilled);
          // a call ends where a waiting request continues from (pc_leader), and at the request's cut, unless the model
          // snapshots inside a call (below)
          if (const int64_t h = q.share_cut; h > p && h < p + n && !pc_inside(q)) n = static_cast<int>(h - p);
          if (const int64_t a = pc_cut(q); a > p && a < p + n && !pc_inside(q)) n = static_cast<int>(a - p);
        }
        return n;
        };
        const int n = call_rows(r, rows_lp);
        if (itl_clamped) {
          std::lock_guard<std::mutex> lk(stats_mu_);
          ++itl_stats_.pf_clamped_calls;
        }
        // the position a request's call of nq rows captures a snapshot at (-1: none)
        auto arm_pos = [&](const Req &q, int nq) -> int64_t {
          if (!pc_inside(q)) return -1;
          const int64_t lo = static_cast<int64_t>(q.prefilled), hi = lo + nq, a = pc_cut(q), h = q.share_cut;
          return h > lo && h < hi ? h : a > lo && a < hi ? a : -1;
        };
        // a cut inside this call: the model captures its snapshot there
        // One position per call: where a waiting request continues from (pc_leader) before the request's own cut. The
        // call itself is the one the request runs alone, so its rows do not depend on who waits for it.
        // EngineConfig::prefill_merge: the other waiting prompts whose whole remaining prompt is the one
        // call they would run alone, with nothing captured inside it, share this call when the model says each may
        // (StepModel::prefill_mergeable); the members' rows are their own calls', so a reply does not depend on who waited.
        std::vector<std::pair<size_t, int>> grp;  // (active index, rows), the best request first
        int grp_rows = 0;                         // the call's rows with the padding
        bool coalesce_hold = false;
        if (const int mmax = std::min(cfg_.prefill_merge, m_.prefill_merge_max()); mmax > 1 && !rows_lp) {
          auto whole = [&](const Req &q, int nq) {
            return static_cast<size_t>(nq) == q.prompt.size() - q.prefilled && arm_pos(q, nq) < 0 && m_.prefill_mergeable(q.slot, q.prompt.data() + q.prefilled, nq);
          };
          if (whole(r, n)) {
            std::vector<size_t> cand;
            bool unmergeable_waiting = false;
            for (size_t k = 0; k < active_.size(); ++k)
              if (k != i && active_[k]->prefilled < active_[k]->prompt.size()) {
                if (cohort_prefill_ && active_[k]->id > cohort_max_id_) continue;
                if (active_[k]->params.prompt_logprobs >= 0 && !active_[k]->resumed) unmergeable_waiting = true;
                else cand.push_back(k);
              }
            std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
              const Req &x = *active_[a], &y = *active_[b];
              const size_t lx = x.prompt.size() - x.prefilled, ly = y.prompt.size() - y.prefilled;
              return lx != ly ? lx < ly : x.t_admit != y.t_admit ? x.t_admit < y.t_admit : a < b;
            });
            const int pad = std::max(1, m_.prefill_merge_pad());
            const int cap = (pf_decoding && mixed_itl_cap && !(cfg_.prefill_part_ms > 0 && L > 1))
                                ? std::min(m_.prefill_merge_rows(), kMixedPrefillCap)
                                : m_.prefill_merge_rows();
            int total = n;
            bool hit_cap = false;
            grp.push_back({i, n});
            for (size_t k : cand) {
              if (static_cast<int>(grp.size()) >= mmax) {
                hit_cap = true;
                break;
              }
              const Req &q = *active_[k];
              const int nq = call_rows(q, false);
              const int at = (total + pad - 1) / pad * pad;
              if (at + nq > cap) {
                hit_cap = true;
                continue;
              }
              if (!whole(q, nq)) {
                unmergeable_waiting = true;
                continue;
              }
              grp.push_back({k, nq});
              total = at + nq;
            }
            if (pf_decoding && cfg_.pf_coalesce_ms > 0 && m_.slots() >= 2 && !unmergeable_waiting && !hit_cap && total < cap) {
              const int target = std::min(std::max(2, cfg_.pf_coalesce_min), mmax);
              if (static_cast<int>(grp.size()) < target) {
                clock::time_point oldest = r.t_admit;
                for (const auto &[k, _] : grp) oldest = std::min(oldest, active_[k]->t_admit);
                if (dsec(pf_now - oldest).count() * 1e3 < cfg_.pf_coalesce_ms) coalesce_hold = true;
              }
            }
            if (grp.size() < 2 || total > cap) grp.clear();
            grp_rows = total;
          }
        }
        if (coalesce_hold) {
          pf_hold = true;
        } else {
        pf_ran = true;
        r.snap_armed = -1;
        if (const int64_t arm = arm_pos(r, n); arm > 0) {
          m_.snap_arm(r.slot, arm);
          r.snap_armed = arm;
        }
        const auto t0 = clock::now();
        const auto fit = pf_fit();
        const size_t depth = r.prefilled;
        const size_t end = r.prefilled + static_cast<size_t>(n);
        const int32_t next = end < r.prompt.size() ? r.prompt[end] : -1;
        // the next call's tokens (at most a chunk), so the model can read ahead what they need while this call runs
        if (grp.empty() && end < r.prompt.size())
          m_.prefill_ahead(r.slot, r.prompt.data() + r.prefilled, n, r.prompt.data() + end,
                           static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, m_.prefill_chunk())), r.prompt.size() - end)));
        // while others decode, a prompt prefilled in this one call (a short prompt) whose call
        // is predicted longer than part_ms runs in parts of whole layers, a decode step between
        // them (bit-identical to one call). Longer prompts keep their stall-budget calls whole.
        int parts = 1;
        if (pf_decoding && !rows_lp && part_ms > 0 && L > 1 && (long_parts || (r.prefilled == 0 && end == r.prompt.size())))
          parts = std::clamp(static_cast<int>(std::ceil((fit.first + fit.second * n) / part_ms)), 1, L);
        if (!grp.empty()) {  // one call for the group, in parts while others decode
          const int total = grp_rows;
          int gparts = 1;
          if (pf_decoding && part_ms > 0 && L > 1)
            gparts = std::clamp(static_cast<int>(std::ceil((fit.first + fit.second * total) / part_ms)), 1, L);
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = total;
          pf_pend_.layers = (L + gparts - 1) / gparts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          std::vector<StepModel::PrefillSeg> segs;
          for (const auto &[k, nq] : grp) {
            Req &q = *active_[k];
            q.snap_armed = -1;
            pf_pend_.group.push_back(PfPending::Member{q.id, nq, q.prefilled});
            segs.push_back(StepModel::PrefillSeg{q.slot, q.prompt.data() + q.prefilled, nq, -1});
          }
          m_.prefill_begin_many(segs);
          pf_pend_.finished = m_.prefill_advance(std::max(1, pf_pend_.layers));
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          pf_pend_.parts = 1;
          if (pf_pend_.finished) {
            pf_pend_.active = false;
            finish_group();
          }
        } else if (parts > 1) {
          pf_pend_ = PfPending{};
          pf_pend_.active = true;
          pf_pend_.id = r.id;
          pf_pend_.n = n;
          pf_pend_.depth = depth;
          pf_pend_.layers = (L + parts - 1) / parts;
          pf_pend_.fit = fit;
          pf_pend_.t0 = t0;
          m_.prefill_begin(r.slot, r.prompt.data() + r.prefilled, n, next);
          const bool fin = m_.prefill_advance(pf_pend_.layers);
          pf_pend_.ms = dsec(clock::now() - t0).count() * 1e3;
          if (util::env_flag("XEN_PF_LOG"))  // each part of a split call
            std::fprintf(stderr, "pf-part at %.1f took %.1f ms (first)\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), pf_pend_.ms);
          pf_pend_.parts = 1;
          if (fin) {
            pf_pend_.active = false;
            complete(i, n, depth, false, fit, t0, pf_pend_.ms, 1);
          }
        } else {
        if (rows_lp && m_.device_logprobs()) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          // row j scores prompt token base + j + 1 (the last prompt row scores the first output: none)
          std::vector<int32_t> tg(static_cast<size_t>(n), -1);
          for (int j = 0; j < n; ++j) {
            const size_t p = base + static_cast<size_t>(j) + 1;
            if (p < r.prompt.size()) tg[static_cast<size_t>(j)] = media_lp(r.prompt[p]);
          }
          std::vector<TokenLogprob> all(static_cast<size_t>(n));
          // one many-row head per chunk when the model has it, else a head per 4-row group
          if (m_.prefill_row_logprobs(r.slot, r.prompt.data() + r.prefilled, n, next, tg.data(), k, all.data())) {
            for (int j = 0; j < n; ++j)
              if (tg[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(j) + 1] = std::move(all[static_cast<size_t>(j)]);
          } else {
          std::vector<int32_t> t;
          std::vector<TokenLogprob> lps;
          m_.prefill_each(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows) {
            t.assign(tg.begin() + row0, tg.begin() + row0 + rows);
            lps.assign(static_cast<size_t>(rows), TokenLogprob{});
            m_.row_logprobs(rows, t.data(), k, lps.data());
            for (int j = 0; j < rows; ++j)
              if (t[static_cast<size_t>(j)] >= 0) r.prompt_lps[base + static_cast<size_t>(row0 + j) + 1] = std::move(lps[static_cast<size_t>(j)]);
          });
          }
        } else if (rows_lp) {
          const size_t base = r.prefilled;
          const int k = r.params.prompt_logprobs;
          m_.prefill_rows(r.slot, r.prompt.data() + r.prefilled, n, next, [&](int row0, int rows, const float *lg) {
            // row j's logits score prompt token base + j + 1 (the last prompt row scores the first output)
            parallel(static_cast<size_t>(rows), [&](size_t j) {
              const size_t p = base + static_cast<size_t>(row0) + j + 1;
              if (p < r.prompt.size() && media_lp(r.prompt[p]) >= 0)
                Sampler::raw_logprobs(lg + j * static_cast<size_t>(m_.vocab()), m_.vocab(), media_lp(r.prompt[p]), k, r.prompt_lps[p]);
            });
          });
        } else {
          m_.prefill(r.slot, r.prompt.data() + r.prefilled, n, next);
        }
        complete(i, n, depth, rows_lp, fit, t0, dsec(clock::now() - t0).count() * 1e3, 1);
        }
        }
      }
      if (pf_ran) {
        const double pf_wall_ms = dsec(clock::now() - pf_now).count() * 1e3;
        if (pf_decoding) gap_prefill_ms_ += pf_wall_ms;
        {
          std::lock_guard<std::mutex> lk(stats_mu_);
          if (pf_wall_ms > itl_stats_.max_prefill_ms) itl_stats_.max_prefill_ms = pf_wall_ms;
        }
        // Debit each executed prefill chunk cleanly without forgiving debt on long chunks.
        if (pf_shared) {
          const double debt_floor = -std::max(1000.0, pf_wall_ms);
          pf_credit_ms_ = std::max(pf_credit_ms_ - pf_wall_ms, debt_floor);
        }
      }
      if (cohort_prefill_) {
        bool any_cohort_pf = false;
        for (const auto &q : active_)
          if (q->id <= cohort_max_id_ && q->prefilled < q->prompt.size()) {
            any_cohort_pf = true;
            break;
          }
        if (any_cohort_pf) cohort_hold_decode = true;
        else cohort_prefill_ = false;
      }
    }

    // 4. one decode step over every request with a token to feed (deferred while a prefill cohort finishes)
    if (cohort_hold_decode && inflight.active) {
      drain_pp2_inflight(done, gen_add, step_add, /*retire_now=*/false);
    }
    if (!cohort_hold_decode) {
      std::vector<size_t> dec;
      for (size_t i = 0; i < active_.size(); ++i) {
        const Req &r = *active_[i];
        const bool finished = std::any_of(done.begin(), done.end(), [&](const auto &d) { return d.first == i; });
        // a request whose prompt completed above joins this step: its first token went out
        // early and its first drafts were made for this step.
        if (!finished && r.prefilled == r.prompt.size() && r.next >= 0 &&
            !std::any_of(events_.begin(), events_.end(), [&](const Event &e) { return e.id == r.id; }))
          dec.push_back(i);
      }
      const bool lk_only = lookup_only_rows_for(m_, cfg_) >= 2;
      const bool want_spec = m_.draft_depth(1) > 0;
      bool pp2_handled = false;
      bool kv_checked = false;
      if (pp2_2mb_on && !lk_only && (inflight.active || static_cast<int>(dec.size()) >= kPp2TwoMbMinBatch)) {
        if (inflight.active) {
          std::vector<size_t> other;
          other.reserve(dec.size());
          for (size_t i : dec) {
            const uint64_t rid = active_[i]->id;
            if (std::find(inflight.req_ids.begin(), inflight.req_ids.end(), rid) == inflight.req_ids.end())
              other.push_back(i);
          }
          const bool can_overlap =
              (want_spec == inflight.spec) &&
              pp2_two_mb_can_overlap(static_cast<int>(inflight.req_ids.size()), static_cast<int>(other.size()),
                                     static_cast<int>(dec.size()), pp2_mb_cap) &&
              kv_ready_without_preempt(other, want_spec, static_cast<int>(dec.size()));
          if (can_overlap) {
            const int next_lane = inflight.lane ^ 1;
            const bool defer_dst0 = inflight.spec && (next_lane == 0);
            Pp2Mb next_mb = build_pp2_mb(other, want_spec, next_lane, static_cast<int>(dec.size()));
            const auto t0 = clock::now();
            pp2_now = {};
            pp2_timed(pp2_now.start, [&] { start_pp2_stage0(next_mb, /*async=*/true, defer_dst0); });
            try {
              pp2_timed(pp2_now.finish, [&] { finish_pp2_mb(inflight, done, gen_add); });
            } catch (...) {
              pp2_pipe->pp2_stage0_drain();
              inflight.active = false;
              throw;
            }
            pp2_timed(pp2_now.join, [&] { pp2_pipe->pp2_stage0_join(next_lane); });
            const double ms = dsec(clock::now() - t0).count() * 1e3;
            if (pp2_trace) {
              pp2_now.cycle = ms;
              if (pp2_end != clock::time_point{}) pp2_now.gap = dsec(t0 - pp2_end).count() * 1e3, pp2_now.gaps = 1;
              pp2_end = clock::now();
              if (!inflight.spec || !m_.step_recorded())  // a bare step does not reset the flag
                pp2_observe({static_cast<int>(dec.size()), static_cast<int>(next_mb.slots.size()), static_cast<int>(next_mb.toks.size()),
                             static_cast<int>(inflight.slots.size()), static_cast<int>(inflight.toks.size())});
            }
            if (pp2_auto && next_mb.budget > 0 && next_mb.budget == inflight.budget && !m_.step_recorded() &&
                pp2_rows.observe(next_mb.budget, ms) && pp2_trace) {
              const int was = next_mb.budget, now = pp2_rows.width();
              std::fprintf(stderr, "engine: PP2 rows a stream %d -> %d: expected tokens %.2f -> %.2f, cycle_ms=%.2f at %d\n", was, now,
                           pp2_rows.tokens(was), pp2_rows.tokens(now), pp2_rows.ms(was), was);
            }
            step_ms_.push_back(ms);
            note_step_ms(ms);
            step_add.observe(ms * 1e-3);
            observe_decode_gap(ms);
            inflight = std::move(next_mb);
          } else {
            drain_pp2_inflight(done, gen_add, step_add, /*retire_now=*/false);
          }
          pp2_handled = true;
        } else {
          dec = kv_ensure(dec, done);
          kv_checked = true;
          if (static_cast<int>(dec.size()) >= kPp2TwoMbMinBatch) {
            const int total_b = static_cast<int>(dec.size());
            const int half = pp2_two_mb_first_half(total_b);
            std::vector<size_t> mb_a_idx(dec.begin(), dec.begin() + half);
            std::vector<size_t> mb_b_idx(dec.begin() + half, dec.end());
            Pp2Mb mb_a = build_pp2_mb(mb_a_idx, want_spec, /*lane=*/0, total_b);
            Pp2Mb mb_b = build_pp2_mb(mb_b_idx, want_spec, /*lane=*/1, total_b);
            const auto t0 = clock::now();
            start_pp2_stage0(mb_a, /*async=*/false, /*defer_dst0_copy=*/false);
            start_pp2_stage0(mb_b, /*async=*/true, /*defer_dst0_copy=*/false);
            try {
              finish_pp2_mb(mb_a, done, gen_add);
            } catch (...) {
              pp2_pipe->pp2_stage0_drain();
              inflight.active = false;
              throw;
            }
            pp2_pipe->pp2_stage0_join(/*lane=*/1);
            const double ms = dsec(clock::now() - t0).count() * 1e3;
            step_ms_.push_back(ms);
            note_step_ms(ms);
            step_add.observe(ms * 1e-3);
            observe_decode_gap(ms);
            inflight = std::move(mb_b);
            pp2_handled = true;
          }
        }
      }
      if (!pp2_handled) {
      if (!dec.empty() && !kv_checked) dec = kv_ensure(dec, done);  // the step's pages (a shared pool may preempt)
      if (!dec.empty() && (want_spec || lk_only)) {
        const auto t0 = clock::now();
        spec_step(dec, done, gen_add);
        const double ms = dsec(clock::now() - t0).count() * 1e3;
        step_ms_.push_back(ms);
        note_step_ms(ms);
        step_add.observe(ms * 1e-3);
        observe_decode_gap(ms);
      } else if (!dec.empty()) {
        std::vector<int> slots;
        std::vector<int32_t> toks;
        bool host = false;
        for (size_t i : dec) {
          slots.push_back(active_[i]->slot);
          toks.push_back(active_[i]->next);
          host |= active_[i]->host;
        }
        const auto t0 = clock::now();
        m_.step(slots, toks.data());
        const int rows = static_cast<int>(dec.size());
        std::vector<int32_t> dev(static_cast<size_t>(rows));
        m_.picks(rows, dev.data());
        static const bool step_log = util::env_flag("XEN_PF_LOG");  // the steps beside the calls
        if (step_log)
          std::fprintf(stderr, "step at %.1f rows %d took %.1f ms\n", std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(), rows,
                       dsec(clock::now() - t0).count() * 1e3);
        int cn = 0;  // candidate rows (cands_for), 0 = full rows
        if (host) {
          std::vector<const Req *> hr;
          for (size_t i : dec) hr.push_back(active_[i].get());
          if (const int T = cands_for(hr); T > 0) cn = m_.logits_cands(rows, T, cand_ids_, cand_vals_);
          else m_.logits(rows, logits_);
        }
        std::vector<Pick> pk(static_cast<size_t>(rows));
        std::vector<Pick> hp;  // the host rows
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          p.r = active_[dec[static_cast<size_t>(k)]].get();
          p.tok = dev[static_cast<size_t>(k)];
          if (p.r->host && cn > 0) {
            p.cid = cand_ids_.data() + static_cast<size_t>(k) * cn;
            p.cval = cand_vals_.data() + static_cast<size_t>(k) * cn;
            p.cn = cn;
          } else if (p.r->host) {
            p.row = logits_.data() + static_cast<size_t>(k) * static_cast<size_t>(m_.vocab());
          }
        }
        for (auto &p : pk)
          if (p.r->host) hp.push_back(std::move(p));
        sample_rows(hp);
        if (cn > 0 && std::any_of(hp.begin(), hp.end(), [](const Pick &p) { return p.tok < 0; })) {
          // a kept set left empty (every candidate -inf, nothing drawn): those rows on the full row (sample())
          m_.logits(rows, logits_);
          std::vector<Pick> again;
          std::vector<size_t> at;
          for (size_t h = 0, k = 0; k < pk.size(); ++k) {
            if (!pk[k].r->host) continue;
            if (hp[h].tok < 0) {
              Pick p = std::move(hp[h]);
              p.cn = 0;
              p.row = logits_.data() + k * static_cast<size_t>(m_.vocab());
              again.push_back(std::move(p));
              at.push_back(h);
            }
            ++h;
          }
          sample_rows(again);
          for (size_t i = 0; i < at.size(); ++i) hp[at[i]] = std::move(again[i]);
        }
        for (size_t k = 0, h = 0; k < pk.size(); ++k)
          if (pk[k].r->host) pk[k] = std::move(hp[h++]);
        {  // device logprobs of the greedy rows that want them, and of the sampled candidate rows' draws
          std::vector<const Req *> lr(pk.size(), nullptr);
          std::vector<int32_t> lt(dev);
          bool any = false;
          for (size_t k = 0; k < pk.size(); ++k)
            if (pk[k].r->params.logprobs >= 0 && (!pk[k].r->host || (pk[k].cn > 0 && !pk[k].has_lp))) lr[k] = pk[k].r, lt[k] = pk[k].tok, any = true;
          if (any) {
            std::vector<TokenLogprob> lps;
            device_lps(lr, lt.data(), lps);
            for (size_t k = 0; k < pk.size(); ++k)
              if (lr[k]) {
                pk[k].lp = std::move(lps[k]);
                pk[k].has_lp = true;
              }
          }
        }
        const double ms = dsec(clock::now() - t0).count() * 1e3;
        step_ms_.push_back(ms);
        note_step_ms(ms);
        step_add.observe(ms * 1e-3);
        observe_decode_gap(ms);
        std::vector<Event> now;  // the going requests' tokens at once (a finish at the iteration's end)
        auto rec_corpus = cfg_.lookup > 0 ? engine_corpus(this, false) : nullptr;
        for (int k = 0; k < rows; ++k) {
          Pick &p = pk[static_cast<size_t>(k)];
          Req &r = *p.r;
          if (rec_corpus && toks[static_cast<size_t>(k)] >= 0 && p.tok >= 0)
            rec_corpus->observe_transition(toks[static_cast<size_t>(k)], p.tok);
          r.pos += 1;
          Event e;
          e.id = r.id;
          const Finish f = emit(r, p.tok, p.has_lp ? &p.lp : nullptr, e);
          ++gen_add;
          e.finish = f;
          if (f == Finish::none) {
            now.push_back(std::move(e));
          } else {
            events_.push_back(std::move(e));
            done.push_back({dec[static_cast<size_t>(k)], f});
          }
        }
        publish_early(now);
      }
      }
    }

    // 5. retire (highest index first so the others stay valid), stats, hand off; the preempted requests leave
    //    their slots for resume_ (the same pass, so every index stays valid)
    {
      std::vector<std::pair<size_t, int>> out;  // (index, 0 retire / 1 preempted)
      for (const auto &d : done) out.push_back({d.first, 0});
      for (size_t i = 0; i < active_.size(); ++i)
        if (active_[i]->preempt) out.push_back({i, 1});
      std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      std::vector<std::unique_ptr<Req>> pre;
      for (const auto &[i, kind] : out) {
        if (kind == 0) {
          const auto f = std::find_if(done.begin(), done.end(), [&](const auto &d) { return d.first == i; })->second;
          retire(i, f);
          continue;
        }
        auto r = std::move(active_[i]);
        active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
        free_slots_.push_back(r->slot);  // its pages went back in kv_ensure
        m_.steer_end(r->slot, true);
        r->slot = -1;
        r->preempt = false;
        sam_sync(*r);
        if (r->generated > 0) {  // recompute the prompt + every emitted token; the next token then comes from that prefill
          r->prompt.resize(r->prompt_len);
          r->prompt.insert(r->prompt.end(), r->out.begin(), r->out.end());
          r->resumed = true;
        }
        r->prompt_lps.clear();
        if (!r->resumed && r->params.prompt_logprobs >= 0) {  // preempted inside its prompt: they are computed again
          r->prompt_lps.resize(r->prompt.size());
          r->prompt_lps[0].logprob = std::numeric_limits<float>::quiet_NaN();
        }
        r->prefilled = 0;
        r->pos = 0;
        r->stored_to = 0;  // (another YaRN tier has other keys)
        r->drafts.clear();
        r->tree.clear();
        pre.push_back(std::move(r));
      }
      // oldest admitted resumes first
      std::sort(pre.begin(), pre.end(), [](const auto &a, const auto &b) { return a->t_admit < b->t_admit; });
      for (auto &r : pre) resume_.push_back(std::move(r));
      if (!pre.empty()) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.preemptions += pre.size();
        stats_.waiting += static_cast<uint32_t>(pre.size());
        stats_.running = static_cast<uint32_t>(running_now());
      }
    }
    if (kv_shared_) kv_stats();
    if (pc_on_) pc_stats();
    {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.steps;
      stats_.prompt_tokens += prompt_add;
      stats_.prompt_tokens_computed += computed_add;
      stats_.generation_tokens += gen_add;
      merge(stats_.ttft, ttft_add);
      merge(stats_.prefill_time, prefill_add);
      stats_.decode_step.merge(step_add);
      publish_slots();
    }
    log_gen_tokens_ += gen_add;
    if (!events_.empty() && sink_) sink_->on_events(events_.data(), events_.size());

    if (cfg_.log_interval_s > 0) {
      const auto now = clock::now();
      if (dsec(now - log_at_).count() >= cfg_.log_interval_s && (!step_ms_.empty() || log_prefill_tokens_)) {
        std::vector<double> v = step_ms_;
        std::sort(v.begin(), v.end());
        char kvs[96] = "", pcs[128] = "";
        const auto st = stats();
        if (kv_shared_)
          std::snprintf(kvs, sizeof kvs, "; KV pool %lld / %lld tokens used, %llu preemptions", static_cast<long long>(st.kv_used_tokens),
                        static_cast<long long>(st.kv_pool_tokens), static_cast<unsigned long long>(st.preemptions));
        if (pc_on_)  // 
          std::snprintf(pcs, sizeof pcs, "; prefix cache %llu / %llu prompt tokens hit, %u snapshots", static_cast<unsigned long long>(st.prefix_hits),
                        static_cast<unsigned long long>(st.prefix_queries), st.prefix_snapshots);
        // host RAM: a growing RSS shows up here long before the kernel's OOM killer ends the process (exit 137, no log)
        char hms[96] = "";
        const util::HostMem hm = util::host_mem();
        if (hm.ok)
          std::snprintf(hms, sizeof hms, "; host RSS %.1f GiB, %.1f / %.1f GiB free", static_cast<double>(util::self_rss()) / 1073741824.0,
                        static_cast<double>(hm.available) / 1073741824.0, static_cast<double>(hm.total) / 1073741824.0);
        std::fprintf(stderr, "engine: %zu running, %zu waiting; %zu decode steps median %.2f ms p90 %.2f; prefill %llu tokens in %llu calls at %.0f tok/s%s%s%s\n",
                     active_.size(), waiting_.size() + resume_.size(), v.size(), v.empty() ? 0.0 : v[v.size() / 2],
                     v.empty() ? 0.0 : v[std::min(v.size() - 1, v.size() * 9 / 10)],
                     static_cast<unsigned long long>(log_prefill_tokens_), static_cast<unsigned long long>(log_prefill_calls_),
                     log_prefill_s_ > 0 ? static_cast<double>(log_prefill_tokens_) / log_prefill_s_ : 0.0, kvs, pcs, hms);
        if (const std::string note = m_.status_note(v.empty() ? 0.0 : v[v.size() / 2], log_gen_tokens_); !note.empty())
          std::fprintf(stderr, "engine: %s\n", note.c_str());
        step_ms_.clear();
        log_prefill_tokens_ = 0;
        log_gen_tokens_ = 0;
        log_prefill_s_ = 0;
        log_prefill_calls_ = 0;
        log_at_ = now;
      }
    }
    } catch (const std::exception &e) {
      if (pp2_pipe) {
        pp2_pipe->pp2_stage0_drain();
        inflight.active = false;
      }
      if (!m_.recover(e)) throw;
      fail_active(e.what());
    }
  }
}

}  // namespace xenithium::core
