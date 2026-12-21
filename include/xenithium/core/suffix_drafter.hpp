// Xenithium · Dual-order local SAM + shared cross-session RAM REST / SuffixDecoding corpus +
// ACL 2025 Token Recycling adjacency matrix (host RAM only, zero VRAM, lock-free reader path).
//
// Maintains two complementary drafting tiers:
//   1. Per-request dual-order 3-gram/8-gram 8-way suffix table with backwards extension up to
//      kMaxMatch tokens and an O(1) sticky cursor for local repetition and edits;
//   2. Shared cross-session GlobalRamCorpus in host DDR4 RAM (configurable budget from 1 MiB to
//      200 GiB, default 256 MiB via lazy zero-paged calloc) combining:
//      - 3-order (3/5/8-gram) 8-way cache-line tagged REST / SuffixDecoding index with lock-free
//        reads (<0.05 ms on EPYC) and prefix-trie candidate tree construction up to R=64 nodes;
//      - Flat [vocab_id][k=8] ACL 2025 Token Recycling transition matrix updated from target
//        verification picks and top-k candidates for zero-cost draft trees on suffix misses.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace xenithium::core {

// Canonical zero-pad B=1 speculative verify row counts: exact R=1..6 (k=0..5)
// plus wide graph-replay shapes 8..64 so small linear steps never pad 5 -> 8.
inline constexpr int kB1VerifyBuckets[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};

// Largest canonical B=1 verify row count <= active_rows (within cap): keeps
// R=1..6 and {8, 12, 16, 24, 32, 48, 64} exact and snaps variable wide lookup
// proposals down to the nearest canonical graph shape with zero phantom rows.
constexpr int b1_verify_rows_floor(int active_rows, int cap = 64) {
  if (cap < 1 || active_rows <= 1) return 1;
  const int lim = active_rows < cap ? active_rows : cap;
  int best = 1;
  for (int b : kB1VerifyBuckets) {
    if (b <= lim) best = b;
    else break;
  }
  return best;
}

// Smallest canonical B=1 verify row count >= active_rows (within cap): maps
// R=1..6 and {8, 12, 16, 24, 32, 48, 64} identically with zero padding.
constexpr int b1_verify_rows_ceil(int active_rows, int cap = 64) {
  if (cap < 1 || active_rows <= 1) return 1;
  if (active_rows >= cap) return cap;
  for (int b : kB1VerifyBuckets) {
    if (b >= active_rows) return b < cap ? b : cap;
  }
  const int aligned = ((active_rows + 15) / 16) * 16;
  return aligned < cap ? aligned : cap;
}

// Quantized B=1 verify row counts for draftless lookup mode (no --mtp): omits
// R=2..6 so sparse-MoE bare decode never spawns mid-decode graph recordings or
// low-tau multi-row steps.
inline constexpr int kB1DraftlessBuckets[] = {1, 8, 12, 16, 24, 32, 48, 64};

constexpr int b1_draftless_verify_rows(int active_rows, int cap = 64) {
  if (cap < 1 || active_rows <= 1) return 1;
  const int lim = active_rows < cap ? active_rows : cap;
  if (cap < 8) return lim >= cap ? cap : 1;
  int best = 1;
  for (int b : kB1DraftlessBuckets) {
    if (b <= lim) best = b;
    else break;
  }
  return best;
}

// Power-of-2 CSA step-graph bound matching deepseek41::StepGraphKey::make (1024..2^30).
constexpr int64_t csa_graph_bound(int64_t need) {
  int64_t bound = 1024;
  while (bound < need && bound < (int64_t{1} << 30)) bound *= 2;
  return bound;
}

struct SuffixProposal {
  std::vector<int32_t> tokens;
  std::vector<int> parents;   // empty = chain; non-empty = tree of 1 + tokens.size() (-1 at root, 0 <= p[j] < j)
  std::vector<float> scores;  // empirical per-node confidence in (0, 1], parallel to tokens
  int match_len = 0;          // matched suffix length in tokens (or series span, 1 for token recycling)
  float confidence = 0.0f;    // overall calibrated confidence score in [0, 1]
  bool from_series = false;   // produced by propose_series()
  bool from_cursor = false;   // hit O(1) sticky cursor
  bool from_global_corpus = false;  // hit cross-session GlobalRamCorpus REST / SuffixDecoding index
  bool from_recycling = false;      // produced or expanded via ACL 2025 Token Recycling

  bool is_tree() const { return !parents.empty(); }
};

struct RamCorpusConfig {
  // Host-RAM budget in bytes for the shared REST/SuffixDecoding corpus, 3-order hash tables,
  // and Token Recycling adjacency matrix. Default 256 MiB (lazy zero-paged via calloc so
  // untouched pages consume zero physical RSS); scalable up to 200 GiB on 1 TiB DDR4 hosts.
  size_t ram_budget_bytes = 256ull << 20;
  int32_t max_vocab = 262144;
  int short_order = 3;
  int mid_order = 5;
  int long_order = 8;
  bool enable_recycling = true;
};

struct RamCorpusStats {
  size_t budget_bytes = 0;
  size_t token_capacity = 0;
  uint64_t tokens_indexed = 0;
  uint64_t documents_indexed = 0;
  size_t table_buckets_short = 0;
  size_t table_buckets_mid = 0;
  size_t table_buckets_long = 0;
  size_t recycler_vocab = 0;
  uint64_t recycler_updates = 0;
  uint64_t corpus_hits = 0;
  uint64_t recycle_hits = 0;
};

// Cross-session host-RAM REST / SuffixDecoding corpus and ACL 2025 Token Recycling matrix.
// Readers are 100% lock-free (C++20 std::atomic_ref over calloc'd zero-paged buffers); writers
// serialize corpus appends and shard recycler updates across 256 token-bucket locks.
class GlobalRamCorpus {
 public:
  static constexpr int kWays = 8;
  static constexpr int kRecycleK = 8;
  static constexpr int kMaxMatch = 64;
  static constexpr int kMaxTreeNodes = 64;
  static constexpr size_t kMinBudgetBytes = 1ull << 20;
  static constexpr size_t kMaxBudgetBytes = 200ull << 30;
  static constexpr size_t kRecycleShards = 256;
  static constexpr int32_t kDocBoundary = -1;

  struct RawCand {
    int32_t tokens[kMaxMatch];
    int len = 0;
    int match_len = 0;
    bool from_global = true;
  };

  explicit GlobalRamCorpus(RamCorpusConfig cfg = {});
  ~GlobalRamCorpus() = default;
  GlobalRamCorpus(const GlobalRamCorpus &) = delete;
  GlobalRamCorpus &operator=(const GlobalRamCorpus &) = delete;

  static std::shared_ptr<GlobalRamCorpus> create(RamCorpusConfig cfg = {});
  static std::shared_ptr<GlobalRamCorpus> shared();
  static void set_default_config(RamCorpusConfig cfg);
  static RamCorpusConfig default_config();

  // Ingest a document/request token sequence into the shared ring buffer and 3-order indices.
  void ingest(std::span<const int32_t> tokens);

  // Logical O(1) reset of corpus visibility and recycler table (safe for large budgets).
  void clear();

  // ACL 2025 Token Recycling: update M[prev_token][0..7] with target argmax or top-k candidates.
  void observe_transition(int32_t prev_token, int32_t next_token);
  void observe_candidates(int32_t prev_token, std::span<const int32_t> top_candidates);

  // Lock-free read of up to min(max_k, kRecycleK) distinct recycled continuations for `token`.
  int read_recycled(int32_t token, int32_t *out, int max_k) const;

  // Lock-free REST / SuffixDecoding lookup returning the single longest-matched continuation chain.
  SuffixProposal query_rest_chain(std::span<const int32_t> tail, int max_drafts, int min_match = 3,
                                  int32_t vocab_limit = 0) const;

  // Lock-free REST / SuffixDecoding candidate tree (up to R <= 64 nodes, path depth <= max_depth).
  // Places the highest-confidence primary chain first so chain-only fallback stays optimal.
  SuffixProposal query_rest_tree(std::span<const int32_t> tail, int max_nodes, int max_depth,
                                 int min_match = 3, int32_t vocab_limit = 0,
                                 bool allow_recycle_fallback = true) const;

  // Lock-free Token Recycling candidate tree rooted at `root_token` (up to R <= 64 nodes).
  SuffixProposal query_recycle_tree(int32_t root_token, int max_nodes, int max_depth,
                                    int32_t vocab_limit = 0) const;

  // Gather distinct continuation candidates from the 3-order corpus tables into caller storage.
  int gather_matches(std::span<const int32_t> tail, int max_cont, int min_match, int32_t vocab_limit,
                     RawCand *out, int max_out) const;

  // Build a topological candidate tree (primary chain first) from pre-gathered suffix candidates.
  static SuffixProposal build_tree_from_cands(const RawCand *cands, int count, int max_nodes, int max_depth,
                                              float emp_rate, uint32_t obs);

  RamCorpusStats stats() const;
  const RamCorpusConfig &config() const { return cfg_; }

 private:
  template <typename T>
  struct ZeroBuf {
    T *ptr = nullptr;
    size_t count = 0;

    ZeroBuf() = default;
    ~ZeroBuf() { reset(); }
    ZeroBuf(const ZeroBuf &) = delete;
    ZeroBuf &operator=(const ZeroBuf &) = delete;
    ZeroBuf(ZeroBuf &&o) noexcept : ptr(o.ptr), count(o.count) {
      o.ptr = nullptr;
      o.count = 0;
    }
    ZeroBuf &operator=(ZeroBuf &&o) noexcept {
      if (this != &o) {
        reset();
        ptr = o.ptr;
        count = o.count;
        o.ptr = nullptr;
        o.count = 0;
      }
      return *this;
    }
    void alloc(size_t n);
    void reset() {
      if (ptr) std::free(ptr);
      ptr = nullptr;
      count = 0;
    }
  };

  struct TaggedTable {
    size_t mask = 0;
    size_t buckets = 0;
    ZeroBuf<uint64_t> slots;  // [buckets * kWays], 0 = empty, else (tag8 << 56) | (pos + 1)
    ZeroBuf<uint8_t> head;    // [buckets], writer-only FIFO slot index mod kWays

    void init(size_t num_buckets);
    void insert(uint64_t hash, uint64_t next_pos);
  };

  static uint64_t hash_ngram(const int32_t *p, int n);
  void ingest_chunk_locked(std::span<const int32_t> tokens);
  uint64_t valid_floor(uint64_t wp) const;

  RamCorpusConfig cfg_;
  size_t budget_bytes_ = 0;
  size_t token_cap_ = 0;
  size_t token_mask_ = 0;
  size_t guard_margin_ = 0;
  int short_n_ = 3;
  int mid_n_ = 5;
  int long_n_ = 8;

  ZeroBuf<int32_t> tokens_;
  TaggedTable tab_short_;
  TaggedTable tab_mid_;
  TaggedTable tab_long_;

  size_t recycler_vocab_ = 0;
  ZeroBuf<uint32_t> recycle_tbl_;  // [recycler_vocab_ * kRecycleK], 0 = empty, else token + 1
  mutable std::array<std::mutex, kRecycleShards> recycle_locks_;

  mutable std::mutex write_mu_;
  std::atomic<uint64_t> write_pos_{0};
  std::atomic<uint64_t> min_valid_pos_{0};
  std::atomic<uint64_t> docs_indexed_{0};
  std::atomic<uint64_t> recycler_updates_{0};
  mutable std::atomic<uint64_t> corpus_hits_{0};
  mutable std::atomic<uint64_t> recycle_hits_{0};
};

// Bounded per-verify-row prefetch output produced asynchronously while the GPU runs verify().
struct VerifyPrefetchNode {
  static constexpr int kMaxCands = 8;
  int row = -1;
  int cand_count = 0;
  std::array<GlobalRamCorpus::RawCand, kMaxCands> cands{};
  int recycle_count = 0;
  std::array<int32_t, GlobalRamCorpus::kRecycleK> recycled{};
};

struct VerifyPrefetchResult {
  static constexpr int kMaxRows = 32;  // covers B=1 beam8/beam16/beam32 verify shapes (R <= 32)
  uint64_t request_id = 0;
  uint64_t generation = 0;
  int64_t base_pos = 0;
  int rows = 0;
  int min_match = 3;
  int max_cont = 31;
  int32_t vocab_limit = 0;
  bool valid = false;
  std::array<VerifyPrefetchNode, kMaxRows> nodes{};
};

// Self-contained value snapshot submitted before GPU verify(): holds zero raw pointers to Req or SuffixDrafter.
struct VerifyPrefetchJob {
  static constexpr int kMaxRows = VerifyPrefetchResult::kMaxRows;
  uint64_t request_id = 0;
  uint64_t generation = 0;
  int64_t base_pos = 0;
  int tail_len = 0;
  std::array<int32_t, GlobalRamCorpus::kMaxMatch> tail{};
  int rows = 0;
  std::array<int32_t, kMaxRows> seg_tokens{};
  std::array<int8_t, kMaxRows> seg_parents{};
  int min_match = 3;
  int max_cont = 31;
  int32_t vocab_limit = 0;
  std::shared_ptr<const GlobalRamCorpus> corpus;
};

// Reusable single-worker asynchronous host prefetcher for GlobalRamCorpus lookups during GPU verify().
// Bounded O(1) memory (single pending slot + single completed result), lock-free corpus reads,
// immediate cancellation, and deterministic join on take()/cancel_and_wait()/destruction.
class SuffixPrefetcher {
 public:
  SuffixPrefetcher() = default;
  ~SuffixPrefetcher();
  SuffixPrefetcher(const SuffixPrefetcher &) = delete;
  SuffixPrefetcher &operator=(const SuffixPrefetcher &) = delete;

  // Non-blocking submit; lazily starts the background worker on first call. Returns generation > 0 (0 if empty).
  uint64_t submit(VerifyPrefetchJob job);

  // Deterministic join for `generation`: returns true and populates `out` if completed and uncancelled.
  bool take(uint64_t generation, VerifyPrefetchResult &out);

  // Non-blocking cancellation for `request_id` (0 cancels any active/pending job).
  void cancel(uint64_t request_id = 0);

  // Cancels matching work and blocks until no matching job is running or pending.
  void cancel_and_wait(uint64_t request_id = 0);

  uint64_t completed_jobs() const { return completed_jobs_.load(std::memory_order_relaxed); }
  uint64_t cancelled_jobs() const { return cancelled_jobs_.load(std::memory_order_relaxed); }

 private:
  void worker_loop();

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::thread worker_;
  bool started_ = false;
  bool stop_ = false;
  bool has_pending_ = false;
  bool worker_running_ = false;
  uint64_t next_gen_ = 0;
  uint64_t running_gen_ = 0;
  uint64_t running_req_id_ = 0;
  uint64_t completed_gen_ = 0;
  VerifyPrefetchJob pending_job_{};
  VerifyPrefetchResult result_{};
  std::atomic<uint64_t> cancel_gen_{0};
  std::atomic<uint64_t> completed_jobs_{0};
  std::atomic<uint64_t> cancelled_jobs_{0};
};

class SuffixDrafter {
 public:
  static constexpr int kWays = 8;
  static constexpr int kShortOrder = 3;
  static constexpr int kLongOrder = 8;
  static constexpr int kMaxMatch = 64;
  static constexpr int kMaxTreeNodes = GlobalRamCorpus::kMaxTreeNodes;
  static constexpr int kLaunchSkipMatch = 16;
  static constexpr int kDraftlessColdMatch = 12;
  static constexpr float kLaunchSkipRate = 0.90f;
  static constexpr int kBeamSkipMatch = 5;
  static constexpr int kBeamSkipMinDrafts = 8;
  static constexpr int kBeamFusionMaxNodes = 32;  // R <= 32 (root + up to 31 drafts, strictly inside kMaxTreeNodes = 64)
  static constexpr float kBeamSkipRate = 0.50f;
  static constexpr float kNeuralTailConf = 0.60f;
  static constexpr int kDefaultTailMatch = 6;
  static constexpr size_t kDefaultBuckets = 4096;  // power of 2: 4096 x 8 x 4B = 128 KiB per order

  struct BeamFusionResult {
    bool modified = false;
    int grafted_nodes = 0;
    int pruned_nodes = 0;
    int beam0_depth_before = 0;
    int beam0_depth_after = 0;
    int max_depth_after = 0;
    uint64_t graft_mask = 0;  // bit j set iff node j (1..R-1) came from suffix/REST/recycling
  };

  explicit SuffixDrafter(int min_order = kShortOrder, size_t buckets = kDefaultBuckets,
                         std::shared_ptr<GlobalRamCorpus> corpus = nullptr);

  void reset();
  void reserve(size_t tokens);

  void attach_corpus(std::shared_ptr<GlobalRamCorpus> corpus) { corpus_ = std::move(corpus); }
  const std::shared_ptr<GlobalRamCorpus> &corpus() const { return corpus_; }

  // Publish this request's indexed history into the attached cross-session GlobalRamCorpus.
  void publish_to_corpus() const;

  // O(1) incremental updates (amortized).
  void push(int32_t token);
  void push(const int32_t *tokens, size_t n);

  size_t size() const { return hist_.size(); }
  bool empty() const { return hist_.empty(); }
  int min_order() const { return short_n_; }
  const std::vector<int32_t> &history() const { return hist_; }

  // Longest matching earlier suffix (local SAM + cross-session GlobalRamCorpus + series fallback).
  // Updates the sticky cursor on a local suffix match.
  SuffixProposal propose(int max_drafts, int min_match = 0, int32_t vocab_limit = 0);

  // Candidate tree (up to R <= 64 nodes, path depth <= max_depth) merging local SAM matches,
  // cross-session GlobalRamCorpus REST / SuffixDecoding matches, and optional Token Recycling.
  SuffixProposal propose_tree(int max_nodes, int max_depth, int min_match = 0, int32_t vocab_limit = 0,
                              bool allow_recycle = true);

  // Instant zero-cost Token Recycling draft tree rooted at the last observed token.
  SuffixProposal propose_recycle(int max_nodes, int max_depth, int32_t vocab_limit = 0) const;

  // Hybrid neural-to-suffix tail extension: treats history ++ neural_drafts as a virtual sequence
  // (without mutating the index) and checks both local SAM and attached GlobalRamCorpus.
  SuffixProposal propose_after(std::span<const int32_t> neural_drafts, int max_extra,
                               int min_tail_match = kDefaultTailMatch, int32_t vocab_limit = 0) const;

  // Build a proposal from an asynchronous verify-time GlobalRamCorpus prefetch joined with the
  // newly emitted `bonus_token` after `accepted_row` (falls back to synchronous corpus query on miss).
  SuffixProposal propose_from_prefetch(const VerifyPrefetchResult &pref, int accepted_row, int32_t bonus_token,
                                       int max_nodes, int max_depth, int min_match = 0, int32_t vocab_limit = 0,
                                       bool build_tree = true);

  // Fuse GlobalRamCorpus + local SAM + Token Recycling continuations into a non-empty beam tree
  // (e.g. DSpark beam8/beam16/beam32 or 2-pass depth-10 tree) inside R <= max_nodes (<= 32),
  // preserving Beam-0 spine protection, top Beam-1 side-branch protection, and exact causal parent
  // invariants. Leaves `drafts` and `parents` bit-identical when no hit exists.
  BeamFusionResult fuse_beam_tree(std::vector<int32_t> &drafts, std::vector<int> &parents,
                                  const SuffixProposal &direct, int max_nodes = kBeamFusionMaxNodes,
                                  int max_depth = kBeamFusionMaxNodes - 1, int min_leaf_match = kBeamSkipMatch,
                                  int32_t vocab_limit = 0);

  uint64_t last_graft_mask() const { return last_graft_mask_; }
  int last_graft_count() const { return last_graft_count_; }
  void clear_graft_state() {
    last_graft_mask_ = 0;
    last_graft_count_ = 0;
  }

  // Periodic repetition and arithmetic / strided-counter extrapolation over the recent tail.
  SuffixProposal propose_series(int max_drafts, int32_t vocab_limit = 0) const;

  // Drafter launch-skip decision: true when a match is long enough (>= kLaunchSkipMatch)
  // and recent SAM verification rate meets kLaunchSkipRate (or cold-start high-confidence span).
  bool replaces_launch(int match_len) const;
  bool replaces_launch(const SuffixProposal &proposal) const;

  // Beam-tree launch-skip decision (P14-B): true on a high-confidence root suffix match
  // (match_len >= 5, empirical rate >= 0.50, primary depth >= 8) so DSpark can be skipped cleanly.
  bool replaces_beam_launch(const SuffixProposal &proposal) const;

  // Expected accepted draft tokens for a chain or candidate tree proposal.
  float expected_yield(int match_len, int prop_len) const;
  float expected_yield(const SuffixProposal &proposal) const;

  // Empirical match-length confidence score in [0, 1].
  static float match_confidence(int match_len, float emp_rate, uint32_t obs, bool from_global = false);

  // Record a verified SAM proposal outcome (accepted of proposed tokens) to update rate EMA.
  void observe(int proposed, int accepted);

  // Rolling per-token acceptance rate in [0, 1] and observation count.
  float rate() const { return rate_; }
  uint32_t observations() const { return obs_; }

  // Calibrated per-token confidence for a suffix tail token.
  float tail_confidence() const;

 private:
  struct Match {
    int32_t next_pos = -1;  // index in hist_ of first continuation token
    int match_len = 0;
  };

  struct Table {
    size_t mask = 0;
    std::vector<int32_t> slots;  // [buckets * kWays], -1 = empty
    std::vector<uint8_t> head;   // [buckets], next write slot mod kWays

    void init(size_t buckets);
    void clear();
    void insert(uint64_t hash, int32_t next_pos);
    const int32_t *bucket(uint64_t hash) const { return slots.data() + (hash & mask) * kWays; }
  };

  static uint64_t hash_ngram(const int32_t *p, int n);
  void index_at(size_t next_pos);
  Match find_best_suffix(const int32_t *tail_ptr, size_t tail_len, size_t virtual_len, int min_match) const;
  int gather_local_matches(const int32_t *tail_ptr, size_t tail_len, int max_cont, int min_match,
                           int32_t vocab_limit, GlobalRamCorpus::RawCand *out, int max_out) const;
  int32_t virtual_at(size_t idx, std::span<const int32_t> extra) const {
    return idx < hist_.size() ? hist_[idx] : extra[idx - hist_.size()];
  }

  int short_n_ = kShortOrder;
  size_t buckets_ = kDefaultBuckets;
  std::vector<int32_t> hist_;
  Table tab_short_;
  Table tab_long_;
  std::shared_ptr<GlobalRamCorpus> corpus_;
  int32_t cursor_next_ = -1;
  int cursor_len_ = 0;
  float rate_ = 0.88f;  // unbiased initial prior; updated from actual SAM verifications
  uint32_t obs_ = 0;
  uint64_t last_graft_mask_ = 0;
  int last_graft_count_ = 0;
};

}  // namespace xenithium::core
