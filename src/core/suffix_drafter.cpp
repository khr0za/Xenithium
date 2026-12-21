#include "xenithium/core/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

namespace xenithium::core {

namespace {

size_t round_pow2_up(size_t v, size_t lo, size_t hi) {
  size_t p = lo;
  while (p < v && p < hi) p <<= 1;
  return p;
}

size_t round_pow2_down(size_t v, size_t lo) {
  if (v <= lo) return lo;
  size_t p = lo;
  while ((p << 1) <= v && (p << 1) > p) p <<= 1;
  return p;
}

inline uint64_t mix64(uint64_t h, int32_t tok) {
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xbf58476d1ce4e5b9ull;
}

inline uint64_t hash_tokens(const int32_t *p, int n) {
  uint64_t h = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(n);
  for (int i = 0; i < n; ++i) h = mix64(h, p[i]);
  return h ^ (h >> 31);
}

constexpr uint64_t kPosMask = 0x00ffffffffffffffull;

float match_len_prior(int match_len) {
  if (match_len >= 24) return 0.97f;
  if (match_len >= 16) return 0.96f;
  if (match_len >= 10) return 0.92f;
  if (match_len >= 8) return 0.90f;
  if (match_len >= 5) return 0.80f;
  if (match_len >= 3) return 0.55f;
  if (match_len == 2) return 0.40f;
  return 0.35f;
}

std::mutex &default_cfg_mu() {
  static std::mutex mu;
  return mu;
}

RamCorpusConfig &default_cfg_storage() {
  static RamCorpusConfig cfg{};
  return cfg;
}

}  // namespace

// =====================================================================================================================
// GlobalRamCorpus: Lock-Free Cross-Session REST / SuffixDecoding Corpus + ACL 2025 Token Recycling Matrix
// =====================================================================================================================

template <typename T>
void GlobalRamCorpus::ZeroBuf<T>::alloc(size_t n) {
  reset();
  if (n == 0) return;
  // calloc maps anonymous zero pages lazily on Linux so multi-GiB budgets incur zero startup fault storm.
  ptr = static_cast<T *>(std::calloc(n, sizeof(T)));
  if (!ptr) throw std::bad_alloc();
  count = n;
}

void GlobalRamCorpus::TaggedTable::init(size_t num_buckets) {
  buckets = round_pow2_down(num_buckets, 64);
  mask = buckets - 1;
  slots.alloc(buckets * kWays);
  head.alloc(buckets);
}

void GlobalRamCorpus::TaggedTable::insert(uint64_t hash, uint64_t next_pos) {
  if (buckets == 0) return;
  const size_t b = static_cast<size_t>(hash & mask);
  uint8_t &w = head.ptr[b];
  const uint64_t tag = (hash >> 56) & 0xffull;
  const uint64_t packed = (tag << 56) | ((next_pos + 1ull) & kPosMask);
  std::atomic_ref<uint64_t>(slots.ptr[b * kWays + w]).store(packed, std::memory_order_release);
  w = static_cast<uint8_t>((w + 1u) & static_cast<uint8_t>(kWays - 1));
}

uint64_t GlobalRamCorpus::hash_ngram(const int32_t *p, int n) { return hash_tokens(p, n); }

GlobalRamCorpus::GlobalRamCorpus(RamCorpusConfig cfg) : cfg_(cfg) {
  cfg_.ram_budget_bytes = std::clamp(cfg_.ram_budget_bytes, kMinBudgetBytes, kMaxBudgetBytes);
  short_n_ = std::clamp(cfg_.short_order, 2, 4);
  mid_n_ = std::clamp(cfg_.mid_order, short_n_ + 1, 6);
  long_n_ = std::clamp(cfg_.long_order, mid_n_ + 1, 12);
  budget_bytes_ = cfg_.ram_budget_bytes;

  // 1. Allocate flat ACL 2025 Token Recycling matrix [recycler_vocab_][kRecycleK = 8].
  size_t recycler_bytes = 0;
  if (cfg_.enable_recycling && cfg_.max_vocab > 0) {
    const size_t want_vocab = static_cast<size_t>(cfg_.max_vocab);
    const size_t max_rec_bytes = budget_bytes_ / 4;
    const size_t bytes_per_row = static_cast<size_t>(kRecycleK) * sizeof(uint32_t);
    recycler_vocab_ = std::min(want_vocab, max_rec_bytes / bytes_per_row);
    if (recycler_vocab_ > 0) {
      recycle_tbl_.alloc(recycler_vocab_ * kRecycleK);
      recycler_bytes = recycler_vocab_ * bytes_per_row;
    }
  }

  const size_t rem_bytes = budget_bytes_ > recycler_bytes ? (budget_bytes_ - recycler_bytes) : (kMinBudgetBytes / 2);

  // 2. Allocate flat power-of-2 token ring (~30% of remaining budget).
  const size_t ring_bytes = std::max<size_t>(16384, (rem_bytes * 30) / 100);
  token_cap_ = round_pow2_down(ring_bytes / sizeof(int32_t), 4096);
  token_mask_ = token_cap_ - 1;
  guard_margin_ = std::min<size_t>(1024, token_cap_ / 8);
  tokens_.alloc(token_cap_);

  // 3. Allocate 3-order 8-way cache-line hash tables (~70% of remaining budget: 2x long, 1x mid, 1x short).
  const size_t tab_bytes = rem_bytes > token_cap_ * sizeof(int32_t) ? (rem_bytes - token_cap_ * sizeof(int32_t)) : (256ull << 10);
  const size_t bytes_per_bucket = static_cast<size_t>(kWays) * sizeof(uint64_t) + sizeof(uint8_t);
  const size_t unit_buckets = round_pow2_down(tab_bytes / (4 * bytes_per_bucket), 64);
  tab_short_.init(unit_buckets);
  tab_mid_.init(unit_buckets);
  tab_long_.init(unit_buckets * 2);
}

std::shared_ptr<GlobalRamCorpus> GlobalRamCorpus::create(RamCorpusConfig cfg) {
  return std::make_shared<GlobalRamCorpus>(cfg);
}

void GlobalRamCorpus::set_default_config(RamCorpusConfig cfg) {
  std::lock_guard<std::mutex> lk(default_cfg_mu());
  default_cfg_storage() = cfg;
}

RamCorpusConfig GlobalRamCorpus::default_config() {
  std::lock_guard<std::mutex> lk(default_cfg_mu());
  return default_cfg_storage();
}

std::shared_ptr<GlobalRamCorpus> GlobalRamCorpus::shared() {
  static std::shared_ptr<GlobalRamCorpus> inst = create(default_config());
  return inst;
}

uint64_t GlobalRamCorpus::valid_floor(uint64_t wp) const {
  const uint64_t fl = min_valid_pos_.load(std::memory_order_acquire);
  const uint64_t span = static_cast<uint64_t>(token_cap_ - guard_margin_);
  const uint64_t ring_lo = wp > span ? (wp - span) : 0ull;
  return std::max(fl, ring_lo);
}

void GlobalRamCorpus::clear() {
  std::lock_guard<std::mutex> lk(write_mu_);
  // O(1) logical invalidation of all pre-existing corpus positions (no multi-GiB memset).
  const uint64_t wp = write_pos_.load(std::memory_order_relaxed);
  min_valid_pos_.store(wp, std::memory_order_release);
  docs_indexed_.store(0, std::memory_order_relaxed);
  corpus_hits_.store(0, std::memory_order_relaxed);
  recycle_hits_.store(0, std::memory_order_relaxed);
  if (recycler_vocab_ > 0 && recycle_tbl_.ptr) {
    for (auto &m : recycle_locks_) m.lock();
    std::memset(recycle_tbl_.ptr, 0, recycler_vocab_ * kRecycleK * sizeof(uint32_t));
    recycler_updates_.store(0, std::memory_order_relaxed);
    for (auto &m : recycle_locks_) m.unlock();
  }
}

void GlobalRamCorpus::ingest_chunk_locked(std::span<const int32_t> tokens) {
  if (tokens.empty()) return;
  const uint64_t wp = write_pos_.load(std::memory_order_relaxed);
  const uint64_t total = 1ull + static_cast<uint64_t>(tokens.size());
  const uint64_t new_wp = wp + total;
  const uint64_t usable = static_cast<uint64_t>(token_cap_ - guard_margin_);
  if (new_wp > usable) {
    const uint64_t next_floor = std::max(min_valid_pos_.load(std::memory_order_relaxed), new_wp - usable);
    min_valid_pos_.store(next_floor, std::memory_order_release);
  }

  // Write boundary sentinel followed by document tokens before publishing write_pos_.
  std::atomic_ref<int32_t>(tokens_.ptr[static_cast<size_t>(wp & token_mask_)]).store(kDocBoundary, std::memory_order_relaxed);
  const uint64_t base = wp + 1ull;
  for (size_t i = 0; i < tokens.size(); ++i) {
    std::atomic_ref<int32_t>(tokens_.ptr[static_cast<size_t>((base + i) & token_mask_)])
        .store(tokens[i], std::memory_order_relaxed);
  }
  write_pos_.store(new_wp, std::memory_order_release);

  // Index 3-gram, 5-gram, and 8-gram spans ending at (i - 1) whose continuation starts at base + i.
  const size_t n = tokens.size();
  for (size_t i = static_cast<size_t>(short_n_); i < n; ++i) {
    const uint64_t next_pos = base + static_cast<uint64_t>(i);
    tab_short_.insert(hash_ngram(tokens.data() + i - static_cast<size_t>(short_n_), short_n_), next_pos);
    if (i >= static_cast<size_t>(mid_n_))
      tab_mid_.insert(hash_ngram(tokens.data() + i - static_cast<size_t>(mid_n_), mid_n_), next_pos);
    if (i >= static_cast<size_t>(long_n_))
      tab_long_.insert(hash_ngram(tokens.data() + i - static_cast<size_t>(long_n_), long_n_), next_pos);
  }
}

void GlobalRamCorpus::ingest(std::span<const int32_t> tokens) {
  if (tokens.size() <= static_cast<size_t>(short_n_)) return;
  const size_t max_chunk = std::max<size_t>(1024, token_cap_ / 4);
  std::lock_guard<std::mutex> lk(write_mu_);
  size_t off = 0;
  while (off < tokens.size()) {
    const size_t len = std::min(max_chunk, tokens.size() - off);
    ingest_chunk_locked(tokens.subspan(off, len));
    if (off + len >= tokens.size()) break;
    // Keep kMaxMatch token overlap between chunks so long suffixes across chunk borders stay matchable.
    off += len - std::min<size_t>(len / 2, static_cast<size_t>(kMaxMatch));
  }
  docs_indexed_.fetch_add(1, std::memory_order_relaxed);
}

void GlobalRamCorpus::observe_transition(int32_t prev_token, int32_t next_token) {
  if (next_token < 0) return;
  const int32_t one[1] = {next_token};
  observe_candidates(prev_token, std::span<const int32_t>(one, 1));
}

void GlobalRamCorpus::observe_candidates(int32_t prev_token, std::span<const int32_t> top_candidates) {
  if (recycler_vocab_ == 0 || !recycle_tbl_.ptr || prev_token < 0 ||
      static_cast<size_t>(prev_token) >= recycler_vocab_ || top_candidates.empty())
    return;
  std::lock_guard<std::mutex> lk(recycle_locks_[static_cast<size_t>(prev_token) & (kRecycleShards - 1)]);
  uint32_t *row = recycle_tbl_.ptr + static_cast<size_t>(prev_token) * kRecycleK;

  int32_t old_ids[kRecycleK];
  int old_n = 0;
  for (int j = 0; j < kRecycleK; ++j) {
    const uint32_t raw = std::atomic_ref<uint32_t>(row[j]).load(std::memory_order_relaxed);
    if (raw != 0u) old_ids[old_n++] = static_cast<int32_t>(raw - 1u);
  }

  int32_t next_ids[kRecycleK];
  int next_n = 0;
  auto push_unique = [&](int32_t id) {
    if (id < 0 || next_n >= kRecycleK) return;
    for (int i = 0; i < next_n; ++i)
      if (next_ids[i] == id) return;
    next_ids[next_n++] = id;
  };
  for (int32_t c : top_candidates) {
    push_unique(c);
    if (next_n >= kRecycleK) break;
  }
  for (int i = 0; i < old_n && next_n < kRecycleK; ++i) push_unique(old_ids[i]);

  for (int j = 0; j < kRecycleK; ++j) {
    const uint32_t enc = j < next_n ? (static_cast<uint32_t>(next_ids[j]) + 1u) : 0u;
    std::atomic_ref<uint32_t>(row[j]).store(enc, std::memory_order_relaxed);
  }
  recycler_updates_.fetch_add(1, std::memory_order_relaxed);
}

int GlobalRamCorpus::read_recycled(int32_t token, int32_t *out, int max_k) const {
  if (!out || max_k <= 0 || recycler_vocab_ == 0 || !recycle_tbl_.ptr || token < 0 ||
      static_cast<size_t>(token) >= recycler_vocab_)
    return 0;
  uint32_t *row = recycle_tbl_.ptr + static_cast<size_t>(token) * kRecycleK;
  const int lim = std::min(max_k, kRecycleK);
  int n = 0;
  for (int j = 0; j < kRecycleK && n < lim; ++j) {
    const uint32_t raw = std::atomic_ref<uint32_t>(row[j]).load(std::memory_order_relaxed);
    if (raw == 0u) continue;
    const int32_t id = static_cast<int32_t>(raw - 1u);
    bool dup = false;
    for (int i = 0; i < n; ++i)
      if (out[i] == id) {
        dup = true;
        break;
      }
    if (!dup) out[n++] = id;
  }
  return n;
}

int GlobalRamCorpus::gather_matches(std::span<const int32_t> tail, int max_cont, int min_match, int32_t vocab_limit,
                                    RawCand *out, int max_out) const {
  if (!out || max_out <= 0 || max_cont <= 0 || tail.empty()) return 0;
  const int req = std::max(short_n_, min_match);
  if (tail.size() < static_cast<size_t>(req)) return 0;

  const uint64_t wp = write_pos_.load(std::memory_order_acquire);
  const uint64_t vfloor = valid_floor(wp);
  if (wp <= vfloor + static_cast<uint64_t>(req)) return 0;

  const int cont_lim = std::min(max_cont, kMaxMatch);
  uint64_t seen_pos[64];
  int seen_n = 0;
  int count = 0;

  auto ring_at = [&](uint64_t p) -> int32_t {
    return std::atomic_ref<int32_t>(tokens_.ptr[static_cast<size_t>(p & token_mask_)]).load(std::memory_order_relaxed);
  };

  auto probe_table = [&](const TaggedTable &tab, int order) {
    if (tab.buckets == 0 || tail.size() < static_cast<size_t>(order) || count >= max_out) return;
    const uint64_t h = hash_ngram(tail.data() + tail.size() - static_cast<size_t>(order), order);
    const uint64_t tag = (h >> 56) & 0xffull;
    const size_t base = static_cast<size_t>(h & tab.mask) * kWays;
    for (int w = 0; w < kWays && count < max_out; ++w) {
      const uint64_t raw = std::atomic_ref<uint64_t>(tab.slots.ptr[base + static_cast<size_t>(w)]).load(std::memory_order_acquire);
      if (raw == 0ull || ((raw >> 56) & 0xffull) != tag) continue;
      const uint64_t pos = (raw & kPosMask) - 1ull;
      if (pos < vfloor + static_cast<uint64_t>(req) || pos >= wp) continue;

      bool dup_pos = false;
      for (int s = 0; s < seen_n; ++s)
        if (seen_pos[s] == pos) {
          dup_pos = true;
          break;
        }
      if (dup_pos) continue;

      // Fast reject on last query token before backwards extension.
      if (ring_at(pos - 1ull) != tail.back()) continue;
      const uint64_t max_back = std::min<uint64_t>({static_cast<uint64_t>(kMaxMatch), tail.size(), pos - vfloor});
      if (max_back < static_cast<uint64_t>(req)) continue;

      int m = 1;
      while (static_cast<uint64_t>(m) < max_back) {
        const int32_t prev = ring_at(pos - 1ull - static_cast<uint64_t>(m));
        if (prev < 0 || prev != tail[tail.size() - 1u - static_cast<size_t>(m)]) break;
        ++m;
      }
      if (m < req) continue;

      RawCand cand;
      cand.match_len = m;
      cand.from_global = true;
      const uint64_t avail = std::min<uint64_t>(static_cast<uint64_t>(cont_lim), wp - pos);
      int clen = 0;
      for (uint64_t k = 0; k < avail; ++k) {
        const int32_t tok = ring_at(pos + k);
        if (tok < 0 || (vocab_limit > 0 && tok >= vocab_limit)) break;
        cand.tokens[clen++] = tok;
      }
      if (clen == 0) continue;

      // Seqlock-style ring-wrap validation: ensure the read window was not overwritten concurrently.
      const uint64_t wp2 = write_pos_.load(std::memory_order_acquire);
      if (pos < valid_floor(wp2) + static_cast<uint64_t>(m)) continue;

      cand.len = clen;
      if (seen_n < 64) seen_pos[seen_n++] = pos;
      out[count++] = cand;
    }
  };

  if (tail.size() >= static_cast<size_t>(long_n_)) probe_table(tab_long_, long_n_);
  if (req < long_n_ && tail.size() >= static_cast<size_t>(mid_n_) && count < max_out) probe_table(tab_mid_, mid_n_);
  if (req < mid_n_ && count < max_out) probe_table(tab_short_, short_n_);

  // Sort longest match first (ties keep higher-order / recency discovery order).
  std::stable_sort(out, out + count, [](const RawCand &a, const RawCand &b) { return a.match_len > b.match_len; });
  return count;
}

SuffixProposal GlobalRamCorpus::query_rest_chain(std::span<const int32_t> tail, int max_drafts, int min_match,
                                                 int32_t vocab_limit) const {
  SuffixProposal out;
  if (max_drafts <= 0 || tail.empty()) return out;
  RawCand cands[16];
  const int n = gather_matches(tail, std::min(max_drafts, kMaxMatch), min_match, vocab_limit, cands, 16);
  if (n <= 0) return out;
  const RawCand &best = cands[0];
  const int take = std::min(best.len, max_drafts);
  out.tokens.assign(best.tokens, best.tokens + take);
  out.match_len = best.match_len;
  out.from_global_corpus = true;
  out.confidence = SuffixDrafter::match_confidence(best.match_len, 0.88f, 0, true);
  out.scores.resize(static_cast<size_t>(take));
  float run = 1.0f;
  for (int i = 0; i < take; ++i) {
    run *= out.confidence;
    out.scores[static_cast<size_t>(i)] = run;
  }
  corpus_hits_.fetch_add(1, std::memory_order_relaxed);
  return out;
}

SuffixProposal GlobalRamCorpus::build_tree_from_cands(const RawCand *cands, int count, int max_nodes, int max_depth,
                                                      float emp_rate, uint32_t obs) {
  SuffixProposal out;
  if (!cands || count <= 0 || max_nodes <= 0 || max_depth <= 0) return out;
  const int node_cap = std::min(max_nodes, kMaxTreeNodes - 1);
  const int depth_cap = std::min(max_depth, kMaxMatch);

  struct TrieNode {
    int32_t token = -1;
    int parent = -1;
    int depth = 0;
    int max_match = 0;
    bool from_global = false;
    float weight = 0.0f;
    float prob = 0.0f;
    int first_child = -1;
    int next_sibling = -1;
    int out_idx = -1;  // 0 for virtual root, 1..M for selected draft nodes
  };

  std::vector<TrieNode> trie;
  trie.reserve(static_cast<size_t>(std::min(count * 12, 512)) + 1);
  trie.push_back(TrieNode{});
  trie[0].prob = 1.0f;
  trie[0].out_idx = 0;

  int best_match = 0;
  bool any_local = false;
  for (int c = 0; c < count; ++c) {
    const RawCand &rc = cands[c];
    if (rc.len <= 0 || rc.match_len <= 0) continue;
    best_match = std::max(best_match, rc.match_len);
    if (!rc.from_global) any_local = true;
    const float w = static_cast<float>(rc.match_len * rc.match_len) * (rc.from_global ? 1.0f : 1.25f);
    int cur = 0;
    const int lim = std::min(rc.len, depth_cap);
    for (int d = 0; d < lim; ++d) {
      const int32_t tok = rc.tokens[d];
      int ch = trie[static_cast<size_t>(cur)].first_child;
      while (ch >= 0 && trie[static_cast<size_t>(ch)].token != tok) ch = trie[static_cast<size_t>(ch)].next_sibling;
      if (ch < 0) {
        ch = static_cast<int>(trie.size());
        TrieNode node;
        node.token = tok;
        node.parent = cur;
        node.depth = d + 1;
        node.max_match = rc.match_len;
        node.from_global = rc.from_global;
        node.weight = w;
        node.next_sibling = trie[static_cast<size_t>(cur)].first_child;
        trie[static_cast<size_t>(cur)].first_child = ch;
        trie.push_back(node);
      } else {
        auto &nd = trie[static_cast<size_t>(ch)];
        nd.weight += w;
        nd.max_match = std::max(nd.max_match, rc.match_len);
        if (!rc.from_global) nd.from_global = false;
      }
      cur = ch;
    }
  }
  if (trie.size() <= 1) return out;

  // Compute top-down conditional continuation probabilities across the trie (nodes are already in BFS/insert parent<child order).
  for (size_t u = 0; u < trie.size(); ++u) {
    float total_w = 0.0f;
    for (int ch = trie[u].first_child; ch >= 0; ch = trie[static_cast<size_t>(ch)].next_sibling)
      total_w += trie[static_cast<size_t>(ch)].weight;
    if (total_w <= 0.0f) continue;
    for (int ch = trie[u].first_child; ch >= 0; ch = trie[static_cast<size_t>(ch)].next_sibling) {
      auto &nd = trie[static_cast<size_t>(ch)];
      const float base_p = SuffixDrafter::match_confidence(nd.max_match, emp_rate, obs, nd.from_global);
      const float frac = nd.weight / total_w;
      const float p_edge = std::clamp(base_p * frac, 0.05f, 0.98f);
      nd.prob = trie[u].prob * p_edge;
    }
  }

  out.parents.reserve(static_cast<size_t>(node_cap) + 1);
  out.tokens.reserve(static_cast<size_t>(node_cap));
  out.scores.reserve(static_cast<size_t>(node_cap));
  out.parents.push_back(-1);  // root

  std::vector<int> frontier;
  frontier.reserve(64);
  auto enqueue_unselected_children = [&](int u) {
    for (int ch = trie[static_cast<size_t>(u)].first_child; ch >= 0; ch = trie[static_cast<size_t>(ch)].next_sibling) {
      if (trie[static_cast<size_t>(ch)].out_idx < 0 && trie[static_cast<size_t>(ch)].depth <= depth_cap)
        frontier.push_back(ch);
    }
  };

  // Phase 1: Select highest-confidence primary root-to-leaf path FIRST (parents[j] = j - 1),
  // guaranteeing optimal single-chain behavior whenever chain-only verification runs.
  {
    int cur = 0;
    while (static_cast<int>(out.tokens.size()) < node_cap) {
      int best_ch = -1;
      float best_p = 0.0f;
      for (int ch = trie[static_cast<size_t>(cur)].first_child; ch >= 0; ch = trie[static_cast<size_t>(ch)].next_sibling) {
        const auto &nd = trie[static_cast<size_t>(ch)];
        if (nd.depth <= depth_cap && nd.prob > best_p) {
          best_p = nd.prob;
          best_ch = ch;
        }
      }
      if (best_ch < 0 || (cur != 0 && best_p < 0.04f)) break;
      const int idx = static_cast<int>(out.tokens.size()) + 1;
      auto &nd = trie[static_cast<size_t>(best_ch)];
      nd.out_idx = idx;
      out.parents.push_back(trie[static_cast<size_t>(cur)].out_idx);
      out.tokens.push_back(nd.token);
      out.scores.push_back(nd.prob);
      enqueue_unselected_children(cur);
      cur = best_ch;
    }
    enqueue_unselected_children(cur);
  }

  // Phase 2: Best-first expansion of highest-probability alternative branches up to node_cap.
  while (static_cast<int>(out.tokens.size()) < node_cap && !frontier.empty()) {
    size_t best_fi = 0;
    float best_p = -1.0f;
    for (size_t fi = 0; fi < frontier.size(); ++fi) {
      const int u = frontier[fi];
      if (trie[static_cast<size_t>(u)].out_idx >= 0) continue;
      if (trie[static_cast<size_t>(u)].prob > best_p) {
        best_p = trie[static_cast<size_t>(u)].prob;
        best_fi = fi;
      }
    }
    const int pick = frontier[best_fi];
    frontier[best_fi] = frontier.back();
    frontier.pop_back();
    if (trie[static_cast<size_t>(pick)].out_idx >= 0 || best_p < 0.05f) continue;

    auto &nd = trie[static_cast<size_t>(pick)];
    const int p_out = trie[static_cast<size_t>(nd.parent)].out_idx;
    if (p_out < 0) continue;
    const int idx = static_cast<int>(out.tokens.size()) + 1;
    nd.out_idx = idx;
    out.parents.push_back(p_out);
    out.tokens.push_back(nd.token);
    out.scores.push_back(nd.prob);
    enqueue_unselected_children(pick);
  }

  // Simplify pure chains back to empty parents so downstream skips unnecessary tree masks.
  bool pure_chain = true;
  for (size_t j = 1; j < out.parents.size(); ++j)
    if (out.parents[j] != static_cast<int>(j) - 1) {
      pure_chain = false;
      break;
    }
  if (pure_chain) out.parents.clear();

  out.match_len = best_match;
  out.from_global_corpus = !any_local;
  out.confidence = out.scores.empty() ? 0.0f : out.scores[0];
  return out;
}

SuffixProposal GlobalRamCorpus::query_recycle_tree(int32_t root_token, int max_nodes, int max_depth,
                                                   int32_t vocab_limit) const {
  SuffixProposal out;
  if (max_nodes <= 0 || max_depth <= 0 || root_token < 0 || recycler_vocab_ == 0 || !recycle_tbl_.ptr) return out;
  const int node_cap = std::min(max_nodes, kMaxTreeNodes - 1);
  const int depth_cap = std::min(max_depth, kMaxMatch);
  static constexpr float kRankProb[kRecycleK] = {0.54f, 0.30f, 0.20f, 0.14f, 0.10f, 0.08f, 0.06f, 0.05f};

  auto valid_tok = [&](int32_t t) { return t >= 0 && (vocab_limit <= 0 || t < vocab_limit); };

  struct NodeInfo {
    int32_t token = -1;
    int depth = 0;
    float prob = 1.0f;
  };
  std::vector<NodeInfo> nodes;
  nodes.reserve(static_cast<size_t>(node_cap) + 1);
  nodes.push_back({root_token, 0, 1.0f});

  out.parents.reserve(static_cast<size_t>(node_cap) + 1);
  out.tokens.reserve(static_cast<size_t>(node_cap));
  out.scores.reserve(static_cast<size_t>(node_cap));
  out.parents.push_back(-1);

  struct Front {
    int parent_idx = 0;
    int32_t token = -1;
    int depth = 0;
    float prob = 0.0f;
  };
  std::vector<Front> frontier;
  frontier.reserve(64);

  auto has_child = [&](int parent_idx, int32_t tok) {
    for (size_t i = 1; i < out.parents.size(); ++i)
      if (out.parents[i] == parent_idx && out.tokens[i - 1] == tok) return true;
    return false;
  };

  auto push_children = [&](int u_idx, int max_branch) {
    const NodeInfo &u = nodes[static_cast<size_t>(u_idx)];
    if (u.depth >= depth_cap) return;
    int32_t cands[kRecycleK];
    const int n = read_recycled(u.token, cands, std::min(max_branch, kRecycleK));
    for (int r = 0; r < n; ++r) {
      if (!valid_tok(cands[r]) || has_child(u_idx, cands[r])) continue;
      const float p = u.prob * kRankProb[r];
      if (p >= 0.03f) frontier.push_back({u_idx, cands[r], u.depth + 1, p});
    }
  };

  // Phase 1: Primary rank-0 recycled spine first (parents[j] = j - 1) for chain-mode compatibility.
  {
    const int spine_lim = std::min({node_cap, depth_cap, 6});
    int cur = 0;
    while (static_cast<int>(out.tokens.size()) < spine_lim) {
      int32_t cands[kRecycleK];
      const int n = read_recycled(nodes[static_cast<size_t>(cur)].token, cands, 4);
      int pick_r = -1;
      for (int r = 0; r < n; ++r) {
        if (!valid_tok(cands[r])) continue;
        // Prefer non-trivial transitions over immediate 1-token self-loops when a runner-up exists.
        if (cands[r] == nodes[static_cast<size_t>(cur)].token && pick_r < 0 && r + 1 < n && valid_tok(cands[r + 1]))
          continue;
        pick_r = r;
        break;
      }
      if (pick_r < 0 && n > 0 && valid_tok(cands[0])) pick_r = 0;
      if (pick_r < 0) break;
      const float p = nodes[static_cast<size_t>(cur)].prob * kRankProb[pick_r];
      if (cur != 0 && p < 0.04f) break;

      const int idx = static_cast<int>(nodes.size());
      nodes.push_back({cands[pick_r], nodes[static_cast<size_t>(cur)].depth + 1, p});
      out.parents.push_back(cur);
      out.tokens.push_back(cands[pick_r]);
      out.scores.push_back(p);
      push_children(cur, cur == 0 ? 4 : 2);
      cur = idx;
    }
    if (cur > 0) push_children(cur, 2);
  }
  if (out.tokens.empty()) {
    out.parents.clear();
    return out;
  }

  // Phase 2: Best-first BFS expansion from recycled adjacency rows up to node_cap.
  while (static_cast<int>(out.tokens.size()) < node_cap && !frontier.empty()) {
    size_t best_i = 0;
    for (size_t i = 1; i < frontier.size(); ++i)
      if (frontier[i].prob > frontier[best_i].prob) best_i = i;
    const Front f = frontier[best_i];
    frontier[best_i] = frontier.back();
    frontier.pop_back();
    if (f.depth > depth_cap || has_child(f.parent_idx, f.token)) continue;
    const int idx = static_cast<int>(nodes.size());
    nodes.push_back({f.token, f.depth, f.prob});
    out.parents.push_back(f.parent_idx);
    out.tokens.push_back(f.token);
    out.scores.push_back(f.prob);
    push_children(idx, f.depth <= 1 ? 3 : 2);
  }

  bool pure_chain = true;
  for (size_t j = 1; j < out.parents.size(); ++j)
    if (out.parents[j] != static_cast<int>(j) - 1) {
      pure_chain = false;
      break;
    }
  if (pure_chain) out.parents.clear();

  out.match_len = 1;
  out.from_recycling = true;
  out.confidence = out.scores[0];
  recycle_hits_.fetch_add(1, std::memory_order_relaxed);
  return out;
}

SuffixProposal GlobalRamCorpus::query_rest_tree(std::span<const int32_t> tail, int max_nodes, int max_depth,
                                                int min_match, int32_t vocab_limit,
                                                bool allow_recycle_fallback) const {
  if (max_nodes <= 0 || max_depth <= 0 || tail.empty()) return {};
  RawCand cands[32];
  const int n = gather_matches(tail, std::min(max_depth, kMaxMatch), min_match, vocab_limit, cands, 32);
  if (n > 0) {
    SuffixProposal tree = build_tree_from_cands(cands, n, max_nodes, max_depth, 0.88f, 0);
    if (!tree.tokens.empty()) {
      corpus_hits_.fetch_add(1, std::memory_order_relaxed);
      return tree;
    }
  }
  if (allow_recycle_fallback) return query_recycle_tree(tail.back(), max_nodes, max_depth, vocab_limit);
  return {};
}

RamCorpusStats GlobalRamCorpus::stats() const {
  RamCorpusStats s;
  s.budget_bytes = budget_bytes_;
  s.token_capacity = token_cap_;
  const uint64_t wp = write_pos_.load(std::memory_order_acquire);
  const uint64_t fl = min_valid_pos_.load(std::memory_order_acquire);
  s.tokens_indexed = wp > fl ? (wp - fl) : 0ull;
  s.documents_indexed = docs_indexed_.load(std::memory_order_relaxed);
  s.table_buckets_short = tab_short_.buckets;
  s.table_buckets_mid = tab_mid_.buckets;
  s.table_buckets_long = tab_long_.buckets;
  s.recycler_vocab = recycler_vocab_;
  s.recycler_updates = recycler_updates_.load(std::memory_order_relaxed);
  s.corpus_hits = corpus_hits_.load(std::memory_order_relaxed);
  s.recycle_hits = recycle_hits_.load(std::memory_order_relaxed);
  return s;
}

// =====================================================================================================================
// SuffixDrafter: Per-Request Dual-Order SAM + Attached Cross-Session GlobalRamCorpus
// =====================================================================================================================

void SuffixDrafter::Table::init(size_t buckets) {
  const size_t n = round_pow2_up(buckets, 64, size_t{1} << 20);
  mask = n - 1;
  slots.assign(n * kWays, -1);
  head.assign(n, 0);
}

void SuffixDrafter::Table::clear() {
  std::fill(slots.begin(), slots.end(), -1);
  std::fill(head.begin(), head.end(), 0);
}

void SuffixDrafter::Table::insert(uint64_t hash, int32_t next_pos) {
  const size_t b = static_cast<size_t>(hash & mask);
  uint8_t &w = head[b];
  slots[b * kWays + w] = next_pos;
  w = static_cast<uint8_t>((w + 1) & (kWays - 1));
}

SuffixDrafter::SuffixDrafter(int min_order, size_t buckets, std::shared_ptr<GlobalRamCorpus> corpus)
    : short_n_(std::clamp(min_order, 2, kShortOrder)),
      buckets_(round_pow2_up(buckets, 64, size_t{1} << 20)),
      corpus_(std::move(corpus)) {
  tab_short_.init(buckets_);
  tab_long_.init(buckets_);
}

void SuffixDrafter::reset() {
  hist_.clear();
  tab_short_.clear();
  tab_long_.clear();
  cursor_next_ = -1;
  cursor_len_ = 0;
  rate_ = 0.88f;
  obs_ = 0;
}

void SuffixDrafter::reserve(size_t tokens) { hist_.reserve(tokens); }

void SuffixDrafter::publish_to_corpus() const {
  if (corpus_ && hist_.size() > static_cast<size_t>(short_n_)) corpus_->ingest(hist_);
}

uint64_t SuffixDrafter::hash_ngram(const int32_t *p, int n) { return hash_tokens(p, n); }

void SuffixDrafter::index_at(size_t next_pos) {
  if (next_pos >= static_cast<size_t>(short_n_)) {
    const uint64_t h = hash_ngram(hist_.data() + next_pos - static_cast<size_t>(short_n_), short_n_);
    tab_short_.insert(h, static_cast<int32_t>(next_pos));
  }
  if (next_pos >= static_cast<size_t>(kLongOrder)) {
    const uint64_t h = hash_ngram(hist_.data() + next_pos - static_cast<size_t>(kLongOrder), kLongOrder);
    tab_long_.insert(h, static_cast<int32_t>(next_pos));
  }
}

void SuffixDrafter::push(int32_t token) {
  const size_t pos = hist_.size();
  if (cursor_next_ >= 0 && static_cast<size_t>(cursor_next_) < pos &&
      hist_[static_cast<size_t>(cursor_next_)] == token) {
    ++cursor_next_;
    cursor_len_ = std::min(kMaxMatch, cursor_len_ + 1);
  } else {
    cursor_next_ = -1;
    cursor_len_ = 0;
  }
  hist_.push_back(token);
  if (pos >= static_cast<size_t>(short_n_)) index_at(pos);
}

void SuffixDrafter::push(const int32_t *tokens, size_t n) {
  if (!tokens || n == 0) return;
  hist_.reserve(hist_.size() + n);
  for (size_t i = 0; i < n; ++i) push(tokens[i]);
}

SuffixDrafter::Match SuffixDrafter::find_best_suffix(const int32_t *tail_ptr, size_t tail_len, size_t virtual_len,
                                                     int min_match) const {
  Match best;
  const size_t L = hist_.size();
  const int req = std::max(short_n_, min_match);
  if (L <= static_cast<size_t>(short_n_) || tail_len < static_cast<size_t>(req)) return best;

  auto score_bucket = [&](const Table &tab, int order) {
    if (tail_len < static_cast<size_t>(order)) return;
    const uint64_t h = hash_ngram(tail_ptr + tail_len - static_cast<size_t>(order), order);
    const int32_t *ways = tab.bucket(h);
    for (int w = 0; w < kWays; ++w) {
      const int32_t cand = ways[w];
      if (cand < order || static_cast<size_t>(cand) >= L) continue;
      if (static_cast<size_t>(cand) >= virtual_len) continue;
      const int limit =
          static_cast<int>(std::min<size_t>({static_cast<size_t>(kMaxMatch), static_cast<size_t>(cand), tail_len}));
      if (limit < req || limit < best.match_len) continue;
      if (hist_[static_cast<size_t>(cand - 1)] != tail_ptr[tail_len - 1]) continue;
      int m = 1;
      while (m < limit && hist_[static_cast<size_t>(cand - 1 - m)] == tail_ptr[tail_len - 1 - static_cast<size_t>(m)])
        ++m;
      if (m >= req && (m > best.match_len || (m == best.match_len && cand > best.next_pos))) {
        best.match_len = m;
        best.next_pos = cand;
      }
    }
  };

  if (tail_len >= static_cast<size_t>(kLongOrder)) score_bucket(tab_long_, kLongOrder);
  if (req < kLongOrder && best.match_len < kLongOrder) score_bucket(tab_short_, short_n_);
  return best;
}

int SuffixDrafter::gather_local_matches(const int32_t *tail_ptr, size_t tail_len, int max_cont, int min_match,
                                        int32_t vocab_limit, GlobalRamCorpus::RawCand *out, int max_out) const {
  if (!out || max_out <= 0 || max_cont <= 0) return 0;
  const size_t L = hist_.size();
  const int req = std::max(short_n_, min_match);
  if (L <= static_cast<size_t>(short_n_) || tail_len < static_cast<size_t>(req)) return 0;

  const int cont_lim = std::min(max_cont, kMaxMatch);
  int32_t seen[32];
  int seen_n = 0;
  int count = 0;

  auto add_pos = [&](int32_t cand, int m) {
    if (count >= max_out || cand < 0 || static_cast<size_t>(cand) >= L || m < req) return;
    for (int s = 0; s < seen_n; ++s)
      if (seen[s] == cand) return;
    const size_t avail = std::min<size_t>(static_cast<size_t>(cont_lim), L - static_cast<size_t>(cand));
    GlobalRamCorpus::RawCand rc;
    rc.match_len = m;
    rc.from_global = false;
    int clen = 0;
    for (size_t k = 0; k < avail; ++k) {
      const int32_t tok = hist_[static_cast<size_t>(cand) + k];
      if (tok < 0 || (vocab_limit > 0 && tok >= vocab_limit)) break;
      rc.tokens[clen++] = tok;
    }
    if (clen == 0) return;
    rc.len = clen;
    if (seen_n < 32) seen[seen_n++] = cand;
    out[count++] = rc;
  };

  if (cursor_next_ >= 0 && cursor_len_ >= req && static_cast<size_t>(cursor_next_) < L)
    add_pos(cursor_next_, cursor_len_);

  auto probe_tab = [&](const Table &tab, int order) {
    if (tail_len < static_cast<size_t>(order) || count >= max_out) return;
    const uint64_t h = hash_ngram(tail_ptr + tail_len - static_cast<size_t>(order), order);
    const int32_t *ways = tab.bucket(h);
    for (int w = 0; w < kWays && count < max_out; ++w) {
      const int32_t cand = ways[w];
      if (cand < order || static_cast<size_t>(cand) >= L) continue;
      if (hist_[static_cast<size_t>(cand - 1)] != tail_ptr[tail_len - 1]) continue;
      const int limit =
          static_cast<int>(std::min<size_t>({static_cast<size_t>(kMaxMatch), static_cast<size_t>(cand), tail_len}));
      if (limit < req) continue;
      int m = 1;
      while (m < limit && hist_[static_cast<size_t>(cand - 1 - m)] == tail_ptr[tail_len - 1 - static_cast<size_t>(m)])
        ++m;
      if (m >= req) add_pos(cand, m);
    }
  };

  if (tail_len >= static_cast<size_t>(kLongOrder)) probe_tab(tab_long_, kLongOrder);
  if (req < kLongOrder && count < max_out) probe_tab(tab_short_, short_n_);
  return count;
}

SuffixProposal SuffixDrafter::propose(int max_drafts, int min_match, int32_t vocab_limit) {
  SuffixProposal out;
  if (max_drafts <= 0) return out;
  const int req = min_match > 0 ? std::max(short_n_, min_match) : short_n_;
  const size_t L = hist_.size();

  // 1. O(1) sticky cursor fast path.
  if (cursor_next_ >= 0 && cursor_len_ >= req && static_cast<size_t>(cursor_next_) < L) {
    const size_t avail = std::min<size_t>(static_cast<size_t>(max_drafts), L - static_cast<size_t>(cursor_next_));
    if (avail > 0) {
      out.tokens.reserve(avail);
      for (size_t k = 0; k < avail; ++k) {
        const int32_t tok = hist_[static_cast<size_t>(cursor_next_) + k];
        if (tok < 0 || (vocab_limit > 0 && tok >= vocab_limit)) break;
        out.tokens.push_back(tok);
      }
      if (!out.tokens.empty()) {
        out.match_len = cursor_len_;
        out.from_cursor = true;
        out.confidence = match_confidence(out.match_len, rate_, obs_, false);
        return out;
      }
    }
  }

  // 2. Local per-request dual-order 8-way lookup.
  Match local_m;
  const size_t tail_len = std::min<size_t>(L, static_cast<size_t>(kMaxMatch));
  if (L > static_cast<size_t>(req))
    local_m = find_best_suffix(hist_.data() + (L - tail_len), tail_len, L, req);

  // 3. Cross-session GlobalRamCorpus REST / SuffixDecoding lookup (lock-free).
  SuffixProposal global_hit;
  if (corpus_ && tail_len >= static_cast<size_t>(req) && local_m.match_len < kMaxMatch) {
    const int min_g = std::max(req, local_m.match_len + 1);
    global_hit = corpus_->query_rest_chain(std::span<const int32_t>(hist_.data() + (L - tail_len), tail_len),
                                           max_drafts, min_g, vocab_limit);
  }

  if (!global_hit.tokens.empty() && global_hit.match_len > local_m.match_len) {
    global_hit.confidence = match_confidence(global_hit.match_len, rate_, obs_, true);
    return global_hit;
  }

  if (local_m.next_pos >= 0 && static_cast<size_t>(local_m.next_pos) < L) {
    cursor_next_ = local_m.next_pos;
    cursor_len_ = local_m.match_len;
    const size_t avail = std::min<size_t>(static_cast<size_t>(max_drafts), L - static_cast<size_t>(local_m.next_pos));
    out.tokens.reserve(avail);
    for (size_t k = 0; k < avail; ++k) {
      const int32_t tok = hist_[static_cast<size_t>(local_m.next_pos) + k];
      if (tok < 0 || (vocab_limit > 0 && tok >= vocab_limit)) break;
      out.tokens.push_back(tok);
    }
    if (!out.tokens.empty()) {
      out.match_len = local_m.match_len;
      out.confidence = match_confidence(out.match_len, rate_, obs_, false);
      return out;
    }
  }

  // 4. Fallback to periodic / arithmetic series extrapolation (honoring min_match).
  SuffixProposal ser = propose_series(max_drafts, vocab_limit);
  if (ser.match_len >= req) return ser;
  return out;
}

SuffixProposal SuffixDrafter::propose_tree(int max_nodes, int max_depth, int min_match, int32_t vocab_limit,
                                           bool allow_recycle) {
  if (max_nodes <= 0 || max_depth <= 0 || hist_.empty()) return {};
  const int req = min_match > 0 ? std::max(short_n_, min_match) : short_n_;
  const size_t L = hist_.size();
  const size_t tail_len = std::min<size_t>(L, static_cast<size_t>(kMaxMatch));
  const int32_t *tail_ptr = hist_.data() + (L - tail_len);

  GlobalRamCorpus::RawCand cands[32];
  int total = 0;
  if (L > static_cast<size_t>(req))
    total += gather_local_matches(tail_ptr, tail_len, max_depth, req, vocab_limit, cands, 16);
  if (corpus_ && tail_len >= static_cast<size_t>(req))
    total += corpus_->gather_matches(std::span<const int32_t>(tail_ptr, tail_len), max_depth, req, vocab_limit,
                                     cands + total, 32 - total);

  if (total > 0) {
    // Update sticky cursor from the best local match so subsequent steps stay O(1) on contiguous runs.
    if (cursor_next_ < 0 && L > static_cast<size_t>(req)) {
      const Match lm = find_best_suffix(tail_ptr, tail_len, L, req);
      if (lm.next_pos >= 0 && static_cast<size_t>(lm.next_pos) < L) {
        cursor_next_ = lm.next_pos;
        cursor_len_ = lm.match_len;
      }
    }
    SuffixProposal tree = GlobalRamCorpus::build_tree_from_cands(cands, total, max_nodes, max_depth, rate_, obs_);
    if (!tree.tokens.empty()) return tree;
  }

  SuffixProposal ser = propose_series(std::min(max_nodes, max_depth), vocab_limit);
  if (!ser.tokens.empty() && ser.match_len >= req) return ser;

  if (allow_recycle && corpus_) return corpus_->query_recycle_tree(hist_.back(), max_nodes, max_depth, vocab_limit);
  return {};
}

SuffixProposal SuffixDrafter::propose_recycle(int max_nodes, int max_depth, int32_t vocab_limit) const {
  if (!corpus_ || hist_.empty()) return {};
  return corpus_->query_recycle_tree(hist_.back(), max_nodes, max_depth, vocab_limit);
}

SuffixProposal SuffixDrafter::propose_after(std::span<const int32_t> neural_drafts, int max_extra,
                                            int min_tail_match) const {
  SuffixProposal out;
  if (max_extra <= 0 || neural_drafts.empty() || hist_.empty()) return out;
  const int req = std::max(short_n_, min_tail_match);
  const size_t L = hist_.size();
  const size_t m = neural_drafts.size();
  const size_t total = L + m;
  if (total < static_cast<size_t>(req)) return out;

  int32_t tail[kMaxMatch];
  const size_t tlen = std::min<size_t>(total, static_cast<size_t>(kMaxMatch));
  const size_t start = total - tlen;
  for (size_t i = 0; i < tlen; ++i) tail[i] = virtual_at(start + i, neural_drafts);

  const Match hit = find_best_suffix(tail, tlen, total, req);
  SuffixProposal global_hit;
  if (corpus_ && hit.match_len < kMaxMatch) {
    const int min_g = std::max(req, hit.match_len + 1);
    global_hit = corpus_->query_rest_chain(std::span<const int32_t>(tail, tlen), max_extra, min_g, 0);
  }
  if (!global_hit.tokens.empty() && global_hit.match_len > hit.match_len) {
    global_hit.confidence = match_confidence(global_hit.match_len, rate_, obs_, true);
    return global_hit;
  }

  if (hit.next_pos < 0 || static_cast<size_t>(hit.next_pos) >= L) return out;
  const size_t avail = std::min<size_t>(static_cast<size_t>(max_extra), L - static_cast<size_t>(hit.next_pos));
  if (avail == 0) return out;
  out.tokens.assign(hist_.begin() + hit.next_pos, hist_.begin() + hit.next_pos + static_cast<std::ptrdiff_t>(avail));
  out.match_len = hit.match_len;
  out.confidence = match_confidence(hit.match_len, rate_, obs_, false);
  return out;
}

SuffixProposal SuffixDrafter::propose_series(int max_drafts, int32_t vocab_limit) const {
  SuffixProposal out;
  const size_t L = hist_.size();
  if (max_drafts <= 0 || L < 4) return out;

  auto id_valid = [&](int64_t v) {
    if (v < 0 || v > std::numeric_limits<int32_t>::max()) return false;
    return vocab_limit <= 0 || v < static_cast<int64_t>(vocab_limit);
  };

  // 1. Periodic token repetition: period P in 1..32 with at least max(6, 2*P) matching suffix tokens.
  const int max_p = static_cast<int>(std::min<size_t>(32, L / 2));
  for (int P = 1; P <= max_p; ++P) {
    const int need = std::max(6, 2 * P);
    if (L < static_cast<size_t>(need)) continue;
    int run = P;
    const int limit = static_cast<int>(std::min<size_t>(static_cast<size_t>(kMaxMatch), L));
    while (run < limit && hist_[L - 1 - static_cast<size_t>(run)] == hist_[L - 1 - static_cast<size_t>(run - P)])
      ++run;
    if (run >= need) {
      out.tokens.reserve(static_cast<size_t>(max_drafts));
      for (int k = 0; k < max_drafts; ++k)
        out.tokens.push_back(hist_[L - static_cast<size_t>(P) + static_cast<size_t>(k % P)]);
      out.match_len = run;
      out.from_series = true;
      out.confidence = match_confidence(run, rate_, obs_, false);
      return out;
    }
  }

  // 2. Pure arithmetic token-id progression: t[i] - t[i-1] == delta (0 < |delta| <= 16) for >= 4 tokens.
  {
    const int64_t delta = static_cast<int64_t>(hist_[L - 1]) - static_cast<int64_t>(hist_[L - 2]);
    if (delta != 0 && std::abs(delta) <= 16) {
      int run = 2;
      while (run < kMaxMatch && static_cast<size_t>(run) < L) {
        const int64_t d = static_cast<int64_t>(hist_[L - static_cast<size_t>(run)]) -
                          static_cast<int64_t>(hist_[L - 1 - static_cast<size_t>(run)]);
        if (d != delta) break;
        ++run;
      }
      if (run >= 4) {
        out.tokens.reserve(static_cast<size_t>(max_drafts));
        int64_t cur = hist_[L - 1];
        for (int k = 0; k < max_drafts; ++k) {
          cur += delta;
          if (!id_valid(cur)) break;
          out.tokens.push_back(static_cast<int32_t>(cur));
        }
        if (!out.tokens.empty()) {
          out.match_len = run;
          out.from_series = true;
          out.confidence = match_confidence(run, rate_, obs_, false);
          return out;
        }
      }
    }
  }

  // 3. Periodic template with one incrementing counter column across >= 3 full periods.
  const int max_tp = static_cast<int>(std::min<size_t>(16, L / 3));
  for (int P = 2; P <= max_tp; ++P) {
    int col = -1;
    int64_t delta = 0;
    bool ok = true;
    for (int r = 0; r < P && ok; ++r) {
      const int32_t a = hist_[L - static_cast<size_t>(3 * P) + static_cast<size_t>(r)];
      const int32_t b = hist_[L - static_cast<size_t>(2 * P) + static_cast<size_t>(r)];
      const int32_t c = hist_[L - static_cast<size_t>(P) + static_cast<size_t>(r)];
      if (a == b && b == c) continue;
      const int64_t d1 = static_cast<int64_t>(b) - static_cast<int64_t>(a);
      const int64_t d2 = static_cast<int64_t>(c) - static_cast<int64_t>(b);
      if (col < 0 && d1 != 0 && d1 == d2 && std::abs(d1) <= 16) {
        col = r;
        delta = d1;
      } else {
        ok = false;
      }
    }
    if (ok && col >= 0) {
      out.tokens.reserve(static_cast<size_t>(max_drafts));
      for (int k = 0; k < max_drafts; ++k) {
        const int r = k % P;
        const int64_t step = 1 + k / P;
        int64_t v = hist_[L - static_cast<size_t>(P) + static_cast<size_t>(r)];
        if (r == col) v += step * delta;
        if (!id_valid(v)) break;
        out.tokens.push_back(static_cast<int32_t>(v));
      }
      if (!out.tokens.empty()) {
        out.match_len = 3 * P;
        out.from_series = true;
        out.confidence = match_confidence(3 * P, rate_, obs_, false);
        return out;
      }
    }
  }

  return out;
}

float SuffixDrafter::match_confidence(int match_len, float emp_rate, uint32_t obs, bool from_global) {
  float prior = match_len_prior(match_len);
  if (from_global && match_len < kLongOrder) prior *= 0.92f;
  if (obs >= 2) return std::clamp(0.75f * emp_rate + 0.25f * prior, 0.05f, 0.99f);
  return std::clamp(prior, 0.05f, 0.99f);
}

bool SuffixDrafter::replaces_launch(int match_len) const {
  if (match_len < kLaunchSkipMatch) return false;
  if (obs_ >= 2) return rate_ >= kLaunchSkipRate;
  return rate_ >= 0.85f;
}

bool SuffixDrafter::replaces_launch(const SuffixProposal &proposal) const {
  if (proposal.tokens.empty()) return false;
  if (proposal.from_recycling && proposal.match_len < short_n_) return false;
  return replaces_launch(proposal.match_len);
}

float SuffixDrafter::expected_yield(int match_len, int prop_len) const {
  if (match_len < short_n_ || prop_len <= 0) return 1.0f;
  const float p = match_confidence(match_len, rate_, obs_, false);
  float e = 1.0f, run = 1.0f;
  for (int i = 0; i < prop_len; ++i) {
    run *= p;
    e += run;
  }
  return e;
}

float SuffixDrafter::expected_yield(const SuffixProposal &proposal) const {
  if (proposal.tokens.empty()) return 1.0f;
  if (proposal.from_recycling && proposal.match_len < short_n_) {
    float e = 1.0f;
    for (float s : proposal.scores) e += s;
    return e;
  }
  if (!proposal.parents.empty() && proposal.scores.size() == proposal.tokens.size()) {
    float e = 1.0f;
    for (float s : proposal.scores) e += s;
    return e;
  }
  return expected_yield(proposal.match_len, static_cast<int>(proposal.tokens.size()));
}

void SuffixDrafter::observe(int proposed, int accepted) {
  if (proposed <= 0) return;
  const int acc = std::clamp(accepted, 0, proposed);
  const int trials = std::min(proposed, acc + 1);
  const float sample = static_cast<float>(acc) / static_cast<float>(trials);
  ++obs_;
  const float alpha = obs_ <= 4 ? 0.35f : 0.20f;
  rate_ += (sample - rate_) * alpha;
}

float SuffixDrafter::tail_confidence() const { return std::clamp(rate_, 0.10f, 0.99f); }

}  // namespace xenithium::core
