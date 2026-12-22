// Xenithium · DeepSeek-V4.1-Flash paged CSA KV pool and RAM-backed prefix archive (host-only).
//
// DeepSeek-V4.1 CSA maintains two compressed-KV page granularities:
//   - ratio-2 KV sources (layers 2, 8, 14): 64 compressed rows/page = 128 tokens/page;
//   - ratio-1 KV source  (layer 20):        64 compressed rows/page =  64 tokens/page.
// Aligning prefix snapshots to kPrefixAlign = 128 tokens aligns cleanly to 1 ratio-2 page,
// 2 ratio-1 pages, 4 decode steps of 32 rows, and even ratio-2 compressor pairs.
//
// Ds41KvPool wraps xenithium::model::KvPages for both ratios with atomic reserve/trim/release/CoW
// share/unshare. RamPrefixArchive keeps an LRU host-RAM archive of evicted prefix payloads
// (sized for large host memory such as 1.0 TiB RAM) so evicted conversations reload without re-prefill.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "xenithium/model/kv_pages.hpp"

namespace xenithium::arch::deepseek41 {

inline constexpr int kPrefixAlign = 128;  // 1 ratio-2 CSA page = 2 ratio-1 CSA pages = 4 x 32-row steps

class Ds41KvPool {
 public:
  Ds41KvPool() = default;

  // pool_pages_r2 / pool_pages_r1 == 0 defaults to slots * slot_pages (full capacity per slot).
  Ds41KvPool(int slots, int64_t capacity, bool shared, bool has_r2 = true, bool has_r1 = true,
             int pool_pages_r2 = 0, int pool_pages_r1 = 0)
      : slots_(slots), capacity_(capacity), shared_(shared), has_r2_(has_r2), has_r1_(has_r1) {
    if (slots < 1 || capacity < kPrefixAlign) throw std::invalid_argument("ds41 kv pool: slots >= 1 and capacity >= 128");
    if (!has_r2 && !has_r1) throw std::invalid_argument("ds41 kv pool: at least one KV ratio required");
    if (has_r2_) {
      const int sp = model::KvPages::pages_for((capacity + 1) / 2);
      const int pp = pool_pages_r2 > 0 ? pool_pages_r2 : slots * sp;
      r2_ = model::KvPages(slots, sp, pp, shared);
    }
    if (has_r1_) {
      const int sp = model::KvPages::pages_for(capacity);
      const int pp = pool_pages_r1 > 0 ? pool_pages_r1 : slots * sp;
      r1_ = model::KvPages(slots, sp, pp, shared);
    }
  }

  bool active() const { return has_r2_ || has_r1_; }
  bool shared() const { return shared_; }
  bool has_r2() const { return has_r2_; }
  bool has_r1() const { return has_r1_; }
  int slots() const { return slots_; }
  int64_t capacity() const { return capacity_; }

  static int64_t r2_rows_for(int64_t tokens) { return (std::max<int64_t>(0, tokens) + 1) / 2; }

  int64_t pool_tokens() const {
    if (!shared_) return 0;
    if (has_r2_ && has_r1_) return std::min(r2_.pool_tokens() * 2, r1_.pool_tokens());
    return has_r2_ ? r2_.pool_tokens() * 2 : r1_.pool_tokens();
  }

  int64_t free_tokens() const {
    if (!shared_) return 0;
    if (has_r2_ && has_r1_) return std::min(r2_.free_tokens() * 2, r1_.free_tokens());
    return has_r2_ ? r2_.free_tokens() * 2 : r1_.free_tokens();
  }

  int64_t held_tokens(int slot) const {
    if (has_r2_ && has_r1_) return std::min<int64_t>(static_cast<int64_t>(r2_.held_pages(slot)) * 128,
                                                      static_cast<int64_t>(r1_.held_pages(slot)) * 64);
    return has_r2_ ? static_cast<int64_t>(r2_.held_pages(slot)) * 128 : static_cast<int64_t>(r1_.held_pages(slot)) * 64;
  }

  bool reserve(int slot, int64_t tokens) {
    const int64_t t = std::clamp<int64_t>(tokens, 0, capacity_);
    if (!shared_) return t <= capacity_;
    if (has_r2_ && r2_.pages_short(slot, r2_rows_for(t)) > r2_.free_below_limit()) return false;
    if (has_r1_ && r1_.pages_short(slot, t) > r1_.free_below_limit()) return false;
    if (has_r2_ && !r2_.reserve(slot, r2_rows_for(t))) return false;
    if (has_r1_ && !r1_.reserve(slot, t)) return false;
    return true;
  }

  void release(int slot) {
    if (has_r2_) r2_.release(slot);
    if (has_r1_) r1_.release(slot);
  }

  void trim(int slot, int64_t tokens) {
    const int64_t t = std::clamp<int64_t>(tokens, 0, capacity_);
    if (has_r2_) r2_.trim(slot, r2_rows_for(t));
    if (has_r1_) r1_.trim(slot, t);
  }

  // Zero-copy CoW share of [0, prefix_tokens) from src into dst (prefix_tokens must be a multiple of kPrefixAlign).
  bool share(int dst, int src, int64_t prefix_tokens) {
    if (!shared_ || prefix_tokens <= 0 || prefix_tokens % kPrefixAlign != 0) return false;
    const int n2 = static_cast<int>(prefix_tokens / 128);
    const int n1 = static_cast<int>(prefix_tokens / 64);
    if (has_r2_ && (n2 > r2_.held_pages(src) || n2 > r2_.slot_pages())) return false;
    if (has_r1_ && (n1 > r1_.held_pages(src) || n1 > r1_.slot_pages())) return false;
    if (has_r2_ && !r2_.share(dst, src, n2)) return false;
    if (has_r1_ && !r1_.share(dst, src, n1)) return false;
    return true;
  }

  std::vector<std::pair<int32_t, int32_t>> unshare_r2(int slot, int from_page) {
    return has_r2_ ? r2_.unshare(slot, from_page) : std::vector<std::pair<int32_t, int32_t>>{};
  }
  std::vector<std::pair<int32_t, int32_t>> unshare_r1(int slot, int from_page) {
    return has_r1_ ? r1_.unshare(slot, from_page) : std::vector<std::pair<int32_t, int32_t>>{};
  }

  int32_t page_r2(int slot, int i) const { return r2_.page(slot, i); }
  int32_t page_r1(int slot, int i) const { return r1_.page(slot, i); }
  bool page_shared_r2(int slot, int i) const { return has_r2_ && r2_.page_shared(slot, i); }
  bool page_shared_r1(int slot, int i) const { return has_r1_ && r1_.page_shared(slot, i); }

  model::KvPages &r2() { return r2_; }
  const model::KvPages &r2() const { return r2_; }
  model::KvPages &r1() { return r1_; }
  const model::KvPages &r1() const { return r1_; }

 private:
  int slots_ = 0;
  int64_t capacity_ = 0;
  bool shared_ = false, has_r2_ = false, has_r1_ = false;
  model::KvPages r2_, r1_;
};

// LRU host-RAM archive for evicted prefixes (friendly to 1.0 TiB system RAM).
template <class Payload>
class RamPrefixArchive {
 public:
  struct Entry {
    int id = -1;
    std::vector<int32_t> tokens;
    Payload payload;
    size_t bytes = 0;
    int64_t min_prompt = 0;  // the shortest prompt that may continue from it (0: any)
  };

  RamPrefixArchive() = default;
  RamPrefixArchive(int max_entries, size_t max_bytes)
      : max_entries_(std::max(0, max_entries)), max_bytes_(max_bytes) {}

  int capacity() const { return max_entries_; }
  size_t max_bytes() const { return max_bytes_; }
  size_t used_bytes() const { return used_bytes_; }
  size_t size() const { return entries_.size(); }

  void clear() {
    entries_.clear();
    used_bytes_ = 0;
  }

  bool save(std::span<const int32_t> tokens, Payload payload, size_t bytes, int64_t min_prompt = 0) {
    if (max_entries_ <= 0 || tokens.empty() || (max_bytes_ > 0 && bytes > max_bytes_)) return false;
    // Deduplicate identical token sequences (refresh to MRU).
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->tokens.size() == tokens.size() && std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
        used_bytes_ -= it->bytes;
        Entry e = std::move(*it);
        entries_.erase(it);
        if (min_prompt <= e.min_prompt) {  // else the entry serves shorter prompts than the new state: keep it
          e.payload = std::move(payload);
          e.bytes = bytes;
          e.min_prompt = min_prompt;
        }
        used_bytes_ += e.bytes;
        entries_.push_back(std::move(e));
        evict_to_fit();
        return true;
      }
    }
    while (!entries_.empty() && (static_cast<int>(entries_.size()) >= max_entries_ ||
                                 (max_bytes_ > 0 && used_bytes_ + bytes > max_bytes_))) {
      used_bytes_ -= entries_.front().bytes;
      entries_.pop_front();
    }
    if (static_cast<int>(entries_.size()) >= max_entries_ || (max_bytes_ > 0 && used_bytes_ + bytes > max_bytes_))
      return false;
    Entry e;
    e.id = next_id_++;
    e.tokens.assign(tokens.begin(), tokens.end());
    e.payload = std::move(payload);
    e.bytes = bytes;
    e.min_prompt = min_prompt;
    used_bytes_ += bytes;
    entries_.push_back(std::move(e));
    return true;
  }

  // Exact prefix match: finds the longest archived prefix strictly shorter than `prompt`.
  // Promotes the matched entry to MRU so a subsequent eviction does not displace it.
  int find(std::span<const int32_t> prompt, int64_t min_tokens, int64_t align, int64_t &out_pos) const {
    out_pos = 0;
    auto best_it = entries_.end();
    size_t best_len = 0;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      const size_t n = it->tokens.size();
      if (n < best_len || n >= prompt.size() || static_cast<int64_t>(n) < min_tokens) continue;
      if (align > 1 && static_cast<int64_t>(n) % align != 0) continue;
      if (static_cast<int64_t>(prompt.size()) < it->min_prompt) continue;
      if (std::equal(it->tokens.begin(), it->tokens.end(), prompt.begin())) {
        best_len = n;
        best_it = it;
      }
    }
    if (best_it == entries_.end()) return -1;
    out_pos = static_cast<int64_t>(best_len);
    const int best_id = best_it->id;
    if (std::next(best_it) != entries_.end()) {
      Entry e = std::move(*best_it);
      entries_.erase(best_it);
      entries_.push_back(std::move(e));
    }
    return best_id;
  }

  const Entry *get(int id) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->id != id) continue;
      Entry e = std::move(*it);
      entries_.erase(it);
      entries_.push_back(std::move(e));
      return &entries_.back();
    }
    return nullptr;
  }

 private:
  void evict_to_fit() {
    while (!entries_.empty() && (static_cast<int>(entries_.size()) > max_entries_ ||
                                 (max_bytes_ > 0 && used_bytes_ > max_bytes_))) {
      used_bytes_ -= entries_.front().bytes;
      entries_.pop_front();
    }
  }

  int max_entries_ = 0;
  size_t max_bytes_ = 0;
  size_t used_bytes_ = 0;
  int next_id_ = 1;
  mutable std::deque<Entry> entries_;
};

}  // namespace xenithium::arch::deepseek41
