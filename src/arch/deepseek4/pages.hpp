#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/model/kv_pages.hpp"

namespace xenithium::arch::deepseek4 {

// Map one HCA block (32 CSA blocks) per physical page. The shared pool
// covers 16 full 64K slots or a smaller number of longer sequences.
inline constexpr int kPage = kHcaRatio;
inline constexpr int kPoolTokens = 16 * 65536;

constexpr int page_count(int64_t tokens) { return static_cast<int>((tokens + kPage - 1) / kPage); }
constexpr int pool_pages(int slots, int64_t capacity) {
  return std::min(slots * page_count(capacity), kPoolTokens / kPage);
}

// Admission reserves the whole prompt before its first chunk. Device pages
// are assigned later, only when a chunk actually writes them.
class Reservations {
 public:
  Reservations(int slots, int64_t capacity)
      : limit_(pool_pages(slots, capacity)), free_(limit_), held_(slots, 0) {}

  bool reserve(int slot, int64_t tokens) {
    auto &n = held_.at(slot);
    const int extra = std::max(0, page_count(tokens) - n);
    if (extra > free_) return false;
    n += extra;
    free_ -= extra;
    return true;
  }
  void release(int slot) {
    auto &n = held_.at(slot);
    free_ += n;
    n = 0;
  }
  int held(int slot) const { return held_.at(slot) * kPage; }
  int total() const { return limit_ * kPage; }
  int available() const { return free_ * kPage; }

 private:
  int limit_, free_;
  std::vector<int> held_;
};

}  // namespace xenithium::arch::deepseek4
