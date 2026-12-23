// Changed by khr0za.
// Xenithium · arch nemochonk: where each slot's KV lies in the pool that the slots share. A slot holds one contiguous range of
// pages, because the kernels address a row as base + position. A range that cannot grow in place moves: copies of a few
// GiB on one card take milliseconds.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::nemochonk {

class KvExtents {
 public:
  static constexpr int64_t kPage = 64;  // tokens
  struct Move {
    int slot;
    int64_t from, to, pages;  // first pages, and the pages that keep their contents
  };

  KvExtents() = default;
  KvExtents(int slots, int64_t pages) : pages_(pages), e_(static_cast<size_t>(slots)) {}

  int64_t pages() const { return pages_; }
  int64_t base(int slot) const { return e_[static_cast<size_t>(slot)].base; }
  int64_t held(int slot) const { return e_[static_cast<size_t>(slot)].n; }
  int64_t free() const {
    int64_t f = pages_;
    for (const E &e : e_) f -= e.n;
    return f;
  }
  void trim(int slot, int64_t n) {
    E &e = e_[static_cast<size_t>(slot)];
    e.n = std::min(e.n, n);
  }

  // The slot holds n pages or more afterwards. The copies this takes, in an order in which none overwrites pages that a
  // later one reads (one copy may overlap itself); nullopt = the pool is short, nothing changed.
  std::optional<std::vector<Move>> reserve(int slot, int64_t n) {
    E &e = e_[static_cast<size_t>(slot)];
    std::vector<Move> moves;
    if (n <= e.n) return moves;
    if (free() + e.n < n) return std::nullopt;
    if (e.n > 0 && next(slot) - e.base >= n) {
      e.n = n;
      return moves;
    }
    if (const auto at = widest_gap(n)) {
      if (e.n > 0) moves.push_back({slot, e.base, *at, e.n});
      e = {*at, n};
      return moves;
    }
    return spread(slot, n);
  }

 private:
  struct E {
    int64_t base = 0, n = 0;
  };

  // The first page past the slot's range that another slot holds.
  int64_t next(int slot) const {
    const int64_t at = e_[static_cast<size_t>(slot)].base;
    int64_t end = pages_;
    for (size_t s = 0; s < e_.size(); ++s)
      if (static_cast<int>(s) != slot && e_[s].n > 0 && e_[s].base >= at) end = std::min(end, e_[s].base);
    return end;
  }

  std::vector<int> by_base(int without) const {
    std::vector<int> order;
    for (size_t s = 0; s < e_.size(); ++s)
      if (static_cast<int>(s) != without && e_[s].n > 0) order.push_back(static_cast<int>(s));
    std::sort(order.begin(), order.end(), [&](int a, int b) { return base(a) < base(b); });
    return order;
  }

  // A place for n pages in the widest free gap. The range before the gap and the new one share the room that is left, so
  // that both can grow.
  std::optional<int64_t> widest_gap(int64_t n) const {
    int64_t end = 0, best = -1, at = 0;
    bool behind = false;
    const auto gap = [&](int64_t from, int64_t to, bool after_one) {
      if (to - from > best) best = to - from, at = from, behind = after_one;
    };
    for (const int s : by_base(-1)) {
      gap(end, base(s), end > 0);
      end = base(s) + held(s);
    }
    gap(end, pages_, end > 0);
    if (best < n) return std::nullopt;
    return at + (behind ? (best - n) / 2 : 0);
  }

  // Every range again, in the same order, with the free pages shared equally behind them.
  std::vector<Move> spread(int slot, int64_t n) {
    std::vector<int> order = by_base(held(slot) > 0 ? -1 : slot);
    if (held(slot) == 0) order.push_back(slot);
    const int64_t room = (free() + held(slot) - n) / static_cast<int64_t>(order.size());
    std::vector<Move> left, right;
    int64_t at = 0;
    for (const int s : order) {
      E &e = e_[static_cast<size_t>(s)];
      if (e.n > 0 && at != e.base) (at < e.base ? left : right).push_back({s, e.base, at, e.n});
      e = {at, s == slot ? n : e.n};
      at += e.n + room;
    }
    if (at > pages_) throw std::logic_error("nemochonk: KV ranges past the pool");
    left.insert(left.end(), right.rbegin(), right.rend());
    return left;
  }

  int64_t pages_ = 0;
  std::vector<E> e_;
};

}  // namespace xenithium::arch::nemochonk
