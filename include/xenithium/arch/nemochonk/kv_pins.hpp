// Changed by khr0za.
// Xenithium · arch nemochonk: the KV store's copies against ranges that move in the pool (kv_extents.hpp). The store's
// threads read and write a slot's pages beside the step loop, and another slot's growth may move that slot at any time.
// So a copy asks for the range's place only when it runs, holds the range there while it runs, and waits for the
// copies of the range's last move: its new pages hold nothing before them, and they would overwrite a write.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "xenithium/arch/nemochonk/kv_extents.hpp"

namespace xenithium::arch::nemochonk {

class KvPins {
 public:
  explicit KvPins(int slots) : s_(static_cast<size_t>(slots)) {}

  // Any thread: copy(base) with the slot's first page, which stays where it is until copy returns.
  template <class F>
  void with(int slot, F &&copy) {
    std::unique_lock<std::mutex> lk(mu_);
    Slot &s = s_.at(static_cast<size_t>(slot));
    cv_.wait(lk, [&] { return !s.moving; });
    ++s.held;
    const int64_t base = s.base;
    const std::function<void()> moved = s.moved;
    lk.unlock();
    struct Release {
      KvPins &p;
      Slot &s;
      ~Release() {
        {
          std::lock_guard<std::mutex> lk(p.mu_);
          --s.held;
        }
        p.cv_.notify_all();
      }
    } release{*this, s};
    if (moved) moved();
    copy(base);
  }

  // Step thread, after kv.reserve(): waits for the copies that hold a slot of `moves`, calls submit() (it submits the
  // moves and returns a function that waits for them, on any thread), and gives the new places to later copies.
  template <class F>
  void follow(const KvExtents &kv, const std::vector<KvExtents::Move> &moves, F &&submit) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!moves.empty()) {
      for (const auto &m : moves) at(m).moving = true;
      cv_.wait(lk, [&] { return std::ranges::all_of(moves, [&](const auto &m) { return at(m).held == 0; }); });
      const std::function<void()> moved = submit();
      for (const auto &m : moves) at(m).moved = moved, at(m).moving = false;
    }
    for (size_t i = 0; i < s_.size(); ++i) s_[i].base = kv.base(static_cast<int>(i));
    lk.unlock();
    if (!moves.empty()) cv_.notify_all();
  }

 private:
  struct Slot {
    int64_t base = 0;
    int held = 0;
    bool moving = false;
    std::function<void()> moved;
  };
  Slot &at(const KvExtents::Move &m) { return s_[static_cast<size_t>(m.slot)]; }

  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Slot> s_;
};

}  // namespace xenithium::arch::nemochonk
