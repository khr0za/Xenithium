// Changed by khr0za.
// arch nemochonk's KvPins: threads read and write slots' pages while the step thread's reservations move them. The moves
// run late, on a queue of their own, as a card runs them. Every read finds the slot's own rows, every write arrives.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "xenithium/arch/nemochonk/kv_pins.hpp"

using namespace xenithium::arch::nemochonk;

namespace {

void nap(unsigned us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }

// An in-order queue: a card's.
class Queue {
 public:
  Queue() : t_([this] { run(); }) {}
  ~Queue() {
    submit({});
    t_.join();
  }
  std::shared_future<void> submit(std::function<void()> f) {
    auto p = std::make_shared<std::promise<void>>();
    {
      std::lock_guard<std::mutex> lk(mu_);
      q_.push_back({std::move(f), p});
    }
    cv_.notify_one();
    return p->get_future().share();
  }

 private:
  struct Job {
    std::function<void()> f;
    std::shared_ptr<std::promise<void>> done;
  };
  void run() {
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return !q_.empty(); });
      Job j = std::move(q_.front());
      q_.pop_front();
      lk.unlock();
      if (j.f) j.f();
      j.done->set_value();
      if (!j.f) return;
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;
  std::thread t_;
};

}  // namespace

int main() {
  constexpr int kSlots = 6, kPages = 120, kRounds = 6000;
  std::vector<std::atomic<int>> pool(kPages);
  KvExtents kv(kSlots, kPages);
  KvPins pins(kSlots);
  Queue card;
  std::mt19937 rng(11);
  struct Copy {
    int slot;
    std::future<void> done;
  };
  std::vector<Copy> copies;  // beside the step thread
  std::vector<int> version(kSlots, 0), rows(kSlots, 0);  // what a slot's pages hold: version x 100,000 + slot x 1,000 + page
  std::atomic<int> fails{0};
  int moves = 0, reads = 0, writes = 0;
  const auto value = [&](int s, int p) { return version[static_cast<size_t>(s)] * 100000 + s * 1000 + p; };
  const auto settle = [&](int s) {
    std::erase_if(copies, [&](Copy &c) { return c.slot == s && (c.done.get(), true); });
  };
  for (int round = 0; round < kRounds; ++round) {
    const int s = static_cast<int>(rng() % kSlots);
    int &n = rows[static_cast<size_t>(s)];
    if (rng() % 6 == 0 && n > 0) {  // the slot is given up
      settle(s);
      kv.trim(s, 0);
      n = 0;
      continue;
    }
    if (rng() % 3 != 0 && n > 0) {  // a copy of some of its pages reads
      const int from = static_cast<int>(rng() % static_cast<unsigned>(n)), k = 1 + static_cast<int>(rng() % static_cast<unsigned>(n - from));
      std::vector<int> want;
      for (int p = 0; p < k; ++p) want.push_back(value(s, from + p));
      auto before = card.submit([] {});  // StepModel::store_fence
      copies.push_back({s, std::async(std::launch::async, [&, s, from, want = std::move(want), before, late = rng() % 200] {
                          before.wait();
                          nap(late);
                          pins.with(s, [&](int64_t base) {
                            for (size_t p = 0; p < want.size(); ++p) {
                              if (p % 8 == 0) nap(5);
                              fails += pool[static_cast<size_t>(base + from) + p] != want[p];
                            }
                          });
                        })});
      ++reads;
      continue;
    }
    const bool fresh = n == 0;
    const int more = n + 1 + static_cast<int>(rng() % 24);
    const auto mv = kv.reserve(s, more);
    if (!mv) continue;
    moves += static_cast<int>(mv->size());
    pins.follow(kv, *mv, [&] {
      std::shared_future<void> last;
      for (const auto &m : *mv)
        last = card.submit([&pool, m] {
          nap(30);
          std::vector<int> t(static_cast<size_t>(m.pages));
          for (int64_t p = 0; p < m.pages; ++p) t[static_cast<size_t>(p)] = pool[static_cast<size_t>(m.from + p)];
          for (int64_t p = 0; p < m.pages; ++p) pool[static_cast<size_t>(m.to + p)] = t[static_cast<size_t>(p)];
        });
      return [last] { last.wait(); };
    });
    if (fresh) ++version[static_cast<size_t>(s)];
    if (fresh && rng() % 2) {  // its rows come from the store
      auto before = card.submit([] {});
      std::vector<int> v;
      for (int p = 0; p < more; ++p) v.push_back(value(s, p));
      copies.push_back({s, std::async(std::launch::async, [&, s, v = std::move(v), before, late = rng() % 300] {
                          before.wait();
                          nap(late);
                          pins.with(s, [&](int64_t base) {
                            for (size_t p = 0; p < v.size(); ++p) {
                              if (p % 8 == 0) nap(5);
                              pool[static_cast<size_t>(base) + p] = v[p];
                            }
                          });
                        })});
      ++writes;
      // the slot loads: others may grow and move it, but it reads nothing before the load ends
      const int o = (s + 1) % kSlots;
      if (const auto m2 = kv.reserve(o, kv.held(o) + 9)) {
        moves += static_cast<int>(m2->size());
        pins.follow(kv, *m2, [&] {
          std::shared_future<void> last;
          for (const auto &m : *m2)
            last = card.submit([&pool, m] {
              std::vector<int> t(static_cast<size_t>(m.pages));
              for (int64_t p = 0; p < m.pages; ++p) t[static_cast<size_t>(p)] = pool[static_cast<size_t>(m.from + p)];
              nap(60);
              for (int64_t p = 0; p < m.pages; ++p) pool[static_cast<size_t>(m.to + p)] = t[static_cast<size_t>(p)];
            });
          return [last] { last.wait(); };
        });
        for (int p = rows[static_cast<size_t>(o)]; p < kv.held(o); ++p)
          card.submit([&pool, at = kv.base(o) + p, x = value(o, p)] { pool[static_cast<size_t>(at)] = x; });
        rows[static_cast<size_t>(o)] = static_cast<int>(kv.held(o));
      }
      settle(s);
    } else {  // a prompt call writes the new rows
      for (int p = n; p < more; ++p) card.submit([&pool, at = kv.base(s) + p, x = value(s, p)] { pool[static_cast<size_t>(at)] = x; });
    }
    n = std::max(more, static_cast<int>(kv.held(s)));
    for (int p = more; p < n; ++p) card.submit([&pool, at = kv.base(s) + p, x = value(s, p)] { pool[static_cast<size_t>(at)] = x; });
  }
  for (int s = 0; s < kSlots; ++s) settle(s);
  card.submit([] {}).wait();
  for (int s = 0; s < kSlots; ++s)
    for (int p = 0; p < rows[static_cast<size_t>(s)]; ++p) fails += pool[static_cast<size_t>(kv.base(s) + p)] != value(s, p);
  std::printf("kv pins: %d reads and %d writes beside %d moves, %d wrong pages\n", reads, writes, moves, fails.load());
  return fails || moves < 100 || reads < 100 || writes < 20 ? 1 : 0;
}
