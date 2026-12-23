// Xenithium · host worker threads (xenithium/util/workers.hpp).
#include "xenithium/util/workers.hpp"

#include <algorithm>
#include <atomic>
#include <exception>

namespace xenithium::util {

namespace {

// Ranges per thread a call is cut into when its items allow: a slower thread (a row of costlier pixels, a core shared
// with the step loop) then leaves its last range to the others instead of holding the call.
constexpr int64_t kRangesPerThread = 4;

}  // namespace

// One for_ranges call. Shared with the threads that took it from the queue: a thread may still hold it after the
// caller returned, but only to find no range left, so `fn` (the caller's) is read only while ranges remain.
struct Workers::Batch {
  const std::function<void(int64_t, int64_t)> *fn = nullptr;
  int64_t n = 0, grain = 1, ranges = 0;
  std::atomic<int64_t> next{0};  // the next range to take
  std::atomic<int64_t> done{0};  // ranges finished
  std::mutex mu;
  std::condition_variable finished;
  std::exception_ptr error;  // the first a range threw
};

Workers::Workers(int threads) {
  pool_.reserve(static_cast<size_t>(std::max(threads, 1) - 1));
  for (int i = 1; i < threads; ++i) pool_.emplace_back([this](const std::stop_token &stop) { serve(stop); });
}

Workers::~Workers() {
  for (auto &t : pool_) t.request_stop();
  work_.notify_all();
}

bool Workers::run_one(Batch &b) {
  const int64_t r = b.next.fetch_add(1, std::memory_order_relaxed);
  if (r >= b.ranges) return false;
  try {
    (*b.fn)(r * b.grain, std::min(b.n, (r + 1) * b.grain));
  } catch (...) {
    const std::lock_guard lk(b.mu);
    if (!b.error) b.error = std::current_exception();
  }
  if (b.done.fetch_add(1, std::memory_order_acq_rel) + 1 == b.ranges) {
    const std::lock_guard lk(b.mu);  // the caller checks done under this lock: the notify cannot fall between
    b.finished.notify_all();
  }
  return true;
}

void Workers::serve(const std::stop_token &stop) {
  for (;;) {
    std::shared_ptr<Batch> b;
    {
      std::unique_lock lk(mu_);
      if (!work_.wait(lk, stop, [this] { return !queue_.empty(); })) return;
      b = queue_.front();
    }
    while (run_one(*b)) {
    }
    const std::lock_guard lk(mu_);
    if (!queue_.empty() && queue_.front() == b) queue_.pop_front();  // every range taken: the next batch's turn
  }
}

void Workers::for_ranges(int64_t n, int64_t min_grain, const std::function<void(int64_t, int64_t)> &fn) {
  if (n <= 0) return;
  const int64_t parts = static_cast<int64_t>(threads()) * kRangesPerThread;
  const int64_t grain = std::max<int64_t>({min_grain, (n + parts - 1) / parts, 1});
  const int64_t ranges = (n + grain - 1) / grain;
  if (ranges == 1 || pool_.empty()) {
    fn(0, n);
    return;
  }
  auto b = std::make_shared<Batch>();
  b->fn = &fn, b->n = n, b->grain = grain, b->ranges = ranges;
  {
    const std::lock_guard lk(mu_);
    queue_.push_back(b);
  }
  work_.notify_all();
  while (run_one(*b)) {
  }
  std::unique_lock lk(b->mu);
  b->finished.wait(lk, [&] { return b->done.load(std::memory_order_acquire) == b->ranges; });
  lk.unlock();
  {
    const std::lock_guard qlk(mu_);  // taken by the caller's own loop before any thread came: drop it here
    if (const auto it = std::find(queue_.begin(), queue_.end(), b); it != queue_.end()) queue_.erase(it);
  }
  if (b->error) std::rethrow_exception(b->error);
}

Workers &media_workers() {
  static Workers w([] {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return static_cast<int>(std::clamp(hw / kMediaThreadShare, 1u, kMediaThreadsMax));
  }());
  return w;
}

}  // namespace xenithium::util
