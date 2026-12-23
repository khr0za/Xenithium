// Xenithium · host worker threads that split one call's rows between them (src/util/workers.cpp). The media path
// (image decode, resize, patchify, the image store's key) runs on them: a request's images are prepared on one
// prepare thread, and a 4096 x 3072 image is ~0.3 s of single-thread work there.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace xenithium::util {

class Workers {
 public:
  // threads >= 1 run ranges, the calling thread included: threads - 1 are started here. 1 = the caller alone.
  explicit Workers(int threads);
  Workers(const Workers &) = delete;
  Workers &operator=(const Workers &) = delete;
  ~Workers();

  [[nodiscard]] int threads() const { return static_cast<int>(pool_.size()) + 1; }

  // Calls fn(begin, end) over [0, n) in ranges of at least min_grain items and returns when every range ran. The
  // caller runs ranges too, so a call never waits on a busy pool, and several threads may call at once. Ranges run in
  // any order on any thread, so fn writes disjoint outputs; how [0, n) is cut depends on threads(), so a result must
  // not depend on the cut. The first exception a range throws is rethrown here after the other ranges ran.
  void for_ranges(int64_t n, int64_t min_grain, const std::function<void(int64_t, int64_t)> &fn);

 private:
  struct Batch;
  void serve(const std::stop_token &stop);
  static bool run_one(Batch &b);

  std::mutex mu_;
  std::condition_variable_any work_;
  std::deque<std::shared_ptr<Batch>> queue_;  // batches with ranges not yet taken, oldest first
  std::vector<std::jthread> pool_;  // last: stopped and joined before the queue and the lock go
};

// The process's workers for media preprocessing, started at first use: a quarter of the host's hardware threads
// (kMediaThreadShare), at most kMediaThreadsMax, so the step loop and the prepare and HTTP threads keep their cores
// while an image is prepared. Measured on a 16-core host (32 threads), a 4096 x 3072 JPEG's host time before the
// tower: 305 ms on one thread, 60 ms on 8, 45 ms on 16.
inline constexpr unsigned kMediaThreadShare = 4;
inline constexpr unsigned kMediaThreadsMax = 8;
Workers &media_workers();

}  // namespace xenithium::util
