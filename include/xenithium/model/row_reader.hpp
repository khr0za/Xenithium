// Xenithium · random rows of a table that stays on disk (read in place through the page cache).
// Model-agnostic: a table is a list of segments (file, absolute offset of its first row, rows),
// concatenated in order, every row `row_bytes` long. Rows that repeat (common n-grams) are memory
// reads. A random read from NVMe is latency-bound, so a step's rows are read in parallel:
//  - io_uring (default): start() queues one read per row on one ring (page-cache hits complete in
//    the call, misses go to the drive at once, all in flight together); finish() spins on the
//    completion ring in the calling thread. No other thread wakes, so no sleep/wake chain at deep
//    C-states. The files get POSIX_FADV_RANDOM: a miss reads its page, not a readahead window that
//    evicts other rows.
//  - a pool of threads that pread one row each (XEN_PLE_URING=0, or no io_uring in the kernel):
//    start() keeps the ids and finish() does the reads.
// Keep-awake: some NVMe drives enter a low-power state after an idle time and wake slowly. The
// Fanxiang S880 that holds the Flash-Next table: a random 4 KiB read takes ~0.1 ms after up to 9 ms
// idle, ~0.55 ms after 10 ms idle, and a decode step is ~10.6 ms. So a thread reads one 4 KiB block
// (O_DIRECT: no page-cache change) every XEN_PLE_WAKE_MS ms (default 4, 0 = off) while gathers
// come (the last one less than 1 s ago).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xenithium::model {

class RowReader {
 public:
  struct Segment {
    std::string path;
    uint64_t offset = 0;  // absolute file offset of row 0 of the segment
    int64_t rows = 0;
  };
  RowReader(std::vector<Segment> segs, size_t row_bytes, int threads);
  RowReader(const RowReader &) = delete;
  RowReader &operator=(const RowReader &) = delete;
  ~RowReader();

  int64_t rows() const { return rows_; }
  size_t row_bytes() const { return row_bytes_; }
  int threads() const { return static_cast<int>(workers_.size()) + 1; }
  bool uring() const { return ring_fd_ >= 0; }
  // out[i * row_bytes] = row ids[i]. Throws on an id out of range or a short read.
  void gather(const int64_t *ids, size_t n, uint8_t *out) {
    start(ids, n, out);
    finish();
  }
  // The same in two parts: the reads run between start() and finish() (the caller can submit GPU
  // work there). ids and out must stay valid until finish() returns. One job at a time.
  void start(const int64_t *ids, size_t n, uint8_t *out);
  void finish();
  // Evict the table's files from the page cache (posix_fadvise DONTNEED; clean pages only).
  void drop_cache() const;

 private:
  struct Seg {
    int fd = -1;
    uint64_t offset = 0;
    int64_t first = 0, rows = 0;
  };
  void work();
  void pool_gather();
  const Seg *seg_of(int64_t id);  // null (and the job failed) for an id out of range
  void read_one(size_t i);
  void read_rest(size_t i, size_t got);
  void wake_loop(int period_ms);
  void ring_open();
  void ring_close();
  void ring_submit();
  size_t ring_reap();

  std::vector<Seg> segs_;
  std::vector<std::string> paths_;
  int64_t rows_ = 0;
  size_t row_bytes_ = 0;

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_job_, cv_done_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  // current job
  const int64_t *ids_ = nullptr;
  uint8_t *out_ = nullptr;
  std::atomic<size_t> n_{0}, next_{0};
  std::atomic<size_t> done_{0};
  std::atomic<bool> failed_{false};
  std::string error_;

  std::thread waker_;
  std::mutex wake_mu_;
  std::condition_variable cv_wake_;
  bool wake_stop_ = false;
  std::atomic<int64_t> last_job_ns_{0};
  int wake_fd_ = -1;

  // io_uring (raw syscalls: no liburing on the build host)
  int ring_fd_ = -1;
  void *sq_map_ = nullptr, *cq_map_ = nullptr, *sqe_map_ = nullptr;
  size_t sq_map_bytes_ = 0, cq_map_bytes_ = 0, sqe_map_bytes_ = 0;
  unsigned sq_entries_ = 0, cq_entries_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  void *sqes_ = nullptr, *cqes_ = nullptr;
  size_t queued_ = 0, inflight_ = 0, reaped_ = 0;  // of the current job
};

}  // namespace xenithium:model
