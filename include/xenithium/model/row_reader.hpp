// Changed by khr0za.
// Xenithium · random rows of a table that stays on disk (pread in place, a worker pool).
// Model-agnostic: a table is a list of segments (file, absolute offset of its first row, rows),
// concatenated in order, every row `row_bytes` long. A gather of n row ids reads each row with
// one pread on a pool of threads (the caller works too) and returns when all are in `out.
// Reads go through the page cache with readahead off (POSIX_FADV_RANDOM): rows that repeat (common n-grams) are memory
// reads. A failed read is retried a few times (EAGAIN / EIO / short) before the gather throws; slow gathers are logged.
// A random read from NVMe is latency-bound, so a step's rows are read in parallel.
// direct: the rows are read with O_DIRECT, so the table adds no pages to the page cache (a table that is larger than
// RAM must not push other data, such as cold experts, out of it). Each read is the aligned 4 KiB span that holds the
// row, into a bounce slot. The reads go on one io_uring ring (every miss in flight at once, no thread wakes); without
// io_uring in the kernel they go to the thread pool.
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
  RowReader(std::vector<Segment> segs, size_t row_bytes, int threads, bool direct = false);
  RowReader(const RowReader &) = delete;
  RowReader &operator=(const RowReader &) = delete;
  ~RowReader();

  int64_t rows() const { return rows_; }
  size_t row_bytes() const { return row_bytes_; }
  int threads() const { return static_cast<int>(workers_.size()) + 1; }
  bool direct() const { return direct_; }
  bool uring() const { return ring_fd_ >= 0; }
  // out[i * row_bytes] = row ids[i]. Throws on an id out of range or a short read.
  void gather(const int64_t *ids, size_t n, uint8_t *out);
  // The same bytes, each distinct row read once and copied to its other places (a prompt chunk repeats its common
  // n-grams). Below kDistinctMinRows ids it is gather (the sort costs more than the few repeats save). Returns the
  // rows read.
  size_t gather_distinct(const int64_t *ids, size_t n, uint8_t *out);
  static constexpr size_t kDistinctMinRows = 256;
  // The same in two parts, so the caller can submit GPU work while the reads run. On the ring the reads start in
  // start(); on the pool they run in finish(). ids and out must stay valid until finish() returns. One job at a time.
  void start(const int64_t *ids, size_t n, uint8_t *out);
  void finish();
  // Evict the table's files from the page cache (posix_fadvise DONTNEED; clean pages only).
  void drop_cache() const;
  // Reads the whole table into host memory now (the reader threads, 64 MiB reads); every gather after is a memory
  // copy on the caller (start / finish too). Throws on a short read (the table stays on the drive) and for a direct
  // reader (its descriptors take aligned reads only).
  void load_to_ram();
  bool in_ram() const { return !ram_.empty(); }
  // Gathers that take >= ms are counted and logged to stderr (the first, then every 64th): default 50 ms.
  void set_slow_ms(double ms) { slow_ms_ = ms; }
  struct Stats {
    uint64_t gathers = 0, slow = 0, retries = 0;  // retries: reads repeated after EAGAIN / EIO / a short read
    double mean_ms = 0, max_ms = 0;
  };
  Stats stats() const;  // call between gathers

 private:
  struct Seg {
    int fd = -1;
    uint64_t offset = 0;
    int64_t first = 0, rows = 0;
  };
  void work();
  void read_one(size_t i);
  const Seg *seg_of(int64_t id);  // null (and the job failed) for an id out of range
  // direct: the row's file offset and the aligned span [a, a + len) that holds it
  bool row_span(int64_t id, const Seg *&s, uint64_t &off, uint64_t &a, size_t &len);
  void read_direct(size_t i, uint8_t *bounce);
  void ring_open();
  void ring_close();
  void ring_submit();
  void ring_reap();
  // Claims the next row of job `job` (rows < n) into *row; false once that job has no row left or a later job began.
  [[nodiscard]] bool claim(uint64_t job, size_t n, size_t *row);

  std::vector<Seg> segs_;
  std::vector<std::string> paths_;
  int64_t rows_ = 0;
  size_t row_bytes_ = 0;
  bool direct_ = false;
  size_t slot_bytes_ = 0;  // direct: the largest aligned span of one row
  std::vector<uint8_t> ram_;  // load_to_ram: rows [0, rows_) back to back

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_job_, cv_done_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  // current job
  const int64_t *ids_ = nullptr;
  uint8_t *out_ = nullptr;
  size_t n_ = 0;  // the job's rows (written under mu_; a worker reads it when it takes the job)
  // The next row to read, tagged with its job: (job number << 32) | row. A worker only claims rows of the job it woke
  // for, so one that lags behind a finished gather can neither read a row of the next job nor count it as done there
  // (a shared plain counter let it do both: gather then returned before every row was written, or never woke).
  std::atomic<uint64_t> claim_{0};
  std::atomic<size_t> done_{0};
  std::atomic<bool> failed_{false};
  std::string error_;
  static constexpr int kRetries = 4;  // per read, pauses 4 / 8 / 16 / 32 ms
  std::atomic<uint64_t> retries_{0};
  // gather timing (written by the gathering thread only)
  double slow_ms_ = 50, gather_ms_ = 0, max_ms_ = 0;
  uint64_t gathers_ = 0, slow_ = 0;
  // pool: the job that start() keeps for finish()
  const int64_t *pending_ids_ = nullptr;
  uint8_t *pending_out_ = nullptr;
  size_t pending_n_ = 0;

  // io_uring (raw syscalls, so no liburing dependency), direct only
  int ring_fd_ = -1;
  void *sq_map_ = nullptr, *cq_map_ = nullptr, *sqe_map_ = nullptr;
  size_t sq_map_bytes_ = 0, cq_map_bytes_ = 0, sqe_map_bytes_ = 0;
  unsigned sq_entries_ = 0;
  unsigned *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  void *sqes_ = nullptr, *cqes_ = nullptr;
  uint8_t *bounce_ = nullptr;  // one slot of slot_bytes_ per ring entry
  std::vector<unsigned> free_slots_;
  size_t queued_ = 0, inflight_ = 0, reaped_ = 0;  // of the current ring job
};

}  // namespace xenithium:model
