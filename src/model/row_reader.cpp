#include "xenithium/model/row_reader.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

namespace xenithium::model {

namespace {

constexpr unsigned kRingEntries = 512;  // reads in flight at most (a 32-row step reads 512 rows)

int uring_setup(unsigned entries, io_uring_params *p) { return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p)); }
int uring_enter(int fd, unsigned submit, unsigned min_complete, unsigned flags) {
  return static_cast<int>(::syscall(__NR_io_uring_enter, fd, submit, min_complete, flags, nullptr, 0));
}

}  // namespace

RowReader::RowReader(std::vector<Segment> segs, size_t row_bytes, int threads) : row_bytes_(row_bytes) {
  if (row_bytes == 0) throw std::runtime_error("row reader: row_bytes is 0");
  std::map<std::string, int> fds;  // one descriptor per file
  for (auto &s : segs) {
    auto it = fds.find(s.path);
    if (it == fds.end()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("row reader: open " + s.path + ": " + std::strerror(errno));
      it = fds.emplace(s.path, fd).first;
      paths_.push_back(s.path);
    }
    segs_.push_back(Seg{it->second, s.offset, rows_, s.rows});
    rows_ += s.rows;
  }
  const char *u = std::getenv("XEN_PLE_URING");
  if (!(u && std::strcmp(u, "0") == 0)) ring_open();
  if (uring()) {
    for (const auto &[path, fd] : fds) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
  } else {
    for (int t = 1; t < std::max(1, threads); ++t) workers_.emplace_back([this] { work(); });
  }
  const char *w = std::getenv("XEN_PLE_WAKE_MS");
  const int wake_ms = w ? std::atoi(w) : 4;
  if (wake_ms > 0 && !segs_.empty()) {
    wake_fd_ = ::open(paths_[0].c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (wake_fd_ >= 0) waker_ = std::thread([this, wake_ms] { wake_loop(wake_ms); });
  }
}

// One aligned 4 KiB O_DIRECT read inside the first segment, at a pseudo-random row, each period.
void RowReader::wake_loop(int period_ms) {
  const Seg &s = segs_[0];
  const uint64_t lo = (s.offset + 4095) / 4096, blocks = static_cast<uint64_t>(s.rows) * row_bytes_ / 4096;
  void *buf = std::aligned_alloc(4096, 4096);
  uint64_t x = 0x9E3779B97F4A7C15ull;
  std::unique_lock<std::mutex> lk(wake_mu_);
  while (!cv_wake_.wait_for(lk, std::chrono::milliseconds(period_ms), [&] { return wake_stop_; })) {
    const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
    if (blocks < 2 || now - last_job_ns_.load(std::memory_order_relaxed) > 1'000'000'000) continue;
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    lk.unlock();
    (void)!::pread(wake_fd_, buf, 4096, static_cast<off_t>((lo + x % (blocks - 1)) * 4096));
    lk.lock();
  }
  std::free(buf);
}

RowReader::~RowReader() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_job_.notify_all();
  for (auto &t : workers_) t.join();
  {
    std::lock_guard<std::mutex> g(wake_mu_);
    wake_stop_ = true;
  }
  cv_wake_.notify_all();
  if (waker_.joinable()) waker_.join();
  if (wake_fd_ >= 0) ::close(wake_fd_);
  ring_close();
  std::vector<int> closed;
  for (const auto &s : segs_)
    if (std::find(closed.begin(), closed.end(), s.fd) == closed.end()) {
      ::close(s.fd);
      closed.push_back(s.fd);
    }
}

// The ring with cooperative task running: a miss's completion runs only when this thread enters
// the kernel (in finish), so no inter-processor interrupt lands on it while it submits GPU work.
// Without io_uring (an old kernel, io_uring_disabled) the reader keeps the thread pool.
void RowReader::ring_open() {
  io_uring_params p{};
  p.flags = IORING_SETUP_COOP_TASKRUN;
  int fd = uring_setup(kRingEntries, &p);
  if (fd < 0 && errno == EINVAL) {  // kernels before 5.19
    p = io_uring_params{};
    fd = uring_setup(kRingEntries, &p);
  }
  if (fd < 0) return;
  ring_fd_ = fd;
  sq_entries_ = p.sq_entries;
  cq_entries_ = p.cq_entries;
  sq_map_bytes_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  cq_map_bytes_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
  if (single) sq_map_bytes_ = cq_map_bytes_ = std::max(sq_map_bytes_, cq_map_bytes_);
  sq_map_ = ::mmap(nullptr, sq_map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
  cq_map_ = single ? sq_map_ : ::mmap(nullptr, cq_map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
  sqe_map_bytes_ = p.sq_entries * sizeof(io_uring_sqe);
  sqe_map_ = ::mmap(nullptr, sqe_map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
  if (sq_map_ == MAP_FAILED || cq_map_ == MAP_FAILED || sqe_map_ == MAP_FAILED) {
    const std::string e = std::strerror(errno);
    ring_close();
    throw std::runtime_error("row reader: io_uring mmap: " + e);
  }
  auto *sq = static_cast<uint8_t *>(sq_map_);
  auto *cq = static_cast<uint8_t *>(cq_map_);
  sq_head_ = reinterpret_cast<unsigned *>(sq + p.sq_off.head);
  sq_tail_ = reinterpret_cast<unsigned *>(sq + p.sq_off.tail);
  sq_mask_ = reinterpret_cast<unsigned *>(sq + p.sq_off.ring_mask);
  sq_array_ = reinterpret_cast<unsigned *>(sq + p.sq_off.array);
  cq_head_ = reinterpret_cast<unsigned *>(cq + p.cq_off.head);
  cq_tail_ = reinterpret_cast<unsigned *>(cq + p.cq_off.tail);
  cq_mask_ = reinterpret_cast<unsigned *>(cq + p.cq_off.ring_mask);
  sqes_ = sqe_map_;
  cqes_ = cq + p.cq_off.cqes;
}

void RowReader::ring_close() {
  if (sqe_map_ && sqe_map_ != MAP_FAILED) ::munmap(sqe_map_, sqe_map_bytes_);
  if (cq_map_ && cq_map_ != MAP_FAILED && cq_map_ != sq_map_) ::munmap(cq_map_, cq_map_bytes_);
  if (sq_map_ && sq_map_ != MAP_FAILED) ::munmap(sq_map_, sq_map_bytes_);
  sq_map_ = cq_map_ = sqe_map_ = nullptr;
  if (ring_fd_ >= 0) ::close(ring_fd_);
  ring_fd_ = -1;
}

const RowReader::Seg *RowReader::seg_of(int64_t id) {
  if (id < 0 || id >= rows_) {
    if (!failed_.exchange(true)) error_ = "row reader: id " + std::to_string(id) + " out of range";
    return nullptr;
  }
  // Segments are few (one per table shard); binary search by first row.
  size_t lo = 0, hi = segs_.size();
  while (hi - lo > 1) {
    const size_t mid = (lo + hi) / 2;
    if (segs_[mid].first <= id) lo = mid;
    else hi = mid;
  }
  return &segs_[lo];
}

// Row i from byte `got` on, with pread (the pool's read; the tail of a short ring read).
void RowReader::read_rest(size_t i, size_t got) {
  const int64_t id = ids_[i];
  const Seg *s = seg_of(id);
  if (!s) return;
  const uint64_t off = s->offset + static_cast<uint64_t>(id - s->first) * row_bytes_;
  uint8_t *dst = out_ + i * row_bytes_;
  while (got < row_bytes_) {
    const ssize_t r = ::pread(s->fd, dst + got, row_bytes_ - got, static_cast<off_t>(off + got));
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      if (!failed_.exchange(true)) error_ = "row reader: short read of row " + std::to_string(id);
      return;
    }
    got += static_cast<size_t>(r);
  }
}

void RowReader::read_one(size_t i) { read_rest(i, 0); }

// Queues the job's next reads (at most kRingEntries in flight) and submits them. Page-cache hits
// complete inside the enter call.
void RowReader::ring_submit() {
  const size_t n = n_.load(std::memory_order_relaxed);
  unsigned tail = *sq_tail_, added = 0;
  while (queued_ < n && inflight_ + added < sq_entries_) {
    const size_t i = queued_++;
    const Seg *s = seg_of(ids_[i]);
    if (!s) {
      ++reaped_;  // counted as done; finish() throws
      continue;
    }
    const unsigned idx = tail & *sq_mask_;
    auto *e = static_cast<io_uring_sqe *>(sqes_) + idx;
    std::memset(e, 0, sizeof *e);
    e->opcode = IORING_OP_READ;
    e->fd = s->fd;
    e->off = s->offset + static_cast<uint64_t>(ids_[i] - s->first) * row_bytes_;
    e->addr = reinterpret_cast<uint64_t>(out_ + i * row_bytes_);
    e->len = static_cast<unsigned>(row_bytes_);
    e->user_data = i;
    sq_array_[idx] = idx;
    ++tail;
    ++added;
  }
  if (!added) return;
  __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
  inflight_ += added;
  for (unsigned left = added; left;) {
    const int r = uring_enter(ring_fd_, left, 0, 0);
    if (r < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
      throw std::runtime_error(std::string("row reader: io_uring submit: ") + std::strerror(errno));
    }
    left -= static_cast<unsigned>(r);
  }
}

size_t RowReader::ring_reap() {
  unsigned head = *cq_head_;
  const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
  size_t got = 0;
  for (; head != tail; ++head, ++got) {
    const auto &c = static_cast<const io_uring_cqe *>(cqes_)[head & *cq_mask_];
    const size_t i = static_cast<size_t>(c.user_data);
    if (c.res < 0) {
      if (!failed_.exchange(true)) error_ = "row reader: read of row " + std::to_string(ids_[i]) + ": " + std::strerror(-c.res);
    } else if (static_cast<size_t>(c.res) < row_bytes_) {
      read_rest(i, static_cast<size_t>(c.res));
    }
  }
  __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
  inflight_ -= got;
  reaped_ += got;
  return got;
}

void RowReader::work() {
  uint64_t seen = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_job_.wait(lk, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
    }
    size_t mine = 0;
    for (size_t i; (i = next_.fetch_add(1)) < n_;) {
      read_one(i);
      ++mine;
    }
    if (mine && done_.fetch_add(mine) + mine == n_.load()) {
      std::lock_guard<std::mutex> g(mu_);
      cv_done_.notify_all();
    }
  }
}

void RowReader::pool_gather() {
  const size_t n = n_.load();
  {
    std::lock_guard<std::mutex> g(mu_);
    next_ = 0;
    done_ = 0;
    ++gen_;
  }
  cv_job_.notify_all();
  size_t mine = 0;
  for (size_t i; (i = next_.fetch_add(1)) < n;) {
    read_one(i);
    ++mine;
  }
  done_.fetch_add(mine);
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return done_.load() >= n; });
    n_ = 0;  // late workers see no work for this generation
  }
}

void RowReader::start(const int64_t *ids, size_t n, uint8_t *out) {
  last_job_ns_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
  ids_ = ids;
  out_ = out;
  n_ = n;
  failed_ = false;
  queued_ = inflight_ = reaped_ = 0;
  if (uring() && n) ring_submit();
}

// The ring: spin until every read is reaped. Each empty pass enters the kernel, which runs the
// misses' completions (cooperative task running) and keeps this core out of deep idle states.
void RowReader::finish() {
  const size_t n = n_.load();
  if (n == 0) return;
  if (!uring()) {
    pool_gather();
  } else {
    for (;;) {
      ring_reap();
      if (reaped_ >= n) break;
      ring_submit();
      if (uring_enter(ring_fd_, 0, 0, IORING_ENTER_GETEVENTS) < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY)
        throw std::runtime_error(std::string("row reader: io_uring wait: ") + std::strerror(errno));
    }
    n_ = 0;
  }
  if (failed_) throw std::runtime_error(error_);
}

void RowReader::drop_cache() const {
  for (const auto &s : segs_) {
    (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
  }
}

}  // namespace xenithium::model
