// Changed by khr0za.
#include "xenithium/model/row_reader.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace xenithium::model {

namespace {
// RowReader::claim_ packs the job number above the row index (a gather's rows fit 32 bits)
constexpr int kJobShift = 32;
constexpr uint64_t kRowMask = (uint64_t{1} << kJobShift) - 1;

constexpr size_t kAlign = 4096;  // O_DIRECT offset, length and buffer alignment
constexpr unsigned kRingEntries = 512;  // reads in flight at most

int uring_setup(unsigned entries, io_uring_params *p) { return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p)); }
int uring_enter(int fd, unsigned submit, unsigned min_complete, unsigned flags) {
  return static_cast<int>(::syscall(__NR_io_uring_enter, fd, submit, min_complete, flags, nullptr, 0));
}
}  // namespace

RowReader::RowReader(std::vector<Segment> segs, size_t row_bytes, int threads, bool direct)
    : row_bytes_(row_bytes), direct_(direct) {
  if (row_bytes == 0) throw std::runtime_error("row reader: row_bytes is 0");
  slot_bytes_ = (row_bytes + 2 * kAlign - 2) / kAlign * kAlign;
  std::map<std::string, int> fds;  // one descriptor per file
  for (auto &s : segs) {
    auto it = fds.find(s.path);
    if (it == fds.end()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
      if (fd < 0) throw std::runtime_error("row reader: open " + s.path + ": " + std::strerror(errno));
      // random rows: no readahead (a 128 KiB window per 128 B row fills the page cache with neighbours and, under host
      // memory pressure, evicts the rows that repeat)
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
      it = fds.emplace(s.path, fd).first;
      paths_.push_back(s.path);
    }
    segs_.push_back(Seg{it->second, s.offset, rows_, s.rows});
    rows_ += s.rows;
  }
  if (direct_) ring_open();
  if (uring()) {
    bounce_ = static_cast<uint8_t *>(std::aligned_alloc(kAlign, sq_entries_ * slot_bytes_));
    for (unsigned k = sq_entries_; k-- > 0;) free_slots_.push_back(k);
  } else {
    for (int t = 1; t < std::max(1, threads); ++t) workers_.emplace_back([this] { work(); });
  }
}

RowReader::~RowReader() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_job_.notify_all();
  for (auto &t : workers_) t.join();
  ring_close();
  std::free(bounce_);
  std::vector<int> closed;
  for (const auto &s : segs_)
    if (std::find(closed.begin(), closed.end(), s.fd) == closed.end()) {
      ::close(s.fd);
      closed.push_back(s.fd);
    }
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

bool RowReader::row_span(int64_t id, const Seg *&s, uint64_t &off, uint64_t &a, size_t &len) {
  s = seg_of(id);
  if (!s) return false;
  off = s->offset + static_cast<uint64_t>(id - s->first) * row_bytes_;
  a = off / kAlign * kAlign;
  len = (off + row_bytes_ - a + kAlign - 1) / kAlign * kAlign;
  return true;
}

// Row i with pread of its aligned span into `bounce` (slot_bytes_, aligned). A read that ends at the end of the file is
// short, which is fine when it holds the row.
void RowReader::read_direct(size_t i, uint8_t *bounce) {
  const Seg *s;
  uint64_t off, a;
  size_t len;
  if (!row_span(ids_[i], s, off, a, len)) return;
  const size_t need = off - a + row_bytes_;
  size_t got = 0;
  while (got < need) {
    const ssize_t r = ::pread(s->fd, bounce + got, len - got, static_cast<off_t>(a + got));
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      if (!failed_.exchange(true)) error_ = "row reader: short direct read of row " + std::to_string(ids_[i]);
      return;
    }
    got += static_cast<size_t>(r);
  }
  std::memcpy(out_ + i * row_bytes_, bounce + (off - a), row_bytes_);
}

void RowReader::read_one(size_t i) {
  if (direct_) {
    thread_local std::unique_ptr<uint8_t, decltype(&std::free)> buf{nullptr, &std::free};
    thread_local size_t buf_bytes = 0;
    if (buf_bytes < slot_bytes_) {
      buf.reset(static_cast<uint8_t *>(std::aligned_alloc(kAlign, slot_bytes_)));
      buf_bytes = slot_bytes_;
    }
    return read_direct(i, buf.get());
  }
  const int64_t id = ids_[i];
  const Seg *s = seg_of(id);
  if (!s) return;
  const uint64_t off = s->offset + static_cast<uint64_t>(id - s->first) * row_bytes_;
  uint8_t *dst = out_ + i * row_bytes_;
  size_t got = 0;
  int tries = 0;
  while (got < row_bytes_) {
    const ssize_t r = ::pread(s->fd, dst + got, row_bytes_ - got, static_cast<off_t>(off + got));
    if (r <= 0) {
      const int e = r < 0 ? errno : 0;
      if (e == EINTR) continue;
      // transient failures (EAGAIN / EIO under memory pressure or a drive hiccup, a short read at a busy moment): a few
      // retries with a growing pause before the gather fails
      if (++tries <= kRetries) {
        retries_.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(2 << tries));
        continue;
      }
      if (!failed_.exchange(true))
        error_ = "row reader: " + std::string(r < 0 ? std::strerror(e) : "short read") + " on row " + std::to_string(id) + " after " +
                 std::to_string(kRetries) + " retries";
      return;
    }
    got += static_cast<size_t>(r);
  }
}

// The ring runs with cooperative task running: a read's completion work runs only when this thread enters the kernel
// (in finish), so no inter-processor interrupt lands on it while it submits GPU work.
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

// Queues the job's next reads (at most the ring's entries in flight) and submits them.
void RowReader::ring_submit() {
  unsigned tail = *sq_tail_, added = 0;
  while (queued_ < n_ && inflight_ + added < sq_entries_) {
    const size_t i = queued_++;
    const Seg *s;
    uint64_t off, a;
    size_t len;
    if (!row_span(ids_[i], s, off, a, len)) {
      ++reaped_;  // counted as done; finish() throws
      continue;
    }
    const unsigned slot = free_slots_.back();
    free_slots_.pop_back();
    const unsigned idx = tail & *sq_mask_;
    auto *e = static_cast<io_uring_sqe *>(sqes_) + idx;
    std::memset(e, 0, sizeof *e);
    e->opcode = IORING_OP_READ;
    e->fd = s->fd;
    e->off = a;
    e->len = static_cast<unsigned>(len);
    e->addr = reinterpret_cast<uint64_t>(bounce_ + slot * slot_bytes_);
    e->user_data = static_cast<uint64_t>(slot) << 32 | i;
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

void RowReader::ring_reap() {
  unsigned head = *cq_head_;
  const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
  size_t got = 0;
  for (; head != tail; ++head, ++got) {
    const auto &c = static_cast<const io_uring_cqe *>(cqes_)[head & *cq_mask_];
    const size_t i = static_cast<size_t>(c.user_data & 0xffffffffu);
    const unsigned slot = static_cast<unsigned>(c.user_data >> 32);
    uint8_t *b = bounce_ + slot * slot_bytes_;
    const Seg *s;
    uint64_t off, a;
    size_t len;
    if (c.res < 0) {
      if (!failed_.exchange(true)) error_ = "row reader: read of row " + std::to_string(ids_[i]) + ": " + std::strerror(-c.res);
    } else if (row_span(ids_[i], s, off, a, len) && static_cast<size_t>(c.res) >= off - a + row_bytes_) {
      std::memcpy(out_ + i * row_bytes_, b + (off - a), row_bytes_);
    } else {
      read_direct(i, b);  // a short read: the rest with pread
    }
    free_slots_.push_back(slot);
  }
  __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
  inflight_ -= got;
  reaped_ += got;
}

void RowReader::work() {
  uint64_t seen = 0;
  for (;;) {
    size_t n = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_job_.wait(lk, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      n = n_;
    }
    size_t mine = 0;
    for (size_t i = 0; claim(seen, n, &i);) {
      read_one(i);
      ++mine;
    }
    if (mine && done_.fetch_add(mine) + mine == n) {
      std::lock_guard<std::mutex> g(mu_);
      cv_done_.notify_all();
    }
  }
}

bool RowReader::claim(uint64_t job, size_t n, size_t *row) {
  const uint64_t tag = job << kJobShift;
  uint64_t c = claim_.load();
  while ((c & ~kRowMask) == tag && (c & kRowMask) < n)
    if (claim_.compare_exchange_weak(c, c + 1)) {
      *row = static_cast<size_t>(c & kRowMask);
      return true;
    }
  return false;
}

void RowReader::gather(const int64_t *ids, size_t n, uint8_t *out) {
  if (n == 0) return;
  if (!ram_.empty()) {  // the table in RAM: copies on the caller, no pool wake-up
    for (size_t i = 0; i < n; ++i) {
      if (ids[i] < 0 || ids[i] >= rows_) throw std::runtime_error("row reader: id " + std::to_string(ids[i]) + " out of range");
      std::memcpy(out + i * row_bytes_, ram_.data() + static_cast<size_t>(ids[i]) * row_bytes_, row_bytes_);
    }
    return;
  }
  if (uring()) {
    start(ids, n, out);
    return finish();
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (n > kRowMask) throw std::runtime_error("row reader: " + std::to_string(n) + " rows in one gather (at most 2^32 - 1)");
  uint64_t job = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ids_ = ids;
    out_ = out;
    n_ = n;
    done_ = 0;
    failed_ = false;
    job = ++gen_;
    claim_ = job << kJobShift;
  }
  cv_job_.notify_all();
  size_t mine = 0;
  for (size_t i = 0; claim(job, n, &i);) {
    read_one(i);
    ++mine;
  }
  done_.fetch_add(mine);
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return done_.load() >= n; });
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ++gathers_;
  gather_ms_ += ms;
  max_ms_ = std::max(max_ms_, ms);
  if (ms >= slow_ms_) {
    ++slow_;
    // a slow gather is what makes a card's wait for the step's rows time out: say so (at most once per 64 slow ones)
    if ((slow_ - 1) % 64 == 0)
      std::fprintf(stderr, "row reader: slow gather, %zu rows in %.1f ms (%llu slow of %llu gathers, %llu retried reads, worst %.1f ms)\n", n, ms,
                   static_cast<unsigned long long>(slow_), static_cast<unsigned long long>(gathers_),
                   static_cast<unsigned long long>(retries_.load()), max_ms_);
  }
  if (failed_) throw std::runtime_error(error_);
}

size_t RowReader::gather_distinct(const int64_t *ids, size_t n, uint8_t *out) {
  // (row id << kPlaceBits | place, sorted: equal rows side by side; a run's row is read once)
  constexpr int kPlaceBits = 24;
  constexpr uint64_t kPlaceMask = (uint64_t{1} << kPlaceBits) - 1;
  if (n < kDistinctMinRows || n > kPlaceMask || !ram_.empty()) {  // (in RAM: a copy per place costs less than the sort)
    gather(ids, n, out);
    return n;
  }
  std::vector<uint64_t> key(n);
  for (size_t i = 0; i < n; ++i) key[i] = static_cast<uint64_t>(ids[i]) << kPlaceBits | i;
  std::sort(key.begin(), key.end());
  std::vector<int64_t> distinct;
  distinct.reserve(n);
  std::vector<uint32_t> row_of(n);  // place -> its row's index in distinct
  for (const uint64_t k : key) {
    const auto id = static_cast<int64_t>(k >> kPlaceBits);
    if (distinct.empty() || distinct.back() != id) distinct.push_back(id);
    row_of[k & kPlaceMask] = static_cast<uint32_t>(distinct.size() - 1);
  }
  if (distinct.size() == n) {  // nothing repeats: read in place
    gather(ids, n, out);
    return n;
  }
  std::vector<uint8_t> rows(distinct.size() * row_bytes_);
  gather(distinct.data(), distinct.size(), rows.data());
  for (size_t i = 0; i < n; ++i) std::memcpy(out + i * row_bytes_, rows.data() + static_cast<size_t>(row_of[i]) * row_bytes_, row_bytes_);
  return distinct.size();
}

RowReader::Stats RowReader::stats() const {
  Stats st;
  st.gathers = gathers_, st.slow = slow_, st.retries = retries_.load();
  st.mean_ms = gathers_ ? gather_ms_ / static_cast<double>(gathers_) : 0;
  st.max_ms = max_ms_;
  return st;
}

void RowReader::start(const int64_t *ids, size_t n, uint8_t *out) {
  if (!uring()) {
    pending_ids_ = ids, pending_out_ = out, pending_n_ = n;
    return;
  }
  ids_ = ids;
  out_ = out;
  n_ = n;
  failed_ = false;
  queued_ = inflight_ = reaped_ = 0;
  if (n) ring_submit();
}

// The ring: spin until every read is reaped. Each empty pass enters the kernel, which runs the completions
// (cooperative task running).
void RowReader::finish() {
  if (!uring()) {
    const size_t n = pending_n_;
    pending_n_ = 0;
    return gather(pending_ids_, n, pending_out_);
  }
  if (n_ == 0) return;
  for (;;) {
    ring_reap();
    if (reaped_ >= n_) break;
    ring_submit();
    if (uring_enter(ring_fd_, 0, 0, IORING_ENTER_GETEVENTS) < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY)
      throw std::runtime_error(std::string("row reader: io_uring wait: ") + std::strerror(errno));
  }
  n_ = 0;
  if (failed_) throw std::runtime_error(error_);
}

void RowReader::load_to_ram() {
  if (!ram_.empty()) return;
  if (direct_) throw std::runtime_error("row reader: a direct reader does not load its table into RAM");
  std::vector<uint8_t> ram(static_cast<size_t>(rows_) * row_bytes_);
  struct Piece {  // <= 64 MiB of one segment
    int fd;
    uint64_t off;
    size_t len;
    uint8_t *dst;
  };
  std::vector<Piece> pieces;
  constexpr size_t kPiece = size_t{64} << 20;
  for (const auto &s : segs_) {
    const size_t bytes = static_cast<size_t>(s.rows) * row_bytes_;
    for (size_t at = 0; at < bytes; at += kPiece)
      pieces.push_back({s.fd, s.offset + at, std::min(kPiece, bytes - at), ram.data() + static_cast<size_t>(s.first) * row_bytes_ + at});
  }
  std::atomic<size_t> next{0};
  std::atomic<bool> bad{false};
  auto run = [&] {
    for (size_t k; !bad && (k = next.fetch_add(1)) < pieces.size();) {
      const Piece &p = pieces[k];
      for (size_t got = 0; got < p.len;) {
        const ssize_t r = ::pread(p.fd, p.dst + got, p.len - got, static_cast<off_t>(p.off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
          bad = true;
          break;
        }
        got += static_cast<size_t>(r);
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < threads(); ++t) pool.emplace_back(run);
  for (auto &t : pool) t.join();
  if (bad) throw std::runtime_error("row reader: short read loading the table into RAM");
  ram_ = std::move(ram);
}

void RowReader::drop_cache() const {
  for (const auto &s : segs_) {
    (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
  }
}

}  // namespace xenithium:model
