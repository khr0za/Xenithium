#include "xenithium/arch/common/side_copy.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch {

SideCopy::SideCopy(Fabric &fab) : fab_(fab), lanes_(fab.size()) {
  for (size_t c = 0; c < fab.size(); ++c)
    for (int i = 0; i < kLanes; ++i) lanes_[c].push_back({.q = sycl::queue(fab.card_context(c), fab.device(c), sycl::property_list{sycl::property::queue::in_order()})});
}

SideCopy::~SideCopy() {
  for (auto &card : lanes_)
    for (Lane &l : card) {
      l.q.wait();
      if (l.staging) fab_.release(l.staging);
    }
}

void SideCopy::close() {
  std::unique_lock<std::mutex> lk(mu_);
  closed_ = true;
  cv_.notify_all();
  cv_.wait(lk, [&] { return std::ranges::none_of(lanes_, [](const auto &card) { return std::ranges::any_of(card, &Lane::busy); }); });
}

std::function<void()> SideCopy::fence() {
  std::vector<sycl::event> done;
  for (size_t c = 0; c < fab_.size(); ++c) done.push_back(fab_.compute(c).ext_oneapi_submit_barrier());
  return [done = std::move(done)]() mutable {
    for (sycl::event &e : done) e.wait_and_throw();
  };
}

void SideCopy::copy(int card, const std::vector<model::KvRun> &runs, char *host, bool read) {
  Lane *lane = nullptr;
  {
    std::unique_lock<std::mutex> lk(mu_);
    auto free = [&] {
      for (Lane &l : lanes_.at(static_cast<size_t>(card)))
        if (!l.busy) return &l;
      return static_cast<Lane *>(nullptr);
    };
    cv_.wait(lk, [&] { return closed_ || (lane = free()) != nullptr; });
    if (closed_) throw std::runtime_error("the server ends: no more copies");
    lane->busy = true;
    if (!lane->staging) lane->staging = static_cast<char *>(fab_.alloc_host(static_cast<size_t>(card), kStaging));
  }
  struct Release {  // also when a copy throws
    SideCopy &s;
    Lane *l;
    ~Release() {
      {
        std::lock_guard<std::mutex> lk(s.mu_);
        l->busy = false;
      }
      s.cv_.notify_all();
    }
  } release{*this, lane};
  size_t run = 0, at = 0;  // the next byte: runs[run], offset at
  while (run < runs.size()) {
    size_t n = 0;
    struct Part {
      char *dev;
      size_t off, bytes;
    };
    std::vector<Part> parts;
    while (run < runs.size() && n < kStaging) {
      const size_t b = std::min(kStaging - n, runs[run].bytes - at);
      parts.push_back({static_cast<char *>(runs[run].dev) + at, n, b});
      n += b;
      at += b;
      if (at == runs[run].bytes) ++run, at = 0;
    }
    if (!read) std::memcpy(lane->staging, host, n);
    for (const Part &p : parts) read ? lane->q.memcpy(lane->staging + p.off, p.dev, p.bytes) : lane->q.memcpy(p.dev, lane->staging + p.off, p.bytes);
    lane->q.wait_and_throw();
    if (read) std::memcpy(host, lane->staging, n);
    host += n;
  }
}

}  // namespace xenithium::arch
