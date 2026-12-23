// Changed by khr0za.
#include "xenithium/rt/fabric.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>

#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "dispatch.hpp"
#include "xenithium/rt/card.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium {

// The allocator can pin the pages inside zeMemAllocHost. Apply the NUMA
// preference before entering the driver. Never migrate DMA mappings later.
namespace {
class LocalAllocation {
 public:
  explicit LocalAllocation(int node) {
    if (node < 0 || node >= bits) return;
    if (syscall(SYS_get_mempolicy, &mode_, &mask_, bits, nullptr, 0) == 0) {
      const unsigned long local = 1ul << node;
      policy_ = syscall(SYS_set_mempolicy, MPOL_PREFERRED, &local, bits) == 0;
    }
    // Container filters can disallow memory policy calls but permit affinity.
    if (!policy_ && sched_getaffinity(0, sizeof(cpus_), &cpus_) == 0)
      pinned_ = rt::pin_cpu(rt::local_cpu(cpus_, node));
  }
  ~LocalAllocation() {
    if (policy_) syscall(SYS_set_mempolicy, mode_, &mask_, bits);
    if (pinned_) sched_setaffinity(0, sizeof(cpus_), &cpus_);
  }
  bool active() const { return policy_ || pinned_; }

 private:
  static constexpr int bits = sizeof(unsigned long) * 8;
  int mode_ = 0;
  unsigned long mask_ = 0;
  cpu_set_t cpus_{};
  bool policy_ = false, pinned_ = false;
};
}  // namespace

struct Fabric::Replay {
  std::once_flag start;
  std::atomic<bool> pending{false};
  std::vector<std::optional<sycl::event>> events;
  std::optional<rt::DispatchPool> pool;
};

sycl::property_list Fabric::queue_props(bool profiling) {
  if (profiling) return sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
  return sycl::property_list{sycl::property::queue::in_order()};
}

Fabric::Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling)
    : ranks_(std::move(ranks)), profiling_(profiling), replay_(std::make_shared<Replay>()) {
  // one device = a single-card deployment (no peer link: alloc_mailbox makes nothing resident elsewhere)
  if (ranks_.empty()) throw std::runtime_error("fabric: no device");
  for (size_t r : ranks_)  // e.g. TP2 on a one-card host: name it, not an out_of_range from the device table
    if (r >= loader.size())
      throw std::runtime_error("fabric: device " + std::to_string(r) + " requested, " + std::to_string(loader.size()) + " visible (" +
                               std::to_string(ranks_.size()) + " card(s) needed)");

  // name every card (and refuse a bad XEN_EMU_CARD / XEN_LAUNCH_PROFILE) before anything is allocated on it
  std::vector<l0::DeviceInfo> infos;
  for (size_t r : ranks_) {
    infos.push_back(loader.info(r));
    rt::log_card(r, infos.back());
    nodes_.push_back(rt::card_node(r, infos.back().pci_bdf()));
  }
  const rt::FabricProfile profile = rt::resolve_fabric(infos);
  pair_rows_ = profile.pair_rows;

  for (size_t r : ranks_) {
    devs_.push_back(loader.device(r));
    sdevs_.push_back(find_sycl_device(loader.device(r)));
  }
  for (size_t i = 0; i < sdevs_.size(); ++i) rt::install_launch_profile(sdevs_[i], profile.per_card[i]);

  // One SYCL context over all ranks (the only way a kernel may later touch a
  // peer-written buffer); Level Zero borrows its native handle.
  sctx_ = std::make_unique<sycl::context>(sdevs_);
  ctx_ = l0::Context::borrow(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_));

  // One SYCL context per card over that same native context (see card_context in the header: the runtime's fast kernel
  // cache leaks host RAM on every launch when one SYCL context holds both cards). A one-card fabric keeps sctx_.
  const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_);
  cctx_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    if (sdevs_.size() == 1) {
      cctx_.push_back(*sctx_);
    } else {
      cctx_.push_back(sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
          {native, {sdevs_[i]}, sycl::ext::oneapi::level_zero::ownership::keep}));
    }
  }

  const sycl::property_list props = queue_props(profiling_);
  compute_.reserve(sdevs_.size());
  copy_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    compute_.emplace_back(cctx_[i], sdevs_[i], props);
    const l0::QueueFamily fam = l0::query_queue_families(devs_[i]);
    copy_.emplace_back(ctx_.handle(), devs_[i], static_cast<uint32_t>(fam.copy), "copy");
  }
}

Fabric::Fabric(Fabric &parent, size_t first, size_t count)
    : profiling_(parent.profiling()), sctx_(std::make_unique<sycl::context>(parent.sycl_context())),
      ctx_(l0::Context::borrow(parent.ze_context())), replay_(std::make_shared<Replay>()) {
  if (!count || first >= parent.size() || count > parent.size() - first) throw std::invalid_argument("fabric: invalid rank range");
  if (count == parent.size()) pair_rows_ = parent.pair_rows_;  // (a pair inside a larger fabric halves its rows)
  for (size_t r = first; r < first + count; ++r) {
    ranks_.push_back(parent.rank_index(r));
    nodes_.push_back(parent.nodes_[r]);
    devs_.push_back(parent.ze_device(r));
    sdevs_.push_back(parent.device(r));
    cctx_.push_back(parent.card_context(r));
    compute_.push_back(parent.compute(r));
    const auto fam = l0::query_queue_families(devs_.back());
    copy_.emplace_back(ctx_.handle(), devs_.back(), static_cast<uint32_t>(fam.copy), "copy");
  }
}

void *Fabric::alloc(size_t r, size_t bytes) {
  void *p = ctx_.alloc(bytes, l0::MemKind::Device, devs_.at(r));
  // a refusal is no error here: the buffer then becomes resident at its first use, as it would without the call
  (void)zeContextMakeMemoryResident(ctx_.handle(), devs_[r], p, bytes);
  return p;
}

void *Fabric::alloc_host(size_t r, size_t bytes, l0::MemKind kind) {
  LocalAllocation policy(nodes_.at(r));
  void *p = ctx_.alloc(bytes, kind, nullptr);
  // Fault lazy pages under the same preference before the caller initializes them.
  if (policy.active())
    for (size_t i = 0; i < bytes; i += 4096) static_cast<volatile unsigned char *>(p)[i] = 0;
  return p;
}

void Fabric::replay(std::span<const Graph> graphs) {
  if (graphs.size() != size()) throw std::invalid_argument("fabric: expected one graph per rank");
  // Keep graph ownership and the in-order memcpy dependencies in SYCL.
  // The model owns this submit / lookahead / wait sequence for its TP group.
  std::call_once(replay_->start, [this] {
    replay_->events.resize(size());
    replay_->pool.emplace(nodes_);
  });
  replay_->pool->run([&](size_t r) { replay_->events[r] = compute_[r].ext_oneapi_graph(graphs[r]); });
  replay_->pending.store(true, std::memory_order_release);
}

void Fabric::wait_compute() {
  if (!replay_->pending.exchange(false, std::memory_order_acquire)) {
    for (auto &q : compute_) q.wait_and_throw();
    return;
  }
  replay_->pool->run([this](size_t r) {
    auto &event = replay_->events[r];
    if (event && rt::spin_budget_us()) {
      const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(rt::spin_budget_us());
      while (event->get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
        if (std::chrono::steady_clock::now() >= until) break;
        for (int i = 0; i < 32; ++i) rt::spin_pause();
      }
    }
    event.reset();
    compute_[r].wait_and_throw();
  });
}

void *Fabric::alloc_mailbox(size_t r, size_t bytes, bool host_mailbox) {
  if (host_mailbox) {
    void *p = alloc_host(r, bytes);
    try {
      mail_.push_back({p, bytes});
    } catch (...) {
      ctx_.free(p);
      throw;
    }
    return p;
  }
  // XEN_UNCOMPRESSED=peer (diagnostic): the memory the other cards write is allocated as not compressible
  static const bool plain = util::env_text("XEN_UNCOMPRESSED") == "peer";
  void *p = ctx_.alloc(bytes, l0::MemKind::Device, devs_.at(r), plain);
  (void)zeContextMakeMemoryResident(ctx_.handle(), devs_[r], p, bytes);  // (as alloc)
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r) continue;
    if (zeContextMakeMemoryResident(ctx_.handle(), devs_[o], p, bytes) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeContextMakeMemoryResident failed for a mailbox");
    }
  }
  if (devs_.size() > 1) {  // the export (header): after the residency, as measured
    ze_ipc_mem_handle_t h{};
    if (zeMemGetIpcHandle(ctx_.handle(), p, &h) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeMemGetIpcHandle failed for a mailbox");
    }
    exported_.emplace(p, h);
  }
  return p;
}

void Fabric::ready_for_peer_copies(size_t r, std::span<void *const> ps) {
  compute(r).wait();
  const auto free_line = [this](void *line) { release(line); };
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r) continue;
    // a line on the copying card: each p's first bytes go there and come back unchanged (in order on q)
    const std::unique_ptr<void, decltype(free_line)> line(alloc(o, kPeerCopyReadyBytes), free_line);
    sycl::queue &q = compute(o);
    for (void *p : ps) {
      q.memcpy(line.get(), p, kPeerCopyReadyBytes);
      q.memcpy(p, line.get(), kPeerCopyReadyBytes);
    }
    q.wait();
  }
}

void Fabric::release(void *ptr) {
  std::erase_if(mail_, [ptr](const HostMail &m) { return m.ptr == ptr; });
  if (auto it = exported_.find(ptr); it != exported_.end()) {
    (void)zeMemPutIpcHandle(ctx_.handle(), it->second);
    exported_.erase(it);
  }
  ctx_.free(ptr);
}

void Fabric::drain() {
  for (size_t r = 0; r < compute_.size(); ++r) {
    compute_[r].wait();
    copy_[r].wait();
  }
}

void Fabric::mail_seal() {
  for (HostMail &m : mail_) {
    if (m.sealed) continue;
    const auto *base = static_cast<const std::byte *>(m.ptr);
    bool uniform = m.bytes >= sizeof(m.fill) && m.bytes % sizeof(m.fill) == 0;
    if (uniform) std::memcpy(&m.fill, base, sizeof(m.fill));
    for (size_t at = sizeof(m.fill); uniform && at < m.bytes; at += sizeof(m.fill))
      uniform = std::memcmp(base + at, &m.fill, sizeof(m.fill)) == 0;
    if (!uniform) m.image.assign(base, base + m.bytes);
    m.sealed = true;
  }
}

void Fabric::mail_restore() {
  for (const HostMail &m : mail_) {
    if (!m.sealed) continue;
    if (m.image.empty())
      std::fill_n(static_cast<uint32_t *>(m.ptr), m.bytes / sizeof(m.fill), m.fill);
    else
      std::memcpy(m.ptr, m.image.data(), m.bytes);
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool Fabric::can_access(size_t from, size_t to) const {
  ze_bool_t can = 0;
  if (zeDeviceCanAccessPeer(ze_device(from), ze_device(to), &can) != ZE_RESULT_SUCCESS) return false;
  return can != 0;
}

uint32_t Fabric::p2p_flags(size_t from, size_t to) const {
  ze_device_p2p_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES;
  if (zeDeviceGetP2PProperties(ze_device(from), ze_device(to), &props) != ZE_RESULT_SUCCESS) return 0;
  return props.flags;
}

}  // namespace xenithium
