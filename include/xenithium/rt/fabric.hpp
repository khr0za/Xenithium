// Xenithium · one Level Zero context over several cards.
// The all-reduce needs this and nothing else does: Level Zero only permits a
// peer copy between devices that share a context, and the design's wire is a peer
// write into the other card's mailbox plus a reduce fused into the local kernel.
#pragma once

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "xenithium/rt/l0.hpp"

namespace xenithium {

class Fabric {
 public:
  // profiling: the compute queues record event timestamps (probes and tests read them). Servers pass false unless a
  // profile is requested: every submit to a profiling queue costs extra host time.
  Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling = true);
  bool profiling() const { return profiling_; }
  // the property list of a compute queue (in order, plus profiling when on); side queues of a model take the same
  static sycl::property_list queue_props(bool profiling);

  size_t size() const { return ranks_.size(); }
  size_t rank_index(size_t r) const { return ranks_.at(r); }
  ze_device_handle_t ze_device(size_t r) const { return devs_.at(r); }
  ze_context_handle_t ze_context() const { return ctx_.handle(); }
  // The SYCL context over every card: Level Zero borrows its native handle (allocations, peer residency). Queues do not
  // use it: they take card_context(r).
  sycl::context &sycl_context() { return *sctx_; }
  // The SYCL context of card r's queues: made from the same native Level Zero context (so USM and peer-resident mailboxes
  // are shared), holding only card r. With one SYCL context over both cards the oneAPI 2026.1 / 2026.2 runtime's fast
  // kernel cache misses on every launch of a kernel that runs on both cards, and every miss appends an entry it never
  // frees (KernelProgramCache:saveKernel), so the host RAM grows without bound. Every queue of card r (compute, side,
  // snapshot, graphs) must use this context: a queue on sycl_context brings the leak back and its events would cross
  // contexts.
  sycl::context &card_context(size_t r) { return cctx_.at(r); }
  sycl::device &device(size_t r) { return sdevs_.at(r); }
  sycl::queue &compute(size_t r) { return compute_.at(r); }
  l0::Queue &copy(size_t r) { return copy_.at(r); }

  void *alloc(size_t r, size_t bytes) { return ctx_.alloc(bytes, l0::MemKind::Device, devs_.at(r)); }
  void *alloc_host(size_t bytes, l0::MemKind kind = l0::MemKind::Host) { return ctx_.alloc(bytes, kind, nullptr); }
  // Device memory on rank r that kernels on the other ranks may also store to / load
  // from: made resident on every rank. Without it a peer kernel access faults and the
  // device is lost. Mailboxes only: peer residency may mirror the buffer
  // into host RAM (compute-runtime #968), so keep these small.
  void *alloc_mailbox(size_t r, size_t bytes);
  // Readies device memory of rank r (from alloc, at least kPeerCopyReadyBytes) for copies that the other ranks' queues
  // make into it (the four-card copy path, kernels/comm/wire.hpp). The first copy a card makes into another card's
  // plain allocation has the runtime export it, import and bind it on the copying card, and the host blocks until the
  // owner card's queue is idle; in a step the owner is then spinning on that copy's own flag, so the exchange waits out
  // its spin limit and reports a timeout (measured: a 1,000 ms submit, the owner's wait limit, on the first copy of
  // each buffer). Here every other card copies kPeerCopyReadyBytes out of p and back while the queues are idle, so the
  // step's copies find p mapped (one 64-byte copy each way took 0.2-1.2 ms). p keeps its contents; it must have no
  // write pending on another queue than rank r's compute queue (that one is waited).
  void ready_for_peer_copies(size_t r, void *p) { ready_for_peer_copies(r, std::span<void *const>(&p, 1)); }
  // The same for several buffers of rank r: one wait for its queue, one line and one wait per other rank.
  void ready_for_peer_copies(size_t r, std::span<void *const> ps);
  static constexpr size_t kPeerCopyReadyBytes = 64;  // one cache line
  // Frees at once: the caller makes sure that no queue still reads or writes ptr (a model's drain() first). Memory freed
  // under a running copy made the copy engine fault ("Fault response: Unsuccessful", then "Engine reset: bcs").
  void release(void *ptr);
  // Waits until each card's compute queue and copy queue are idle. A model's own queues (side, snapshot) are the
  // model's to wait (Model::drain).
  void drain();
  // The mailbox regions after a wait timeout. A card that gives up empties its slot, and the peer's late message then
  // lands in it: the next take on that slot reads an old message. mail_seal() keeps the contents of every region that has
  // none kept yet (call it with the cards idle, after the load's fills); mail_restore() writes them back (cards idle).
  // Valid because between two calls a mailbox holds its load contents again (every slot emptied) or flag lines whose
  // sequence numbers are never 0. A region that holds one 32-bit value keeps only that value.
  void mail_seal();
  void mail_restore();

  // Driver's answer, not a promise: a peer copy across VMM blocks can still hang
  // (compute-runtime #995), which is exactly what the probe is for.
  bool can_access(size_t from, size_t to) const;
  uint32_t p2p_flags(size_t from, size_t to) const;

 private:
  std::vector<size_t> ranks_;
  bool profiling_ = true;
  std::vector<ze_device_handle_t> devs_;
  std::vector<sycl::device> sdevs_;
  std::unique_ptr<sycl::context> sctx_;
  std::vector<sycl::context> cctx_;  // [rank]: card_context
  l0::Context ctx_;
  std::vector<sycl::queue> compute_;
  std::vector<l0::Queue> copy_;
  struct MailRegion {
    void *ptr = nullptr;
    size_t bytes = 0;
    bool sealed = false;
    uint32_t fill = 0;           // uniform contents (image empty)
    std::vector<uint8_t> image;  // otherwise
  };
  std::vector<MailRegion> mail_;
};

}  // namespace xenithium
