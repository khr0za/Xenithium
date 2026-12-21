#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace xenithium::kernels::splitmoe {

struct DraftExpert {
  uint64_t handle;  // Includes the layer. Supply only cold experts that fit one slot.
  float score;      // E.g. draft survival probability times router weight.
};

struct RingTicket {
  uint64_t handle;
  size_t slot;
  uint64_t generation;  // Unique per copy or reader within this ring.
};

// One host scheduler serializes calls for one card. It owns the device allocation
// and submits each copy to base + ticket.slot * slot_bytes on the copy engine.
class SpMoeRing {
  enum class State { empty, copying, ready };
  struct Slot {
    State state = State::empty;
    uint64_t handle = 0;
    uint64_t last_use = 0;  // While copying, this is also the DMA generation.
    std::vector<uint64_t> readers;
  };

  std::vector<Slot> slots_;
  uint64_t clock_ = 0;

 public:
  SpMoeRing(size_t capacity_bytes, size_t slot_bytes) {
    if (!slot_bytes) throw std::invalid_argument("SP-MoE needs a nonzero slot size");
    slots_.resize(capacity_bytes / slot_bytes);
  }
  SpMoeRing(const SpMoeRing &) = delete;
  SpMoeRing &operator=(const SpMoeRing &) = delete;
  size_t capacity() const { return slots_.size(); }

  // DSpark::Draft predicts tokens, not target-model expert IDs. Look up
  // cold candidates from target route history for each proposed token.
  template <class Lookup>
  std::vector<RingTicket> plan_draft(std::span<const int> ids, std::span<const float> confidence,
                                     Lookup lookup, size_t max_copies) {
    if (ids.size() != confidence.size()) throw std::invalid_argument("Missing DSpark confidence");
    std::vector<DraftExpert> candidates;
    float survival = 1;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < 0 || !(confidence[i] > 0 && confidence[i] <= 1)) break;
      survival *= confidence[i];
      for (DraftExpert expert : lookup(ids[i]))
        candidates.push_back({expert.handle, survival * expert.score});
    }
    return plan(candidates, max_copies);
  }

  // Keep the highest ranked experts that fit. Reserve hits before eviction so
  // an earlier miss cannot evict a predicted expert and force a redundant DMA.
  std::vector<RingTicket> plan(std::span<const DraftExpert> draft, size_t max_copies) {
    if (!max_copies || slots_.empty()) return {};
    std::vector<DraftExpert> ranked;
    ranked.reserve(draft.size());
    for (auto d : draft)
      if (d.score > 0 && std::isfinite(d.score)) ranked.push_back(d);
    std::stable_sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.score > b.score; });

    std::vector<RingTicket> copies;
    copies.reserve(std::min({max_copies, capacity(), ranked.size()}));
    size_t available = 0;
    for (auto &s : slots_)
      if (s.state != State::copying && s.readers.empty()) ++available;
    const uint64_t start = clock_;
    for (auto d : ranked) {
      if (!available) break;
      auto hit = std::find_if(slots_.begin(), slots_.end(), [d](const Slot &s) {
        return s.state != State::empty && s.handle == d.handle;
      });
      if (hit != slots_.end()) {
        if (hit->state == State::ready && hit->last_use <= start) {
          if (hit->readers.empty()) --available;
          hit->last_use = ++clock_;
        }
      } else if (copies.size() < max_copies &&
                 std::none_of(copies.begin(), copies.end(), [d](auto t) { return t.handle == d.handle; })) {
        copies.push_back({d.handle, 0, 0});
        --available;
      }
    }
    for (auto &copy : copies) {
      size_t victim = capacity();
      for (size_t i = 0; i < capacity(); ++i) {
        const Slot &s = slots_[i];
        if (s.state == State::copying || !s.readers.empty() || s.last_use > start) continue;
        if (victim == capacity() || s.last_use < slots_[victim].last_use) victim = i;
      }
      Slot &s = slots_[victim];
      s.state = State::copying;
      s.handle = copy.handle;
      s.last_use = ++clock_;
      copy.slot = victim;
      copy.generation = s.last_use;
    }
    return copies;
  }

  // Complete only after the copy engine stops writing, even on cancellation.
  // A failed transfer may have overwritten any part of the previous expert.
  bool complete(RingTicket ticket, bool success) {
    if (ticket.slot >= capacity()) return false;
    Slot &s = slots_[ticket.slot];
    if (s.state != State::copying || s.handle != ticket.handle || s.last_use != ticket.generation) return false;
    s.state = success ? State::ready : State::empty;
    if (!success) s.last_use = 0;
    return true;
  }

  // A miss uses the native CPU lane immediately. Hold each successful ticket
  // until the GPU signals completion of that reader's final kernel.
  std::optional<RingTicket> acquire(uint64_t handle) {
    for (size_t i = 0; i < capacity(); ++i) {
      Slot &s = slots_[i];
      if (s.state != State::ready || s.handle != handle) continue;
      s.readers.push_back(++clock_);
      s.last_use = clock_;
      return RingTicket{handle, i, clock_};
    }
    return std::nullopt;
  }

  bool release(RingTicket ticket) {
    if (ticket.slot >= capacity()) return false;
    Slot &s = slots_[ticket.slot];
    if (s.handle != ticket.handle) return false;
    auto it = std::find(s.readers.begin(), s.readers.end(), ticket.generation);
    if (it == s.readers.end()) return false;
    s.readers.erase(it);
    return true;
  }
};

}  // namespace xenithium::kernels::splitmoe
