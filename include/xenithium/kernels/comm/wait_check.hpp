// Xenithium · the host's side of the bounded waits (comm/wait_bound.hpp): their error words, and a test switch.
//
// A wait that runs into its bound sets its struct's error word (1). The error words live in mailbox memory (pinned host,
// Fabric::alloc_mailbox): the host reads them after a call's sync with no GPU command (wait_error), and
// Fabric::mail_restore clears them with the mailboxes (the models' check_waits, then core::WaitTimeout).
//
// Host-side only. (A header of its own: wait_bound.hpp is in most kernel headers.)
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace xenithium::kernels {

inline uint32_t wait_error(const uint32_t *word) { return word ? __atomic_load_n(word, __ATOMIC_ACQUIRE) : 0u; }

// Tests only: XEN_FAULT_STALL=<step>:<ms> makes the host sleep <ms> (at most 5000) in the <step>-th decode step of the
// process (from 1), as a host stall under memory pressure does. qwen35: between the two cards' submissions (mid-layers
// eager, between the graphs replayed): the card that has its work waits for the other one past its bound. qwen38: before
// it publishes the step's PLE rows: the cards' PLE waits run out. Call once per step; returns the ms to sleep (0: not
// this step, or off).
inline int fault_stall_ms() {
  static const auto cfg = [] {
    struct {
      long step = 0, ms = 0;
    } c;
    if (const char *v = std::getenv("XEN_FAULT_STALL"); v && std::sscanf(v, "%ld:%ld", &c.step, &c.ms) == 2) {
      c.ms = std::clamp(c.ms, 0L, 5000L);
      std::fprintf(stderr, "XEN_FAULT_STALL: the host sleeps %ld ms in decode step %ld (test only)\n", c.ms, c.step);
    }
    return c;
  }();
  static std::atomic<long> n{0};
  if (cfg.step <= 0) return 0;
  if (++n != cfg.step) return 0;
  std::fprintf(stderr, "XEN_FAULT_STALL: decode step %ld: the host sleeps %ld ms now\n", cfg.step, cfg.ms);
  return static_cast<int>(cfg.ms);
}

}  // namespace xenithium::kernels
