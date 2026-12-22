// Xenithium · bounds of the GPU-side waits (mailbox polls, flag waits, host links).
//
// The waits count esimd::rdtsc ticks. The tick rate follows the GT clock: 2.8 GHz at the top, and on our B70 pair it
// was measured at 1.2-1.35 GHz (card B, near idle, 2026-11-30). A bound in ticks at a rate above the card's lasts
// longer than its stated time. The test machine's xe limits: preempt timeout 640 ms, job timeout 5 s. A wait that runs
// into its bound sets the struct's error word and the host stops the model; a bound below the preempt timeout lets a
// hung wait end before the teardown's preemption gives up and resets the engine.
//
// The defaults (XEN_STEP_WAIT_MS / XEN_PROMPT_WAIT_MS unset or empty):
// - qwen38, qwen35, flint, llama: upstream's bounds, 1 s for a step wait and 4 s for a prompt wait at 2.8 GHz
//   (rt::wait_bound_cycles), the values their kernels were tuned with.
// - glm53 and deepseek41 (wait_floor_defaults(), called before the model builds an option struct): 500 ms for both in
//   ticks at the lowest measured rate, so the real time is at most 500 ms (about 0.43x of it at 2.8 GHz). The floor is
//   the test machine's GT min_freq (1200 MHz in tile0/gt0/freq0/min_freq; max 2800): with min_freq at the hardware's
//   400 MHz a bound could last 3x the stated ms.
// - deepseek41 on 8 cards (TP8): 5000 ms for a step wait, about 2.1 s at 2.8 GHz. One host thread submits each kernel to
//   the 8 cards in turn, and the first step also pays for the first use of each kernel, so a card can wait longer than
//   the 214 ms that 500 ms lasts at 2.8 GHz. This is above the preempt timeout: a hung step can end in an engine reset.
// XEN_STEP_WAIT_MS / XEN_PROMPT_WAIT_MS set a bound for every model: ms in ticks at the 1.2 GHz floor, 1..10000.
//
// Host-side only (the structs' default member initialisers; kernels get the value by copy).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "xenithium/rt/launch_profile.hpp"  // wait_bound_cycles
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

inline constexpr uint64_t kGtTicksPerMsMin = 1200000ull;  // 1.2 GHz
constexpr uint64_t wait_ticks_ms(uint64_t ms) { return ms * kGtTicksPerMsMin; }

// The env value in ms clamped to 1..max_ms; 0 when it is unset or empty.
inline long wait_env_ms(const char *name, long max_ms) {
  const std::optional<long long> v = util::env_int(name);
  return v ? static_cast<long>(std::clamp<long long>(*v, 1, max_ms)) : 0L;
}
// The step wait's floor default in ms, 0 = upstream's bounds. The model sets it before it builds its first option struct.
inline std::atomic<uint64_t> &wait_floor_step_ms() {
  static std::atomic<uint64_t> ms{0};
  return ms;
}
inline void wait_floor_defaults(uint64_t step_ms = 500) { wait_floor_step_ms().store(step_ms, std::memory_order_relaxed); }

// One step's waits (decode, verify, draft: pair wire, owner share, head pick, drafter top-k, MoE wire, PLE): the
// partner lags by one step's work or a host stall. XEN_STEP_WAIT_MS, at most 10000.
// The cap is 10000, not 600: xe's preempt timeout is 640 ms, and at a 2.8 GHz GT clock 1,400 ms of 1.2 GHz ticks is about 600 ms wall time.
inline uint64_t step_wait_ticks() {
  static const long env_ms = wait_env_ms("XEN_STEP_WAIT_MS", 10000);
  if (env_ms > 0) return wait_ticks_ms(static_cast<uint64_t>(env_ms));
  const uint64_t floor_ms = wait_floor_step_ms().load(std::memory_order_relaxed);
  return floor_ms ? wait_ticks_ms(floor_ms) : rt::wait_bound_cycles(1000);
}
// A prompt call's waits (rows wire, split send, QSA pair mail, MoE rows wire): the partner can lag by a layer of a long
// call, or by host work between the two cards' submissions. XEN_PROMPT_WAIT_MS, at most 10000 (the floor default stays
// below the preempt timeout; a wait that needs longer belongs on the host, as the cold-map stage wait).
inline uint64_t prompt_wait_ticks() {
  static const long env_ms = wait_env_ms("XEN_PROMPT_WAIT_MS", 10000);
  if (env_ms > 0) return wait_ticks_ms(static_cast<uint64_t>(env_ms));
  return wait_floor_step_ms().load(std::memory_order_relaxed) ? wait_ticks_ms(500) : rt::wait_bound_cycles(4000);
}

}  // namespace xenithium::kernels
