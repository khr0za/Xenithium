// Xenithium · bounds of the GPU-side waits (mailbox polls, flag waits, host links).
//
// The waits count esimd::rdtsc ticks. The tick rate follows the GT clock: on our B70 pair it was measured at
// 1.2-1.35 GHz (card B, near idle, 2026-11-30); the upstream bounds assumed 2.8 GHz (the top GT clock). So a bound
// is set here in ticks at the lowest measured rate: its real time is at most the stated ms (about 0.43x of it at
// 2.8 GHz). The floor is the test machine's GT min_freq (1200 MHz in tile0/gt0/freq0/min_freq; max 2800): with min_freq at the
// hardware's 400 MHz a bound could last 3x the stated ms. The test machine's xe limits: preempt timeout 640 ms, job timeout 5 s. A wait that runs into its bound sets the
// struct's error word and the host stops the model; a bound below the preempt timeout lets a hung wait end before the
// teardown's preemption gives up and resets the engine.
//
// Host-side only (the structs' default member initialisers; kernels get the value by copy).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace xenithium::kernels {

inline constexpr uint64_t kGtTicksPerMsMin = 1200000ull;  // 1.2 GHz
constexpr uint64_t wait_ticks_ms(uint64_t ms) { return ms * kGtTicksPerMsMin; }

inline uint64_t wait_env_ticks(const char *name, long def_ms, long max_ms) {
  const char *v = std::getenv(name);
  const long ms = (v != nullptr && v[0] != '\0') ? std::strtol(v, nullptr, 10) : def_ms;
  return wait_ticks_ms(static_cast<uint64_t>(std::clamp(ms, 1L, max_ms)));
}
// One step's waits (decode, verify, draft: pair wire, owner share, head pick, drafter top-k, MoE wire, PLE, MoE CPU
// link): the partner lags by one step's work or a host stall. XEN_STEP_WAIT_MS, default 500, at most 600.
inline uint64_t step_wait_ticks() {
  static const uint64_t t = wait_env_ticks("XEN_STEP_WAIT_MS", 500, 600);
  return t;
}
// A prompt call's waits (rows wire, split send, QSA pair mail, MoE rows wire): the partner can lag by a layer of a long
// call, or by host work between the two cards' submissions. XEN_PROMPT_WAIT_MS, default 500, at most 600 (a longer
// bound passes the preempt timeout again; a wait that needs longer belongs on the host, as the cold-map stage wait).
inline uint64_t prompt_wait_ticks() {
  static const uint64_t t = wait_env_ticks("XEN_PROMPT_WAIT_MS", 500, 600);
  return t;
}

}  // namespace xenithium::kernels
