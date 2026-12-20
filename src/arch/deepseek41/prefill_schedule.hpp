// Xenithium · DeepSeek 4.1 prompt submission on in-order per-card queues.
#pragma once

#include <exception>
#include <thread>
#include <vector>

namespace xenithium::arch::deepseek41 {

// Card 0 stays on the caller. Join every submitter before reporting an error.
template <class Fn>
void each_card(int cards, Fn fn) {
  std::vector<std::exception_ptr> errors(cards);
  auto run = [&](int c) {
    try {
      fn(c);
    } catch (...) {
      errors[c] = std::current_exception();
    }
  };
  std::vector<std::jthread> threads;
  for (int c = 1; c < cards; ++c) threads.emplace_back(run, c);
  run(0);
  for (auto &t : threads) t.join();
  for (auto &e : errors)
    if (e) std::rethrow_exception(e);
}

// Wire slots advance once per chunk. Each queue must see the same slot sequence,
// including an odd tail and the transition from attention to the MoE sum.
template <class Fn>
int prefill_chunks(int cards, int chunks, int parity, bool parallel, Fn submit) {
  if (parallel) {
    each_card(cards, [&](int c) {
      for (int ch = 0; ch < chunks; ++ch) submit(c, ch, parity ^ (ch & 1));
    });
  } else {
    for (int ch = 0; ch < chunks; ++ch)
      for (int c = 0; c < cards; ++c) submit(c, ch, parity ^ (ch & 1));
  }
  return parity ^ (chunks & 1);
}

}  // namespace xenithium::arch::deepseek41
