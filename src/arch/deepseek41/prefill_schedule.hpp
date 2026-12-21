// Xenithium · DeepSeek 4.1 prompt submission on in-order per-card queues.
#pragma once

#include <exception>
#include <thread>
#include <vector>

#include "xenithium/kernels/comm/row_sum.hpp"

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

// A wire row can hold several adjacent hidden vectors. Keep its width
// fixed across calls so that parity and hop offsets never overlap. Divide
// the wire rows evenly to avoid a tiny final call on a very wide mailbox.
struct PromptSum {
  int fold, rows, calls;
  static PromptSum plan(int tokens, int fold) {
    if (fold < 1 || tokens <= kernels::kPairRows) fold = 1;
    const int rows = (tokens + fold - 1) / fold;
    return {fold, rows, (rows + kernels::kPairRows - 1) / kernels::kPairRows};
  }
  int slot(int parity, int pass, int call) const { return parity ^ ((pass * calls + call) & 1); }
  int start(int call) const { return call * rows / calls; }
  // Exact live tokens covered by `call`, avoiding trailing padding work on wide folded wires.
  int call_tokens(int call, int tokens) const {
    const int lo = start(call) * fold;
    const int hi = start(call + 1) * fold;
    const int rem = tokens > lo ? tokens - lo : 0;
    return rem < (hi - lo) ? rem : (hi - lo);
  }
};

// Wire slots advance once per chunk. Each queue must see the same slot sequence,
// including an odd tail and the transition from attention to the MoE sum.
template <class Fn>
int prefill_chunks(int cards, int chunks, int parity, Fn submit) {
  for (int ch = 0; ch < chunks; ++ch)
    for (int c = 0; c < cards; ++c) submit(c, ch, parity ^ (ch & 1));
  return parity ^ (chunks & 1);
}

}  // namespace xenithium::arch::deepseek41
