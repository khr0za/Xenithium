// Xenithium · DeepSeek 4.1 prompt submission on in-order per-card queues.
#pragma once

#include <algorithm>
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

// One call of the BF16 attention gather (wire.hpp socket_row_scatter .. pair_reduce_row_owner), in group rows. The card
// of rank r in its socket owns rows [row + r own, row + (r + 1) own), and its four fp32 partials [4][own][hidden] start
// at row `part` of the partial buffer.
struct RowGather {
  int row, rows, part;
  static constexpr int kRanks = 4;  // cards per socket
  int own() const { return (rows + kRanks - 1) / kRanks; }
};

// The calls for output rows [out, n) of a layer whose CSA batches of up to `batch` rows start at row `start`: one call
// for each batch with output. The four partials need 4 own() rows, up to 3 more than the call has. A call before another
// one takes them below its first row, and the last call takes them past row n. Empty when a call would then overwrite
// rows that an earlier call still needs, or rows below 0: the layer keeps the standard sum.
inline std::vector<RowGather> plan_row_gather(int start, int out, int n, int batch) {
  std::vector<RowGather> calls;
  int used = 0;  // the end of the earlier calls' partials
  for (int b = start; batch > 0 && b < n; b += batch) {
    const int lo = std::max(b, out), hi = std::min(b + batch, n);
    if (lo >= hi) continue;
    RowGather g{lo, hi - lo, lo};
    if (hi < n) g.part -= RowGather::kRanks * g.own() - g.rows;
    if (g.part < used) return {};
    used = g.part + RowGather::kRanks * g.own();
    calls.push_back(g);
  }
  return calls;
}

// The output rows of a TP4 group's attention call by owner (XEN_DS_ATTN_OWN_ROWS): the card of rank r computes rows
// [first(r), first(r) + count(r)) with all heads. Whole blocks of 16 rows keep the 4-row key lists and the kernels' row
// blocks on one card. A short call ends before the last ranks: they have no rows.
struct OwnRows {
  int rows;
  static constexpr int kRanks = 4, kBlock = 16;
  static constexpr int kMin = 256;  // below it the FP32 sum stays
  int per() const { return (rows + kRanks * kBlock - 1) / (kRanks * kBlock) * kBlock; }
  int first(int r) const { return std::min(rows, r * per()); }
  int count(int r) const { return std::min(rows, (r + 1) * per()) - first(r); }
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
