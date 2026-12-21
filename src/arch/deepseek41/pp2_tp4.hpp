#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::arch::deepseek41::pp2 {

constexpr int ranks = 4;
constexpr int split = 20;
constexpr int layers = 40;

inline void select_stage(Config &cfg, int stage) {
  if ((stage != 0 && stage != 1) || cfg.layers != layers || cfg.hc != kernels::kMhcStreams || !cfg.hc_lag_pre ||
      cfg.cand_src != split || cfg.engram.layers != std::vector<int>{1, 14})
    throw std::invalid_argument("deepseek41 PP2 requires the 40-layer lagged target with CSA candidates at layer 20");
  const auto shape = cfg.csa_shape();
  for (int l = 0; l < layers; ++l) {
    const auto &role = shape.layers.at(l);
    if (role.ratio && ((role.kv_src < split) != (l < split) || (role.topk_src < split) != (l < split)))
      throw std::invalid_argument("deepseek41 PP2 cannot share CSA state across the split");
  }
  cfg.first_layer = stage * split;
  cfg.end_layer = cfg.first_layer + split;
}

// Complete F19's post on the sender. The next attention pre still needs the lagged coefficients.
// Append whole FP32 records after the live BF16 streams so each peer pair needs only one copy.
inline size_t bytes(int rows, int hidden) {
  return static_cast<size_t>(rows) * (kernels::kMhcStreams * hidden * sizeof(uint16_t) + sizeof(kernels::MhcMix));
}
template <typename Bf16>
kernels::MhcMix *mix(Bf16 *res, int rows, int hidden) {
  static_assert(sizeof(Bf16) == 2);
  return reinterpret_cast<kernels::MhcMix *>(res + static_cast<size_t>(rows) * kernels::kMhcStreams * hidden);
}

// The two SYCL queues have different card contexts. Never give a peer pointer to a shader.
// The in-order sender queues publish completion in host RAM only after the copies finish.
class Handoff {
 public:
  template <class Sender, class Receiver>
  void transfer(Sender &src, Receiver &dst, int rows, int hidden) {
    const uint64_t ticket = ++sent_;
    auto send = [&](int r) {
      return src.queue(r).memcpy(dst.res(r), src.res(r), bytes(rows, hidden));
    };
    std::array events{send(0), send(1), send(2), send(3)};
    for (auto &event : events) event.wait_and_throw();
    ready_.store(ticket, std::memory_order_release);
  }

  void consume() {
    if (ready_.load(std::memory_order_acquire) != received_ + 1)
      throw std::logic_error("deepseek41 PP2 missing or stale handoff");
    ++received_;
  }

 private:
  std::atomic<uint64_t> ready_{0};
  uint64_t sent_ = 0, received_ = 0;
};

// Only the accepted prefix can be committed to the drafter. The next Stage 0 Engram
// lookup must use that same prefix, including when verification rejected the first ID.
inline void rollback(int rejected, int64_t &first, int64_t &second, std::vector<int32_t> &history) {
  if (first != second || static_cast<size_t>(first) != history.size() || rejected < 0 || rejected > first)
    throw std::logic_error("deepseek41 PP2 inconsistent verification positions");
  second -= rejected;
  first = second;
  history.resize(static_cast<size_t>(first));
}

// Each stage reuses its step scratch once per microbatch. Round down
// before doubling so an odd chain width cannot overflow the first half.
constexpr int verify_rows_cap(int step_cap, int width) {
  return 2 * (step_cap / width) * width;
}

// Never split an anchor from its draft tokens.
constexpr int chunk_rows(int rows, int seg_rows, int step_cap) {
  return seg_rows ? ((rows / seg_rows + 1) / 2) * seg_rows : step_cap;
}

struct Chunk {
  int begin, rows;
};

// One in-flight chunk per socket. The decoder submits first and calls lookahead before waiting.
// This also keeps successive chunks of a prompt in causal order on both sockets.
template <class Encode, class Copy, class Decode>
void pipeline(int n, int cap, Encode encode, Copy copy, Decode decode) {
  Chunk current{0, std::min(n, cap)};
  encode(current);
  while (current.rows) {
    const int end = current.begin + current.rows;
    Chunk next{end, std::min(n - end, cap)};
    copy(current);
    decode(current, [&] {
      if (next.rows) encode(next);
    });
    current = next;
  }
}

}  // namespace xenithium::arch::deepseek41::pp2
