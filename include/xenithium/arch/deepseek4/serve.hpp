// Xenithium · DeepSeek-V4-Flash-0731's serving backend (arch deepseek4): TP2, TP4, or TP8, 1..16 slots (serve.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::deepseek4 {

serve::BackendEntry serve_entry();

constexpr int kStepRowsCap = 32;
constexpr int kExchangeMaxLimit = 8;
constexpr int kExchangeDefaultLimit = 2;
constexpr int kRecoverWaitMs = 10000;
constexpr int kServeMaxSlots = 16;

struct ServeSettings {
  int step_rows = kStepRowsCap;
  int slots = 1;
  std::string moe_cpu = "auto";
};

inline std::string rank_file(const std::string &hot_rank, const char *env) {
  return env != nullptr && env[0] != '\0' ? std::string(env) : hot_rank;
}

inline const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "deepseek4.options",
                                .kind = settings::RuleKind::refuses,
                                .why = "an option arch deepseek4 does not take",
                                .stage = settings::Stage::settings,
                                .backend_checked = true};
  return r;
}

inline ServeSettings check_options(const serve::Options &o) {
  if (o.hot > 0)
    throw serve::OptionError(option_rule(), "--hot " + std::to_string(o.hot) +
                                                ": arch deepseek4 takes no hot-expert count. The hot experts fill the free VRAM less --reserve GIB");
  if (!o.mtp.empty() || !o.drafter_model.empty())
    throw serve::OptionError(option_rule(), "--mtp / --drafter-model: arch deepseek4 runs without a drafter in this build");
  if (o.vision != 0) throw serve::OptionError(option_rule(), "--vision 1: arch deepseek4 has no vision tower");
  ServeSettings s;
  s.step_rows = o.step_rows_or(kStepRowsCap);
  s.slots = std::clamp(o.slots, 1, kServeMaxSlots);
  if (s.step_rows < 1 || s.step_rows > kStepRowsCap)
    throw serve::OptionError(option_rule(), "--step-rows " + std::to_string(o.step_rows) + ": arch deepseek4 steps carry 1.." + std::to_string(kStepRowsCap) + " rows");
  if (!o.moe_cpu_cores.empty())
    throw serve::OptionError(option_rule(), "--moe-cpu-cores: arch deepseek4 places its CPU pools itself (card c on cores c x --moe-cpu-threads and up)");
  if (!o.hot_rank.empty() && !std::filesystem::is_regular_file(o.hot_rank))
    throw serve::OptionError(option_rule(), "--hot-rank " + o.hot_rank + ": no such file. Arch deepseek4 reads the ranking at load and records none while serving");
  if (o.moe_cpu != "off") s.moe_cpu = o.moe_cpu;
  return s;
}

inline int exchange_limit(const std::string &expert_exchange, const char *limit_env) {
  if (expert_exchange == "off") return -1;
  if (expert_exchange != "on") throw serve::OptionError(option_rule(), "--expert-exchange " + expert_exchange + ": on or off");
  if (limit_env == nullptr || limit_env[0] == '\0') return kExchangeDefaultLimit;
  char *end = nullptr;
  const long n = std::strtol(limit_env, &end, 10);
  if (*end != '\0' || n < 0 || n > kExchangeMaxLimit)
    throw serve::OptionError(option_rule(), "XEN_EXCHANGE_LIMIT=" + std::string(limit_env) + ": 0.." + std::to_string(kExchangeMaxLimit) +
                                                " exchanges per step (0 or --expert-exchange off = no exchange)");
  return n == 0 ? -1 : static_cast<int>(n);
}

inline int64_t proc_field(const char *path, const char *key) {
  std::FILE *f = std::fopen(path, "r");
  if (!f) return -1;
  char line[256];
  int64_t v = -1;
  const size_t n = std::strlen(key);
  while (std::fgets(line, sizeof line, f))
    if (std::strncmp(line, key, n) == 0) {
      v = std::strtoll(line + n, nullptr, 10);
      break;
    }
  std::fclose(f);
  return v;
}
inline int64_t drive_read_bytes() { return proc_field("/proc/self/io", "read_bytes:"); }
inline int64_t anon_kib() { return proc_field("/proc/self/status", "RssAnon:"); }
inline int64_t mem_available_kib() { return proc_field("/proc/meminfo", "MemAvailable:"); }

inline std::string direct_line(const common::IqDirectStats &now, const common::IqDirectStats &was, uint64_t decode_tokens) {
  const uint64_t hits = now.hits - was.hits, shared = now.shared - was.shared, misses = now.misses - was.misses, over = now.overflow - was.overflow;
  const uint64_t pins = hits + shared + misses + over;
  const double mb = static_cast<double>(now.read_bytes - was.read_bytes) / 1e6, busy = now.busy_s - was.busy_s;
  char b[400];
  std::snprintf(b, sizeof b,
                "direct cache: %llu pins: %llu RAM hits (%.1f %%), %llu shared reads, %llu O_DIRECT misses, %llu overflow; O_DIRECT %.1f MB (%.1f MB for "
                "each of %llu decode tokens), %.0f MB/s, longest read %.1f ms; %d of %d slots free",
                static_cast<unsigned long long>(pins), static_cast<unsigned long long>(hits),
                pins > 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(pins) : 0.0, static_cast<unsigned long long>(shared),
                static_cast<unsigned long long>(misses), static_cast<unsigned long long>(over), mb,
                decode_tokens > 0 ? mb / static_cast<double>(decode_tokens) : 0.0, static_cast<unsigned long long>(decode_tokens),
                busy > 0 ? mb / busy : 0.0, now.max_read_ms, now.free_slots, now.slots);
  return b;
}

class StepMeter {
 public:
  using Clock = std::chrono::steady_clock;
  explicit StepMeter(std::function<uint64_t()> background = {}) : background_(std::move(background)) { reset(); }
  void reset() {
    ms_.clear(), mb_.clear();
    first_ = false;
    avail0_ = avail_min_ = mem_available_kib();
    n_ = 0, tokens_ = 0;
  }
  void before() {
    t0_ = Clock::now();
    r0_ = drive_read_bytes();
    b0_ = background_ ? background_() : 0;
  }
  void after(int rows, int seqs = 1) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
    if (rows == seqs) {
      const int64_t r = drive_read_bytes();
      const uint64_t b = background_ ? background_() : 0;
      const double bytes = r < 0 || r0_ < 0 ? 0.0 : static_cast<double>(r - r0_) - static_cast<double>(b - b0_);
      if (!first_) first_ = true, w0_ = t0_;
      w1_ = Clock::now();
      ms_.push_back(ms);
      mb_.push_back(std::max(0.0, bytes) / 1e6 / rows);
      tokens_ += static_cast<uint64_t>(rows);
    }
    if (++n_ % 16 == 0) {
      const int64_t a = mem_available_kib();
      if (a >= 0 && (avail_min_ < 0 || a < avail_min_)) avail_min_ = a;
    }
  }
  size_t steps() const { return ms_.size(); }
  uint64_t tokens() const { return tokens_; }
  static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
  }
  std::string line() const {
    double mean = 0;
    for (double v : mb_) mean += v;
    mean = mb_.empty() ? 0.0 : mean / static_cast<double>(mb_.size());
    size_t with = 0, longest = 0;
    for (size_t i = 0; i < ms_.size(); ++i) {
      with += mb_[i] > 0 ? 1 : 0;
      if (ms_[i] > ms_[longest]) longest = i;
    }
    const double med = pct(ms_, 0.5);
    double sum = 0;
    for (double v : ms_) sum += v;
    const double wall = first_ ? std::chrono::duration<double, std::milli>(w1_ - w0_).count() : 0.0;
    const double n = static_cast<double>(tokens_), per = ms_.empty() ? 1.0 : n / static_cast<double>(ms_.size());
    char rows[32] = "";
    if (tokens_ != ms_.size()) std::snprintf(rows, sizeof rows, " x %.2f rows", per);
    char b[680];
    std::snprintf(b, sizeof b,
                  "decode %zu steps%s: %.2f tok/s (median %.2f ms, p90 %.2f ms, longest %.2f ms at step %zu); mean %.2f tok/s, wall %.2f tok/s; drive MB per decode token mean %.1f, p95 %.1f, "
                  "%zu steps with a drive read; anon %.2f GiB; MemAvailable %.1f GiB at the start, lowest %.1f GiB",
                  ms_.size(), rows, med > 0 ? 1e3 * per / med : 0.0, med, pct(ms_, 0.9), ms_.empty() ? 0.0 : ms_[longest], longest,
                  sum > 0 ? 1e3 * n / sum : 0.0, wall > 0 ? 1e3 * n / wall : 0.0, mean, pct(mb_, 0.95), with,
                  static_cast<double>(anon_kib()) / 1048576.0, static_cast<double>(avail0_) / 1048576.0, static_cast<double>(avail_min_) / 1048576.0);
    return b;
  }

 private:
  std::function<uint64_t()> background_;
  std::vector<double> ms_, mb_;
  Clock::time_point t0_, w0_, w1_;
  bool first_ = false;
  int64_t r0_ = 0, avail0_ = -1, avail_min_ = -1;
  uint64_t b0_ = 0, n_ = 0, tokens_ = 0;
};

template <class M>
class StepAdapter final : public core::StepModel {
 public:
  StepAdapter(M &m, int prefill_chunk) : m_(m) {
    const int cap = std::max(1, m_.step_rows_cap());
    chunk_ = std::max(cap, (prefill_chunk + cap - 1) / cap * cap);
  }
  int slots() const override {
    if constexpr (kMulti) return m_.slots();
    return 1;
  }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return chunk_; }
  void on_begin(std::function<void()> f) { on_begin_ = std::move(f); }
  void meter(StepMeter *m) { meter_ = m; }
  void begin(int slot) override {
    check_slot(slot);
    if (on_begin_) on_begin_();
    if constexpr (kMulti) m_.begin_sequence(slot);
    else m_.begin_sequence();
  }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    run_prompt(slot, tokens, n, nullptr);
  }
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override {
    (void)next;
    run_prompt(slot, tokens, n, &on_rows);
  }
  int32_t prefill_pick() override { return m_.tokens(last_ + 1)[static_cast<size_t>(last_)]; }
  void prefill_logits(std::vector<float> &row) override {
    m_.logits(last_ + 1, all_);
    const auto v = static_cast<size_t>(m_.config().vocab);
    row.assign(all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_) * v),
               all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_ + 1) * v));
  }
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    if constexpr (kMulti) {
      const int n = static_cast<int>(slots.size());
      for (const int sl : slots) check_slot(sl);
      if (meter_) meter_->before();
      m_.step_slots(slots.data(), tokens, n);
      if (meter_) meter_->after(n, n);
    } else {
      if (slots.size() != 1) throw std::invalid_argument("deepseek4 adapter: a decode step carries one sequence, not " + std::to_string(slots.size()));
      check_slot(slots[0]);
      model_step(tokens, 1, 0);
    }
  }
  void picks(int rows, int32_t *out) override {
    const auto t = m_.tokens(rows);
    std::copy(t.begin(), t.begin() + rows, out);
  }
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }
  bool recover(const std::exception &e) override {
    if constexpr (requires { m_.recover_after_pool_timeout(0); }) {
      if (!m_.recover_after_pool_timeout(kRecoverWaitMs)) return false;
      std::fprintf(stderr, "server: the request ends with an error, the server goes on: %s\n", e.what());
      return true;
    }
    (void)e;
    return false;
  }

 private:
  static constexpr bool kMulti = requires(M &m, const int *sl, const int32_t *t) { m.step_slots(sl, t, 1); };
  void check_slot(int slot) const {
    if (slot < 0 || slot >= slots()) throw std::invalid_argument("deepseek4 adapter: slot " + std::to_string(slot) + " (the model holds " + std::to_string(slots()) + ")");
  }
  void run_prompt(int slot, const int32_t *tokens, int n, const RowsFn *on_rows) {
    check_slot(slot);
    if (n < 1 || n > chunk_) throw std::invalid_argument("deepseek4 adapter: a prefill call takes 1.." + std::to_string(chunk_) + " tokens, not " + std::to_string(n));
    const int cap = m_.step_rows_cap();
    for (int i = 0; i < n; i += cap) {
      const int rows = std::min(cap, n - i);
      model_step(tokens + i, rows, slot);
      last_ = rows - 1;
      if (on_rows) {
        m_.logits(rows, all_);
        (*on_rows)(i, rows, all_.data());
      }
    }
  }
  void model_step(const int32_t *tokens, int rows, int slot) {
    if (meter_) meter_->before();
    if constexpr (kMulti) m_.step(tokens, rows, slot);
    else m_.step(tokens, rows);
    if (meter_) meter_->after(rows);
  }

  M &m_;
  StepMeter *meter_ = nullptr;
  int chunk_ = 0;
  int last_ = 0;
  std::vector<float> all_;
  std::function<void()> on_begin_;
};

template <class M>
double warm_up_or_recover(core::BatchEngine &be, M &m, const std::vector<std::vector<core::WarmRequest>> &waves) {
  const uint64_t r0 = m.pool_recoveries();
  try {
    return be.warm_up(waves);
  } catch (const std::exception &e) {
    if (m.pool_recoveries() == r0) throw;
    std::fprintf(stderr, "server: warm-up: %s; the model recovered, the server goes on\n", e.what());
    return -1;
  }
}

}  // namespace xenithium::arch::deepseek4
