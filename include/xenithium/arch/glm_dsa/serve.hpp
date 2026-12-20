// Xenithium · GLM-5.3 (arch glm_dsa) serving backend: TP2, TP4, or TP8, 1..16 slots.
// Reuses the GLM-5.3 chat format (template_glm53.cpp, supporting --thinking off).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::glm_dsa {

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

inline const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "glm_dsa.options",
                                .kind = settings::RuleKind::refuses,
                                .why = "an option arch glm_dsa does not take",
                                .stage = settings::Stage::settings,
                                .backend_checked = true};
  return r;
}

inline ServeSettings check_options(const serve::Options &o) {
  if (o.hot > 0)
    throw serve::OptionError(option_rule(), "--hot " + std::to_string(o.hot) +
                                                ": arch glm_dsa fills free VRAM less --reserve GIB automatically");
  if (!o.mtp.empty() || !o.drafter_model.empty())
    throw serve::OptionError(option_rule(), "--mtp / --drafter-model: arch glm_dsa does not support speculative drafting in this build");
  if (o.vision != 0) throw serve::OptionError(option_rule(), "--vision 1: arch glm_dsa has no vision tower");
  ServeSettings s;
  s.step_rows = o.step_rows_or(kStepRowsCap);
  s.slots = std::clamp(o.slots, 1, kServeMaxSlots);
  if (s.step_rows < 1 || s.step_rows > kStepRowsCap)
    throw serve::OptionError(option_rule(), "--step-rows " + std::to_string(o.step_rows) +
                                                ": arch glm_dsa steps carry 1.." + std::to_string(kStepRowsCap) + " rows");
  if (!o.moe_cpu_cores.empty())
    throw serve::OptionError(option_rule(), "--moe-cpu-cores: arch glm_dsa places its CPU pools automatically");
  if (!o.hot_rank.empty() && !std::filesystem::is_regular_file(o.hot_rank))
    throw serve::OptionError(option_rule(), "--hot-rank " + o.hot_rank + ": no such file");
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
    throw serve::OptionError(option_rule(), "XEN_EXCHANGE_LIMIT=" + std::string(limit_env) + ": 0.." + std::to_string(kExchangeMaxLimit));
  return n == 0 ? -1 : static_cast<int>(n);
}

template <class M>
class StepAdapter final : public core::StepModel {
 public:
  StepAdapter(M &m, int prefill_chunk) : m_(m) {
    const int cap = std::max(1, m_.step_rows_cap());
    chunk_ = std::max(cap, (prefill_chunk + cap - 1) / cap * cap);
  }
  int slots() const override { return m_.slots(); }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return slots(); }
  int prefill_chunk() const override { return chunk_; }
  void on_begin(std::function<void()> f) { on_begin_ = std::move(f); }

  void begin(int slot) override {
    check_slot(slot);
    if (on_begin_) on_begin_();
    m_.begin_sequence(slot);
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
    const int n = static_cast<int>(slots.size());
    for (const int sl : slots) check_slot(sl);
    m_.step_slots(slots.data(), tokens, n);
  }
  void picks(int rows, int32_t *out) override {
    const auto t = m_.tokens(rows);
    std::copy(t.begin(), t.begin() + rows, out);
  }
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }
  bool recover(const std::exception &e) override {
    if (!m_.recover_after_pool_timeout(kRecoverWaitMs)) return false;
    std::fprintf(stderr, "server: glm_dsa: request ended on pool timeout, server continues: %s\n", e.what());
    return true;
  }

 private:
  void check_slot(int slot) const {
    if (slot < 0 || slot >= slots())
      throw std::invalid_argument("glm_dsa adapter: slot " + std::to_string(slot) + " (model holds " + std::to_string(slots()) + ")");
  }
  void run_prompt(int slot, const int32_t *tokens, int n, const RowsFn *on_rows) {
    check_slot(slot);
    if (n < 1 || n > chunk_)
      throw std::invalid_argument("glm_dsa adapter: prefill takes 1.." + std::to_string(chunk_) + " tokens, not " + std::to_string(n));
    const auto each = [&](int i, int rows) {
      last_ = rows - 1;
      if (on_rows) {
        m_.logits(rows, all_);
        (*on_rows)(i, rows, all_.data());
      }
    };
    m_.prompt(tokens, n, on_rows != nullptr, each, slot);
  }

  M &m_;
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
    std::fprintf(stderr, "server: glm_dsa warm-up recovered from pool timeout: %s\n", e.what());
    return -1;
  }
}

}  // namespace xenithium::arch::glm_dsa
