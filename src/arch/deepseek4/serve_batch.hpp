#pragma once

#include "batch.hpp"
#include "pages.hpp"
#include "xenithium/arch/deepseek4/serve.hpp"

namespace xenithium::arch::deepseek4 {

inline ServeSettings batch_settings(const serve::Options &o) {
  auto s = check_options(o);
  if (o.slots > kBatchSlots) throw serve::OptionError(option_rule(), "deepseek4 requires --slots 1..16");
  s.slots = o.slots;
  s.step_rows = o.step_rows_or(kBatchSlots);
  if (s.step_rows < s.slots) throw serve::OptionError(option_rule(), "deepseek4 needs one step row per slot");
  return s;
}

// The single-sequence adapter owns prompt callback bookkeeping and recovery.
// Decode has a separate contract: one row per slot in scheduler order.
template <class M>
class BatchAdapter final : public core::StepModel {
 public:
  BatchAdapter(M &model, int chunk) : model_(model), prompt_(model, chunk), budget_(model.slots(), model.capacity()) {}

  int slots() const override { return model_.slots(); }
  int64_t capacity() const override { return model_.capacity(); }
  int64_t vocab() const override { return model_.config().vocab; }
  int max_rows() const override { return slots(); }
  int seg_rows_max() const override { return 1; }
  int prefill_chunk() const override { return prompt_.prefill_chunk(); }
  void on_begin(std::function<void()> fn) { prompt_.on_begin(std::move(fn)); }
  void meter(StepMeter *meter) { meter_ = meter; }
  void begin(int slot) override {
    prompt_.begin(slot);
    budget_.release(slot);
  }
  int kv_page_tokens() const override { return kPage; }
  int64_t kv_pool_tokens() const override { return budget_.total(); }
  int64_t kv_free_tokens() const override { return budget_.available(); }
  int64_t kv_held_tokens(int slot) const override { return budget_.held(slot); }
  bool kv_reserve(int slot, int64_t tokens) override { return tokens >= 0 && tokens <= capacity() && budget_.reserve(slot, tokens); }
  void kv_release(int slot) override {
    model_.begin_sequence(slot);
    budget_.release(slot);
  }
  bool recover(const std::exception &e) override {
    if (!prompt_.recover(e)) return false;
    budget_ = Reservations(slots(), capacity());
    last_logits_.clear();
    return true;
  }
  bool prompt_logprobs() const override { return true; }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    last_logits_.clear();
    prompt_.prefill(slot, tokens, n, next);
  }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override {
    prompt_.prefill_rows(slot, tokens, n, next, [&](int first, int count, const float *logits) {
      on_rows(first, count, logits);
      if (first + count == n) {
        last_pick_ = model_.tokens(count).back();
        last_logits_.assign(logits + (count - 1) * vocab(), logits + count * vocab());
      }
    });
  }
  int32_t prefill_pick() override { return last_logits_.empty() ? prompt_.prefill_pick() : last_pick_; }
  void prefill_logits(std::vector<float> &row) override {
    if (last_logits_.empty()) prompt_.prefill_logits(row);
    else row = last_logits_;
  }

  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    const int n = static_cast<int>(slots.size());
    if (meter_) meter_->before();
    model_.step_slots(slots.data(), tokens, n);
    if (meter_) meter_->after(n, n);
  }
  void picks(int rows, int32_t *out) override { prompt_.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { model_.logits(rows, out); }

 private:
  M &model_;
  StepAdapter<M> prompt_;
  Reservations budget_;
  StepMeter *meter_ = nullptr;
  int32_t last_pick_ = 0;
  std::vector<float> last_logits_;
};

}  // namespace xenithium::arch::deepseek4
