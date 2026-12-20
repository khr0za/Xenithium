#pragma once

#include "batch.hpp"
#include "dspark.hpp"
#include "pages.hpp"
#include "xenithium/arch/deepseek4/serve.hpp"

namespace xenithium::arch::deepseek4 {

struct BatchSettings : ServeSettings {
  std::string dspark_path;
  int depth = 0;
};

inline BatchSettings batch_settings(const serve::Options &o) {
  // The public single-row adapter has no drafter. Validate its other options
  // separately, then apply the TP8 batch adapter's DSpark constraints.
  auto target = o;
  target.mtp.clear();
  BatchSettings s{check_options(target), {}, 0};
  if (o.slots > kBatchSlots) throw serve::OptionError(option_rule(), "deepseek4 requires --slots 1..16");
  s.slots = o.slots;
  s.step_rows = o.step_rows_or(kBatchSlots);
  if (s.step_rows < s.slots) throw serve::OptionError(option_rule(), "deepseek4 needs one step row per slot");
  if (!o.mtp.empty()) {
    if (o.tp != 8 || o.slots != 1 || s.step_rows < 2)
      throw serve::OptionError(option_rule(), "deepseek4 DSpark requires --tp 8 --slots 1 and at least two step rows");
    const std::filesystem::path dir = o.mtp == "dspark" ? o.model_dir : o.mtp;
    s.dspark_path = (dir / "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf").string();
    if (!std::filesystem::is_regular_file(s.dspark_path))
      throw serve::OptionError(option_rule(), "deepseek4 DSpark sidecar missing at " + s.dspark_path);
    s.depth = std::min(DSpark::max_depth, s.step_rows - 1);
  }
  return s;
}

// The single-sequence adapter owns prompt callback bookkeeping and recovery.
// Decode has a separate contract: one row per slot in scheduler order.
template <class M>
class BatchAdapter final : public core::StepModel {
 public:
  BatchAdapter(M &model, int chunk, int depth = 0, Propose propose = {})
      : model_(model), prompt_(model, chunk), budget_(model.slots(), model.capacity()), depth_(depth), propose_(std::move(propose)) {}

  int slots() const override { return model_.slots(); }
  int64_t capacity() const override { return model_.capacity(); }
  int64_t vocab() const override { return model_.config().vocab; }
  int max_rows() const override { return std::max(slots(), seg_rows_max()); }
  int seg_rows_max() const override { return 1 + depth_; }
  int draft_depth(int sequences) const override { return sequences == 1 ? depth_ : 0; }
  int64_t kv_ahead(int depth) const override { return 1 + depth; }
  std::vector<int32_t> first_drafts(int slot, int32_t anchor, int depth, int sequences) override {
    if (!draft_depth(sequences) || slot != 0) return {};
    return propose_(0, anchor, std::min(depth, depth_));
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    if (!depth_ || segs.size() != 1 || segs[0].slot != 0 || segs[0].parent || !segs[0].tokens ||
        segs[0].rows < 1 || segs[0].rows > seg_rows_max())
      throw std::invalid_argument("deepseek4 DSpark expects one verify chain");
    if (meter_) meter_->before();
    model_.step(segs[0].tokens, segs[0].rows, 0);
    verified_ = segs[0].rows;
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    if (a.size() != 1 || a[0].path || !a[0].next || a[0].n < 1 || a[0].n > verified_)
      throw std::invalid_argument("deepseek4 DSpark expects a verified prefix");
    const auto &prefix = a[0];
    auto ids = propose_(verified_ - prefix.n, prefix.next[prefix.n - 1], std::min(prefix.depth, depth_));
    verified_ = 0;
    if (meter_) meter_->after(prefix.n, prefix.n);
    return {std::move(ids)};
  }
  int prefill_chunk() const override { return prompt_.prefill_chunk(); }
  void on_begin(std::function<void()> fn) { prompt_.on_begin(std::move(fn)); }
  void meter(StepMeter *meter) { meter_ = meter; }
  void begin(int slot) override {
    verified_ = 0;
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
  int depth_, verified_ = 0;
  Propose propose_;
  StepMeter *meter_ = nullptr;
  int32_t last_pick_ = 0;
  std::vector<float> last_logits_;
};

}  // namespace xenithium::arch::deepseek4
