// DeepSeek 4.1 resident prompt groups share the usual step/DSpark adapter.
// BatchEngine honors snap_align() for budgeted prefill even without snapshots.
#pragma once

#include "xenithium/arch/deepseek41/serve.hpp"

namespace xenithium::arch::deepseek41 {

// The default 100 ms budget fell to the engine's 64-row minimum on B70.
// Keep at least 512 rows together while other slots decode. The engine
// absorbs a short tail into the preceding call, hence the 2*alignment
// minimum chunk. Leave nondefault latency/chunk choices alone.
inline int prompt_alignment(const serve::Options &o, int cards, int slots, int group_rows, bool resident) {
  if (!resident || cards != 8 || slots < 4 || o.prefill_chunk > 0 || o.prefill_stall_ms != serve::Options{}.prefill_stall_ms)
    return 1;
  return group_rows >= 1024 && group_rows % 512 == 0 ? 512 : 1;
}

// StepAdapter is final. Delegate all its overrides and supply only the
// prompt boundary policy here, without changing other BatchEngine clients.
template <class M>
class GroupedSteps final : public core::StepModel {
 public:
  GroupedSteps(M &m, int chunk, int alignment) : steps(m, chunk), alignment_(alignment) {}
  StepAdapter<M> steps;
  int snap_align() const override { return alignment_; }
  int slots() const override { return steps.slots(); }
  int64_t capacity() const override { return steps.capacity(); }
  int64_t vocab() const override { return steps.vocab(); }
  int max_rows() const override { return steps.max_rows(); }
  int draft_depth(int n) const override { return steps.draft_depth(n); }
  int64_t kv_ahead(int d) const override { return steps.kv_ahead(d); }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int n) override {
    return steps.first_drafts(slot, first, depth, n);
  }
  void verify(const std::vector<SpecSeg> &v) override { steps.verify(v); }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &v) override { return steps.accept(v); }
  int prefill_chunk() const override { return steps.prefill_chunk(); }
  void begin(int slot) override { steps.begin(slot); }
  void prefill(int slot, const int32_t *t, int n, int32_t next) override { steps.prefill(slot, t, n, next); }
  bool prompt_logprobs() const override { return steps.prompt_logprobs(); }
  void prefill_rows(int slot, const int32_t *t, int n, int32_t next, const RowsFn &f) override {
    steps.prefill_rows(slot, t, n, next, f);
  }
  int32_t prefill_pick() override { return steps.prefill_pick(); }
  void prefill_logits(std::vector<float> &v) override { steps.prefill_logits(v); }
  void step(const std::vector<int> &slots, const int32_t *t) override { steps.step(slots, t); }
  void picks(int rows, int32_t *out) override { steps.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { steps.logits(rows, out); }
  bool recover(const std::exception &e) override { return steps.recover(e); }

 private:
  int alignment_;
};

}  // namespace xenithium::arch::deepseek41
