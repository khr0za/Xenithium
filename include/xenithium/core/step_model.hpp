// Xenithium · Optional 2-phase PP2 x TP4 decode pipeline interface for StepModel implementations.
// Queried via dynamic_cast<Pp2DecodePipeline *>(&m_) inside BatchEngine::loop() so StepModel's
// vtable and batch_engine.hpp stay unchanged.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/core/batch_engine.hpp"

namespace xenithium::core {

class Pp2DecodePipeline {
 public:
  virtual ~Pp2DecodePipeline() = default;

  // True when deterministic 2-microbatch PP2 decode (B >= 4) is available on this model.
  virtual bool pp2_2mb_enabled() const = 0;

  // Maximum physical rows one PP2 microbatch may carry on Stage 0 / Stage 1.
  virtual int pp2_mb_row_cap() const = 0;

  // Start Stage 0 (Socket 0) on `lane` (0 or 1) for a bare microbatch (1 row per slot).
  // When `async` is true, Stage 0 runs concurrently on Socket 0 until pp2_stage0_join(lane).
  // When `defer_dst0_copy` is true and lane == 0, the Copy Engine residual transfer to Stage 1
  // lane 0 waits until pp2_stage0_join(0) so Socket 1 DSpark never races on lane 0 scratch.
  virtual void pp2_stage0_step_start(int lane, const std::vector<int> &slots, const int32_t *tokens,
                                     bool async, bool defer_dst0_copy) = 0;

  // Start Stage 0 (Socket 0) on `lane` (0 or 1) for a uniform-width speculative microbatch.
  // All segments in `segs` share uniform `width` (short chains padded with their anchor token).
  virtual void pp2_stage0_verify_start(int lane, const std::vector<StepModel::SpecSeg> &segs,
                                       int width, bool async, bool defer_dst0_copy) = 0;

  // Wait for the in-flight async Stage 0 on `lane` and launch any deferred lane-0 Copy Engine transfer.
  virtual void pp2_stage0_join(int lane) = 0;

  // Run Stage 1 (Socket 1) on `lane` for a bare microbatch whose Stage 0 already completed.
  // After return, StepModel::picks / logits / logits_cands read this microbatch's rows.
  virtual void pp2_stage1_step_finish(int lane, const std::vector<int> &slots, const int32_t *tokens) = 0;

  // Run Stage 1 (Socket 1) on `lane` for a uniform-width speculative microbatch whose Stage 0 completed.
  // After return, StepModel::picks / logits / logits_cands / accept read and commit this microbatch.
  virtual void pp2_stage1_verify_finish(int lane, const std::vector<StepModel::SpecSeg> &segs, int width) = 0;

  // Drain and discard any pending 2-phase Stage 0 work (error recovery, shutdown, or abort).
  virtual void pp2_stage0_drain() = 0;

  // For the XEN_DEPTH_TRACE=1 stage times: the wall ms of the last joined Stage 0 step (0 without the trace) and the
  // first layer of Stage 1.
  struct StageInfo {
    double stage0_ms = 0;
    int split = 0;
  };
  virtual StageInfo pp2_stage_info() const { return {}; }

  // The engine picks the rows of a half (Pp2RowBudget). false: draft_depth fixes them.
  virtual bool pp2_auto_rows() const { return false; }
};

// Minimum active decoding requests required to enter deterministic 2-microbatch PP2 decode.
inline constexpr int kPp2TwoMbMinBatch = 4;

// Balanced disjoint half size for initial split of `total` (>= 4) active decoding slots.
inline constexpr int pp2_two_mb_first_half(int total) { return (total + 1) / 2; }

// Overlap `other_n` ready slots on Stage 0 with `inflight_n` slots on Stage 1 while total active
// decode stays >= 4, balance stays within +-2 slots, and `other_n` fits the Stage 0 row cap.
inline constexpr bool pp2_two_mb_can_overlap(int inflight_n, int other_n, int total_n, int mb_row_cap) {
  return total_n >= kPp2TwoMbMinBatch && inflight_n >= 1 && other_n >= 1 && other_n <= mb_row_cap &&
         other_n <= inflight_n + 2 && inflight_n <= other_n + 2;
}

}  // namespace xenithium::core
