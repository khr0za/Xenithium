#include "pp2_tp4.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "dspark_schedule.hpp"
#include "head.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/util/env.hpp"
#include "model_internal.hpp"

namespace xenithium::arch::deepseek41 {

namespace {
Fabric &check_cards(Fabric &parent) {
  if (parent.size() != 2 * pp2::ranks) throw std::invalid_argument("deepseek41 PP2 needs eight cards");
  for (size_t r = 0; r < parent.size(); ++r)
    if (parent.rank_index(r) != r) throw std::invalid_argument("deepseek41 PP2 requires cards 0 through 7 in order");
  return parent;
}

ModelOptions encoder_options(ModelOptions options) {
  options.dspark_path.clear();
  return options;
}

struct Receiver {
  Head::bf16 *data[pp2::ranks];
  Head::bf16 *res(int r) { return data[r]; }
};

BatchWindow slice_batch_window(const BatchWindow &win, size_t seg_begin, size_t seg_end,
                               bool coarse_tail, int step_cap) {
  BatchWindow out;
  out.segments.reserve(seg_end - seg_begin);
  int active = 0;
  int64_t pos_need = 0;
  for (size_t si = seg_begin; si < seg_end; ++si) {
    const auto &src_seg = win.segments[si];
    const int local_seg = static_cast<int>(out.segments.size());
    out.segments.push_back({src_seg.slot, src_seg.seg_index, active, src_seg.rows, src_seg.pos0});
    for (int j = 0; j < src_seg.rows; ++j) {
      auto row = win.rows[static_cast<size_t>(src_seg.row_offset + j)];
      row.seg = local_seg;
      out.rows.push_back(row);
    }
    active += src_seg.rows;
    pos_need = std::max(pos_need, src_seg.pos0 + src_seg.rows);
  }
  out.active_rows = active;
  out.bucket_rows = coarse_tail ? coarse_step_bucket(active, step_cap) : active;
  if (out.bucket_rows > out.active_rows) {
    out.rows.resize(static_cast<size_t>(out.bucket_rows), BatchWindowRow{});
  }
  out.pos_need = std::max<int64_t>(pos_need, out.bucket_rows);
  return out;
}
}  // namespace

struct pp2::Handoff::Link {
  Head &head;
  std::vector<sycl::queue> queues;

  explicit Link(Fabric &fabric, Head &sender) : head(sender) {
    for (int r = 0; r < ranks; ++r) {
      const auto family = l0::query_queue_families(fabric.ze_device(r));
      if (family.copy < 0 || family.copy == family.compute)
        throw std::runtime_error("deepseek41 PP2 requires a dedicated copy engine");
      // Import an asynchronous copy-only list in the sender's card context.
      // A default SYCL queue can route device-to-device copies to compute.
      ze_command_queue_desc_t desc{};
      desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      desc.ordinal = family.copy;
      desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
      desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      ze_command_list_handle_t list{};
      l0::check(zeCommandListCreateImmediate(fabric.ze_context(), fabric.ze_device(r), &desc, &list),
                "PP2 copy engine");
      queues.push_back(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
          {list, fabric.device(r), sycl::ext::oneapi::level_zero::ownership::transfer, Fabric::queue_props(false)},
          fabric.card_context(r)));
    }
  }

  sycl::queue &queue(int r) { return queues[r]; }
  Head::bf16 *res(int r) { return head.res(r); }
};

Model::Pipeline::Pipeline(const l0::Loader &loader, Fabric &parent, const std::string &dir, ModelOptions options)
    : first(check_cards(parent), 0, pp2::ranks), second(parent, pp2::ranks, pp2::ranks),
      encoder(loader, first, dir, encoder_options(options), true),
      continuous(util::env_unless_zero("XEN_DS41_PP2_CONTINUOUS")) {
  handoff[0].link = handoff[1].link = std::make_shared<pp2::Handoff::Link>(first, *encoder.head_);
  const auto &stats = encoder.load_stats();
  std::fprintf(stderr, "deepseek41 PP2: cards 0-3 layers 0-19, per card dense %llu hot %lld per slot %llu bytes, %lld cold experts\n",
               static_cast<unsigned long long>(stats.dense_bytes[0]), static_cast<long long>(stats.hot_bytes[0]),
               static_cast<unsigned long long>(stats.slot_bytes), static_cast<long long>(stats.cold_experts));
}

void pp2::Handoff::drain() {
  if (link) for (auto &q : link->queues) q.wait();
  pending_ = {};
}

void Model::preview_verify(int depth, float cutoff, std::vector<int> lengths, int width) {
  if (pp_ && pp_->continuous) pp_->preview = {depth, cutoff, std::move(lengths), width};
}

void Model::pipeline_groups(const int32_t *tokens, int n, bool all_heads,
                            const std::function<void(int, int)> &each, int slot) {
  auto &input = pp_->encoder;
  pp_->prefix.clear();
  pp_->carry = {};
  pp_->preview = {};
  auto send = [&](pp2::Chunk b) {
    input.run_group(tokens + b.begin, b.rows, false, {}, slot, false);
    // Separate padded allocations keep tail shapes out of the lagged mix.
    // Only the in-order sender queues see remote addresses (rank ^ 4).
    std::array<sycl::event, pp2::ranks> done;
    for (int c = 0; c < pp2::ranks; ++c) {
      auto &q = pp_->handoff[0].link->queue(c);
      const auto &src = input.group_->card[c];
      const auto &dst = group_->card[c];
      const auto ready = input.fab_.compute(c).ext_oneapi_submit_barrier();
      q.memcpy(dst.next_res, src.res, static_cast<size_t>(b.rows) * cfg_.hc * cfg_.hidden * sizeof(*src.res), ready);
      done[c] = q.memcpy(dst.next_mix, src.mix, b.rows * sizeof(*src.mix));
    }
    for (auto &e : done) e.wait_and_throw();
  };
  auto swap = [&] {
    for (int c = 0; c < pp2::ranks; ++c) {
      auto &p = group_->card[c];
      std::swap(p.res, p.next_res);
      std::swap(p.mix, p.next_mix);
    }
  };
  auto consume = [&](pp2::Chunk b, bool last) {
    run_group(tokens + b.begin, b.rows, all_heads, [&](int i, int rows) {
      if (each) each(b.begin + i, rows);
    }, slot, last || all_heads);
  };
  const int microbatch = pp2_prompt_microbatch(n, std::min(group_rows_, input.group_rows_), step_cap_);
  try {
    pp2::prompt_pipeline(n, microbatch, send, swap, consume);
    if (const auto bits = input.check_queues(false))
      throw std::runtime_error("deepseek41 PP2 stage 0 wire error " + std::to_string(bits) + input.wire_captures());
  } catch (...) {
    drain();
    throw;
  }
}

void Model::pipeline_step(const int32_t *tokens, int n, const int *slots, int seg_rows, bool prompt,
                          bool all_heads, const std::function<void(int, int)> &each) {
  auto &input = pp_->encoder;
  Receiver dst[2];
  for (int lane = 0; lane < 2; ++lane) {
    head_->lane = lane;
    for (int c = 0; c < nc_; ++c) dst[lane].data[c] = head_->res(c);
  }
  pp_->prefix.clear();
  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= cfg_.vocab) throw std::invalid_argument("deepseek41 PP2 token outside the vocabulary");

  // Split independent slots in two, but keep verification chains intact. A long prompt alternates
  // the same two stage buffers. Each stage advances its own position only after its queues finish.
  const int cap = pp2::chunk_rows(n, seg_rows, step_cap_);
  const int count = seg_rows ? n / seg_rows : 1;
  const auto preview = std::exchange(pp_->preview, {});
  const bool continuous = pp_->continuous && count >= 2 &&
                          (!draft_depth() || (head_->spark && int(preview.lengths.size()) == count)) &&
                          (count + 1) / 2 * preview.width <= step_cap_;
  auto &carry = pp_->carry;
  const bool primed = continuous && carry.matches(slots, count, pos_, tokens, seg_rows);
  if (primed) carry.commit(input.pos_, input.seq_);
  carry = {};
  bool encoder_recorded = false;
  auto encode = [&](pp2::Chunk chunk) {
    input.head_->lane = (chunk.begin / cap) & 1;
    input.recorded_ = false;
    input.run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows);
    encoder_recorded |= input.recorded_;
  };
  auto copy = [&](pp2::Chunk chunk) {
    const int lane = (chunk.begin / cap) & 1;
    auto &handoff = pp_->handoff[lane];
    handoff.transfer(*handoff.link, dst[lane], chunk.rows, cfg_.hidden);
  };
  auto draft = [&](const auto &members, const auto &anchors, const auto &starts) {
    int64_t positions[kMaxSlots]{};
    for (size_t i = 0; i < members.size(); ++i) positions[members[i]] = starts[i];
    return gpu_draft(members, anchors, preview.depth, positions);
  };
  auto decode = [&](pp2::Chunk chunk, bool last) {
    head_->lane = (chunk.begin / cap) & 1;
    pp_->handoff[head_->lane].consume();
    const bool project = all_heads || last;
    auto run = [&] {
      run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows, project);
    };
    if (seg_rows && !last) {
      // Graphs are keyed by lane and segment width. Keep the output
      // address stable even when a host request joins a greedy batch.
      std::array<float *, pp2::ranks> prefix;
      for (int c = 0; c < nc_; ++c) prefix[c] = cards_[c]->prefix_logits;
      pp2::with_logits(*head_, prefix, run);
      pp_->prefix = head_->tokens(0, chunk.rows);
      if (continuous)
        carry.predict(slots, count, pos_, cap_, tokens, seg_rows, pp_->prefix, preview.lengths,
                      preview.depth, preview.width, preview.cutoff, cfg_.eos, draft);
    } else {
      run();
      // DSpark uses lane zero for scratch. Keep the next first half
      // on the sender until the second draft has finished.
      if (carry.width && preview.depth)
        carry.predict(slots, count, pos_, cap_, tokens + chunk.begin, seg_rows, head_->tokens(0, chunk.rows),
                      preview.lengths, preview.depth, preview.width, preview.cutoff, cfg_.eos, draft, true);
    }
    if (each && project) each(chunk.begin, chunk.rows);
  };
  auto tail = [&] {
    input.head_->lane = 0;
    carry.stage(input.pos_, input.seq_, [&](const auto *ids, int rows, const int *members, int width) {
      input.run_step(ids, rows, members, width);
      encoder_recorded |= input.recorded_;
    });
  };
  input.in_prompt_ = prompt;
  try {
    pp2::pipeline(n, cap, encode, copy, [&](pp2::Chunk chunk, auto next) {
      const bool last = chunk.begin + chunk.rows == n;
      if (!last || carry.width) pp2::overlap(next, [&] { decode(chunk, last); });
      else decode(chunk, last);
    }, primed, tail);
    recorded_ |= encoder_recorded;
  } catch (...) {
    input.in_prompt_ = false;
    drain();
    throw;
  }
  input.in_prompt_ = false;
}

void Model::pipeline_window(const BatchWindow &win) {
  auto &input = pp_->encoder;
  pp_->prefix.clear();
  pp_->carry = {};
  pp_->preview = {};
  input.in_prompt_ = false;
  input.recorded_ = false;

  // Two-Batch Overlap (TBO): split multi-slot continuous-decode windows into two balanced microbatches
  // (mb0 on lane 0, mb1 on lane 1) so Stage 1 decodes mb0 while Stage 0 encodes and transfers mb1.
  if (win.segments.size() >= 2 && cards_[0]->prefix_logits != nullptr) {
    std::vector<int> seg_counts;
    seg_counts.reserve(win.segments.size());
    for (const auto &seg : win.segments) seg_counts.push_back(seg.rows);
    const int split = pp2_split_window_segments(seg_counts.data(), static_cast<int>(seg_counts.size()));
    const bool coarse_tail = win.has_masked_tail();
    const BatchWindow mb0 = slice_batch_window(win, 0, static_cast<size_t>(split), coarse_tail, step_cap_);
    const BatchWindow mb1 = slice_batch_window(win, static_cast<size_t>(split), win.segments.size(), coarse_tail, step_cap_);
    Receiver dst[2];
    for (int lane = 0; lane < 2; ++lane) {
      head_->lane = lane;
      for (int c = 0; c < nc_; ++c) dst[lane].data[c] = head_->res(c);
    }
    try {
      input.head_->lane = 0;
      input.run_window(mb0, true);
      pp_->handoff[0].transfer(*pp_->handoff[0].link, dst[0], mb0.bucket_rows, cfg_.hidden);
      pp2::overlap(
          [&] {
            input.head_->lane = 1;
            input.run_window(mb1, true);
            pp_->handoff[1].transfer(*pp_->handoff[1].link, dst[1], mb1.bucket_rows, cfg_.hidden);
          },
          [&] {
            head_->lane = 0;
            pp_->handoff[0].consume();
            std::array<float *, pp2::ranks> prefix;
            for (int c = 0; c < nc_; ++c) prefix[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->prefix_logits;
            pp2::with_logits(*head_, prefix, [&] { run_window(mb0, true); });
            pp_->prefix = head_->tokens(0, mb0.active_rows);
          });
      head_->lane = 1;
      pp_->handoff[1].consume();
      run_window(mb1, true);
      recorded_ |= input.recorded_;
    } catch (...) {
      drain();
      throw;
    }
    return;
  }

  Receiver dst0;
  input.head_->lane = 0;
  head_->lane = 0;
  for (int c = 0; c < nc_; ++c) dst0.data[c] = head_->res(c);
  try {
    input.run_window(win, true);
    auto &handoff = pp_->handoff[0];
    handoff.transfer(*handoff.link, dst0, win.bucket_rows, cfg_.hidden);
    handoff.consume();
    run_window(win, true);
    recorded_ |= input.recorded_;
  } catch (...) {
    drain();
    throw;
  }
}

}  // namespace xenithium::arch::deepseek41
