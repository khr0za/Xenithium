#include "pp2_tp4.hpp"

#include "head.hpp"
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

struct Endpoint {
  Fabric &fabric;
  Head &head;
  sycl::queue &queue(int r) { return fabric.compute(r); }
  Head::bf16 *res(int r) { return head.res(r); }
};
}  // namespace

Model::Pipeline::Pipeline(const l0::Loader &loader, Fabric &parent, const std::string &dir, ModelOptions options)
    : first(check_cards(parent), 0, pp2::ranks), second(parent, pp2::ranks, pp2::ranks),
      encoder(loader, first, dir, encoder_options(options), true),
      continuous(util::env_unless_zero("XEN_DS41_PP2_CONTINUOUS")) {
  const auto &stats = encoder.load_stats();
  std::fprintf(stderr, "deepseek41 PP2: cards 0-3 layers 0-19, per card dense %llu hot %lld per slot %llu bytes, %lld cold experts\n",
               static_cast<unsigned long long>(stats.dense_bytes[0]), static_cast<long long>(stats.hot_bytes[0]),
               static_cast<unsigned long long>(stats.slot_bytes), static_cast<long long>(stats.cold_experts));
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
      auto &q = input.fab_.compute(c);
      const auto &src = input.group_->card[c];
      const auto &dst = group_->card[c];
      q.memcpy(dst.next_res, src.res, static_cast<size_t>(b.rows) * cfg_.hc * cfg_.hidden * sizeof(*src.res));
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
  try {
    pp2::prompt_pipeline(n, group_rows_, send, swap, consume);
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
  Endpoint src{pp_->first, *input.head_}, dst{pp_->second, *head_};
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
  auto encode = [&](pp2::Chunk chunk) {
    input.head_->lane = (chunk.begin / cap) & 1;
    input.recorded_ = false;
    input.run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows);
    recorded_ |= input.recorded_;
  };
  auto copy = [&](pp2::Chunk chunk) {
    head_->lane = input.head_->lane;
    pp_->handoff[head_->lane].transfer(src, dst, chunk.rows, cfg_.hidden);
  };
  auto decode = [&](pp2::Chunk chunk, const auto &lookahead) {
    pp_->handoff[head_->lane].consume();
    const bool last = chunk.begin + chunk.rows == n;
    const bool project = all_heads || last;
    run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows, project, lookahead);
    if (seg_rows && !last) {
      pp_->prefix = head_->tokens(0, chunk.rows);
      for (int c = 0; c < nc_; ++c)
        fab_.compute(c).memcpy(cards_[c]->prefix_logits, head_->card(c).logits,
                               static_cast<size_t>(chunk.rows) * head_->vocab_per_card() * sizeof(float));
      if (continuous) {
        auto draft = [&](const auto &first, const auto &anchors, const auto &starts) {
          int64_t positions[kMaxSlots]{};
          for (size_t i = 0; i < first.size(); ++i) positions[first[i]] = starts[i];
          return gpu_draft(first, anchors, preview.depth, positions);
        };
        carry.predict(slots, count, pos_, cap_, tokens, seg_rows, pp_->prefix, preview.lengths,
                      preview.depth, preview.width, preview.cutoff, cfg_.eos, draft);
      }
    }
    if (each && project) each(chunk.begin, chunk.rows);
  };
  // Stage 1 has submitted the last half. Prepare the next first half
  // on the other socket. Both queues finish before returning to the engine,
  // so a prompt, cancellation or slot reset can simply forget this result.
  auto tail = [&] {
    if (!carry.width) return;
    input.head_->lane = 0;
    carry.stage(input.pos_, input.seq_, [&](const auto *ids, int rows, const int *members, int width) {
      input.run_step(ids, rows, members, width);
      recorded_ |= input.recorded_;
    });
  };
  input.in_prompt_ = prompt;
  try {
    pp2::pipeline(n, cap, encode, copy, decode, primed, tail);
  } catch (...) {
    input.in_prompt_ = false;
    drain();
    throw;
  }
  input.in_prompt_ = false;
}

}  // namespace xenithium::arch::deepseek41
