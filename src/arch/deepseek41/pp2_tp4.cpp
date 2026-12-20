#include "pp2_tp4.hpp"

#include "head.hpp"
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
      encoder(loader, first, dir, encoder_options(options), true) {
  const auto &stats = encoder.load_stats();
  std::fprintf(stderr, "deepseek41 PP2: cards 0-3 layers 0-19, per card dense %llu hot %lld per slot %llu bytes, %lld cold experts\n",
               static_cast<unsigned long long>(stats.dense_bytes[0]), static_cast<long long>(stats.hot_bytes[0]),
               static_cast<unsigned long long>(stats.slot_bytes), static_cast<long long>(stats.cold_experts));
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
  auto encode = [&](pp2::Chunk chunk) {
    input.recorded_ = false;
    input.run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows);
    recorded_ |= input.recorded_;
  };
  auto copy = [&](pp2::Chunk chunk) { pp_->handoff.transfer(src, dst, chunk.rows, cfg_.hidden); };
  auto decode = [&](pp2::Chunk chunk, const auto &lookahead) {
    pp_->handoff.consume();
    const bool last = chunk.begin + chunk.rows == n;
    const bool project = all_heads || last;
    run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows, project, lookahead);
    if (seg_rows && !last) {
      pp_->prefix = head_->tokens(0, chunk.rows);
      for (int c = 0; c < nc_; ++c)
        fab_.compute(c).memcpy(cards_[c]->prefix_logits, head_->card(c).logits,
                               static_cast<size_t>(chunk.rows) * head_->vocab_per_card() * sizeof(float));
    }
    if (each && project) each(chunk.begin, chunk.rows);
  };
  input.in_prompt_ = prompt;
  try {
    pp2::pipeline(n, cap, encode, copy, decode);
  } catch (...) {
    input.in_prompt_ = false;
    drain();
    throw;
  }
  input.in_prompt_ = false;
}

}  // namespace xenithium::arch::deepseek41
