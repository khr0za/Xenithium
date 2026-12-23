// Xenithium · Inkling 2 Mini's serving backend (arch inkling2): one card (--tp 1, --card N) or two (--tp 2: cards 0 and 1,
// tensor parallel), one sequence at a time. The model reads the pack that the folder's config.json names (arch.hpp). Prompts run as forward calls of
// up to Model::max_rows() rows, --prefill-chunk tokens per engine call. A decode step is one row. Sampling runs on the
// host from the FP32 softcapped logits of the working vocabulary. DSpark attaches through
// StepAdapter::set_draft_hook (step_model.hpp). Decode and verify can replay step graphs. No prefix cache, no vision.
// XEN_INKLING2_HOST_REF=1 runs the exact CPU reference in place of the card (slow: a debug aid).
#include "xenithium/arch/inkling2/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/inkling2/arch.hpp"
#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/arch/inkling2/step_model.hpp"
#include "dspark_hook.hpp"

namespace xenithium::arch::inkling2 {

namespace {

// The rule each refusal of this arch's serve code names (serve::OptionError). inkling2 has no settings profile yet.
const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "inkling2.options", .kind = settings::RuleKind::refuses, .why = "an option arch inkling2 does not take",
                                .stage = settings::Stage::settings, .backend_checked = true};
  return r;
}

constexpr int kDefaultPrefillChunk = 256;  // prompt tokens per engine call: 4 forward calls of 64 rows
constexpr int kModelRows = 512;            // rows per forward call
constexpr int64_t kContextMax = 1048576;   // the checkpoint's positions
constexpr int64_t kContextMin = 1024;      // the sliding window (Model::open)

// The server's settings as the model's options. Throws serve::OptionError for a setting this arch cannot honour.
ModelOptions model_options(const serve::Options &o) {
  if (o.tp != 1 && o.tp != 2)
    throw serve::OptionError(option_rule(), "--tp " + std::to_string(o.tp) + ": arch inkling2 runs on one card (--tp 1, --card N) or on cards 0 and 1 (--tp 2)");
  if (!o.mtp.empty() && o.mtp != "dspark" && o.mtp != "dspark-bf16" && o.mtp != "dspark-exhaustive")
    throw serve::OptionError(option_rule(), "--mtp " + o.mtp + ": arch inkling2 drafts with the pack's DSpark: --mtp dspark (Q8_0 blocks, screen head), "
                                            "dspark-bf16 (BF16 blocks) or dspark-exhaustive (exhaustive head)");
  if (!o.drafter_model.empty())
    throw serve::OptionError(option_rule(), "--drafter-model: arch inkling2 drafts with the pack's DSpark (--mtp dspark), not a separate model");
  if (o.vision != 0) throw serve::OptionError(option_rule(), "--vision 1: arch inkling2 serves text only. The pack's vision tower is not loaded");
  if (o.hot > 0) throw serve::OptionError(option_rule(), "--hot " + std::to_string(o.hot) + ": arch inkling2 keeps every expert on the card");
  if (o.context < kContextMin || o.context > kContextMax)
    throw serve::OptionError(option_rule(), "--context " + std::to_string(o.context) + ": arch inkling2 takes " + std::to_string(kContextMin) + ".." + std::to_string(kContextMax) +
                                            " positions (32,768 B of global KV per position)");
  ModelOptions mo;
  mo.card = o.card;
  mo.tp = o.tp;
  if (o.tp == 2) mo.cards = {0, 1};
  mo.context = static_cast<int>(o.context);
  mo.max_rows = kModelRows;
  mo.host_threads = o.threads;
  mo.graph = o.graphs;
  mo.dspark = !o.mtp.empty();
  return mo;
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o), cfg_(Config::parse(cfg)) {
    const ModelOptions mo = model_options(o_);
    const auto t0 = std::chrono::steady_clock::now();
    model_ = Model::open(cfg_.basalt_path, mo);
    cfg_.apply_pack(model_->pack());
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "server: model loaded in %.1f s (%s; pack %s); 1 slot x %d positions; working vocab %d, eos %d, pad %d\n", load_s,
                 mo.host_reference ? "CPU reference, XEN_INKLING2_HOST_REF=1" : (mo.tp == 2 ? std::string("TP2, cards 0 and 1") : "TP1, card " + std::to_string(mo.card)).c_str(),
                 cfg_.basalt_path.c_str(),
                 model_->context(), model_->vocab(), static_cast<int>(model_->eos()), static_cast<int>(model_->pad()));
    const int chunk = o_.prefill_chunk > 0 ? o_.prefill_chunk : kDefaultPrefillChunk;
    adapter_ = make_step_model(*model_, chunk);
    if (o_.slots != 1) std::fprintf(stderr, "server: --slots %d: arch inkling2 holds 1 sequence, so 1 slot. More requests wait in the queue\n", o_.slots);
    std::fprintf(stderr, "server: prompts run in forward calls of up to %d rows, %d tokens per prefill call; a decode step is one row; step graphs %s\n",
                 model_->max_rows(), adapter_->prefill_chunk(), mo.graph && !mo.host_reference ? "on" : "off");
    if (mo.dspark) {
      hook_ = std::make_unique<DsparkHook>(*model_, o_.mtp == "dspark-bf16" ? DsparkBlockQuant::Bf16 : DsparkBlockQuant::Q8_0,
                                           o_.mtp == "dspark-exhaustive" ? DsparkHeadMode::Exhaustive : DsparkHeadMode::Screen);
      if (!mo.host_reference) hook_->adapt_depth(*model_);
      adapter_->set_draft_hook(hook_.get());
      std::fprintf(stderr, "server: speculative decoding with DSpark (--mtp %s): up to %d drafts, %s, verify windows of up to %d rows\n", o_.mtp.c_str(),
                   hook_->depth(), mo.host_reference ? "fixed depth" : "adaptive depth (DsparkDepthPolicy, verify times measured at load)", kVerifyRowsMax);
    } else {
      std::fprintf(stderr, "server: speculative decoding off (--mtp dspark turns on the pack's DSpark drafter)\n");
    }
  }

  // Fix B: the server stops the engine first, then calls this before the model's memory is released.
  void drain() override {
    if (model_) model_->drain();
  }
  ~Backend() override {
    adapter_.reset();  // the adapter refers to the model and the hook
    if (model_) model_->drain();
    hook_.reset();     // the drafter frees its memory on the model's queue
  }

  core::StepModel &step_model() override { return *adapter_; }
  int64_t vocab() const override { return model_->vocab(); }
  double prefill_part_ms() const override { return 0; }  // one slot: prompt calls never split
  std::string drafter() const override { return hook_ ? "dspark" : "none"; }
  std::vector<int32_t> stop_ids() const override {
    std::vector<int32_t> ids;
    if (model_->eos() >= 0 && model_->eos() < model_->vocab()) ids.push_back(model_->eos());
    return ids;
  }

  // The warm-up: one greedy and one sampled request, so the first user request does not pay the first calls.
  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    const auto para = tok.encode("The river runs past the old mill, where the miller kept a ledger of every sack of grain that came in from the farms. ");
    if (para.empty()) return;
    std::vector<int32_t> text;
    while (static_cast<int>(text.size()) < model_->max_rows() + 8) text.insert(text.end(), para.begin(), para.end());
    text.resize(static_cast<size_t>(std::min<int64_t>(model_->max_rows() + 8, model_->context() / 2)));
    core::WarmRequest g;
    g.prompt = text;
    g.params.temperature = 0;
    g.params.max_tokens = 8;
    g.params.ignore_eos = true;
    core::WarmRequest s = g;
    s.params.temperature = 0.7f;
    s.params.top_p = 0.9f;
    s.params.has_seed = true;
    s.params.seed = 1;
    s.params.max_tokens = 4;
    const double ms = be.warm_up({{g}, {s}});
    std::fprintf(stderr, "server: warm-up took %.0f ms\n", ms);
  }

 private:
  serve::Options o_;
  Config cfg_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<DsparkHook> hook_;
  std::unique_ptr<StepAdapter> adapter_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"inkling2", {"inkling2"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o, cfg); },
          nullptr};
}

}  // namespace xenithium::arch::inkling2
