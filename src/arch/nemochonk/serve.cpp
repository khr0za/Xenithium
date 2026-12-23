// Changed by khr0za.
// Xenithium · serving backend for Mistral 5 NemoChonk-Nano-95B-A7B-Preview (TP=2 on 2x Arc Pro B70).
#include "xenithium/arch/nemochonk/serve.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/arch/nemochonk/step_model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::nemochonk {

namespace {

class NemoChonkBackend final : public serve::Backend {
 public:
  NemoChonkBackend(const serve::Options &o, const model::ModelConfig &cfg)
      : loader_(l0::Loader::open()),
        ranks_(serve::cards_for(loader_, o.tp, o.card, "nemochonk", false, true)),
        fab_(loader_, ranks_, util::env_flag("XEN_DEC_PROFILE")),  // event times cost host time: only for a profile
        model_(loader_, fab_, cfg.dir(), make_opts(o)),
        adapter_(model_) {
    const auto &st = model_.load_stats();
    std::fprintf(stderr,
                 "server: nemochonk loaded in %.1fs (dense %.1fs, experts %.1fs), ~%.2f GiB VRAM/card, TP=%d, slots=%d, ctx=%lld, kv=%s, drafter=%s, experts=%lld/%lld hot\n",
                 st.total_s, st.dense_s, st.experts_s, st.vram_per_card_gib, model_.cards(), model_.slots(),
                 static_cast<long long>(model_.capacity()), (o.kv != "bf16" ? "int8" : "bf16"),
                 model_.has_mtp() ? "mtp" : "none",
                 static_cast<long long>(st.hot_experts), static_cast<long long>(st.total_experts));
    if (st.host_experts_gib > 0.0) {
      std::fprintf(stderr, "server: nemochonk cold experts in pinned host RAM: %.2f GiB total\n", st.host_experts_gib);
    }
    if (const double free_gib = serve::vram_free_gib(loader_, fab_); free_gib >= 0)
      std::fprintf(stderr, "server: free VRAM on tighter card after load: %.2f GiB\n", free_gib);
    serve::log_prefix_cache(model_.snap_capacity(), static_cast<double>(model_.snap_card_bytes()),
                            static_cast<double>(model_.snap_card_bytes()), o, /*first_use=*/true);
  }

  core::StepModel &step_model() override { return adapter_; }
  int64_t vocab() const override { return model_.config().vocab; }
  double prefill_part_ms() const override { return 0; }
  void drain() override { model_.drain(); }

  void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    // Quick 1-token warmup to prime SYCL queues and caches without burning time on huge chunks.
    std::vector<int32_t> prompt = {1, tok.token_id("[INST]") >= 0 ? tok.token_id("[INST]") : 3};
    core::WarmRequest req;
    req.prompt = prompt;
    req.params.temperature = 0.0f;
    req.params.max_tokens = 2;
    engine.warm_up({{req}});
    std::fprintf(stderr, "server: nemochonk warm-up done\n");
  }

  std::vector<server::Device> devices() const override { return serve::devices_of(loader_, fab_); }
  std::string drafter() const override { return model_.has_mtp() ? "mtp" : "none"; }

 private:
  static ModelOptions make_opts(const serve::Options &o) {
    ModelOptions mo;
    mo.slots = std::clamp(o.slots, 1, 16);
    mo.context = o.context > 0 ? std::min<int64_t>(o.context, 1048576) : 131072;
    mo.prefill_chunk = o.prefill_chunk > 0 ? std::clamp(o.prefill_chunk, 16, 4096) : 4096;
    mo.threads = o.threads > 0 ? o.threads : 16;
    mo.dense_int8 = (o.gdn_w4 != "bf16");
    if (o.draft_head == "int4") mo.draft_head = DraftHead::int4;
    if (o.draft_head == "int8") mo.draft_head = DraftHead::int8;
    mo.kv_int8 = (o.kv != "bf16");
    mo.kv_pool_tokens = o.kv_pool_tokens;
    mo.wire_bf16 = (o.wire != "fp32");
    mo.graphs = o.graphs;
    mo.mtp = (o.drafter != 0);
    mo.mtp_depth = o.mtp_depth > 0 ? std::clamp(o.mtp_depth, 1, 3) : 3;
    mo.hot_experts = o.hot;
    mo.reserve_gib = o.reserve_gib > 0.0 ? std::max(o.reserve_gib, 0.5) : 0.75;
    mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0.0;
    return mo;
  }

  l0::Loader loader_;
  std::vector<size_t> ranks_;
  Fabric fab_;
  Model model_;
  StepModelAdapter adapter_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {
      .name = "nemochonk",
      .archs = {"nemochonk"},
      .open = [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> {
        return std::make_unique<NemoChonkBackend>(o, cfg);
      },
      .demand = nullptr,
      .lora_archs = {},
  };
}

}  // namespace xenithium::arch::nemochonk
