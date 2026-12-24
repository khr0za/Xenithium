// Changed by khr0za.
// Xenithium · serving backend for Mistral 5 NemoChonk-Nano-95B-A7B-Preview (TP=2 on 2x Arc Pro B70).
#include "xenithium/arch/nemochonk/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/arch/nemochonk/step_model.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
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
        vision_(o.vision ? VisionConfig::parse(cfg) : VisionConfig{}),
        model_(loader_, fab_, cfg.dir(), make_opts(o, vision_, static_cast<int>(fab_.size()))),
        adapter_(model_) {
    if (o.prefill_fair) adapter_.set_long_rows(serve::kFairPromptRows);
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
    if (vision_.present) {
      const auto t0 = std::chrono::steady_clock::now();
      const int patches = max_patches(vision_, o.vision_max_pixels);
      auto tower = std::make_unique<VisionTower>(fab_, model::Checkpoint::open(cfg.dir()), vision_, patches, std::max(1, o.threads));
      images_ = std::make_unique<ImageStore>(std::move(tower), vision_, model_.config().vocab, o.vision_max_pixels, kImageRowBytes);
      model_.set_images(images_.get());
      std::fprintf(stderr, "server: nemochonk image encoder loaded in %.1fs, at most %.2f GiB/card, images up to %lld pixels (%d tokens)\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                   static_cast<double>(VisionTower::card_bytes(vision_, model_.cards(), patches)) / 1073741824.0,
                   static_cast<long long>(o.vision_max_pixels), patches / (vision_.merge * vision_.merge));
    }
    if (const double free_gib = serve::vram_free_gib(loader_, fab_); free_gib >= 0)
      std::fprintf(stderr, "server: free VRAM on tighter card after load: %.2f GiB\n", free_gib);
    serve::log_prefix_cache(model_.snap_capacity(), static_cast<double>(model_.snap_card_bytes()),
                            static_cast<double>(model_.snap_card_bytes()), o, /*first_use=*/true);
  }

  core::StepModel &step_model() override { return adapter_; }
  int64_t vocab() const override { return model_.config().vocab; }
  double prefill_part_ms() const override { return adapter_.prefill_layers() > 0 ? 12 : 0; }  // or a decode step, when that is longer
  void drain() override { model_.drain(); }
  server::MediaHook *media() override { return images_.get(); }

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
  static constexpr size_t kImageRowBytes = size_t{8} << 30;  // host RAM for encoded images: about 650 of 1920 x 1200

  static ModelOptions make_opts(const serve::Options &o, const VisionConfig &vc, int cards) {
    if (o.vision && !vc.present)
      throw serve::OptionError(settings::engine_rule(settings::EngineRule::no_vision_tower), "--vision 1: " + o.model_dir + " has no vision_encoder (params.json)");
    ModelOptions mo;
    if (vc.present) mo.later_bytes = VisionTower::card_bytes(vc, cards, max_patches(vc, o.vision_max_pixels));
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
    mo.store = o.prefix_cache && !o.kv_store_dir.empty();
    mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0.0;
    return mo;
  }

  l0::Loader loader_;
  std::vector<size_t> ranks_;
  Fabric fab_;
  VisionConfig vision_;
  Model model_;
  std::unique_ptr<ImageStore> images_;  // --vision 1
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
