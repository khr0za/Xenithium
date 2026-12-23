// Changed by khr0za.
// Xenithium · NemoChonk-Nano's serving backend (arch nemochonk): 1, 2 or 4 cards, --slots sequences at once (1..16), each
// with the whole --context. It drafts with the pack's MTP layer (mtp/), or with a DFlash 2 checkpoint (--drafter-model).
#include "xenithium/arch/nemochonk/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::nemochonk {

namespace {

// The rule each refusal of this arch's serve code names (serve::OptionError).
const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "nemochonk.options", .kind = settings::RuleKind::refuses, .why = "an option arch nemochonk does not take",
                                .stage = settings::Stage::settings, .backend_checked = true};
  return r;
}

// One prefix-cache entry's recurrent state over all cards; its KV comes on top (kv_block_bytes per token and block).
constexpr double kSnapshotBytes = kGdpBlocks * 4.0 * (3 * 16896 + 24 * 64 * 128);

// The folder of the MTP layer this load drafts with, empty = none.
std::string mtp_dir(const serve::Options &o) {
  if (o.drafter == 0 || !o.drafter_model.empty()) return {};
  const std::filesystem::path d = o.mtp.empty() || o.mtp == "self" ? std::filesystem::path(o.model_dir) / "mtp" : std::filesystem::path(o.mtp);
  if (std::filesystem::exists(d / "mtp-dense.safetensors")) return d.string();
  if (!o.mtp.empty()) throw serve::OptionError(option_rule(), "--mtp " + o.mtp + ": no mtp-dense.safetensors in " + d.string());
  return {};
}

ModelOptions model_options(const serve::Options &o) {
  if (o.slots < 1 || o.slots > kMaxSlots) throw serve::OptionError(option_rule(), "--slots " + std::to_string(o.slots) + ": arch nemochonk holds 1.." + std::to_string(kMaxSlots) + " sequences");
  ModelOptions mo;
  mo.dir = o.model_dir;
  mo.context = static_cast<int>(o.context);
  mo.slots = o.slots;
  mo.graphs = o.graphs;
  mo.kv = kv_mode_of(o.kv);
  mo.chunk = o.prefill_chunk;
  mo.vram_reserve_gib = std::max(0.5, o.reserve_gib);
  if (o.prefix_cache && o.prefix_cache_gib > 0) mo.snapshots = static_cast<int>(std::min(128.0, o.prefix_cache_gib * 1073741824.0 / kSnapshotBytes));
  mo.mtp = mtp_dir(o);
  mo.mtp_depth = std::clamp(o.mtp_depth, 1, 3);
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!DFlashConfig::is_dflash(o.drafter_model)) throw serve::OptionError(option_rule(), "--drafter-model " + o.drafter_model + ": not a DFlash 2 checkpoint");
    const DFlashConfig dc = DFlashConfig::load(o.drafter_model, kGpuSampleMaxRows);
    if (!dc.fits_target(3072, 40) || dc.vocab != 262144)
      throw serve::OptionError(option_rule(), "--drafter-model " + o.drafter_model + ": hidden size " + std::to_string(dc.hidden) + ", vocabulary " + std::to_string(dc.vocab) + ", " +
                                                  dc.target_layers_text() + "; NemoChonk-Nano has 3072, 262144 and 40 blocks");
    // Measured by B-Line: a verify's experts cost more with each row, so the trees stay small.
    const serve::Options def;
    mo.dflash_dir = o.drafter_model;
    mo.dflash_dense_bytes = o.drafter_int4 ? 4 : 1;
    mo.dflash_defer = o.drafter_defer;
    mo.dflash_tree = std::clamp(o.drafter_tree, 0, kGpuSampleMaxRows - 1);
    mo.dflash_tree_wide = o.drafter_tree_wide != def.drafter_tree_wide ? o.drafter_tree_wide : o.tp == 4 ? 7 : 5;
    mo.dflash_cut = o.drafter_cut != def.drafter_cut ? o.drafter_cut : o.tp == 4 ? 0.25 : 0.08;
    mo.dflash_tree_noise = o.drafter_tree_noise;
  }
  return mo;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) {
    const ModelOptions mo = model_options(o);
    const auto t0 = std::chrono::steady_clock::now();
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o.tp, o.card, "nemochonk", true, true), false);
    model_ = Model::open(*loader_, *fab_, mo);
    std::fprintf(stderr, "server: model loaded in %.1f s (TP%zu); %d slots x %d tokens, KV %s%s; %.2f GiB of VRAM free on the tighter card\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), fab_->size(), mo.slots, mo.context,
                 mo.kv == KvMode::int4 ? "int4" : mo.kv == KvMode::int8_v4 ? "int8-v4" : "fp16", o.kv == "int8" ? " (--kv int8 is INT8 K and INT4 V here)" : "",
                 serve::vram_free_gib(*loader_, *fab_));
    std::fprintf(stderr, "server: drafter %s\n", drafter().c_str());
    serve::log_prefix_cache(model_->snap_capacity(), kSnapshotBytes / static_cast<double>(fab_->size()), kSnapshotBytes / static_cast<double>(fab_->size()), o, true,
                            static_cast<int>(std::max<size_t>(fab_->size(), 2)) - 2);
  }

  void drain() override { model_->drain(); }
  core::StepModel &step_model() override { return *model_; }
  int64_t vocab() const override { return model_->vocab(); }
  double prefill_part_ms() const override { return 0; }  // a prompt call runs whole
  std::string drafter() const override { return model_->has_dflash() ? "dflash2" : model_->draft_depth(1) > 0 ? "mtp" : "none"; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::vector<int32_t> stop_ids() const override { return {2}; }  // </s>: a pack has no generation_config.json

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    const double ms = be.warm_up(serve::warm_plan(tok, model_->prefill_chunk(), model_->capacity(), false, model_->slots()));
    std::fprintf(stderr, "server: warm-up took %.0f ms\n", ms);
  }

 private:
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"nemochonk", {"nemochonk"},
          [](const serve::Options &o, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o); }, nullptr};
}

}  // namespace xenithium::arch::nemochonk
