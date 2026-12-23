// Changed by khr0za.
// Xenithium · the serving backends: how an arch's runtime is opened behind the generic server.
// blueshift-server is written against this interface only. It parses serve:Options, opens the checkpoint's arch
// (model:open_arch), then asks the backend registry for the runtime that serves that arch. The backend loads its
// model, prints its load lines, owns every object it built (loader, fabric, model, the core:StepModel adapter), and
// runs what has to happen between the batch engine's creation and the first request (the warm-up, a KV pool sized to
// the VRAM left, graphs recorded ahead). Adding a runtime = an src/arch/<id>/serve.cpp with its `serve_entry` + one
// line in src/serve/registry.cpp (explicit, like model:arch_registry: a static library drops self-registering
// objects).
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/memory/plan.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/route_record.hpp"
#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/settings/finding.hpp"
#include "xenithium/settings/rule.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace xenithium {
class Fabric;
namespace l0 {
class Loader;
}
namespace arch {
class VisionStore;
}
}  // namespace xenithium

namespace xenithium::serve {

// A bad or unsupported option, found while the backend validates or opens: the server prints the message and exits 2.
// Thrown only before the model is built (an exception out of a half-built model ends the process instead: see
// tools/server/main.cpp). Every throw names the declared rule it judges (settings::Rule: its id, settings and stage),
// so the refusal is listed with the rest (the docs' "What the server refuses", --check).
class OptionError : public std::runtime_error {
 public:
  // Inline: the host-only option checks (deepseek41/serve.hpp, its host test) throw it without the GPU engine library.
  OptionError(const settings::Rule &rule, const std::string &message)
      : std::runtime_error(message),
        finding_{.rule = std::string(rule.id), .keys = {rule.keys.begin(), rule.keys.end()}, .message = message, .stage = rule.stage} {}
  OptionError(settings::Finding finding, const std::string &message)  // a finding of settings::check, as printed
      : std::runtime_error(message), finding_(std::move(finding)) {}
  [[nodiscard]] const settings::Finding &finding() const { return finding_; }

 private:
  settings::Finding finding_;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual core::StepModel &step_model() = 0;
  virtual int64_t vocab() const = 0;  // logits row length (structured-output token masks)
  // The arch's prefill part length while others decode (--prefill-part-ms -1), ms.
  virtual double prefill_part_ms() const = 0;
  // Everything between the batch engine's creation and listening: the warm-up when `warmup, and what depends on it.
  virtual void start(core::BatchEngine &engine, const text::Tokenizer &tok, bool warmup) = 0;
  // A clean stop, after the engine stopped: waits until every queue on every card is idle, so that nothing the model
  // frees next is still read by a copy or a kernel.
  virtual void drain() = 0;
  // Image input (--vision 1 on a checkpoint with a vision tower): the hook the server hands decoded images to;
  // nullptr = text only (image parts answer 400).
  virtual server::MediaHook *media() { return nullptr; }
  // The cards the model runs on, in rank order (GET /v1/models reports them, and their count as the TP width).
  virtual std::vector<server::Device> devices() const { return {}; }
  // The drafter it runs, for GET /v1/models: "none", "mtp", "dflash2", "dspine" (with "+mtp" when both draft)
  virtual std::string drafter() const { return {}; }
  // Token ids that also end a reply, added to the server's EOS ids (generation_config.json, else <|im_end|> /
  // <|endoftext|>): for a model folder without generation_config.json, or a model whose turns can end at more than one
  // token. Default: none.
  virtual std::vector<int32_t> stop_ids() const { return {}; }
};

struct BackendEntry {
  std::string_view name;  // the runtime ("qwen35" also serves the llama and flint archs)
  std::vector<std::string_view> archs;  // model:Arch ids it serves
  std::unique_ptr<Backend> (*open)(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id);
  // --plan: what the load takes (memory::Demand: the memory calculator fits it to the cards), from the checkpoint
  // headers and the options alone - no device, no model load; throws OptionError for options the arch refuses.
  // nullptr = the runtime has no plan (the server says so).
  memory::Demand (*demand)(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) = nullptr;
  // The archs (of `archs`) whose runtime places a LoRA adapter (--lora). Empty = none: open_backend / plan_backend
  // refuse the option for every other arch, so a runtime without adapter code never ignores it.
  std::vector<std::string_view> lora_archs = {};
};

const std::vector<BackendEntry> &backend_registry();
// The backend serving `arch_id, opened (the model loaded); throws OptionError when no runtime serves the arch.
std::unique_ptr<Backend> open_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id);
// --plan: the memory plan of these options (the runtime's demand fitted to the setup's cards and the host RAM, read as
// `figures` asks); a plan that does not fit carries its error finding, with the largest values that fit as its fix.
// Throws OptionError when the runtime has no plan or refuses the options for another reason.
memory::Plan plan_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id, memory::CardFigures figures);

// --vision 1: the tower's per-card bytes (weights + scratch at the largest image) plus the image rows every card holds,
// for a load on `cards` cards; on = false with --vision 0. Throws OptionError when the checkpoint has no vision tower.
struct VisionPlan {
  bool on = false;
  model::VisionConfig vc;
  arch::muse_glimmer::VisionConfig muse;  // present: Muse's own tower runs, and vc holds what the store reads of it
  int max_patches = 0;
  int64_t rows = 0;
  std::vector<double> gib;     // per card
  std::vector<size_t> bytes;   // per card (the same, in bytes: what ModelOptions::later_bytes keeps free)
  double max_gib() const { return gib.empty() ? 0.0 : *std::max_element(gib.begin(), gib.end()); }
};
VisionPlan vision_plan(const Options &o, const model::ModelConfig &cfg, int cards);
// The tower + store of a plan on the fabric (after the model loaded), the store's cap set, the load line logged.
std::unique_ptr<arch::VisionStore> load_vision(Fabric &fab, const Options &o, const VisionPlan &vp, int64_t vocab);

// The MediaHook over an arch's VisionStore: the image at the tower's size (ImageTower::resize at the store's max_pixels)
// on the server's prepare thread, then the store's registration (400 for an image the rows can never hold).
std::unique_ptr<server::MediaHook> make_vision_hook(arch::VisionStore &store, const Options &o);
// "server: vision..." the load line of an arch that loaded its tower.
void log_vision(const arch::VisionStore &store, const std::vector<double> &gib_per_card, double load_s);

// ---- helpers shared by the backends (src/serve/backend.cpp) ----------------------------------------------------------

// The warm-up: scratch requests run through the engine before the server listens, so the first user
// request does not pay the first prefill call or the step / drafter graph recording. Wave 1: a whole prefill chunk + 16
// greedy tokens (the 1-row step graphs at every parity, the drafter's MTP-3 passes); wave 2: the same again (the
// drafter's pass graphs alternate parities per request); wave 3: four requests at once with staggered lengths (2-4-row
// steps, MTP-1, a short prompt split in parts beside decoding, sampling, logprobs, prompt logprobs), plus one more
// short request per slot past 4 (the 5-8-segment step graphs). Prompts are cut to fit `cap` tokens.
std::vector<std::vector<core::WarmRequest>> warm_plan(const text::Tokenizer &tok, int chunk, int64_t cap, bool prompt_lps, int slots = 4);
// A fixed, varied text (prose, code, data, a dialogue), tokenized, for statistics a model takes once at start
// (qwen38's int8-v4 V means): the same tokens on every start with the same tokenizer.
std::vector<int32_t> calibration_tokens(const text::Tokenizer &tok);

// --kv-pool-tokens auto for the MoE archs whose pool is booked before the hot-expert fit (qwen38): min(slots, 4)
// contexts shared by the slots. `trained` > 0 (qwen38, YaRN past its trained positions): each of
// those contexts counts at most `trained` tokens, and the pool holds at least one whole context, so a 1,048,576-token
// max context on 4 slots books 1,048,576 tokens (one such request, or 4 of 262,144), not 4 x 1,048,576.
inline int64_t shared_pool_auto(int slots, int64_t context, int64_t trained = 0) {
  const int64_t ctx = (context + 63) / 64 * 64, base = trained > 0 ? std::min(ctx, (trained + 63) / 64 * 64) : ctx;
  return std::max(ctx, static_cast<int64_t>(std::min(slots, 4)) * base);
}

// One load line when the max context passes the checkpoint's trained positions: the YaRN factor the load applied
// (factor 1 = none; `why_none` says why the arch needs none; tiers: YaRN per request, the factor is the last tier's).
// Silent at or below the trained positions.
void log_rope(int64_t context, int64_t trained, double yarn_factor, const char *why_none = nullptr, bool tiers = false);
// With YaRN per request (--yarn-tiers on, more than one tier): the tiers, (positions, factor) ascending. Silent with one.
void log_rope_tiers(const std::vector<std::pair<int64_t, double>> &tiers);
// The MoE servers' recorded hot-expert ranking: where it came from and where it is saved (--hot-rank FILE;
// rec null = not recorded: no file given, or a file of another model).
void log_ranking(const model::RouteRecord *rec, const std::string &file);
// After the warm-up: the model's wire error words, OR-ed (0 = no cross-card wait timed out). A timed-out wait sets its
// word and gives up, so the call goes on with what had arrived: without this line the only trace is a slow warm-up.
// Silent at 0.
void log_warm_up_wire_errors(uint32_t bits);

// The tighter card's free VRAM (sysman) in GiB, -1 when unknown.
double vram_free_gib(const l0::Loader &loader, const Fabric &fab);

// The cards of the deployment checked against the visible devices; throws OptionError. tp1_ok: the arch runs TP1 too
// (--tp / --card); else it is TP2 on cards 0 and 1. tp4_ok: --tp 4 = cards 0-3 (qwen38, glm53, deepseek41, nemochonk).
std::vector<size_t> cards_for(const l0::Loader &loader, int tp, int card, std::string_view arch, bool tp1_ok, bool tp4_ok = false, bool tp8_ok = false);
// The fabric's cards in rank order, as the server reports them (Backend:devices).
std::vector<server::Device> devices_of(const l0::Loader &loader, const Fabric &fab);
// The drafter a backend runs, as Backend:drafter names it: `block_dir` = a block drafter's checkpoint (empty = none; its
// config.json's architectures tell DSpine from DFlash 2), `mtp` = an MTP layer drafts (alone or, with a block drafter,
// from some stream count on).
std::string drafter_name(const std::string &block_dir, bool mtp);

// "server: prefix cache on..." / "off": the one load line every prefix-cache arch prints (bytes per snapshot and card;
// bytes_card0 == 0 with a capacity = KV pages only, no recurrent state). first_use: say the store is allocated on first use.
// more_cards (qwen38 TP4): cards past the second, each holding bytes_card1 as card 1
void log_prefix_cache(int capacity, double bytes_card0, double bytes_card1, const Options &o, bool first_use = false, int more_cards = 0);

}  // namespace xenithium:serve
