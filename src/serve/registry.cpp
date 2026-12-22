// Changed by khr0za.
// Xenithium · the serving backend registry: one line per runtime (serve/backend.hpp).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "xenithium/arch/deepseek4/serve.hpp"
#include "xenithium/arch/deepseek41/serve.hpp"
#include "xenithium/arch/glm53/serve.hpp"
#include "xenithium/arch/inkling2/serve.hpp"
#include "xenithium/arch/nemochonk/serve.hpp"
#include "xenithium/arch/qwen35/serve.hpp"
#include "xenithium/arch/qwen38/serve.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/settings/check.hpp"

namespace xenithium::serve {

const std::vector<BackendEntry> &backend_registry() {
  static const std::vector<BackendEntry> entries = {
      arch::qwen38::serve_entry(),
<<<<<<< HEAD
      arch::qwen35::serve_entry(),  // also the llama, flint and muse_glimmer archs
      arch::glm53::serve_entry(),
      arch::deepseek4::serve_entry(),
      arch::deepseek41::serve_entry(),
      arch::inkling2::serve_entry(),
||||||| parent of 06718cc2 (nemochonk: integrate TP2 inference, prefix reuse and native MTP)
      arch::qwen35::serve_entry(),  // also the llama and flint archs
=======
      arch::qwen35::serve_entry(),  // also the llama and flint archs
      arch::nemochonk::serve_entry(),
>>>>>>> 06718cc2 (nemochonk: integrate TP2 inference, prefix reuse and native MTP)
  };
  return entries;
}

namespace {

// --lora on an arch whose runtime has no adapter path: refused here, once, for every runtime.
void check_lora(const BackendEntry &e, const Options &opt, std::string_view arch_id) {
  if (opt.lora.empty() || std::find(e.lora_archs.begin(), e.lora_archs.end(), arch_id) != e.lora_archs.end()) return;
  std::string have;
  for (const auto &entry : backend_registry())
    for (const auto a : entry.lora_archs) have += (have.empty() ? "" : ", ") + std::string(a);
  throw OptionError(settings::engine_rule(settings::EngineRule::no_adapter_path),
                    "--lora: arch " + std::string(arch_id) + " has no LoRA adapter path (archs that do: " + (have.empty() ? "none" : have) + ")");
}

// The options against the arch's settings profile up to the model stage (every caller of a backend, not only the
// server's command line): the first error is the refusal.
void check_options(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  const settings::Values values = settings::values_of(opt);
  const settings::Profile profile = model::arch_settings(arch_id, &cfg);
  const settings::Report report = settings::check({.values = values, .profile = profile, .spelling = settings::Spelling::flag});
  if (const settings::Finding *f = report.first_error()) throw OptionError(*f, settings::headline_of(*f, settings::Spelling::flag));
}

// The plan's VRAM refusal (rule memory.does-not-fit), nullptr when its VRAM fits.
settings::Finding *first_memory_refusal(memory::Plan &plan) {
  const std::string_view id = settings::engine_rule(settings::EngineRule::memory).id;
  const auto it = std::ranges::find_if(plan.findings, [id](const settings::Finding &f) { return f.rule == id; });
  return it == plan.findings.end() ? nullptr : &*it;
}

// The runtime's demand at other slots, another max context or the auto pool: what a refusal's fitting values re-plan.
memory::DemandOf demand_at(const BackendEntry &e, const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  return [&e, opt, &cfg, arch_id](const memory::Variation &v) -> std::optional<memory::Demand> {
    Options o = opt;
    if (v.slots) o.slots = *v.slots;
    if (v.context) o.context = *v.context;
    if (v.auto_pool) o.kv_pool_tokens = -1;
    try {
      return e.demand(o, cfg, arch_id);
    } catch (const std::exception &) {  // refused for another reason: not a value that fits
      return std::nullopt;
    }
  };
}

}  // namespace

std::unique_ptr<Backend> open_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        check_options(opt, cfg, arch_id);
        check_lora(e, opt, arch_id);
        return e.open(opt, cfg, arch_id);
      }
  throw OptionError(settings::engine_rule(settings::EngineRule::no_runtime), "no serving adapter for arch " + std::string(arch_id));
}

memory::Plan plan_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id, memory::CardFigures figures) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        if (!e.demand) throw OptionError(settings::engine_rule(settings::EngineRule::no_plan), "--plan: the " + std::string(e.name) + " runtime has no memory plan (its weights are all in VRAM)");
        check_options(opt, cfg, arch_id);
        check_lora(e, opt, arch_id);
        const memory::Demand demand = e.demand(opt, cfg, arch_id);
        const memory::Available available =
            memory::read_available({.cards = demand.cards, .first_card = opt.card, .emu_card = opt.emu_card, .figures = figures});
        memory::Plan plan = memory::fit(demand, available);
        if (settings::Finding *f = first_memory_refusal(plan); f && f->fix.empty())
          f->fix = memory::fitting_values(demand, demand_at(e, opt, cfg, arch_id), available);
        return plan;
      }
  throw OptionError(settings::engine_rule(settings::EngineRule::no_runtime), "no serving adapter for arch " + std::string(arch_id));
}

}  // namespace xenithium:serve
