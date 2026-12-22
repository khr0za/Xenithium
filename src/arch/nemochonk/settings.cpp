#include "xenithium/arch/nemochonk/settings.hpp"

#include "xenithium/arch/nemochonk/arch.hpp"

namespace xenithium::arch::nemochonk {

settings::Profile settings_profile(const model::ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "nemochonk";
  p.setup_key = "XEN_TP";
  p.max_context = 1048576;
  p.trained_positions = cfg ? Config::parse(*cfg).max_positions : 1048576;
  if (cfg) {
    const auto c = Config::parse(*cfg);
    p.max_hot = static_cast<int64_t>(c.n_moe + (c.has_mtp ? 1 : 0)) * c.num_experts;
  } else {
    p.max_hot = 14848;
  }
  p.has = {settings::Capability::drafter_switch, settings::Capability::two_stage_head};
  p.reads = {"XEN_TP", "XEN_CARD", "XEN_SLOTS", "XEN_CONTEXT", "XEN_KV", "XEN_RESERVE",
             "XEN_HOT", "XEN_DRAFTER", "XEN_DRAFT_HEAD", "XEN_MTP_DEPTH", "XEN_PREFILL_CHUNK", "XEN_THREADS",
             "XEN_GRAPHS", "XEN_WIRE", "XEN_GDN_W4", "XEN_LM_HEAD",
             "XEN_PREFIX_CACHE", "XEN_PREFIX_CACHE_GIB", "XEN_PREFIX_MARK_MIN", "XEN_PREFIX_LIVE"};
  p.narrow.push_back({.key = "XEN_KV", .without = {"int8-v4"}, .why = "nemochonk supports int8 or bf16 DSA KV"});
  return p;
}

}  // namespace xenithium::arch::nemochonk
