#include "xenithium/arch/nemochonk/settings.hpp"

#include "xenithium/arch/nemochonk/arch.hpp"

namespace xenithium::arch::nemochonk {

namespace {
constexpr double kMaxSlots = 16, kMaxPrefillChunk = 4096;  // the model's buffers
}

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
  // Keys whose capability (dense_runtime_cards, step_graphs, expert_tiering, ...) would also claim settings it has not.
  p.reads = {"XEN_TP", "XEN_GRAPHS", "XEN_WIRE", "XEN_GDN_W4", "XEN_LM_HEAD", "XEN_HOT"};
  // Values the runtime has no path for are refused, never replaced by one it has.
  p.narrow = {
      {.key = "XEN_TP", .without = {"1", "4"}, .why = "nemochonk runs on two cards only (TP2)"},
      {.key = "XEN_SLOTS", .lo = 1, .hi = kMaxSlots},
      {.key = "XEN_PREFILL_CHUNK", .hi = kMaxPrefillChunk, .multiple_of = 16, .why = "a multiple of 16 for nemochonk, at most 4,096"},
      {.key = "XEN_MTP_DEPTH", .without = {"4", "5", "6"}, .why = "1-3 for nemochonk"},
      {.key = "XEN_KV", .without = {"int8-v4"}, .why = "nemochonk supports int8 or bf16 DSA KV"},
      {.key = "XEN_WIRE", .without = {"int8"}, .why = "the int8 wire is built for the dense 27B (bf16 or fp32 here)"},
      {.key = "XEN_GDN_W4", .without = {"int4", "int4-qkvz"}, .why = "int8 or bf16 for nemochonk (its checkpoint has no int4 projections)"},
      {.key = "XEN_LM_HEAD", .without = {"int4", "int4-rescore"}, .why = "the int8 head only for nemochonk (auto or int8)"},
  };
  p.rules = {{.id = "kv-pool.fixed-per-slot", .keys = {"XEN_KV_POOL_TOKENS"}, .when = settings::never(),
              .why = "nemochonk allocates max context x slots at load: size it with XEN_CONTEXT and XEN_SLOTS"}};
  return p;
}

}  // namespace xenithium::arch::nemochonk
