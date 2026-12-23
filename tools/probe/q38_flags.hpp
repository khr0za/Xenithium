// Changed by khr0za.
// blueshift-probe: the run-wide flags that set a qwen38 model command's ModelOptions the same way in every command.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/serve/tp_split.hpp"

#include "probe.hpp"

// The server's qwen38 prompt flags: --qsa-prefill simd|xmx and --qsa-prefill-rows N (ModelOptions::qsa_prefill /
// qsa_prefill_rows), --prefill-owner-rows 0|1 (prefill_owner_rows_tp2), --ple-read-ahead 0|1 (ple_read_ahead), --ple-ram 0|1 (ple_ram).
inline void apply_q38_flags(xenithium::arch::qwen38::ModelOptions &mo) {
  namespace k = xenithium::kernels;
  if (g_q38_qsa_prefill != "simd" && g_q38_qsa_prefill != "xmx") throw std::invalid_argument("--qsa-prefill " + g_q38_qsa_prefill + ": simd or xmx");
  mo.qsa_prefill = g_q38_qsa_prefill == "xmx" ? k::QsaPrefillAttn::xmx : k::QsaPrefillAttn::simd;
  mo.qsa_prefill_rows = g_q38_qsa_prefill_rows;
  mo.prefill_owner_rows_tp2 = g_q38_prefill_owner_rows;
  mo.ple_ram = g_q38_ple_ram;
  mo.ple_read_ahead = g_q38_ple_read_ahead && !g_q38_ple_ram;
}

// The routed experts' spans of a probe run on `cards` cards, from --tp-split: `even` (the default) is the arch's equal
// split, A:B the legal table nearest those card weights on two cards. `auto` is the server's alone (it plans the load
// on the cards' memory), so a probe run names its split.
inline xenithium::util::CardSpans q38_expert_spans(const xenithium::arch::qwen38::Config &cfg, int cards) {
  namespace q38 = xenithium::arch::qwen38;
  using xenithium::serve::TpSplit;
  const std::optional<TpSplit> split = xenithium::serve::parse_tp_split(g_tp_split);
  if (!split || split->mode == TpSplit::Mode::by_part)
    throw std::invalid_argument("--tp-split " + g_tp_split + ": even or A:B (two whole card weights, card 0's first; the server resolves auto from its memory plan)");
  if (split->mode == TpSplit::Mode::even) return q38::expert_spans(cfg, cards);
  if (cards != xenithium::serve::kTpSplitCards) throw std::invalid_argument("--tp-split " + g_tp_split + ": a split other than even is two cards' (--tp 2)");
  return q38::expert_spans_by_weights(cfg, split->weights);
}

// The routed experts' spans of a probe load (ModelOptions::expert_spans): q38_expert_spans for the model's expert
// columns on the load's cards. Every command that loads a qwen38 Model calls it once, on the options it hands the load.
inline void set_q38_expert_spans(xenithium::arch::qwen38::ModelOptions &mo, const std::string &model_dir, size_t cards) {
  namespace q38 = xenithium::arch::qwen38;
  if (mo.moe_tp) mo.expert_spans = q38_expert_spans(q38::Config::parse(xenithium::model::ModelConfig::load(model_dir)), static_cast<int>(cards));
  else if (g_tp_split != "even") throw std::invalid_argument("--tp-split " + g_tp_split + ": expert ownership (EP) has no column split; take even");
}

// The decode MoE's CPU path for cold experts: --moe-cpu off|auto|avx512|avx2, --moe-cpu-pct, --moe-cpu-threads and
// --moe-cpu-min-cold (ModelOptions::moe_cpu). It takes part only where some experts are cold (--hot below the total).
inline void apply_moe_cpu_flags(xenithium::arch::qwen38::ModelOptions &mo) {
  mo.moe_cpu.mode = g_moe_cpu, mo.moe_cpu.pct = g_moe_cpu_pct, mo.moe_cpu.threads = g_moe_cpu_threads;
  mo.moe_cpu.min_cold = g_moe_cpu_min_cold;
}
