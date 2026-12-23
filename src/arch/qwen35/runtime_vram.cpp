// Changed by khr0za.
#include "xenithium/arch/qwen35/runtime_vram.hpp"

#include <algorithm>
#include <optional>

#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/flint/moe.hpp"
#include "xenithium/arch/qwen35/model.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"

namespace xenithium::arch::qwen35 {

namespace {

// One card's runtime VRAM: Model's own buffers and its components', each from the function its load allocates by.
ModelVram card_vram(const Config &cfg, const ModelOptions &opt, const GdnSet &gdn, const AttnSet &attn, const ModelDims &dims, bool eight_rows, int card,
                    const ModelVramInputs &inputs) {
  const ModelStepBytes step = model_step_bytes(cfg, opt, gdn, attn, dims, card);
  const ModelPrefillBytes prefill = model_prefill_bytes(cfg, opt, gdn, attn, dims, card);
  const ModelLateBytes late = model_late_bytes(cfg, opt, gdn, attn, dims, card, inputs);
  ModelVram v{.state_bytes = step.state() + prefill.state() + late.state(), .scratch_bytes = step.scratch() + prefill.scratch() + late.scratch()};
  v.scratch_bytes += Head::bytes_of(cfg, dims.cards, opt.head_rescore > 0, dims.rows_cap).total();
  v.scratch_bytes += HeadCands::card_bytes(Head::card_vocab(cfg, dims.cards), dims.rows_cap);
  v.scratch_bytes += Mlp::bytes_of(cfg, opt.mlp_columns, card, dims.rows_cap).total();
  if (const std::optional<MlpRowsSetup> rows = mlp_rows_setup(cfg, opt, dims.cards))
    v.scratch_bytes += Mlp::rows_bytes_of(cfg, opt.mlp_columns, card, opt.prefill_chunk, *rows).total();
  if (loads_mtp(opt)) {
    const MtpBytes mtp = Mtp::bytes_of(cfg, dims.cards, card, mtp_options_of(opt, eight_rows));
    v.state_bytes += mtp.state();
    v.scratch_bytes += mtp.scratch();
  }
  // the kernels' workspaces the load reserves on each device, by the functions the reserves size them with
  if (cfg.flint && !opt.prefill_slices)
    v.scratch_bytes += flint::moe_rows_card_bytes(cfg, dims.cards, opt.prefill_chunk) +
                       kernels::w4a16_pf_aff_scratch_bytes(opt.prefill_chunk, prefill_aff_max_k(cfg, opt.mlp_columns));
  if (opt.prefill_w4_a8) v.scratch_bytes += kernels::w4a16_pf_a8_scratch_bytes(opt.prefill_chunk, prefill_a8_max_k(cfg));
  if (cfg.w_dense && opt.dense_bytes == 1)  // (w8g32_pf's int8 activations: allocated by the first prompt)
    v.scratch_bytes += kernels::w8g32_pf_a8_scratch_bytes(opt.prefill_chunk, std::max(cfg.hidden, util::widest_card_span(opt.mlp_columns)));
  if (!eight_rows && !cfg.w_dense) v.scratch_bytes += kernels::w4a8_rows_scratch_bytes(decode_a8_max_k(cfg, opt.mlp_columns));  // (Model::a8_rows_init)
  return v;
}

}  // namespace

std::vector<ModelVram> model_vram(const Config &cfg, const ModelOptions &opt, int cards, const ModelVramInputs &inputs) {
  const bool eight_rows = cfg.llama() || cfg.flint;
  ModelOptions run = arch_options(opt, cfg.llama(), cfg.windowed(), cfg.w_dense);  // the options the load runs with
  run.mlp_columns = mlp_columns_of(cfg, opt.mlp_columns, cards);  // as Model fixes them (none given: the equal split)
  const ModelDims dims = model_dims(cfg, run, cards, eight_rows);
  const GdnSet gdn = GdnSet::layout(cfg, cards);
  const AttnSet attn = AttnSet::layout(cfg, cards, run.kv);
  std::vector<ModelVram> by_card;
  for (int c = 0; c < cards; ++c) by_card.push_back(card_vram(cfg, run, gdn, attn, dims, eight_rows, c, inputs));
  return by_card;
}

}  // namespace xenithium::arch::qwen35
