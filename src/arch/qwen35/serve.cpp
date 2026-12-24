// Changed by khr0za.
// Xenithium · the qwen35 runtime's serving backend: the dense Qwen3.8-27B (its own MTP drafter or a DFlash 2 block
// drafter), and the archs that run on the same runtime: llama (Nanbeige4.3, dense), flint (Recursive Flint INT4,
// MoE) and muse_glimmer (Muse Glimmer 1.5, dense BF16 or int8). TP2 or TP1. Arch-specific resolution of the shared settings lives here (resolve()).
#include "xenithium/arch/qwen35/serve.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <memory>
#include <optional>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/flint/arch.hpp"
#include "xenithium/arch/flint/moe.hpp"
#include "xenithium/arch/llama/arch.hpp"
#include "xenithium/arch/muse_glimmer/arch.hpp"
#include "xenithium/arch/qwen35/lora_plan.hpp"
#include "xenithium/arch/qwen35/model.hpp"
#include "xenithium/arch/qwen35/runtime_vram.hpp"
#include "xenithium/arch/qwen35/settings.hpp"
#include "xenithium/arch/qwen35/step_model.hpp"
#include "xenithium/arch/qwen35/trained_qsa_device.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/memory/available.hpp"
#include "xenithium/memory/demand.hpp"
#include "xenithium/model/adapter.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/serve/tp_split.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::qwen35 {

namespace {

// The cards these archs run on: --tp 1 one, else two (serve::cards_for refuses --tp 4 here, qwen38's).
int cards_of(const serve::Options &o) { return o.tp == 1 ? 1 : 2; }

// The BF16 Qwen3.8-27B (no quantization_config): its Linears are dense (Config::w_dense). An unreadable directory is not
// (the load fails with its own message).
bool bf16_27b(const serve::Options &o, std::string_view arch_id) {
  if (arch_id != "qwen35") return false;
  try {
    return Config::parse(model::ModelConfig::load(o.model_dir)).w_dense;
  } catch (const std::exception &) {
    return false;
  }
}

// The settings as this arch serves them: `auto` values resolved, options the arch has no use for switched off. What it
// refuses is its settings profile's (src/arch/<id>/settings.cpp: serve::open_backend checks it first).
serve::Options resolve(serve::Options o, std::string_view arch_id) {
  const bool llama = arch_id == "llama", flint = arch_id == "flint", muse = arch_id == "muse_glimmer";
  o.ple_read_ahead = false;  // (qwen38's n-gram table: these archs have none to read)
  const bool kv8 = o.kv != "bf16";  // int8 K codes (int8 or int8-v4)
  const bool pf_attn_auto = o.prefill_attn == "auto";
  if (pf_attn_auto) o.prefill_attn = kv8 ? "int8-fast" : "fast";
  // Draft trees (--drafter-tree with a block drafter on the dense 27B) verify on dense attention over an int8, int8-v4,
  // or bf16 KV (tree-masked group attention; int8-v4 reads int4 V and its bf16 scales). Tree steps run under every
  // decode attention numerics, and with page selection too for the steps under its page budget: the model drafts chains
  // once a sequence of the step passes it, Model::selects_pages.
  const bool trees = !llama && !flint && !muse && o.drafter != 0 && !o.drafter_model.empty() && o.drafter_tree > 0;
  if (trees && o.attn_select > 0)
    std::fprintf(stderr, "server: draft trees for steps under the page budget (--attn-select %d pages); a sequence past it, and the ones decoding beside it, draft chains\n",
                 o.attn_select);
  // auto = int8-fast where it is built - the dense 27B's heads on the int8 K codes, dense or page-selected - else exact
  // (bf16 KV, llama / flint / muse_glimmer)
  if (o.decode_attn == "auto") o.decode_attn = !llama && !flint && !muse && kv8 ? "int8-fast" : "exact";
  if (o.lm_head == "auto") {  // by the directory's head formats: int8 rows need lm_head.weight, int4 rows lm_head.qweight
    try {
      const auto ck = model::Checkpoint::open(o.model_dir);
      const bool w4 = ck.find("lm_head.qweight") != nullptr, bf = ck.find("lm_head.weight") != nullptr;
      o.lm_head = w4 && bf ? "int4-rescore" : w4 ? "int4" : "int8";
    } catch (const std::exception &) {
      o.lm_head = "int8";  // an unreadable directory fails the load with its own message
    }
  }
  if (muse) {
    o.lm_head = "bf16", o.prefill_w4 = "dequant";  // no int4 matrix: the W4A8 paths stay off
    if (pf_attn_auto) o.prefill_attn = "exact";
    if (o.drafter_model.empty()) o.drafter = 0;  // no MTP layer
    // DFlash 2 drafts chains (the tree verify needs a KV move the rings lack) over the whole vocabulary, at every stream count
    o.drafter_tree = 0, o.drafter_tree_seqs = 1, o.drafter_tree_noise = "off", o.drafter_mtp_from = 0, o.draft_vocab = 0, o.drafter_int4 = 0;
    return o;
  }
  if (bf16_27b(o, arch_id)) {
    o.lm_head = "bf16", o.prefill_w4 = "dequant";  // no int4 matrix (as muse_glimmer)
    return o;
  }
  if (!llama && !flint) {
    o.dense_bytes = 1;  // the int4 checkpoints' own formats: --dense-bytes is the BF16 checkpoint's
    return o;
  }
  const char *name = llama ? "llama" : "flint";
  if (llama && o.drafter != 0 && !o.drafter_model.empty())  // a launcher env shared with qwen35 may carry one: ignored, said once
    std::fprintf(stderr, "server: arch %s serves without a drafter (--drafter-model %s ignored)\n", name, o.drafter_model.c_str());
  if (llama) o.drafter_model.clear();
  // llama has no drafter; flint a DFlash 2 checkpoint (--drafter-model, Flint-DFlash2) and no MTP layer: its drafter
  // drafts chains (8-row steps; the tree verify needs a KV move the rings lack) over the whole lm_head (no draft
  // vocabulary), alone at every stream count (no MTP from N streams)
  if (o.drafter_model.empty()) o.drafter = 0;
  if (flint && o.drafter != 0) {
    if (o.seg_rows == 16) o.seg_rows = 8;  // 16 = the default; flint's steps hold 8 rows, so it runs 8 (the load line says)
    o.drafter_tree = 0, o.drafter_tree_seqs = 1, o.drafter_tree_noise = "off", o.drafter_wide = 0, o.drafter_mtp_from = 0, o.draft_vocab = 0;
    o.drafter_int4 = 0;  // (its drafter's matrices stay int8 per row: int4 is built for the 27B's drafters only)
  }
  if (flint) {
    o.lm_head = "mlx-int4";  // the checkpoint's own int4 matrix (no switch)
    // the many-row prefill. W4A8 is not offered (a W4A16 checkpoint): a8 (the qwen35 default) = dequant; auto attention
    // = fast (P hi only); int8 / int8-fast stay offered (arch_options)
    if (o.prefill_w4 == "a8") o.prefill_w4 = "dequant";
    if (pf_attn_auto) o.prefill_attn = "fast";
  } else {
    // the int4 g32 zero-point matrices run the dequantised W4A16 prefill GEMM (the model pins it, and maps the prefill
    // attention to the bodies built at head_dim 128: arch_options)
    o.prefill_w4 = "dequant";
    // auto = exact on this model
    if (pf_attn_auto) o.prefill_attn = "exact";
  }
  return o;
}

// The runtime's Config of a checkpoint of any arch this runtime serves.
Config runtime_config(const model::ModelConfig &cfg, std::string_view arch_id) {
  return arch_id == "llama" ? arch::llama::parse_config(cfg) : arch_id == "flint" ? arch::flint::runtime_config(cfg)
         : arch_id == "muse_glimmer" ? arch::muse_glimmer::runtime_config(cfg) : Config::parse(cfg);
}

// How the lm_head is stored, as the dense plan reads it: lm_head.qweight for the int4 forms (arch flint: its lm_head as
// loaded; the BF16 checkpoints: bf16), the int8 rows beside it for the two-stage head's rescore.
void set_head_stores(ModelOptions &mo, const serve::Options &o, bool flint) {
  mo.head_w4 = !flint && o.lm_head != "int8" && o.lm_head != "bf16";
  mo.head_rescore = !flint && o.lm_head == "int4-rescore" ? o.lm_head_tiles : 0;
}

// The read bandwidth of each card of a two-card start by its kind in the card table (GB/s; an emulated card: the card
// it runs as); nullopt when a card is of no kind the table knows. By kind and not by what the cards have free now: a
// split that follows it moves the output's last bits, so two starts on one pair of cards must resolve alike.
std::optional<std::array<double, 2>> card_read_gbs(const serve::Options &o) {
  const memory::Available cards = memory::read_available({.cards = serve::kTpSplitCards, .first_card = o.card, .emu_card = o.emu_card});
  std::array<double, 2> read_gbs{};
  for (size_t card = 0; card < read_gbs.size(); ++card) {
    const util::CardSpec *kind = card < cards.cards.size() ? util::card_by_key(cards.cards[card].kind) : nullptr;
    if (!kind) return std::nullopt;
    read_gbs[card] = kind->bw_gbs;
  }
  return read_gbs;
}

// --tp-split auto: the table at which the two cards read their weights of a decode step in the same time, each at its
// kind's bandwidth (mlp_columns_balancing_reads over the dense store's bytes at this start's options). Cards of one
// bandwidth, and cards of a kind the table does not know, take the equal split.
util::CardSpans read_balanced_mlp_columns(const serve::Options &o, const model::ModelConfig &cfg, const Config &c) {
  const std::optional<std::array<double, 2>> read_gbs = card_read_gbs(o);
  if (!read_gbs || (*read_gbs)[0] == (*read_gbs)[1]) return mlp_even_columns(c, serve::kTpSplitCards);
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  ModelOptions stores;  // what the dense plan reads of a start's options: a table, the Linears' and the head's stores
  stores.dense_bytes = o.dense_bytes;
  stores.mlp_columns = mlp_even_columns(c, serve::kTpSplitCards);
  set_head_stores(stores, o, false);
  return mlp_columns_balancing_reads(c, dense_bytes_by_part(ck, dense_plan_of(ck, *arch, stores)), *read_gbs);
}

// The dense MLP's intermediate columns per card of a start (ModelOptions::mlp_columns, --tp-split): the one place a
// start's split of the MLP is decided, for the memory plan and the load alike. `even` is the equal split on any card
// count; card weights and `auto` are the dense 27B's on two cards, resolved to whole column groups
// (mlp_columns_by_weights, read_balanced_mlp_columns). The settings profile refuses the rest before a start gets
// here; the same refusals stand here for a caller that skipped it.
util::CardSpans mlp_columns_for(const serve::Options &o, const model::ModelConfig &cfg, const Config &c, std::string_view arch_id) {
  const auto refuse = [&](const std::string &why) { return serve::OptionError(backend_rule(BackendRule::tp_split), "--tp-split " + o.tp_split + ": " + why); };
  const std::optional<serve::TpSplit> split = serve::parse_tp_split(o.tp_split);
  if (!split) throw serve::OptionError(backend_rule(BackendRule::tp_split), serve::tp_split_form_refusal(o.tp_split));
  if (split->mode == serve::TpSplit::Mode::even) return mlp_even_columns(c, cards_of(o));
  if (arch_id != "qwen35")
    throw refuse("arch " + std::string(arch_id) + " splits every matrix evenly between its cards (an uneven split of the dense MLP is gated on the dense 27B, arch "
                 "qwen35): set --tp-split even");
  if (o.tp != serve::kTpSplitCards)
    throw refuse("a split other than even is built for two cards, and --tp is " + std::to_string(o.tp) + ": set --tp-split even, or --tp 2");
  try {
    return split->mode == serve::TpSplit::Mode::weights ? mlp_columns_by_weights(c, split->weights) : read_balanced_mlp_columns(o, cfg, c);
  } catch (const std::invalid_argument &e) {
    throw refuse(std::string(e.what()) + ": set --tp-split even");
  }
}

// What a load whose cards take unequal spans of the MLP does not run with, and the way out (nullopt: it runs): a part
// placed with one shape on every card, or a path that was never run through the whole-model gates at an uneven table.
std::optional<std::string> uneven_mlp_conflict(const serve::Options &o, const Config &c) {
  if (c.w_dense) return "a BF16 checkpoint (--dense-bytes): its int8 group-32 and BF16 GEMMs are not gated at an uneven split: set --tp-split even";
  if (!o.lora.empty())
    return "--lora: an adapter's MLP slices are placed with one shape on every card, and its gate | up path is not gated at an uneven split: set --tp-split "
           "even, or serve without the adapter";
  if (o.decode_w4 == "a8") return "--decode-w4 a8: the W4A8 decode GEMMs are not gated at an uneven split: take --decode-w4 exact, or --tp-split even";
  return std::nullopt;
}

// The load's options (and the plan's): the MLP's table resolved, and an uneven one refused with what it cannot run with.
ModelOptions model_options(const serve::Options &o, const model::ModelConfig &cfg, const Config &c, std::string_view arch_id) {
  const bool flint = arch_id == "flint", muse = arch_id == "muse_glimmer";
  ModelOptions mo;
  if (muse || arch_id == "qwen35") mo.dense_bytes = o.dense_bytes;  // (resolve: 1 on an int4 checkpoint)
  mo.mlp_columns = mlp_columns_for(o, cfg, c, arch_id);
  if (!util::card_spans_alike(mo.mlp_columns))
    if (const std::optional<std::string> why = uneven_mlp_conflict(o, c))
      throw serve::OptionError(backend_rule(BackendRule::tp_split), "--tp-split " + o.tp_split + " (" + mlp_split_text(c, mo.mlp_columns) + "): " + *why);
  mo.slots = o.slots;
  mo.step_rows = o.step_rows_or(32);  // 32 = the default (the model runs llama / flint at 8)
  mo.context = o.context;
  mo.kv_pool_tokens = o.kv_pool_tokens;
  mo.kv_lend = o.kv_lend == "on", mo.kv_lend_keep = o.kv_lend_keep;  // the wide prefill matrices' oneDNN layouts
  mo.kv = o.kv == "bf16" ? kernels::QsaKv::bf16 : o.kv == "int8-v4" ? kernels::QsaKv::i8v4 : kernels::QsaKv::i8;
  if (o.prefill_chunk > 0) mo.prefill_chunk = o.prefill_chunk;
  mo.threads = o.threads;
  mo.mtp = o.drafter != 0;
  mo.mtp_vocab = o.draft_vocab;
  mo.mtp_kv_defer = (o.drafter_defer + 3) / 4 * 4;  // MTP's deferred KV rows (a multiple of 4)
  // onednn = oneDNN's fused GQA attention (kernels::gqa_attn_sdpa; its scratch is reserved at load)
  if (o.prefill_attn == "onednn") mo.prefill_attn = kernels::kGqaAttnSdpa;
  mo.prefill_attn_p_lo = o.prefill_attn == "exact" || o.prefill_attn == "int8" || o.prefill_attn == "onednn";
  // int8 q.k (int8 / int8-fast: one code per element; fast on the int8 KV: hi + lo codes, P hi only)
  mo.prefill_attn_qk = o.prefill_attn.rfind("int8", 0) == 0 ? 1 : o.prefill_attn == "fast" && o.kv != "bf16" ? 2 : 0;
  mo.prefill_w4_dequant = o.prefill_w4 == "dequant";
  mo.prefill_w4_a8 = o.prefill_w4 == "a8";  // (on the nib blocks, staged as s4 operands)
  mo.prefill_a8_keep = o.prefill_a8_keep;
  // the W4A8 GEMMs' ESIMD body; auto = slm at TP2 (its consumer GEMMs run under the split sums' sends) with direct on
  // calls of <= 128 rows, direct at TP1 (Model::a8_body_for)
  mo.prefill_a8_body = o.prefill_a8_body == "slm" ? 0 : o.prefill_a8_body == "direct" ? 1 : -1;
  // the W4A8 prefill GEMMs on oneDNN by their output width per card, repacked per call into a 2-slot scratch (no
  // stored copy) or read from the layouts KV lending keeps; calls under 1,024 rows per card stay ESIMD.
  // onednn = the wide ones (gate|up, GDN qkvz, attn qkv: n >= kOneDnnWideMinN); onednn-all = every W4A8 prefill GEMM
  // (also down, GDN out and attn o: oneDNN's rounding on them, a numerics change)
  constexpr int kOneDnnWideMinN = 6144, kOneDnnAllMinN = 1;
  const int onednn_min_n = o.prefill_w4 != "a8" ? 0 : o.prefill_gemm == "onednn" ? kOneDnnWideMinN : o.prefill_gemm == "onednn-all" ? kOneDnnAllMinN : 0;
  kernels::w4a16_pf_set_onednn(onednn_min_n);
  // the route's row threshold (default 1,024; lower = more calls on oneDNN's rounding, a numerics change, meant for the
  // layouts kept by KV lending: --kv-lend)
  kernels::w4a16_pf_set_onednn_rows(o.prefill_gemm_rows);
  // the prefill attention's last wave split over the context (the call's W mod C work-groups as merged units)
  kernels::gqa_attn_fa_set_tail(o.attn_tail);  // 0 / 1 / 2 (2 = short calls split too)
  kernels::gqa_decode_fa_set(o.attn_dec_fa != 0);
  // a prefill call of <= prefill_short rows (1-16) runs its int4 GEMMs on the decode kernels (W4A16, decode's k split)
  mo.prefill_short = o.prefill_short;
  // the prefill two-card sums (split and rows wires, the drafters' too) on bf16 partials
  mo.prefill_wire_bf16 = o.prefill_wire != "fp32";  // auto = bf16
  mo.yarn_tiers = o.yarn_tiers == "on";
  set_head_stores(mo, o, flint);
  mo.draft_head = o.draft_head == "auto" ? -1 : o.draft_head == "int4" ? 1 : 0;
  mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0;  // (arch flint: its ring windows in the snapshot)
  mo.attn_select = o.attn_select;
  if (o.attn_select > 0 && !flint && o.select_heads == "auto") mo.select_self = kSelectSelfSteps;
  mo.prefill_select = o.prefill_select;
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!DFlashConfig::is_dflash(o.drafter_model)) throw serve::OptionError(backend_rule(BackendRule::drafter_not_block),
                               "--drafter-model " + o.drafter_model + ": config.json names no block drafter (" + block_drafter_arch_names() + ")");
    mo.dflash_dir = o.drafter_model;
    mo.dflash_ctx_defer = o.drafter_defer;
    mo.dflash_conf_cut = o.drafter_cut;
    mo.dflash_tree = o.drafter_tree;  // DDTree
    mo.dflash_tree_seqs = o.drafter_tree_seqs;
    mo.dflash_tree_noise = arch::tree_noise_of(o.drafter_tree_noise);
    mo.seg_rows = o.seg_rows, mo.dflash_tree_wide = o.drafter_tree_wide;  // 16 needs DSpine b16 (the model checks the block)
    mo.mtp_from = o.drafter_mtp_from;  // both drafters
    mo.dflash_dense_bytes = o.drafter_int4 != 0 ? 4 : muse ? o.dense_bytes : 1;  // q, o, gate | up, down as int4 (RTN at load)
  }
  mo.lora_dir = o.lora;  // (an arch outside serve_entry's lora_archs never gets here with one)
  // Depth 4..6 needs a 5- to 7-row verify: raise the GDN pending logs to 8 rows. DFlash / DSpine already do.
  if (o.drafter != 0 && o.drafter_model.empty() && o.mtp_depth > 3) mo.rows8 = true;
  std::vector<int> want;
  if (o.drafter != 0 && o.drafter_model.empty() && serve::parse_draft_depths(o.draft_depths, want))
    for (int x : want)
      if (x > 3) mo.rows8 = true;
  return mo;
}

// --plan: what a launch takes, before it (memory::Demand; the memory calculator fits it to the cards). An ESTIMATE: the
// load sizes an auto pool from the free VRAM it measures after the warm-up (Model::kv_fit), so the demand models that
// number: per card
//   room = the card - the weights - what the runtime holds besides the KV,
//   pool = (room - the reserve - arch flint's rings) / the bytes of one KV token, at most slots x max context.
// Every size the code fixes is the load's own: the weights from the dense plans sized from the checkpoints' tensors
// (dense_plan_of, mtp_dense_plan, load::dense_card_bytes, flint::moe_layer_card_bytes), the runtime's buffers and the
// kernels' reserved workspaces (model_vram), the drafters' (DFlash::vram), the rings (sliding_ring_bytes), the trained
// page selection (trained_qsa::Device::bytes_per_rank), the KV bytes per token (the arch budget; +1 int8 layer with
// the MTP drafter). Fitted to loads, as no code sizes it: the Unsized parts below (graphs, queues, first-use
// workspaces, the driver's own), so the plan stays at or below the shipped presets' loads (it may under-promise by up
// to ~0.1 GiB per card, never over-promise).
// --lora: the adapter opened and placed on the host (no device, no tensor data), and the VRAM it takes per card. What
// the runtime cannot serve is an OptionError here, before the model loads, not an exception out of a half-built one.
struct LoraVram {
  double weights_gib = 0;  // the packed A / B
  double scratch_gib = 0;  // the deltas' scratch
};
LoraVram lora_vram(const serve::Options &o, const Config &c, const util::CardSpans &mlp_columns, int chunk) {
  if (o.lora.empty()) return {};
  constexpr double G = 1073741824.0;
  try {
    if (c.w_dense) throw std::runtime_error("a BF16 checkpoint takes no adapter (serve it with an int4 checkpoint)");
    const model::Adapter adapter = model::Adapter::open(o.lora, c.prefix + "layers.");
    const LoraPlan p = lora_plan(c, adapter, mlp_columns);
    // (the MLP's unfused gate | up rows the adapter needs: model_vram, Mlp::rows_bytes_of)
    return {static_cast<double>(p.weight_bytes()) / G, static_cast<double>(p.scratch_bytes(chunk)) / G};
  } catch (const std::runtime_error &e) {
    throw serve::OptionError(backend_rule(BackendRule::lora_adapter), std::string("--lora: ") + e.what());
  }
}

// The VRAM the load's first KV check keeps free for the runtime's first use (Model), and what a start without a
// warm-up keeps free beside the reserve for the same reason (backend start()).
constexpr double kFirstUseKeepGib = 1.5;

memory::Demand demand_of(const serve::Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  constexpr double G = memory::kGiB;
  const serve::Options o = resolve(opt, arch_id);
  const bool llama = arch_id == "llama", flint = arch_id == "flint", muse = arch_id == "muse_glimmer", dense27 = !llama && !flint && !muse;
  const int C = cards_of(o);
  const double half = 2.0 / C;  // what splits over the cards by head or row: a TP2 card holds half of it
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  const Config c = runtime_config(cfg, arch_id);
  model::DeployParams p;
  p.cards = C, p.context = o.context, p.seqs = o.slots, p.kv_bytes = o.kv == "bf16" ? 2 : 1, p.kv_v4 = o.kv == "int8-v4";
  if (muse || dense27) p.dense_bytes = o.dense_bytes;
  const model::Budget b = arch->budget(ck, p);
  // the drafters: the MTP layer (the dense 27B's own; with a block drafter only when --drafter-mtp-from > 0), DFlash 2 / DSpine
  int block = 0;  // 1 DFlash 2, 2 DSpine
  if (o.drafter != 0 && !o.drafter_model.empty() && !llama) {
    if (!DFlashConfig::is_dflash(o.drafter_model)) throw serve::OptionError(backend_rule(BackendRule::drafter_not_block),
                               "--drafter-model " + o.drafter_model + ": config.json names no block drafter (" + block_drafter_arch_names() + ")");
    const DFlashConfig dc = DFlashConfig::load(o.drafter_model, o.seg_rows >= 16 ? 16 : 8);
    if (!dc.fits_target(c.hidden, c.layers) || dc.vocab != c.vocab)  // (the load's check: DFlash's constructor)
      throw serve::OptionError(backend_rule(BackendRule::drafter_other_target),
                               "--drafter-model " + o.drafter_model + ": a drafter for another target (its hidden size, vocabulary or layer count differ)");
    block = dc.kind == DFlashConfig::Kind::dspine ? 2 : 1;
  }
  const bool mtp = dense27 && o.drafter != 0 && (block == 0 || o.drafter_mtp_from > 0);
  // one KV token on one card
  double kvb = b.kv_bytes_per_token;
  if (mtp) {  // the MTP layer's KV pages: one int8 layer
    model::DeployParams p8 = p, p8d = p;
    p8.kv_bytes = p8d.kv_bytes = 1, p8.kv_v4 = p8d.kv_v4 = false, p8d.drafter = true;
    kvb += arch->budget(ck, p8d).kv_bytes_per_token - arch->budget(ck, p8).kv_bytes_per_token;
  }
  const bool page_bounds = o.attn_select > 0 || o.prefill_select > 0;
  if (page_bounds) kvb += 32.0 * c.full_layers() * half;  // the pages' key bounds
  // the weights as the load reads them: the dense store's plan sized from the checkpoint's tensors (each card its own:
  // they follow its MLP columns), and arch flint's MoE blobs (every routed expert resident)
  const ModelOptions mo = model_options(o, cfg, c, arch_id);
  const std::vector<size_t> dense_bytes = load::dense_card_bytes(ck, dense_plan_of(ck, *arch, mo), C);
  const int chunk = o.prefill_chunk > 0 ? o.prefill_chunk : 2048;
  // the MTP layer as its load reads it (its matrices and the draft vocabulary's head rows in their load format)
  const size_t mtp_bytes =
      mtp ? load::dense_card_bytes(ck, mtp_dense_plan(ck, mo.mtp_dense_bytes, draft_vocab_rows(mo.mtp_vocab, c.eos), draft_rows_w4(mo)), C).front() : 0;
  // the block drafter as its load builds it: weights in their load format, per-slot rings, rope and prompt rows
  std::optional<arch::DFlashVram> drafter;
  if (block) drafter = arch::DFlash::vram(o.drafter_model, o.model_dir, c.eos, C, slot_capacity(mo), dflash_options_of(mo, llama || flint));
  // The trained page selection (a bank in the environment, read as the load reads it): every slot's block summaries over
  // the max context, the scorer's weights and scratch, allocated at load before the KV (the load's own arithmetic).
  const std::string bank(util::env_text("XEN_TRAINED_QSA_DELTA_DIR").value_or(""));
  size_t trained_bytes = 0;
  if (dense27 && !bank.empty()) {
    size_t layers = 0;
    try {
      layers = model::Checkpoint::open(bank, false).tensors().size() / 5;  // five tensors per trained layer
    } catch (const std::exception &e) {
      throw serve::OptionError(backend_rule(BackendRule::trained_bank), std::string("XEN_TRAINED_QSA_DELTA_DIR: ") + e.what());
    }
    const bool prefill_xmx = util::env_is_one("XEN_TRAINED_QSA_PREFILL_XMX");
    trained_bytes = trained_qsa::Device::bytes_per_rank(layers, c.hidden, o.slots, static_cast<int>(o.context), chunk,
                                                        std::min(o.step_rows_or(32), kernels::kStepRows32), prefill_xmx);
  }
  // the runtime's buffers as the load allocates them on each card (model_vram: the functions its buffers are sized with)
  const std::vector<ModelVram> runtime =
      model_vram(c, mo, C, {.trained_qsa = dense27 && !bank.empty(), .drafter_snap_bytes = drafter ? drafter->snap_ring_bytes : 0});
  // What no size function counts (graphs, queues and command lists, the kernels' first-use workspaces, the driver's
  // own), fitted so the plan stays 0.05 GiB under the shipped presets' loads (TP1 and TP2, 4 to 16 slots; nothing here
  // grows with the slots): a part every card holds whole and a part split over the cards. A drafter's graphs and kernels
  // add theirs; arch flint's is in its own (its presets all run DFlash 2). first_use_gib: the part the warm-up takes
  // after the load line (kept free by a start without one).
  struct Unsized {
    double whole_gib{}, split_gib{}, first_use_gib{};
    [[nodiscard]] double gib(double split_share) const { return whole_gib + split_gib * split_share; }
  };
  constexpr Unsized kDense27Unsized{.whole_gib = 0.344, .split_gib = 0.228, .first_use_gib = 0.24},
                    kLlamaUnsized{.whole_gib = 0.298, .split_gib = 0.056, .first_use_gib = 0.10},
                    kFlintUnsized{.whole_gib = 0.125, .split_gib = 0.235, .first_use_gib = 0.14},
                    kMuseUnsized{.whole_gib = 0.344, .split_gib = 0.228, .first_use_gib = 0.24},  // (the dense 27B's: no load measured yet)
                    kDense27MtpUnsized{.whole_gib = 0.278, .split_gib = 0.008, .first_use_gib = 0.0},
                    kDense27BlockUnsized{.whole_gib = 0.411, .split_gib = 0.066, .first_use_gib = 0.0};
  const Unsized &target_unsized = dense27 ? kDense27Unsized : llama ? kLlamaUnsized : muse ? kMuseUnsized : kFlintUnsized;
  const double first_use = target_unsized.first_use_gib;
  const serve::VisionPlan vp = serve::vision_plan(o, cfg, C);
  const LoraVram lora = lora_vram(o, c, mo.mlp_columns, chunk);
  // One card's parts besides the KV: its own dense weights and runtime buffers, and what every card holds alike (the
  // drafters, the trained selection, the fitted parts, the image tower, the adapter).
  const auto parts_on = [&](int card) {
    const ModelVram &mv = runtime[static_cast<size_t>(card)];
    memory::CardDemand m{.reserve_gib = o.reserve_gib};  // runtime_gib: the runtime's scratch, the reserve apart
    m.weights_gib = static_cast<double>(dense_bytes[static_cast<size_t>(card)]) / G;
    if (flint) m.weights_gib += static_cast<double>(std::ranges::count(c.moe, true)) * arch::flint::moe_layer_card_bytes(c, C) / G;
    if (mtp) m.weights_gib += static_cast<double>(mtp_bytes) / G;
    if (drafter) {
      m.weights_gib += drafter->weights_bytes / G;
      m.state_gib += drafter->slot_bytes * o.slots / G;
      m.runtime_gib += (drafter->capacity_bytes + drafter->prompt_bytes) / G;
    }
    if (trained_bytes) m.state_gib += static_cast<double>(trained_bytes) / G;
    m.state_gib += static_cast<double>(mv.state_bytes) / G;
    m.runtime_gib += static_cast<double>(mv.scratch_bytes) / G;
    m.runtime_gib += target_unsized.gib(half);
    if (dense27 && mtp && !block) m.runtime_gib += kDense27MtpUnsized.gib(half);
    if ((dense27 || muse) && block) m.runtime_gib += kDense27BlockUnsized.gib(half);
    if (vp.on) m.runtime_gib += vp.max_gib();
    m.weights_gib += lora.weights_gib, m.runtime_gib += lora.scratch_gib;
    if (!o.warmup) m.runtime_gib -= first_use;  // a start without a warm-up keeps the first-use VRAM free (the reserve below)
    return m;
  };
  std::vector<memory::CardDemand> card_each;
  for (int card = 0; card < C; ++card) card_each.push_back(parts_on(card));
  // the card with the most to hold answers for a reader of one card's figures; memory::fit takes the card that bounds the pool
  const memory::CardDemand &fullest =
      *std::ranges::max_element(card_each, {}, [](const memory::CardDemand &d) { return d.weights_gib + d.state_gib + d.runtime_gib; });
  // the sliding layers' rings, apart from the pool's pages (Model::ring_bytes_of)
  const double rings = c.windowed() ? static_cast<double>(sliding_ring_bytes(c, mo, C)) : 0.0;
  // the reserve as the server takes it (backend start()): a start without a warm-up keeps the first-use VRAM free too
  const double reserve = o.reserve_gib + (o.warmup ? 0.0 : kFirstUseKeepGib);
  constexpr int64_t kPage = 64;
  // a pool of a set size must hold one max context (refused before any memory is counted)
  if (o.kv_pool_tokens > 0 && (o.kv_pool_tokens + kPage - 1) / kPage < o.context / kPage)
    throw serve::OptionError(backend_rule(BackendRule::kv_pool_short), "the KV pool (" + std::to_string((o.kv_pool_tokens + kPage - 1) / kPage * kPage) +
                                                                       " tokens) holds less than one max context of " + std::to_string(o.context) + " tokens");
  // the load's own check on its first pool (Model: kFirstUseKeepGib kept for the runtime's first use; what the warm-up
  // and the staged parts take later is still free then)
  // (the image tower is staged too, but the load's check keeps it free: ModelOptions::later_bytes)
  const double later = (o.warmup ? first_use : 0.0) + (dense27 && block ? 0.09 : 0.0);  // (a block drafter's load line: 0.09 more)
  const memory::PoolSizing sizing = o.kv_pool_tokens == 0 ? memory::PoolSizing::per_slot
                                    : o.kv_pool_tokens > 0 ? memory::PoolSizing::fixed
                                                           : memory::PoolSizing::vram_left;
  return {.arch = std::string(arch_id),
          .cards = C,
          .slots = o.slots,
          .context = o.context,
          // the dense 27B's MLP on two cards follows the setting; nothing of the other archs or of one card does
          .split = {.requested = o.tp_split, .effective = dense27 && C == serve::kTpSplitCards ? mlp_split_text(c, mo.mlp_columns) : std::string()},
          .card = fullest,
          .card_each = card_each,
          .kv = {.sizing = sizing,
                 .bytes_per_token = kvb,
                 .page_tokens = kPage,
                 .asked_tokens = std::max<int64_t>(o.kv_pool_tokens, 0),
                 .rings_gib = rings / G,
                 .first_check_keep_gib = kFirstUseKeepGib - later,
                 .auto_keep_gib = reserve},
          .host = {.embed_gib = static_cast<double>(c.vocab) * c.hidden * 2 / G,
                   .prefix_gib = o.prefix_cache ? o.prefix_cache_gib : 0,
                   .process_gib = util::kLoadHostOverheadGib,
                   .keep_gib = util::kHostKeepGib},
          .decode_step_bytes = model::least_decode_step_bytes(*arch, ck, p)};
}

memory::Demand demand(const serve::Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  try {
    return demand_of(opt, cfg, arch_id);
  } catch (const serve::OptionError &) {
    throw;
  } catch (const std::exception &e) {  // a checkpoint or drafter directory the load would refuse too
    throw serve::OptionError(settings::engine_rule(settings::EngineRule::unreadable_checkpoint), e.what());
  }
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) : o_(resolve(opt, arch_id)), arch_(arch_id) {
    const serve::VisionPlan vp = serve::vision_plan(o_, cfg, cards_of(o_));
    const Config c = runtime_config(cfg, arch_id);
    ModelOptions mo = model_options(o_, cfg, c, arch_id);
    if (!o_.lora.empty())  // a bad adapter ends the start here (exit 2), before the cards are opened
      lora_vram(o_, c, mo.mlp_columns, mo.prefill_chunk);
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    fab_ = std::make_unique<Fabric>(*loader_, serve::cards_for(*loader_, o_.tp, o_.card, arch_id, true), false);  // no queue profiling
    mo.loader = loader_.get();
    mo.later_bytes = vp.bytes;  // the tower loads after the model: its VRAM stays free in the load's KV checks
    model_ = std::make_unique<Model>(*fab_, o_.model_dir, mo);
    StepOptions so;
    so.wire_bf16 = o_.wire == "bf16";
    so.wire_i8 = o_.wire == "int8";  // opt-in: a numerics change
    so.w4_items = o_.w4_items;
    so.graphs = o_.graphs;  // arch flint: decode step graphs (--graphs, XEN_GRAPHS)
    // the decode attention numerics, as the prefill names (fast on the int8 KV = hi + lo q codes)
    so.attn_qk = o_.decode_attn.rfind("int8", 0) == 0 ? 1 : o_.decode_attn == "fast" && o_.kv != "bf16" ? 2 : 0;
    so.attn_p_lo = o_.decode_attn == "exact" || o_.decode_attn == "int8";
    so.w4_a8 = o_.decode_w4 == "a8";  // opt-in: a numerics change
    try {
      model_->set_step_options(so);
    } catch (const std::invalid_argument &e) {
      if (!so.w4_a8) throw;
      throw serve::OptionError(backend_rule(BackendRule::decode_w4_unbuilt), std::string("--decode-w4 a8: ") + e.what());
    }
    log_load();
    if (vp.on) {  // the tower after the model (an auto KV pool is sized from the VRAM left after it, start())
      vis_ = serve::load_vision(*fab_, o_, vp, model_->config().vocab);
      model_->set_vision(vis_.get());
      hook_ = serve::make_vision_hook(*vis_, o_);
    }
    adapter_ = std::make_unique<StepModelAdapter>(*model_);
    adapter_->set_wide_from(o_.drafter != 0 && !o_.drafter_model.empty() ? o_.drafter_wide : 0);
    if (model_->drafter()) {
      if (o_.mtp_depth < 1 || o_.mtp_depth > StepModelAdapter::kDepth)
        throw serve::OptionError(backend_rule(BackendRule::mtp_depth), "--mtp-depth takes 1.." + std::to_string(StepModelAdapter::kDepth) +
                                 " (the MTP depth of one decoding sequence)");
      if (o_.draft_depths.empty() && o_.mtp_depth != StepModelAdapter::kMtpTableDepth) {
        if (model_->dflash()) adapter_->set_mtp_depth_from(o_.mtp_depth, model_->mtp_from());
        else adapter_->set_mtp_depth(o_.mtp_depth);
      }
    }
    std::vector<int> dd;  // XEN_DRAFT_DEPTHS over the built-in table (validated with the options)
    if (serve::parse_draft_depths(o_.draft_depths, dd) && !dd.empty()) adapter_->set_depths(dd);
    if (model_->has_drafter()) {  // the step rows and the depth table in effect
      std::string t;
      const int ns = std::min(8, model_->step_rows());
      for (int n = 1; n <= ns; ++n) t += (n > 1 ? "," : "") + std::to_string(adapter_->draft_depth(n));
      std::fprintf(stderr, "server: steps of up to %d rows, one sequence's up to %d; drafts per sequence at 1..%d sequences %s%s\n", model_->step_rows(),
                   model_->seg_rows_max(), ns, t.c_str(), o_.draft_depths.empty() ? " (the measured table)" : " (XEN_DRAFT_DEPTHS)");
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  server::MediaHook *media() override { return hook_.get(); }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override {  // the checkpoint's MTP layer, a block drafter, or both (--drafter-mtp-from)
    const bool block = o_.drafter != 0 && !o_.drafter_model.empty();
    return serve::drafter_name(block ? o_.drafter_model : std::string(), o_.drafter != 0 && (!block || o_.drafter_mtp_from > 0));
  }
  int64_t vocab() const override { return model_->config().vocab; }
  double prefill_part_ms() const override { return 25; }
  void drain() override {
    model_->store_close();
    model_->drain();
  }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (warmup) {
      const double ms = be.warm_up(serve::warm_plan(tok, adapter_->prefill_chunk(), adapter_->capacity(), be.model().prompt_logprobs));
      std::fprintf(stderr, "server: warm-up took %.0f ms; VRAM free %.2f GiB\n", ms, serve::vram_free_gib(*loader_, *fab_));
      serve::log_warm_up_wire_errors(model_->wire_errors());
    }
    if (o_.kv_pool_tokens < 0) {  // the auto pool takes the VRAM left once the kernels ran (the warm-up)
      // without a warm-up the runtime's first-use VRAM is not taken yet: keep it free too
      const double res = o_.reserve_gib + (warmup ? 0.0 : 1.5);
      const int64_t t = model_->kv_fit(res);
      be.kv_refresh();  // stats() and /v1/models report the re-sized pool from the first request on
      std::fprintf(stderr, "server: KV pool sized to the VRAM left: %lld tokens (%s), %.2f GiB reserve; VRAM free %.2f GiB\n", static_cast<long long>(t),
                   gib_per_card().c_str(), res, serve::vram_free_gib(*loader_, *fab_));
    }
    std::fprintf(stderr, "server: KV lending %s\n", model_->kv_lend_note().c_str());  // --kv-lend
  }

 private:
  std::string gib_per_card() const {  // the KV bytes: "a / b GiB per card" (TP2) or "a GiB" (TP1)
    char b[96];
    if (model_->cards() > 1) std::snprintf(b, sizeof b, "%.2f / %.2f GiB per card", model_->kv_bytes(0) / 1073741824.0, model_->kv_bytes(1) / 1073741824.0);
    else std::snprintf(b, sizeof b, "%.2f GiB", model_->kv_bytes(0) / 1073741824.0);
    return b;
  }

  void log_load() {
    Model &m = *model_;
    const std::string head_desc = o_.lm_head + (o_.lm_head == "int4-rescore" ? " (" + std::to_string(o_.lm_head_tiles) + " tiles)" : std::string()) + ", draft rows " + o_.draft_head;
    const std::string tp_desc = o_.tp == 1 ? "TP1 on card " + std::to_string(o_.card) : "TP2, " + o_.wire + " wire";
    std::string drafter = "no drafter";
    if (m.dflash())
      drafter = "DFlash 2 drafter " + m.dflash()->dir() + " (block " + std::to_string(m.dflash()->config().block) + ", draft vocabulary " +
                std::to_string(m.dflash()->draft_vocab()) + (o_.drafter_int4 != 0 ? ", int4 matrices" : "") + ")" +
                (m.seg_rows_max() > kernels::kStepRows8 && o_.drafter_wide > 0
                     ? ", one stream drafts 16 rows (" + (o_.drafter_tree > 0 ? "trees of " + std::to_string(o_.drafter_tree_wide) + " nodes" : std::string("chains")) +
                           ") after " + std::to_string(o_.drafter_wide) + "+ accepted drafts"
                     : std::string()) +
                (m.dual_drafters() ? " + the MTP layer (depth " + std::to_string(o_.mtp_depth) + ") for steps of " +
                                         std::to_string(m.mtp_from()) + "+ sequences"
                                   : std::string());
    else if (m.has_drafter())
      drafter = "MTP drafter (depth " + std::to_string(o_.mtp_depth) + ", draft vocabulary " +
                 std::to_string(m.drafter()->draft_vocab()) + ")";
    const std::string weights = o_.dense_bytes == 2 ? "BF16" : m.dense_stats().nvfp4_weights ? "NVFP4" : "int8 group-32";
    const std::string what = arch_ == "llama" ? "llama (dense, qwen35 runtime)" : arch_ == "flint" ? "flint (MoE, qwen35 runtime, step graphs)"
                             : arch_ == "muse_glimmer" ? "muse_glimmer (" + weights + " weights, qwen35 runtime, step graphs)"
                             : m.config().w_dense ? "qwen35 (" + weights + " weights)" : std::string("qwen35");
    std::fprintf(stderr, "server: %s model loaded in %.1f s (%s); %d slots x %lld tokens, KV %s, prefill chunk %d (attention %s, W4 %s), lm_head %s, W4 split %d items; %s\n",
                 what.c_str(), m.load_seconds(), tp_desc.c_str(), m.slots(), static_cast<long long>(m.capacity()), o_.kv.c_str(), m.prefill_chunk(), o_.prefill_attn.c_str(),
                 o_.prefill_w4.c_str(), head_desc.c_str(), o_.w4_items, drafter.c_str());
    if (const load::DenseStoreStats &st = m.dense_stats(); st.nvfp4_weights)
      std::fprintf(stderr, "server: %.2f billion weights in NVFP4 (the other Linears int8 or BF16), %llu of their group scales read as 0\n",
                   static_cast<double>(st.nvfp4_weights) / 1e9, static_cast<unsigned long long>(st.nvfp4_zero_scales));
    if (const LoraSet *lora = m.lora())
      std::fprintf(stderr, "server: LoRA adapter %s (base %s): rank %d, scale %g, %zu matrices, %.2f GiB per card; every request runs it\n", lora->name().c_str(),
                   lora->base_model().empty() ? "not named" : lora->base_model().c_str(), lora->plan().rank, static_cast<double>(lora->plan().scale),
                   lora->plan().targets(), static_cast<double>(lora->bytes_per_card()) / 1073741824.0);
    if (o_.tp_split != "even")  // --tp-split: what was asked for and the table the load runs
      std::fprintf(stderr, "server: dense MLP split between the cards (--tp-split): %s requested, %s effective\n", o_.tp_split.c_str(),
                   mlp_split_text(m.config(), m.options().mlp_columns).c_str());
    serve::log_rope(m.capacity(), m.config().max_positions, m.yarn_factor(),
                    m.config().windowed() ? "its rotary layers attend within a window, its full-attention layers have no rotary" : nullptr, m.rope_tiers() > 1);
    if (m.rope_tiers() > 1) {
      std::vector<std::pair<int64_t, double>> tiers;
      for (int i = 0; i < m.rope_tiers(); ++i) tiers.emplace_back(m.rope_tier_limit(i), m.rope_tier_factor(i));
      serve::log_rope_tiers(tiers);
    }
    if (o_.decode_attn != "exact")
      std::fprintf(stderr, "server: decode attention numerics %s (%s)\n", o_.decode_attn.c_str(),
                   o_.decode_attn == "int8" ? "int8 q.k on the int8 K codes, P hi + lo"
                   : o_.decode_attn == "int8-fast" ? "int8 q.k on the int8 K codes, P hi only"
                   : o_.kv != "bf16" ? "q.k on int8 hi + lo q codes, P hi only" : "P hi only");
    if (o_.decode_w4 == "a8")
      std::fprintf(stderr, "server: decode int4 GEMMs on int8 activations (--decode-w4 a8: MLP, GDN and attention projections; the drafters and lm_head stay W4A16)\n");
    if (o_.attn_select > 0)
      std::fprintf(stderr, "server: page-selected decode attention: %d pages (%d tokens) per sequence and kv head past that context%s\n", o_.attn_select, o_.attn_select * 64,
                   m.options().select_self > 0 ? "; each sequence measures its heads' counts on its first selected steps" : "");
    if (o_.prefill_select > 0)
      std::fprintf(stderr, "server: page-selected prefill attention: %d pages (%d tokens) per attention row block and kv head past that context; the prompt's KV "
                           "past it is built on the selection\n", o_.prefill_select, o_.prefill_select * 64);
    std::fprintf(stderr, "server: KV %s: %lld tokens (%s); one request up to %lld tokens (max_model_len); VRAM free %.2f GiB before the KV, %.2f after the load\n",
                 m.kv_shared() ? "pool shared by the slots" : "fixed per slot", static_cast<long long>(m.kv_pool_tokens()), gib_per_card().c_str(),
                 static_cast<long long>(m.capacity()), m.vram_free_before_kv(), serve::vram_free_gib(*loader_, *fab_));
    serve::log_prefix_cache(m.snap_capacity(), static_cast<double>(m.snap_bytes(0)), m.cards() > 1 ? static_cast<double>(m.snap_bytes(1)) : 0.0, o_);
  }

  serve::Options o_;
  std::string arch_;
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<StepModelAdapter> adapter_;
  std::unique_ptr<arch::VisionStore> vis_;  // --vision 1: destroyed before the model and the fabric
  std::unique_ptr<server::MediaHook> hook_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"qwen35", {"qwen35", "llama", "flint", "muse_glimmer"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view arch_id) -> std::unique_ptr<serve::Backend> {
            return std::make_unique<Backend>(o, cfg, arch_id);
          },
          demand,
          {"qwen35", "llama"}};  // LoRA adapters: the dense trunks (flint's MoE blocks have no adapter path)
}

}  // namespace xenithium::arch::qwen35
