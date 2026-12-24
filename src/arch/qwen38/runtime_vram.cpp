// Changed by khr0za.
#include "xenithium/arch/qwen38/runtime_vram.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/head_cands.hpp"
#include "xenithium/arch/qwen38/gdn.hpp"
#include "xenithium/arch/qwen38/hc.hpp"
#include "xenithium/arch/qwen38/head.hpp"
#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/moe.hpp"
#include "xenithium/arch/qwen38/ple.hpp"
#include "xenithium/arch/qwen38/qsa.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/logprob.hpp"
#include "xenithium/kernels/linear_attention/gdn_rows.hpp"
#include "xenithium/kernels/linear_attention/gdn_scan.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/fused.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

namespace {

// The prompt QSA's row buffers hold rows_max + 4 rows (kernels::QsaRowsScratch).
constexpr size_t kQsaRowsScratchPad = 4;
// A DFlash prompt row's k | v: two vectors per kv head.
constexpr size_t kKvVectors = 2;

// A kernel shape on card `card` (the size functions take the card's own shape, as the load's shape_of(c)).
template <class Shape>
Shape on_card(Shape s, int card) {
  s.card = card;
  return s;
}

size_t buf(size_t bytes) { return floored(bytes, kBufFloorBytes); }
size_t page(size_t bytes) { return floored(bytes, kPageFloorBytes); }

// One card's model_vram.
ModelVram card_vram(const Config &cfg, const ModelOptions &opt, const ModelDims &d, int card) {
  const DecodeBytes dec = decode_bytes(cfg, opt, d, card);
  const PrefillBytes pf = prefill_bytes(cfg, opt, d, card);
  ModelVram v{.state_bytes = dec.state_bytes() + pf.state_bytes(),
              .scratch_bytes = dec.scratch_bytes() + pf.scratch_bytes() + Head::bytes_of(cfg, d.cards, d.buf_rows, opt.head_rescore).card_bytes() +
                               HeadCands::card_bytes(d.vocab_per_card, d.buf_rows)};
  if (d.cards == kMaxCards) v.scratch_bytes += dec_owner_bytes(d).card_bytes();
  if (pf_gdn_owner_on(cfg, opt, d.cards)) v.scratch_bytes += gdn_owner_bytes(d).card_bytes();
  // every expert hot: the cold flags only for the MoE CPU path (cold_vram counts them for the stage and the fetch)
  if (cold_flags_on(opt, false, false)) v.scratch_bytes += page(cold_bytes(cfg, opt, d.cards).cold_flags);
  const bool mtp = !opt.mtp_dir.empty();
  if (mtp) {
    const MtpPassBytes m = Model::mtp_pass_bytes(cfg, d);
    v.state_bytes += m.state_bytes();
    v.scratch_bytes += m.scratch_bytes();
  }
  if (!opt.dflash_dir.empty() && !opt.calib) {
    const DFlashConfig dc = DFlashConfig::load(opt.dflash_dir);
    const DFlashRowBytes r = dflash_row_bytes(cfg, opt, d.cards, dc.kv_heads, dc.head_dim);
    v.scratch_bytes += page(r.part) + page(r.ykv);
  }
  if (opt.snap_gib > 0 && !opt.calib) {
    v.state_bytes += page(fork_pages_bytes(d));
    v.scratch_bytes += page(dec.snapshot_bytes() + (mtp ? dec.qsa_ring_slot : 0));  // the MTP layer's ring is a piece too
    if (snap_inside_on(opt, d.cards)) v.scratch_bytes += page(dec.capture_bytes());
  }
  return v;
}

}  // namespace

// ---- the sizes a load derives ----------------------------------------------------------------------------------

int seg_rows_max_of(const ModelOptions &opt) { return opt.dflash_dir.empty() || opt.calib ? k::kGdnRows : k::kGdnMaxRows; }

int prefill_buffer_rows(const ModelOptions &opt) { return opt.prefill_chunk + kPfSliceRows; }

std::vector<int64_t> yarn_tier_limits(const Config &cfg, const ModelOptions &opt) {
  const int64_t cap = slot_capacity(opt);
  std::vector<int64_t> limits;
  if (!opt.yarn_tiers || cfg.max_positions <= 0 || k::qsa_yarn_for(cap, cfg.max_positions).factor <= 1.0) return limits;
  for (int64_t t = cfg.max_positions; t < cap; t *= 2) limits.push_back(t);
  return limits;
}

int64_t rope_table_rows(const Config &cfg, const ModelOptions &opt) {
  int64_t rows = slot_capacity(opt);
  for (const int64_t t : yarn_tier_limits(cfg, opt)) rows += t;
  return rows;
}

kernels::MoeShape model_moe_shape(const Config &cfg, const ModelOptions &opt, int cards) {
  kernels::MoeShape s = moe_shape(cfg, cards, opt.moe_tp, opt.expert_spans);
  s.down_bf16 = opt.moe_down_bf16;
  s.rot = cfg.w_rotate || opt.moe_rotate;  // experts baked in a block-Hadamard basis
  s.w4_bias = opt.prefill_moe_bias;        // read only by the prefill W4A16 block gate_up
  // decode W4A8 (the prefill path's numerics; tp only); by default as the checkpoint was tuned
  s.a8 = (opt.decode_moe_a8 < 0 ? cfg.act_bits == 8 : opt.decode_moe_a8 != 0) && opt.moe_tp;
  s.rows_cap = step_capacity(opt);  // the MoE's scratch by the largest step
  s.w8_fused = util::fused(util::Fused::w8_shared);
  s.w8a8_fused = util::fused(util::Fused::w8a8_quant);
  return s;
}

bool snap_inside_on(const ModelOptions &opt, int cards) {
  return opt.snap_inside && opt.snap_gib > 0 && !opt.calib && cards == 2 && prefill_owner_rows(opt, cards) && opt.gdn_scan && opt.mtp_dir.empty();
}

bool prefill_owner_rows(const ModelOptions &opt, int cards) { return cards == kMaxCards || (cards == 2 && opt.prefill_owner_rows_tp2); }

bool pf_gdn_owner_on(const Config &cfg, const ModelOptions &opt, int cards) {
  return prefill_owner_rows(opt, cards) && opt.moe_tp && opt.prefill_dense_a8 && opt.prefill_dense_a8_row && !opt.calib && gdn_qkvz_int8(cfg, opt);
}

ModelDims model_dims(const Config &cfg, const ModelOptions &opt, int cards, const rt::PairRows &pair_rows) {
  int qsa_layers = 0;
  for (int l = 0; l < cfg.layers; ++l) qsa_layers += cfg.full_attention[static_cast<size_t>(l)] ? 1 : 0;
  const kernels::MoeShape moe = model_moe_shape(cfg, opt, cards);
  return ModelDims{.cards = cards,
                   .slots = static_cast<size_t>(opt.slots),
                   .capacity = slot_capacity(opt),
                   .step_rows = step_capacity(opt),
                   .buf_rows = step_buffer_rows(step_capacity(opt)),
                   .seg_rows_max = seg_rows_max_of(opt),
                   .prefill_rows = prefill_buffer_rows(opt),
                   .gdn_layers = cfg.layers - qsa_layers,
                   .qsa_layers = qsa_layers,
                   .rope_rows = rope_table_rows(cfg, opt),
                   .hc = hc_shape(cfg),
                   .lora_ld = Head::lora_ld_of(cfg),
                   .vocab_per_card = Head::vocab_per_card_of(cfg, cards),
                   .moe = moe,
                   .router_n = moe_router_n(cfg),
                   .gdn = gdn_shape(cfg, cards),
                   .gdn_qkvz_n = gdn_qkvz_n(cfg, cards),
                   .qsa = qsa_shape(cfg, cards, opt.kv, opt.kv_split),
                   .ple = ple_shape(cfg),
                   .ple_kv_n = ple_kv_n(cfg),
                   .expert_table_entries = moe.per_card(),
                   .pair_rows = cards == 2 ? pair_rows : rt::PairRows{}};
}

// ---- the decode step ---------------------------------------------------------------------------------------------

DecodeBytes decode_bytes(const Config &cfg, const ModelOptions &opt, const ModelDims &d, int card) {
  const size_t R8 = static_cast<size_t>(d.buf_rows), H = static_cast<size_t>(cfg.hidden), L = static_cast<size_t>(cfg.layers), NS = d.slots;
  const kernels::MoeShape msh = on_card(d.moe, card);
  const kernels::GdnShape gsh = on_card(d.gdn, card);
  const kernels::QsaShape qsh = on_card(d.qsa, card);
  const bool trees = !opt.dflash_dir.empty() && opt.dflash_tree > 0 && !opt.calib;
  DecodeBytes z;
  z.gdn_layers = d.gdn_layers, z.qsa_layers = d.qsa_layers;
  z.act = R8 * H * 2;
  z.seg = kStepSegBytes;
  z.lp = R8 * k::kLpRec * 4;
  z.wire_error = sizeof(uint32_t);
  if (d.cards > 1) {  // one card has no wire
    z.pair_inbox = k::pair_wire_words(cfg.hidden, d.cards) * 4;
    z.moe_inbox = k::moe_wire_words(msh) * 4;
  }
  // MoE: one routing record per layer (the step's routing stays readable after it)
  z.moe_logits = R8 * static_cast<size_t>(d.router_n) * 4;
  z.moe_route = sizeof(k::MoeRoute) * L;
  z.moe_h = k::moe_h_elems(msh) * 2;
  z.moe_partial = k::moe_partial_elems(msh) * 4;
  z.moe_xr = R8 * H * 2;
  if (msh.a8) {
    z.moe_xq = R8 * H;
    z.moe_xs = R8 * static_cast<size_t>(cfg.hidden / 128) * 4;
    z.moe_hq = k::moe_h_elems(msh);
    z.moe_hs = k::moe_hs_elems(msh) * 4;
  }
  if (card == 0 && reads_counted(opt)) z.hits = L * static_cast<size_t>(cfg.experts) * 4;
  // GDN: per linear layer, one copy per slot (state, both windows, both pending logs)
  z.gdn_core = R8 * static_cast<size_t>(gsh.val_w()) * 2;
  z.gdn_partial = R8 * H * 4;
  z.gdn_y = R8 * static_cast<size_t>(d.gdn_qkvz_n) * 4;
  z.gdn_slot_S = k::gdn_S_elems(gsh);
  z.gdn_slot_win = k::gdn_win_elems(gsh);
  z.gdn_slot_y = static_cast<size_t>(d.seg_rows_max) * static_cast<size_t>(d.gdn_qkvz_n);  // a sequence's rows of a step
  z.gdn_slot_ab = static_cast<size_t>(d.seg_rows_max) * static_cast<size_t>(gsh.ab_n());
  z.gdn_S = NS * z.gdn_slot_S * 4;
  z.gdn_win = NS * z.gdn_slot_win * 2;
  z.gdn_log_y = NS * z.gdn_slot_y * 4;
  z.gdn_log_ab = NS * z.gdn_slot_ab * 4;
  if (trees) {
    z.gdn_tree_S = k::gdn_tree_S_elems(gsh, d.buf_rows) * 4;
    z.qsa_tkc = static_cast<size_t>(k::kMaxRows) * k::kQsaIdxDim * 2;
  }
  // QSA: the page table of every slot, a raw indexer key ring per layer and slot, the step's scratch
  z.kv_table = static_cast<size_t>(d.capacity) / k::kQsaPage * NS * 4;
  z.qsa_ring_slot = static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim * 2;
  z.qsa_ring = NS * z.qsa_ring_slot;
  z.qsa_y = R8 * static_cast<size_t>(qsh.qkv_n()) * 4;
  z.qsa_yi = R8 * static_cast<size_t>(qsh.idx_n()) * 4;
  z.qsa_q = R8 * static_cast<size_t>(qsh.attn_hq()) * k::kQsaDim * 2;
  z.qsa_iq = R8 * k::kQsaIdxHeads * k::kQsaIdxDim * 2;
  z.qsa_nblk = R8 * 4;
  z.qsa_score = k::qsa_score_words(static_cast<int>(d.capacity), d.buf_rows) * 4;
  z.qsa_cand_key = R8 * kQsaSelectChunks * k::kQsaTopBlocks * 4;
  z.qsa_cand_id = R8 * kQsaSelectChunks * k::kQsaTopBlocks * 4;
  z.qsa_cand_n = R8 * kQsaSelectChunks * 4;
  z.qsa_sel = R8 * k::kQsaTopBlocks * 4;
  z.qsa_sel_n = R8 * 4;
  z.qsa_part = k::qsa_part_floats(qsh, d.buf_rows) * 4;
  z.qsa_attn = R8 * static_cast<size_t>(qsh.o_k()) * 2;
  z.qsa_partial = R8 * H * 4;
  if (qsh.kv_ways() > 1) {  // the KV split by tokens
    z.kv_pair_regions = d.qsa_layers + 1;
    z.kv_pair_region_words = k::qsa_pair_words(d.buf_rows, qsh.hq());
    z.qsa_pend = k::qsa_pair_floats(d.buf_rows, qsh.hq()) * 4;
    z.qsa_pair_inbox = z.kv_pair_region_words * static_cast<size_t>(z.kv_pair_regions) * 4;
  }
  if (opt.kv_v_mean) z.qsa_v_mean = static_cast<size_t>(d.qsa_layers) * static_cast<size_t>(qsh.hkv()) * k::kQsaDim * 4;
  // PLE
  z.rope = static_cast<size_t>(d.rope_rows) * k::kQsaRopeRow * 2;
  z.ple_slot_elems = k::ple_ring_elems(d.ple);
  z.ple_ring = NS * z.ple_slot_elems * 2;
  z.ple_emb = R8 * static_cast<size_t>(d.ple.emb) * 2;
  z.ple_kv = R8 * static_cast<size_t>(d.ple.kv_n()) * 4;
  z.ple_gated = R8 * static_cast<size_t>(d.ple.width()) * 2;
  z.expert_table = expert_table_bytes(cfg, d);
  return z;
}

size_t expert_table_bytes(const Config &cfg, const ModelDims &d) {
  return static_cast<size_t>(cfg.layers) * static_cast<size_t>(d.expert_table_entries) * sizeof(const uint8_t *);
}

size_t DecodeBytes::state_bytes() const {
  const size_t gdn_layer = buf(gdn_S) + kParities * (buf(gdn_win) + buf(gdn_log_y) + buf(gdn_log_ab));
  return buf(rope) + static_cast<size_t>(gdn_layers) * gdn_layer + buf(kv_table) + static_cast<size_t>(qsa_layers) * buf(qsa_ring) + buf(qsa_score) +
         buf(ple_ring);
}

size_t DecodeBytes::scratch_bytes() const {
  size_t sum = kActBuffers * buf(act) + buf(seg) + buf(lp) + kWireErrors * buf(wire_error) + pair_inbox + moe_inbox;
  sum += buf(moe_logits) + buf(moe_route) + buf(moe_h) + buf(moe_partial) + buf(moe_xr);
  if (moe_xq > 0) sum += buf(moe_xq) + buf(moe_xs) + buf(moe_hq) + buf(moe_hs);
  if (hits > 0) sum += buf(hits);
  sum += buf(gdn_core) + buf(gdn_partial) + buf(gdn_y);
  if (gdn_tree_S > 0) sum += buf(gdn_tree_S) + static_cast<size_t>(qsa_layers) * buf(qsa_tkc);
  sum += buf(qsa_y) + buf(qsa_yi) + buf(qsa_q) + buf(qsa_iq) + buf(qsa_nblk) + buf(qsa_cand_key) + buf(qsa_cand_id) + buf(qsa_cand_n) + buf(qsa_sel) +
         buf(qsa_sel_n) + buf(qsa_part) + buf(qsa_attn) + buf(qsa_partial);
  if (kv_pair_regions > 0) sum += buf(qsa_pend) + qsa_pair_inbox;
  if (qsa_v_mean > 0) sum += kVMeanBuffers * buf(qsa_v_mean);
  sum += buf(ple_emb) + buf(ple_kv) + buf(ple_gated);
  return sum + expert_table;
}

size_t DecodeBytes::snapshot_bytes() const {
  return static_cast<size_t>(gdn_layers) * (gdn_slot_S * sizeof(float) + kParities * gdn_slot_win * 2) + static_cast<size_t>(qsa_layers) * qsa_ring_slot +
         ple_slot_elems * 2;
}

size_t DecodeBytes::capture_layer_bytes() const { return (gdn_slot_S * sizeof(float) + gdn_slot_win * 2 + kCaptureAlign - 1) / kCaptureAlign * kCaptureAlign; }

size_t DecodeBytes::capture_bytes() const { return static_cast<size_t>(gdn_layers) * capture_layer_bytes() + ple_slot_elems * 2; }

// ---- the prompt chunk --------------------------------------------------------------------------------------------

PrefillBytes prefill_bytes(const Config &cfg, const ModelOptions &opt, const ModelDims &d, int card) {
  const size_t rows = static_cast<size_t>(d.prefill_rows), W = static_cast<size_t>(d.hc.width()), H = static_cast<size_t>(cfg.hidden);
  const int R = d.prefill_rows;
  PrefillBytes z;
  z.rows = R;
  z.res = rows * W * 2;
  z.lora = rows * static_cast<size_t>(d.lora_ld) * 4;
  z.act = rows * H * 2;
  z.ids = rows * 4;
  z.calib_tmp = rows * static_cast<size_t>(d.hc.streams) * 4;
  z.words = (rows / kPfSliceRows + 1) * k::kSegRec * 4;
  z.lane_words = (rows / kPfSliceRows + 1 + kPfLanesMax) * k::kSegRec * 4;  // (a lane's last slice may be short)
  z.hc_xn = rows * W * 2;
  z.hc_s = rows * static_cast<size_t>(d.hc.lowrank) * 2;
  z.hc_gate = rows * W * 4;
  // The HC down's split partials; with the MTP drafter also mtp_prefill_rows' front GEMM output (rows x hidden fp32,
  // its fe_y), so at least hidden per row then.
  const size_t part_ld = std::max<size_t>(static_cast<size_t>(k::kHcDownKs) * static_cast<size_t>(d.lora_ld), opt.mtp_dir.empty() ? 0 : H);
  z.hc_part = rows * part_ld * 4;
  if (opt.prefill_dense_a8 && opt.dense_bytes == 1) {  // one W8A8 scratch per card, sized for the widest input (the HC down's S x hidden)
    z.a8_q = rows * W;
    z.a8_s = k::pf_a8_scales(R, static_cast<int>(W)) * 4;
  }
  if (d.moe.tp) {
    const kernels::MoeShape msh = on_card(d.moe, card);
    const k::MoeRowsSizes m = k::moe_rows_sizes(msh, R, d.router_n);
    z.moe_logits = m.logits * 4;
    z.moe_ids = m.ids * 4;
    z.moe_sg = m.sg * 4;
    z.moe_row = m.row * 4;
    z.moe_seg = m.seg * 4;
    z.moe_seg_n = sizeof(int32_t);
    z.moe_blk = m.blk * 4;  // the W4A16 and FP8 routed experts by 32-row block (moe_rows_gu.cpp, moe_rows_fp8_blk.cpp)
    z.moe_blk_n = sizeof(int32_t);
    z.moe_h = m.h * 2;
    z.moe_y = m.y * 2;
    z.moe_sgu = m.sgu * 4;
    z.moe_sh = m.sh * 2;
    z.moe_sy = m.sy * 4;
    z.moe_xr = m.xr * 2;  // the target's or the drafter's rotated experts
    if (opt.prefill_moe_a8) {
      z.moe_xq = m.xq;
      z.moe_xs = m.xs * 4;
      z.moe_hq = m.hq;
      z.moe_hs = m.hs * 4;
    }
    z.moe_part = static_cast<size_t>(R) * H * 4;  // split mode
    // the many-row head's logits group in y (bf16 [lp_rows][vocab per card]); as many rows as y holds (105 at 512-row
    // chunks: 5 lm_head passes per chunk instead of 8)
    z.lp_rows = static_cast<int>(std::min<size_t>(kPfLpRows, m.y / static_cast<size_t>(d.vocab_per_card)));
    if (z.lp_rows > 0) {
      z.lp_tgt = static_cast<size_t>(z.lp_rows) * 4;
      z.lp_xt = static_cast<size_t>(z.lp_rows) * 4;
      z.lp_rec = static_cast<size_t>(z.lp_rows) * k::kLpRec * 4;
    }
    if (d.cards > 1) z.moe_inbox = k::moe_rows_wire_words(msh, R) * 4;
  }
  const kernels::GdnShape gsh = on_card(d.gdn, card);
  const k::GdnRowsSizes g = k::gdn_rows_sizes(gsh, d.gdn_qkvz_n, R);
  z.gdn_yq = g.yq * 4;
  z.gdn_ab = g.ab * 4;
  z.gdn_cv = g.cv * 4;
  z.gdn_qk = g.qk * 4;
  z.gdn_gate = g.gate * 4;
  z.gdn_lgate = g.lgate * 4;
  const k::GdnScanSizes s = k::gdn_scan_sizes(gsh, R);  // the chunked scan's per (chunk, value head) blocks
  z.scan_wk = s.wk * 2;
  z.scan_mt = s.mt * 2;
  z.scan_uv = s.uv * 4;
  z.scan_gc = s.gc * 4;
  z.gdn_o = g.o * 2;
  z.gdn_partial = g.partial * 4;
  if (d.cards > 1) {  // one card has no split sum; four: a quarter per card
    z.pair_inbox = k::pair_rows_wire_words(R, cfg.hidden, d.cards) * 4;
    z.lanes = kPfLanesMax;
    z.split_recv = k::pair_split_recv_elems(R, cfg.hidden, d.cards, card, d.pair_rows) * sizeof(float);
    z.split_flags = k::kPairSplitFlagBytes;
    if (opt.prefill_wire_bf16) z.split_stage = k::pair_split_stage_elems(R, cfg.hidden, d.cards, card, d.pair_rows) * 2;  // the peer's rows as bf16
    z.split_seq_tab = k::kPairSplitSeqTabBytes;
    if (opt.prefill_graphs) z.graph_flag_sets = kPfFlagSetStride * kPfGraphsMax;
    if (prefill_owner_rows(opt, d.cards)) z.sel_lanes = kPfLanesMax, z.sel_flags = k::kPairSplitFlagBytes;  // the selection by owner rows
  }
  const kernels::QsaShape qsh = on_card(d.qsa, card);
  const size_t rr = rows + kQsaRowsScratchPad, B = k::kQsaRowsBatch;
  z.qsa_y = rr * static_cast<size_t>(qsh.qkv_n()) * 4;
  z.qsa_yi = rr * static_cast<size_t>(qsh.idx_n()) * 4;
  z.qsa_attn = rr * static_cast<size_t>(qsh.o_k()) * 2;
  z.qsa_partial = rows * H * 4;
  z.qsa_q = rr * static_cast<size_t>(qsh.attn_hq()) * k::kQsaDim * 2;
  z.qsa_iq = rr * k::kQsaIdxHeads * k::kQsaIdxDim * 2;
  z.qsa_nblk = rr * 4;
  z.qsa_sel = rr * k::kQsaTopBlocks * 4;
  z.qsa_sel_n = rr * 4;
  z.qsa_score = k::qsa_score_words(static_cast<int>(d.capacity)) / k::kQsaRows * B * 4;
  // the prefill attention's batch (ModelOptions::qsa_prefill_rows, at most the chunk's rows): simd, its partials at the
  // 8-tile tiling (5 slots a row and kv head: ~43.5 KB a row per kv head); xmx ends a row in its work-group (no
  // partials at that tiling), q's codes for the batch instead; both, 64 rows' at the decode's tiling
  // (XEN_QSA_PF_TILES=1, 33 slots)
  z.qsa_part_rows = std::min(opt.qsa_prefill_rows, static_cast<int>((rows + B - 1) / B * B));
  const bool xmx = opt.qsa_prefill == k::QsaPrefillAttn::xmx;
  const size_t tiled_part_floats = xmx ? 0 : k::qsa_part_floats_tiles(qsh, z.qsa_part_rows, k::kQsaPfTiles);
  z.qsa_part = std::max(tiled_part_floats, k::qsa_part_floats_tiles(qsh, static_cast<int>(B), 1)) * 4;
  if (xmx) z.qsa_xmx_qcodes = k::qsa_pf_xmx_qcode_bytes(qsh, z.qsa_part_rows);
  if (qsh.kv_ways() > 1) {  // the split's merge states and mailbox for a call's rows (lanes by row offset)
    z.qsa_pair_rows = static_cast<int>(rr);
    z.qsa_pend = k::qsa_pair_floats(z.qsa_pair_rows, qsh.hq()) * 4;
    z.qsa_pair_inbox = k::qsa_pair_words(z.qsa_pair_rows, qsh.hq()) * 4;
  }
  z.ple_emb = rows * static_cast<size_t>(d.ple.emb) * 2;
  z.ple_kv = rows * static_cast<size_t>(d.ple_kv_n) * 4;
  z.ple_gated = rows * static_cast<size_t>(d.ple.width()) * 2;
  z.ple_x = rows * static_cast<size_t>(d.ple.width()) * 2;
  return z;
}

size_t PrefillBytes::state_bytes() const { return buf(qsa_score); }

size_t PrefillBytes::scratch_bytes() const {
  size_t sum = kStateBuffers * (buf(res) + buf(lora)) + kActBuffers * buf(act) + buf(ids) + buf(calib_tmp) + buf(words) + buf(lane_words);
  sum += buf(hc_xn) + buf(hc_s) + buf(hc_gate) + buf(hc_part);
  if (a8_q > 0) sum += buf(a8_q) + buf(a8_s);
  if (moe_logits > 0) {
    sum += buf(moe_logits) + kMoeRowLists * buf(moe_ids) + buf(moe_sg) + buf(moe_row) + buf(moe_seg) + buf(moe_seg_n) + buf(moe_blk) + buf(moe_blk_n);
    sum += buf(moe_h) + buf(moe_y) + buf(moe_sgu) + buf(moe_sh) + buf(moe_sy) + buf(moe_xr) + buf(moe_part) + moe_inbox;
    if (moe_xq > 0) sum += buf(moe_xq) + buf(moe_xs) + buf(moe_hq) + buf(moe_hs);
    if (lp_rows > 0) sum += buf(lp_tgt) + buf(lp_xt) + buf(lp_rec);
  }
  sum += buf(gdn_yq) + buf(gdn_ab) + buf(gdn_cv) + kGdnQk * buf(gdn_qk) + buf(gdn_gate) + buf(gdn_lgate);
  sum += kScanWk * buf(scan_wk) + buf(scan_mt) + buf(scan_uv) + buf(scan_gc) + kGdnOut * buf(gdn_o) + buf(gdn_partial);
  if (lanes > 0) {
    // lane 0 is pf.split (floored like the chunk buffers); the later lanes' recv and stage are allocated as they are
    const size_t later = static_cast<size_t>(lanes - 1);
    sum += pair_inbox + buf(split_recv) + later * split_recv + static_cast<size_t>(lanes) * split_flags + buf(split_seq_tab) + graph_flag_sets;
    if (split_stage > 0) sum += buf(split_stage) + later * split_stage;
    sum += static_cast<size_t>(sel_lanes) * sel_flags;
  }
  sum += buf(qsa_y) + buf(qsa_yi) + buf(qsa_attn) + buf(qsa_partial) + buf(qsa_q) + buf(qsa_iq) + buf(qsa_nblk) + buf(qsa_sel) + buf(qsa_sel_n) + buf(qsa_part);
  if (qsa_xmx_qcodes > 0) sum += buf(qsa_xmx_qcodes);
  if (qsa_pair_rows > 0) sum += buf(qsa_pend) + qsa_pair_inbox;
  return sum + buf(ple_emb) + buf(ple_kv) + buf(ple_gated) + buf(ple_x);
}

// ---- the rows by owner -------------------------------------------------------------------------------------------

DecOwnerBytes dec_owner_bytes(const ModelDims &d) {
  const int H = d.hc.hidden;
  return DecOwnerBytes{.sum_inbox = k::owner_sum_words(H) * sizeof(uint32_t),
                       .hidden_share_inbox = k::owner_share_words(H) * sizeof(uint32_t),
                       .res_share_inbox = k::owner_share_words(d.hc.width()) * sizeof(uint32_t),
                       .sel_share_inbox = k::owner_share_words(2 * k::kQsaTopBlocks) * sizeof(uint32_t),  // sel rows as bf16 pairs
                       .copy_flags = k::kOwnerCopyLineBytes,
                       .copy_count = k::kOwnerCopyCountBytes,
                       .sum_recv = k::owner_sum_copy_elems(H) * sizeof(float),
                       .moe_acc = static_cast<size_t>(k::kMoeRows) * static_cast<size_t>(H) * sizeof(float)};
}

size_t DecOwnerBytes::card_bytes() const {
  return kSums * sum_inbox + kHiddenShares * hidden_share_inbox + res_share_inbox + sel_share_inbox + (kCopyShares + kSums) * (page(copy_flags) + page(copy_count)) +
         kSums * page(sum_recv) + page(moe_acc);
}

GdnOwnerBytes gdn_owner_bytes(const ModelDims &d) {
  const size_t rows = static_cast<size_t>(d.prefill_rows), H = static_cast<size_t>(d.gdn.hidden), head = static_cast<size_t>(d.gdn.vh()) * H;
  const size_t cards = static_cast<size_t>(d.cards);
  return GdnOwnerBytes{.x_q = rows * H,
                       .x_s = static_cast<size_t>(k::pf_a8_ld(d.prefill_rows)) * sizeof(float),
                       .x_ab = rows * cards * static_cast<size_t>(d.gdn.ab_n()) * sizeof(float),
                       .ab_weights = cards * GdnOwnerBytes::kAbMatrices * head * sizeof(uint16_t),  // bf16
                       .layers = d.gdn_layers};
}

size_t GdnOwnerBytes::card_bytes() const { return x_q + x_s + x_ab + static_cast<size_t>(layers) * ab_weights; }

// ---- the side buffers --------------------------------------------------------------------------------------------

DFlashRowBytes dflash_row_bytes(const Config &cfg, const ModelOptions &opt, int cards, int kv_heads, int head_dim) {
  const size_t R = static_cast<size_t>(opt.prefill_chunk), kv_n = kKvVectors * static_cast<size_t>(kv_heads / cards) * static_cast<size_t>(head_dim);
  return DFlashRowBytes{.part = R * static_cast<size_t>(cfg.hidden) * 4, .ykv = R * kv_n * 4};
}

size_t fork_pages_bytes(const ModelDims &d) { return 2 * static_cast<size_t>(d.capacity / k::kQsaPage) * sizeof(int32_t); }

// ---- the cold experts --------------------------------------------------------------------------------------------

bool cold_flags_on(const ModelOptions &opt, bool staged, bool fetched) { return staged || fetched || opt.moe_cpu.mode != "off"; }

ColdBytes cold_bytes(const Config &cfg, const ModelOptions &opt, int cards) {
  ColdBytes z;
  const kernels::MoeShape moe = moe_shape(cfg, cards, opt.moe_tp, opt.expert_spans);
  z.blob = expert_card_strides(cfg, moe);
  const bool cpu_off = opt.moe_cpu.mode == "off";  // the exchange and the fetch run only without the MoE CPU path
  const size_t experts = static_cast<size_t>(cfg.experts);
  if (opt.moe_tp && opt.prefill_cold_stage > 0) {
    z.stage_blobs = opt.prefill_cold_stage;
    z.stage_table = experts * sizeof(const uint8_t *);
    z.stage_list = static_cast<size_t>(z.stage_blobs + 1) * sizeof(int32_t);
  }
  if (opt.moe_tp && cpu_off && opt.exchange) z.spare_blobs = std::max(0, opt.exchange_spares);
  if (opt.moe_tp && cpu_off && opt.prefill_fetch > 0) {
    z.fetch_blobs = opt.prefill_fetch;
    z.fetch_bufs = pf_fetch_bufs_of(cards);
    z.fetch_table = experts * sizeof(const uint8_t *);
    z.fetch_flags = experts;
  }
  z.cold_flags = static_cast<size_t>(cfg.layers) * static_cast<size_t>(moe.per_card());
  if (!cpu_off) z.cpu_state = kMoeCpuStateBytes;
  return z;
}

int64_t ColdBytes::blobs() const { return int64_t{stage_blobs} + spare_blobs + int64_t{fetch_bufs} * fetch_blobs; }

int prefill_fetch_blobs(const Config &cfg, const ModelOptions &opt, int cards, int64_t cold_total) {
  if (opt.prefill_fetch >= 0) return opt.prefill_fetch;
  if (cards != 1 || !opt.moe_tp || opt.moe_cpu.mode != "off" || cold_total <= 0) return 0;
  const double per_layer = static_cast<double>(cold_total) / std::max(1, cfg.layers);
  int n = static_cast<int>(std::ceil(per_layer * kPfFetchAutoMargin)) - std::max(0, opt.prefill_cold_stage);
  n = (n + 7) / 8 * 8;
  return n < kPfFetchAutoMin ? 0 : std::min(n, kPfFetchAutoMax);
}

// ---- the MTP layer's draft head ----------------------------------------------------------------------------------

MtpDraftHeadBytes mtp_draft_head_bytes(const Config &cfg, int cards) {
  const int vpc = Head::vocab_per_card_of(cfg, cards), groups = cfg.hidden / kDraftHeadScaleGroup;
  return MtpDraftHeadBytes{.codes = k::dense_i2_bytes(vpc, cfg.hidden), .scales = static_cast<size_t>(groups) * static_cast<size_t>(vpc) * sizeof(float)};
}

size_t MtpPassBytes::state_bytes() const { return buf(ring); }

size_t MtpPassBytes::scratch_bytes() const {
  return kStateBuffers * (buf(res) + buf(lora)) + buf(e) + buf(en) + buf(hn) + buf(fe_y) + buf(fh_y) + buf(out) + buf(ids) + buf(gh) + buf(gid) + buf(tok) +
         buf(logits) + buf(seg) + buf(noise) + buf(route) + tab;
}

// ---- the plan's totals -------------------------------------------------------------------------------------------

ModelVram model_vram(const Config &cfg, const ModelOptions &opt, int cards) {
  const ModelDims d = model_dims(cfg, opt, cards);
  ModelVram most;
  for (int c = 0; c < cards; ++c) {
    const ModelVram v = card_vram(cfg, opt, d, c);
    if (v.state_bytes + v.scratch_bytes > most.state_bytes + most.scratch_bytes) most = v;
  }
  return most;
}

ColdVram cold_vram(const Config &cfg, const ModelOptions &opt, int cards, int64_t cold_total) {
  // --prefill-fetch auto: sized by the experts left cold before the set-aside, as the load sizes it
  ModelOptions o = opt;
  o.prefill_fetch = prefill_fetch_blobs(cfg, opt, cards, cold_total);
  const ColdBytes z = cold_bytes(cfg, o, cards);
  const bool staged = z.stage_blobs > 0, fetched = z.fetch_blobs > 0;
  size_t tables = z.cpu_state;
  if (staged) tables += buf(z.stage_table) + buf(z.stage_list);
  if (fetched) tables += static_cast<size_t>(z.fetch_bufs) * (page(z.fetch_table) + page(z.fetch_flags));
  // the cold flags come with the cold experts unless the CPU path brings them anyway (model_vram counts them then)
  if (cold_flags_on(opt, staged, fetched) && !cold_flags_on(opt, false, false)) tables += page(z.cold_flags);
  return ColdVram{.blob_bytes = z.blob, .blobs = z.blobs(), .table_bytes = tables};
}

}  // namespace xenithium::arch::qwen38
