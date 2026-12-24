// Changed by khr0za.
// Xenithium · qwen38 prefill: a prompt's tokens through the model LAYER-MAJOR, in chunks.
//
// Within a chunk of m rows (positions pos .. pos + m - 1), layer l runs on every row before layer
// l + 1 starts. Causality holds without any per-row ordering trick: every state a layer keeps is
// per layer (GDN S / window / pending log, the QSA caches, the PLE ring), and within a layer the
// rows still run in position order. The chunk's multi-stream state and the block outputs live in
// chunk-sized buffers (Card::Pf); a 4-row slice of them is a view at row offset 4 s.
//
// The components run on many-row kernels; against the same tokens in 4-row step()s the numerics differ by
// fp32 summation order:
//   HC mixers: hc_mixer_rows (pf_dense) over the whole chunk.
//   MoE: moe_rows over the whole chunk (expert TP; EP2 keeps the decode kernels per slice).
//   GDN: gdn_rows over the whole chunk (commits every row: the next decode step replays none).
//   QSA: qsa_rows: projections + two-card sum over the chunk (stage A), prep over the chunk and
//        score / select / attn / merge per 64-row batch (stage B; bit-identical to stage A).
//   PLE block: ple_rows over the whole chunk.
#include <algorithm>
#include <functional>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/head/logprob.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/rt/card.hpp"  // launch_profile (the stamps' clock)
#include "model_internal.hpp"
#include "steer.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

using bf16 = sycl::ext::oneapi::bfloat16;

void Model::prefill(const int32_t *tokens, int n, const std::function<void(int, int)> &on_rows, int32_t next_after) {
  if (pf_run_) throw std::logic_error("qwen38 model: prefill while a split prefill call is pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (sq.pending) throw std::logic_error("qwen38 model: prefill while a verify waits for its commit");
  if (!sq.pf_committed && sq.last_rows > k::kGdnRows)  // the many-row GDN replays up to 4 pending rows (live_ok)
    throw std::logic_error("qwen38 model: a prefill after a step that kept more than 4 rows (step one row first)");
  if (!sq.pf_committed && sq.last_rows > 0 && sq.path != 0)  // the many-row GDN replays a chain
    throw std::logic_error("qwen38 model: a prefill after a tree step that kept a branch (step one row first)");
  if (n < 1) throw std::invalid_argument("qwen38 model: prefill of no tokens");
  if (sq.pos + n > cap_) throw std::runtime_error("qwen38 model: the prompt outgrew the KV capacity");
  for (int r0 = 0; r0 < n; r0 += opt_.prefill_chunk) {
    const int m = std::min(opt_.prefill_chunk, n - r0);
    pf_start(tokens + r0, m, r0, on_rows, r0 + m < n ? tokens[r0 + m] : next_after);
    pf_run_->last_slice_only = !pf_reads_every_row();
    // the next chunk's rows while this one runs (as the engine's hint; queued after this call's own: a take drops the
    // reads queued before the one it takes)
    if (r0 + m < n) prefill_ahead(slot_, tokens + r0, m, tokens + r0 + m, std::min(opt_.prefill_chunk, n - r0 - m));
    pf_layers_run(cfg_.layers);
    pf_finish();
  }
}

// See model.hpp. The request rides pf_lp_ through the chunks of one prefill() call.
bool Model::pf_logprob_rows() const {
  for (int c = 0; c < nc_; ++c)
    if (cards_[static_cast<size_t>(c)]->pf.lp_rows <= 0) return false;
  return true;
}

void Model::prefill_logprobs(const int32_t *tokens, int n, int32_t next_after, const int32_t *targets, int top, std::vector<float> &rec, std::vector<float> &xt) {
  if (!pf_logprob_rows()) throw std::logic_error("qwen38 model: prefill_logprobs needs the many-row head (expert TP)");
  if (top < 0 || top > k::kLpMaxTop) throw std::invalid_argument("qwen38 model: prefill_logprobs top");
  rec.assign(static_cast<size_t>(nc_) * n * k::kLpRec, 0.f);  // a record per card
  xt.assign(static_cast<size_t>(n), std::numeric_limits<float>::infinity());
  const PfLp lp{targets, n, top, rec.data(), xt.data()};
  pf_lp_ = &lp;
  try {
    prefill(tokens, n, {}, next_after);
  } catch (...) {
    pf_lp_ = nullptr;
    throw;
  }
  pf_lp_ = nullptr;
}

void Model::prefill_begin(const int32_t *tokens, int n, int32_t next_after) {
  if (pf_run_) throw std::logic_error("qwen38 model: prefill_begin while a split prefill call is pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (sq.pending) throw std::logic_error("qwen38 model: prefill while a verify waits for its commit");
  if (!sq.pf_committed && sq.last_rows > k::kGdnRows)  // the many-row GDN replays up to 4 pending rows (live_ok)
    throw std::logic_error("qwen38 model: a prefill after a step that kept more than 4 rows (step one row first)");
  if (!sq.pf_committed && sq.last_rows > 0 && sq.path != 0)  // the many-row GDN replays a chain
    throw std::logic_error("qwen38 model: a prefill after a tree step that kept a branch (step one row first)");
  if (n < 1 || n > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: prefill_begin takes 1..prefill_chunk tokens");
  if (sq.pos + n > cap_) throw std::runtime_error("qwen38 model: the prompt outgrew the KV capacity");
  pf_start(tokens, n, 0, {}, next_after);
  pf_run_->last_slice_only = !pf_reads_every_row();
}

bool Model::prefill_advance(int layers) {
  if (!pf_run_) throw std::logic_error("qwen38 model: prefill_advance without a pending prefill call");
  pf_layers_run(std::max(1, layers));
  if (pf_run_->l < cfg_.layers) {
    // the part's device time lands in its wall time (the engine's cost model times the parts); the
    // last part waits in the head
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    return false;
  }
  pf_finish();
  return true;
}

void Model::prefill_abort() {
  if (pf_run_)
    for (const PfRun::Seg &g : pf_run_->segs) seqs_[static_cast<size_t>(g.slot)].broken = true;  // never resumed live
  capt_.pos = -1;
  pf_run_.reset();
}

std::vector<int32_t> Model::draft_after_prefill(int32_t first, int depth, int seqs) {
  if (!dflash_ && !mtp_) throw std::logic_error("qwen38 model: no drafter loaded (ModelOptions::mtp_dir / dflash_dir)");
  const bool mtp_drafting = mtp_drafts(seqs);
  if (mtp_) {
    Mtp &M = *mtp_;
    if (M.last_rows < 1) throw std::logic_error("qwen38 model: draft_after_prefill without a drafted prefill");
    const int last = M.last_rows - 1;
    // pass 1 ran with the pick; the emitted token differs (sampled): its last row again, with the token (the drafter KV
    // must hold it whichever drafter drafts; KV only when DFlash drafts)
    if (M.ids_host[last] != first) {
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // the pinned source: the prefill's pending copy reads it
      M.ids_host[last] = first;
      for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(M.cards[static_cast<size_t>(c)].ids, M.ids_host, static_cast<size_t>(M.last_rows) * 4);
      mtp_pass(0, M.last_rows, per_card([&](int c) -> const bf16 * { return head_->residual(c); }),
               per_card([&](int c) -> const int32_t * { return M.cards[static_cast<size_t>(c)].ids; }), M.p1_segs, M.p1_seg_rows, !mtp_drafting);
    }
    if (mtp_drafting) return draft_chain(last, depth);  // the prompt is in the DFlash context too (the prefill put it there)
  }
  // the prompt is in the drafter's context; the block starts at the position after it
  const Seq &sq = seqs_[static_cast<size_t>(slot_)];
  if (!sq.pf_committed) throw std::logic_error("qwen38 model: draft_after_prefill follows a prefill");
  return dflash_drafts({arch::DFlash::Seg{slot_, sq.pos, sq.pos, first}}, 0, depth, seqs)[0];  // the step's sequences
}

namespace {
const char *pf_prof_env() {
  static const char *e = util::env_value("XEN_PF_PROFILE");  // unset, empty or "0" = off
  return e;
}
// XEN_PF_PROFILE=1: both cards drained after each phase, host wall per phase summed over the
// layers and printed per chunk (a diagnostic: the waits serialise the cards' queues).
// XEN_PF_PROFILE=2: no waits; a barrier per phase on card 0's in-order queue, the
// device time between consecutive barriers summed per phase (what the chunk costs the card).
// XEN_PF_PROFILE=3: as 2, but a one-item stamp kernel per phase writes card 0's
// GT-clock counter instead of a barrier, and the split sums' wait kernels write their own spans; no
// barriers and no per-kernel events, so the side queue's copies keep their overlap. The counter ticks at the live GT
// clock, which falls under load and the power cap: cycles -> ms by the clock measured over the call (StampClock).
bool pf_mode(const char *v) { return pf_prof_env() != nullptr && std::string(pf_prof_env()) == v; }
bool pf_prof() { return pf_prof_env() != nullptr && !pf_mode("2") && !pf_mode("3"); }
bool pf_dprof() { return pf_mode("2"); }
bool pf_sprof() { return pf_mode("3"); }
bool pf_eprof() { return pf_prof() || pf_dprof(); }  // the modes that collect events and barriers
// In the event modes on profiling queues, card 0's GDN / QSA launches go into the call's stage traces
// (PfRun::gdn_trace / qsa_trace), printed per chunk by pf_finish
template <class Trace>
Trace *stage_trace(const Fabric &fab, int c, Trace &trace) {
  return pf_eprof() && fab.profiling() && c == 0 ? &trace : nullptr;
}
constexpr int kPfStampWords = 32768;  // per card per call (mode 3)
constexpr int kPfClockWord = kPfStampWords - 2;  // the call's two clock stamps (StampClock), past every other word
constexpr int kPfSpanShared = 3;      // PfRun::SplitSpan::kind of a shared rows' wait (0 - 2: the GDN / QSA / MoE sums)

// A card's stamp clock over a call, from the call's two clock stamps (their event times and counter words). The rate is
// refused outside these shares of the nominal clock: the two stamps may run on cores whose counters disagree.
constexpr double kClockShareMin = 0.1, kClockShareMax = 1.05;
struct StampClock {
  double ns_per_tick = 0;
  double share = 1;       // of the nominal clock
  bool measured = false;  // false: the nominal clock, a lower bound of every time under load
};
StampClock stamp_clock(double event_ns, uint64_t tick0, uint64_t tick1, double nominal_ns_per_tick) {
  if (event_ns > 0 && tick1 > tick0) {
    const double ns = event_ns / static_cast<double>(tick1 - tick0), share = nominal_ns_per_tick / ns;
    if (share >= kClockShareMin && share <= kClockShareMax) return {ns, share, true};
  }
  return {.ns_per_tick = nominal_ns_per_tick};
}
}  // namespace

// ---- a prefill call for several slots -------------------------------------------------------------------------------
// The segments' rows sit back to back in the chunk buffers. What is per row runs once over all of them (the mixers, the
// GDN projections, the MoE, the card sums, the n-gram gate); what a sequence owns runs per segment on its rows, with its
// own slice records (position, slot, parity): pf_gdn_segs, pf_qsa_segs, the n-gram conv, the drafter's context.
int Model::prefill_merge_rows() const {
  // the diagnostics read a one-slot call; the MTP layer's pass 1 and four cards' lanes know one slot
  const bool diagnostic = pf_trace_ || calib_cap_ || calib_hook_ || pf_lp_ || pf_prof_env() != nullptr;
  if (nc_ > 2 || mtp_ || !ms_.shape.tp || diagnostic || steer_) return 0;  // (steering reads one prompt's last row)
  // from pf_dense_onednn() rows the dense GEMMs take another route (not the same bits): a segment's own call is below it
  const int onednn = k::pf_dense_onednn();
  return onednn > 0 ? std::min(opt_.prefill_chunk, onednn - 1) : opt_.prefill_chunk;
}

int Model::prefill_merge_max() const {
  return prefill_merge_rows() > 0 ? std::min({kPfMergeMax, step_rows_cap(), head_->buf_rows()}) : 1;  // a head row each
}

bool Model::prefill_mergeable(int slot, const int32_t *tokens, int n) const {
  if (slot < 0 || slot >= slots() || !tokens || n < 1 || n > std::min(kPfMergeSegMax, prefill_merge_rows())) return false;
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  if (!live_ok(slot) || sq.pos + n > cap_) return false;
  if (mrope_on_)  // a first block that opens on an image row needs composed rope rows (pf_mrope_rows): its own call
    for (int64_t j = 1; j <= sq.pos % k::kQsaCompress; ++j)
      if (const MropeState::Thw v = sq.mrope.before(sq.pos - j); v[1] != v[0] || v[2] != v[0]) return false;
  return std::all_of(tokens, tokens + n, [&](int32_t t) { return t >= 0 && t < cfg_.vocab; });  // (images: their own call)
}

void Model::prefill_begin(std::span<const PrefillSeg> segs) {
  if (pf_run_) throw std::logic_error("qwen38 model: prefill_begin while a split prefill call is pending");
  if (segs.empty()) throw std::invalid_argument("qwen38 model: prefill_begin of no segments");
  if (segs.size() == 1) {
    use_slot(segs[0].slot);
    return prefill_begin(segs[0].tokens, segs[0].n);
  }
  if (segs.size() > static_cast<size_t>(prefill_merge_max()))
    throw std::invalid_argument("qwen38 model: " + std::to_string(segs.size()) + " segments in one prefill call (at most " + std::to_string(prefill_merge_max()) + ")");
  int rows = 0;  // the segments but the last as whole slices
  for (size_t i = 0; i < segs.size(); ++i) {
    const PrefillSeg &s = segs[i];
    if (!prefill_mergeable(s.slot, s.tokens, s.n))
      throw std::invalid_argument("qwen38 model: slot " + std::to_string(s.slot) + "'s " + std::to_string(s.n) + " rows cannot share a prefill call (prefill_mergeable)");
    for (size_t j = 0; j < i; ++j)
      if (segs[j].slot == s.slot) throw std::invalid_argument("qwen38 model: slot " + std::to_string(s.slot) + " twice in one prefill call");
    rows = (rows + kPfMergeAlign - 1) / kPfMergeAlign * kPfMergeAlign + s.n;
  }
  if (rows > prefill_merge_rows())
    throw std::invalid_argument("qwen38 model: " + std::to_string(rows) + " rows in one prefill call (at most " + std::to_string(prefill_merge_rows()) + ")");
  pf_start(segs, 0, {}, -1);
}

int Model::prefill_head_row(int slot) const {
  for (const auto &[s, row] : pf_heads_)
    if (s == slot) return row;
  throw std::logic_error("qwen38 model: slot " + std::to_string(slot) + " had no rows in the last prefill call");
}

void Model::pf_mark(int i) {
  PfRun &R = *pf_run_;
  if (pf_dprof()) R.dmarks.push_back({i, fab_.compute(0).ext_oneapi_submit_barrier()});
  if (pf_sprof() && R.stamp_n[0] < kPfClockWord) {
    R.smark_ev.push_back(k::stamp(fab_.compute(0), pf_stamps_[0] + R.stamp_n[0]));
    R.smarks.push_back({i, R.stamp_n[0]++});
    {  // host submit time per phase (no waits; a phase whose host time exceeds its device time starves the cards)
      const auto now = std::chrono::steady_clock::now();
      if (R.smarks.size() > 1) R.ph[i] += std::chrono::duration<double, std::milli>(now - R.tick).count();
      R.tick = now;
    }
  }
  if (!pf_prof()) return;
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  const auto now = std::chrono::steady_clock::now();
  R.ph[i] += std::chrono::duration<double, std::milli>(now - R.tick).count();
  R.tick = now;
}

// trace (diagnostic): card 0's rows after a module
void Model::pf_tr(const std::string &name, const bf16 *dev, int width) {
  if (!pf_trace_) return;
  if (!pf_trace_->points.empty()) {  // the point = the name after "L<l>."
    const size_t dot = name.size() > 1 && name[0] == 'L' ? name.find('.') : std::string::npos;
    const std::string point = dot == std::string::npos ? name : name.substr(dot + 1);
    if (std::find(pf_trace_->points.begin(), pf_trace_->points.end(), point) == pf_trace_->points.end()) return;
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  const int rows = std::min(pf_trace_->rows, pf_run_->m);
  std::vector<uint16_t> h(static_cast<size_t>(rows) * width);
  fab_.compute(0).memcpy(h.data(), dev, h.size() * 2).wait();
  pf_trace_->names.push_back(name);
  pf_trace_->data.push_back(std::move(h));
  pf_trace_->widths.push_back(width);
}

void Model::pf_start(const int32_t *tokens, int m, int row_base, const std::function<void(int, int)> &on_rows, int32_t next_after) {
  const PrefillSeg one{.slot = slot_, .tokens = tokens, .n = m};
  pf_start(std::span<const PrefillSeg>(&one, 1), row_base, on_rows, next_after);
}

void Model::pf_start(std::span<const PrefillSeg> segs, int row_base, const std::function<void(int, int)> &on_rows, int32_t next_after) {
  // the chunk's KV pages (target + drafter), every slot's before anything of the call starts (a full pool throws)
  for (const PrefillSeg &s : segs) kv_need(s.slot, seqs_[static_cast<size_t>(s.slot)].pos + s.n);
  pf_heads_.clear();
  pf_run_ = std::make_unique<PfRun>();
  PfRun &R = *pf_run_;
  for (const PrefillSeg &s : segs) {
    const Seq &seq = seqs_[static_cast<size_t>(s.slot)];
    R.segs.push_back({.slot = s.slot, .row0 = R.m, .m = s.n, .w0 = R.slices, .pos0 = seq.pos, .gp0 = seq.gdn_par});
    R.tokens.insert(R.tokens.end(), s.tokens, s.tokens + s.n);
    R.m += s.n;
    R.slices += (s.n + 3) / 4;
  }
  const int m = R.m;
  R.row_base = row_base;
  R.next_after = next_after;
  R.on_rows = on_rows;
  // Each segment runs on its own slot: the slice records name it for the kernels that read it on the device. The
  // first segment's slot, position and GDN parity (its previous step wrote window / log [gp0 ^ 1]) are the call's.
  R.slot = R.segs[0].slot;
  const Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  R.pos0 = R.segs[0].pos0;
  R.gp0 = R.segs[0].gp0;
  // An armed snapshot inside this call: the lanes take it (pf_lane_attention, pf_owner_ple).
  const bool inside = capt_.slot == R.slot && R.segs.size() == 1 && pf_lane_count(m) > 0 && capt_.arm % k::kGdnChunk == 0 &&
                      capt_.arm - R.pos0 >= k::kPleRing && capt_.arm < R.pos0 + m;
  capt_.pos = inside ? capt_.arm : -1;
  capt_.arm = -1;
  capt_.ready = false;
  if (inside) {
    capt_.mrope = sq.mrope;  // (with M-RoPE pf_mrope_rows sets it)
    capt_.ple = sq.ple_ctx;
    capt_.ple_ev.clear();
    if (ple_tab_)
      for (int64_t r = 0; r < capt_.pos - R.pos0; ++r) capt_.ple.push(ple_tab_->layout(), ple_token(R.tokens[static_cast<size_t>(r)]));
  }
  R.mr_rows = R.segs.size() == 1 && pf_mrope_rows(R, sq);  // M-RoPE: the rows' deltas (records below) and composed rows
  if (const int lanes = R.segs.size() == 1 ? pf_lane_count(m) : 0; lanes > 0) {  // the rows by owner, in lanes
    // A lane ends where a call may end and keep every bit: at a position that is a multiple of kPfLaneAlign, at least
    // kPfOwnerMinRows rows from the lane's start and from the call's end (a live resume's call starts at any position,
    // so the cuts are placed by position, not by row).
    std::vector<int> cuts{0};
    for (int j = 1; j < lanes; ++j) {
      const int64_t pos = (R.pos0 + static_cast<int64_t>(m) * j / lanes) / kPfLaneAlign * kPfLaneAlign;
      const int r = static_cast<int>(pos - R.pos0);
      if (r - cuts.back() >= kPfOwnerMinRows && m - r >= kPfOwnerMinRows) cuts.push_back(r);
    }
    cuts.push_back(m);
    int w0 = 0;
    for (size_t j = 0; j + 1 < cuts.size(); ++j) {
      PfRun::Lane ln;
      ln.r0 = cuts[j];
      ln.m = cuts[j + 1] - cuts[j];
      ln.w0 = w0;
      ln.gp0 = R.gp0 ^ static_cast<int>(j & 1);
      w0 += (ln.m + 3) / 4;
      R.lanes.push_back(ln);
    }
    R.moe_lanes = static_cast<int>(m < kPfMoeTwoCallRows ? R.lanes.size() : (R.lanes.size() + 1) / 2);
    const Card &K0 = *cards_[0];
    // by owner rows only where every card runs the W4A8 blocks: their instances are per column count
    const auto runs_w4a8_blocks = [this](const std::unique_ptr<Card> &card) {
      const int c = static_cast<int>(&card - cards_.data());
      return card->pf.moe.blk && card->pf.moe.blk_n && k::moe_rows_blk8_shape(ms_.shape_of(c));
    };
    R.moe_routed = opt_.prefill_moe_a8 && !ms_.shape.w8() && std::ranges::all_of(cards_, runs_w4a8_blocks);
    R.gdn_owner = K0.pf.gx_q != nullptr;
  }
  const int32_t *tk = R.tokens.data();

  // PLE rows of the whole chunk (host): made by pf_ple_rows when the PLE layer is next, so the host's table read runs
  // while the cards compute the layers before it. A calibration layer that is not the PLE layer skips them (an NVMe
  // gather per sample).
  R.ple_rows_due = !pf_skip_ple_;
  if (R.ple_rows_due && ple_tab_ && opt_.ple_read_ahead) {  // this call's own rows, read while the layers before the block run
    const std::vector<int64_t> ids = pf_ple_ids(false);
    if (!ple_tab_->ahead_queued(ids.data(), m)) ple_tab_->read_ahead(ids.data(), m, true);
  }
  // Slice records (rows.hpp): position of the slice's row 0, the GDN accept count (the previous
  // slice's rows), the slot. A segment's slices start at its own row 0.
  pf_words_.assign(static_cast<size_t>(R.slices) * k::kSegRec, 0);
  for (const PfRun::Seg &g : R.segs) {
    const Seq &seq = seqs_[static_cast<size_t>(g.slot)];
    for (int s = 0; s < (g.m + 3) / 4; ++s) {
      int32_t *w = pf_words_.data() + static_cast<size_t>(g.w0 + s) * k::kSegRec;
      w[k::kSegPos] = static_cast<int32_t>(g.pos0 + 4 * s);
      w[k::kSegRope] = static_cast<int32_t>(seq.rope_delta + R.mr_delta_at(4 * s, seq.mrope.delta));  // its YaRN tier + M-RoPE delta (qsa.hpp)
      w[k::kSegAccept] = s == 0 ? seq.last_rows : 4;
      w[k::kSegParity] = g.gp0;
      w[k::kSegSlot] = g.slot;
    }
  }
  // Each lane's slice records, from the lane's own first row (the lanes' GDN / QSA calls read these; the call's records
  // above stay as they are for the drafter's pass): a later lane starts as a next call would, with nothing pending to
  // replay and the GDN parity the lanes before it flipped.
  const size_t lane_words_at = pf_words_.size();
  for (const PfRun::Lane &ln : R.lanes)
    for (int s = 0; s < (ln.m + 3) / 4; ++s) {
      pf_words_.resize(pf_words_.size() + k::kSegRec, 0);
      int32_t *w = pf_words_.data() + pf_words_.size() - k::kSegRec;
      w[k::kSegPos] = static_cast<int32_t>(R.pos0 + ln.r0 + 4 * s);
      w[k::kSegRope] = static_cast<int32_t>(sq.rope_delta + R.mr_delta_at(ln.r0 + 4 * s, sq.mrope.delta));
      w[k::kSegAccept] = s > 0 ? 4 : ln.r0 == 0 ? sq.last_rows : 0;
      w[k::kSegParity] = ln.gp0;
      w[k::kSegSlot] = R.slot;
    }
  R.cs.resize(static_cast<size_t>(nc_));  // the chunk's HC state per card, indices as the head's
  R.fetch = pf_fetch_cap_ > 0 && R.lanes.empty() && ms_.shape.tp && m >= (nc_ == 1 ? kPfFetchMinRowsOne : kPfFetchMinRows) && ls_.cold[0] > 0 && !calib_cap_ &&
            !calib_hook_;
  if (xs_on_) {  // XEN_EXPERT_STATS: the prompt calls (without the fetch: every blob in host memory, per layer)
    ++xs_.pf_calls;
    xs_.pf_rows += static_cast<uint64_t>(m);
    if (!R.fetch) xs_.pf_cold += static_cast<uint64_t>(xs_host_blobs());
  }
  const int32_t *dev_ids = tk;
  if (vis_) {  // image ids -> image rows (the images this chunk or the drafter's next token names encoded first)
    if (next_after >= cfg_.vocab) vis_map(&next_after, 1, vis_tmp_);
    dev_ids = vis_map(tk, m, vis_ids_);
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    q.memcpy(K.pf.words, pf_words_.data(), lane_words_at * 4);
    if (pf_words_.size() > lane_words_at) q.memcpy(K.pf.lane_words, pf_words_.data() + lane_words_at, (pf_words_.size() - lane_words_at) * 4);
    q.memcpy(K.pf.ids, dev_ids, static_cast<size_t>(m) * 4);
    if (R.mr_rows) {  // the call's composed rope rows: from kMrLead - lead (the rows before pos0 that open its first block)
      const size_t r0 = static_cast<size_t>(kMrLead - R.mr_lead) * k::kQsaRopeRow;
      q.memcpy(K.pf.mrope_rows + r0, mr_rows_host_.data() + r0, static_cast<size_t>(R.mr_lead + m) * k::kQsaRopeRow * 2);
    }
    const k::HcState &hst = head_->state(c);
    k::HcState &st = R.cs[static_cast<size_t>(c)];
    st = hst;
    R.start_cur[c] = hst.cur;
    R.start_lcur[c] = hst.lcur;
    for (int i = 0; i < 2; ++i) {
      st.res[i] = K.pf.res[i];
      st.lora[i] = K.pf.lora[i];
    }
    embed_rows(q, c, K.pf.ids, m, hs_.shape.streams, st.residual());
  }
  if (pf_dprof()) R.dmarks.push_back({-1, fab_.compute(0).ext_oneapi_submit_barrier()});
  if (pf_sprof()) {
    for (int c = 0; c < nc_; ++c) {
      if (!pf_stamps_[c]) pf_stamps_[c] = static_cast<uint64_t *>(fab_.alloc(static_cast<size_t>(c), kPfStampWords * 8));
      if (!pf_clock_q_[c]) pf_clock_q_[c].emplace(fab_.card_context(static_cast<size_t>(c)), fab_.device(static_cast<size_t>(c)), Fabric::queue_props(true));
      const sycl::event zeroed = fab_.compute(c).memset(pf_stamps_[c], 0, kPfStampWords * 8);  // a wait that never ran reads 0
      pf_clock_q_[c]->ext_oneapi_submit_barrier({zeroed});
      R.clock[c][0] = k::stamp(*pf_clock_q_[c], pf_stamps_[c] + kPfClockWord);
    }
    const sycl::event first = k::stamp(fab_.compute(0), pf_stamps_[0] + R.stamp_n[0]);
    R.smarks.push_back({-1, R.stamp_n[0]++});
    R.smark_ev.push_back(first);
  }
  R.t_sub0 = std::chrono::steady_clock::now();
  R.tick = R.t_sub0;
  pf_mark(4);
  R.ph[4] = 0;
  pf_tr("embed.res", R.cs[0].residual(), hs_.shape.width());
}

// Finish a chunk's two-card sum after both cards' split-mode kernels. add: the MoE's shared
// term (MoeRowsScratch sy x sg).
template <class PartOf, class OutOf>
// sent: the cards' copies already sent (pair_split_send by the producer: their events).
void Model::pf_split_sum(PartOf part_of, OutOf out_of, bool add, int kind, const sycl::event *sent) {
  const int m = pf_run_->m;
  if (nc_ < 2) throw std::logic_error("qwen38 model: the split sum needs two or four cards");
  sycl::queue *q[kMaxCards], *side[kMaxCards];
  const float *part[kMaxCards];
  bf16 *out[kMaxCards];
  k::PairSplit sp[kMaxCards];
  k::PairSplitAdd ad[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    q[c] = &fab_.compute(c);
    side[c] = sent ? &*K.pf.side : nullptr;  // under kPairSplitSendMinRows: (compute queue)
    part[c] = part_of(K);
    out[c] = out_of(K);
    sp[c] = K.pf.split;
    if (add) sp[c].bf16 = false;  // the MoE sums stay fp32 (its short calls' wire has no bf16 form: equal bits per call size)
    ad[c] = k::PairSplitAdd{K.pf.moe.sy, K.pf.moe.sg};
  }
  sycl::event prev[kMaxCards];
  if (pf_eprof())
    for (int c = 0; c < nc_; ++c) prev[c] = q[c]->ext_oneapi_submit_barrier();
  PfRun &R = *pf_run_;
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfClockWord && R.stamp_n[nc_ - 1] + 4 <= kPfClockWord;
  if (spans) {
    PfRun::SplitSpan s;
    s.kind = kind;
    for (int c = 0; c < nc_; ++c) {
      s.at[c] = R.stamp_n[c];
      sp[c].wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
    R.split_span.push_back(s);
  }
  pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  k::PairSplitEvents ev;
  // With the producers' sends the consumer mixer takes the peer's rows late (pf_mix_rows), so the back copy runs beside
  // the card's own rows (from kPairSplitDeferMinRows).
  const bool defer = sent && m >= k::kPairSplitDeferMinRows;
  if (sent) {
    ev = k::pair_split_finish(q, side, m, cfg_.hidden, part, out, sp, pf_split_seq_, add ? ad : nullptr, defer ? k::SplitRows::deferred : k::SplitRows::all);
    for (int c = 0; c < nc_; ++c) ev.copy[c] = sent[c];
  } else {
    ev = k::pair_split_rows(q, m, cfg_.hidden, part, out, sp, pf_split_seq_, add ? ad : nullptr, side);
  }
  if (pf_eprof()) {
    PfRun::SplitRec rec{kind, ev, {}};
    for (int c = 0; c < nc_; ++c) rec.prev[c] = prev[c];
    pf_run_->split_ev.push_back(rec);
  }
  if (defer) {
    pf_run_->pend_seq = pf_split_seq_;
    pf_run_->pend_rec = pf_eprof() ? static_cast<int>(pf_run_->split_ev.size()) - 1 : -1;
    for (int c = 0; c < nc_; ++c) pf_run_->pend_span[c] = spans ? sp[c].wait_span : nullptr;
  }
}

void Model::pf_split_wait() {
  PfRun &R = *pf_run_;
  if (!R.pend_seq) return;
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit sp = cards_[static_cast<size_t>(c)]->pf.split;
    sp.wait_span = R.pend_span[c];
    const sycl::event e = k::pair_split_wait(fab_.compute(c), sp, R.pend_seq);
    if (R.pend_rec >= 0) R.split_ev[static_cast<size_t>(R.pend_rec)].ev.done[c] = e;
  }
  R.pend_seq = 0;
  R.pend_rec = -1;
}

void Model::pf_mix_rows(int c, const bf16 *block, const k::HcWeights &w, bf16 *out) {
  PfRun &R = *pf_run_;
  auto &q = fab_.compute(c);
  Card &K = *cards_[static_cast<size_t>(c)];
  k::HcState &st = R.cs[static_cast<size_t>(c)];
  // the event profiles keep cards 0 and 1's mixer launches (pf_finish prints their kernel ms)
  std::vector<k::HcEvents> *hev = (pf_eprof() && fab_.profiling() && c < 2) ? &R.hc_ev[c] : nullptr;
  if (!R.pend_seq || !block) {
    k::hc_mixer_rows_passes(q, hs_.shape, 0, R.m, st, block, w, K.pf.hc, out, hev);
    k::hc_mixer_rows_flip(st, w);
    return;
  }
  // block's own rows are this card's sum (ordered on q); the peer's arrive by its back copy
  const k::RowRange own = k::pair_split_owner_rows(K.pf.split, c, R.m);
  const int lo = own.lo, hi = own.hi;
  auto part = [&](int r0, int r1) { k::hc_mixer_rows_passes(q, hs_.shape, r0, r1, st, block, w, K.pf.hc, out, hev); };
  part(lo, hi);
  const sycl::event e = k::pair_split_wait(q, K.pf.split, R.pend_seq);
  if (R.pend_rec >= 0) R.split_ev[static_cast<size_t>(R.pend_rec)].ev.done[c] = e;
  if (lo > 0) part(0, lo);
  if (hi < R.m) part(hi, R.m);
  k::hc_mixer_rows_flip(st, w);
  if (c == nc_ - 1) {  // every card waited
    R.pend_seq = 0;
    R.pend_rec = -1;
  }
}

// ---- a prefill call's rows by owner ---------------------------------------------------------------------------------
// A row belongs to one card (kernels::pair_split_owner_rows inside its lane: a quarter of the lane's rows each on four
// cards, the pair's rows on two, which follow the cards' compute weights where they differ): only that card keeps the row's streams
// (res, lora) and runs its mixers, instead of every card holding every row's streams and running every mixer on every
// row. A mixer's output is a module's input, which every card needs for its partial, so the owner copies it to the
// other cards (pf_lane_share); a module's sum is read by the owner's next mixer only, so the partials go to the owner
// and nothing comes back (SplitRows::owner). After the last layer the owners share the chunk's state (pf_owner_state):
// the last slice's rows for the head, or every row where a reader takes them all (pf_reads_every_row). Each row runs
// the same kernels on the same values: the same bits.
//
// Lanes: the copies take as long as they take on the cards' links, so they must not stand between two kernels. The
// call's rows therefore go through each mixer and each GDN / QSA as several calls, the lanes (a lane's rows continue
// the previous lane's exactly as a next prefill call would), and a card's queue alternates the lanes: while one lane's
// inputs or partials are on the link, the card computes the others. A lane's sum is queued right before the mixer that
// reads it. The MoE is cheaper per row the more rows a call has (rows per expert tile), so one MoE call spans several
// lanes (pf_lanes_moe) and sends each lane's partial as its own. The lane counts by call size: model.hpp kPf*.
namespace {
struct RowRange {
  int lo = 0, hi = 0;
  int rows() const { return hi - lo; }
};
// Card `card`'s rows of the lane [r0, r0 + m) whose sums `split` finishes, as rows of the call.
RowRange lane_own_rows(const k::PairSplit &split, int card, int r0, int m) {
  const k::RowRange own = k::pair_split_owner_rows(split, card, m);
  return {r0 + own.lo, r0 + own.hi};
}
}  // namespace

// The pending call's n-gram table rows, each segment's from its own slot's context.
std::vector<int64_t> Model::pf_ple_ids(bool commit) {
  const PfRun &R = *pf_run_;
  std::vector<int64_t> all;
  for (const PfRun::Seg &g : R.segs) {
    kernels::PleContext &own = seqs_[static_cast<size_t>(g.slot)].ple_ctx;
    kernels::PleContext copy = own;
    const std::vector<int64_t> ids = ple_row_ids(R.tokens.data() + g.row0, g.m, commit ? own : copy);
    all.insert(all.end(), ids.begin(), ids.end());
  }
  return all;
}

// The pending call's PLE rows on the host, once: the n-gram context advances past the chunk (committed). Called where the
// PLE layer's launches (or a graph that holds them) are next: pf_start's host work then overlaps layer 0's device time
// (6-6.5 ms a 4,096-row call: the ids, the table read, the dequant into the pinned pf_ple_).
void Model::pf_ple_rows() {
  PfRun &R = *pf_run_;
  if (!R.ple_rows_due) return;
  R.ple_rows_due = false;
  const int m = R.m;
  const std::vector<int64_t> ids = pf_ple_ids(true);
  std::vector<uint8_t> codes(ids.size() * ple_tab_->row_bytes());
  // the rows the previous call's hint read ahead (prefill_ahead), when they are this call's; else read now
  static const bool log = util::env_flag("XEN_PF_LOG");
  const auto t0 = std::chrono::steady_clock::now();
  const bool ahead = ple_tab_->take_ahead(ids.data(), m, codes.data());
  const size_t read = ahead ? 0 : ple_tab_->read(ids.data(), m, codes.data());
  if (log) {
    const auto st = ple_tab_->ahead_stats();
    std::fprintf(stderr, "pf-ple %d rows: %s %.1f ms (%zu of %zu distinct rows read now; ahead taken %llu missed %llu dropped %llu, waited %.0f ms in all)\n", m,
                 ahead ? "read ahead" : "read", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), read, ids.size(),
                 static_cast<unsigned long long>(st.taken), static_cast<unsigned long long>(st.missed), static_cast<unsigned long long>(st.dropped), st.wait_ms);
  }
  ple_tab_->dequant(codes.data(), m, pf_ple_);
}

void Model::prefill_ahead(int slot, const int32_t *cur, int n_cur, const int32_t *ahead, int n_ahead) {
  if (!ple_tab_ || !opt_.ple_read_ahead || slot < 0 || slot >= slots() || n_cur < 0 || n_ahead < 1) return;
  // the n-gram context after this call's tokens, as pf_ple_rows will have advanced it
  kernels::PleContext ctx = seqs_[static_cast<size_t>(slot)].ple_ctx;
  const kernels::PleLayout &L = ple_tab_->layout();
  for (int r = 0; r < n_cur; ++r) ctx.push(L, ple_token(cur[r]));
  const std::vector<int64_t> ids = ple_row_ids(ahead, n_ahead, ctx);
  ple_tab_->read_ahead(ids.data(), n_ahead);
}

int64_t Model::ple_token(int32_t token) const {
  // an image (video) position's PLE n-grams see the image (video) token: <|image_pad|> / <|video_pad|>
  return vis_ && token >= cfg_.vocab ? vis_->pad_token(token) : token;
}

std::vector<int64_t> Model::ple_row_ids(const int32_t *tokens, int n, kernels::PleContext &ctx) const {
  std::vector<int64_t> toks(static_cast<size_t>(n)), ids(static_cast<size_t>(n) * ple_tab_->heads());
  for (int r = 0; r < n; ++r) toks[static_cast<size_t>(r)] = ple_token(tokens[r]);
  ple_tab_->ids(toks.data(), n, ctx, ids.data());
  return ids;
}

int Model::pf_lane_count(int m) const {
  // the diagnostics that read a card's whole chunk state mid-call keep every row on every card
  const bool whole_state = pf_trace_ || calib_cap_ || calib_hook_ || pf_eprof();
  if (!pf_owner_cards() || !ms_.shape.tp || whole_state || m < kPfOwnerMinRows) return 0;
  const int lanes = m < kPfTwoLaneRows ? 1 : m < kPfFourLaneRows ? 2 : kPfLanesMax;
  return nc_ == 2 ? std::min(lanes, kPfOwnerLanesTp2) : lanes;
}

bool Model::pf_owner_cards() const {
  // Four cards always. Two cards run the same path with the same bits behind ModelOptions::prefill_owner_rows_tp2: each
  // card mixes, routes and quantises only its own half of the rows (a TP2 card otherwise repeats every mixer row of its
  // peer), the shares replace the split sums' back copies byte for byte, and a lane's sum and shares run on the copy
  // engine while the next lane computes.
  return prefill_owner_rows(opt_, nc_);
}

template <class BufOf>
Model::PfShared Model::pf_shared(BufOf buf_of, size_t row_bytes) {
  PfShared set;
  set.row_bytes = row_bytes;
  for (int c = 0; c < nc_; ++c) set.bufs[c] = buf_of(*cards_[static_cast<size_t>(c)]);
  return set;
}

void Model::pf_lane_share(int lane, std::span<const PfShared> sets, std::span<const sycl::event> written, int tail) {
  PfRun::Lane &ln = pf_run_->lanes[static_cast<size_t>(lane)];
  std::vector<PfShared> at_lane(sets.begin(), sets.end());  // the lane's rows of each buffer
  std::vector<k::SplitShare> shares;
  for (PfShared &set : at_lane) {
    for (int c = 0; c < nc_; ++c) set.bufs[c] = static_cast<std::byte *>(set.bufs[c]) + static_cast<size_t>(ln.r0) * set.row_bytes;
    shares.push_back({set.bufs, set.row_bytes});
  }
  ln.share_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    const sycl::event *after = written.empty() ? nullptr : &written[static_cast<size_t>(c)];
    k::pair_split_share(fab_.compute(c), &*K.pf.side, c, ln.m, shares, K.pf.lane[lane], ln.share_seq, after, tail);
  }
}

void Model::pf_lane_wait(int lane, PfReader reader) {
  PfRun &R = *pf_run_;
  const PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfClockWord && R.stamp_n[nc_ - 1] + 4 <= kPfClockWord;
  PfRun::SplitSpan span;
  span.kind = kPfSpanShared;
  span.reader = reader;
  span.lane = lane;
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit sp = cards_[static_cast<size_t>(c)]->pf.lane[lane];
    if (spans) {
      span.at[c] = R.stamp_n[c];
      sp.wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
    k::pair_split_wait(fab_.compute(c), sp, ln.share_seq);
  }
  if (spans) R.split_span.push_back(span);
}

bool Model::pf_lane_sum(int lane, k::QuadOwnerSum *into) {
  PfRun &R = *pf_run_;
  PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  if (ln.pend_kind < 0) return false;
  const bool moe = ln.pend_kind == 2;
  const size_t at = static_cast<size_t>(ln.r0) * cfg_.hidden;
  sycl::queue *q[kMaxCards], *side[kMaxCards];
  const float *part[kMaxCards];
  bf16 *out[kMaxCards];
  k::PairSplit sp[kMaxCards];
  k::PairSplitAdd add[kMaxCards];
  const bool spans = pf_sprof() && R.stamp_n[0] + 4 <= kPfClockWord && R.stamp_n[nc_ - 1] + 4 <= kPfClockWord;
  PfRun::SplitSpan span;
  span.kind = ln.pend_kind;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    q[c] = &fab_.compute(c);
    side[c] = &*K.pf.side;
    part[c] = (moe ? K.pf.moe.part : ln.pend_kind == 1 ? K.pf.qsa.partial : K.pf.gdn.partial) + at;
    out[c] = (moe ? K.pf.ym : K.pf.ya) + at;
    sp[c] = K.pf.lane[lane];
    if (moe) {  // the MoE sums stay fp32; its shared expert's term joins the sum
      sp[c].bf16 = false;
      add[c] = k::PairSplitAdd{K.pf.moe.sy + at, K.pf.moe.sg + ln.r0};
    }
    if (spans) {
      span.at[c] = R.stamp_n[c];
      sp[c].wait_span = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
  }
  if (spans) R.split_span.push_back(span);
  if (into) {
    for (int c = 0; c < nc_; ++c) into[c] = k::pair_split_owner_sum(ln.m, cfg_.hidden, part[c], out[c], sp[c], ln.pend_seq, moe ? &add[c] : nullptr);
  } else {
    k::pair_split_finish(q, side, ln.m, cfg_.hidden, part, out, sp, ln.pend_seq, moe ? add : nullptr, k::SplitRows::owner);
  }
  ln.pend_kind = -1;
  return true;
}

void Model::pf_lane_mixers(int layer, PfMixer which) {
  PfRun &R = *pf_run_;
  const int H = cfg_.hidden, W = hs_.shape.width();
  const bool attention = which == PfMixer::attention;
  // the block the mixer combines: the previous module's sum (none before the first layer; the PLE block combined its own)
  const bool has_block = !attention || (layer > 0 && layer != ps_.layer);
  const int feature = attention && dflash_ ? df_feat_at_[static_cast<size_t>(layer)] : -1;  // a drafter feature
  auto weights_of = [&](int c) -> const k::HcWeights & { return attention ? hs_.attn[c][layer] : hs_.mlp[c][layer]; };
  // The block's pending sum (the previous module's: the MoE's into ym, GDN / QSA's into ya) made by the mixer's first
  // launch, which waits for the other cards' partials itself: two launches less a lane, the same bits. The consumer's
  // sum (QuadOwnerSum) is the four-card owner sum; two cards finish the lane's sum before the mixer.
  const bool sum_in_mixer = has_block && nc_ == k::kWireCardsMax && k::hc_sum_norm_supported(hs_.shape);
  for (int j = 0; j < static_cast<int>(R.lanes.size()); ++j) {
    const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    k::QuadOwnerSum block_sum[kMaxCards];
    const bool sum_taken = pf_lane_sum(j, sum_in_mixer ? block_sum : nullptr) && sum_in_mixer;
    sycl::event written[kMaxCards];  // per card: its last kernel that writes the rows shared below
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const RowRange own = lane_own_rows(K.pf.lane[j], c, ln.r0, ln.m);
      const k::HcState &st = R.cs[static_cast<size_t>(c)];
      const bf16 *block = has_block ? (attention ? K.pf.ym : K.pf.ya) : nullptr;
      // a mixer whose first launch makes the block's four-card sum runs the lane's own rows as one part (the sum is one launch)
      bf16 *out = attention ? K.pf.xa : K.pf.xm;
      written[c] = sum_taken ? k::hc_mixer_rows_part(fab_.compute(c), hs_.shape, own.lo, own.hi, st, block, weights_of(c), K.pf.hc, out, &block_sum[c]).up
                             : k::hc_mixer_rows_passes(fab_.compute(c), hs_.shape, own.lo, own.hi, st, block, weights_of(c), K.pf.hc, out).up;
      // a streams'-mean feature: the card's own rows of the whole mean into pf.ya (free until this layer's GDN / QSA
      // sum), shared below; pf_lane_attention then takes each card's columns of it
      if (feature >= 0 && !df_feature_xa())
        written[c] = k::df_mean_cols(fab_.compute(c), own.rows(), st.residual() + static_cast<size_t>(own.lo) * W, hs_.shape.streams, H, 0,
                                     K.pf.ya + static_cast<size_t>(own.lo) * H, H, 0, H);
    }
    if (!attention && R.moe_routed) {
      for (int c = 0; c < nc_; ++c) {
        const RowRange own = lane_own_rows(cards_[static_cast<size_t>(c)]->pf.lane[j], c, ln.r0, ln.m);
        written[c] = pf_moe_route_own(c, own.lo, own.hi, layer);
      }
      const std::array<PfShared, 4> sets = pf_moe_route_sets();
      pf_lane_share(j, sets, std::span<const sycl::event>(written, static_cast<size_t>(nc_)));
      continue;
    }
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
    std::vector<PfShared> sets;
    if (attention && R.gdn_owner && !cfg_.full_attention[layer]) {  // a GDN layer: its input by owner
      for (int c = 0; c < nc_; ++c) {
        const RowRange own = lane_own_rows(cards_[static_cast<size_t>(c)]->pf.lane[j], c, ln.r0, ln.m);
        if (own.rows() > 0) written[c] = pf_gdn_owner_inputs(c, own.lo, own.hi, layer);
      }
      const std::array<PfShared, 3> gx = pf_gdn_owner_sets();
      sets.assign(gx.begin(), gx.end());
    } else {
      sets.push_back(attention ? pf_shared([](Card &K) { return K.pf.xa; }, row_bytes) : pf_shared([](Card &K) { return K.pf.xm; }, row_bytes));
    }
    if (feature >= 0 && !df_feature_xa()) sets.push_back(pf_shared([](Card &K) { return K.pf.ya; }, row_bytes));
    // an attention-input feature: a GDN layer by owner shares only its int8 rows; the feature needs every row's xa
    if (feature >= 0 && df_feature_xa() && attention && R.gdn_owner && !cfg_.full_attention[layer])
      sets.push_back(pf_shared([](Card &K) { return K.pf.xa; }, row_bytes));
    pf_lane_share(j, sets, std::span<const sycl::event>(written, static_cast<size_t>(nc_)));
  }
  for (int c = 0; c < nc_; ++c) k::hc_mixer_rows_flip(R.cs[static_cast<size_t>(c)], weights_of(c));
}

// The MoE's routing and int8 input of the card's own rows (the rows' places in the chunk-sized scratch: pf_lanes_moe
// reads them there). Returns the last launch's event (what pf_lane_share copies after).
sycl::event Model::pf_moe_route_own(int c, int lo, int hi, int layer) {
  Card &K = *cards_[static_cast<size_t>(c)];
  const k::MoeEvents e = k::moe_rows_route(fab_.compute(c), ms_.shape_of(c), lo, hi, K.pf.xm, ms_.w[c][layer], K.pf.moe, true);
  return e.route;
}

// The GDN layers' input by owner: card c's own rows [lo, hi) of the attention mixer's output (pf.xa), quantised per row
// as the qkvz GEMM's W8A8 would (pf_a8_quantize) and dotted with every card's a | b (gdn_rows_ab over the stacked
// weights, card s's heads at columns s ab_n of a row), at the rows' places in the chunk. A row's bits depend neither on
// the card that makes them nor on the rows beside it, so each card's gdn_rows reads the bits it would have made.
// Returns the last launch's event.
sycl::event Model::pf_gdn_owner_inputs(int c, int lo, int hi, int layer) {
  Card &K = *cards_[static_cast<size_t>(c)];
  auto &q = fab_.compute(c);
  const int H = cfg_.hidden, rows = hi - lo, abn = gs_.shape_of(0).ab_n();
  const size_t r = static_cast<size_t>(lo);
  const bf16 *x = K.pf.xa + r * H;
  k::PfA8 a8{K.pf.gx_q + r * H, K.pf.gx_s + r, true};
  k::pf_a8_quantize(q, rows, x, H, H, a8);
  // every card's heads in one launch: the stacked weights as one card's of all heads (a = the stack, b = its second
  // half: row j of either at j x hidden); a dot's bits do not depend on its neighbours
  k::GdnShape all = gs_.shape;
  all.cards = 1, all.card = 0;
  k::GdnWeights w;
  w.a = K.pf.gx_w[static_cast<size_t>(layer)];
  w.b = w.a + static_cast<size_t>(all.vh()) * H;
  return k::gdn_rows_ab(q, all, rows, x, w, K.pf.gx_ab + r * nc_ * abn, nc_ * abn);
}

// What a row's owner shares of a GDN layer's input instead of its bf16 row: the int8 row and its scale, every card's
// a | b dots.
std::array<Model::PfShared, 3> Model::pf_gdn_owner_sets() {
  const size_t H = static_cast<size_t>(cfg_.hidden), abn = static_cast<size_t>(gs_.shape_of(0).ab_n());
  return {pf_shared([](Card &C) { return C.pf.gx_q; }, H), pf_shared([](Card &C) { return C.pf.gx_s; }, sizeof(float)),
          pf_shared([](Card &C) { return C.pf.gx_ab; }, static_cast<size_t>(nc_) * abn * sizeof(float))};
}

// What a row's owner shares of the MoE input instead of its bf16 row: the int8 row and its group scales, the top-k ids
// and weights (the shared expert's gate stays with the owner, which alone adds the shared term).
std::array<Model::PfShared, 4> Model::pf_moe_route_sets() {
  const int H = cfg_.hidden, K = cfg_.topk;
  return {pf_shared([](Card &C) { return C.pf.moe.xq; }, static_cast<size_t>(H)),
          pf_shared([](Card &C) { return C.pf.moe.xs; }, static_cast<size_t>(H / k::kMoeXGroup) * sizeof(float)),
          pf_shared([](Card &C) { return C.pf.moe.ids; }, static_cast<size_t>(K) * sizeof(int32_t)),
          pf_shared([](Card &C) { return C.pf.moe.topw; }, static_cast<size_t>(K) * sizeof(float))};
}

void Model::pf_lane_attention(int lane, int layer) {
  PfRun &R = *pf_run_;
  PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane)];
  const int H = cfg_.hidden;
  const size_t at = static_cast<size_t>(ln.r0) * H, slot = static_cast<size_t>(R.slot);
  pf_lane_wait(lane, cfg_.full_attention[layer] ? PfReader::qsa : PfReader::gdn);
  if (dflash_ && df_feat_at_[static_cast<size_t>(layer)] >= 0)  // each card's columns of every row's feature
    for (int c = 0; c < nc_; ++c) {
      const Card &K = *cards_[static_cast<size_t>(c)];
      const bf16 *rows = df_feature_xa() ? K.pf.xa : K.pf.ya;  // attention input, or the mean pf_lane_mixers shared
      dflash_->capture(c, fab_.compute(c), df_feat_at_[static_cast<size_t>(layer)], rows + at, ln.m,
                       dflash_->prefill_features(c) + static_cast<size_t>(ln.r0) * dflash_->feat_cols());
    }
  ln.pend_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
  ln.pend_kind = cfg_.full_attention[layer] ? 1 : 0;
  // The QSA indexer by owner rows: each card scores and selects its own rows of the lane and shares their selection
  // (sel, sel_n), instead of every card selecting every row (the same bits: a row's top-512 depends only on its own
  // scores). Only where a select runs: the lane's last row past 512 complete blocks. (The lanes are the rows-by-owner
  // path: four cards, or two with ModelOptions::prefill_owner_rows_tp2.)
  const bool sel_owner = cfg_.full_attention[layer] && nc_ > 1 && (R.pos0 + ln.r0 + ln.m) / k::kQsaCompress > k::kQsaTopBlocks;
  const uint32_t sel_seq = sel_owner ? (pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_)) : 0;
  uint64_t *sel_span[kMaxCards] = {};  // the selection wait's stamp words
  if (sel_owner && pf_sprof() && R.stamp_n[0] + 4 <= kPfClockWord && R.stamp_n[nc_ - 1] + 4 <= kPfClockWord) {
    PfRun::SplitSpan span;
    span.kind = kPfSpanShared;
    span.reader = PfReader::qsa_select;
    span.lane = lane;
    for (int c = 0; c < nc_; ++c) {
      span.at[c] = R.stamp_n[c];
      sel_span[c] = pf_stamps_[c] + R.stamp_n[c];
      R.stamp_n[c] += 4;
    }
    R.split_span.push_back(span);
  }
  k::PairSplitSend send[kMaxCards];
  k::PairRowsWire pws[kMaxCards];
  k::QsaRowsScratch qscs[kMaxCards];
  std::function<void(const sycl::event *)> between[kMaxCards];  // (sel_owner) card c's share of its selection
  auto qsa_call = [&](int c, k::QsaRowsPart part) {
    Card &K = *cards_[static_cast<size_t>(c)];
    const int32_t *words = K.pf.lane_words + static_cast<size_t>(ln.w0) * k::kSegRec;  // the lane's first slice record
    qscs[c].call_part = part;
    k::qsa_rows(fab_.compute(c), qs_.shape_of(c), ln.m, K.pf.xa + at, qs_.w[c][layer], K.qc[static_cast<size_t>(layer)], K.rope, words, k::kSegRec,
                R.pos0 + ln.r0, K.qsc, qscs[c], wire_of(pws[c]), pf_pair_parity_, K.pf.ya + at);
  };
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::PairRowsWire &pw = pws[c];
    pw = K.pf.pw;
    pw.split = true;
    send[c] = {&*K.pf.side, &K.pf.lane[lane], ln.pend_seq};
    pw.send = &send[c];
    if (!cfg_.full_attention[layer]) {
      const int32_t *words = K.pf.lane_words + static_cast<size_t>(ln.w0) * k::kSegRec;  // the lane's first slice record
      // GDN over the lane: replays the previous step's pending rows (the call's first lane only), commits through its last row
      const k::GdnState &g = K.gst[static_cast<size_t>(layer)];
      k::GdnRowsState rs;
      rs.S = g.S + slot * g.slot_S;
      rs.win_in = g.win[ln.gp0 ^ 1] + slot * g.slot_win;
      rs.win_out = g.win[ln.gp0] + slot * g.slot_win;  // what the slot's next parity (gp0 ^ 1) reads
      rs.log_y = g.y[ln.gp0 ^ 1] + slot * g.slot_y;
      rs.log_ab = g.ab[ln.gp0 ^ 1] + slot * g.slot_ab;
      rs.accept = words + k::kSegAccept;
      rs.pos = opt_.gdn_scan ? static_cast<int>(R.pos0 + ln.r0) : -1;
      k::GdnRowsScratch sc = K.pf.gdn;
      sc.partial += at;  // the lane's own rows of the partial: its sum runs after the other lanes' modules
      sc.trace = stage_trace(fab_, c, R.gdn_trace);
      if (R.gdn_owner) {  // the lane's rows as their owners made them (pf_gdn_owner_inputs): x is not read
        const int abn = gs_.shape_of(c).ab_n();
        sc.x8 = k::PfA8{K.pf.gx_q + at, K.pf.gx_s + ln.r0, true, true};
        sc.ab_in = K.pf.gx_ab + (static_cast<size_t>(ln.r0) * nc_ + static_cast<size_t>(c)) * abn;
        sc.ab_ld = nc_ * abn;
      }
      const int64_t snap_row = capt_.pos - R.pos0 - ln.r0;  // the armed snapshot's position as a row of the lane
      const bool snap = capt_.pos >= 0 && snap_row > 0 && snap_row <= ln.m;
      char *cap = snap ? capt_layer(c, layer) : nullptr, *cap_win = snap ? cap + g.slot_S * sizeof(float) : nullptr;
      if (snap && snap_row < ln.m) {
        rs.snap_pos = static_cast<int>(capt_.pos);
        rs.snap_S = reinterpret_cast<float *>(cap);
        rs.snap_win = reinterpret_cast<bf16 *>(cap_win);
      }
      k::gdn_rows(fab_.compute(c), gs_.shape_of(c), ln.m, K.pf.xa + at, gs_.w[c][layer], rs, sc, wire_of(pw), pf_pair_parity_, K.pf.ya + at);
      if (snap && snap_row == ln.m) {  // the lane ends there: its final state
        k::copy_by_kernel(fab_.compute(c), cap, rs.S, g.slot_S * sizeof(float));
        k::copy_by_kernel(fab_.compute(c), cap_win, rs.win_out, g.slot_win * 2);
      }
    } else {
      k::QsaRowsScratch &sc = qscs[c];
      sc = K.pf.qsa;
      if (R.mr_rows) sc.rope_rows = K.pf.mrope_rows + static_cast<size_t>(kMrLead + ln.r0) * k::kQsaRopeRow;  // the lane's rows
      sc.partial += at;
      sc.trace = stage_trace(fab_, c, R.qsa_trace);
      sc.v_sum = v_calib_sum(c, layer);
      if (sc.pair.inbox) {  // the KV split by tokens: the lane's rows of the call's merge states and mailbox
        const size_t pw0 = static_cast<size_t>(ln.r0) * qs_.shape.hq() * k::kQsaPairWords;
        sc.pend += pw0;
        sc.pair.inbox += pw0;
        sc.pair.peer_inbox += pw0;  // (rows_max stays the parities' stride; the lane's rows end inside it)
        sc.pair_parity = pf_kv_parity_;
      }
      if (sel_owner) {
        // the lane's rows of sel / sel_n (a peer's share lands there while this card may still read the lane before)
        const size_t sel_at = static_cast<size_t>(ln.r0);
        sc.sel += sel_at * k::kQsaTopBlocks;
        sc.sel_n += sel_at;
        const RowRange own = lane_own_rows(K.pf.lane[lane], c, 0, ln.m);
        sc.sel_lo = own.lo / k::kQsaRows * k::kQsaRows;
        sc.sel_hi = std::min(ln.m, (own.hi + k::kQsaRows - 1) / k::kQsaRows * k::kQsaRows);
        between[c] = [this, c, lane, sel_at, sel_seq, m = ln.m](const sycl::event *after) {
          Card &Kc = *cards_[static_cast<size_t>(c)];
          const PfShared sets[] = {pf_shared([&](Card &X) { return X.pf.qsa.sel + sel_at * k::kQsaTopBlocks; }, k::kQsaTopBlocks * sizeof(int32_t)),
                                   pf_shared([&](Card &X) { return X.pf.qsa.sel_n + sel_at; }, sizeof(int32_t))};
          const k::SplitShare shares[] = {{sets[0].bufs, sets[0].row_bytes}, {sets[1].bufs, sets[1].row_bytes}};
          k::pair_split_share(fab_.compute(c), &*Kc.pf.side, c, m, shares, Kc.pf.sel[lane], sel_seq, after);
        };
        sc.between = &between[c];
      }
    }
  }
  if (cfg_.full_attention[layer]) {
    // With the owner selection, every card's share is queued before any card's wait for the others' rows
    // (qsa_rows_call_order: select on every card, then wait + rest on every card).
    k::QsaRowsCall calls[2 * kMaxCards];
    const int n_calls = k::qsa_rows_call_order(nc_, sel_owner, calls);
    for (int i = 0; i < n_calls; ++i) {
      const int c = calls[i].card;
      if (calls[i].part == k::QsaRowsPart::rest) {
        k::PairSplit selected = cards_[static_cast<size_t>(c)]->pf.sel[lane];
        if (sel_span[c]) selected.wait_span = sel_span[c];
        k::pair_split_wait(fab_.compute(c), selected, sel_seq);
      }
      qsa_call(c, calls[i].part);
    }
  }
  pf_pair_parity_ ^= 1;
  if (cfg_.full_attention[layer]) pf_kv_parity_ ^= 1;
}

void Model::pf_lanes_moe(int lane0, int count, int layer) {
  PfRun &R = *pf_run_;
  const int per = ms_.shape.per_card(), r0 = R.lanes[static_cast<size_t>(lane0)].r0;
  const size_t at = static_cast<size_t>(r0) * cfg_.hidden;
  int m = 0;
  for (int j = lane0; j < lane0 + count; ++j) {
    PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    pf_lane_wait(j, PfReader::moe);
    ln.pend_seq = pf_split_seq_ = k::pair_split_next_seq(pf_split_seq_);
    ln.pend_kind = 2;
    m += ln.m;
  }
  k::PairSplitSend send[kMaxCards][kPfLanesMax];
  k::PairSplit fp32_split[kMaxCards][kPfLanesMax];
  k::MoeSplitPart parts[kMaxCards][kPfLanesMax];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::MoeWeights w = ms_.w[c][layer];
    w.blobs = K.tab + static_cast<size_t>(layer) * per;
    if (K.cold) w.cold = K.cold + static_cast<size_t>(layer) * per;  // cold-expert staging
    k::MoeRowsWire mw = K.pf.mw;
    mw.split = true;
    mw.shared_own_rows = true;  // a lane's sum adds the shared term on its own rows only
    for (int i = 0; i < count; ++i) {
      const PfRun::Lane &ln = R.lanes[static_cast<size_t>(lane0 + i)];
      fp32_split[c][i] = K.pf.lane[lane0 + i];
      fp32_split[c][i].bf16 = false;  // fp32 MoE sums
      send[c][i] = {&*K.pf.side, &fp32_split[c][i], ln.pend_seq};
      parts[c][i] = {ln.r0 - r0, ln.m, &send[c][i]};
    }
    mw.parts = std::span<const k::MoeSplitPart>(parts[c], static_cast<size_t>(count));
    mw.routed = R.moe_routed;
    // Per-row buffers at the rows' places in the chunk: what the lanes' sums read later (the partial, the shared term)
    // and what the rows' owners routed and shared before the call (pf_lane_mixers).
    k::MoeRowsScratch sc = K.pf.moe;
    const size_t rows = static_cast<size_t>(r0);
    sc.part += at;
    sc.sy += at;
    sc.sg += rows;
    sc.logits += rows * ms_.w[c][layer].router.n;
    sc.ids += rows * cfg_.topk;
    sc.topw += rows * cfg_.topk;
    sc.xq += at;
    sc.xs += rows * (cfg_.hidden / k::kMoeXGroup);
    k::moe_rows(fab_.compute(c), ms_.shape_of(c), m, K.pf.xm + at, w, sc, wire_of(mw), pf_moe_parity_, K.pf.ym + at, opt_.prefill_moe_a8);
  }
  pf_moe_parity_ ^= 1;
}

// Each owner range (>= kPfOwnerMinRows / kMaxCards rows: a quarter of a lane on four cards, and no less on a pair of
// any weights) holds a neighbour's conv window and, the last one, the ring's rows.
static_assert(k::kPleRing >= k::kPleDil * (k::kPleTaps - 1) && k::kPleRing * kMaxCards <= kPfOwnerMinRows && rt::kPairRowsLeastPart <= kMaxCards,
              "PLE tail rows by owner");

void Model::pf_owner_ple(int layer) {
  PfRun &R = *pf_run_;
  // Each row on its owner, as the mixers: the pending combine and the block's kv GEMM and gate on the card's own rows
  // (the rows' residual streams live there), then each owner's last rows of conv inputs to every card (a row's conv
  // reads the 9 inputs before it, and the ring takes the chunk's last kPleRing), then the conv on the own rows. The same
  // bits as the block on every row: each row's arithmetic is its own (the kv GEMM's rows do not depend on the call).
  const int lanes = static_cast<int>(R.lanes.size());
  if (layer > 0)
    for (int j = 0; j < lanes; ++j) pf_lane_sum(j);
  pf_ple_rows();
  const bf16 *emb = reinterpret_cast<const bf16 *>(pf_ple_);
  const int C = ps_.shape.width();
  for (int j = 0; j < lanes; ++j) {
    const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
    sycl::event gated[kMaxCards];
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      const RowRange own = lane_own_rows(K.pf.lane[j], c, ln.r0, ln.m);
      k::HcState st = R.cs[static_cast<size_t>(c)];  // each lane's rows from the same buffers (the flip after every lane)
      if (layer > 0) k::hc_combine_at(q, hs_.shape, k::RowRange{own.lo, own.hi}, st, K.pf.ym);
      gated[c] = k::ple_rows_gate(q, ps_.shape, own.lo, own.hi, emb, ps_.w[c], K.pf.ple, st.residual()).gate;
    }
    const PfShared x = pf_shared([](Card &K) { return K.pf.ple.x; }, static_cast<size_t>(C) * sizeof(bf16));
    pf_lane_share(j, std::span<const PfShared>(&x, 1), std::span<const sycl::event>(gated, static_cast<size_t>(nc_)), k::kPleRing);
  }
  if (layer > 0)
    for (int c = 0; c < nc_; ++c) R.cs[static_cast<size_t>(c)].cur ^= 1;
  for (int j = 0; j < lanes; ++j) pf_lane_wait(j, PfReader::ple);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    k::PleState ps = K.ple_st;
    ps.ring += static_cast<size_t>(R.slot) * ps.slot_elems;
    for (int j = 0; j < lanes; ++j) {
      const PfRun::Lane &ln = R.lanes[static_cast<size_t>(j)];
      const RowRange own = lane_own_rows(K.pf.lane[j], c, ln.r0, ln.m);
      k::ple_rows_conv(q, ps_.shape, own.lo, own.hi, R.m, R.pos0, ps_.w[c], ps, K.pf.ple, R.cs[static_cast<size_t>(c)].residual(), j == lanes - 1);
      if (capt_.pos < 0) continue;
      // the armed snapshot's ring: the kPleRing rows before its position (a multiple of kPleRing: in the ring's order)
      const int snap_lo = static_cast<int>(capt_.pos - R.pos0) - k::kPleRing, lo = std::max(own.lo, snap_lo), hi = std::min(own.hi, snap_lo + k::kPleRing);
      if (lo < hi)
        capt_.ple_ev.push_back(q.memcpy(capt_.ple_host + static_cast<size_t>(lo - snap_lo) * C * 2, K.pf.ple.x + static_cast<size_t>(lo) * C,
                                        static_cast<size_t>(hi - lo) * C * 2));
    }
  }
  pf_mark(1);
}

// Whether the call's end reads the final state of every row: a logprob record per row, a head per slice, the MTP pass.
bool Model::pf_reads_every_row() const { return pf_lp_ != nullptr || pf_run_->on_rows || (mtp_ && mtp_pf_ != MtpPrefill::off); }

// Every card gets the chunk's final state: the lanes' pending sums, then the owners' rows of the residual streams, the
// injection logits and that sum to the other cards. The head of a call whose other rows nobody reads takes the last
// slice only: each owner's last kDecodeRows rows of the lanes that reach into the slice hold all of it, however the
// lanes and the owners cut it.
void Model::pf_owner_state() {
  PfRun &R = *pf_run_;
  const k::HcState &st = R.cs[0];  // the cards' indices and strides agree (each mixer flips every card alike)
  const int cur = st.cur, lcur = st.lcur;
  const PfShared sets[] = {
      pf_shared([&](Card &K) { return K.pf.res[cur]; }, static_cast<size_t>(hs_.shape.width()) * sizeof(bf16)),
      pf_shared([&](Card &K) { return K.pf.lora[lcur]; }, static_cast<size_t>(st.lora_ld) * sizeof(float)),
      pf_shared([](Card &K) { return K.pf.ym; }, static_cast<size_t>(cfg_.hidden) * sizeof(bf16)),  // the last layer's pending sum
  };
  const int lanes = static_cast<int>(R.lanes.size());
  const int first = R.last_slice_only ? k::kDecodeRows * (R.slices - 1) : 0, tail = R.last_slice_only ? k::kDecodeRows : 0;
  auto read = [&](int j) { return R.lanes[static_cast<size_t>(j)].r0 + R.lanes[static_cast<size_t>(j)].m > first; };
  for (int j = 0; j < lanes; ++j) {
    pf_lane_sum(j);
    if (read(j)) pf_lane_share(j, sets, {}, tail);
  }
  for (int j = 0; j < lanes; ++j)
    if (read(j)) pf_lane_wait(j, PfReader::state);
}

void Model::pf_layers_owner(int count) {
  PfRun &R = *pf_run_;
  const int L = cfg_.layers, lanes = static_cast<int>(R.lanes.size());
  const int l_end = std::min(L, R.l + count);
  for (; R.l < l_end; ++R.l) {
    const int l = R.l;
    if (l == ps_.layer) pf_owner_ple(l);
    pf_lane_mixers(l, PfMixer::attention);
    pf_mark(0);
    for (int j = 0; j < lanes; ++j) pf_lane_attention(j, l);
    pf_mark(cfg_.full_attention[l] ? 2 : 5);
    pf_lane_mixers(l, PfMixer::mlp);
    pf_mark(0);
    for (int j = 0; j < lanes; j += R.moe_lanes) pf_lanes_moe(j, std::min(R.moe_lanes, lanes - j), l);
    pf_mark(3);
  }
  if (R.l == L) {
    pf_owner_state();
    if (pf_sprof()) R.sub_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - R.t_sub0).count();
  }
}

// The layer-ahead fetch: the cards' blob tables and cold flags as they stand (the compute queue drained: the lending's
// and the exchange's updates are in, and no MoE of an earlier call still reads a buffer), then per layer the cold
// experts the ranking routes most get a buffer slot, as many as the call's compute hides the copies of (the link moves
// ~kPfFetchPer4K blobs per layer while a 4,096-row call computes a layer; more would stall the call).
void Model::pf_fetch_lists(int m) {
  const int L = cfg_.layers, per = ms_.shape.per_card();
  const size_t n = static_cast<size_t>(L) * per;
  // one card: every blob the buffers hold (a layer computes long enough for them; nothing else uses the copy engine)
  const int cap = nc_ == 1 ? pf_fetch_cap_ : std::min<int>(pf_fetch_cap_, static_cast<int>(static_cast<int64_t>(kPfFetchPer4K) * m / 4096));
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab_.compute(c);
    q.memcpy(K.pf.htab, K.tab, n * sizeof(const uint8_t *));
    q.memcpy(K.pf.hflag, K.cold, n);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    const size_t stride = experts_->stride(c);  // a buffer slot holds this card's blob
    for (int l = 0; l < L; ++l) {
      auto &src = K.pf.hsrc[static_cast<size_t>(l)];
      src.clear();
      const size_t e0 = static_cast<size_t>(l) * per;
      const int16_t *order = pf_fetch_order_.data() + e0;
      for (int k = 0; k < per && static_cast<int>(src.size()) < cap; ++k)
        if (const size_t e = e0 + static_cast<size_t>(order[k]); K.pf.hflag[e] == 1) {
          src.push_back(K.pf.htab[e]);
          K.pf.htab[e] = K.pf.fbuf[l % pf_bufs_] + (src.size() - 1) * stride;
          K.pf.hflag[e] = 0;
        }
    }
  }
}

// The bytes per card a gap's copies may take: gap 1 runs beside layer l's mixer and attention (from the previous MoE's
// sum to layer l's attention send), gap 2 beside layer l's MLP mixer and MoE (to the MoE's send). Their lengths at
// 8,192 rows on two cards (ms; measured on a probe timeline), for fewer rows the same (a 4,096-row call is link bound:
// every gap filled), for more in proportion; at the host link's rate per card while both cards fetch.
size_t Model::pf_fetch_gap(int l, int gap) const {
  if (nc_ == 1) return SIZE_MAX / 2;  // one card: no sums wait behind the copies
  constexpr double kGdnGapMs = 14, kQsaGapMs = 38, kMoeGapMs = 10, kGbPerS = 7.0;
  const double ms = gap == 2 ? kMoeGapMs : cfg_.full_attention[l] ? kQsaGapMs : kGdnGapMs;
  return static_cast<size_t>(ms * std::max(1.0, pf_run_->m / 8192.0) * kGbPerS * 1e6);
}

// The fetch's copies on every card's side queue, in the gaps between the two-card sums' copies: the card has one copy
// engine, and a send queued behind a fetch waits for it, so each gap gets as many bytes as it hides (`bytes` per card).
// Layer x's copies go to buffer x % pf_bufs_, whose last reader (layer x - 3's MoE) the queue's earlier copies
// already follow on two and four cards (the sums' sends behind it); one card sends nothing, so the layer's first copy
// waits for that MoE's event (Model::pf_freed_: layer x - 2's with two buffers, the previous call's for a call's first
// layers). The layers through `must` are queued whole (their MoE is next), none past `last`.
void Model::pf_fetch_some(size_t bytes, int must, int last) {
  PfRun &R = *pf_run_;
  const int per = ms_.shape.per_card();
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    const size_t stride = experts_->stride(c);  // the card's own blob bytes per copy and per slot
    auto &q = *K.pf.side;
    size_t left = bytes;
    while (R.fq_l[c] <= last) {
      const int l = R.fq_l[c], b = l % pf_bufs_;
      const auto &src = K.pf.hsrc[static_cast<size_t>(l)];
      size_t &j = R.fq_j[c];
      if (j == 0) {  // the layer's tables (no barrier on the side queue: behind one the compute queue stalls, 2.4x)
        const size_t e0 = static_cast<size_t>(l) * per;
        if (nc_ == 1)  // the buffer's last reader first (an event dependency, not a barrier)
          q.memcpy(K.pf.ftab[b], K.pf.htab + e0, static_cast<size_t>(per) * sizeof(const uint8_t *), pf_freed_[c][b]);
        else
          q.memcpy(K.pf.ftab[b], K.pf.htab + e0, static_cast<size_t>(per) * sizeof(const uint8_t *));
        R.fq_ev[c] = q.memcpy(K.pf.fflag[b], K.pf.hflag + e0, static_cast<size_t>(per));
      }
      const size_t take = l <= must ? src.size() - j : std::min(src.size() - j, left / stride);
      for (size_t i = 0; i < take; ++i) R.fq_ev[c] = q.memcpy(K.pf.fbuf[b] + (j + i) * stride, src[j + i], stride);
      j += take;
      left -= std::min(left, take * stride);
      if (j < src.size()) break;  // the gap is full
      R.fetched[c][b] = R.fq_ev[c];  // the layer's last copy (in order on the side queue)
      if (xs_on_ && c == 0) {  // XEN_EXPERT_STATS: what the layer fetched and what it still reads in host memory
        xs_.pf_fetched += src.size();
        for (int k = 0; k < per; ++k) xs_.pf_cold += K.pf.hflag[static_cast<size_t>(l) * per + k] == 1 ? 1 : 0;
      }
      ++R.fq_l[c];
      j = 0;
    }
  }
}

// A GDN layer of a call for several slots on card c: the qkvz projection over every row (fp32: gdn_rows' readers round
// it as the bf16 store does), the core per segment on its slot's state, the out projection and the card sum over every
// row. pw.send set: the peer's rows go as gdn_rows sends them.
sycl::event Model::pf_gdn_segs(int c, int layer, const k::PairRowsWire &pw) {
  const PfRun &R = *pf_run_;
  auto &q = fab_.compute(c);
  Card &K = *cards_[static_cast<size_t>(c)];
  const k::GdnShape s = gs_.shape_of(c);
  const k::GdnWeights &w = gs_.w[c][layer];
  const k::GdnRowsScratch &sc = K.pf.gdn;
  const int H = cfg_.hidden, ldy = w.qkvz.n;
  if (w.qkvz4.w) k::w4a16_gemm_pf(q, R.m, K.pf.xa, H, w.qkvz4.w, w.qkvz4.scales, sc.yq, ldy, w.qkvz4.n, H);
  else k::pf_dense(q, R.m, w.qkvz, K.pf.xa, H, k::PfOut{sc.yq, nullptr, ldy}, sc.a8.on());
  for (const PfRun::Seg &g : R.segs) {
    const size_t row0 = static_cast<size_t>(g.row0);
    k::GdnRowsState rs;
    rs.rec = K.pf.words + static_cast<size_t>(g.w0) * k::kSegRec;
    rs.bufs = K.gst[static_cast<size_t>(layer)];
    rs.accept = rs.rec + k::kSegAccept;
    rs.pos = opt_.gdn_scan ? static_cast<int>(g.pos0) : -1;
    k::GdnRowsScratch own = sc;  // the segment's rows of the projection and the core's output; the rest in turn
    own.yq += row0 * ldy;
    own.y += row0 * s.val_w();
    own.qkvz_ready = true;
    own.out_later = true;
    k::gdn_rows(q, s, g.m, K.pf.xa + row0 * H, w, rs, own, wire_of(pw), pf_pair_parity_, K.pf.ya + row0 * H);
  }
  return k::gdn_rows_out(q, s, R.m, w, sc, wire_of(pw), pf_pair_parity_, K.pf.ya).send;
}

// A QSA layer of a call for several slots: qsa_rows per segment. split: the partials stay for one pf_split_sum over
// every row; else each segment's card sum runs on the pair wire. The wire parities alternate per segment; pf_layers
// flips them behind the last one, as behind a one-slot call.
void Model::pf_qsa_segs(int layer, bool split) {
  const PfRun &R = *pf_run_;
  for (const PfRun::Seg &g : R.segs) {
    if (g.row0 > 0) {
      pf_pair_parity_ ^= 1;
      pf_kv_parity_ ^= 1;
    }
    const size_t at = static_cast<size_t>(g.row0) * cfg_.hidden;
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      k::PairRowsWire pw = K.pf.pw;
      pw.split = split;
      k::QsaRowsScratch rs = K.pf.qsa;
      rs.partial += at;
      rs.pair_parity = pf_kv_parity_;
      k::qsa_rows(fab_.compute(c), qs_.shape_of(c), g.m, K.pf.xa + at, qs_.w[c][layer], K.qc[static_cast<size_t>(layer)], K.rope,
                  K.pf.words + static_cast<size_t>(g.w0) * k::kSegRec, k::kSegRec, g.pos0, K.qsc, rs, wire_of(pw), pf_pair_parity_, K.pf.ya + at);
    }
  }
}

void Model::pf_layers(int count) {
  PfRun &R = *pf_run_;
  if (!R.lanes.empty()) {
    pf_layers_owner(count);
    return;
  }
  const int L = cfg_.layers, H = cfg_.hidden, W = hs_.shape.width(), per = ms_.shape.per_card();
  const int m = R.m, slices = R.slices;
  auto slice_rows = [&](int s) { return std::min(4, m - 4 * s); };
  const int64_t pos0 = R.pos0;
  auto &cs = R.cs;
  auto rows_at = [&](bf16 *p, int s) { return p + static_cast<size_t>(s) * 4 * H; };
  const bool prof = pf_prof();
  // The chunk's two-card sums (GDN, QSA, MoE) split over the cards from kPfSplitMinRows rows (pair_split_rows: copies
  // instead of mailbox words; the same bits). The producers (GDN / QSA out projection, MoE combine) finish the peer's
  // rows first and send them on the card's side queue, so the copy runs beside their own rows (and the shared expert);
  // pf_split_sum finishes. TP1 has no two-card sum (no split, no sends); TP4 splits as TP2 (each card owns a quarter of
  // the rows; the thresholds are TP2's).
  const bool split = nc_ > 1 && m >= kPfSplitMinRows, send_ok = nc_ > 1 && m >= k::kPairSplitSendMinRows;
  const int l_end = std::min(L, R.l + count);
  // the layer-ahead fetch: nothing is fetched across the parts of a split call (the lending may change between them),
  // so a part starts with its first layer's fetch
  if (R.fetch) {
    pf_fetch_lists(m);
    for (int c = 0; c < nc_; ++c) R.fq_l[c] = R.l, R.fq_j[c] = 0;
    pf_fetch_some(pf_fetch_gap(R.l, 1), R.l, std::min(l_end - 1, R.l + pf_bufs_ - 1));
  }
  for (; R.l < l_end; ++R.l) {
    const int l = R.l;
    const int fetch_last = std::min(l_end - 1, l + pf_bufs_ - 1);  // the fetch runs up to pf_bufs_ - 1 layers ahead
    // attention mixer over the chunk (PLE first on its layer: the pending combine, then the block per slice)
    if (l == ps_.layer) pf_ple_rows();
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      k::HcState &st = cs[static_cast<size_t>(c)];
      const bf16 *blk = l > 0 ? K.pf.ym : nullptr;
      if (l == ps_.layer) {
        if (c == 0) pf_split_wait();  // the combine and PLE's conv read every row
        if (blk) {
          k::hc_combine(q, hs_.shape, m, st, blk);
          blk = nullptr;
        }
        if (steer_ && steer_->routes_at(l)) steer_->submit_route_row(q, st.residual(), m - 1);
        // the position and the slot's ring from slice 0's record (a recorded call replays at any position, any slot)
        const bf16 *emb = reinterpret_cast<const bf16 *>(pf_ple_);
        if (R.segs.size() == 1) {
          k::ple_rows(q, ps_.shape, m, pos0, emb, ps_.w[c], K.ple_st, K.pf.ple, st.residual(), K.pf.words);
        } else {  // the same launches: the gate over every row, then each segment's conv on its own ring
          k::ple_rows_gate(q, ps_.shape, 0, m, emb, ps_.w[c], K.pf.ple, st.residual());
          for (const PfRun::Seg &g : R.segs) {
            const size_t at = static_cast<size_t>(g.row0) * ps_.shape.width();
            k::PleRowsScratch sc = K.pf.ple;
            sc.x += at;
            sc.gated += at;
            k::ple_rows_conv(q, ps_.shape, 0, g.m, g.m, g.pos0, ps_.w[c], K.ple_st, sc, st.residual() + at, true,
                             K.pf.words + static_cast<size_t>(g.w0) * k::kSegRec);
          }
        }
      }
    }
    if (l == ps_.layer) pf_mark(1);
    if (pf_trace_) {
      const std::string L_ = "L" + std::to_string(l) + ".";
      if (l == ps_.layer) pf_tr(L_ + "ple.res", cs[0].residual(), W);
      if (l > 0 && l != ps_.layer) pf_tr(L_ + "ym_in", cards_[0]->pf.ym, H);
    }
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const bf16 *blk = l > 0 && l != ps_.layer ? K.pf.ym : nullptr;
      pf_mix_rows(c, blk, hs_.attn[c][l], K.pf.xa);
      if (steer_ && l != ps_.layer && steer_->routes_at(l))  // the last row's streams after the router layer, for its route
        steer_->submit_route_row(fab_.compute(c), cs[static_cast<size_t>(c)].residual(), m - 1);
      if (dflash_ && df_feat_at_[static_cast<size_t>(l)] >= 0) {  // a drafter feature of every chunk row
        const int feature = df_feat_at_[static_cast<size_t>(l)];
        if (df_feature_xa())
          dflash_->capture(c, fab_.compute(c), feature, K.pf.xa, m, dflash_->prefill_features(c));
        else
          dflash_->capture_mean(c, fab_.compute(c), feature, cs[static_cast<size_t>(c)].residual(), hs_.shape.streams, m, dflash_->prefill_features(c));
      }
    }
    pf_mark(0);
    if (pf_trace_) {
      pf_tr("L" + std::to_string(l) + ".attn_mix.res", cs[0].residual(), W);
      pf_tr("L" + std::to_string(l) + ".xa", cards_[0]->pf.xa, H);
    }
    sycl::event sent[kMaxCards];  // the split's peer copies, sent by the producers
    k::PairSplitSend send[kMaxCards];
    if (!cfg_.full_attention[l]) {
      // GDN over the chunk: replays the previous step's pending rows, commits through the last row
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        const k::GdnState &g = K.gst[static_cast<size_t>(l)];
        k::GdnRowsState rs;
        // the slot's state at the sequence's parity, and the position, from slice 0's record (its slot and parity are
        // the call's: a recorded call replays at any position, any slot)
        rs.rec = K.pf.words;
        rs.bufs = g;
        rs.accept = K.pf.words + k::kSegAccept;  // slice 0's accept = the previous step's rows
        rs.pos = opt_.gdn_scan ? static_cast<int>(R.pos0) : -1;  // chunks at absolute multiples of 64
        k::PairRowsWire pw = K.pf.pw;
        pw.split = split;
        if (send_ok) {
          send[c] = {&*K.pf.side, &K.pf.split, k::pair_split_next_seq(pf_split_seq_)};
          pw.send = &send[c];
        }
        if (R.segs.size() > 1) {
          sent[c] = pf_gdn_segs(c, l, pw);
          continue;
        }
        k::GdnRowsScratch gsc = K.pf.gdn;
        gsc.trace = stage_trace(fab_, c, R.gdn_trace);
        sent[c] = k::gdn_rows(fab_.compute(c), gs_.shape_of(c), m, K.pf.xa, gs_.w[c][l], rs, gsc, wire_of(pw), pf_pair_parity_, K.pf.ya).send;
      }
      if (split) pf_split_sum([&](Card &K) { return K.pf.gdn.partial; }, [&](Card &K) { return K.pf.ya; }, false, 0, send_ok ? sent : nullptr);
      if (R.fetch) pf_fetch_some(pf_fetch_gap(l, 2), l, fetch_last);
      pf_pair_parity_ ^= 1;
    } else {
      // QSA over the chunk: projections + two-card sum, prep, then 64-row batches of the middle
      const bool one_seg = R.segs.size() == 1, qsa_sent = send_ok && one_seg;
      if (!one_seg) pf_qsa_segs(l, split);
      for (int c = 0; c < nc_ && one_seg; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::PairRowsWire pw = K.pf.pw;
        pw.split = split;
        if (send_ok) {
          send[c] = {&*K.pf.side, &K.pf.split, k::pair_split_next_seq(pf_split_seq_)};
          pw.send = &send[c];
        }
        k::QsaRowsScratch qrs = K.pf.qsa;
        qrs.trace = stage_trace(fab_, c, R.qsa_trace);
        qrs.pair_parity = pf_kv_parity_;
        qrs.v_sum = v_calib_sum(c, l);
        if (R.mr_rows) qrs.rope_rows = K.pf.mrope_rows + static_cast<size_t>(kMrLead) * k::kQsaRopeRow;
        sent[c] = k::qsa_rows(fab_.compute(c), qs_.shape_of(c), m, K.pf.xa, qs_.w[c][l], K.qc[static_cast<size_t>(l)], K.rope, K.pf.words, k::kSegRec, pos0, K.qsc,
                    qrs, wire_of(pw), pf_pair_parity_, K.pf.ya, R.qsa_bound).send;
      }
      if (split) pf_split_sum([&](Card &K) { return K.pf.qsa.partial; }, [&](Card &K) { return K.pf.ya; }, false, 1, qsa_sent ? sent : nullptr);
      if (R.fetch) pf_fetch_some(pf_fetch_gap(l, 2), l, fetch_last);
      pf_pair_parity_ ^= 1;
      pf_kv_parity_ ^= 1;
    }
    pf_mark(cfg_.full_attention[l] ? 2 : 5);
    pf_tr("L" + std::to_string(l) + (cfg_.full_attention[l] ? ".qsa.ya" : ".gdn.ya"), cards_[0]->pf.ya, H);
    // MLP mixer over the chunk, then the MoE per 4-row slice (decode kernels)
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      pf_mix_rows(c, K.pf.ya, hs_.mlp[c][l], K.pf.xm);
    }
    pf_mark(0);
    if (pf_trace_) {
      pf_tr("L" + std::to_string(l) + ".mlp_mix.res", cs[0].residual(), W);
      pf_tr("L" + std::to_string(l) + ".xm", cards_[0]->pf.xm, H);
    }
    if (calib_cap_ && l == calib_layer_) {  // the MoE's input, the residual, the injection logits (card 0)
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
      if (pf_run_->pend_seq) pf_split_wait();
      calib_capture_mix(m, cs[0], cards_[0]->pf.xm);
    }
    if (ms_.shape.tp) {
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeWeights w = ms_.w[c][l];
        w.blobs = K.tab + static_cast<size_t>(l) * per;
        if (K.cold) w.cold = K.cold + static_cast<size_t>(l) * per;  // cold-expert staging
        if (R.fetch) {  // the layer's fetched blobs (what was not fetched: its cold flag, for the in-call staging)
          const int b = l % pf_bufs_;
          fab_.compute(c).ext_oneapi_submit_barrier({R.fetched[c][b]});
          w.blobs = K.pf.ftab[b];
          w.cold = K.pf.fflag[b];
        }
        k::MoeRowsWire mw = K.pf.mw;
        mw.split = split;
        k::PairSplit msp = K.pf.split;
        msp.bf16 = false;  // fp32 MoE sums (pf_split_sum)
        if (send_ok) {
          send[c] = {&*K.pf.side, &msp, k::pair_split_next_seq(pf_split_seq_)};
          mw.send = &send[c];
        }
        const auto me = k::moe_rows(fab_.compute(c), ms_.shape_of(c), m, K.pf.xm, w, K.pf.moe, wire_of(mw), pf_moe_parity_, K.pf.ym, opt_.prefill_moe_a8);
        if (R.fetch && nc_ == 1) pf_freed_[c][l % pf_bufs_] = fab_.compute(c).ext_oneapi_submit_barrier();  // the buffer's reads end here
        if (prof || pf_dprof()) (c == 0 ? R.moe_ev : R.moe_ev1).push_back(me);
        sent[c] = me.send;
      }
      if (split) pf_split_sum([&](Card &K) { return K.pf.moe.part; }, [&](Card &K) { return K.pf.ym; }, true, 2, send_ok ? sent : nullptr);
      if (R.fetch) pf_fetch_some(l + 1 < l_end ? pf_fetch_gap(l + 1, 1) : 0, -1, fetch_last);
      pf_moe_parity_ ^= 1;
      // the routing (card 0's; both cards route the same rows identically)
      if (pf_trace_) pf_tr("L" + std::to_string(l) + ".moe.ids", reinterpret_cast<const bf16 *>(cards_[0]->pf.moe.ids), 2 * cfg_.topk);
      if ((calib_cap_ || calib_hook_) && l == calib_layer_) {  // routing + the shared term; the hook's MoE output
        pf_split_wait();
        for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
        calib_capture_moe(l, m);
      }
    } else {
    for (int s = 0; s < slices; ++s) {
      const int rows = slice_rows(s);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(c);
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeWeights w = ms_.w[c][l];
        w.blobs = K.tab + static_cast<size_t>(l) * per;
        k::MoeScratch sc = K.msc;
        sc.route = K.msc.route + l;
        k::moe_decode(q, ms_.shape_of(c), rows, rows_at(K.pf.xm, s), w, sc, wire_of(K.mw), moe_parity_, rows_at(K.pf.ym, s), opt_.moe_gu_ksplit, opt_.moe_dn_ksplit);
      }
      moe_parity_ ^= 1;
    }
    }
    pf_mark(3);
    pf_tr("L" + std::to_string(l) + ".moe.ym", cards_[0]->pf.ym, H);
  }
  pf_split_wait();  // the head, the drafter and decode steps between the parts read every row
  if ((pf_dprof() || pf_sprof()) && R.l == L) R.sub_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - R.t_sub0).count();
}

// ---- prompt-call graphs ---------------------------------------------------------------------------------------------
// ModelOptions::prefill_graphs. A prompt call's layers (or a part's) recorded into one SYCL graph per card and
// replayed, as the decode steps are (model.cpp, "step graphs"). The launches' host values are the key (PfGraphKey);
// what changes from call to call lives on the device: the slice records (position, accepted rows, slot, GDN parity), the
// token ids and the PLE rows (written by pf_start before the layers), the expert tables. The launches that took the
// position or the sequence's buffers from the host read them from the call's first slice record instead, for every
// call (the PLE block: position, the slot's ring; the GDN layers: the chunk split, the slot's state at its parity), and
// the QSA indexer's grid takes the key's bound bucket while a graph records (the same bits: kernels::qsa_rows). So a
// graph serves every slot and position under its bucket. The split sums' flag lines carry sequence numbers the
// recording bakes in: each graph raises and waits on its own lines (Card::Pf::flag_lines), so a replay's first wait on
// a line never meets its own number left over (a line only ever holds that graph's numbers, and a call writes each
// line at least twice: two sums per layer). Calls of kPfGraphMaxRows rows and more (their copies beside the kernels on
// the side queue, the lanes), the diagnostics (profiles, traces, calibration) and the layer-ahead fetch keep their
// launches.
namespace {
static_assert(kPfGraphMaxRows <= kPfOwnerMinRows && kPfGraphMaxRows <= k::kPairSplitSendMinRows,
              "a recorded prompt call must keep every copy on its compute queue (no lanes, no sends)");
}  // namespace

std::optional<Model::PfGraphKey> Model::pf_graph_key(int count) const {
  const PfRun &R = *pf_run_;
  const bool diagnostic = profiling_ || pf_trace_ || calib_cap_ || calib_hook_ || pf_prof_env() != nullptr;
  if (!opt_.prefill_graphs || diagnostic || R.m >= kPfGraphMaxRows || !R.lanes.empty() || R.fetch || !ms_.shape.tp) return std::nullopt;
  if (R.segs.size() > 1) return std::nullopt;  // (a call for several slots: its segments' rows are not in the key)
  if (R.mr_rows) return std::nullopt;  // (a call with image rows ropes from its own rows, a text call from the table)
  const k::HcState &st = R.cs[0];
  return PfGraphKey{.rows = R.m,
                    .layer0 = R.l,
                    .layer_end = std::min(cfg_.layers, R.l + count),
                    .qsa_bound = bound_bucket(R.pos0 + R.m),
                    .pair_parity = pf_pair_parity_,
                    .kv_parity = pf_kv_parity_,
                    .moe_parity = pf_moe_parity_,
                    .hc_cur = st.cur,
                    .hc_lcur = st.lcur,
                    .hc_lora_ld = st.lora_ld};
}

void Model::pf_layers_run(int count) {
  const auto key = pf_graph_key(count);
  if (!key) return pf_layers(count);
  if (pf_run_->l <= ps_.layer && ps_.layer < key->layer_end) pf_ple_rows();  // a graph reads them as it replays
  if (!pf_graphs_) pf_graphs_ = std::make_unique<PfGraphs>();
  PfGraphs &G = *pf_graphs_;
  if (!G.map.contains(*key)) {
    if (G.seen.size() >= static_cast<size_t>(kPfGraphSeenMax)) G.seen.clear();
    if (++G.seen[*key] < kPfGraphRecordAt) return pf_layers(count);
    G.seen.erase(*key);
    if (!pf_record_graph(*key, count)) return;  // the layers ran launch by launch
  }
  pf_replay_graph(*key);
}

void Model::pf_flag_set(int set) {
  for (int c = 0; c < nc_; ++c) {
    k::PairSplit &sp = cards_[static_cast<size_t>(c)]->pf.split;
    sp.flags = cards_[static_cast<size_t>(c)]->pf.flag_lines[set];
    if (nc_ == 2) sp.peer_flags = cards_[static_cast<size_t>(1 - c)]->pf.flag_lines[set];
    if (nc_ == kMaxCards)
      for (int d = 0; d < nc_; ++d) sp.flags_of[d] = cards_[static_cast<size_t>(d)]->pf.flag_lines[set];
  }
}

// Records the pending call's next layers (from its current host state, nothing runs) as the graph of `key`, then sets
// the host state back to the start: the caller replays it. On a failed finalize (device memory) every graph is evicted
// and the recording retried once; a second failure runs the layers launch by launch and returns false.
bool Model::pf_record_graph(const PfGraphKey &key, int count) {
  namespace sx = sycl::ext::oneapi::experimental;
  PfGraphs &G = *pf_graphs_;
  PfRun &R = *pf_run_;
  const bool split = nc_ > 1 && R.m >= kPfSplitMinRows;  // the call's sums wait on the split flag lines
  if (split && !cards_[0]->pf.flag_lines[1]) throw std::logic_error("qwen38 model: prompt-call graphs need a model loaded with ModelOptions::prefill_graphs");
  auto drain = [&] {
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
  };
  auto record = [&]() -> PfGraphs::Entry {
    graph_room();
    if (G.map.size() >= static_cast<size_t>(kPfGraphsMax)) {  // the least recently replayed prompt-call graph goes
      auto lru = std::min_element(G.map.begin(), G.map.end(), [](const auto &a, const auto &b) { return a.second.used < b.second.used; });
      drain();
      G.erase(lru);
      ++graphs_evicted_;
    }
    PfGraphs::Entry e;
    if (split) {
      // (fewer graphs than sets: one is free) A free set's lines hold an evicted graph's numbers: zeroed on every card
      // before any card replays (a peer's first flag must not land before this card's reset)
      e.flag_set = G.free_flag_sets.back();
      G.free_flag_sets.pop_back();
      for (int c = 0; c < nc_; ++c) fab_.compute(c).memset(cards_[static_cast<size_t>(c)]->pf.flag_lines[e.flag_set], 0, k::kPairSplitFlagBytes);
      drain();
    }
    std::vector<PfGraphs::Hc> start_hc;
    for (const k::HcState &st : R.cs) start_hc.push_back({st.cur, st.lcur, st.lora_ld});
    const int pp = pf_pair_parity_, kp = pf_kv_parity_, mp = pf_moe_parity_;
    auto restore = [&] {  // the call's host state as before the recording
      for (int c = 0; c < nc_; ++c) {
        k::HcState &st = R.cs[static_cast<size_t>(c)];
        st.cur = start_hc[static_cast<size_t>(c)].cur, st.lcur = start_hc[static_cast<size_t>(c)].lcur, st.lora_ld = start_hc[static_cast<size_t>(c)].lora_ld;
      }
      pf_pair_parity_ = pp, pf_kv_parity_ = kp, pf_moe_parity_ = mp;
      R.l = key.layer0;
      R.qsa_bound.reset();
      pf_flag_set(0);
    };
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < nc_; ++c) g.emplace_back(fab_.compute(c).get_context(), fab_.compute(c).get_device());
    for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(c));
    pf_flag_set(e.flag_set);
    R.qsa_bound = key.qsa_bound;
    try {
      pf_layers(count);
    } catch (...) {
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
      restore();
      if (e.flag_set > 0) G.free_flag_sets.push_back(e.flag_set);
      throw;
    }
    for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
    for (const k::HcState &st : R.cs) e.end_hc.push_back({st.cur, st.lcur, st.lora_ld});
    e.end_pair = pf_pair_parity_, e.end_kv = pf_kv_parity_, e.end_moe = pf_moe_parity_;
    restore();
    try {
      for (int c = 0; c < nc_; ++c) e.exec.push_back(g[static_cast<size_t>(c)].finalize());
    } catch (const std::exception &x) {
      if (e.flag_set > 0) G.free_flag_sets.push_back(e.flag_set);
      throw GraphRecordError(std::string("qwen38 model: prompt-call graph finalize: ") + x.what());
    }
    return e;
  };
  const auto t0 = std::chrono::steady_clock::now();
  try {
    G.map.emplace(key, record());
  } catch (const GraphRecordError &) {
    graph_room(true);
    try {
      G.map.emplace(key, record());
    } catch (const GraphRecordError &y) {
      if (graphs_eager_++ == 0) std::fprintf(stderr, "qwen38: %s; this prompt call runs without a graph\n", y.what());
      pf_layers(count);
      return false;
    }
  }
  ++pf_graphs_n_;
  pf_graphs_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

// The pending call's next layers from the graph of `key` (its host state is the key's), then the host state the
// recording left: the HC state indices, the layer, the wires' parities.
void Model::pf_replay_graph(const PfGraphKey &key) {
  PfGraphs::Entry &e = pf_graphs_->map.at(key);
  PfRun &R = *pf_run_;
  e.used = ++graph_tick_;
  // every card's graph in flight together: the waits inside pair up across the cards
  for (int c = 0; c < nc_; ++c) fab_.compute(c).ext_oneapi_graph(e.exec[static_cast<size_t>(c)]);
  for (int c = 0; c < nc_; ++c) {
    k::HcState &st = R.cs[static_cast<size_t>(c)];
    const PfGraphs::Hc &h = e.end_hc[static_cast<size_t>(c)];
    st.cur = h.cur, st.lcur = h.lcur, st.lora_ld = h.lora_ld;
  }
  R.l = key.layer_end;
  pf_pair_parity_ = e.end_pair, pf_kv_parity_ = e.end_kv, pf_moe_parity_ = e.end_moe;
  ++pf_graphs_replayed_;
}

// Every row of the pending call into the DFlash drafter's context, per segment (its features need no next token). The
// chunk's bf16 rows (pf.xa / pf.xm) and pair wire are free after the layers and the head.
void Model::pf_drafter_context() {
  std::vector<arch::DFlash::Lend> lend(static_cast<size_t>(nc_));
  k::PairRowsWire pw[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    pw[c] = K.pf.pw;
    pw[c].split = false;
    pw[c].send = nullptr;
    lend[static_cast<size_t>(c)] = {K.pf.xa, K.pf.xm, df_part_[c], df_ykv_[c], wire_of(pw[c])};
  }
  for (const PfRun::Seg &g : pf_run_->segs) {
    dflash_->prefill_ctx(g.m, g.pos0, g.slot, lend, pf_pair_parity_, g.row0);
    pf_pair_parity_ ^= 1;
  }
}

// The end of a call for several slots: one head pass over the segments' last rows (segment i on head row i), the
// drafter's context and every slot's commit, as pf_finish does them for one slot.
void Model::pf_finish_segs() {
  PfRun &R = *pf_run_;
  slot_ = R.slot;
  const int H = cfg_.hidden, W = hs_.shape.width(), n = static_cast<int>(R.segs.size());
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    const k::HcState &st = R.cs[static_cast<size_t>(c)];
    k::HcState &hst = head_->state(c);
    // the chunk's indices, shifted by what decode steps between the call's parts flipped (as pf_finish)
    hst.cur = st.cur ^ hst.cur ^ R.start_cur[c];
    hst.lcur = st.lcur ^ hst.lcur ^ R.start_lcur[c];
    hst.lora_ld = st.lora_ld;
    const size_t ld = static_cast<size_t>(st.lora_ld);
    for (int i = 0; i < n; ++i) {
      const PfRun::Seg &g = R.segs[static_cast<size_t>(i)];
      const size_t to = static_cast<size_t>(i), from = static_cast<size_t>(g.row0 + g.m - 1);
      k::copy_by_kernel(q, hst.res[hst.cur] + to * W, st.res[st.cur] + from * W, static_cast<size_t>(W) * 2);
      k::copy_by_kernel(q, hst.lora[hst.lcur] + to * ld, st.lora[st.lcur] + from * ld, ld * 4);
      k::copy_by_kernel(q, K.pf.xm + to * H, K.pf.ym + from * H, static_cast<size_t>(H) * 2);  // (xm: free after the layers)
    }
  }
  head_->final_mix(n, per_card([&](int c) { return cards_[static_cast<size_t>(c)]->pf.xm; }));
  head_->lm_pick(n);
  head_->wait();
  if (dflash_) pf_drafter_context();
  step_parity_ ^= 1;  // the call flips the HC state indices as one step does (pf_finish)
  for (int i = 0; i < n; ++i) {
    const PfRun::Seg &g = R.segs[static_cast<size_t>(i)];
    Seq &sq = seqs_[static_cast<size_t>(g.slot)];
    sq.gdn_par = g.gp0 ^ 1;
    if (mrope_on_) sq.mrope.keep_text(sq.pos, g.m);
    sq.pos += g.m;
    sq.last_rows = 0;
    sq.pf_committed = true;
    pf_heads_.emplace_back(g.slot, i);
  }
  pf_run_.reset();
}

void Model::pf_finish() {
  if (pf_run_->segs.size() > 1) return pf_finish_segs();
  PfRun &R = *pf_run_;
  slot_ = R.slot;  // the drafter's pass 1 names it (decode steps between the parts do not move it)
  const int H = cfg_.hidden, W = hs_.shape.width();
  const int m = R.m, slices = R.slices, row_base = R.row_base;
  const int32_t next_after = R.next_after;
  const int32_t *tokens = R.tokens.data();
  const auto &on_rows = R.on_rows;
  auto slice_rows = [&](int s) { return std::min(4, m - 4 * s); };
  Seq &sq = seqs_[static_cast<size_t>(R.slot)];
  const int64_t pos0 = R.pos0;
  const int gp0 = R.gp0;
  auto &cs = R.cs;
  const bool prof = pf_prof(), dprof = pf_dprof();
  // A 4-row slice of the chunk state: res rows at 4 s; lora rows at the current row stride (the
  // many-row mixers write [m][down.n] contiguous).
  auto view = [&](const k::HcState &st, int s) {
    k::HcState v = st;
    for (int i = 0; i < 2; ++i) {
      v.res[i] = st.res[i] + static_cast<size_t>(s) * 4 * W;
      v.lora[i] = st.lora[i] + static_cast<size_t>(s) * 4 * st.lora_ld;
    }
    return v;
  };
  auto rows_at = [&](bf16 *p, int s) { return p + static_cast<size_t>(s) * 4 * H; };
  // The head's indices: the chunk's, shifted by what decode steps between the call's parts flipped
  // (none for an unsplit call).
  int shift_cur[kMaxCards], shift_lcur[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    shift_cur[c] = head_->state(c).cur ^ R.start_cur[c];
    shift_lcur[c] = head_->state(c).lcur ^ R.start_lcur[c];
  }

  // Head: the last slice (or every slice with on_rows / the slices drafter) on the head's own state:
  // its rows are copied in under the chunk's indices, then the final mixer / lm_head / pick run as in
  // a step. The drafter's pass 1 (its prompt KV): slices = after each slice's head on the head's
  // hidden rows; rows = once over the chunk after the head (mtp_prefill_rows).
  const MtpPrefill dmode = !mtp_ ? MtpPrefill::off : (mtp_pf_ == MtpPrefill::rows && !ms_.shape.tp ? MtpPrefill::slices : mtp_pf_);
  const bool draft_slices = dmode == MtpPrefill::slices;
  auto next_of = [&](int i, const std::vector<int32_t> &last_picks) {  // row i's next token (last_picks: the last slice's)
    const int32_t nx = i + 1 < m ? tokens[i + 1] : next_after;
    return nx >= 0 ? nx : last_picks.at(static_cast<size_t>(i % 4));
  };
  std::vector<int32_t> last_picks;
  if (pf_lp_) pf_head_rows();  // every row's logprob records; the last slice's head below as always
  for (int s = on_rows || draft_slices ? 0 : slices - 1; s < slices; ++s) {
    const int rows = slice_rows(s);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      k::HcState &hst = head_->state(c);
      const k::HcState v = view(cs[static_cast<size_t>(c)], s);
      hst.cur = v.cur ^ shift_cur[c];
      hst.lcur = v.lcur ^ shift_lcur[c];
      hst.lora_ld = v.lora_ld;
      k::copy_by_kernel(q, hst.res[hst.cur], v.res[v.cur], static_cast<size_t>(k::kDecodeRows) * W * 2);  // final_mix reads both right behind
      k::copy_by_kernel(q, hst.lora[hst.lcur], v.lora[v.lcur], static_cast<size_t>(k::kDecodeRows) * v.lora_ld * 4);
    }
    head_->final_mix(rows, per_card([&](int c) { return rows_at(cards_[static_cast<size_t>(c)]->pf.ym, s); }));
    head_->lm_pick(rows);
    head_->wait();
    if (on_rows) on_rows(row_base + 4 * s, rows);
    if (s == slices - 1 && next_after < 0) last_picks = head_->tokens(0, rows);
    if (draft_slices) {
      Mtp &M = *mtp_;
      std::vector<int32_t> picks;
      for (int r = 0; r < rows; ++r) {
        const int i = 4 * s + r;
        int32_t nx = i + 1 < m ? tokens[i + 1] : next_after;
        if (nx < 0) {
          if (picks.empty()) picks = head_->tokens(0, rows);
          nx = picks[static_cast<size_t>(r)];
        }
        M.ids_host[r] = nx;
      }
      if (vis_) {  // a prompt's next token may be an image position
        const int32_t *mp = vis_map(M.ids_host, rows, vis_tmp_);
        for (int r = 0; r < rows; ++r) M.ids_host[r] = mp[r];
      }
      sq.run_pos = pos0 + 4 * s;
      sq.run_rows = rows;
      for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(M.cards[static_cast<size_t>(c)].ids, M.ids_host, static_cast<size_t>(rows) * 4);
      M.p1_segs = {{R.slot, sq.run_pos}};
      M.p1_seg_rows = rows;
      mtp_pass(0, rows, per_card([&](int c) -> const bf16 * { return head_->residual(c); }), per_card([&](int c) -> const int32_t * { return M.cards[static_cast<size_t>(c)].ids; }), M.p1_segs, rows);
      M.last_rows = rows;
      if (mtp_pf_picks_) {
        const auto d = draft_picks(rows);
        mtp_pf_picks_->insert(mtp_pf_picks_->end(), d.begin(), d.end());
      }
    }
  }
  pf_mark(4);
  if (dmode == MtpPrefill::rows) {
    std::vector<int32_t> next(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) next[static_cast<size_t>(i)] = next_of(i, last_picks);
    sq.run_pos = pos0 + 4 * (slices - 1);
    sq.run_rows = slice_rows(slices - 1);
    mtp_prefill_rows(m, pos0, cs, next);
    pf_mark(6);
  }
  if (dflash_) {
    pf_drafter_context();
    pf_mark(6);
  }
  for (int mc = 0; mc < nc_ && (prof || dprof); ++mc) {
    const auto &mev = mc == 0 ? R.moe_ev : R.moe_ev1;
    if (mev.empty()) continue;
    fab_.compute(mc).wait();
    double t[7] = {};
    auto ms = [](const sycl::event &a, const sycl::event &b) {
      return static_cast<double>(b.get_profiling_info<sycl::info::event_profiling::command_end>() - a.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6;
    };
    for (const auto &e : mev) {
      t[0] += ms(e.router, e.router);
      t[1] += ms(e.route, e.route);
      t[2] += ms(e.gate_up, e.gate_up);
      t[3] += ms(e.down, e.down);
      t[4] += ms(e.combine, e.combine);
      t[5] += ms(e.topk, e.topk);
      t[6] += ms(e.shared_gu, e.shared_down);
    }
    std::printf("  moe card %d kernels: router %.1f, topk %.1f, group %.1f, gate_up %.1f, down %.1f, shared %.1f, combine %.1f ms\n", mc, t[0], t[5], t[1], t[2], t[3], t[6], t[4]);
  }
  for (int hc = 0; hc < nc_ && hc < 2 && (prof || dprof); ++hc) {  // the HC mixers' kernels (pf_mix_rows' events)
    const auto &hev = R.hc_ev[hc];
    if (hev.empty()) continue;
    fab_.compute(hc).wait();
    auto dur = [](const sycl::event &e) {
      return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e6;
    };
    double t[5] = {};
    for (const auto &e : hev) {
      t[0] += dur(e.norm);
      t[1] += dur(e.down_gemm);
      t[2] += dur(e.down);
      t[3] += dur(e.up);
      if (e.up_gemm) t[4] += dur(*e.up_gemm);
    }
    std::printf("  hc card %d kernels (%zu launch sets): combine + norm %.1f, down gemm %.1f, sum + silu %.1f, up + mix %.1f, up gemm (unfused) %.1f = %.1f ms\n", hc,
                hev.size(), t[0], t[1], t[2], t[3], t[4], t[0] + t[1] + t[2] + t[3] + t[4]);
  }
  // The split sums per card and kind, device clock of that card (each card's own clock: no cross-card times). pre: the
  // barrier after the partial's producer (its end = the producer's end), copy: the partial's half to the peer, wait:
  // from the copy's end to the peer's flag (the flag store + skew), sum, back: the rows' copy to the peer, tail: from
  // back's end to the peer's rows' flag. The producers send the copy before their own rows, so gap is negative (the
  // overlap) and all = the exposed part. XEN_PF_PROFILE=2's barriers can stop the side queue's copy from running beside
  // the kernels on some runs: time the overlap without the profile. A deferred sum's wait follows the consumer's own
  // rows, so its tail and all include them.
  if ((prof || dprof) && !R.split_ev.empty()) {
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    auto st = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_start>(); };
    auto en = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
    auto d = [](uint64_t a, uint64_t b) { return static_cast<double>(static_cast<int64_t>(b - a)) / 1e6; };
    static const char *names[3] = {"gdn", "qsa", "moe"};
    for (int kind = 0; kind < 3; ++kind)
      for (int c = 0; c < nc_; ++c) {
        double t[7] = {};
        int n = 0;
        for (const auto &x : R.split_ev) {
          if (x.kind != kind) continue;
          const auto &e = x.ev;
          ++n;
          t[0] += d(en(x.prev[c]), st(e.copy[c]));      // gap: producer end -> copy start
          t[1] += d(st(e.copy[c]), en(e.copy[c]));      // copy
          t[2] += d(en(e.copy[c]), en(e.recv[c]));      // flag + wait for the peer's half
          t[3] += d(st(e.sum[c]), en(e.sum[c]));        // sum
          t[4] += d(st(e.back[c]), en(e.back[c]));      // back copy
          t[5] += d(en(e.back[c]), en(e.done[c]));      // flag + wait for the peer's rows
          t[6] += d(en(x.prev[c]), en(e.done[c]));      // all
        }
        if (n)
          std::printf("  split %s card %d, %d sums: gap %.2f, copy %.2f, wait %.2f, sum %.2f, back %.2f, tail %.2f = %.2f ms (%.3f per sum)\n", names[kind], c, n,
                      t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[6] / n);
      }
  }
  if (pf_sprof() && R.smarks.size() > 1) {
    std::vector<uint64_t> st[kMaxCards];
    StampClock clock[kMaxCards];
    for (int c = 0; c < nc_; ++c) {
      fab_.compute(c).wait();
      R.clock[c][1] = k::stamp(*pf_clock_q_[c], pf_stamps_[c] + kPfClockWord + 1);
      R.clock[c][1].wait();
      st[c].resize(kPfStampWords);
      fab_.compute(c).memcpy(st[c].data(), pf_stamps_[c], st[c].size() * 8).wait();
      auto end_of = [](const sycl::event &e) { return static_cast<int64_t>(e.get_profiling_info<sycl::info::event_profiling::command_end>()); };
      clock[c] = stamp_clock(static_cast<double>(end_of(R.clock[c][1]) - end_of(R.clock[c][0])), st[c][kPfClockWord], st[c][kPfClockWord + 1],
                             rt::launch_profile(fab_.device(static_cast<size_t>(c))).ns_per_timestamp());
    }
    auto ms0 = [&](uint64_t a, uint64_t b) { return static_cast<double>(static_cast<int64_t>(b - a)) * clock[0].ns_per_tick / 1e6; };
    double d[7] = {};
    double span = 0;
    if (fab_.profiling() && R.smark_ev.size() == R.smarks.size()) {  // the stamp launches' own event times (one clock)
      auto ev_ms = [](const sycl::event &a, const sycl::event &b) {
        return static_cast<double>(static_cast<int64_t>(b.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                        a.get_profiling_info<sycl::info::event_profiling::command_end>())) / 1e6;
      };
      for (size_t i = 1; i < R.smarks.size(); ++i) d[R.smarks[i].first] += ev_ms(R.smark_ev[i - 1], R.smark_ev[i]);
      span = ev_ms(R.smark_ev.front(), R.smark_ev.back());
    } else {
      for (size_t i = 1; i < R.smarks.size(); ++i)
        d[R.smarks[i].first] += ms0(st[0][static_cast<size_t>(R.smarks[i - 1].second)], st[0][static_cast<size_t>(R.smarks[i].second)]);
      span = ms0(st[0][static_cast<size_t>(R.smarks.front().second)], st[0][static_cast<size_t>(R.smarks.back().second)]);
    }
    std::printf("prefill chunk %d rows at %lld, card 0 device time (stamps): hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head %.2f, drafter %.2f = "
                "%.2f ms; host submit of the layers %.2f ms\n",
                m, static_cast<long long>(pos0), d[0], d[1], d[2], d[5], d[3], d[4], d[6],
                span, R.sub_ms);
    for (int c = 0; c < nc_; ++c)
      std::printf("  stamp clock card %d: %.2f GHz, %.3f of the nominal%s\n", c, 1.0 / clock[c].ns_per_tick, clock[c].share,
                  clock[c].measured ? " (measured over the call)" : ": NOT measured, the times above and below read short under load");
    std::printf("prefill chunk %d rows, host submit per phase: hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head (to the end) %.2f ms\n", m, R.ph[0], R.ph[1],
                R.ph[2], R.ph[5], R.ph[3], R.ph[4]);
    // The split sums' waits, each measured by the wait kernel itself (entry -> the flag seen): recv =
    // the peer's partial, rows = the peer's finished rows (deferred: after the consumer's own rows).
    static const char *names[4] = {"gdn", "qsa", "moe", "rows shared"};  // (the last: kPfSpanShared, pf_lane_wait)
    for (int kind = 0; kind < 4; ++kind)
      for (int c = 0; c < nc_; ++c) {
        double recv = 0, rows = 0;
        int n = 0, spun = 0;
        for (const auto &s : R.split_span) {
          if (s.kind != kind) continue;
          const uint64_t *w = st[c].data() + s.at[c];
          const double a = static_cast<double>(w[1] - w[0]) * clock[c].ns_per_tick / 1e6, b = static_cast<double>(w[3] - w[2]) * clock[c].ns_per_tick / 1e6;
          recv += a;
          rows += b;
          spun += (a > 0.002) + (b > 0.002);
          ++n;
        }
        if (n)
          std::printf("  split %s card %d, %d sums (stamps): wait recv %.3f, wait rows %.3f ms (%.4f per sum); %d of %d waits > 2 us\n", names[kind], c, n, recv, rows,
                      (recv + rows) / n, spun, 2 * n);
      }
    // The shared rows' waits by the module that reads them, per lane.
    static const char *readers[static_cast<size_t>(PfReader::kCount)] = {"gdn", "qsa", "qsa select", "moe", "ple", "state"};
    for (int c = 0; c < nc_; ++c) {
      double by_reader[static_cast<size_t>(PfReader::kCount)][kPfLanesMax] = {};
      for (const auto &s : R.split_span) {
        if (s.reader == PfReader::kCount) continue;
        const uint64_t *w = st[c].data() + s.at[c];
        by_reader[static_cast<size_t>(s.reader)][s.lane] += static_cast<double>(w[3] - w[2]) * clock[c].ns_per_tick / 1e6;
      }
      std::string line = "  rows shared card " + std::to_string(c) + " by reader (ms per lane):";
      for (size_t r = 0; r < static_cast<size_t>(PfReader::kCount); ++r) {
        line += std::string(r ? ", " : " ") + readers[r];
        for (size_t j = 0; j < std::max<size_t>(1, R.lanes.size()); ++j) {
          char ms[16];
          std::snprintf(ms, sizeof ms, " %.2f", by_reader[r][j]);
          line += ms;
        }
      }
      std::printf("%s\n", line.c_str());
    }
  }
  if (dprof && R.dmarks.size() > 1) {
    fab_.compute(0).wait();
    double d[7] = {};
    auto end_of = [](const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); };
    for (size_t i = 1; i < R.dmarks.size(); ++i) d[R.dmarks[i].first] += static_cast<double>(end_of(R.dmarks[i].second) - end_of(R.dmarks[i - 1].second)) / 1e6;
    const double span = static_cast<double>(end_of(R.dmarks.back().second) - end_of(R.dmarks.front().second)) / 1e6;
    std::printf("prefill chunk %d rows at %lld, card 0 device time: hc %.2f, ple %.2f, qsa %.2f, gdn %.2f, moe %.2f, head %.2f, drafter %.2f = %.2f ms; host submit of the layers %.2f ms\n", m,
                static_cast<long long>(pos0), d[0], d[1], d[2], d[5], d[3], d[4], d[6], span, R.sub_ms);
  }
  if (prof)
    std::printf("prefill chunk %d rows at %lld: hc %.1f, ple %.1f, qsa %.1f, gdn %.1f, moe %.1f, head %.1f, drafter %.1f ms\n", m, static_cast<long long>(pos0), R.ph[0], R.ph[1],
                R.ph[2], R.ph[5], R.ph[3], R.ph[4], R.ph[6]);
  if (!R.qsa_trace.ev[0].empty() || !R.gdn_trace.ev[0].empty()) {  // card 0's GDN / QSA kernel ms by stage
    fab_.compute(0).wait();
    std::string line = "prefill chunk " + std::to_string(m) + " rows at " + std::to_string(pos0) + ", card 0 kernel ms by stage: QSA";
    char b[64];
    for (int st = 0; st < static_cast<int>(k::QsaStage::kCount); ++st) {
      std::snprintf(b, sizeof b, " %s %.2f,", k::qsa_stage_name(static_cast<k::QsaStage>(st)), R.qsa_trace.ms(st));
      line += b;
    }
    line += " GDN";
    for (int st = 0; st < static_cast<int>(k::GdnStage::kCount); ++st) {
      std::snprintf(b, sizeof b, " %s %.2f,", k::gdn_stage_name(static_cast<k::GdnStage>(st)), R.gdn_trace.ms(st));
      line += b;
    }
    line.pop_back();
    std::printf("%s\n", line.c_str());
  }
  // A chunk flips the HC state indices as one step does (each mixer once), so it advances the step
  // parity by one: recorded step graphs key on the parity and check the indices against it. Relative
  // to the parity now (decode steps may have run between the call's parts).
  step_parity_ ^= 1;
  const size_t gdn_commits = R.lanes.empty() ? 1 : R.lanes.size();  // each lane commits its rows as a call does
  sq.gdn_par = gp0 ^ static_cast<int>(gdn_commits & 1);
  sq.pos += m;
  if (mrope_on_) sq.mrope = R.mr_after;  // the slot's M-RoPE positions with the call's rows
  sq.last_rows = 0;  // every GDN layer committed its rows: the next step replays nothing
  sq.pf_committed = true;  // a snapshot may be taken now
  capt_.ready = capt_.pos >= 0;
  pf_heads_ = {{R.slot, (m - 1) % k::kDecodeRows}};  // the head ran on the call's last 4-row slice
  if (steer_ && next_after < 0) steer_->track.prompt_row(R.slot, {steer_->route_pin, static_cast<size_t>(W)});  // (the head's wait is behind)
  pf_run_.reset();
}

int Model::pf_run_slot() const { return pf_run_ ? pf_run_->slot : -1; }

bool Model::pf_run_has(int slot) const {
  return pf_run_ && std::any_of(pf_run_->segs.begin(), pf_run_->segs.end(), [&](const PfRun::Seg &g) { return g.slot == slot; });
}

namespace {

// The final mixer over a chunk's m rows as the step head runs it: hc_mixer per 4-row slice (Head::final_mix's
// kernels, path and k splits) on views of st's buffers, the block's and out's rows. Its rows equal the head's per
// 4-row slice bit for bit at every shape; the many-row mixer (hc_mixer_rows, other GEMM kernels) does not at hidden
// 2048 / low rank 256 (a prompt logprob 2.9e-5 off on 2 of 512 rows). sc lends its xn / s / gate (at least 4 rows).
void final_mix_by_slices(sycl::queue &q, const k::HcShape &s, int m, const k::HcState &st, const bf16 *block, const k::HcWeights &w,
                         const k::HcRowsScratch &sc, bf16 *out) {
  const k::HcScratch slice_scratch{.xn = sc.xn, .s = sc.s, .gate = sc.gate};
  for (int r0 = 0; r0 < m; r0 += k::kDecodeRows) {
    k::HcState v = st;  // the slice's rows; its own copy of the indices (each slice flips them once)
    for (int i = 0; i < 2; ++i) {
      v.res[i] = st.res[i] + static_cast<size_t>(r0) * s.width();
      v.lora[i] = st.lora[i] + static_cast<size_t>(r0) * st.lora_ld;
    }
    const size_t at = static_cast<size_t>(r0) * s.hidden;
    k::hc_mixer(q, s, std::min(k::kDecodeRows, m - r0), v, block + at, w, slice_scratch, out + at);
  }
}

}  // namespace

// The many-row head of a prompt-logprobs prefill, for the pending call's chunk: its records equal the head per 4-row
// slice (decode numerics) bit for bit. The final mixer runs as the head's (final_mix_by_slices) on a copy of the
// chunk's residual in the other res buffer: the mixer's combine adds the last layer's block into the residual in
// place, and the current residual must stay as the layers left it (the last slice's head and the drafter's pass
// combine that block themselves: a residual combined here already would carry the block twice into the first pick).
// The other res buffer is free after the layers (the drafter's pass rewrites it); the mixer writes the other lora
// buffer, which the last slice's head does not read. Its output in pf.xa (dead after the layers); lm_head keeps bf16
// activations under prefill_dense_a8. Then per group of lp_rows
// rows: lm_head on pf_dense into pf.moe.y as bf16 (groups of as many rows as y holds, 105
// at 512-row chunks: 5 lm_head passes per chunk; the logits rounded once, as logprob_stats rounds
// them), the targets' logits from their owning cards to the host and back to both cards, the records.
// pf.xa / moe.y / hc scratch are reused by the drafter's pass afterwards (in order on each queue).
void Model::pf_head_rows() {
  PfRun &R = *pf_run_;
  const PfLp &L = *pf_lp_;
  const int m = R.m, H = cfg_.hidden, V = head_->vocab_per_card();
  if (R.row_base + m > L.n) throw std::logic_error("qwen38 model: prefill_logprobs rows");
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab_.compute(c);
    k::HcState v = R.cs[static_cast<size_t>(c)];
    k::copy_by_kernel(q, v.res[v.cur ^ 1], v.res[v.cur], static_cast<size_t>(m) * hs_.shape.width() * 2);
    v.cur ^= 1;
    final_mix_by_slices(q, hs_.shape, m, v, K.pf.ym, head_->final_weights(c), K.pf.hc, K.pf.xa);
  }
  const int G = std::min(cards_[0]->pf.lp_rows, cards_[static_cast<size_t>(nc_ - 1)]->pf.lp_rows);
  std::vector<int32_t> tg(static_cast<size_t>(m));
  std::vector<std::vector<float>> own(static_cast<size_t>(nc_), std::vector<float>(static_cast<size_t>(m)));
  for (int i = 0; i < m; ++i) tg[static_cast<size_t>(i)] = L.targets[R.row_base + i];
  for (int g0 = 0; g0 < m; g0 += G) {
    const int gr = std::min(G, m - g0);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      auto *lg = reinterpret_cast<bf16 *>(K.pf.moe.y);
      q.memcpy(K.pf.lp_tgt, tg.data() + g0, static_cast<size_t>(gr) * 4);
      k::pf_dense(q, gr, head_->lm_weights(c), K.pf.xa + static_cast<size_t>(g0) * H, H, k::PfOut{nullptr, lg, V});
      k::logprob_targets(q, lg, V, gr, V, c * V, K.pf.lp_tgt, K.pf.lp_xt);
    }
    // the copies to pageable host memory block the host until their queue drains: both cards' heads are queued first,
    // so they run together
    for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(own[c].data() + g0, cards_[static_cast<size_t>(c)]->pf.lp_xt, static_cast<size_t>(gr) * 4);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
    float *xt = L.xt + R.row_base + g0;
    for (int i = 0; i < gr; ++i) {
      const int32_t t = tg[static_cast<size_t>(g0 + i)];
      if (t >= nc_ * V) throw std::invalid_argument("qwen38 model: logprob target outside the vocabulary");
      xt[i] = t < 0 ? std::numeric_limits<float>::infinity() : own[t / V][static_cast<size_t>(g0 + i)];
    }
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[static_cast<size_t>(c)];
      q.memcpy(K.pf.lp_xt, xt, static_cast<size_t>(gr) * 4);
      k::logprob_stats_rows(q, reinterpret_cast<const bf16 *>(K.pf.moe.y), V, gr, V, c * V, L.top, K.pf.lp_xt, K.pf.lp_rec);
    }
    for (int c = 0; c < nc_; ++c)
      fab_.compute(c).memcpy(L.rec + (static_cast<size_t>(c) * L.n + R.row_base + g0) * k::kLpRec, cards_[static_cast<size_t>(c)]->pf.lp_rec,
                             static_cast<size_t>(gr) * k::kLpRec * 4);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
}

// ---- calibration (the drafter's) --------------------------------------------------
// A CalibState's first m rows into the chunk's HC state (residual, the injection logits at the lora
// columns [lowrank, lowrank + S) under prev_layer's MLP mixer stride) and pf.ym, both cards.
void Model::calib_put_state(std::vector<k::HcState> &cs, const CalibState &in, int m, int prev_layer) {
  const int H = cfg_.hidden, W = hs_.shape.width(), S = hs_.shape.streams;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    Card &K = *cards_[static_cast<size_t>(c)];
    k::HcState &st = cs[static_cast<size_t>(c)];
    st.lora_ld = hs_.mlp[c][prev_layer].down.n;  // what that layer's MLP mixer leaves
    // the copies and the kernels on each other's events (the in-order queue alone did not order a copy and the next
    // kernel on the B60, L0 v2)
    const std::vector<sycl::event> up = {q.memcpy(st.residual(), in.res.data(), static_cast<size_t>(m) * W * 2),
                                         q.memcpy(K.pf.ym, in.ym.data(), static_cast<size_t>(m) * H * 2),
                                         q.memcpy(calib_tmp_[c], in.inj.data(), static_cast<size_t>(m) * S * 4)};
    float *lora = st.lora[st.lcur];
    const float *tmp = calib_tmp_[c];
    const int ld = st.lora_ld, col = hs_.shape.lowrank;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), up, [=](sycl::id<1> i) {
      lora[(i / S) * static_cast<size_t>(ld) + col + i % S] = tmp[i];
    });
    q.wait();
  }
}

// Card 0's state after a block: its residual, the injection logits, pf.ym (the pending MoE output).
void Model::calib_get_state(const k::HcState &st, int m, CalibState &out) {
  const int H = cfg_.hidden, W = hs_.shape.width(), S = hs_.shape.streams;
  auto &q = fab_.compute(0);
  out.m = m;
  out.res.resize(static_cast<size_t>(m) * W);
  out.inj.resize(static_cast<size_t>(m) * S);
  out.ym.resize(static_cast<size_t>(m) * H);
  const float *lora = st.lora[st.lcur];
  float *tmp = calib_tmp_[0];
  const int ld = st.lora_ld, col = hs_.shape.lowrank;
  const sycl::event gather = q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), [=](sycl::id<1> i) {
    tmp[i] = lora[(i / S) * static_cast<size_t>(ld) + col + i % S];
  });
  q.memcpy(out.res.data(), st.residual(), out.res.size() * 2);
  q.memcpy(out.inj.data(), tmp, out.inj.size() * 4, gather);  // behind the gather explicitly (see calib_put_state)
  q.memcpy(out.ym.data(), cards_[0]->pf.ym, out.ym.size() * 2);
  q.wait();
}

// After the MLP mixer (both cards drained): the MoE's input, the residual, the injection logits.
void Model::calib_capture_mix(int m, const k::HcState &st, const bf16 *xm) {
  const int H = cfg_.hidden, W = hs_.shape.width(), Si = hs_.shape.streams;
  const size_t S = static_cast<size_t>(Si);
  auto &q = fab_.compute(0);
  CalibCapture &cp = *calib_cap_;
  cp.xm.resize(static_cast<size_t>(m) * H);
  cp.res.resize(static_cast<size_t>(m) * W);
  cp.inj.resize(static_cast<size_t>(m) * S);
  const float *lora = st.lora[st.lcur];
  const int ld = st.lora_ld, col = hs_.shape.lowrank;
  float *tmp = calib_tmp_[0];
  const sycl::event gather = q.parallel_for(sycl::range<1>(static_cast<size_t>(m) * S), [=](sycl::id<1> i) {
    tmp[i] = lora[(i / Si) * static_cast<size_t>(ld) + col + i % Si];
  });
  q.memcpy(cp.xm.data(), xm, cp.xm.size() * 2);
  q.memcpy(cp.res.data(), st.residual(), cp.res.size() * 2);
  q.memcpy(cp.inj.data(), tmp, cp.inj.size() * 4, gather);  // behind the gather explicitly (see calib_put_state)
  q.wait();
}

// After the MoE (both cards drained): routing + the shared term (card 0's moe_rows scratch); the
// hook's output replaces pf.ym on both cards.
void Model::calib_capture_moe(int layer, int m) {
  const int H = cfg_.hidden;
  CalibCapture &cp = *calib_cap_;
  const auto &mr = cards_[0]->pf.moe;
  auto &q = fab_.compute(0);
  const size_t K = static_cast<size_t>(cfg_.topk);
  cp.ids.resize(static_cast<size_t>(m) * K);
  cp.topw.resize(cp.ids.size());
  cp.sg.resize(static_cast<size_t>(m));
  cp.sy.resize(static_cast<size_t>(m) * H);
  q.memcpy(cp.ids.data(), mr.ids, cp.ids.size() * 4);
  q.memcpy(cp.topw.data(), mr.topw, cp.topw.size() * 4);
  q.memcpy(cp.sg.data(), mr.sg, cp.sg.size() * 4);
  q.memcpy(cp.sy.data(), mr.sy, cp.sy.size() * 4);
  q.wait();
  if (calib_hook_) {
    std::vector<uint16_t> ym;
    (*calib_hook_)(layer, cp, ym);
    if (ym.size() != static_cast<size_t>(m) * H) throw std::runtime_error("qwen38 model: calib hook wrote the wrong size");
    for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(cards_[static_cast<size_t>(c)]->pf.ym, ym.data(), ym.size() * 2).wait();
  }
}

void Model::calib_layer(const int32_t *tokens, int m, int layer, const CalibState *in, CalibState *out, CalibCapture *cap,
                        const CalibMoeHook *hook) {
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_layer needs expert TP (the many-row MoE)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_layer takes 1..prefill_chunk rows");
  if (layer < 0 || layer >= cfg_.layers) throw std::invalid_argument("qwen38 model: calib_layer: no such layer");
  if ((layer == 0) != (in == nullptr)) throw std::invalid_argument("qwen38 model: calib_layer: layer 0 starts from the embedding, others from `in`");
  if (in && (in->m != m || in->res.size() != static_cast<size_t>(m) * hs_.shape.width() ||
             in->inj.size() != static_cast<size_t>(m) * hs_.shape.streams || in->ym.size() != static_cast<size_t>(m) * cfg_.hidden))
    throw std::invalid_argument("qwen38 model: calib_layer: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_layer while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = layer != ps_.layer;
  CalibCapture local;
  try {
    pf_start(tokens, m, 0, {}, -1);
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    if (in) {
      calib_put_state(R.cs, *in, m, layer - 1);
      R.l = layer;
    }
    calib_layer_ = layer;
    calib_cap_ = cap ? cap : (hook ? &local : nullptr);
    calib_hook_ = hook;
    pf_layers(1);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    if (out) calib_get_state(R.cs[0], m, *out);
  } catch (...) {
    pf_skip_ple_ = false;
    calib_cap_ = nullptr;
    calib_hook_ = nullptr;
    calib_layer_ = -1;
    pf_run_.reset();
    throw;
  }
  calib_cap_ = nullptr;
  calib_hook_ = nullptr;
  calib_layer_ = -1;
  pf_run_.reset();
}

void Model::calib_final_state(const int32_t *tokens, int m, CalibState &out) {
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_final_state needs expert TP (the many-row MoE)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_final_state takes 1..prefill_chunk rows");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_final_state while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  try {
    pf_start(tokens, m, 0, {}, -1);
    PfRun &R = *pf_run_;
    pf_layers(cfg_.layers);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    calib_get_state(R.cs[0], m, out);
  } catch (...) {
    pf_run_.reset();
    throw;
  }
  pf_run_.reset();
}

// The drafter's layer (calib_layer_ == layers marks it for mtp_prefill_rows' capture points).
void Model::calib_mtp(const int32_t *tokens, int m, const CalibState &in, const int32_t *next, CalibState *out, CalibCapture *cap,
                      const CalibMoeHook *hook, std::vector<uint16_t> *head_in) {
  if (!mtp_) throw std::logic_error("qwen38 model: calib_mtp needs a drafter (ModelOptions::mtp_dir)");
  if (!ms_.shape.tp) throw std::logic_error("qwen38 model: calib_mtp needs expert TP (the many-row pass)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_mtp takes 1..prefill_chunk rows");
  if (in.m < m || in.res.size() != static_cast<size_t>(in.m) * hs_.shape.width() || in.inj.size() != static_cast<size_t>(in.m) * hs_.shape.streams ||
      in.ym.size() != static_cast<size_t>(in.m) * cfg_.hidden)
    throw std::invalid_argument("qwen38 model: calib_mtp: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_mtp while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = true;
  CalibCapture local;
  auto clear = [&] {
    pf_skip_ple_ = false;
    calib_cap_ = nullptr;
    calib_hook_ = nullptr;
    calib_layer_ = -1;
    pf_run_.reset();
  };
  try {
    pf_start(tokens, m, 0, {}, -1);  // the chunk's records (positions, slot 0); the embedding is unused
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    calib_put_state(R.cs, in, m, cfg_.layers - 1);
    R.l = cfg_.layers;
    calib_layer_ = cfg_.layers;
    calib_cap_ = cap ? cap : (hook ? &local : nullptr);
    calib_hook_ = hook;
    std::vector<k::HcState> ds;
    mtp_prefill_rows(m, R.pos0, R.cs, std::vector<int32_t>(next, next + m), &ds);
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
    if (out) calib_get_state(ds[0], m, *out);
    if (head_in) {  // the final mixer over every row (combines the pending MoE output)
      for (int c = 0; c < nc_; ++c) {
        Card &K = *cards_[static_cast<size_t>(c)];
        k::hc_mixer_rows(fab_.compute(c), hs_.shape, m, ds[static_cast<size_t>(c)], K.pf.ym, mtp_->cards[static_cast<size_t>(c)].fin, K.pf.hc, K.pf.xa);
      }
      head_in->resize(static_cast<size_t>(m) * cfg_.hidden);
      fab_.compute(1).wait();
      fab_.compute(0).memcpy(head_in->data(), cards_[0]->pf.xa, head_in->size() * 2).wait();
    }
  } catch (...) {
    clear();
    throw;
  }
  clear();
}

// The head on a CalibState after the last layer (pf_head_rows' path: final mixer over the rows, lm_head per group into
// pf.moe.y as bf16).
void Model::calib_logits(const int32_t *tokens, int m, const CalibState &in, const LogitSink &sink) {
  if (!ms_.shape.tp || !pf_logprob_rows()) throw std::logic_error("qwen38 model: calib_logits needs expert TP (the many-row head)");
  if (m < 1 || m > opt_.prefill_chunk) throw std::invalid_argument("qwen38 model: calib_logits takes 1..prefill_chunk rows");
  if (in.m < m || in.res.size() != static_cast<size_t>(in.m) * hs_.shape.width() || in.inj.size() != static_cast<size_t>(in.m) * hs_.shape.streams ||
      in.ym.size() != static_cast<size_t>(in.m) * cfg_.hidden)
    throw std::invalid_argument("qwen38 model: calib_logits: input state sizes");
  if (pf_run_) throw std::logic_error("qwen38 model: calib_logits while a prefill call is pending");
  use_slot(0);
  begin_sequence();
  pf_skip_ple_ = true;
  try {
    pf_start(tokens, m, 0, {}, -1);
    pf_skip_ple_ = false;
    PfRun &R = *pf_run_;
    calib_put_state(R.cs, in, m, cfg_.layers - 1);
    const int H = cfg_.hidden, V = head_->vocab_per_card();
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      k::HcState v = R.cs[static_cast<size_t>(c)];
      k::hc_mixer_rows(fab_.compute(c), hs_.shape, m, v, K.pf.ym, head_->final_weights(c), K.pf.hc, K.pf.xa);
    }
    const int G = std::min(cards_[0]->pf.lp_rows, cards_[static_cast<size_t>(nc_ - 1)]->pf.lp_rows);
    std::vector<uint16_t> half[kMaxCards], joined;
    for (int g0 = 0; g0 < m; g0 += G) {
      const int gr = std::min(G, m - g0);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(c);
        Card &K = *cards_[static_cast<size_t>(c)];
        auto *lg = reinterpret_cast<bf16 *>(K.pf.moe.y);
        k::pf_dense(q, gr, head_->lm_weights(c), K.pf.xa + static_cast<size_t>(g0) * H, H, k::PfOut{nullptr, lg, V});
        half[c].resize(static_cast<size_t>(gr) * V);
        q.memcpy(half[c].data(), lg, half[c].size() * 2);
      }
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
      joined.resize(static_cast<size_t>(gr) * nc_ * V);
      for (int r = 0; r < gr; ++r)
        for (int c = 0; c < nc_; ++c)
          std::memcpy(joined.data() + (static_cast<size_t>(r) * nc_ + c) * V, half[c].data() + static_cast<size_t>(r) * V, static_cast<size_t>(V) * 2);
      sink(g0, gr, joined.data());
    }
  } catch (...) {
    pf_skip_ple_ = false;
    pf_run_.reset();
    throw;
  }
  pf_run_.reset();
}

// Image input (set_vision).
void Model::set_vision(VisionStore *v) {
  if (v && v->cards() < static_cast<int>(fab_.size()))
    throw std::invalid_argument("qwen38 model: the image store holds rows on " + std::to_string(v->cards()) + " cards, the model gathers on " +
                                std::to_string(fab_.size()));
  vis_ = v;
  if (!v) {
    mrope_on_ = false;
    return;
  }
  if (mrope_on_) return;
  if (cfg_.mrope_section.size() != 3 || !cfg_.mrope_interleaved) {  // image rows by their 1-D position
    std::fprintf(stderr, "qwen38: image input without interleaved M-RoPE (rope_parameters has no mrope_section / mrope_interleaved): image rows "
                         "rope by sequence position\n");
    return;
  }
  if (2 * (cfg_.mrope_section[0] + cfg_.mrope_section[1] + cfg_.mrope_section[2]) != k::kQsaRot)
    throw std::invalid_argument("qwen38 model: mrope_section does not sum to half the rotary dims");
  for (int i = 0; i < 3; ++i) mrope_.sec[i] = cfg_.mrope_section[static_cast<size_t>(i)];
  // the table the rows are composed from (card 0's: every card holds the same), and each card's composed-rows buffer
  rope_host_.resize(static_cast<size_t>(rope_rows_) * k::kQsaRopeRow);
  fab_.compute(0).memcpy(rope_host_.data(), cards_[0]->rope, rope_host_.size() * 2).wait();
  mr_rows_host_.assign(static_cast<size_t>(kMrLead + pf_rows_) * k::kQsaRopeRow, 0);
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    void *p = fab_.alloc(static_cast<size_t>(c), mr_rows_host_.size() * 2);
    K.mem.push_back(p);
    K.pf.mrope_rows = static_cast<bf16 *>(p);
  }
  mrope_on_ = true;
}

// M-RoPE rows of the prompt call R (pos0, tokens) on slot sq: Mrope::row per row from the slot's delta, as the model's
// get_rope_index (text: P + delta on every axis; an image's token k: (s, s + k / gw, s + k % gw)). A call with no image
// row, whose first block opens on text too, ropes by records (kSegRope = tier + delta, the delta constant over the
// call): returns false. Otherwise composes every row, and the rows before pos0 that open its first block, into
// mr_rows_host_ and returns true. R gets each row's delta and the slot's positions after the call.
// Not covered: a decode / verify step that closes a block whose first token is an image row (a prompt ending less than
// four rows after an image, which the chat templates never do: their tail follows <|vision_end|>) ropes that block's
// compressed key as text at the slot's delta. The drafters (MTP slices, DFlash) rope by their own positions: their
// proposals only, the target verifies.
bool Model::pf_mrope_rows(PfRun &R, const Seq &sq) {
  using Thw = MropeState::Thw;
  R.mr_delta.clear();
  R.mr_after = sq.mrope;
  if (!mrope_on_) return false;
  const int m = R.m;
  if (m > pf_rows_) throw std::logic_error("qwen38 model: a prompt call past the M-RoPE rows buffer");
  const int32_t *ids = R.tokens.data();
  const int64_t P0 = R.pos0;
  const int lead = static_cast<int>(P0 % k::kQsaCompress);
  const auto is_text = [](const Thw &v) { return v[1] == v[0] && v[2] == v[0]; };
  bool any = false;
  for (int r = 0; r < m && !any; ++r) any = ids[r] >= cfg_.vocab;
  for (int j = 1; j <= lead && !any; ++j) any = !is_text(sq.mrope.before(P0 - j));
  MropeState &after = R.mr_after;
  after.end = P0 + m;
  // the positions after the call keep the last kQsaCompress rows: a short call's rows and the ones before it
  for (int j = 1; j <= k::kQsaCompress - std::min(m, k::kQsaCompress) && P0 - j >= 0; ++j) after.keep(P0 - j, sq.mrope.before(P0 - j));
  int64_t d = sq.mrope.delta;
  auto snap_at = [&](int64_t P) {  // the slot's positions before row P, for the armed snapshot
    if (P != capt_.pos) return;
    capt_.mrope = after;
    capt_.mrope.end = P;
    capt_.mrope.delta = d;
  };
  if (!any) {  // text from the slot's delta: the records rope it
    for (int r = 0; r < m; ++r) {
      snap_at(P0 + r);
      const int64_t p = P0 + r + d;
      after.keep(P0 + r, {p, p, p});
    }
    return false;
  }
  R.mr_lead = lead;
  R.mr_delta.resize(static_cast<size_t>(m));
  const uint16_t *table = rope_host_.data() + static_cast<size_t>(sq.rope_delta) * k::kQsaRopeRow;  // the slot's YaRN tier
  uint16_t *out = mr_rows_host_.data() + static_cast<size_t>(kMrLead) * k::kQsaRopeRow;
  for (int j = 1; j <= lead; ++j) mrope_.compose(table, k::kQsaRot, sq.mrope.before(P0 - j).data(), out - static_cast<ptrdiff_t>(j) * k::kQsaRopeRow);
  model::MropeImage im;
  for (int r = 0; r < m; ++r) {
    const int64_t P = P0 + r;
    snap_at(P);
    R.mr_delta[static_cast<size_t>(r)] = d;
    const bool img = ids[r] >= cfg_.vocab && vis_->image(ids[r], im);
    Thw thw{};
    model::Mrope::row(P, d, img ? &im : nullptr, img ? static_cast<int>(ids[r] - im.base) : 0, thw.data());
    // (every axis <= P: d <= 0, k / gw and k % gw <= k)
    if (std::ranges::min(thw) < 0 || sq.rope_delta + std::ranges::max(thw) >= rope_rows_)
      throw std::logic_error("qwen38 model: an M-RoPE position outside the rope table");
    mrope_.compose(table, k::kQsaRot, thw.data(), out + static_cast<size_t>(r) * k::kQsaRopeRow);
    after.keep(P, thw);
  }
  after.delta = d;
  return true;
}

const int32_t *Model::vis_map(const int32_t *tokens, int m, std::vector<int32_t> &buf) {
  if (!vis_) return tokens;
  buf.resize(static_cast<size_t>(m));
  vis_->prepare(tokens, m, buf.data());
  return buf.data();
}

void Model::embed_rows(sycl::queue &q, int c, const int32_t *ids, int rows, int streams, bf16 *out) {
  if (!vis_) {
    k::embed_gather(q, head_->embed_table(c), ids, rows, cfg_.hidden, streams, out);
    return;
  }
  k::embed_gather_ext(q, head_->embed_table(c), ids, rows, cfg_.hidden, streams, out, static_cast<const bf16 *>(vis_->pool(c)), static_cast<int32_t>(vis_->vocab()));
}

}  // namespace xenithium::arch::qwen38
