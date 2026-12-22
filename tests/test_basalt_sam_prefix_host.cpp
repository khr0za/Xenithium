// Host gate for Basalt Brief 4 (dual-order SAM drafter + hybrid DSpark + cold-start fix)
// and Brief 5 (DeepSeek-V4.1 prefix KvPages + prefix_anchor + RAM archive + mixed-load ITL guard).
// Runs entirely on host CPU (zero GPU commands).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/arch/deepseek41/prefix_cache.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/arch/deepseek41/serve.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/prefix_anchor.hpp"
#include "xenithium/core/suffix_drafter.hpp"

namespace core = xenithium::core;
namespace d = xenithium::arch::deepseek41;

namespace {

int g_pass = 0;
int g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (ok) ++g_pass;
  else ++g_fail;
}

constexpr int kVocab = 2048;
constexpr float kTopLogit = 9.0f;
constexpr uint64_t kSeed = 0x51a7c0ffee12345ull;

uint64_t mix_h(uint64_t h, int32_t tok) {
  h ^= static_cast<uint64_t>(tok) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdull;
}

int32_t pick_from(uint64_t h) {
  return 1 + static_cast<int32_t>((h >> 19) % static_cast<uint64_t>(kVocab - 1));
}

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, std::string> err;
  std::map<uint64_t, std::chrono::steady_clock::time_point> first_tok_at;
  std::map<uint64_t, std::vector<std::chrono::steady_clock::time_point>> tok_times;

  void on_events(const core::Event *e, size_t n) override {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      if (e[i].n > 0) {
        auto &v = toks[e[i].id];
        if (v.empty()) first_tok_at[e[i].id] = now;
        v.insert(v.end(), e[i].tokens, e[i].tokens + e[i].n);
        for (int k = 0; k < e[i].n; ++k) tok_times[e[i].id].push_back(now);
      }
      if (e[i].finish != core::Finish::none) {
        fin[e[i].id] = e[i].finish;
        err[e[i].id] = e[i].error;
      }
    }
    cv.notify_all();
  }

  bool wait_finished(size_t count, double sec = 20.0) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(sec), [&] { return fin.size() >= count; });
  }

  bool wait_tokens(uint64_t id, size_t count, double sec = 10.0) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(sec), [&] {
      auto it = toks.find(id);
      return it != toks.end() && it->second.size() >= count;
    });
  }
};

// =====================================================================================================================
// Part A: Dual-Order Suffix Automaton (SuffixDrafter) unit tests & 16K latency benchmark
// =====================================================================================================================

void test_sam_dual_order_8way_and_cursor() {
  core::SuffixDrafter sam;

  // Insert 8 distinct occurrences of 3-gram {10, 11, 12}: occurrence #4 has a 20-token prefix context
  // before {10, 11, 12} so backwards extension up to 64 tokens must pick occurrence #4, NOT the newest 3-gram!
  std::vector<int32_t> long_ctx(20);
  for (int i = 0; i < 20; ++i) long_ctx[static_cast<size_t>(i)] = 300 + i;

  for (int occ = 0; occ < 8; ++occ) {
    if (occ == 4) {
      sam.push(long_ctx.data(), long_ctx.size());
    } else {
      for (int j = 0; j < 6; ++j) sam.push(700 + occ * 10 + j);
    }
    sam.push(10);
    sam.push(11);
    sam.push(12);
    // Unique continuation per occurrence: 1000 + occ * 20 + k
    for (int k = 0; k < 16; ++k) sam.push(1000 + occ * 20 + k);
    sam.push(1900 + occ);
  }

  // Now replay the 20-token context + {10, 11, 12}
  sam.push(long_ctx.data(), long_ctx.size());
  sam.push(10);
  sam.push(11);
  sam.push(12);

  auto res = sam.propose(12);
  bool matched_occ4 = res.tokens.size() == 12 && res.match_len >= 23;
  for (int k = 0; k < 12 && matched_occ4; ++k) matched_occ4 &= (res.tokens[static_cast<size_t>(k)] == 1000 + 4 * 20 + k);
  expect(matched_occ4, "SAM 8-way dual-order picks longest backwards-extended match across 8 collisions");

  // Push first 4 predicted tokens and confirm O(1) sticky cursor continues the exact run without scanning
  for (int k = 0; k < 4; ++k) sam.push(1000 + 4 * 20 + k);
  auto res2 = sam.propose(8);
  bool cursor_ok = res2.from_cursor && res2.tokens.size() == 8;
  for (int k = 0; k < 8 && cursor_ok; ++k) cursor_ok &= (res2.tokens[static_cast<size_t>(k)] == 1000 + 4 * 20 + 4 + k);
  expect(cursor_ok, "SAM sticky cursor advances in O(1) across contiguous copied span");

  // Test 8-way recency tie-breaker across 12 occurrences of an identical 8-gram
  core::SuffixDrafter sam2;
  std::vector<int32_t> g8 = {41, 42, 43, 44, 45, 46, 47, 48};
  for (int occ = 0; occ < 12; ++occ) {
    sam2.push(900 + occ);  // unique sentinel so match_len is exactly 8
    sam2.push(g8.data(), g8.size());
    for (int k = 0; k < 6; ++k) sam2.push(1500 + occ * 10 + k);
  }
  sam2.push(999);
  sam2.push(g8.data(), g8.size());
  auto res3 = sam2.propose(6);
  bool recent_ok = res3.tokens.size() == 6 && res3.match_len == 8 && res3.tokens[0] == 1500 + 11 * 10;
  expect(recent_ok, "SAM 8-way eviction keeps recent entries and tie-breaks equal matches by recency");
}

void test_sam_propose_after_and_series() {
  core::SuffixDrafter sam;
  // Seed a 40-token span
  std::vector<int32_t> span(40);
  for (int i = 0; i < 40; ++i) span[static_cast<size_t>(i)] = 200 + i;
  sam.push(span.data(), span.size());
  sam.push(1999);
  // Push first 4 tokens of the span as the current suffix
  for (int i = 0; i < 4; ++i) sam.push(200 + i);

  // Neural drafter proposes 3 more tokens {204, 205, 206}, making a 7-token (>= 6) tail match
  std::vector<int32_t> neural = {204, 205, 206};
  auto pa = sam.propose_after(neural, 8, 6);
  bool pa_ok = pa.tokens.size() == 8 && pa.match_len >= 7;
  for (int i = 0; i < 8 && pa_ok; ++i) pa_ok &= (pa.tokens[static_cast<size_t>(i)] == 207 + i);
  expect(pa_ok, "SAM propose_after extends neural draft when virtual tail match >= 6");

  // Short tail match (< 6) must be rejected
  core::SuffixDrafter sam_short;
  sam_short.push(span.data(), span.size());
  sam_short.push(1888);
  sam_short.push(200);
  sam_short.push(201);
  std::vector<int32_t> short_neural = {202, 203};  // total match = 4 < 6
  auto pa_short = sam_short.propose_after(short_neural, 8, 6);
  expect(pa_short.tokens.empty(), "SAM propose_after rejects short virtual tail match < 6");

  // Periodic series: {7, 8, 9, 10} repeated 3 times
  core::SuffixDrafter sam_per;
  for (int r = 0; r < 3; ++r)
    for (int t : {7, 8, 9, 10}) sam_per.push(t);
  auto ps1 = sam_per.propose_series(6);
  const std::vector<int32_t> want_per = {7, 8, 9, 10, 7, 8};
  expect(ps1.from_series && ps1.tokens == want_per, "SAM propose_series extrapolates periodic pattern P=4");

  // Pure arithmetic progression: 100, 102, 104, 106, 108 -> 110, 112, 114, 116
  core::SuffixDrafter sam_arith;
  for (int t : {100, 102, 104, 106, 108}) sam_arith.push(t);
  auto ps2 = sam_arith.propose_series(4);
  const std::vector<int32_t> want_arith = {110, 112, 114, 116};
  expect(ps2.from_series && ps2.tokens == want_arith, "SAM propose_series extrapolates arithmetic progression");

  // Strided template counter: {50, 1, 51, 50, 2, 51, 50, 3, 51} -> {50, 4, 51, 50, 5, 51}
  core::SuffixDrafter sam_stride;
  for (int k = 1; k <= 3; ++k) {
    sam_stride.push(50);
    sam_stride.push(k);
    sam_stride.push(51);
  }
  auto ps3 = sam_stride.propose_series(6);
  const std::vector<int32_t> want_stride = {50, 4, 51, 50, 5, 51};
  expect(ps3.from_series && ps3.tokens == want_stride, "SAM propose_series extrapolates strided counter template");
}

void test_sam_launch_skip_and_cold_start() {
  core::SuffixDrafter sam;
  // Cold start: replaces_launch must be TRUE for match_len >= 16 (no 1.0 vs 4.0 dead zone)
  expect(sam.replaces_launch(16), "SAM cold start replaces_launch fires for match_len >= 16");
  expect(!sam.replaces_launch(15), "SAM replaces_launch requires match_len >= 16");
  expect(sam.expected_yield(10, 12) >= 6.0f, "SAM cold start expected_yield is competitive against neural drafter");

  // High acceptance maintains launch skip
  sam.observe(12, 12);
  expect(sam.replaces_launch(16) && sam.rate() >= 0.90f, "SAM maintains replaces_launch at >= 90% acceptance");

  // Poor acceptance disables launch skip (observe(proposed, accepted))
  sam.observe(12, 1);
  sam.observe(12, 1);
  expect(!sam.replaces_launch(20) && sam.rate() < 0.90f, "SAM disables replaces_launch when acceptance drops < 90%");
}

void test_sam_16k_latency_benchmark() {
  constexpr size_t kPromptLen = 16384;
  std::vector<int32_t> prompt(kPromptLen);
  uint64_t st = 0xfeedfacecafebeefull;
  for (size_t i = 0; i < kPromptLen; ++i) {
    // Mix repeated 128-token code blocks and unique tokens for realistic hash bucket load
    if (i >= 512 && (i % 512) < 128) {
      prompt[i] = prompt[i % 128];
    } else {
      st = mix_h(st, static_cast<int32_t>(i));
      prompt[i] = 1 + static_cast<int32_t>(st % 50000);
    }
  }

  core::SuffixDrafter sam;
  const auto t_idx0 = std::chrono::steady_clock::now();
  sam.push(prompt.data(), prompt.size());
  const double idx_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_idx0).count();

  // Warm 16 tokens matching an earlier span in the 16K prompt
  for (size_t i = 1000; i < 1016; ++i) sam.push(prompt[i]);

  constexpr int kIters = 400;
  std::vector<double> step_us;
  step_us.reserve(kIters);
  std::vector<int32_t> draft_tail(4);
  int hits = 0;

  for (int it = 0; it < kIters; ++it) {
    const int32_t next_tok = prompt[static_cast<size_t>(1016 + (it % 256))];
    for (int j = 0; j < 4; ++j) draft_tail[static_cast<size_t>(j)] = prompt[static_cast<size_t>(1017 + ((it + j) % 256))];

    const auto t0 = std::chrono::steady_clock::now();
    sam.push(next_tok);
    auto r1 = sam.propose(15);
    auto r2 = sam.propose_after(draft_tail, 8);
    if (r1.tokens.empty() && r2.tokens.empty()) (void)sam.propose_series(8);
    const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    step_us.push_back(dt);
    if (!r1.tokens.empty() || !r2.tokens.empty()) ++hits;
  }

  std::sort(step_us.begin(), step_us.end());
  const double median_us = step_us[step_us.size() / 2];
  const double p99_us = step_us[(step_us.size() * 99) / 100];
  std::printf("  [BENCH] SAM 16K prompt: index_16k=%.1f us (%.3f us/tok), step median=%.2f us, p99=%.2f us, hits=%d/%d\n",
              idx_us, idx_us / static_cast<double>(kPromptLen), median_us, p99_us, hits, kIters);
  expect(hits >= kIters / 2, "SAM 16K prompt benchmark produces matches on repeated spans");
  expect(median_us < 50.0 && p99_us < 50.0,
         "SAM 16K prompt O(1) push+propose+propose_after latency < 50 us (median & p99)");
}

// =====================================================================================================================
// Part B: BatchEngine SAM + Hybrid DSpark + Cold-Start + Sibling Branch Verification
// =====================================================================================================================

// Deterministic StepModel where target tokens can either copy a prompt slice (simulating RAG / code edit)
// or follow a deterministic hash chain, and neural draft behavior is directly controllable.
struct SpecFakeModel final : core::StepModel {
  struct SlotState {
    std::vector<int32_t> seq;
    uint64_t h = kSeed;
    std::vector<int32_t> orig_prompt;
    std::vector<float> probs;
  };

  int num_slots = 4;
  int64_t cap = 4096;
  int max_draft = 8;
  bool allow_sam_branch = true;
  bool neural_enabled = true;
  int neural_depth_cap = 8;        // cap neural draft depth (e.g., 3 to exercise propose_after)
  float neural_conf = 0.85f;       // confidence returned in draft_probs()
  bool neural_wrong = false;       // force wrong neural token to test SAM branch override
  int copy_off = 32;
  int copy_len = 48;
  int64_t copy_trigger_len = 500;  // prompts >= this length run in copy_from_prompt mode

  std::vector<SlotState> st;
  int32_t last_pf_pick = 1;
  std::vector<int32_t> last_picks;
  std::vector<int> last_seg_slots;
  std::vector<std::vector<std::vector<int32_t>>> last_seg_seqs;
  std::vector<std::vector<uint64_t>> last_seg_hs;

  std::atomic<int> draft_calls{0};
  std::atomic<int> verify_calls{0};
  std::atomic<int> verify_rows{0};
  std::atomic<int> tree_verify_calls{0};

  explicit SpecFakeModel(int nslots = 4) : num_slots(nslots), st(static_cast<size_t>(nslots)) {}

  int64_t vocab() const override { return kVocab; }
  int64_t capacity() const override { return cap; }
  int slots() const override { return num_slots; }
  int max_rows() const override { return std::max(num_slots * 16, 32); }
  int prefill_chunk() const override { return 1024; }
  int draft_depth(int sequences) const override {
    if (!neural_enabled) return 0;
    return sequences <= 1 ? max_draft : std::min(max_draft, 6);
  }
  bool verifies_trees(std::span<const int>, std::span<const int>) const override { return true; }
  bool supports_sam_branch() const override { return allow_sam_branch; }
  std::vector<float> draft_probs(int slot) const override { return st[static_cast<size_t>(slot)].probs; }

  int32_t next_target_token(const std::vector<int32_t> &seq, const std::vector<int32_t> &orig_prompt, uint64_t h) const {
    if (static_cast<int64_t>(orig_prompt.size()) >= copy_trigger_len) {
      const int64_t g = static_cast<int64_t>(seq.size()) - static_cast<int64_t>(orig_prompt.size());
      if (g >= 0 && g < copy_len && copy_off + g < static_cast<int64_t>(orig_prompt.size()))
        return orig_prompt[static_cast<size_t>(copy_off + g)];
    }
    return pick_from(h);
  }

  void write_logits(int32_t pick, float *out) const {
    for (int v = 0; v < kVocab; ++v) out[v] = -2.0f;
    out[pick] = kTopLogit;
    out[1 + (pick % (kVocab - 1))] = kTopLogit - 1.5f;
    out[1 + ((pick * 3) % (kVocab - 1))] = kTopLogit - 2.5f;
  }

  void begin(int slot) override {
    auto &s = st[static_cast<size_t>(slot)];
    s.seq.clear();
    s.h = kSeed;
    s.orig_prompt.clear();
    s.probs.clear();
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    auto &s = st[static_cast<size_t>(slot)];
    for (int i = 0; i < n; ++i) {
      s.seq.push_back(tokens[i]);
      s.h = mix_h(s.h, tokens[i]);
    }
    s.orig_prompt = s.seq;
    last_pf_pick = next_target_token(s.seq, s.orig_prompt, s.h);
  }

  int32_t prefill_pick() override { return last_pf_pick; }
  void prefill_logits(std::vector<float> &row) override {
    row.resize(kVocab);
    write_logits(last_pf_pick, row.data());
  }

  void step(const std::vector<int> &slots_in, const int32_t *tokens) override {
    last_picks.assign(slots_in.size(), 0);
    for (size_t i = 0; i < slots_in.size(); ++i) {
      auto &s = st[static_cast<size_t>(slots_in[i])];
      s.seq.push_back(tokens[i]);
      s.h = mix_h(s.h, tokens[i]);
      last_picks[i] = next_target_token(s.seq, s.orig_prompt, s.h);
    }
  }

  void picks(int rows, int32_t *out) override {
    for (int r = 0; r < rows; ++r) out[r] = last_picks[static_cast<size_t>(r)];
  }

  void logits(int rows, std::vector<float> &out) override {
    out.resize(static_cast<size_t>(rows) * kVocab);
    for (int r = 0; r < rows; ++r)
      write_logits(last_picks[static_cast<size_t>(r)], out.data() + static_cast<size_t>(r) * kVocab);
  }

  std::vector<int32_t> make_drafts(int slot, int32_t fed_tok, int depth) {
    auto &s = st[static_cast<size_t>(slot)];
    s.probs.clear();
    const int want = std::min(depth, neural_depth_cap);
    if (want <= 0) return {};
    ++draft_calls;
    std::vector<int32_t> sim_seq = s.seq;
    uint64_t sim_h = s.h;
    sim_seq.push_back(fed_tok);
    sim_h = mix_h(sim_h, fed_tok);
    std::vector<int32_t> res;
    res.reserve(static_cast<size_t>(want));
    for (int k = 0; k < want; ++k) {
      int32_t tok = next_target_token(sim_seq, s.orig_prompt, sim_h);
      if (neural_wrong) tok = 1 + ((tok + 77) % (kVocab - 1));
      res.push_back(tok);
      s.probs.push_back(neural_conf);
      sim_seq.push_back(tok);
      sim_h = mix_h(sim_h, tok);
    }
    return res;
  }

  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    (void)sequences;
    return make_drafts(slot, first, depth);
  }

  void verify(const std::vector<SpecSeg> &segs) override {
    ++verify_calls;
    last_picks.clear();
    last_seg_slots.clear();
    last_seg_seqs.clear();
    last_seg_hs.clear();
    for (const auto &seg : segs) {
      verify_rows += seg.rows;
      if (seg.parent != nullptr) ++tree_verify_calls;
      const auto &s = st[static_cast<size_t>(seg.slot)];
      std::vector<std::vector<int32_t>> row_seqs(static_cast<size_t>(seg.rows));
      std::vector<uint64_t> row_hs(static_cast<size_t>(seg.rows));
      for (int r = 0; r < seg.rows; ++r) {
        const int par = seg.parent ? seg.parent[r] : (r - 1);
        if (par < 0) {
          row_seqs[static_cast<size_t>(r)] = s.seq;
          row_hs[static_cast<size_t>(r)] = s.h;
        } else {
          row_seqs[static_cast<size_t>(r)] = row_seqs[static_cast<size_t>(par)];
          row_hs[static_cast<size_t>(r)] = row_hs[static_cast<size_t>(par)];
        }
        row_seqs[static_cast<size_t>(r)].push_back(seg.tokens[r]);
        row_hs[static_cast<size_t>(r)] = mix_h(row_hs[static_cast<size_t>(r)], seg.tokens[r]);
        last_picks.push_back(next_target_token(row_seqs[static_cast<size_t>(r)], s.orig_prompt, row_hs[static_cast<size_t>(r)]));
      }
      last_seg_slots.push_back(seg.slot);
      last_seg_seqs.push_back(std::move(row_seqs));
      last_seg_hs.push_back(std::move(row_hs));
    }
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    std::vector<std::vector<int32_t>> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      const int sl = last_seg_slots[i];
      auto &s = st[static_cast<size_t>(sl)];
      const int last_row = a[i].path ? a[i].path[a[i].n - 1] : (a[i].n - 1);
      s.seq = last_seg_seqs[i][static_cast<size_t>(last_row)];
      s.h = last_seg_hs[i][static_cast<size_t>(last_row)];
      if (a[i].depth > 0 && a[i].next != nullptr) {
        out[i] = make_drafts(sl, a[i].next[a[i].n - 1], a[i].depth);
      } else {
        s.probs.clear();
      }
    }
    return out;
  }
};

std::vector<int32_t> make_copy_prompt(int seed_tag, size_t len) {
  std::vector<int32_t> p(len);
  uint64_t h = kSeed ^ static_cast<uint64_t>(seed_tag * 9973);
  for (size_t i = 0; i < len; ++i) {
    h = mix_h(h, static_cast<int32_t>(i + 1));
    p[i] = 1 + static_cast<int32_t>(h % 1800);
  }
  // Place the last 20 tokens of the prompt equal to prompt[12..31] so SAM has an immediate 20-token
  // match at decode step 0 (realistic RAG / code continuation where the tail matches an earlier span).
  if (len >= 120) {
    for (size_t k = 0; k < 20; ++k) p[len - 20 + k] = p[12 + k];
  }
  return p;
}

std::vector<int32_t> run_one_fresh(core::StepModel &m, core::BatchConfig bc, const std::vector<int32_t> &prompt,
                                   const core::SamplingParams &sp, core::Stats *out_stats = nullptr) {
  core::BatchEngine eng(m, bc);
  Collect col;
  eng.start(&col);
  eng.submit(1, prompt, sp);
  const bool ok = col.wait_finished(1);
  if (out_stats) *out_stats = eng.stats();
  eng.stop();
  return ok ? col.toks[1] : std::vector<int32_t>{};
}

void test_batch_sam_cold_start_and_parity() {
  const auto prompt = make_copy_prompt(1, 600);
  core::SamplingParams greedy;
  greedy.temperature = 0.0f;
  greedy.max_tokens = 64;

  // Baseline: unspeculated
  std::vector<int32_t> ref_greedy;
  {
    SpecFakeModel m(2);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_greedy = run_one_fresh(m, bc, prompt, greedy);
  }

  // SAM + DSpark with cold start (neural drafter enabled, lookup=3 enabled)
  {
    SpecFakeModel m(2);
    m.neural_enabled = true;
    m.max_draft = 8;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    core::Stats st;
    const auto got = run_one_fresh(m, bc, prompt, greedy, &st);
    expect(got == ref_greedy && got.size() == 64, "BatchEngine SAM cold-start greedy output is bit-identical to baseline");
    expect(st.lookup_steps > 0, "BatchEngine SAM triggers immediately on cold start (no 1.0 vs 4.0 dead zone)");
    expect(m.draft_calls.load() < 6, "BatchEngine SAM launch-skip avoids redundant neural draft calls on long copied spans");
    expect(m.verify_calls.load() < 25, "BatchEngine SAM + DSpark greatly reduces verify steps on copied code/RAG prompt");
  }

  // Sampled (temperature > 0) lossless verification parity
  core::SamplingParams sampled;
  sampled.temperature = 0.75f;
  sampled.has_seed = true;
  sampled.seed = 424242;
  sampled.max_tokens = 48;
  std::vector<int32_t> ref_sampled;
  {
    SpecFakeModel m(2);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_sampled = run_one_fresh(m, bc, prompt, sampled);
  }
  {
    SpecFakeModel m(2);
    m.neural_enabled = true;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    const auto got = run_one_fresh(m, bc, prompt, sampled);
    expect(got == ref_sampled && got.size() == 48,
           "BatchEngine SAM preserves exact lossless rejection-sampling parity (temperature=0.75, fixed seed)");
  }
}

void test_batch_sam_per_slot_mixed_batch() {
  // 2 copying prompts (>= 500 tokens) + 2 novel prompts (< 500 tokens, hash-only, zero SAM match)
  const auto p_copy1 = make_copy_prompt(10, 560);
  const auto p_copy2 = make_copy_prompt(20, 580);
  const auto p_hash1 = make_copy_prompt(30, 120);
  const auto p_hash2 = make_copy_prompt(40, 140);
  const std::vector<std::vector<int32_t>> prompts = {p_copy1, p_hash1, p_copy2, p_hash2};

  core::SamplingParams greedy;
  greedy.temperature = 0.0f;
  greedy.max_tokens = 40;

  // Solo unspeculated references
  std::vector<std::vector<int32_t>> refs(4);
  for (size_t i = 0; i < 4; ++i) {
    SpecFakeModel m(1);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    refs[i] = run_one_fresh(m, bc, prompts[i], greedy);
  }

  // Run all 4 concurrently in B=4 batch
  SpecFakeModel m(4);
  m.neural_enabled = true;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 3;
  core::BatchEngine eng(m, bc);
  Collect col;
  eng.start(&col);
  for (int i = 0; i < 4; ++i) eng.submit(static_cast<uint64_t>(i + 1), prompts[static_cast<size_t>(i)], greedy);
  const bool done = col.wait_finished(4);
  const auto st = eng.stats();
  eng.stop();
  bool all_exact = done;
  for (int i = 0; i < 4 && all_exact; ++i) all_exact &= (col.toks[static_cast<uint64_t>(i + 1)] == refs[static_cast<size_t>(i)]);
  expect(all_exact, "BatchEngine B=4 mixed batch (2 copying + 2 novel) outputs match solo references bit-for-bit");
  expect(st.lookup_steps > 0 && m.draft_calls.load() > 0,
         "BatchEngine per-slot SAM serves copying slots without blocking neural drafting on novel slots");
}

void test_batch_sam_hybrid_propose_after_and_branch() {
  // Prompt whose last 4 tokens match prompt[28..31] (match_len = 4 < 16 -> no launch skip, neural runs!)
  // Neural drafter proposes 3 high-confidence tokens = prompt[32..34] -> virtual tail match = 7 >= 6
  // -> propose_after appends prompt[35..39] in the SAME verify window!
  std::vector<int32_t> prompt(540);
  uint64_t h = kSeed ^ 0xabcdef1234ull;
  for (size_t i = 0; i < prompt.size(); ++i) {
    h = mix_h(h, static_cast<int32_t>(i + 7));
    prompt[i] = 1 + static_cast<int32_t>(h % 1800);
  }
  for (size_t k = 0; k < 4; ++k) prompt[prompt.size() - 4 + k] = prompt[28 + k];

  core::SamplingParams greedy;
  greedy.temperature = 0.0f;
  greedy.max_tokens = 32;

  std::vector<int32_t> ref;
  {
    SpecFakeModel m(1);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref = run_one_fresh(m, bc, prompt, greedy);
  }

  // Case 1: High-confidence neural draft (depth capped at 3) extended by SAM propose_after -> > 4.5 tokens/step
  {
    SpecFakeModel m(1);
    m.neural_enabled = true;
    m.max_draft = 8;
    m.neural_depth_cap = 3;
    m.neural_conf = 0.85f;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    const auto got = run_one_fresh(m, bc, prompt, greedy);
    const double avg_tau = m.verify_calls.load() > 0 ? 32.0 / static_cast<double>(m.verify_calls.load()) : 0.0;
    expect(got == ref, "BatchEngine hybrid propose_after produces bit-identical output");
    expect(avg_tau > 4.5, "BatchEngine hybrid propose_after extends 3-token neural draft beyond neural cap (tau > 4.5)");
  }

  // Case 2: Neural drafter predicts wrong token while SAM has a short 4-token match (below replacement threshold,
  // so neural runs) -> BatchEngine injects a SAM sibling branch in the verify tree and target accepts SAM branch!
  {
    // Keep 4-token suffix match (neural runs as primary, SAM disagrees at index 0 -> injected as sibling leaf!)
    auto prompt_br = prompt;
    std::vector<int32_t> ref_br;
    {
      SpecFakeModel m(1);
      m.neural_enabled = false;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      ref_br = run_one_fresh(m, bc, prompt_br, greedy);
    }

    SpecFakeModel m(1);
    m.neural_enabled = true;
    m.allow_sam_branch = true;
    m.max_draft = 6;
    m.neural_depth_cap = 4;
    m.neural_wrong = true;  // neural branch is wrong at index 0, SAM branch is exact!
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    const auto got = run_one_fresh(m, bc, prompt_br, greedy);
    expect(got == ref_br, "BatchEngine hybrid SAM sibling tree branch maintains exact lossless output");
    expect(m.tree_verify_calls.load() > 0, "BatchEngine injects SAM sibling branch into verify tree when neural disagrees");
  }
}

// =====================================================================================================================
// Part C: DeepSeek-V4.1 Prefix Caching (Ds41KvPool + RamPrefixArchive + StepAdapter + prefix_anchor)
// =====================================================================================================================

void test_ds41_kv_pool_unit() {
  // Full TP pool (both r2 and r1)
  d::Ds41KvPool pool(4, 1024, /*shared=*/true, /*has_r2=*/true, /*has_r1=*/true);
  expect(pool.pool_tokens() == 4 * 1024 && pool.free_tokens() == 4 * 1024, "Ds41KvPool initial capacity matches 4 * 1024");
  expect(pool.reserve(0, 384), "Ds41KvPool reserves 384 tokens on slot 0");
  expect(pool.held_tokens(0) == 384 && pool.free_tokens() == 4 * 1024 - 384, "Ds41KvPool tracks held & free tokens");

  // CoW share [0, 256) from slot 0 into slot 1: ZERO extra physical pages consumed!
  const int64_t free_before = pool.free_tokens();
  expect(pool.share(1, 0, 256), "Ds41KvPool CoW share [0, 256) from slot 0 to slot 1 succeeds");
  expect(pool.free_tokens() == free_before, "Ds41KvPool CoW share consumes zero extra physical pages");
  expect(pool.page_r2(1, 0) == pool.page_r2(0, 0) && pool.page_r2(1, 1) == pool.page_r2(0, 1),
         "Ds41KvPool CoW share maps identical ratio-2 physical pages");
  expect(pool.page_r1(1, 0) == pool.page_r1(0, 0) && pool.page_r1(1, 3) == pool.page_r1(0, 3),
         "Ds41KvPool CoW share maps identical ratio-1 physical pages");

  // Unsharing logical page 1 on slot 1 allocates a new private page without mutating slot 0
  const int32_t old_p = pool.page_r2(1, 1);
  const auto copies = pool.unshare_r2(1, 1);
  expect(copies.size() == 1 && copies[0].first == old_p && copies[0].second == pool.page_r2(1, 1),
         "Ds41KvPool unshare_r2 returns exact (old_phys, new_phys) copy pair");
  expect(pool.page_r2(1, 1) != old_p && pool.page_r2(0, 1) == old_p,
         "Ds41KvPool unshare_r2 gives slot 1 a private page while slot 0 keeps original");

  pool.release(0);
  pool.release(1);
  expect(pool.free_tokens() == 4 * 1024, "Ds41KvPool releasing shared slots restores 100% free pages");

  // PP2 Stage 0 (r2-only) and Stage 1 (r1-only)
  d::Ds41KvPool pp_s0(2, 512, true, true, false);
  d::Ds41KvPool pp_s1(2, 512, true, false, true);
  expect(pp_s0.reserve(0, 256) && pp_s0.share(1, 0, 256) && pp_s0.page_r2(1, 1) == pp_s0.page_r2(0, 1),
         "Ds41KvPool PP2 Stage 0 (ratio-2 only) supports reserve and CoW share");
  expect(pp_s1.reserve(0, 256) && pp_s1.share(1, 0, 256) && pp_s1.page_r1(1, 3) == pp_s1.page_r1(0, 3),
         "Ds41KvPool PP2 Stage 1 (ratio-1 only) supports reserve and CoW share");
}

// Host fake of deepseek41::Model with full prefix-cache contract (Ds41KvPool + SnapRec + RamPrefixArchive)
// wired directly into real deepseek41::StepAdapter<FakePrefixDs41Model> + BatchEngine.
struct FakeDs41Config {
  int64_t vocab = kVocab;
};

struct FakePrefixDs41Model {
  static constexpr int kSlots = 2;
  static constexpr int64_t kCap = 2048;
  static constexpr int kRowsCap = 64;

  struct SnapRec {
    bool used = false;
    int64_t pos = 0;
    uint64_t h = kSeed;
    std::vector<int32_t> seq;
  };
  struct RamPayload {
    int64_t pos = 0;
    uint64_t h = kSeed;
    std::vector<int32_t> seq;
  };

  FakeDs41Config cfg;
  d::Ds41KvPool pool{kSlots, kCap, /*shared=*/true, /*has_r2=*/true, /*has_r1=*/true};
  d::RamPrefixArchive<RamPayload> ram{8, 16ull << 20};
  std::vector<SnapRec> snaps;
  int snap_cap = 16;

  int64_t pos[kSlots] = {};
  uint64_t h[kSlots] = {};
  std::vector<int32_t> seq[kSlots];
  bool begun[kSlots] = {};
  std::vector<int32_t> last_picks;

  int total_prefill_rows = 0;
  int snap_saves = 0, snap_restores = 0, snap_forks = 0;
  int ram_saves = 0, ram_restores = 0;
  int errors = 0;

  int slots() const { return kSlots; }
  int64_t capacity() const { return kCap; }
  const FakeDs41Config &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }

  void begin_sequence(int slot) {
    pos[slot] = 0;
    h[slot] = kSeed;
    seq[slot].clear();
    begun[slot] = true;
  }

  void step(const int32_t *t, int rows, int slot) {
    if (slot < 0 || slot >= kSlots || !begun[slot] || rows < 1 || rows > kRowsCap || pos[slot] + rows > kCap) ++errors;
    if (pool.held_tokens(slot) < pos[slot] + rows) ++errors;  // verify KvPages reservation invariant!
    total_prefill_rows += rows;
    last_picks.assign(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
      seq[slot].push_back(t[r]);
      h[slot] = mix_h(h[slot], t[r]);
      last_picks[static_cast<size_t>(r)] = pick_from(h[slot]);
    }
    pos[slot] += rows;
  }

  void step_slots(const int *slot, const int32_t *t, int n) {
    last_picks.assign(static_cast<size_t>(n), 0);
    for (int r = 0; r < n; ++r) {
      const int sl = slot[r];
      if (sl < 0 || sl >= kSlots || !begun[sl] || pos[sl] + 1 > kCap || pool.held_tokens(sl) < pos[sl] + 1) ++errors;
      seq[sl].push_back(t[r]);
      h[sl] = mix_h(h[sl], t[r]);
      last_picks[static_cast<size_t>(r)] = pick_from(h[sl]);
      ++pos[sl];
    }
  }

  std::vector<int32_t> tokens(int rows) {
    return std::vector<int32_t>(last_picks.begin(), last_picks.begin() + rows);
  }

  void logits(int rows, std::vector<float> &out) {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows; ++r) out[static_cast<size_t>(r) * kVocab + last_picks[static_cast<size_t>(r)]] = kTopLogit;
  }

  // Prefix-cache KvPages + snapshots + RAM archive contract (identical to deepseek41::Model)
  int64_t kv_pool_tokens() const { return pool.pool_tokens(); }
  int64_t kv_free_tokens() const { return pool.free_tokens(); }
  bool kv_reserve(int slot, int64_t tokens) { return pool.reserve(slot, tokens); }
  void kv_release(int slot) { pool.release(slot); }
  void kv_trim(int slot, int64_t tokens) { pool.trim(slot, tokens); }
  int64_t kv_held_tokens(int slot) const { return pool.held_tokens(slot); }
  bool kv_fork_shares() const { return pool.shared(); }

  int snap_capacity() const { return snap_cap; }
  uint64_t snap_host_bytes() const { return 1024 * 1024; }
  int snap_save(int slot) {
    int id = -1;
    for (size_t i = 0; i < snaps.size() && id < 0; ++i)
      if (!snaps[i].used) id = static_cast<int>(i);
    if (id < 0) {
      if (static_cast<int>(snaps.size()) >= snap_cap) return -1;
      snaps.emplace_back();
      id = static_cast<int>(snaps.size()) - 1;
    }
    auto &rec = snaps[static_cast<size_t>(id)];
    rec.used = true;
    rec.pos = pos[slot];
    rec.h = h[slot];
    rec.seq = seq[slot];
    ++snap_saves;
    return id;
  }
  void snap_free(int id) { snaps[static_cast<size_t>(id)].used = false; }
  void snap_restore(int slot, int id) {
    const auto &rec = snaps[static_cast<size_t>(id)];
    pos[slot] = rec.pos;
    h[slot] = rec.h;
    seq[slot] = rec.seq;
    begun[slot] = true;
    ++snap_restores;
  }
  void snap_fork(int dst, int src, int id) {
    const auto &rec = snaps[static_cast<size_t>(id)];
    if (!pool.share(dst, src, rec.pos)) throw std::logic_error("FakePrefixDs41Model: CoW share failed");
    pos[dst] = rec.pos;
    h[dst] = rec.h;
    seq[dst] = rec.seq;
    begun[dst] = true;
    ++snap_forks;
  }
  bool snap_live(int slot) const { return pos[slot] > 0; }
  void resume_sequence(int slot) { begun[slot] = true; }

  int ram_prefix_capacity() const { return ram.capacity(); }
  bool ram_prefix_save(int slot, int64_t p, std::span<const int32_t> tokens) {
    if (p <= 0 || p % d::kPrefixAlign != 0 || p > pos[slot] || static_cast<int64_t>(tokens.size()) != p) return false;
    uint64_t hh = kSeed;
    for (int32_t t : tokens) hh = mix_h(hh, t);
    // Verify consistency with slot's actual prefix history!
    if (!std::equal(tokens.begin(), tokens.end(), seq[slot].begin())) {
      ++errors;
      return false;
    }
    RamPayload pay{p, hh, std::vector<int32_t>(tokens.begin(), tokens.end())};
    if (ram.save(tokens, std::move(pay), tokens.size() * 64)) {
      ++ram_saves;
      return true;
    }
    return false;
  }
  int ram_prefix_find(std::span<const int32_t> tokens, int64_t min_tokens, int64_t &out_pos) const {
    return ram.find(tokens, min_tokens, d::kPrefixAlign, out_pos);
  }
  void ram_prefix_restore(int dst, int entry_id) {
    const auto *e = ram.get(entry_id);
    if (!e) throw std::logic_error("FakePrefixDs41Model: missing RAM entry");
    if (pool.held_tokens(dst) < e->payload.pos) ++errors;
    pos[dst] = e->payload.pos;
    h[dst] = e->payload.h;
    seq[dst] = e->payload.seq;
    begun[dst] = true;
    ++ram_restores;
  }
};

std::vector<int32_t> hash_reference(const std::vector<int32_t> &prompt, int n) {
  uint64_t hh = kSeed;
  for (int32_t t : prompt) hh = mix_h(hh, t);
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(pick_from(hh));
    hh = mix_h(hh, out.back());
  }
  return out;
}

void test_ds41_prefix_cache_end_to_end() {
  FakePrefixDs41Model fm;
  d::StepAdapter<FakePrefixDs41Model> adapter(fm, 512, {}, 128);
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_cache = true;
  bc.prefix_min_tokens = 128;
  bc.prefix_mark_min = 128;
  bc.prefix_fork_unshared = true;
  bc.prefix_share = false;
  core::BatchEngine eng(adapter, bc);
  Collect col;
  eng.start(&col);

  uint64_t next_id = 1;
  size_t done_target = 0;
  auto submit_and_wait = [&](const std::vector<int32_t> &p, const core::SamplingParams &sp) {
    const uint64_t id = next_id++;
    ++done_target;
    eng.submit(id, p, sp);
    col.wait_finished(done_target);
    return col.toks[id];
  };

  // Build system prompt A (384 tokens) + suffixes
  std::vector<int32_t> sys_a(384);
  for (size_t i = 0; i < sys_a.size(); ++i) sys_a[i] = 10 + static_cast<int32_t>((i * 17) % 900);
  auto make_prompt = [](const std::vector<int32_t> &prefix, int tag, size_t suf_len) {
    std::vector<int32_t> p = prefix;
    for (size_t i = 0; i < suf_len; ++i) p.push_back(1000 + tag * 50 + static_cast<int32_t>(i));
    return p;
  };

  core::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = 12;
  sp.prefix_mark = 384;

  // 1. Cold Turn 1: sys_a (384) + suffix1 (140) = 524 tokens
  const auto p1 = make_prompt(sys_a, 1, 140);
  const auto out1 = submit_and_wait(p1, sp);
  expect(out1 == hash_reference(p1, 12), "DS41 prefix cache Turn 1 cold output matches exact reference");
  expect(fm.snap_saves > 0, "DS41 prefix cache captures aligned snapshot at 384-token mark");

  // 2. Turn 2 hit (in-place): sys_a (384) + suffix2 (140) = 524 tokens -> should prefill ONLY 140 tokens!
  const int pf_before_t2 = fm.total_prefill_rows;
  const auto p2 = make_prompt(sys_a, 2, 140);
  const auto out2 = submit_and_wait(p2, sp);
  const int pf_t2 = fm.total_prefill_rows - pf_before_t2;
  expect(out2 == hash_reference(p2, 12), "DS41 prefix cache Turn 2 hit output is bit-identical to cold reference");
  expect(pf_t2 == 140, "DS41 prefix cache Turn 2 skips all 384 cached tokens (zero re-prefill)");

  // 3. Concurrent CoW fork: two requests sharing sys_a submitted together
  const int forks_before = fm.snap_forks;
  const auto p3a = make_prompt(sys_a, 3, 140);
  const auto p3b = make_prompt(sys_a, 4, 140);
  {
    const uint64_t id_a = next_id++;
    const uint64_t id_b = next_id++;
    done_target += 2;
    eng.submit(id_a, p3a, sp);
    eng.submit(id_b, p3b, sp);
    const bool ok = col.wait_finished(done_target);
    expect(ok && col.toks[id_a] == hash_reference(p3a, 12) && col.toks[id_b] == hash_reference(p3b, 12),
           "DS41 prefix cache concurrent CoW fork outputs match exact reference");
    expect(fm.snap_forks > forks_before, "DS41 prefix cache forks shared CoW KvPages for concurrent requests");
  }

  // 4. Evict sys_a from both VRAM slots using two unrelated prompts B and C -> triggers RAM archival!
  std::vector<int32_t> sys_b(384), sys_c(384);
  for (size_t i = 0; i < 384; ++i) {
    sys_b[i] = 200 + static_cast<int32_t>((i * 23) % 700);
    sys_c[i] = 300 + static_cast<int32_t>((i * 29) % 700);
  }
  const auto pb = make_prompt(sys_b, 5, 140);
  const auto pc = make_prompt(sys_c, 6, 140);
  {
    const uint64_t id_b = next_id++;
    const uint64_t id_c = next_id++;
    done_target += 2;
    eng.submit(id_b, pb, sp);
    eng.submit(id_c, pc, sp);
    const bool ok = col.wait_finished(done_target);
    expect(ok && col.toks[id_b] == hash_reference(pb, 12) && col.toks[id_c] == hash_reference(pc, 12),
           "DS41 prefix cache diverging prompts (miss + eviction) match exact reference");
  }
  expect(fm.ram_saves > 0, "DS41 prefix cache archives evicted VRAM prefix to host-RAM store");

  // 5. Re-submit sys_a + suffix7 -> VRAM holds B and C, so sys_a reloads from host-RAM archive with zero re-prefill!
  const int pf_before_ram = fm.total_prefill_rows;
  const int ram_rest_before = fm.ram_restores;
  const auto p_ram = make_prompt(sys_a, 7, 140);
  const auto out_ram = submit_and_wait(p_ram, sp);
  const int pf_ram = fm.total_prefill_rows - pf_before_ram;
  eng.stop();
  expect(out_ram == hash_reference(p_ram, 12), "DS41 host-RAM archive restore produces bit-identical output");
  expect(fm.ram_restores > ram_rest_before && pf_ram == 140,
         "DS41 host-RAM archive restores evicted 384-token prefix with zero re-prefill");
  expect(fm.errors == 0, "DS41 prefix cache end-to-end invariant check reports zero errors");
}

void test_prefix_anchor_bpe_respell() {
  // Synthetic byte-level BPE codec:
  //   - normal ASCII bytes encode as their byte id (1..127)
  //   - boundary pair "_s" merges into token 300 (simulating BPE boundary merge across prefix/suffix!)
  //   - special token "<|end|>" encodes as token 400 (is_special == true)
  core::PrefixAnchorCodec codec;
  codec.decode_piece = [](int32_t id, std::string &out) {
    if (id == 300) out += "_s";
    else if (id == 400) out += "<|end|>";
    else if (id > 0 && id < 128) out.push_back(static_cast<char>(id));
  };
  codec.encode = [](std::string_view sv) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < sv.size();) {
      if (sv.substr(i, 7) == "<|end|>") {
        ids.push_back(400);
        i += 7;
      } else if (i + 1 < sv.size() && sv[i] == '_' && sv[i + 1] == 's') {
        ids.push_back(300);
        i += 2;
      } else {
        ids.push_back(static_cast<unsigned char>(sv[i]));
        ++i;
      }
    }
    return ids;
  };
  codec.is_special = [](int32_t id) { return id == 400; };

  const std::string shared_prefix =
      "system: you are a precise assistant working on module compute_helper_value_";
  const std::string p1_text = shared_prefix + "alpha()<|end|>";
  const std::string p2_text = shared_prefix + "sum(x, y)<|end|>";  // '_' + 's' merges into token 300!

  const auto p1_toks = codec.encode(p1_text);
  const auto p2_toks = codec.encode(p2_text);
  const size_t raw_lcp = core::detail::token_lcp(p1_toks, p2_toks);

  core::PrefixAnchorCache cache(16);
  cache.record(p1_text, p1_toks);

  auto anchored = cache.respell(codec, p2_text, p2_toks, 16);
  std::string roundtrip;
  for (int32_t id : anchored.tokens) codec.decode_piece(id, roundtrip);

  expect(anchored.respelled && anchored.anchored_tokens == shared_prefix.size() && anchored.anchored_tokens > raw_lcp,
         "prefix_anchor respells boundary BPE merge to recover full cached prefix LCP");
  expect(roundtrip == p2_text, "prefix_anchor respelled tokens decode byte-for-byte identically to prompt text");

  // Safety: broken codec failing byte round-trip must be rejected cleanly
  core::PrefixAnchorCodec broken = codec;
  broken.encode = [](std::string_view) { return std::vector<int32_t>{'X', 'Y', 'Z'}; };
  auto rejected = cache.respell(broken, p2_text, p2_toks, 16);
  expect(!rejected.respelled && rejected.tokens == p2_toks,
         "prefix_anchor rejects respelling when byte round-trip verification fails");
}

// =====================================================================================================================
// Part D: Mixed-Load ITL Guard (Fixing 2,048-to-4,095 PP2 Stall + 50% Decode Floor + GapWarnings)
// =====================================================================================================================

struct ItlFakeModel final : core::StepModel {
  int num_slots = 2;
  int64_t cap = 8192;
  int chunk_rows = 4096;
  int align_rows = 2048;      // exact PP2 snap_align that caused the 2,048..4,095 stall
  double ms_per_1024_pf = 8.0;
  double ms_per_decode = 2.0;

  uint64_t h[2] = {};
  bool decoding[2] = {};      // true while slot is actively decoding (cleared once slot_dec_left hits 0)
  int slot_dec_left[2] = {-1, -1};  // optional remaining decode steps for slot (-1 = unlimited)
  int32_t last_pf_pick = 1;
  std::vector<int32_t> last_picks;

  std::mutex rec_mu;
  std::vector<int> idle_pf_calls;
  std::vector<int> mixed_pf_calls;
  int decode_calls_during_pf = 0;
  bool any_pf_in_progress = false;

  int64_t vocab() const override { return kVocab; }
  int64_t capacity() const override { return cap; }
  int slots() const override { return num_slots; }
  int max_rows() const override { return num_slots; }
  int prefill_chunk() const override { return chunk_rows; }
  int snap_align() const override { return align_rows; }

  void begin(int slot) override {
    h[slot] = kSeed;
    decoding[slot] = false;
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    const bool other_decoding = decoding[1 - slot];
    {
      std::lock_guard<std::mutex> lk(rec_mu);
      if (other_decoding) {
        mixed_pf_calls.push_back(n);
        any_pf_in_progress = true;
      } else {
        idle_pf_calls.push_back(n);
      }
    }
    const double sleep_ms = ms_per_1024_pf * (static_cast<double>(n) / 1024.0);
    if (sleep_ms > 0.2)
      std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(sleep_ms * 1000.0)));
    for (int i = 0; i < n; ++i) h[slot] = mix_h(h[slot], tokens[i]);
    last_pf_pick = pick_from(h[slot]);
  }

  int32_t prefill_pick() override { return last_pf_pick; }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(kVocab, 0.0f);
    row[static_cast<size_t>(last_pf_pick)] = kTopLogit;
  }

  void step(const std::vector<int> &slots_in, const int32_t *tokens) override {
    if (ms_per_decode > 0.2)
      std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(ms_per_decode * 1000.0)));
    std::lock_guard<std::mutex> lk(rec_mu);
    last_picks.assign(slots_in.size(), 0);
    for (size_t i = 0; i < slots_in.size(); ++i) {
      const int sl = slots_in[i];
      if (slot_dec_left[sl] > 0) --slot_dec_left[sl];
      decoding[sl] = slot_dec_left[sl] != 0;
      if (any_pf_in_progress) ++decode_calls_during_pf;
      h[sl] = mix_h(h[sl], tokens[i]);
      last_picks[i] = pick_from(h[sl]);
    }
  }

  void picks(int rows, int32_t *out) override {
    for (int r = 0; r < rows; ++r) out[r] = last_picks[static_cast<size_t>(r)];
  }

  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows; ++r)
      out[static_cast<size_t>(r) * kVocab + static_cast<size_t>(last_picks[static_cast<size_t>(r)])] = kTopLogit;
  }
};

void test_mixed_load_itl_guard() {
  ItlFakeModel fm;
  fm.ms_per_1024_pf = 16.0;
  fm.ms_per_decode = 1.0;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefill_stall_ms = 50;
  bc.itl_guard = true;
  bc.prefill_share = 0.50;
  bc.itl_max_prefill_rows = 1024;
  bc.itl_gap_warn_ms = 12.0;

  // Build prompts: a short active-decode prompt and a 3,297-token prompt (exact 2,048..4,095 PP2 stall regime!)
  std::vector<int32_t> p_long(3297);
  for (size_t i = 0; i < p_long.size(); ++i) p_long[i] = 1 + static_cast<int32_t>((i * 31) % 1500);
  std::vector<int32_t> p_dec(64);
  for (size_t i = 0; i < p_dec.size(); ++i) p_dec[i] = 1 + static_cast<int32_t>((i * 13) % 1500);

  // Step 1 (Idle): 3,297-token prompt runs unthrottled in one single call when nothing decodes
  {
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 4;
    const auto out = run_one_fresh(fm, bc, p_long, sp);
    expect(out == hash_reference(p_long, 4), "ITL guard idle 3,297-token prefill matches exact reference");
    expect(fm.idle_pf_calls.size() == 1 && fm.idle_pf_calls[0] == 3297,
           "ITL guard keeps full unthrottled 3,297-row prefill when no decode stream is active");
  }

  // Step 2 (Mixed load): start active decode stream, wait for first decode token, then inject 3,297-token prompt!
  {
    core::BatchEngine eng(fm, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp_dec;
    sp_dec.temperature = 0.0f;
    // Stay actively decoding across all ~14 256-token mixed prefill chunks of 3,297 tokens (~52 decode steps at 50% share).
    sp_dec.max_tokens = 96;
    fm.slot_dec_left[0] = sp_dec.max_tokens - 1;
    eng.submit(1, p_dec, sp_dec);
    const bool started = col.wait_tokens(1, 3);
    expect(started, "ITL guard active decode stream started before mixed prefill arrives");

    core::SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 4;
    eng.submit(2, p_long, sp_long);
    const bool done = col.wait_finished(1, 20.0) && col.wait_finished(2, 20.0);

    int max_mixed_pf = 0;
    for (int r : fm.mixed_pf_calls) max_mixed_pf = std::max(max_mixed_pf, r);
    const auto itl = eng.itl_stats();
    eng.stop();
    std::printf("  [ITL] mixed_pf_calls=%zu max_mixed_pf=%d pf_clamped=%llu pf_holds=%llu dec_interleaved=%d max_gap=%.1f ms\n",
                fm.mixed_pf_calls.size(), max_mixed_pf,
                static_cast<unsigned long long>(itl.pf_clamped_calls),
                static_cast<unsigned long long>(itl.pf_holds),
                fm.decode_calls_during_pf, itl.max_gap_ms);

    expect(done && col.toks[1] == hash_reference(p_dec, 96) && col.toks[2] == hash_reference(p_long, 4),
           "ITL guard mixed-load decode and 3,297-token prefill produce exact reference outputs");
    expect(!fm.mixed_pf_calls.empty() && max_mixed_pf <= 256,
           "ITL guard enforces hard 256-token mixed-load prefill chunk cap (eliminates 2,048..4,095 PP2 stall)");
    expect(itl.pf_clamped_calls > 0 && itl.pf_holds > 0,
           "ITL guard enforces 50% decode share credit holds and records clamped prefill slices");
    expect(fm.decode_calls_during_pf >= 3,
           "ITL guard interleaves decode steps smoothly while long prefill runs");
  }

  // Step 3: GapWarnings attribution when a mixed-load prefill slice exceeds itl_gap_warn_ms
  {
    ItlFakeModel slow_fm;
    slow_fm.ms_per_1024_pf = 96.0;  // 128 rows -> 12 ms and 256 rows -> 24 ms, both > 10 ms threshold
    slow_fm.ms_per_decode = 1.0;
    core::BatchConfig bc2 = bc;
    bc2.itl_gap_warn_ms = 10.0;
    core::BatchEngine eng2(slow_fm, bc2);
    Collect col;
    eng2.start(&col);

    core::SamplingParams sp_dec;
    sp_dec.temperature = 0.0f;
    sp_dec.max_tokens = 64;
    slow_fm.slot_dec_left[0] = sp_dec.max_tokens - 1;
    eng2.submit(1, p_dec, sp_dec);
    col.wait_tokens(1, 2);

    core::SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 2;
    eng2.submit(2, p_long, sp_long);
    col.wait_finished(1, 20.0);
    col.wait_finished(2, 20.0);

    const auto itl2 = eng2.itl_stats();
    eng2.stop();
    expect(itl2.warn_prefill > 0 && itl2.max_gap_ms >= 10.0,
           "ITL guard GapWarnings attributes long inter-token decode gap to prefill");
  }

  // Step 4 (Phase 13B regression): prefill_share=0.50 with prefill_stall_ms=0 (itl_guard=false)
  // still enforces the hard 256-token mixed prefill cap while keeping idle cold prefill at full chunk.
  {
    ItlFakeModel fm_share;
    fm_share.ms_per_1024_pf = 16.0;
    fm_share.ms_per_decode = 1.0;
    core::BatchConfig bc_share;
    bc_share.eos_ids = {0};
    bc_share.log_interval_s = 0;
    bc_share.prefill_stall_ms = 0;
    bc_share.itl_guard = false;
    bc_share.prefill_share = 0.50;

    core::BatchEngine eng(fm_share, bc_share);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp_dec;
    sp_dec.temperature = 0.0f;
    sp_dec.max_tokens = 96;
    fm_share.slot_dec_left[0] = sp_dec.max_tokens - 1;
    eng.submit(1, p_dec, sp_dec);
    col.wait_tokens(1, 3);

    core::SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 4;
    eng.submit(2, p_long, sp_long);
    const bool done = col.wait_finished(1, 20.0) && col.wait_finished(2, 20.0);
    const auto itl_sh = eng.itl_stats();
    eng.stop();

    int max_sh_pf = 0;
    for (int r : fm_share.mixed_pf_calls) max_sh_pf = std::max(max_sh_pf, r);
    expect(done && col.toks[1] == hash_reference(p_dec, 96) && col.toks[2] == hash_reference(p_long, 4),
           "P7-A prefill_share=0.50 mixed prefill preserves exact reference outputs");
    expect(!fm_share.mixed_pf_calls.empty() && max_sh_pf <= 256 && itl_sh.pf_holds > 0 &&
               fm_share.decode_calls_during_pf >= 5,
           "P7-A prefill_share=0.50 enforces <= 256-row chunks and smooth decode interleaving even with stall_ms=0");
  }
}

// =====================================================================================================================
// Part E: P5-E Grammar-Aware Draft Pruning (#31) & Zero-Pad Heterogeneous Multi-Slot BatchEngine (#49, #50, 64-row)
// =====================================================================================================================

// Deterministic cyclic JSON/tool-call grammar constraint:
//   state 0: uniquely forced token kTokOpen  ('{')
//   state 1: uniquely forced token kTokKey   ('"tool":')
//   state 2: branching choice {kTokValA, kTokValB} ('"search"' | '"calc"')
//   state 3: uniquely forced token kTokClose ('}') -> wraps to state 0
struct JsonCycleConstraint final : core::TokenConstraint {
  static constexpr int32_t kTokOpen = 11;
  static constexpr int32_t kTokKey = 22;
  static constexpr int32_t kTokValA = 33;
  static constexpr int32_t kTokValB = 44;
  static constexpr int32_t kTokClose = 55;

  int vocab = kVocab;
  int state = 0;
  std::vector<uint64_t> mask;

  explicit JsonCycleConstraint(int v = kVocab) : vocab(v), mask(static_cast<size_t>((v + 63) / 64), 0) {}

  void set_bit(int32_t tok) {
    if (tok >= 0 && tok < vocab) mask[static_cast<size_t>(tok) >> 6] |= 1ull << static_cast<unsigned>(tok & 63);
  }

  const uint64_t *allowed() override {
    std::fill(mask.begin(), mask.end(), 0ull);
    switch (state % 4) {
      case 0: set_bit(kTokOpen); break;
      case 1: set_bit(kTokKey); break;
      case 2:
        set_bit(kTokValA);
        set_bit(kTokValB);
        break;
      default: set_bit(kTokClose); break;
    }
    return mask.data();
  }

  void accept(int32_t token) override {
    (void)token;
    state = (state + 1) % 4;
  }
};

struct JsonCycleSpec final : core::ConstraintSpec {
  int vocab = kVocab;
  explicit JsonCycleSpec(int v = kVocab) : vocab(v) {}
  std::unique_ptr<core::TokenConstraint> start() const override {
    return std::make_unique<JsonCycleConstraint>(vocab);
  }
};

// Pure multi-choice grammar (zero forced tokens): allows only {33, 44} at every step.
struct ChoiceOnlyConstraint final : core::TokenConstraint {
  std::vector<uint64_t> mask;
  explicit ChoiceOnlyConstraint(int v = kVocab) : mask(static_cast<size_t>((v + 63) / 64), 0ull) {
    mask[33 >> 6] |= 1ull << (33 & 63);
    mask[44 >> 6] |= 1ull << (44 & 63);
  }
  const uint64_t *allowed() override { return mask.data(); }
  void accept(int32_t) override {}
};

struct ChoiceOnlySpec final : core::ConstraintSpec {
  int vocab = kVocab;
  explicit ChoiceOnlySpec(int v = kVocab) : vocab(v) {}
  std::unique_ptr<core::TokenConstraint> start() const override {
    return std::make_unique<ChoiceOnlyConstraint>(vocab);
  }
};

void test_p5e_grammar_draft_pruning_and_forced_tokens() {
  // 1. Direct unit checks: tail-word masking (non-multiple-of-64 vocab = 1000), chain pruning,
  //    forced-token substitution/chaining, and beam-tree branch pruning.
  {
    std::vector<uint64_t> tail_mask(static_cast<size_t>((1000 + 63) / 64), 0ull);
    tail_mask[static_cast<size_t>(1000 / 64)] = ~0ull << (1000 & 63);  // only phantom bits >= vocab set
    tail_mask[0] = 1ull << 7;  // unique real token 7
    const auto sum = d::inspect_grammar_mask(tail_mask.data(), 1000, 9);
    expect(!sum.unconstrained && !sum.token_allowed && sum.forced_token == 7,
           "P5-E grammar mask: ignores phantom bits >= vocab on non-64-aligned vocabularies");
  }

  auto spec = std::make_shared<JsonCycleSpec>(kVocab);
  {
    // Advance live constraint to branching state 2 ({kTokValA, kTokValB} allowed).
    auto live = spec->start();
    const std::vector<int32_t> emitted = {JsonCycleConstraint::kTokOpen, JsonCycleConstraint::kTokKey};
    for (int32_t t : emitted) live->accept(t);

    // Case A: illegal draft at branching state 2 -> entire dead chain pruned immediately.
    std::vector<int32_t> bad_chain = {999, 1001, 1002};
    std::vector<float> bad_conf = {0.9f, 0.8f, 0.7f};
    const auto st_bad = d::prune_draft_chain_grammar(bad_chain, *live, spec.get(), emitted, kVocab, 5, &bad_conf);
    expect(bad_chain.empty() && bad_conf.empty() && st_bad.kept == 0 && st_bad.pruned == 3 && st_bad.forced == 0,
           "P5-E grammar prune: drops entire dead draft chain when draft[0] is illegal at a multi-choice state");

    // Case B: legal draft[0] = kTokValA, illegal draft[1] = 888 at forced state 3 ->
    // keeps kTokValA and replaces dead tail with forced chain {kTokClose, kTokOpen, kTokKey}!
    std::vector<int32_t> mix_chain = {JsonCycleConstraint::kTokValA, 888, 777};
    const auto st_mix = d::prune_draft_chain_grammar(mix_chain, *live, spec.get(), emitted, kVocab, 5);
    const std::vector<int32_t> want_mix = {JsonCycleConstraint::kTokValA, JsonCycleConstraint::kTokClose,
                                           JsonCycleConstraint::kTokOpen, JsonCycleConstraint::kTokKey};
    expect(mix_chain == want_mix && st_mix.pruned == 2 && st_mix.forced == 3,
           "P5-E grammar prune: trims illegal suffix and chains uniquely forced JSON syntax tokens");

    // Case C: MarkovBeamTree branch pruning keeps legal branch and removes illegal branch + its child.
    d::spark::MarkovBeamTree tree{};
    tree.count = 5;
    tree.ids[0] = JsonCycleConstraint::kTokKey;
    tree.parent[0] = -1;
    tree.ids[1] = JsonCycleConstraint::kTokValA;  // legal depth 1
    tree.parent[1] = 0;
    tree.ids[2] = 777;                            // illegal depth 1
    tree.parent[2] = 0;
    tree.ids[3] = JsonCycleConstraint::kTokClose; // legal child of node 1
    tree.parent[3] = 1;
    tree.ids[4] = JsonCycleConstraint::kTokClose; // descendant of pruned node 2 -> must be pruned too
    tree.parent[4] = 2;
    d::NativeTreeMask::build_unchecked(tree.parent, tree.count, tree.mask);
    const int pruned_nodes = d::prune_beam_tree_grammar(tree, *live, spec.get(), emitted, kVocab);
    expect(pruned_nodes == 2 && tree.count == 3 && tree.ids[1] == JsonCycleConstraint::kTokValA &&
               tree.ids[2] == JsonCycleConstraint::kTokClose && tree.parent[2] == 1,
           "P5-E grammar tree prune: removes illegal beam branches and descendants while keeping valid paths");
  }

  // 2. End-to-end BatchEngine constrained decoding: lossless parity (greedy + sampled) AND
  //    guaranteed zero wasted verify rows on illegal drafts + strong step reduction via forced tokens.
  std::vector<int32_t> prompt(64);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 100 + static_cast<int32_t>(i);

  // Greedy baseline (unspeculated) vs speculated with wrong drafter.
  core::SamplingParams sp_greedy;
  sp_greedy.temperature = 0.0f;
  sp_greedy.max_tokens = 24;
  sp_greedy.constraint = spec;

  std::vector<int32_t> ref_greedy;
  {
    SpecFakeModel m(1);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_greedy = run_one_fresh(m, bc, prompt, sp_greedy);
  }
  {
    SpecFakeModel m(1);
    m.neural_enabled = true;
    m.max_draft = 6;
    m.neural_wrong = true;  // proposes grammar-illegal tokens at every step!
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    const auto got = run_one_fresh(m, bc, prompt, sp_greedy);
    // Without grammar pruning, wrong drafts waste 6 verify rows on every step (23 steps * 7 = 161 rows).
    // With grammar pruning + forced-token chaining, forced transitions collapse into ~6-8 verify calls!
    expect(got == ref_greedy && got.size() == 24,
           "P5-E BatchEngine grammar pruning: greedy constrained output is bit-identical to unspeculated baseline");
    expect(m.verify_calls.load() <= 10 && m.verify_rows.load() <= 36,
           "P5-E BatchEngine grammar pruning: eliminates dead illegal drafts and collapses forced JSON tokens");
  }

  // Stochastic sampled (temperature > 0, fixed seed) lossless parity under grammar pruning.
  core::SamplingParams sp_samp;
  sp_samp.temperature = 0.7f;
  sp_samp.has_seed = true;
  sp_samp.seed = 99123;
  sp_samp.max_tokens = 24;
  sp_samp.constraint = spec;

  std::vector<int32_t> ref_samp;
  {
    SpecFakeModel m(1);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_samp = run_one_fresh(m, bc, prompt, sp_samp);
  }
  {
    SpecFakeModel m(1);
    m.neural_enabled = true;
    m.max_draft = 6;
    m.neural_wrong = true;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    const auto got = run_one_fresh(m, bc, prompt, sp_samp);
    expect(got == ref_samp && got.size() == 24 && m.verify_calls.load() <= 10,
           "P5-E BatchEngine grammar pruning: sampled constrained output preserves bit-exact parity with fewer steps");
  }

  // Pure multi-choice constraint (zero forced tokens) with illegal drafter: every dead draft is pruned to 0!
  auto choice_spec = std::make_shared<ChoiceOnlySpec>(kVocab);
  core::SamplingParams sp_choice;
  sp_choice.temperature = 0.0f;
  sp_choice.max_tokens = 24;
  sp_choice.constraint = choice_spec;
  std::vector<int32_t> ref_choice;
  {
    SpecFakeModel m(1);
    m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_choice = run_one_fresh(m, bc, prompt, sp_choice);
  }
  {
    struct ChoiceCheckModel final : core::StepModel {
      SpecFakeModel inner{1};
      int illegal_drafts_verified = 0;
      ChoiceCheckModel() {
        inner.neural_enabled = true;
        inner.max_draft = 6;
        inner.neural_wrong = true;
      }
      int64_t vocab() const override { return inner.vocab(); }
      int64_t capacity() const override { return inner.capacity(); }
      int slots() const override { return inner.slots(); }
      int max_rows() const override { return inner.max_rows(); }
      int prefill_chunk() const override { return inner.prefill_chunk(); }
      int draft_depth(int s) const override { return inner.draft_depth(s); }
      void begin(int slot) override { inner.begin(slot); }
      void prefill(int slot, const int32_t *t, int n, int32_t nx) override { inner.prefill(slot, t, n, nx); }
      int32_t prefill_pick() override { return inner.prefill_pick(); }
      void prefill_logits(std::vector<float> &r) override { inner.prefill_logits(r); }
      void step(const std::vector<int> &s, const int32_t *t) override { inner.step(s, t); }
      void picks(int rows, int32_t *out) override { inner.picks(rows, out); }
      void logits(int rows, std::vector<float> &out) override { inner.logits(rows, out); }
      std::vector<int32_t> first_drafts(int sl, int32_t f, int d, int s) override { return inner.first_drafts(sl, f, d, s); }
      void verify(const std::vector<SpecSeg> &segs) override {
        for (const auto &g : segs)
          for (int r = 1; r < g.rows; ++r)
            if (g.tokens[r] != 33 && g.tokens[r] != 44) ++illegal_drafts_verified;
        inner.verify(segs);
      }
      std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override { return inner.accept(a); }
    } m;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    const auto got = run_one_fresh(m, bc, prompt, sp_choice);
    expect(got == ref_choice && got.size() == 24 && m.illegal_drafts_verified == 0 && m.inner.verify_rows.load() <= 28,
           "P5-E BatchEngine grammar pruning: zero illegal draft rows verified on multi-choice grammar");
  }
}

// 16-slot heterogeneous zero-pad StepModel opting into BatchEngine's P5-E BatchWindow (#49) + U(R) cost (#50).
struct HetWindowFakeModel final : core::StepModel {
  SpecFakeModel inner;
  d::DraftCostNNLS cost{1.0, 8.5, 0.18, 0.12};
  int max_step_rows = 0;
  int max_distinct_widths = 0;
  int multi_width_steps = 0;
  int copy_slot_rows = 0;
  int copy_slot_steps = 0;
  int novel_slot_rows = 0;
  int novel_slot_steps = 0;
  int errors = 0;

  explicit HetWindowFakeModel(int nslots = 16) : inner(nslots) {
    inner.max_draft = 6;
    inner.neural_depth_cap = 5;
  }

  int64_t vocab() const override { return inner.vocab(); }
  int64_t capacity() const override { return inner.capacity(); }
  int slots() const override { return inner.slots(); }
  int max_rows() const override { return 16 * 8; }
  int seg_rows_max() const override { return 8; }
  int step_rows_at(int sequences) const override { return std::min(64, std::max(sequences, sequences * 6)); }
  int prefill_chunk() const override { return inner.prefill_chunk(); }
  int draft_depth(int sequences) const override { return sequences <= 1 ? 5 : sequences <= 8 ? 3 : 2; }
  int layout_depth(int) const override { return 5; }
  bool unequal_segments() const override { return true; }
  bool unequal_classes() const override { return true; }
  std::vector<RowClasses> conf_layouts(int sequences) const override {
    if (sequences == 0) return {RowClasses{0, 0, 0}};
    return {};
  }
  double spec_cost(int sequences, int rows) const override {
    return cost.predict_ms(d::coarse_step_bucket(sequences * rows, 64));
  }
  double spec_cost_rows(int, int rows, bool drafting) const override {
    return cost.predict_ms(d::coarse_step_bucket(rows, 64)) + (drafting ? 0.4 : 0.0);
  }
  std::vector<float> draft_probs(int slot) const override { return inner.draft_probs(slot); }

  void begin(int slot) override { inner.begin(slot); }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override { inner.prefill(slot, tokens, n, next); }
  int32_t prefill_pick() override { return inner.prefill_pick(); }
  void prefill_logits(std::vector<float> &row) override { inner.prefill_logits(row); }
  void step(const std::vector<int> &s, const int32_t *t) override { inner.step(s, t); }
  void picks(int rows, int32_t *out) override { inner.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { inner.logits(rows, out); }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    // Low-acceptance slots (prompts < 500) produce mismatched drafts after index 0.
    inner.neural_wrong = static_cast<int64_t>(inner.st[static_cast<size_t>(slot)].orig_prompt.size()) < inner.copy_trigger_len;
    return inner.first_drafts(slot, first, depth, sequences);
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    int total = 0;
    std::vector<int> widths;
    for (const auto &g : segs) {
      total += g.rows;
      widths.push_back(g.rows);
      const bool is_copy = static_cast<int64_t>(inner.st[static_cast<size_t>(g.slot)].orig_prompt.size()) >= inner.copy_trigger_len;
      if (is_copy) {
        copy_slot_rows += g.rows;
        ++copy_slot_steps;
      } else {
        novel_slot_rows += g.rows;
        ++novel_slot_steps;
      }
    }
    if (total > 64) ++errors;
    max_step_rows = std::max(max_step_rows, total);
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
    max_distinct_widths = std::max(max_distinct_widths, static_cast<int>(widths.size()));
    if (widths.size() >= 2 && segs.size() >= 4) ++multi_width_steps;
    inner.verify(segs);
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    // Vary neural accuracy per slot so hot SAM/copy slots accept deeply while novel slots reject.
    std::vector<std::vector<int32_t>> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      const int sl = inner.last_seg_slots[i];
      auto &s = inner.st[static_cast<size_t>(sl)];
      const int last_row = a[i].path ? a[i].path[a[i].n - 1] : (a[i].n - 1);
      s.seq = inner.last_seg_seqs[i][static_cast<size_t>(last_row)];
      s.h = inner.last_seg_hs[i][static_cast<size_t>(last_row)];
      if (a[i].depth > 0 && a[i].next != nullptr) {
        inner.neural_wrong = static_cast<int64_t>(s.orig_prompt.size()) < inner.copy_trigger_len;
        out[i] = inner.make_drafts(sl, a[i].next[a[i].n - 1], a[i].depth);
      } else {
        s.probs.clear();
      }
    }
    return out;
  }
};

void test_p5e_zero_pad_het_batch_engine() {
  // B=8 mixed batch: 4 high-accept copying prompts + 4 low-accept novel prompts on a 64-row step budget.
  std::vector<std::vector<int32_t>> prompts;
  for (int i = 0; i < 4; ++i) prompts.push_back(make_copy_prompt(50 + i, 540 + i * 8));
  for (int i = 0; i < 4; ++i) prompts.push_back(make_copy_prompt(80 + i, 120 + i * 8));

  core::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = 48;

  std::vector<std::vector<int32_t>> refs(8);
  for (size_t i = 0; i < 8; ++i) {
    SpecFakeModel ref_m(1);
    ref_m.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    refs[i] = run_one_fresh(ref_m, bc, prompts[i], sp);
  }

  HetWindowFakeModel hm(8);
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 3;
  bc.prefill_cohort = true;
  core::BatchEngine eng(hm, bc);
  Collect col;
  for (int i = 0; i < 8; ++i) eng.submit(static_cast<uint64_t>(i + 1), prompts[static_cast<size_t>(i)], sp);
  eng.start(&col);
  const bool done = col.wait_finished(8);
  eng.stop();

  const double copy_avg_rows = hm.copy_slot_steps > 0 ? static_cast<double>(hm.copy_slot_rows) / hm.copy_slot_steps : 0.0;
  const double novel_avg_rows = hm.novel_slot_steps > 0 ? static_cast<double>(hm.novel_slot_rows) / hm.novel_slot_steps : 0.0;
  bool exact = done && hm.errors == 0;
  for (int i = 0; i < 8 && exact; ++i) exact &= (col.toks[static_cast<uint64_t>(i + 1)] == refs[static_cast<size_t>(i)]);
  expect(exact, "P5-E BatchEngine B=8 zero-pad heterogeneous batch matches solo references bit-for-bit");
  expect(hm.multi_width_steps > 0 && hm.max_step_rows <= 64 && copy_avg_rows > novel_avg_rows &&
             hm.copy_slot_steps < hm.novel_slot_steps,
         "P5-E BatchEngine B=8 allocates deeper zero-pad rows per step to high-accept slots within 64-row cap");
}

// =====================================================================================================================
// Part F: P7-A Cross-Session RAM REST / SuffixDecoding Corpus + ACL 2025 Token Recycling
// =====================================================================================================================

void test_p7a_ram_rest_and_token_recycling() {
  // 1. Direct GlobalRamCorpus unit tests: REST multi-branch trie, document boundary isolation,
  //    Token Recycling [vocab_id][k=8] adjacency tree, and lock-free < 50 us lookup latency.
  core::RamCorpusConfig rcfg;
  rcfg.ram_budget_bytes = 8ull << 20;  // 8 MiB compact test budget
  rcfg.max_vocab = kVocab;
  auto corpus = core::GlobalRamCorpus::create(rcfg);

  // Ingest 3 sessions sharing a 16-token prefix with 2 distinct high-frequency continuations.
  std::vector<int32_t> stem(16);
  for (int i = 0; i < 16; ++i) stem[static_cast<size_t>(i)] = 100 + i;

  std::vector<int32_t> doc_a = stem;
  for (int i = 0; i < 12; ++i) doc_a.push_back(400 + i);
  std::vector<int32_t> doc_b = stem;
  for (int i = 0; i < 12; ++i) doc_b.push_back(600 + i);

  corpus->ingest(doc_a);
  corpus->ingest(doc_a);  // higher frequency -> primary path
  corpus->ingest(doc_b);  // secondary branch -> sibling subtree

  // Cross-session lookup from a brand-new SuffixDrafter whose local history has ZERO repetition.
  core::SuffixDrafter req2(3, core::SuffixDrafter::kDefaultBuckets, corpus);
  req2.push(stem.data(), stem.size());
  const auto chain = req2.propose(12, 3, kVocab);
  bool chain_ok = chain.from_global_corpus && chain.match_len >= 16 && chain.tokens.size() == 12 &&
                  chain.confidence >= 0.90f && req2.replaces_launch(chain);
  for (int i = 0; i < 12 && chain_ok; ++i) chain_ok &= (chain.tokens[static_cast<size_t>(i)] == 400 + i);
  expect(chain_ok, "P7-A GlobalRamCorpus cross-session REST chain hits with match_len >= 16 and launch-skip");

  const auto tree = req2.propose_tree(31, 12, 3, kVocab, false);
  bool tree_valid = tree.is_tree() && tree.parents.size() == tree.tokens.size() + 1 && tree.parents[0] == -1 &&
                    tree.tokens.size() >= 14 && tree.tokens.size() <= 31;
  bool has_branch_b = false;
  for (size_t j = 1; j < tree.parents.size() && tree_valid; ++j) {
    tree_valid &= (tree.parents[j] >= 0 && tree.parents[j] < static_cast<int>(j));
    if (tree.parents[j] == 0 && tree.tokens[j - 1] == 600) has_branch_b = true;
  }
  // Primary path (400..411) must occupy the leading chain so chain-only fallback remains optimal.
  bool primary_first = tree.tokens.size() >= 12;
  for (int i = 0; i < 12 && primary_first; ++i)
    primary_first &= (tree.tokens[static_cast<size_t>(i)] == 400 + i && tree.parents[static_cast<size_t>(i + 1)] == i);
  expect(tree_valid && has_branch_b && primary_first,
         "P7-A GlobalRamCorpus REST tree packs primary chain first with valid topological sibling branches");

  // Document boundary isolation: tail of doc_a must NOT bleed into start of doc_b.
  std::vector<int32_t> doc_a_end(doc_a.end() - 6, doc_a.end());
  const auto no_bleed = corpus->query_rest_chain(doc_a_end, 8, 3, kVocab);
  expect(no_bleed.tokens.empty(), "P7-A GlobalRamCorpus enforces kDocBoundary isolation between documents");

  // ACL 2025 Token Recycling [vocab_id][k=8] adjacency matrix and zero-cost draft tree.
  const int32_t top_from_77[] = {88, 89, 90, 91};
  const int32_t top_from_88[] = {92, 93};
  const int32_t top_from_89[] = {94, 95};
  corpus->observe_candidates(77, top_from_77);
  corpus->observe_candidates(88, top_from_88);
  corpus->observe_candidates(89, top_from_89);
  int32_t rec_out[8] = {};
  const int rn = corpus->read_recycled(77, rec_out, 8);
  expect(rn == 4 && rec_out[0] == 88 && rec_out[1] == 89 && rec_out[2] == 90 && rec_out[3] == 91,
         "P7-A Token Recycling stores and reads top-k adjacency rows lock-free");

  const auto rec_tree = corpus->query_recycle_tree(77, 16, 6, kVocab);
  bool rec_ok = rec_tree.from_recycling && rec_tree.is_tree() && rec_tree.tokens.size() >= 6 &&
                rec_tree.parents.size() == rec_tree.tokens.size() + 1 && rec_tree.parents[0] == -1 &&
                rec_tree.tokens[0] == 88;
  for (size_t j = 1; j < rec_tree.parents.size() && rec_ok; ++j)
    rec_ok &= (rec_tree.parents[j] >= 0 && rec_tree.parents[j] < static_cast<int>(j));
  expect(rec_ok, "P7-A Token Recycling builds valid multi-branch draft tree when no suffix matches");

  // Lock-free reader latency check (< 50 us).
  std::vector<double> lat_us;
  lat_us.reserve(200);
  for (int it = 0; it < 200; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    auto p = req2.propose_tree(31, 12, 3, kVocab, true);
    lat_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    if (p.tokens.empty()) ++g_fail;
  }
  std::sort(lat_us.begin(), lat_us.end());
  expect(lat_us[lat_us.size() / 2] < 50.0, "P7-A GlobalRamCorpus lock-free REST tree lookup median < 50 us");

  // O(1) clear invalidates prior corpus and recycler entries.
  corpus->clear();
  expect(corpus->query_rest_chain(stem, 8, 3, kVocab).tokens.empty() && corpus->read_recycled(77, rec_out, 8) == 0,
         "P7-A GlobalRamCorpus clear() invalidates prior corpus and recycled transitions cleanly");

  // 2. End-to-end BatchEngine cross-session REST bypass + Token Recycling fallback parity.
  struct CrossSessionModel final : core::StepModel {
    SpecFakeModel inner{1};
    int tree_verifies = 0;
    int max_tree_rows = 0;
    // Target outputs a deterministic shared code pattern whenever the prompt ends with `stem`,
    // even if the prompt itself is short (< 500) and has ZERO internal repetition!
    std::vector<int32_t> pattern_stem;
    std::vector<int32_t> pattern_cont;

    CrossSessionModel(std::vector<int32_t> st_in, std::vector<int32_t> cont_in)
        : pattern_stem(std::move(st_in)), pattern_cont(std::move(cont_in)) {
      inner.max_draft = 6;
      inner.neural_depth_cap = 4;
    }

    int32_t target_next(const std::vector<int32_t> &seq, uint64_t h) const {
      // If the tail of seq matches pattern_stem ++ pattern_cont[0..k-1], emit pattern_cont[k].
      const size_t sl = pattern_stem.size();
      for (size_t k = 0; k < pattern_cont.size(); ++k) {
        const size_t need = sl + k;
        if (seq.size() >= need) {
          bool ok = true;
          for (size_t i = 0; i < sl && ok; ++i) ok &= (seq[seq.size() - need + i] == pattern_stem[i]);
          for (size_t i = 0; i < k && ok; ++i) ok &= (seq[seq.size() - k + i] == pattern_cont[i]);
          if (ok) return pattern_cont[k];
        }
      }
      return pick_from(h);
    }

    int64_t vocab() const override { return kVocab; }
    int64_t capacity() const override { return 4096; }
    int slots() const override { return 1; }
    int max_rows() const override { return 32; }
    int seg_rows_max() const override { return 32; }
    int step_rows_at(int) const override { return 32; }
    int prefill_chunk() const override { return 512; }
    int draft_depth(int) const override { return inner.neural_enabled ? 6 : 0; }
    int layout_depth(int) const override { return 6; }
    bool unequal_segments() const override { return inner.neural_enabled; }
    bool unequal_classes() const override { return inner.neural_enabled; }
    std::vector<RowClasses> conf_layouts(int sequences) const override {
      if (sequences == 0 && inner.neural_enabled) return {RowClasses{0, 0, 0}};
      return {};
    }
    bool verifies_trees(std::span<const int>, std::span<const int>) const override { return true; }
    bool supports_sam_branch() const override { return true; }
    std::vector<float> draft_probs(int slot) const override { return inner.draft_probs(slot); }

    void begin(int slot) override { inner.begin(slot); }
    void prefill(int slot, const int32_t *t, int n, int32_t nx) override {
      (void)nx;
      auto &s = inner.st[static_cast<size_t>(slot)];
      for (int i = 0; i < n; ++i) {
        s.seq.push_back(t[i]);
        s.h = mix_h(s.h, t[i]);
      }
      inner.last_pf_pick = target_next(s.seq, s.h);
    }
    int32_t prefill_pick() override { return inner.last_pf_pick; }
    void prefill_logits(std::vector<float> &r) override {
      r.resize(kVocab);
      inner.write_logits(inner.last_pf_pick, r.data());
    }
    void step(const std::vector<int> &sl, const int32_t *t) override {
      inner.last_picks.assign(sl.size(), 0);
      for (size_t i = 0; i < sl.size(); ++i) {
        auto &s = inner.st[static_cast<size_t>(sl[i])];
        s.seq.push_back(t[i]);
        s.h = mix_h(s.h, t[i]);
        inner.last_picks[i] = target_next(s.seq, s.h);
      }
    }
    void picks(int rows, int32_t *out) override { inner.picks(rows, out); }
    void logits(int rows, std::vector<float> &out) override { inner.logits(rows, out); }
    std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int) override {
      return inner.make_drafts(slot, first, depth);
    }
    void verify(const std::vector<SpecSeg> &segs) override {
      ++inner.verify_calls;
      inner.last_picks.clear();
      inner.last_seg_slots.clear();
      inner.last_seg_seqs.clear();
      inner.last_seg_hs.clear();
      for (const auto &seg : segs) {
        if (seg.parent != nullptr) {
          ++tree_verifies;
          max_tree_rows = std::max(max_tree_rows, seg.rows);
        }
        const auto &s = inner.st[static_cast<size_t>(seg.slot)];
        std::vector<std::vector<int32_t>> rseqs(static_cast<size_t>(seg.rows));
        std::vector<uint64_t> rhs(static_cast<size_t>(seg.rows));
        for (int r = 0; r < seg.rows; ++r) {
          const int par = seg.parent ? seg.parent[r] : (r - 1);
          rseqs[static_cast<size_t>(r)] = par < 0 ? s.seq : rseqs[static_cast<size_t>(par)];
          rhs[static_cast<size_t>(r)] = par < 0 ? s.h : rhs[static_cast<size_t>(par)];
          rseqs[static_cast<size_t>(r)].push_back(seg.tokens[r]);
          rhs[static_cast<size_t>(r)] = mix_h(rhs[static_cast<size_t>(r)], seg.tokens[r]);
          inner.last_picks.push_back(target_next(rseqs[static_cast<size_t>(r)], rhs[static_cast<size_t>(r)]));
        }
        inner.last_seg_slots.push_back(seg.slot);
        inner.last_seg_seqs.push_back(std::move(rseqs));
        inner.last_seg_hs.push_back(std::move(rhs));
      }
    }
    std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
      return inner.accept(a);
    }
  };

  std::vector<int32_t> shared_cont(24);
  for (int i = 0; i < 24; ++i) shared_cont[static_cast<size_t>(i)] = 1100 + i;

  // Session 1 prompt seeds the pattern; Session 2 has a different prefix + stem (ZERO internal repetition!).
  std::vector<int32_t> p_s1 = {11, 12, 13, 14, 15, 16};
  p_s1.insert(p_s1.end(), stem.begin(), stem.end());
  std::vector<int32_t> p_s2 = {21, 22, 23, 24, 25, 26};
  p_s2.insert(p_s2.end(), stem.begin(), stem.end());

  core::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = 24;

  // Unspeculated exact reference for Session 2.
  std::vector<int32_t> ref_s2;
  {
    CrossSessionModel ref_m(stem, shared_cont);
    ref_m.inner.neural_enabled = false;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    ref_s2 = run_one_fresh(ref_m, bc, p_s2, sp);
  }

  // Run Session 1 then Session 2 on ONE BatchEngine with lookup=3: Session 2 must hit Session 1's output
  // via GlobalRamCorpus, bypass neural drafting, and match ref_s2 bit-for-bit!
  {
    CrossSessionModel m(stem, shared_cont);
    m.inner.neural_enabled = true;
    m.inner.neural_wrong = true;  // neural drafter is wrong; only cross-session RAM REST knows shared_cont!
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    core::BatchEngine eng(m, bc);
    Collect col;
    eng.start(&col);

    eng.submit(1, p_s1, sp);
    col.wait_finished(1);
    const int drafts_before_s2 = m.inner.draft_calls.load();
    const int ver_before_s2 = m.inner.verify_calls.load();

    eng.submit(2, p_s2, sp);
    const bool done = col.wait_finished(2);
    const auto st = eng.stats();
    eng.stop();

    const int drafts_s2 = m.inner.draft_calls.load() - drafts_before_s2;
    const int ver_s2 = m.inner.verify_calls.load() - ver_before_s2;
    expect(done && col.toks[2] == ref_s2 && col.toks[2].size() == 24,
           "P7-A BatchEngine cross-session RAM REST output is bit-identical to unspeculated baseline");
    expect(st.lookup_accepted_tokens >= 16 && drafts_s2 == 0 && ver_s2 <= 3,
           "P7-A BatchEngine cross-session RAM REST skips neural drafter completely on Session 2 (tau >= 8)");
  }
}

// =====================================================================================================================
// Part G: P9 Zero-Pad B=1 Verify Buckets (R=2,3,4,5,6,8,12,16,24,32) & Zero-VRAM Lookup Speculation Without --mtp
// =====================================================================================================================

void test_p9_b1_nopad_and_draftless_lookup() {
  // 1. Canonical B=1 verify row selection: exact R=1..6 and {8, 12, 16, 24, 32} with zero phantom padding.
  const int exact_set[] = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32};
  bool exact_ok = true;
  for (int r : exact_set) {
    exact_ok &= (core::b1_verify_rows_floor(r, 32) == r && core::b1_verify_rows_ceil(r, 32) == r);
  }
  const bool snap_ok = core::b1_verify_rows_floor(7, 32) == 6 && core::b1_verify_rows_floor(9, 32) == 8 &&
                       core::b1_verify_rows_floor(11, 32) == 8 && core::b1_verify_rows_floor(15, 32) == 12 &&
                       core::b1_verify_rows_floor(23, 32) == 16 && core::b1_verify_rows_floor(31, 32) == 24 &&
                       core::b1_verify_rows_ceil(5, 32) == 5 && core::b1_verify_rows_ceil(6, 32) == 6 &&
                       core::b1_verify_rows_ceil(3, 32) == 3;
  expect(exact_ok && snap_ok,
         "P9 B=1 zero-pad buckets: R=2,3,4,5,6,8,12,16,24,32 map identically with zero phantom rows");

  auto is_canonical_b1 = [&](int r) {
    for (int b : exact_set)
      if (b == r) return true;
    return false;
  };

  // Draftless StepModel (draft_depth() == 0, simulating --mtp absent) supporting zero-VRAM target verify/accept
  // advertised via conf_layouts(-1) = {{max_verify_rows, 0, allow_trees}}.
  struct DraftlessLookupModel final : core::StepModel {
    SpecFakeModel inner{1};
    int verify_cap = 32;
    bool allow_trees = false;
    int step_calls = 0;
    int first_draft_calls = 0;
    int nonzero_accept_depth = 0;
    int tree_verifies = 0;
    int non_canonical_rows = 0;
    std::vector<int> seen_verify_rows;
    std::vector<int32_t> pattern_stem;
    std::vector<int32_t> pattern_cont;

    DraftlessLookupModel(std::vector<int32_t> stem_in, std::vector<int32_t> cont_in, bool trees = false)
        : allow_trees(trees), pattern_stem(std::move(stem_in)), pattern_cont(std::move(cont_in)) {
      inner.neural_enabled = false;
    }

    int32_t target_next(const std::vector<int32_t> &seq, uint64_t h) const {
      const size_t sl = pattern_stem.size();
      for (size_t k = 0; k < pattern_cont.size(); ++k) {
        const size_t need = sl + k;
        if (seq.size() >= need) {
          bool ok = true;
          for (size_t i = 0; i < sl && ok; ++i) ok &= (seq[seq.size() - need + i] == pattern_stem[i]);
          for (size_t i = 0; i < k && ok; ++i) ok &= (seq[seq.size() - k + i] == pattern_cont[i]);
          if (ok) return pattern_cont[k];
        }
      }
      return pick_from(h);
    }

    int64_t vocab() const override { return kVocab; }
    int64_t capacity() const override { return 4096; }
    int slots() const override { return 1; }
    int max_rows() const override { return 1; }
    int seg_rows_max() const override { return 1; }
    int step_rows_at(int) const override { return 1; }
    int prefill_chunk() const override { return 512; }
    int draft_depth(int) const override { return 0; }  // NO --mtp drafter!
    std::vector<RowClasses> conf_layouts(int sequences) const override {
      if (sequences == -1) return {RowClasses{verify_cap, 0, allow_trees ? 1 : 0}};
      return {};
    }
    bool verifies_trees(std::span<const int>, std::span<const int>) const override { return allow_trees; }
    std::vector<int32_t> first_drafts(int, int32_t, int, int) override {
      ++first_draft_calls;
      return {};
    }
    void begin(int slot) override { inner.begin(slot); }
    void prefill(int slot, const int32_t *t, int n, int32_t nx) override {
      (void)nx;
      auto &s = inner.st[static_cast<size_t>(slot)];
      for (int i = 0; i < n; ++i) {
        s.seq.push_back(t[i]);
        s.h = mix_h(s.h, t[i]);
      }
      inner.last_pf_pick = target_next(s.seq, s.h);
    }
    int32_t prefill_pick() override { return inner.last_pf_pick; }
    void prefill_logits(std::vector<float> &r) override {
      r.resize(kVocab);
      inner.write_logits(inner.last_pf_pick, r.data());
    }
    void step(const std::vector<int> &sl, const int32_t *t) override {
      ++step_calls;
      inner.last_picks.assign(sl.size(), 0);
      for (size_t i = 0; i < sl.size(); ++i) {
        auto &s = inner.st[static_cast<size_t>(sl[i])];
        s.seq.push_back(t[i]);
        s.h = mix_h(s.h, t[i]);
        inner.last_picks[i] = target_next(s.seq, s.h);
      }
    }
    void picks(int rows, int32_t *out) override { inner.picks(rows, out); }
    void logits(int rows, std::vector<float> &out) override { inner.logits(rows, out); }
    void verify(const std::vector<SpecSeg> &segs) override {
      ++inner.verify_calls;
      inner.last_picks.clear();
      inner.last_seg_slots.clear();
      inner.last_seg_seqs.clear();
      inner.last_seg_hs.clear();
      for (const auto &seg : segs) {
        seen_verify_rows.push_back(seg.rows);
        if (segs.size() == 1) {
          bool canon = false;
          for (int b : core::kB1VerifyBuckets)
            if (b <= verify_cap && b == seg.rows) canon = true;
          if (!canon) ++non_canonical_rows;
        }
        if (seg.parent != nullptr) {
          if (!allow_trees) ++non_canonical_rows;
          ++tree_verifies;
        }
        const auto &s = inner.st[static_cast<size_t>(seg.slot)];
        std::vector<std::vector<int32_t>> rseqs(static_cast<size_t>(seg.rows));
        std::vector<uint64_t> rhs(static_cast<size_t>(seg.rows));
        for (int r = 0; r < seg.rows; ++r) {
          const int par = seg.parent ? seg.parent[r] : (r - 1);
          rseqs[static_cast<size_t>(r)] = par < 0 ? s.seq : rseqs[static_cast<size_t>(par)];
          rhs[static_cast<size_t>(r)] = par < 0 ? s.h : rhs[static_cast<size_t>(par)];
          rseqs[static_cast<size_t>(r)].push_back(seg.tokens[r]);
          rhs[static_cast<size_t>(r)] = mix_h(rhs[static_cast<size_t>(r)], seg.tokens[r]);
          inner.last_picks.push_back(target_next(rseqs[static_cast<size_t>(r)], rhs[static_cast<size_t>(r)]));
        }
        inner.last_seg_slots.push_back(seg.slot);
        inner.last_seg_seqs.push_back(std::move(rseqs));
        inner.last_seg_hs.push_back(std::move(rhs));
      }
    }
    std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
      for (const auto &p : a)
        if (p.depth != 0) ++nonzero_accept_depth;
      return inner.accept(a);
    }
  };

  std::vector<int32_t> stem(16);
  for (int i = 0; i < 16; ++i) stem[static_cast<size_t>(i)] = 200 + i;
  std::vector<int32_t> cont(28);
  for (int i = 0; i < 28; ++i) cont[static_cast<size_t>(i)] = 1300 + i;

  std::vector<int32_t> p_s1 = {31, 32, 33, 34, 35, 36};
  p_s1.insert(p_s1.end(), stem.begin(), stem.end());
  std::vector<int32_t> p_s2 = {41, 42, 43, 44, 45, 46};
  p_s2.insert(p_s2.end(), stem.begin(), stem.end());

  core::SamplingParams sp_g;
  sp_g.temperature = 0.0f;
  sp_g.max_tokens = 28;

  core::SamplingParams sp_s;
  sp_s.temperature = 0.7f;
  sp_s.top_p = 0.9f;
  sp_s.has_seed = true;
  sp_s.seed = 42;
  sp_s.max_tokens = 28;

  // 2. Default OFF when lookup == 0: zero verify() calls, plain step() only.
  std::vector<int32_t> ref_g, ref_s;
  {
    DraftlessLookupModel m_off(stem, cont, false);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    ref_g = run_one_fresh(m_off, bc, p_s2, sp_g);
    expect(m_off.inner.verify_calls.load() == 0 && m_off.step_calls == 27,
           "P9 draftless lookup defaults OFF when XEN_LOOKUP=0 (zero verify calls, plain step only)");
  }
  {
    DraftlessLookupModel m_off_s(stem, cont, false);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    ref_s = run_one_fresh(m_off_s, bc, p_s2, sp_s);
  }

  // 3. Zero-VRAM RAM-REST + SAM + Token Recycling WITHOUT --mtp (greedy + seeded sampled, chain mode).
  {
    DraftlessLookupModel m(stem, cont, false);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 4;
    bc.lookup_deep = true;
    core::BatchEngine eng(m, bc);
    Collect col;
    eng.start(&col);

    eng.submit(1, p_s1, sp_g);
    col.wait_finished(1);
    const int ver_before_s2 = m.inner.verify_calls.load();

    eng.submit(2, p_s2, sp_g);
    const bool done_g = col.wait_finished(2);
    const int ver_s2 = m.inner.verify_calls.load() - ver_before_s2;

    eng.submit(3, p_s2, sp_s);
    const bool done_s = col.wait_finished(3);
    const auto st = eng.stats();
    eng.stop();

    bool all_canon = !m.seen_verify_rows.empty() && m.non_canonical_rows == 0;
    for (int r : m.seen_verify_rows) all_canon &= is_canonical_b1(r);
    expect(done_g && col.toks[2] == ref_g && done_s && col.toks[3] == ref_s,
           "P9 zero-VRAM lookup speculation without --mtp is bit-exact for both greedy and seeded sampled runs");
    expect(m.first_draft_calls == 0 && m.nonzero_accept_depth == 0 && m.step_calls == 0 &&
               st.lookup_steps > 0 && st.lookup_accepted_tokens >= 20 && ver_s2 <= 3 && all_canon,
           "P9 zero-VRAM lookup without --mtp achieves tau > 8 on cross-session RAM-REST with canonical zero-pad rows");
  }
}

// =====================================================================================================================
// Part H: P10-D Draftless Lookup Graph Stability, CSA Bound Guard, and 16K-64K Lookup Cost (< 0.1 ms)
// =====================================================================================================================

void test_p10d_draftless_lookup_graph_and_16k_guard() {
  // 1. Quantized draftless buckets omit R=2..6 and CSA bound helper matches power-of-2 StepGraphKey::make.
  bool q_ok = true;
  for (int r = 1; r <= 7; ++r) q_ok &= (core::b1_draftless_verify_rows(r, 32) == 1);
  q_ok &= (core::b1_draftless_verify_rows(8, 32) == 8 && core::b1_draftless_verify_rows(11, 32) == 8);
  q_ok &= (core::b1_draftless_verify_rows(12, 32) == 12 && core::b1_draftless_verify_rows(15, 32) == 12);
  q_ok &= (core::b1_draftless_verify_rows(16, 32) == 16 && core::b1_draftless_verify_rows(23, 32) == 16);
  q_ok &= (core::b1_draftless_verify_rows(24, 32) == 24 && core::b1_draftless_verify_rows(32, 32) == 32);
  q_ok &= (core::csa_graph_bound(1) == 1024 && core::csa_graph_bound(1024) == 1024 &&
           core::csa_graph_bound(1025) == 2048 && core::csa_graph_bound(2175) == 4096 &&
           core::csa_graph_bound(16384) == 16384 && core::csa_graph_bound(16385) == 32768);
  expect(q_ok, "P10-D draftless quantization omits R=2..6 and CSA bound helper matches power-of-2 StepGraphKey bounds");

  // 2. Draftless StepModel tracking (rows, CSA bound) recordings on 2K and 16K non-repetitive prose/code
  //    prompts with dense 3..6-gram collisions and warm Token Recycling transitions.
  struct GraphTrackedDraftlessModel final : core::StepModel {
    enum : int64_t { kCap = 32768, kModelVocab = 32768 };
    int64_t pos = 0;
    uint64_t h = kSeed;
    std::vector<int32_t> seq;
    std::vector<int32_t> last_picks;
    std::vector<int32_t> copy_trigger;
    std::vector<int32_t> copy_body;
    int step_calls = 0;
    int verify_calls = 0;
    std::vector<std::pair<int, int64_t>> verify_shapes;
    std::vector<std::pair<int, int64_t>> recordings;
    std::array<int64_t, 65> graph_bound{};

    int32_t next_tok(const std::vector<int32_t> &s, uint64_t hv) const {
      if (!copy_trigger.empty() && !copy_body.empty()) {
        const size_t tl = copy_trigger.size();
        for (size_t k = 0; k < copy_body.size(); ++k) {
          const size_t need = tl + k;
          if (s.size() >= need) {
            bool ok = true;
            for (size_t i = 0; i < tl && ok; ++i) ok &= (s[s.size() - need + i] == copy_trigger[i]);
            for (size_t i = 0; i < k && ok; ++i) ok &= (s[s.size() - k + i] == copy_body[i]);
            if (ok) return copy_body[k];
          }
        }
      }
      // Inject frequent 3..5-gram prose phrases from the prompt while never copying >= 8 tokens verbatim.
      const size_t n = s.size();
      if (n >= 16) {
        const uint64_t phase = n % 11;
        if (phase >= 2 && phase <= 5) return 500 + static_cast<int32_t>(phase);  // repeated 4-gram from prompt
      }
      return 1000 + static_cast<int32_t>(hv % 15000);
    }

    void note_graph(int rows, int64_t p0) {
      const int64_t b = core::csa_graph_bound(p0 + rows);
      verify_shapes.push_back({rows, b});
      if (rows >= 1 && rows <= 64 && graph_bound[static_cast<size_t>(rows)] != b) {
        graph_bound[static_cast<size_t>(rows)] = b;
        recordings.push_back({rows, b});
      }
    }

    int64_t vocab() const override { return kModelVocab; }
    int64_t capacity() const override { return kCap; }
    int slots() const override { return 1; }
    int max_rows() const override { return 1; }
    int seg_rows_max() const override { return 1; }
    int step_rows_at(int) const override { return 1; }
    int prefill_chunk() const override { return 4096; }
    int draft_depth(int) const override { return 0; }
    std::vector<RowClasses> conf_layouts(int n) const override {
      if (n == -1) return {RowClasses{32, 0, 0}};
      return {};
    }
    void begin(int) override {
      pos = 0;
      h = kSeed;
      seq.clear();
      last_picks.clear();
    }
    void prefill(int, const int32_t *t, int n, int32_t) override {
      for (int i = 0; i < n; ++i) {
        seq.push_back(t[i]);
        h = mix_h(h, t[i]);
      }
      pos += n;
      last_picks = {next_tok(seq, h)};
    }
    int32_t prefill_pick() override { return last_picks.empty() ? 1 : last_picks[0]; }
    void prefill_logits(std::vector<float> &r) override { r.assign(static_cast<size_t>(kModelVocab), 0.0f); }
    void step(const std::vector<int> &, const int32_t *t) override {
      ++step_calls;
      note_graph(1, pos);
      seq.push_back(t[0]);
      h = mix_h(h, t[0]);
      ++pos;
      last_picks = {next_tok(seq, h)};
    }
    void picks(int rows, int32_t *out) override {
      for (int i = 0; i < rows; ++i) out[i] = last_picks[static_cast<size_t>(i)];
    }
    void logits(int, std::vector<float> &out) override { out.clear(); }
    void verify(const std::vector<SpecSeg> &segs) override {
      ++verify_calls;
      const auto &seg = segs[0];
      note_graph(seg.rows, pos);
      last_picks.resize(static_cast<size_t>(seg.rows));
      std::vector<int32_t> cur = seq;
      uint64_t ch = h;
      for (int r = 0; r < seg.rows; ++r) {
        cur.push_back(seg.tokens[r]);
        ch = mix_h(ch, seg.tokens[r]);
        last_picks[static_cast<size_t>(r)] = next_tok(cur, ch);
      }
      seq = std::move(cur);
      h = ch;
      pos += seg.rows;
    }
    std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
      const int keep = a[0].n;
      const int total = static_cast<int>(last_picks.size());
      const int drop = total - keep;
      if (drop > 0) {
        pos -= drop;
        seq.resize(static_cast<size_t>(pos));
        h = kSeed;
        for (int32_t tok : seq) h = mix_h(h, tok);
      }
      return {{}};
    }
  };

  auto make_prose_prompt = [](size_t len, uint64_t seed) {
    std::vector<int32_t> p(len);
    uint64_t st = seed;
    for (size_t i = 0; i < len; ++i) {
      if ((i % 32) >= 2 && (i % 32) <= 5) {
        p[i] = 500 + static_cast<int32_t>(i % 32);  // dense repeated 4-gram collisions
      } else {
        st = mix_h(st, static_cast<int32_t>(i + 17));
        p[i] = 1000 + static_cast<int32_t>(st % 15000);
      }
    }
    return p;
  };

  const auto p2k = make_prose_prompt(2175, 0x1111ull);
  const auto p16k = make_prose_prompt(16251, 0x2222ull);  // 16251 + 128 = 16379 <= 16384!
  core::SamplingParams sp;
  sp.temperature = 0.0f;
  sp.max_tokens = 128;

  // Baseline XEN_LOOKUP=0 on 2K and 16K: pure rows=1 via step(), 0 verify() calls.
  std::vector<int32_t> ref2k, ref16k;
  {
    GraphTrackedDraftlessModel m0;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    core::BatchEngine eng(m0, bc);
    Collect col;
    eng.start(&col);
    eng.submit(1, p2k, sp);
    col.wait_finished(1);
    eng.submit(2, p16k, sp);
    col.wait_finished(2);
    eng.stop();
    ref2k = col.toks[1];
    ref16k = col.toks[2];
    expect(m0.verify_calls == 0 && m0.step_calls == 254 && m0.recordings.size() == 2,
           "P10-D XEN_LOOKUP=0 stays pure rows=1 with zero lookup overhead and 1 graph per CSA bound");
  }

  // Default auto draftless lookup (XEN_LOOKUP=4, XEN_LOOKUP_DEEP=1) on 2K then 16K:
  // must stay bit-exact, avoid R=2..6 & spurious R=16 recordings, and never cross 16384 -> 32768.
  {
    GraphTrackedDraftlessModel m4;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 4;
    bc.lookup_deep = true;
    core::BatchEngine eng(m4, bc);
    Collect col;
    eng.start(&col);
    eng.submit(1, p2k, sp);
    const bool ok1 = col.wait_finished(1);
    const size_t rec_after_2k = m4.recordings.size();
    eng.submit(2, p16k, sp);
    const bool ok2 = col.wait_finished(2);
    eng.stop();

    bool all_row1 = !m4.verify_shapes.empty();
    bool crossed_32k = false;
    for (const auto &[rows, bound] : m4.verify_shapes) {
      all_row1 &= (rows == 1);
      if (bound > 16384) crossed_32k = true;
    }
    expect(ok1 && ok2 && col.toks[1] == ref2k && col.toks[2] == ref16k,
           "P10-D auto draftless lookup matches XEN_LOOKUP=0 bit-for-bit on 2K and 16K prompts");
    expect(all_row1 && rec_after_2k == 1 && m4.recordings.size() == 2 && !crossed_32k,
           "P10-D auto draftless lookup records only 1 graph at 2K (4096) and 1 at 16K (16384), zero R=2..6/16 stalls");
  }

  // 3. Genuine copying 16K prompt near the 16384 CSA boundary: accelerates on R=16 while staying strictly inside 16384.
  {
    std::vector<int32_t> trig(16), body(24);
    for (int i = 0; i < 16; ++i) trig[static_cast<size_t>(i)] = 20000 + i;
    for (int i = 0; i < 24; ++i) body[static_cast<size_t>(i)] = 21000 + i;
    std::vector<int32_t> p = make_prose_prompt(16358, 0x3333ull);
    // Embed trig+body earlier in prompt and end prompt with trig so pos starts at 16358 (26 rows below 16384).
    std::copy(trig.begin(), trig.end(), p.begin() + 4000);
    std::copy(body.begin(), body.end(), p.begin() + 4016);
    std::copy(trig.begin(), trig.end(), p.end() - static_cast<std::ptrdiff_t>(trig.size()));

    core::SamplingParams sp_short;
    sp_short.temperature = 0.0f;
    sp_short.max_tokens = 24;  // 16358 + 24 = 16382 <= 16384

    GraphTrackedDraftlessModel m_copy;
    m_copy.copy_trigger = trig;
    m_copy.copy_body = body;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 4;
    bc.lookup_deep = true;
    core::Stats st;
    const auto got = run_one_fresh(m_copy, bc, p, sp_short, &st);

    bool no_small_rows = !m_copy.verify_shapes.empty();
    bool stayed_16k = true;
    for (const auto &[rows, bound] : m_copy.verify_shapes) {
      no_small_rows &= (rows == 1 || rows >= 8);
      stayed_16k &= (bound == 16384);
    }
    expect(got.size() == 24 && st.lookup_accepted_tokens >= 15 && no_small_rows && stayed_16k,
           "P10-D copying 16K prompt accelerates via quantized wide verify without crossing 16384->32768 prematurely");
  }

  // 4. 64K context lookup CPU latency check (< 0.1 ms = 100 us per step on misses and hits).
  {
    constexpr size_t kLen64k = 65536;
    std::vector<int32_t> p64k(kLen64k);
    uint64_t st = 0xabcdef9876543210ull;
    for (size_t i = 0; i < kLen64k; ++i) {
      st = mix_h(st, static_cast<int32_t>(i + 3));
      p64k[i] = 10 + static_cast<int32_t>(st % 50000);
    }
    auto corpus = core::GlobalRamCorpus::create({.ram_budget_bytes = 32ull << 20});
    core::SuffixDrafter sam(3, 16384, corpus);
    sam.push(p64k.data(), p64k.size());
    corpus->ingest(p64k);

    constexpr int kSteps = 256;
    std::vector<double> us;
    us.reserve(kSteps);
    for (int i = 0; i < kSteps; ++i) {
      const int32_t tok = 60000 + i;  // miss path exercising tab_long_ skip of tab_mid_/tab_short_
      const auto t0 = std::chrono::steady_clock::now();
      sam.push(tok);
      auto prop = sam.propose(15, core::SuffixDrafter::kDraftlessColdMatch);
      const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      us.push_back(dt);
      (void)prop;
    }
    std::sort(us.begin(), us.end());
    const double med_us = us[us.size() / 2];
    const double p99_us = us[(us.size() * 99) / 100];
    std::printf("  [BENCH] P10-D 64K draftless lookup: median=%.2f us, p99=%.2f us\n", med_us, p99_us);
    expect(med_us < 100.0 && p99_us < 100.0,
           "P10-D 64K context draftless push+propose stays strictly below 0.1 ms (100 us) median & p99");
  }
}

// =====================================================================================================================
// Part I: P12-B 16K Multi-Chunk PromptSkipPlan + Prefix CoW Snapshot Hit Regression Guard
// =====================================================================================================================

void test_p12b_16k_prefix_skip_and_cow_hit() {
  struct Prefix16kPromptSkipModel {
    enum : int { kSlots = 1, kGroupRows = 4096, kRowsCap = 32, kLayers = 40, kLastKv = 20, kWin = 128 };
    enum : int64_t { kCap = 32768 };

    FakeDs41Config cfg{kVocab};
    d::Ds41KvPool pool{kSlots, kCap, true, true, true};
    bool cap_skip_for_prefix = true;
    bool lower_snaps = false;  // the real target policy with lower-only snapshots
    int64_t upper_from[kSlots] = {};
    int lower_saves = 0;

    struct SnapRec {
      bool used = false, lower = false;
      int64_t pos = 0;
      uint64_t h = kSeed;
      std::vector<int32_t> seq;
    };
    std::vector<SnapRec> snaps;
    int snap_cap = 16;

    int64_t pos[kSlots] = {};
    int64_t prompt_end[kSlots] = {};
    bool prompt_skipped[kSlots] = {};
    uint64_t h[kSlots] = {};
    std::vector<int32_t> seq[kSlots];
    bool begun[kSlots] = {};
    std::vector<int32_t> last_picks;

    int total_prefill_rows = 0;
    int snap_saves = 0, snap_restores = 0, snap_refused_skipped = 0;
    int64_t upper_full_rows = 0, upper_kept_rows = 0;
    int errors = 0;

    int slots() const { return kSlots; }
    int64_t capacity() const { return kCap; }
    const FakeDs41Config &config() const { return cfg; }
    int step_rows_cap() const { return kRowsCap; }
    int prompt_group_rows() const { return kGroupRows; }

    void begin_sequence(int slot) {
      pos[slot] = 0;
      prompt_end[slot] = 0;
      prompt_skipped[slot] = false;
      upper_from[slot] = 0;
      h[slot] = kSeed;
      seq[slot].clear();
      begun[slot] = true;
    }

    void note_prompt(int slot, int64_t total, int64_t restored) {
      (void)restored;
      if (slot < 0 || slot >= kSlots) return;
      const int64_t end = total > 0 ? std::min<int64_t>(total, kCap) : 0;
      prompt_end[slot] = (end > pos[slot]) ? end : 0;
      prompt_skipped[slot] = false;
    }

    void prompt(const int32_t *t, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
      if (slot < 0 || slot >= kSlots || !begun[slot] || n < 1 || pos[slot] + n > kCap) ++errors;
      if (pool.held_tokens(slot) < pos[slot] + n) ++errors;
      const int64_t pos0 = pos[slot];
      const int64_t noted_end = prompt_end[slot] > pos0 ? prompt_end[slot] : 0;
      const bool keep_prefix = cap_skip_for_prefix && snap_capacity() > 0;
      const int64_t skip_end = lower_snaps ? d::prompt_skip_target(pos0, n, noted_end, kGroupRows, snap_cap, d::kPrefixAlign, true)
                               : keep_prefix ? (pos0 + n) : std::max(pos0 + n, noted_end);
      const d::PromptSkipPlan skip =
          d::PromptSkipPlan::make(kLayers, kLastKv, kWin, skip_end, all_heads, true, 0);
      for (int l = kLastKv + 1; l < kLayers; ++l) {
        upper_full_rows += n;
        upper_kept_rows += n - skip.out_row0(l, pos0, n);
      }
      total_prefill_rows += n;
      for (int r = 0; r < n; ++r) {
        seq[slot].push_back(t[r]);
        h[slot] = mix_h(h[slot], t[r]);
      }
      last_picks = {pick_from(h[slot])};
      pos[slot] += n;
      if (skip.active && pos[slot] < skip_end) prompt_skipped[slot] = true;
      else if (pos[slot] >= skip_end) prompt_skipped[slot] = false;
      if (prompt_end[slot] > 0 && pos[slot] >= prompt_end[slot]) {
        if (upper_from[slot] > 0 && pos[slot] < upper_from[slot] + d::kUpperSpan) ++errors;  // it read missing window rows
        prompt_end[slot] = 0;
        prompt_skipped[slot] = false;
      }
      if (each) each(n - 1, 1);
    }

    void step(const int32_t *t, int rows, int slot) {
      if (slot < 0 || slot >= kSlots || !begun[slot] || rows < 1 || rows > kRowsCap || pos[slot] + rows > kCap) ++errors;
      if (pool.held_tokens(slot) < pos[slot] + rows) ++errors;
      last_picks.assign(static_cast<size_t>(rows), 0);
      for (int r = 0; r < rows; ++r) {
        seq[slot].push_back(t[r]);
        h[slot] = mix_h(h[slot], t[r]);
        last_picks[static_cast<size_t>(r)] = pick_from(h[slot]);
      }
      pos[slot] += rows;
    }

    void step_slots(const int *slot, const int32_t *t, int n) {
      if (n == 1) {
        step(t, 1, slot[0]);
        return;
      }
      ++errors;
    }

    std::vector<int32_t> tokens(int rows) {
      return std::vector<int32_t>(last_picks.begin(), last_picks.begin() + rows);
    }

    void logits(int rows, std::vector<float> &out) {
      out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
      for (int r = 0; r < rows; ++r) out[static_cast<size_t>(r) * kVocab + last_picks[static_cast<size_t>(r)]] = kTopLogit;
    }

    int64_t kv_pool_tokens() const { return pool.pool_tokens(); }
    int64_t kv_free_tokens() const { return pool.free_tokens(); }
    bool kv_reserve(int slot, int64_t tokens) { return pool.reserve(slot, tokens); }
    void kv_release(int slot) { pool.release(slot); }
    void kv_trim(int slot, int64_t tokens) { pool.trim(slot, tokens); }
    int64_t kv_held_tokens(int slot) const { return pool.held_tokens(slot); }
    bool kv_fork_shares() const { return pool.shared(); }

    int snap_capacity() const { return snap_cap; }
    uint64_t snap_host_bytes() const { return 8 * 1024 * 1024; }
    bool upper_ready(int slot) const {
      return !prompt_skipped[slot] && (upper_from[slot] == 0 || pos[slot] >= upper_from[slot] + d::kUpperSpan);
    }
    int64_t snap_prompt_min(int id) const {
      const auto &rec = snaps[static_cast<size_t>(id)];
      return rec.lower ? rec.pos + d::kUpperSpan : 0;
    }
    int snap_save(int slot) {
      if (prompt_skipped[slot] && (!lower_snaps || prompt_end[slot] - pos[slot] > kGroupRows)) {
        ++snap_refused_skipped;
        return -2;
      }
      int id = -1;
      for (size_t i = 0; i < snaps.size() && id < 0; ++i)
        if (!snaps[i].used) id = static_cast<int>(i);
      if (id < 0) {
        if (static_cast<int>(snaps.size()) >= snap_cap) return -1;
        snaps.emplace_back();
        id = static_cast<int>(snaps.size()) - 1;
      }
      auto &rec = snaps[static_cast<size_t>(id)];
      rec.used = true;
      rec.pos = pos[slot];
      rec.h = h[slot];
      rec.seq = seq[slot];
      rec.lower = !upper_ready(slot);
      lower_saves += rec.lower;
      ++snap_saves;
      return id;
    }
    void snap_free(int id) { snaps[static_cast<size_t>(id)].used = false; }
    void snap_restore(int slot, int id) {
      const auto &rec = snaps[static_cast<size_t>(id)];
      pos[slot] = rec.pos;
      upper_from[slot] = rec.lower ? rec.pos : 0;
      prompt_end[slot] = 0;
      prompt_skipped[slot] = false;
      h[slot] = rec.h;
      seq[slot] = rec.seq;
      begun[slot] = true;
      ++snap_restores;
    }
    void snap_fork(int dst, int src, int id) {
      const auto &rec = snaps[static_cast<size_t>(id)];
      if (!pool.share(dst, src, rec.pos)) ++errors;
      pos[dst] = rec.pos;
      upper_from[dst] = rec.lower ? rec.pos : 0;
      prompt_end[dst] = 0;
      prompt_skipped[dst] = false;
      h[dst] = rec.h;
      seq[dst] = rec.seq;
      begun[dst] = true;
    }
    bool snap_live(int slot) const { return pos[slot] > 0 && upper_ready(slot); }
    void resume_sequence(int slot) { begun[slot] = true; }
  };

  // Exact 16,235-token prompt shape from prefill_v6p9_tp8_int8_pf_prefix_16k (4096 + 4096 + 4096 + 3947).
  std::vector<int32_t> prompt_16k(16235);
  for (size_t i = 0; i < prompt_16k.size(); ++i) prompt_16k[i] = static_cast<int32_t>(1 + (i * 131 + 17) % (kVocab - 1));
  const auto ref_16k = hash_reference(prompt_16k, 16);

  // 1. Pre-fix reproduction: uncapped multi-chunk skip refuses all 3 interior snapshots -> warm cached=0.
  {
    Prefix16kPromptSkipModel fm;
    fm.cap_skip_for_prefix = false;
    d::StepAdapter<Prefix16kPromptSkipModel> adapter(fm, 4096, {}, d::kPrefixAlign);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    bc.prefix_min_tokens = 1024;
    bc.prefix_mark_min = 1024;
    bc.lookup = 0;
    core::BatchEngine eng(adapter, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp;
    sp.max_tokens = 16;
    sp.temperature = 0.0f;
    eng.submit(1, prompt_16k, sp);
    const bool ok1 = col.wait_finished(1);
    const int cold_rows = fm.total_prefill_rows;
    const int cold_refused = fm.snap_refused_skipped;
    eng.submit(2, prompt_16k, sp);
    const bool ok2 = col.wait_finished(2);
    const int warm_rows = fm.total_prefill_rows - cold_rows;
    const auto st = eng.stats();
    eng.stop();
    expect(ok1 && ok2 && cold_refused == 3 && fm.snap_refused_skipped == 6 && fm.snap_saves == 0 && st.prefix_hits == 0 &&
               warm_rows == 16235,
           "P12-B repro: uncapped multi-chunk PromptSkipPlan refuses 4K/8K/12K snapshots and yields warm cached=0");
  }

  // 2. Post-fix verification: capping skip_end at each call boundary saves 4K/8K/12K exact snapshots,
  //    keeps >65% intra-chunk upper-layer skip, hits cached=12288 on warm 16K, and hits 8192 on shared turns.
  {
    Prefix16kPromptSkipModel fm;
    fm.cap_skip_for_prefix = true;
    d::StepAdapter<Prefix16kPromptSkipModel> adapter(fm, 4096, {}, d::kPrefixAlign);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    bc.prefix_min_tokens = 1024;
    bc.prefix_mark_min = 1024;
    bc.lookup = 0;
    core::BatchEngine eng(adapter, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp;
    sp.max_tokens = 16;
    sp.temperature = 0.0f;

    eng.submit(1, prompt_16k, sp);
    const bool ok1 = col.wait_finished(1);
    const int cold_rows = fm.total_prefill_rows;
    const uint64_t hits_after_1 = eng.stats().prefix_hits;
    const double skip_pct =
        fm.upper_full_rows > 0 ? 100.0 * (1.0 - static_cast<double>(fm.upper_kept_rows) / static_cast<double>(fm.upper_full_rows)) : 0.0;

    eng.submit(2, prompt_16k, sp);
    const bool ok2 = col.wait_finished(2);
    const int warm_rows = fm.total_prefill_rows - cold_rows;
    const uint64_t hits_after_2 = eng.stats().prefix_hits;

    // Sibling prompt diverging right after 8,192 tokens -> must hit the 8,192 snapshot.
    std::vector<int32_t> prompt_div8k = prompt_16k;
    prompt_div8k.resize(9000);
    for (size_t i = 8192; i < prompt_div8k.size(); ++i) prompt_div8k[i] = static_cast<int32_t>(1 + ((i * 73 + 9) % (kVocab - 1)));
    const auto ref_div8k = hash_reference(prompt_div8k, 16);
    const int rows_before_3 = fm.total_prefill_rows;
    eng.submit(3, prompt_div8k, sp);
    const bool ok3 = col.wait_finished(3);
    const int div8k_rows = fm.total_prefill_rows - rows_before_3;
    const uint64_t hits_after_3 = eng.stats().prefix_hits;
    eng.stop();

    expect(ok1 && ok2 && ok3 && fm.errors == 0 && fm.snap_refused_skipped == 0 && fm.snap_saves == 3 && skip_pct > 65.0 &&
               hits_after_1 == 0 && col.toks[1] == ref_16k && (hits_after_2 - hits_after_1) == 12288 && warm_rows == 3947 &&
               col.toks[2] == ref_16k && fm.snap_restores >= 2 && (hits_after_3 - hits_after_2) == 8192 &&
               div8k_rows == (9000 - 8192) && col.toks[3] == ref_div8k,
           "P12-B fix: 16K warm prefix hits cached=12288 (3947 rows, bit-exact), 8K sibling hits cached=8192, intra-chunk skip=" +
               std::to_string(static_cast<int>(skip_pct)) + "%");
  }

  // 3. Lower-only snapshots: the cold 16K run computes layers 21..39 only near its end and leaves a lower-only snapshot at
  //    12,288. The same prompt continues from it. A 14,000-token sibling needs upper rows below 12,288, so it runs cold
  //    and leaves a full snapshot, which a 13,500-token sibling then continues from.
  {
    Prefix16kPromptSkipModel fm;
    fm.lower_snaps = true;
    d::StepAdapter<Prefix16kPromptSkipModel> adapter(fm, 4096, {}, d::kPrefixAlign);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    bc.prefix_min_tokens = 1024;
    bc.prefix_mark_min = 1024;
    bc.lookup = 0;
    core::BatchEngine eng(adapter, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp;
    sp.max_tokens = 16;
    sp.temperature = 0.0f;
    auto run = [&](uint64_t id, const std::vector<int32_t> &p) {  // the rows it prefilled, -1: a wrong output
      const int rows0 = fm.total_prefill_rows;
      eng.submit(id, p, sp);
      return col.wait_finished(id) && col.toks[id] == hash_reference(p, 16) ? fm.total_prefill_rows - rows0 : -1;
    };
    auto sibling = [&](size_t n, int salt) {
      std::vector<int32_t> p(prompt_16k.begin(), prompt_16k.begin() + static_cast<std::ptrdiff_t>(n));
      for (size_t i = 12288; i < n; ++i) p[i] = static_cast<int32_t>(1 + (i * 73 + static_cast<size_t>(salt)) % (kVocab - 1));
      return p;
    };
    const int cold = run(1, prompt_16k), cold_lower = fm.lower_saves, cold_saves = fm.snap_saves;
    const int64_t upper_kept = fm.upper_kept_rows;
    const int warm = run(2, prompt_16k);
    const int sib_a = run(3, sibling(14000, 5));
    const int sib_b = run(4, sibling(13500, 11));
    eng.stop();
    expect(cold == 16235 && cold_saves == 1 && cold_lower == 1 && upper_kept < 19 * d::kUpperSpan && warm == 3947 &&
               sib_a == 14000 && sib_b == 13500 - 12288 && fm.errors == 0,
           "lower-only snapshot: the 16K repeat prefills 3947 rows, a short sibling runs cold, the next one hits 12288");
  }
}

// =====================================================================================================================
// Part J: P14-B 1.0 TiB RAM-REST + Multi-Order SuffixDrafter Beam-Tree Fusion & Zero-Latency Async Prefetch
// =====================================================================================================================

struct P14bTreeCheck {
  bool valid = false;
  int max_depth = 0;
  int beam0_depth = 0;
};

P14bTreeCheck check_p14b_tree(const std::vector<int32_t> &drafts, const std::vector<int> &parents, int max_nodes,
                              int max_depth) {
  P14bTreeCheck out{};
  const int R = static_cast<int>(parents.size());
  if (R < 2 || R > max_nodes || drafts.size() + 1 != parents.size() || parents[0] != -1) return out;
  std::vector<int> dep(static_cast<size_t>(R), 0);
  int max_d = 0;
  for (int j = 1; j < R; ++j) {
    const int p = parents[static_cast<size_t>(j)];
    if (p < 0 || p >= j) return out;
    dep[static_cast<size_t>(j)] = dep[static_cast<size_t>(p)] + 1;
    if (dep[static_cast<size_t>(j)] > max_depth) return out;
    max_d = std::max(max_d, dep[static_cast<size_t>(j)]);
    for (int prev = p + 1; prev < j; ++prev) {
      if (parents[static_cast<size_t>(prev)] == p &&
          drafts[static_cast<size_t>(prev - 1)] == drafts[static_cast<size_t>(j - 1)]) {
        return out;
      }
    }
  }
  int cur = 0, b0 = 0;
  while (true) {
    int nxt = -1;
    for (int j = cur + 1; j < R; ++j) {
      if (parents[static_cast<size_t>(j)] == cur) {
        nxt = j;
        break;
      }
    }
    if (nxt < 0) break;
    ++b0;
    cur = nxt;
  }
  out.valid = true;
  out.max_depth = max_d;
  out.beam0_depth = b0;
  return out;
}

// Host fake mimicking DeepSeek-V4.1 DSpark beam16 StepAdapter (R <= 16 native trees, depth-5 Beam-0 + 10 side nodes).
struct P14bBeamTreeModel final : core::StepModel {
  enum : int { kTreeBudget = 16, kBeam0Depth = 5 };
  enum : int64_t { kCap = 4096 };

  struct SlotState {
    std::vector<int32_t> seq;
    uint64_t h = kSeed;
    std::vector<int> parents;
  };

  int num_slots = 1;
  bool emit_beam_tree = true;
  int verify_sleep_us = 0;
  std::vector<int32_t> rule_stem;
  std::vector<int32_t> rule_cont;

  std::vector<SlotState> st;
  int32_t last_pf_pick = 1;
  std::vector<int32_t> last_picks;
  std::vector<int> last_seg_slots;
  std::vector<std::vector<std::vector<int32_t>>> last_seg_seqs;
  std::vector<std::vector<uint64_t>> last_seg_hs;

  // Last emitted DSpark tree before BatchEngine fusion (for bit-identical fallback check).
  std::vector<int32_t> last_dspark_drafts;
  std::vector<int> last_dspark_parents;

  std::atomic<int> draft_calls{0};
  std::atomic<int> verify_calls{0};
  std::atomic<int> tree_verify_calls{0};
  std::atomic<int> tree_errors{0};
  std::atomic<int> max_verified_rows{0};
  std::atomic<int> max_verified_depth{0};
  std::atomic<int> unchanged_tree_verifies{0};

  explicit P14bBeamTreeModel(int slots_in = 1) : num_slots(slots_in), st(static_cast<size_t>(slots_in)) {}

  int32_t target_next(const std::vector<int32_t> &seq, uint64_t h) const {
    if (!rule_stem.empty() && !rule_cont.empty()) {
      const size_t sl = rule_stem.size();
      for (size_t k = 0; k < rule_cont.size(); ++k) {
        const size_t need = sl + k;
        if (seq.size() >= need) {
          bool ok = true;
          for (size_t i = 0; i < sl && ok; ++i) ok &= (seq[seq.size() - need + i] == rule_stem[i]);
          for (size_t i = 0; i < k && ok; ++i) ok &= (seq[seq.size() - k + i] == rule_cont[i]);
          if (ok) return rule_cont[k];
        }
      }
    }
    return pick_from(h);
  }

  int64_t vocab() const override { return kVocab; }
  int64_t capacity() const override { return kCap; }
  int slots() const override { return num_slots; }
  int max_rows() const override { return num_slots * kTreeBudget; }
  int seg_rows_max() const override { return kTreeBudget; }
  int step_rows_at(int sequences) const override { return sequences <= 1 ? kTreeBudget : sequences * (1 + kBeam0Depth); }
  int prefill_chunk() const override { return 1024; }
  bool unequal_segments() const override { return true; }
  std::vector<RowClasses> conf_layouts(int sequences) const override {
    if (sequences == 0) return {RowClasses{0, 0, 0}};
    return {};
  }
  int draft_depth(int sequences) const override { return sequences <= 1 ? kBeam0Depth : 4; }
  bool verifies_trees(std::span<const int> sl, std::span<const int>) const override { return sl.size() == 1; }
  bool supports_sam_branch() const override { return true; }
  std::vector<int> draft_parents(int slot) const override { return st[static_cast<size_t>(slot)].parents; }

  void begin(int slot) override {
    auto &s = st[static_cast<size_t>(slot)];
    s.seq.clear();
    s.h = kSeed;
    s.parents.clear();
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    auto &s = st[static_cast<size_t>(slot)];
    for (int i = 0; i < n; ++i) {
      s.seq.push_back(tokens[i]);
      s.h = mix_h(s.h, tokens[i]);
    }
    last_pf_pick = target_next(s.seq, s.h);
  }

  int32_t prefill_pick() override { return last_pf_pick; }
  void prefill_logits(std::vector<float> &row) override {
    row.assign(kVocab, -2.0f);
    row[static_cast<size_t>(last_pf_pick)] = kTopLogit;
  }

  void step(const std::vector<int> &slots_in, const int32_t *tokens) override {
    last_picks.assign(slots_in.size(), 0);
    for (size_t i = 0; i < slots_in.size(); ++i) {
      auto &s = st[static_cast<size_t>(slots_in[i])];
      s.seq.push_back(tokens[i]);
      s.h = mix_h(s.h, tokens[i]);
      last_picks[i] = target_next(s.seq, s.h);
    }
  }

  void picks(int rows, int32_t *out) override {
    for (int r = 0; r < rows; ++r) out[r] = last_picks[static_cast<size_t>(r)];
  }
  void logits(int rows, std::vector<float> &out) override {
    out.assign(static_cast<size_t>(rows) * kVocab, -2.0f);
    for (int r = 0; r < rows; ++r)
      out[static_cast<size_t>(r) * kVocab + static_cast<size_t>(last_picks[static_cast<size_t>(r)])] = kTopLogit;
  }

  std::vector<int32_t> build_dspark_beam16(int slot, int32_t anchor, int depth) {
    auto &s = st[static_cast<size_t>(slot)];
    s.parents.clear();
    if (depth <= 0) return {};
    ++draft_calls;
    const int d0 = std::min(depth, static_cast<int>(kBeam0Depth));
    std::vector<int32_t> sim_seq = s.seq;
    uint64_t sim_h = s.h;
    sim_seq.push_back(anchor);
    sim_h = mix_h(sim_h, anchor);

    std::vector<int32_t> drafts;
    drafts.reserve(kTreeBudget - 1);
    if (!emit_beam_tree) {
      for (int k = 0; k < d0; ++k) {
        const int32_t tok = target_next(sim_seq, sim_h);
        drafts.push_back(tok);
        sim_seq.push_back(tok);
        sim_h = mix_h(sim_h, tok);
      }
      return drafts;
    }

    // Build a full 16-node DSpark beam16 tree: root 0 + Beam-0 chain 1..d0 + (15-d0) deterministic side nodes.
    s.parents.reserve(kTreeBudget);
    s.parents.push_back(-1);
    for (int k = 0; k < d0; ++k) {
      const int32_t tok = target_next(sim_seq, sim_h);
      drafts.push_back(tok);
      s.parents.push_back(k);
      sim_seq.push_back(tok);
      sim_h = mix_h(sim_h, tok);
    }
    const int side_parents[10] = {0, 6, 7, 1, 9, 0, 11, 2, 13, 3};
    for (int si = 0; si < 10 && static_cast<int>(s.parents.size()) < kTreeBudget; ++si) {
      const int p = std::min(side_parents[si], static_cast<int>(s.parents.size()) - 1);
      int32_t alt = 1 + static_cast<int32_t>((static_cast<uint64_t>(anchor) * 31ull + static_cast<uint64_t>(si) * 97ull +
                                              static_cast<uint64_t>(s.seq.size()) * 13ull) %
                                             static_cast<uint64_t>(kVocab - 1));
      // Guarantee distinct sibling tokens under parent p.
      for (int tries = 0; tries < 16; ++tries) {
        bool dup = false;
        for (int u = p + 1; u < static_cast<int>(s.parents.size()); ++u)
          if (s.parents[static_cast<size_t>(u)] == p && drafts[static_cast<size_t>(u - 1)] == alt) dup = true;
        if (!dup) break;
        alt = 1 + (alt % (kVocab - 1));
      }
      drafts.push_back(alt);
      s.parents.push_back(p);
    }
    last_dspark_drafts = drafts;
    last_dspark_parents = s.parents;
    return drafts;
  }

  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int) override {
    return build_dspark_beam16(slot, first, depth);
  }

  void verify(const std::vector<SpecSeg> &segs) override {
    if (verify_sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(verify_sleep_us));
    ++verify_calls;
    last_picks.clear();
    last_seg_slots.clear();
    last_seg_seqs.clear();
    last_seg_hs.clear();
    for (const auto &seg : segs) {
      int prev_max_r = max_verified_rows.load();
      while (seg.rows > prev_max_r && !max_verified_rows.compare_exchange_weak(prev_max_r, seg.rows)) {}
      if (seg.rows > kTreeBudget) ++tree_errors;
      std::vector<int> dep(static_cast<size_t>(seg.rows), 0);
      int seg_max_d = 0;
      if (seg.parent != nullptr) {
        ++tree_verify_calls;
        if (seg.parent[0] != -1) ++tree_errors;
        for (int r = 1; r < seg.rows; ++r) {
          const int p = seg.parent[r];
          if (p < 0 || p >= r) {
            ++tree_errors;
          } else {
            dep[static_cast<size_t>(r)] = dep[static_cast<size_t>(p)] + 1;
            seg_max_d = std::max(seg_max_d, dep[static_cast<size_t>(r)]);
          }
        }
        if (static_cast<size_t>(seg.rows) == last_dspark_parents.size()) {
          bool same = true;
          for (int r = 0; r < seg.rows && same; ++r) same &= (seg.parent[r] == last_dspark_parents[static_cast<size_t>(r)]);
          for (int r = 1; r < seg.rows && same; ++r) same &= (seg.tokens[r] == last_dspark_drafts[static_cast<size_t>(r - 1)]);
          if (same) ++unchanged_tree_verifies;
        }
      } else {
        seg_max_d = seg.rows - 1;
      }
      int prev_max_d = max_verified_depth.load();
      while (seg_max_d > prev_max_d && !max_verified_depth.compare_exchange_weak(prev_max_d, seg_max_d)) {}

      const auto &s = st[static_cast<size_t>(seg.slot)];
      std::vector<std::vector<int32_t>> rseqs(static_cast<size_t>(seg.rows));
      std::vector<uint64_t> rhs(static_cast<size_t>(seg.rows));
      for (int r = 0; r < seg.rows; ++r) {
        const int par = seg.parent ? seg.parent[r] : (r - 1);
        rseqs[static_cast<size_t>(r)] = par < 0 ? s.seq : rseqs[static_cast<size_t>(par)];
        rhs[static_cast<size_t>(r)] = par < 0 ? s.h : rhs[static_cast<size_t>(par)];
        rseqs[static_cast<size_t>(r)].push_back(seg.tokens[r]);
        rhs[static_cast<size_t>(r)] = mix_h(rhs[static_cast<size_t>(r)], seg.tokens[r]);
        last_picks.push_back(target_next(rseqs[static_cast<size_t>(r)], rhs[static_cast<size_t>(r)]));
      }
      last_seg_slots.push_back(seg.slot);
      last_seg_seqs.push_back(std::move(rseqs));
      last_seg_hs.push_back(std::move(rhs));
    }
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    std::vector<std::vector<int32_t>> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      const int sl = last_seg_slots[i];
      auto &s = st[static_cast<size_t>(sl)];
      const int last_row = a[i].path ? a[i].path[a[i].n - 1] : (a[i].n - 1);
      s.seq = last_seg_seqs[i][static_cast<size_t>(last_row)];
      s.h = last_seg_hs[i][static_cast<size_t>(last_row)];
      if (a[i].depth > 0 && a[i].next != nullptr) {
        out[i] = build_dspark_beam16(sl, a[i].next[a[i].n - 1], a[i].depth);
      } else {
        s.parents.clear();
      }
    }
    return out;
  }
};

void test_p14b_ram_rest_beam_tree_fusion_and_prefetch() {
  // (a1) Unit test: non-empty 16-node DSpark beam16 tree + GlobalRamCorpus Beam-0 depth-5 leaf match
  //      extends Beam-0 to depth 14 inside R <= 16 while preserving Beam-0 depth-5 IDs/parents and tree invariants.
  {
    auto corpus = core::GlobalRamCorpus::create({.ram_budget_bytes = 8ull << 20});
    // Corpus holds a 5-gram Beam-0 leaf pattern {501..505} followed by 9 exact tokens {601..609}.
    std::vector<int32_t> doc = {71, 72, 73, 501, 502, 503, 504, 505, 601, 602, 603, 604, 605, 606, 607, 608, 609, 79};
    corpus->ingest(doc);

    core::SuffixDrafter sam(3, 1024, corpus);
    std::vector<int32_t> hist = {901, 902, 903, 904, 905, 906};  // no root match in corpus!
    sam.push(hist.data(), hist.size());

    // Original 16-node DSpark beam16 tree (Beam-0 depth 5 at indices 1..5 + 10 side-branch nodes 6..15).
    std::vector<int32_t> drafts = {501, 502, 503, 504, 505, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810};
    std::vector<int> parents = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 1, 9, 0, 11, 2, 13, 3};
    const core::SuffixProposal empty_direct;

    const auto res = sam.fuse_beam_tree(drafts, parents, empty_direct, 16, 15, 5, kVocab);
    const auto chk = check_p14b_tree(drafts, parents, 16, 15);
    bool b0_intact = parents.size() == 16 && drafts.size() == 15;
    for (int j = 0; j < 6 && b0_intact; ++j) b0_intact &= (parents[static_cast<size_t>(j)] == j - 1);
    for (int j = 0; j < 5 && b0_intact; ++j) b0_intact &= (drafts[static_cast<size_t>(j)] == 501 + j);
    // Verify top surviving side node 6 (parent 0, token 801) stayed intact and grafted chain 7..15 holds 601..609.
    bool ext_ok = b0_intact && parents[6] == 0 && drafts[5] == 801 && parents[7] == 5 && drafts[6] == 601;
    for (int k = 1; k < 9 && ext_ok; ++k) {
      ext_ok &= (parents[static_cast<size_t>(7 + k)] == 6 + k && drafts[static_cast<size_t>(6 + k)] == 601 + k);
    }
    expect(res.modified && res.grafted_nodes == 9 && res.pruned_nodes == 9 && res.beam0_depth_before == 5 &&
               res.beam0_depth_after == 14 && chk.valid && chk.max_depth == 14 && ext_ok &&
               sam.last_graft_count() == 9 && sam.last_graft_mask() != 0ull,
           "P14-B fuse_beam_tree extends Beam-0 depth-5 leaf to depth 14 inside R=16 with intact Beam-0 IDs & parents");

    // Partial root match (3-gram match_len=3) grafts cleanly onto an 8-node beam8 tree inside R <= 16.
    std::vector<int32_t> doc_part = {904, 905, 906, 501, 777, 778, 779};
    corpus->ingest(doc_part);
    const auto part_direct = sam.propose(8, 3, kVocab);
    std::vector<int32_t> b8_drafts = {501, 502, 503, 504, 505, 811, 812};
    std::vector<int> b8_parents = {-1, 0, 1, 2, 3, 4, 0, 1};
    const auto r_b8 = sam.fuse_beam_tree(b8_drafts, b8_parents, part_direct, 16, 15, 5, kVocab);
    const auto chk_b8 = check_p14b_tree(b8_drafts, b8_parents, 16, 15);
    bool has_part_tok = std::find(b8_drafts.begin(), b8_drafts.end(), 777) != b8_drafts.end();
    expect(r_b8.modified && r_b8.pruned_nodes <= 1 && chk_b8.valid && chk_b8.max_depth >= 12 && has_part_tok,
           "P14-B fuse_beam_tree grafts both Beam-0 leaf extension and partial root match into beam8 tree inside R<=16");
  }

  // (a2) End-to-end BatchEngine test: non-empty DSpark beam16 tree + GlobalRamCorpus Beam-0 depth-5 leaf extension
  //      reaches depth 12..15 inside R <= 16, stays bit-exact, and beats depth-5 tau cleanly.
  {
    // Target matches Beam-0's 5 tokens (stem) -> outputs 10 continuation tokens (total 15 drafts from root!).
    std::vector<int32_t> prompt_seed = {40, 41, 42, 43, 44, 45, 46, 47};
    // Compute exact deterministic 5 tokens emitted after prompt_seed (from hash chain).
    uint64_t h = kSeed;
    for (int32_t t : prompt_seed) h = mix_h(h, t);
    const int32_t first_tok = pick_from(h);
    h = mix_h(h, first_tok);
    std::vector<int32_t> b0_5(5);
    for (int k = 0; k < 5; ++k) {
      b0_5[static_cast<size_t>(k)] = pick_from(h);
      h = mix_h(h, b0_5[static_cast<size_t>(k)]);
    }
    std::vector<int32_t> leaf_cont(10);
    for (int k = 0; k < 10; ++k) leaf_cont[static_cast<size_t>(k)] = 1400 + k;

    // Session 1 seeds GlobalRamCorpus with a different prefix + b0_5 + leaf_cont so Session 2 has NO root match,
    // ONLY a Beam-0 depth-5 leaf match in GlobalRamCorpus!
    std::vector<int32_t> session1 = {11, 12, 13, 14, 15, 16};
    session1.insert(session1.end(), b0_5.begin(), b0_5.end());
    session1.insert(session1.end(), leaf_cont.begin(), leaf_cont.end());
    session1.push_back(19);

    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 20;

    // Baseline (lookup = 0): pure DSpark beam16 (max depth 5).
    std::vector<int32_t> ref_out;
    int ref_verifies = 0, ref_max_d = 0;
    {
      P14bBeamTreeModel m_ref(1);
      m_ref.rule_stem = b0_5;
      m_ref.rule_cont = leaf_cont;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.lookup = 0;
      ref_out = run_one_fresh(m_ref, bc, prompt_seed, sp);
      ref_verifies = m_ref.verify_calls.load();
      ref_max_d = m_ref.max_verified_depth.load();
    }

    // P14-B (lookup = 3): Session 1 populates GlobalRamCorpus -> Session 2 fuses Beam-0 depth-5 leaf to depth 15!
    P14bBeamTreeModel m_p14(1);
    m_p14.rule_stem = b0_5;
    m_p14.rule_cont = leaf_cont;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    core::BatchEngine eng(m_p14, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp_seed = sp;
    sp_seed.max_tokens = 2;
    eng.submit(1, session1, sp_seed);
    col.wait_finished(1);
    const int ver_before = m_p14.verify_calls.load();
    m_p14.max_verified_depth.store(0);
    m_p14.max_verified_rows.store(0);

    eng.submit(2, prompt_seed, sp);
    const bool done2 = col.wait_finished(2);
    const int ver_s2 = m_p14.verify_calls.load() - ver_before;
    const auto st = eng.stats();
    eng.stop();

    expect(done2 && col.toks[2] == ref_out && ref_out.size() == 20 && m_p14.tree_errors.load() == 0 &&
               ref_max_d == 5 && m_p14.max_verified_rows.load() <= 16 && m_p14.max_verified_depth.load() >= 12 &&
               ver_s2 < ref_verifies && st.lookup_accepted_tokens >= 8,
           "P14-B BatchEngine fuses GlobalRamCorpus Beam-0 leaf into beam16 tree (depth=" +
               std::to_string(m_p14.max_verified_depth.load()) + ", R<=" +
               std::to_string(m_p14.max_verified_rows.load()) + ", verifies " + std::to_string(ver_s2) + " vs " +
               std::to_string(ref_verifies) + ", bit-exact)");
  }

  // (b) High-confidence match_len >= 5 root match (rate >= 0.50) skips GPU DSpark cleanly inside R <= 16,
  //     and stops skipping when empirical acceptance rate falls below 0.50.
  {
    auto corpus = core::GlobalRamCorpus::create({.ram_budget_bytes = 8ull << 20});
    std::vector<int32_t> stem5 = {310, 311, 312, 313, 314};
    std::vector<int32_t> cont14(14);
    for (int i = 0; i < 14; ++i) cont14[static_cast<size_t>(i)] = 1600 + i;
    std::vector<int32_t> doc = {21, 22, 23};
    doc.insert(doc.end(), stem5.begin(), stem5.end());
    doc.insert(doc.end(), cont14.begin(), cont14.end());
    corpus->ingest(doc);

    core::SuffixDrafter sam(3, 1024, corpus);
    sam.push(stem5.data(), stem5.size());
    const auto prop = sam.propose_tree(15, 15, 3, kVocab, false);
    const bool skip_hi = prop.match_len == 5 && prop.tokens.size() >= 8 && prop.tokens.size() <= 15 &&
                         sam.replaces_beam_launch(prop) && !sam.replaces_launch(prop);
    // Drop empirical rate below 0.50 -> replaces_beam_launch must return false.
    sam.observe(10, 0);
    sam.observe(10, 0);
    sam.observe(10, 0);
    const bool skip_lo = sam.rate() < 0.50f && !sam.replaces_beam_launch(prop);
    expect(skip_hi && skip_lo,
           "P14-B replaces_beam_launch fires on match_len=5 (depth 8..15, rate>=0.50) and gates off at rate<0.50");

    // End-to-end BatchEngine DSpark skip on an exact 5-token root match (stem4 + first_tok = match_len 5,
    // strictly below both legacy 6-gram first_draft skip and 16-gram replaces_launch!).
    std::vector<int32_t> stem4 = {320, 321, 322, 323};
    std::vector<int32_t> p_seed = {51, 52, 53};
    p_seed.insert(p_seed.end(), stem4.begin(), stem4.end());
    p_seed.insert(p_seed.end(), cont14.begin(), cont14.end());

    std::vector<int32_t> p_query = {61, 62, 63};
    p_query.insert(p_query.end(), stem4.begin(), stem4.end());

    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 14;

    std::vector<int32_t> ref_skip;
    {
      P14bBeamTreeModel m_ref(1);
      m_ref.rule_stem = stem4;
      m_ref.rule_cont = cont14;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.lookup = 0;
      ref_skip = run_one_fresh(m_ref, bc, p_query, sp);
    }

    P14bBeamTreeModel m_skip(1);
    m_skip.rule_stem = stem4;
    m_skip.rule_cont = cont14;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    core::BatchEngine eng(m_skip, bc);
    Collect col;
    eng.start(&col);
    core::SamplingParams sp1 = sp;
    sp1.max_tokens = 1;
    eng.submit(1, p_seed, sp1);
    col.wait_finished(1);
    const int drafts_before = m_skip.draft_calls.load();
    const int ver_before = m_skip.verify_calls.load();
    m_skip.max_verified_rows.store(0);

    eng.submit(2, p_query, sp);
    const bool ok2 = col.wait_finished(2);
    const int drafts_s2 = m_skip.draft_calls.load() - drafts_before;
    const int ver_s2 = m_skip.verify_calls.load() - ver_before;
    const auto st = eng.stats();
    eng.stop();

    expect(ok2 && col.toks[2] == ref_skip && ref_skip.size() == 14 && drafts_s2 == 0 && ver_s2 <= 2 &&
               m_skip.max_verified_rows.load() <= 16 && m_skip.tree_errors.load() == 0 && st.lookup_steps > 0 &&
               st.lookup_accepted_tokens >= 10,
           "P14-B high-confidence match_len>=5 root match skips GPU DSpark (draft_calls=0, R<=16, bit-exact)");
  }

  // (c) Fallback when GlobalRamCorpus has no hit: original DSpark beam tree stays bit-identical.
  {
    auto corpus = core::GlobalRamCorpus::create({.ram_budget_bytes = 4ull << 20});
    core::SuffixDrafter sam(3, 1024, corpus);
    std::vector<int32_t> hist = {101, 102, 103, 104, 105};
    sam.push(hist.data(), hist.size());
    std::vector<int32_t> orig_d = {201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215};
    std::vector<int> orig_p = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 1, 9, 0, 11, 2, 13, 3};
    auto d_copy = orig_d;
    auto p_copy = orig_p;
    const auto res = sam.fuse_beam_tree(d_copy, p_copy, {}, 16, 15, 5, kVocab);
    expect(!res.modified && d_copy == orig_d && p_copy == orig_p && sam.last_graft_mask() == 0ull,
           "P14-B fuse_beam_tree leaves DSpark beam tree bit-identical when GlobalRamCorpus has no hit");

    // End-to-end novel prompt: zero hits -> every verified DSpark tree is bit-identical to original.
    std::vector<int32_t> novel_p = {1701, 1702, 1703, 1704, 1705, 1706, 1707, 1708};
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 24;
    std::vector<int32_t> ref_novel;
    {
      P14bBeamTreeModel m_ref(1);
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.lookup = 0;
      ref_novel = run_one_fresh(m_ref, bc, novel_p, sp);
    }
    {
      P14bBeamTreeModel m_nov(1);
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.lookup = 3;
      const auto got = run_one_fresh(m_nov, bc, novel_p, sp);
      expect(got == ref_novel && m_nov.tree_verify_calls.load() > 0 &&
                 m_nov.unchanged_tree_verifies.load() == m_nov.tree_verify_calls.load() &&
                 m_nov.tree_errors.load() == 0,
             "P14-B BatchEngine preserves bit-identical DSpark beam tree on GlobalRamCorpus miss");
    }
  }

  // (d) Thread-safe async prefetch under repeated steps, concurrent corpus ingestion, and request cancellation.
  {
    auto corpus = core::GlobalRamCorpus::create({.ram_budget_bytes = 8ull << 20});
    std::vector<int32_t> base_doc = {410, 411, 412, 413, 414, 415, 416, 1801, 1802, 1803, 1804, 1805, 1806, 1807, 1808, 1809};
    corpus->ingest(base_doc);

    std::atomic<bool> stop_writer{false};
    std::thread writer([&] {
      std::vector<int32_t> noise(24);
      int seq = 0;
      while (!stop_writer.load(std::memory_order_relaxed) && seq < 256) {
        for (size_t i = 0; i < noise.size(); ++i) noise[i] = 1900 + ((seq + static_cast<int>(i)) % 100);
        corpus->ingest(noise);
        ++seq;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    });

    core::SuffixPrefetcher pf;
    core::SuffixDrafter sam(3, 1024, corpus);
    bool repeated_ok = true;
    for (int step = 0; step < 64 && repeated_ok; ++step) {
      core::VerifyPrefetchJob job;
      job.request_id = 100 + static_cast<uint64_t>(step % 4);
      job.base_pos = 16 + step;
      job.tail_len = 5;
      job.tail[0] = 410;
      job.tail[1] = 411;
      job.tail[2] = 412;
      job.tail[3] = 413;
      job.tail[4] = 414;
      job.rows = 3;
      job.seg_tokens[0] = 414;
      job.seg_tokens[1] = 415;
      job.seg_tokens[2] = 999;
      job.seg_parents[0] = -1;
      job.seg_parents[1] = 0;
      job.seg_parents[2] = 0;
      job.min_match = 3;
      job.max_cont = 15;
      job.vocab_limit = kVocab;
      job.corpus = corpus;

      const uint64_t gen = pf.submit(std::move(job));
      if (step % 5 == 4) {
        pf.cancel_and_wait(100 + static_cast<uint64_t>(step % 4));
        core::VerifyPrefetchResult stale;
        repeated_ok &= !pf.take(gen, stale);
        continue;
      }
      core::VerifyPrefetchResult res;
      repeated_ok &= pf.take(gen, res) && res.valid && res.rows == 3;
      if (repeated_ok) {
        sam.reset();
        const int32_t hseq[7] = {410, 411, 412, 413, 414, 415, 416};
        sam.push(hseq, 7);
        const auto prop = sam.propose_from_prefetch(res, 1, 416, 15, 15, 5, kVocab, true);
        repeated_ok &= (prop.match_len >= 7 && prop.tokens.size() == 9 && prop.tokens[0] == 1801 && prop.tokens[8] == 1809);
      }
    }
    stop_writer.store(true, std::memory_order_relaxed);
    writer.join();
    expect(repeated_ok && pf.completed_jobs() >= 40,
           "P14-B SuffixPrefetcher is thread-safe across 64 repeated steps, concurrent ingestion, and cancellation");

    // End-to-end BatchEngine repeated steps + mid-flight request cancellation + post-cancel exact completion.
    P14bBeamTreeModel m_c(2);
    m_c.verify_sleep_us = 1500;  // 1.5 ms simulated GPU verify window overlapped with async host prefetch
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 3;
    core::BatchEngine eng(m_c, bc);
    Collect col;
    eng.start(&col);

    std::vector<int32_t> p_cancel = {701, 702, 703, 704, 705, 706, 707, 708};
    std::vector<int32_t> p_after = {751, 752, 753, 754, 755, 756, 757, 758};
    core::SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 256;
    core::SamplingParams sp_after;
    sp_after.temperature = 0.0f;
    sp_after.max_tokens = 20;

    eng.submit(10, p_cancel, sp_long);
    const bool got_some = col.wait_tokens(10, 6, 5.0);
    eng.cancel(10);
    const bool fin_cancel = col.wait_finished(1, 10.0);

    eng.submit(11, p_after, sp_after);
    const bool fin_after = col.wait_finished(2, 10.0);
    eng.stop();

    std::vector<int32_t> ref_after;
    {
      P14bBeamTreeModel m_ref(1);
      core::BatchConfig bc0;
      bc0.eos_ids = {0};
      bc0.log_interval_s = 0;
      bc0.lookup = 0;
      ref_after = run_one_fresh(m_ref, bc0, p_after, sp_after);
    }

    expect(got_some && fin_cancel && col.fin[10] == core::Finish::cancelled && fin_after &&
               col.fin[11] == core::Finish::length && col.toks[11] == ref_after && m_c.tree_errors.load() == 0,
           "P14-B BatchEngine async prefetch handles repeated steps and mid-flight cancellation cleanly");
  }
}

}  // namespace

int main() {
  test_sam_dual_order_8way_and_cursor();
  test_sam_propose_after_and_series();
  test_sam_launch_skip_and_cold_start();
  test_sam_16k_latency_benchmark();
  test_batch_sam_cold_start_and_parity();
  test_batch_sam_per_slot_mixed_batch();
  test_batch_sam_hybrid_propose_after_and_branch();
  test_ds41_kv_pool_unit();
  test_ds41_prefix_cache_end_to_end();
  test_prefix_anchor_bpe_respell();
  test_mixed_load_itl_guard();
  test_p5e_grammar_draft_pruning_and_forced_tokens();
  test_p5e_zero_pad_het_batch_engine();
  test_p7a_ram_rest_and_token_recycling();
  test_p9_b1_nopad_and_draftless_lookup();
  test_p10d_draftless_lookup_graph_and_16k_guard();
  test_p12b_16k_prefix_skip_and_cow_hit();
  test_p14b_ram_rest_beam_tree_fusion_and_prefetch();

  std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
