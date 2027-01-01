// DeepSeek-V4.1-Flash serving test (host only): deepseek41::StepAdapter (include/xenithium/arch/deepseek41/serve.hpp)
// over a fake model with deepseek41::Model's step interface, alone and behind core::BatchEngine, and the server option
// checks. The fake's pick after each row is a hash of every token before it, so a lost, repeated or reordered row
// changes every later token.
// Checks: prompt calls split into steps of up to step_rows_cap rows; the first output token is the pick of the prompt's
// last row; one decode row per step; requests on the one slot start a fresh sequence; sampling and logprobs on the host
// logits; prompt logprobs line up with their rows across steps and calls; the refused options; the exchange switches;
// a CPU-pool timeout (the fake's test hook) ends only its request with an error, after the pool's late job, and the
// next requests run as on a fresh engine.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <latch>
#include <map>
#include <numeric>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/deepseek41/serve.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/settings/check.hpp"
#include "../src/arch/deepseek41/pp2_tp4.hpp"
#include "../src/arch/deepseek41/step_graph.hpp"
#include "../src/arch/deepseek41/prefill_schedule.hpp"
#include "../src/kernels/comm/wire_hop3.hpp"

namespace core = xenithium::core;
namespace d = xenithium::arch::deepseek41;
namespace serve = xenithium::serve;
namespace pp = d::pp2;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
bool throws(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

constexpr int kVocab = 1000;
constexpr int kRowsCap = 32;
constexpr float kTop = 8.0f;  // the pick's logit; every other logit is 0
constexpr uint64_t kSeed = 0x1234567;

uint64_t mix(uint64_t h, int32_t t) {
  h ^= static_cast<uint64_t>(t) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdull;
}
int32_t pick_of(uint64_t h) { return 1 + static_cast<int32_t>((h >> 17) % static_cast<uint64_t>(kVocab - 1)); }  // never 0 (the EOS here)

// deepseek41::Model's interface as the adapter uses it.
struct FakeConfig {
  int64_t vocab = 0;
};
struct FakeModel {
  FakeConfig cfg;
  int64_t cap = 4096;
  int64_t pos = 0;
  bool begun = false;
  uint64_t h = kSeed;
  std::vector<int32_t> picks;  // the last step's picks
  std::vector<int> steps;      // rows of every step
  int errors = 0;
  // The pool-timeout hook (this test only): step number fail_step (counted from 0 over the model's life) throws as
  // Model::cpu_timeout_check does, and a late pool job still runs for 50 ms after it; recover_after_pool_timeout waits
  // for that job, as the model waits for done == req.
  int fail_step = -1;
  bool recoverable = true;
  std::thread late;
  std::atomic<bool> late_busy{false};
  int steps_while_late = 0, recovered = 0;
  FakeModel() { cfg.vocab = kVocab; }
  ~FakeModel() {
    if (late.joinable()) late.join();
  }
  bool recover_after_pool_timeout(int wait_ms) {
    (void)wait_ms;
    if (!recoverable) return false;
    if (late.joinable()) late.join();
    ++recovered;
    begin_sequence();
    return true;
  }
  uint64_t pool_recoveries() const { return static_cast<uint64_t>(recovered); }
  int64_t capacity() const { return cap; }
  const FakeConfig &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  void begin_sequence() {
    pos = 0, h = kSeed, begun = true;
  }
  void step(const int32_t *t, int rows) {
    if (late_busy.load()) ++steps_while_late;
    if (static_cast<int>(steps.size()) == fail_step) {
      steps.push_back(rows);
      late_busy = true;
      late = std::thread([this] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        late_busy = false;
      });
      throw std::runtime_error("deepseek41 model: card 0 timed out waiting for the MoE CPU pool (> 600 ms): the step's output is wrong");
    }
    if (!begun || rows < 1 || rows > kRowsCap || pos + rows > cap) ++errors;
    steps.push_back(rows);
    picks.assign(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
      if (t[r] < 0 || t[r] >= kVocab) ++errors;
      h = mix(h, t[r]);
      picks[static_cast<size_t>(r)] = pick_of(h);
    }
    pos += rows;
  }
  std::vector<int32_t> tokens(int rows) {
    if (rows < 1 || rows > static_cast<int>(picks.size())) ++errors;
    return std::vector<int32_t>(picks.begin(), picks.begin() + std::min<size_t>(static_cast<size_t>(rows), picks.size()));
  }
  void logits(int rows, std::vector<float> &out) {
    if (rows < 1 || rows > static_cast<int>(picks.size())) ++errors;
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows && r < static_cast<int>(picks.size()); ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
};

// deepseek41::Model's interface of several sequences: each slot has its own history, so a row's pick depends only on
// the tokens of its own sequence. step_slots records the slots of every decode step.
template<int kSlots>
struct MultiModel {
  FakeConfig cfg;
  int64_t cap = 4096;
  int64_t pos[kSlots] = {};
  uint64_t h[kSlots] = {};
  bool begun[kSlots] = {};
  std::vector<int32_t> picks;
  std::vector<std::vector<int>> decode;  // the slots of every step_slots call
  int most = 0;                          // the most sequences in one decode step
  int errors = 0;
  MultiModel() { cfg.vocab = kVocab; }
  int slots() const { return kSlots; }
  int64_t capacity() const { return cap; }
  const FakeConfig &config() const { return cfg; }
  int step_rows_cap() const { return kRowsCap; }
  void begin_sequence(int slot) { pos[slot] = 0, h[slot] = kSeed, begun[slot] = true; }
  void step(const int32_t *t, int rows, int slot) {
    if (slot < 0 || slot >= kSlots || !begun[slot] || rows < 1 || rows > kRowsCap || pos[slot] + rows > cap) ++errors;
    picks.assign(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
      h[slot] = mix(h[slot], t[r]);
      picks[static_cast<size_t>(r)] = pick_of(h[slot]);
    }
    pos[slot] += rows;
  }
  void step_slots(const int *slot, const int32_t *t, int n) {
    if (n < 1 || n > kSlots) ++errors;
    decode.emplace_back(slot, slot + n);
    most = std::max(most, n);
    picks.assign(static_cast<size_t>(n), 0);
    uint32_t seen = 0;
    for (int r = 0; r < n; ++r) {
      const int sl = slot[r];
      if (sl < 0 || sl >= kSlots || !begun[sl] || (seen >> sl & 1u) || pos[sl] + 1 > cap) {
        ++errors;
        continue;
      }
      seen |= 1u << sl;
      h[sl] = mix(h[sl], t[r]);
      picks[static_cast<size_t>(r)] = pick_of(h[sl]);
      ++pos[sl];
    }
  }
  std::vector<int32_t> tokens(int rows) {
    if (rows < 1 || rows > static_cast<int>(picks.size())) ++errors;
    return std::vector<int32_t>(picks.begin(), picks.begin() + std::min<size_t>(static_cast<size_t>(rows), picks.size()));
  }
  void logits(int rows, std::vector<float> &out) {
    out.assign(static_cast<size_t>(rows) * kVocab, 0.0f);
    for (int r = 0; r < rows && r < static_cast<int>(picks.size()); ++r) out[static_cast<size_t>(r) * kVocab + picks[static_cast<size_t>(r)]] = kTop;
  }
};

using FakeMultiModel = MultiModel<4>;

// The greedy reply of a fresh sequence: n tokens after the prompt.
std::vector<int32_t> reference(const std::vector<int32_t> &prompt, int n) {
  uint64_t h = kSeed;
  for (int32_t t : prompt) h = mix(h, t);
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(pick_of(h));
    h = mix(h, out.back());
  }
  return out;
}

std::vector<int32_t> prompt_of(int i, int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 1 + (i * 131 + k * 7) % 200;
  return p;
}

// Steps a fresh request makes: its prompt in steps of up to kRowsCap rows (calls are whole steps: the chunk is a
// multiple of kRowsCap), then n - 1 decode steps of one row.
std::vector<int> expected_steps(int len, int n) {
  std::vector<int> s;
  for (int i = 0; i < len; i += kRowsCap) s.push_back(std::min(kRowsCap, len - i));
  for (int i = 1; i < n; ++i) s.push_back(1);
  return s;
}

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, std::string> err;
  std::map<uint64_t, int> lps;
  std::map<uint64_t, std::vector<core::TokenLogprob>> prompt_lps;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      auto &t = toks[e[i].id];
      t.insert(t.end(), e[i].tokens, e[i].tokens + e[i].n);
      lps[e[i].id] += static_cast<int>(e[i].logprobs.size());
      if (!e[i].prompt_logprobs.empty()) prompt_lps[e[i].id] = e[i].prompt_logprobs;
      if (e[i].finish != core::Finish::none) {
        fin[e[i].id] = e[i].finish;
        err[e[i].id] = e[i].error;
      }
    }
    cv.notify_all();
  }
  bool wait(size_t n, double s = 20) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return fin.size() >= n; });
  }
};

core::BatchConfig batch_config() {
  core::BatchConfig bc;
  bc.model.name = "deepseek41-fake";
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  return bc;
}

void graph_steps() {
  namespace k = xenithium::kernels;
  using Key = d::StepGraphKey;
  int32_t records[16 * k::kSegRec]{};
  int64_t pos[16]{};
  int slot[16];
  for (int i = 0; i < 16; ++i) slot[i] = i;
  expect(d::stage_segments(records, pos, slot, 16, 1) == 16, "TP8 graph: a fresh B16 grid covers all rows");

  bool used[Key::buckets]{};
  bool distinct = true, live = true;
  for (int n = 1; n <= 16; ++n) {
    const int seg = n == 1 ? 0 : 1;
    for (int i = 0; i < n; ++i) pos[i] = 91 + i * 17;
    const auto need = d::stage_segments(records, pos, slot, n, seg);
    const auto key = Key::make(n, seg, need, 8192, 0, 0);
    const int b = key.bucket();
    if (b < 0 || b >= Key::buckets || used[b]) distinct = false;
    else used[b] = true;
    std::reverse(slot, slot + n);
    for (int i = 0; i < n; ++i) ++pos[i];
    const auto next = d::stage_segments(records, pos, slot, n, seg);
    live &= need == 92 + 17 * (n - 1) && next == need + 1 && key == Key::make(n, seg, next, 8192, 0, 0);
    for (int i = 0; i < n; ++i) {
      const auto row = k::seg_row(records, k::kSegRec, key.seg_rows, i);
      live &= row.slot == slot[i] && row.pos == pos[slot[i]];
    }
  }
  expect(distinct && Key::max_rows >= 16, "TP8 graph: B1 through B16 have distinct decode buckets");
  expect(live, "TP8 graph: reuse reads fresh positions and reordered slot IDs");

  const int only = 0;
  pos[0] = 1020;
  const auto chain = d::stage_segments(records, pos, &only, 5, 0);
  const auto verify = Key::make(5, 0, chain, 8192, 0, 0);
  expect(chain == 1025 && verify.bound == 2048 && !used[verify.bucket()] &&
         k::seg_row(records, k::kSegRec, verify.seg_rows, 4).pos == 1024,
         "DSpark graph: five consecutive positions cross the CSA bound and stay separate from B5 decode");
  expect(verify != Key::make(5, 0, 1024, 8192, 0, 0) && verify != Key::make(5, 0, chain, 8192, 1, 0) &&
         verify != Key::make(5, 0, chain, 8192, 0, 1) && Key::make(6, 0, 1472, 1472, 0, 0).bound == 1472,
         "TP8 graph: new bounds and either wire parity invalidate replay, and the last bound fits the context");
}

struct DraftModel : MultiModel<16> {
  int64_t position(int slot) const { return pos[slot]; }
  bool pipeline = false, continuous = false, bare = false;
  int active = 16, hits = 0, streak = 0, longest = 0, eos = 0;
  int slots() const { return active; }
  int preview = 0, next_width = 1;
  float cutoff = 0;
  std::vector<int> lengths;
  std::vector<uint64_t> lane[2];
  pp::Carry carry;
  std::function<void()> arrival;
  void preview_verify(int depth, float cut, std::vector<int> rows, int width) {
    preview = depth;
    next_width = width;
    cutoff = cut;
    lengths = std::move(rows);
  }
  void step_slots(const int *slots, const int32_t *t, int n) {
    verify_batch({slots, slots + n}, t, 1);
  }
  int verify_rows_cap(int width) const {
    return pipeline ? pp::verify_rows_cap(kRowsCap, width) : kRowsCap;
  }
  int overlaps = 0;
  int64_t encoded[16]{};
  const int64_t *held = nullptr;  // positions with KV pages, for each slot (PooledModel)
  int unheld = 0;                 // Stage 0 segments that ran past them
  std::vector<int32_t> sequence[16];
  std::vector<uint64_t> history[16];
  int wrong = -1, uncertain = -1, rejected = 0, verified = 0, drafted = 0, largest = 0;
  int trees = 0, branches = 0, main_rows = 0;
  uint64_t leaf_state = 0;
  int32_t leaf_token = 0;
  int draft_depth() const { return bare ? 0 : 5; }
  void begin_sequence(int slot) {
    carry = {};
    MultiModel::begin_sequence(slot);
    history[slot] = {kSeed};
    encoded[slot] = 0;
    sequence[slot].clear();
  }
  void step(const int32_t *t, int rows, int slot) {
    if (pipeline) {
      carry = {};
      encoded[slot] += rows;
      sequence[slot].insert(sequence[slot].end(), t, t + rows);
    }
    decode_rows(t, rows, slot);
  }
  void decode_rows(const int32_t *t, int rows, int slot) {
    auto &v = history[slot];
    for (int i = 0; i < rows; ++i) v.push_back(mix(v.back(), t[i]));
    MultiModel::step(t, rows, slot);
  }
  void verify_batch(const std::vector<int> &slots, const int32_t *t, int width) {
    ++verified;
    const int n = int(slots.size()) * width;
    if (n > verify_rows_cap(width)) ++errors;
    std::vector<int32_t> out;
    auto decode = [&](pp::Chunk b) {
      for (int i = b.begin; i < b.begin + b.rows; i += width) {
        decode_rows(t + i, width, slots[i / width]);
        out.insert(out.end(), picks.begin(), picks.end());
      }
    };
    if (pipeline) {
      const int count = int(slots.size());
      const int cap = pp::chunk_rows(n, count == 1 ? 0 : width, kRowsCap);
      const bool primed = carry.matches(slots.data(), count, pos, t, width);
      if (primed) {
        carry.commit(encoded, sequence);
        ++hits;
      }
      streak = primed && count == active ? streak + 1 : 0;
      longest = std::max(longest, streak);
      carry = {};
      auto stage = [&](int bank, const int32_t *ids, int rows, const int *members, int span) {
        lane[bank].clear();
        for (int i = 0; i < rows; i += span) {
          const int slot = members[i / span];
          auto &v = sequence[slot];
          v.resize(encoded[slot]);
          uint64_t state = kSeed;
          for (auto token : v) state = mix(state, token);
          for (int j = 0; j < span; ++j) {
            v.push_back(ids[i + j]);
            lane[bank].push_back(state = mix(state, ids[i + j]));
          }
          encoded[slot] += span;
          if (held && encoded[slot] > held[slot]) ++unheld;
        }
      };
      auto encode = [&](pp::Chunk b) {
        if (b.begin % width || b.rows % width) throw std::logic_error("split a verification chain");
        stage(b.begin != 0, t + b.begin, b.rows, slots.data() + b.begin / width, width);
      };
      auto tail = [&] {
        if (!carry.width) return;
        carry.stage(encoded, sequence, [&](auto... args) { stage(0, args...); });
      };
      pp::pipeline(n, cap, encode, [](pp::Chunk) {}, [&](pp::Chunk b, auto next) {
        next();
        if (!b.begin && count > 1 && encoded[slots.back()] == pos[slots.back()] + width) ++overlaps;
        decode(b);
        const auto &handoff = lane[b.begin != 0];
        if (int(handoff.size()) != b.rows) ++errors;
        for (int r = 0; r < b.rows; ++r) {
          const int slot = slots[(b.begin + r) / width];
          if (handoff.at(r) != history[slot].at(pos[slot] - width + 1 + r % width)) ++errors;
        }
        if (b.begin || count < 2 || !continuous || (!bare && lengths.empty())) return;
        carry.predict(slots.data(), count, pos, capacity(), t, width, out, lengths, preview, next_width, cutoff, eos,
                      [&](const auto &first, const auto &anchors, const auto &starts) {
          std::vector<d::DraftRow> result;
          for (size_t i = 0; i < first.size(); ++i)
            result.push_back(propose(history[first[i]].at(starts[i]), anchors[i], preview));
          return result;
        });
      }, primed, tail);
      lengths.clear();
    } else {
      decode({0, n});
    }
    picks = std::move(out);
    if (arrival && verified == 5) arrival();
  }
  void discard_suffix(int n, int slot) {
    if (pipeline) pp::rollback(n, encoded[slot], pos[slot], sequence[slot]);
    else pos[slot] -= n;
    history[slot].resize(pos[slot] + 1);
    h[slot] = history[slot].back();
    rejected += n;
  }
  bool tree_enabled() const { return true; }
  void verify_tree(int slot, const int32_t *t, int rows, int parent) {
    ++trees;
    main_rows = rows - 1;
    const auto start = pos[slot];
    verify_batch({slot}, t, main_rows);
    leaf_token = t[main_rows];
    leaf_state = mix(history[slot].at(start + parent + 1), leaf_token);
    picks.push_back(pick_of(leaf_state));
  }
  void accept_tree(int slot, int keep, bool alternate) {
    discard_suffix(main_rows - keep, slot);
    if (alternate) {
      ++branches;
      h[slot] = history[slot].back() = leaf_state;
      if (pipeline) sequence[slot].back() = leaf_token;
    }
  }
  d::DraftRow propose(uint64_t prefix, int32_t anchor, int depth) const {
    d::DraftRow row;
    uint64_t state = mix(prefix, anchor);
    for (int j = 0; j < depth; ++j) {
      const auto right = pick_of(state), other = right % (kVocab - 1) + 1;
      row.ids.push_back(j == wrong ? other : right);
      row.alternate.push_back(j == wrong ? right : other);
      row.confidence.push_back(j == uncertain ? 0.001f : j == wrong ? 0.35f : 0.9f);
      state = mix(state, row.ids.back());
    }
    return row;
  }
  std::vector<d::DraftRow> draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth) {
    ++drafted;
    largest = std::max(largest, int(slots.size()));
    std::vector<d::DraftRow> rows;
    for (size_t i = 0; i < slots.size(); ++i) rows.push_back(propose(h[slots[i]], anchors[i], depth));
    return rows;
  }
};

// A shared KV pool with one-token pages: a slot holds exactly the positions that the engine reserved.
struct PooledModel : DraftModel {
  static constexpr int64_t kPool = 1 << 16;
  int64_t pages[16]{};
  PooledModel() { held = pages; }
  int64_t kv_pool_tokens() const { return kPool; }
  int64_t kv_free_tokens() const { return kPool - std::accumulate(pages, pages + 16, int64_t{0}); }
  bool kv_reserve(int slot, int64_t n) { pages[slot] = std::max(pages[slot], n); return true; }
  void kv_release(int slot) { pages[slot] = 0; }
  void kv_trim(int slot, int64_t n) { pages[slot] = std::min(pages[slot], n); }
  int64_t kv_held_tokens(int slot) const { return pages[slot]; }
  bool kv_fork_shares() const { return true; }
};

// Stage 0 computes the next step's rows ahead. On the cards, a row past the slot's pages goes to page 0 of the pool, which
// is the first page of a prompt that other slots share.
void lookahead_has_pages(int batch, int wrong) {
  PooledModel fm;
  fm.active = batch;
  fm.pipeline = fm.continuous = true;
  fm.wrong = wrong;
  d::StepAdapter<PooledModel> adapter(fm, 128);
  auto config = batch_config();
  config.adaptive_depth = false;
  config.batch_depth_cap.assign(17, 3);
  core::BatchEngine engine(adapter, config);
  Collect sink;
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 150;
  p.ignore_eos = true;
  engine.start(&sink);
  for (int id = 1; id <= batch; ++id) engine.submit(id, prompt_of(id, 20 + id), p);
  const bool done = sink.wait(batch);
  engine.stop();
  expect(done && !fm.errors && fm.hits > 0 && fm.unheld == 0,
         "KV pool: the look-ahead rows of Stage 0 have pages, B=" + std::to_string(batch) + " wrong=" + std::to_string(wrong) +
         " hits=" + std::to_string(fm.hits) + " rows without a page=" + std::to_string(fm.unheld));
}

// Force a mid-stream EOS, then let the engine refill the freed slot.
// All other requests ignore EOS and stop at different token budgets.
void continuous_engine(int batch, bool bare) {
  std::map<uint64_t, std::vector<int32_t>> sync;
  for (int mode = 0; mode < 3; ++mode) {
    DraftModel fm;
    fm.active = batch;
    fm.pipeline = mode != 0;
    fm.continuous = mode == 2;
    fm.bare = bare;
    fm.wrong = 1;
    fm.eos = reference(prompt_of(1, 21), 126).back();
    d::StepAdapter<DraftModel> adapter(fm, 128);
    std::latch admitted(1);
    adapter.on_begin([&] { admitted.wait(); });
    auto config = batch_config();
    config.adaptive_depth = false;
    config.batch_depth_cap.assign(17, 2);
    config.eos_ids = {fm.eos};
    core::BatchEngine engine(adapter, config);
    Collect sink;
    auto submit = [&](int id) {
      core::SamplingParams p;
      p.temperature = 0;
      p.ignore_eos = id != 1;
      p.max_tokens = 134 + id;
      engine.submit(id, prompt_of(id, 20 + id), p);
    };
    const int initial = std::max(1, batch - 1);
    fm.arrival = [&] {
      for (int id = initial + 1; id <= 20; ++id) submit(id);
    };
    engine.start(&sink);
    for (int id = 1; id <= initial; ++id) submit(id);
    admitted.count_down();
    bool ok = sink.wait(20);
    engine.stop();
    if (!mode) sync = sink.toks;
    ok &= !fm.errors && sink.toks == sync && sink.fin[1] == core::Finish::stop;
    for (int id = 1; id <= 20; ++id) {
      ok &= sink.toks[id] == reference(prompt_of(id, 20 + id), id == 1 ? 126 : 134 + id);
    }
    ok &= fm.continuous && batch > 1 ? fm.longest >= 32 : fm.hits == 0;
    expect(ok, std::string(mode == 0 ? "TP8" : mode == 1 ? "synchronous PP2" : "continuous PP2") +
           (bare ? " bare" : " DSpark") + " B=" + std::to_string(batch) +
           " EOS, prefill, 20 requests, consecutive hits=" + std::to_string(fm.longest));
  }
}

// Vary the first wrong proposal. A stale target history after
// rejection changes the next greedy pick, even if the new anchor is correct.
void speculative_chain() {
  for (int wrong : {-1, 0, 1, 4}) {
    DraftModel fm;
    fm.wrong = wrong;
    d::StepAdapter<DraftModel> a(fm, 128);
    core::BatchEngine engine(a, batch_config());
    Collect c;
    engine.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 18;
    const auto prompt = prompt_of(1, 137);
    engine.submit(1, prompt, p);
    const bool first = c.wait(1);
    p.max_tokens = 3;
    const auto next = prompt_of(2, 33);
    engine.submit(2, next, p);
    const bool done = c.wait(2);
    engine.stop();
    expect(first && done && fm.verified > 0 && (wrong < 0 || fm.rejected > 0) && c.toks[1] == reference(prompt, 18) &&
           c.toks[2] == reference(next, 3) && !fm.errors,
           "DSpark: greedy target continuation, reset and short budget, first wrong index " + std::to_string(wrong));
  }
}

// Probe the final live vector of a folded 512-token prefill. Its peak
// encodes a synthetic target input. Padding from a prior request must
// not change that input, even if its peak is much larger.
int32_t int8_prompt_tail(int32_t value, int slot) {
  namespace hop = xenithium::kernels::hop3;
  constexpr int H = d::DSpark::width;
  const auto sum = d::PromptSum::plan(512, 31);
  const hop::Plan plan{sum.rows, H * sum.fold, H * sum.fold, slot & 1, hop::Format::i8, H};
  std::vector<float> peaks(plan.tokens());
  for (int i = 0; i < sum.rows * sum.fold; ++i) {
    auto &peak = peaks[plan.scale_index(i * H)];
    peak = std::max(peak, i < 512 ? float(value) : 1e6f);
  }
  const float scale = hop::row_scale(peaks[plan.scale_index(511 * H)]);
  return std::lround(std::nearbyint(value / scale) * scale);
}

void speculative_batch(bool pipeline) {
  for (const auto &[n, depth] : {std::pair{1, 5}, {4, 4}, {8, 3}, {16, 1}, {16, 2}, {16, 3}}) {
    DraftModel fm;
    fm.pipeline = pipeline;
    d::DSparkOptions opt;
    if (n == 16) opt.depths.assign(n, depth);
    d::StepAdapter<DraftModel> a(fm, 128, opt);
    std::vector<core::StepModel::SpecSeg> segs;
    std::vector<core::StepModel::SpecAccept> acc;
    std::vector<std::vector<int32_t>> input(n), ref(n);
    std::vector<float> logits;
    for (int i = 0; i < n; ++i) {
      const int slot = 15 - i;
      auto prompt = prompt_of(i, 5 + i);
      ref[i] = reference(prompt, 2 * depth + 2);
      if (!pipeline && n == 16) prompt.back() = int8_prompt_tail(prompt.back(), slot);
      a.begin(slot);
      a.prefill(slot, prompt.data(), int(prompt.size()), -1);
      if (!i) a.prefill_logits(logits);
      const int keep = 1 + i % (1 + depth);
      input[i].assign(ref[i].begin(), ref[i].begin() + depth + 1);
      if (keep <= depth) input[i][keep] = 0;
      segs.push_back({slot, input[i].data(), depth + 1});
      acc.push_back({keep, ref[i].data() + 1, depth});
    }
    a.verify(segs);
    std::vector<int32_t> picks(n * (depth + 1));
    a.picks(int(picks.size()), picks.data());
    a.logits(int(picks.size()), logits);
    const auto next = a.accept(acc);
    bool same = !fm.errors && a.draft_depth(n) == depth && fm.largest == n && fm.drafted == 1;
    for (int i = 0; i < n; ++i) {
      const int keep = acc[i].n;
      same &= fm.pos[15 - i] == 5 + i + keep && int(next[i].size()) == depth &&
              std::equal(next[i].begin(), next[i].end(), ref[i].begin() + keep + 1);
      for (int j = 0; j < keep; ++j) {
        const int row = i * (depth + 1) + j;
        same &= picks[row] == ref[i][j + 1] && logits[row * kVocab + ref[i][j + 1]] == kTop;
      }
    }
    if (pipeline && n > 1) same &= fm.overlaps == 1 && fm.verified == 1;
    if (!pipeline && n == 16) same &= fm.verified == (depth == 1 ? 1 : 2);
    expect(same, std::string(pipeline ? "PP2 × TP4" : "TP8") +
           " DSpark: reverse slots, picks, logits, rollback and drafts at B=" + std::to_string(n) +
           " rows=" + std::to_string(picks.size()) + (!pipeline && n == 16 ? " with INT8 prefill" : ""));
  }
}

void speculative_adaptive(bool pipeline) {
  const int shuffled[] = {0, 2, 8, 4, 10, 14, 6, 12, 1, 3, 9, 5, 11, 15, 7, 13};
  expect(d::draft_socket(true, 0) == 1 && d::draft_span(true, shuffled, 16, 32 / 3) == 16 &&
         d::draft_span(false, shuffled, 16, 32 / 3) == 10 && d::draft_span(true, shuffled, 16, 32 / 5) == 6,
         "DSpark: each TP4 head has 32 rows, even when one socket owns the first eight slots");
  DraftModel fm;
  fm.pipeline = pipeline;
  d::StepAdapter<DraftModel> a(fm, 128);
  std::vector<core::StepModel::SpecSeg> segs;
  std::vector<core::StepModel::SpecAccept> acc;
  std::vector<std::vector<int32_t>> input(16);
  std::vector<int32_t> picks;
  for (int i = 0; i < 16; ++i) {
    a.begin(i);
    const auto anchor = int32_t(i + 1);
    fm.uncertain = i < 4 ? 0 : -1;
    input[i] = a.first_drafts(i, anchor, 2, 16);
    input[i].insert(input[i].begin(), anchor);
    segs.push_back({i, input[i].data(), int(input[i].size())});
    picks.resize(picks.size() + input[i].size());
  }
  a.verify(segs);
  a.picks(int(picks.size()), picks.data());
  int off = 0;
  for (const auto &s : segs) {
    acc.push_back({s.rows, picks.data() + off, 2});
    off += s.rows;
  }
  fm.uncertain = -1;
  auto next = a.accept(acc);
  expect(!fm.errors && a.unequal_segments() && off == 40 && a.draft_depth(16) == 3,
         "DSpark: 4 plain and 12 drafting slots, promoted after full acceptance");
  for (int i = 0; i < 16; ++i) {
    input[i] = {acc[i].next[acc[i].n - 1], next[i][0], next[i][1]};
    segs[i] = {i, input[i].data(), 3};
  }
  a.verify(segs);
  picks.resize(48);
  a.picks(48, picks.data());
  for (int i = 0; i < 16; ++i) acc[i] = {1, picks.data() + 3 * i, 3};
  a.accept(acc);
  expect(!fm.errors && a.draft_depth(16) == 2 && fm.rejected == 8 + 32,
         "DSpark: rejection shortens the next batch");
}

// Exercise the engine's segment reordering and shrinking batches with
// both host logits and greedy picks. The last requests reuse freed slots.
void speculative_engine(bool pipeline) {
  DraftModel fm;
  fm.pipeline = pipeline;
  fm.wrong = 1;
  d::StepAdapter<DraftModel> a(fm, 128, {.tree = 1, .tree_seqs = 16, .lookup = 4});
  std::latch admitted(1);
  a.on_begin([&] { admitted.wait(); });
  auto config = batch_config();
  config.lookup = 4;
  core::BatchEngine engine(a, config);
  Collect sink;
  engine.start(&sink);
  std::vector<std::vector<int32_t>> expected;
  for (int i = 0; i < 20; ++i) {
    auto prompt = prompt_of(3 + i, 20 + i);
    core::SamplingParams p;
    p.max_tokens = 32 + i;
    p.temperature = 0;
    if (i % 3 == 0) p.logprobs = 1;
    expected.push_back(reference(prompt, p.max_tokens));
    engine.submit(i + 1, prompt, p);
  }
  admitted.count_down();
  bool same = sink.wait(20);
  engine.stop();
  for (int i = 0; i < 20; ++i)
    same &= sink.fin[i + 1] == core::Finish::length && sink.toks[i + 1] == expected[i];
  expect(same && !fm.errors && fm.largest > 1 && fm.rejected > 0 && (!pipeline || fm.overlaps > 0),
         std::string(pipeline ? "PP2 × TP4" : "TP8") +
         " DSpark engine: 20 mixed requests preserve individual continuations through rejection and slot reuse");
}

void speculative_schedule(bool pipeline) {
  DraftModel fm;
  fm.pipeline = pipeline;
  d::StepAdapter<DraftModel> a(fm, 128, {.tree = 1, .lookup = 4});
  const int32_t prompt[] = {1, 2, 3, 4, 7, 9, 5, 1, 2, 3};
  a.begin(3);
  a.prefill(3, prompt, 2, 3);
  a.prefill(3, prompt + 2, 8, -1);
  auto copy = a.first_drafts(3, 4, 3, 1);
  expect(copy == std::vector<int32_t>{7, 9, 5} && !fm.drafted && a.draft_parents(3).empty(),
         "DSpark: first prompt lookup spans chunks and skips drafting");
  const int32_t chain[] = {4, 7, 9, 5};
  a.verify({{3, chain, 4}});
  int32_t picks[4];
  a.picks(4, picks);
  a.accept({{1, picks, 0}});
  expect(fm.pos[3] == 11 && !fm.drafted, "DSpark: reject a lookup suffix and skip drafting for an engine lookup");

  fm.uncertain = 2;
  d::StepAdapter<DraftModel> cut(fm, 128);
  cut.begin(0);
  const auto ids = cut.first_drafts(0, 4, 5, 1);
  expect(ids.size() == 2 && cut.draft_probs(0).size() == 2, "DSpark: stop before a low-confidence prediction");
  const int32_t short_chain[] = {4, ids.at(0), ids.at(1)};
  const int before = fm.verified;
  cut.verify({{0, short_chain, 3}});
  cut.picks(3, picks);
  std::vector<float> logits;
  cut.logits(3, logits);
  const bool padded = fm.pos[0] == 6 && logits.size() == 3 * kVocab && logits[2 * kVocab + picks[2]] == kTop;
  cut.accept({{3, picks, 0}});
  expect(padded && fm.verified == before + 1 && fm.pos[0] == 3 && !fm.errors,
         "DSpark: DICE uses one six-row pass and keeps only three real positions and logits");
  fm.cap = 4;
  cut.verify({{0, short_chain, 1}});
  cut.picks(1, picks);
  cut.accept({{1, picks, 0}});
  expect(fm.pos[0] == 4 && !fm.errors, "DSpark: padding respects the last context position");

  d::StepAdapter<DraftModel> tuned(fm, 128, {.cutoff = 0, .depths = {4, 3}});
  tuned.begin(0);
  expect(tuned.first_drafts(0, 4, 5, 1).size() == 4 && tuned.step_rows_at(2) == 8 && tuned.step_rows_at(16) == 48,
         "DSpark: zero disables the confidence cutoff and depth overrides apply by active batch size");

  // Admission between draft and verify leaves the original segment's
  // physical width unchanged. BatchEngine pads its old leaf with the anchor.
  DraftModel joined;
  joined.pipeline = pipeline;
  d::StepAdapter<DraftModel> late(joined, 128, {.tree = 1});
  late.begin(3);
  auto held = late.first_drafts(3, 42, 5, 1);
  held.insert(held.begin(), 42);
  late.begin(7);
  const int members[] = {3, 7}, widths[] = {7, 1};
  expect(held.size() == 7 && late.step_rows_at(1) == 7 && !late.verifies_trees(members, widths),
         "DSpark: a late arrival demotes a full tree to a padded chain");
  held.back() = 42;
  const int32_t anchor = 33;
  late.verify({{3, held.data(), int(held.size())}, {7, &anchor, 1}});
  std::vector<int32_t> actual(held.size() + 1);
  late.picks(int(actual.size()), actual.data());
  late.accept({{1, actual.data(), 0}, {1, actual.data() + held.size(), 0}});
  expect(!joined.errors && !joined.trees && joined.pos[3] == 1 && joined.pos[7] == 1 &&
             late.draft_parents(3).empty() && actual.front() == reference({42}, 1).front() &&
             actual.back() == reference({33}, 1).front(),
         "DSpark: rollback removes padded rows and parents on admission");

  struct Tree2Model : DraftModel {
    void verify_tree(int slot, const int32_t *t, int rows, int p0, int p1 = -1) {
      if (p1 < 0) return DraftModel::verify_tree(slot, t, rows, p0);
      ++trees;
      main_rows = rows - 2;
      const auto start = pos[slot];
      verify_batch({slot}, t, main_rows);
      leaf_tokens[0] = t[main_rows];
      leaf_tokens[1] = t[main_rows + 1];
      leaf_states[0] = mix(history[slot].at(start + p0 + 1), leaf_tokens[0]);
      leaf_states[1] = mix(history[slot].at(start + p1 + 1), leaf_tokens[1]);
      picks.push_back(pick_of(leaf_states[0]));
      picks.push_back(pick_of(leaf_states[1]));
    }
    void accept_tree(int slot, int keep, int leaf) {
      discard_suffix(main_rows - keep, slot);
      if (leaf > 0) {
        ++branches;
        h[slot] = history[slot].back() = leaf_states[leaf - 1];
        if (pipeline) sequence[slot].back() = leaf_tokens[leaf - 1];
      }
    }
    int32_t leaf_tokens[2]{};
    uint64_t leaf_states[2]{};
  };
  Tree2Model t2;
  d::StepAdapter<Tree2Model> tree8(t2, 128, {.tree = 8});
  expect(tree8.step_rows_at(1) == 8 && tree8.seg_rows_max() == 8 && tree8.wide_depth() == 7,
         "DSpark: Tree-8 StepAdapter exposes two alternate leaves and eight step rows at B=1");

  for (int wrong : {-1, 0, 2, 4}) {
    DraftModel tree;
    tree.pipeline = pipeline;
    tree.wrong = wrong;
    d::StepAdapter<DraftModel> adapter(tree, 128, {.tree = 1});
    auto config = batch_config();
    config.adaptive_depth = wrong != 4;
    core::BatchEngine engine(adapter, config);
    Collect c;
    engine.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 23;
    if (wrong == 2) p.logprobs = 1;
    const auto pr = prompt_of(3, 39);
    engine.submit(1, pr, p);
    const bool done = c.wait(1);
    engine.stop();
    expect(done && !tree.errors && c.toks[1] == reference(pr, 23) && tree.verified == tree.drafted &&
           tree.trees > 0 && (tree.branches > 0) == (wrong >= 0) && (wrong != 2 || c.lps[1] == 23),
           "DSpark: one target pass per tree, wrong index " + std::to_string(wrong));
  }
}

void adapter_alone() {
  FakeModel fm;
  d::StepAdapter<FakeModel> a(fm, 100);
  expect(a.slots() == 1 && a.max_rows() == 1 && a.capacity() == 4096 && a.vocab() == kVocab, "adapter: 1 slot, 1 decode row, the model's capacity and vocabulary");
  expect(a.prefill_chunk() == 128, "adapter: a prefill chunk of 100 rounds up to whole 32-row steps (128)");
  expect(a.draft_depth(1) == 0 && a.snap_capacity() == 0 && a.kv_pool_tokens() == 0 && a.prefill_layers() == 0,
         "adapter: no drafter, no prefix cache, no KV pool, no split prompt calls");
  const auto p = prompt_of(1, 100);
  a.begin(0);
  a.prefill(0, p.data(), 100, -1);
  expect(fm.steps == std::vector<int>({32, 32, 32, 4}), "adapter: 100 prompt tokens run as steps of 32, 32, 32, 4 rows");
  const int32_t first = a.prefill_pick();
  expect(first == reference(p, 1)[0], "adapter: prefill_pick is the pick of the prompt's last row");
  std::vector<float> row;
  a.prefill_logits(row);
  expect(row.size() == static_cast<size_t>(kVocab) && row[static_cast<size_t>(first)] == kTop, "adapter: prefill_logits is the last row's logits");
  const std::vector<int> s0 = {0};
  a.step(s0, &first);
  int32_t second = -1;
  a.picks(1, &second);
  expect(fm.steps.back() == 1 && second == reference(p, 2)[1], "adapter: a decode step is one row, its pick follows the history");
  expect(throws([&] { a.begin(1); }), "adapter: slot 1 is refused (one sequence)");
  const std::vector<int> s01 = {0, 1};
  const int32_t two[2] = {5, 6};
  expect(throws([&] { a.step(s01, two); }), "adapter: a step of two sequences is refused");
  expect(throws([&] { a.prefill(0, p.data(), 0, -1); }) && throws([&] { a.prefill(0, p.data(), 129, -1); }), "adapter: prefill calls of 0 or more than the chunk are refused");
  a.begin(0);
  a.prefill(0, p.data(), 1, -1);
  expect(a.prefill_pick() == reference({p[0]}, 1)[0], "adapter: begin starts a fresh sequence");
  expect(fm.errors == 0, "adapter: the model saw no bad call");
}

// Reproduce staggered admission with the engine's stall budget at its
// 64-row minimum. All but the first prompt run beside decode.
void grouped_slots(int slots, bool pp2) {
  struct FakeGroups : MultiModel<16> {
    int live_slots;
    int slots() const { return live_slots; }
    std::vector<int> calls;
    int prompt_group_rows() const { return 4096; }
    void prompt(const int32_t *t, int n, bool, const std::function<void(int, int)> &each, int slot) {
      calls.push_back(n);
      for (int i = 0; i < n; i += kRowsCap) {
        const int rows = std::min(n - i, kRowsCap);
        step(t + i, rows, slot);
        each(i, rows);
      }
    }
  } fm;
  fm.live_slots = slots;
  serve::Options opts;
  auto plan = [&](int rows) { return d::prompt_calls(opts, pp2 ? 4 : 8, fm.slots(), rows, true, pp2); };
  const auto [chunk, align] = plan(pp2 ? 1024 : fm.prompt_group_rows());
  opts.prefill_chunk = 256;
  bool limits = plan(4096).alignment == 1 && plan(4096).chunk == 256;
  opts.prefill_chunk = 0;
  limits &= d::prompt_calls(opts, 4, 1, 1024, true, true, true).chunk == 16384 && d::prompt_calls(opts, 4, 1, 1024, true, true).chunk == 4096 &&
            d::prompt_calls(opts, 4, 16, 1024, true, true, true).chunk == 4096;  // the A, B, A layout
  limits &= plan(512).alignment == (pp2 ? 1024 : 256) && d::prompt_calls(opts, 8, 4, 4096, false, false).alignment == 1;
  opts.prefill_stall_ms = 20;
  expect(chunk == 4096 && align == (pp2 ? 2048 : 1024) && limits && plan(4096).alignment == 1,
         "resident groups respect smaller chunks, explicit stall limits and cold placement");

  d::StepAdapter<FakeGroups> a(fm, chunk, {}, align);
  std::latch admitted(1);
  a.on_begin([&] { admitted.wait(); });
  auto cfg = batch_config();
  cfg.prefill_stall_ms = 0.000001;
  core::BatchEngine engine(a, cfg);
  Collect c;
  engine.start(&c);
  core::SamplingParams params;
  params.temperature = 0;
  params.max_tokens = 48;
  for (int i = 1; i <= fm.slots(); ++i) engine.submit(i, prompt_of(i, 3297), params);
  admitted.count_down();
  bool same = c.wait(fm.slots());
  engine.stop();
  for (int i = 1; i <= fm.slots(); ++i) same &= c.toks[i] == reference(prompt_of(i, 3297), params.max_tokens);
  std::vector<int> calls{3297};
  for (int i = 1; i < slots; ++i) {
    if (pp2) calls.push_back(3297);
    else calls.insert(calls.end(), {1024, 1024, 1249});
  }
  const auto label = "mixed prefill B=" + std::to_string(slots);
  expect(fm.calls == calls, label + " uses aligned groups and absorbs short tails");
  expect(same && fm.errors == 0 && fm.most == slots, label + " fills all decode slots and keeps independent greedy replies");
}

// Short prompts that share a prefill call (TwoPhaseOp::PromptMany): each prompt gets its own first token and logits row,
// although the head keeps only the last prompt's rows, and each reply is the one that the request gets alone.
void merged_prompts() {
  struct FakePp2 : MultiModel<16> {
    int prompt_rows = kRowsCap;
    std::vector<int> calls;  // the prompts of every merged call
    void preview_verify(int, float, std::vector<int>, int) {
      auto *cmd = std::exchange(pp::two_phase_cmd_slot(), nullptr);
      if (!cmd) return;
      cmd->handled = true;
      if (cmd->op == pp::TwoPhaseOp::Query) cmd->prompt_rows = prompt_rows;
      if (cmd->op != pp::TwoPhaseOp::PromptMany) return;
      calls.push_back(static_cast<int>(cmd->prompts.size()));
      for (size_t i = 0; i < cmd->prompts.size(); ++i) {
        step(cmd->prompts[i].tokens, cmd->prompts[i].n, cmd->prompts[i].slot);
        cmd->prompt(static_cast<int>(i), cmd->prompts[i].n);
      }
    }
  };
  {
    FakePp2 fm;
    d::StepAdapter<FakePp2> a(fm, 128);
    expect(a.prefill_merge_max() == 16 && a.prefill_merge_rows() == 16 * kRowsCap && a.prefill_mergeable(0, nullptr, kRowsCap) &&
               !a.prefill_mergeable(0, nullptr, kRowsCap + 1) && !a.pp2_2mb_enabled(),
           "merged prompts: only a prompt of one chunk shares a call");
    const int slot[3] = {5, 0, 9}, len[3] = {kRowsCap, 1, 17};
    std::vector<std::vector<int32_t>> pr;
    std::vector<core::StepModel::PrefillSeg> segs;
    for (int i = 0; i < 3; ++i) pr.push_back(prompt_of(i, len[i]));
    for (int i = 0; i < 3; ++i) {
      a.begin(slot[i]);
      segs.push_back({slot[i], pr[static_cast<size_t>(i)].data(), len[i], -1});
    }
    a.prefill_begin_many(segs);
    bool same = a.prefill_advance(1);
    for (int i : {2, 0, 1}) {
      std::vector<float> row;
      const int32_t want = reference(pr[static_cast<size_t>(i)], 1)[0];
      a.prefill_result(slot[i]);
      a.prefill_logits(row);
      same &= a.prefill_pick() == want && row.size() == static_cast<size_t>(kVocab) && row[static_cast<size_t>(want)] == kTop;
    }
    expect(same, "merged prompts: every prompt keeps its own pick and logits");
    const auto alone = prompt_of(7, 20);
    a.begin(3);
    a.prefill(3, alone.data(), 20, -1);
    expect(a.prefill_pick() == reference(alone, 1)[0] && throws([&] { a.prefill_result(3); }) && fm.errors == 0,
           "merged prompts: a single prompt after a merged call reads the head again");
    fm.prompt_rows = 0;
    d::StepAdapter<FakePp2> off(fm, 128);
    expect(off.prefill_merge_max() == 1 && !off.prefill_mergeable(0, nullptr, 1), "merged prompts: off when the model does not offer them");
  }
  FakePp2 fm;
  d::StepAdapter<FakePp2> a(fm, 128);
  std::latch admitted(1);
  a.on_begin([&] { admitted.wait(); });
  auto cfg = batch_config();
  cfg.prefill_merge = 16;
  core::BatchEngine engine(a, cfg);
  Collect c;
  engine.start(&c);
  core::SamplingParams params;
  params.temperature = 0;
  params.max_tokens = 24;
  for (int i = 1; i <= 8; ++i) engine.submit(static_cast<uint64_t>(i), prompt_of(i, 20 + i), params);
  admitted.count_down();
  bool same = c.wait(8);
  engine.stop();
  for (int i = 1; i <= 8; ++i) same &= c.toks[static_cast<uint64_t>(i)] == reference(prompt_of(i, 20 + i), params.max_tokens);
  expect(same && fm.errors == 0 && !fm.calls.empty() && fm.calls.front() > 1,
         "merged prompts: the engine shares a call and each reply is the one the request gets alone");
}

// A model of 4 sequences. The adapter alone: each slot keeps its own sequence through steps of several slots in any
// row order. The engine: 6 requests at once decode 4 to a step (2 wait for a slot), and every reply is the one the
// request gets alone.
void multi_slots() {
  {
    FakeMultiModel fm;
    d::StepAdapter<FakeMultiModel> a(fm, 128);
    expect(a.slots() == 4 && a.max_rows() == 4, "multi adapter: 4 slots, 4 decode rows (one of each sequence)");
    const auto p0 = prompt_of(1, 40), p2 = prompt_of(2, 5);
    a.begin(0);
    a.prefill(0, p0.data(), 40, -1);
    const int32_t f0 = a.prefill_pick();
    a.begin(2);
    a.prefill(2, p2.data(), 5, -1);
    const int32_t f2 = a.prefill_pick();
    expect(f0 == reference(p0, 1)[0] && f2 == reference(p2, 1)[0] && fm.pos[0] == 40 && fm.pos[2] == 5 && fm.pos[1] == 0,
           "multi adapter: the prompts of slots 0 and 2 run on their own slots");
    const std::vector<int> s20 = {2, 0};
    const int32_t t20[2] = {f2, f0};
    a.step(s20, t20);
    int32_t out[2] = {-1, -1};
    a.picks(2, out);
    expect(out[0] == reference(p2, 2)[1] && out[1] == reference(p0, 2)[1], "multi adapter: a step of slots {2, 0}: row r is slot[r]'s next token");
    const std::vector<int> s0 = {0};
    a.step(s0, &out[1]);
    int32_t third = -1;
    a.picks(1, &third);
    expect(third == reference(p0, 3)[2] && fm.pos[2] == 6, "multi adapter: a step of slot 0 alone leaves slot 2 as it was");
    expect(throws([&] { a.begin(4); }) && throws([&] { a.prefill(-1, p0.data(), 1, -1); }), "multi adapter: slots outside 0..3 are refused");
    expect(fm.errors == 0, "multi adapter: the model saw no bad call");
  }
  FakeMultiModel fm;
  d::StepAdapter<FakeMultiModel> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  const int lens[6] = {3, 40, 64, 7, 100, 12};
  std::vector<std::vector<int32_t>> pr;
  for (int i = 0; i < 6; ++i) {
    pr.push_back(prompt_of(10 + i, lens[i]));
    p.max_tokens = 24 + 3 * i;
    e.submit(static_cast<uint64_t>(i + 1), pr.back(), p);
  }
  const bool done = c.wait(6);
  e.stop();
  bool same = done;
  for (int i = 0; i < 6 && same; ++i) same = c.fin[static_cast<uint64_t>(i + 1)] == core::Finish::length && c.toks[static_cast<uint64_t>(i + 1)] == reference(pr[static_cast<size_t>(i)], 24 + 3 * i);
  expect(same, "multi engine: each of 6 requests at once gets the reply it gets alone (the slots do not mix)");
  expect(fm.most == 4 && fm.errors == 0, "multi engine: decode steps carry up to 4 sequences, one row each (most " + std::to_string(fm.most) + ")");
}

// One request alone on a fresh engine: the reply and every step.
void engine_greedy() {
  const int lens[] = {1, 31, 32, 33, 100, 300};
  for (int i = 0; i < 6; ++i) {
    FakeModel fm;
    d::StepAdapter<FakeModel> a(fm, 128);
    core::BatchEngine e(a, batch_config());
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10 + i;
    const auto pr = prompt_of(i, lens[i]);
    e.submit(1, pr, p);
    const bool done = c.wait(1);
    e.stop();
    const std::string tag = "engine greedy, prompt " + std::to_string(lens[i]) + ": ";
    expect(done && c.fin[1] == core::Finish::length && c.toks[1] == reference(pr, 10 + i), tag + "the reply is the model's greedy continuation, max_tokens long");
    expect(fm.steps == expected_steps(lens[i], 10 + i) && fm.errors == 0, tag + "prompt steps of up to 32 rows, then one row per decode step");
  }
}

// Sampled with logprobs (the host logits path), and greedy with prompt logprobs across steps and calls.
void engine_host_paths() {
  FakeModel fm;
  d::StepAdapter<FakeModel> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  Collect c;
  e.start(&c);
  core::SamplingParams s;
  s.temperature = 0.8f;
  s.has_seed = true;
  s.seed = 7;
  s.max_tokens = 6;
  s.logprobs = 2;
  e.submit(1, prompt_of(3, 50), s);
  // the prompt is the model's own greedy text after its first token, so row j's pick is prompt token j + 1: every
  // prompt logprob is log(e^8 / (e^8 + 999)) with rank 1, where a row off by one would score about -8
  std::vector<int32_t> pr = {5};
  const auto cont = reference(pr, 149);
  pr.insert(pr.end(), cont.begin(), cont.end());
  core::SamplingParams q;
  q.temperature = 0;
  q.max_tokens = 4;
  q.prompt_logprobs = 0;
  e.submit(2, pr, q);
  const bool done = c.wait(2);
  e.stop();
  expect(done && c.fin[1] == core::Finish::length && c.toks[1].size() == 6 && c.lps[1] == 6, "engine: a sampled request runs to max_tokens with a logprob per token");
  const double want = kTop - std::log(std::exp(static_cast<double>(kTop)) + (kVocab - 1));
  const auto &pl = c.prompt_lps[2];
  bool rows_ok = pl.size() == pr.size() && std::isnan(pl[0].logprob);
  for (size_t j = 1; rows_ok && j < pl.size(); ++j) rows_ok = std::fabs(pl[j].logprob - want) < 1e-3 && pl[j].rank == 1;
  expect(done && c.fin[2] == core::Finish::length && rows_ok,
         "engine: 150 prompt logprobs (calls of 128 + 22 rows, steps of 32) each score its own row (" + std::to_string(pl.size()) + " returned)");
  expect(c.toks[2] == reference(pr, 4) && fm.errors == 0, "engine: the prompt-logprob request's reply is the greedy continuation");
}

// A CPU-pool timeout in a prompt step and in a decode step: that request ends with Finish::error and the timeout's
// text, the engine and its queue go on, no step runs while the late pool job does, and the next requests (one queued
// behind it, one submitted after) give the greedy reply of a fresh sequence.
void engine_pool_timeout() {
  const struct {
    const char *where;
    int fail_step;  // prompt 100 = steps 0..3 (32, 32, 32, 4), then the decode steps
  } cases[] = {{"a prompt step", 1}, {"a decode step", 7}};
  for (const auto &k : cases) {
    FakeModel fm;
    fm.fail_step = k.fail_step;
    d::StepAdapter<FakeModel> a(fm, 128);
    core::BatchEngine e(a, batch_config());
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10;
    const auto p1 = prompt_of(1, 100), p2 = prompt_of(2, 33), p3 = prompt_of(3, 70);
    e.submit(1, p1, p);
    e.submit(2, p2, p);
    bool done = c.wait(2);
    e.submit(3, p3, p);
    done = done && c.wait(3);
    e.stop();
    const std::string tag = std::string("pool timeout in ") + k.where + ": ";
    const auto ref1 = reference(p1, 10);
    const auto &t1 = c.toks[1];
    expect(done && c.fin[1] == core::Finish::error && c.err[1].find("timed out waiting for the MoE CPU pool") != std::string::npos &&
               t1.size() < 10 && std::equal(t1.begin(), t1.end(), ref1.begin()),
           tag + "its request ends with an error (\"" + c.err[1].substr(0, 40) + "...\") after " + std::to_string(t1.size()) + " correct tokens");
    expect(fm.recovered == 1 && fm.steps_while_late == 0, tag + "the model recovered once, and no step ran while the late pool job did");
    expect(c.fin[2] == core::Finish::length && c.toks[2] == reference(p2, 10) && c.fin[3] == core::Finish::length && c.toks[3] == reference(p3, 10),
           tag + "the queued request and a later one give the greedy reply of a fresh sequence");
    expect(fm.errors == 0, tag + "the model saw no bad call");
  }
}

// The server's warm-up (warm_up_or_recover, as serve.cpp start calls it): a pool timeout in a warm-up request (a cold
// page cache at start) is not fatal: the call returns, the server starts, and the engine then serves a request as a
// fresh sequence. Without a timeout the call returns the warm-up's time.
void warm_up_pool_timeout() {
  FakeModel fm;
  fm.fail_step = 1;  // the first warm-up request's second prompt step
  d::StepAdapter<FakeModel> a(fm, 128);
  core::BatchEngine e(a, batch_config());
  core::WarmRequest w;
  w.prompt = prompt_of(5, 40);
  w.params.temperature = 0;
  w.params.max_tokens = 4;
  w.params.ignore_eos = true;
  bool threw = false;
  double ms = 0;
  try {
    ms = d::warm_up_or_recover(e, fm, {{w}, {w}});
  } catch (const std::exception &x) {
    threw = true;
    std::printf("  warm-up threw: %s\n", x.what());
  }
  expect(!threw && ms < 0 && fm.recovered == 1, "warm-up: a pool timeout in a warm-up request: the model recovered once, the warm-up returns (the server starts)");
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 10;
  const auto p1 = prompt_of(6, 50);
  e.submit(1, p1, p);
  const bool done = c.wait(1);
  e.stop();
  expect(done && c.fin[1] == core::Finish::length && c.toks[1] == reference(p1, 10) && fm.errors == 0,
         "warm-up: after it, a request gives the greedy reply of a fresh sequence");
  FakeModel f2;
  d::StepAdapter<FakeModel> a2(f2, 128);
  core::BatchEngine e2(a2, batch_config());
  const double ms2 = d::warm_up_or_recover(e2, f2, {{w}});
  expect(ms2 >= 0 && f2.recovered == 0 && f2.errors == 0, "warm-up: without a timeout it returns its wall time and no recovery runs");
}

// The step meter behind the adapter: it times the decode steps (1 row) only, and reads this process's counters.
void meter() {
  FakeModel fm;
  d::StepAdapter<FakeModel> a(fm, 128);
  d::StepMeter m;
  a.meter(&m);
  const auto p = prompt_of(2, 70);
  a.begin(0);
  a.prefill(0, p.data(), 70, -1);
  const std::vector<int> s0 = {0};
  int32_t t = a.prefill_pick();
  for (int i = 0; i < 5; ++i) {
    a.step(s0, &t);
    a.picks(1, &t);
  }
  expect(m.steps() == 5, "meter: 5 decode steps timed, the 3 prompt steps not (" + std::to_string(m.steps()) + ")");
  expect(d::drive_read_bytes() >= 0 && d::anon_kib() > 0 && d::mem_available_kib() > 0, "meter: /proc/self/io, RssAnon and MemAvailable read");
  const std::string l = m.line();
  expect(l.find("decode 5 steps") == 0 && l.find("drive MB per decode token") != std::string::npos, "meter: line \"" + l.substr(0, 60) + "...\"");
}

// The server options: the ones the arch takes, and the refusals.
void options() {
  serve::Options o;
  o.step_rows = 0;
  const auto s = d::check_options(o);
  expect(s.step_rows == 32 && s.moe_cpu == "auto", "options: defaults give 32-row steps and the CPU pool on auto (--moe-cpu off taken as auto)");
  o.moe_cpu = "avx2";
  expect(d::check_options(o).moe_cpu == "avx2", "options: --moe-cpu avx2 is kept");
  auto refused = [](void (*set)(serve::Options &)) {
    serve::Options x;
    set(x);
    return throws([&] { d::check_options(x); });
  };
  expect(refused([](serve::Options &x) { x.hot = 100; }), "options: --hot N is refused (the hot set fills the free VRAM)");
  expect(refused([](serve::Options &x) { x.slots = 1; x.mtp = "/no/such/sidecar"; }) &&
         refused([](serve::Options &x) { x.drafter_model = "/m"; }) && refused([](serve::Options &x) { x.mtp = "dspark"; x.step_rows = 1; }),
         "options: missing sidecar, block drafter and single-row DSpark steps are refused");
  char tmp[] = "dspark-XXXXXX";
  if (!mkdtemp(tmp)) throw std::runtime_error("cannot create DSpark test directory");
  const auto pack = std::filesystem::path(tmp) / "DeepSeek-V4.1-Flash-1214-GGUF";
  std::filesystem::create_directories(pack / "dspark-directory.gguf");
  std::ofstream(pack / "target.gguf");
  serve::Options sidecar;
  sidecar.mtp = pack.string() + "/";
  expect(throws([&] { d::check_options(sidecar); }), "DSpark: skip directories and unrelated GGUF files");
  for (const auto name : {"dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", "dspark-local.gguf"}) {
    const auto file = pack / name;
    std::ofstream(file).close();
    bool found = false;
    expect(!throws([&] { found = d::check_options(sidecar).dspark_path == file; }) && found,
           std::string("DSpark: discover ") + name);
    std::filesystem::remove(file);
    sidecar.mtp = "dspark";
    sidecar.model_dir = pack;
  }
  std::filesystem::remove_all(tmp);
  namespace st = xenithium::settings;
  const st::Values values = {{"XEN_MTP", "dspark"}, {"XEN_Q38_TP", "8"}, {"XEN_SLOTS", "16"}, {"XEN_GRAPHS", "1"},
                             {"XEN_DRAFTER_TREE", "8"}, {"XEN_LOOKUP", "4"}, {"XEN_DRAFT_DEPTHS", "5,4,3"}};
  std::vector<std::string> flags;
  for (const auto &entry : values) flags.push_back(entry.first);
  const auto profile = xenithium::model::arch_settings("deepseek41");
  expect(st::applies(*st::catalog().find("XEN_STEP_GRAPHS"), profile), "settings deliver XEN_STEP_GRAPHS to DeepSeek 4.1");
  const auto report = st::check({.values = values, .profile = profile, .command_line = flags});
  for (const auto &f : report.findings)
    if (f.severity == st::Severity::error && !f.keys.empty() && values.count(f.keys.front())) expect(false, f.headline(f.keys.front()));
  expect(refused([](serve::Options &x) { x.vision = 1; }), "options: --vision 1 is refused");
  expect(!refused([](serve::Options &x) { x.step_rows = 64; }) && refused([](serve::Options &x) { x.step_rows = 65; }),
         "options: --step-rows up to 64 is accepted and 65 is refused");
  expect(!refused([](serve::Options &x) { x.moe_cpu_pct = 70; }) && !refused([](serve::Options &x) { x.moe_cpu_min_cold = 2; }),
         "options: --moe-cpu-pct and --moe-cpu-min-cold are ignored (the pool computes every cold expert)");
  expect(refused([](serve::Options &x) { x.moe_cpu_cores = "0,8"; }), "options: --moe-cpu-cores is refused");
  expect(refused([](serve::Options &x) { x.hot_rank = "/no/such/rank.xrc"; }), "options: a --hot-rank file that does not exist is refused");
  serve::Options sl;
  sl.step_rows = 0;
  expect(d::check_options(sl).slots == 4, "options: the default --slots 4 gives 4 slots");
  sl.slots = 1;
  const int one = d::check_options(sl).slots;
  sl.slots = 16;
  expect(one == 1 && d::check_options(sl).slots == 16, "options: --slots 1 and 16 are kept");
  expect(d::rank_file("/m/hot-rank-0.xrc", nullptr) == "/m/hot-rank-0.xrc" && d::rank_file("/m/hot-rank-0.xrc", "") == "/m/hot-rank-0.xrc" &&
             d::rank_file("/m/hot-rank-0.xrc", "/t/new.xrc") == "/t/new.xrc" && d::rank_file("", "/t/new.xrc") == "/t/new.xrc",
         "options: XEN_HOT_RANK_FILE takes the place of --hot-rank, which is kept when the variable is unset or empty");
}

void exchange() {
  expect(d::exchange_limit("on", nullptr) == 2 && d::exchange_limit("on", "") == 2, "exchange: on by default at a limit of 2");
  expect(d::exchange_limit("on", "0") == -1 && d::exchange_limit("on", "8") == 8, "exchange: XEN_EXCHANGE_LIMIT=0 turns it off, 8 is taken");
  expect(d::exchange_limit("off", "4") == -1, "exchange: --expert-exchange off turns it off whatever the limit");
  expect(throws([] { d::exchange_limit("on", "9"); }) && throws([] { d::exchange_limit("on", "2x"); }) && throws([] { d::exchange_limit("maybe", nullptr); }),
         "exchange: a limit over 8, a limit that is not a number, and a switch other than on|off are refused");
}

// P5-E (#50): U(R) MoE occupancy cost curve in DraftCostNNLS + global multi-slot draft budget allocation.
void p5e_moe_nnls_and_multi_slot_alloc() {
  const double u1 = d::DraftCostNNLS::moe_unique_experts(1);
  const double u8 = d::DraftCostNNLS::moe_unique_experts(8);
  const double u32 = d::DraftCostNNLS::moe_unique_experts(32);
  const double u64 = d::DraftCostNNLS::moe_unique_experts(64);
  const double u64_ref = 384.0 * (1.0 - std::pow(1.0 - 6.0 / 384.0, 64.0));
  expect(std::abs(u1 - 6.0) < 1e-12 && u8 > u1 && u32 > u8 && u64 > u32 &&
             std::abs(u64 - u64_ref) < 1e-9 && (u64 - u32) < (u32 - 0.0),
         "P5-E U(R): exact concave MoE unique-expert occupancy curve across R=1..64");

  // Exact 3-parameter NNLS fit on Battlemage MoE latency c(R) = c0 + c1*R + cu*U(R).
  d::DraftCostNNLS nnls(1.0);
  const double true_c0 = 8.5, true_c1 = 0.18, true_cu = 0.12;
  for (int r : {1, 4, 8, 16, 32, 64}) {
    nnls.observe(r, true_c0 + true_c1 * double(r) + true_cu * d::DraftCostNNLS::moe_unique_experts(r));
  }
  double max_err = 0.0;
  for (int r = 1; r <= 64; ++r) {
    const double truth = true_c0 + true_c1 * double(r) + true_cu * d::DraftCostNNLS::moe_unique_experts(r);
    max_err = std::max(max_err, std::abs(nnls.predict_ms(r) - truth));
  }
  expect(nnls.calibrated() && nnls.moe_calibrated() &&
             std::abs(nnls.c0() - true_c0) < 1e-6 && std::abs(nnls.c1() - true_c1) < 1e-6 &&
             std::abs(nnls.cu() - true_cu) < 1e-6 && max_err < 1e-5,
         "P5-E NNLS: exact 3-parameter recovery of c0 + c1*R + cu*U(R) across R=1..64");

  // Pure linear data keeps cu == 0 cleanly; adversarial inputs preserve c0, c1, cu >= 0.
  d::DraftCostNNLS lin(1.0);
  for (int r : {1, 3, 6, 8, 12, 16}) lin.observe(r, 10.2 + 0.45 * double(r));
  d::DraftCostNNLS neg(1.0);
  neg.observe(1, 14.0);
  neg.observe(16, 11.0);
  neg.observe(64, 9.0);
  d::DraftCostNNLS pure_u(1.0);
  for (int r : {1, 8, 32, 64}) pure_u.observe(r, 0.25 * d::DraftCostNNLS::moe_unique_experts(r));
  expect(std::abs(lin.c0() - 10.2) < 1e-6 && std::abs(lin.c1() - 0.45) < 1e-6 && lin.cu() <= 1e-9 &&
             neg.c0() > 0.0 && neg.c1() == 0.0 && neg.cu() == 0.0 &&
             pure_u.c0() <= 1e-6 && pure_u.c1() <= 1e-6 && std::abs(pure_u.cu() - 0.25) < 1e-6,
         "P5-E NNLS: KKT non-negativity across pure linear, decreasing, and pure-U(R) regimes");

  // Global multi-slot budget allocation at B=16 with R <= 64: 4 hot SAM/code slots vs 12 cold slots.
  std::vector<d::SlotDraftDemand> demands;
  for (int s = 0; s < 16; ++s) {
    const bool hot = s < 4;
    demands.push_back({s, 5, std::vector<float>(5, hot ? 0.95f : 0.10f), 0.02f});
  }
  const auto alloc = nnls.allocate_multi_slot(demands, 64, 0.6, false);
  const auto alloc_coarse = nnls.allocate_multi_slot(demands, 64, 0.6, true);
  int min_hot = 99, max_cold = -1;
  for (int s = 0; s < 16; ++s) {
    if (s < 4) min_hot = std::min(min_hot, alloc.depths[static_cast<size_t>(s)]);
    else max_cold = std::max(max_cold, alloc.depths[static_cast<size_t>(s)]);
  }
  // Compare against uniform depth 2 (48 rows) on the same 16 slots.
  double unif_tok = 16.0;
  for (int s = 0; s < 16; ++s) {
    const double p = s < 4 ? 0.95 : 0.10;
    unif_tok += p + p * p;
  }
  const double unif_tps = unif_tok / (nnls.predict_ms(48) + 0.6);
  const double plain_tps = 16.0 / nnls.predict_ms(16);
  expect(alloc.total_rows <= 64 && min_hot >= 4 && max_cold <= 1 && min_hot > max_cold &&
             alloc.tokens_per_ms > unif_tps && alloc.tokens_per_ms > plain_tps &&
             alloc_coarse.total_rows <= alloc_coarse.bucket_rows && alloc_coarse.bucket_rows <= 64 &&
             alloc_coarse.bucket_rows == d::coarse_step_bucket(alloc_coarse.total_rows, 64),
         "P5-E allocator: B=16 global water-filling favors hot slots over cold slots and beats uniform d=2 within R<=64");
}

// Fake 16-slot 64-row model supporting native zero-pad BatchWindow + slot=-1 masked tail (#49, #20).
struct WindowModel64 : MultiModel<16> {
  int64_t position(int slot) const { return pos[slot]; }
  int step_rows_cap() const { return d::kStepRowsCap; }
  int draft_depth() const { return 5; }
  bool tree_enabled() const { return false; }

  std::vector<uint64_t> history[16];
  int window_calls = 0;
  int max_bucket_rows = 0;
  int max_active_rows = 0;
  int masked_tail_rows_seen = 0;
  int het_windows_seen = 0;
  int tail_state_violations = 0;
  int draft_calls = 0;

  void begin_sequence(int slot) {
    MultiModel::begin_sequence(slot);
    history[slot] = {kSeed};
  }
  void step(const int32_t *t, int rows, int slot) {
    if (slot < 0 || slot >= 16 || !begun[slot] || rows < 1 || rows > d::kStepRowsCap || pos[slot] + rows > cap) ++errors;
    picks.assign(static_cast<size_t>(rows), 0);
    auto &v = history[slot];
    for (int i = 0; i < rows; ++i) {
      h[slot] = mix(h[slot], t[i]);
      v.push_back(h[slot]);
      picks[static_cast<size_t>(i)] = pick_of(h[slot]);
    }
    pos[slot] += rows;
  }
  void verify_window(const d::BatchWindow &w) {
    ++window_calls;
    if (!w.valid(16, cap) || w.bucket_rows > d::kStepRowsCap) ++errors;
    max_bucket_rows = std::max(max_bucket_rows, w.bucket_rows);
    max_active_rows = std::max(max_active_rows, w.active_rows);
    masked_tail_rows_seen += w.masked_rows();
    if (!w.is_uniform()) ++het_windows_seen;

    // Verify stage_row_records stamps slot = -1 on every masked tail row.
    int32_t recs[d::kStepRowsCap * xenithium::kernels::kSegRec]{};
    const int64_t need = w.stage_row_records(recs);
    if (need < w.bucket_rows) ++errors;
    for (int r = w.active_rows; r < w.bucket_rows; ++r) {
      const int32_t *rec = recs + r * xenithium::kernels::kSegRec;
      if (rec[xenithium::kernels::kSegSlot] != -1 || rec[xenithium::kernels::kSegPos] != 0) ++tail_state_violations;
    }

    int64_t pos_before[16];
    std::copy_n(pos, 16, pos_before);
    picks.assign(static_cast<size_t>(w.bucket_rows), 0);
    for (int r = 0; r < w.bucket_rows; ++r) {
      const auto &row = w.rows[static_cast<size_t>(r)];
      if (row.masked()) {
        // Masked tail row must never mutate any slot's hash, history, or position.
        picks[static_cast<size_t>(r)] = 0;
        continue;
      }
      if (row.pos != pos[row.slot] + row.seg_row) ++errors;
      h[row.slot] = mix(h[row.slot], row.token);
      history[row.slot].push_back(h[row.slot]);
      picks[static_cast<size_t>(r)] = pick_of(h[row.slot]);
    }
    w.commit_positions(pos, 16);

    // Check every inactive slot stayed completely untouched.
    uint32_t active_mask = 0;
    for (const auto &seg : w.segments) {
      active_mask |= 1u << seg.slot;
      if (pos[seg.slot] != pos_before[seg.slot] + seg.rows) ++tail_state_violations;
    }
    for (int s = 0; s < 16; ++s) {
      if (!(active_mask & (1u << s)) && pos[s] != pos_before[s]) ++tail_state_violations;
    }
  }
  void verify_batch(const std::vector<int> &slots, const int32_t *t, int width) {
    if (int(slots.size()) * width > d::kStepRowsCap) ++errors;
    std::vector<int32_t> out;
    for (size_t i = 0; i < slots.size(); ++i) {
      step(t + i * width, width, slots[i]);
      out.insert(out.end(), picks.begin(), picks.end());
    }
    picks = std::move(out);
  }
  void discard_suffix(int n, int slot) {
    if (n < 0 || n > pos[slot]) {
      ++errors;
      return;
    }
    pos[slot] -= n;
    history[slot].resize(static_cast<size_t>(pos[slot] + 1));
    h[slot] = history[slot].back();
  }
  std::vector<d::DraftRow> draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth) {
    ++draft_calls;
    std::vector<d::DraftRow> out;
    for (size_t i = 0; i < slots.size(); ++i) {
      d::DraftRow r;
      uint64_t state = mix(h[slots[i]], anchors[i]);
      for (int j = 0; j < depth; ++j) {
        const int32_t right = pick_of(state);
        const int32_t wrong = right % (kVocab - 1) + 1;
        // First 4 slots have high acceptance; slots 4..15 reject early at j=0 to exercise mixed-depth batches.
        const bool bad = slots[i] >= 4 && j >= 1;
        r.ids.push_back(bad ? wrong : right);
        r.alternate.push_back(bad ? right : wrong);
        r.confidence.push_back(bad ? 0.25f : 0.92f);
        state = mix(state, r.ids.back());
      }
      out.push_back(std::move(r));
    }
    return out;
  }
};

// P5-E (#49, #20, 64-row sizing): zero-pad heterogeneous BatchWindow, slot=-1 tail masking, and 64-row B=16 steps.
void p5e_batch_window_tail_mask_and_64row() {
  // 1. Coarse bucket table properties across R = 1..64.
  std::vector<int> distinct_buckets;
  bool mono = true;
  int prev_b = 0;
  for (int r = 1; r <= 64; ++r) {
    const int b = d::coarse_step_bucket(r, 64);
    mono &= (b >= r && b <= 64 && b >= prev_b);
    if (b != prev_b) distinct_buckets.push_back(b);
    prev_b = b;
  }
  expect(mono && distinct_buckets.size() <= 10 &&
             d::coarse_step_bucket(1, 64) == 1 && d::coarse_step_bucket(13, 64) == 16 &&
             d::coarse_step_bucket(42, 64) == 48 && d::coarse_step_bucket(64, 64) == 64,
         "P5-E coarse buckets: R=1..64 maps monotonically to <= 10 coarse graph shapes");

  // 2. Zero-pad heterogeneous BatchWindow packing + slot=-1 tail safety + exact picks/logits/rollback.
  WindowModel64 wm;
  d::StepAdapter<WindowModel64> adapter(wm, 128, {.varlen = 1, .coarse_buckets = 1});
  const int widths[16] = {6, 6, 6, 6, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1};  // sum = 50 -> bucket 64 (14 masked tail rows)
  std::vector<core::StepModel::SpecSeg> segs;
  std::vector<core::StepModel::SpecAccept> acc;
  std::vector<std::vector<int32_t>> inputs(16), refs(16);
  int total_active = 0;
  for (int s = 0; s < 16; ++s) {
    const auto p = prompt_of(100 + s, 10 + s);
    refs[s] = reference(p, widths[s] + 2);
    adapter.begin(s);
    adapter.prefill(s, p.data(), static_cast<int>(p.size()), -1);
    inputs[s].assign(refs[s].begin(), refs[s].begin() + widths[s]);
    segs.push_back({s, inputs[s].data(), widths[s]});
    total_active += widths[s];
  }
  adapter.verify(segs);
  std::vector<int32_t> got_picks(static_cast<size_t>(total_active));
  std::vector<float> got_logits;
  adapter.picks(total_active, got_picks.data());
  adapter.logits(total_active, got_logits);

  bool window_ok = !wm.errors && wm.tail_state_violations == 0 && wm.window_calls == 1 &&
                   wm.het_windows_seen == 1 && adapter.schedule().last_windows().size() == 1 &&
                   adapter.schedule().last_windows()[0].active_rows == 50 &&
                   adapter.schedule().last_windows()[0].bucket_rows == 64 &&
                   adapter.schedule().last_windows()[0].masked_rows() == 14 &&
                   got_logits.size() == static_cast<size_t>(total_active) * kVocab;
  int off = 0;
  for (int s = 0; s < 16; ++s) {
    for (int j = 0; j < widths[s]; ++j) {
      const int32_t want = refs[s][static_cast<size_t>(j + 1)];
      window_ok &= (got_picks[static_cast<size_t>(off + j)] == want &&
                    got_logits[static_cast<size_t>(off + j) * kVocab + want] == kTop);
    }
    const int keep = std::max(1, widths[s] - (s % 2));
    acc.push_back({keep, refs[s].data() + 1, 0});
    off += widths[s];
  }
  adapter.accept(acc);
  for (int s = 0; s < 16; ++s) {
    const int keep = std::max(1, widths[s] - (s % 2));
    window_ok &= (wm.pos[s] == 10 + s + keep);
  }
  expect(window_ok,
         "P5-E BatchWindow: B=16 heterogeneous [6..1] packs 50 rows into 1 coarse 64-row window with 14 safe slot=-1 tail rows");

  // 3. Full 64-row B=16 multi-slot step (16 x 4 = 64 rows, 0 masked tail rows) + 64-row StepAdapter sizing.
  WindowModel64 wm64;
  d::StepAdapter<WindowModel64> a64(wm64, 128, {.varlen = 1, .coarse_buckets = 1});
  expect(a64.step_rows_at(8) == 48 && a64.step_rows_at(16) == 64 && a64.unequal_classes(),
         "P5-E 64-row sizing: StepAdapter exposes 48 rows at B=8 and full 64 rows at B=16 when step_rows_cap=64");

  std::vector<core::StepModel::SpecSeg> segs64;
  std::vector<std::vector<int32_t>> in64(16), ref64(16);
  for (int s = 0; s < 16; ++s) {
    const auto p = prompt_of(200 + s, 8 + s);
    ref64[s] = reference(p, 6);
    a64.begin(s);
    a64.prefill(s, p.data(), static_cast<int>(p.size()), -1);
    in64[s].assign(ref64[s].begin(), ref64[s].begin() + 4);
    segs64.push_back({s, in64[s].data(), 4});
  }
  a64.verify(segs64);
  std::vector<int32_t> picks64(64);
  a64.picks(64, picks64.data());
  bool full64_ok = !wm64.errors && wm64.tail_state_violations == 0 && wm64.window_calls == 1 &&
                   wm64.max_active_rows == 64 && wm64.max_bucket_rows == 64 && wm64.masked_tail_rows_seen == 0;
  for (int s = 0; s < 16; ++s)
    for (int j = 0; j < 4; ++j)
      full64_ok &= (picks64[static_cast<size_t>(s * 4 + j)] == ref64[s][static_cast<size_t>(j + 1)]);
  expect(full64_ok, "P5-E 64-row step: 16 x 4 = 64 active rows execute in one single unsplit window with exact picks");

  // 4. End-to-end B=16 BatchEngine over 64-row WindowModel64 with mixed acceptance.
  WindowModel64 eng_m;
  d::StepAdapter<WindowModel64> eng_a(eng_m, 128, {.varlen = 1, .coarse_buckets = 1});
  auto cfg = batch_config();
  cfg.prefill_cohort = true;
  core::BatchEngine engine(eng_a, cfg);
  Collect sink;
  std::vector<std::vector<int32_t>> want_toks(16);
  for (int i = 0; i < 16; ++i) {
    const auto pr = prompt_of(300 + i, 16 + i);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 24;
    want_toks[i] = reference(pr, p.max_tokens);
    engine.submit(static_cast<uint64_t>(i + 1), pr, p);
  }
  engine.start(&sink);
  const bool done = sink.wait(16);
  engine.stop();
  bool e2e_ok = done && !eng_m.errors && eng_m.tail_state_violations == 0 &&
                eng_m.max_active_rows > 32 && eng_m.max_bucket_rows <= 64;
  for (int i = 0; i < 16; ++i)
    e2e_ok &= (sink.fin[static_cast<uint64_t>(i + 1)] == core::Finish::length &&
               sink.toks[static_cast<uint64_t>(i + 1)] == want_toks[i]);
  expect(e2e_ok, "P5-E BatchEngine B=16: 64-row zero-pad heterogeneous decode matches solo references bit-for-bit");

  // 5. check_options 64-row auto-sizing for multi-slot DSpark vs 32-row default compatibility.
  char tmp[] = "dspark64-XXXXXX";
  if (!mkdtemp(tmp)) throw std::runtime_error("cannot create DSpark64 test directory");
  const auto dir = std::filesystem::path(tmp);
  std::ofstream(dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf").close();
  serve::Options o_bare;
  o_bare.step_rows = 0;
  o_bare.slots = 16;
  serve::Options o_small_spark;
  o_small_spark.step_rows = 0;
  o_small_spark.slots = 4;
  o_small_spark.mtp = dir.string();
  serve::Options o_b8_spark = o_small_spark;
  o_b8_spark.slots = 8;
  serve::Options o_b16_spark = o_small_spark;
  o_b16_spark.slots = 16;
  serve::Options o_b16_explicit32 = o_b16_spark;
  o_b16_explicit32.step_rows = 32;
  const bool opt_ok = d::check_options(o_bare).step_rows == 32 &&
                      d::check_options(o_small_spark).step_rows == 32 &&
                      d::check_options(o_b8_spark).step_rows == 64 &&
                      d::check_options(o_b16_spark).step_rows == 64 &&
                      d::check_options(o_b16_explicit32).step_rows == 32;
  std::filesystem::remove_all(tmp);
  expect(opt_ok, "P5-E options: B=8/16 DSpark auto-sizes step_rows to 64 while bare/B<=4/explicit-32 preserve 32");
}

// P7-B: StepAdapter draft_sampling bridge, candidate-tile logits_cands (zero full-vocab copy),
// exact stochastic rejection in serve.hpp, and R=64 EcoSpec native tree width.
void p7b_stochastic_rejection_and_cands() {
  struct CandsModel64 : WindowModel64 {
    bool tree_enabled() const { return true; }
    int full_logits_calls = 0, cand_calls = 0;
    int last_samp_slot = -1;
    uint64_t last_samp_key = 0, last_samp_pos = 0;
    float last_samp_inv_t = 0.f;

    int cand_tiles() const { return 32; }
    void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
      last_samp_slot = slot;
      last_samp_key = key;
      last_samp_pos = pos;
      last_samp_inv_t = inv_t;
    }
    void verify_tree_mask(int slot, const int32_t *toks, const d::NativeTreeMask &mask) {
      picks.assign(static_cast<size_t>(mask.rows), 0);
      for (int r = 0; r < mask.rows; ++r) {
        uint64_t s = history[slot].back();
        for (int k = 0; k < mask.rows; ++k)
          if (mask.attends(r, k)) s = mix(s, toks[k]);
        picks[static_cast<size_t>(r)] = pick_of(s);
      }
      pos[slot] += mask.rows;
    }
    void accept_tree_path(int slot, const int *path, int n) {
      (void)path;
      pos[slot] = std::max<int64_t>(0, pos[slot] - (static_cast<int64_t>(picks.size()) - n));
    }
    void logits(int rows, std::vector<float> &out) {
      ++full_logits_calls;
      out.assign(static_cast<size_t>(rows) * kVocab, -2.0f);
      for (int r = 0; r < rows && r < static_cast<int>(picks.size()); ++r) {
        const int32_t pk = picks[static_cast<size_t>(r)];
        out[static_cast<size_t>(r) * kVocab + pk] = 4.0f;
        out[static_cast<size_t>(r) * kVocab + (pk % (kVocab - 1)) + 1] = 3.2f;
        out[static_cast<size_t>(r) * kVocab + ((pk + 5) % (kVocab - 1)) + 1] = 2.6f;
      }
    }
    int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
      ++cand_calls;
      const int cn = std::min(kVocab, std::max(16, T * 16));
      std::vector<float> full;
      // Populate top-cn candidates matching logits() without incrementing full_logits_calls.
      full.assign(static_cast<size_t>(rows) * kVocab, -2.0f);
      for (int r = 0; r < rows && r < static_cast<int>(picks.size()); ++r) {
        const int32_t pk = picks[static_cast<size_t>(r)];
        full[static_cast<size_t>(r) * kVocab + pk] = 4.0f;
        full[static_cast<size_t>(r) * kVocab + (pk % (kVocab - 1)) + 1] = 3.2f;
        full[static_cast<size_t>(r) * kVocab + ((pk + 5) % (kVocab - 1)) + 1] = 2.6f;
      }
      ids.resize(static_cast<size_t>(rows) * static_cast<size_t>(cn));
      vals.resize(ids.size());
      for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<float, int32_t>> row;
        row.reserve(kVocab);
        for (int v = 0; v < kVocab; ++v) row.push_back({full[static_cast<size_t>(r) * kVocab + v], v});
        std::partial_sort(row.begin(), row.begin() + cn, row.end(),
                          [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        for (int i = 0; i < cn; ++i) {
          ids[static_cast<size_t>(r) * static_cast<size_t>(cn) + i] = row[static_cast<size_t>(i)].second;
          vals[static_cast<size_t>(r) * static_cast<size_t>(cn) + i] = row[static_cast<size_t>(i)].first;
        }
      }
      return cn;
    }
  };

  CandsModel64 cm;
  d::StepAdapter<CandsModel64> a(cm, 128, {.tree = 64, .tree_seqs = 1, .varlen = 1, .coarse_buckets = 1});
  expect(a.cand_tiles() == 32 && a.step_rows_at(1) == 64 && a.seg_rows_max() == 64,
         "P7-B StepAdapter: exposes cand_tiles=32 and R=64 EcoSpec native tree capacity");

  a.begin(0);
  a.draft_sampling(0, 0x123456789ull, 42ull, 1.0f / 0.7f);
  const auto &tls_sp = d::spark::active_slot_sample_params()[0];
  expect(cm.last_samp_slot == 0 && cm.last_samp_key == 0x123456789ull && cm.last_samp_pos == 42ull &&
             std::fabs(cm.last_samp_inv_t - (1.0f / 0.7f)) < 1e-6f && tls_sp.seed == 0x123456789ull &&
             tls_sp.pos == 42ull && std::fabs(tls_sp.inv_temp - (1.0f / 0.7f)) < 1e-6f,
         "P7-B StepAdapter: draft_sampling forwards coupled Gumbel params to DSparkGpu TLS bridge and model");

  // Candidate-tile logits_cands through StepAdapter avoids full-vocab logits() completely.
  const auto pr = prompt_of(9, 12);
  a.prefill(0, pr.data(), static_cast<int>(pr.size()), -1);
  const int32_t first = a.prefill_pick();
  const int32_t chain[3] = {first, (first % (kVocab - 1)) + 1, ((first + 1) % (kVocab - 1)) + 1};
  a.set_sampling(0, {.temperature = 1.0f, .top_k = 16, .top_p = 0.95f, .seed = 0xfeedull});
  std::vector<std::vector<std::pair<int32_t, float>>> q_sparse(3);
  for (int r = 0; r < 3; ++r) {
    q_sparse[static_cast<size_t>(r)] = {{chain[std::min(r + 1, 2)], 0.55f}, {first, 0.25f}, {1, 0.20f}};
  }
  const int fl0 = cm.full_logits_calls;
  const auto rej_cands = a.verify_rejection_cands({0, chain, 3, nullptr}, 16, q_sparse, 12);
  a.accept({{static_cast<int>(rej_cands.path.size()), rej_cands.emitted.data(), 0, nullptr}});
  expect(cm.cand_calls > 0 && cm.full_logits_calls == fl0 && !rej_cands.emitted.empty() &&
             rej_cands.emitted[0] >= 0 && rej_cands.emitted[0] < kVocab,
         "P7-B StepAdapter: verify_rejection_cands runs exact stochastic rejection with zero full-vocab logits copy");

  // Full BatchEngine sampled run (T=1.0, top_k=16) uses logits_cands exclusively during decode.
  CandsModel64 em;
  d::StepAdapter<CandsModel64> ea(em, 128, {.varlen = 1, .coarse_buckets = 1});
  core::BatchEngine engine(ea, batch_config());
  Collect sink;
  core::SamplingParams sp;
  sp.temperature = 1.0f;
  sp.top_k = 16;
  sp.top_p = 0.95f;
  sp.has_seed = true;
  sp.seed = 41;
  sp.max_tokens = 12;
  engine.start(&sink);
  engine.submit(1, prompt_of(11, 16), sp);
  const bool done = sink.wait(1);
  engine.stop();
  expect(done && sink.fin[1] == core::Finish::length && sink.toks[1].size() == 12 &&
             em.cand_calls > 0 && em.full_logits_calls == 1 && em.errors == 0,
         "P7-B BatchEngine: T=1.0 top_k=16 decode uses StepAdapter::logits_cands with zero decode full-vocab copy");
}

}  // namespace

int main() {
  try {
    graph_steps();
    adapter_alone();
    speculative_chain();
    for (int wrong : {-1, 1})
      for (int batch : {3, 8, 16}) lookahead_has_pages(batch, wrong);
    for (int batch : {1, 2, 4, 8, 16})
      for (bool bare : {false, true}) continuous_engine(batch, bare);
    for (bool pipeline : {false, true}) {
      speculative_batch(pipeline);
      speculative_engine(pipeline);
      speculative_schedule(pipeline);
      speculative_adaptive(pipeline);
    }
    multi_slots();
    for (int slots : {4, 8, 16}) grouped_slots(slots, false);
    grouped_slots(16, true);
    merged_prompts();
    engine_greedy();
    meter();
    options();
    exchange();
    p5e_moe_nnls_and_multi_slot_alloc();
    p5e_batch_window_tail_mask_and_64row();
    p7b_stochastic_rejection_and_cands();
    engine_host_paths();
    engine_pool_timeout();
    warm_up_pool_timeout();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
