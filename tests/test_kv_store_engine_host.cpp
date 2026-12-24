// The batch engine with the KV store over a model in host memory: a chat continues after a restart, from RAM after its
// slot went to others, and after a preemption, with the output of a run without any cache. The model's next token depends
// on every byte of its KV pages and of its recurrent state, so one wrong byte changes the reply.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/model/kv_pages.hpp"

namespace core = xenithium::core;
namespace fs = std::filesystem;
using xenithium::model::KvPages;

namespace {

int failures = 0;
#define CHECK(c)                                                  \
  do {                                                            \
    if (!(c)) {                                                   \
      ++failures;                                                 \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
    }                                                             \
  } while (0)

constexpr int kVocab = 50000, kCards = 2, kRowBytes = 8, kImageTokens = 200;
uint64_t mix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 29);
}

struct FakeModel final : core::StepModel {
  int n_slots, chunk;
  int64_t cap, full_speed;
  bool share;
  KvPages pages;
  std::vector<uint64_t> kv[kCards];  // [pool pages][64]
  struct Seq {
    int64_t pos = 0;
    uint64_t h = 1;  // the recurrent state
    bool committed = false;
    uint32_t parity = 0;  // flips with each prefill call and says how to read a snapshot's host bytes (Qwen4's conv windows)
  };
  std::vector<Seq> seq;
  struct Snap {
    Seq s;
    bool used = false;
    std::vector<char> host[kCards];
    std::shared_ptr<char> lease = std::make_shared<char>();
  };
  std::vector<std::unique_ptr<Snap>> snaps;
  std::vector<int32_t> pick;
  int most_running = 0;
  int64_t prefilled = 0;
  std::chrono::microseconds copy_time{0};
  std::atomic<std::chrono::milliseconds> step_time{std::chrono::milliseconds(0)};

  FakeModel(int slots, int64_t capacity, int64_t pool, int64_t full, bool shared_pages)
      : n_slots(slots), chunk(1024), cap(capacity), full_speed(full), share(shared_pages),
        pages(slots, static_cast<int>(capacity / 64), static_cast<int>(pool / 64), true), seq(static_cast<size_t>(slots)) {
    for (auto &k : kv) k.assign(static_cast<size_t>(pool), 0);
  }
  // images: first id -> picture, kImageTokens ids each; the rows of an id follow from the picture
  std::map<int32_t, int32_t> pictures;
  int32_t name(int32_t t) const {
    if (t < kVocab) return t;
    const auto it = std::prev(pictures.upper_bound(t));
    return -2 - it->second * kImageTokens - (t - it->first);
  }
  bool content_ids(const int32_t *t, int64_t n, int32_t *out) const override {
    for (int64_t i = 0; i < n; ++i) out[i] = name(t[i]);
    return true;
  }
  uint64_t &row(int c, int slot, int64_t p) { return kv[c][static_cast<size_t>(pages.page(slot, static_cast<int>(p / 64))) * 64 + static_cast<size_t>(p % 64)]; }
  void feed(int slot, const int32_t *t, int n) {
    Seq &s = seq[static_cast<size_t>(slot)];
    if (pages.held_pages(slot) * 64 < s.pos + n) throw std::logic_error("fake model: rows without pages");
    for (int i = 0; i < n; ++i) {
      for (int c = 0; c < kCards; ++c) row(c, slot, s.pos) = mix(mix(s.h, static_cast<uint64_t>(name(t[i]))), static_cast<uint64_t>(c));
      s.h = mix(s.h, static_cast<uint64_t>(name(t[i])) + 7);
      ++s.pos;
    }
  }
  int32_t next_token(int slot) {
    const Seq &s = seq[static_cast<size_t>(slot)];
    uint64_t h = s.h;
    for (int64_t p = 0; p < s.pos; ++p)
      for (int c = 0; c < kCards; ++c) h = mix(h, row(c, slot, p));
    return static_cast<int32_t>(h % kVocab);
  }

  int slots() const override { return n_slots; }
  int64_t capacity() const override { return cap; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 16; }
  int prefill_chunk() const override { return chunk; }
  void begin(int slot) override {
    pages.release(slot);
    seq[static_cast<size_t>(slot)] = {};
  }
  void prefill(int slot, const int32_t *t, int n, int32_t) override {
    feed(slot, t, n);
    seq[static_cast<size_t>(slot)].committed = true;
    seq[static_cast<size_t>(slot)].parity ^= 1;
    pick = {next_token(slot)};
    prefilled += n;
  }
  int32_t prefill_pick() override { return pick[0]; }
  void prefill_logits(std::vector<float> &) override {}
  void step(const std::vector<int> &slots, const int32_t *t) override {
    most_running = std::max(most_running, static_cast<int>(slots.size()));
    std::this_thread::sleep_for(step_time.load());
    pick.clear();
    for (size_t i = 0; i < slots.size(); ++i) {
      feed(slots[i], t + i, 1);
      seq[static_cast<size_t>(slots[i])].committed = false;
      pick.push_back(next_token(slots[i]));
    }
  }
  void picks(int rows, int32_t *out) override { std::copy_n(pick.begin(), rows, out); }
  void logits(int, std::vector<float> &) override {}
  int64_t kv_pool_tokens() const override { return pages.pool_tokens(); }
  int64_t kv_free_tokens() const override { return pages.free_tokens(); }
  bool kv_reserve(int slot, int64_t n) override { return pages.reserve(slot, n); }
  void kv_release(int slot) override { pages.release(slot); }
  void kv_trim(int slot, int64_t n) override { pages.trim(slot, n); }
  int64_t kv_held_tokens(int slot) const override { return static_cast<int64_t>(pages.held_pages(slot)) * 64; }
  bool kv_fork_shares() const override { return share; }
  int64_t kv_full_speed_tokens() const override { return full_speed; }

  int snap_capacity() const override { return 40; }
  int snap_align() const override { return 64; }
  int free_snap() {
    for (size_t i = 0; i < snaps.size(); ++i)
      if (!snaps[i]->used && snaps[i]->lease.use_count() == 1) return static_cast<int>(i);
    snaps.push_back(std::make_unique<Snap>());
    for (auto &h : snaps.back()->host) h.resize(4096);
    return static_cast<int>(snaps.size()) - 1;
  }
  int snap_save(int slot) override {
    if (!seq[static_cast<size_t>(slot)].committed) throw std::logic_error("fake model: a snapshot after a decode step");
    const int id = free_snap();
    Snap &s = *snaps[static_cast<size_t>(id)];
    s.s = seq[static_cast<size_t>(slot)], s.used = true;
    for (int c = 0; c < kCards; ++c)
      for (size_t i = 0; i < s.host[c].size(); i += 8) {
        const uint64_t v = mix(s.s.h + s.s.parity, i + static_cast<size_t>(c));
        std::memcpy(s.host[c].data() + i, &v, 8);
      }
    return id;
  }
  void snap_free(int id) override { snaps.at(static_cast<size_t>(id))->used = false; }
  void snap_restore(int slot, int id) override {
    Snap &s = *snaps.at(static_cast<size_t>(id));
    bool same = s.used && pages.held_pages(slot) * 64 >= s.s.pos;
    for (int c = 0; c < kCards; ++c)  // the host bytes must be the ones saved with this state
      for (size_t i = 0; i < s.host[c].size(); i += 8) {
        uint64_t v;
        std::memcpy(&v, s.host[c].data() + i, 8);
        same &= v == mix(s.s.h + s.s.parity, i + static_cast<size_t>(c));
      }
    CHECK(same);
    seq[static_cast<size_t>(slot)] = s.s;
  }
  void snap_fork(int dst, int src, int id) override {
    const int n = KvPages::pages_for(snaps.at(static_cast<size_t>(id))->s.pos);
    if (share) pages.share(dst, src, n);
    else
      for (int64_t p = 0; p < n * 64; ++p)
        for (int c = 0; c < kCards; ++c) row(c, dst, p) = row(c, src, p);
    snap_restore(dst, id);
  }

  std::optional<StoreShape> store_shape() const override { return StoreShape{"fake", {64 * kRowBytes, 64 * kRowBytes}, {4096, 4096}, sizeof(Seq)}; }
  std::vector<StoreRun> store_runs(int card, int slot, int page0, int n) const override {
    std::vector<StoreRun> v;
    xenithium::model::add_page_runs(v, const_cast<uint64_t *>(kv[card].data()), 64 * kRowBytes, pages, slot, page0, n);
    return v;
  }
  void store_read(int, const std::vector<StoreRun> &from, char *to) override {
    std::this_thread::sleep_for(copy_time);
    for (const StoreRun &r : from) std::memcpy(to, r.dev, r.bytes), to += r.bytes;
  }
  void store_write(int, const std::vector<StoreRun> &to, const char *from) override {
    std::this_thread::sleep_for(copy_time);
    for (const StoreRun &r : to) std::memcpy(r.dev, from, r.bytes), from += r.bytes;
  }
  StoreState store_state(int id) override {
    Snap &s = *snaps.at(static_cast<size_t>(id));
    StoreState b{.id = id, .meta = {reinterpret_cast<const char *>(&s.s), sizeof s.s}, .host = {}, .wait = [] {}, .hold = s.lease};
    for (auto &h : s.host) b.host.push_back(h.data());
    return b;
  }
  StoreState store_state_new() override {
    const int id = free_snap();
    snaps[static_cast<size_t>(id)]->used = true;
    return store_state(id);
  }
  void store_state_meta(int id, const std::string &meta) override { std::memcpy(&snaps.at(static_cast<size_t>(id))->s, meta.data(), sizeof(Seq)); }
};

struct Sink final : core::EventSink {
  struct Reply {
    std::vector<int32_t> tokens;
    int32_t cached = 0;
    core::CacheSource source = core::CacheSource::none;
    core::Finish finish = core::Finish::none;
  };
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, Reply> replies;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      Reply &r = replies[e[i].id];
      if (r.finish != core::Finish::none) CHECK(!"an event after the last one");
      r.tokens.insert(r.tokens.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].cached_tokens >= 0) r.cached = e[i].cached_tokens, r.source = e[i].cache_source;
      r.finish = e[i].finish;
    }
    cv.notify_all();
  }
  Reply wait(uint64_t id) {
    std::unique_lock<std::mutex> lk(mu);
    CHECK(cv.wait_for(lk, std::chrono::seconds(60), [&] { return replies[id].finish != core::Finish::none; }));
    return replies[id];
  }
};

struct Setup {
  int slots = 4;
  int64_t cap = 16384, pool = 65536, full = 0;
  bool share = false, store = true;
  double ram_gib = 1;
};

struct Server {  // one server process: a model and its engine
  FakeModel model;
  Sink sink;
  core::BatchEngine engine;
  uint64_t next_id = 0;
  static core::BatchConfig config(const std::string &dir, const Setup &s) {
    core::BatchConfig c;
    c.log_interval_s = 0;
    c.prefix_mark_last = c.prefix_slot_reserve = c.prefix_fork_unshared = true;
    if (s.store) c.kv_store_dir = dir, c.kv_store_layout = "test";
    c.kv_store_ram_gib = s.ram_gib;
    return c;
  }
  Server(const std::string &dir, const Setup &s)
      : model(s.slots, s.cap, s.pool, s.full ? s.full : s.pool, s.share), engine(model, config(dir, s)) { engine.start(&sink); }
  ~Server() { engine.stop(); }
  uint64_t send(const std::string &session, const std::vector<int32_t> &prompt, int max_tokens, bool agent = false) {
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = max_tokens;
    p.session_id = session;
    p.agent = agent;
    p.prefix_mark = static_cast<int32_t>(prompt.size()) - 3;  // a chat's generation prompt
    engine.submit(++next_id, prompt, p);
    return next_id;
  }
  Sink::Reply ask(const std::string &session, const std::vector<int32_t> &prompt, int max_tokens) { return sink.wait(send(session, prompt, max_tokens)); }
};

std::vector<int32_t> text(uint32_t seed, int n) {
  std::mt19937 rng(seed);
  std::vector<int32_t> v(static_cast<size_t>(n));
  for (int32_t &t : v) t = static_cast<int32_t>(rng() % kVocab);
  return v;
}
// What a server without any cache answers.
std::vector<int32_t> expected(const std::vector<int32_t> &prompt, int n) {
  FakeModel m(1, 16384, 16384, 16384, false);
  m.kv_reserve(0, static_cast<int64_t>(prompt.size()) + n);
  m.feed(0, prompt.data(), static_cast<int>(prompt.size()));
  std::vector<int32_t> out;
  for (int i = 0; i < n; ++i) {
    out.push_back(m.next_token(0));
    m.feed(0, &out.back(), 1);
  }
  return out;
}
std::vector<int32_t> next_turn(std::vector<int32_t> prompt, const std::vector<int32_t> &reply, uint32_t seed) {
  prompt.insert(prompt.end(), reply.begin(), reply.end());
  const auto more = text(seed, 90);
  prompt.insert(prompt.end(), more.begin(), more.end());
  return prompt;
}

struct Dir {
  std::string path;
  Dir() {
    path = (fs::temp_directory_path() / ("kv-engine-test-" + std::to_string(getpid()) + "-" + std::to_string(count()++))).string();
    fs::create_directories(path);
  }
  ~Dir() { fs::remove_all(path); }
  static int &count() {
    static int n = 0;
    return n;
  }
};

// Another process gives a picture other ids, and the ids that it had to another picture.
void images_after_restart() {
  Dir d;
  const Setup s;
  const auto prompt = [](int32_t first_id) {
    std::vector<int32_t> p = text(21, 1500);
    for (int32_t i = 0; i < kImageTokens; ++i) p.push_back(first_id + i);
    const auto more = text(22, 3000);
    p.insert(p.end(), more.begin(), more.end());
    return p;
  };
  const int32_t x = kVocab + 5000, y = kVocab + 9000;
  std::vector<int32_t> answer;
  {
    Server a(d.path, s);
    a.model.pictures = {{x, 1}};
    answer = a.ask("chat", prompt(x), 20).tokens;
  }
  Server b(d.path, s);
  b.model.pictures = {{x, 2}, {y, 1}};
  const auto same = b.ask("chat", prompt(y), 20);
  CHECK(same.tokens == answer && same.source == core::CacheSource::disk && same.cached > 1500 + kImageTokens);
  const auto other = b.ask("other", prompt(x), 20);
  CHECK(other.tokens != answer && other.cached <= 1500);
}

// Image input on and off have one layout: a text chat goes from one to the other, a chat with an image does not.
void image_input_off_and_on() {
  Dir d;
  const Setup s;
  Setup fresh = s;
  fresh.store = false;
  const int32_t x = kVocab + 5000;
  const auto chat = [](int32_t first_id, int32_t step) {
    std::vector<int32_t> p = text(21, 1500);
    for (int32_t i = 0; i < kImageTokens; ++i) p.push_back(first_id + i * step);
    const auto more = text(22, 3000);
    p.insert(p.end(), more.begin(), more.end());
    return p;
  };
  const std::vector<int32_t> pads = chat(7, 0);  // the same chat with the image's pad token in its place, as text
  {
    Server on(d.path, s);
    on.model.pictures = {{x, 1}};
    on.ask("picture", chat(x, 1), 20);
    on.ask("text", text(31, 5000), 20);
  }
  const auto expected = Server(d.path, fresh).ask("", pads, 20).tokens;
  {
    Server off(d.path, s);
    const auto a = off.ask("text", text(31, 5000), 20);
    CHECK(a.source == core::CacheSource::disk && a.cached > 4000);
    const auto b = off.ask("picture", pads, 20);
    CHECK(b.tokens == expected && b.cached <= 1500);
    off.ask("text 2", text(32, 5000), 20);
  }
  Server on(d.path, s);
  const auto c = on.ask("text 2", text(32, 5000), 20);
  CHECK(c.source == core::CacheSource::disk && c.cached > 4000);
}

void restart_continues(bool share) {
  Dir d;
  Setup s;
  s.share = share;
  const auto p1 = text(1, 5000);
  std::vector<int32_t> p2;
  {
    Server a(d.path, s);
    const auto r = a.ask("chat", p1, 20);
    CHECK(r.tokens == expected(p1, 20));
    CHECK(r.cached == 0 && r.source == core::CacheSource::none);
    p2 = next_turn(p1, r.tokens, 2);
  }
  int32_t without = 0;
  {
    Dir other;
    Server a(other.path, s);
    a.ask("chat", p1, 20);
    const auto r = a.ask("chat", p2, 20);
    CHECK(r.source == core::CacheSource::cards);
    without = r.cached;
  }
  Server b(d.path, s);
  const auto list = b.engine.sessions();
  CHECK(list.size() == 1 && list[0].id == "chat" && list[0].level == core::CacheSource::disk);
  const auto r = b.ask("chat", p2, 20);
  CHECK(r.tokens == expected(p2, 20));
  CHECK(r.source == core::CacheSource::disk);
  CHECK(r.cached == without && r.cached >= 4900);  // the place where it continues without a restart
  const auto r3 = b.ask("chat", next_turn(p2, r.tokens, 3), 5);
  CHECK(r3.source == core::CacheSource::cards);
  CHECK(r3.tokens == expected(next_turn(p2, r.tokens, 3), 5));
  // without a session id, and with a changed end: the equal part
  auto changed = p1;
  changed[4600] ^= 1;
  Server c(d.path, s);
  const auto rc = c.ask("", changed, 8);
  CHECK(rc.tokens == expected(changed, 8));
  CHECK(rc.source == core::CacheSource::disk && rc.cached >= 1024 && rc.cached <= 4600);
}

// The class of a request is the class of its chat: on the cards, and in the store after a restart.
void agent_class() {
  Dir d;
  Setup s;
  const auto classes = [](const Server &x) {
    std::string v;
    for (const auto &i : x.engine.sessions()) v += i.id + (i.agent ? ":agent " : ":chat ");
    return v;
  };
  {
    Server a(d.path, s);
    a.ask("me", text(11, 3000), 6);
    a.sink.wait(a.send("bot", text(12, 3000), 6, true));
    CHECK(classes(a) == "bot:agent me:chat ");
  }
  Server b(d.path, s);
  CHECK(classes(b) == "bot:agent me:chat ");
}

// The state file is there and the chat's record is not (a crash between the two). The prompt is read again in other
// pieces, so the state's bytes differ from the file's, and the record is written new.
void another_cut_of_the_prompt() {
  Dir d;
  Setup s;
  const auto p1 = text(5, 5000);
  std::vector<int32_t> reply;
  {
    Server a(d.path, s);
    reply = a.ask("cut", p1, 6).tokens;
  }
  for (const auto &f : fs::recursive_directory_iterator(d.path))
    if (f.path().parent_path().filename() == "chats") fs::remove(f.path());
  {
    Server b(d.path, s);
    b.model.chunk = 4096;
    CHECK(b.ask("cut", p1, 6).cached == 0);
  }
  Server c(d.path, s);
  const auto p2 = next_turn(p1, reply, 6);
  const auto r = c.ask("cut", p2, 6);
  CHECK(r.source == core::CacheSource::disk && r.tokens == expected(p2, 6));
}

// A block that the chat shares with another one is deleted while it runs: it is stored again at the end.
void shared_blocks_deleted_meanwhile() {
  Dir d;
  Setup s;
  const auto common = text(70, 3000);
  auto with = [&](uint32_t seed) {
    auto p = common;
    const auto own = text(seed, 2000);
    p.insert(p.end(), own.begin(), own.end());
    return p;
  };
  const auto p = with(72);
  std::vector<int32_t> reply;
  {
    Server a(d.path, s);
    a.ask("first", with(71), 4);
    a.model.step_time = std::chrono::milliseconds(2);
    const uint64_t id = a.send("second", p, 60);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    a.engine.delete_session("first");
    reply = a.sink.wait(id).tokens;
  }
  Server b(d.path, s);
  const auto p2 = next_turn(p, reply, 73);
  const auto r = b.ask("second", p2, 6);
  CHECK(r.source == core::CacheSource::disk && r.cached >= 4900 && r.tokens == expected(p2, 6));
}

void idle_chat_leaves_to_ram() {
  Dir d;
  Setup s;
  Server a(d.path, s);
  std::vector<std::vector<int32_t>> next;
  for (uint32_t i = 0; i < 9; ++i) {  // more chats than slots
    const auto p = text(100 + i, 3000 + 64 * static_cast<int>(i));
    next.push_back(next_turn(p, a.ask("s" + std::to_string(i), p, 6).tokens, 200 + i));
  }
  const auto r = a.ask("s0", next[0], 12);
  CHECK(r.tokens == expected(next[0], 12));
  CHECK(r.source == core::CacheSource::ram && r.cached >= 2880);
}

void preempted_stream_comes_back() {
  Dir d;
  Setup s;
  s.slots = 2, s.cap = 8192, s.pool = 10240;
  auto cfg = Server::config(d.path, s);
  cfg.kv_admit_full_speed = false;  // the old rule admits both
  FakeModel m(s.slots, s.cap, s.pool, s.pool, false);
  Sink sink;
  core::BatchEngine e(m, cfg);
  e.start(&sink);
  const auto p1 = text(11, 4500), p2 = text(12, 4700);
  core::SamplingParams sp;
  sp.temperature = 0, sp.max_tokens = 900;
  sp.prefix_mark = 4400;
  e.submit(1, p1, sp);
  e.submit(2, p2, sp);
  const auto r1 = sink.wait(1), r2 = sink.wait(2);
  CHECK(r1.tokens == expected(p1, 900));
  CHECK(r2.tokens == expected(p2, 900));
  CHECK(e.stats().preemptions > 0);
  CHECK(e.stats().kv_store.loads_ram + e.stats().kv_store.loads_disk > 0);
  CHECK(m.prefilled < static_cast<int64_t>(p1.size() + p2.size()) + 3000);  // not the whole prompt again
  e.stop();
}

void admission_keeps_full_speed() {
  Dir d;
  Setup s;
  s.full = 12000;
  Server a(d.path, s);
  std::vector<uint64_t> ids;
  std::vector<std::vector<int32_t>> p;
  for (uint32_t i = 0; i < 4; ++i) p.push_back(text(30 + i, 5000)), ids.push_back(a.send("", p.back(), 60));
  for (size_t i = 0; i < ids.size(); ++i) CHECK(a.sink.wait(ids[i]).tokens == expected(p[i], 60));
  CHECK(a.model.most_running == 2);  // 2 x 5,060 fit below 12,000
  CHECK(a.engine.stats().kv_full_speed_tokens == 12000);
  const auto big = text(40, 14000);  // larger than the limit: alone it runs
  CHECK(a.ask("", big, 4).tokens == expected(big, 4));
}

void deleted_session_is_gone() {
  Dir d;
  Setup s;
  Server a(d.path, s);
  const auto p = text(50, 4000);
  const auto p2 = next_turn(p, a.ask("x", p, 8).tokens, 51);
  CHECK(a.engine.delete_session("x"));
  CHECK(!a.engine.delete_session("never"));
  const auto r = a.ask("x", p2, 8);
  CHECK(r.cached == 0 && r.tokens == expected(p2, 8));
  // deleted while it runs: no file stays
  a.model.step_time = std::chrono::milliseconds(2);
  const uint64_t id = a.send("y", text(52, 5000), 60);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  a.engine.delete_session("x");
  a.engine.delete_session("y");
  a.sink.wait(id);
  a.engine.stop();
  for (const auto &f : fs::recursive_directory_iterator(d.path)) CHECK(f.path().extension() != ".kv");
}

void bad_file_costs_time_only() {
  Dir d;
  Setup s;
  const auto p = text(60, 6000);
  std::vector<int32_t> p2;
  {
    Server a(d.path, s);
    p2 = next_turn(p, a.ask("x", p, 8).tokens, 61);
  }
  int n = 0;
  for (const auto &f : fs::recursive_directory_iterator(d.path))
    if (f.path().extension() == ".kv" && ++n % 3 == 0) {
      std::fstream io(f.path(), std::ios::in | std::ios::out | std::ios::binary);
      io.seekp(6000);
      io.put('x').put('y').put('z');
    }
  CHECK(n > 5);
  Server b(d.path, s);
  CHECK(b.ask("x", p2, 8).tokens == expected(p2, 8));
  CHECK(b.engine.stats().kv_store.bad_files > 0);
}

// Many chats over few slots with cancels at any moment, slow copies and restarts: every reply that ends is right.
void stress(bool share, uint32_t seed) {
  Dir d;
  Setup s;
  s.slots = 3, s.pool = 24576, s.cap = 8192, s.share = share, s.ram_gib = 0.0005;
  std::mt19937 rng(seed);
  std::vector<std::vector<int32_t>> chat;
  for (uint32_t i = 0; i < 8; ++i) {
    auto p = text(1000 * (seed + 1), 1500);  // a common system prompt
    const auto own = text(1000 * (seed + 1) + i + 1, 500 + static_cast<int>(rng() % 3000));
    p.insert(p.end(), own.begin(), own.end());
    chat.push_back(p);
  }
  uint64_t hits = 0;
  for (int restart = 0; restart < 4; ++restart) {
    Server a(d.path, s);
    a.model.copy_time = std::chrono::microseconds(rng() % 400);
    for (int round = 0; round < 6; ++round) {
      std::vector<std::pair<size_t, uint64_t>> sent;
      for (size_t i = 0; i < chat.size(); ++i)
        if (rng() % 3) sent.push_back({i, a.send("c" + std::to_string(i), chat[i], 10)});
      std::vector<uint64_t> cancelled;
      for (const auto &[i, id] : sent)
        if (rng() % 5 == 0) {
          std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
          a.engine.cancel(id);
          cancelled.push_back(id);
        }
      if (rng() % 6 == 0) a.engine.delete_session("c" + std::to_string(rng() % chat.size()));
      for (const auto &[i, id] : sent) {
        const auto r = a.sink.wait(id);
        const auto want = expected(chat[i], 10);
        CHECK(r.tokens.size() <= want.size() && std::equal(r.tokens.begin(), r.tokens.end(), want.begin()));
        if (r.finish == core::Finish::cancelled) continue;
        CHECK(r.finish == core::Finish::length && r.tokens.size() == want.size());
        hits += r.source == core::CacheSource::ram || r.source == core::CacheSource::disk;
        if (chat[i].size() < 7000) chat[i] = next_turn(chat[i], r.tokens, rng());
      }
    }
  }
  CHECK(hits > 20);
}

}  // namespace

int main() {
  restart_continues(false);
  restart_continues(true);
  agent_class();
  another_cut_of_the_prompt();
  images_after_restart();
  image_input_off_and_on();
  shared_blocks_deleted_meanwhile();
  idle_chat_leaves_to_ram();
  preempted_stream_comes_back();
  admission_keeps_full_speed();
  deleted_session_is_gone();
  bad_file_costs_time_only();
  for (uint32_t seed = 0; seed < 4; ++seed) stress(seed % 2 != 0, seed);
  std::printf(failures ? "%d FAILED\n" : "kv-store-engine-host: all passed\n", failures);
  return failures ? 1 : 0;
}
