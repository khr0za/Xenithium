// The KV store (core/kv_store.hpp) alone, with small payloads: keys, restarts, shared and changed starts, the time and
// disk limits, damaged files, a killed writer, settle and cancel, two servers on one folder. A payload's bytes come from
// its key, so a wrong or mixed file cannot pass.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "xenithium/core/kv_store.hpp"

using namespace xenithium::core;
namespace fs = std::filesystem;

namespace {
int failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

constexpr size_t kBlock = 300000, kState = 1500000;  // no multiple of the checksum's 1 MiB
constexpr int64_t kDay = 24 * 3600 * 1000ll;
using Tokens = std::vector<int32_t>;

int64_t real_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

std::string folder() {
  static int n = 0;
  const std::string d = fs::temp_directory_path() / ("xen-kv-store-" + std::to_string(::getpid()) + "-" + std::to_string(n++));
  fs::remove_all(d);
  return d;
}
KvStoreConfig config(const std::string &dir, std::atomic<int64_t> *clock = nullptr) {
  KvStoreConfig c;
  c.dir = dir;
  c.layout = "test layout";
  c.model = "m";
  c.disk_free = [] { return int64_t{1} << 50; };
  if (clock) c.now_ms = [clock] { return clock->load(); };
  return c;
}
Tokens text(int seed, int64_t n) {
  Tokens t(static_cast<size_t>(n));
  uint32_t x = static_cast<uint32_t>(seed) * 2654435761u + 1;
  for (int32_t &v : t) x = x * 1664525u + 1013904223u, v = static_cast<int32_t>(x >> 16);
  return t;
}
char byte_of(const KvKey &k, size_t i) { return static_cast<char>(k[i % 16] + i / 16 * 7); }

// What the engine does after an answer: the blocks, the record, the states that the store asks for.
void answer(KvStore &s, const std::string &session, const Tokens &t, const std::vector<int64_t> &at, bool strict = false, int tier = 0) {
  KvChain c;
  c.extend(t, static_cast<int64_t>(t.size()));
  auto next = [&](int64_t p) { return strict ? t[static_cast<size_t>(p)] : -1; };
  auto put = [&](const KvKey &k, size_t bytes) {
    s.save(0, k, bytes, [k, bytes](char *to) { for (size_t i = 0; i < bytes; ++i) to[i] = byte_of(k, i); });
  };
  for (int64_t e = kKvBlockTokens; e <= at.back(); e += kKvBlockTokens)
    if (const KvKey k = kv_block_key(c, e, tier, next(e)); !s.has(k)) put(k, kBlock);
  KvStore::Commit m;
  m.session = session;
  m.tokens = static_cast<int64_t>(t.size());
  m.tier = tier;
  m.next_matters = strict;
  for (const int64_t p : at) {
    m.states.push_back({.pos = p, .tier = tier, .min_prompt = p + 1, .mark = true, .key = kv_state_key(c, p, tier, next(p))});
  }
  for (const size_t i : s.commit(c, t, m)) put(m.states[i].key, kState);
}
std::optional<KvHit> look(const KvStore &s, const Tokens &t, bool strict = false, int tier = 0) {
  KvChain c;
  c.extend(t, static_cast<int64_t>(t.size()));
  return s.find(c, t, tier, strict, [&](const KvState &x) { return x.pos < static_cast<int64_t>(t.size()); });
}
int64_t found(const KvStore &s, const Tokens &t, bool strict = false, int tier = 0) {
  const auto h = look(s, t, strict, tier);
  return h ? h->state.pos : 0;
}

// Loads a hit and checks every byte.
struct Loaded {
  KvLoad::State state;
  CacheSource source;
  bool same;
};
Loaded bring(KvStore &s, const KvHit &h) {
  std::mutex mu;
  std::condition_variable cv;
  int done = 0;
  std::atomic<size_t> good{0};
  auto check = [&](const KvKey &k, size_t bytes) {
    return [&, k, bytes](const char *from) {
      size_t i = 0;
      while (i < bytes && from[i] == byte_of(k, i)) ++i;
      good += i == bytes;
    };
  };
  std::vector<KvStore::Place> place;
  for (const KvKey &k : h.blocks) place.push_back(check(k, kBlock));
  const auto l = s.load(h, kBlock, kState, std::move(place), check(h.state.key, kState), [&] {
    const std::lock_guard<std::mutex> lk(mu);
    ++done;
    cv.notify_all();
  });
  std::unique_lock<std::mutex> lk(mu);
  cv.wait(lk, [&] { return done > 0; });
  return {l->state(), l->source(), good == h.blocks.size() + 1};
}
bool comes_back(KvStore &s, const Tokens &t, int64_t pos, CacheSource from, bool strict = false) {
  const auto h = look(s, t, strict);
  if (!h || h->state.pos != pos) return false;
  const Loaded l = bring(s, *h);
  return l.state == KvLoad::State::ok && l.same && l.source == from;
}

std::vector<fs::path> files(const std::string &dir, const std::string &ext) {
  std::vector<fs::path> v;
  for (const auto &e : fs::recursive_directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() == ext) v.push_back(e.path());
  std::sort(v.begin(), v.end());
  return v;
}
Tokens cut(Tokens t, int64_t n) {
  t.resize(static_cast<size_t>(n));
  return t;
}

void keys() {
  const Tokens a = text(1, 5000);
  Tokens b = a;
  b[3000]++;
  KvChain ca, cb, steps;
  ca.extend(a, 5000);
  cb.extend(b, 5000);
  for (int64_t e : {10, 64, 700, 5000}) steps.extend(a, e);
  expect(ca.tokens() == 4992 && steps.link == ca.link, "a chain extended in steps equals one made at once");
  expect(kv_block_key(ca, 2048, 0, -1) == kv_block_key(cb, 2048, 0, -1) && kv_block_key(ca, 3072, 0, -1) != kv_block_key(cb, 3072, 0, -1),
         "equal starts share block keys, a changed token changes the keys after it");
  expect(kv_block_key(ca, 1024, 0, 5) != kv_block_key(ca, 1024, 0, 6) && kv_block_key(ca, 1024, 0, 5) != kv_block_key(ca, 1024, 1, 5) &&
             kv_block_key(ca, 1024, 0, 5) != kv_state_key(ca, 1024, 0, 5),
         "the next token, the tier and the kind are in the key");
}

void restart_and_changed_chats() {
  const std::string d = folder();
  const Tokens t = text(2, 6000);
  {
    KvStore s(config(d));
    answer(s, "chat", t, {2112, 4096, 5952});
    s.settle(-1);
    expect(comes_back(s, t, 5952, CacheSource::ram), "a chat comes back from RAM");
  }
  KvStore s(config(d));
  expect(s.stats().chats == 1 && s.sessions().at(0).id == "chat" && s.sessions()[0].level == CacheSource::disk && s.sessions()[0].tokens == 6000, "the list after a restart");
  const auto h = look(s, t);
  expect(h && h->state.min_prompt == 5953 && h->state.mark, "the state's record");
  expect(comes_back(s, t, 5952, CacheSource::disk), "after a restart a chat comes back from disk");
  expect(comes_back(s, t, 5952, CacheSource::ram), "what came from disk stays in RAM");
  Tokens edited = t;
  edited[5000]++;
  expect(found(s, edited) == 4096 && found(s, cut(t, 3000)) == 2112 && found(s, cut(t, 2000)) == 0, "a changed and a shortened chat use the longest equal part");
  expect(found(s, t, false, 1) == 0 && found(s, t, true) == 0, "another tier or key rule finds nothing");
  KvStoreConfig other = config(d);
  other.layout = "another layout";
  expect(found(KvStore(other), t) == 0, "another layout finds nothing");
  bool modes = true;
  for (const auto &e : fs::recursive_directory_iterator(d))
    if (e.path().filename() != ".lock") modes &= (fs::status(e.path()).permissions() & fs::perms::all) == (e.is_directory() ? fs::perms::owner_all : fs::perms(0600));
  expect(modes, "folders have mode 700, files 600");
  fs::remove_all(d);
}

void strict_keys() {
  const std::string d = folder();
  const Tokens t = text(3, 3000);
  KvStore s(config(d));
  answer(s, "", t, {2048}, true);
  expect(s.flush(10) && comes_back(s, t, 2048, CacheSource::ram, true), "strict keys: the same next token finds the state");
  Tokens b = t;
  b[2048]++;
  expect(found(s, b, true) == 0 && found(s, cut(t, 2048), true) == 0, "strict keys: another or no next token does not");
  fs::remove_all(d);
}

void shared_start_and_delete() {
  const std::string d = folder();
  const Tokens a = text(4, 5000);
  Tokens b = a;
  for (size_t i = 3000; i < b.size(); ++i) b[i] += 1;
  KvStore s(config(d));
  answer(s, "a", a, {4992});
  answer(s, "b", b, {4992});
  s.flush(10);
  expect(files(d, ".kv").size() == 2 + 2 * 2 + 2, "two chats store their common blocks one time");
  expect(s.erase_session("a") && !s.erase_session("a") && s.flush(10), "a session is deleted once");
  expect(found(s, a) == 0 && comes_back(s, b, 4992, CacheSource::ram) && files(d, ".kv").size() == 5 && files(d, ".json").size() == 2, "the other chat keeps the common blocks");
  answer(s, "c", a, {4992});
  s.erase_session("c");
  s.flush(10);
  expect(found(s, a) == 0 && files(d, ".kv").size() == 5 && found(KvStore(config(d)), a) == 0, "a session deleted during its writes does not come back");
  fs::remove_all(d);
}

void chat_grows() {
  const std::string d = folder();
  std::atomic<int64_t> now = real_ms();
  const Tokens t = text(5, 20000);
  KvStore s(config(d, &now));
  for (int64_t n = 2000; n <= 20000; n += 2000) {
    answer(s, "g", cut(t, n), {n / 64 * 64 - 64});
    s.flush(10);
  }
  expect(s.stats().chats == 1 && s.sessions()[0].branches == 1 && found(s, t) == 19904, "a chat that continues stays one chat");
  expect(files(d, ".kv").size() == 19 + 4, "it keeps four states, the files of the others are deleted");
  for (int i = 0; i < 6; ++i) now += 1000, answer(s, "g", text(50 + i, 3000), {2944});
  s.flush(10);
  expect(s.sessions()[0].branches == kKvSessionChats && found(s, t) == 0 && found(s, text(55, 3000)) == 2944, "one session keeps its last four branches");
  fs::remove_all(d);
}

void limits() {
  const std::string d = folder();
  std::atomic<int64_t> now = real_ms();
  {
    KvStore s(config(d, &now));
    answer(s, "old", text(6, 3000), {2944});
    answer(s, "used", text(7, 3000), {2944});
    now += 10 * kDay;
    answer(s, "used", text(7, 3000), {2944});
    s.flush(10);
    now += 4 * kDay - 1;
    s.sweep();
    expect(s.stats().chats == 2, "a chat stays 14 days");
    now += 1;
    s.sweep();
    s.flush(10);
    expect(s.stats().chats == 1 && s.stats().chats_expired == 1 && found(s, text(7, 3000)) == 2944 && files(d, ".kv").size() == 3, "then it goes; a new message starts its days again");
    expect(s.sessions()[0].expires_at_ms - now == 10 * kDay, "the list has the end date");
  }
  {
    KvStoreConfig c = config(d, &now);
    c.disk_gib = 10e6 / 1073741824.0;  // a chat of 3,000 tokens has 2.1 MB
    c.ram_gib = 0;
    KvStore s(c);
    for (int i = 0; i < 6; ++i) now += 1000, answer(s, "s" + std::to_string(i), text(20 + i, 3000), {2944}), s.flush(10);
    s.sweep();
    s.flush(10);
    expect(s.stats().chats == 4 && s.stats().chats_dropped >= 1 && found(s, text(7, 3000)) == 0 && found(s, text(21, 3000)) == 0 && found(s, text(22, 3000)) == 2944,
           "past the disk limit the chats used least recently go");
    uint64_t sum = 0;
    for (const auto &f : files(d, ".kv")) sum += fs::file_size(f);
    expect(sum == s.stats().disk_bytes && sum < 10000000, "the disk size is right");
    expect(s.stats().ram_bytes == 0 && comes_back(s, text(25, 3000), 2944, CacheSource::disk), "RAM limit 0: every chat comes from disk");
  }
  {
    KvStoreConfig c = config(d, &now);
    c.layout = "a model with other days";
    c.days = 0.001;
    now += 3600 * 1000;
    KvStore(c).sweep();
    expect(KvStore(config(d, &now)).stats().chats == 4, "each layout's chats have their own days");
  }
  {
    KvStoreConfig c = config(d, &now);
    c.disk_free = [] { return int64_t{1} << 30; };
    KvStore s(c);
    s.sweep();
    expect(s.stats().chats == 0, "a disk that is almost full: the store gives its space back");
  }
  fs::remove_all(d);
}

void bad_files() {
  const std::string d = folder();
  const Tokens t = text(8, 6000);
  {
    KvStore s(config(d));
    answer(s, "x", t, {2112, 4096, 5952});
  }
  KvChain c;
  c.extend(t, 6000);
  auto path = [&](const KvKey &k) {
    static const char *digit = "0123456789abcdef";
    std::string name;
    for (const uint8_t b : k) name += digit[b >> 4], name += digit[b & 15];
    for (const auto &f : files(d, ".kv"))
      if (f.stem() == name) return f;
    return fs::path();
  };
  const fs::path state = path(kv_state_key(c, 5952, 0, -1)), block = path(kv_block_key(c, 4096, 0, -1)), first = path(kv_block_key(c, 1024, 0, -1));
  std::FILE *f = std::fopen(state.c_str(), "r+");
  std::fseek(f, 1200000, SEEK_SET);
  const int was = std::fgetc(f);
  std::fseek(f, 1200000, SEEK_SET);
  std::fputc(was ^ 4, f);
  std::fclose(f);
  {
    KvStore s(config(d));
    const auto h = look(s, t);
    expect(h && h->state.pos == 5952 && bring(s, *h).state == KvLoad::State::failed && s.stats().bad_files == 1, "a flipped bit fails the load");
    s.flush(10);
    expect(!fs::exists(state) && found(s, t) == 4096, "the bad file is deleted, the next hit is shorter");
  }
  {
    KvStore s(config(d));
    fs::resize_file(block, 200000);
    const auto h = look(s, t);
    expect(h && bring(s, *h).state == KvLoad::State::failed && s.stats().bad_files == 1 && found(s, t) == 2112, "a truncated file too");
  }
  KvStore s(config(d));
  fs::remove(first);
  const auto h = look(s, t);  // (none when the first sweep saw it already)
  expect((!h || bring(s, *h).state == KvLoad::State::failed) && s.stats().bad_files == 0 && found(s, t) == 0, "a file that vanished is a miss");
  answer(s, "x", t, {2112, 4096, 5952});
  expect(s.flush(10) && found(KvStore(config(d)), t) == 5952, "the next answer writes the lost files again");
  fs::remove_all(d);
}

void killed_writer() {
  const std::string d = folder();
  size_t whole = 0, lost = 0;
  bool ok = true;
  for (int round = 0; round < 8; ++round) {
    const pid_t p = ::fork();
    if (p == 0) {
      KvStore s(config(d));
      for (int i = 0;; ++i) {
        if (i % 4 == 3) s.flush(10);  // an answer takes longer than its writes
        answer(s, "k" + std::to_string(i % 50), text(1000 * (round + 1) + i % 50, 3000 + i / 50 * 1024), {(2944 + i / 50 * 1024) / 64 * 64});
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(60 + 23 * round));
    ::kill(p, SIGKILL);
    ::waitpid(p, nullptr, 0);
    KvStore s(config(d));
    for (int i = 0; i < 50; ++i) {
      const auto h = look(s, text(1000 * (round + 1) + i, 9000));
      if (!h) {
        ++lost;
        continue;
      }
      ++whole;
      const Loaded l = bring(s, *h);
      ok &= l.state == KvLoad::State::ok && l.same;
    }
    ok &= s.stats().bad_files == 0;
  }
  std::printf("killed writer: %zu chats whole, %zu not there\n", whole, lost);
  expect(ok && whole > 0, "after a kill each chat is complete or absent");
  // what the kills left is deleted when it is an hour old: temporary files and files that no record names
  size_t named = 0;
  {
    KvStore s(config(d));
    for (const auto &c : s.sessions()) named += c.bytes;
  }
  for (const auto &e : fs::recursive_directory_iterator(d))
    if (e.is_regular_file()) fs::last_write_time(e.path(), fs::file_time_type::clock::now() - std::chrono::hours(2));
  KvStore s(config(d));
  s.sweep();
  s.flush(10);
  size_t tmp = 0, left = 0;
  for (const auto &e : fs::recursive_directory_iterator(d)) tmp += e.path().filename().string().starts_with(".tmp-");
  for (const auto &f : files(d, ".kv")) left += fs::file_size(f);
  expect(tmp == 0 && left == named && named > 0, "the next sweep deletes what the kills left, an hour later");
  fs::remove_all(d);
}

void settle_and_cancel() {
  const std::string d = folder();
  KvStore s(config(d));
  std::atomic<int> ended{0};
  KvKey k{};
  for (int i = 0; i < 6; ++i) {
    k[0] = static_cast<uint8_t>(i + 1);
    s.save(i % 2, k, 1000, [&](char *) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); ++ended; });
  }
  s.settle(1);
  const int after_one = ended;
  s.settle(-1);
  expect(after_one >= 3 && ended == 6, "settle waits for its owner's copies, -1 for all");
  k[0] = 99;
  s.save(0, k, 1000, [](char *) { throw std::runtime_error("no card"); });
  s.settle(0);
  expect(!s.has(k) && s.stats().write_errors == 1, "a copy that fails is forgotten");

  const Tokens t = text(9, 9000);
  answer(s, "c", t, {8960});
  s.flush(10);
  const auto h = look(s, t);
  std::atomic<int> running{0}, placed{0}, done{0};
  auto slow = [&](const char *) { ++running; std::this_thread::sleep_for(std::chrono::milliseconds(80)); --running; ++placed; };
  auto l = s.load(*h, kBlock, kState, std::vector<KvStore::Place>(h->blocks.size(), slow), slow, [&] { ++done; });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  l->cancel();
  const int at_cancel = placed;
  expect(running == 0 && l->state() == KvLoad::State::failed, "cancel returns when no copy to the cards runs");
  for (int i = 0; i < 200 && done == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  expect(done == 1 && placed == at_cancel && at_cancel < 9, "none starts after it, done comes once");
  expect(comes_back(s, t, 8960, CacheSource::ram), "a cancelled load forgets nothing");
  fs::remove_all(d);
}

void two_servers() {
  const std::string d = folder();
  const Tokens t = text(10, 9000);
  KvStore a(config(d)), b(config(d));
  answer(a, "two", cut(t, 4000), {3968});
  a.flush(10);
  b.refresh();
  expect(comes_back(b, t, 3968, CacheSource::disk), "a server finds the chat that another one wrote");
  answer(b, "two", t, {8960});
  b.flush(10);
  a.refresh();
  expect(comes_back(a, t, 8960, CacheSource::disk) && a.stats().chats == 1, "and the other way round, as one chat");
  a.erase_session("two");
  a.flush(10);
  b.refresh();
  expect(b.sessions().empty() && found(b, t) == 0 && files(d, ".kv").empty(), "a deleted chat is gone for both");
  // a deletion by another server: this one writes the files again, also under the same record
  answer(a, "two", t, {8960});
  a.flush(10);
  b.refresh();
  for (const auto &f : files(d, ".kv")) fs::remove(f);
  b.sweep();
  expect(found(b, t) == 0, "a sweep forgets files that another server deleted");
  answer(b, "two", t, {8960});
  expect(b.flush(10) && found(KvStore(config(d)), t) == 8960, "and the next answer writes them again");
  a.erase_session("two");
  b.erase_session("two");
  a.flush(10), b.flush(10);
  std::vector<std::thread> many;
  for (int i = 0; i < 8; ++i)
    many.emplace_back([&, i] {
      KvStore &s = i % 2 ? a : b;
      for (int k = 0; k < 12; ++k) {
        const Tokens x = text(100 + (i + k) % 5, 3000 + k * 1000);
        answer(s, "m" + std::to_string((i + k) % 5), x, {2944 + k * 1000 / 64 * 64});
        s.refresh();
        if (const auto h = look(s, x)) bring(s, *h);
        if (k % 5 == 4) s.sweep(), s.erase_session("m" + std::to_string(k % 5));
        s.sessions();
      }
    });
  for (auto &m : many) m.join();
  bool ok = a.flush(20) && b.flush(20) && a.stats().bad_files + b.stats().bad_files + a.stats().write_errors + b.stats().write_errors == 0;
  expect(ok, "eight threads on two stores: no bad file, no write error");
  fs::remove_all(d);
}
}  // namespace

int main() {
  ::umask(0);  // the modes must not come from it
  keys();
  restart_and_changed_chats();
  strict_keys();
  shared_start_and_delete();
  chat_grows();
  limits();
  bad_files();
  killed_writer();
  settle_and_cancel();
  two_servers();
  std::printf(failures ? "%d FAILED\n" : "kv-store-host: all passed\n", failures);
  return failures ? 1 : 0;
}
