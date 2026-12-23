// The KV store (core/kv_store.hpp, docs/kv-store.md): keys, files, chat records, the RAM level and the threads.
//
// One mutex (mu) guards the maps and the queues. Nobody holds it during a fill, a place or file I/O, because find() and
// commit() run on the engine's step thread. Several servers share a folder: a file appears complete by a rename, and a
// file that vanished is a miss.
#include "xenithium/core/kv_store.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <nmmintrin.h>
#endif

#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::core {

namespace fs = std::filesystem;

namespace {

constexpr size_t kChunk = size_t{1} << 20;  // of one checksum
constexpr size_t kPiece = 8 * kChunk;       // of one read or write call
constexpr size_t kHeaderBytes = 4096;
constexpr double kGiB = 1073741824.0;
constexpr uint64_t kPendingFloor = uint64_t{2} << 30;   // what may wait for the disk at least, whatever the RAM limit
constexpr uint64_t kKeepAvailable = uint64_t{4} << 30;  // host RAM that the RAM level leaves to others
constexpr int64_t kKeepFree = int64_t{50} << 30;        // disk that the store leaves to others
constexpr int64_t kHourMs = 3600 * 1000;
constexpr int kFillThreads = 2, kWriteThreads = 2, kLoadThreads = 8;
constexpr double kStopFlushS = 20;

// ---- bytes ----

std::string to_hex(const void *p, size_t n) {
  static const char *digit = "0123456789abcdef";
  std::string s;
  s.reserve(2 * n);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t b = static_cast<const uint8_t *>(p)[i];
    s += digit[b >> 4];
    s += digit[b & 15];
  }
  return s;
}
std::string to_hex(const KvKey &k) { return to_hex(k.data(), k.size()); }

bool from_hex(std::string_view s, std::string &out) {
  auto value = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
  if (s.size() % 2) return false;
  out.clear();
  for (size_t i = 0; i < s.size(); i += 2) {
    const int a = value(s[i]), b = value(s[i + 1]);
    if (a < 0 || b < 0) return false;
    out += static_cast<char>(a * 16 + b);
  }
  return true;
}
bool from_hex(std::string_view s, KvKey &k) {
  std::string b;
  if (!from_hex(s, b) || b.size() != k.size()) return false;
  std::memcpy(k.data(), b.data(), k.size());
  return true;
}

int64_t wall_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

std::string_view raw(const void *p, size_t n) { return {static_cast<const char *>(p), n}; }

#if defined(__x86_64__)
__attribute__((target("sse4.2"))) uint32_t crc32c(const char *p, size_t n) {
  uint64_t c = 0xffffffffu, w;
  for (; n >= 8; p += 8, n -= 8) std::memcpy(&w, p, 8), c = _mm_crc32_u64(c, w);
  for (; n > 0; ++p, --n) c = _mm_crc32_u8(static_cast<uint32_t>(c), static_cast<uint8_t>(*p));
  return ~static_cast<uint32_t>(c);
}
#else
uint32_t crc32c(const char *p, size_t n) {
  uint32_t c = 0xffffffffu;
  for (; n > 0; ++p, --n) {
    c ^= static_cast<uint8_t>(*p);
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (c & 1 ? 0x82f63b78u : 0);
  }
  return ~c;
}
#endif

// A payload in host RAM.
struct Buf {
  explicit Buf(size_t n) : bytes(n) {
    constexpr size_t kHuge = size_t{2} << 20;
    const size_t whole = (std::max<size_t>(n, 1) + kHuge - 1) / kHuge * kHuge;
    data = static_cast<char *>(std::aligned_alloc(kHuge, whole));
    if (!data) throw std::bad_alloc();
    ::madvise(data, whole, MADV_HUGEPAGE);
  }
  ~Buf() { std::free(data); }
  Buf(const Buf &) = delete;
  Buf &operator=(const Buf &) = delete;
  char *data = nullptr;
  size_t bytes = 0;
};
using BufP = std::shared_ptr<Buf>;

// ---- files ----

// header (4,096 bytes), payload, one CRC-32C per 1 MiB of payload
struct Header {
  char magic[8] = {'X', 'E', 'N', 'K', 'V', 'S', 'T', 0};
  uint32_t version = kKvStoreVersion, chunk = kChunk;
  uint64_t bytes = 0;
  KvKey key{};
  uint32_t table_crc = 0, crc = 0;  // crc: of the fields before it
};
size_t chunks_of(size_t bytes) { return (bytes + kChunk - 1) / kChunk; }
size_t file_bytes(size_t bytes) { return kHeaderBytes + bytes + 4 * chunks_of(bytes); }
size_t payload_bytes(size_t file) {  // 0: no size a file of ours has
  if (file <= kHeaderBytes) return 0;
  const size_t rest = file - kHeaderBytes, n = (rest + kChunk + 3) / (kChunk + 4);
  return rest > 4 * n && file_bytes(rest - 4 * n) == file ? rest - 4 * n : 0;
}

bool write_all(int fd, const char *p, size_t n, off_t at) {
  while (n > 0) {
    const ssize_t k = ::pwrite(fd, p, std::min(n, kPiece), at);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    p += k, at += k, n -= static_cast<size_t>(k);
  }
  return true;
}
bool read_all(int fd, char *p, size_t n, off_t at) {
  while (n > 0) {
    const ssize_t k = ::pread(fd, p, std::min(n, kPiece), at);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    p += k, at += k, n -= static_cast<size_t>(k);
  }
  return true;
}

// A new folder (with its parents) has mode 700 whatever the umask says; one that exists keeps its mode.
bool make_dir(const std::string &path) {
  if (::mkdir(path.c_str(), 0700) == 0) return ::chmod(path.c_str(), 0700) == 0;
  if (errno == ENOENT) {
    const std::string up = fs::path(path).parent_path();
    return !up.empty() && up != path && make_dir(up) && make_dir(path);
  }
  std::error_code ec;
  return errno == EEXIST && fs::is_directory(path, ec);
}

// Writes a file under a temporary name and renames it: complete or absent after a crash. 0 or the errno.
int put_file(const std::string &dir, const std::string &name, const std::function<bool(int fd)> &body) {
  static std::atomic<uint64_t> serial{0};
  const std::string tmp = dir + "/.tmp-" + std::to_string(::getpid()) + "-" + std::to_string(serial++);
  int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0 && errno == ENOENT && make_dir(dir))  // another server removed the empty folder
    fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) return errno;
  errno = 0;
  bool ok = ::fchmod(fd, 0600) == 0 && body(fd) && ::fdatasync(fd) == 0;
  int err = ok ? 0 : errno ? errno : EIO;
  if (::close(fd) != 0 && ok) ok = false, err = errno;
  if (ok && ::rename(tmp.c_str(), (dir + "/" + name).c_str()) != 0) ok = false, err = errno;
  if (!ok) ::unlink(tmp.c_str());
  return err;
}

int put_text(const std::string &dir, const std::string &name, const std::string &text) {
  return put_file(dir, name, [&](int fd) { return write_all(fd, text.data(), text.size(), 0); });
}

int put_payload(const std::string &dir, const std::string &name, const KvKey &key, const Buf &b) {
  return put_file(dir, name, [&](int fd) {
    std::vector<uint32_t> table;
    for (size_t at = 0; at < b.bytes; at += kPiece) {
      const size_t n = std::min(kPiece, b.bytes - at);
      for (size_t c = 0; c < n; c += kChunk) table.push_back(crc32c(b.data + at + c, std::min(kChunk, n - c)));
      if (!write_all(fd, b.data + at, n, static_cast<off_t>(kHeaderBytes + at))) return false;
    }
    Header h;
    h.bytes = b.bytes;
    h.key = key;
    h.table_crc = crc32c(reinterpret_cast<const char *>(table.data()), 4 * table.size());
    h.crc = crc32c(reinterpret_cast<const char *>(&h), offsetof(Header, crc));
    std::vector<char> head(kHeaderBytes, 0);
    std::memcpy(head.data(), &h, sizeof h);
    return write_all(fd, reinterpret_cast<const char *>(table.data()), 4 * table.size(), static_cast<off_t>(kHeaderBytes + b.bytes)) &&
           write_all(fd, head.data(), head.size(), 0);
  });
}

enum class Got { ok, absent, bad, stopped };
Got get_payload(const std::string &path, const KvKey &key, Buf &b, const std::atomic<bool> &stop) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return Got::absent;
  const bool ok = [&] {
    struct stat st{};
    Header h;
    if (::fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != file_bytes(b.bytes) || !read_all(fd, reinterpret_cast<char *>(&h), sizeof h, 0)) return false;
    const Header want;
    if (h.crc != crc32c(reinterpret_cast<const char *>(&h), offsetof(Header, crc)) || std::memcmp(h.magic, want.magic, sizeof h.magic) != 0 ||
        h.version != want.version || h.chunk != want.chunk || h.bytes != b.bytes || h.key != key)
      return false;
    std::vector<uint32_t> table(chunks_of(b.bytes));
    if (!read_all(fd, reinterpret_cast<char *>(table.data()), 4 * table.size(), static_cast<off_t>(kHeaderBytes + b.bytes)) ||
        h.table_crc != crc32c(reinterpret_cast<const char *>(table.data()), 4 * table.size()))
      return false;
    for (size_t at = 0; at < b.bytes && !stop; at += kPiece) {
      const size_t n = std::min(kPiece, b.bytes - at);
      if (!read_all(fd, b.data + at, n, static_cast<off_t>(kHeaderBytes + at))) return false;
      for (size_t c = 0; c < n; c += kChunk)
        if (table[(at + c) / kChunk] != crc32c(b.data + at + c, std::min(kChunk, n - c))) return false;
    }
    return true;
  }();
  ::close(fd);
  return !ok ? Got::bad : stop ? Got::stopped : Got::ok;
}

struct Stamp {  // tells a rewritten file from the one that was read
  int64_t mtime_ns = -1;
  uint64_t inode = 0, bytes = 0;
  bool operator==(const Stamp &) const = default;
};
std::optional<Stamp> stamp_of(const std::string &path) {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) return std::nullopt;
  return Stamp{st.st_mtim.tv_sec * int64_t{1000000000} + st.st_mtim.tv_nsec, st.st_ino, static_cast<uint64_t>(st.st_size)};
}

// The files of a folder, by name; those with a temporary name have `tmp`.
struct Listed {
  std::string name;
  Stamp stamp;
  bool tmp = false;
};
std::vector<Listed> list_files(const std::string &dir) {
  std::vector<Listed> v;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    const std::string name = it->path().filename();
    if (const auto s = stamp_of(it->path())) v.push_back({name, *s, name.starts_with(".tmp-")});
  }
  return v;
}

// "<32 hex digits>.kv"
bool key_of_file(const std::string &name, KvKey &k) { return name.size() == 35 && name.ends_with(".kv") && from_hex(std::string_view(name).substr(0, 32), k); }

// ---- chat records ----

struct ChatState : KvState {
  KvKey link{};  // the chain at pos
};

struct Chat {
  std::string session, model;
  bool agent = false;  // KvStore::Commit::agent
  int64_t tokens = 0, last_used_ms = 0;
  std::vector<ChatState> states;  // ascending
  std::vector<KvKey> blocks;      // up to the newest state
  // in memory only
  bool on_disk = false, dirty = false, writing = false;
  Stamp stamp;
  std::vector<KvKey> awaits;   // states whose save() did not come yet: the record waits for it
  std::vector<KvKey> release;  // what the record on disk names and the next one does not

  std::vector<KvKey> names() const {
    std::vector<KvKey> v = blocks;
    for (const ChatState &s : states) v.push_back(s.key);
    return v;
  }
};

std::string chat_json(const Chat &c) {
  using json::Value;
  Value o = Value::object(), states = Value::array(), blocks = Value::array();
  o.set("version", Value::integer(kKvStoreVersion));
  o.set("session", Value::string(c.session));
  o.set("model", Value::string(c.model));
  if (c.agent) o.set("class", Value::string("agent"));  // absent: a chat, as in the records of the engines before it
  o.set("tokens", Value::integer(c.tokens));
  o.set("last_used_ms", Value::integer(c.last_used_ms));
  for (const ChatState &s : c.states) {
    Value v = Value::object();
    v.set("pos", Value::integer(s.pos));
    v.set("tier", Value::integer(s.tier));
    v.set("min_prompt", Value::integer(s.min_prompt));
    v.set("mark", Value::boolean(s.mark));
    v.set("key", Value::string(to_hex(s.key)));
    v.set("link", Value::string(to_hex(s.link)));
    states.push(std::move(v));
  }
  for (const KvKey &k : c.blocks) blocks.push(Value::string(to_hex(k)));
  o.set("states", std::move(states));
  o.set("blocks", std::move(blocks));
  return json::dump(o);
}

// `read`: false when the file could not be read (gone, no more descriptors): its content is not known to be bad.
std::optional<Chat> chat_of(const std::string &path, bool &read) {
  std::string text;
  read = false;
  if (std::FILE *f = std::fopen(path.c_str(), "re")) {
    char b[65536];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) text.append(b, n);
    read = !std::ferror(f);
    std::fclose(f);
  }
  if (!read) return std::nullopt;
  json::Value o;
  if (!json::parse(text, o) || !o.is_object()) return std::nullopt;
  bool ok = true;
  auto num = [&](const json::Value &v, const char *k) {
    const json::Value *x = v.get(k);
    ok &= x && x->is_int();
    return ok ? static_cast<int64_t>(x->num) : 0;
  };
  auto str = [&](const json::Value &v, const char *k) {
    const std::string *x = v.get_string(k);
    ok &= x != nullptr;
    return ok ? *x : std::string();
  };
  Chat c;
  ok &= num(o, "version") == kKvStoreVersion;
  c.session = str(o, "session");
  c.model = str(o, "model");
  const std::string *cls = o.get_string("class");
  c.agent = cls && *cls == "agent";
  c.tokens = num(o, "tokens");
  c.last_used_ms = num(o, "last_used_ms");
  const json::Value *states = o.get_array("states"), *blocks = o.get_array("blocks");
  if (!ok || !states || !blocks || states->arr.empty()) return std::nullopt;
  for (const json::Value &v : states->arr) {
    ChatState s;
    s.pos = num(v, "pos");
    s.tier = static_cast<int>(num(v, "tier"));
    s.min_prompt = num(v, "min_prompt");
    const json::Value *mark = v.get("mark");
    s.mark = mark && mark->b;
    ok = ok && from_hex(str(v, "key"), s.key) && from_hex(str(v, "link"), s.link) && s.pos > 0 && s.pos % kKvPageTokens == 0 &&
         (c.states.empty() || c.states.back().pos < s.pos);
    if (!ok) return std::nullopt;
    c.states.push_back(std::move(s));
  }
  for (const json::Value &v : blocks->arr) {
    KvKey k;
    if (!v.is_string() || !from_hex(v.str, k)) return std::nullopt;
    c.blocks.push_back(k);
  }
  if (static_cast<int64_t>(c.blocks.size()) != c.states.back().pos / kKvBlockTokens) return std::nullopt;
  c.on_disk = true;
  return c;
}

// Thins the states to kKvChatStates by the rule of BatchEngine::pc_victim: never the newest, never the newest two marks;
// of the rest the one that leaves the smallest gap relative to its distance from the newest.
void thin(std::vector<ChatState> &v) {
  while (v.size() > static_cast<size_t>(kKvChatStates)) {
    const size_t n = v.size();
    std::vector<bool> keep(n, false);
    keep[n - 1] = true;
    for (size_t i = n, marks = 0; i-- > 0 && marks < 2;)
      if (v[i].mark) keep[i] = true, ++marks;
    size_t best = 0;
    double cost = std::numeric_limits<double>::max();
    for (size_t i = 0; i + 1 < n; ++i) {
      if (keep[i]) continue;
      const double lo = i > 0 ? static_cast<double>(v[i - 1].pos) : 0.0, hi = static_cast<double>(v[i + 1].pos);
      const double c = (hi - lo) / (static_cast<double>(v[n - 1].pos) - lo + 1.0);
      if (c < cost) cost = c, best = i;
    }
    v.erase(v.begin() + static_cast<std::ptrdiff_t>(best));
  }
}

KvKey cut(util::Sha256 &h) {
  const util::Sha256::Digest d = h.finish();
  KvKey k;
  std::copy_n(d.begin(), k.size(), k.begin());
  return k;
}
KvKey keyed(char kind, const KvKey &link, int tier, int32_t next) {
  const int32_t more[2] = {tier, next};
  util::Sha256 h;
  h.update(raw(&kind, 1));
  h.update(raw(link.data(), link.size()));
  h.update(raw(more, sizeof more));
  return cut(h);
}

}  // namespace

size_t KvKeyHash::operator()(const KvKey &k) const {
  size_t h;
  std::memcpy(&h, k.data(), sizeof h);
  return h;
}

void KvChain::extend(std::span<const int32_t> tokens, int64_t end) {
  end = std::min(end, static_cast<int64_t>(tokens.size()));
  for (int64_t p = this->tokens(); p + kKvPageTokens <= end; p += kKvPageTokens) {
    util::Sha256 h;
    if (!link.empty()) h.update(raw(link.back().data(), link.back().size()));
    h.update(raw(tokens.data() + p, kKvPageTokens * sizeof(int32_t)));
    link.push_back(cut(h));
  }
}
KvKey kv_block_key(const KvChain &c, int64_t end, int tier, int32_t next) { return keyed('b', c.at(end), tier, next); }
KvKey kv_state_key(const KvChain &c, int64_t pos, int tier, int32_t next) { return keyed('s', c.at(pos), tier, next); }

// ---- a load ----

struct KvLoad::Impl {
  struct File {
    KvKey key;
    size_t bytes;
    KvStore::Place place;
  };
  std::vector<File> files;
  std::function<void()> done;
  std::mutex mu;
  std::condition_variable idle;
  size_t left = 0;  // files no thread is through with
  int running = 0;
  std::atomic<bool> stop{false};  // (written with mu held)
};

void KvLoad::cancel() {
  std::unique_lock<std::mutex> lk(impl_->mu);
  impl_->stop = true;
  impl_->idle.wait(lk, [&] { return impl_->running == 0; });
  State s = State::running;
  state_.compare_exchange_strong(s, State::failed);
}

// ---- the store ----

struct KvStore::Impl {
  using Lock = std::unique_lock<std::mutex>;
  using Bin = std::vector<BufP>;  // buffers that left RAM: freed without the lock

  struct Entry {  // a block or a state
    KvKey key{};
    size_t bytes = 0;
    BufP ram;
    bool disk = false;     // its file is complete
    bool pending = false;  // on its way there
    bool dead = false;     // forgotten while a thread still has it
    bool listed = false;   // in lru[agent]
    bool agent = false;    // only agents' chats name it (or no chat yet, and an agent's request saved it)
    std::list<Entry *>::iterator at;
    int64_t asked_ms = 0;  // has() said yes to a request that may name it in its record soon
  };
  using EntryP = std::shared_ptr<Entry>;
  struct FillJob {
    int owner;
    EntryP e;
    Fill fill;
  };
  struct LoadJob {
    std::shared_ptr<KvLoad> load;
    size_t i;
  };
  struct Trash {
    std::string path, chat;  // chat: the id when it is a record
  };

  explicit Impl(KvStoreConfig c) : cfg(std::move(c)) {
    const std::string text = cfg.layout + "\nversion " + std::to_string(kKvStoreVersion);
    root = cfg.dir + "/" + util::sha256_hex(text).substr(0, 32);
    kv = root + "/kv";
    chats = root + "/chats";
    if (!make_dir(cfg.dir) || !make_dir(root) || !make_dir(kv) || !make_dir(chats))
      throw std::runtime_error("cannot make the KV store's folder: " + std::string(std::strerror(errno)));
    json::Value o = json::Value::object();
    o.set("version", json::Value::integer(kKvStoreVersion));
    o.set("model", json::Value::string(cfg.model));
    o.set("days", json::Value::real(cfg.days));
    o.set("agent_days", json::Value::real(cfg.agent_days));
    o.set("layout", json::Value::string(cfg.layout));
    if (const int err = put_text(root, "layout.json", json::dump(o))) throw std::runtime_error("cannot write to the KV store's folder: " + std::string(std::strerror(err)));
    st.on = true;
    st.disk_limit = static_cast<uint64_t>(cfg.disk_gib * kGiB);
    ram_now = st.ram_limit = static_cast<uint64_t>(cfg.ram_gib * kGiB);
    for (const Listed &f : list_files(kv)) {
      KvKey k;
      if (key_of_file(f.name, k) && payload_bytes(f.stamp.bytes) > 0) add_disk(k, payload_bytes(f.stamp.bytes));
    }
    refresh();
    for (int i = 0; i < kFillThreads; ++i) threads.emplace_back([this] { fill_loop(); });
    for (int i = 0; i < kWriteThreads; ++i) threads.emplace_back([this] { write_loop(); });
    for (int i = 0; i < kLoadThreads; ++i) threads.emplace_back([this] { load_loop(); });
    threads.emplace_back([this] { keep_loop(); });
  }

  ~Impl() {
    if (!late) flush(kStopFlushS);
    {
      Lock lk(mu);
      stop = true;
    }
    for (auto *cv : {&fill_cv, &write_cv, &load_cv, &keep_cv, &idle_cv}) cv->notify_all();
    for (std::thread &t : threads) t.join();
  }

  int64_t now_ms() const { return cfg.now_ms ? cfg.now_ms() : wall_ms(); }
  std::string file_of(const KvKey &k) const { return to_hex(k) + ".kv"; }

  // ---- with mu held ----

  EntryP known(const KvKey &k) const {
    const auto it = entries.find(k);
    return it == entries.end() ? nullptr : it->second;
  }
  bool readable(const KvKey &k) const {
    const EntryP e = known(k);
    return e && (e->ram || e->disk);
  }
  void add_disk(const KvKey &k, size_t bytes) {
    if (known(k)) return;
    auto e = std::make_shared<Entry>();
    e->key = k;
    e->bytes = bytes;
    e->disk = true;
    entries.emplace(k, std::move(e));
    st.disk_bytes += file_bytes(bytes);
  }
  void toss(const std::string &path, const std::string &id = {}) {
    trash.push_back({path, id});
    write_cv.notify_one();
  }
  void touch(Entry &e) {
    if (e.listed) lru[e.agent].splice(lru[e.agent].begin(), lru[e.agent], e.at);
  }
  void list(Entry &e) {
    lru[e.agent].push_front(&e);
    e.at = lru[e.agent].begin();
    e.listed = true;
  }
  void rank(Entry &e, bool agent) {
    if (e.agent != agent && e.listed) lru[agent].splice(lru[agent].begin(), lru[e.agent], e.at);
    e.agent = agent;
  }
  void leave_ram(Entry &e, Bin &bin) {
    if (e.listed) lru[e.agent].erase(e.at), e.listed = false;
    if (!e.ram) return;
    st.ram_bytes -= e.bytes;
    bin.push_back(std::move(e.ram));
    e.ram.reset();
  }
  void evict(Bin &bin) {
    while (st.ram_bytes > ram_now && !lru[1].empty()) leave_ram(*lru[1].back(), bin);
    if (st.ram_bytes <= ram_now || lru[0].empty()) return;
    // agents' files on their way to the disk leave soon: no other chat goes for the first GiB of them
    uint64_t soon = 0;
    if (ram_now == st.ram_limit)
      for (const EntryP &e : writes) soon += e->agent && e->ram ? e->bytes : 0;
    soon = std::min(soon, kPendingFloor);
    while (st.ram_bytes > ram_now + soon && !lru[0].empty()) leave_ram(*lru[0].back(), bin);
  }
  void forget(const KvKey &k, bool file, Bin &bin) {
    const EntryP e = known(k);
    if (!e) return;
    entries.erase(k);
    e->dead = true;
    leave_ram(*e, bin);
    if (!e->disk) return;
    st.disk_bytes -= std::min<uint64_t>(st.disk_bytes, file_bytes(e->bytes));
    if (file) toss(kv + "/" + file_of(k));
  }

  void count(const Chat &c, int d) {
    for (const KvKey &k : c.names()) {
      Refs &r = refs[k];
      r.all += d;
      if (!c.agent) r.chats += d;
      if (r.all <= 0) refs.erase(k);
      else if (const EntryP e = known(k)) rank(*e, r.chats <= 0);
    }
  }
  // Deletes those that no chat names. A block that a running request counts on stays (sweep() finds it later), unless `all`.
  void release(const std::vector<KvKey> &keys, bool all, Bin &bin) {
    const int64_t now = now_ms();
    for (const KvKey &k : keys) {
      if (refs.contains(k)) continue;
      const EntryP e = known(k);
      if (e && (all || now - e->asked_ms > kHourMs)) forget(k, true, bin);
    }
  }
  void remove_chat(const std::string &id, bool all, Bin &bin) {
    const auto it = chat.find(id);
    const Chat c = std::move(it->second);
    chat.erase(it);
    dirty.erase(id);
    if (c.on_disk || c.writing) removed.insert(id);
    if (c.on_disk && !c.writing) toss(chats + "/" + id + ".json", id);  // (else write_record deletes it at its end)
    count(c, -1);
    release(c.names(), all, bin);
    release(c.release, all, bin);
  }
  // A record is written when each file that it names is on disk or failed.
  void queue_records() {
    for (auto it = dirty.begin(); it != dirty.end();) {
      Chat &c = chat.at(*it);
      const std::vector<KvKey> names = c.names();
      const bool wait = c.writing || !c.awaits.empty() || std::any_of(names.begin(), names.end(), [&](const KvKey &k) {
                          const EntryP e = known(k);
                          return e && e->pending;
                        });
      if (wait) {
        ++it;
        continue;
      }
      c.writing = true;
      records.push_back(*it);
      write_cv.notify_one();
      it = dirty.erase(it);
    }
  }
  // Leaves out the states that a failed write made useless.
  void trim(Chat &c) {
    auto on_disk = [&](const KvKey &k) {
      const EntryP e = known(k);
      return e && e->disk;
    };
    size_t good = 0;
    while (good < c.blocks.size() && on_disk(c.blocks[good])) ++good;
    count(c, -1);
    std::erase_if(c.states, [&](const ChatState &s) { return !on_disk(s.key) || static_cast<size_t>(s.pos / kKvBlockTokens) > good; });
    c.blocks.resize(c.states.empty() ? 0 : static_cast<size_t>(c.states.back().pos / kKvBlockTokens));
    count(c, 1);
  }
  void trouble(const char *what, int err) {
    ++st.write_errors;
    const auto t = std::chrono::steady_clock::now();
    if (complained && t - *complained < std::chrono::minutes(1)) return;
    complained = t;
    std::fprintf(stderr, "engine: KV store: %s failed: %s (%llu errors so far)\n", what, std::strerror(err), static_cast<unsigned long long>(st.write_errors));
  }

  // ---- the threads ----

  void fill_loop() {
    Bin bin;
    Lock lk(mu);
    for (;;) {
      fill_cv.wait(lk, [&] { return stop || !fills.empty(); });
      if (stop) return;
      auto it = fills.begin();
      if (!settling.empty()) {  // someone waits for these
        const auto first = std::find_if(fills.begin(), fills.end(), [&](const FillJob &j) { return settling.contains(j.owner); });
        if (first != fills.end()) it = first;
      }
      FillJob j = std::move(*it);
      fills.erase(it);
      Entry &e = *j.e;
      BufP b;
      if (!e.dead) {
        lk.unlock();
        try {
          b = std::make_shared<Buf>(e.bytes);
          j.fill(b->data);
        } catch (...) {
          b.reset();
        }
        j.fill = nullptr;
        lk.lock();
      }
      if (--busy[j.owner] == 0) busy.erase(j.owner);
      if (b && !e.dead) {
        e.ram = std::move(b);
        st.ram_bytes += e.bytes;
        writes.push_back(j.e);
        write_cv.notify_one();
        evict(bin);
      } else {
        st.pending_bytes -= e.bytes;
        if (!e.dead) {
          trouble("a copy from the cards", EIO);
          forget(e.key, false, bin);
          queue_records();
        }
      }
      idle_cv.notify_all();
      lk.unlock();
      bin.clear();
      lk.lock();
    }
  }

  void write_loop() {
    Bin bin;
    Lock lk(mu);
    for (;;) {
      // nothing is written while a thread deletes: the file can be the one that is written again
      write_cv.wait(lk, [&] { return stop || !trash.empty() || (tossing == 0 && (!records.empty() || !writes.empty())); });
      if (stop) return;
      ++writing;
      if (!trash.empty()) {  // first, for the same reason
        const std::deque<Trash> files = std::move(trash);
        trash.clear();
        ++tossing;
        lk.unlock();
        for (const Trash &f : files) ::unlink(f.path.c_str());
        lk.lock();
        if (--tossing == 0) write_cv.notify_all();
        for (const Trash &f : files) removed.erase(f.chat);  // another server may write this chat again
      } else if (!records.empty()) {
        const std::string id = std::move(records.front());
        records.pop_front();
        write_record(lk, id, bin);
      } else {
        const EntryP e = std::move(writes.front());
        writes.pop_front();
        write_file(lk, *e, bin);
      }
      --writing;
      idle_cv.notify_all();
      lk.unlock();
      bin.clear();
      lk.lock();
    }
  }

  void write_file(Lock &lk, Entry &e, Bin &bin) {
    int err = 0;
    bool wrote = false;
    const std::string path = kv + "/" + file_of(e.key);
    if (!e.dead) {
      const BufP b = e.ram;
      lk.unlock();
      const auto there = stamp_of(path);
      if (there && there->bytes == file_bytes(e.bytes)) ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);  // another server's: its age counts from now
      else err = put_payload(kv, file_of(e.key), e.key, *b), wrote = err == 0;
      lk.lock();
    }
    st.pending_bytes -= e.bytes;
    if (wrote) ++st.files_written, st.bytes_written += file_bytes(e.bytes), since_sweep += file_bytes(e.bytes);
    if (e.dead) {
      if (wrote && !known(e.key)) toss(path);
    } else if (err) {
      trouble("a write", err);
      forget(e.key, false, bin);
    } else {
      e.pending = false;
      e.disk = true;
      st.disk_bytes += file_bytes(e.bytes);
      list(e);
      evict(bin);
      if (since_sweep > st.disk_limit / 100 || (st.disk_bytes > st.disk_limit && since_sweep > st.disk_limit / 1000)) sweep_now = true, keep_cv.notify_one();
    }
    queue_records();
  }

  void write_record(Lock &lk, const std::string &id, Bin &bin) {
    const std::string path = chats + "/" + id + ".json";
    auto it = chat.find(id);
    if (it == chat.end()) return toss(path, id);  // deleted since it was queued
    trim(it->second);
    if (it->second.states.empty()) {
      it->second.writing = false;
      return remove_chat(id, false, bin);
    }
    const std::string text = chat_json(it->second);
    const std::vector<KvKey> old = std::exchange(it->second.release, {});
    lk.unlock();
    const int err = put_text(chats, id + ".json", text);
    const auto stamp = stamp_of(path);
    if (!old.empty()) refresh();  // another server's chat may name them since
    lk.lock();
    it = chat.find(id);
    if (it == chat.end()) {  // deleted while it was written
      toss(path, id);
      release(old, true, bin);
      return;
    }
    Chat &c = it->second;
    c.writing = false;
    if (err) {
      trouble("a write", err);
      c.release.insert(c.release.end(), old.begin(), old.end());
    } else {
      c.on_disk = true;
      c.stamp = stamp.value_or(Stamp{});
      release(old, false, bin);
    }
    queue_records();
  }

  void load_loop() {
    Lock lk(mu);
    for (;;) {
      load_cv.wait(lk, [&] { return stop || !loads.empty(); });
      if (loads.empty()) return;
      const LoadJob j = std::move(loads.front());
      loads.pop_front();
      lk.unlock();
      run_load(j);
      lk.lock();
    }
  }

  void run_load(const LoadJob &j) {
    KvLoad::Impl &d = *j.load->impl_;
    bool go;
    {
      std::lock_guard<std::mutex> l(d.mu);
      go = !d.stop;
      d.running += go;
    }
    const bool ok = go && bring(*j.load, d.files[j.i]);
    bool last;
    {
      std::lock_guard<std::mutex> l(d.mu);
      d.running -= go;
      if (!ok) d.stop = true;
      last = --d.left == 0;
      KvLoad::State s = KvLoad::State::running;
      if (last) j.load->state_.compare_exchange_strong(s, d.stop ? KvLoad::State::failed : KvLoad::State::ok);
    }
    d.idle.notify_all();
    if (!last) return;
    d.files.clear();
    {
      Lock lk(mu);
      ++(j.load->state() == KvLoad::State::failed ? st.loads_failed : j.load->source() == CacheSource::disk ? st.loads_disk : st.loads_ram);
    }
    d.done();
  }

  // One file to the cards. A key that fails is forgotten, so the next find() does not give it again.
  bool bring(KvLoad &l, const KvLoad::Impl::File &f) {
    BufP b;
    EntryP e;
    {
      const Lock lk(mu);
      e = known(f.key);
      if (!e) return false;
      b = e->ram;
      touch(*e);
    }
    auto fail = [&](bool bad) {
      Bin bin;
      const Lock lk(mu);
      st.bad_files += bad;
      if (known(f.key) == e) forget(f.key, bad, bin);
      return false;
    };
    try {
      if (!b) {
        b = std::make_shared<Buf>(f.bytes);
        const Got got = get_payload(kv + "/" + file_of(f.key), f.key, *b, l.impl_->stop);
        if (got == Got::stopped) return false;
        if (got != Got::ok) return fail(got == Got::bad);
        l.disk_.store(true, std::memory_order_release);
        Bin bin;
        const Lock lk(mu);
        st.bytes_read += file_bytes(f.bytes);
        if (!e->dead && !e->ram) {
          e->ram = b;
          st.ram_bytes += e->bytes;
          list(*e);
          evict(bin);
        }
      }
      if (b->bytes != f.bytes) return fail(true);
      f.place(b->data);
    } catch (...) {
      return fail(false);
    }
    l.bytes_ += f.bytes;
    return true;
  }

  void keep_loop() {
    auto next = std::chrono::steady_clock::now();
    Lock lk(mu);
    while (!stop) {
      const uint64_t held = st.ram_bytes;
      lk.unlock();
      if (const util::HostMem m = util::host_mem(); m.ok) {
        const uint64_t most = m.available + held > kKeepAvailable ? m.available + held - kKeepAvailable : 0;
        Bin bin;
        const Lock l(mu);
        ram_now = std::min(st.ram_limit, most);
        evict(bin);
      }
      if (std::chrono::steady_clock::now() >= next) {
        sweep();
        next = std::chrono::steady_clock::now() + std::chrono::minutes(10);
      }
      lk.lock();
      keep_cv.wait_for(lk, std::chrono::seconds(1), [&] { return stop || sweep_now; });
      if (std::exchange(sweep_now, false)) next = {};
    }
  }

  // ---- the folder ----

  void refresh() {
    const std::lock_guard<std::mutex> one(scan_mu);
    const auto dir = stamp_of(chats);
    if (!dir || dir->mtime_ns == chats_seen_ns) return;
    struct Found {
      std::string id;
      Stamp stamp;
    };
    std::vector<Found> files;
    std::unordered_set<std::string> there;
    unread = false;
    for (const Listed &f : list_files(chats))
      if (!f.tmp && f.name.ends_with(".json")) {
        files.push_back({f.name.substr(0, f.name.size() - 5), f.stamp});
        there.insert(files.back().id);
      }
    auto ours = [&](const std::string &id, const Chat &c) { return c.writing || dirty.contains(id); };  // memory is newer than the file
    std::vector<std::string> gone;
    {
      const Lock lk(mu);
      std::erase_if(files, [&](const Found &f) {
        const auto it = chat.find(f.id);
        return removed.contains(f.id) || (it != chat.end() && (ours(f.id, it->second) || it->second.stamp == f.stamp));
      });
      for (const auto &[id, c] : chat)
        if (c.on_disk && !ours(id, c) && !there.contains(id)) gone.push_back(id);
    }
    for (const Found &f : files) {
      const std::string path = chats + "/" + f.id + ".json";
      bool read;
      std::optional<Chat> c = chat_of(path, read);
      if (!c) {
        if (!read) unread = true;
        else if (::unlink(path.c_str()) == 0) {
          const Lock lk(mu);
          ++st.bad_files;
        }
        continue;
      }
      c->stamp = f.stamp;
      std::vector<KvKey> look = c->names();
      {
        const Lock lk(mu);
        std::erase_if(look, [&](const KvKey &k) { return known(k) != nullptr; });
      }
      std::vector<std::pair<KvKey, size_t>> seen;
      for (const KvKey &k : look)
        if (const auto s = stamp_of(kv + "/" + file_of(k)); s && payload_bytes(s->bytes) > 0) seen.emplace_back(k, payload_bytes(s->bytes));
      const Lock lk(mu);
      const auto it = chat.find(f.id);
      if (it != chat.end() && ours(f.id, it->second)) continue;
      for (const auto &[k, bytes] : seen) add_disk(k, bytes);
      if (it != chat.end()) count(it->second, -1);
      count(*c, 1);
      chat.insert_or_assign(f.id, std::move(*c));
    }
    for (const std::string &id : gone) {
      if (stamp_of(chats + "/" + id + ".json")) continue;  // written since the listing
      Bin bin;
      const Lock lk(mu);
      const auto it = chat.find(id);
      if (it != chat.end() && !ours(id, it->second)) remove_chat(id, false, bin);
    }
    // the clock of a folder's time is coarse: a change right after the listing can carry the same time
    chats_seen_ns = !unread && wall_ms() - dir->mtime_ns / 1000000 > 100 ? dir->mtime_ns : -1;
  }

  void sweep() {
    const std::lock_guard<std::mutex> one(sweep_mu);
    const int fd = ::open((cfg.dir + "/.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return;
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) sweep_all();  // else another server does it now
    ::close(fd);
  }

  // Forgets what another server's sweep deleted, so that the next answer writes it again.
  template <class Files>
  void lost_files(const Files &there) {
    std::vector<KvKey> gone;
    {
      const Lock lk(mu);
      for (const auto &[k, e] : entries)
        if (e->disk && !there.contains(k)) gone.push_back(k);
    }
    std::erase_if(gone, [&](const KvKey &k) { return stamp_of(kv + "/" + file_of(k)).has_value(); });  // written since the listing
    Bin bin;
    const Lock lk(mu);
    for (const KvKey &k : gone) forget(k, false, bin);
  }

  struct Days {
    double chat = 0, agent = 0;
    int64_t ms(bool a) const { return static_cast<int64_t>(std::min(a ? std::min(agent, chat) : chat, 1e6) * 24.0 * static_cast<double>(kHourMs)); }
  };
  Days days() const { return {cfg.days, cfg.agent_days}; }
  // The days of another layout: its own server's settings.
  Days days_of(const std::string &layout) const {
    json::Value o;
    std::string text;
    if (std::FILE *f = std::fopen((layout + "/layout.json").c_str(), "re")) {
      char b[65536];
      for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) text.append(b, n);
      std::fclose(f);
    }
    const bool ok = json::parse(text, o) && o.is_object();
    auto num = [&](const char *k, double other) {
      const json::Value *d = ok ? o.get(k) : nullptr;
      return d && d->is_number() && d->num > 0 ? d->num : other;
    };
    return {num("days", cfg.days), num("agent_days", cfg.agent_days)};
  }

  void sweep_all() {
    struct File {
      uint64_t bytes = 0;
      int64_t mtime_ms = 0;
      int refs = 0;
    };
    struct Layout {
      std::string path;
      std::unordered_map<KvKey, File, KvKeyHash> files;
      int chats = 0;
      Days days;
      bool whole = true;  // every record was read
    };
    struct Record {
      size_t layout;
      std::string id;
      int64_t used;
      bool agent;
      std::vector<KvKey> names;
      bool gone = false;
    };
    bool make_room;
    {  // a file that is about to go would count in the total, and another chat would go for it
      Lock lk(mu);
      idle_cv.wait_for(lk, std::chrono::seconds(5), [&] { return stop || (trash.empty() && tossing == 0); });
      make_room = std::exchange(room, false);
    }
    refresh();
    const int64_t now = now_ms(), wall = wall_ms();  // a file's age is by the real clock
    std::vector<Layout> layouts;
    std::vector<Record> all;
    uint64_t total = 0;
    std::error_code ec;
    for (fs::directory_iterator it(cfg.dir, ec), end; !ec && it != end; it.increment(ec)) {
      std::string id;
      std::error_code sub;
      if (!it->is_directory(sub) || it->path().filename().string().size() != 32 || !from_hex(it->path().filename().string(), id)) continue;
      Layout l;
      l.path = it->path();
      l.days = l.path == root ? days() : days_of(l.path);
      l.whole = l.path != root || !unread;
      for (const char *part : {"/kv", "/chats"})
        for (const Listed &f : list_files(l.path + part)) {
          const int64_t ms = f.stamp.mtime_ns / 1000000;
          KvKey k;
          if (f.tmp && wall - ms > kHourMs) ::unlink((l.path + part + "/" + f.name).c_str());
          else if (key_of_file(f.name, k)) l.files[k] = {f.stamp.bytes, ms}, total += f.stamp.bytes;
          else if (!f.tmp && l.path != root && f.name.ends_with(".json")) {
            bool read;
            if (const auto c = chat_of(l.path + "/chats/" + f.name, read)) all.push_back({layouts.size(), f.name.substr(0, f.name.size() - 5), c->last_used_ms, c->agent, c->names()});
            else l.whole &= read;
          }
        }
      if (l.path == root) {
        lost_files(l.files);
        const Lock lk(mu);
        for (const auto &[cid, c] : chat) all.push_back({layouts.size(), cid, c.last_used_ms, c.agent, c.names()});
      }
      layouts.push_back(std::move(l));
    }
    for (const Record &r : all) {
      ++layouts[r.layout].chats;
      for (const KvKey &k : r.names)
        if (const auto f = layouts[r.layout].files.find(k); f != layouts[r.layout].files.end()) ++f->second.refs;
    }
    // files that no chat names: a crash before the record, or a prompt that was cancelled
    for (Layout &l : layouts)
      std::erase_if(l.files, [&](const auto &f) {
        if (!l.whole || f.second.refs > 0 || wall - f.second.mtime_ms <= kHourMs) return false;
        const std::string path = l.path + "/kv/" + file_of(f.first);
        if (l.path == root) {
          Bin bin;
          const Lock lk(mu);
          const EntryP e = known(f.first);
          if (refs.contains(f.first) || (e && (e->pending || now - e->asked_ms <= kHourMs))) return false;
          if (e) forget(f.first, true, bin);
          else toss(path);
        } else {
          ::unlink(path.c_str());
        }
        total -= f.second.bytes;
        return true;
      });
    std::sort(all.begin(), all.end(), [](const Record &x, const Record &y) { return x.used < y.used; });
    int64_t left = cfg.disk_free ? cfg.disk_free() : static_cast<int64_t>(fs::space(cfg.dir, ec).available);
    bool in_use = false, dropped = false;  // agents' chats that the disk limit did not get, or got
    const auto drop = [&](Record &r, bool old) {
      Layout &l = layouts[r.layout];
      if (l.path == root) {
        Bin bin;
        const Lock lk(mu);
        const auto it = chat.find(r.id);
        if (it == chat.end()) return;
        if (it->second.last_used_ms != r.used || it->second.agent != r.agent) {  // used since
          in_use |= r.agent;
          return;
        }
        remove_chat(r.id, true, bin);
      } else {
        ::unlink((l.path + "/chats/" + r.id + ".json").c_str());
      }
      r.gone = true;
      --l.chats;
      for (const KvKey &k : r.names) {
        const auto f = l.files.find(k);
        if (f == l.files.end() || --f->second.refs > 0) continue;
        if (l.path != root) ::unlink((l.path + "/kv/" + file_of(k)).c_str());
        total -= f->second.bytes;
        left += static_cast<int64_t>(f->second.bytes);
        l.files.erase(f);
      }
      const Lock lk(mu);
      ++(old ? st.chats_expired : st.chats_dropped);
      if (!old && r.agent) ++st.agent_chats_dropped, dropped = true;
    };
    // the chats past their days; then, while the disk is too full, the least recently used ones: agents' chats first
    for (Record &r : all)
      if (now - r.used >= layouts[r.layout].days.ms(r.agent)) drop(r, true);
    const uint64_t limit = static_cast<uint64_t>(cfg.disk_gib * kGiB);
    for (const bool agent : {true, false}) {
      // Files that no chat names yet are of requests that run: other people's chats do not go for them.
      uint64_t loose = 0;
      if (!agent)
        for (const Layout &l : layouts)
          for (const auto &[k, f] : l.files) loose += f.refs > 0 ? 0 : f.bytes;
      const bool over = total - loose > limit && (agent || !in_use), some = agent && make_room;
      const uint64_t low = over ? limit / 20 * 19 : limit / 50 * 49;  // for an agent's new file only a little: the newest chats stay
      for (Record &r : all)
        if (!r.gone && r.agent == agent && (((over || some) && total - loose > low) || left + static_cast<int64_t>(loose) < kKeepFree)) drop(r, false);
    }
    for (const Layout &l : layouts) {  // an empty layout that is not in use (a server that still runs makes its folders again)
      const auto made = stamp_of(l.path + "/layout.json");
      if (l.path == root || !l.whole || l.chats > 0 || !l.files.empty() || !made || wall - made->mtime_ns / 1000000 <= kHourMs) continue;
      ::unlink((l.path + "/layout.json").c_str());
      for (const char *part : {"/kv", "/chats", ""}) ::rmdir((l.path + part).c_str());
    }
    const Lock lk(mu);
    st.disk_bytes = total;
    since_sweep = 0;
    if (make_room && !dropped) room_at = std::chrono::steady_clock::now() + std::chrono::minutes(10);  // the others' chats fill it: no new try soon
  }

  bool flush(double seconds) {
    Lock lk(mu);
    for (const std::string &id : dirty) chat.at(id).awaits.clear();
    queue_records();
    late = !idle_cv.wait_for(lk, std::chrono::duration<double>(seconds), [&] {
      return busy.empty() && writes.empty() && records.empty() && trash.empty() && dirty.empty() && writing == 0;
    });
    return !late;
  }

  KvStoreConfig cfg;
  std::string root, kv, chats;  // <dir>/<layout hash> and its two folders

  std::mutex scan_mu, sweep_mu;  // one refresh / sweep at a time; taken before mu
  int64_t chats_seen_ns = -1;    // (scan_mu)
  std::atomic<bool> unread{false};  // the last refresh() could not read a record: its files look as if no chat named them

  mutable std::mutex mu;  // everything below
  std::unordered_map<KvKey, EntryP, KvKeyHash> entries;
  struct Refs {
    int all = 0, chats = 0;  // chats: not of agents
  };
  std::unordered_map<KvKey, Refs, KvKeyHash> refs;  // how many chats name a key
  std::map<std::string, Chat> chat;                // by file name
  std::set<std::string> dirty;                     // chats whose record is not queued yet
  std::unordered_set<std::string> removed;         // chats this server deleted whose files can still be there
  std::list<Entry *> lru[2];                       // in RAM and on disk, the last used first: [1] agents', which leave RAM first
  std::deque<FillJob> fills;
  std::map<int, int> busy;       // owner: its fills queued or running
  std::multiset<int> settling;   // owners that settle() waits for
  std::deque<EntryP> writes;     // filled, not on disk
  std::deque<std::string> records;  // chats to write
  std::deque<Trash> trash;          // files to delete
  int tossing = 0;                  // write threads that delete files
  int writing = 0;               // write threads at work
  std::deque<LoadJob> loads;
  KvStoreStats st;
  uint64_t ram_now = 0;      // the RAM limit with what the host has left
  uint64_t since_sweep = 0;  // bytes written
  std::optional<std::chrono::steady_clock::time_point> complained;
  bool stop = false, sweep_now = false;
  bool room = false;  // an agent's file had no room below the disk limit: the next sweep deletes agents' chats
  std::chrono::steady_clock::time_point room_at{};  // the last sweep for that
  bool late = false;  // the last flush() did not end in its time: the destructor does not wait again
  std::condition_variable fill_cv, write_cv, load_cv, keep_cv, idle_cv;
  std::vector<std::thread> threads;
};

KvStore::KvStore(KvStoreConfig cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {}
KvStore::~KvStore() = default;

void KvStore::refresh() { impl_->refresh(); }
void KvStore::sweep() { impl_->sweep(); }
bool KvStore::flush(double seconds) { return impl_->flush(seconds); }

std::optional<KvHit> KvStore::find(const KvChain &c, std::span<const int32_t> tokens, int tier, bool next_matters,
                                   const std::function<bool(const KvState &)> &usable) const {
  const Impl &d = *impl_;
  const int64_t n = static_cast<int64_t>(tokens.size());
  auto next = [&](int64_t pos) { return next_matters ? tokens[static_cast<size_t>(pos)] : -1; };
  const Impl::Lock lk(d.mu);
  std::vector<const ChatState *> fit;
  for (const auto &[id, chat] : d.chat)
    for (const ChatState &s : chat.states)
      if (s.pos <= c.tokens() && s.tier == tier && s.link == c.at(s.pos) && (!next_matters || s.pos < n)) fit.push_back(&s);
  std::sort(fit.begin(), fit.end(), [](const ChatState *a, const ChatState *b) { return a->pos > b->pos; });
  KvHit hit;
  bool gap = false;
  for (const ChatState *s : fit) {
    if (s->key != kv_state_key(c, s->pos, tier, next(s->pos)) || !usable(*s) || !d.readable(s->key)) continue;
    const size_t need = static_cast<size_t>(s->pos / kKvBlockTokens);
    while (!gap && hit.blocks.size() < need) {
      const int64_t end = static_cast<int64_t>(hit.blocks.size() + 1) * kKvBlockTokens;
      const KvKey k = kv_block_key(c, end, tier, next(end));
      if (d.readable(k)) hit.blocks.push_back(k);
      else gap = true;
    }
    if (hit.blocks.size() < need) continue;
    hit.state = *s;
    hit.blocks.resize(need);
    return hit;
  }
  return std::nullopt;
}

std::shared_ptr<KvLoad> KvStore::load(const KvHit &hit, size_t block_bytes, size_t state_bytes, std::vector<Place> place, Place place_state,
                                      std::function<void()> done) {
  Impl &d = *impl_;
  auto l = std::make_shared<KvLoad>();
  l->impl_ = std::make_shared<KvLoad::Impl>();
  for (size_t i = 0; i < hit.blocks.size(); ++i) l->impl_->files.push_back({hit.blocks[i], block_bytes, std::move(place[i])});
  l->impl_->files.push_back({hit.state.key, state_bytes, std::move(place_state)});
  l->impl_->left = l->impl_->files.size();
  l->impl_->done = std::move(done);
  const int64_t now = d.now_ms();
  const Impl::Lock lk(d.mu);
  for (auto &[id, c] : d.chat)  // a message came for it: not the next one that the disk limit deletes, here or by another server
    if (std::any_of(c.states.begin(), c.states.end(), [&](const ChatState &s) { return s.key == hit.state.key; })) c.last_used_ms = std::max(c.last_used_ms, now), d.dirty.insert(id);
  d.queue_records();
  for (size_t i = 0; i < l->impl_->left; ++i) d.loads.push_back({l, i});
  d.load_cv.notify_all();
  return l;
}

void KvStore::drop(const std::vector<KvKey> &keys) {
  Impl::Bin bin;
  const Impl::Lock lk(impl_->mu);
  impl_->release(keys, true, bin);
}

bool KvStore::has(const KvKey &key) const {
  const int64_t now = impl_->now_ms();
  const Impl::Lock lk(impl_->mu);
  const Impl::EntryP e = impl_->known(key);
  if (e) e->asked_ms = now;
  return e != nullptr;
}

bool KvStore::save(int owner, const KvKey &key, size_t bytes, Fill fill, bool agent) {
  Impl &d = *impl_;
  const int64_t now = d.now_ms();
  const Impl::Lock lk(d.mu);
  bool ok = true;
  if (const Impl::EntryP e = d.known(key)) {
    e->asked_ms = now;
  } else if (d.st.pending_bytes > 0 && d.st.pending_bytes + bytes > std::max(kPendingFloor, d.ram_now)) {
    ok = false;
  } else if (agent && !d.refs.contains(key) && d.st.disk_bytes + d.st.pending_bytes + file_bytes(bytes) > d.st.disk_limit) {  // (a state that a record names is saved: the record goes without it)
    ok = false;
    d.room = true;
    if (const auto t = std::chrono::steady_clock::now(); t - d.room_at > std::chrono::seconds(10)) d.room_at = t, d.sweep_now = true, d.keep_cv.notify_one();
  } else {
    auto e2 = std::make_shared<Impl::Entry>();
    e2->key = key;
    e2->bytes = bytes;
    const auto named = d.refs.find(key);  // a state: its chat's record is first
    e2->agent = named == d.refs.end() ? agent : named->second.chats <= 0;
    e2->pending = true;
    d.entries.emplace(key, e2);
    d.st.pending_bytes += bytes;
    ++d.busy[owner];
    d.fills.push_back({owner, std::move(e2), std::move(fill)});
    d.fill_cv.notify_one();
  }
  for (const std::string &id : d.dirty) std::erase(d.chat.at(id).awaits, key);
  d.queue_records();
  return ok;
}

void KvStore::settle(int owner) {
  Impl &d = *impl_;
  Impl::Lock lk(d.mu);
  auto free = [&] { return owner < 0 ? d.busy.empty() : !d.busy.contains(owner); };
  if (free()) return;
  const auto it = d.settling.insert(owner);
  d.idle_cv.wait(lk, free);
  d.settling.erase(it);
}

std::vector<size_t> KvStore::commit(const KvChain &c, std::span<const int32_t> tokens, const Commit &m) {
  Impl &d = *impl_;
  const int64_t n = static_cast<int64_t>(tokens.size());
  auto next = [&](int64_t pos) { return m.next_matters ? tokens[static_cast<size_t>(pos)] : -1; };
  auto inside = [&](const ChatState &s) {
    return s.pos <= c.tokens() && s.tier == m.tier && s.link == c.at(s.pos) && (!m.next_matters || s.pos < n) && s.key == kv_state_key(c, s.pos, s.tier, next(s.pos));
  };
  Impl::Bin bin;
  const Impl::Lock lk(d.mu);
  std::string id;
  int64_t best = 0;
  bool agent = m.agent;
  for (const auto &[i, chat] : d.chat) {
    if (chat.session != m.session) continue;
    if (!m.session.empty()) agent = agent && chat.agent;  // what was a chat one time stays a chat
    if (!chat.states.empty() && chat.states.back().pos > best && inside(chat.states.back())) id = i, best = chat.states.back().pos;
  }
  if (id.empty()) {
    std::random_device rd;
    const uint32_t r[2] = {rd(), rd()};
    id = to_hex(r, sizeof r);
  }
  if (!m.session.empty() && !agent)
    for (auto &[i, o] : d.chat)
      if (o.session == m.session && o.agent) d.count(o, -1), o.agent = false, d.count(o, 1), d.dirty.insert(i);
  const bool fresh = !d.chat.contains(id);
  Chat &chat = d.chat[id];
  const std::vector<KvKey> before = chat.names();
  d.count(chat, -1);
  chat.agent = agent && (fresh || chat.agent);
  std::vector<ChatState> all;
  for (const ChatState &s : chat.states)
    if (d.known(s.key) && std::none_of(m.states.begin(), m.states.end(), [&](const KvState &t) { return t.pos == s.pos; })) all.push_back(s);
  for (size_t i = 0; i < m.states.size(); ++i) {
    ChatState s;
    static_cast<KvState &>(s) = m.states[i];
    s.link = c.at(s.pos);
    all.push_back(std::move(s));
  }
  std::sort(all.begin(), all.end(), [](const ChatState &a, const ChatState &b) { return a.pos < b.pos; });
  thin(all);
  chat.states = std::move(all);
  chat.blocks.clear();
  for (int64_t e = kKvBlockTokens; e <= chat.states.back().pos; e += kKvBlockTokens) chat.blocks.push_back(kv_block_key(c, e, m.tier, next(e)));
  d.count(chat, 1);
  chat.session = m.session;
  chat.model = d.cfg.model;
  chat.tokens = m.tokens;
  chat.last_used_ms = d.now_ms();
  for (const KvKey &k : before)
    if (!d.refs.contains(k)) chat.release.push_back(k);
  chat.awaits.clear();
  std::vector<size_t> missing;
  for (size_t i = 0; i < m.states.size(); ++i) {
    const KvKey &k = m.states[i].key;
    if (d.known(k) || std::none_of(chat.states.begin(), chat.states.end(), [&](const ChatState &s) { return s.key == k; })) continue;
    missing.push_back(i);
    chat.awaits.push_back(k);
  }
  for (const KvKey &k : chat.blocks)
    if (const Impl::EntryP e = d.known(k)) d.touch(*e);
  d.dirty.insert(id);
  if (!m.session.empty()) {
    for (;;) {
      std::string oldest;
      int branches = 0;
      for (const auto &[i, o] : d.chat)
        if (o.session == m.session) {
          ++branches;
          if (i != id && (oldest.empty() || o.last_used_ms < d.chat.at(oldest).last_used_ms)) oldest = i;
        }
      if (branches <= kKvSessionChats) break;
      d.remove_chat(oldest, false, bin);
    }
  }
  d.queue_records();
  return missing;
}

std::vector<SessionInfo> KvStore::sessions() const {
  const Impl &d = *impl_;
  struct Sum {
    SessionInfo s;
    std::unordered_set<KvKey, KvKeyHash> files;
  };
  std::map<std::string, Sum> by;
  std::vector<std::string> ids;
  {
    const Impl::Lock lk(d.mu);
    for (const auto &[id, c] : d.chat) ids.push_back(id);
  }
  for (const std::string &id : ids) {  // the lock for one chat at a time: the step thread needs it too
    const Impl::Lock lk(d.mu);
    const auto it = d.chat.find(id);
    if (it == d.chat.end()) continue;
    const Chat &c = it->second;
    Sum &a = by[c.session];
    for (const KvKey &k : c.names())
      if (const Impl::EntryP e = d.known(k); e && a.files.insert(k).second) a.s.bytes += file_bytes(e->bytes);
    a.s.id = c.session;
    a.s.tokens = std::max(a.s.tokens, c.tokens);
    a.s.agent = c.agent && (a.s.branches == 0 || a.s.agent);
    ++a.s.branches;
    if (c.last_used_ms < a.s.last_used_at_ms) continue;
    a.s.last_used_at_ms = c.last_used_ms;
    a.s.expires_at_ms = c.last_used_ms + d.days().ms(c.agent);
    auto in_ram = [&](const KvKey &k) {
      const Impl::EntryP e = d.known(k);
      return e && e->ram;
    };
    a.s.level = !c.states.empty() && in_ram(c.states.back().key) && std::all_of(c.blocks.begin(), c.blocks.end(), in_ram) ? CacheSource::ram : CacheSource::disk;
  }
  std::vector<SessionInfo> v;
  for (auto &[id, a] : by) v.push_back(std::move(a.s));
  std::stable_sort(v.begin(), v.end(), [](const SessionInfo &a, const SessionInfo &b) { return a.last_used_at_ms > b.last_used_at_ms; });
  return v;
}

bool KvStore::erase_session(const std::string &id) {
  Impl::Bin bin;
  const Impl::Lock lk(impl_->mu);
  std::vector<std::string> ids;
  for (const auto &[i, c] : impl_->chat)
    if (c.session == id) ids.push_back(i);
  for (const std::string &i : ids) impl_->remove_chat(i, true, bin);
  return !ids.empty();
}

KvStoreStats KvStore::stats() const {
  const Impl::Lock lk(impl_->mu);
  KvStoreStats s = impl_->st;
  s.chats = impl_->chat.size();
  return s;
}

}  // namespace xenithium::core
