// Xenithium · the KV store: chats' caches in host RAM and on disk behind the prefix cache's slots (docs/kv-store.md).
//
// Host only: it knows no device. A payload is a flat run of bytes; the engine gives a function that fills it from the
// cards (save) or takes it to them (load), and the store runs that function on its own threads.
//
// Keys. KvChain holds one hash per page of kKvPageTokens tokens: link[i] = SHA-256(link[i - 1], the tokens of page i),
// cut to 16 bytes. A block of kKvBlockTokens tokens is keyed by the link at its end, the YaRN tier and the token after it
// (`next`; -1 for a model whose bytes do not depend on it), a state by the link at its position, the tier and `next`.
//
// Threads. Every public function is thread-safe. None waits for the disk but flush() and the destructor; settle() and
// KvLoad::cancel() wait for the fill / place calls that already run.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

inline constexpr int kKvStoreVersion = 1;  // raise it when the bytes of a stored file change their meaning
inline constexpr int kKvPageTokens = 64;
inline constexpr int kKvBlockTokens = 1024;
inline constexpr int kKvChatStates = 4;    // states one chat keeps on disk
inline constexpr int kKvSessionChats = 4;  // branches one session_id keeps (an edited chat, a title request)

using KvKey = std::array<uint8_t, 16>;
struct KvKeyHash {
  size_t operator()(const KvKey &k) const;  // its first 8 bytes
};

// The page hashes of a token sequence.
struct KvChain {
  std::vector<KvKey> link;  // link[i] covers tokens [0, 64 (i + 1))
  // Adds the links of the whole pages of tokens[0, end) that it does not have; tokens starts with those it has.
  void extend(std::span<const int32_t> tokens, int64_t end);
  int64_t tokens() const { return static_cast<int64_t>(link.size()) * kKvPageTokens; }
  const KvKey &at(int64_t pos) const { return link.at(static_cast<size_t>(pos / kKvPageTokens - 1)); }  // pos: a multiple of 64, > 0
};
KvKey kv_block_key(const KvChain &c, int64_t end, int tier, int32_t next);  // the block [end - 1024, end)
KvKey kv_state_key(const KvChain &c, int64_t pos, int tier, int32_t next);

struct KvStoreConfig {
  std::string dir;
  double disk_gib = 800, ram_gib = 64, days = 14;
  double agent_days = 2;  // for the chats of agents (Commit::agent), at most `days`
  std::string layout;  // canonical text of everything the bytes depend on; its hash names the folder
  std::string model;   // the served name (layout.json, for people)
  // For tests: the clock (Unix ms) and the free bytes of the disk; empty = the real ones.
  std::function<int64_t()> now_ms;
  std::function<int64_t()> disk_free;
};

// A state a chat can continue from.
struct KvState {
  int64_t pos = 0;
  int tier = 0;
  int64_t min_prompt = 0;  // StepModel::snap_prompt_min
  bool mark = false;       // a resume point of the next turn (BatchEngine's marks)
  KvKey key{};
};

// The longest state a prompt can continue from, with the blocks below it.
struct KvHit {
  KvState state;
  std::vector<KvKey> blocks;  // [pos / 1024], in order
};

// One cache on its way to the cards.
class KvLoad {
 public:
  enum class State : uint8_t { running, ok, failed };
  State state() const { return state_.load(std::memory_order_acquire); }
  CacheSource source() const { return disk_.load(std::memory_order_acquire) ? CacheSource::disk : CacheSource::ram; }
  uint64_t bytes() const { return bytes_.load(std::memory_order_acquire); }
  // No place() call starts after this, and none runs when it returns (a read from the disk stops within 8 MiB). A load that is not ok yet becomes failed.
  void cancel();

 private:
  friend class KvStore;
  struct Impl;
  std::shared_ptr<Impl> impl_;
  std::atomic<State> state_{State::running};
  std::atomic<bool> disk_{false};
  std::atomic<uint64_t> bytes_{0};
};

class KvStore {
 public:
  using Fill = std::function<void(char *to)>;           // the cards' bytes into the payload; throws = the file is not written
  using Place = std::function<void(const char *from)>;  // the payload to the cards

  explicit KvStore(KvStoreConfig cfg);  // throws std::runtime_error: the folder cannot be made or written
  ~KvStore();                           // flush(), then the threads end

  // Reads the chats that other servers wrote to this layout since the last call (cheap when nothing changed). The
  // engine calls it on the submitting thread, not on the step thread.
  void refresh();

  // The longest state of the sequence that `usable` accepts and whose blocks are all here. `next_matters`: keys were made
  // with the token after the position (StepModel::prefix_strict). No I/O.
  std::optional<KvHit> find(const KvChain &c, std::span<const int32_t> tokens, int tier, bool next_matters,
                            const std::function<bool(const KvState &)> &usable) const;

  // Brings a hit to the cards: place[i] gets block i, place_state the state. `done` is
  // called once, from a store thread, when the load is ok or failed (also after cancel()). A file that is absent or has a
  // wrong checksum fails the load and is forgotten, so the next find() gives a shorter hit.
  std::shared_ptr<KvLoad> load(const KvHit &hit, size_t block_bytes, size_t state_bytes, std::vector<Place> place, Place place_state,
                               std::function<void()> done);
  bool has(const KvKey &key) const;  // in RAM, on disk or on its way there
  // Queues a file. `owner` = the slot whose device memory fill reads. false: too many bytes wait for the disk, try again
  // later. A key that is here already: true, nothing queued. `agent`: for an agent's request. False too when the disk limit
  // has no room for it: the next sweep() makes room among the agents' chats.
  bool save(int owner, const KvKey &key, size_t bytes, Fill fill, bool agent = false);
  // Waits until no fill() of this owner (-1: of any owner) is queued or running: its device memory may change after that.
  void settle(int owner);

  // One chat's record, after an answer (or before its slot is given up). states: the positions it can continue from, in
  // ascending order, with their keys. The record keeps kKvChatStates of them with those the chat had before: never
  // without the newest and the newest two marks, thinned like the slot's snapshots. Returns the indexes of the states the
  // caller must save() now (kept and not here yet). The record goes to disk after every file it names.
  // The chat that it continues (its newest state is one of this sequence, the same session) is replaced; files that no
  // record names any more are deleted.
  struct Commit {
    std::string session;  // empty: unnamed
    bool agent = false;   // an agent's chat: it goes before the others, from RAM and from the disk, and after agent_days. A chat that was not one stays so.
    int64_t tokens = 0;   // of the sequence, for the list
    int tier = 0;
    bool next_matters = false;
    std::vector<KvState> states;
  };
  std::vector<size_t> commit(const KvChain &c, std::span<const int32_t> tokens, const Commit &m);

  // Deletes those of these files that no chat names (what a request of a deleted session saved).
  void drop(const std::vector<KvKey> &keys);

  std::vector<SessionInfo> sessions() const;  // the last used first; level ram or disk
  bool erase_session(const std::string &id);  // its records and the files only they name; false: no such session
  KvStoreStats stats() const;
  // Every queued file and record on disk, at most `seconds`; false: some are not.
  bool flush(double seconds);
  // Expired chats and the disk limit now (a store thread does it every 10 minutes and when the limit is near).
  void sweep();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::core
