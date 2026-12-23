// The batch engine's side of the KV store (core/kv_store.hpp, docs/kv-store.md).
//
// Out: every prefill call queues the whole blocks it completed (store_blocks); when an answer ends or a slot is given up,
// the slot's snapshots and the chat's record follow (store_commit). The rows below a snapshot were written by prefill
// calls and are never written again while the slot holds them, so the store's threads read them beside the step loop;
// store_settle waits for those reads before the pages change hands.
// In: place() asks store_find for a longer prefix than the slots hold and starts store_load; the request sits in loading_
// (its slot neither free nor active) until store_finish_loads restores the snapshot and makes it active.
#include "xenithium/core/batch_engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace xenithium::core {

namespace {
constexpr int kBlockPages = kKvBlockTokens / kKvPageTokens;
constexpr int64_t kStoreGain = 1024;  // tokens a load must save over the slots' own prefix
double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
size_t sum(const std::vector<size_t> &v) { return std::accumulate(v.begin(), v.end(), size_t{0}); }
}  // namespace

void BatchEngine::store_open() {
  if (cfg_.kv_store_dir.empty()) return;
  auto off = [](const char *why) { std::fprintf(stderr, "engine: KV store off: %s\n", why); };
  if (!pc_on_) return off("it needs the prefix cache");
  if (cfg_.kv_store_layout.empty()) return off("the model folder has no weights id");
  if (m_.snap_align() % kKvPageTokens != 0) return off("the model's snapshots are not at page boundaries");
  auto shape = m_.store_shape();
  if (!shape) return off("this model has no support for it");
  store_shape_ = std::move(*shape);
  KvStoreConfig c;
  c.dir = cfg_.kv_store_dir;
  c.disk_gib = cfg_.kv_store_disk_gib;
  c.ram_gib = cfg_.kv_store_ram_gib;
  c.days = cfg_.kv_store_days;
  c.agent_days = cfg_.kv_store_agent_days;
  c.model = cfg_.model.name;
  c.layout = cfg_.kv_store_layout + "\n" + store_shape_.layout + "\nstrict " + std::to_string(int(m_.prefix_strict())) + "\nalign " +
             std::to_string(m_.snap_align()) + "\nlive " + std::to_string(int(cfg_.prefix_live)) + "\n";
  for (const size_t b : store_shape_.page_bytes) c.layout += "page " + std::to_string(b) + "\n";
  for (const size_t b : store_shape_.state_bytes) c.layout += "state " + std::to_string(b) + "\n";
  c.layout += "meta " + std::to_string(store_shape_.meta_bytes) + "\n";
  try {
    store_ = std::make_unique<KvStore>(c);
  } catch (const std::exception &e) {
    return off(e.what());
  }
  const KvStoreStats st = store_->stats();
  std::fprintf(stderr, "engine: KV store on: %s, %llu chats of this layout; limits %.0f GiB of disk, %.0f GiB of RAM, %.0f days; %.1f KiB per token, %.1f MiB per state\n",
               c.dir.c_str(), static_cast<unsigned long long>(st.chats), c.disk_gib, c.ram_gib, c.days,
               static_cast<double>(sum(store_shape_.page_bytes)) / kKvPageTokens / 1024, static_cast<double>(sum(store_shape_.state_bytes)) / 1048576);
}

const std::vector<int32_t> &BatchEngine::store_names(const std::vector<int32_t> &tokens, std::vector<int32_t> &buf) const {
  if (std::none_of(tokens.begin(), tokens.end(), [V = m_.vocab()](int32_t t) { return t >= V; })) return tokens;
  buf.resize(tokens.size());
  return m_.content_ids(tokens.data(), static_cast<int64_t>(tokens.size()), buf.data()) ? buf : tokens;
}

void BatchEngine::store_prepare(Submit &s) {
  store_->refresh();
  std::vector<int32_t> buf;
  const std::vector<int32_t> &T = store_names(s.prompt, buf);
  const auto media = std::find_if(T.begin(), T.end(), [V = m_.vocab()](int32_t t) { return t >= V; });
  s.store_end = media == T.end() ? std::numeric_limits<int64_t>::max() : media - T.begin();
  s.chain = std::make_unique<KvChain>();
  s.chain->extend(T, media - T.begin());
}

int64_t BatchEngine::store_blocks(Req &r, const std::vector<int32_t> &tokens, int64_t end) {
  std::vector<int32_t> buf;
  const std::vector<int32_t> &T = store_names(tokens, buf);
  const bool strict = m_.prefix_strict();
  const int cards = static_cast<int>(store_shape_.page_bytes.size());
  const size_t bytes = sum(store_shape_.page_bytes) * kBlockPages;
  r.chain->extend(T, end);  // (a resumed request's prompt holds its output too)
  std::function<void()> fence;
  // a strict key holds the token after the block: at the end of the prompt it is the first output token (store_commit)
  while (r.stored_to + kKvBlockTokens <= end && (!strict || r.stored_to + kKvBlockTokens < static_cast<int64_t>(T.size()))) {
    const int64_t e = r.stored_to + kKvBlockTokens;
    const KvKey key = kv_block_key(*r.chain, e, r.tier, strict ? T[static_cast<size_t>(e)] : -1);
    if (!store_->has(key)) {
      if (!fence) fence = m_.store_fence(r.slot);
      std::vector<std::vector<StepModel::StoreRun>> runs;
      for (int c = 0; c < cards; ++c) runs.push_back(m_.store_runs(c, r.slot, static_cast<int>(r.stored_to / kKvPageTokens), kBlockPages));
      auto fill = [this, runs = std::move(runs), fence](char *to) {
        fence();
        for (size_t c = 0; c < runs.size(); ++c) {
          m_.store_read(static_cast<int>(c), runs[c], to);
          to += store_shape_.page_bytes[c] * kBlockPages;
        }
      };
      if (!store_->save(r.slot, key, bytes, std::move(fill), r.params.agent)) break;  // the disk is behind or full: again after the next call
    }
    r.stored_to = e;
  }
  return r.stored_to;
}

void BatchEngine::store_commit(Req &r) {
  if (!store_ || !r.chain || r.slot < 0) return;
  // the sequence: the submitted prompt and every emitted token, or the prompt it was still reading
  std::vector<int32_t> seq(r.prompt.begin(), r.prompt.begin() + static_cast<std::ptrdiff_t>(r.prefilled == r.prompt.size() ? r.prompt_len : r.prompt.size()));
  if (r.prefilled == r.prompt.size()) seq.insert(seq.end(), r.out.begin(), r.out.end());
  std::vector<int32_t> buf;
  const std::vector<int32_t> &T = store_names(seq, buf);
  const bool strict = m_.prefix_strict();
  if (r.forget) {  // its blocks went out while it read its prompt
    std::vector<KvKey> mine;
    for (int64_t e = kKvBlockTokens; e <= r.stored_to; e += kKvBlockTokens) mine.push_back(kv_block_key(*r.chain, e, r.tier, strict ? T[static_cast<size_t>(e)] : -1));
    store_->drop(mine);
    r.stored_to = 0;
    return;
  }
  if (r.pc_dropped) return;
  const auto &snaps = pc_[static_cast<size_t>(r.slot)].snaps;
  std::vector<const Snap *> from;
  for (const Snap &s : snaps)
    if (s.pos >= kKvBlockTokens && s.pos <= r.store_end && s.pos <= static_cast<int64_t>(r.prefilled) &&
        (!strict || (s.pos < static_cast<int64_t>(T.size()) && s.pos < r.store_end)))
      from.push_back(&s);
  if (from.empty()) return;
  r.stored_to = 0;  // some can be gone since: deleted with the chat that shared them, or not written
  const int64_t have = store_blocks(r, T, from.back()->pos);
  std::erase_if(from, [&](const Snap *s) { return s->pos / kKvBlockTokens * kKvBlockTokens > have; });
  KvStore::Commit m;
  m.session = r.params.session_id;
  m.agent = r.params.agent;
  m.tokens = static_cast<int64_t>(T.size());
  m.tier = r.tier;
  m.next_matters = strict;
  std::vector<StepModel::StoreState> states;
  for (const Snap *s : from) {
    m.states.push_back({.pos = s->pos, .tier = r.tier, .min_prompt = s->min_prompt, .mark = s->mark,
                        .key = kv_state_key(*r.chain, s->pos, r.tier, strict ? T[static_cast<size_t>(s->pos)] : -1)});
    states.push_back(m_.store_state(s->id));
  }
  if (m.states.empty()) return;
  const std::vector<size_t> missing = store_->commit(*r.chain, T, m);
  if (missing.empty()) return;
  const std::function<void()> fence = m_.store_fence(r.slot);
  for (const size_t i : missing) {
    // its bytes: the meta, then per card the snapshot and the pages between the last whole block and its position
    const int64_t pos = m.states[i].pos, whole = pos / kKvBlockTokens * kKvBlockTokens;
    const int tail = static_cast<int>((pos - whole) / kKvPageTokens);
    std::vector<std::vector<StepModel::StoreRun>> runs;
    size_t bytes = store_shape_.meta_bytes;
    for (size_t c = 0; c < store_shape_.page_bytes.size(); ++c) {
      runs.push_back(tail > 0 ? m_.store_runs(static_cast<int>(c), r.slot, static_cast<int>(whole / kKvPageTokens), tail) : std::vector<StepModel::StoreRun>{});
      bytes += store_shape_.state_bytes[c] + static_cast<size_t>(tail) * store_shape_.page_bytes[c];
    }
    store_->save(r.slot, m.states[i].key, bytes, [this, st = states[i], runs = std::move(runs), tail, fence](char *to) {
      st.wait();
      if (tail > 0) fence();
      if (st.meta.size() != store_shape_.meta_bytes) throw std::logic_error("KV store: a state's meta has another size");
      std::memcpy(to, st.meta.data(), st.meta.size());
      to += st.meta.size();
      for (size_t c = 0; c < runs.size(); ++c) {
        std::memcpy(to, st.host[c], store_shape_.state_bytes[c]);
        to += store_shape_.state_bytes[c];
        if (tail > 0) m_.store_read(static_cast<int>(c), runs[c], to);
        to += static_cast<size_t>(tail) * store_shape_.page_bytes[c];
      }
    }, r.params.agent);
  }
}

void BatchEngine::store_settle(int slot) {
  if (store_) store_->settle(m_.kv_fork_shares() ? -1 : slot);  // shared pages: another slot's copies may read them
}

std::optional<KvHit> BatchEngine::store_find(const std::vector<int32_t> &tokens, const KvChain &chain, int tier, int64_t more_than) const {
  std::vector<int32_t> buf;
  const std::vector<int32_t> &T = store_names(tokens, buf);
  const int64_t TN = static_cast<int64_t>(T.size()), al = std::max(1, m_.snap_align()), chunk = std::max(1, m_.prefill_chunk());
  // the rules of pc_find for a snapshot
  return store_->find(chain, T, tier, m_.prefix_strict(), [&](const KvState &s) {
    return s.pos >= more_than + kStoreGain && s.pos >= cfg_.prefix_min_tokens && s.pos < TN && TN >= s.min_prompt &&
           (TN - s.pos >= al || s.pos == (TN - 1) / chunk * chunk);
  });
}

std::unique_ptr<BatchEngine::Loading> BatchEngine::store_load(int slot, const KvHit &hit) {
  StepModel::StoreState st = m_.store_state_new();
  while (st.id < 0) {
    if (!pc_free_one(slot, true)) return nullptr;
    st = m_.store_state_new();
  }
  const size_t cards = store_shape_.page_bytes.size();
  const int64_t whole = hit.state.pos / kKvBlockTokens * kKvBlockTokens;
  const int tail = static_cast<int>((hit.state.pos - whole) / kKvPageTokens);
  // the pages' last kernels (the slot's sequence before this one) end first
  const std::function<void()> fence = m_.store_fence(slot);
  std::vector<KvStore::Place> place;
  for (size_t i = 0; i < hit.blocks.size(); ++i) {
    std::vector<std::vector<StepModel::StoreRun>> runs;
    for (size_t c = 0; c < cards; ++c) runs.push_back(m_.store_runs(static_cast<int>(c), slot, static_cast<int>(i) * kBlockPages, kBlockPages));
    place.push_back([this, runs = std::move(runs), fence](const char *from) {
      fence();
      for (size_t c = 0; c < runs.size(); ++c) {
        m_.store_write(static_cast<int>(c), runs[c], from);
        from += store_shape_.page_bytes[c] * kBlockPages;
      }
    });
  }
  std::vector<std::vector<StepModel::StoreRun>> runs;
  for (size_t c = 0; c < cards; ++c)
    runs.push_back(tail > 0 ? m_.store_runs(static_cast<int>(c), slot, static_cast<int>(whole / kKvPageTokens), tail) : std::vector<StepModel::StoreRun>{});
  auto l = std::make_unique<Loading>();
  auto place_state = [this, st, runs = std::move(runs), tail, fence, meta = l->meta](const char *from) {
    st.wait();
    fence();
    meta->assign(from, store_shape_.meta_bytes);
    from += store_shape_.meta_bytes;
    for (size_t c = 0; c < runs.size(); ++c) {
      std::memcpy(st.host[c], from, store_shape_.state_bytes[c]);
      from += store_shape_.state_bytes[c];
      if (tail > 0) m_.store_write(static_cast<int>(c), runs[c], from);
      from += static_cast<size_t>(tail) * store_shape_.page_bytes[c];
    }
  };
  l->state = hit.state;
  l->slot = slot;
  l->snap = st.id;
  l->t0 = clock::now();
  l->load = store_->load(hit, sum(store_shape_.page_bytes) * kBlockPages, store_shape_.meta_bytes + sum(store_shape_.state_bytes) + static_cast<size_t>(tail) * sum(store_shape_.page_bytes),
                         std::move(place), std::move(place_state), [this] {
                           {
                             std::lock_guard<std::mutex> lk(mu_);
                             store_event_ = true;
                           }
                           cv_.notify_one();
                         });
  return l;
}

std::unique_ptr<BatchEngine::Req> BatchEngine::store_unload(size_t i) {
  const std::unique_ptr<Loading> l = std::move(loading_[i]);
  loading_.erase(loading_.begin() + static_cast<std::ptrdiff_t>(i));
  l->load->cancel();
  m_.snap_free(l->snap);
  pc_evict(l->slot, false);
  free_slots_.push_back(l->slot);
  l->req->slot = -1;
  return std::move(l->req);
}

void BatchEngine::store_finish_loads() {
  for (size_t i = 0; i < loading_.size();) {
    const KvLoad::State state = loading_[i]->load->state();
    if (state == KvLoad::State::running) {
      ++i;
      continue;
    }
    if (state == KvLoad::State::failed) {  // the store forgot the bad file: a shorter prefix, or the whole prompt
      std::fprintf(stderr, "engine: KV store: a load failed, its request looks for its prefix again\n");
      resume_.push_front(store_unload(i));
      std::lock_guard<std::mutex> lk(stats_mu_);
      stats_.waiting++;
      stats_.running = static_cast<uint32_t>(running_now());
      continue;
    }
    {
      const PhaseScope restoring(*this, LoopClock::Phase::restore);
      m_.store_state_meta(loading_[i]->snap, *loading_[i]->meta);
      m_.snap_restore(loading_[i]->slot, loading_[i]->snap);  // (a throw leaves it in loading_: fail_active ends it)
    }
    const std::unique_ptr<Loading> l = std::move(loading_[i]);
    loading_.erase(loading_.begin() + static_cast<std::ptrdiff_t>(i));
    Req &r = *l->req;
    pc_[static_cast<size_t>(l->slot)].snaps.push_back({l->state.pos, l->snap, true, l->state.min_prompt});
    ++pc_count_;
    r.prefilled = static_cast<size_t>(l->state.pos);
    r.pos = l->state.pos;
    if (!r.resumed) r.cached = r.prefilled, r.source = l->load->source();
    m_.note_prompt(l->slot, static_cast<int64_t>(r.prompt.size()), l->state.pos);
    m_.note_restored(l->slot, r.prompt.data(), l->state.pos);
    m_.steer_begin(l->slot, r.id, r.params, r.resumed ? std::span<const int32_t>(r.out) : std::span<const int32_t>());
    const double s = seconds_since(l->t0);
    std::fprintf(stderr, "engine: KV store: %lld tokens (%.2f GiB) from %s to slot %d in %.2f s\n", static_cast<long long>(l->state.pos),
                 static_cast<double>(l->load->bytes()) / 1073741824.0, cache_source_name(l->load->source()), l->slot, s);
    active_.push_back(std::move(l->req));
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.prefix_hits += static_cast<uint64_t>(l->state.pos);
    stats_.prefix_restores++;
    stats_.running = static_cast<uint32_t>(running_now());
  }
}

int64_t BatchEngine::admit_reserve(const Req &r) const {
  const int64_t P = std::max(1, m_.kv_page_tokens());
  const int64_t most = std::min(m_.capacity(), static_cast<int64_t>(r.prompt_len) + std::min(r.params.max_tokens, cfg_.kv_admit_reply));
  return std::max<int64_t>(0, (most + P - 1) / P * P - m_.kv_held_tokens(r.slot));
}

void BatchEngine::store_stop() {
  while (!loading_.empty()) store_unload(loading_.size() - 1);
  for (const auto &r : active_) store_commit(*r);
  store_->settle(-1);
}

// ---- sessions ----

std::vector<SessionInfo> BatchEngine::sessions() const {
  if (store_) store_->refresh();  // chats of other servers
  std::vector<SessionInfo> v = store_ ? store_->sessions() : std::vector<SessionInfo>{};
  std::lock_guard<std::mutex> lk(stats_mu_);
  for (const SessionInfo &c : sessions_pub_) {
    const auto it = std::find_if(v.begin(), v.end(), [&](const SessionInfo &s) { return s.id == c.id; });
    if (it == v.end()) {  // not on disk (yet), or no store
      v.push_back(c);
      continue;
    }
    it->level = CacheSource::cards;
    it->tokens = std::max(it->tokens, c.tokens);
    it->agent = it->agent && c.agent;
    if (c.last_used_at_ms > it->last_used_at_ms) it->expires_at_ms += c.last_used_at_ms - it->last_used_at_ms, it->last_used_at_ms = c.last_used_at_ms;
  }
  std::stable_sort(v.begin(), v.end(), [](const SessionInfo &a, const SessionInfo &b) { return a.last_used_at_ms > b.last_used_at_ms; });
  return v;
}

bool BatchEngine::delete_session(const std::string &id) {
  if (id.empty()) return false;
  if (store_) store_->refresh();
  bool known = store_ && store_->erase_session(id);
  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    known |= std::any_of(sessions_pub_.begin(), sessions_pub_.end(), [&](const SessionInfo &s) { return s.id == id; });
    std::erase_if(sessions_pub_, [&](const SessionInfo &s) { return s.id == id; });
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    forgets_.push_back(id);
  }
  cv_.notify_one();
  return known;
}

// On the step thread: the slots' copies go, and what still runs for these sessions leaves none.
void BatchEngine::store_forgets(const std::vector<std::string> &ids) {
  auto hit = [&](const std::string &s) { return !s.empty() && std::find(ids.begin(), ids.end(), s) != ids.end(); };
  for (auto &r : active_) r->forget |= hit(r->params.session_id);
  for (auto &r : resume_) r->forget |= hit(r->params.session_id);
  for (auto &l : loading_) l->req->forget |= hit(l->req->params.session_id);
  for (Submit &s : waiting_) s.forget |= hit(s.params.session_id);
  const std::vector<int> parked(free_slots_.begin(), free_slots_.end());
  for (int s : parked)
    if (hit(pc_[static_cast<size_t>(s)].session)) pc_evict(s, false);
  if (store_)
    for (const std::string &id : ids) store_->erase_session(id);  // a commit made since delete_session
  pc_stats();
}

}  // namespace xenithium::core
