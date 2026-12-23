// Changed by khr0za.
// nemochonk's side of the KV store (core/kv_store.hpp): a slot's KV rows and snapshots as plain bytes. One KV head: every
// card holds the same rows, so a file has the first card's, and a load writes them to all cards.
//
// The drafter's row of position p depends on token p + 1. So a block's last drafter row belongs to the chat that
// wrote the block first, and another chat that goes on with another token there gets it too. It changes a draft at most:
// the drafter's row before a restored position is computed again (Model::prefill), and drafts never change an answer.
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/arch/nemochonk/model.hpp"

namespace xenithium::arch::nemochonk {

namespace {
// A run of the store's names pages of a slot, not an address: the slot can move until the copy runs (KvPins).
model::KvRun name_run(int slot, int page, size_t bytes) {
  return {reinterpret_cast<void *>((static_cast<uintptr_t>(slot) + 1) << 40 | static_cast<uintptr_t>(page)), bytes};
}
int slot_of(const model::KvRun &r) { return static_cast<int>(reinterpret_cast<uintptr_t>(r.dev) >> 40) - 1; }
int64_t page_of(const model::KvRun &r) { return static_cast<int64_t>(reinterpret_cast<uintptr_t>(r.dev) & ((uintptr_t{1} << 40) - 1)); }
}  // namespace

size_t Model::kv_page_bytes() const {
  size_t row = 0;
  for (const KvBuf &b : kv_bufs_[0]) row += b.row_bytes;
  return row * static_cast<size_t>(KvExtents::kPage);
}

std::string Model::store_layout() const {
  std::string s = "nemochonk cards " + std::to_string(nc_) + " rows";
  for (const KvBuf &b : kv_bufs_[0]) s += " " + std::to_string(b.row_bytes) + (b.mtp ? "m" : "");
  return s + "\nimages 1";  // raise it when the encoder computes other rows
}

std::vector<model::KvRun> Model::store_runs(int card, int slot, int page0, int n) const {
  if (card != 0 || n <= 0) return {};
  return {name_run(slot, page0, static_cast<size_t>(n) * kv_page_bytes())};
}

template <class F>
void Model::with_runs(const std::vector<model::KvRun> &named, F &&copy) {
  size_t at = 0;
  for (const model::KvRun &r : named) {
    pins_->with(slot_of(r), [&](int64_t base) {
      const size_t rows = r.bytes / kv_page_bytes() * static_cast<size_t>(KvExtents::kPage), first = static_cast<size_t>((base + page_of(r)) * KvExtents::kPage);
      copy(at, [&](int card) {
        std::vector<model::KvRun> v;
        for (const KvBuf &b : kv_bufs_[static_cast<size_t>(card)]) v.push_back({b.at + first * b.row_bytes, rows * b.row_bytes});
        return v;
      });
    });
    at += r.bytes;
  }
}

void Model::store_read(const std::vector<model::KvRun> &from, char *to) {
  with_runs(from, [&](size_t at, auto &&runs) { side_copy_->read(0, runs(0), to + at); });
}

void Model::store_write(const std::vector<model::KvRun> &to, const char *from) {
  with_runs(to, [&](size_t at, auto &&runs) {
    for (int c = 0; c < nc_; ++c) side_copy_->write(c, runs(c), from + at);
  });
}

model::SnapBytes Model::snap_bytes_of(int id) {
  const SnapEntry &r = snaps_.at(static_cast<size_t>(id));
  model::SnapBytes b{.id = id, .meta = {reinterpret_cast<const char *>(&r.pos), sizeof r.pos}, .host = {}, .wait = [] {}, .hold = r.lease};  // (snap_save and snap_restore wait for their copies)
  for (int c = 0; c < nc_; ++c) b.host.push_back(reinterpret_cast<char *>(r.host_buf[c]));
  return b;
}

model::SnapBytes Model::snap_new() {
  const int id = snap_slot();
  if (id < 0) return {};
  snaps_[static_cast<size_t>(id)].used = true;
  return snap_bytes_of(id);
}

void Model::snap_set_meta(int id, const std::string &meta) {
  SnapEntry &r = snaps_.at(static_cast<size_t>(id));
  if (meta.size() != sizeof r.pos) throw std::logic_error("nemochonk: a stored snapshot of another layout");
  std::memcpy(&r.pos, meta.data(), sizeof r.pos);
}

}  // namespace xenithium::arch::nemochonk
