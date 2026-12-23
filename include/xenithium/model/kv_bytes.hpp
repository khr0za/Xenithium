// Xenithium · a slot's cache as plain bytes, for the KV store (core/kv_store.hpp): where its pages lie on a card, and a
// snapshot's host buffers. Host-only types that the models and core::StepModel share.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/model/kv_pages.hpp"

namespace xenithium::model {

struct KvRun {  // device memory
  void *dev = nullptr;
  size_t bytes = 0;
};

// Appends the slot's logical pages [page0, page0 + n) of one paged buffer, neighbours joined.
inline void add_page_runs(std::vector<KvRun> &out, void *base, size_t page_bytes, const KvPages &pages, int slot, int page0, int n) {
  if (!base || page_bytes == 0) return;
  for (int i = 0; i < n; ++i) {
    char *p = static_cast<char *>(base) + static_cast<size_t>(pages.page(slot, page0 + i)) * page_bytes;
    if (i > 0 && static_cast<char *>(out.back().dev) + out.back().bytes == p) out.back().bytes += page_bytes;
    else out.push_back({p, page_bytes});
  }
}

// A snapshot's bytes outside the cards. The buffers stay as long as a copy of `hold` lives, also when the snapshot is
// freed meanwhile.
struct SnapBytes {
  int id = -1;                 // -1: none (every snapshot in use)
  std::string meta;            // the host's part of the state: it says how to read the bytes, so both are of one save
  std::vector<char *> host;    // [card]
  std::function<void()> wait;  // any thread: returns when the buffers may be read (or written, for a new one)
  std::shared_ptr<void> hold;
};

}  // namespace xenithium::model
