// Xenithium · Byte-level BPE prefix respelling (Basalt prefix_anchor).
//
// When a new prompt shares a long raw byte prefix with a cached token sequence, a BPE merge
// across the boundary between the shared prefix and the new suffix can change the last 1..2
// tokens of the shared prefix and cause a prefix-cache miss or drop below snap_align().
//
// prefix_anchor decodes the cached prefix to byte offsets, finds the longest token-aligned
// byte boundary inside the incoming prompt text, keeps the exact cached prefix tokens [0, k),
// re-encodes only the suffix bytes starting at byte_end[k], and verifies exact byte-for-byte
// round-trip identity before accepting the respelling.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xenithium::core {

struct PrefixAnchorCodec {
  // Append raw bytes for token `id` to `out` (including special token text when skip_special=false).
  std::function<void(int32_t id, std::string &out)> decode_piece;
  // Encode a raw text suffix to token ids.
  std::function<std::vector<int32_t>(std::string_view text)> encode;
  // Optional: true if token `id` is a special/control token (never split across or fabricate).
  std::function<bool(int32_t id)> is_special;
};

struct PrefixAnchorResult {
  std::vector<int32_t> tokens;
  size_t anchored_tokens = 0;  // leading tokens copied from the cached anchor
  size_t original_lcp = 0;     // token-level LCP before respelling
  bool respelled = false;      // true iff tokens changed and strictly improved LCP
};

namespace detail {

inline size_t token_lcp(const std::vector<int32_t> &a, const std::vector<int32_t> &b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

inline size_t byte_lcp(std::string_view a, std::string_view b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

inline constexpr size_t kPrefixAnchorHeadBytes = 32;

inline uint64_t prefix_head_hash(std::string_view text) {
  const size_t n = std::min<size_t>(text.size(), kPrefixAnchorHeadBytes);
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint8_t>(text[i]);
    h *= 0x100000001b3ull;
  }
  return h;
}

inline std::string decode_all(const PrefixAnchorCodec &codec, const std::vector<int32_t> &ids) {
  std::string out;
  for (int32_t id : ids) codec.decode_piece(id, out);
  return out;
}

}  // namespace detail

// Try to respell `prompt_tokens` (whose raw text is `prompt_text`) against a single cached
// `anchor_tokens` sequence. Only accepts a respelling when:
//   - anchored_tokens >= min_anchor_tokens and strictly exceeds original token LCP;
//   - at least 1 byte / 1 token remains in the suffix;
//   - no special token is corrupted or altered;
//   - decoding the respelled token sequence reproduces `prompt_text` byte-for-byte.
inline PrefixAnchorResult prefix_anchor_respell(const PrefixAnchorCodec &codec, std::string_view prompt_text,
                                                const std::vector<int32_t> &prompt_tokens,
                                                const std::vector<int32_t> &anchor_tokens,
                                                size_t min_anchor_tokens = 1, size_t snap_align = 1) {
  PrefixAnchorResult res;
  res.tokens = prompt_tokens;
  res.original_lcp = detail::token_lcp(prompt_tokens, anchor_tokens);
  res.anchored_tokens = res.original_lcp;
  if (!codec.decode_piece || !codec.encode || prompt_text.empty() || prompt_tokens.empty() || anchor_tokens.empty())
    return res;

  // Decode anchor token-by-token, stopping as soon as decoded bytes diverge from prompt_text.
  std::string piece;
  size_t byte_off = 0;
  size_t best_k = 0;
  size_t best_byte_off = 0;
  for (size_t i = 0; i < anchor_tokens.size(); ++i) {
    piece.clear();
    codec.decode_piece(anchor_tokens[i], piece);
    if (byte_off + piece.size() > prompt_text.size()) break;
    if (prompt_text.compare(byte_off, piece.size(), piece) != 0) break;
    byte_off += piece.size();
    // Leave at least one byte for the suffix so at least one prompt token remains to prefill.
    if (byte_off < prompt_text.size()) {
      best_k = i + 1;
      best_byte_off = byte_off;
    } else {
      break;
    }
  }

  if (best_k < min_anchor_tokens || best_k <= res.original_lcp) return res;

  // If snap_align > 1, try the exact boundary first; if that fails byte verification or produces
  // an empty suffix, also try stepping back to the highest aligned boundary above original_lcp.
  auto try_split = [&](size_t k, size_t split_byte) -> bool {
    if (k <= res.original_lcp || k < min_anchor_tokens || split_byte == 0 || split_byte >= prompt_text.size())
      return false;
    const std::string_view suffix_text = prompt_text.substr(split_byte);
    std::vector<int32_t> suffix_ids = codec.encode(suffix_text);
    if (suffix_ids.empty()) return false;
    // Verify lossless byte round-trip on the suffix (prefix already verified against prompt_text).
    const std::string suffix_roundtrip = detail::decode_all(codec, suffix_ids);
    if (suffix_roundtrip != suffix_text) return false;
    // Also ensure the full original prompt decodes identically to prompt_text before claiming parity.
    if (detail::decode_all(codec, prompt_tokens) != prompt_text) return false;
    // Ensure special-token counts match so no control token was fabricated or lost.
    if (codec.is_special) {
      size_t orig_sp = 0, new_sp = 0;
      for (int32_t t : prompt_tokens) orig_sp += codec.is_special(t) ? 1 : 0;
      for (size_t i = 0; i < k; ++i) new_sp += codec.is_special(anchor_tokens[i]) ? 1 : 0;
      for (int32_t t : suffix_ids) new_sp += codec.is_special(t) ? 1 : 0;
      if (orig_sp != new_sp) return false;
    }
    res.tokens.clear();
    res.tokens.reserve(k + suffix_ids.size());
    res.tokens.insert(res.tokens.end(), anchor_tokens.begin(), anchor_tokens.begin() + static_cast<std::ptrdiff_t>(k));
    res.tokens.insert(res.tokens.end(), suffix_ids.begin(), suffix_ids.end());
    res.anchored_tokens = k;
    res.respelled = true;
    return true;
  };

  if (try_split(best_k, best_byte_off)) return res;

  if (snap_align > 1) {
    const size_t aligned_k = (best_k / snap_align) * snap_align;
    if (aligned_k > res.original_lcp && aligned_k >= min_anchor_tokens && aligned_k < best_k) {
      size_t aligned_bytes = 0;
      for (size_t i = 0; i < aligned_k; ++i) {
        piece.clear();
        codec.decode_piece(anchor_tokens[i], piece);
        aligned_bytes += piece.size();
      }
      try_split(aligned_k, aligned_bytes);
    }
  }
  return res;
}

// Thread-safe LRU anchor registry for server prepare threads: remembers recent prompt prefixes
// (with their first 128-byte hash for O(1) bucket lookup) and respells incoming prompts when a
// boundary BPE merge would otherwise break a cached prefix hit.
class PrefixAnchorCache {
 public:
  explicit PrefixAnchorCache(size_t max_entries = 64) : max_entries_(std::max<size_t>(1, max_entries)) {}

  void record(std::string_view prompt_text, const std::vector<int32_t> &tokens, size_t prefix_len = 0) {
    if (prompt_text.empty() || tokens.empty()) return;
    const size_t keep = prefix_len > 0 && prefix_len <= tokens.size() ? prefix_len : tokens.size();
    const uint64_t h = detail::prefix_head_hash(prompt_text);
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->head_hash == h && it->tokens.size() == keep &&
          std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
        Entry e = std::move(*it);
        entries_.erase(it);
        entries_.push_back(std::move(e));
        return;
      }
    }
    if (entries_.size() >= max_entries_) entries_.pop_front();
    Entry e;
    e.head_hash = h;
    e.head_bytes.assign(prompt_text.data(), std::min<size_t>(prompt_text.size(), detail::kPrefixAnchorHeadBytes));
    e.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(keep));
    entries_.push_back(std::move(e));
  }

  PrefixAnchorResult respell(const PrefixAnchorCodec &codec, std::string_view prompt_text,
                             const std::vector<int32_t> &prompt_tokens, size_t min_anchor_tokens = 1,
                             size_t snap_align = 1) const {
    PrefixAnchorResult best;
    best.tokens = prompt_tokens;
    if (prompt_text.empty() || prompt_tokens.empty()) return best;
    const uint64_t h = detail::prefix_head_hash(prompt_text);
    std::vector<std::vector<int32_t>> cands;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->head_hash != h) continue;
        const size_t cmp = std::min(it->head_bytes.size(), prompt_text.size());
        if (prompt_text.compare(0, cmp, it->head_bytes, 0, cmp) == 0) cands.push_back(it->tokens);
      }
    }
    for (const auto &anchor : cands) {
      PrefixAnchorResult cand = prefix_anchor_respell(codec, prompt_text, prompt_tokens, anchor, min_anchor_tokens, snap_align);
      if (cand.respelled && (!best.respelled || cand.anchored_tokens > best.anchored_tokens)) best = std::move(cand);
    }
    return best;
  }

  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
  }

 private:
  struct Entry {
    uint64_t head_hash = 0;
    std::string head_bytes;
    std::vector<int32_t> tokens;
  };
  size_t max_entries_;
  mutable std::mutex mu_;
  std::deque<Entry> entries_;
};

}  // namespace xenithium::core
