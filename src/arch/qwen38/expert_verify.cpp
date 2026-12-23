// Xenithium · qwen38: the check of the routed experts' blobs outside the expert store (ModelOptions::verify_experts).
// A cold expert's blob is copied out of its pinned host place into a lent KV slot, an expert-cache slot, the prompt
// reads' stage or a layer-ahead fetch buffer, each copy in its card's own blob stride. A copy of the wrong length
// leaves a stale tail in the slot or reads past the source, wrong for that expert on that card only while it sits
// there. So every such copy is read back and hashed over the card's stride against the hash the store took when it
// packed the blob (ExpertStore::packed_hash).
#include <cstdint>
#include <vector>

#include "model_internal.hpp"

namespace xenithium::arch::qwen38 {

Model::RelocatedBlobs Model::verify_relocated_blobs() {
  RelocatedBlobs r;
  if (!experts_ || !opt_.moe_tp || !experts_->packed_hash(0, 0, 0))
    throw std::logic_error("qwen38 model: verify_relocated_blobs needs verify_experts under expert TP");
  if (pf_run_) throw std::logic_error("qwen38 model: verify_relocated_blobs while a prompt call is pending (its stage and fetch buffers are being written)");
  const int L = cfg_.layers, per = experts_->per_card();
  for (int c = 0; c < nc_; ++c) {  // every copy and table update in flight lands first
    fab_.copy(static_cast<size_t>(c)).wait();
    if (cards_[static_cast<size_t>(c)]->pf.side) cards_[static_cast<size_t>(c)]->pf.side->wait();
    fab_.compute(c).wait();
  }
  std::vector<uint8_t> back;
  // `at` on card c holds expert (layer, e)'s blob: its bytes over the card's stride hash to the store's.
  auto same = [&](int c, const uint8_t *at, int layer, int e) {
    back.resize(experts_->stride(c));
    fab_.compute(c).memcpy(back.data(), at, back.size()).wait();
    return blob_hash(back.data(), back.size()) == *experts_->packed_hash(c, layer, e);
  };
  for (int c = 0; c < nc_; ++c) {
    const Card &K = *cards_[static_cast<size_t>(c)];
    for (int k = 0; k < lend_n_; ++k) {  // the lent slots in use
      const auto &slot = lend_.slots()[static_cast<size_t>(k)];
      const auto [layer, e] = lend_cand_[static_cast<size_t>(k)];
      r.mismatches += same(c, lend_buf_[c][static_cast<size_t>(slot.buf)] + slot.off, layer, e) ? 0 : 1;
      r.lent += c == 0;
    }
    for (int s = 0; xc_ && s < xc_->slots(); ++s)  // the expert cache's filled slots
      if (const auto key = xc_->resident(s)) {
        r.mismatches += same(c, xc_slot_[c][static_cast<size_t>(s)], *key / per, *key % per) ? 0 : 1;
        r.cached += c == 0;
      }
    if (K.pf.moe.stage_cap > 0) {  // the stage as the last staged MoE left it: the last layer's (an empty list before any)
      std::vector<int32_t> list(static_cast<size_t>(K.pf.moe.stage_cap) + 1);
      fab_.compute(c).memcpy(list.data(), K.pf.moe.stage_list, list.size() * sizeof(int32_t)).wait();
      for (int slot = 0; slot < list[0]; ++slot) {
        r.mismatches += same(c, K.pf.moe.stage + static_cast<size_t>(slot) * K.pf.moe.stage_stride, L - 1, list[static_cast<size_t>(slot) + 1]) ? 0 : 1;
        r.staged += c == 0;
      }
    }
    // each fetch buffer as the last prompt call left it: the last layer it served, slot j = the j-th blob of that
    // layer's fetch list (a host place of the store's, found again among the layer's blobs; no list before a call)
    for (int b = 0; b < pf_bufs_ && pf_fetch_cap_ > 0; ++b) {
      const int layer = L - 1 - (L - 1 - b) % pf_bufs_;
      const auto &src = K.pf.hsrc[static_cast<size_t>(layer)];
      for (size_t j = 0; j < src.size(); ++j)
        for (int e = 0; e < per; ++e)
          if (experts_->where(layer, e, c) == src[j]) {
            r.mismatches += same(c, K.pf.fbuf[b] + j * experts_->stride(c), layer, e) ? 0 : 1;
            r.fetched += c == 0;
            break;
          }
    }
  }
  return r;
}

}  // namespace xenithium::arch::qwen38
