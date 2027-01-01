// Xenithium · deepseek41 per-layer weight sets on the cards: the lagged mHC mixers, the CSA attention (core +
// compressor / indexer) and the n-gram add. Each set reads the dense store (the arch's dense plan, arch.cpp) and fills
// the kernels' weight structs per card and layer. The rope tables are not store tensors: CsaSet makes them on each card
// (alloc gives the memory; the model frees it).
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/attention/csa.hpp"
#include "xenithium/kernels/embed/engram.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/kernels/attention/csa_index.hpp"

namespace xenithium::arch::deepseek41 {

// Device memory for a set's own buffers: (card, bytes) -> pointer; the caller owns and frees it.
using SetAlloc = std::function<void *(int card, size_t bytes)>;

struct MhcSet {
  kernels::MhcShape shape;                                      // lag_pre = true (the lagged collapse)
  std::vector<std::vector<kernels::MhcWeights>> attn, ffn;      // [card][layer]: hc_attn_*, hc_ffn_*
  std::vector<std::vector<const float *>> attn_norm, ffn_norm;  // [card][layer]: fp32 [hidden]
  static MhcSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

struct CsaSet {
  kernels::CsaShape shape;                           // every layer's role, both ropes
  kernels::CsaShape local;                           // one card's heads, for a deferred prompt sum
  int positions = 0;                                 // rope table rows (the context)
  std::vector<std::vector<kernels::CsaWeights>> w;   // [card][layer]
  std::vector<std::vector<kernels::CsaIndexWeights>> iw;  // [card][layer]: set at the kv and index sources only
  kernels::CsaTp tp_of(int card) const {
    kernels::CsaTp t;
    t.cards = cards, t.card = card, t.rows_cap = kernels::kStepRows64;
    return t;
  }
  int cards = 2;
  static CsaSet from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, int positions, const SetAlloc &alloc);
  // The attn_output_b slices of a card's socket (cards 4s .. 4s + 3), [card][layer][rank in the socket]: the own entry is
  // w[card][layer].ob, the others are copies in this card's memory. Empty until copy_mate_ob.
  std::vector<std::vector<std::array<kernels::DenseWeights, 4>>> mate_ob;
  // Makes mate_ob for layers 0 .. layers - 1 of a TP8 set with int8 slices (mate_ob_layers says whether it fits). Each card
  // copies its own slice to pinned host memory and the mates' slices from there, so no card touches another card's memory.
  // For the load only: one thread, no other work on the queues.
  void copy_mate_ob(Fabric &fab, int layers, const SetAlloc &alloc);
  // A TP4 set's attn_q_b, attn_output_a and attn_output_b with all heads on every card, [card][layer]: w with those three
  // matrices whole. qb.w is null in a layer that join_cards did not get. Empty until join_cards.
  std::vector<std::vector<kernels::CsaWeights>> whole;
  // Makes `whole` for these layers from the cards' int8 slices, through pinned host memory. Returns the bytes per card. For
  // the load only: one thread, no other work on the queues.
  size_t join_cards(Fabric &fab, const std::vector<int> &layers, const SetAlloc &alloc);
};

struct EngramSet {
  kernels::EngramShape shape;
  std::vector<int> layers;                                // the table layers (1, 14), in order
  std::vector<std::vector<kernels::EngramWeights>> w;     // [card][table layer i]
  int index_of(int layer) const;                          // i of a table layer, -1 else
  static EngramSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

}  // namespace xenithium::arch::deepseek41
