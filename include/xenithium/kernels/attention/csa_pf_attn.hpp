// Xenithium · DeepSeek-V4.1 CSA prefill attention for groups of four rows that share one merged list of compressed keys.
#pragma once

#include <cstdint>

#include "xenithium/kernels/attention/csa.hpp"

namespace xenithium::kernels {

inline constexpr int kCsaPfGroupRows = 4;  // rows per group

// One launch: rows = groups x 4, at positions pos_out .. pos_out + rows - 1 of one slot.
struct CsaPfGroups {
  int hq = 0;                           // this card's q heads, a multiple of 8
  int card = 0;
  int ratio = 0;                        // compressed-row ratio of the layer (> 0)
  int rows = 0;                         // a multiple of 4
  int pos_out = 0;                      // position of row 0
  int pos_batch = 0;                    // position of win_batch's row 0; older window rows come from win_ring
  int slot = 0;
  int ring_rows = kCsaRing;
  const csa_bf16 *win_ring = nullptr;   // [slots][ring_rows][512]
  const csa_bf16 *win_batch = nullptr;  // [batch rows][512]
  const float *yq = nullptr;            // [rows][hq][512] q before the rope
  csa_bf16 *ol = nullptr;               // [rows][hq][512] attended values after the inverse rope
  const int32_t *sel_n = nullptr;       // [rows] selected keys per row
  // The merged lists (csa_union_merge_esimd): group g of the launch reads list first_union + g.
  const int32_t *u_ids = nullptr;       // [lists][u_max_keys] ascending, padded to 64 keys
  const uint8_t *u_masks = nullptr;     // [lists][u_max_keys] bit r: row r of the group attends to the key
  const int32_t *u_counts = nullptr;    // [lists]
  int u_max_keys = 0;
  int first_union = 0;
};

sycl::event csa_pf_attn_groups(sycl::queue &q, const CsaShape &s, const CsaWeights &w, const CsaKv &kv, const CsaPfGroups &g);

}  // namespace xenithium::kernels
