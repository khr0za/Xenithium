// Xenithium · GGUF IQ expert storage ("XIQ"): the types shared by the IQ expert kernels and stores.
// An expert's weights stay the GGUF super-blocks, bit for bit: one compute tile = 256 weights. MXFP4 down shards use native 32-weight blocks.
// Under TP each card holds 1/cards of the inner columns: its gate and up rows, and its k range of every down row.
// A card blob = [gate rows][up rows][down rows] at the offsets of IqBlobLayout.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace xenithium::kernels {

// XIQ identifiers are independent of GGML type numbers. Preserve the on-disk IDs.
enum class IqType : uint8_t {
  none = 0, iq2_xxs = 1, iq2_xs = 2, iq2_s = 3, iq3_xxs = 4, iq3_s = 5, iq4_xs = 6,
  iq1_s = 7, iq1_m = 8, q6_k = 9, q4_k = 10, mxfp4 = 11, q3_k = 12
};

// Bytes of a full 256-weight compute tile. Zero for none.
constexpr int iq_block_bytes(IqType t) {
  switch (t) {
    case IqType::iq2_xxs: return 66;
    case IqType::iq2_xs: return 74;
    case IqType::iq2_s: return 82;
    case IqType::iq3_xxs: return 98;
    case IqType::iq3_s: return 110;
    case IqType::iq4_xs: return 136;
    case IqType::iq1_s: return 50;
    case IqType::iq1_m: return 56;
    case IqType::q3_k: return 110;  // GGML type 11, independent of the XIQ enum
    case IqType::q6_k: return 210;
    case IqType::q4_k: return 144;
    case IqType::mxfp4: return 8 * 17;  // eight GGML blocks of 32 weights
    case IqType::none: return 0;
  }
  return 0;
}

constexpr int iq_native_weights(IqType t) { return t == IqType::mxfp4 ? 32 : 256; }
constexpr int iq_native_bytes(IqType t) { return t == IqType::mxfp4 ? 17 : iq_block_bytes(t); }

// One MoE layer's expert format, for one card of `cards` (TP: each card holds 1/cards of the inner columns).
struct IqBlobLayout {
  IqType gu = IqType::none, dn = IqType::none;  // gate and up have the same type
  int hidden = 0, inter = 0, cards = 2;
  size_t gate = 0, up = 0, down = 0;  // section offsets in a card blob (each a multiple of 64)
  size_t bytes = 0, stride = 0;  // payload; stride = bytes rounded up to 4 KiB
  // For 256-weight formats the down shard can overlap the next card.
  // Example: DeepSeek TP2 uses blocks 0..4 and 4..8. The shared block
  // meets zeros outside each card's live h interval. MXFP4 splits exactly.
  int dn_blocks = 0;  // override the natural native block count for a padded row
  int h_pad = 0;      // dn_k() - inter_c()
  bool compact_dn = false;  // card blob only. Mapped GGUF and CPU views always use whole native blocks.
  // The GPU indexes MXFP4 panels from the section offsets. Row sizes
  // remain native for the CPU, the K dimensions and the last partial tile.
  bool mx_gu = false, mx_dn = false;
  int inter_c() const { return inter / cards; }
  // Native GGUF block counts and offsets. MXFP4 needs no shared block
  // between cards when the split falls on a 32-weight boundary.
  int dn_nb() const { return dn_blocks ? dn_blocks : inter_c() / iq_native_weights(dn); }
  int dn_k() const { return dn_nb() * iq_native_weights(dn); }  // k of one card's part of a down row
  int dn_tiles() const { return (dn_k() + 255) / 256; }
  int dn_first(int card) const {
    const int f = card * inter_c() / iq_native_weights(dn);
    const int mx = inter / iq_native_weights(dn) - dn_nb();
    return f > mx ? mx : f;
  }
  // First live activation. For a compact MXFP4 shard this is always zero.
  int h_off(int card) const { return card * inter_c() - dn_first(card) * iq_native_weights(dn); }
  int gu_row_bytes() const { return hidden / 256 * iq_block_bytes(gu); }  // one gate or up row (k = hidden)
  int device_dn_row_bytes() const {
    // Two-byte first-group index, one fp16 per source block, 14 bytes per live group.
    return compact_dn ? 2 + 2 * dn_nb() + 14 * (inter_c() / 32) : dn_row_bytes();
  }
  int dn_byte_offset(int card) const { return dn_first(card) * iq_native_bytes(dn); }
  int dn_row_bytes() const { return dn_nb() * iq_native_bytes(dn); }  // one card's part of a down row
};

// Padded BF16 width for standalone IQ lists. Routed prefill uses
// moe_rows_sizes().h, which can hold just the live INT8 records.
inline int iq_h_cols(int inter_c) { return (inter_c + 255) / 256 * 256; }

// True when every card's inter / cards columns are inside its dn_nb() whole super-blocks of a down row (iq_tp_layout's
// requirement on inter): inter_c % 256 == 0 (GLM), 2 cards with inter_c % 256 == 128 (DeepSeek), or 4 cards with
// inter_c % 256 == 64 (DeepSeek: 576) or 128.
inline int iq_tp_dn_blocks(int inter, int cards) {
  const int ic = inter / cards;
  if (ic % 256 == 0) return ic / 256;
  int nb = ic / 256 + 1;
  const int total_sb = inter / 256;
  for (int c = 0; c < cards; ++c) {
    const int f = std::min(c * ic / 256, total_sb - nb);
    if (f < 0 || c * ic - f * 256 + ic > nb * 256) {
      ++nb;
      break;
    }
  }
  return nb;
}

inline bool iq_tp_split_ok(int inter, int cards) {
  if (cards < 1 || inter <= 0 || inter % 256 || inter % cards) return false;
  const int ic = inter / cards, nb = iq_tp_dn_blocks(inter, cards), total_sb = inter / 256;
  if (nb > total_sb) return false;
  for (int c = 0; c < cards; ++c) {
    const int f = std::min(c * ic / 256, total_sb - nb);
    if (f < 0 || c * ic - f * 256 < 0 || c * ic - f * 256 + ic > nb * 256) return false;
  }
  return true;
}

// Requirements: hidden % 256 == 0 and iq_tp_split_ok(inter, cards).
inline IqBlobLayout iq_tp_layout(int hidden, int inter, int cards, IqType gu, IqType dn, bool compact = false) {
  auto up64 = [](size_t v) { return (v + 63) / 64 * 64; };
  IqBlobLayout l;
  l.gu = gu;
  l.dn = dn;
  l.hidden = hidden;
  l.inter = inter;
  l.cards = cards;
  if (l.inter_c() % iq_native_weights(dn)) {
    l.dn_blocks = iq_tp_dn_blocks(inter, cards) * (256 / iq_native_weights(dn));
    l.h_pad = l.dn_k() - l.inter_c();
  }
  const size_t gu_bytes = size_t(l.inter_c()) * l.gu_row_bytes();
  l.gate = 0;
  l.up = up64(l.gate + gu_bytes);
  l.down = up64(l.up + gu_bytes);
  l.compact_dn = compact && inter == 2304 && (cards == 4 || cards == 8) && (dn == IqType::q3_k || dn == IqType::iq3_s);
  l.bytes = l.down + size_t(hidden) * l.device_dn_row_bytes();
  l.stride = (l.bytes + 4095) / 4096 * 4096;
  return l;
}

// Decode has kernels for whole pairs of tiles and for 1-, 3- and 5-tile shards.
inline bool iq_tp_down_runs(const IqBlobLayout &l) {
  const int n = l.dn_tiles();
  return iq_block_bytes(l.dn) && n > 0 && (n % 2 == 0 || n <= 5);
}

// ---- the shapes of the decode launches (moe_iq.cpp); host-checked by tests/test_moe_iq_host.cpp --------------------------
// Rows of a slot's next pass when `left` of its rows remain, in a kernel with passes of mr rows: 1 row alone, 2 rows
// alone (row2: XEN_IQ_ROW2), else mr (3 rows run the mr-row pass against a copy of the last row).
inline constexpr int iq_pass_rows_n(int left, int mr, bool row2) { return left == 1 || mr == 1 ? 1 : row2 && left == 2 ? 2 : mr; }

// XEN_IQ_GRID6: the work-group rows of a decode launch for `live` slots at a step of `rows` rows: at most 6 per row.
// Work-group row g takes entries g, g + cap, g + 2 cap, ... of MoeRoute::hot, so a longer list is still covered.
inline constexpr int iq_grid_rows(int live, int rows) {
  const int cap = 6 * (rows < 1 ? 1 : rows);
  return live < cap ? live : cap;
}

// Row groups of one down work-group. cfg_groups > 0 (the groups field of XEN_IQ_DN) is taken as given. Default: 16 on a
// card shard of 512 columns without padding (GLM on 4 cards: one work-item along k per group), else 4.
inline constexpr int iq_dn_groups(int inter_c, int h_pad, int cfg_groups) { return cfg_groups > 0 ? cfg_groups : h_pad == 0 && (inter_c == 512 || inter_c == 256) ? 16 : 4; }

// The pre-quantised record of an h row of HW bf16 columns with K = dn_tiles() * 256 values: K int8 codes at byte 2 K, K / 32 fp32
// scales at byte 3 K. False = the row has no room for it.
inline constexpr bool iq_h_pq_fits(int K, int HW) { return static_cast<size_t>(HW) * 2 >= 3 * static_cast<size_t>(K) + static_cast<size_t>(K) / 8; }
// XEN_IQ_HPQ: gate_up's epilogue can write that record (a work-group = the tiles of 32 h columns) when the h row has
// no padding (GLM) and the record fits.
inline bool iq_h_pq_fused(const IqBlobLayout &l, int HW) { return l.h_pad == 0 && l.inter_c() % 256 == 0 && iq_h_pq_fits(l.dn_k(), HW); }

// One card's part of one expert, wherever it is stored.
struct IqExpertView {
  const uint8_t *gate = nullptr;  // inter_c rows x gu_row_bytes, contiguous: this card's gate rows
  const uint8_t *up = nullptr;  // the same for up
  const uint8_t *down = nullptr;  // row n at down + n * dn_stride
  // GGUF in place starts at dn_byte_offset(card) in the full row.
  uint32_t dn_stride = 0;  // card blob: device_dn_row_bytes(). GGUF in place: inter / 256 * iq_block_bytes(dn)
  // CPU pool scratch can use a common padded stride across mixed formats.
  int h_stride = 0, h_offset = 0;
};

// A cold expert's view from a cache that can move it (IqExpertStore::pin). ready null: the bytes are in place and
// nothing is held. Else the bytes are in place when *ready != 0, and they stay there until `slot` goes back to unpin.
struct IqPin {
  IqExpertView view;
  const std::atomic<int> *ready = nullptr;
  int slot = -1;
};

// A card blob (VRAM or host copy). CPU kernels need the native cold view if compact_dn is set.
inline IqExpertView iq_view(const IqBlobLayout &l, const uint8_t *card_blob) {
  if (l.mx_gu || l.mx_dn) throw std::invalid_argument("iq_view requires unpacked MXFP4 rows");
  IqExpertView v;
  v.gate = card_blob + l.gate;
  v.up = card_blob + l.up;
  v.down = card_blob + l.down;
  v.dn_stride = uint32_t(l.device_dn_row_bytes());
  return v;
}

// Host reference of the routed expert math for one expert at TP, src/kernels/moe/moe_iq_ref.cpp.
// Weights = llama.cpp's dequantize_row_iq* values in fp32. x: [rows][hidden] fp32 (rounded to bf16 inside).
// g, u = dots of bf16 x (double sums, stored as fp32), rounded to bf16; h = bf16(silu(min(g, c)) * clamp(u, -c, c))
// (c = act_clamp; 0 = no clamp; silu in double); y = dot of h with the down weights: one double sum over both cards'
// k parts (card 0's columns first), stored as fp32. y: [rows][hidden] fp32. Needs cards == 2.
void moe_iq_ref(const IqBlobLayout &, const IqExpertView &card0, const IqExpertView &card1, float act_clamp, int rows,
                const float *x, float *y);

// Dequantise one row of n weights (n % 32 == 0 for MXFP4, n % 256 == 0 otherwise) of type t into fp32, with the values of llama.cpp's
// dequantize_row_iq* (q6_k, q4_k: dequantize_row_q6_K, dequantize_row_q4_K), bit for bit. For iq2_xxs, iq2_xs, iq2_s,
// iq3_xxs, iq3_s, iq4_xs, iq1_m, iq1_s, q3_k, q6_k, q4_k, mxfp4; other types throw std::invalid_argument.
void iq_dequant_row(IqType t, const uint8_t *src, float *dst, int n);

}  // namespace xenithium::kernels
