// Changed by khr0za.
// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.cpp), for int8 / int8-v4 KV at 6, 8 or 12 q heads
// per kv head in the work-group.
// qsa.cpp's qsa_rows routes the prefill's tiling here (kQsaPfTiles, no tree) when QsaRowsScratch::prefill_attn is xmx;
// the decode keeps its own instance and bits. A work-group walks a row's whole selection and ends it as the SIMD form's
// merge does (o / l, rotated back on int8-v4, bf16, gated): no partials, no merge launch. With the KV split by tokens
// it walks this card's half and sends the row's states to the pair instead (as the SIMD form's kWhole instance).
#pragma once

#include <cstdint>
#include <optional>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// The split by tokens (QsaShape::kv_ways() 2, one kv head per card, every q head of it in the work-group): the
// tokens are this card's half of each row's selection, and a row's final states go to the pair in merge_send's message
// layout - an own head's (o, max, sum) to pend, a partner's head's to its inbox slot - for pair_combine.
struct QsaPfXmxSplit {
  int side = 0;                    // QsaShape::kv_side(): the card stores the positions p with p % 2 == side
  float *pend = nullptr;           // [rows_max][own heads][kQsaPairWords]
  uint32_t *peer_inbox = nullptr;  // QsaPairMail::peer_inbox
  int rows_max = 0;                // QsaPairMail::rows_max
  int parity = 0;                  // the pair's mailbox parity of this call
  int row0 = 0;                    // the batch's first row in the call (its pend / mailbox rows)
};

// rows: the batch's rows; hkv: kv heads on this card; aq: q heads in the attention on this card (q rows' stride, hkv x
// a group of kQsaPfXmxGroups; QsaShape::attn_hq()); kv: the cache's format (int8 or int8-v4); rec / rstride /
// seg_rows: the rows' positions and slots (rows.hpp seg_row); qrows: [rows][aq][256] (as the K codes); sel / sel_n: the
// rows' selected blocks; qcodes: [rows][hkv][qsa_pf_xmx_qcode_row_bytes(aq / hkv)] scratch (QsaRowsScratch::xmx_qcodes);
// y / ldy: the rows' qkv projection (fp32, head h's gate at y[r ldy + 512 h + 256 ..]); out: [rows][aq][256] the gated
// attention (o_proj's input); split: the KV split by tokens (states to the pair; y and out unused). v_mean: int8-v4's
// V means (QsaWeights::v_mean, [hkv][256]; null = none), added where a row ends here (with the split pair_combine adds
// them). Launches q's codes, then the attention, in order on q.
sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int aq, QsaKv kv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes, const float *y, int ldy, qsa_bf16 *out,
                            const std::optional<QsaPfXmxSplit> &split = std::nullopt, const float *v_mean = nullptr);

}  // namespace xenithium::kernels
