// Changed by khr0za.
// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.cpp), for int8-v4 KV at 8 or 6 q heads per kv head.
// qsa.cpp's qsa_rows routes the prefill's tiling here (kQsaPfTiles, no tree, no split by tokens) when
// QsaRowsScratch::prefill_attn is xmx; the decode keeps its own instance and bits. A work-group walks a row's whole
// selection and ends it as the SIMD form's merge does (o / l rotated back, bf16, gated): no partials, no merge launch.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// rows: the batch's rows; hkv: kv heads on this card; grp: q heads per kv head on this card (qsa_pf_xmx_heads: 8, or 6
// in the kernel's 8 lanes); rec / rstride / seg_rows: the rows' positions and slots (rows.hpp seg_row); qrows:
// [rows][hkv x grp][256] (rotated, as the K codes); sel / sel_n: the rows' selected blocks; qcodes:
// [rows][hkv][kQsaPfXmxQcodeBytes] scratch (QsaRowsScratch::xmx_qcodes); y / ldy: qkv projection (fp32, head h's gate
// at y[r ldy + 512 h + 256 ..]); out: [rows][hkv x grp][256] gated output; v_mean: the V means (QsaWeights::v_mean,
// [hkv][256]; null = none), added in the finish. Launches q's codes, then the attention.
sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int grp, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes, const float *y, int ldy, qsa_bf16 *out,
                            const float *v_mean = nullptr);

}  // namespace xenithium::kernels
