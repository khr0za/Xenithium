// Xenithium · GEMMs on DenseKind::i8g32: int8 codes with one bf16 scale per (output row, 32 consecutive k), bf16
// activations, fp32 sums. dense_gemm (decode) and pf_dense (prefill) forward this kind here; call those.
//
// The arithmetic of one output, in every kernel shape: for the 32-k groups in k order, sum = two chained bf16 DPAS calls of
// 16 k over the codes (widened to bf16, exact), acc = fma(sum, scale, acc) in fp32. A row's bits do not depend on the
// other rows of the call. With a k split (decode) each part runs that chain over its 128-k groups and the parts add up in
// part order; prefill has no split, so its bits are the decode's bits where dense_auto_ksplit is 1.
#pragma once

#include <sycl/sycl.hpp>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"

namespace xenithium::kernels {

// y [rows][n] = x [rows][k] . W^T, rows 1..128; only the live rows are read and written. ksplit 0 = dense_auto_ksplit;
// other values round down to a power of two <= min(16, k / 128).
sycl::event w8g32_gemm(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, float *y, int ksplit = 0);

// The [gate | up] matrix (w.n = 2 n_half) with swiglu in the epilogue: h [rows][n_half] bf16 = swiglu(w8g32_gemm(rows, x, w,
// ksplit)) bit for bit, in one launch and with no fp32 gate | up. silu_tab = kernels:swiglu_table. Rows 1..128, live rows only.
sycl::event w8g32_gemm_swiglu(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, const float *silu_tab,
                              sycl::ext::oneapi::bfloat16 *h, int ksplit = 0);

// pf_dense's contract (row stride lda, PfOut f32 and / or b16, no PfOut::gate), any m >= 1.
// W8A8 (another numerics than the bf16 activations'): with a8, or with w8g32_pf_set_a8 on, a call of 33+ rows quantises
// its rows to int8 (pf_a8_quantize) and runs s8 x s8 DPAS, one int32 sum per 32-k group. A call of 1-32 rows stays on the
// bf16 activations, the decode's bits, unless a8 holds its codes already (PfA8::ready).
sycl::event w8g32_pf(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const PfOut &out,
                     const PfA8 *a8 = nullptr);

// w8g32_gemm_swiglu for a prefill call: h [m][ldh] = kernels::swiglu of w8g32_pf's [gate | up] bit for bit, in one launch. Only where
// _fits says so (many rows, whole 128-k groups).
bool w8g32_pf_swiglu_fits(int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda);
sycl::event w8g32_pf_swiglu(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const float *silu_tab,
                            sycl::ext::oneapi::bfloat16 *h, int ldh);

// The activation codes of the calls that bring no PfA8 (process-wide). XEN_W8_PF_A8 = off | row | group sets the start
// value (unset: w8g32_pf_default_a8's, off without one; any other value throws). off: bf16 activations. row: one scale per
// row over the whole k (k <= 10,240). group: one scale per (row, 128 k), closer to the bf16 activations. The scratch is the
// kernel's own, w8g32_pf_a8_scratch_bytes of the largest call per card, allocated by the first call that needs it.
enum class W8PfA8 : uint8_t { off, row, group };
void w8g32_pf_set_a8(W8PfA8 mode);
W8PfA8 w8g32_pf_a8();
void w8g32_pf_default_a8(W8PfA8 mode);  // the mode, unless XEN_W8_PF_A8 names one
size_t w8g32_pf_a8_scratch_bytes(int m, int k);

}  // namespace xenithium::kernels
