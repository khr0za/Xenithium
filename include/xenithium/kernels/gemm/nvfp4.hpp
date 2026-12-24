// Xenithium · GEMMs on DenseKind::nvfp4: 4-bit floats (E2M1) with one E4M3 scale per (output row, 16 consecutive k), bf16
// activations, fp32 sums. dense_gemm (decode) and pf_dense (prefill) forward this kind here; call those.
//
// code x scale is exact in bf16, so the registers hold the weights without a loss and one output is one bf16 DPAS chain over
// its k (dense.hpp's bf16 kernel), then x the row's fp32 multiplier. A row's bits do not depend on the other rows of the
// call. With a k split (decode) the parts add up in part order; prefill has no split.
#pragma once

#include <sycl/sycl.hpp>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"

namespace xenithium::kernels {

// y [rows][n] = x [rows][k] . W^T, rows 1..128; only the live rows are read and written. ksplit 0 = dense_auto_ksplit;
// other values round down to a power of two <= min(16, k / 128).
sycl::event nvfp4_gemm(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, float *y, int ksplit = 0);

// The [gate | up] matrix (w.n = 2 n_half) with swiglu in the epilogue: h [rows][n_half] bf16 = swiglu(nvfp4_gemm(rows, x, w,
// ksplit)) bit for bit, in one launch and with no fp32 gate | up. silu_tab = kernels:swiglu_table. Rows 1..128, live rows only.
sycl::event nvfp4_gemm_swiglu(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const DenseWeights &w, const float *silu_tab,
                              sycl::ext::oneapi::bfloat16 *h, int ksplit = 0);

// pf_dense's contract (row stride lda, PfOut f32 and / or b16, no PfOut::gate), any m >= 1. On int8 activations (a8, or
// w8g32_pf_set_a8's mode, for a call of 33+ rows) the weights of each 32 k join on one int8 scale in registers, the larger of
// their two scales / 20: another numerics than the bf16 activations'. The 16 weights under the larger scale stay exact; the
// other 16 move by at most 1 / 40 of the larger scale (a little more where the staging rounds twice).
sycl::event nvfp4_pf(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const PfOut &out,
                     const PfA8 *a8 = nullptr);

// nvfp4_gemm_swiglu for a prefill call: h [m][ldh] = kernels::swiglu of nvfp4_pf's [gate | up] bit for bit, in one launch.
// Only where _fits says so (many rows).
bool nvfp4_pf_swiglu_fits(int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda);
sycl::event nvfp4_pf_swiglu(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const float *silu_tab,
                            sycl::ext::oneapi::bfloat16 *h, int ldh);

}  // namespace xenithium::kernels
