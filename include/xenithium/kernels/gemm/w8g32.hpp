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

// pf_dense's contract (row stride lda, PfOut f32 and / or b16, no PfOut::gate), any m >= 1.
sycl::event w8g32_pf(sycl::queue &q, int m, const DenseWeights &w, const sycl::ext::oneapi::bfloat16 *a, int lda, const PfOut &out);

}  // namespace xenithium::kernels
