// The Householder-3 Gated DeltaProduct recurrence over a prompt's rows (nemochonk's GDP layers).
// Needs 256 GRF: built into xenithium_kernels_xl (src/kernels/CMakeLists.txt).
#pragma once

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// k 128, 3 householder steps, v_dim a multiple of 4. coef [rows][heads][8]: decay, the 3 keys' 1 / norm, the 3 betas,
// the query's scale / norm. state [heads][v_dim][128] is read and written back; out [rows][heads][v_dim].
sycl::event gdp_rows(sycl::queue &q, int rows, int heads, int v_dim, int n_hh, const sycl::ext::oneapi::bfloat16 *qkv, const float *coef,
                     float *state, sycl::ext::oneapi::bfloat16 *out);

}  // namespace xenithium::kernels
