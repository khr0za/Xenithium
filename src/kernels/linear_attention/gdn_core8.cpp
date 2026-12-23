// Changed by khr0za.
// Xenithium · the GDN decode core's 8-row instances (an 8-row verify of one sequence for the DFlash 2
// drafter, its draft trees, and every step after an accept of more than 4 rows), and the 8-row tree instance run as
// calls over a 9-16-row segment (CHUNK). Compiled at 128 GRF with the other static kernels: the staged rows live in
// shared local memory and nothing spills. A 256-GRF instance would sit between the GDN projections' 128-GRF launches in
// every GDN layer and pay a register-file switch on both sides, and from three segments its grid (32 items per segment
// and value head) outgrows the threads a 256-GRF card holds at once.
#include "linear_attention/gdn_core.hpp"

#include <stdexcept>
#include <string>

namespace xenithium::kernels::gdn_detail {

template <bool SWISH>
sycl::event core_launch8(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                         bf16 *core_out) {
  return core_launch_km<SWISH, kGdnMaxRows>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch8_tree(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                              const float *ystep, bf16 *core_out, GdnTree8Save save) {
  constexpr int R = kGdnMaxRows;
  if (save == GdnTree8Save::tree_s) return core_abi<SWISH, R, R, R, true, false, GdnTree8Save::tree_s>(q, s, rows, x, w, st, parity, ystep, core_out);
  return core_abi<SWISH, R, R, R, true, false, GdnTree8Save::slm>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch_chunk16(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                                const float *ystep, bf16 *core_out) {
  if (st.accept_max > kGdnMaxRows)
    throw std::invalid_argument("gdn chunked 16-row core: accept_max " + std::to_string(st.accept_max) + " > 8; a longer replay runs on the 16-row core");
  constexpr int kCalls = 2;  // new rows [0, 8) after the replay, then [8, rows): chunk_rows in gdn_core.hpp
  sycl::event ev;
  for (int c = 0; c < kCalls; ++c)
    ev = core_abi<SWISH, kGdnMaxRows, kGdnMaxRows, kGdnMaxRows, true, true>(q, s, rows, x, w, st, parity, ystep, core_out, c);
  return ev;
}

template sycl::event core_launch8_tree<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *,
                                             GdnTree8Save);
template sycl::event core_launch8_tree<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *,
                                              GdnTree8Save);
template sycl::event core_launch8<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch_chunk16<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *,
                                               bf16 *);
template sycl::event core_launch_chunk16<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *,
                                                bf16 *);

}  // namespace xenithium:kernels:gdn_detail
