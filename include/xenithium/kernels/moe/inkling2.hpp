// Xenithium · Inkling 2 routed experts on one card: the FP32 router with its top-k and the experts of the selected
// (row, rank) pairs: fused gate / up with the SiTU activation, then down with the rank-ordered weighted sum.
// Weights: NVFP4 (layers 0-19) or Q8_0 (20-23) in the packed layout of tile/inkling2.hpp; activations and sums FP32.
// The host twins are i2_route_ref and i2_experts_ref (tile/inkling2.hpp).
// Not run on a card yet. A device result is compared with its twin to a tolerance: the lane-add order of a row dot is
// the compiler's, and SiTU's tanh / exp are the device's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/tile/inkling2.hpp"
#include "xenithium/kernels/residual/inkling2.hpp"

namespace xenithium::kernels {

// The router of T rows. x: FP32 [T][E] (the unrounded normalized rows). router: FP32 [experts][E]. bias: [experts].
// ids: int32 [T][topk], w: FP32 [T][topk], both in rank order. s = sigmoid(router x); rank by s + bias descending, ties
// to the lower id; w = s / (sum of the selected s + 1e-20) x topk. experts <= 256, experts % 32 == 0, E % 32 == 0.
// One work-group computes the scores, top-k and weights of each row. The optional scratch argument is unused.
sycl::event i2_route(sycl::queue &q, int T, const float *x, const float *router, const float *bias, int experts, int E, int topk, int32_t *ids,
                     float *w, float *scratch = nullptr);

// The selected experts of T rows. x: FP32 [T][E]. ids, w: the router's, read on the device. layer: the layer's packed
// experts (expert e at e x expert_stride, i2_expert_pack's layout with F intermediate channels). type: kI2PackNvfp4 or
// kI2PackQ8. sum: FP32 [T][E] = sum over ranks, in rank order, of w[t][k] x down_k(SiTU(gate_k x[t], up_k x[t])).
// All calls need i2_experts_scratch_floats(T, topk, F) floats and issue two launches (gate / up + SiTU, down + sum).
// E % 64 == 0, F % 64 == 0 (NVFP4) or % 32 (Q8_0), F % 4 == 0, E % 4 == 0, topk <= 8.
// A TP2 shard calls it with its half experts (F / 2 channels): `sum` is then the shard's partial.
sycl::event i2_experts(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer, size_t expert_stride,
                       int type, int E, int F, int topk, float *sum, float *scratch);

// Expert weights from i2_expert_dpas_pack. Decode and verify use one XMX row per selected pair.
// At T >= 16, group tokens by expert for eight-row XMX blocks. Both paths accumulate in rank order.
// scratch holds i2_experts_device_scratch_floats(T, topk, F, E, experts) floats.
sycl::event i2_experts_tiled(sycl::queue &q, int T, const float *x, const int32_t *ids, const float *w, const uint8_t *layer,
                             size_t stride, int type, int E, int F, int topk, float *sum, float *scratch, int experts, I2ConvEpilogue ep = {});

}  // namespace xenithium::kernels
