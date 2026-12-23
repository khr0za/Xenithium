// Xenithium · activation steering of the hyper-connection streams in a decode step (OpenCAST bundles, model/ocast.hpp):
// what happens to [rows][S][hidden] between one layer's end and the next layer's first mixer. Up to three launches a layer:
//   hc_steer_score    every gate's cosine per row, on the streams as they are there
//   hc_steer_control  its ramp and PID controller along the rows (each from its parent row's state) -> push strengths
//   hc_steer          the row's expert, then the gates' directions, on every stream
// The first of score / steer at a layer can carry the pending block combine (the mixers' arithmetic, same bits), in place:
// the state's indices do not flip. A row with nothing to do keeps the bits of a step without steering.
// fp32 inside, one bf16 rounding per layer, as the reference's double arithmetic stores it.
#pragma once

#include <span>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/hc_steer_data.hpp"

namespace xenithium::kernels {

// One (expert or gate, stream) of a layer: 16 dwords, read in one load.
struct SteerEntry {
  int32_t mode = 0, is_cos = 0, active = 0, unused = 0;
  float target = 0.f, rho = 1.f, scale = 1.f, pad = 0.f;
  float b[kSteerMaxRank] = {};  // low_rank: each direction's bias
};
static_assert(sizeof(SteerEntry) == 64);

// One layer's directions on a card (null = none of that kind).
struct SteerLayer {
  int experts = 0, rank = 0;
  const SteerEntry *exp = nullptr;             // [experts][S]
  const sycl::half *dir = nullptr;             // [experts][S][H]
  const sycl::half *u = nullptr, *v = nullptr;  // [experts][S][rank][H]
  int gates = 0;                               // all of the bundle's
  const SteerEntry *gate = nullptr;            // [gates][S]; active 0: not on this layer
  const sycl::half *gate_dir = nullptr;        // [gates][S][H]
};

// The gates read after one layer.
struct SteerGates {
  int gates = 0, protos = 1;
  uint32_t mask = 0;             // the gates read here
  bool stream_mean = false;      // the mean over the streams of their own cosines (c of unit length per stream); else one cosine
  bool mu_per_gate = false;
  const float *mu = nullptr;     // [1 or gates][S][H]
  const float *c = nullptr;      // [gates][protos][S][H]
  const float *c_ok = nullptr;   // [gates][protos][S] 1 = the stream counts (stream_mean)
  const SteerGateCfg *cfg = nullptr;  // [gates]
};

// A pending block combine: block null = none.
struct SteerCombine {
  const hc_bf16 *block = nullptr;
  const float *inj = nullptr;
  int inj_ld = 0, inj_col = 0;
};

[[nodiscard]] bool hc_steer_supported(const HcShape &s);
sycl::event hc_steer_score(sycl::queue &q, const HcShape &s, int rows, hc_bf16 *res, const SteerCombine &c, const SteerGates &g, SteerGateOut *out);
// alpha: [rows][kSteerMaxGates], the gates of g.mask written.
sycl::event hc_steer_control(sycl::queue &q, int rows, const SteerGates &g, const SteerRow *row, SteerGateOut *out, float *alpha);
sycl::event hc_steer(sycl::queue &q, const HcShape &s, int rows, hc_bf16 *res, const SteerCombine &c, const SteerLayer &l, const SteerRow *row,
                     const float *alpha);

// logits [rows][ld] += the rows' biases.
sycl::event hc_steer_bias(sycl::queue &q, int rows, const SteerRowBias *bias, int vocab, float *logits, int ld);

// ---- host references (double; pack library) ---------------------------------------------------------------------------
// One stream h[n] moved by dir * scale (modes 0-3) or by its low-rank map (u, v: [rank][n]; e.target the step size).
void steer_stream_ref(double *h, int n, const SteerEntry &e, double scale, const float *dir, const float *u, const float *v, int rank);
// A row's gate cosine: h [S][n].
SteerGateOut steer_score_ref(const double *h, int streams, int n, const float *mu, const float *c, int protos, bool stream_mean);
// The controller of one gate: the push strength; out.I / out.e from the state before it (I, e).
float steer_control_ref(const SteerGateCfg &c, int phase, float gate_scale, float I, float e, SteerGateOut &out);

}  // namespace xenithium::kernels
