// Changed by khr0za.
// Xenithium · MoE decode block: router, top-k, routed experts (int4 GPTQ), shared expert
// (int8 dense), weighted combine and the two-card all-reduce, for one decode step of <= 8 rows
// (two row shapes, rows.hpp: 1-4 rows run the 4-row code, 5-8 the 8-row code;).
// Semantics (Qwen3-Next sparse MoE, re-derived from the model definition):
// logits = bf16(x. Wr^T) router, bf16 weights, [experts] per row
// top-k by logit (ties -> lowest expert id); weights = softmax over the k selected logits
// (equal to softmax over all then renormalised over the top k)
// expert e: g, u = bf16(x. Wg^T), bf16(x. Wu^T); h = bf16(silu(g) * u); y_e = h. Wd^T
// shared: the same MLP with int8 weights, scaled by sigmoid(bf16(x. w_sg))
// out = bf16(sum_k w_k y_k + sigmoid(sg) y_shared)
// Rounding points of this engine: g, u and h are bf16; y_e, the weighted sum and the shared
// term stay fp32 until the single final bf16.
// Expert parallel over C cards (C = 1 or 2): card c owns experts [c E/C, (c+1) E/C) and half of
// the shared expert's intermediate columns. Both cards hold the same x, run the same router
// and the same top-k (replicated weights, fixed summation orders), compute their own part
// p_c = sum over own routed experts (ascending id) w y + sigmoid(sg) y_shared,c
// and exchange it: out = bf16(p_0 + p_1) on both cards (fp32 addition commutes, so the cards
// agree bit for bit).
// Five launches, every grid fixed by (rows, shape) so a step can be recorded once:
// 1 router dense_gemm_m4 over [router | shared gate] (one bf16 matrix, n = E + 1 padded)
// 2 route one work-group: per row top-k + weights; then this card's unique-expert list
// (ascending expert id) with row masks and weights -> MoeRoute
// 3 gate_up per (unique slot, 16-column tile): gate and up on separate work-items (x KS),
// h = bf16(silu(bf16 g) bf16 u); the card's shared-expert part is slot `slots, its work-groups first
// in the grid; a routed slot computes its own rows only, packed into 8-row blocks,
// and stores those rows (h and the partial keep the [slot][row] layout)
// 4 down per (slot, 16-column output tile): y = h. Wd^T (fp32) -> partial
// 5 combine per (row, 64 columns): p_c in fixed order; with two cards the words go into the
// peer's mailbox and the peer's are awaited (time-bounded); out = bf16(p_0 + p_1). With
// MoeScratch::pending the caller's next mixer runs it in its combine + norm launch (moe_combine_norm)
// Expert blobs are read through a per-card pointer table: a hot expert points into VRAM, a
// cold one into pinned host memory (read in place over PCIe).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <map>
#include <utility>
#include <vector>

#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/comm/wire.hpp"  // WireQuad
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"  // MoeBlobLayout, a card's span of the expert columns

namespace xenithium::kernels {

using moe_bf16 = sycl::ext::oneapi::bfloat16;

// Rows a step can carry (the capacity of the route record and the pair / quad mailboxes; a launch's shape is
// row_shape(rows)). The affine MoE keeps its 16-row layout (kStepRows16). The scratch is sized by MoeShape:rows_cap,
// not by this.
inline constexpr int kMoeRows = kMaxShape;
inline constexpr int kMoeMaxTopk = 16;
inline constexpr int kMoeMaxExperts = 1024;
inline constexpr int kMoeMaxSlots = kMoeRows * kMoeMaxTopk;  // unique experts a card can get
inline constexpr int kMoeMaskBits = 32;                      // rows per word of a slot's row mask
inline constexpr int kMoeMaskWords = kMoeRows / kMoeMaskBits;  // words of a slot's row mask at the capacity

// The routed experts' weight format (MoeShape::format).
enum class MoeWeightFormat : uint8_t { w4, fp8, i8, i8g32, nvfp4 };

enum class MoeRouteMode : uint8_t { softmax_topk = 0, sigmoid_norm = 1, sqrt_softplus_norm = 2 };  // 0 = the Qwen3-Next route above

struct MoeShape {
  int hidden = 0, inter = 0, experts = 0, topk = 0, shared_inter = 0;
  int cards = 1, card = 0;
  // Under tp: every card's span of the routed experts' intermediate columns (tp_blob.hpp; moe_even_spans is the equal
  // split), set by whoever builds the shape. This card computes the columns of spans[card] and reads its blobs in that
  // span's layout; the cards' spans tile [0, inter). No table (spans.cards 0) = the equal split inter / cards: the IQ
  // experts, whose layouts have no other one, and TP8 (a table holds four cards). Unused without tp.
  util::CardSpans spans{};
  // Numerics switch: round each routed expert's down output y_e to bf16 before the weighted sum. Off = fp32 y_e (the
  // default). Under tp each card rounds its own partial of y_e (its half of the down k), exactly as moe_rows does.
  bool down_bf16 = false;
  // Card balance. tp: no expert ownership; every card computes its span (`spans`) of every
  // routed expert's intermediate columns (gate_up columns, down k), from per-card blobs
  // (moe_tp_layout / moe_split_tp). Each card takes a fixed 1/cards of
  // the shared expert. Off = EP: card c owns experts [c E/C, (c+1) E/C).
  bool tp = false;
  // The routed experts' weights are baked in a block-Hadamard basis (W_gu H_128 along hidden,
  // W_dn H_64 along inter). Their input is then bf16(H_128 x) (x itself stays for the router and the
  // shared expert) and their h is bf16(H_64 h) before the down projection (or its int8 quant).
  bool rot = false;
  // Decode W4A8 (moe_decode only; moe_rows takes its own a8 argument). The routed experts'
  // input x (bf16(H x) under rot) is quantised to int8 per (row, 128-group) and h (bf16(H h) under rot)
  // per (slot row, 64-group), with row_quant.hpp's rule, into MoeScratch xq / xs / hq / hs; gate_up and
  // down then run s8 x s4 DPAS on the same int4 bytes: acc += (float(int32 sum) * s_a) * s_w. The
  // router and the shared expert keep bf16. Needs tp (64-k half blocks = the h groups).
  bool a8 = false;
  // With a8, x's rotate + quantise runs in the router's launch (extra work-groups); false = its
  // own rot_quant launch. The same bits (test-moe).
  bool a8_fuse = true;
  // h's rotate + quantise inside down's half-block load (every down work-group quantises the halves it reads) instead
  // of its own launch. The same bits; the redundant work scales with the unique experts, so off.
  bool a8_h_in_down = false;
  // h's rotate + quantise in gate_up's epilogue (a work-group per 64-column group: 4 tiles x gate|up x the k split),
  // no h launch and no routed bf16 h. Takes precedence over a8_h_in_down.
  bool a8_h_in_gate_up = true;
  // moe_rows' W4A16 work-group-per-block gate_up (prefill) widens the int4 codes as 128 + q in two bitwise ops and starts
  // each group's chain from -136 x the row's sum of x over the group, instead of widening q - 8 exactly. Fewer
  // instructions; not the same bits as the segment kernels (fp32 sums of larger terms): a numerics choice.
  bool w4_bias = false;
  // The most rows a step of this model carries, 1..kMoeRows. It sizes h and the partials (moe_h_elems,
  // moe_partial_elems: [slot][row] blocks up to 32 rows; the wider shapes number their rows by (row, rank) and fit in
  // the 32-row shape's blocks); moe_decode refuses more rows.
  // Above kStepRows32: bf16 x only (no rot, no a8), no CPU path.
  int rows_cap = kStepRows32;
  // How the routed experts' blobs hold their weights: w4 = the int4 blobs above (moe_tp_layout / the EP blob); fp8 = E4M3
  // with 128 x 128 block scales (moe_fp8.hpp: fp8_experts.hpp's TP blobs, W8A16); i8 = signed int8 with one scale per
  // output row (moe_i8.hpp: i8_experts.hpp's TP blobs, W8A16, and W8A8 in moe_rows when its a8 is set); i8g32 = signed
  // int8 with one bf16 scale per (output row, 32 k) (moe_fp8.hpp: i8g32_experts.hpp's TP blobs, W8A16); nvfp4 = 4-bit
  // floats with one E4M3 scale per (output row, 16 k) (moe_fp8.hpp: nvfp4_experts.hpp's TP blobs, W4A16). These four
  // formats need tp and none of rot, w4_bias, the CPU path, decode a8 or steps past 64 rows (moe_decode and moe_rows
  // refuse them).
  MoeWeightFormat format = MoeWeightFormat::w4;
  bool fp8() const { return format == MoeWeightFormat::fp8; }
  bool i8() const { return format == MoeWeightFormat::i8; }
  bool i8g32() const { return format == MoeWeightFormat::i8g32; }  // int8 codes, a bf16 scale per 32 k: the FP8 kernels' other weight form
  bool nvfp4() const { return format == MoeWeightFormat::nvfp4; }  // the FP8 kernels' third weight form
  bool w8() const { return format != MoeWeightFormat::w4; }  // an 8-bit format or nvfp4: its own routed kernels
  // 8-bit formats, decode: the shared slot's work-groups lead the routed experts' gate_up and down launches (two graph
  // nodes fewer per layer and card). Off = the shared slot by its own two launches (moe.cpp's, as before).
  bool w8_fused = true;
  // int8 experts, moe_rows on W8A8: gate_up quantises its h (moe_i8.hpp). Off = the quantiser's own launch.
  bool w8a8_fused = true;
  // GLM-5.3-Flash. The defaults keep the path above.
  // sigmoid_norm: p = sigmoid(fp32 logit); key = p + MoeWeights::route_bias[e] in fp32 when route_bias,
  // else p; the topk largest keys, ties to the lowest expert id (NaN keys last); ids in descending key order;
  // weight = p / max(sum of the topk p, route_floor) * route_scale (the sum in rank order). moe_decode and moe_route.
  // route_scale, route_floor and route_bias need sigmoid_norm (moe_decode refuses them with softmax_topk).
  // DeepSeek-V4.1: sqrt_softplus_norm: p = sqrt(softplus(fp32 logit)), softplus(l) = log1p(exp(l)) (l > 20:
  // l); the keys and the selection as sigmoid_norm; weight = p / (sum + route_floor) * route_scale. moe_decode,
  // moe_route and moe_rows.
  MoeRouteMode route = MoeRouteMode::softmax_topk;
  float route_scale = 1.0f;  // GLM 2.5
  float route_floor = 0.0f;  // GLM 6.1035e-5 (llama.cpp's clamp of the sum)
  bool route_bias = false;  // GLM true (exp_probs_b): select by p + bias; the weights use p
  // false: no shared gate (the router has exactly `experts` rows, padded to 16 for dense_gemm; column E is not read);
  // the shared expert has weight 1 (MoeRoute::shared_gate = 1).
  bool shared_gate = true;
  // > 0 (GLM 10): g = min(g, c), u = clamp(u, -c, c) on the bf16-rounded g and u, then h = bf16(silu(g) * u); in the
  // routed experts (every gate_up launch of moe_decode, W4A16 and W4A8, and the CPU path's on-card fallback) and in the
  // shared expert. 0 = off. Not in moe_rows yet.
  float act_clamp = 0.0f;
  // The routed experts are GGUF IQ card blobs (MoeWeights::iq, moe_iq.hpp). Needs tp.
  bool iq = false;
  // The shared expert's weights hold only this card's 1/cards of its columns (glm53): MoeWeights::shared_gu
  // [2 shared_inter / cards][hidden] (the card's gate rows, then its up rows), shared_down [hidden][shared_inter / cards].
  // The card computes the same columns as with all the weights (MoeRoute::shared_lo / shared_hi), with the same bits when
  // the int8 codes and row scales are those of the whole matrices (DenseSpec::row_scale_all). moe_decode, moe_route_group
  // and moe_rows_picks (there every card adds its columns' term on every row; moe_rows refuses it).
  bool shared_split = false;
  // DeepSeek-V4: normalize the selected probabilities with max(sum, floor). Hash layers supply
  // the validated expert ids in rank order instead of selecting by score (device, [rows][topk]).
  bool clamp_route_sum = false;
  const int32_t *selected_experts = nullptr;
  // Opt-in approximate routing (both default OFF = 0 / 0.0f for 100% bit-exact behavior):
  // spec_budget > 0 (rows >= 2): MoE-Spec per-layer expert budget pinning row 0's experts with infinite priority.
  // aset_topp in (0, 1): ASET per-row dynamic top-p tail-expert skipping keeping at least min(4, topk) experts.
  int spec_budget = 0;
  float aset_topp = 0.0f;
  int shared_w() const { return shared_split ? shared_inter / cards : shared_inter; }  // shared columns in the weights
  int shared_w0() const { return shared_split ? card * (shared_inter / 16) / cards : 0; }  // their first 16-column tile
  int per_card() const { return tp ? experts : experts / cards; }  // blob table entries per layer
  // This card's routed columns: its span under tp, every column of the experts it owns otherwise.
  util::CardSpan span() const { return span_of(card); }
  util::CardSpan span_of(int c) const {
    if (!tp) return util::CardSpan{.start = 0, .len = inter};
    return spans.cards > 0 ? spans[c] : util::CardSpan{.start = c * (inter / cards), .len = inter / cards};
  }
  int inter_local() const { return span().len; }    // routed h columns on this card
  int inter_start() const { return span().start; }  // the first of them among the expert's columns
  int slots() const { return rows_cap * topk; }  // routed slots at the capacity (a launch's static grid: shape x topk)
};

// Throws std::invalid_argument("<who>: <fault>") unless this card's routed columns can be read in `piece`-column
// pieces (tp_blob.hpp's kMoeSpan*). Under tp a shape with a table must carry one span per card and the spans must tile
// the expert's columns; the fault names the span and what it has to start and end on.
inline void moe_check_columns(const MoeShape &s, int piece, std::string_view who) {
  if (!s.tp) return moe_check_span(s.span(), s.inter, piece, who);
  if (s.spans.cards == 0) {  // the equal split: whole pieces on every card
    if (s.cards < 1 || s.inter % s.cards) throw std::invalid_argument(std::string(who) + ": the expert columns do not split over the cards");
    return moe_check_span(s.span(), s.inter, piece, who);
  }
  if (s.spans.cards != s.cards)
    throw std::invalid_argument(std::string(who) + ": the shape carries spans of the expert columns for " + std::to_string(s.spans.cards) + " cards and runs on " +
                                std::to_string(s.cards) + "; set MoeShape::spans for every card (moe_even_spans is the equal split)");
  moe_check_spans(s.spans, s.inter, piece, who);
}

struct MoeWeights {
  DenseWeights router;  // bf16 [E + 1 -> padded][hidden]; row E = the shared gate ([E -> padded] when !MoeShape::shared_gate)
  const uint8_t *const *blobs = nullptr;  // device array [per_card]: this card's experts' blobs
  MoeBlobLayout blob;
  DenseWeights shared_gu;  // int8 [2 shared_inter][hidden]: gate rows, then up rows (MoeShape::shared_split: [2 shared_w()][hidden])
  DenseWeights shared_down;  // int8 [hidden][shared_inter] (MoeShape::shared_split: [hidden][shared_w()])
  const uint8_t *cold = nullptr;  // device [per_card]: != 0 = the blob is cold (pinned host); moe_rows staging; 2 = the
                                        // decode CPU path's set (MoeCpuLink)
  const float *route_bias = nullptr;  // device fp32 [experts] (MoeShape::route_bias)
  IqBlobLayout iq;  // the layer's card-blob layout (MoeShape::iq); blobs[] then point at IQ card blobs
};

// Written by the route launch (device memory). Slots [0, count) are this card's unique experts.
struct MoeRoute {
  int32_t count;
  int32_t expert[kMoeMaxSlots];  // global expert id
  const uint8_t *blob[kMoeMaxSlots];  // its blob (from the card's table: VRAM or pinned host)
  uint32_t mask[kMoeMaxSlots];  // bit r: row r routes here
  // Rows 32 and up: word w - 1, bit r: row 32 w + r routes here. Written and read by the shapes above 32 rows only,
  // each its own words (the 64-row shape one, the 128-row shape three).
  uint32_t mask_hi[kMoeMaskWords - 1][kMoeMaxSlots];
  float weight[kMoeRows][kMoeMaxSlots];  // per row, per slot; 0 where the row does not route here (the shapes above 32
                                              // rows write a row's own slots only: the combine reads no others)
  float shared_gate[kMoeRows];  // sigmoid(bf16 logit)
  int32_t shared_lo, shared_hi;  // this card's shared-expert columns (a fixed 1/cards), in 16-column tiles
  int32_t ids[kMoeRows][kMoeMaxTopk];  // every row's top-k (all cards), descending
  float topw[kMoeRows][kMoeMaxTopk];
  // Each row's slots in ascending order (row_n of them; moe_decode's route writes them, its combine reads only these
  // partials).
  int16_t row_slot[kMoeRows][kMoeMaxTopk];
  int32_t row_n[kMoeRows];
  // The slots the card computes (blob[] not null), ascending: hot_n of them. Written by moe_decode's route when
  // MoeShape::iq; moe_iq.cpp's launches run their work-groups over this list (XEN_IQ_GRID6).
  int32_t hot_n;
  int16_t hot[kMoeMaxSlots];
  // MoeCpuLink: the experts this step hands to the host pool, and the rows of each the pool computes. An expert whose
  // every row is the pool's has a null blob[] entry (gate_up and down skip it); the wait launch writes the pool's rows
  // of each into its partial.
  int32_t cpu_n;
  uint32_t cpu_req;
  int32_t cpu_slot[kMoeCpuMax];
  const uint8_t *cpu_blob[kMoeCpuMax];
  uint32_t cpu_mask[kMoeCpuMax];
  // The combine's join of the pool's rows (moe.cpp: XEN_MOE_CPU_JOIN, for MoeCpuLink::join). Every route launch
  // of moe_decode writes mail: null = no join in this step (no request, or the wait launch joins). Else the combine waits
  // for request cpu_req itself and reads the pool's rows of slot u from y at place at[u] of the pool's list (the
  // reverse of cpu_slot; -1: the card computed every row of slot u), so no launch copies them into the partial.
  struct CpuJoin {
    MoeCpuMail *mail;
    const float *y;  // MoeCpuLink::y
    uint64_t wait_cycles;  // MoeCpuLink::wait_cycles
    int16_t at[kMoeMaxSlots];
  } join;
  // Multi-WG completion counter for fused single-launch ESIMD router+route (zeroed at alloc, reset by last WG).
  uint32_t route_sync;
  // Persistent IQ kernels claim tiles here. The CPU slot map stays live through combine.
  uint32_t iq_gu_task, iq_dn_task;
};

// The decode MoE's optional CPU path for cold experts (moe_cpu.hpp: the pool, the mailbox, the numerics). Needs
// MoeShape:tp, no rot, no a8, inter_local <= 512, and MoeWeights:cold (0 hot, 1 cold on the card, 2 cold and the
// pool's). All null = off (the default).
struct MoeCpuLink {
  MoeCpuMail *mail = nullptr;  // host USM: the request and the done word
  moe_bf16 *x = nullptr;  // host USM [8][hidden]: the step's rows, written by the route launch
  const float *y = nullptr;  // host USM [kMoeCpuMax][8][hidden]: the pool's y (MoeCpuPool's y buffer)
  uint32_t *state = nullptr;  // device [16]: [0] request counter, [1] 1 = on (0 after a timeout), [2] timeouts
  int min_rows = 1;  // steps with fewer rows keep every expert on the card (> 1 makes a row's bits depend on the batch)
  int min_cold = 2;  // per row: a row routing to fewer of the layer's pool experts keeps them on the card (one cold
                               // read hides behind the hot ones; a row's own count, so batch-invariant)
  uint64_t wait_cycles = rt::wait_bound_cycles(500);  // the wait launch's bound (GPU timestamp cycles: 500 ms)
  // A timeout neither computes the expert on the card nor turns the path off (for experts no kernel can read, such as
  // GGUF IQ experts outside VRAM): the expert's partial keeps stale values and the mailbox's timeouts word tells the host.
  bool no_fallback = false;
  // With no_fallback: the combine joins the pool's rows itself and no wait launch runs (MoeRoute::join; moe.cpp:
  // XEN_MOE_CPU_JOIN=0 gives the wait launch again). IQ decode also selects this for direct, unprofiled combines.
  bool join = false;
};

struct MoeCombine;
struct MoeScratch {
  float *logits = nullptr;  // [8][router.n]
  MoeRoute *route = nullptr;  // one record
  uint32_t *hits = nullptr;  // optional: device [experts] += 1 per expert a decode step reads (the ranking)
  // h / partial: one row per entry, [shape x topk + 1][shape][...] up to 32 rows; a wider shape's entry
  // r x (topk + 1) + j is row r's j-th listed slot (the route's row_slot; j = topk: the shared one). Sized at the capacity.
  moe_bf16 *h = nullptr;  // [entry][max(inter, shared_inter)]
  float *partial = nullptr;  // [entry][hidden]
  float *acc = nullptr;  // [kMoeRows][hidden]: the combine's rows as fp32, for a sum by copies (owner or TP4); null = none
  moe_bf16 *xr = nullptr;  // [8][hidden]: the rotated x (MoeShape:rot only)
  // MoeShape:a8 only: int8 x [8][hidden] + scales [8][hidden / 128]; int8 h laid out as h
  // (moe_h_elems bytes) + scales [shape x topk x shape][inter_local / 64] (moe_hs_elems).
  int8_t *xq = nullptr;
  float *xs = nullptr;
  int8_t *hq = nullptr;
  float *hs = nullptr;
  // XEN_DEC_PROFILE, decode only: cycle stamps (comm/wire.hpp stamp), a word after each part of moe_stamp_parts in
  // launch order, so a profile splits the layer into those parts and combine + all-reduce.
  uint64_t *stamps = nullptr;
  // moe_decode only: set = the combine is left to the caller: moe_decode fills *pending instead of launching it, and
  // MoeEvents::combine stays empty. The partials then stay in `partial` (and the route record as it is) until the launch
  // that runs the combine (moe_combine_norm). Only where moe_combine_norm_supported.
  MoeCombine *pending = nullptr;
  // TP8 Hop-3 DMA non-RS combine only: write FP32 combined partial into quad.dma.hold and defer pair_reduce to caller.
  bool defer_oct_reduce = false;
};
// The parts moe_decode stamps (MoeScratch::stamps). The shared parts exist only where the shared slot has its own
// launches (the 8-bit formats with MoeShape::w8_fused off): gate_up and down are then the routed slots' launches.
enum class MoeStamp : int { router, route, gate_up_shared, gate_up, down_shared, down, kCount };
inline constexpr int kMoeStampsMax = static_cast<int>(MoeStamp::kCount);
inline int moe_stamp_parts(const MoeShape &s, MoeStamp (&parts)[kMoeStampsMax]) {
  const bool split = s.w8() && !s.w8_fused;
  int n = 0;
  parts[n++] = MoeStamp::router, parts[n++] = MoeStamp::route;
  if (split) parts[n++] = MoeStamp::gate_up_shared;
  parts[n++] = MoeStamp::gate_up;
  if (split) parts[n++] = MoeStamp::down_shared;
  parts[n++] = MoeStamp::down;
  return n;
}
// dst[r][c] = bf16(H_n src[r][c..]) per n-block of each row (normalised Walsh-Hadamard, n 64 or 128);
// rows of `cols` values at stride ld (src == dst allowed).
sycl::event moe_hadamard_rows(sycl::queue &q, int rows, int cols, int ld, const moe_bf16 *src, moe_bf16 *dst, int n);
// Int8 codes + scales per n-block (n 64 or 128) of bf16 rows at stride ld, rotated first when rot
// (rot_quant.hpp: bf16(H_n v) then row_quant.hpp's rule); dst at stride ld, scl [rows][cols / n].
sycl::event moe_rot_quant_rows(sycl::queue &q, int rows, int cols, int ld, const moe_bf16 *src, int8_t *dst, float *scl, int n, bool rot);
size_t moe_h_elems(const MoeShape &s);
size_t moe_hs_elems(const MoeShape &s);  // MoeScratch:hs floats
size_t moe_partial_elems(const MoeShape &s);

// One card's end of the all-reduce: inbox on this card (peer-resident), peer_inbox on the other
// card, each 2 (parity) x 16 (kMoeRows, whatever the shape) x hidden words initialised to kMoeMailEmpty (moe_wire_init). error:
// a device word, set to 1 when a wait timed out (the output then holds NaN for those words).
inline constexpr uint32_t kMoeMailEmpty = 0xFFFFFFFFu;
struct MoeWire {
  uint32_t *inbox = nullptr;
  uint32_t *peer_inbox = nullptr;
  uint32_t *error = nullptr;
  uint64_t wait_cycles = step_wait_ticks();
  // TP4: four cards (comm/wire.hpp WireQuad: two hops, every card ((p0 + p1) + (p2 + p3)); the inbox
  // then holds a slot region per hop: moe_wire_words with MoeShape:cards 4). inbox / peer_inbox unused.
  WireQuad quad{};
  // On = the combine as an owner sum (comm/wire.hpp, rows by owner; it rules over quad): out gets
  // this card's own rows only. Each inbox: owner_sum_words(hidden), owner_mail_init. rows >= kOwnerMinRows.
  OwnerMail owner{};
  // On (with owner): the owner sum of steps of kOwnerCopyMinRows rows and more goes by copies (comm/wire.hpp): the
  // combine writes every row's fp32 sum to MoeScratch::acc and kernels::pair_reduce's copy path sums the owner's rows.
  OwnerSumCopy copy{};
};
size_t moe_wire_words(const MoeShape &s);
sycl::event moe_wire_init(sycl::queue &q, const MoeShape &s, uint32_t *inbox);

struct MoeEvents {
  sycl::event router, route, gate_up, down, combine;
  sycl::event w8_gate_up, w8_down;  // decode, 8-bit formats with MoeShape::w8_fused off: the routed slots' launches (gate_up / down: the shared slot's)
  sycl::event cpu_wait;  // the CPU path's wait + copy (MoeCpuLink)
  sycl::event topk, shared_gu, shared_down;  // moe_rows only (profile)
  sycl::event send;  // moe_rows split with a send: the peer copy
};

// x bf16 [shape][hidden] (row_shape(rows) rows readable; only rows < `rows` are routed); out bf16
// [shape][hidden] (rows < `rows` written). parity: alternate per call on both cards (the layer index & 1).
// gu_ksplit / dn_ksplit: work-items per (gate or up / down) tile sharing k (1, 2, 4, 8 for
// gate_up; 1, 2, 4 for down; 0 = the default). Every split sums its parts in part
// order, so a split is deterministic (but not bit-equal to another split).
// cpu (optional): the CPU path (MoeCpuLink). Either the combine or a preceding wait launch joins it.
MoeEvents moe_decode(sycl::queue &q, const MoeShape &s, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                     const MoeWire *wire, int parity, moe_bf16 *out, int gu_ksplit = 0, int dn_ksplit = 0, const MoeCpuLink *cpu = nullptr);
// The device state words a MoeCpuLink needs, initialised (counter 0, on).
sycl::event moe_cpu_state_init(sycl::queue &q, uint32_t *state);

// A decode step's combine that moe_decode left pending (MoeScratch::pending): the combine's arguments.
struct MoeCombine {
  int rows = 0, hidden = 0, topk = 0;
  const MoeRoute *route = nullptr;
  const float *partial = nullptr;
  const MoeWire *wire = nullptr;  // as moe_decode's; it must live until the launch below
  int parity = 0;
  moe_bf16 *out = nullptr;
};
inline SumWire sum_wire(const MoeWire *w) { return !w ? SumWire::none : w->owner.on() ? SumWire::owner : w->quad.on() ? SumWire::quad : SumWire::pair; }
// The combine inside the next hyper-connection mixer's combine + norm (residual/hc.hpp, HcPending::moe): one launch
// runs the pending combine with its exchange - the combine's slots and words, so the peer cards may run the combine -
// writes its rows to mc.out, and combines + normalises the residual streams from them: the bits of the combine followed
// by hc_combine_norm_fast with block = mc.out. Shapes: the two-card and four-card mailbox sums (not by owner, not one
// card), steps of <= 32 rows, the mixer's 4 streams at hidden 2048 or 2560 (comm/row_sum.hpp moe_sum_in_mixer).
struct HcShape;
bool moe_combine_norm_supported(const HcShape &hs, int rows, const MoeWire *wire);
sycl::event moe_combine_norm(sycl::queue &q, const MoeCombine &mc, const HcShape &hs, moe_bf16 *res, const float *inj, int inj_ld, int inj_col,
                             const moe_bf16 *norm_w, moe_bf16 *xn);

// Launch 2 alone (tests): logits fp32 [row_shape(rows)][ld] (column E = the shared gate logit when MoeShape::shared_gate).
// route_bias: device fp32 [experts], read when MoeShape::route_bias (sigmoid_norm).
sycl::event moe_route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                      const float *route_bias = nullptr);
// The prompt group's pass A (moe_cpu.hpp MoeCpuGroup): moe_decode's router and route launches for one chunk of 1..32 rows,
// nothing more. The route writes sc.route and, through `cpu` (the chunk's own mailbox, its x rows in the group's host x,
// a device state of its own), the chunk's pool list and x rows, as moe_decode's route does; no pool polls that mailbox.
// sc.hits is not counted. bf16 x only (no a8, no rot), tp, MoeWeights::cold.
MoeEvents moe_route_group(sycl::queue &q, const MoeShape &s, int rows, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeCpuLink &cpu);

// ---- host reference ----------------------------------------------------------------------------
// One expert as the checkpoint stores it, dequantised: w[k][n] = (q - 8) * scale (float).
struct MoeRefExpert {
  std::vector<float> gate, up;  // [hidden][inter] (k-major, as GPTQ)
  std::vector<float> down;  // [inter][hidden]
};
struct MoeRefWeights {
  std::vector<float> router;  // [E][hidden] (bf16 values)
  std::vector<float> shared_gate;  // [hidden]; may be empty when !MoeShape::shared_gate
  std::vector<float> route_bias;  // [E] fp32 (MoeShape::route_bias); empty = none
  std::vector<float> s_gate, s_up;  // [shared_inter][hidden] (dequantised int8)
  std::vector<float> s_down;  // [hidden][shared_inter]
  // expert(e) -> dequantised expert (fetched lazily; only routed experts are needed)
  std::vector<const MoeRefExpert *> experts;  // [E], null where not provided
};
// h vectors keyed (row, expert) for routed experts and (row, -1 - card) for a card's shared
// half (the shared key holds all shared_inter columns, zeros outside that card's half).
using MoeRefH = std::map<std::pair<int, int>, std::vector<float>>;
struct MoeRefOut {
  std::vector<int32_t> ids;  // [rows][topk]
  std::vector<float> topw;  // [rows][topk]
  std::vector<float> logits;  // [rows][E] bf16-rounded
  std::vector<float> out;  // [rows][hidden] (bf16 values)
  MoeRefH h;  // the reference's own h (bf16 values)
};
// Routing only (needs the router, and route_bias when MoeShape::route_bias): fills ids / topw / logits.
void moe_route_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o);
// The same from given logits (fp32 [rows][ld], rounded to bf16 inside, as the route launch does); route_bias fp32
// [experts] or null (needed when MoeShape::route_bias).
void moe_route_ref_logits(const MoeShape &s, int rows, const float *logits, int ld, const float *route_bias, MoeRefOut &o);
// The whole block with the same EP grouping as the device (cards from s.cards); the experts
// named by the routing must be present in w.experts. force (optional): use these h vectors
// instead of computing them (teacher forcing at the h rounding point: one bf16 flip of h moves
// a whole output row by a fraction of an ulp, so the down half is checked from the device's h).
void moe_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o, const MoeRefH *force = nullptr);

}  // namespace xenithium:kernels
