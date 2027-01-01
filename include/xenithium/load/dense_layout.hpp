// Xenithium · how an arch module's dense plan lies on the cards: each tensor's slice per card (which source rows, the
// columns, the packed format) and the VRAM it takes, from the checkpoint's tensor headers alone (no tensor data, no
// device). The dense store (load/dense_store.hpp) loads exactly these slices; the memory plan sums the same bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/card_spans.hpp"

namespace xenithium::load {

// Every slice starts on this boundary within its card's block.
inline constexpr size_t kDenseAlign = 4096;
[[nodiscard]] constexpr size_t dense_align_up(size_t v) { return (v + kDenseAlign - 1) / kDenseAlign * kDenseAlign; }

// The rows of a [d0][...] tensor that card `card` of `cards` holds under a rows split with
// these sections (empty = one section): each section's contiguous 1/cards, in section order.
std::vector<std::pair<int64_t, int64_t>> slice_rows(int64_t d0, const std::vector<int64_t> &sections, int card, int cards);

// The logical k (input columns) of a packed int4 tensor in its layout.
[[nodiscard]] int64_t w4_k(const model::TensorInfo &t, model::DenseSpec::W4Layout layout);

// One tensor's slice on one card: where its rows come from and what it takes there.
struct DenseSlice {
  size_t spec = 0;  // index in the plan
  int card = 0;
  const model::TensorInfo *t = nullptr;
  std::vector<std::pair<int64_t, int64_t>> src_rows{};  // source row ranges, in slice order
  std::vector<const model::TensorInfo *> src_t{};  // the tensor of each range (appends)
  std::vector<const model::TensorInfo *> src_s{};  // w4: the scale tensor of each range
  std::vector<const model::TensorInfo *> src_z{};  // w4 gptq: the qzeros tensor of each range; ct_zp: weight_zero_point
  int64_t G = 128;  // w4: k per scale (ct_zp: 32)
  // w4 ct_zp: the zero-point nibbles [k/64][rows_pad] within the slice; affine: the bf16 biases [k/64][rows_pad]
  size_t zero_off = 0;
  int64_t col0 = 0;  // first source column (cols split; w4: in k elements)
  int64_t rows = 0, cols = 0, rows_pad = 0;  // slice; rows padded to 16 for matrices (w4: cols = k)
  size_t esize = 0;  // source element size
  size_t bytes = 0, scale_off = 0;  // its VRAM (aligned) and its scales' offset within it
  size_t payload = 0;  // the bytes of the data and scales themselves
};

// Every (spec, card) slice of a plan, in plan order then card order; a host-split tensor once (card 0). Throws on a
// tensor the plan cannot store as declared (its name and the reason).
[[nodiscard]] std::vector<DenseSlice> dense_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, int cards);

// The VRAM a plan's slices take on each card (host-split tensors apart).
[[nodiscard]] std::vector<size_t> dense_card_bytes(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, int cards);

// What one slice holds of the dimension its spec splits: under a rows split the rows taken of the spec's tensor and
// of each appended tensor (one part each, in that order), under a cols split the columns. Throws for a slice that is
// not one range per tensor (a rows split with sections, row ranges or peer rows; a tensor that is not split).
struct SlicePart {
  std::string tensor;
  int64_t begin = 0, end = 0;
};
[[nodiscard]] std::vector<SlicePart> slice_parts(const model::DenseSpec &sp, const DenseSlice &slice);

// The int8 codes of `parts` packed [n][k] slices (kernels/pack.hpp pack_dense_i8, k % 128 == 0) as one packed matrix: the
// byte runs of slice s, which holds the matrix's rows [s n, (s + 1) n) (by_rows) or its columns [s k, (s + 1) k).
struct DenseRun {
  size_t from, to, bytes;
};
[[nodiscard]] std::vector<DenseRun> join_dense_i8(int n, int k, int parts, int s, bool by_rows);

// The check of matrices that cut ONE dimension between the cards: a matrix split by rows, the tensors appended to it
// and the matrix that reads their outputs as its columns (an MLP's gate, up and down over the intermediate columns).
// Nothing but this ties their cuts together: with each cut the right size, a row range of one tensor and a column
// offset of another can differ and every shape still fits. Throws std::runtime_error naming the tensor and both ranges
// unless every part of the slices of `specs` (indices into `plan`) is its card's range of `spans`, and the spans tile
// [0, size) in whole `piece`s.
void check_slices_follow(const std::vector<model::DenseSpec> &plan, const std::vector<DenseSlice> &slices, std::span<const size_t> specs,
                         const util::CardSpans &spans, int64_t size, int piece);

}  // namespace xenithium::load
