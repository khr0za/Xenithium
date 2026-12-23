// Changed by khr0za.
// Xenithium · host-side placement of a DFlash 2 / DSpine drafter's tensors (no SYCL).
// dflash_dense_plan is shared by the loader and the host tests: a bf16 `.weight` Linear keeps the
// existing path (int8 / bf16, or RTN int4 for q / o / gate | up / down at dense_bytes 4); a GPTQ
// int4 Linear (`.qweight` / `.scales` / `.qzeros`, sym, group 128, no act order: DFlashConfig::load checks the
// checkpoint's quantization_config) reuses the 27B body's layout (kept int4 where the drafter would RTN, otherwise
// dequantised to the dense precision). A ModelOpt NVFP4 Linear (`.weight_scale_2`) is not in the DenseStore's plan: it is
// listed apart (DFlashNvfp4) and DFlash::load_nvfp4 dequantises it to the dense precision.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch {

// One matrix from NVFP4 Linears: its modules' rows one after another (k | v, gate | up), each split over the cards.
struct DFlashNvfp4 {
  std::string key;  // `<first module>.weight`, the drafter's lookup name
  std::vector<std::string> modules;
  model::DenseSpec::Split split = model::DenseSpec::Split::rows;  // rows or cols
};
struct DFlashShape {
  int n = 0, k = 0;
};
// One card's slice. Throws unless every module has the NVFP4 tensors' dtypes and shapes and splits in whole groups.
[[nodiscard]] DFlashShape dflash_nvfp4_shape(const model::Checkpoint &ck, const DFlashNvfp4 &m, int cards);
// Every card's slice [card][n x k] as bf16 bits, read from the checkpoint and dequantised (model/nvfp4.hpp).
[[nodiscard]] std::vector<std::vector<uint16_t>> dflash_nvfp4_read(const model::Checkpoint &ck, const DFlashNvfp4 &m, int cards, int threads);
// The bytes one card holds of them: packed tiles, bf16 (dense_bytes 2) or int8 with an fp32 scale per row.
[[nodiscard]] size_t dflash_nvfp4_card_bytes(const model::Checkpoint &ck, const std::vector<DFlashNvfp4> &mats, int cards, int dense_bytes);
// fn(r0, r1) over [0, n) in whole 16-row blocks on up to `threads` threads; fn must not throw.
void dflash_rows_parallel(int n, int threads, const std::function<void(int, int)> &fn);

// layers = DFlashConfig::layers; dspine = Kind::dspine (no convolution / selector).
// dense_bytes 1 = int8 per row, 2 = bf16, 4 = int4 by RTN (q, o, gate | up, down; the rest int8; refused with NVFP4).
// nvfp4: takes the NVFP4 matrices; a checkpoint that has some throws without it.
std::vector<model::DenseSpec> dflash_dense_plan(const model::Checkpoint &ck, int layers, int dense_bytes, bool dspine = false,
                                                std::vector<DFlashNvfp4> *nvfp4 = nullptr);

// The first of the 128 special-token rows a draft vocabulary keeps: the target's first eos id rounded down to 64.
// Throws when the target names no eos.
[[nodiscard]] int64_t dflash_specials_row(const std::vector<int64_t> &eos);

// The target's lm_head rows a draft vocabulary keeps on the cards: ids [0, vocab) and the 128 rows from `specials`
// (the first eos rounded down to 64), split by rows; int4 rows from a GPTQ head (head_w4), an affine int4 head's own
// rows (arch flint), else int8 / bf16 by dense_bytes. Throws when the target has no such head.
model::DenseSpec dflash_head_spec(const model::Checkpoint &target, int64_t vocab, int64_t specials, bool head_w4, int dense_bytes);

// The rows of each drafter layer's KV ring per slot: the window plus a block's and a verify's rows (no slot read is
// rewritten in a pass), the target's widest step at least the 64-row shape's, in whole 128-row tiles.
[[nodiscard]] int dflash_ring_rows(int window, int step_rows);

}  // namespace xenithium::arch
