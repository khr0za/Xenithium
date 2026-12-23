// Changed by khr0za.
// blueshift-probe: host-side helpers of the qwen35 subcommands (qwen35.cpp), shared with qwen35_gdn.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/model/checkpoint.hpp"

// A card's slice of one w4 spec rebuilt on the host from the raw tensors, independently of DenseStore, in the GPTQ
// orientation w4a16_ref takes: qweight [k/8][n] words, scales fp32 [k/128][n] (n padded as the store pads).
struct HostW4 {
  std::vector<uint32_t> gptq;
  std::vector<float> scales;
  int64_t rows = 0;
};
HostW4 host_w4_slice(const xenithium::model::Checkpoint &ck, const xenithium::model::DenseSpec &sp, const xenithium::model::BulkBuffer &buf,
                     const std::vector<const xenithium::model::TensorInfo *> &srcs, int c, int C, int n, int kk);
// The (packed, scale) tensor pairs of a w4 spec in either layout, appends after, as bulk_read takes them.
std::vector<const xenithium::model::TensorInfo *> w4_sources(const xenithium::model::Checkpoint &ck, const xenithium::model::DenseSpec &sp);
// Dequantised [n][k] floats of a host slice: (q - 8) x scale.
std::vector<float> deq_w4(const HostW4 &h, int n, int kk);
float f16_to_float(uint16_t h);

// A device MLP output against its host reference (both bf16 bits [rows][H]), as mlp35 gates it: an element is off when
// its bits differ, beyond the bound when it is further than 2 bf16 ulps (1 / 128 relative) of max(|ref|, the row's rms)
// away. Two chained bf16 roundings (gate / up, then h) come before the down sum: a one-ulp flip upstream moves a few %
// of the outputs by one ulp (layer 0: 1.9 %), so up to 5 % may be off, none beyond the bound.
struct MlpRefDiff {
  int max_ulp = 0;
  size_t off = 0, beyond = 0, elems = 0;
  double worst = 0;  // the largest distance, in units of max(|ref|, row rms)
  [[nodiscard]] bool within() const { return beyond == 0 && off * 20 <= elems; }
};
MlpRefDiff mlp_ref_diff(const std::vector<uint16_t> &got, const std::vector<uint16_t> &ref, int rows, int H);
