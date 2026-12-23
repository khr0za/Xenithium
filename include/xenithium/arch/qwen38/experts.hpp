// Changed by khr0za.
// Xenithium · qwen38 routed experts: the on-card blob layout and its packer.
//
// One expert = one contiguous blob, so placement (hot / cold / lent) moves whole blobs:
//
//   [gate|up codes]  W4 tiles, k = hidden, n = 2 x inter (gate columns, then up columns)
//   [down codes]     W4 tiles, k = inter,  n = hidden
//   [gate|up scales] fp16 [hidden / 128][2 x inter]  (row g = gate scales | up scales)
//   [down scales]    fp16 [inter / 128][hidden]
//
// Codes first keeps every tile block 4 KiB-aligned inside the blob for this model's dims;
// the stride between blobs is rounded up to 4 KiB. The checkpoint's qzeros are not stored:
// the packer checks that every qzeros word is the symmetric zero and throws otherwise.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/model/bulk_read.hpp"

namespace xenithium::arch::qwen38 {

struct ExpertLayout {
  int hidden = 0, inter = 0;
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;  // section offsets
  size_t bytes = 0;   // payload
  size_t stride = 0;  // bytes rounded up to 4 KiB: blob i starts at i * stride
  static ExpertLayout of(const Config &c);
};

// The 9 checkpoint tensors of one expert (gate/up/down x qweight/qzeros/scales), in a
// fixed order; for bulk reads.
std::vector<const model::TensorInfo *> expert_tensors(const model::Checkpoint &ck, int layer, int expert);

// Packs expert (layer, e) from bytes already read into `buf` into `out` (layout.stride
// bytes, the padding zeroed): the gate|up codes in the s4 operand order (pack_w4_gptq_cat_s4), the down codes in the
// nibble order. Throws on a non-symmetric qzeros word.
void pack_expert(const ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, int layer, int expert,
                 uint8_t *out);

std::string expert_name(int layer, int expert, const char *proj, const char *part);

// The host bytes the load's early expert reader holds for one MoE layer read ahead of its packing (every routed
// expert's checkpoint bytes: FP8 and int8 experts read 3 x hidden x inter code bytes each, W4 ones a packed blob's stride).
[[nodiscard]] double expert_read_bytes_per_layer(const Config &c);
// A baked model's prepacked blobs (native_blob_dir) are two cards' equal halves of every expert: the bake writes that
// layout and no other, and nothing in the files names it. A load takes them only under expert TP with exactly those
// spans; every other load reads the checkpoint's tensors and packs its own cards' blobs.
inline constexpr int kPrepackedCards = 2;
[[nodiscard]] bool prepacked_experts_fit(const Config &c, bool moe_tp, const util::CardSpans &spans);
// Whether a load reads the routed experts ahead of their packing: every load but the one that takes a baked model's
// prepacked blobs (prepacked_experts_fit, native_blob_dir), which are read as they are placed.
[[nodiscard]] bool reads_experts_ahead(const std::string &model_dir, const Config &c, bool moe_tp, const util::CardSpans &spans);

// ---- FP8 experts (Config::fp8_experts: the Qwen4 FP8 checkpoint), packed per card into kernels::fp8_expert_layout's TP blob.
// A tensor-name prefix names the experts of one MoE: layer_experts_prefix(L) for the trunk, "mtp.layers.0.mlp.experts."
// for the checkpoint's MTP layer.
std::string layer_experts_prefix(int layer);  // kPrefix + "layers.L.mlp.experts."
// The 6 checkpoint tensors of one expert, {gate, up, down}_proj.{weight, weight_scale_inv} in that order; for bulk reads.
std::vector<const model::TensorInfo *> expert_tensors_fp8(const model::Checkpoint &ck, const std::string &prefix, int expert);
// The blob of expert `expert` on the card whose layout `lay` is (kernels::fp8_expert_layout of the card's span) from bytes
// already read into buf (lay.stride bytes, the padding zeroed). Throws on a dtype or shape other than F8_E4M3 [out][in]
// + F32 [out/128][in/128].
void pack_expert_fp8(const kernels::Fp8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix, int expert,
                     uint8_t *out);
// The same check of one expert's tensors, for callers that read them their own way.
void check_expert_fp8(const kernels::Fp8ExpertLayout &lay, const std::vector<const model::TensorInfo *> &t);
// The packer's source from those six tensors' bytes, in expert_tensors_fp8's order (the F32 scales read in place).
kernels::Fp8ExpertSrc fp8_expert_src(std::span<const uint8_t *const, 6> bytes);

// ---- int8 experts (Config::int8_experts: blueshift-bake rtn --bits 8), packed per card into kernels::i8_expert_layout's
// TP blob. The FP8 helpers' forms: the 6 tensors are {gate, up, down}_proj.{weight, weight_scale}.
std::vector<const model::TensorInfo *> expert_tensors_i8(const model::Checkpoint &ck, const std::string &prefix, int expert);
// Throws on a dtype or shape other than I8 [out][in] + F32 [out].
void check_expert_i8(const kernels::I8ExpertLayout &lay, const std::vector<const model::TensorInfo *> &t);
void pack_expert_i8(const kernels::I8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix, int expert,
                    uint8_t *out);
kernels::I8ExpertSrc i8_expert_src(std::span<const uint8_t *const, 6> bytes);

// A bake's prepacked per-card TP2 blobs of one layer, relative to <model>/native. The name carries the blob format, so
// a file of another format or version is never read as this one:
//   int4  "/experts-LNN.s4.tp2": pack_expert's bytes split by moe_split_tp. The ".s4" names the gate|up order; files
//         without it (experts-LNN.tp2) were written in the nibble order before it and are refused by native_blob_dir.
//   int8  "/experts-LNN.w8r1.tp2": kernels::i8_pack_expert's blobs (format "w8r1").
// Both hold card 0's [experts][stride] bytes, then card 1's; the load checks the exact file size.
std::string native_expert_file(int layer, bool int8 = false);
// <model_dir>/native when it holds prepacked blobs of the model's format (layer 0's file; int8: the model has int8
// experts), nullopt when it holds none of that format. int4: throws when it holds only the older nibble-order files,
// naming the command that rewrites them.
std::optional<std::string> native_blob_dir(const std::string &model_dir, bool int8 = false);

}  // namespace xenithium::arch::qwen38
