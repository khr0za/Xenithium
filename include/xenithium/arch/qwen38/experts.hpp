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
// expert's checkpoint bytes: 8-bit experts read 3 x hidden x inter code bytes each, int8g32 ones their scales too (1/16
// more), W4 ones a packed blob's stride).
[[nodiscard]] double expert_read_bytes_per_layer(const Config &c);
// A baked model's prepacked blobs (native_blob_dir) are two cards' equal halves of every expert: the bake writes that
// layout and no other, and nothing in the files names it. A load takes them only under expert TP with exactly those
// spans; every other load reads the checkpoint's tensors and packs its own cards' blobs.
inline constexpr int kPrepackedCards = 2;
[[nodiscard]] bool prepacked_experts_fit(const Config &c, bool moe_tp, const util::CardSpans &spans);
// Whether a load reads the routed experts ahead of their packing: every load but the one that takes a baked model's
// prepacked blobs (prepacked_experts_fit, native_blob_dir), which are read as they are placed.
[[nodiscard]] bool reads_experts_ahead(const std::string &model_dir, const Config &c, bool moe_tp, const util::CardSpans &spans);

// ---- 8-bit experts (Config::w8_experts), packed per card into the TP blob of Config::experts_format. Every format's blob has
// kernels::Fp8ExpertLayout's sections. One expert has 6 checkpoint tensors, {gate, up, down}_proj.{weight, scales}, nvfp4 9:
//   fp8      F8_E4M3 [out][in] + weight_scale_inv F32 [out / 128][in / 128]  (kernels/moe/fp8_experts.hpp; the Qwen4 FP8 checkpoint)
//   int8     I8 [out][in] + weight_scale F32 [out]                           (i8_experts.hpp; blueshift-bake rtn --bits 8)
//   int8g32  I8 [out][in] + weight_scale BF16 [out][in / 32]                 (i8g32_experts.hpp; rtn --bits 8 --group 32)
//   nvfp4    U8 [out][in / 2] + weight_scale F8_E4M3 [out][in / 16] + weight_scale_2 F32 (nvfp4_experts.hpp; rtn --format nvfp4)
// A tensor-name prefix names the experts of one MoE: layer_experts_prefix(L) for the trunk, "mtp.layers.0.mlp.experts."
// for the checkpoint's MTP layer. These throw for a config without 8-bit experts.
std::string layer_experts_prefix(int layer);  // kPrefix + "layers.L.mlp.experts."
// The blob layout of a card with this span.
kernels::Fp8ExpertLayout w8_expert_layout(const Config &c, util::CardSpan span);
// The tensors in the order above (gate weight, gate scales, up ..; nvfp4: gate weight, weight_scale, weight_scale_2, up ..);
// for bulk reads.
std::vector<const model::TensorInfo *> expert_tensors_w8(const model::Checkpoint &ck, const Config &c, const std::string &prefix, int expert);
// Throws on a dtype or shape other than the format's.
void check_expert_w8(const Config &c, const std::vector<const model::TensorInfo *> &t);
// The blob of one expert on the card whose layout `lay` is, from those tensors' bytes (lay.stride bytes, the padding
// zeroed; the scales read in place).
void pack_expert_w8(const Config &c, const kernels::Fp8ExpertLayout &lay, std::span<const uint8_t *const> bytes, uint8_t *out);
// The same from bytes already read into buf, the tensors checked.
void pack_expert_w8(const Config &c, const kernels::Fp8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix,
                    int expert, uint8_t *out);

// A bake's prepacked per-card TP2 blobs of one layer, relative to <model>/native. The name carries the blob format, so
// a file of another format or version is never read as this one:
//   int4  "/experts-LNN.s4.tp2": pack_expert's bytes split by moe_split_tp. The ".s4" names the gate|up order; files
//         without it (experts-LNN.tp2) were written in the nibble order before it and are refused by native_blob_dir.
//   int8  "/experts-LNN.w8r1.tp2": kernels::i8_pack_expert's blobs (format "w8r1").
//   int8g32  "/experts-LNN.w8g32.tp2": kernels::i8g32_pack_expert's blobs (format "w8g32").
// Each holds card 0's [experts][stride] bytes, then card 1's; the load checks the exact file size. The other formats have
// no prepacked file: native_expert_file throws for them.
std::string native_expert_file(int layer, Config::ExpertFormat format = Config::ExpertFormat::int4);
// <model_dir>/native when it holds prepacked blobs of the model's format (layer 0's file), nullopt when it holds none of
// that format. int4: throws when it holds only the older nibble-order files, naming the command that rewrites them.
std::optional<std::string> native_blob_dir(const std::string &model_dir, Config::ExpertFormat format = Config::ExpertFormat::int4);

}  // namespace xenithium::arch::qwen38
