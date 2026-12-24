// Changed by khr0za.
#include "xenithium/arch/qwen38/experts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>
#include <stdexcept>

#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/i8g32_experts.hpp"
#include "xenithium/kernels/moe/nvfp4_experts.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;
using Format = Config::ExpertFormat;

namespace {

// The blob format's name in a prepacked file's, nullptr for a format without prepacked files.
const char *native_tag(Format format) {
  switch (format) {
    case Format::int4: return "s4";
    case Format::int8: return "w8r1";
    case Format::int8g32: return "w8g32";
    case Format::fp8:
    case Format::nvfp4:
    case Format::bf16: break;
  }
  return nullptr;
}

[[noreturn]] void not_w8(const char *who) { throw std::logic_error(std::string("qwen38 ") + who + ": the experts are not 8-bit"); }

}  // namespace

ExpertLayout ExpertLayout::of(const Config &c) {
  ExpertLayout l;
  l.hidden = c.hidden;
  l.inter = c.moe_inter;
  const size_t H = static_cast<size_t>(c.hidden), I = static_cast<size_t>(c.moe_inter);
  l.gu_codes = 0;
  l.dn_codes = l.gu_codes + H * 2 * I / 2;
  l.gu_scales = l.dn_codes + I * H / 2;
  l.dn_scales = l.gu_scales + H / k::kW4Group * 2 * I * 2;
  l.bytes = l.dn_scales + I / k::kW4Group * H * 2;
  l.stride = (l.bytes + 4095) / 4096 * 4096;
  if (l.dn_codes % 4096 || l.gu_scales % 512) throw std::runtime_error("qwen38 expert layout: sections not aligned for these dims");
  return l;
}

std::string expert_name(int layer, int expert, const char *proj, const char *part) {
  return std::string(kPrefix) + "layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + "." + proj + "." +
         part;
}

double expert_read_bytes_per_layer(const Config &c) {
  const double codes = 3.0 * c.hidden * c.moe_inter;
  const double each = c.int8g32_experts() ? codes * (1.0 + 2.0 / k::kI8g32K)
                      : c.nvfp4_experts() ? codes * (0.5 + 1.0 / k::kNvfp4ExpertK)
                      : c.w8_experts()    ? codes
                                          : static_cast<double>(ExpertLayout::of(c).stride);
  return static_cast<double>(c.experts) * each;
}

bool prepacked_experts_fit(const Config &c, bool moe_tp, const util::CardSpans &spans) {
  return moe_tp && spans.cards == kPrepackedCards && spans == k::moe_even_spans(c.moe_inter, kPrepackedCards);
}

bool reads_experts_ahead(const std::string &model_dir, const Config &c, bool moe_tp, const util::CardSpans &spans) {
  return !(prepacked_experts_fit(c, moe_tp, spans) && native_blob_dir(model_dir, c.experts_format));
}

std::string native_expert_file(int layer, Format format) {
  const char *tag = native_tag(format);
  if (!tag) throw std::logic_error("qwen38 native_expert_file: this expert format has no prepacked blobs");
  char name[40];
  std::snprintf(name, sizeof name, "/experts-L%02d.%s.tp2", layer, tag);
  return name;
}

std::optional<std::string> native_blob_dir(const std::string &model_dir, Format format) {
  if (!native_tag(format)) return std::nullopt;
  const std::string dir = model_dir + "/native";
  if (std::filesystem::exists(dir + native_expert_file(0, format))) return dir;
  if (format == Format::int4 && std::filesystem::exists(dir + "/experts-L00.tp2"))
    throw std::runtime_error(dir + " holds prepacked expert blobs in the older nibble order (experts-LNN.tp2); the engine reads the gate|up codes in the s4 order now: "
                             "rewrite them with `blueshift-bake pack-native --model <checkpoint> --out " + dir + "` (or remove the files to pack at load)");
  return std::nullopt;
}

std::vector<const model::TensorInfo *> expert_tensors(const model::Checkpoint &ck, int layer, int expert) {
  std::vector<const model::TensorInfo *> v;
  for (const char *proj : {"gate_proj", "up_proj", "down_proj"})
    for (const char *part : {"qweight", "qzeros", "scales"}) v.push_back(&ck.at(expert_name(layer, expert, proj, part)));
  return v;
}

std::string layer_experts_prefix(int layer) { return std::string(kPrefix) + "layers." + std::to_string(layer) + ".mlp.experts."; }

k::Fp8ExpertLayout w8_expert_layout(const Config &c, util::CardSpan span) {
  switch (c.experts_format) {
    case Format::fp8: return k::fp8_expert_layout(c.hidden, c.moe_inter, span);
    case Format::int8: return k::i8_expert_layout(c.hidden, c.moe_inter, span);
    case Format::int8g32: return k::i8g32_expert_layout(c.hidden, c.moe_inter, span);
    case Format::nvfp4: return k::nvfp4_expert_layout(c.hidden, c.moe_inter, span);
    case Format::int4:
    case Format::bf16: break;
  }
  not_w8("w8_expert_layout");
}

std::vector<const model::TensorInfo *> expert_tensors_w8(const model::Checkpoint &ck, const Config &c, const std::string &prefix, int expert) {
  std::vector<const model::TensorInfo *> v;
  const std::string p = prefix + std::to_string(expert) + ".";
  for (const char *proj : {"gate_proj.", "up_proj.", "down_proj."}) {
    for (const char *part : {"weight", c.fp8_experts() ? "weight_scale_inv" : "weight_scale"}) v.push_back(&ck.at(p + proj + part));
    if (c.nvfp4_experts()) v.push_back(&ck.at(p + proj + "weight_scale_2"));
  }
  return v;
}

void check_expert_w8(const Config &c, const std::vector<const model::TensorInfo *> &t) {
  if (c.nvfp4_experts()) {
    if (t.size() != 9) throw std::runtime_error("qwen38 NVFP4 expert: want 9 tensors");
    for (size_t i = 0; i < t.size(); ++i) {
      const int64_t out = i < 6 ? c.moe_inter : c.hidden, in = i < 6 ? c.hidden : c.moe_inter;
      const bool ok = i % 3 == 0   ? t[i]->dtype == model::DType::u8 && t[i]->shape == std::vector<int64_t>{out, in / 2}
                      : i % 3 == 1 ? t[i]->dtype == model::DType::f8_e4m3 && t[i]->shape == std::vector<int64_t>{out, in / k::kNvfp4ExpertK}
                                   : t[i]->dtype == model::DType::f32 && t[i]->numel() == 1;
      if (!ok) throw std::runtime_error(t[i]->name + ": want U8 [out][in/2], F8_E4M3 [out][in/16] or one F32 for the NVFP4 expert layout");
    }
    return;
  }
  if (t.size() != 6) throw std::runtime_error("qwen38 8-bit expert: want 6 tensors");
  for (size_t i = 0; i < t.size(); ++i) {
    const int64_t out = i < 4 ? c.moe_inter : c.hidden, in = i < 4 ? c.hidden : c.moe_inter;
    model::DType dtype = c.fp8_experts() ? model::DType::f8_e4m3 : model::DType::i8;
    std::vector<int64_t> shape = {out, in};
    const char *want = c.fp8_experts() ? "F8_E4M3 [out][in]" : "I8 [out][in]";
    if (i % 2) {
      switch (c.experts_format) {
        case Format::fp8: dtype = model::DType::f32, shape = {out / k::kFp8Block, in / k::kFp8Block}, want = "F32 [out/128][in/128]"; break;
        case Format::int8: dtype = model::DType::f32, shape = {out}, want = "F32 [out]"; break;
        case Format::int8g32: dtype = model::DType::bf16, shape = {out, in / k::kI8g32K}, want = "BF16 [out][in/32]"; break;
        case Format::nvfp4:
        case Format::int4:
        case Format::bf16: not_w8("check_expert_w8");
      }
    }
    if (t[i]->dtype != dtype || t[i]->shape != shape) throw std::runtime_error(t[i]->name + ": want " + want + " for the 8-bit expert layout");
  }
}

void pack_expert_w8(const Config &c, const k::Fp8ExpertLayout &lay, std::span<const uint8_t *const> bytes, uint8_t *out) {
  if (bytes.size() != (c.nvfp4_experts() ? 9u : 6u)) throw std::logic_error("qwen38 pack_expert_w8: the wrong number of tensors");
  auto i8 = [&](size_t i) { return reinterpret_cast<const int8_t *>(bytes[i]); };
  auto bf16 = [&](size_t i) { return reinterpret_cast<const uint16_t *>(bytes[i]); };
  auto f32 = [&](size_t i) { return reinterpret_cast<const float *>(bytes[i]); };
  switch (c.experts_format) {
    case Format::fp8:
      return k::fp8_pack_expert(lay, {.gate = bytes[0], .up = bytes[2], .down = bytes[4], .gate_s = f32(1), .up_s = f32(3), .down_s = f32(5)}, out);
    case Format::int8: return k::i8_pack_expert(lay, {.gate = i8(0), .up = i8(2), .down = i8(4), .gate_s = f32(1), .up_s = f32(3), .down_s = f32(5)}, out);
    case Format::int8g32:
      return k::i8g32_pack_expert(lay, {.gate = i8(0), .up = i8(2), .down = i8(4), .gate_s = bf16(1), .up_s = bf16(3), .down_s = bf16(5)}, out);
    case Format::nvfp4: {
      auto one = [&](size_t i) {  // a scalar of a checkpoint file has no alignment
        float v;
        std::memcpy(&v, bytes[i], sizeof v);
        return v;
      };
      k::nvfp4_pack_expert(lay, {.gate = bytes[0], .up = bytes[3], .down = bytes[6], .gate_s = bytes[1], .up_s = bytes[4], .down_s = bytes[7],
                                 .gate_m = one(2), .up_m = one(5), .down_m = one(8)}, out);
      return;
    }
    case Format::int4:
    case Format::bf16: break;
  }
  not_w8("pack_expert_w8");
}

void pack_expert_w8(const Config &c, const k::Fp8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix,
                    int expert, uint8_t *out) {
  const auto t = expert_tensors_w8(ck, c, prefix, expert);
  check_expert_w8(c, t);
  std::vector<const uint8_t *> bytes;
  for (const auto *x : t) bytes.push_back(buf.data(*x));
  pack_expert_w8(c, lay, bytes, out);
}

void pack_expert(const ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, int layer, int expert,
                 uint8_t *out) {
  const int H = lay.hidden, I = lay.inter;
  auto t = [&](const char *proj, const char *part) -> const model::TensorInfo & {
    return ck.at(expert_name(layer, expert, proj, part));
  };
  for (const char *proj : {"gate_proj", "up_proj", "down_proj"}) {
    const auto &z = t(proj, "qzeros");
    const uint32_t *w = buf.as<uint32_t>(z);
    for (size_t i = 0; i < z.bytes / 4; ++i)
      if (w[i] != k::kW4ZeroWord) throw std::runtime_error(z.name + ": qzeros word " + std::to_string(i) + " is not symmetric");
  }
  k::pack_w4_gptq_cat_s4(buf.as<uint32_t>(t("gate_proj", "qweight")), buf.as<uint32_t>(t("up_proj", "qweight")), I, 2 * I, H,
                      out + lay.gu_codes);
  k::pack_w4_gptq(buf.as<uint32_t>(t("down_proj", "qweight")), H, I, out + lay.dn_codes);
  // gate|up scales: row g = gate row g | up row g (fp16 bytes copied, never converted).
  const uint8_t *gs = buf.data(t("gate_proj", "scales")), *us = buf.data(t("up_proj", "scales"));
  const size_t row = static_cast<size_t>(I) * 2;
  for (int g = 0; g < H / k::kW4Group; ++g) {
    std::memcpy(out + lay.gu_scales + g * 2 * row, gs + g * row, row);
    std::memcpy(out + lay.gu_scales + g * 2 * row + row, us + g * row, row);
  }
  std::memcpy(out + lay.dn_scales, buf.data(t("down_proj", "scales")), t("down_proj", "scales").bytes);
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
}

}  // namespace xenithium::arch::qwen38
