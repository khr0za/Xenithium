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

#include "xenithium/kernels/moe/tp_blob.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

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
  const double each = c.w8_experts() ? 3.0 * c.hidden * c.moe_inter : static_cast<double>(ExpertLayout::of(c).stride);
  return static_cast<double>(c.experts) * each;
}

bool prepacked_experts_fit(const Config &c, bool moe_tp, const util::CardSpans &spans) {
  return moe_tp && spans.cards == kPrepackedCards && spans == k::moe_even_spans(c.moe_inter, kPrepackedCards);
}

bool reads_experts_ahead(const std::string &model_dir, const Config &c, bool moe_tp, const util::CardSpans &spans) {
  return !(prepacked_experts_fit(c, moe_tp, spans) && native_blob_dir(model_dir, c.int8_experts()));
}

std::string native_expert_file(int layer, bool int8) {
  char name[32];
  std::snprintf(name, sizeof name, int8 ? "/experts-L%02d.w8r1.tp2" : "/experts-L%02d.s4.tp2", layer);
  return name;
}

std::optional<std::string> native_blob_dir(const std::string &model_dir, bool int8) {
  const std::string dir = model_dir + "/native";
  if (std::filesystem::exists(dir + native_expert_file(0, int8))) return dir;
  if (!int8 && std::filesystem::exists(dir + "/experts-L00.tp2"))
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

std::vector<const model::TensorInfo *> expert_tensors_fp8(const model::Checkpoint &ck, const std::string &prefix, int expert) {
  std::vector<const model::TensorInfo *> v;
  const std::string p = prefix + std::to_string(expert) + ".";
  for (const char *proj : {"gate_proj.", "up_proj.", "down_proj."})
    for (const char *part : {"weight", "weight_scale_inv"}) v.push_back(&ck.at(p + proj + part));
  return v;
}

void check_expert_fp8(const k::Fp8ExpertLayout &lay, const std::vector<const model::TensorInfo *> &t) {
  const int64_t H = lay.hidden, I = lay.inter, B = k::kFp8Block;
  const std::vector<int64_t> shp[6] = {{I, H}, {I / B, H / B}, {I, H}, {I / B, H / B}, {H, I}, {H / B, I / B}};
  if (t.size() != 6) throw std::runtime_error("qwen38 fp8 expert: want 6 tensors");
  for (int i = 0; i < 6; ++i) {
    const model::DType want = i % 2 ? model::DType::f32 : model::DType::f8_e4m3;
    if (t[static_cast<size_t>(i)]->dtype != want || t[static_cast<size_t>(i)]->shape != shp[i])
      throw std::runtime_error(t[static_cast<size_t>(i)]->name + ": want " + (i % 2 ? "F32 [out/128][in/128]" : "F8_E4M3 [out][in]") + " for the FP8 expert layout");
  }
}

void pack_expert_fp8(const k::Fp8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix, int expert, uint8_t *out) {
  const auto t = expert_tensors_fp8(ck, prefix, expert);
  check_expert_fp8(lay, t);
  std::array<const uint8_t *, 6> bytes{};
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = buf.data(*t[i]);
  k::fp8_pack_expert(lay, fp8_expert_src(bytes), out);
}

k::Fp8ExpertSrc fp8_expert_src(std::span<const uint8_t *const, 6> bytes) {
  auto f32 = [](const uint8_t *p) { return reinterpret_cast<const float *>(p); };
  return {.gate = bytes[0], .up = bytes[2], .down = bytes[4], .gate_s = f32(bytes[1]), .up_s = f32(bytes[3]), .down_s = f32(bytes[5])};
}

std::vector<const model::TensorInfo *> expert_tensors_i8(const model::Checkpoint &ck, const std::string &prefix, int expert) {
  std::vector<const model::TensorInfo *> v;
  const std::string p = prefix + std::to_string(expert) + ".";
  for (const char *proj : {"gate_proj.", "up_proj.", "down_proj."})
    for (const char *part : {"weight", "weight_scale"}) v.push_back(&ck.at(p + proj + part));
  return v;
}

void check_expert_i8(const k::I8ExpertLayout &lay, const std::vector<const model::TensorInfo *> &t) {
  const int64_t H = lay.hidden, I = lay.inter;
  const std::vector<int64_t> shp[6] = {{I, H}, {I}, {I, H}, {I}, {H, I}, {H}};
  if (t.size() != 6) throw std::runtime_error("qwen38 int8 expert: want 6 tensors");
  for (int i = 0; i < 6; ++i) {
    const model::DType want = i % 2 ? model::DType::f32 : model::DType::i8;
    if (t[static_cast<size_t>(i)]->dtype != want || t[static_cast<size_t>(i)]->shape != shp[i])
      throw std::runtime_error(t[static_cast<size_t>(i)]->name + ": want " + (i % 2 ? "F32 [out]" : "I8 [out][in]") + " for the int8 expert layout");
  }
}

void pack_expert_i8(const k::I8ExpertLayout &lay, const model::Checkpoint &ck, const model::BulkBuffer &buf, const std::string &prefix, int expert,
                    uint8_t *out) {
  const auto t = expert_tensors_i8(ck, prefix, expert);
  check_expert_i8(lay, t);
  std::array<const uint8_t *, 6> bytes{};
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = buf.data(*t[i]);
  k::i8_pack_expert(lay, i8_expert_src(bytes), out);
}

k::I8ExpertSrc i8_expert_src(std::span<const uint8_t *const, 6> bytes) {
  auto i8 = [](const uint8_t *p) { return reinterpret_cast<const int8_t *>(p); };
  auto f32 = [](const uint8_t *p) { return reinterpret_cast<const float *>(p); };
  return {.gate = i8(bytes[0]), .up = i8(bytes[2]), .down = i8(bytes[4]), .gate_s = f32(bytes[1]), .up_s = f32(bytes[3]), .down_s = f32(bytes[5])};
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
