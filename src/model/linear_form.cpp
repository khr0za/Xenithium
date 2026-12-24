#include "xenithium/model/linear_form.hpp"

#include <algorithm>
#include <cstring>
#include <string_view>

namespace xenithium::model {

namespace {

constexpr std::string_view kWeight = ".weight";

std::string part_name(const std::string &name, const char *which) {
  return name.ends_with(kWeight) ? name.substr(0, name.size() - kWeight.size()) + "." + which : std::string();
}

std::string shape_text(const TensorInfo &t) {
  std::string s = t.dtype_str + " [";
  for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(t.shape[i]);
  return s + "]";
}

}  // namespace

LinearForm linear_form(const Checkpoint &ck, const std::string &name) {
  const TensorInfo *t = ck.find(name);
  if (!t) return ck.find(part_name(name, "weight_packed")) && ck.find(part_name(name, "weight_global_scale")) ? LinearForm::nvfp4_ct : LinearForm::dense;
  if (t->dtype == DType::u8 && ck.find(part_name(name, "weight_scale_2"))) return LinearForm::nvfp4;
  if (t->dtype == DType::f8_e4m3 && ck.find(part_name(name, "weight_scale"))) return LinearForm::fp8;
  return LinearForm::dense;
}

const TensorInfo *linear_tensor(const Checkpoint &ck, const std::string &name) {
  const TensorInfo *t = ck.find(name);
  return t ? t : ck.find(part_name(name, "weight_packed"));
}

const TensorInfo &linear_scale(const Checkpoint &ck, const std::string &name) { return ck.at(part_name(name, "weight_scale")); }
const TensorInfo &linear_scale2(const Checkpoint &ck, const std::string &name) {
  return ck.at(part_name(name, linear_form(ck, name) == LinearForm::nvfp4_ct ? "weight_global_scale" : "weight_scale_2"));
}

float nvfp4_scale2(LinearForm form, const uint8_t *data) {
  float s;
  std::memcpy(&s, data, 4);
  return form == LinearForm::nvfp4_ct ? 1.f / s : s;
}

int64_t linear_k(const TensorInfo &t, LinearForm form) {
  const int64_t cols = t.shape.empty() ? 1 : t.numel() / std::max<int64_t>(1, t.dim(0));
  return is_nvfp4(form) ? cols * 2 : cols;
}

std::string linear_problem(const Checkpoint &ck, const std::string &name, int64_t n, int64_t k) {
  const TensorInfo *t = linear_tensor(ck, name);
  if (!t) return "missing " + name;
  const std::string want = "[" + std::to_string(n) + ", " + std::to_string(k) + "]";
  const auto is = [](const TensorInfo *x, DType dt, const std::vector<int64_t> &shape) { return x && x->dtype == dt && x->shape == shape; };
  switch (linear_form(ck, name)) {
    case LinearForm::nvfp4:
    case LinearForm::nvfp4_ct: {
      const TensorInfo *s = ck.find(part_name(name, "weight_scale")), *g = &linear_scale2(ck, name);
      if (!is(t, DType::u8, {n, k / 2}) || k % kNvfp4Group) return name + ": " + shape_text(*t) + ", want NVFP4 " + want + " as U8 [n, k / 2]";
      if (!is(s, DType::f8_e4m3, {n, k / kNvfp4Group})) return name + ": its weight_scale is not F8_E4M3 [n, k / 16]";
      if (g->dtype != DType::f32 || g->numel() != 1) return name + ": its fp32 scale is not one F32";
      return {};
    }
    case LinearForm::fp8: {
      const TensorInfo *s = ck.find(part_name(name, "weight_scale"));
      if (!is(t, DType::f8_e4m3, {n, k})) return name + ": " + shape_text(*t) + ", want FP8 " + want;
      if (s->dtype != DType::f32 || (s->numel() != 1 && s->numel() != n)) return name + ": its weight_scale is not F32, one or one per row";
      return {};
    }
    default:
      if ((t->dtype != DType::bf16 && t->dtype != DType::f16) || t->shape != std::vector<int64_t>{n, k})
        return name + ": " + shape_text(*t) + ", want BF16 / F16 " + want;
      return {};
  }
}

DenseSpec::Store linear_store(const Checkpoint &ck, const std::string &name, DenseSpec::Store bf16_as, int dense_bytes) {
  if (dense_bytes == 2) return DenseSpec::Store::bf16;
  switch (linear_form(ck, name)) {
    case LinearForm::nvfp4:
    case LinearForm::nvfp4_ct: return DenseSpec::Store::nvfp4;
    case LinearForm::fp8: return DenseSpec::Store::i8g32;
    default: return bf16_as;
  }
}

double linear_store_bytes(DenseSpec::Store store) {
  return store == DenseSpec::Store::nvfp4 ? 0.5 + 1.0 / kNvfp4Group : store == DenseSpec::Store::i8g32 ? 1.0 + 2.0 / kernels::kI8G32 : 2.0;
}

Bf16Rows::Bf16Rows(const TensorInfo &t, LinearForm form, const uint8_t *data, const uint8_t *scale, int64_t scales, const uint8_t *scale2)
    : form_(form), f16_(t.dtype == DType::f16), k_(linear_k(t, form)), scales_(scales), data_(data), scale_(scale) {
  if (is_nvfp4(form)) {
    nvfp4_ = nvfp4_table(nvfp4_scale2(form, scale2));
  } else if (form == LinearForm::fp8) {
    for (int c = 0; c < 256; ++c) e4m3_[static_cast<size_t>(c)] = kernels::e4m3_value(static_cast<uint8_t>(c));
  }
}

const uint16_t *Bf16Rows::row(int64_t row, int64_t col0, int64_t cols, std::vector<uint16_t> &tmp) const {
  const auto at = static_cast<size_t>(row * k_ + col0);
  if (form_ == LinearForm::dense && !f16_) return reinterpret_cast<const uint16_t *>(data_) + at;
  if (tmp.size() < static_cast<size_t>(cols)) tmp.resize(static_cast<size_t>(cols));
  if (is_nvfp4(form_)) {
    nvfp4_row(nvfp4_, data_ + at / 2, scale_ + at / kNvfp4Group, static_cast<int>(cols), tmp.data());
  } else if (form_ == LinearForm::fp8) {
    float s;
    std::memcpy(&s, scale_ + (scales_ == 1 ? 0 : row) * 4, 4);
    for (size_t i = 0; i < static_cast<size_t>(cols); ++i) tmp[i] = kernels::bf16_bits(e4m3_[data_[at + i]] * s);
  } else {
    const auto *src = reinterpret_cast<const _Float16 *>(data_) + at;
    for (size_t i = 0; i < static_cast<size_t>(cols); ++i) tmp[i] = kernels::bf16_bits(static_cast<float>(src[i]));
  }
  return tmp.data();
}

}  // namespace xenithium::model
