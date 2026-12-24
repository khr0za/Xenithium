// Xenithium · how a checkpoint stores one Linear `<module>.weight`, from its tensor headers, and its rows as bf16.
//   dense  BF16 / F16 [n][k]
//   fp8    F8_E4M3 [n][k], weight_scale F32 (one, or one per row): value = e4m3 x scale (ModelOpt FP8)
//   nvfp4  U8 [n][k / 2] E2M1 codes, weight_scale F8_E4M3 [n][k / 16], weight_scale_2 F32: value = e2m1 x e4m3 x scale_2
//   nvfp4_ct  the same as compressed-tensors writes it: `<module>.weight_packed` in the place of `<module>.weight`, and
//             weight_global_scale F32: value = e2m1 x e4m3 / global_scale
// `name` is `<module>.weight` for every form. Activation scales (input_scale, input_global_scale) are not read: the engine's
// activations are bf16.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/nvfp4.hpp"

namespace xenithium::model {

enum class LinearForm : uint8_t { dense, fp8, nvfp4, nvfp4_ct };
inline bool is_nvfp4(LinearForm f) { return f == LinearForm::nvfp4 || f == LinearForm::nvfp4_ct; }

// The form of tensor `name`; a tensor without ModelOpt's scales beside it is dense (or raw bytes, whatever its type).
LinearForm linear_form(const Checkpoint &ck, const std::string &name);
// The tensor that holds Linear `name`: itself, or its `.weight_packed`; null without either.
const TensorInfo *linear_tensor(const Checkpoint &ck, const std::string &name);
// The scales beside it: weight_scale, and an NVFP4 one's fp32 scale (nvfp4_scale2 gives its value).
const TensorInfo &linear_scale(const Checkpoint &ck, const std::string &name);
const TensorInfo &linear_scale2(const Checkpoint &ck, const std::string &name);
float nvfp4_scale2(LinearForm form, const uint8_t *data);  // the factor of e2m1 x e4m3, from linear_scale2's bytes
int64_t linear_k(const TensorInfo &t, LinearForm form);  // the input columns
// Empty when `name` is an [n][k] Linear in one of the forms, else what is wrong with it.
std::string linear_problem(const Checkpoint &ck, const std::string &name, int64_t n, int64_t k);

// How the cards hold Linear `name`. dense_bytes 1: NVFP4 as stored, FP8 as int8 with a scale per 32 weights, a BF16 one as
// `bf16_as`. dense_bytes 2: the bf16 values of its weights, whatever the form.
DenseSpec::Store linear_store(const Checkpoint &ck, const std::string &name, DenseSpec::Store bf16_as, int dense_bytes);
// Bytes per weight there: 4-bit codes + a scale byte per 16, int8 + a bf16 scale per 32, or bf16.
double linear_store_bytes(DenseSpec::Store store);

// The rows of one stored Linear as bf16 bits. The pointers are the tensors' bytes (scale, scale2: null where the form has
// none). A bf16 row is returned in place, any other is written to `tmp`.
class Bf16Rows {
 public:
  Bf16Rows(const TensorInfo &t, LinearForm form, const uint8_t *data, const uint8_t *scale, int64_t scales, const uint8_t *scale2);
  // Columns [col0, col0 + cols) of `row` (nvfp4: whole groups of 16).
  const uint16_t *row(int64_t row, int64_t col0, int64_t cols, std::vector<uint16_t> &tmp) const;

 private:
  LinearForm form_;
  bool f16_ = false;
  int64_t k_ = 0, scales_ = 0;
  const uint8_t *data_ = nullptr, *scale_ = nullptr;
  Nvfp4Table nvfp4_;
  std::array<float, 256> e4m3_{};
};

}  // namespace xenithium::model
