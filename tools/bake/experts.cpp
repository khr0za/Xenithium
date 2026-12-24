// Changed by khr0za.
// blueshift-bake rtn / check-layout: the experts' RTN bake (the baseline) and a layout check.
// blueshift-bake rtn --src BF16_OR_FP8_DIR --out DIR [--layers A-B] [--threads 32]
// Routed experts of every layer -> int4 g128 RTN (AutoRound's format at iters 0), written as
// DIR/experts-LNN.safetensors in the qwen38-w4a16 names and layout (the export).
// blueshift-bake rtn --bits 8 --src BF16_DIR --out DIR [--layers A-B] [--threads 32]
// Routed experts of every layer -> signed int8 with one fp32 scale per output row (format w8r1,
// kernels/moe/i8_experts.hpp): DIR/experts-LNN.safetensors holds, per expert and projection, weight I8 [out][in] and
// weight_scale F32 [out]. The shape comes from the source's config.json. Without --layers the MTP layer's experts
// follow (DIR/experts-mtp.safetensors) when the source ships that layer.
// blueshift-bake rtn --bits 8 --group 32 --src BF16_DIR --out DIR [--layers A-B] [--threads 32]
// The same files with one bf16 scale per 32 consecutive inputs of a row (format w8g32, kernels/moe/i8g32_experts.hpp):
// weight_scale BF16 [out][in / 32]. From a BF16 source only.
// blueshift-bake rtn --format nvfp4 [--rule lsq|amax] --src BF16_DIR --out DIR [--layers A-B] [--threads 32]
// The same files as ModelOpt's NVFP4 (quant/nvfp4.hpp): weight U8 [out][in / 2], weight_scale F8_E4M3 [out][in / 16] and one
// F32 weight_scale_2, a power of two. The rule picks each group's scale: least squared error (the default) or amax / 6.
// blueshift-bake check-layout --src BF16_DIR --ref W4A16_DIR [--layer 0] [--experts 8]
// Dequantised weights vs BF16 per expert: ours (RTN from BF16, through the export) and the
// reference checkpoint's. Both must be a few % off BF16; a layout error reads ~100 %.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <thread>

#include "bake.hpp"
#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/arch/qwen38/mtp.hpp"
#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/i8g32_experts.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/quant/export.hpp"
#include "xenithium/quant/nvfp4.hpp"

namespace xenithium::bake {

namespace q = xenithium::quant;
namespace m = xenithium::model;

namespace {

void pfor(int n, int threads, const std::function<void(int)> &fn) {
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, threads); ++t)
    pool.emplace_back([&] {
      for (int i; (i = next.fetch_add(1)) < n;) fn(i);
    });
  for (auto &t : pool) t.join();
}

std::pair<int, int> layer_range(const Args &a, int layers) {
  const std::string r = a.str("layers", "");
  if (r.empty()) return {0, layers};
  const size_t d = r.find('-');
  const int lo = std::stoi(r.substr(0, d)), hi = d == std::string::npos ? lo : std::stoi(r.substr(d + 1));
  if (lo < 0 || hi >= layers || lo > hi) throw std::runtime_error("--layers out of range");
  return {lo, hi + 1};
}

const std::string kPrefix = "model.language_model.";

// One MoE's fused BF16 experts (gate_up [E][2I][H], down [E][H][I]) -> int8 rows, written to `path` under the tensor
// names prefix + E.{gate,up,down}_proj.{weight,weight_scale}. Returns the relative error of the dequantised weights.
double write_int8_experts(const q::ArShape &s, const std::vector<uint16_t> &gu, const std::vector<uint16_t> &dn, const std::string &prefix,
                          const std::string &path, int threads) {
  namespace k = xenithium::kernels;
  const size_t E = static_cast<size_t>(s.experts), I = static_cast<size_t>(s.inter), H = static_cast<size_t>(s.hidden);
  // per expert: gate codes [I][H], up codes [I][H], down codes [H][I]; gate, up scales [I], down scales [H]
  const size_t code_bytes = 3 * I * H, scale_n = 2 * I + H;
  std::vector<int8_t> codes(E * code_bytes);
  std::vector<float> scales(E * scale_n);
  std::vector<double> err2(E, 0.0), ref2(E, 0.0);
  pfor(s.experts, threads, [&](int ei) {
    const size_t e = static_cast<size_t>(ei);
    std::vector<float> w(I * H);
    int8_t *c = codes.data() + e * code_bytes;
    float *sc = scales.data() + e * scale_n;
    for (int p = 0; p < 3; ++p) {  // gate rows, up rows (the fused tensor's halves), down
      const uint16_t *src = p < 2 ? gu.data() + (e * 2 + static_cast<size_t>(p)) * I * H : dn.data() + e * H * I;
      for (size_t i = 0; i < I * H; ++i) w[i] = q::ar_bf16(src[i]);
      double r2 = 0;
      err2[e] += k::i8_quantize_rows(w.data(), static_cast<int>(p < 2 ? I : H), static_cast<int>(p < 2 ? H : I), c + static_cast<size_t>(p) * I * H,
                                     sc + (p == 0 ? 0 : p == 1 ? I : 2 * I), &r2);
      ref2[e] += r2;
    }
  });
  std::vector<q::StTensor> ts;
  ts.reserve(E * 6);
  const int64_t Ii = s.inter, Hi = s.hidden;
  for (size_t e = 0; e < E; ++e) {
    const int8_t *c = codes.data() + e * code_bytes;
    const float *sc = scales.data() + e * scale_n;
    const std::string b = prefix + std::to_string(e) + ".";
    ts.push_back({b + "gate_proj.weight", "I8", {Ii, Hi}, c, I * H});
    ts.push_back({b + "gate_proj.weight_scale", "F32", {Ii}, sc, I * 4});
    ts.push_back({b + "up_proj.weight", "I8", {Ii, Hi}, c + I * H, I * H});
    ts.push_back({b + "up_proj.weight_scale", "F32", {Ii}, sc + I, I * 4});
    ts.push_back({b + "down_proj.weight", "I8", {Hi, Ii}, c + 2 * I * H, I * H});
    ts.push_back({b + "down_proj.weight_scale", "F32", {Hi}, sc + 2 * I, H * 4});
  }
  q::write_safetensors(path, ts, {{"format", "pt"}, {"xenithium_scheme", "w8r1-sym-rtn"}});
  double e2 = 0, r2 = 0;
  for (size_t e = 0; e < E; ++e) e2 += err2[e], r2 += ref2[e];
  return r2 > 0 ? std::sqrt(e2 / r2) : 0.0;
}

// The same fused experts -> int8 with one bf16 scale per 32 inputs of a row (format w8g32).
double write_i8g32_experts(const q::ArShape &s, const std::vector<uint16_t> &gu, const std::vector<uint16_t> &dn, const std::string &prefix,
                           const std::string &path, int threads) {
  namespace k = xenithium::kernels;
  const size_t E = static_cast<size_t>(s.experts), W = static_cast<size_t>(s.inter) * static_cast<size_t>(s.hidden), G = W / k::kI8g32K;
  std::vector<int8_t> codes(E * 3 * W);  // [expert][gate, up, down][W], their scales the same with G
  std::vector<uint16_t> scales(E * 3 * G);
  std::vector<double> err2(E, 0.0), ref2(E, 0.0);
  pfor(s.experts, threads, [&](int ei) {
    const size_t e = static_cast<size_t>(ei);
    double e2 = 0, r2 = 0;  // (err2 and ref2 share cache lines between the threads)
    for (size_t p = 0; p < 3; ++p) {
      const uint16_t *w = p < 2 ? gu.data() + (e * 2 + p) * W : dn.data() + e * W;
      int8_t *c = codes.data() + (e * 3 + p) * W;
      uint16_t *sc = scales.data() + (e * 3 + p) * G;
      k::quantize_i8g32_rows(w, p < 2 ? s.inter : s.hidden, p < 2 ? s.hidden : s.inter, c, sc);
      for (size_t i = 0; i < W; ++i) {
        const double x = k::bf16_value(w[i]), d = static_cast<double>(c[i]) * k::bf16_value(sc[i / k::kI8g32K]) - x;
        e2 += d * d, r2 += x * x;
      }
    }
    err2[e] = e2, ref2[e] = r2;
  });
  std::vector<q::StTensor> ts;
  ts.reserve(E * 6);
  const char *proj[3] = {"gate_proj", "up_proj", "down_proj"};
  for (size_t e = 0; e < E; ++e)
    for (size_t p = 0; p < 3; ++p) {
      const std::string b = prefix + std::to_string(e) + "." + proj[p];
      const int64_t out = p < 2 ? s.inter : s.hidden, in = p < 2 ? s.hidden : s.inter;
      ts.push_back({b + ".weight", "I8", {out, in}, codes.data() + (e * 3 + p) * W, W});
      ts.push_back({b + ".weight_scale", "BF16", {out, in / k::kI8g32K}, scales.data() + (e * 3 + p) * G, G * 2});
    }
  q::write_safetensors(path, ts, {{"format", "pt"}, {"xenithium_scheme", "w8g32-sym-rtn"}});
  double e2 = 0, r2 = 0;
  for (size_t e = 0; e < E; ++e) e2 += err2[e], r2 += ref2[e];
  return r2 > 0 ? std::sqrt(e2 / r2) : 0.0;
}

// The same fused experts -> ModelOpt's NVFP4.
double write_nvfp4_experts(const q::ArShape &s, const std::vector<uint16_t> &gu, const std::vector<uint16_t> &dn, const std::string &prefix,
                           const std::string &path, int threads, q::Nvfp4Rule rule) {
  const size_t E = static_cast<size_t>(s.experts), W = static_cast<size_t>(s.inter) * static_cast<size_t>(s.hidden), G = W / q::kNvfp4K;
  std::vector<uint8_t> codes(E * 3 * W / 2), scales(E * 3 * G);  // [expert][gate, up, down]
  std::vector<float> mul(E * 3);
  std::vector<q::Nvfp4Error> err(E);
  pfor(s.experts, threads, [&](int ei) {
    const size_t e = static_cast<size_t>(ei);
    q::Nvfp4Error sum;
    for (size_t p = 0; p < 3; ++p) {
      const uint16_t *w = p < 2 ? gu.data() + (e * 2 + p) * W : dn.data() + e * W;
      const size_t rows = static_cast<size_t>(p < 2 ? s.inter : s.hidden), k = W / rows;
      float amax = 0.f;
      for (size_t i = 0; i < W; ++i) amax = std::max(amax, std::fabs(q::ar_bf16(w[i])));
      const float ms = mul[e * 3 + p] = q::nvfp4_matrix_scale(amax);
      uint8_t *c = codes.data() + (e * 3 + p) * W / 2, *sc = scales.data() + (e * 3 + p) * G;
      for (size_t r = 0; r < rows; ++r) {
        const auto x = q::nvfp4_quantize_row(w + r * k, static_cast<int>(k), ms, c + r * k / 2, sc + r * k / q::kNvfp4K, nullptr, rule);
        sum.err2 += x.err2, sum.ref2 += x.ref2;
      }
    }
    err[e] = sum;
  });
  std::vector<q::StTensor> ts;
  ts.reserve(E * 9);
  const char *proj[3] = {"gate_proj", "up_proj", "down_proj"};
  for (size_t e = 0; e < E; ++e)
    for (size_t p = 0; p < 3; ++p) {
      const std::string b = prefix + std::to_string(e) + "." + proj[p];
      const int64_t out = p < 2 ? s.inter : s.hidden, in = p < 2 ? s.hidden : s.inter;
      ts.push_back({b + ".weight", "U8", {out, in / 2}, codes.data() + (e * 3 + p) * W / 2, W / 2});
      ts.push_back({b + ".weight_scale", "F8_E4M3", {out, in / q::kNvfp4K}, scales.data() + (e * 3 + p) * G, G});
      ts.push_back({b + ".weight_scale_2", "F32", {}, &mul[e * 3 + p], 4});
    }
  q::write_safetensors(path, ts, {{"format", "pt"}, {"xenithium_scheme", rule == q::Nvfp4Rule::lsq ? "nvfp4-lsq" : "nvfp4-amax"}});
  q::Nvfp4Error all;
  for (const auto &x : err) all.err2 += x.err2, all.ref2 += x.ref2;
  return all.ref2 > 0 ? std::sqrt(all.err2 / all.ref2) : 0.0;
}

// One MoE's FP8 e4m3 [128,128] block-scaled experts -> int8 rows (w8r1), written to `path`.
double write_int8_experts_fp8(const m::Checkpoint &ck, const xenithium::arch::qwen38::Config &cfg, const std::string &prefix,
                              const std::string &path, int threads) {
  namespace q38 = xenithium::arch::qwen38;
  namespace k = xenithium::kernels;
  const size_t E = static_cast<size_t>(cfg.experts), I = static_cast<size_t>(cfg.moe_inter), H = static_cast<size_t>(cfg.hidden);
  std::vector<std::vector<const m::TensorInfo *>> et(E);
  std::vector<const m::TensorInfo *> all_ts;
  all_ts.reserve(E * 6);
  for (int e = 0; e < cfg.experts; ++e) {
    et[static_cast<size_t>(e)] = q38::expert_tensors_w8(ck, cfg, prefix, e);
    q38::check_expert_w8(cfg, et[static_cast<size_t>(e)]);
    for (const auto *t : et[static_cast<size_t>(e)]) all_ts.push_back(t);
  }
  const auto buf = m::bulk_read(ck, all_ts);
  float lut[256];
  for (int c = 0; c < 256; ++c) lut[c] = k::e4m3_value(static_cast<uint8_t>(c));

  const size_t code_bytes = 3 * I * H, scale_n = 2 * I + H;
  std::vector<int8_t> codes(E * code_bytes);
  std::vector<float> scales(E * scale_n);
  std::vector<double> err2(E, 0.0), ref2(E, 0.0);
  pfor(cfg.experts, threads, [&](int ei) {
    const size_t e = static_cast<size_t>(ei);
    std::vector<float> w(I * H);
    int8_t *c_out = codes.data() + e * code_bytes;
    float *sc_out = scales.data() + e * scale_n;
    for (int p = 0; p < 3; ++p) {
      const size_t rows = p < 2 ? I : H, cols = p < 2 ? H : I;
      const size_t sc_cols = cols / static_cast<size_t>(k::kFp8Block);
      const uint8_t *qdata = buf.data(*et[e][static_cast<size_t>(p * 2)]);
      const float *bscale = buf.as<float>(*et[e][static_cast<size_t>(p * 2 + 1)]);
      for (size_t r = 0; r < rows; ++r) {
        const float *srow = bscale + (r / static_cast<size_t>(k::kFp8Block)) * sc_cols;
        const uint8_t *qrow = qdata + r * cols;
        float *wrow = w.data() + r * cols;
        for (size_t col = 0; col < cols; ++col) {
          wrow[col] = lut[qrow[col]] * srow[col / static_cast<size_t>(k::kFp8Block)];
        }
      }
      double r2 = 0;
      err2[e] += k::i8_quantize_rows(w.data(), static_cast<int>(rows), static_cast<int>(cols),
                                     c_out + static_cast<size_t>(p) * I * H,
                                     sc_out + (p == 0 ? 0 : p == 1 ? I : 2 * I), &r2);
      ref2[e] += r2;
    }
  });
  std::vector<q::StTensor> ts;
  ts.reserve(E * 6);
  const int64_t Ii = cfg.moe_inter, Hi = cfg.hidden;
  for (size_t e = 0; e < E; ++e) {
    const int8_t *c_out = codes.data() + e * code_bytes;
    const float *sc_out = scales.data() + e * scale_n;
    const std::string b = prefix + std::to_string(e) + ".";
    ts.push_back({b + "gate_proj.weight", "I8", {Ii, Hi}, c_out, I * H});
    ts.push_back({b + "gate_proj.weight_scale", "F32", {Ii}, sc_out, I * 4});
    ts.push_back({b + "up_proj.weight", "I8", {Ii, Hi}, c_out + I * H, I * H});
    ts.push_back({b + "up_proj.weight_scale", "F32", {Ii}, sc_out + I, I * 4});
    ts.push_back({b + "down_proj.weight", "I8", {Hi, Ii}, c_out + 2 * I * H, I * H});
    ts.push_back({b + "down_proj.weight_scale", "F32", {Hi}, sc_out + 2 * I, H * 4});
  }
  q::write_safetensors(path, ts, {{"format", "pt"}, {"xenithium_scheme", "w8r1-sym-rtn"}});
  double e2 = 0, r2 = 0;
  for (size_t e = 0; e < E; ++e) e2 += err2[e], r2 += ref2[e];
  return r2 > 0 ? std::sqrt(e2 / r2) : 0.0;
}

// One MoE's FP8 e4m3 [128,128] block-scaled experts, dequantised to the fused BF16 layout of read_fused_experts.
void read_fp8_experts_as_bf16(const m::Checkpoint &ck, const xenithium::arch::qwen38::Config &cfg, const std::string &prefix, int threads,
                              std::vector<uint16_t> &gu, std::vector<uint16_t> &dn) {
  namespace q38 = xenithium::arch::qwen38;
  namespace k = xenithium::kernels;
  const size_t E = static_cast<size_t>(cfg.experts), I = static_cast<size_t>(cfg.moe_inter), H = static_cast<size_t>(cfg.hidden);
  const size_t B = static_cast<size_t>(k::kFp8Block);
  std::vector<std::vector<const m::TensorInfo *>> et(E);
  std::vector<const m::TensorInfo *> all_ts;
  for (size_t e = 0; e < E; ++e) {
    et[e] = q38::expert_tensors_w8(ck, cfg, prefix, static_cast<int>(e));
    q38::check_expert_w8(cfg, et[e]);
    all_ts.insert(all_ts.end(), et[e].begin(), et[e].end());
  }
  const auto buf = m::bulk_read(ck, all_ts);
  float lut[256];
  for (int c = 0; c < 256; ++c) lut[c] = k::e4m3_value(static_cast<uint8_t>(c));
  gu.resize(E * 2 * I * H);
  dn.resize(E * H * I);
  pfor(cfg.experts, threads, [&](int ei) {
    const size_t e = static_cast<size_t>(ei);
    for (size_t p = 0; p < 3; ++p) {
      const size_t rows = p < 2 ? I : H, cols = p < 2 ? H : I;
      const uint8_t *codes = buf.data(*et[e][p * 2]);
      const float *scales = buf.as<float>(*et[e][p * 2 + 1]);
      uint16_t *out = p < 2 ? gu.data() + (e * 2 + p) * I * H : dn.data() + e * H * I;
      for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
          out[r * cols + c] = q::ar_bf16_bits(lut[codes[r * cols + c]] * scales[(r / B) * (cols / B) + c / B]);
    }
  });
}

// rows: int8 with one fp32 scale per output row (w8r1); g32: one bf16 scale per 32 inputs of a row (w8g32); nvfp4: quant/nvfp4.hpp.
enum class RtnForm { rows, g32, nvfp4 };
int rtn_experts(const Args &a, const m::Checkpoint &ck, const std::string &out, int threads, RtnForm form) {
  namespace q38 = xenithium::arch::qwen38;
  const q38::Config cfg = q38::Config::parse(m::ModelConfig::load(ck.dir()));
  const bool is_fp8 = cfg.experts_format == q38::Config::ExpertFormat::fp8;
  if (cfg.experts_format != q38::Config::ExpertFormat::bf16 && !is_fp8)
    throw std::runtime_error("rtn: " + ck.dir() + " has neither BF16 nor FP8 experts");
  if (form != RtnForm::rows && is_fp8) throw std::runtime_error("rtn: " + ck.dir() + " has FP8 experts; take the BF16 checkpoint for this format");
  const std::string rule = a.str("rule", "lsq");
  if (rule != "lsq" && rule != "amax") throw std::runtime_error("--rule is lsq or amax");
  // throws on a shape the expert kernels do not take (all formats' layouts take the same)
  xenithium::kernels::i8_expert_layout(cfg.hidden, cfg.moe_inter, {.start = 0, .len = cfg.moe_inter});
  q::ArShape s;
  s.hidden = cfg.hidden, s.inter = cfg.moe_inter, s.experts = cfg.experts, s.topk = cfg.topk;
  const auto [l0, l1] = layer_range(a, cfg.layers);
  std::vector<uint16_t> gu, dn;
  auto bake = [&](const std::string &prefix, const std::string &file, const std::string &what, bool mtp) {
    const auto t0 = std::chrono::steady_clock::now();
    double rel = 0.0;
    if (is_fp8) {
      rel = write_int8_experts_fp8(ck, cfg, prefix, out + file, threads);
    } else {
      if (mtp) read_mtp_experts_any(ck, prefix, s, gu, dn);
      else read_fused_experts(ck, prefix, s, gu, dn);
      rel = form == RtnForm::nvfp4 ? write_nvfp4_experts(s, gu, dn, prefix, out + file, threads, rule == "amax" ? q::Nvfp4Rule::amax : q::Nvfp4Rule::lsq)
            : form == RtnForm::g32 ? write_i8g32_experts(s, gu, dn, prefix, out + file, threads)
                                   : write_int8_experts(s, gu, dn, prefix, out + file, threads);
    }
    std::printf("%s: relative error %.5f, %.1f s\n", what.c_str(), rel, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
  };
  for (int l = l0; l < l1; ++l) {
    char name[64];
    std::snprintf(name, sizeof name, "/experts-L%02d.safetensors", l);
    bake(q38::layer_experts_prefix(l), name, "layer " + std::to_string(l), false);
  }
  const std::string mp = q38::mtp_experts_prefix();
  if (!a.has("layers") && (ck.find(mp + "gate_up_proj") || ck.find(mp + "0.gate_proj.weight"))) bake(mp, "/experts-mtp.safetensors", "MTP layer", true);
  return 0;
}

// The routed experts' shape and the layer count, from the checkpoint's own fused tensors
// (gate_up [E][2I][H]), so no model's dimensions are baked into the tool.
std::pair<q::ArShape, int> shape_of(const m::Checkpoint &ck) {
  int layers = 0;
  while (ck.find(kPrefix + "layers." + std::to_string(layers) + ".mlp.experts.gate_up_proj")) ++layers;
  if (layers == 0) throw std::runtime_error("no fused routed experts (layers.N.mlp.experts.gate_up_proj) in the checkpoint");
  const auto &t = ck.at(kPrefix + "layers.0.mlp.experts.gate_up_proj");
  if (t.shape.size() != 3 || t.shape[1] % 2 != 0) throw std::runtime_error("layer 0 gate_up_proj is not [experts][2 x inter][hidden]");
  q::ArShape s;
  s.experts = static_cast<int>(t.shape[0]);
  s.inter = static_cast<int>(t.shape[1] / 2);
  s.hidden = static_cast<int>(t.shape[2]);
  return {s, layers};
}

}  // namespace

// The layer's fused BF16 experts: gate_up [E][2I][H], down [E][H][I].
void read_layer_experts(const m::Checkpoint &ck, int layer, const q::ArShape &s, std::vector<uint16_t> &gu, std::vector<uint16_t> &dn) {
  read_fused_experts(ck, kPrefix + "layers." + std::to_string(layer) + ".mlp.experts.", s, gu, dn);
}

void read_fused_experts(const m::Checkpoint &ck, const std::string &P, const q::ArShape &s, std::vector<uint16_t> &gu, std::vector<uint16_t> &dn) {
  const auto &tgu = ck.at(P + "gate_up_proj"), &tdn = ck.at(P + "down_proj");
  const std::vector<int64_t> wgu{s.experts, 2 * s.inter, s.hidden}, wdn{s.experts, s.hidden, s.inter};
  if (tgu.shape != wgu || tdn.shape != wdn || tgu.dtype != m::DType::bf16 || tdn.dtype != m::DType::bf16)
    throw std::runtime_error(P + ": unexpected fused expert tensors");
  gu.resize(tgu.bytes / 2);
  dn.resize(tdn.bytes / 2);
  // 4 readers per tensor: one stream does not reach the drive's rate
  const int parts = 8;
  pfor(parts, parts, [&](int i) {
    const m::TensorInfo &t = i < parts / 2 ? tgu : tdn;
    uint16_t *dst = i < parts / 2 ? gu.data() : dn.data();
    const int j = i % (parts / 2);
    const uint64_t chunk = (t.bytes / (parts / 2) + 4095) / 4096 * 4096;
    const uint64_t a0 = std::min<uint64_t>(t.bytes, chunk * j), a1 = std::min<uint64_t>(t.bytes, a0 + chunk);
    if (a1 > a0) read_tensor_range(ck, t, a0, a1 - a0, reinterpret_cast<uint8_t *>(dst) + a0);
  });
}

// The drafter's BF16 experts fused ([experts][2 x inter][hidden] gate rows then up rows, [experts][hidden][inter])
// from a checkpoint holding them fused (P + gate_up_proj / down_proj) or per expert (P + E.{gate,up,down}_proj.weight,
// Intel's W4A16 export's model_extra_tensors).
void read_mtp_experts_any(const m::Checkpoint &ck, const std::string &P, const q::ArShape &s, std::vector<uint16_t> &gu, std::vector<uint16_t> &dn) {
  if (ck.find(P + "gate_up_proj")) {
    read_fused_experts(ck, P, s, gu, dn);
    return;
  }
  const size_t gu_n = static_cast<size_t>(2) * s.inter * s.hidden, dn_n = static_cast<size_t>(s.hidden) * s.inter;
  gu.resize(gu_n * s.experts);
  dn.resize(dn_n * s.experts);
  pfor(s.experts, 16, [&](int e) {
    const std::string b = P + std::to_string(e) + ".";
    const auto &tg = ck.at(b + "gate_proj.weight"), &tu = ck.at(b + "up_proj.weight"), &td = ck.at(b + "down_proj.weight");
    if (tg.dtype != m::DType::bf16 || tg.bytes != gu_n || tu.bytes != gu_n || td.bytes != dn_n * 2) throw std::runtime_error(b + ": unexpected expert tensors");
    uint16_t *g = gu.data() + static_cast<size_t>(e) * gu_n;
    read_tensor_range(ck, tg, 0, gu_n, reinterpret_cast<uint8_t *>(g));
    read_tensor_range(ck, tu, 0, gu_n, reinterpret_cast<uint8_t *>(g + gu_n / 2));
    read_tensor_range(ck, td, 0, dn_n * 2, reinterpret_cast<uint8_t *>(dn.data() + static_cast<size_t>(e) * dn_n));
  });
}

int cmd_rtn(const Args &a) {
  const auto ck = m::Checkpoint::open(a.str("src", home() + "/models/Qwen3.8-Flash-Next-Uncensored"));
  const std::string out = a.str("out");
  if (out.empty()) throw std::runtime_error("--out DIR is required");
  std::filesystem::create_directories(out);
  const int threads = static_cast<int>(a.num("threads", std::thread::hardware_concurrency()));
  const long bits = a.num("bits", 4);
  const long group = a.num("group", 0);
  if (a.has("group") && (bits != 8 || group != xenithium::kernels::kI8g32K)) throw std::runtime_error("--group is 32, with --bits 8 (format w8g32)");
  if (a.has("format")) {
    if (a.str("format") != "nvfp4" || a.has("bits") || a.has("group")) throw std::runtime_error("--format is nvfp4, without --bits and --group");
    return rtn_experts(a, ck, out, threads, RtnForm::nvfp4);
  }
  if (bits == 8) return rtn_experts(a, ck, out, threads, group != 0 ? RtnForm::g32 : RtnForm::rows);
  if (bits != 4) throw std::runtime_error("--bits 4 (int4 g128, the default) or 8 (int8 rows)");
  namespace q38 = xenithium::arch::qwen38;
  const q38::Config cfg = q38::Config::parse(m::ModelConfig::load(ck.dir()));
  const bool is_fp8 = cfg.experts_format == q38::Config::ExpertFormat::fp8;
  q::ArShape s;
  s.hidden = cfg.hidden, s.inter = cfg.moe_inter, s.experts = cfg.experts, s.topk = cfg.topk;
  const auto [l0, l1] = layer_range(a, cfg.layers);
  std::vector<uint16_t> gu, dn;
  for (int l = l0; l < l1; ++l) {
    const auto t0 = std::chrono::steady_clock::now();
    if (is_fp8) read_fp8_experts_as_bf16(ck, cfg, q38::layer_experts_prefix(l), threads, gu, dn);
    else read_layer_experts(ck, l, s, gu, dn);
    const double tr = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<q::ExpertQuant> res(static_cast<size_t>(s.experts));
    const q::ExpertSource src{gu.data(), dn.data()};
    pfor(s.experts, threads, [&](int e) { q::rtn_expert(s, src, e, res[static_cast<size_t>(e)]); });
    std::vector<std::vector<uint8_t>> store;
    const auto ts = q::expert_export_tensors(s, kPrefix, l, res, store);
    char name[64];
    std::snprintf(name, sizeof name, "/experts-L%02d.safetensors", l);
    q::write_safetensors(out + name, ts, {{"format", "pt"}, {"xenithium_scheme", "w4g128-sym-rtn"}});
    const double tt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("layer %2d: read %.1f s, total %.1f s\n", l, tr, tt);
    std::fflush(stdout);
  }
  return 0;
}

int cmd_check_layout(const Args &a) {
  const auto src = m::Checkpoint::open(a.str("src", home() + "/models/Qwen3.8-Flash-Next"));
  const auto ref = m::Checkpoint::open(a.str("ref", home() + "/models/qwen38-w4a16"));
  const int layer = static_cast<int>(a.num("layer", 0)), n_ex = static_cast<int>(a.num("experts", 8));
  const q::ArShape s = shape_of(src).first;
  const int H = s.hidden, I = s.inter;
  std::vector<uint16_t> gu, dn;
  read_layer_experts(src, layer, s, gu, dn);
  const q::ExpertSource es{gu.data(), dn.data()};
  std::printf("%-6s %-5s %12s %12s %10s\n", "expert", "proj", "ours/bf16", "ref/bf16", "same code");
  double worst = 0;
  for (int e = 0; e < n_ex; ++e) {
    q::ExpertQuant mine;
    q::rtn_expert(s, es, e, mine);
    std::vector<std::vector<uint8_t>> store;
    const auto ts = q::expert_export_tensors(s, kPrefix, layer, std::vector<q::ExpertQuant>(static_cast<size_t>(e) + 1, mine), store);
    for (int p = 0; p < 3; ++p) {
      const char *proj = p == 0 ? "gate_proj" : p == 1 ? "up_proj" : "down_proj";
      const int n = p < 2 ? I : H, k = p < 2 ? H : I;
      const std::string b = kPrefix + "layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + "." + proj + ".";
      // ours through the export tensors (the last expert's 9 tensors are this one's)
      const size_t base = ts.size() - 9 + static_cast<size_t>(p) * 3;
      std::vector<int8_t> c1(static_cast<size_t>(n) * k), c2(c1.size());
      std::vector<uint16_t> s1(static_cast<size_t>(n) * (k / 128)), s2(s1.size());
      q::gptq_unpack(static_cast<const uint32_t *>(ts[base].data), static_cast<const uint16_t *>(ts[base + 2].data), n, k, c1.data(), s1.data());
      std::vector<uint32_t> rq(ref.at(b + "qweight").bytes / 4);
      std::vector<uint16_t> rs(ref.at(b + "scales").bytes / 2);
      read_tensor_range(ref, ref.at(b + "qweight"), 0, rq.size() * 4, rq.data());
      read_tensor_range(ref, ref.at(b + "scales"), 0, rs.size() * 2, rs.data());
      q::gptq_unpack(rq.data(), rs.data(), n, k, c2.data(), s2.data());
      const uint16_t *w = p == 0 ? gu.data() + static_cast<size_t>(e) * 2 * I * H
                          : p == 1 ? gu.data() + (static_cast<size_t>(e) * 2 * I + I) * H
                                   : dn.data() + static_cast<size_t>(e) * H * I;
      double e1 = 0, e2 = 0, r2 = 0;
      int64_t same = 0;
      for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c) {
          const size_t at = static_cast<size_t>(r) * k + c, g = static_cast<size_t>(r) * (k / 128) + c / 128;
          const double x = q::ar_bf16(w[at]);
          const double d1 = c1[at] * static_cast<double>(q::ar_half(s1[g])) - x, d2 = c2[at] * static_cast<double>(q::ar_half(s2[g])) - x;
          e1 += d1 * d1, e2 += d2 * d2, r2 += x * x;
          same += c1[at] == c2[at];
        }
      const double r1 = std::sqrt(e1 / r2), rr = std::sqrt(e2 / r2);
      worst = std::max(worst, std::max(r1, rr));
      std::printf("%-6d %-5.5s %12.4f %12.4f %9.2f%%\n", e, proj, r1, rr, 100.0 * static_cast<double>(same) / (static_cast<double>(n) * k));
    }
  }
  std::printf("worst relative error vs BF16: %.4f (%s)\n", worst, worst < 0.2 ? "layout consistent" : "LAYOUT MISMATCH");
  return worst < 0.2 ? 0 : 1;
}

}  // namespace xenithium:bake
