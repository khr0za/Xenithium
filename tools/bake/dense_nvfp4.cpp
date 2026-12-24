// Changed by khr0za.
// blueshift-bake dense-nvfp4: a dense model's BF16 folder -> the same folder with chosen Linears as NVFP4, in ModelOpt's
// layout (model/linear_form.hpp reads it), so any mix of 4-bit and BF16 (served as int8 group-32) Linears is one folder.
// blueshift-bake dense-nvfp4 --src BF16_DIR --out DIR [--linears mlp.,self_attn.,linear_attn.,lm_head] [--keep NAME,...]
//   [--from NVFP4_DIR] [--rule lsq|amax] [--threads 32]
// A text Linear becomes NVFP4 when its tensor name holds one of --linears and none of --keep (e.g. "layers.63.,o_proj").
// --from: another folder of the same model gives those Linears (codes and scales as stored there) instead of a rounding here,
// and every other tensor that it holds in the source's type and shape: a model trained for NVFP4 has its own norms.
// The kernels hold gate|up, q|k|v and qkv|z in one matrix each: keep or convert the parts of one together.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bake.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/linear_form.hpp"
#include "xenithium/quant/export.hpp"
#include "xenithium/quant/nvfp4.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace q = xenithium::quant;

namespace xenithium::bake {
namespace {

std::vector<std::string> names_of(const std::string &list) {
  std::vector<std::string> out;
  for (size_t at = 0; at < list.size();) {
    const size_t end = std::min(list.find(',', at), list.size());
    if (end > at) out.push_back(list.substr(at, end - at));
    at = end + 1;
  }
  return out;
}

bool holds_any(const std::string &name, const std::vector<std::string> &parts) {
  return std::any_of(parts.begin(), parts.end(), [&](const std::string &p) { return name.find(p) != std::string::npos; });
}

// The Linears the engine can hold as NVFP4: the decoder's matrices and lm_head. Not the GDN's small in_proj_a / in_proj_b
// (the engine reads them as BF16), and not a vision tower's or a drafter's.
bool text_linear(const m::TensorInfo &t) {
  if (t.dtype != m::DType::bf16 || t.shape.size() != 2 || t.shape[1] % q::kNvfp4K || !t.name.ends_with(".weight")) return false;
  if (t.name == "lm_head.weight") return true;
  return t.name.starts_with("model.language_model.layers.") &&
         (t.name.ends_with("_proj.weight") || t.name.ends_with(".in_proj_qkv.weight") || t.name.ends_with(".in_proj_z.weight"));
}

struct Nvfp4Matrix {
  std::vector<uint8_t> codes, scales;
  float scale2 = 1.f;
};

// Rounds `w` [n][k]; the rows are shared between the threads.
q::Nvfp4Error quantize(const std::vector<uint16_t> &w, int64_t n, int64_t k, q::Nvfp4Rule rule, int threads, Nvfp4Matrix &out) {
  float amax = 0.f;
  for (const uint16_t x : w) amax = std::max(amax, std::fabs(q::ar_bf16(x)));
  out.scale2 = q::nvfp4_matrix_scale(amax);
  out.codes.resize(static_cast<size_t>(n * k / 2));
  out.scales.resize(static_cast<size_t>(n * k / q::kNvfp4K));
  constexpr int64_t kRows = 64;
  std::atomic<int64_t> next{0};
  std::vector<q::Nvfp4Error> err(static_cast<size_t>(threads));
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      q::Nvfp4Error sum;
      for (int64_t r0; (r0 = next.fetch_add(kRows)) < n;)
        for (int64_t r = r0; r < std::min(n, r0 + kRows); ++r) {
          const auto e = q::nvfp4_quantize_row(w.data() + r * k, static_cast<int>(k), out.scale2, out.codes.data() + r * k / 2,
                                               out.scales.data() + r * k / q::kNvfp4K, nullptr, rule);
          sum.err2 += e.err2, sum.ref2 += e.ref2;
        }
      err[static_cast<size_t>(t)] = sum;
    });
  for (auto &t : pool) t.join();
  q::Nvfp4Error all;
  for (const auto &e : err) all.err2 += e.err2, all.ref2 += e.ref2;
  return all;
}

void write_text(const std::string &path, const std::string &text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
  f.close();
  if (!f) throw std::runtime_error("dense-nvfp4: cannot write " + path);
}

}  // namespace

int cmd_dense_nvfp4(const Args &a) {
  const std::string src = a.str("src"), out = a.str("out"), from = a.str("from"), rule_name = a.str("rule", "lsq");
  if (src.empty() || out.empty()) throw std::runtime_error("--src and --out are required");
  if (rule_name != "lsq" && rule_name != "amax") throw std::runtime_error("--rule is lsq or amax");
  if (fs::exists(out) && fs::equivalent(src, out)) throw std::runtime_error("--out is the source folder");
  const q::Nvfp4Rule rule = rule_name == "amax" ? q::Nvfp4Rule::amax : q::Nvfp4Rule::lsq;
  const std::vector<std::string> linears = names_of(a.str("linears", "mlp.,self_attn.,linear_attn.,lm_head")), keep = names_of(a.str("keep"));
  const int threads = std::max(1, static_cast<int>(a.num("threads", 32)));
  const auto t0 = std::chrono::steady_clock::now();
  const auto ck = m::Checkpoint::open(src);
  const m::Checkpoint given = from.empty() ? m::Checkpoint() : m::Checkpoint::open(from);
  fs::create_directories(out);

  json::Value weight_map = json::Value::object(), layers = json::Value::object();
  std::map<std::string, std::pair<q::Nvfp4Error, int>> by_kind;  // "mlp.gate_proj" -> error, matrices
  uint64_t total = 0, fp4_weights = 0, linear_weights = 0;
  for (uint32_t s = 0; s < ck.shards().size(); ++s) {
    const std::string &file = ck.shards()[s].file;
    std::vector<const m::TensorInfo *> ts;
    for (const auto &t : ck.tensors())
      if (t.shard == s) ts.push_back(&t);
    std::vector<Nvfp4Matrix> fp4(ts.size());
    std::vector<std::vector<uint8_t>> raw(ts.size());
    std::vector<q::StTensor> st;
    for (size_t i = 0; i < ts.size(); ++i) {
      const m::TensorInfo &t = *ts[i];
      const bool linear = text_linear(t);
      if (linear) linear_weights += static_cast<uint64_t>(t.numel());
      if (!linear || !holds_any(t.name, linears) || holds_any(t.name, keep)) {
        const m::TensorInfo *g = given.find(t.name);
        const bool take = g && g->dtype == t.dtype && g->shape == t.shape;
        raw[i].resize(t.bytes);
        read_tensor_range(take ? given : ck, take ? *g : t, 0, t.bytes, raw[i].data());
        st.push_back({t.name, t.dtype_str, t.shape, raw[i].data(), t.bytes});
        continue;
      }
      const int64_t n = t.shape[0], k = t.shape[1];
      Nvfp4Matrix &x = fp4[i];
      std::vector<uint16_t> w(static_cast<size_t>(n * k));
      read_tensor_range(ck, t, 0, t.bytes, w.data());
      q::Nvfp4Error e;
      if (from.empty()) {
        e = quantize(w, n, k, rule, threads, x);
      } else {
        const m::LinearForm form = m::linear_form(given, t.name);
        if (!m::is_nvfp4(form)) throw std::runtime_error(t.name + " is not NVFP4 in " + from + " (add it to --keep)");
        if (const std::string p = m::linear_problem(given, t.name, n, k); !p.empty()) throw std::runtime_error(from + ": " + p);
        const auto read = [&](const m::TensorInfo &g, std::vector<uint8_t> &to) {
          to.resize(g.bytes);
          read_tensor_range(given, g, 0, g.bytes, to.data());
        };
        read(*m::linear_tensor(given, t.name), x.codes);
        read(m::linear_scale(given, t.name), x.scales);
        std::vector<uint8_t> scale2;
        read(m::linear_scale2(given, t.name), scale2);
        x.scale2 = m::nvfp4_scale2(form, scale2.data());
        std::vector<float> v(static_cast<size_t>(k));
        for (int64_t r = 0; r < n; ++r) {
          q::nvfp4_row_values(x.codes.data() + r * k / 2, x.scales.data() + r * k / q::kNvfp4K, static_cast<int>(k), x.scale2, v.data());
          for (int64_t c = 0; c < k; ++c) {
            const double y = q::ar_bf16(w[static_cast<size_t>(r * k + c)]), d = v[static_cast<size_t>(c)] - y;
            e.err2 += d * d, e.ref2 += y * y;
          }
        }
      }
      const std::string module = t.name.substr(0, t.name.size() - std::string(".weight").size());
      st.push_back({t.name, "U8", {n, k / 2}, x.codes.data(), x.codes.size()});
      st.push_back({module + ".weight_scale", "F8_E4M3", {n, k / q::kNvfp4K}, x.scales.data(), x.scales.size()});
      st.push_back({module + ".weight_scale_2", "F32", {}, &x.scale2, 4});
      json::Value form = json::Value::object();
      form.set("quant_algo", json::Value::string("NVFP4"));
      form.set("group_size", json::Value::integer(q::kNvfp4K));
      layers.set(module, std::move(form));
      fp4_weights += static_cast<uint64_t>(n * k);
      const size_t kind_at = module.find('.', std::string("model.language_model.layers.").size());
      auto &kind = by_kind[module == "lm_head" ? module : module.substr(kind_at + 1)];
      kind.first.err2 += e.err2, kind.first.ref2 += e.ref2, ++kind.second;
    }
    for (const auto &t : st) weight_map.set(t.name, json::Value::string(file)), total += t.bytes;
    q::write_safetensors(out + "/" + file, st, {{"format", "pt"}});
    std::printf("%s: %zu tensors, %.0f s\n", file.c_str(), st.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
  }
  if (by_kind.empty()) throw std::runtime_error("no Linear matches --linears");

  json::Value index = json::Value::object(), meta = json::Value::object();
  meta.set("total_size", json::Value::integer(static_cast<int64_t>(total)));
  index.set("metadata", std::move(meta));
  index.set("weight_map", std::move(weight_map));
  write_text(out + "/model.safetensors.index.json", json::dump(index, json::Style::python) + "\n");
  json::Value config, quant = json::Value::object();
  if (std::string err; !json::parse(m::read_text_file(src + "/config.json"), config, &err)) throw std::runtime_error(src + "/config.json: " + err);
  quant.set("quant_method", json::Value::string("modelopt"));
  quant.set("quant_algo", json::Value::string("MIXED_PRECISION"));
  quant.set("quantized_layers", std::move(layers));
  config.set("quantization_config", std::move(quant));
  write_text(out + "/config.json", json::dump(config, json::Style::python) + "\n");
  for (const auto &f : fs::directory_iterator(src)) {  // the tokenizer, the chat template, the picture settings
    const std::string name = f.path().filename().string();
    if (f.is_regular_file() && f.path().extension() != ".safetensors" && name != "config.json" && name != "model.safetensors.index.json")
      fs::copy_file(f.path(), out + "/" + name, fs::copy_options::overwrite_existing);
  }

  for (const auto &[kind, e] : by_kind)
    std::printf("%-28s %3d matrices, relative error %.5f\n", kind.c_str(), e.second, e.first.ref2 > 0 ? std::sqrt(e.first.err2 / e.first.ref2) : 0.0);
  std::printf("dense-nvfp4: %s: %.1f %% of the text Linears' weights in NVFP4, %.2f GB, %.0f s\n", out.c_str(),
              100.0 * static_cast<double>(fp4_weights) / static_cast<double>(linear_weights), static_cast<double>(total) / 1e9,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace xenithium::bake
