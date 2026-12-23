// Muse Glimmer 1.5's arch module on the host: the config's invariants, the tensor map and the dense plan on a sparse
// checkpoint with the 30B's real names and shapes, the memory budget, and the CPU reference vs transformers' states.
#include <unistd.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/arch/muse_glimmer/arch.hpp"
#include "xenithium/arch/muse_glimmer/reference.hpp"
#include "xenithium/load/dense_layout.hpp"

namespace fs = std::filesystem;
namespace mg = xenithium::arch::muse_glimmer;
namespace m = xenithium::model;
namespace json = xenithium::json;

namespace {

int failures = 0;
void check(bool ok, const std::string &what) {
  if (!ok) ++failures;
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

template <class F>
bool throws(F &&f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

struct TempDir {
  fs::path path = fs::temp_directory_path() / ("xen-muse-" + std::to_string(::getpid()));
  TempDir() { fs::create_directories(path); }
  ~TempDir() { fs::remove_all(path); }
};

// The 30B's text_config (tests/data has the tiny one).
std::string config_30b(const std::string &extra = "") {
  std::string types, thetas;
  for (int l = 0; l < 52; ++l) {
    const bool full = l % 4 == 3;
    types += std::string(l ? "," : "") + (full ? "\"full_attention\"" : "\"sliding_attention\"");
    thetas += std::string(l ? "," : "") + (full ? "0" : "500000.0");
  }
  return R"({"model_type":"muse_glimmer","text_config":{"attention_bias":false,"bos_token_id":200000,"eos_token_id":200001,)"
         R"("final_logit_softcapping":20.0,"head_dim":128,"hidden_activation":"silu","hidden_size":6656,"intermediate_size":19968,)"
         R"("max_position_embeddings":1048576,"num_attention_heads":32,"num_hidden_layers":52,"num_key_value_heads":2,)"
         R"("output_multiplier":0.19611613513818404,"pad_token_id":200018,"post_norm_eps":1e-08,"qk_scale_factor":3.87,"rms_norm_eps":1e-05,)"
         R"("rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},"sliding_window":2048,"tie_word_embeddings":false,"vocab_size":202048,)"
         "\"layer_types\":[" + types + "],\"layer_rope_theta\":[" + thetas + "]" + extra + "}}";
}

m::ModelConfig load_config(const fs::path &dir, const std::string &text) {
  std::ofstream(dir / "config.json") << text;
  return m::ModelConfig::load(dir.string());
}

struct Entry {
  std::string name;
  std::vector<int64_t> shape;
  std::string dtype = "BF16";
};

// A safetensors file with these tensors and no data blocks on disk (a hole of the right length).
void write_sparse(const fs::path &file, const std::vector<Entry> &ts) {
  std::string h = "{";
  uint64_t off = 0;
  for (const Entry &t : ts) {
    uint64_t n = t.dtype == "BF16" ? 2 : 4;
    std::string shape;
    for (size_t i = 0; i < t.shape.size(); ++i) shape += (i ? "," : "") + std::to_string(t.shape[i]), n *= static_cast<uint64_t>(t.shape[i]);
    h += (h.size() > 1 ? "," : "") + ("\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(off) + "," +
         std::to_string(off + n) + "]}");
    off += n;
  }
  h += "}";
  const uint64_t len = h.size();
  std::ofstream f(file, std::ios::binary);
  f.write(reinterpret_cast<const char *>(&len), 8);
  f << h;
  f.close();
  fs::resize_file(file, 8 + len + off);
}

std::vector<Entry> tensors_30b() {
  const std::string P = "model.language_model.";
  std::vector<Entry> ts = {{"lm_head.weight", {202048, 6656}}, {P + "embed_tokens.weight", {202048, 6656}}, {P + "norm.weight", {6656}},
                           {"model.vision_tower.encoder.norm.weight", {1536}}};
  for (int l = 0; l < 52; ++l) {
    const std::string L = P + "layers." + std::to_string(l) + ".";
    for (const char *n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) ts.push_back({L + n + ".weight", {6656}});
    for (const char *n : {"q_proj", "gate_proj"}) ts.push_back({L + "self_attn." + n + ".weight", {4096, 6656}});
    for (const char *n : {"k_proj", "v_proj"}) ts.push_back({L + "self_attn." + n + ".weight", {256, 6656}});
    ts.push_back({L + "self_attn.o_proj.weight", {6656, 4096}});
    for (const char *n : {"gate_proj", "up_proj"}) ts.push_back({L + "mlp." + n + ".weight", {19968, 6656}});
    ts.push_back({L + "mlp.down_proj.weight", {6656, 19968}});
  }
  return ts;
}

void test_config(const fs::path &dir) {
  const mg::Config c = mg::Config::parse(load_config(dir, config_30b()));
  check(c.layers == 52 && c.full_layers() == 13 && c.sliding[0] && !c.sliding[3] && !c.sliding[51], "config: 39 sliding + 13 full layers, every 4th full");
  check(c.window == 2048 && c.q_scale == 3.87 && c.logit_cap == 20.0 && c.post_eps == 1e-8 && c.rms_eps == 1e-5, "config: window, q scale, cap, both eps");
  const auto r = mg::runtime_config(load_config(dir, config_30b()));
  check(r.muse && !r.flint && !r.llama() && r.packed_name("a") == "a.weight" && r.q_rows() == 8192, "runtime config: its own flag, dense names, q | gate rows");
  auto edited = [&](const std::string &from, const std::string &to) {
    std::string s = config_30b();
    s.replace(s.find(from), from.size(), to);
    return throws([&] { (void)mg::runtime_config(load_config(dir, s)); });
  };
  check(edited("\"layer_rope_theta\":[500000.0", "\"layer_rope_theta\":[10000.0"), "config: refuses a second rope theta");
  check(edited("\"num_key_value_heads\":2", "\"num_key_value_heads\":4"), "config: refuses 8 q heads per kv head");
  check(edited("\"tie_word_embeddings\":false", "\"tie_word_embeddings\":true"), "config: refuses tied embeddings");
}

void test_plan(const fs::path &dir) {
  const auto mc = load_config(dir, config_30b());
  const auto arch = m::open_arch(mc);
  check(arch->id() == "muse_glimmer", "registry: opens the arch");
  std::vector<Entry> ts = tensors_30b();
  write_sparse(dir / "model.safetensors", ts);
  write_sparse(dir / "abliteration_edit.safetensors", {{"V.layers.0.attn.V", {6656, 1}, "F32"}});
  const m::Checkpoint ck = m::Checkpoint::open(dir.string());
  std::vector<std::string> warnings;
  const auto bad = arch->validate(ck, &warnings);
  check(bad.empty() && warnings.size() == 2, "validate: the 30B's map passes, vision and the edit record are named" + (bad.empty() ? "" : ": " + bad[0]));

  auto weights_match = [&](const m::DeployParams &p) {
    const std::vector<size_t> bytes = xenithium::load::dense_card_bytes(ck, arch->dense_plan(ck, p), p.cards);
    double weights = 0;
    for (const auto &r : arch->budget(ck, p).rows)
      if (!r.name.starts_with("KV")) weights += r.resident_bytes;
    const double off = weights / static_cast<double>(bytes[0]) - 1;
    check(std::ranges::count(bytes, bytes[0]) == p.cards && std::abs(off) < 2e-3,
          "budget: weights within 0.2 % of the store's (" + std::to_string(p.cards) + " cards, " + std::to_string(weights / (1 << 30)) + " GiB per card, dense_bytes " +
              std::to_string(p.dense_bytes) + ", off by " + std::to_string(off * 100) + " %)");
  };
  m::DeployParams four;
  four.cards = 4, four.context = 65536, four.seqs = 4, four.rows = 16;
  for (const int dense_bytes : {2, 1}) {
    m::DeployParams p = four;
    p.cards = 2, p.dense_bytes = dense_bytes;
    size_t text = 0;
    for (const auto &sp : arch->dense_plan(ck, p)) text += 1 + sp.append.size();
    check(text == ts.size() - 1, "plan: every text tensor once");
    weights_match(p);
    // bf16 KV: 13 full layers x K and V of one 128-dim head per card
    check(arch->budget(ck, p).kv_bytes_per_token == 13 * 2 * 128 * 2, "budget: 6,656 bytes of KV per token and card");
  }
  check(throws([&] { (void)arch->budget(ck, four); }), "budget: four cards need the kv heads' tokens split");
  four.kv_shard = m::DeployParams::KvShard::tokens;
  check(arch->budget(ck, four).kv_bytes_per_token == 13 * 2 * 128 * 2 / 2, "budget: four cards hold half of a kv head's tokens each");
  for (const int dense_bytes : {2, 1}) four.dense_bytes = dense_bytes, weights_match(four);
  using Ranges = std::vector<std::pair<int64_t, int64_t>>;
  for (const auto &s : xenithium::load::dense_slices(ck, arch->dense_plan(ck, four), 4))
    if (s.t->name.ends_with("layers.0.self_attn.q_proj.weight")) {
      const int64_t q = 1024 * s.card, peer = 1024 * (s.card ^ 1), kv = 128 * (s.card / 2);
      check(s.src_rows == Ranges{{q, q + 1024}, {peer, peer + 1024}, {q, q + 1024}, {kv, kv + 128}, {kv, kv + 128}},
            "plan: card " + std::to_string(s.card) + " of four holds its q, its partner's q, its gate and kv head " + std::to_string(s.card / 2));
    }

  ts[1].shape[1] = 6655;
  write_sparse(dir / "model.safetensors", ts);
  check(arch->validate(m::Checkpoint::open(dir.string()), nullptr).size() == 1, "validate: names a wrong shape");
}

std::vector<float> floats(const std::string &hex, int digits) {
  std::vector<float> v(hex.size() / static_cast<size_t>(digits));
  for (size_t i = 0; i < v.size(); ++i) {
    const auto u = static_cast<uint32_t>(std::stoul(hex.substr(i * static_cast<size_t>(digits), static_cast<size_t>(digits)), nullptr, 16));
    v[i] = std::bit_cast<float>(digits == 4 ? u << 16 : u);
  }
  return v;
}

void test_reference(const fs::path &dir) {
  const std::string text = m::read_text_file(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/muse_glimmer_tiny.json");
  json::Value g;
  std::string err;
  if (!json::parse(text, g, &err)) return check(false, "golden file: " + err);
  // the file's config object is the text_config: parse it from a config.json that holds the file itself
  const size_t begin = text.find("{", text.find("\"config\":{"));
  size_t end = begin;
  for (int depth = 0; end < text.size(); ++end)
    if (depth += text[end] == '{' ? 1 : text[end] == '}' ? -1 : 0; depth == 0) break;
  const mg::Config c = mg::Config::parse(load_config(dir, "{\"model_type\":\"muse_glimmer\",\"text_config\":" + text.substr(begin, end + 1 - begin) + "}"));

  mg::RefTensors w;
  for (const auto &kv : g.get("weights")->obj) {
    mg::RefTensor t;
    for (const auto &d : kv.second.get("shape")->arr) t.shape.push_back(static_cast<int64_t>(d.num));
    t.v = floats(kv.second.get("bf16")->str, 4);
    w[kv.first] = std::move(t);
  }
  std::vector<int32_t> ids;
  for (const auto &v : g.get("ids")->arr) ids.push_back(static_cast<int32_t>(v.num));
  std::vector<size_t> rows, all;
  for (const auto &v : g.get("rows")->arr) rows.push_back(static_cast<size_t>(v.num));
  for (size_t t = 0; t < ids.size(); ++t) all.push_back(t);

  const mg::RefStates s = mg::forward_ref(c, w, ids);
  // both sides run the same maths, transformers in fp32: the largest difference over the largest value
  auto same = [&](const std::vector<double> &got, const std::string &hex, const std::vector<size_t> &at_rows, size_t width, const std::string &what) {
    const std::vector<float> want = floats(hex, 8);
    double diff = 0, top = 0;
    for (size_t r = 0; r < at_rows.size(); ++r)
      for (size_t i = 0; i < width; ++i) {
        const double x = want[r * width + i];
        diff = std::max(diff, std::abs(got[at_rows[r] * width + i] - x)), top = std::max(top, std::abs(x));
      }
    char msg[160];
    std::snprintf(msg, sizeof msg, "reference vs transformers: %s (max diff %.2e of %.3g)", what.c_str(), diff, top);
    check(want.size() == at_rows.size() * width && diff < 3e-6 * top, msg);
  };
  const auto H = static_cast<size_t>(c.hidden), V = static_cast<size_t>(c.vocab);
  same(s.embed, g.get("embed")->str, rows, H, "embedding norm");
  for (int l = 0; l < c.layers; ++l)
    same(s.layers[static_cast<size_t>(l)], g.get("layers")->arr[static_cast<size_t>(l)].str, rows, H, std::string("layer ") + std::to_string(l) + (c.sliding[static_cast<size_t>(l)] ? " (sliding)" : " (full)"));
  same(s.final, g.get("final")->str, rows, H, "final norm");
  same(s.raw_logits, g.get("raw_logits")->str, rows, V, "logits before the cap");
  same(s.logits, g.get("logits")->str, all, V, "logits, all positions");
}

}  // namespace

int main() {
  const TempDir tmp;
  test_config(tmp.path);
  test_plan(tmp.path);
  test_reference(tmp.path);
  std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
