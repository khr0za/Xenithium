// xenithium-bake gguf-pack-ds4: a DeepSeek-V4-Flash-0731 model folder from its GGUF files (routed experts stay in GGUF).
// xenithium-bake gguf-pack-ds4 --gguf SHARD1.gguf --out OUT [--layers 0-3] [--threads 16] [--trunk-per-file-gib 4] [--dry-run]
// From the GGUF files (arch deepseek4):
//   config.json, tokenizer.json (pre-tokenizer joyai-llm), chat_template.jinja, trunk-NN.safetensors (every non-expert
//   tensor of blocks 0-42 + global tensors: matrices BF16, vectors and compressor APE tables F32, ffn_gate_tid2eid I32),
//   native/XIQ.json (43 MoE layers' routed experts), SOURCE.txt.
//
#include <algorithm>
#include <charconv>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>

#include "bake.hpp"
#include "xenithium/arch/deepseek4/arch.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::bake {

namespace {

namespace fs = std::filesystem;
using json::Value;
using model::GgufModel;
using model::GgufTensor;

constexpr int kLayers = 43;
namespace ds4 = arch::deepseek4;

int parse_number(std::string_view s, const char *key, int lo, int hi) {
  int value = 0;
  const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
  if (error != std::errc{} || end != s.data() + s.size() || value < lo || value > hi)
    throw std::invalid_argument(std::string("--") + key + " expects an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
  return value;
}

std::set<int> parse_layers(const std::string &s) {
  std::set<int> out;
  if (s.empty()) {
    for (int l = 0; l < kLayers; ++l) out.insert(l);
    return out;
  }
  size_t i = 0;
  while (i <= s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    const size_t dash = part.find('-');
    const int a = parse_number(part.substr(0, dash), "layers", 0, kLayers - 1);
    const int b = dash == std::string::npos ? a : parse_number(part.substr(dash + 1), "layers", a, kLayers - 1);
    for (int l = a; l <= b; ++l) out.insert(l);
    i = j + 1;
  }
  return out;
}

enum class OutDtype { bf16, f32, i32 };

const char *out_dtype_str(OutDtype d) {
  switch (d) {
    case OutDtype::f32: return "F32";
    case OutDtype::i32: return "I32";
    case OutDtype::bf16: return "BF16";
  }
  return "BF16";
}

uint64_t out_elem_bytes(OutDtype d) { return d == OutDtype::bf16 ? 2 : 4; }

uint16_t bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

Value float_value(double d) {
  const float f = static_cast<float>(d);
  char buf[32];
  for (int p = 1; p <= 9; ++p) {
    std::snprintf(buf, sizeof buf, "%.*g", p, static_cast<double>(f));
    if (std::strtof(buf, nullptr) == f) break;
  }
  Value v;
  v.type = json::Type::number;
  v.num = std::strtod(buf, nullptr);
  v.str = buf;
  if (v.str.find_first_of(".e") == std::string::npos) v.str += ".0";
  return v;
}

Value int_array(const std::vector<int64_t> &v) {
  Value a = Value::array();
  for (const int64_t x : v) a.push(Value::integer(x));
  return a;
}

void write_bytes(const std::string &path, const void *data, size_t bytes) {
  const std::string part = path + ".part";
  {
    std::ofstream f(part, std::ios::binary);
    f.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + part);
  }
  fs::rename(part, path);
}

void write_text(const std::string &path, const std::string &text) { write_bytes(path, text.data(), text.size()); }

void pwrite_all(int fd, const void *src, uint64_t bytes, uint64_t off, const std::string &path) {
  const auto *p = static_cast<const uint8_t *>(src);
  while (bytes > 0) {
    const ssize_t w = ::pwrite(fd, p, std::min<uint64_t>(bytes, 1ull << 30), static_cast<off_t>(off));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) throw std::runtime_error("write failed: " + path);
    p += w, off += static_cast<uint64_t>(w), bytes -= static_cast<uint64_t>(w);
  }
}

void convert_rows(const GgufModel &g, const GgufTensor &t, OutDtype dtype, int64_t r0, int64_t r1, uint8_t *dst) {
  const int64_t k = t.row_elems();
  if (dtype == OutDtype::i32) {
    const uint64_t row_b = static_cast<uint64_t>(k) * 4;
    g.read(t, static_cast<uint64_t>(r0) * row_b, static_cast<uint64_t>(r1 - r0) * row_b, dst);
    return;
  }
  constexpr int64_t kChunk = 64;
  std::vector<float> rows(static_cast<size_t>(kChunk * k));
  for (int64_t r = r0; r < r1; r += kChunk) {
    const int64_t n = std::min(kChunk, r1 - r);
    g.read_rows_f32(t, r, n, rows.data());
    uint8_t *out = dst + static_cast<size_t>((r - r0) * k) * out_elem_bytes(dtype);
    if (dtype == OutDtype::f32) {
      std::memcpy(out, rows.data(), static_cast<size_t>(n * k) * 4);
    } else {
      auto *o = reinterpret_cast<uint16_t *>(out);
      for (int64_t i = 0; i < n * k; ++i) o[i] = bf16_round(rows[static_cast<size_t>(i)]);
    }
  }
}

struct Planned {
  const GgufTensor *t;
  OutDtype dtype;
  uint64_t bytes;
};

void write_trunk(const GgufModel &g, const std::string &out, const std::vector<Planned> &all, uint64_t per_file, int threads) {
  std::vector<std::vector<const Planned *>> files(1);
  uint64_t cur = 0;
  for (const Planned &p : all) {
    if (cur > 0 && cur + p.bytes > per_file) files.emplace_back(), cur = 0;
    files.back().push_back(&p);
    cur += p.bytes;
  }
  for (size_t fi = 0; fi < files.size(); ++fi) {
    char name[64];
    std::snprintf(name, sizeof name, "trunk-%02zu.safetensors", fi);
    const std::string path = out + "/" + name, part = path + ".part";
    Value h = Value::object();
    Value meta = Value::object();
    meta.set("format", Value::string("pt"));
    meta.set("source", Value::string("gguf"));
    h.set("__metadata__", std::move(meta));
    uint64_t off = 0;
    for (const Planned *p : files[fi]) {
      Value e = Value::object();
      e.set("dtype", Value::string(out_dtype_str(p->dtype)));
      Value sh = Value::array();
      for (size_t d = p->t->dims.size(); d-- > 0;) sh.push(Value::integer(p->t->dims[d]));
      e.set("shape", std::move(sh));
      Value o = Value::array();
      o.push(Value::integer(static_cast<int64_t>(off)));
      o.push(Value::integer(static_cast<int64_t>(off + p->bytes)));
      e.set("data_offsets", std::move(o));
      h.set(p->t->name, std::move(e));
      off += p->bytes;
    }
    std::string hs = json::dump(h);
    while (hs.size() % 8) hs += ' ';
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(part.c_str(), "wbx"), &std::fclose);
    if (!file) throw std::runtime_error("cannot write " + part);
    const int fd = ::fileno(file.get());
    const uint64_t hl = hs.size();
    pwrite_all(fd, &hl, 8, 0, part);
    pwrite_all(fd, hs.data(), hs.size(), 8, part);
    uint64_t pos = 8 + hl;
    for (const Planned *p : files[fi]) {
      const int64_t rows = p->t->rows();
      const int nt = static_cast<int>(std::min<int64_t>(threads, std::max<int64_t>(1, rows / 64)));
      const uint64_t out_row = p->bytes / static_cast<uint64_t>(rows);
      std::vector<std::string> errors(static_cast<size_t>(nt));
      std::vector<std::jthread> pool;
      for (int w = 0; w < nt; ++w) {
        pool.emplace_back([&, w] {
          const int64_t r0 = rows * w / nt, r1 = rows * (w + 1) / nt;
          try {
            // Bound memory even for the vocabulary matrices. Each worker owns a disjoint range.
            constexpr int64_t chunk = 256;
            std::vector<uint8_t> buf(std::min(chunk, r1 - r0) * out_row);
            for (int64_t r = r0; r < r1; r += chunk) {
              const int64_t end = std::min(r + chunk, r1);
              convert_rows(g, *p->t, p->dtype, r, end, buf.data());
              pwrite_all(fd, buf.data(), (end - r) * out_row, pos + r * out_row, part);
            }
          } catch (const std::exception &e) {
            errors[static_cast<size_t>(w)] = e.what();
          }
        });
      }
      for (auto &th : pool) th.join();
      for (const auto &e : errors)
        if (!e.empty()) throw std::runtime_error(p->t->name + ": " + e);
      pos += p->bytes;
    }
    if (::fsync(fd) != 0 || std::fclose(file.release()) != 0) throw std::runtime_error("write failed: " + part);
    fs::rename(part, path);
    std::printf("gguf-pack-ds4: %s: %zu tensors, %.2f GB\n", name, files[fi].size(), static_cast<double>(pos) / 1e9);
    std::fflush(stdout);
  }
}

Value make_config(const GgufModel &g) {
  const std::string A = g.get_str("general.architecture") + ".";
  if (A != "deepseek4.") throw std::runtime_error("general.architecture is " + A + " (expected deepseek4)");
  if (g.get_int(A + "block_count") != kLayers) throw std::runtime_error("block_count is not 43");
  if (g.get_int(A + "expert_gating_func") != 4) throw std::runtime_error("expert_gating_func is not 4 (sqrt softplus)");
  Value c = Value::object();
  auto I = [&](const char *k, int64_t v) { c.set(k, Value::integer(v)); };
  auto F = [&](const char *k, double v) { c.set(k, float_value(v)); };
  auto L = [&](const char *k, const std::vector<int64_t> &v) { c.set(k, int_array(v)); };
  c.set("model_type", Value::string("deepseek4"));
  I("hidden_size", g.get_int(A + "embedding_length"));
  I("vocab_size", static_cast<int64_t>(g.get_strs("tokenizer.ggml.tokens").size()));
  I("num_hidden_layers", kLayers);
  I("max_position_embeddings", g.get_int(A + "context_length"));
  I("num_key_value_heads", g.get_int(A + "attention.head_count_kv"));
  if (g.get_int(A + "attention.value_length") != g.get_int(A + "attention.key_length"))
    throw std::runtime_error("attention key and value lengths must match");
  if (g.get_str(A + "rope.scaling.type") != "yarn") throw std::runtime_error("expected YaRN RoPE");
  if (g.get_int(A + "expert_weights_norm") != 1) throw std::runtime_error("expected normalized expert weights");
  for (const auto *key : {"swiglu_clamp_exp", "swiglu_clamp_shexp"}) {
    const auto &v = g.get_nums(A + key);
    if (v.size() != kLayers || !std::all_of(v.begin(), v.end(), [](double x) { return x == 10; }))
      throw std::runtime_error(A + key + " must be 10 on every layer");
  }
  I("n_routed_experts", g.get_int(A + "expert_count"));
  I("num_experts_per_tok", g.get_int(A + "expert_used_count"));
  I("moe_intermediate_size", g.get_int(A + "expert_feed_forward_length"));
  I("n_shared_experts", g.get_int(A + "expert_shared_count"));
  I("hash_layer_count", g.get_int(A + "hash_layer_count"));
  F("routed_scaling_factor", g.get_num(A + "expert_weights_scale"));
  F("router_norm_floor", 6.103515625e-5);
  c.set("router_score", Value::string("sqrt_softplus"));
  F("swiglu_clamp", g.get_nums(A + "swiglu_clamp_exp").at(0));
  F("rms_norm_eps", g.get_num(A + "attention.layer_norm_rms_epsilon"));
  I("hc_mult", g.get_int(A + "hyper_connection.count"));
  I("hc_sinkhorn_iters", g.get_int(A + "hyper_connection.sinkhorn_iterations"));
  F("hc_eps", g.get_num(A + "hyper_connection.epsilon"));
  c.set("hc_lag_pre", Value::boolean(false));
  I("num_attention_heads", g.get_int(A + "attention.head_count"));
  I("head_dim", g.get_int(A + "attention.key_length"));
  I("q_lora_rank", g.get_int(A + "attention.q_lora_rank"));
  I("o_groups", g.get_int(A + "attention.output_group_count"));
  I("o_lora_rank", g.get_int(A + "attention.output_lora_rank"));
  I("sliding_window", g.get_int(A + "attention.sliding_window"));
  I("rope_dims", g.get_int(A + "rope.dimension_count"));
  F("rope_base", g.get_num(A + "rope.freq_base"));
  F("compress_rope_base", g.get_num(A + "attention.compress_rope_freq_base"));
  F("yarn_factor", g.get_num(A + "rope.scaling.factor"));
  I("yarn_original_context", g.get_int(A + "rope.scaling.original_context_length"));
  F("yarn_beta_fast", g.get_num(A + "rope.scaling.yarn_beta_fast"));
  F("yarn_beta_slow", g.get_num(A + "rope.scaling.yarn_beta_slow"));
  // The GGUF has 46 entries: entries 43-45 are for the DSpark/MTP draft layers.
  const auto &ratios = g.get_ints(A + "attention.compress_ratios");
  if (ratios.size() < static_cast<size_t>(kLayers)) throw std::runtime_error("compress_ratios has under 43 entries");
  L("compress_ratios", std::vector<int64_t>(ratios.begin(), ratios.begin() + kLayers));
  I("index_n_heads", g.get_int(A + "attention.indexer.head_count"));
  I("index_head_dim", g.get_int(A + "attention.indexer.key_length"));
  I("index_topk", g.get_int(A + "attention.indexer.top_k"));
  I("bos_token_id", g.get_int("tokenizer.ggml.bos_token_id"));
  I("eos_token_id", g.get_int("tokenizer.ggml.eos_token_id"));
  return c;
}

std::string make_tokenizer(const GgufModel &g) {
  if (g.get_str("tokenizer.ggml.model") != "gpt2") throw std::runtime_error("tokenizer.ggml.model is not gpt2");
  const std::string pre = g.get_str("tokenizer.ggml.pre");
  if (pre != "joyai-llm") throw std::runtime_error("tokenizer.ggml.pre is " + pre + " (expected joyai-llm)");
  const auto &tokens = g.get_strs("tokenizer.ggml.tokens");
  const auto &types = g.get_ints("tokenizer.ggml.token_type");
  const auto &merges = g.get_strs("tokenizer.ggml.merges");
  if (types.size() != tokens.size()) throw std::runtime_error("token_type and tokens differ in length");
  auto added = [&](size_t i) { return types[i] == 3 || types[i] == 4; };

  std::string s;
  s.reserve(8u << 20);
  s += "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[";
  bool first = true;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (!added(i)) continue;
    if (!first) s += ',';
    first = false;
    s += "{\"id\":" + std::to_string(i) + ",\"content\":";
    json::write_string(tokens[i], s);
    s += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":";
    s += types[i] == 3 ? "true}" : "false}";
  }
  s += "],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[";
  const char *const splits[] = {
      R"(\p{N}{1,3})",
      "[一-龥぀-ゟ゠-ヿ]+",
      "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
  };
  for (const char *rx : splits) {
    s += "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    json::write_string(rx, s);
    s += "},\"behavior\":\"Isolated\",\"invert\":false},";
  }
  s += "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},";
  s += "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},";
  s += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,";
  s += "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{";
  std::set<std::string_view> seen;
  first = true;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (added(i)) continue;
    if (!seen.insert(tokens[i]).second) throw std::runtime_error("duplicate token string at id " + std::to_string(i));
    if (!first) s += ',';
    first = false;
    json::write_string(tokens[i], s);
    s += ':' + std::to_string(i);
  }
  s += "},\"merges\":[";
  for (size_t i = 0; i < merges.size(); ++i) {
    const size_t sp = merges[i].find(' ');
    if (sp == std::string::npos) throw std::runtime_error("merge " + std::to_string(i) + " has no space");
    if (i) s += ',';
    s += '[';
    json::write_string(std::string_view(merges[i]).substr(0, sp), s);
    s += ',';
    json::write_string(std::string_view(merges[i]).substr(sp + 1), s);
    s += ']';
  }
  s += "]}}\n";
  return s;
}

Value file_range(const GgufModel &g, const GgufTensor &t) {
  Value r = Value::object();
  r.set("file", Value::string(g.shards()[t.shard].path));
  r.set("offset", Value::integer(static_cast<int64_t>(t.offset)));
  r.set("bytes", Value::integer(static_cast<int64_t>(t.bytes)));
  return r;
}

Value make_xiq(const GgufModel &g) {
  const std::string A = "deepseek4.";
  const int64_t hidden = g.get_int(A + "embedding_length"), inter = g.get_int(A + "expert_feed_forward_length");
  const int64_t experts = g.get_int(A + "expert_count");
  Value x = Value::object();
  x.set("format", Value::string("XIQ1"));
  x.set("hidden", Value::integer(hidden));
  x.set("inter", Value::integer(inter));
  x.set("experts", Value::integer(experts));
  x.set("topk", Value::integer(g.get_int(A + "expert_used_count")));
  x.set("first_layer", Value::integer(0));
  std::set<uint32_t> used;
  Value layers = Value::array();
  for (int64_t l = 0; l < kLayers; ++l) {
    const std::string P = "blk." + std::to_string(l) + ".ffn_";
    const GgufTensor &G = g.at(P + "gate_exps.weight"), &U = g.at(P + "up_exps.weight"), &D = g.at(P + "down_exps.weight");
    Value e = Value::object();
    e.set("m", Value::integer(l));
    e.set("layer", Value::integer(l));
    e.set("gu", Value::string(model::ggml_type_name(G.type)));
    e.set("dn", Value::string(model::ggml_type_name(D.type)));
    e.set("gate", file_range(g, G));
    e.set("up", file_range(g, U));
    e.set("down", file_range(g, D));
    used.insert(G.shard), used.insert(U.shard), used.insert(D.shard);
    layers.push(std::move(e));
  }
  Value shards = Value::array();
  for (const uint32_t i : used) {
    const auto &sh = g.shards()[i];
    Value s = Value::object();
    s.set("file", Value::string(sh.path));
    s.set("size", Value::integer(static_cast<int64_t>(sh.file_bytes)));
    s.set("mtime", Value::integer(sh.mtime));
    shards.push(std::move(s));
  }
  x.set("shards", std::move(shards));
  x.set("layers", std::move(layers));
  return x;
}

void source_lines(const GgufModel &g, std::string &out) {
  char line[96];
  for (const auto &sh : g.shards()) {
    std::snprintf(line, sizeof line, " size %llu mtime %lld header_fnv1a64 %016llx\n", static_cast<unsigned long long>(sh.file_bytes),
                  static_cast<long long>(sh.mtime), static_cast<unsigned long long>(sh.header_hash));
    out += "gguf " + sh.path + line;
  }
}

}  // namespace

int cmd_gguf_pack_ds4(const Args &a) {
  const std::string src = a.str("gguf"), out = a.str("out");
  if (src.empty() || out.empty()) throw std::runtime_error("--gguf SHARD1.gguf and --out DIR are required");
  const int threads = parse_number(a.str("threads", "16"), "threads", 1, 1024);
  const int gib = parse_number(a.str("trunk-per-file-gib", "4"), "trunk-per-file-gib", 1, std::numeric_limits<int>::max());
  const uint64_t per_file = static_cast<uint64_t>(gib) << 30;
  const std::set<int> layers = parse_layers(a.str("layers"));
  const auto t0 = std::chrono::steady_clock::now();

  const GgufModel g = GgufModel::open(src);
  const Value config = make_config(g);
  const auto cfg = ds4::Config::parse(config);
  ds4::validate_gguf(cfg, g.tensors());
  const Value manifest = make_xiq(g);
  const auto types = ds4::parse_layer_types(manifest, cfg.layers);
  const auto tokenizer = make_tokenizer(g);
  const auto &tokens = g.get_strs("tokenizer.ggml.tokens");
  Value special = Value::object();
  special.set("bos_token", Value::string(tokens.at(cfg.bos)));
  special.set("eos_token", Value::string(tokens.at(cfg.eos)));
  special.set("pad_token", Value::string(tokens.at(g.get_int("tokenizer.ggml.padding_token_id"))));
  const auto &tmpl = g.get_str("tokenizer.chat_template");
  if (tmpl.empty()) throw std::runtime_error("empty tokenizer.chat_template");

  std::vector<Planned> plan;
  uint64_t total = 0, read = 0;
  for (const auto &spec : ds4::tensor_specs(cfg)) {
    if (spec.layer >= 0 && !layers.count(spec.layer)) continue;
    const auto &t = g.at(spec.name);
    const auto dt = spec.dtype == model::DType::i32 ? OutDtype::i32 : spec.dtype == model::DType::f32 ? OutDtype::f32 : OutDtype::bf16;
    Planned p{&t, dt, static_cast<uint64_t>(t.numel()) * out_elem_bytes(dt)};
    total += p.bytes;
    read += t.bytes;
    plan.push_back(p);
  }
  fs::path at = fs::absolute(out);
  while (!fs::exists(at) && at.has_parent_path() && at != at.parent_path()) at = at.parent_path();
  const auto free_bytes = fs::space(at).available;
  std::printf("gguf-pack-ds4: %zu tensors, %.2f GB read, %.2f GB to write, %.1f GB free\n", plan.size(), static_cast<double>(read) / 1e9,
              static_cast<double>(total) / 1e9, static_cast<double>(free_bytes) / 1e9);
  std::printf("gguf-pack-ds4: verified %zu GGUF tensors on %zu shards, %zu XIQ layers (%s/%s at layer 0)\n",
              g.tensors().size(), g.shards().size(), types.size(), types.front().gu.c_str(), types.front().dn.c_str());
  const bool room = total + tokenizer.size() + (16ull << 20) <= free_bytes;
  std::fflush(stdout);
  if (a.has("dry-run")) {
    if (!room) std::printf("gguf-pack-ds4: not enough free space for the pack\n");
    return 0;
  }
  if (!room) throw std::runtime_error("not enough free space for the pack");

  if (fs::exists(out) && !fs::is_empty(out)) throw std::runtime_error("--out must be empty to avoid mixing packs");
  fs::create_directories(out + "/native");
  write_trunk(g, out, plan, per_file, threads);
  write_text(out + "/tokenizer.json", tokenizer);
  write_text(out + "/tokenizer_config.json", json::dump(special) + "\n");
  write_text(out + "/chat_template.jinja", tmpl);
  write_text(out + "/native/XIQ.json", json::dump(manifest) + "\n");

  std::string s = "xenithium-bake gguf-pack-ds4\n";
  s += "layers " + (a.str("layers").empty() ? std::string("0-42") : a.str("layers")) + "\n";
  s += "chat_template tokenizer.chat_template of the GGUF\n";
  source_lines(g, s);
  write_text(out + "/SOURCE.txt", s);
  write_text(out + "/config.json", json::dump(config, json::Style::python) + "\n");
  std::printf("gguf-pack-ds4: %s done in %.1f s\n", out.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace xenithium::bake
