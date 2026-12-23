// blueshift-bake gguf-pack: a GLM-5.3-Flash model folder from its GGUF files; the routed experts stay in the GGUF.
// blueshift-bake gguf-pack --gguf DIR --out OUT [--layers 0-4,11] [--dense-from DIR] [--threads 16] [--trunk-per-file-gib 4]
// From the GGUF files (arch glm5-next) that llama.cpp uses:
//   config.json, tokenizer.json, chat_template.jinja, trunk-NN.safetensors (every non-expert tensor of blocks 0-44,
//   token_embd, output, output_norm; matrices BF16, vectors and small tables F32), native/XIQ.json (where the routed
//   experts are in the GGUF shards: they are not copied), SOURCE.txt.
// --layers limits the trunk tensors to those blocks (a development pack); XIQ.json always lists all MoE layers.
// --dry-run prints the plan (tensors, bytes to read and to write) and stops.
// --dense-from takes the dense tensors from another GGUF set of the same model (e.g. the UD-IQ4_XS set).
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

#include "bake.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::bake {

namespace {

namespace fs = std::filesystem;
using json::Value;
using model::GgmlType;
using model::GgufModel;
using model::GgufTensor;

constexpr int kTrunkLayers = 45;  // blocks 0-44; block 45 is the MTP block, not loaded in this build

std::set<int> parse_layers(const std::string &s) {
  std::set<int> out;
  if (s.empty()) {
    for (int l = 0; l < kTrunkLayers; ++l) out.insert(l);
    return out;
  }
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    const size_t dash = part.find('-');
    const int a = std::stoi(part.substr(0, dash)), b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
    if (a < 0 || b < a || b >= kTrunkLayers) throw std::invalid_argument("--layers: " + part + " is not a range in 0-" + std::to_string(kTrunkLayers - 1));
    for (int l = a; l <= b; ++l) out.insert(l);
    i = j + 1;
  }
  return out;
}

// -1 for a tensor outside the blocks (token_embd, output, output_norm).
int block_of(const std::string &name) {
  if (name.rfind("blk.", 0) != 0) return -1;
  return std::stoi(name.substr(4, name.find('.', 4) - 4));
}

bool is_expert(const std::string &name) {
  return name.size() > 13 && name.compare(name.size() - 12, 12, "_exps.weight") == 0;
}

// Vectors and small tables stay F32; every other tensor is a matrix, written as BF16.
bool keep_f32(const GgufTensor &t) {
  if (t.dims.size() == 1) return true;
  static const char *const kF32[] = {".ssm_a", ".ssm_dt", ".ssm_conv1d_", ".ssm_norm", "_base.weight", "_scale.weight", ".exp_probs_b",
                                     ".indexer.k_norm.", ".indexer_compressor_ape", "_norm.weight", ".bias"};
  for (const char *k : kF32)
    if (t.name.find(k) != std::string::npos) return true;
  return false;
}

uint16_t bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);  // NaN stays a quiet NaN
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The shortest decimal that reads back as the same float ("1e-05" for 1e-5f).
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

void write_text(const std::string &path, const std::string &text) {
  const std::string part = path + ".part";
  {
    std::ofstream f(part, std::ios::binary);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) throw std::runtime_error("cannot write " + part);
  }
  fs::rename(part, path);
}

void pwrite_all(int fd, const void *src, uint64_t bytes, uint64_t off, const std::string &path) {
  const auto *p = static_cast<const uint8_t *>(src);
  while (bytes > 0) {
    const ssize_t w = ::pwrite(fd, p, std::min<uint64_t>(bytes, 1ull << 30), static_cast<off_t>(off));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) throw std::runtime_error("write failed: " + path);
    p += w, off += static_cast<uint64_t>(w), bytes -= static_cast<uint64_t>(w);
  }
}

// Rows [r0, r1) of t decoded and converted to the output dtype into dst (row r at dst + (r - r0) * out_row_bytes).
void convert_rows(const GgufModel &g, const GgufTensor &t, bool f32, int64_t r0, int64_t r1, uint8_t *dst) {
  const int64_t k = t.row_elems();
  constexpr int64_t kChunk = 64;
  std::vector<float> rows(static_cast<size_t>(kChunk * k));
  for (int64_t r = r0; r < r1; r += kChunk) {
    const int64_t n = std::min(kChunk, r1 - r);
    g.read_rows_f32(t, r, n, rows.data());
    uint8_t *out = dst + static_cast<size_t>((r - r0) * k) * (f32 ? 4 : 2);
    if (f32) {
      std::memcpy(out, rows.data(), static_cast<size_t>(n * k) * 4);
    } else {
      auto *o = reinterpret_cast<uint16_t *>(out);
      for (int64_t i = 0; i < n * k; ++i) o[i] = bf16_round(rows[static_cast<size_t>(i)]);
    }
  }
}

struct Planned {
  const GgufModel *src;
  const GgufTensor *t;
  bool f32;
  uint64_t bytes;
};

void write_trunk(const std::string &out, const std::vector<Planned> &all, uint64_t per_file, int threads) {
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
      e.set("dtype", Value::string(p->f32 ? "F32" : "BF16"));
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
    const int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("cannot write " + part);
    const uint64_t hl = hs.size();
    pwrite_all(fd, &hl, 8, 0, part);
    pwrite_all(fd, hs.data(), hs.size(), 8, part);
    uint64_t pos = 8 + hl;
    for (const Planned *p : files[fi]) {
      std::vector<uint8_t> buf(p->bytes);
      const int64_t rows = p->t->rows();
      const int nt = static_cast<int>(std::min<int64_t>(threads, std::max<int64_t>(1, rows / 64)));
      const uint64_t out_row = p->bytes / static_cast<uint64_t>(rows);
      std::vector<std::thread> pool;
      std::vector<std::string> errors(static_cast<size_t>(nt));
      for (int w = 0; w < nt; ++w) {
        pool.emplace_back([&, w] {
          const int64_t r0 = rows * w / nt, r1 = rows * (w + 1) / nt;
          try {
            convert_rows(*p->src, *p->t, p->f32, r0, r1, buf.data() + static_cast<size_t>(r0) * out_row);
          } catch (const std::exception &e) {
            errors[static_cast<size_t>(w)] = e.what();
          }
        });
      }
      for (auto &th : pool) th.join();
      for (const auto &e : errors)
        if (!e.empty()) throw std::runtime_error(p->t->name + ": " + e);
      pwrite_all(fd, buf.data(), buf.size(), pos, part);
      pos += buf.size();
      // The GGUF pages of the dense tensors are not needed again: leave the page cache to the experts.
      const int sfd = ::open(p->src->shards()[p->t->shard].path.c_str(), O_RDONLY | O_CLOEXEC);
      if (sfd >= 0) {
        ::posix_fadvise(sfd, static_cast<off_t>(p->t->offset), static_cast<off_t>(p->t->bytes), POSIX_FADV_DONTNEED);
        ::close(sfd);
      }
    }
    if (::fsync(fd) != 0 || ::close(fd) != 0) throw std::runtime_error("write failed: " + part);
    fs::rename(part, path);
    std::printf("gguf-pack: %s: %zu tensors, %.2f GB\n", name, files[fi].size(), static_cast<double>(pos) / 1e9);
    std::fflush(stdout);
  }
}

Value make_config(const GgufModel &g) {
  const std::string A = g.get_str("general.architecture") + ".";
  if (A != "glm5-next.") throw std::runtime_error("general.architecture is " + A + " (expected glm5-next)");
  const int64_t blocks = g.get_int(A + "block_count"), mtp = g.get_int(A + "nextn_predict_layers", 0);
  const int64_t layers = blocks - mtp;
  if (layers != kTrunkLayers) throw std::runtime_error("trunk layers " + std::to_string(layers) + " (expected 45)");
  const auto &kv_heads = g.get_ints(A + "attention.head_count_kv");
  Value c = Value::object();
  auto I = [&](const char *k, int64_t v) { c.set(k, Value::integer(v)); };
  auto F = [&](const char *k, double v) { c.set(k, float_value(v)); };
  c.set("model_type", Value::string("glm53"));
  I("hidden_size", g.get_int(A + "embedding_length"));
  I("vocab_size", g.get_int(A + "vocab_size"));
  I("num_hidden_layers", layers);
  Value lt = Value::array();
  for (int64_t l = 0; l < layers; ++l) lt.push(Value::string(kv_heads.at(static_cast<size_t>(l)) > 0 ? "mla" : "kda"));
  c.set("layer_types", std::move(lt));
  I("first_k_dense_replace", g.get_int(A + "leading_dense_block_count"));
  I("intermediate_size", g.get_int(A + "feed_forward_length"));
  I("n_routed_experts", g.get_int(A + "expert_count"));
  I("num_experts_per_tok", g.get_int(A + "expert_used_count"));
  I("moe_intermediate_size", g.get_int(A + "expert_feed_forward_length"));
  I("n_shared_experts", g.get_int(A + "expert_shared_count"));
  F("routed_scaling_factor", g.get_num(A + "expert_weights_scale"));
  F("router_norm_floor", 6.1e-5);  // not in the GGUF: llama.cpp's constant (llama-graph.cpp, the weight norm clamp)
  F("swiglu_clamp", g.get_nums(A + "swiglu_clamp_exp").at(0));
  F("rms_norm_eps", g.get_num(A + "attention.layer_norm_rms_epsilon"));
  I("hc_mult", g.get_int(A + "hyper_connection.count"));
  I("hc_sinkhorn_iters", g.get_int(A + "hyper_connection.sinkhorn_iterations"));
  F("hc_eps", g.get_num(A + "hyper_connection.epsilon"));
  I("kda_heads", g.get_int(A + "attention.head_count"));
  I("kda_head_dim", g.get_int(A + "kda.head_dim"));
  I("kda_conv_kernel", g.get_int(A + "ssm.conv_kernel"));
  F("kda_gate_lower_bound", g.get_num(A + "kda.gate_lower_bound"));
  I("mla_heads", g.get_int(A + "attention.head_count"));
  I("q_lora_rank", g.get_int(A + "attention.q_lora_rank"));
  I("kv_lora_rank", g.get_int(A + "attention.kv_lora_rank"));
  I("qk_head_dim", g.get_int(A + "attention.key_length_mla"));
  I("index_n_heads", g.get_int(A + "attention.indexer.head_count"));
  I("index_head_dim", g.get_int(A + "attention.indexer.key_length"));
  I("index_topk", g.get_int(A + "attention.indexer.top_k"));
  I("index_kpool", g.get_int(A + "attention.indexer.kpool"));
  I("bos_token_id", g.get_int("tokenizer.ggml.bos_token_id"));
  I("eos_token_id", g.get_int("tokenizer.ggml.eos_token_id"));
  I("eot_token_id", g.get_int("tokenizer.ggml.eot_token_id"));
  I("eom_token_id", g.get_int("tokenizer.ggml.eom_token_id"));
  return c;
}

// tokenizer.json (Hugging Face format) from the GGUF vocabulary. Byte-level BPE; split pattern of llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_CHATGLM4 (pre-tokenizer "glm4"), written with (?i:...) as the Hugging Face files do;
// ignore_merges as llama.cpp sets for "glm4". Token types 3 (control) and 4 (user defined) become added tokens,
// special = true for control tokens only.
std::string make_tokenizer(const GgufModel &g) {
  if (g.get_str("tokenizer.ggml.model") != "gpt2") throw std::runtime_error("tokenizer.ggml.model is not gpt2");
  const std::string pre = g.get_str("tokenizer.ggml.pre");
  if (pre != "glm4" && pre != "glm5") throw std::runtime_error("tokenizer.ggml.pre is " + pre + " (expected glm4)");
  const auto &tokens = g.get_strs("tokenizer.ggml.tokens");
  const auto &types = g.get_ints("tokenizer.ggml.token_type");
  const auto &merges = g.get_strs("tokenizer.ggml.merges");
  if (types.size() != tokens.size()) throw std::runtime_error("token_type and tokens differ in length");

  std::string s;
  s.reserve(32u << 20);
  s += "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[";
  bool first = true;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (types[i] != 3 && types[i] != 4) continue;
    if (!first) s += ',';
    first = false;
    s += "{\"id\":" + std::to_string(i) + ",\"content\":";
    json::write_string(tokens[i], s);
    s += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":";
    s += types[i] == 3 ? "true}" : "false}";
  }
  s += "],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":";
  json::write_string(R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)", s);
  s += "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},";
  s += "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},";
  s += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,";
  s += "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":true,\"vocab\":{";
  std::set<std::string_view> seen;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (!seen.insert(tokens[i]).second) throw std::runtime_error("duplicate token string at id " + std::to_string(i));
    if (i) s += ',';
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

const char *iq_name(GgmlType t) {
  switch (t) {
    case GgmlType::iq2_xxs: return "iq2_xxs";
    case GgmlType::iq2_xs: return "iq2_xs";
    case GgmlType::iq2_s: return "iq2_s";
    case GgmlType::iq3_xxs: return "iq3_xxs";
    case GgmlType::iq3_s: return "iq3_s";
    case GgmlType::iq4_xs: return "iq4_xs";
    case GgmlType::iq1_m: return "iq1_m";
    case GgmlType::iq1_s: return "iq1_s";
    case GgmlType::q6_k: return "q6_k";  // not an IQ type: the engine has kernels for Q6_K down experts (UD-IQ4_XS)
    default: break;
  }
  throw std::runtime_error(std::string("routed experts of type ") + model::ggml_type_name(t) + " are not an XIQ type");
}

// native/XIQ.json: where each MoE layer's expert tensors are in the shards.
std::string make_xiq(const GgufModel &g) {
  const std::string A = g.get_str("general.architecture") + ".";
  const int64_t hidden = g.get_int(A + "embedding_length"), inter = g.get_int(A + "expert_feed_forward_length");
  const int64_t experts = g.get_int(A + "expert_count"), first = g.get_int(A + "leading_dense_block_count");
  Value x = Value::object();
  x.set("format", Value::string("XIQ1"));
  x.set("hidden", Value::integer(hidden));
  x.set("inter", Value::integer(inter));
  x.set("experts", Value::integer(experts));
  x.set("topk", Value::integer(g.get_int(A + "expert_used_count")));
  x.set("first_layer", Value::integer(first));
  Value shards = Value::array();
  for (const auto &sh : g.shards()) {
    Value s = Value::object();
    s.set("file", Value::string(sh.path));
    s.set("size", Value::integer(static_cast<int64_t>(sh.file_bytes)));
    s.set("mtime", Value::integer(sh.mtime));
    shards.push(std::move(s));
  }
  x.set("shards", std::move(shards));
  Value layers = Value::array();
  for (int64_t l = first; l < kTrunkLayers; ++l) {
    const std::string P = "blk." + std::to_string(l) + ".ffn_";
    const GgufTensor &G = g.at(P + "gate_exps.weight"), &U = g.at(P + "up_exps.weight"), &D = g.at(P + "down_exps.weight");
    if (G.type != U.type) throw std::runtime_error(P + ": gate and up types differ");
    const std::vector<int64_t> gu_dims{hidden, inter, experts}, dn_dims{inter, hidden, experts};
    if (G.dims != gu_dims || U.dims != gu_dims || D.dims != dn_dims) throw std::runtime_error(P + "*_exps: unexpected dims");
    Value e = Value::object();
    e.set("m", Value::integer(l - first));
    e.set("layer", Value::integer(l));
    e.set("gu", Value::string(iq_name(G.type)));
    e.set("dn", Value::string(iq_name(D.type)));
    for (const auto &[key, t] : {std::pair<const char *, const GgufTensor *>{"gate", &G}, {"up", &U}, {"down", &D}}) {
      Value r = Value::object();
      r.set("file", Value::string(g.shards()[t->shard].path));
      r.set("offset", Value::integer(static_cast<int64_t>(t->offset)));
      r.set("bytes", Value::integer(static_cast<int64_t>(t->bytes)));
      e.set(key, std::move(r));
    }
    layers.push(std::move(e));
  }
  x.set("layers", std::move(layers));
  return json::dump(x) + "\n";
}

void source_lines(const GgufModel &g, const char *role, std::string &out) {
  char line[96];
  for (const auto &sh : g.shards()) {
    std::snprintf(line, sizeof line, " size %llu mtime %lld header_fnv1a64 %016llx\n", static_cast<unsigned long long>(sh.file_bytes),
                  static_cast<long long>(sh.mtime), static_cast<unsigned long long>(sh.header_hash));
    out += std::string(role) + " " + sh.path + line;
  }
}

}  // namespace

int cmd_gguf_pack(const Args &a) {
  const std::string src = a.str("gguf"), out = a.str("out"), dense_from = a.str("dense-from");
  if (src.empty() || out.empty()) throw std::runtime_error("--gguf DIR and --out DIR are required");
  const int threads = static_cast<int>(a.num("threads", 16));
  const uint64_t per_file = static_cast<uint64_t>(a.num("trunk-per-file-gib", 4)) << 30;
  if (threads < 1 || per_file == 0) throw std::runtime_error("--threads and --trunk-per-file-gib must be at least 1");
  const std::set<int> layers = parse_layers(a.str("layers"));
  const auto t0 = std::chrono::steady_clock::now();

  const GgufModel g = GgufModel::open(src);
  GgufModel dense_model;
  if (!dense_from.empty()) dense_model = GgufModel::open(dense_from);
  const GgufModel &dg = dense_from.empty() ? g : dense_model;

  std::vector<Planned> plan;
  uint64_t total = 0, read = 0;
  for (const GgufTensor &t : g.tensors()) {
    const int b = block_of(t.name);
    if (is_expert(t.name) || b >= kTrunkLayers || (b >= 0 && !layers.count(b))) continue;
    const GgufTensor *dt = dg.find(t.name);
    if (!dt) throw std::runtime_error("--dense-from has no tensor " + t.name);
    if (dt->dims != t.dims) throw std::runtime_error("--dense-from: " + t.name + " has other dims");
    Planned p{&dg, dt, keep_f32(*dt), 0};
    p.bytes = static_cast<uint64_t>(dt->numel()) * (p.f32 ? 4 : 2);
    total += p.bytes;
    read += dt->bytes;
    plan.push_back(p);
  }
  fs::path at = fs::absolute(out);  // the output folder, or its nearest parent that exists
  while (!fs::exists(at) && at.has_parent_path() && at != at.parent_path()) at = at.parent_path();
  const auto free_bytes = fs::space(at).available;
  std::printf("gguf-pack: %zu tensors, %.2f GB read, %.2f GB to write, %.1f GB free\n", plan.size(), static_cast<double>(read) / 1e9,
              static_cast<double>(total) / 1e9, static_cast<double>(free_bytes) / 1e9);
  const bool room = total + (50ull << 30) <= free_bytes;
  std::fflush(stdout);
  if (a.has("dry-run")) {
    if (!room) std::printf("gguf-pack: not enough free space: the pack must leave 50 GiB free\n");
    return 0;
  }
  if (!room) throw std::runtime_error("not enough free space: the pack must leave 50 GiB free");

  fs::create_directories(out + "/native");
  write_text(out + "/config.json", json::dump(make_config(g), json::Style::python) + "\n");
  write_text(out + "/tokenizer.json", make_tokenizer(g));
  write_text(out + "/chat_template.jinja", g.get_str("tokenizer.chat_template"));
  write_text(out + "/native/XIQ.json", make_xiq(g));
  write_trunk(out, plan, per_file, threads);

  std::string s = "blueshift-bake gguf-pack\n";
  s += "layers " + (a.str("layers").empty() ? std::string("0-44") : a.str("layers")) + "\n";
  source_lines(g, "experts", s);
  if (!dense_from.empty()) source_lines(dg, "dense", s);
  write_text(out + "/SOURCE.txt", s);
  std::printf("gguf-pack: %s done in %.1f s\n", out.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace xenithium::bake
