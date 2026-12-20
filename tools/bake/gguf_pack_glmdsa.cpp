// xenithium-bake gguf-pack-glmdsa: build a GLM-5.3 (glm_dsa) model folder from GGUF shards; routed experts stay in GGUF.
// Usage:
//   xenithium-bake gguf-pack-glmdsa --gguf DIR_OR_SHARD1.gguf --out OUT [--layers 0-3] [--dense-from DIR]
//                                   [--threads 16] [--trunk-per-file-gib 4] [--dry-run]
//
// Writes:
//   config.json           model_type "glm_dsa" and full MLA/DSA/MoE/RoPE/indexer hyperparameters
//   tokenizer.json        byte-level BPE (glm4 pre-tokenizer, ignore_merges = true)
//   chat_template.jinja   from tokenizer.chat_template (or sibling file if present)
//   trunk-NN.safetensors  active non-expert tensors of trunk blocks 0..77 + token_embd, output, output_norm
//                         (matrices BF16, 1-D norms/biases F32; block 78 MTP is skipped)
//   native/XIQ.json       manifest of routed experts for trunk MoE layers 3..77 (IQ1_M, IQ2_XXS, IQ3_XXS, IQ4_XS, ...)
//   SOURCE.txt            shard sizes, mtimes, and header hashes
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

#include "../../src/arch/glm_dsa/gguf.hpp"
#include "bake.hpp"
#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::bake {

namespace {

namespace fs = std::filesystem;
using glm_dsa::Planned;
using json::Value;
using model::GgmlType;
using model::GgufModel;
using model::GgufTensor;

std::set<int> parse_layers(const std::string &s, int trunk_layers) {
  std::set<int> out;
  if (s.empty()) {
    for (int l = 0; l < trunk_layers; ++l) out.insert(l);
    return out;
  }
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    const size_t dash = part.find('-');
    const int a = std::stoi(part.substr(0, dash)), b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
    if (a < 0 || b < a || b >= trunk_layers)
      throw std::invalid_argument("--layers: " + part + " is not in 0-" + std::to_string(trunk_layers - 1));
    for (int l = a; l <= b; ++l) out.insert(l);
    i = j + 1;
  }
  return out;
}

int block_of(const std::string &name) {
  if (name.rfind("blk.", 0) != 0) return -1;
  return std::stoi(name.substr(4, name.find('.', 4) - 4));
}

bool is_expert(const std::string &name) {
  return name.size() > 13 && name.compare(name.size() - 12, 12, "_exps.weight") == 0;
}

// 1-D norms and biases stay F32; 2-D/3-D weight matrices (including indexer.proj.weight [32][6144] so DenseStore can pack it as bf16) become BF16.
bool keep_f32(const GgufTensor &t) { return t.dims.size() == 1; }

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

}  // namespace

std::string glm_dsa::trunk_header(const std::vector<const Planned *> &file) {
  Value h = Value::object();
  Value meta = Value::object();
  meta.set("format", Value::string("pt"));
  meta.set("source", Value::string("gguf"));
  h.set("__metadata__", std::move(meta));
  uint64_t off = 0;
  for (const Planned *p : file) {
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
  return hs;
}

namespace {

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
    const std::string hs = glm_dsa::trunk_header(files[fi]);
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
      if (::fdatasync(fd) != 0) throw std::runtime_error("write failed: " + part);
      ::posix_fadvise(fd, static_cast<off_t>(pos), static_cast<off_t>(buf.size()), POSIX_FADV_DONTNEED);
      const int sfd = ::open(p->src->shards()[p->t->shard].path.c_str(), O_RDONLY | O_CLOEXEC);
      if (sfd >= 0) {
        ::posix_fadvise(sfd, static_cast<off_t>(p->t->offset), static_cast<off_t>(p->t->bytes), POSIX_FADV_DONTNEED);
        ::close(sfd);
      }
      pos += buf.size();
    }
    if (::fsync(fd) != 0 || ::close(fd) != 0) throw std::runtime_error("write failed: " + part);
    fs::rename(part, path);
    std::printf("gguf-pack-glmdsa: %s: %zu tensors, %.2f GB\n", name, files[fi].size(), static_cast<double>(pos) / 1e9);
    std::fflush(stdout);
  }
}

Value make_config(const GgufModel &g, int trunk_layers) {
  const std::string A = g.get_str("general.architecture") + ".";
  if (A != "glm-dsa.") throw std::runtime_error("general.architecture is " + A + " (expected glm-dsa)");
  const int64_t gating = g.get_int(A + "expert_gating_func", 2);
  if (gating != 2) throw std::runtime_error("expert_gating_func is " + std::to_string(gating) + " (expected 2 = sigmoid)");
  if (g.get_int(A + "expert_weights_norm", 0) != 1 || g.get_int(A + "expert_group_count", 1) != 1 ||
      g.get_int(A + "expert_group_used_count", 1) != 1)
    throw std::runtime_error("glm-dsa requires normalized expert weights and one expert group");
  if (g.get_int(A + "attention.head_count_kv") != 1 ||
      g.get_int(A + "attention.key_length") != g.get_int(A + "attention.kv_lora_rank") + g.get_int(A + "rope.dimension_count") ||
      g.get_int(A + "attention.value_length") != g.get_int(A + "attention.kv_lora_rank"))
    throw std::runtime_error("glm-dsa requires one latent KV head with RoPE in its key");
  const int64_t ctx_train = g.get_int(A + "context_length");
  Value c = Value::object();
  auto I = [&](const char *k, int64_t v) { c.set(k, Value::integer(v)); };
  auto F = [&](const char *k, double v) { c.set(k, float_value(v)); };
  c.set("model_type", Value::string("glm_dsa"));
  I("hidden_size", g.get_int(A + "embedding_length"));
  I("vocab_size", g.get(A + "vocab_size") ? g.get_int(A + "vocab_size")
                                          : static_cast<int64_t>(g.get_strs("tokenizer.ggml.tokens").size()));
  I("num_hidden_layers", trunk_layers);
  I("first_k_dense_replace", g.get_int(A + "leading_dense_block_count", 0));
  I("intermediate_size", g.get_int(A + "feed_forward_length"));
  I("n_routed_experts", g.get_int(A + "expert_count"));
  I("num_experts_per_tok", g.get_int(A + "expert_used_count"));
  I("moe_intermediate_size", g.get_int(A + "expert_feed_forward_length"));
  I("n_shared_experts", g.get_int(A + "expert_shared_count"));
  F("routed_scaling_factor", g.get_num(A + "expert_weights_scale"));
  F("router_norm_floor", 6.103515625e-5);  // llama.cpp build_moe_ffn sigmoid norm clamp
  F("rms_norm_eps", g.get_num(A + "attention.layer_norm_rms_epsilon"));
  F("layer_norm_eps", g.get_num(A + "attention.layer_norm_epsilon", 0));
  I("num_attention_heads", g.get_int(A + "attention.head_count"));
  I("q_lora_rank", g.get_int(A + "attention.q_lora_rank"));
  I("kv_lora_rank", g.get_int(A + "attention.kv_lora_rank"));
  I("qk_head_dim", g.get_int(A + "attention.key_length_mla"));
  I("v_head_dim", g.get_int(A + "attention.value_length_mla"));
  I("rope_dims", g.get_int(A + "rope.dimension_count"));
  F("rope_base", g.get_num(A + "rope.freq_base"));
  I("max_position_embeddings", ctx_train);
  I("index_n_heads", g.get_int(A + "attention.indexer.head_count"));
  I("index_head_dim", g.get_int(A + "attention.indexer.key_length"));
  I("index_topk", g.get_int(A + "attention.indexer.top_k"));

  // If omitted, Config uses the llama.cpp schedule for the training context.
  if (g.get(A + "attention.indexer.types")) {
    const auto &types = g.get_ints(A + "attention.indexer.types");
    if (static_cast<int>(types.size()) < trunk_layers) throw std::runtime_error("short attention.indexer.types array");
    Value idx_types = Value::array();
    for (int l = 0; l < trunk_layers; ++l) idx_types.push(Value::integer(types[static_cast<size_t>(l)]));
    c.set("indexer_types", std::move(idx_types));
  }

  I("bos_token_id", g.get_int("tokenizer.ggml.bos_token_id"));
  I("eos_token_id", g.get_int("tokenizer.ggml.eos_token_id"));
  if (g.get("tokenizer.ggml.eot_token_id")) I("eot_token_id", g.get_int("tokenizer.ggml.eot_token_id"));
  if (g.get("tokenizer.ggml.eom_token_id")) I("eom_token_id", g.get_int("tokenizer.ggml.eom_token_id"));
  return c;
}

}  // namespace

// Hugging Face tokenizer.json for GLM-4/GLM-5 byte-level BPE (matches gguf_pack.cpp).
std::string glm_dsa::make_tokenizer(const GgufModel &g) {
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
  json::write_string(
      R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)", s);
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

namespace {

std::string make_xiq(const GgufModel &g, int trunk_layers) {
  const std::string A = g.get_str("general.architecture") + ".";
  const int64_t hidden = g.get_int(A + "embedding_length"), inter = g.get_int(A + "expert_feed_forward_length");
  const int64_t experts = g.get_int(A + "expert_count"), first = g.get_int(A + "leading_dense_block_count", 0);
  Value x = Value::object();
  x.set("format", Value::string("XIQ1"));
  x.set("hidden", Value::integer(hidden));
  x.set("inter", Value::integer(inter));
  x.set("experts", Value::integer(experts));
  x.set("topk", Value::integer(g.get_int(A + "expert_used_count")));
  x.set("first_layer", Value::integer(first));
  std::set<uint32_t> used;
  Value layers = Value::array();
  for (int64_t l = first; l < trunk_layers; ++l) {
    const std::string P = "blk." + std::to_string(l) + ".ffn_";
    const GgufTensor &G = g.at(P + "gate_exps.weight"), &U = g.at(P + "up_exps.weight"), &D = g.at(P + "down_exps.weight");
    if (G.type != U.type) throw std::runtime_error(P + ": gate and up types differ");
    const std::vector<int64_t> gu_dims{hidden, inter, experts}, dn_dims{inter, hidden, experts};
    if (G.dims != gu_dims || U.dims != gu_dims || D.dims != dn_dims) throw std::runtime_error(P + "*_exps: unexpected dims");
    Value e = Value::object();
    e.set("m", Value::integer(l - first));
    e.set("layer", Value::integer(l));
    // The gate/up and down kernels support different type sets in moe_iq.cpp.
    const auto gu = G.type, dn = D.type;
    if (gu != GgmlType::iq1_m && gu != GgmlType::iq1_s && gu != GgmlType::iq2_xxs && gu != GgmlType::iq2_xs &&
        gu != GgmlType::iq2_s && gu != GgmlType::iq3_s && gu != GgmlType::iq4_xs && gu != GgmlType::q4_k)
      throw std::runtime_error(P + "gate_exps: no device kernel for " + model::ggml_type_name(gu));
    if (dn != GgmlType::iq1_m && dn != GgmlType::iq1_s && dn != GgmlType::iq2_xxs && dn != GgmlType::iq2_xs &&
        dn != GgmlType::iq3_xxs && dn != GgmlType::iq4_xs && dn != GgmlType::q4_k && dn != GgmlType::q6_k)
      throw std::runtime_error(P + "down_exps: no device kernel for " + model::ggml_type_name(dn));
    e.set("gu", Value::string(model::ggml_type_name(gu)));
    e.set("dn", Value::string(model::ggml_type_name(dn)));
    for (const auto &[key, t] : {std::pair<const char *, const GgufTensor *>{"gate", &G}, {"up", &U}, {"down", &D}}) {
      Value r = Value::object();
      r.set("file", Value::string(g.shards()[t->shard].path));
      r.set("offset", Value::integer(static_cast<int64_t>(t->offset)));
      r.set("bytes", Value::integer(static_cast<int64_t>(t->bytes)));
      e.set(key, std::move(r));
      used.insert(t->shard);
    }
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
  return json::dump(x) + "\n";
}

void source_lines(const GgufModel &g, const char *role, std::string &out) {
  char line[96];
  for (const auto &sh : g.shards()) {
    std::snprintf(line, sizeof line, " size %llu mtime %lld header_fnv1a64 %016llx\n",
                  static_cast<unsigned long long>(sh.file_bytes), static_cast<long long>(sh.mtime),
                  static_cast<unsigned long long>(sh.header_hash));
    out += std::string(role) + " " + sh.path + line;
  }
}

}  // namespace

glm_dsa::Plan glm_dsa::plan_gguf(const GgufModel &g, const GgufModel &dg, const std::string &selection) {
  const std::string A = g.get_str("general.architecture") + ".";
  if (A != "glm-dsa.") throw std::runtime_error("general.architecture is " + A + " (expected glm-dsa)");
  const int blocks = static_cast<int>(g.get_int(A + "block_count"));
  const int mtp = static_cast<int>(g.get_int(A + "nextn_predict_layers", 0));
  const int trunk_layers = blocks - mtp;
  if (mtp < 0 || trunk_layers < 1) throw std::runtime_error("invalid trunk layer count " + std::to_string(trunk_layers));
  const auto layers = parse_layers(selection, trunk_layers);
  Plan plan;
  plan.config = make_config(g, trunk_layers);
  const auto cfg = arch::glm_dsa::Config::from_text(plan.config);
  plan.xiq = make_xiq(g, trunk_layers);
  for (const GgufTensor &t : g.tensors()) {
    const int b = block_of(t.name);
    if (is_expert(t.name) || b >= trunk_layers || (b >= 0 && !layers.count(b))) continue;
    if (b >= 0 && !cfg.is_indexer_full(b) && t.name.find(".indexer.") != std::string::npos) continue;
    const GgufTensor *dt = dg.find(t.name);
    if (!dt) throw std::runtime_error("--dense-from has no tensor " + t.name);
    if (dt->dims != t.dims) throw std::runtime_error("--dense-from: " + t.name + " has different dims");
    const bool f32 = keep_f32(*dt);
    plan.trunk.push_back({&dg, dt, f32, static_cast<uint64_t>(dt->numel()) * (f32 ? 4 : 2)});
  }
  return plan;
}

int cmd_gguf_pack_glmdsa(const Args &a) {
  const std::string src = a.str("gguf"), out = a.str("out"), dense_from = a.str("dense-from");
  if (src.empty() || out.empty()) throw std::runtime_error("--gguf DIR_OR_SHARD1.gguf and --out DIR are required");
  const int threads = static_cast<int>(a.num("threads", 16));
  const uint64_t per_file = static_cast<uint64_t>(a.num("trunk-per-file-gib", 4)) << 30;
  if (threads < 1 || per_file == 0) throw std::runtime_error("--threads and --trunk-per-file-gib must be at least 1");
  const auto t0 = std::chrono::steady_clock::now();

  const GgufModel g = GgufModel::open(src);
  GgufModel dense_model;
  if (!dense_from.empty()) dense_model = GgufModel::open(dense_from);
  const GgufModel &dg = dense_from.empty() ? g : dense_model;

  const auto plan = glm_dsa::plan_gguf(g, dg, a.str("layers"));
  const int trunk_layers = static_cast<int>(model::ModelConfig::need_int(plan.config, "num_hidden_layers"));
  const int mtp = static_cast<int>(g.get_int("glm-dsa.nextn_predict_layers", 0));
  uint64_t total = 0, read = 0;
  for (const auto &p : plan.trunk) {
    total += p.bytes;
    read += p.t->bytes;
  }

  fs::path at = fs::absolute(out);
  while (!fs::exists(at) && at.has_parent_path() && at != at.parent_path()) at = at.parent_path();
  const auto free_bytes = fs::space(at).available;
  std::printf("gguf-pack-glmdsa: %d trunk layers (skip %d MTP), %zu tensors, %.2f GB read, %.2f GB to write, %.1f GB free\n",
              trunk_layers, mtp, plan.trunk.size(), static_cast<double>(read) / 1e9, static_cast<double>(total) / 1e9,
              static_cast<double>(free_bytes) / 1e9);
  const bool room = total + (50ull << 30) <= free_bytes;
  std::fflush(stdout);
  if (a.has("dry-run")) {
    if (!room) std::printf("gguf-pack-glmdsa: not enough free space: the pack must leave 50 GiB free\n");
    return 0;
  }
  if (!room) throw std::runtime_error("not enough free space: the pack must leave 50 GiB free");

  fs::create_directories(out + "/native");
  write_text(out + "/config.json", json::dump(plan.config, json::Style::python) + "\n");
  write_text(out + "/tokenizer.json", glm_dsa::make_tokenizer(g));
  const fs::path tmpl = fs::path(g.shards()[0].path).parent_path() / "chat_template.jinja";
  if (fs::exists(tmpl)) fs::copy_file(tmpl, out + "/chat_template.jinja", fs::copy_options::overwrite_existing);
  else write_text(out + "/chat_template.jinja", g.get_str("tokenizer.chat_template"));
  write_text(out + "/native/XIQ.json", plan.xiq);
  write_trunk(out, plan.trunk, per_file, threads);

  std::string s = "xenithium-bake gguf-pack-glmdsa\n";
  s += "layers " + (a.str("layers").empty() ? ("0-" + std::to_string(trunk_layers - 1)) : a.str("layers")) + "\n";
  source_lines(g, "experts", s);
  if (!dense_from.empty()) source_lines(dg, "dense", s);
  write_text(out + "/SOURCE.txt", s);
  std::printf("gguf-pack-glmdsa: %s done in %.1f s\n", out.c_str(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace xenithium::bake
