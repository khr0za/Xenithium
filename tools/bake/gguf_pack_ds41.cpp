// xenithium-bake gguf-pack-ds41: a DeepSeek-V4.1-Flash model folder from its GGUF files (the routed experts stay there).
// xenithium-bake gguf-pack-ds41 --gguf SHARD1.gguf --out OUT [--layers 0-2,14,20] [--threads 16] [--trunk-per-file-gib 4]
// From the GGUF files (arch deepseek41) that llama.cpp uses:
//   config.json, engram_token_map.bin (int32 x vocab), tokenizer.json (pre-tokenizer joyai-llm), chat_template.jinja
//   (the file beside the GGUF; else the GGUF's template), trunk-NN.safetensors (every non-expert tensor: matrices BF16,
//   vectors and engram_gate F32), native/XIQ.json (where the 120 routed expert tensors and the n-gram table are in the
//   shards: they are not copied), SOURCE.txt.
// --layers limits the trunk tensors to those blocks (a development pack). XIQ.json always lists all 40 layers.
// --dry-run prints the plan and stops. Not packed: exp_probs_b_vl (image tokens) and the n-gram table.
// The pages that the pack reads from the GGUF and the pages that it writes are dropped from the page cache after each
// tensor, so that the run leaves the page cache to the cold experts.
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

constexpr int kLayers = 40;
constexpr const char *kEngramTensor = "per_layer_token_embd.weight";

std::set<int> parse_layers(const std::string &s) {
  std::set<int> out;
  if (s.empty()) {
    for (int l = 0; l < kLayers; ++l) out.insert(l);
    return out;
  }
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    const size_t dash = part.find('-');
    const int a = std::stoi(part.substr(0, dash)), b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
    if (a < 0 || b < a || b >= kLayers) throw std::invalid_argument("--layers: " + part + " is not a range in 0-" + std::to_string(kLayers - 1));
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

// The GLM pack's rule (hc_*_fn is BF16, as glm53 loads it), plus engram_gate [4][5120]: one gate vector per stream.
bool keep_f32(const GgufTensor &t) {
  return t.dims.size() == 1 || t.name.find(".engram_gate.") != std::string::npos;
}

uint16_t bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The shortest decimal that reads back as the same float ("1e-06" for 1e-6f).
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
  const GgufTensor *t;
  bool f32;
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
  std::vector<int> src_fd;
  for (const auto &sh : g.shards()) src_fd.push_back(::open(sh.path.c_str(), O_RDONLY | O_CLOEXEC));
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
            convert_rows(g, *p->t, p->f32, r0, r1, buf.data() + static_cast<size_t>(r0) * out_row);
          } catch (const std::exception &e) {
            errors[static_cast<size_t>(w)] = e.what();
          }
        });
      }
      for (auto &th : pool) th.join();
      for (const auto &e : errors)
        if (!e.empty()) throw std::runtime_error(p->t->name + ": " + e);
      pwrite_all(fd, buf.data(), buf.size(), pos, part);
      // Neither the GGUF pages nor the written pages are needed again by this run.
      if (::fdatasync(fd) != 0) throw std::runtime_error("write failed: " + part);
      ::posix_fadvise(fd, static_cast<off_t>(pos), static_cast<off_t>(buf.size()), POSIX_FADV_DONTNEED);
      const int sfd = src_fd[p->t->shard];
      if (sfd >= 0) ::posix_fadvise(sfd, static_cast<off_t>(p->t->offset), static_cast<off_t>(p->t->bytes), POSIX_FADV_DONTNEED);
      pos += buf.size();
    }
    if (::fsync(fd) != 0 || ::close(fd) != 0) throw std::runtime_error("write failed: " + part);
    fs::rename(part, path);
    std::printf("gguf-pack-ds41: %s: %zu tensors, %.2f GB\n", name, files[fi].size(), static_cast<double>(pos) / 1e9);
    std::fflush(stdout);
  }
  for (const int fd : src_fd)
    if (fd >= 0) ::close(fd);
}

// Rows of the n-gram table for each Engram layer: the sum of the head sizes of that layer's (ngram - 1) x heads heads.
std::vector<int64_t> engram_rows(const GgufModel &g) {
  const std::string A = "deepseek41.";
  const auto &sizes = g.get_ints(A + "ple.head_vocab_sizes");
  const int64_t per_layer = (g.get_int(A + "ple.ngram_size") - 1) * g.get_int(A + "ple.heads_per_ngram");
  const size_t layers = g.get_ints(A + "ple.layers").size();
  if (static_cast<size_t>(per_layer) * layers != sizes.size()) throw std::runtime_error("ple.head_vocab_sizes: unexpected length");
  std::vector<int64_t> rows(layers, 0);
  for (size_t i = 0; i < sizes.size(); ++i) rows[i / static_cast<size_t>(per_layer)] += sizes[i];
  return rows;
}

Value make_config(const GgufModel &g) {
  const std::string A = g.get_str("general.architecture") + ".";
  if (A != "deepseek41.") throw std::runtime_error("general.architecture is " + A + " (expected deepseek41)");
  if (g.get_int(A + "block_count") != kLayers) throw std::runtime_error("block_count is not 40");
  if (g.get_int(A + "expert_gating_func") != 4) throw std::runtime_error("expert_gating_func is not 4 (sqrt softplus)");
  Value c = Value::object();
  auto I = [&](const char *k, int64_t v) { c.set(k, Value::integer(v)); };
  auto F = [&](const char *k, double v) { c.set(k, float_value(v)); };
  auto L = [&](const char *k, const std::vector<int64_t> &v) { c.set(k, int_array(v)); };
  c.set("model_type", Value::string("deepseek41"));
  I("hidden_size", g.get_int(A + "embedding_length"));
  I("vocab_size", static_cast<int64_t>(g.get_strs("tokenizer.ggml.tokens").size()));
  I("num_hidden_layers", kLayers);
  I("n_routed_experts", g.get_int(A + "expert_count"));
  I("num_experts_per_tok", g.get_int(A + "expert_used_count"));
  I("moe_intermediate_size", g.get_int(A + "expert_feed_forward_length"));
  I("n_shared_experts", g.get_int(A + "expert_shared_count"));
  F("routed_scaling_factor", g.get_num(A + "expert_weights_scale"));
  F("router_norm_floor", 1e-20);  // not in the GGUF: llama.cpp's constant for this router
  c.set("router_score", Value::string("sqrt_softplus"));
  F("swiglu_clamp", g.get_nums(A + "swiglu_clamp_exp").at(0));
  F("rms_norm_eps", g.get_num(A + "attention.layer_norm_rms_epsilon"));
  I("hc_mult", g.get_int(A + "hyper_connection.count"));
  I("hc_sinkhorn_iters", g.get_int(A + "hyper_connection.sinkhorn_iterations"));
  F("hc_eps", g.get_num(A + "hyper_connection.epsilon"));
  c.set("hc_lag_pre", Value::boolean(true));  // not in the GGUF: the collapse weights lag by one sublayer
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
  // The GGUF has 43 entries: layers 40-42 are the drafter of the original release, not in these files.
  const auto &ratios = g.get_ints(A + "attention.compress_ratios");
  if (ratios.size() < static_cast<size_t>(kLayers)) throw std::runtime_error("compress_ratios has under 40 entries");
  L("compress_ratios", std::vector<int64_t>(ratios.begin(), ratios.begin() + kLayers));
  L("kv_source_layers", g.get_ints(A + "attention.kv_source_layers"));
  L("index_source_layers", g.get_ints(A + "attention.indexer.source_layers"));
  I("index_n_heads", g.get_int(A + "attention.indexer.head_count"));
  I("index_head_dim", g.get_int(A + "attention.indexer.key_length"));
  I("index_topk", g.get_int(A + "attention.indexer.top_k"));
  I("cand_source_layer", g.get_int(A + "attention.indexer.candidate_source_layer"));
  I("cand_top_blocks", g.get_int(A + "attention.indexer.candidate_top_k_blocks"));
  I("cand_block_size", g.get_int(A + "attention.indexer.candidate_block_size"));
  L("engram_layers", g.get_ints(A + "ple.layers"));
  I("engram_ngram", g.get_int(A + "ple.ngram_size"));
  I("engram_heads", g.get_int(A + "ple.heads_per_ngram"));
  I("engram_dim", g.get_int(A + "embedding_length_per_layer_input"));
  I("engram_pad_id", g.get_int(A + "engram.pad_token_id"));
  L("engram_multipliers", g.get_ints(A + "ple.layer_multipliers"));
  L("engram_head_offsets", g.get_ints(A + "ple.head_offsets"));
  L("engram_head_sizes", g.get_ints(A + "ple.head_vocab_sizes"));
  L("engram_rows", engram_rows(g));
  c.set("engram_token_map", Value::string("engram_token_map.bin"));
  I("bos_token_id", g.get_int("tokenizer.ggml.bos_token_id"));
  I("eos_token_id", g.get_int("tokenizer.ggml.eos_token_id"));
  return c;
}

std::vector<int32_t> engram_token_map(const GgufModel &g) {
  const auto &m = g.get_ints("deepseek41.engram.token_map");
  if (m.size() != g.get_strs("tokenizer.ggml.tokens").size()) throw std::runtime_error("engram.token_map length is not the vocabulary size");
  return std::vector<int32_t>(m.begin(), m.end());
}

// tokenizer.json (Hugging Face form of the DeepSeek-V3 file) from the GGUF vocabulary: byte-level BPE, the 3 splits of
// llama.cpp's LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM (Isolated), no ignore_merges. Token types 3 (control) and 4 (user defined)
// are added tokens (special = true for control) and are not in the BPE vocab.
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

const char *iq_name(GgmlType t) {
  switch (t) {
    case GgmlType::iq2_xxs: return "iq2_xxs";
    case GgmlType::iq2_xs: return "iq2_xs";
    case GgmlType::iq2_s: return "iq2_s";
    case GgmlType::iq1_m: return "iq1_m";
    case GgmlType::iq1_s: return "iq1_s";
    case GgmlType::iq3_xxs: return "iq3_xxs";
    case GgmlType::iq3_s: return "iq3_s";
    case GgmlType::iq4_xs: return "iq4_xs";
    case GgmlType::q3_k: return "q3_k";    // UD-IQ3_XXS / UD-IQ3_S: sensitive MoE layers
    case GgmlType::q4_k: return "q4_k";    // Q4_K_M: gate, up and half of the down tensors
    case GgmlType::q6_k: return "q6_k";    // Q4_K_M: the other down tensors
    case GgmlType::mxfp4: return "mxfp4";  // UD-IQ3_* / UD-Q4_K_XL: 4-bit MXFP4 experts
    default: break;
  }
  throw std::runtime_error(std::string("routed experts of type ") + model::ggml_type_name(t) + " are not an XIQ type of this pack");
}

Value file_range(const GgufModel &g, const GgufTensor &t) {
  Value r = Value::object();
  r.set("file", Value::string(g.shards()[t.shard].path));
  r.set("offset", Value::integer(static_cast<int64_t>(t.offset)));
  r.set("bytes", Value::integer(static_cast<int64_t>(t.bytes)));
  return r;
}

// native/XIQ.json: the 40 MoE layers' expert tensors (m = layer), the shards that hold them, and the n-gram table.
std::string make_xiq(const GgufModel &g) {
  const std::string A = "deepseek41.";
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
    if (G.type != U.type) throw std::runtime_error(P + ": gate and up types differ");
    const std::vector<int64_t> gu_dims{hidden, inter, experts}, dn_dims{inter, hidden, experts};
    if (G.dims != gu_dims || U.dims != gu_dims || D.dims != dn_dims) throw std::runtime_error(P + "*_exps: unexpected dims");
    Value e = Value::object();
    e.set("m", Value::integer(l));
    e.set("layer", Value::integer(l));
    e.set("gu", Value::string(iq_name(G.type)));
    e.set("dn", Value::string(iq_name(D.type)));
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

  const GgufTensor &T = g.at(kEngramTensor);
  const std::vector<int64_t> rows = engram_rows(g);
  int64_t total = 0;
  for (const int64_t r : rows) total += r;
  if (T.rows() != total) throw std::runtime_error(std::string(kEngramTensor) + ": rows differ from the sum of ple.head_vocab_sizes");
  const auto &sh = g.shards()[T.shard];
  Value eg = Value::object();
  eg.set("file", Value::string(sh.path));
  eg.set("size", Value::integer(static_cast<int64_t>(sh.file_bytes)));
  eg.set("mtime", Value::integer(sh.mtime));
  eg.set("offset", Value::integer(static_cast<int64_t>(T.offset)));
  eg.set("type", Value::string(model::ggml_type_name(T.type)));
  eg.set("dim", Value::integer(T.row_elems()));
  eg.set("rows", int_array(rows));
  eg.set("row_bytes", Value::integer(static_cast<int64_t>(T.row_bytes())));
  x.set("engram", std::move(eg));
  return json::dump(x) + "\n";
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

int cmd_gguf_pack_ds41(const Args &a) {
  const std::string src = a.str("gguf"), out = a.str("out");
  if (src.empty() || out.empty()) throw std::runtime_error("--gguf SHARD1.gguf and --out DIR are required");
  const int threads = static_cast<int>(a.num("threads", 16));
  const uint64_t per_file = static_cast<uint64_t>(a.num("trunk-per-file-gib", 4)) << 30;
  if (threads < 1 || per_file == 0) throw std::runtime_error("--threads and --trunk-per-file-gib must be at least 1");
  const std::set<int> layers = parse_layers(a.str("layers"));
  const auto t0 = std::chrono::steady_clock::now();

  const GgufModel g = GgufModel::open(src);
  const Value config = make_config(g);

  std::vector<Planned> plan;
  uint64_t total = 0, read = 0;
  for (const GgufTensor &t : g.tensors()) {
    const int b = block_of(t.name);
    if (is_expert(t.name) || t.name == kEngramTensor || t.name.find(".exp_probs_b_vl.") != std::string::npos) continue;
    if (b >= kLayers) throw std::runtime_error("unexpected block tensor " + t.name);
    if (b >= 0 && !layers.count(b)) continue;
    Planned p{&t, keep_f32(t), 0};
    p.bytes = static_cast<uint64_t>(t.numel()) * (p.f32 ? 4 : 2);
    total += p.bytes;
    read += t.bytes;
    plan.push_back(p);
  }
  fs::path at = fs::absolute(out);  // the output folder, or its nearest parent that exists
  while (!fs::exists(at) && at.has_parent_path() && at != at.parent_path()) at = at.parent_path();
  const auto free_bytes = fs::space(at).available;
  std::printf("gguf-pack-ds41: %zu tensors, %.2f GB read, %.2f GB to write, %.1f GB free\n", plan.size(), static_cast<double>(read) / 1e9,
              static_cast<double>(total) / 1e9, static_cast<double>(free_bytes) / 1e9);
  const bool room = total + (50ull << 30) <= free_bytes;
  std::fflush(stdout);
  if (a.has("dry-run")) {
    if (!room) std::printf("gguf-pack-ds41: not enough free space: the pack must leave 50 GiB free\n");
    return 0;
  }
  if (!room) throw std::runtime_error("not enough free space: the pack must leave 50 GiB free");
  fs::create_directories(out);

  fs::create_directories(out + "/native");
  write_text(out + "/config.json", json::dump(config, json::Style::python) + "\n");
  const std::vector<int32_t> map = engram_token_map(g);
  write_bytes(out + "/engram_token_map.bin", map.data(), map.size() * sizeof(int32_t));
  write_text(out + "/tokenizer.json", make_tokenizer(g));
  const fs::path tmpl = fs::path(g.shards()[0].path).parent_path() / "chat_template.jinja";
  if (fs::exists(tmpl)) fs::copy_file(tmpl, out + "/chat_template.jinja", fs::copy_options::overwrite_existing);
  else write_text(out + "/chat_template.jinja", g.get_str("tokenizer.chat_template"));
  write_text(out + "/native/XIQ.json", make_xiq(g));
  write_trunk(g, out, plan, per_file, threads);

  std::string s = "xenithium-bake gguf-pack-ds41\n";
  s += "layers " + (a.str("layers").empty() ? std::string("0-39") : a.str("layers")) + "\n";
  s += std::string("chat_template ") + (fs::exists(tmpl) ? tmpl.string() : "tokenizer.chat_template of the GGUF") + "\n";
  source_lines(g, s);
  write_text(out + "/SOURCE.txt", s);
  std::printf("gguf-pack-ds41: %s done in %.1f s\n", out.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace xenithium::bake
