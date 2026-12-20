// DeepSeek-V4.1-Flash arch module test (host only): config.json parsing and its checks; the tensor
// roles of every real GGUF name (tests/data/deepseek41/tensors.tsv); validate, the dense plan and the budget on a
// synthetic model folder made from that list as the pack writes it (shape = the GGUF dims reversed, matrices BF16,
// vectors and small tables F32; XIQ.json with the expert types of each layer from the list). The synthetic shard is
// one sparse file: a real header, no tensor data written.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "../src/arch/deepseek41/moe_layout.hpp"
#include "../src/arch/deepseek41/prefill_schedule.hpp"
#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/kernels/pack.hpp"
#include "../src/kernels/moe/moe_iq_dec.hpp"
#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/arch/deepseek41/warm_hold.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace d = xenithium::arch::deepseek41;
namespace json = xenithium::json;
using m::Component;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
bool throws(const std::function<void()> &f, std::string *msg = nullptr) {
  try {
    f();
  } catch (const std::exception &e) {
    if (msg) *msg = e.what();
    return true;
  }
  return false;
}

const fs::path kData = fs::path(XENITHIUM_SOURCE_DIR) / "tests/data/deepseek41";

fs::path scratch(const std::string &tag) {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ("xen-test-deepseek41-" + tag + "-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void write_file(const fs::path &p, const std::string &text) { std::ofstream(p, std::ios::binary) << text; }

// ---- the real tensor list: name, GGUF type, GGUF dims (ne0 first) ----
struct Row {
  std::string name, type;
  std::vector<int64_t> dims;
};
std::vector<Row> read_tsv() {
  std::ifstream in(kData / "tensors.tsv");
  std::vector<Row> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line);
    Row r;
    std::string dims;
    std::getline(ls, r.name, '\t');
    std::getline(ls, r.type, '\t');
    std::getline(ls, dims, '\t');
    std::istringstream ds(dims);
    for (std::string x; std::getline(ds, x, 'x');) r.dims.push_back(std::stoll(x));
    out.push_back(std::move(r));
  }
  return out;
}
int block_of(const std::string &name) { return name.rfind("blk.", 0) == 0 ? std::stoi(name.substr(4)) : -1; }
std::string rest_of(const std::string &name) { return block_of(name) < 0 ? name : name.substr(name.find('.', 4) + 1); }
bool is_expert(const std::string &name) { return name.find("_exps.") != std::string::npos; }
bool ends_with(const std::string &s, const std::string &e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }
bool is_vl(const std::string &name) { return ends_with(name, "exp_probs_b_vl.bias"); }
bool is_table(const std::string &name) { return name == "per_layer_token_embd.weight"; }
// Vectors and small tables stay F32 (norm weights, biases, sinks, hc_*_base, hc_*_scale, engram_gate); every other
// tensor is a BF16 matrix.
bool small_table(const std::string &rest) {
  for (const char *e : {"norm.weight", ".bias", "_base.weight", "_scale.weight", "attn_sinks.weight", "engram_gate.weight"})
    if (ends_with(rest, e)) return true;
  return false;
}

std::string lower(std::string s) {
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

// native/XIQ.json as the pack writes it: the MoE shape, each layer's types from the GGUF list, the table entry.
std::string make_xiq(const std::function<void(json::Value &)> &edit = nullptr) {
  json::Value x = json::Value::object();
  x.set("format", json::Value::string("XIQ1"));
  x.set("hidden", json::Value::integer(5120));
  x.set("inter", json::Value::integer(2304));
  x.set("experts", json::Value::integer(384));
  x.set("topk", json::Value::integer(6));
  x.set("first_layer", json::Value::integer(0));
  std::map<int, std::pair<std::string, std::string>> types;
  for (const auto &r : read_tsv()) {
    if (ends_with(r.name, "ffn_gate_exps.weight")) types[block_of(r.name)].first = lower(r.type);
    if (ends_with(r.name, "ffn_down_exps.weight")) types[block_of(r.name)].second = lower(r.type);
  }
  json::Value layers = json::Value::array();
  for (const auto &[l, t] : types) {
    json::Value e = json::Value::object();
    e.set("m", json::Value::integer(l));
    e.set("layer", json::Value::integer(l));
    e.set("gu", json::Value::string(t.first));
    e.set("dn", json::Value::string(t.second));
    layers.push(std::move(e));
  }
  x.set("layers", std::move(layers));
  json::Value e = json::Value::object();
  e.set("file", json::Value::string("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"));
  e.set("offset", json::Value::integer(4096));
  json::Value rows = json::Value::array();
  rows.push(json::Value::integer(384006168));
  rows.push(json::Value::integer(384016682));
  e.set("rows", std::move(rows));
  e.set("row_bytes", json::Value::integer(144));
  x.set("engram", std::move(e));
  if (edit) edit(x);
  return json::dump(x);
}

// ---------------------------------------------------------------- config
void parse_ok() {
  const auto mc = m::ModelConfig::load(kData.string());
  const d::Config c = d::Config::parse(mc);
  expect(c.hidden == 5120 && c.vocab == 129280 && c.layers == 40 && c.rms_eps == 1e-20, "config: 40 layers x 5120, vocab 129,280, rms eps 1e-20");
  expect(c.moe_slot(0) == 0 && c.moe_slot(39) == 39 && c.moe_slot(40) == -1 && c.moe_layers() == 40 && c.dense_layers == 0,
         "config: every layer is MoE, moe_slot = layer");
  expect(c.experts == 384 && c.topk == 6 && c.moe_inter == 2304 && c.shared_inter() == 2304 && c.route_scale == 1.5 && c.route_floor == 1e-20 &&
             c.act_clamp == 10,
         "config: 384 experts top-6, inner 2,304, shared 2,304; scale 1.5, floor 1e-20, clamp 10");
  expect(c.q_width() == 32768 && c.o_width() == 8192 && c.hc_width() == 20480 && c.hc_mixes() == 24, "config: widths 32,768 / 8,192 / 20,480, 24 mixes");
  expect(c.is_kv_source(2) && c.is_kv_source(20) && !c.is_kv_source(3) && c.is_index_source(36) && !c.is_index_source(37) && c.cand_src == 20 &&
             c.is_engram(1) && c.is_engram(14) && !c.is_engram(0),
         "config: kv sources 2, 8, 14, 20; index sources to 36; candidates at 20; table at 1 and 14");
  expect(c.bos == 0 && c.eos == 1 && c.engram_token_map == "engram_token_map.bin", "config: bos 0, eos 1, token map file");
  const d::MoeDims md = c.moe_dims();
  expect(md.hidden == 5120 && md.inter == 2304 && md.experts == 384 && md.topk == 6 && md.shared_inter == 2304 && md.route_scale == 1.5f &&
             md.route_floor == 1e-20f && md.act_clamp == 10.0f && md.route_bias && !md.shared_gate,
         "config: MoeDims");
  const d::MhcDims hd = c.mhc_dims();
  expect(hd.hidden == 5120 && hd.streams == 4 && hd.sinkhorn == 20 && hd.eps == 1e-6f && hd.norm_eps == 1e-20f && hd.lag_pre, "config: MhcDims");
  const auto &E = c.engram;
  expect(E.rows_per_token() == 48 && E.width() == 6144 && E.rows_of_layer(0) == 384006168 && E.rows_of_layer(1) == 384016682 && E.pad_id == 2 &&
             E.multipliers.size() == 8,
         "config: n-gram table: 48 rows per token, 6,144 values per layer, 384,006,168 + 384,016,682 rows");
  // the CSA roles, against the GGUF arrays (llama.cpp dsv41_kv_src / dsv41_topk_src)
  const auto s = c.csa_shape();
  bool roles = s.layers.size() == 40;
  for (int l = 0; roles && l < 40; ++l) {
    const auto &L = s.layers[static_cast<size_t>(l)];
    const int ratio = l < 2 ? 0 : l < 20 ? 2 : 1;
    const int kv = l < 2 ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20;
    const int top = l < 2 ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : l < 24 ? 20 : l / 4 * 4;
    roles = L.ratio == ratio && L.kv_src == kv && L.topk_src == top;
  }
  expect(roles && s.hidden == 5120 && s.heads == 64 && s.q_rank == 1280 && s.groups == 8 && s.o_rank == 1024 && s.top_k == 512 && s.cand_src == 20 &&
             s.cand_blocks == 2048 && s.cand_block == 8 && s.eps == 1e-20f,
         "config: CsaShape and the 40 layer roles (ratio, kv source, index source)");
  expect(s.rope_plain.base == 10000.f && s.rope_plain.ext_factor == 0.f && s.rope_comp.base == 160000.f && s.rope_comp.freq_scale == 1.f / 16 &&
             s.rope_comp.ext_factor == 1.f && s.rope_comp.n_ctx_orig == 65536 && s.rope_comp.beta_fast == 32.f && s.rope_comp.beta_slow == 1.f,
         "config: rope plain base 10000; compressed layers base 160000 with YaRN x16, 65,536, beta 32 / 1");
  const auto arch = m::open_arch(mc);
  expect(arch->id() == "deepseek41" && arch->describe().find("48 rows of 256") != std::string::npos, "registry: model_type deepseek41 opens arch deepseek41");
}

// Each broken key throws, and the message names the key.
void parse_broken() {
  json::Value base;
  std::ifstream in(kData / "config.json");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  expect(json::parse(text, base), "config fixture parses");
  const fs::path dir = scratch("cfg");
  struct Case {
    std::string key;
    std::function<void(json::Value &)> edit;
  };
  auto set = [](const char *k, json::Value v) { return [k, v](json::Value &r) { r.set(k, v); }; };
  auto erase = [](const char *k) { return [k](json::Value &r) { r.erase(k); }; };
  auto arr_at = [](const char *k, size_t i, int64_t v) { return [k, i, v](json::Value &r) { r.get(k)->arr[i] = json::Value::integer(v); }; };
  const std::vector<Case> cases = {
      {"q_lora_rank", erase("q_lora_rank")},
      {"engram_head_sizes", erase("engram_head_sizes")},
      {"hc_lag_pre", set("hc_lag_pre", json::Value::boolean(false))},
      {"num_hidden_layers", set("num_hidden_layers", json::Value::integer(43))},
      {"moe_intermediate_size", set("moe_intermediate_size", json::Value::integer(2200))},
      {"hidden_size", set("hidden_size", json::Value::integer(5000))},
      {"n_routed_experts", set("n_routed_experts", json::Value::integer(2048))},
      {"num_experts_per_tok", set("num_experts_per_tok", json::Value::integer(17))},
      {"n_shared_experts", set("n_shared_experts", json::Value::integer(2))},
      {"router_score", set("router_score", json::Value::string("sigmoid"))},
      {"router_norm_floor", set("router_norm_floor", json::Value::real(0))},
      {"hc_mult", set("hc_mult", json::Value::integer(2))},
      {"num_attention_heads", set("num_attention_heads", json::Value::integer(56))},
      {"head_dim", set("head_dim", json::Value::integer(256))},
      {"o_groups", set("o_groups", json::Value::integer(4))},
      {"compress_ratios", [](json::Value &r) { r.get("compress_ratios")->arr.push_back(json::Value::integer(0)); }},
      {"compress_ratios", arr_at("compress_ratios", 2, 0)},  // a kv source with ratio 0
      {"kv_source_layers", arr_at("kv_source_layers", 3, 40)},
      {"cand_source_layer", set("cand_source_layer", json::Value::integer(21))},
      {"index_head_dim", set("index_head_dim", json::Value::integer(64))},
      {"engram_layers", arr_at("engram_layers", 0, 0)},
      {"engram_multipliers", [](json::Value &r) { r.get("engram_multipliers")->arr.pop_back(); }},
      {"engram_head_offsets", arr_at("engram_head_offsets", 5, 7)},
      {"engram_dim", set("engram_dim", json::Value::integer(250))},
      {"eos_token_id", set("eos_token_id", json::Value::integer(200000))},
      {"model_type", set("model_type", json::Value::string("deepseek4"))},
  };
  for (const auto &cs : cases) {
    json::Value v = base;
    cs.edit(v);
    write_file(dir / "config.json", json::dump(v));
    std::string msg;
    const bool t = throws([&] { d::Config::parse(m::ModelConfig::load(dir.string())); }, &msg);
    expect(t && msg.find(cs.key) != std::string::npos, "config: broken " + cs.key + " throws (" + msg + ")");
  }
  fs::remove_all(dir);
}

// ---------------------------------------------------------------- tensor roles
void classify_real() {
  const auto rows = read_tsv();
  const auto arch = m::open_arch(m::ModelConfig::load(kData.string()));
  expect(rows.size() == 1043, "tensor list: 1,043 GGUF tensors (" + std::to_string(rows.size()) + ")");
  std::map<Component, int> count;
  int wrong = 0;
  std::string first_bad;
  for (const auto &r : rows) {
    const auto role = arch->classify(r.name);
    ++count[role.comp];
    const int b = block_of(r.name);
    const bool ok = role.comp != Component::other && role.layer == b && role.expert == -1 && is_expert(r.name) == (role.comp == Component::routed_experts);
    if (!ok && ++wrong == 1) first_bad = r.name + " -> " + std::string(m::component_name(role.comp)) + " layer " + std::to_string(role.layer);
  }
  expect(wrong == 0, "classify: every real name has a class and its block's layer; experts routed_experts (" + first_bad + ")");
  expect(count[Component::other] == 0 && count[Component::routed_experts] == 120 && count[Component::attention] == 355 &&
             count[Component::hyper_connection] == 240 && count[Component::norm] == 81 && count[Component::router] == 120 &&
             count[Component::shared_expert] == 120 && count[Component::ple] == 4 && count[Component::ple_table] == 1 &&
             count[Component::embedding] == 1 && count[Component::lm_head] == 1,
         "classify: 120 experts, 355 attention, 240 mHC, 81 norms, 120 router (with the image biases), 120 shared expert, 4 n-gram add, 1 table");
  struct S {
    const char *name;
    Component comp;
    int layer;
  };
  for (const S &s : {S{"blk.0.attn_kv.weight", Component::attention, 0}, S{"blk.39.attn_sinks.weight", Component::attention, 39},
                     S{"blk.2.attn_compressor_gate.weight", Component::attention, 2}, S{"blk.20.attn_compressor_kv.weight", Component::attention, 20},
                     S{"blk.36.indexer.proj.weight", Component::attention, 36}, S{"blk.14.engram_kv.weight", Component::ple, 14},
                     S{"blk.39.ffn_down_exps.weight", Component::routed_experts, 39}, S{"blk.5.exp_probs_b_vl.bias", Component::router, 5},
                     S{"per_layer_token_embd.weight", Component::ple_table, -1}, S{"output.weight", Component::lm_head, -1},
                     // not in this model: a compressor gate at a ratio-1 source, a compressor at a reader layer, an indexer
                     // q at a layer that is not an index source, the table add at layer 2, a block past the trunk
                     S{"blk.20.attn_compressor_gate.weight", Component::other, 20}, S{"blk.3.attn_compressor_kv.weight", Component::other, 3},
                     S{"blk.25.indexer.attn_q_b.weight", Component::other, 25}, S{"blk.24.indexer.attn_k.weight", Component::other, 24},
                     S{"blk.2.engram_kv.weight", Component::other, 2}, S{"blk.40.attn_kv.weight", Component::other, -1},
                     S{"blk.1.indexer.k_norm.bias", Component::other, 1}}) {
    const auto role = arch->classify(s.name);
    expect(role.comp == s.comp && role.layer == s.layer,
           std::string("classify: ") + s.name + " -> " + std::string(m::component_name(role.comp)) + " " + std::to_string(role.layer));
  }
}

// ---------------------------------------------------------------- synthetic model folder
struct Pack {
  fs::path dir;
  size_t tensors = 0;
  uint64_t bytes = 0;
};
struct PackOpts {
  std::function<bool(const Row &)> keep;
  std::function<std::string(const Row &, const std::string &)> dtype_of;
  std::string xiq = make_xiq();  // empty: no XIQ.json
  bool token_map = true;
  bool vl = false;  // the image-token router biases in the trunk
};
Pack make_pack(const std::string &tag, const PackOpts &o = {}) {
  Pack p;
  p.dir = scratch(tag);
  fs::copy_file(kData / "config.json", p.dir / "config.json");
  if (!o.xiq.empty()) {
    fs::create_directories(p.dir / "native");
    write_file(p.dir / d::kXiqManifest, o.xiq);
  }
  if (o.token_map) {
    write_file(p.dir / "engram_token_map.bin", "");
    fs::resize_file(p.dir / "engram_token_map.bin", 129280 * 4);
  }
  std::string hdr = "{";
  uint64_t off = 0;
  for (const auto &r : read_tsv()) {
    if (is_expert(r.name) || is_table(r.name) || (is_vl(r.name) && !o.vl)) continue;
    if (o.keep && !o.keep(r)) continue;
    std::string dt = small_table(rest_of(r.name)) ? "F32" : "BF16";
    if (o.dtype_of) dt = o.dtype_of(r, dt);
    uint64_t n = 1;
    std::string shape;
    for (size_t i = r.dims.size(); i-- > 0;) {  // reversed: [out][in]
      n *= static_cast<uint64_t>(r.dims[i]);
      shape += (shape.empty() ? "" : ",") + std::to_string(r.dims[i]);
    }
    const uint64_t b = n * (dt == "F32" ? 4 : 2);
    hdr += std::string(p.tensors ? "," : "") + "\"" + r.name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
           std::to_string(off) + "," + std::to_string(off + b) + "]}";
    off += b;
    ++p.tensors;
  }
  hdr += "}";
  const fs::path shard = p.dir / "trunk-00.safetensors";
  {
    std::ofstream out(shard, std::ios::binary);
    const uint64_t n = hdr.size();
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>((n >> (8 * i)) & 0xff));
    out << hdr;
  }
  fs::resize_file(shard, 8 + hdr.size() + off);  // the data: a hole, never written or read
  p.bytes = off;
  return p;
}

// The expert bytes per card of the IQ2_XXS build from the section sizes of the IQ card-blob layout (gate = up
// section, down section): independent of the module's layout code. 4 cards: half the gate / up rows, 3 down super-blocks of a row for 5.
double expert_bytes_per_card(int cards = 2) {
  const std::map<std::string, std::pair<double, double>> sec = {
      {"iq1_m", {1290240, 1433600}}, {"iq2_xxs", {1520640, 1689600}}, {"iq2_xs", {1704960, 1894400}}};
  json::Value x;
  json::parse(make_xiq(), x);
  double total = 0;
  // a card blob = gate | up | down sections, each at a 64 B border (all three are multiples of 64), stride at a 4 KiB border
  for (const auto &e : x.get("layers")->arr)
    total += 384 * std::ceil((2 * sec.at(e.get("gu")->str).first * 2 / cards + sec.at(e.get("dn")->str).second * (cards == 4 ? 3 : 5) / 5) / 4096) * 4096;
  return total;
}

void synthetic_checkpoint() {
  unsetenv("XEN_DS41_MOE_LAYOUT");
  const Pack pk = make_pack("ck");
  const auto ck = m::Checkpoint::open(pk.dir.string());
  const auto arch = m::open_arch(m::ModelConfig::load(pk.dir.string()));
  expect(ck.size() == 882, "synthetic pack: 882 non-expert tensors of blocks 0-39 + 3 globals (" + std::to_string(ck.size()) + ", " +
                               std::to_string(pk.bytes >> 20) + " MiB of holes)");
  std::vector<std::string> warnings;
  {  // a truncated trunk: layers 0-2 plus both table layers' weights, nothing of layers 3+
    const d::Config full = d::Config::parse(m::ModelConfig::load(pk.dir.string())), c3 = full.truncated(3);
    const auto plan = d::dense_plan(c3, ck, m::DeployParams{});
    int past = 0, eng = 0;
    for (const auto &sp : plan) {
      if (sp.name.find("engram_") != std::string::npos) ++eng;
      else if (sp.layer >= 3) ++past;
    }
    expect(c3.layers == 3 && c3.ratios.size() == 3 && c3.engram.layers == full.engram.layers && past == 0 && eng == 4 &&
               std::all_of(c3.kv_sources.begin(), c3.kv_sources.end(), [](int l) { return l < 3; }),
           "truncated(3): 3 layers, sources cut, both table layers kept, plan has no block 3+ tensor (" + std::to_string(past) + ", " +
               std::to_string(eng) + " engram)");
  }
  const auto problems = arch->validate(ck, &warnings);
  expect(problems.empty() && warnings.empty(), "validate: no problems, no warnings on the full pack (" + std::to_string(problems.size()) + ")");
  for (size_t i = 0; i < problems.size() && i < 10; ++i) std::printf("    %s\n", problems[i].c_str());

  // ---- the dense plan: every non-expert tensor exactly once, as the dense store can take it ----
  for (const int db : {1, 2}) {
    m::DeployParams dp;
    dp.dense_bytes = db;
    const auto plan = arch->dense_plan(ck, dp);
    std::map<std::string, int> seen;
    int split_bad = 0;
    std::string first_bad;
    auto bad = [&](const std::string &why) {
      if (++split_bad == 1) first_bad = why;
    };
    for (const auto &sp : plan) {
      ++seen[sp.name];
      for (const auto &a : sp.append) ++seen[a];
      // the dense store's rules (load/dense_store.cpp): a matrix is bf16 with k % 16 per card; rows / cols split evenly;
      // appended tensors need a matrix with the same columns and dtype
      const auto &t = ck.at(sp.name);
      const int64_t d0 = t.dim(0), cols = t.numel() / d0;
      const bool mat = sp.store != m::DenseSpec::Store::raw;
      if (mat && t.dtype != m::DType::bf16) bad(sp.name + ": a matrix from a non-bf16 tensor");
      if (sp.split == m::DenseSpec::Split::rows && d0 % 2) bad(sp.name + ": rows do not split");
      if (sp.split == m::DenseSpec::Split::cols && (cols % 2 || !mat)) bad(sp.name + ": columns do not split");
      if (mat && (sp.split == m::DenseSpec::Split::cols ? cols / 2 : cols) % 16) bad(sp.name + ": k not a multiple of 16");
      for (const auto &a : sp.append) {
        const auto &at = ck.at(a);
        if (!mat || at.dtype != t.dtype || at.numel() / at.dim(0) != cols || (sp.split == m::DenseSpec::Split::rows && at.dim(0) % 2))
          bad(a + ": does not append to " + sp.name);
      }
      const bool i8_only = sp.name.find("attn_output_a") != std::string::npos || sp.name.find("_shexp") != std::string::npos;
      if (sp.store == m::DenseSpec::Store::i8 && db != 1 && !i8_only) bad(sp.name + ": int8 at dense_bytes 2");
      if (arch->classify(sp.name).comp != sp.comp || arch->classify(sp.name).layer != sp.layer) bad(sp.name + ": comp / layer differ from classify");
    }
    int once = 0, missing = 0;
    for (const auto &t : ck.tensors()) {
      const auto it = seen.find(t.name);
      if (it == seen.end()) ++missing;
      else if (it->second == 1) ++once;
    }
    expect(once == 882 && missing == 0 && seen.size() == 882,
           "dense plan (dense_bytes " + std::to_string(db) + "): every non-expert tensor exactly once (" + std::to_string(once) + " once, " +
               std::to_string(missing) + " missing, " + std::to_string(plan.size()) + " specs)");
    expect(split_bad == 0, "dense plan (dense_bytes " + std::to_string(db) + "): splits, appends and stores fit the dense store (" + first_bad + ")");
    if (db != 1) continue;
    auto find = [&](const std::string &n) -> const m::DenseSpec * {
      for (const auto &sp : plan)
        if (sp.name == n) return &sp;
      return nullptr;
    };
    using Sp = m::DenseSpec::Split;
    using St = m::DenseSpec::Store;
    auto is = [&](const std::string &n, Sp split, St store, std::vector<std::string> app) {
      const auto *sp = find(n);
      return sp && sp->split == split && sp->store == store && sp->append == app;
    };
    expect(is("token_embd.weight", Sp::host, St::raw, {}) && is("output.weight", Sp::rows, St::i8, {}) && is("output_norm.weight", Sp::replicate, St::raw, {}),
           "dense plan: embedding on the host, lm_head int8 rows split, output_norm raw");
    expect(is("blk.0.attn_q_a.weight", Sp::replicate, St::i8, {"blk.0.attn_kv.weight"}) && is("blk.0.attn_q_b.weight", Sp::rows, St::i8, {}) &&
               is("blk.0.attn_sinks.weight", Sp::replicate, St::raw, {}) && is("blk.0.attn_output_a.weight", Sp::rows, St::i8, {}) &&
               is("blk.0.attn_output_b.weight", Sp::cols, St::i8, {}),
           "dense plan: CSA q_a | kv int8 replicated, q_b rows by head, sinks on both cards, output_a rows by group, output_b columns");
    expect(is("blk.2.attn_compressor_kv.weight", Sp::replicate, St::bf16, {"blk.2.attn_compressor_gate.weight", "blk.2.indexer.proj.weight"}) &&
               is("blk.20.attn_compressor_kv.weight", Sp::replicate, St::bf16, {"blk.20.indexer.proj.weight"}) &&
               is("blk.20.indexer.attn_k.weight", Sp::replicate, St::raw, {}) && is("blk.36.indexer.attn_q_b.weight", Sp::replicate, St::bf16, {}) &&
               is("blk.36.indexer.proj.weight", Sp::replicate, St::bf16, {}),
           "dense plan: compressor kv | gate | indexer proj one bf16 matrix, indexer attn_k raw, attn_q_b bf16, replicated (csa_index.hpp)");
    expect(is("blk.3.ffn_gate_inp.weight", Sp::replicate, St::bf16, {}) && is("blk.3.exp_probs_b.bias", Sp::replicate, St::raw, {}) &&
               is("blk.3.ffn_gate_shexp.weight", Sp::replicate, St::i8, {"blk.3.ffn_up_shexp.weight"}) &&
               is("blk.3.ffn_down_shexp.weight", Sp::replicate, St::i8, {}) && is("blk.9.hc_attn_fn.weight", Sp::replicate, St::raw, {}) &&
               is("blk.14.engram_kv.weight", Sp::replicate, St::i8, {}) && is("blk.14.engram_gate.weight", Sp::replicate, St::raw, {}),
           "dense plan: router bf16 + exp_probs_b raw; shared expert int8 replicated; mHC fn raw; engram_kv int8 replicated");
  }

  // ---- the budget (2 cards, 4K context, 1 slot, int8 dense) ----
  {
    m::DeployParams dp;
    dp.vram_gib = 31.85;  // the B70's free memory (util/cards.hpp), not this host's card
    dp.context = 4096;
    dp.rows = 1;
    const auto b = arch->budget(ck, dp);
    const double want = expert_bytes_per_card();
    expect(b.experts_per_card == 15360 && std::abs(b.expert_bytes * 15360 - want) < 1,
           "budget: 15,360 expert card blobs per card, " + std::to_string(static_cast<int64_t>(want)) + " B (IQ sections, XIQ.json types)");
    expect(b.kv_bytes_per_token == 3200, "budget: attention cache 3,200 B per token per card");
    // One sequence's attention state per card: 40 window rings of 160 rows x 512 bf16 (6,553,600 B) + 3,200 B per
    // token + one open block of 32 x 2 x 512 fp32 (131,072 B) for each ratio-2 kv source.
    const d::Config sc = d::Config::parse(m::ModelConfig::load(kData.string()));
    int64_t open = 0;
    for (const int l : sc.kv_sources) open += sc.ratios[static_cast<size_t>(l)] > 1 ? 131072 : 0;
    const int64_t s4k = d::slot_state_bytes(sc, 4096), s32k = d::slot_state_bytes(sc, 32768);
    expect(s4k == 6553600 + 3200 * 4096 + open && s32k - s4k == 3200 * (32768 - 4096),
           "budget: a slot's attention state is " + std::to_string(s4k) + " B per card at 4K and " + std::to_string(s32k) + " B at 32K (4 slots at 4K: " +
               std::to_string(4 * s4k) + " B)");
    double dense = 0;
    for (const auto &r : b.rows)
      if (r.name.rfind("attention cache", 0) != 0) dense += r.resident_bytes;
    expect(b.hot_experts_fit > 0 && b.hot_experts_fit < b.experts_per_card && b.floor_ms > 0,
           "budget: " + std::to_string(b.hot_experts_fit) + " of 15,360 experts fit per card at a 0.75 GiB reserve, dense " +
               std::to_string(dense / (1 << 30)).substr(0, 5) + " GiB per card (about 5.1 expected), floor " + std::to_string(b.floor_ms).substr(0, 5) + " ms");
    for (const auto &r : b.rows) std::printf("    %-40s %9.1f MiB  step %8.1f MiB  %s\n", r.name.c_str(), r.resident_bytes / (1 << 20), r.step_bytes / (1 << 20), r.note.c_str());
    for (const auto &n : b.notes) std::printf("    note: %s\n", n.c_str());
    m::DeployParams bad;
    bad.kv_bytes = 1;
    expect(throws([&] { arch->budget(ck, bad); }), "budget: an 8-bit attention cache is refused (bf16 only in this build)");
    bad = m::DeployParams{};
    bad.cards = 3;
    expect(throws([&] { arch->budget(ck, bad); }), "budget: 3 cards are refused (the head groups do not split)");
    // 4 cards (TP4): a card's inner part of 576 columns is 2.25 super-blocks, inside 3 whole ones of each down row
    dp.cards = 4;
    dp.context = 8192;
    dp.reserve_gib = 3.5;
    const auto b4 = arch->budget(ck, dp);
    const double want4 = expert_bytes_per_card(4);
    expect(b4.experts_per_card == 15360 && std::abs(b4.expert_bytes * 15360 - want4) < 1,
           "budget: 4 cards: 15,360 expert card blobs per card, " + std::to_string(static_cast<int64_t>(want4)) + " B, " +
               std::to_string(b4.hot_experts_fit) + " fit per card at context 8,192 and a 3.5 GiB reserve");
    for (const auto &r : b4.rows) std::printf("    4 cards: %-40s %9.1f MiB\n", r.name.c_str(), r.resident_bytes / (1 << 20));
  }
  fs::remove_all(pk.dir);

  // A mixed IQ1_S / IQ2_XXS pack. Count gate/up rows and whole down
  // blocks directly, including duplicated boundary blocks and page rounding.
  {
    PackOpts o;
    o.xiq = make_xiq([](json::Value &x) {
      for (auto &layer : x.get("layers")->arr) {
        layer.set("gu", json::Value::string("iq1_s"));
        layer.set("dn", json::Value::string("iq2_xxs"));
      }
    });
    const auto pack = make_pack("ep", o);
    const auto mixed = m::Checkpoint::open(pack.dir.string());
    m::DeployParams dp;
    dp.cards = 8;
    dp.seqs = 16;
    dp.context = 65536;
    dp.rows = 1;
    dp.vram_gib = 31.891;
    double tp8 = 0;
    for (const std::string name : {"tp8", "tp4ep2", "ep8"}) {
      setenv("XEN_DS41_MOE_LAYOUT", name.c_str(), 1);
      const auto b = arch->budget(mixed, dp);
      const int tp = name == "tp8" ? 8 : name == "tp4ep2" ? 4 : 1;
      const int bytes = 2 * (2304 / tp) * 20 * 50 + 5120 * ((9 + tp - 1) / tp) * 66;
      const auto per_card = b.experts_per_card * b.expert_bytes;
      if (tp == 8) tp8 = per_card;
      expect(b.experts_per_card == 40 * 48 * tp && b.expert_bytes == (bytes + 4095) / 4096 * 4096 &&
                 per_card <= tp8 && b.hot_experts_fit == b.experts_per_card,
             name + " budget fits 16 slots with " + std::to_string(static_cast<int64_t>(per_card)) + " routed bytes per card");
    }
    unsetenv("XEN_DS41_MOE_LAYOUT");
    fs::remove_all(pack.dir);
  }

  // ---- validate finds what is wrong, by name ----
  auto one_problem = [&](const std::string &tag, const PackOpts &o, const std::string &start, const std::string &what) {
    const Pack p = make_pack(tag, o);
    const auto pr = arch->validate(m::Checkpoint::open(p.dir.string()), nullptr);
    expect(pr.size() == 1 && pr[0].rfind(start, 0) == 0, "validate: " + what + " (" + (pr.empty() ? "none" : pr[0]) + ")");
    fs::remove_all(p.dir);
  };
  {
    PackOpts o;
    o.keep = [](const Row &r) { return r.name != "blk.8.attn_compressor_gate.weight"; };
    one_problem("miss", o, "missing blk.8.attn_compressor_gate.weight", "a missing tensor is named");
    const Pack p = make_pack("miss2", o);
    std::string msg;
    expect(throws([&] { arch->dense_plan(m::Checkpoint::open(p.dir.string()), m::DeployParams{}); }, &msg) &&
               msg.find("blk.8.attn_compressor_gate.weight") != std::string::npos,
           "dense plan: a missing tensor throws naming it");
    fs::remove_all(p.dir);
  }
  {
    PackOpts o;
    o.dtype_of = [](const Row &r, const std::string &dt) { return r.name == "blk.5.ffn_gate_inp.weight" ? "F32" : dt; };
    one_problem("dtype", o, "blk.5.ffn_gate_inp.weight: F32 [384, 5120], want", "a wrong dtype is named");
  }
  {
    PackOpts o;
    o.xiq.clear();
    one_problem("noxiq", o, "native/XIQ.json: missing", "a missing XIQ.json is a problem");
  }
  {
    PackOpts o;
    o.token_map = false;
    one_problem("notm", o, "missing engram_token_map.bin", "a missing token map is a problem");
  }
  {
    PackOpts o;
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[23].set("dn", json::Value::string("iq3_xxs")); });
    one_problem("xiqtype", o, "native/XIQ.json: layer 23: type 'iq3_xxs'", "an expert type this build cannot decode is named");
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[7].set("gu", json::Value::string("q5_k")); });
    one_problem("xiqq5k", o, "native/XIQ.json: layer 7: type 'q5_k'", "a K type that is not an expert type (q5_k) is named");
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[7].set("gu", json::Value::string("q6_k")); });
    one_problem("xiqgu6", o, "native/XIQ.json: layer 7: type 'q6_k'", "q6_k for gate / up (a down type only) is named");
  }
  {
    // Q4_K_M: gate and up Q4_K in every layer; down Q6_K in 20 layers (here the even ones) and Q4_K in the other 20.
    PackOpts o;
    o.xiq = make_xiq([](json::Value &x) {
      auto &layers = x.get("layers")->arr;
      for (size_t l = 0; l < layers.size(); ++l) {
        layers[l].set("gu", json::Value::string("q4_k"));
        layers[l].set("dn", json::Value::string(l % 2 ? "q4_k" : "q6_k"));
      }
    });
    const Pack p = make_pack("q4km", o);
    const auto ck4 = m::Checkpoint::open(p.dir.string());
    const auto types = d::read_layer_types(p.dir.string(), 40);
    expect(types.size() == 40 && types[0].gu == "q4_k" && types[0].dn == "q6_k" && types[39].gu == "q4_k" && types[39].dn == "q4_k" &&
               arch->validate(ck4, nullptr).empty(),
           "Q4_K_M: XIQ.json with q4_k gate / up and q4_k or q6_k down is read and validates");
    // One super-block of 256 weights is 144 B (Q4_K) or 210 B (Q6_K). A card blob = its 2,304 / cards gate rows and up rows
    // (5,120 / 256 = 20 super-blocks each) and, of each of the 5,120 down rows, the whole super-blocks that hold its
    // 2,304 / cards columns (2 cards: 4.5 -> 5; 4 cards: 2.25 -> 3). The gate and up sections are multiples of 64 B; the
    // stride is at a 4 KiB border.
    auto blob = [](int cards, double dn_block) {
      const double gu = 2304.0 / cards * 20 * 144, dn = 5120.0 * (cards == 4 ? 3 : 5) * dn_block;
      return std::ceil((2 * gu + dn) / 4096) * 4096;
    };
    {
      // 2 cards: 5 super-blocks per card row. The q4_k and q6_k down kernels run the 3-block rows of 4 cards only.
      m::DeployParams dp;
      dp.cards = 2;
      dp.vram_gib = 31.85;
      dp.context = 4096;
      dp.rows = 1;
      std::string what;
      try {
        (void)arch->budget(ck4, dp);
      } catch (const std::exception &e) {
        what = e.what();
      }
      expect(what.find("runs on 4 cards only") != std::string::npos, "Q4_K_M budget: 2 cards are refused (" + what + ")");
    }
    for (const int cards : {4}) {
      m::DeployParams dp;
      dp.cards = cards;
      dp.vram_gib = 31.85;
      dp.context = 4096;
      dp.rows = 1;
      const auto b = arch->budget(ck4, dp);
      const double want = 384.0 * 20 * (blob(cards, 144) + blob(cards, 210));
      expect(b.experts_per_card == 15360 && std::abs(b.expert_bytes * 15360 - want) < 1 && b.hot_experts_fit > 0 && b.hot_experts_fit < 15360,
             "Q4_K_M budget: " + std::to_string(cards) + " cards: all expert card blobs " + std::to_string(static_cast<int64_t>(want)) +
                 " B per card (144 B and 210 B super-blocks), " + std::to_string(b.hot_experts_fit) + " of 15,360 fit per card");
    }
    fs::remove_all(p.dir);
  }
  {
    PackOpts o;
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr.pop_back(); });
    one_problem("xiqlayer", o, "native/XIQ.json: layer 39 is not listed", "a layer missing from XIQ.json is named");
  }
  {
    PackOpts o;
    o.xiq = make_xiq([](json::Value &x) { x.get("engram")->get("rows")->arr[1] = json::Value::integer(384016681); });
    one_problem("xiqrows", o, "native/XIQ.json: engram.rows", "table rows that differ from the config's heads are a problem");
  }
  {
    PackOpts o;
    o.vl = true;
    const Pack p = make_pack("vl", o);
    const auto ck2 = m::Checkpoint::open(p.dir.string());
    std::vector<std::string> w;
    const auto pr = arch->validate(ck2, &w);
    int planned = 0;
    for (const auto &sp : arch->dense_plan(ck2, m::DeployParams{}))
      if (sp.name.find("exp_probs_b_vl") != std::string::npos) ++planned;
    expect(pr.empty() && w.size() == 1 && w[0].find("exp_probs_b_vl") != std::string::npos && planned == 0,
           "validate: the image-token router biases give a warning and are not loaded");
    fs::remove_all(p.dir);
  }
}

// The prompt stream switches (prompt_stream.hpp): unset = off and no VRAM taken from the hot set; each switch reads
// as documented.
void prompt_stream_switches() {
  namespace ds = xenithium::arch::deepseek41;
  const char *names[] = {"XEN_DS_PROMPT_STREAM", "XEN_DS_PROMPT_STREAM_MIB", "XEN_DS_PROMPT_STREAM_EXPERTS", "XEN_DS_PROMPT_STREAM_OVERLAP",
                         "XEN_DS_PROMPT_STREAM_XCHG", "XEN_DS_PROMPT_STREAM_PASS", "XEN_DS_PROMPT_STREAM_RATIO"};
  for (const char *n : names) unsetenv(n);
  ds::PromptStreamEnv e = ds::prompt_stream_env();
  expect(!e.on && !e.experts && !e.overlap && !e.xchg && e.reserve_bytes() == 0, "prompt stream: every switch off by default, no VRAM kept");
  setenv("XEN_DS_PROMPT_STREAM", "0", 1);
  setenv("XEN_DS_PROMPT_STREAM_MIB", "2048", 1);
  expect(ds::prompt_stream_env().reserve_bytes() == 0, "prompt stream: =0 keeps no VRAM, whatever the MiB");
  setenv("XEN_DS_PROMPT_STREAM", "1", 1);
  setenv("XEN_DS_PROMPT_STREAM_EXPERTS", "1", 1);
  setenv("XEN_DS_PROMPT_STREAM_OVERLAP", "1", 1);
  setenv("XEN_DS_PROMPT_STREAM_XCHG", "1", 1);
  setenv("XEN_DS_PROMPT_STREAM_PASS", "8", 1);
  e = ds::prompt_stream_env();
  expect(e.on && e.experts && e.overlap && e.xchg && e.reserve_bytes() == (int64_t{2048} << 20) && e.pass_rows == 32 && e.ratio == 12.0,
         "prompt stream: =1 with its options (MiB, passes, overlap, exchange; pass rows at least 32)");
  unsetenv("XEN_DS_PROMPT_STREAM_MIB");
  expect(ds::prompt_stream_env().reserve_bytes() == (int64_t{1536} << 20), "prompt stream: 1536 MiB per card by default");
  for (const char *n : names) unsetenv(n);
}

// The last attention chunk and the first wide expert sum must use different
// slots. The next layer continues from the actual number of submissions.
void prefill_order() {
  for (int fold : {1, 7, 17, 32}) {
    bool valid = true;
    for (int n : {1, 32, 64, 127, 128, 129, 511, 512, 2048, 2108, 2113, 4096, 4097}) {
      const auto sum = d::PromptSum::plan(n, fold);
      int slot = 1;
      for (int pass = 0; pass < 2; ++pass) {
        int offset = 0;
        for (int i = 0; i < sum.calls; ++i) {
          const int rows = sum.start(i + 1) - sum.start(i);
          valid &= rows > 0 && rows <= xenithium::kernels::kPairRows && sum.start(i) * sum.fold == offset;
          valid &= sum.slot(1, pass, i) == slot;
          slot ^= 1;
          offset += rows * sum.fold;
        }
        valid &= offset >= n && offset < n + sum.fold;
      }
      valid &= slot == 1;
      if (n == 2113 && fold >= 17) valid &= 2 * sum.calls * 40 == 80;
    }
    expect(valid, "FP32 attention and MoE sums cover each row once and alternate slots, fold " + std::to_string(fold));
  }
  for (int n : {2108, 2113}) {
    for (bool parallel : {false, true}) {
      std::vector<int> submitted[8];
      int parity = 1, count = 0;
      for (int tile : {32, parallel ? xenithium::kernels::kPairRows : 32}) {
        const int chunks = (n + tile - 1) / tile;
        parity = d::prefill_chunks(8, chunks, parity, parallel, [&](int c, int ch, int slot) {
          submitted[c].push_back(2 * (count + ch) + slot);
        });
        count += chunks;
      }
      bool ordered = parity == (1 ^ (count & 1));
      for (const auto &queue : submitted) {
        ordered &= static_cast<int>(queue.size()) == count;
        for (int i = 0; i < static_cast<int>(queue.size()); ++i)
          ordered &= queue[i] == 2 * i + (1 - i % 2);
      }
      expect(ordered, std::string(parallel ? "parallel" : "serial") + " TP8 prefill preserves each card's wire order for " +
                          std::to_string(n) + " tokens");
    }
  }
}

// One full IQ1_S down row versus eight overlapping TP8 windows. These
// weights and activations are exact BF16 values and all partial sums fit FP32.
void prefill_iq1_s() {
  namespace k = xenithium::kernels;
  constexpr int width = 2304, rows = 65;
  constexpr auto type = k::IqType::iq1_s;
  const auto layout = k::iq_tp_layout(5120, width, 8, type, type);
  const int bytes = k::iq_block_bytes(type);
  std::vector<uint8_t> raw(width / 256 * bytes);
  for (int b = 0; b < width / 256; ++b) {
    raw[b * bytes + 1] = 0x38;  // fp16 scale = 0.5
    for (int j = 2; j < bytes; ++j) raw[b * bytes + j] = static_cast<uint8_t>(71 * b + 43 * j);
  }
  auto activation = [](int row, int col) { return static_cast<float>((row * 7 + col * 11) % 17 - 8); };
  float partial[8][rows] = {};
  d::prefill_chunks(8, 3, 0, true, [&](int card, int ch, int) {
    const int live = layout.inter_c(), first = layout.h_off(card);
    std::vector<float> weights(layout.dn_k()), h(layout.dn_k(), 1.f);
    k::iq_dequant_row(type, raw.data() + layout.dn_first(card) * bytes, weights.data(), layout.dn_k());
    for (int j = 0; j < layout.h_pad; ++j) h[k::iqk::iq_pad_column(j, first, live)] = 0;
    for (int r = ch * 32; r < std::min(rows, (ch + 1) * 32); ++r) {
      for (int j = 0; j < live; ++j) h[first + j] = activation(r, card * live + j);
      for (int j = 0; j < layout.dn_k(); ++j) partial[card][r] += h[j] * weights[j];
    }
  });
  float full[width], max_diff = 0;
  k::iq_dequant_row(type, raw.data(), full, width);
  for (int r = 0; r < rows; ++r) {
    float sum = 0, ref = 0;
    for (const auto &p : partial) sum += p[r];
    for (int j = 0; j < width; ++j) ref += activation(r, j) * full[j];
    max_diff = std::max(max_diff, std::abs(sum - ref));
  }
  std::printf("IQ1_S TP8 prefill down projection, 65 rows: max_abs_diff=%g\n", max_diff);
  expect(max_diff == 0, "IQ1_S TP8 prefill uses each live column once across all down windows");
}

// One output column per expert. A gate of 8 and up of +/-1 give BF16 SwiGLU
// values of +/-8. With one such entry per 288 columns and unit IQ subscales
// even the widest prefill down partial is exactly representable in BF16.
void moe_layout_parity() {
  namespace k = xenithium::kernels;
  constexpr int width = 2304, rows = 65, experts = 384, picks = 6;
  constexpr auto type = k::IqType::iq1_s;
  constexpr int bytes = k::iq_block_bytes(type), stride = width / 256 * bytes;
  std::vector<uint8_t> data(experts * stride);
  for (int e = 0; e < experts; ++e)
    for (int b = 0; b < width / 256; ++b) {
      auto *p = data.data() + e * stride + b * bytes;
      p[1] = 0x38;  // fp16 scale = 0.5
      for (int j = k::iq::kIq1sQs; j < k::iq::kIq1sQh; ++j)
        p[j] = static_cast<uint8_t>(59 * e + 71 * b + 43 * j);
    }
  constexpr float weight[picks] = {0.5f, 0.3125f, 0.25f, 0.1875f, 0.125f, 0.125f};
  int ids[rows][picks];
  std::vector<int> grouped[experts];
  auto activation = [](int r, int e, int col) {
    if (col % 288 != (r * 37 + e * 11 + col / 288 * 17) % 288) return 0.f;
    return ((r + e + col / 288) & 1) ? -8.f : 8.f;
  };
  auto shared = [](int r) { return static_cast<float>(r + 1); };
  float reference[rows] = {};
  for (int r = 0; r < rows; ++r) {
    reference[r] = shared(r);
    for (int j = 0; j < picks; ++j) {
      // First row on one rank, second across both socket and shard boundaries.
      constexpr int edges[picks] = {383, 47, 192, 191, 0, 48};
      const int e = r == 0 ? j : r == 1 ? edges[j] : (r * 43 + j * 67) % experts;
      ids[r][j] = e;
      grouped[e].push_back(r * picks + j);
      float w[width];
      k::iq_dequant_row(type, data.data() + e * stride, w, width);
      for (int col = 0; col < width; ++col) reference[r] += weight[j] * activation(r, e, col) * w[col];
    }
  }

  expect(d::MoeLayout::parse("", 8).tp == 8 && throws([] { d::MoeLayout::parse("other", 8); }) &&
             throws([] { d::MoeLayout::parse("ep8", 4); }) && throws([] { d::MoeLayout::parse("tp4ep2", 2); }),
         "MoE defaults to TP8 and rejects invalid layout and card combinations");
  for (const std::string name : {"tp8", "tp4ep2", "ep8"}) {
    const auto layout = d::MoeLayout::parse(name, 8);
    const int tp = name == "tp8" ? 8 : name == "tp4ep2" ? 4 : 1;
    const auto physical = k::iq_tp_layout(5120, width, tp, type, type);
    const auto kernel = layout.kernel_layout(physical);
    bool valid = layout.tp == tp && layout.count() == 48 * tp && kernel.cards == 8 &&
                 layout.groups() == 8 / tp &&
                 kernel.inter_c() == width / tp && kernel.stride == physical.stride;
    for (int c = 0; c < 8; ++c) {
      valid &= layout.lane(c) == c % tp && layout.first(c) == c / tp * 48 * tp &&
               k::iqk::iq_dp_window_ok(kernel, c) && kernel.h_off(c) == physical.h_off(c % tp);
      for (int e = 0; e < experts; ++e)
        valid &= (e >= layout.first(c) && e < layout.first(c) + layout.count()) == (e / (48 * tp) == c / tp);
    }
    expect(valid, name + " partitions every expert and its IQ window across eight ranks");
    if (!valid) continue;

    float prefill[rows] = {}, decode[16][16] = {};
    for (int c = 0; c < 8; ++c) {
      struct {
        const uint8_t *blob[experts];
        int row_n[16], row_slot[16][picks];
        float weight[16][experts], shared_gate[16];
      } route{};
      const int lane = layout.lane(c);
      for (int e = layout.first(c); e < layout.first(c) + layout.count(); ++e)
        route.blob[e] = data.data() + e * stride + physical.dn_first(lane) * bytes;
      auto down = [&](int r, int e) {
        float w[width];
        k::iq_dequant_row(type, route.blob[e], w, kernel.dn_k());
        float sum = 0;
        for (int j = 0; j < kernel.inter_c(); ++j)
          sum += w[kernel.h_off(c) + j] * activation(r, e, lane * kernel.inter_c() + j);
        return sum;
      };
      // Grouped XMX skips null blobs. A card owns the shared expert on its rows.
      for (int e = 0; e < experts; ++e)
        if (route.blob[e])
          for (int p : grouped[e]) prefill[p / picks] += weight[p % picks] * down(p / picks, e);
      for (int r = rows * c / kernel.cards; r < rows * (c + 1) / kernel.cards; ++r) prefill[r] += shared(r);
      // Decode keeps global picks and weights. Only the local slots may read
      // partials. The shared expert keeps one column shard on each rank.
      for (int batch = 1; batch <= 16; ++batch)
        for (int r = 0; r < batch; ++r) {
          route.row_n[r] = 0;
          for (int e : ids[r])
            if (e / (experts / layout.groups()) == layout.group(c)) route.row_slot[r][route.row_n[r]++] = e;
          std::sort(route.row_slot[r], route.row_slot[r] + route.row_n[r]);
          route.shared_gate[r] = 1.f;
          float partial[experts * 2] = {};
          for (int i = 0; i < route.row_n[r]; ++i) {
            const int e = route.row_slot[r][i];
            const int j = static_cast<int>(std::find(ids[r], ids[r] + picks, e) - ids[r]);
            if (j == picks || !route.blob[e]) throw std::runtime_error("decode read a stale or remote slot");
            route.weight[r][e] = weight[j];
            partial[e * 2] = down(r, e);
          }
          decode[batch - 1][r] += d::ep_sum(route, r, partial, 2, shared(r) / kernel.cards);
        }
    }
    expect(std::equal(prefill, prefill + rows, reference), name + " grouped prefill sums 65 rows exactly with one shared expert");
    bool exact = true;
    for (int batch = 1; batch <= 16; ++batch) exact &= std::equal(decode[batch - 1], decode[batch - 1] + batch, reference);
    expect(exact, name + " decode sums B=1..16 exactly with zero and multiple local hits");
  }

  // Dense grouped XMX rounds each down weight and each rank's down result to
  // BF16 before weighting. Moving a TP boundary changes the latter rounding.
  std::mt19937 rng(41);
  std::vector<float> h(rows * picks * width);
  for (float &v : h) v = (static_cast<int>(rng() % 255) - 127) / 64.f;
  for (const auto dn : {type, k::IqType::iq2_xxs}) {
    const int block = k::iq_block_bytes(dn), row_bytes = width / 256 * block;
    std::vector<uint8_t> raw(experts * row_bytes);
    for (int at = 0; at < experts * row_bytes; at += block) {
      raw[at + 1] = dn == type ? 0x30 : 0x28;
      for (int j = 2; j < block; ++j) raw[at + j] = static_cast<uint8_t>(rng());
    }
    float tp8[rows] = {};
    for (const std::string name : {"tp8", "tp4ep2", "ep8"}) {
      const auto layout = d::MoeLayout::parse(name, 8);
      const auto physical = k::iq_tp_layout(5120, width, layout.tp, type, dn);
      const auto kernel = layout.kernel_layout(physical);
      float out[rows] = {};
      for (int c = 0; c < 8; ++c) {
        float rank[rows] = {};
        const int lane = layout.lane(c);
        for (int e = layout.first(c); e < layout.first(c) + layout.count(); ++e) {
          float w[width];
          const auto *src = raw.data() + e * row_bytes + physical.dn_first(lane) * block;
          k::iq_dequant_row(dn, src, w, kernel.dn_k());
          k::bf16_round_floats(w, w, kernel.dn_k());
          for (int p : grouped[e]) {
            const auto *x = h.data() + p * width + lane * kernel.inter_c();
            float sum = 0;
            for (int j = 0; j < kernel.inter_c(); ++j) sum += w[kernel.h_off(c) + j] * x[j];
            k::bf16_round_floats(&sum, &sum, 1);
            rank[p / picks] += weight[p % picks] * sum;
          }
        }
        for (int r = 0; r < rows; ++r) out[r] += rank[r];
      }
      if (!layout.ep()) {
        std::copy_n(out, rows, tp8);
        continue;
      }
      double error = 0, norm = 0;
      for (int r = 0; r < rows; ++r) {
        const double delta = out[r] - tp8[r];
        error += delta * delta;
        norm += tp8[r] * tp8[r];
      }
      const double rel = std::sqrt(error / norm);
      expect(rel < 0.004, name + (dn == type ? " IQ1_S" : " IQ2_XXS") +
             " dense BF16 prefill relative L2 vs TP8 = " + std::to_string(rel));
    }
  }
}

// XEN_DS_WARM_STOP_DECODE (warm_hold.hpp): unset or 0 = off (no pause, the load and decode as before); 1 = 500 ms per
// decode step; XEN_DS_WARM_HOLD_MS sets it (at least 10).
void warm_hold_switch() {
  namespace ds = xenithium::arch::deepseek41;
  unsetenv("XEN_DS_WARM_STOP_DECODE");
  unsetenv("XEN_DS_WARM_HOLD_MS");
  expect(ds::warm_hold_ms_env() == 0, "warm stop: off by default");
  setenv("XEN_DS_WARM_STOP_DECODE", "0", 1);
  expect(ds::warm_hold_ms_env() == 0, "warm stop: =0 is off");
  setenv("XEN_DS_WARM_STOP_DECODE", "1", 1);
  expect(ds::warm_hold_ms_env() == 500, "warm stop: =1 pauses 500 ms per decode step");
  setenv("XEN_DS_WARM_HOLD_MS", "2000", 1);
  expect(ds::warm_hold_ms_env() == 2000, "warm stop: XEN_DS_WARM_HOLD_MS sets the pause");
  setenv("XEN_DS_WARM_HOLD_MS", "1", 1);
  expect(ds::warm_hold_ms_env() == 10, "warm stop: the pause is at least 10 ms");
  unsetenv("XEN_DS_WARM_STOP_DECODE");
  unsetenv("XEN_DS_WARM_HOLD_MS");
}

}  // namespace

int main() {
  try {
    parse_ok();
    parse_broken();
    classify_real();
    synthetic_checkpoint();
    prompt_stream_switches();
    prefill_order();
    prefill_iq1_s();
    moe_layout_parity();
    warm_hold_switch();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
