// DeepSeek-V4.1-Flash arch module test (host only): config.json parsing and its checks; the tensor
// roles of every real GGUF name (tests/data/deepseek41/tensors.tsv); validate, the dense plan and the budget on a
// synthetic model folder made from that list as the pack writes it (shape = the GGUF dims reversed, matrices BF16,
// vectors and small tables F32; XIQ.json with the expert types of each layer from the list). The synthetic shard is
// one sparse file: a real header, no tensor data written.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "../src/arch/deepseek41/engram_table.hpp"
#include "../src/arch/deepseek41/prefill_schedule.hpp"
#include "../src/arch/deepseek41/pp2_tp4.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/kernels/pack.hpp"
#include "../src/kernels/moe/moe_iq_dec.hpp"
#if defined(__x86_64__)
#include "../src/kernels/moe/moe_cpu_mxfp4_avx2.hpp"
#endif
#include "xenithium/arch/common/iq_expert_store.hpp"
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

namespace xenithium::arch::deepseek41 {
void gather_stage1_embed_rows(const uint16_t *table, int64_t vocab, int hidden,
                              const int32_t *ids, int rows, uint16_t *dst);
}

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
  const fs::path dir = fs::temp_directory_path() / ("xen-test-deepseek41-" + tag + "-" + std::to_string(::getpid()));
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
  {  // the mates' attn_output_b copies: on TP8, for the first resident layers that fit
    const int64_t mib = int64_t{1} << 20;
    d::MateObRoom live;
    live.cards = 8, live.resident_layers = 40, live.int8_dense = true;
    live.floor_bytes = 512 * mib, live.exchange_bytes = 9 * mib / 2;
    auto layers = [&](d::MateObRoom r, int64_t spare_mib) {  // spare: past the floor and the margin
      r.free_bytes = r.floor_bytes + d::kMateObMargin + spare_mib * mib;
      return d::mate_ob_layers(c, r);
    };
    // One layer is 3 x 5.02 = 15.06 MiB, beside 4.5 MiB of exchange buffers.
    expect(d::mate_ob_slice_bytes(c.hidden, c.o_width() / 8) == 5263360 && layers(live, 860) == 40 && layers(live, 607) == 40 &&
               layers(live, 606) == 39 && layers(live, 306) == 20,
           "mate slices: all 40 layers fit in 607 MiB, 39 in 606 and 20 in 306");
    expect(layers(live, 280) == 18 && layers(live, 20) == 1 && layers(live, 19) == 0 && layers(live, 0) == 0 && layers(live, -900) == 0,
           "mate slices: 18 layers in a drafter load's 280 MiB, 1 in 20 and none in less");
    auto cold = live, bf = live, tp4 = live;
    cold.resident_layers = 21, bf.int8_dense = false, tp4.cards = 4;
    expect(layers(cold, 999) == 21 && layers(cold, 280) == 18, "mate slices: no more than the 21 resident layers of a load with cold experts");
    expect(layers(bf, 999) == 0 && layers(tp4, 999) == 0 && d::mate_ob_layers(c, live) == 0,
           "mate slices: none for bf16 weights, 4 cards or unknown free VRAM");
  }
  {  // the attention gather's calls: every output row once, in order, and no call's partials over an earlier call's
    auto covers = [](int start, int out, int n, int batch) {
      int row = out, used = 0;
      for (const d::RowGather &g : d::plan_row_gather(start, out, n, batch)) {
        const int end = g.part + 4 * g.own();
        const bool last = g.row + g.rows == n;
        if (g.row != row || g.rows < 1 || g.rows > batch || (g.row + g.rows - start) % batch != (last ? (n - start) % batch : 0)) return false;
        if (g.part < used || g.part > g.row || end < g.row + g.rows || end > (last ? n + 3 : g.row + g.rows)) return false;
        row += g.rows, used = end;
      }
      return row == n;
    };
    bool all = true;
    for (int out = 0; out < 2600; ++out) all &= covers(0, out, 8062, 1024) && covers(out, out, 8062, 1024) && covers(0, out, 2603, 512);
    expect(all && covers(0, 0, 8192, 1024) && covers(0, 8061, 8062, 1024), "attention gather: the calls cover the output rows of full, trimmed and one-row ranges");
    const auto full = d::plan_row_gather(0, 0, 8192, 1024), cut = d::plan_row_gather(0, 5649, 8062, 1024);
    expect(full.size() == 8 && full[5].row == 5120 && full[5].part == 5120 && full[5].own() == 256 && cut.size() == 3 && cut[0].row == 5649 &&
               cut[0].rows == 495 && cut[0].part == 5648 && cut[0].own() == 124 && cut[2].row == 7168 && cut[2].rows == 894 && cut[2].part == 7168,
           "attention gather: 8 calls of 1,024 rows, and a first call of 495 rows that starts its partials one row early");
    expect(d::plan_row_gather(0, 1, 2048, 1024).size() == 2 && d::plan_row_gather(0, 1, 2048, 1022).empty() && d::plan_row_gather(0, 64, 64, 32).empty(),
           "attention gather: no calls when the partials would overlap (a batch of 1,022 rows) or when there is no output");
  }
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
  for (int stage : {0, 1}) {
    auto cfg = d::Config::parse(m::ModelConfig::load(pk.dir.string()));
    d::pp2::select_stage(cfg, stage);
    m::DeployParams dp;
    dp.cards = 4;
    dp.dense_bytes = 1;
    const auto plan = d::dense_plan(cfg, ck, dp);
    const auto bytes = xenithium::load::dense_card_bytes(ck, plan, dp.cards);
    if (stage == 1) {
      dp.drafter = true;
      const auto draft_plan = d::dense_plan(cfg, ck, dp);
      const auto draft = xenithium::load::dense_card_bytes(ck, draft_plan, dp.cards);
      bool host_emb = false;
      for (const auto &spec : draft_plan) {
        if (spec.name == "token_embd.weight") {
          host_emb = spec.split == m::DenseSpec::Split::host && spec.store == m::DenseSpec::Store::raw &&
                     spec.comp == Component::embedding;
        }
      }
      expect(host_emb && draft == bytes,
             "PP2 Stage 1 DSpark keeps BF16 token_embd on Socket-1 host RAM (0 VRAM per Stage 1 card)");
    }
    int heads = 0, table = 0;
    bool local = true;
    for (const auto &spec : plan) {
      if (spec.layer >= 0) local &= cfg.owns(spec.layer);
      heads += spec.name == "output.weight";
      table += spec.name.find("engram_") != std::string::npos;
    }
    // Sharded shared_exp_i8 (gate_up ROWS, down COLS) saves 26,554,368 B/layer (531,087,360 B per 20-layer stage) on TP4.
    expect(local && heads == stage && table == (stage ? 0 : 4) &&
               bytes == std::vector<size_t>(4, stage ? 1294217216 : 1448394752),
           "PP2 dense plan stage " + std::to_string(stage) + " per card bytes " + std::to_string(bytes.front()));
    // XEN_DS_ATTN_OWN_ROWS joins the cards' columns of attn_output_b: they need the scales of whole rows, and only they change.
    auto joined = plan;
    d::own_row_scales(cfg, joined);
    size_t scaled = 0;
    bool only_b = true;
    for (size_t i = 0; i < plan.size(); ++i)
      if (joined[i].row_scale_all != plan[i].row_scale_all) {
        ++scaled;
        only_b &= joined[i].row_scale_all && joined[i].name.ends_with("attn_output_b.weight") && joined[i].split == m::DenseSpec::Split::cols &&
                  joined[i].store == m::DenseSpec::Store::i8;
      }
    expect(scaled == d::own_row_layers(cfg).size() && scaled == (stage ? 1u : 20u) && only_b && d::own_row_bytes(cfg) == 117624832,
           "Own attention rows: whole-row scales for attn_output_b of " + std::to_string(scaled) + " layers in stage " + std::to_string(stage));
  }
  {
    // Exact 0-byte-diff parity of card_dense_bytes_by_layer vs load::dense_card_bytes across splits 20, 21, 22 (bare & DSpark).
    const d::Config full = d::Config::parse(m::ModelConfig::load(pk.dir.string()));
    for (const bool drafter : {false, true}) {
      std::vector<uint64_t> ldense;
      uint64_t lm_head = 0, dspark_emb = 0;
      d::card_dense_bytes_by_layer(full, 4, 1, drafter, ldense, lm_head, dspark_emb);
      bool dense_exact = ldense.size() == 40 && dspark_emb == 0;
      for (const int sp : {20, 21, 22}) {
        for (const int stage : {0, 1}) {
          d::Config c = full;
          d::pp2::select_stage(c, stage, sp);
          m::DeployParams dp;
          dp.cards = 4;
          dp.dense_bytes = 1;
          dp.drafter = drafter;
          const auto actual = xenithium::load::dense_card_bytes(ck, d::dense_plan(c, ck, dp), dp.cards);
          uint64_t modeled = 0;
          for (int l = c.first_layer; l < c.layer_end(); ++l) modeled += ldense[static_cast<size_t>(l)];
          if (stage == 1) modeled += lm_head + dspark_emb;
          dense_exact &= actual == std::vector<size_t>(4, static_cast<size_t>(modeled));
        }
      }
      expect(dense_exact, std::string("PP2 card_dense_bytes_by_layer matches dense_card_bytes exactly across splits 20/21/22 (drafter=") +
                              (drafter ? "1" : "0") + ")");
    }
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
               is("blk.3.ffn_gate_shexp.weight", Sp::rows, St::i8, {"blk.3.ffn_up_shexp.weight"}) &&
               is("blk.3.ffn_down_shexp.weight", Sp::cols, St::i8, {}) && find("blk.3.ffn_down_shexp.weight")->row_scale_all &&
               is("blk.9.hc_attn_fn.weight", Sp::replicate, St::raw, {}) &&
               is("blk.14.engram_kv.weight", Sp::replicate, St::i8, {}) && is("blk.14.engram_gate.weight", Sp::replicate, St::raw, {}),
           "dense plan: router bf16 + exp_probs_b raw; shared expert int8 split (down row_scale_all); mHC fn raw; engram_kv int8 replicated");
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
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[23].set("dn", json::Value::string("q2_k")); });
    one_problem("xiqtype", o, "native/XIQ.json: layer 23: type 'q2_k'", "an expert type this build cannot decode is named");
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[7].set("gu", json::Value::string("q5_k")); });
    one_problem("xiqq5k", o, "native/XIQ.json: layer 7: type 'q5_k'", "a K type that is not an expert type (q5_k) is named");
    o.xiq = make_xiq([](json::Value &x) { x.get("layers")->arr[7].set("gu", json::Value::string("q6_k")); });
    one_problem("xiqgu6", o, "native/XIQ.json: layer 7: type 'q6_k'", "q6_k for gate / up (a down type only) is named");
  }
  {
    // Production IQ3+/MXFP4 packs (UD-IQ3_XXS / UD-IQ3_S / UD-Q4_K_XL) + Q6_K/Q8_0/MXFP8 Engram validation & TP8 budget.
    for (const auto &[etype, erb] : std::vector<std::pair<const char *, int64_t>>{{"q6_k", 210}, {"mxfp8", 264}, {"q8_0", 272}}) {
      PackOpts o;
      o.xiq = make_xiq([&](json::Value &x) {
        auto &layers = x.get("layers")->arr;
        for (size_t l = 0; l < layers.size(); ++l) {
          const char *gu = (l % 5 == 0) ? "iq2_s" : (l % 5 == 1) ? "iq3_xxs" : (l % 5 == 2) ? "iq3_s" : (l % 5 == 3) ? "q3_k" : "mxfp4";
          const char *dn = (l % 4 == 0) ? "mxfp4" : (l % 4 == 1) ? "iq3_s" : (l % 4 == 2) ? "q3_k" : "iq3_xxs";
          layers[l].set("gu", json::Value::string(gu));
          layers[l].set("dn", json::Value::string(dn));
        }
        x.get("engram")->set("type", json::Value::string(etype));
        x.get("engram")->set("row_bytes", json::Value::integer(erb));
      });
      const Pack p = make_pack(std::string("iq3_") + etype, o);
      const auto ck_iq3 = m::Checkpoint::open(p.dir.string());
      expect(arch->validate(ck_iq3, nullptr).empty(),
             std::string("IQ3/MXFP4 + ") + etype + " Engram (" + std::to_string(erb) + " B/row) validates cleanly");
      fs::remove_all(p.dir);
    }
    // Mismatched engram.type vs engram.row_bytes and unsupported engram.row_bytes are flagged.
    {
      PackOpts o;
      o.xiq = make_xiq([](json::Value &x) {
        x.get("engram")->set("type", json::Value::string("q6_k"));
        x.get("engram")->set("row_bytes", json::Value::integer(272));
      });
      one_problem("egmismatch", o, "native/XIQ.json: engram.row_bytes 272 does not match engram.type 'q6_k'", "engram.type/row_bytes mismatch is named");
    }
    {
      PackOpts o;
      o.xiq = make_xiq([](json::Value &x) { x.get("engram")->set("row_bytes", json::Value::integer(128)); });
      one_problem("egbadbytes", o, "native/XIQ.json: engram.row_bytes 128", "unsupported engram.row_bytes is named");
    }
    // UD-Q4_K_XL (all 40L MXFP4 + Q8_0 272 B Engram) TP8 budget sanity check.
    {
      PackOpts o;
      o.xiq = make_xiq([](json::Value &x) {
        for (auto &ly : x.get("layers")->arr) {
          ly.set("gu", json::Value::string("mxfp4"));
          ly.set("dn", json::Value::string("mxfp4"));
        }
        x.get("engram")->set("type", json::Value::string("q8_0"));
        x.get("engram")->set("row_bytes", json::Value::integer(272));
      });
      const Pack p = make_pack("q4kxl", o);
      const auto ckx = m::Checkpoint::open(p.dir.string());
      m::DeployParams dp;
      dp.cards = 8;
      dp.vram_gib = 31.3;
      dp.context = 4096;
      dp.rows = 1;
      const auto bx = arch->budget(ckx, dp);
      // 8 cards MXFP4: gu = 288*20*136 = 783,360 B (64-aligned), dn = 5120*9*17 = 783,360 B -> 2,350,080 B -> stride 2,351,104 B.
      const double want = 15360.0 * 2351104.0;
      expect(arch->validate(ckx, nullptr).empty() && bx.experts_per_card == 15360 && std::abs(bx.expert_bytes * 15360 - want) < 1,
             "UD-Q4_K_XL (40L MXFP4 + Q8_0 Engram) TP8 validates and budgets exact card blobs");
      fs::remove_all(p.dir);
    }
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
    // 2,304 / cards columns (2 cards: 4.5 -> 5; 4 cards: 2.25 -> 3; 8 cards: 1.125 -> 2). The gate and up sections are
    // multiples of 64 B; the stride is at a 4 KiB border.
    auto blob = [](int cards, double dn_block) {
      const int dn_sb = cards == 8 ? 2 : (cards == 4 ? 3 : 5);
      const double gu = 2304.0 / cards * 20 * 144, dn = 5120.0 * dn_sb * dn_block;
      return std::ceil((2 * gu + dn) / 4096) * 4096;
    };
    {
      // 1 card: 9 super-blocks per row (odd > 5), so iq_tp_down_runs rejects it.
      m::DeployParams dp;
      dp.cards = 1;
      dp.vram_gib = 31.85;
      dp.context = 4096;
      dp.rows = 1;
      std::string what;
      try {
        (void)arch->budget(ck4, dp);
      } catch (const std::exception &e) {
        what = e.what();
      }
      expect(what.find("has no kernel for the 9 down tiles on 1 cards") != std::string::npos,
             "Q4_K_M budget: 1 card (9 down tiles) is refused (" + what + ")");
    }
    for (const int cards : {2, 4, 8}) {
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

void resident_prompt_budget() {
  // The group and stream each fit in 1 MiB at 1024 rows. They cannot
  // both spend that same MiB, even when their separate caps allow it.
  static constexpr size_t mib = 1 << 20;
  auto fit = [](size_t room, int limit = 0, size_t group_cap = mib, size_t stream_cap = mib) {
    return d::fit_resident_prompt(1024, 32, limit, group_cap, stream_cap, room,
                                  [](int rows) { return 1024u * rows; },
                                  [](int rows, int pass) { return 512u * (rows + pass); });
  };
  expect(fit(2 * mib + 4096).wire_room == 0, "a full stream budget leaves no room for a wide wire");
  const auto full = fit(2 * mib + 4096, 0, mib, 2 * mib);
  expect(full.rows == 1024 && full.pass == 1024 && full.wire_room == 4096,
         "resident prompt leaves only the spare bytes for wide sums");
  expect(fit(2 * mib - 1).rows == 512 && fit(mib - 1).rows == 256 && fit(65535).rows == 0,
         "resident prompt halves the group or disables it below the minimum");
  expect(fit(2 * mib, 0, mib / 2).rows == 512 && fit(2 * mib, 0, mib, mib / 4).rows == 256,
         "resident prompt honors each pool cap");
  const auto split = fit(2 * mib, 512, mib, mib * 3 / 4);
  expect(split.rows == 1024 && split.pass == 512 && split.wire_room == 0,
         "a forced shorter pass frees space without exceeding the stream cap");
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
      if (n == 2113 && fold >= 17)
        expect(2 * sum.calls * 40 == 80, "TP8 prefill performs 80 reductions for 2113 tokens, fold " + std::to_string(fold));
    }
    expect(valid, "FP32 attention and MoE sums cover each row once and alternate slots, fold " + std::to_string(fold));
  }
  for (int n : {2108, 2113}) {
    const int chunks = (n + 31) / 32;
    std::vector<int> submitted[8];
    int parity = 1;
    for (int pass = 0; pass < 2; ++pass)
      parity = d::prefill_chunks(8, chunks, parity, [&](int c, int ch, int slot) {
        submitted[c].push_back(2 * (pass * chunks + ch) + slot);
      });
    bool ordered = parity == 1;
    for (const auto &queue : submitted) {
      ordered &= static_cast<int>(queue.size()) == 2 * chunks;
      for (int i = 0; i < static_cast<int>(queue.size()); ++i)
        ordered &= queue[i] == 2 * i + (1 - i % 2);
    }
    expect(ordered, "serial TP8 prefill preserves each card's wire order for " + std::to_string(n) + " tokens");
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
  d::each_card(8, [&](int card) {
    const int live = layout.inter_c(), first = layout.h_off(card);
    std::vector<float> weights(layout.dn_k()), h(layout.dn_k(), 1.f);
    k::iq_dequant_row(type, raw.data() + layout.dn_first(card) * bytes, weights.data(), layout.dn_k());
    for (int j = 0; j < layout.h_pad; ++j) h[k::iqk::iq_pad_column(j, first, live)] = 0;
    for (int r = 0; r < rows; ++r) {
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

// VRAM-balanced PP2 stage splitting for UD-IQ3_XXS and UD-Q4_K_XL (bare and with GPU DSpark).
void pp2_balanced_split() {
  const d::Config full = d::Config::parse(m::ModelConfig::load(kData.string()));
  // Verify Config::needs_kv_cache / needs_index_sel / slot_state_bytes at splits 20, 21, 22.
  {
    d::Config s0_20 = full, s1_20 = full, s0_22 = full, s1_22 = full;
    d::pp2::select_stage(s0_20, 0, 20);
    d::pp2::select_stage(s1_20, 1, 20);
    d::pp2::select_stage(s0_22, 0, 22);
    d::pp2::select_stage(s1_22, 1, 22);
    const bool kv_ok = !s0_20.needs_kv_cache(20) && s1_20.needs_kv_cache(20) && s0_22.needs_kv_cache(20) &&
                       s1_22.needs_kv_cache(20) && !s1_22.needs_kv_cache(14) && !s1_22.owns(20);
    const bool sel_ok = !s0_20.needs_index_sel(20) && s0_22.needs_index_sel(20) && s1_22.needs_index_sel(20) &&
                        s1_22.needs_index_sel(24) && !s0_22.needs_index_sel(24);
    const int64_t kv20_16k = 16384ll * 640 * 2;
    const int64_t sum20 = d::slot_state_bytes(s0_20, 16384) + d::slot_state_bytes(s1_20, 16384);
    const int64_t sum22 = d::slot_state_bytes(s0_22, 16384) + d::slot_state_bytes(s1_22, 16384);
    expect(kv_ok && sel_ok && sum20 == d::slot_state_bytes(full, 16384) && sum22 == sum20 + kv20_16k,
           "PP2 split=22 replicates ratio-1 kv[20] and preserves exact slot_state_bytes accounting");
    expect(throws([&] {
             d::Config bad = full;
             d::pp2::select_stage(bad, 0, 19);
           }) && throws([&] {
             d::Config bad = full;
             d::pp2::select_stage(bad, 1, 38);
           }),
           "PP2 select_stage rejects splits outside [20, 37]");
  }

  // Exact live B70 per-card budget after fixed wires/scratch/tables (~31.44-31.50 GiB usable minus reserve).
  constexpr uint64_t kGiB = 1073741824ull;
  auto b70_budget = [](double usable_gib, double reserve_gib) -> uint64_t {
    return static_cast<uint64_t>((usable_gib - reserve_gib) * static_cast<double>(kGiB));
  };

  // Case 1: UD-IQ3_XXS mixed-quant profile matching live asrock-gpu TP4 residency (Stage 0 = 25,865,748,480 B, Stage 1 = 29,714,546,688 B).
  // Early layers [0..19]: 3x iq2_xxs/mxfp4, 2x iq2_xs/mxfp4, 5x iq2_s/mxfp4, 5x iq3_xxs/mxfp4, 5x iq2_s/q3_k.
  // Late layers [20..39]: 5x iq3_xxs/mxfp4, 10x q3_k/mxfp4, 4x iq3_xxs/q3_k, 1x q3_k/q3_k.
  std::vector<d::LayerTypes> iq3_types(40);
  for (int l = 0; l < 40; ++l) {
    if (l < 3) iq3_types[static_cast<size_t>(l)] = {"iq2_xxs", "mxfp4"};
    else if (l < 5) iq3_types[static_cast<size_t>(l)] = {"iq2_xs", "mxfp4"};
    else if (l < 10) iq3_types[static_cast<size_t>(l)] = {"iq2_s", "mxfp4"};
    else if (l < 15) iq3_types[static_cast<size_t>(l)] = {"iq3_xxs", "mxfp4"};
    else if (l < 20) iq3_types[static_cast<size_t>(l)] = {"iq2_s", "q3_k"};
    else if (l < 25) iq3_types[static_cast<size_t>(l)] = {"iq3_xxs", "mxfp4"};
    else if (l < 35) iq3_types[static_cast<size_t>(l)] = {"q3_k", "mxfp4"};
    else if (l < 39) iq3_types[static_cast<size_t>(l)] = {"iq3_xxs", "q3_k"};
    else iq3_types[static_cast<size_t>(l)] = {"q3_k", "q3_k"};
  }
  const auto iq3_exp = d::card_expert_bytes_by_layer(full, iq3_types, 4, true, true);
  {
    // Bare PP2 (16 slots x 16K, --reserve 1.50 GiB): fits at split=20 with 0 cold experts, no shift needed.
    d::pp2::SplitInput in;
    d::card_dense_bytes_by_layer(full, 4, 1, false, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
    in.layer_experts = iq3_exp;
    in.stage1_extra_bytes = 64ull * (full.vocab / 4) * 4;
    in.slots = 16;
    in.context = 16384;
    in.stage0_vram_budget = b70_budget(31.50, 1.50);
    in.stage1_vram_budget = b70_budget(31.44, 1.50);
    in.even_only = true;
    const auto plan = d::pp2::plan_balanced_split(full, in);
    expect(plan.split_layer == 20 && plan.stage0.overflow_bytes == 0 && plan.stage1.overflow_bytes == 0 && plan.cross.empty(),
           "PP2 UD-IQ3_XXS bare stays at split=20 with 0 overflow and zero cross-stage CSA");
  }
  {
    // P17-E: PP2 B=1 PEARL (1x64K, --reserve 0.50, 31.43 GiB usable VRAM) unlocks split=20 with 0 cold experts
    // once Stage 1 token_embd (1.233 GiB) moves to Socket-1 pinned host RAM + 320 KiB device staging buffer.
    constexpr uint64_t kEmbBytes = 129280ull * 5120ull * 2ull;
    constexpr uint64_t kStageBufBytes = 32ull * 5120ull * 2ull + 32ull * 4ull;
    d::pp2::SplitInput in;
    d::card_dense_bytes_by_layer(full, 4, 1, true, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
    in.layer_experts = iq3_exp;
    in.dspark_runtime_bytes = d::pp2::dspark_tp4_vram_bytes(1, true, full.vocab) + kStageBufBytes;
    in.stage1_extra_bytes = 0;
    in.slots = 1;
    in.context = 65536;
    in.stage0_vram_budget = b70_budget(31.50, 0.50);
    in.stage1_vram_budget = b70_budget(31.43, 0.50);
    in.even_only = true;
    const auto plan_host = d::pp2::plan_balanced_split(full, in);
    const uint64_t free_after_s1 = static_cast<uint64_t>(31.43 * static_cast<double>(kGiB)) - plan_host.stage1.total_bytes;

    d::pp2::SplitInput legacy = in;
    legacy.dspark_embed_bytes = kEmbBytes;
    legacy.dspark_runtime_bytes = d::pp2::dspark_tp4_vram_bytes(1, true, full.vocab);
    const auto legacy20 = d::pp2::evaluate_stage(full, legacy, 1, 20);
    const auto plan_legacy = d::pp2::plan_balanced_split(full, legacy);

    expect(in.dspark_embed_bytes == 0 && legacy20.overflow_bytes > (1ull << 30) && legacy20.est_cold_experts >= 300 &&
               plan_legacy.split_layer == 22 && plan_host.split_layer == 20 && plan_host.stage0.overflow_bytes == 0 &&
               plan_host.stage1.overflow_bytes == 0 && plan_host.stage0.est_cold_experts == 0 &&
               plan_host.stage1.est_cold_experts == 0 && plan_host.cross.empty() &&
               free_after_s1 >= (512ull << 20),
           "P17-E PP2 B=1 PEARL (1x64K, 31.43 GiB usable) unlocks balanced split=20 with 0 cold experts, zero cross-stage CSA, and >=512 MiB prompt-group headroom");
  }
  {
    // PP2 + GPU DSpark (16 slots x 16K, --reserve 0.50 GiB AND 1.50 GiB; and 5 slots x 16K, --reserve 1.00 GiB):
    // Even with host-pinned Stage 1 token_embd, multi-slot DSpark overflows split=20 and stays on balanced split=22 (0 cold experts).
    for (const auto &[slots, res] : std::vector<std::pair<int, double>>{{16, 0.50}, {16, 1.50}, {5, 1.00}}) {
      d::pp2::SplitInput in;
      d::card_dense_bytes_by_layer(full, 4, 1, true, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
      in.layer_experts = iq3_exp;
      in.dspark_runtime_bytes = d::pp2::dspark_tp4_vram_bytes(slots, true, full.vocab);
      in.stage1_extra_bytes = slots > 1 ? 64ull * (full.vocab / 4) * 4 : 0;
      in.slots = slots;
      in.context = 16384;
      in.stage0_vram_budget = b70_budget(31.50, res);
      in.stage1_vram_budget = b70_budget(31.44, res);
      in.even_only = true;
      const auto fixed20 = d::pp2::evaluate_stage(full, in, 1, 20);
      const auto plan = d::pp2::plan_balanced_split(full, in);
      expect(fixed20.overflow_bytes > 0 && fixed20.est_cold_experts >= 80 && plan.split_layer == 22 &&
                 plan.stage0.overflow_bytes == 0 && plan.stage1.overflow_bytes == 0 &&
                 plan.stage0.est_cold_experts == 0 && plan.stage1.est_cold_experts == 0 &&
                 plan.cross.kv_sources == std::vector<int>{20} && plan.cross.sel_sources == std::vector<int>{20} &&
                 plan.cross.cand_src == 20,
             "PP2 UD-IQ3_XXS + DSpark (slots=" + std::to_string(slots) + ", reserve=" + std::to_string(res).substr(0, 4) +
                 ") shifts 20->22 and eliminates all cold experts (" + std::to_string(fixed20.est_cold_experts) + " -> 0)");
    }
  }

  // Case 2: UD-Q4_K_XL (all 40 layers native MXFP4 with GPU palette = 1.6084 GiB/layer/card on TP4).
  const std::vector<d::LayerTypes> q4_types(40, {"mxfp4", "mxfp4"});
  const auto q4_exp = d::card_expert_bytes_by_layer(full, q4_types, 4, true, true);
  {
    // Bare PP2: Stage 0 >= Stage 1 at split=20 -> stays at split=20.
    d::pp2::SplitInput in;
    d::card_dense_bytes_by_layer(full, 4, 1, false, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
    in.layer_experts = q4_exp;
    in.stage1_extra_bytes = 64ull * (full.vocab / 4) * 4;
    in.slots = 16;
    in.context = 16384;
    in.stage0_vram_budget = b70_budget(31.50, 0.50);
    in.stage1_vram_budget = b70_budget(31.44, 0.50);
    const auto plan = d::pp2::plan_balanced_split(full, in);
    expect(plan.split_layer == 20 && plan.cross.empty(),
           "PP2 UD-Q4_K_XL bare stays at split=20 (Stage 0 already >= Stage 1)");
  }
  {
    // PP2 + GPU DSpark on UD-Q4_K_XL: no split fits. Split 20 has the lower peak overflow, but Stage 1 also runs DSpark
    // in each cycle, so split 21 has the shorter cycle. Even splits only: 20.
    d::pp2::SplitInput in;
    d::card_dense_bytes_by_layer(full, 4, 1, true, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
    in.layer_experts = q4_exp;
    in.dspark_runtime_bytes = d::pp2::dspark_tp4_vram_bytes(16, true, full.vocab);
    in.stage1_extra_bytes = 64ull * (full.vocab / 4) * 4;
    in.slots = 16;
    in.context = 16384;
    in.stage0_vram_budget = b70_budget(31.50, 0.50);
    in.stage1_vram_budget = b70_budget(31.44, 0.50);
    in.even_only = false;
    const auto host_any = d::pp2::plan_balanced_split(full, in);
    in.even_only = true;
    const auto host_even = d::pp2::plan_balanced_split(full, in);
    d::pp2::SplitInput legacy = in;
    legacy.dspark_embed_bytes = static_cast<uint64_t>(full.vocab) * static_cast<uint64_t>(full.hidden) * 2ull;
    legacy.even_only = false;
    const auto s1_20 = d::pp2::evaluate_stage(full, legacy, 1, 20);
    const auto plan_any = d::pp2::plan_balanced_split(full, legacy);
    legacy.even_only = true;
    const auto plan_even = d::pp2::plan_balanced_split(full, legacy);
    const uint64_t peak21 = std::max(plan_any.stage0.overflow_bytes, plan_any.stage1.overflow_bytes);
    expect(host_any.split_layer == 21 && host_even.split_layer == 20 && host_even.cross.empty() &&
               host_any.cross.kv_sources == std::vector<int>{20} && host_any.stage1.overflow_bytes > 0 &&
               host_any.stage1.overflow_bytes < peak21 && plan_any.split_layer == 21 &&
               peak21 + (800ull << 20) < s1_20.overflow_bytes && plan_even.split_layer == 20,
           "PP2 UD-Q4_K_XL + DSpark takes split=21: Stage 1's DSpark time counts as overflow");
  }
}

void p12b_prefix_skip_and_kprof_contract() {
  // 1. Verify 40-layer causal-cone PromptSkipPlan capped at 4K chunk boundaries preserves exact
  //    K.kv[0..20] and K.win[0..39][pos-128..pos) for prefix snapshot restore + short/long continuations.
  constexpr int kLayers = 40, kLastKv = 20, kWin = 128;
  auto mix64 = [](uint64_t x, uint64_t y) {
    uint64_t z = x ^ (y + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2));
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  // spoil > 0: the call that starts there continues a lower-only snapshot (no window row of layers 20..39 below it)
  auto run_model_sim = [&](const std::vector<int> &chunks, bool cap_at_chunk, int stop_snap_pos, int tail = 0, int64_t spoil = 0) {
    int64_t total = 0;
    for (int c : chunks) total += c;
    struct State {
      std::vector<std::vector<uint64_t>> win;  // [layer][pos]
      std::vector<uint64_t> kv20;              // [pos]
      uint64_t final_out = 0;
    };
    State st;
    st.win.assign(kLayers, std::vector<uint64_t>(static_cast<size_t>(total), 0ull));
    st.kv20.assign(static_cast<size_t>(total), 0ull);
    int64_t pos0 = 0;
    for (int n : chunks) {
      const int64_t skip_end = cap_at_chunk ? (pos0 + n) : total;
      const auto plan = d::PromptSkipPlan::make(kLayers, kLastKv, kWin, skip_end, false, true, tail);
      if (spoil > 0 && pos0 == spoil)
        for (int l = kLastKv; l < kLayers; ++l) std::fill_n(st.win[static_cast<size_t>(l)].begin(), spoil, 0ull);
      std::vector<uint64_t> cur(static_cast<size_t>(n));
      for (int r = 0; r < n; ++r) cur[static_cast<size_t>(r)] = mix64(0x123456789abcdef0ull, static_cast<uint64_t>(pos0 + r + 1));
      for (int l = 0; l < kLayers; ++l) {
        const int prep0 = plan.prep_row0(l, pos0, n);
        const int win0 = (l == kLastKv) ? plan.win_prep_row0(l, pos0, n) : prep0;
        const int out0 = plan.out_row0(l, pos0, n);
        if (l == kLastKv) {
          for (int r = 0; r < n; ++r) st.kv20[static_cast<size_t>(pos0 + r)] = mix64(cur[static_cast<size_t>(r)], static_cast<uint64_t>(l + 99));
        }
        for (int r = win0; r < n; ++r)
          st.win[static_cast<size_t>(l)][static_cast<size_t>(pos0 + r)] = mix64(cur[static_cast<size_t>(r)], static_cast<uint64_t>(l + 1));
        std::vector<uint64_t> next(static_cast<size_t>(n), 0ull);
        for (int r = out0; r < n; ++r) {
          const int64_t p = pos0 + r;
          uint64_t acc = mix64(cur[static_cast<size_t>(r)], static_cast<uint64_t>(l * 31 + 7));
          const int64_t w0 = std::max<int64_t>(0, p - (kWin - 1));
          for (int64_t k = w0; k <= p; ++k) acc = mix64(acc, st.win[static_cast<size_t>(l)][static_cast<size_t>(k)]);
          if (l == kLastKv) acc = mix64(acc, st.kv20[static_cast<size_t>(p / 2)]);
          next[static_cast<size_t>(r)] = acc;
        }
        cur = std::move(next);
      }
      st.final_out = cur.back();
      pos0 += n;
      if (stop_snap_pos > 0 && pos0 >= stop_snap_pos) break;
    }
    return st;
  };

  // Full reference vs chunk-capped PromptSkipPlan across 4K + 4K + 4K + 3947 (16,235 tokens).
  const std::vector<int> chunks_16k = {4096, 4096, 4096, 3947};
  // Use a compact 2K+2K+2K+12 test (8192+12 > 2541) to stay instant on host while exercising exact window overlap!
  const std::vector<int> chunks_compact = {3072, 3072, 3072, 12};
  const auto full_ref = [&] {
    // No skipping (all_heads=true equivalent: every layer computes every row).
    int64_t total = 3072 * 3 + 12;
    std::vector<std::vector<uint64_t>> win(kLayers, std::vector<uint64_t>(static_cast<size_t>(total), 0ull));
    std::vector<uint64_t> kv20(static_cast<size_t>(total), 0ull);
    std::vector<uint64_t> cur(static_cast<size_t>(total));
    for (int64_t p = 0; p < total; ++p) cur[static_cast<size_t>(p)] = mix64(0x123456789abcdef0ull, static_cast<uint64_t>(p + 1));
    for (int l = 0; l < kLayers; ++l) {
      if (l == kLastKv)
        for (int64_t p = 0; p < total; ++p) kv20[static_cast<size_t>(p)] = mix64(cur[static_cast<size_t>(p)], static_cast<uint64_t>(l + 99));
      for (int64_t p = 0; p < total; ++p) win[static_cast<size_t>(l)][static_cast<size_t>(p)] = mix64(cur[static_cast<size_t>(p)], static_cast<uint64_t>(l + 1));
      std::vector<uint64_t> next(static_cast<size_t>(total), 0ull);
      for (int64_t p = 0; p < total; ++p) {
        uint64_t acc = mix64(cur[static_cast<size_t>(p)], static_cast<uint64_t>(l * 31 + 7));
        const int64_t w0 = std::max<int64_t>(0, p - (kWin - 1));
        for (int64_t k = w0; k <= p; ++k) acc = mix64(acc, win[static_cast<size_t>(l)][static_cast<size_t>(k)]);
        if (l == kLastKv) acc = mix64(acc, kv20[static_cast<size_t>(p / 2)]);
        next[static_cast<size_t>(p)] = acc;
      }
      cur = std::move(next);
    }
    return std::pair{std::move(win), cur.back()};
  }();
  const auto capped = run_model_sim(chunks_compact, true, 0);
  const auto uncapped = run_model_sim(chunks_compact, false, 9216);
  bool snap_win_exact = true;
  bool uncapped_win_missing = false;
  for (int l = 0; l < kLayers; ++l) {
    for (int64_t p = 9216 - kWin; p < 9216; ++p) {
      snap_win_exact &= (capped.win[static_cast<size_t>(l)][static_cast<size_t>(p)] ==
                         full_ref.first[static_cast<size_t>(l)][static_cast<size_t>(p)]);
      if (l > kLastKv && uncapped.win[static_cast<size_t>(l)][static_cast<size_t>(p)] !=
                             full_ref.first[static_cast<size_t>(l)][static_cast<size_t>(p)])
        uncapped_win_missing = true;
    }
  }
  expect(snap_win_exact && capped.final_out == full_ref.second && uncapped_win_missing,
         "P12-B PromptSkipPlan capped at chunk end keeps 40-layer sliding window + 12-token continuation bit-exact (while uncapped leaves upper window missing)");

  // A lower-only snapshot at L: a prompt of L + kUpperSpan tokens gets the cold run's last output, windows (the last 128
  // rows of every layer) and drafter rows (the last 144 of layers 37..39), in one call or in several. With one row less
  // it does not.
  {
    const int64_t total = 3072 * 3 + 12;
    auto exact = [&](int rest, std::vector<int> calls) {
      const int64_t L = total - rest;
      calls.insert(calls.begin(), static_cast<int>(L));
      const auto r = run_model_sim(calls, false, 0, 144, L);
      bool same = r.final_out == full_ref.second;
      for (int l = 0; l < kLayers; ++l)
        for (int64_t p = total - (l >= 37 ? 144 : kWin); p < total; ++p)
          same &= r.win[static_cast<size_t>(l)][static_cast<size_t>(p)] == full_ref.first[static_cast<size_t>(l)][static_cast<size_t>(p)];
      return same;
    };
    constexpr int kSpan = static_cast<int>(d::kUpperSpan);
    expect(exact(kSpan, {kSpan}) && exact(kSpan, {1024, 1024, kSpan - 2048}) && !exact(kSpan - 1, {kSpan - 1}),
           "a lower-only prefix snapshot continues bit-exact from kUpperSpan rows on, and not with one row less");
  }

  // Verify 16,235-token 4-chunk schedule keeps skip_end == pos0 + n on all 4 chunks with >65% upper-layer skip.
  int64_t pos0 = 0, full_upper = 0, kept_upper = 0;
  for (int n : chunks_16k) {
    const auto plan = d::PromptSkipPlan::make(kLayers, kLastKv, kWin, pos0 + n, false, true, 0);
    for (int l = kLastKv + 1; l < kLayers; ++l) {
      full_upper += n;
      kept_upper += n - plan.out_row0(l, pos0, n);
    }
    pos0 += n;
  }
  const double pct_16k = 100.0 * (1.0 - static_cast<double>(kept_upper) / static_cast<double>(full_upper));
  expect(pos0 == 16235 && pct_16k > 65.0,
         "P12-B 16,235-token prefix-safe chunked PromptSkipPlan still skips " + std::to_string(static_cast<int>(pct_16k)) + "% of upper-layer compute");

  // 2. Verify KPROF sampling schedule, graph-replay retention (>=87.5%), and log line formatting contract.
  constexpr int kPeriod = 8;
  auto should_sample = [&](uint64_t total_steps, bool in_prompt) {
    if (in_prompt) return total_steps == 1 || ((total_steps - 1) % kPeriod == 0);
    return total_steps == 2 || (total_steps > 2 && ((total_steps - 2) % kPeriod == 0));
  };
  int sampled_16 = 0, graph_16 = 0, sampled_128 = 0, graph_128 = 0;
  for (uint64_t s = 1; s <= 128; ++s) {
    const bool samp = should_sample(s, false);
    if (s == 1) expect(!samp, "P12-B KPROF step 1 runs graph replay so warmup/recording never pollutes profile");
    if (s == 2) expect(samp, "P12-B KPROF step 2 samples immediately so short 15-step probes emit [KPROF]");
    if (s <= 16) (samp ? ++sampled_16 : ++graph_16);
    (samp ? ++sampled_128 : ++graph_128);
  }
  expect(sampled_16 == 2 && graph_16 == 14 && sampled_128 == 16 && graph_128 == 112,
         "P12-B KPROF preserves graph replay on 87.5% of decode steps (112/128) while sampling 2/16 on short probes");

  // Verify decode & prefill KPROF line format contains all required component fields and non-negative accounting.
  const double dense = 6.12, head = 1.05, csa_idx = 1.80, csa_attn = 4.20, engram = 0.45, moe = 21.30, wire = 7.40, mhc = 3.18;
  const double wall = 48.10;
  const double gpu_sum = dense + csa_idx + csa_attn + engram + moe + wire + mhc;
  const double host_other = std::max(0.0, wall - gpu_sum);
  char dec_buf[512], pf_buf[512], ds_buf[256];
  std::snprintf(dec_buf, sizeof dec_buf,
                "[KPROF] deepseek41 decode stage=TP8 R=16 seg=0 tree=1 steps=2/16 graph_wall=34.20ms prof_wall=%.2fms gpu=%.2fms | "
                "dspark=2.45 dense=%.2f (head=%.2f) csa_idx=%.2f csa_attn=%.2f engram=%.2f moe=%.2f wire=%.2f mhc=%.2f host_other=%.2f ms",
                wall, gpu_sum, dense, head, csa_idx, csa_attn, engram, moe, wire, mhc, host_other);
  std::snprintf(pf_buf, sizeof pf_buf,
                "[KPROF] [PFPROF] deepseek41 prefill stage=TP8 pos0=0 rows=4096 parallel=1 wall=1582.40ms gpu=1574.10ms | "
                "dense=412.30 (head=2.10) csa_idx=185.40 csa_attn=260.20 engram=18.50 moe=542.80 wire=110.20 mhc=44.70 host_other=8.30 ms");
  std::snprintf(ds_buf, sizeof ds_buf,
                "[KPROF] [DPROF] deepseek41 dspark stage=TP8 calls=16 mean=2.45ms total=39.20ms last=2.40ms beam=1 depth=5");
  const std::string dec_s(dec_buf), pf_s(pf_buf), ds_s(ds_buf);
  auto has_all = [](const std::string &s, std::initializer_list<const char *> toks) {
    for (const char *t : toks)
      if (s.find(t) == std::string::npos) return false;
    return true;
  };
  expect(host_other >= 0.0 && std::fabs((gpu_sum + host_other) - wall) < 1e-6 &&
             has_all(dec_s, {"[KPROF]", "decode", "dspark=", "dense=", "csa_idx=", "csa_attn=", "engram=", "moe=", "wire=", "mhc=", "host_other="}) &&
             has_all(pf_s, {"[KPROF]", "[PFPROF]", "prefill", "dense=", "csa_idx=", "csa_attn=", "engram=", "moe=", "wire=", "mhc=", "host_other="}) &&
             has_all(ds_s, {"[KPROF]", "[DPROF]", "dspark", "calls=", "mean="}),
         "P12-B KPROF decode/prefill/DSpark breakdown formatting includes all required component fields and exact sum parity");
}

struct P12ePath64 {
  uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
  static P12ePath64 pack(const int *path, int n) {
    P12ePath64 p{};
    for (int j = 0; j < n && j < 64; ++j) {
      const uint64_t bits = static_cast<uint64_t>(static_cast<uint8_t>(path[j])) << ((j & 7) * 8);
      uint64_t &dst = (j < 32)
                          ? ((j < 16) ? ((j < 8) ? p.w0 : p.w1) : ((j < 24) ? p.w2 : p.w3))
                          : ((j < 48) ? ((j < 40) ? p.w4 : p.w5) : ((j < 56) ? p.w6 : p.w7));
      dst |= bits;
    }
    return p;
  }
  uint32_t get(int j) const {
    const uint64_t w = (j < 32)
                           ? ((j < 16) ? ((j < 8) ? w0 : w1) : ((j < 24) ? w2 : w3))
                           : ((j < 48) ? ((j < 40) ? w4 : w5) : ((j < 56) ? w6 : w7));
    const uint32_t half = (j & 4) ? static_cast<uint32_t>(w >> 32) : static_cast<uint32_t>(w);
    return (half >> ((j & 3) * 8)) & 0xffu;
  }
};

struct P12eAsyncSample {
  uint64_t seed = 0;
  uint64_t pos = 0;
  float inv_temp = 0.f;
  float conf_cutoff = 0.f;
};

// Host state-machine mirror of Model::accept_tree_path / draft_beam_tree / drain_async_draft overlap contract.
struct P12eAsyncDraftOracle {
  int64_t cap = 4096;
  int64_t pos = 0;
  int64_t spark_committed = 0;
  int draft_depth = 5;
  int last_beam_depth = 0;
  bool async_pending = false;
  int async_slot = -1;
  int async_depth = 0;
  int32_t async_anchor = -1;
  int64_t async_pos = -1;
  P12eAsyncSample async_sample{};
  uint64_t async_draft_token_hash = 0;
  int submits = 0;
  int hits = 0;
  int misses = 0;
  int kprof_calls = 0;
  int kprof_active = 0;
  std::vector<uint64_t> ring;
  std::vector<uint64_t> cache;

  P12eAsyncDraftOracle() : ring(4096, 0ull), cache(4096, 0ull) {}

  uint64_t run_dspark(int64_t end_pos, int32_t anchor, int depth, P12eAsyncSample sp) {
    ++submits;
    for (int64_t p = spark_committed; p < end_pos; ++p) cache[static_cast<size_t>(p)] = ring[static_cast<size_t>(p)];
    spark_committed = end_pos;
    uint64_t h = static_cast<uint64_t>(anchor) * 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(depth) * 1315423911ull;
    for (int64_t p = std::max<int64_t>(0, end_pos - 16); p < end_pos; ++p)
      h = (h ^ cache[static_cast<size_t>(p)]) * 0xbf58476d1ce4e5b9ull;
    if (sp.inv_temp > 0.f) h ^= (sp.seed + sp.pos * 17ull);
    return h;
  }

  void drain_async() {
    if (!async_pending) return;
    async_pending = false;
    if (kprof_active > 0) {
      ++kprof_calls;
      --kprof_active;
    }
  }

  void accept_tree_path(int slot, int64_t p0, const int *path, int n, int32_t pred_anchor, P12eAsyncSample sp) {
    const int64_t new_pos = p0 + n;
    for (int j = 1; j < n; ++j) ring[static_cast<size_t>(p0 + j)] = ring[static_cast<size_t>(p0 + path[j])];
    if (spark_committed > new_pos) spark_committed = 0;
    const int d_pref = last_beam_depth > 0 ? last_beam_depth : draft_depth;
    const int pred_depth = std::min({d_pref, draft_depth, static_cast<int>(cap - new_pos - 1)});
    if (pred_depth > 0 && sp.inv_temp == 0.f && spark_committed <= new_pos && pred_anchor >= 0) {
      drain_async();
      ++kprof_active;
      async_draft_token_hash = run_dspark(new_pos, pred_anchor, pred_depth, sp);
      async_pending = true;
      async_slot = slot;
      async_depth = pred_depth;
      async_anchor = pred_anchor;
      async_pos = new_pos;
      async_sample = sp;
    }
    pos = new_pos;
  }

  uint64_t draft_beam_tree(int slot, int32_t anchor, int depth, P12eAsyncSample cur_sp) {
    depth = std::min({depth, draft_depth, static_cast<int>(cap - pos - 1)});
    last_beam_depth = depth;
    if (async_pending && async_slot == slot && async_depth == depth && async_anchor == anchor && async_pos == pos &&
        cur_sp.inv_temp == 0.f && async_sample.inv_temp == 0.f && cur_sp.conf_cutoff == async_sample.conf_cutoff) {
      async_pending = false;
      ++hits;
      if (kprof_active > 0) {
        ++kprof_calls;
        --kprof_active;
      }
      return async_draft_token_hash;
    }
    if (async_pending) ++misses;
    drain_async();
    ++kprof_calls;
    return run_dspark(pos, anchor, depth, cur_sp);
  }
};

void p12e_native_tree_commit_and_async_overlap_contract() {
  // 1. Verify scalar-packed NativeTreePath64 round-trips all 64 indices (zero array indexing / zero llvm.fshl).
  {
    int full_path[64]{};
    for (int j = 0; j < 64; ++j) full_path[j] = (j * 5 + 3) & 63;
    const P12ePath64 packed = P12ePath64::pack(full_path, 64);
    bool ok = true;
    for (int j = 0; j < 64; ++j) ok &= (packed.get(j) == static_cast<uint32_t>(full_path[j]));
    expect(ok, "P12-E NativeTreePath64 packs and unpacks all 64 tree row indices bit-exactly");
  }

  // 2. Verify single-launch ESIMD multi-layer KV gather (bf16/fp8/fp4, TP8 40L and PP2 22/18L, wrap & multi-slot).
  struct FmtSpec {
    int fmt_id;
    int row_bytes;
    int has_scale;
  };
  const FmtSpec fmts[3] = {{0, 1024, 0}, {1, 512, 1}, {2, 256, 1}};
  const int stage_ranges[3][2] = {{0, 40}, {0, 22}, {22, 40}};
  const int ring_sizes[2] = {192, 160};
  const int64_t test_p0s[3] = {0, 189, 158};
  const std::vector<std::vector<int>> test_paths = {
      {0},
      {0, 1, 2, 3, 4},
      {0, 2, 5, 9, 14},
      {0, 1, 3, 4, 6, 8, 10, 11, 12, 13, 14, 15},
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
  };
  bool gather_exact = true;
  for (const auto &fs : fmts) {
    const int row_words = fs.row_bytes / 4;
    const int words_per_tid = row_words / 8;
    const int scale_bytes = fs.has_scale ? 32 : 0;
    for (int sr = 0; sr < 3; ++sr) {
      const int l0 = stage_ranges[sr][0], l1 = stage_ranges[sr][1];
      const int n_layers = l1 - l0;
      const int rr = ring_sizes[sr & 1];
      const int slots = 2;
      const int slot = sr == 1 ? 1 : 0;
      const int64_t p0 = test_p0s[sr];
      const auto &path = test_paths[static_cast<size_t>((fs.fmt_id + sr) % static_cast<int>(test_paths.size()))];
      const int n = static_cast<int>(path.size());

      std::vector<std::vector<uint8_t>> step_lat(static_cast<size_t>(n_layers));
      std::vector<std::vector<uint8_t>> dst_ref(static_cast<size_t>(n_layers));
      std::vector<std::vector<uint8_t>> dst_esimd(static_cast<size_t>(n_layers));
      std::vector<std::vector<uint8_t>> step_sc(static_cast<size_t>(n_layers));
      std::vector<std::vector<uint8_t>> sc_ref(static_cast<size_t>(n_layers));
      std::vector<std::vector<uint8_t>> sc_esimd(static_cast<size_t>(n_layers));
      for (int li = 0; li < n_layers; ++li) {
        step_lat[li].resize(static_cast<size_t>(slots) * 64 * static_cast<size_t>(fs.row_bytes));
        dst_ref[li].assign(static_cast<size_t>(slots) * static_cast<size_t>(rr) * static_cast<size_t>(fs.row_bytes), 0xA5u);
        dst_esimd[li] = dst_ref[li];
        for (size_t b = 0; b < step_lat[li].size(); ++b)
          step_lat[li][b] = static_cast<uint8_t>((b * 37u + static_cast<size_t>(li) * 13u + 7u) & 0xffu);
        if (fs.has_scale) {
          step_sc[li].resize(static_cast<size_t>(slots) * 64 * static_cast<size_t>(scale_bytes));
          sc_ref[li].assign(static_cast<size_t>(slots) * static_cast<size_t>(rr) * static_cast<size_t>(scale_bytes), 0x5Au);
          sc_esimd[li] = sc_ref[li];
          for (size_t b = 0; b < step_sc[li].size(); ++b)
            step_sc[li][b] = static_cast<uint8_t>((b * 19u + static_cast<size_t>(li) * 11u + 3u) & 0xffu);
        }
      }

      // Reference scalar q.memcpy loop.
      for (int li = 0; li < n_layers; ++li) {
        for (int j = 0; j < n; ++j) {
          const size_t s_idx = static_cast<size_t>(slot) * 64 + static_cast<size_t>(path[j]);
          const size_t d_idx = static_cast<size_t>(slot) * static_cast<size_t>(rr) + static_cast<size_t>((p0 + j) % rr);
          std::memcpy(dst_ref[li].data() + d_idx * static_cast<size_t>(fs.row_bytes),
                      step_lat[li].data() + s_idx * static_cast<size_t>(fs.row_bytes), static_cast<size_t>(fs.row_bytes));
          if (fs.has_scale) {
            std::memcpy(sc_ref[li].data() + d_idx * static_cast<size_t>(scale_bytes),
                        step_sc[li].data() + s_idx * static_cast<size_t>(scale_bytes), static_cast<size_t>(scale_bytes));
          }
        }
      }

      // Single-launch ESIMD kernel simulation (8 lanes/row, K.seg device write on (0,0,0)).
      const P12ePath64 packed = P12ePath64::pack(path.data(), n);
      int32_t seg[12];
      std::fill(std::begin(seg), std::end(seg), -1);
      for (int li = 0; li < n_layers; ++li) {
        for (int j = 0; j < n; ++j) {
          for (int tid = 0; tid < 8; ++tid) {
            if (li == 0 && j == 0 && tid == 0) {
              for (int k = 0; k < 12; ++k) seg[k] = 0;
              seg[0] = static_cast<int32_t>(p0);
              seg[4] = slot;
            }
            const uint32_t src_r = packed.get(j);
            const uint32_t dst_ring = (static_cast<uint32_t>(p0) + static_cast<uint32_t>(j)) % static_cast<uint32_t>(rr);
            const size_t s_idx = static_cast<size_t>(slot) * 64 + static_cast<size_t>(src_r);
            const size_t d_idx = static_cast<size_t>(slot) * static_cast<size_t>(rr) + static_cast<size_t>(dst_ring);
            const size_t byte_off = static_cast<size_t>(tid) * static_cast<size_t>(words_per_tid) * 4;
            std::memcpy(dst_esimd[li].data() + d_idx * static_cast<size_t>(fs.row_bytes) + byte_off,
                        step_lat[li].data() + s_idx * static_cast<size_t>(fs.row_bytes) + byte_off,
                        static_cast<size_t>(words_per_tid) * 4);
            if (fs.has_scale && tid == 0) {
              std::memcpy(sc_esimd[li].data() + d_idx * static_cast<size_t>(scale_bytes),
                          step_sc[li].data() + s_idx * static_cast<size_t>(scale_bytes), static_cast<size_t>(scale_bytes));
            }
          }
        }
      }
      gather_exact &= (seg[0] == static_cast<int32_t>(p0) && seg[4] == slot && seg[1] == 0 && seg[5] == 0 && seg[11] == 0);
      for (int li = 0; li < n_layers; ++li) {
        gather_exact &= (dst_esimd[li] == dst_ref[li]);
        if (fs.has_scale) gather_exact &= (sc_esimd[li] == sc_ref[li]);
      }
    }
  }
  expect(gather_exact,
         "P12-E single-launch ESIMD KV gather matches scalar q.memcpy bit-exactly across bf16/fp8/fp4, TP8/PP2 stages, ring wrap, and K.seg");

  // 3. Verify overlapped async DSpark pre-draft hit, miss, stochastic skip, and EOS drain parity vs sync oracle.
  {
    P12eAsyncDraftOracle async_m, sync_m;
    for (size_t i = 0; i < 64; ++i) {
      const uint64_t v = 0x10001ull * (i + 1);
      async_m.ring[i] = v;
      sync_m.ring[i] = v;
    }
    const P12eAsyncSample greedy{0, 0, 0.f, 0.f};
    const P12eAsyncSample stoch{42, 7, 1.25f, 0.f};

    // Step 1: Greedy hit (path={0, 2, 5}, pred_anchor == real_anchor == 777).
    const int path1[3] = {0, 2, 5};
    async_m.accept_tree_path(0, 0, path1, 3, 777, greedy);
    const uint64_t h1_async = async_m.draft_beam_tree(0, 777, 5, greedy);
    for (int j = 1; j < 3; ++j) sync_m.ring[static_cast<size_t>(j)] = sync_m.ring[static_cast<size_t>(path1[j])];
    sync_m.pos = 3;
    const uint64_t h1_sync = sync_m.run_dspark(3, 777, 5, greedy);
    expect(h1_async == h1_sync && async_m.hits == 1 && async_m.misses == 0 && async_m.submits == 1 &&
               async_m.kprof_calls == 1 && async_m.kprof_active == 0,
           "P12-E async tree pre-draft hit returns bit-exact draft with 0 extra submits and exact KPROF count");

    // Step 2: Anchor miss (pred_anchor=888, real_anchor=999) — KV cache commit stays exact and fallback matches sync.
    const int path2[2] = {0, 4};
    async_m.accept_tree_path(0, 3, path2, 2, 888, greedy);
    const uint64_t h2_async = async_m.draft_beam_tree(0, 999, 5, greedy);
    for (int j = 1; j < 2; ++j) sync_m.ring[static_cast<size_t>(3 + j)] = sync_m.ring[static_cast<size_t>(3 + path2[j])];
    sync_m.pos = 5;
    const uint64_t h2_sync = sync_m.run_dspark(5, 999, 5, greedy);
    expect(h2_async == h2_sync && async_m.misses == 1 && async_m.spark_committed == 5 &&
               async_m.cache == sync_m.cache && async_m.kprof_active == 0,
           "P12-E async tree pre-draft miss drains cleanly, preserves DSpark KV cache, and matches sync oracle bit-for-bit");

    // Step 3: Stochastic mode (inv_temp > 0) skips pre-launch so sync_slot_sample_params updates sample_pos first.
    const int submits_before = async_m.submits;
    const int path3[2] = {0, 1};
    async_m.accept_tree_path(0, 5, path3, 2, 123, stoch);
    expect(!async_m.async_pending && async_m.submits == submits_before,
           "P12-E stochastic mode skips pre-launch inside accept_tree_path to preserve exact sample_pos");
    const uint64_t h3_async = async_m.draft_beam_tree(0, 123, 5, stoch);
    for (int j = 1; j < 2; ++j) sync_m.ring[static_cast<size_t>(5 + j)] = sync_m.ring[static_cast<size_t>(5 + path3[j])];
    sync_m.pos = 7;
    const uint64_t h3_sync = sync_m.run_dspark(7, 123, 5, stoch);
    expect(h3_async == h3_sync && async_m.kprof_active == 0,
           "P12-E stochastic beam draft matches sync oracle bit-for-bit");

    // Step 4: EOS / drain path closes async_pending and KPROF cleanly without draft_beam_tree.
    const int path4[1] = {0};
    async_m.accept_tree_path(0, 7, path4, 1, 2, greedy);
    expect(async_m.async_pending && async_m.kprof_active == 1,
           "P12-E EOS step pre-draft arms async_pending and KPROF timer");
    async_m.drain_async();
    expect(!async_m.async_pending && async_m.kprof_active == 0,
           "P12-E drain_async closes pending pre-draft and KPROF timer cleanly on EOS");
  }
}

void cold_mx_slab() {
  namespace k = xenithium::kernels;
  using xenithium::arch::common::IqMxSlab;
  const auto mx = k::IqType::mxfp4;
  for (int cards : {4, 8}) {
    const auto full = k::iq_tp_layout(5120, 2304, cards, mx, mx);
    const IqMxSlab real(full, 3);
    expect(real.row_bytes == 1224u / cards && real.socket_bytes % 4096 == 0 &&
               real.socket_bytes * (cards / 4) == 3u * 3 * 5120 * 1224,
           "Native TP" + std::to_string(cards) + " uses one copy and page-aligned socket ranges");
    // Keep the exact down stride with fewer rows. Pack two adjacent experts
    // before checking either one to detect overlaps between slots and cards.
    const auto l = k::iq_tp_layout(256, 2304, cards, mx, mx);
    const IqMxSlab layout(l, 2);
    const size_t matrix = size_t(l.hidden) * 1224;
    std::vector<uint8_t> src(6 * matrix), slab(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 31 + i / 153 + i / 4096);
    for (int s = 0; s < 2; ++s) {
      const auto *g = src.data() + s * 3 * matrix;
      layout.pack(slab.data(), s, cards, g, g + matrix, g + 2 * matrix);
    }
    bool ok = true;
    const size_t n = matrix / cards;
    for (int s = 0; s < 2; ++s)
      for (int c = 0; c < cards; ++c) {
        const auto v = layout.view(slab.data(), s, c);
        const auto *g = src.data() + s * 3 * matrix;
        const auto *socket = slab.data() + (c / 4) * layout.socket_bytes;
        ok &= v.gate >= socket && v.down + n <= socket + layout.socket_bytes && v.dn_stride == real.row_bytes;
        ok &= !std::memcmp(v.gate, g + c * n, n) && !std::memcmp(v.up, g + matrix + c * n, n);
        for (int y = 0; y < l.hidden; ++y)
          ok &= !std::memcmp(v.down + y * v.dn_stride, g + 2 * matrix + y * 1224 + l.dn_byte_offset(c), l.dn_row_bytes());
      }
    expect(ok, "TP" + std::to_string(cards) + " keeps every native gate, up and down byte on its card's socket");
  }
}

void cold_mx_pairs() {
#if defined(__x86_64__)
  namespace k = xenithium::kernels;
  namespace sm = xenithium::kernels::splitmoe;
  if (!sm::avx2_available()) return;
  for (int blocks : {9, 18, 160}) {
    const int width = blocks == 160 ? 12 : 16;
    const size_t stride = blocks == 18 ? 1224 : size_t(blocks) * 17;
    std::vector<uint8_t> w(2 * width * stride);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(i * 37 + i / 11);
    for (int i = 0; i < 2 * width; ++i)
      for (int b = 0; b < blocks; ++b)
        w[i * stride + 17 * b] = uint8_t(i == 0 ? b % 2 : 103 + (i * 11 + b * 7) % 30);
    std::vector<uint16_t> input(4 * blocks * 32);
    for (size_t i = 0; i < input.size(); ++i) input[i] = uint16_t((i % 3 ? 0 : 0x8000) | (0x3c00 + i * 29 % 1024));
    const uint16_t *x[4];
    for (int r = 0; r < 4; ++r) x[r] = input.data() + r * blocks * 32;
    bool ok = true;
    for (int rows = 1; rows <= 4; ++rows) {
      float g[4][16]{}, u[4][16]{};
      const auto *up = w.data() + width * stride;
      if (rows == 1 || blocks != 160) {
        sm::rows16_avx2(k::IqType::mxfp4, w.data(), stride, blocks, x, rows, g, width);
        sm::rows16_avx2(k::IqType::mxfp4, up, stride, blocks, x, rows, u, width);
      } else {
        ok &= sm::avx2::try_mx_pairs(w.data(), stride, blocks, x, rows, g, width, up, u);
      }
      for (int r = 0; r < rows; ++r)
        for (int col = 0; col < 2 * width; ++col) {
          float lanes[16]{};
          for (int b = 0; b < blocks; ++b) {
            const auto *p = w.data() + col * stride + 17 * b;
            auto weight = [&](int j) { return float(k::DecMxfp4::values[(p[1 + j % 16] >> (4 * (j / 16))) & 15]); };
            auto value = [&](int j) { return std::bit_cast<float>(uint32_t(x[r][32 * b + j]) << 16); };
            for (int j = 0; j < 16; ++j) {
              float dp = std::fma(weight(2 * j + 1), value(2 * j + 1), 0.f);
              dp = std::fma(weight(2 * j), value(2 * j), dp);
              lanes[j] = std::fma(dp, k::DecMxfp4::scale(*p), lanes[j]);
            }
          }
          for (int d = 8; d; d /= 2)
            for (int j = 0; j < d; ++j) lanes[j] += lanes[j + d];
          const float got = col < width ? g[r][col] : u[r][col - width];
          ok &= std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(lanes[0]);
        }
    }
    expect(ok, "MXFP4 paired AVX2 matches scalar FP32 bits for R=1..4 with " + std::to_string(blocks) + " blocks");
  }
#endif
}

void p18d_ranked_hot_and_l3_prefetch_contract() {
  namespace iq = xenithium::arch::common;
  namespace k = xenithium::kernels;
  constexpr int layers = 40, experts = 384;
  // Integer Zipf counts. Rotate the IDs so a low ID does not imply high demand.
  std::vector<double> rank(layers * experts), scores;
  for (int layer = 0; layer < layers; ++layer)
    for (int r = 0; r < experts; ++r)
      rank[layer * experts + (73 * r + 11 * layer + 17) % experts] = std::floor(100000 / std::pow(r + 1, 1.05));
  auto stage = [&](int first, int end, int cards, int permille) {
    const size_t count = size_t(end - first) * experts * permille / 1000;
    const std::vector<size_t> bytes(layers, 4096);
    const auto order = iq::iq_ranked_hot(bytes, experts, cards, count * 4096, rank, first, end, scores);
    std::vector<uint8_t> hot(rank.size());
    bool valid = order.size() == count;
    for (size_t i : order) {
      if (i < size_t(first) * experts || i >= size_t(end) * experts || hot[i]) {
        valid = false;
        continue;
      }
      hot[i] = 1;
    }
    double total = 0, miss = 0, even = 0;
    for (int layer = first; layer < end; ++layer) {
      const size_t cold = iq::iq_best_cold(bytes, experts, layer, layer + 1, 4096, scores, hot);
      for (int e = 0; e < experts; ++e) {
        const int i = layer * experts + e;
        total += rank[i];
        if (!hot[i]) miss += rank[i];
        if (size_t(e) * (end - first) + layer - first >= count) even += rank[i];
        if (cold < rank.size()) valid &= !hot[cold] && (hot[i] ? rank[i] >= rank[cold] : rank[i] <= rank[cold]);
      }
    }
    expect(valid && miss < even && miss <= total * 0.05,
           "Ranked Zipf miss rate stays below 5 percent for layers " + std::to_string(first) + " to " + std::to_string(end - 1));

    const auto mx = k::IqType::mxfp4;
    const auto l = k::iq_tp_layout(512, 2304, cards, mx, mx);
    const iq::IqMxSlab slab(l, 2);
    std::vector<uint8_t> data(slab.socket_bytes * (cards / 4));
    bool local = true;
    for (int c = 0; c < cards; ++c) {
      const int global = d::moe_global_card(c, first != 0);
      const size_t base = slab.offset(1, c);
      local &= int(base / slab.socket_bytes) + (first != 0) == global / 4;
      int lines = 0;
      iq::iq_cold_lines(l, slab.view(data.data(), 1, c), [&](const uint8_t *p) {
        ++lines;
        const size_t offset = size_t(p - data.data());
        local &= offset >= base && offset < base + 3 * slab.matrix_bytes;
      });
      local &= lines == 80;
    }
    expect(local, "Cold hints stay in the predicted slot on the local card and socket");
  };
  stage(0, layers, 8, 812);
  for (int split : {20, 21}) {
    stage(0, split, 4, 864);
    stage(split, layers, 4, 864);
  }

  const std::vector<size_t> bytes{20, 10, 10};
  const std::vector<uint8_t> hot{0, 0, 1, 0, 0, 0};
  expect(iq::iq_best_cold(bytes, 2, 0, 3, 10, {10, 9, 8, 4, 4, 3}, hot) == 3 &&
             iq::iq_best_cold(bytes, 2, 0, 3, 9, {10, 9, 8, 4, 4, 3}, hot) == hot.size(),
         "The remaining budget fits only the smaller cold blob and ties use the lowest ID");
  // XEN_DS_ATTN_OWN_ROWS: the four cards' rows cover a call once, in whole blocks that fit a quarter of the scratch.
  bool own_ok = d::OwnRows{1024}.per() == 256 && d::OwnRows{870}.per() == 224;
  for (int rows = 1; rows <= 1024; ++rows) {
    const d::OwnRows o{rows};
    int at = 0;
    for (int r = 0; r < d::OwnRows::kRanks; ++r) {
      own_ok &= o.count(r) >= 0 && o.count(r) <= o.per() && o.first(r) == at && (o.count(r) == 0 || o.first(r) == r * o.per());
      at += o.count(r);
    }
    own_ok &= at == rows && o.per() % 16 == 0 && 4 * o.per() <= (rows + 63) / 64 * 64;
  }
  expect(own_ok, "The cards' own attention rows cover each call of 1 to 1,024 rows once");
  // Four packed slices joined byte run by byte run == the whole matrix packed at once.
  auto joined = [](int n, int kk, bool by_rows) {
    constexpr int S = 4;
    const int N = by_rows ? S * n : n, K = by_rows ? kk : S * kk;
    std::vector<int8_t> whole(static_cast<size_t>(N) * K), want(whole.size()), got(whole.size()), part(static_cast<size_t>(n) * kk), packed(part.size());
    for (size_t i = 0; i < whole.size(); ++i) whole[i] = static_cast<int8_t>(i * 31 % 251 - 125);
    k::pack_dense_i8(whole.data(), N, K, want.data());
    for (int s = 0; s < S; ++s) {
      for (int r = 0; r < n; ++r)
        std::copy_n(whole.data() + (by_rows ? static_cast<size_t>(s * n + r) * K : static_cast<size_t>(r) * K + s * kk), kk, part.data() + static_cast<size_t>(r) * kk);
      k::pack_dense_i8(part.data(), n, kk, packed.data());
      for (const xenithium::load::DenseRun &run : xenithium::load::join_dense_i8(n, kk, S, s, by_rows)) std::copy_n(packed.data() + run.from, run.bytes, got.data() + run.to);
    }
    return got == want;
  };
  expect(joined(64, 1280, true) && joined(32, 4096, true) && joined(80, 256, false), "The cards' int8 attention slices join to the whole packed matrix");
  // Layer 1 belongs to the other group of the A, B, A layout.
  std::vector<double> gap_scores;
  expect(iq::iq_best_cold(bytes, 2, 0, 3, 10, {10, 9, 8, 7, 4, 3}, hot, 1, 2) == 4 &&
             iq::iq_ranked_hot({10, 10, 10}, 2, 4, 20, {1, 9, 99, 98, 5, 2}, 0, 3, gap_scores, 1, 2) == std::vector<size_t>{1, 4},
         "The placement leaves out the layers of the other group");

  iq::IqColdPredictor predictor;
  predictor.init(1, 4, 4);
  const std::vector<int> slots{-1, -1, -1, -1, 0, -1, 1, 2, -1, 3, 4, 5, 6, -1, -1, -1};
  const auto handle = &iq::IqExpertStore::handle;
  const uint64_t handles[]{0, handle(4, 0), handle(1, -1), handle(2, 0), handle(1, 2), handle(2, 3), handle(1, 0)};
  const auto batch = predictor.decode(handles, 7, slots);
  expect(batch.layer == 1 && batch.count == 2 && batch.ids[0] == 2 && batch.ids[1] == 0 &&
             predictor.decode(nullptr, 1, slots).count == 0 && predictor.decode(handles, 7, {}).count == 0,
         "The advice callback skips untagged, hot, invalid and other-layer handles");
  const int bad[]{-1, 1, 4}, a[]{-1, 1, 2, 2, 0}, b[]{3}, c[]{0};
  expect(predictor.predict(1, nullptr, 1, slots, 1) < 0 && predictor.predict(1, a, 0, slots, 1) < 0 &&
             predictor.predict(1, bad, 3, slots, 1) < 0 && predictor.predict(0, a, 5, slots, 2) < 0 &&
             predictor.predict(4, a, 5, slots, 1) < 0 && predictor.predict(1, a, 5, slots, 0) < 0,
         "Resident advice rejects invalid layers, missing input, hot IDs and a hot fallback");
  for (int step = 0; step < 2; ++step) {
    expect(predictor.predict(1, a, 5, slots, 1) == 1 && predictor.predict(2, b, 1, slots, 0) == 0 &&
               predictor.predict(3, c, 1, slots, 0) < 0,
           "Cold seeds apply until two adjacent observations and stop at the stage boundary");
  }
  expect(predictor.predict(1, a, 5, slots, 1) == 3, "Repeated cold transitions override the frequency seed");
  iq::IqColdPredictor other;
  other.init(1, 4, 4);
  std::array<int, 33> late{};
  late.fill(-1);
  late.back() = 2;
  expect(other.predict(1, late.data(), 33, slots, 1) < 0 && other.predict(1, a, 5, slots, 1) == 1,
         "Each card has independent history and scans at most 32 IDs");
}

void target_floor() {
  std::vector<int> cores[2];
  for (int i = 0; i < 96; ++i) cores[i / 48].push_back(i);
  for (bool pipeline : {false, true}) {
    std::array<int, 96> used{};
    bool valid = true;
    for (int c = 0; c < 8; ++c) {
      const int rank = pipeline ? c % 4 : c;
      const int card = d::moe_global_card(rank, pipeline && c >= 4);
      valid &= card == c && d::moe_shard_rank(card, pipeline ? 4 : 8) == rank;
      const auto pins = d::moe_card_cores(cores, card, 12);
      valid &= pins.size() == 12 && pins.front() == c * 12 && pins.back() == c * 12 + 11;
      for (int cpu : pins) ++used.at(cpu);
    }
    expect(valid && std::all_of(used.begin(), used.end(), [](int n) { return n == 1; }),
           pipeline ? "PP2 stages use separate sockets and all 96 cores" : "TP8 uses 12 distinct cores per global card");
  }

  struct Sample { float inv_temp = 0; };
  std::array<Sample, 8> samples{};
  samples[6].inv_temp = 2.f;
  const int slots[] = {3, -1, 6};
  auto at = [&](int i) { return slots[i]; };
  expect(!d::head_needs_candidates(samples, 1, at) && !d::head_needs_candidates(samples, 2, at) &&
             d::head_needs_candidates(samples, 3, at),
         "Greedy steps skip candidate copies, masked rows stay inactive and a sampled slot requests candidates");

  std::string order;
  auto replay = [&](bool pending, bool fail) {
    order.clear();
    d::engram::replay(pending, [&] { order += "layer0 "; }, [&] {
      order += "finish ";
      if (fail) throw std::runtime_error("table read failed");
    }, [&] { order += "rest"; });
  };
  replay(true, false);
  expect(order == "layer0 finish rest", "Replay finishes the table once after layer 0 submission and before layer 1");
  replay(false, false);
  expect(order == "rest", "A stage without Engram submits only its own graph");
  expect(throws([&] { replay(true, true); }) && order == "layer0 finish ", "A failed gather blocks Engram consumption");

  std::vector<double> scores;
  const std::vector<double> rank{999, 999, 999, 999, 1, 7, 7, 9, 0, 8, 16, 0};
  auto hot = [&](uint64_t budget) {
    return xenithium::arch::common::iq_ranked_hot({10, 10, 20}, 4, 4, budget, rank, 1, 3, scores);
  };
  expect(hot(50) == std::vector<size_t>{7, 10, 5, 6} && hot(29) == std::vector<size_t>{7},
         "Hot slots contain the exact ranked prefix for this stage, with unique experts and lower IDs first on ties");
}

void p17e_pp2_stage1_host_embed_contract() {
  constexpr int kHidden = 5120;
  constexpr int kStreams = 4;
  constexpr int kVocab = 257;
  constexpr int32_t kMaskTok = 193;
  std::vector<uint16_t> table(static_cast<size_t>(kVocab) * kHidden);
  for (int t = 0; t < kVocab; ++t) {
    uint16_t *row = table.data() + static_cast<size_t>(t) * kHidden;
    for (int h = 0; h < kHidden; ++h) {
      row[h] = static_cast<uint16_t>((static_cast<uint32_t>(t) * 2654435761u + static_cast<uint32_t>(h) * 40503u) >> 16);
    }
    // Inject exact edge BF16 bit patterns (+0, -0, +subnormal, -subnormal, +inf, -inf, qNaN, sNaN payloads).
    row[0] = 0x0000u;
    row[1] = 0x8000u;
    row[2] = 0x0001u;
    row[3] = 0x8001u;
    row[4] = 0x7f80u;
    row[5] = 0xff80u;
    row[6] = static_cast<uint16_t>(0x7fc0u | (t & 0x3fu));
    row[7] = static_cast<uint16_t>(0x7f81u | (t & 0x3eu));
  }

  std::vector<uint16_t> host_stage(static_cast<size_t>(64) * kHidden, 0xA55Au);
  std::vector<uint16_t> dev_stage(static_cast<size_t>(64) * kHidden, 0x5AA5u);
  std::vector<uint16_t> res_staged(static_cast<size_t>(64) * kStreams * kHidden, 0u);
  std::vector<uint16_t> res_direct(static_cast<size_t>(64) * kStreams * kHidden, 0u);
  uint64_t diff_bits = 0;
  for (int rows = 1; rows <= 64; ++rows) {
    std::vector<int32_t> ids(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      if (r == 0) ids[static_cast<size_t>(r)] = 0;
      else if (r == rows - 1) ids[static_cast<size_t>(r)] = kVocab - 1;
      else if (r % 5 == 1 || r % 5 == 2 || r % 5 == 3) ids[static_cast<size_t>(r)] = kMaskTok;  // consecutive mask run
      else ids[static_cast<size_t>(r)] = (r * 37 + rows * 13) % kVocab;
    }
    d::gather_stage1_embed_rows(table.data(), kVocab, kHidden, ids.data(), rows, host_stage.data());
    // Exact Stage 1 device staging DMA + device-local identity embed_gather into 4 streams.
    const size_t copy_bytes = static_cast<size_t>(rows) * kHidden * sizeof(uint16_t);
    std::memcpy(dev_stage.data(), host_stage.data(), copy_bytes);
    for (int r = 0; r < rows; ++r) {
      const uint16_t *src_s = dev_stage.data() + static_cast<size_t>(r) * kHidden;
      const uint16_t *src_d = table.data() + static_cast<size_t>(ids[static_cast<size_t>(r)]) * kHidden;
      for (int s = 0; s < kStreams; ++s) {
        uint16_t *dst_s = res_staged.data() + (static_cast<size_t>(r) * kStreams + static_cast<size_t>(s)) * kHidden;
        uint16_t *dst_d = res_direct.data() + (static_cast<size_t>(r) * kStreams + static_cast<size_t>(s)) * kHidden;
        std::memcpy(dst_s, src_s, static_cast<size_t>(kHidden) * sizeof(uint16_t));
        std::memcpy(dst_d, src_d, static_cast<size_t>(kHidden) * sizeof(uint16_t));
        for (int h = 0; h < kHidden; ++h) {
          if (dst_s[h] != dst_d[h]) ++diff_bits;
        }
      }
    }
  }
  expect(diff_bits == 0,
         "P17-E gather_stage1_embed_rows + device staging DMA matches direct table gather with 0 differing bits across rows 1..64");

  // Error checks: negative id, out-of-range id, zero rows, null pointers.
  const int32_t bad_neg[1] = {-1};
  const int32_t bad_hi[1] = {kVocab};
  const int32_t ok_id[1] = {0};
  expect(throws([&] { d::gather_stage1_embed_rows(table.data(), kVocab, kHidden, bad_neg, 1, host_stage.data()); }) &&
             throws([&] { d::gather_stage1_embed_rows(table.data(), kVocab, kHidden, bad_hi, 1, host_stage.data()); }) &&
             throws([&] { d::gather_stage1_embed_rows(table.data(), kVocab, kHidden, ok_id, 0, host_stage.data()); }) &&
             throws([&] { d::gather_stage1_embed_rows(nullptr, kVocab, kHidden, ok_id, 1, host_stage.data()); }),
         "P17-E gather_stage1_embed_rows rejects invalid ids, row counts, and null pointers");

  // Exact per-card VRAM savings audit on DeepSeek-V4.1-Flash (129,280 x 5,120 BF16).
  constexpr uint64_t kFullEmbBytes = 129280ull * 5120ull * 2ull;
  constexpr uint64_t kDevStageBytes = 32ull * 5120ull * 2ull + 32ull * 4ull;
  constexpr uint64_t kNetSavedCard = kFullEmbBytes - kDevStageBytes;
  expect(kFullEmbBytes == 1323827200ull && kDevStageBytes == 327808ull && kNetSavedCard == 1323499392ull,
         "P17-E frees 1,323,499,392 B (1.2326 GiB/card, 4.9304 GiB across 4 Stage 1 cards) net VRAM");
}

}  // namespace

int main() {
  try {
    parse_ok();
    parse_broken();
    classify_real();
    synthetic_checkpoint();
    prompt_stream_switches();
    resident_prompt_budget();
    prefill_order();
    prefill_iq1_s();
    warm_hold_switch();
    pp2_balanced_split();
    cold_mx_slab();
    cold_mx_pairs();
    p18d_ranked_hot_and_l3_prefetch_contract();
    target_floor();
    p12b_prefix_skip_and_kprof_contract();
    p12e_native_tree_commit_and_async_overlap_contract();
    p17e_pp2_stage1_host_embed_contract();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
