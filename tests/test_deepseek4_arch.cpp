// Flash-0731 UD-Q4_K_XL. Real GGUF table, sparse trunk, no model data or device required.
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../src/arch/deepseek4/cache.hpp"
#include "xenithium/arch/deepseek4/hash.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/text/chat.hpp"

namespace fs = std::filesystem;
namespace d = xenithium::arch::deepseek4;
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace json = xenithium::json;
using json::Value;

namespace {

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

template <class F>
void reject(F fn, const std::string &part) {
  try {
    fn();
  } catch (const std::exception &e) {
    require(std::string(e.what()).find(part) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("expected rejection for " + part);
}

// Independent GGML dequantize_row_mxfp4 reference (llama-b70 47a6f4e1, ggml-quants.c).
// MIT License, Copyright (c) 2023-2024 The ggml authors.
void dequantize_row_mxfp4(const uint8_t *src, float *dst, int n) {
  constexpr int8_t code[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int i = 0; i < n / 32; ++i) {
    const float scale = std::ldexp(1.f, int(src[i * 17]) - 128);
    for (int j = 0; j < 16; ++j) {
      const auto q = src[17 * i + 1 + j];
      dst[32 * i + j] = code[q & 15] * scale;
      dst[32 * i + j + 16] = code[q >> 4] * scale;
    }
  }
}

void check_mxfp4() {
  constexpr int n = 512;
  uint8_t src[16 * 17];
  float expected[n], decoded[n], iq[n], gguf[n];
  for (int e = 0; e < 256; ++e) {
    for (int i = 0; i < 16; ++i) {
      src[17 * i] = static_cast<uint8_t>(e + i);
      for (int j = 0; j < 16; ++j) src[17 * i + 1 + j] = static_cast<uint8_t>(16 * i + j);
    }
    dequantize_row_mxfp4(src, expected, n);
    for (int i = 0; i < 2; ++i) k::DecMxfp4::decode(src + 136 * i, decoded + 256 * i);
    k::iq_dequant_row(k::IqType::mxfp4, src, iq, n);
    m::gguf_dequant_row(m::GgmlType::mxfp4, src, gguf, n);
    for (int j = 0; j < n; ++j)
      for (float y : {decoded[j], iq[j], gguf[j]})
        require(std::bit_cast<uint32_t>(y) == std::bit_cast<uint32_t>(expected[j]), "MXFP4 bit mismatch");
  }
  std::puts("DecMxfp4 vs dequantize_row_mxfp4: 131072 values, max_abs_diff = 0");
}

void check_cpu_expert(const k::IqBlobLayout &l) {
  // Exercise the last high nibble of the last gate/up block, and one TP8
  // down block per output. The only nonzero input yields g = 1 and u = 2.
  std::vector<uint8_t> blob(l.stride);
  for (int i = 0; i < l.inter_c(); ++i) {
    const auto last = (i + 1) * l.gu_row_bytes() - 17;
    blob[l.gate + last] = 127;
    blob[l.up + last] = 128;
    blob[l.gate + last + 16] = blob[l.up + last + 16] = 0x20;
  }
  for (size_t p = l.down; p < l.bytes; p += 17) {
    blob[p] = 120;  // 2^-8, so the down projection averages 256 identical entries.
    std::fill_n(blob.data() + p + 1, 16, 0x11);
  }
  const auto v = k::iq_view(l, blob.data());
  std::vector<uint16_t> x(l.hidden);
  x.back() = 0x3f80;
  for (auto isa : {k::MoeCpuIsa::none, k::moe_cpu_detect("avx2"), k::moe_cpu_detect()}) {
    std::vector<uint16_t> h(l.dn_k());
    std::vector<float> y(l.hidden);
    k::moe_cpu_iq_gate_up(isa, l, v, 10.f, x.data(), l.hidden, 1, 0, l.inter_c() / 16, h.data());
    k::moe_cpu_iq_down(isa, l, v, h.data(), 1, 0, l.hidden / 16, y.data(), l.hidden);
    require(std::all_of(h.begin(), h.end(), [](auto b) { return b == 0x3fbb; }), "MXFP4 CPU gate/up");
    require(std::all_of(y.begin(), y.end(), [](float f) { return f == 1.4609375f; }), "MXFP4 CPU down");
  }
}

// Exercise production dispatch with one 16-column tile and native cold
// strides. The independent tile tests cover the vector decoders themselves.
void check_split_cpu_dispatch() {
  const auto isa = k::moe_cpu_detect("avx2");
  std::mt19937 rng(74);
  for (int tp : {4, 8}) {
    for (auto type : {k::IqType::mxfp4, k::IqType::iq3_xxs, k::IqType::iq3_s, k::IqType::q3_k}) {
      const auto l = k::iq_tp_layout(5120, 2304, tp, type, type, true);
      if (l.compact_dn) {
        k::IqExpertView card{};
        card.dn_stride = l.device_dn_row_bytes();
        uint16_t h[768]{};
        float y[16]{};
        reject([&] { k::moe_cpu_iq_down(isa, l, card, h, 1, 0, 1, y, 16); }, "native GGUF");
      }
      if (isa != k::MoeCpuIsa::avx2) continue;
      for (int n : {l.hidden, l.dn_k()}) {
        const int bytes = k::iq_native_bytes(type), stride = n / k::iq_native_weights(type) * bytes;
        std::vector<uint8_t> w(16 * stride);
        for (auto &b : w) b = static_cast<uint8_t>(rng());
        for (int i = 0; i < 16 * stride; i += bytes) {
          if (type == k::IqType::mxfp4) w[i] = 110 + rng() % 23;
          else w[i + (type == k::IqType::q3_k ? 109 : 1)] = rng() % 52;
        }
        k::IqExpertView v{w.data(), w.data(), w.data(), static_cast<uint32_t>(stride)};
        std::vector<uint16_t> x(32 * n);
        for (auto &a : x) a = static_cast<uint16_t>((rng() & 0x807f) | ((115 + rng() % 16) << 7));
        std::vector<uint16_t> h(32 * l.dn_k()), ref_h(h.size());
        float y[32 * 16]{}, ref_y[32 * 16]{};
        for (int rows = 1; rows <= 32; ++rows) {
          const uint32_t mask = 0xffffffffu >> (32 - rows);
          if (n == l.hidden) {
            k::moe_cpu_iq_gate_up(k::MoeCpuIsa::none, l, v, 10.f, x.data(), n, mask, 0, 1, ref_h.data());
            k::moe_cpu_iq_gate_up(isa, l, v, 10.f, x.data(), n, mask, 0, 1, h.data());
            require(h == ref_h, "AVX2 gate/up differs from scalar");
          } else {
            k::moe_cpu_iq_down(k::MoeCpuIsa::none, l, v, x.data(), mask, 0, 1, ref_y, 16);
            k::moe_cpu_iq_down(isa, l, v, x.data(), mask, 0, 1, y, 16);
            require(std::memcmp(y, ref_y, sizeof(y)) == 0, "AVX2 down differs from scalar");
          }
        }
      }
    }
  }
}

struct Pack {
  fs::path path = fs::temp_directory_path() / ("xen-ds4-" + std::to_string(getpid()));
  std::vector<m::GgufTensor> tensors;

  Pack() {
    require(fs::create_directory(path), "scratch directory");
    fs::create_directory(path / "native");
    fs::copy_file("tests/data/deepseek4/config.json", path / "config.json");
    std::ifstream src("tests/data/deepseek4/tensors.tsv");
    std::string line;
    while (std::getline(src, line)) {
      if (line.empty() || line[0] == '#') continue;
      m::GgufTensor t;
      std::istringstream row(line);
      uint32_t type;
      std::string dims;
      require(bool(row >> t.shard >> t.offset >> t.name >> type >> dims), line);
      --t.shard;
      t.type = static_cast<m::GgmlType>(type);
      std::istringstream ds(dims);
      for (std::string dim; std::getline(ds, dim, 'x');) t.dims.push_back(std::stoll(dim));
      t.bytes = t.rows() * t.row_bytes();
      tensors.push_back(std::move(t));
    }
    require(tensors.size() == 1328, "incomplete tensor fixture");
  }
  ~Pack() { fs::remove_all(path); }

  void write(const m::Arch &arch) {
    Value h = Value::object(), manifest = Value::object(), files = Value::array(), layers = Value::array();
    manifest.set("format", Value::string("XIQ1"));
    manifest.set("hidden", Value::integer(4096));
    manifest.set("inter", Value::integer(2048));
    manifest.set("experts", Value::integer(256));
    manifest.set("topk", Value::integer(6));
    manifest.set("first_layer", Value::integer(0));
    const int64_t sizes[] = {5257408, 48935523072, 48980787136, 49999168416, 7174505088};
    for (int i = 1; i < 5; ++i) {
      Value f = Value::object();
      f.set("file", Value::string(std::to_string(i)));
      f.set("size", Value::integer(sizes[i]));
      f.set("mtime", Value::integer(1));
      files.push(std::move(f));
    }
    for (int l = 0; l < 43; ++l) {
      Value v = Value::object();
      v.set("layer", Value::integer(l));
      v.set("m", Value::integer(l));
      v.set("gu", Value::string("mxfp4"));
      v.set("dn", Value::string("mxfp4"));
      layers.push(std::move(v));
    }
    int64_t off = 0;
    std::array<int, 40> types{};
    for (const auto &t : tensors) {
      ++types.at(static_cast<size_t>(t.type));
      const auto role = arch.classify(t.name);
      require(role.comp != m::Component::other, t.name);
      Value v = Value::object();
      if (t.type == m::GgmlType::mxfp4) {
        require(role.comp == m::Component::routed_experts && t.bytes == 1140850688, t.name);
        v.set("file", Value::string(std::to_string(t.shard)));
        v.set("offset", Value::integer(t.offset));
        v.set("bytes", Value::integer(t.bytes));
        const auto part = t.name.ends_with("gate_exps.weight") ? "gate" : t.name.ends_with("up_exps.weight") ? "up" : "down";
        layers.arr.at(role.layer).set(part, std::move(v));
        continue;
      }
      const bool i32 = t.type == m::GgmlType::i32;
      const bool f32 = t.dims.size() == 1 || t.name.ends_with("compressor_ape.weight");
      v.set("dtype", Value::string(i32 ? "I32" : f32 ? "F32" : "BF16"));
      Value shape = Value::array(), range = Value::array();
      for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) shape.push(Value::integer(*it));
      range.push(Value::integer(off));
      off += t.numel() * (i32 || f32 ? 4 : 2);
      range.push(Value::integer(off));
      v.set("shape", std::move(shape));
      v.set("data_offsets", std::move(range));
      h.set(t.name, std::move(v));
    }
    require(types[0] == 641 && types[8] == 512 && types[26] == 3 && types[30] == 43 && types[39] == 129, "GGML type counts");
    manifest.set("shards", std::move(files));
    manifest.set("layers", std::move(layers));
    std::ofstream(path / d::kXiqManifest) << json::dump(manifest);
    auto &first = manifest.get("layers")->arr[0];
    first.set("gu", Value::string("q6_k"));
    reject([&] { d::parse_layer_types(manifest, 43); }, "gate/up");
    first.set("gu", Value::string("mxfp4"));
    first.get("gate")->set("bytes", Value::integer(136));
    reject([&] { d::parse_layer_types(manifest, 43); }, "bytes");
    first.set("gate", *first.get("up"));
    reject([&] { d::parse_layer_types(manifest, 43); }, "overlapping");
    first.get("gate")->set("offset", Value::integer(sizes[1]));
    reject([&] { d::parse_layer_types(manifest, 43); }, "past its shard");
    std::string header = json::dump(h);
    while (header.size() % 8) header += ' ';
    const uint64_t size = header.size();
    const auto file = path / "trunk-00.safetensors";
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(&size), 8) << header;
    fs::resize_file(file, 8 + size + off);
  }
};

// A producer may end the first shard after the last metadata byte. Only shards
// with tensors need padding up to the aligned data offset.
void check_unpadded(const fs::path &dir) {
  const auto first = dir / "flash-00001-of-00002.gguf";
  const auto second = dir / "flash-00002-of-00002.gguf";
  std::ofstream f(first, std::ios::binary);
  auto put = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
  auto str = [&](std::string_view v) { put(uint64_t(v.size())); f << v; };
  auto header = [&](uint64_t tensors, uint64_t kv) {
    f << "GGUF";
    put(uint32_t{3});
    put(tensors);
    put(kv);
  };
  header(0, 1);
  str("general.architecture");
  put(uint32_t{8});
  str("deepseek4");
  f.close();
  require(fs::file_size(first) % 32 != 0, "metadata fixture is padded");
  f.open(second, std::ios::binary);
  header(1, 0);
  str("test.weight");
  put(uint32_t{1});
  put(uint64_t{32});
  put(uint32_t{39});
  put(uint64_t{0});
  while (f && f.tellp() % 32) f.put(0);
  f << std::string(17, '\0');
  f.close();
  const auto g = m::GgufModel::open(first);
  require(g.get_str("general.architecture") == "deepseek4" && g.shards().at(0).tensors == 0 &&
          g.at("test.weight").shard == 1 && g.at("test.weight").bytes == 17, "unpadded metadata or type 39");
}

void check_model() {
  Pack pack;
  check_unpadded(pack.path);
  const auto mc = m::ModelConfig::load(pack.path);
  const auto cfg = d::Config::parse(mc);
  const auto arch = m::open_arch(mc);
  require(arch->id() == "deepseek4" && cfg.layers == 43 && cfg.heads == 64 && cfg.kv_heads == 1 && cfg.head_dim == 512 &&
          cfg.idx_dim == 128 && cfg.idx_topk == 512 && cfg.topk == 6 && cfg.shared_experts == 1 && cfg.route_scale == 1.5, "0731 config");
  require(std::count(cfg.ratios.begin(), cfg.ratios.end(), 4) == 21 && std::count(cfg.ratios.begin(), cfg.ratios.end(), 128) == 20, "CSA/HCA");
  auto bad = mc.root();
  bad.set("num_key_value_heads", Value::integer(8));
  reject([&] { d::Config::parse(bad); }, "num_key_value_heads");
  const int32_t ids[] = {255, 0, 1, 2, 3, 4, 255};
  d::validate_hash_route(ids, 6, 256);
  reject([&] { d::validate_hash_route(ids, 7, 256); }, "repeated");
  d::validate_gguf(cfg, pack.tensors);
  pack.write(*arch);
  auto &gate = *std::find_if(pack.tensors.begin(), pack.tensors.end(), [](const auto &t) {
    return t.name == "blk.0.ffn_gate_exps.weight";
  });
  gate.type = m::GgmlType::iq4_xs;  // Same 136 bytes per 256 weights, different encoding.
  reject([&] { d::validate_gguf(cfg, pack.tensors); }, "gate and up types differ");
  gate.type = m::GgmlType::mxfp4;
  auto &first = pack.tensors.front();
  first.dims[0]--;
  reject([&] { d::validate_gguf(cfg, pack.tensors); }, first.name);
  first.dims[0]++;
  first.type = m::GgmlType::q4_k;
  reject([&] { d::validate_gguf(cfg, pack.tensors); }, first.name);
  const auto ck = m::Checkpoint::open(pack.path);
  auto errors = arch->validate(ck, nullptr);
  require(errors.empty(), errors.empty() ? "" : errors.front());
  m::DeployParams p;
  p.cards = 8;
  const auto plan = arch->dense_plan(ck, p);
  const auto slices = xenithium::load::dense_slices(ck, plan, 8);
  std::array<int, 8> counts{}, indexers{};
  for (const auto &s : slices) {
    const auto &name = plan[s.spec].name;
    if (name.ends_with(".indexer.attn_q_b.weight")) {
      require(s.rows == 8192 && s.cols == 1024 && s.col0 == 0, name);
      ++indexers.at(s.card);
      continue;
    }
    if (name == "output.weight") require(s.rows == 16160 && s.rows_pad == 16160, name);
    else if (name.ends_with(".attn_q_b.weight")) require(s.rows == 4096, name);
    else if (name.ends_with(".attn_output_a.weight")) require(s.rows == 1024, name);
    else if (name.ends_with(".attn_output_b.weight")) require(s.cols == 1024 && s.col0 == 1024 * s.card, name);
    else if (name.ends_with(".ffn_gate_shexp.weight")) require(s.rows == 512 && s.src_t.size() == 2, name);
    else if (name.ends_with(".ffn_down_shexp.weight")) require(s.cols == 256 && s.col0 == 256 * s.card, name);
    else continue;
    ++counts.at(s.card);
  }
  for (int n : counts) require(n == 216, "missing TP8 slices");
  for (int n : indexers) require(n == 21, "missing replicated indexers");
  const auto l = k::iq_tp_layout(4096, 2048, 8, k::IqType::mxfp4, k::IqType::mxfp4);
  require(k::iq_tp_split_ok(2048, 8) && l.dn_nb() == 8 && l.dn_tiles() == 1 && l.inter_c() == 256 && l.h_pad == 0 && l.stride == 1671168, "MXFP4 layout");
  for (int c = 0; c < 8; ++c) require(l.h_off(c) == 0 && l.dn_first(c) == 8 * c, "MXFP4 card offsets");
  check_cpu_expert(l);
  check_split_cpu_dispatch();
  require(arch->budget(ck, p).expert_bytes == l.stride, "XIQ budget");
  p.context = 65536;
  const auto one = arch->budget(ck, p);
  p.drafter = true;
  const auto draft = arch->budget(ck, p);
  require(std::abs((draft.resident_non_expert - one.resident_non_expert) / (1ull << 30) - 1.31) < 1e-6, "TP8 sidecar budget");
  p.drafter = false;
  p.seqs = 16;
  const auto many = arch->budget(ck, p);
  const auto bf = d::slot_state_bytes(cfg, p.context), fp = d::cache_bytes(cfg, p.context, true);
  constexpr int margin = 5 * (43 * 512 * 2 + 21 * 1280 * 8 + 20 * 512 * 8);
  require(many.resident_non_expert - one.resident_non_expert == 15 * bf - margin, "slot budget with TP8 rollback");
  require(bf == 468729856 && fp == 243286016, "BF16/FP8 compressed KV budget");
  std::printf("16 x 65536 KV per card: BF16 %.3f GiB, FP8 %.3f GiB\n", 16.0 * bf / (1 << 30), 16.0 * fp / (1 << 30));
  auto compressed = mc.root();
  compressed.set("compressed_kv_dtype", Value::string("fp8"));
  std::ofstream(pack.path / "config.json") << json::dump(compressed);
  const auto fp_arch = m::open_arch(m::ModelConfig::load(pack.path));
  const auto reduced = fp_arch->budget(ck, p);
  require(many.resident_non_expert - reduced.resident_non_expert == 16 * (bf - fp), "FP8 model configuration");
  p.context *= 2;
  const auto pooled = fp_arch->budget(ck, p);
  require(pooled.resident_non_expert - reduced.resident_non_expert == 2 * 65536 * cfg.rope_dims * 4,
          "shared pool keeps the same KV storage when context grows");
  compressed.set("compressed_kv_dtype", Value::string("bad"));
  std::ofstream(pack.path / "config.json") << json::dump(compressed);
  reject([&] { m::open_arch(m::ModelConfig::load(pack.path)); }, "compressed_kv_dtype");
  std::ofstream(pack.path / "config.json") << json::dump(mc.root());
  p.seqs = 17;
  reject([&] { arch->budget(ck, p); }, "1..16");
  p.seqs = 1;
  p.dense_bytes = 2;
  for (const auto &w : arch->dense_plan(ck, p))
    if (w.comp == m::Component::shared_expert) require(w.store == m::DenseSpec::Store::i8, "shared decode projection");
  p.cards = 3;
  reject([&] { arch->dense_plan(ck, p); }, "card counts");
  p.cards = 8;
  auto broken = cfg;
  --broken.vocab;
  reject([&] { d::dense_plan(broken, ck, p); }, "do not split");
  auto chat = xenithium::text::open_chat_format(arch->chat_format());
  const auto on = Value::boolean(true), off = Value::boolean(false);
  require(chat && !chat->thinking(nullptr) && !chat->thinking(&off) && chat->thinking(&on), "0731 thinking defaults");
  std::puts("Flash-0731: 1328 GGUF names, shapes and types, 1199 trunk, 129 XIQ, 8 ranks");
}

}  // namespace

int main() {
  try {
    check_mxfp4();
    check_model();
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
