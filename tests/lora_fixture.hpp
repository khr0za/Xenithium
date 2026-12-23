// Synthetic PEFT LoRA adapters for the adapter gates (test_adapter: host, test_lora: GPU): a small model geometry, the
// eleven modules' full matrices as deterministic values, and the adapter directory written from them.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/card_spans.hpp"

namespace lora_fixture {

namespace fs = std::filesystem;

inline int g_fail = 0, g_pass = 0;
inline void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
inline bool throws(const std::function<void()> &f, std::string *msg = nullptr) {
  try {
    f();
  } catch (const std::exception &e) {
    if (msg) *msg = e.what();
    return true;
  }
  return false;
}

inline const std::string kLayers = "model.language_model.layers.";  // the base checkpoint's decoder layers
inline const std::string kPeft = "base_model.model." + kLayers;     // the same in an adapter file

// A safetensors file: header (padded with `pad` spaces) + data.
inline void write_shard(const fs::path &p, const std::string &header, const std::string &data, int pad = 0) {
  std::string h = header + std::string(static_cast<size_t>(pad), ' ');
  std::ofstream o(p, std::ios::binary);
  uint64_t n = h.size();
  for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
  o << h << data;
}

// A deterministic value in [-0.5, 0.5) (the adapter's F32, converted to bf16 at load).
inline float val(uint32_t seed, size_t i) {
  uint32_t x = seed * 2654435761u + static_cast<uint32_t>(i) * 40503u;
  x ^= x >> 15;
  x *= 2246822519u;
  x ^= x >> 13;
  return static_cast<float>(x & 0xFFFF) / 65535.f - 0.5f;
}

// The test geometry (small, packs on 1 and 2 cards): 2 layers (0 = full attention, 1 = GDN), hidden 64, q / k / v
// sections 32 each (no output gate), inter 64; the GDN's q / k sections 32 each, v 64, 4 value heads.
struct Geom {
  int layers = 2, hidden = 64, q_heads = 2, kv_heads = 2, head_dim = 16, inter = 64;
  bool gate = false;
  int lin_k_heads = 2, lin_v_heads = 4, lin_k_dim = 16, lin_v_dim = 16;
  int q_n() const { return q_heads * (gate ? 2 : 1) * head_dim; }  // 32
  int k_n() const { return kv_heads * head_dim; }                  // 32
  int q_hd() const { return q_heads * head_dim; }                  // 32
  int lin_k() const { return lin_k_heads * lin_k_dim; }            // 32: the GDN's q and k sections
  int lin_v() const { return lin_v_heads * lin_v_dim; }            // 64: its v section (and z)
  int lin_qkv() const { return 2 * lin_k() + lin_v(); }            // 128: in_proj_qkv's rows
  xenithium::arch::qwen35::Config config() const {
    xenithium::arch::qwen35::Config c;
    c.layers = layers, c.hidden = hidden, c.q_heads = q_heads, c.kv_heads = kv_heads, c.head_dim = head_dim, c.attn_output_gate = gate, c.inter = inter;
    c.lin_k_heads = lin_k_heads, c.lin_v_heads = lin_v_heads, c.lin_k_dim = lin_k_dim, c.lin_v_dim = lin_v_dim;
    c.full_attention.assign(static_cast<size_t>(layers), false);
    c.full_attention[0] = true;
    c.prefix = "model.language_model.";
    return c;
  }
};

// The equal split of the MLP's intermediate columns, as a load hands it to the adapter's placement (in single columns:
// the placement itself refuses a slice that is not whole 16-column tiles).
inline xenithium::util::CardSpans even_mlp_columns(const xenithium::arch::qwen35::Config &cfg, int cards) {
  return xenithium::util::even_card_spans(cfg.inter, 1, cards);
}

struct Mod {
  const char *path;  // inside its layer: "self_attn.q_proj"
  bool by_rows;      // split over the cards by output rows (else by input columns)
  int out, in;
  bool attention;    // on the full-attention layer only
  bool gdn = false;  // on the GDN layer only (in_proj_qkv: three sections; in_proj_a / in_proj_b: merged)
};
inline std::vector<Mod> all_mods(const Geom &g) {
  return {{"self_attn.q_proj", true, g.q_n(), g.hidden, true},  {"self_attn.k_proj", true, g.k_n(), g.hidden, true},
          {"self_attn.v_proj", true, g.k_n(), g.hidden, true},  {"self_attn.o_proj", false, g.hidden, g.q_hd(), true},
          {"mlp.gate_proj", true, g.inter, g.hidden, false},    {"mlp.up_proj", true, g.inter, g.hidden, false},
          {"mlp.down_proj", false, g.hidden, g.inter, false},
          {"linear_attn.in_proj_qkv", true, g.lin_qkv(), g.hidden, false, true},
          {"linear_attn.out_proj", false, g.hidden, g.lin_v(), false, true},
          {"linear_attn.in_proj_a", true, g.lin_v_heads, g.hidden, false, true},
          {"linear_attn.in_proj_b", true, g.lin_v_heads, g.hidden, false, true}};
}
// A module of all_mods by its path.
inline Mod mod_named(const Geom &g, const std::string &path) {
  for (const Mod &m : all_mods(g))
    if (path == m.path) return m;
  throw std::logic_error("lora fixture: no module " + path);
}
inline uint32_t mod_seed(const Mod &m, int layer, bool b) {
  uint32_t h = 2166136261u;
  for (const char *p = m.path; *p; ++p) h = (h ^ static_cast<uint8_t>(*p)) * 16777619u;
  return h + static_cast<uint32_t>(layer) * 97u + (b ? 7u : 0u);
}
// A module's full A [rank][in] and B [out][rank] as the adapter file holds them (F32), all zero when `zero`.
inline std::vector<float> full_a(const Mod &m, int layer, int rank, bool zero) {
  std::vector<float> a(static_cast<size_t>(rank) * m.in);
  for (size_t i = 0; i < a.size(); ++i) a[i] = zero ? 0.f : val(mod_seed(m, layer, false), i);
  return a;
}
inline std::vector<float> full_b(const Mod &m, int layer, int rank, bool zero) {
  std::vector<float> b(static_cast<size_t>(m.out) * rank);
  for (size_t i = 0; i < b.size(); ++i) b[i] = zero ? 0.f : val(mod_seed(m, layer, true), i);
  return b;
}
inline std::vector<uint16_t> bf16_of(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = xenithium::kernels::bf16_bits(v[i]);
  return o;
}

// An adapter directory from named F32 tensors (data null = zeros) and a config text.
struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> data;  // empty = zeros
  const char *dtype = "F32";
};
inline void write_dir(const fs::path &dir, const std::string &config, const std::vector<Tensor> &tensors) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::ofstream(dir / "adapter_config.json") << config;
  std::string hdr = "{", data;
  size_t off = 0;
  for (const Tensor &t : tensors) {
    size_t numel = 1;
    for (const int64_t s : t.shape) numel *= static_cast<size_t>(s);
    const size_t bytes = numel * 4;
    if (off) hdr += ",";
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(t.shape[i]);
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    if (t.data.empty()) {
      data.append(bytes, '\0');
    } else {
      if (t.data.size() != numel) throw std::logic_error("lora fixture: " + t.name + " data does not match its shape");
      data.append(reinterpret_cast<const char *>(t.data.data()), bytes);
    }
    off += bytes;
  }
  hdr += "}";
  write_shard(dir / "adapter_model.safetensors", hdr, data, 3);
}
inline std::string config_json(int rank, int alpha, const std::string &extra = "") {
  return "{\"peft_type\":\"LORA\",\"r\":" + std::to_string(rank) + ",\"lora_alpha\":" + std::to_string(alpha) +
         ",\"base_model_name_or_path\":\"test-base\",\"bias\":\"none\",\"use_dora\":false,\"use_rslora\":false,\"rank_pattern\":{},\"modules_to_save\":null" +
         (extra.empty() ? "" : "," + extra) + "}";
}
// The whole adapter of the geometry: layer 0 the attention's and the MLP's modules, layer 1 the GDN's and the MLP's.
inline void write_adapter(const fs::path &dir, const Geom &g, int rank, int alpha, bool zero) {
  std::vector<Tensor> tensors;
  for (int l = 0; l < g.layers; ++l)
    for (const Mod &m : all_mods(g)) {
      if ((m.attention && l != 0) || (m.gdn && l != 1)) continue;
      const std::string base = kPeft + std::to_string(l) + "." + m.path;
      tensors.push_back({base + ".lora_A.weight", {rank, m.in}, full_a(m, l, rank, zero)});
      tensors.push_back({base + ".lora_B.weight", {m.out, rank}, full_b(m, l, rank, zero)});
    }
  write_dir(dir, config_json(rank, alpha), tensors);
}

inline fs::path tmpdir(const char *tag) {
  const char *t = std::getenv("TMPDIR");
  return fs::path(t ? t : "/tmp") / (std::string("xen-test-") + tag + "-" + std::to_string(::getpid()));
}

}  // namespace lora_fixture
