// GLM-5.3-UD-IQ1_M. Recreate the six GGUF headers, omitting tokenizer contents and all payloads.
// Tensor order, types, shapes, split boundaries and file sizes are from the ASRock checkpoint.
// Set GLM_DSA_GGUF to the original UD-IQ1_M directory for a read-only header and tokenizer check.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "../src/arch/glm_dsa/gguf.hpp"
#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace {
using namespace xenithium;
namespace fs = std::filesystem;
namespace g = arch::glm_dsa;
namespace pack = bake::glm_dsa;
namespace k = kernels;
namespace m = model;

void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

struct Tensor {
  std::string name;
  int type;
  std::vector<int64_t> dims;
};

std::vector<Tensor> tensors() {
  std::vector<Tensor> all{{"output.weight", 12, {6144, 154880}}, {"output_norm.weight", 0, {6144}},
                          {"token_embd.weight", 12, {6144, 154880}}};
  for (int l = 0; l < 79; ++l) {
    auto add = [&](const char *name, int type, std::vector<int64_t> dims) {
      all.push_back({"blk." + std::to_string(l) + "." + name, type, std::move(dims)});
    };
    add("attn_k_b.weight", 8, {192, 512, 64});
    add("attn_kv_a_mqa.weight", 8, {6144, 576});
    add("attn_kv_a_norm.weight", 0, {512});
    add("attn_norm.weight", 0, {6144});
    add("attn_output.weight", l == 8 ? 14 : 13, {16384, 6144});
    add("attn_q_a.weight", l == 8 ? 14 : 13, {6144, 2048});
    add("attn_q_a_norm.weight", 0, {2048});
    add("attn_q_b.weight", 8, {2048, 16384});
    add("attn_v_b.weight", 8, {512, 256, 64});
    if (l < 3) {
      add("ffn_down.weight", 14, {12288, 6144});
      add("ffn_gate.weight", 13, {6144, 12288});
      add("ffn_norm.weight", 0, {6144});
      add("ffn_up.weight", 13, {6144, 12288});
    } else {
      const bool iq1 = l == 3 || (l >= 10 && l <= 28) || (l >= 30 && l <= 37) ||
                       l == 53 || l == 54 || (l >= 56 && l <= 62) || l == 64;
      const int gu = l == 78 ? 10 : iq1 ? 29 : 16;
      const int down = l == 78 ? 11 : (l == 8 || l >= 75) ? 23 : 18;
      add("exp_probs_b.bias", 0, {256});
      add("ffn_down_exps.weight", down, {2048, 6144, 256});
      add("ffn_down_shexp.weight", l == 8 ? 8 : 14, {2048, 6144});
      add("ffn_gate_exps.weight", gu, {6144, 2048, 256});
      add("ffn_gate_inp.weight", 0, {6144, 256});
      add("ffn_gate_shexp.weight", l == 8 ? 14 : 13, {6144, 2048});
      add("ffn_norm.weight", 0, {6144});
      add("ffn_up_exps.weight", gu, {6144, 2048, 256});
      add("ffn_up_shexp.weight", l == 8 ? 14 : 13, {6144, 2048});
    }
    add("indexer.attn_k.weight", 8, {6144, 128});
    add("indexer.attn_q_b.weight", 8, {2048, 4096});
    add("indexer.k_norm.bias", 0, {128});
    add("indexer.k_norm.weight", 0, {128});
    add("indexer.proj.weight", 0, {6144, 32});
    if (l == 78) {
      add("nextn.eh_proj.weight", 8, {12288, 6144});
      add("nextn.enorm.weight", 0, {6144});
      add("nextn.hnorm.weight", 0, {6144});
      add("nextn.shared_head_norm.weight", 0, {6144});
    }
  }
  return all;
}

void write_gguf(const fs::path &dir, bool normalized) {
  const auto all = tensors();
  const size_t counts[] = {0, 435, 393, 372, 391, 218};
  const uint64_t sizes[] = {9428677, 49257241920, 49431540768, 49485299392, 49698042752, 30611418048};
  size_t at = 0;
  for (int i = 0; i < 6; ++i) {
    const fs::path path = dir / ("GLM-5.3-UD-IQ1_M-0000" + std::to_string(i + 1) + "-of-00006.gguf");
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto n) { out.write(reinterpret_cast<const char *>(&n), sizeof n); };
    auto str = [&](const std::string &s) { put(uint64_t(s.size())); out << s; };
    uint64_t keys = 0;
    auto key = [&](const std::string &name, uint32_t type) { ++keys; str(name); put(type); };
    out << "GGUF";
    put(uint32_t(3));
    put(uint64_t(counts[i]));
    put(keys);
    key("split.no", 2); put(uint16_t(i));
    key("split.count", 2); put(uint16_t(6));
    key("split.tensors.count", 5); put(int32_t(1809));
    if (i == 0) {
      key("general.architecture", 8); str("glm-dsa");
      key("glm-dsa.expert_weights_norm", 7); put(uint8_t(normalized));
      key("glm-dsa.expert_weights_scale", 6); put(2.5f);
      key("glm-dsa.rope.freq_base", 6); put(8000000.f);
      key("glm-dsa.attention.layer_norm_rms_epsilon", 6); put(1e-5f);
      const std::pair<const char *, uint32_t> ints[] = {
          {"glm-dsa.block_count", 79},
          {"glm-dsa.context_length", 1048576},
          {"glm-dsa.embedding_length", 6144},
          {"glm-dsa.feed_forward_length", 12288},
          {"glm-dsa.attention.head_count", 64},
          {"glm-dsa.attention.head_count_kv", 1},
          {"glm-dsa.expert_count", 256},
          {"glm-dsa.expert_used_count", 8},
          {"glm-dsa.expert_group_count", 1},
          {"glm-dsa.expert_group_used_count", 1},
          {"glm-dsa.expert_gating_func", 2},
          {"glm-dsa.attention.key_length", 576},
          {"glm-dsa.attention.value_length", 512},
          {"glm-dsa.leading_dense_block_count", 3},
          {"glm-dsa.vocab_size", 154880},
          {"glm-dsa.attention.q_lora_rank", 2048},
          {"glm-dsa.attention.kv_lora_rank", 512},
          {"glm-dsa.attention.key_length_mla", 256},
          {"glm-dsa.attention.value_length_mla", 256},
          {"glm-dsa.expert_feed_forward_length", 2048},
          {"glm-dsa.expert_shared_count", 1},
          {"glm-dsa.rope.dimension_count", 64},
          {"glm-dsa.nextn_predict_layers", 1},
          {"glm-dsa.attention.indexer.head_count", 32},
          {"glm-dsa.attention.indexer.key_length", 128},
          {"glm-dsa.attention.indexer.top_k", 2048},
          {"tokenizer.ggml.eos_token_id", 154820},
          {"tokenizer.ggml.padding_token_id", 154821},
          {"tokenizer.ggml.bos_token_id", 154822},
          {"tokenizer.ggml.eot_token_id", 154827},
          {"tokenizer.ggml.unknown_token_id", 154820},
          {"tokenizer.ggml.eom_token_id", 154829},
      };
      for (auto [name, v] : ints) { key(name, 4); put(v); }
    }
    uint64_t off = 0;
    for (size_t j = 0; j < counts[i]; ++j) {
      const auto &t = all.at(at++);
      str(t.name);
      put(uint32_t(t.dims.size()));
      for (int64_t d : t.dims) put(d);
      put(uint32_t(t.type));
      put(off);
      uint64_t bytes = m::ggml_row_bytes(static_cast<m::GgmlType>(t.type), t.dims[0]);
      for (size_t d = 1; d < t.dims.size(); ++d) bytes *= t.dims[d];
      off += bytes;
    }
    if (i) check(((uint64_t(out.tellp()) + 31) & ~uint64_t(31)) + off == sizes[i], "GGUF split size mismatch");
    out.seekp(16);
    put(keys);
    out.close();
    fs::resize_file(path, sizes[i]);
    if (!normalized) break;
  }
}

void check_tp8(const m::Checkpoint &ck, const m::Arch &arch, const g::Config &cfg) {
  m::DeployParams dp;
  dp.cards = 8;
  dp.context = 1000;  // allocated as 1024 per slot, even with a smaller shared-pool request
  dp.kv_tokens = 1;
  dp.seqs = 16;
  dp.vram_gib = 31.85;
  const auto plan = arch.dense_plan(ck, dp);
  const auto slices = load::dense_slices(ck, plan, dp.cards);
  size_t seen[8]{};
  for (const auto &s : slices) {
    const auto &spec = plan.at(s.spec);
    if (spec.comp == m::Component::embedding) continue;
    const int rank = s.card;
    for (size_t i = 0; i < s.src_t.size(); ++i) {
      const auto &t = *s.src_t[i];
      const auto n = t.name.substr(t.name.rfind("blk.", 0) == 0 ? t.name.find('.', 4) + 1 : 0);
      const bool row = n == "attn_q_b.weight" || n == "attn_k_b.weight" || n == "attn_v_b.weight" ||
                       n == "ffn_gate.weight" || n == "ffn_up.weight" || n == "ffn_gate_shexp.weight" ||
                       n == "ffn_up_shexp.weight" || n == "output.weight";
      const bool col = n == "attn_output.weight" || n == "ffn_down.weight" || n == "ffn_down_shexp.weight";
      const int64_t rows = t.dim(0) / (row ? 8 : 1);
      const int64_t cols = t.numel() / t.dim(0) / (col ? 8 : 1);
      const int64_t start = row ? rows * rank : 0;
      check(s.src_rows[i] == std::make_pair(start, start + rows) && s.cols == cols && s.col0 == (col ? cols * rank : 0),
            t.name + " rank " + std::to_string(rank));
      ++seen[rank];
    }
  }
  for (size_t n : seen) check(n == 1271, "all active weights except host embeddings must appear on every rank");
  const auto lt = g::read_layer_types(ck.dir(), 75);
  for (int l = 3; l < 78; ++l) {
    const auto &t = lt.at(static_cast<size_t>(l - 3));
    const auto gu = t.gu == "iq1_m" ? k::IqType::iq1_m : k::IqType::iq2_xxs;
    const auto dn = t.dn == "iq4_xs" ? k::IqType::iq4_xs : k::IqType::iq3_xxs;
    const auto layout = k::iq_tp_layout(6144, 2048, 8, gu, dn);
    for (int rank = 0; rank < 8; ++rank) {
      check(layout.inter_c() == 256 && layout.dn_first(rank) == rank && layout.dn_nb() == 1 && layout.h_off(rank) == 0,
            "TP8 needs one complete down block per row per rank");
    }
  }
  const auto experts = g::expert_bytes_per_card(cfg, ck.dir(), 8);
  const auto budget = arch.budget(ck, dp);
  check(experts == 26175602688LL && std::llround(budget.expert_bytes * 19200) == experts, "incorrect per-rank XIQ size");
  check(budget.kv_bytes_per_token == 95232 && budget.hot_experts_fit == 19200, "TP8 KV and expert capacity");
  const auto dense = load::dense_card_bytes(ck, plan, 8);
  for (auto bytes : dense)
    check(budget.resident_non_expert == bytes + 95232LL * 1024 * 16, "budget and allocation differ");
  std::cout << "TP8 bytes per rank: dense " << dense[0] << ", experts " << experts << ", KV/token " << budget.kv_bytes_per_token << '\n';
}

void run(const fs::path &dir, const char *source) {
  if (!source) write_gguf(dir, true);
  {
    const auto gguf = m::GgufModel::open(source ? source : dir.string());
    check(gguf.tensors().size() == 1809 && gguf.shards().front().tensors == 0, "split GGUF table");
    const auto plan = pack::plan_gguf(gguf, gguf, "");
    if (source) {
      const auto expected = tensors();
      check(gguf.tensors().size() == expected.size(), "GGUF tensor count changed");
      for (const auto &e : expected) {
        const auto &t = gguf.at(e.name);
        check(t.dims == e.dims && static_cast<int>(t.type) == e.type, e.name + " differs from the original header");
      }
      std::ifstream tmpl(XENITHIUM_SOURCE_DIR "/tests/data/glm_dsa/chat_template.jinja", std::ios::binary);
      const std::string chat(std::istreambuf_iterator<char>{tmpl}, {});
      check(!chat.empty() && chat == gguf.get_str("tokenizer.chat_template"), "chat template fixture differs from GGUF");
      std::ofstream(dir / "tokenizer.json") << pack::make_tokenizer(gguf);
      text::Tokenizer tok;
      std::string error;
      if (!tok.load(dir.string(), error)) throw std::runtime_error(error);
      const std::string prefix = "[gMASK]<sop><|user|><|assistant|>";
      const std::vector<int32_t> ids{154822, 154824, 154827, 154828};
      check(tok.vocab_size() == 154880 && tok.encode(prefix) == ids && tok.decode(ids, false) == prefix, "GGUF control tokens");
      std::cout << "GGUF tokenizer: 154880 entries, user and assistant markers round-trip\n";
    }
    json::Value xiq;
    check(json::parse(plan.xiq, xiq), "malformed XIQ");
    const auto *layers = xiq.get_array("layers");
    check(layers && layers->arr.size() == 75, "wrong XIQ layer count");
    for (const auto &layer : layers->arr) {
      const auto l = m::ModelConfig::need_int(layer, "layer");
      for (const std::string key : {"gate", "up", "down"}) {
        const auto &t = gguf.at("blk." + std::to_string(l) + ".ffn_" + key + "_exps.weight");
        const auto &part = m::ModelConfig::need(layer, key);
        check(m::ModelConfig::need_str(part, "file") == gguf.shards()[t.shard].path &&
              m::ModelConfig::need_int(part, "offset") == static_cast<int64_t>(t.offset) &&
              m::ModelConfig::need_int(part, "bytes") == static_cast<int64_t>(t.bytes) &&
              m::ModelConfig::need_str(layer, key == "down" ? "dn" : "gu") == m::ggml_type_name(t.type),
              t.name + " XIQ range or type");
      }
    }
    fs::create_directories(dir / "native");
    std::ofstream(dir / g::kXiqManifest) << plan.xiq;
    std::ofstream(dir / "config.json") << json::dump(plan.config);
    std::vector<const pack::Planned *> tensors;
    uint64_t bytes = 0;
    for (const auto &t : plan.trunk) {
      tensors.push_back(&t);
      bytes += t.bytes;
    }
    const auto h = pack::trunk_header(tensors);
    const uint64_t len = h.size();
    const fs::path file = dir / "trunk-00.safetensors";
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(&len), 8) << h;
    fs::resize_file(file, 8 + len + bytes);
  }
  const auto mc = m::ModelConfig::load(dir.string());
  const auto arch = m::open_arch(mc);
  check(arch->id() == "glm_dsa" && arch->chat_format() == "glm_dsa", "registry and chat format");
  const auto cfg = g::Config::parse(mc);
  check(cfg.layers == 78 && cfg.dense_layers == 3 && cfg.moe_layers() == 75, "MTP must be separate");
  check(cfg.full_indexer_layers() == 21 && cfg.is_indexer_full(74) && !cfg.is_indexer_full(77), "indexer schedule");
  check(cfg.idx_ln_eps == 0 && cfg.rms_eps == 1e-5 && cfg.rope_base == 8000000 && cfg.idx_topk == 2048, "norms and RoPE");
  check(cfg.route_scale == 2.5 && cfg.moe_dims().route_floor == 6.103515625e-5f && cfg.topk == 8, "router");
  const auto ck = m::Checkpoint::open(dir.string());
  const auto bad = arch->validate(ck, nullptr);
  if (!bad.empty()) throw std::runtime_error(bad.front());
  check(ck.tensors().size() == 1272 && !ck.find("blk.78.attn_norm.weight") && !ck.find("blk.3.indexer.proj.weight"),
        "pack should omit MTP, routed experts and unused indexers");
  check_tp8(ck, *arch, cfg);

  if (source) return;
  write_gguf(dir, false);
  const auto wrong = m::GgufModel::open(dir.string());
  try {
    pack::plan_gguf(wrong, wrong, "");
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find("normalized expert weights") != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("accepted a router without weight normalization");
}
}  // namespace

int main(int argc, char **argv) {
  char dir[] = "glm_dsa_pack_XXXXXX";
  if (!mkdtemp(dir)) return 1;
  int rc = 0;
  try {
    const char *source = argc > 1 ? argv[1] : std::getenv("GLM_DSA_GGUF");
    run(dir, source && *source ? source : nullptr);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    rc = 1;
  }
  fs::remove_all(dir);
  return rc;
}
