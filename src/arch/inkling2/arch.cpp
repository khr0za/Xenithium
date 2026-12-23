// Xenithium · arch module "inkling2": the typed configuration, the byte budget and the tokenizer files of a model
// folder (include/xenithium/arch/inkling2/arch.hpp). Host only.
#include "xenithium/arch/inkling2/arch.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace xenithium::arch::inkling2 {

namespace {

using model::Component;
using model::ModelConfig;

// The bytes of the inspected pack (blueprint: release container and single-token read budget).
constexpr double kAttnBytes = 777280512.0;         // blk.* non-expert tensors and the global norms, as stored
constexpr double kEmbedBytes = 200058.0 * 2304 * 2;  // token_embd.weight, BF16
constexpr double kHeadBytes = 489741984.0;         // output.weight as Q8_0 (200,058 x 2304 x 34 / 32)
constexpr double kNvfp4Expert = 4478992.0, kQ8Expert = 8460288.0;
constexpr int kNvfp4Layers = 20, kQ8Layers = 4;
constexpr double kWindowRings = 169082880.0;  // 40 visits x 1032 cells x 2 x 8 x 128 FP16
constexpr double kConvHistory = 20447232.0;   // 48 visits x 16 slots x (1024 + 1024 + 2304 + 2304) FP32
constexpr double kKvPerToken = 32768.0;       // 8 global visits x 2 x 8 x 128 FP16
// One token's reads (the core layers count three times).
constexpr double kStepProjections = 1372760064.0, kStepControllers = 114130944.0, kStepRouters = 56647680.0, kStepOther = 10976256.0;
constexpr double kStepExperts = 1847334400.0;

// The pack section and the file it becomes in the model folder.
struct TokFile {
  const char *section, *file;
};
constexpr TokFile kTokFiles[] = {
    {"tokenizer/tokenizer.json", "tokenizer.json"},
    {"tokenizer/vocab.json", "vocab.json"},
    {"tokenizer/merges.txt", "merges.txt"},
    {"tokenizer/token_type.json", "token_type.json"},
    {"tokenizer/chat_template.jinja", "chat_template.jinja"},
};

bool is_inkling2(const ModelConfig &mc) {
  const std::string t = mc.model_type();
  return t == "inkling2_loop" || t == "inkling2";
}

class Inkling2 final : public model::Arch {
 public:
  explicit Inkling2(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "inkling2"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "inkling2 (Inkling 2 Mini, inkling2_loop): " << c_.layers << " physical layers, " << c_.visits << " visits per token, hidden " << c_.hidden
      << ", working vocab " << c_.vocab << " (eos " << c_.eos << ", pad " << c_.pad << ")\n"
      << "  attention: " << c_.q_heads << " query heads on " << c_.kv_heads << " KV heads x " << c_.head_dim << ", relative positions (" << c_.rel_dim
      << " channels, 1024 distances), no RoPE; global layers 5, 11, 17, 23, window 1024 at the others\n"
      << "  FFN: " << c_.experts << " experts top-" << c_.topk << ", inner " << c_.expert_inter << ", SiTU; NVFP4 in layers 0-19, Q8_0 in 20-23\n"
      << "  pack: " << c_.basalt_path;
    return o.str();
  }

  // The folder holds no safetensors: the tensors are in the pack (model/basalt.hpp). Names follow the pack's table.
  model::TensorRole classify(std::string_view name) const override {
    model::TensorRole r;
    if (name == "token_embd.weight") r.comp = Component::embedding;
    else if (name == "output.weight") r.comp = Component::lm_head;
    else if (name.starts_with("dspark.")) r.comp = Component::mtp;
    else if (name.starts_with("v.") || name.starts_with("mm.")) r.comp = Component::vision;
    else if (name.ends_with("norm.weight")) r.comp = Component::norm;
    else if (name.starts_with("blk.")) {
      const size_t dot = name.find('.', 4);
      if (dot != std::string_view::npos) {
        r.layer = std::atoi(std::string(name.substr(4, dot - 4)).c_str());
        const std::string_view rest = name.substr(dot + 1);
        if (rest.starts_with("attn")) r.comp = Component::attention;
        else if (rest.find("gate_inp") != std::string_view::npos || rest.find("exp_probs") != std::string_view::npos) r.comp = Component::router;
        else if (rest.starts_with("loop")) r.comp = Component::hyper_connection;
      }
    }
    return r;
  }

  // The pack's own checks run when it opens (BasaltFile::open: directory, tensor table, expert layout). The folder's
  // checkpoint view has nothing to check.
  std::vector<std::string> validate(const model::Checkpoint &, std::vector<std::string> *warnings) const override {
    std::vector<std::string> problems;
    if (!std::filesystem::is_regular_file(c_.basalt_path)) problems.push_back("config.json: basalt_file " + c_.basalt_path + " is not a file");
    if (warnings) warnings->push_back("inkling2: the tensors are in the pack. Its directory, tensor table and expert layout are checked when the pack opens");
    return problems;
  }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    if (p.cards != 1) throw std::runtime_error("inkling2: the budget models one card. TP2 and the hybrid split are not in it");
    if (p.drafter) throw std::runtime_error("inkling2: the budget has no DSpark drafter yet");
    const double experts_resident = 128.0 * (kNvfp4Layers * kNvfp4Expert + kQ8Layers * kQ8Expert);
    const double ctx = static_cast<double>(p.kv_tokens > 0 ? p.kv_tokens : p.context * p.seqs);
    model::Budget b;
    b.rows = {
        {"projections, norms, routers, loop controllers", kAttnBytes, kStepProjections + kStepControllers + kStepRouters + kStepOther,
         "Q8_0 projections as stored; the 12 core layers are read three times per token"},
        {"embedding", p.embed_on_host ? 0.0 : kEmbedBytes, 0, "BF16, one row per token"},
        {"head", kHeadBytes, kHeadBytes, "Q8_0 from the pack's BF16 rows, 200,058 rows"},
        {"window KV rings", kWindowRings * p.seqs, 0, "40 visits x 1032 cells, FP16"},
        {"shortconv history", kConvHistory * p.seqs, 0, "48 visits x 16 slots, FP32"},
        {"global KV", kKvPerToken * ctx, 0, "8 visits, FP16, 32,768 B per position"},
    };
    b.kv_bytes_per_token = kKvPerToken;
    b.expert_bytes = experts_resident / (128.0 * c_.layers);
    b.experts_per_card = static_cast<int64_t>(c_.experts) * c_.layers;
    b.expert_step_bytes = kStepExperts;
    b.unique_experts = c_.topk;
    for (const auto &r : b.rows) b.resident_non_expert += r.resident_bytes;
    const double left = (p.vram_gib - p.reserve_gib) * 1073741824.0 - b.resident_non_expert;
    b.hot_experts_fit = std::clamp<int64_t>(static_cast<int64_t>(left / b.expert_bytes), 0, b.experts_per_card);
    double step = b.expert_step_bytes;
    for (const auto &r : b.rows) step += r.step_bytes;
    b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
    b.notes.push_back("every expert must be resident: the runtime has no cold-expert path (" + std::to_string(static_cast<long long>(experts_resident)) + " B)");
    b.notes.push_back("the vision tower and the DSpark tensors of the pack are not loaded");
    return b;
  }

  // The runtime reads the pack itself (arch/inkling2/model.hpp): no tensor goes through the dense store.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override { return {}; }

 private:
  Config c_;
};

}  // namespace

Config Config::parse(const ModelConfig &mc) {
  if (!is_inkling2(mc)) throw std::runtime_error("config.json: model_type '" + mc.model_type() + "' is not inkling2_loop");
  Config c;
  const json::Value &r = mc.root();
  c.basalt_file = ModelConfig::need_str(r, "basalt_file");
  if (c.basalt_file.empty()) throw std::runtime_error("config.json: basalt_file is empty");
  const std::filesystem::path p(c.basalt_file);
  c.basalt_path = p.is_absolute() ? p.string() : (std::filesystem::path(mc.dir()) / p).string();
  c.vocab = ModelConfig::int_or(r, "vocab_size", c.vocab);
  c.eos = ModelConfig::int_or(r, "eos_token_id", c.eos);
  c.pad = ModelConfig::int_or(r, "pad_token_id", c.pad);
  c.trained_context = ModelConfig::int_or(r, "max_position_embeddings", c.trained_context);
  if (c.vocab < 1 || c.eos < 0 || c.eos >= c.vocab || c.pad >= c.vocab) throw std::runtime_error("config.json: vocab_size, eos_token_id or pad_token_id out of range");
  return c;
}

void Config::apply_pack(const model::BasaltFile &pack) {
  const std::string *arch = pack.meta().get_string("arch");
  if (!arch || *arch != "inkling2") throw std::runtime_error(pack.path() + ": meta.arch is not inkling2");
  vocab = pack.vocab();
  if (pack.eos() >= 0) eos = pack.eos();
  if (pack.pad() >= 0) pad = pack.pad();
  if (pack.layers() > 0) layers = pack.layers();
  if (pack.hidden() > 0) hidden = pack.hidden();
  if (pack.expert_count() > 0) experts = pack.expert_count();
  if (pack.expert_inter() > 0) expert_inter = pack.expert_inter();
}

int export_tokenizer_files(const model::BasaltFile &pack, const std::string &model_dir, bool overwrite) {
  int written = 0;
  for (const TokFile &f : kTokFiles) {
    const std::filesystem::path out = std::filesystem::path(model_dir) / f.file;
    if (!overwrite && std::filesystem::exists(out)) continue;
    const std::string_view text = pack.section_text(f.section);
    std::ofstream o(out, std::ios::binary | std::ios::trunc);
    o.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!o) throw std::runtime_error("cannot write " + out.string());
    ++written;
  }
  return written;
}

bool ensure_tokenizer_files(const std::string &model_dir, std::string &err) {
  try {
    if (!std::filesystem::is_regular_file(std::filesystem::path(model_dir) / "config.json")) return true;
    const ModelConfig mc = ModelConfig::load(model_dir);
    if (!is_inkling2(mc)) return true;
    bool all = true;
    for (const TokFile &f : kTokFiles) all = all && std::filesystem::exists(std::filesystem::path(model_dir) / f.file);
    if (all) return true;
    const Config c = Config::parse(mc);
    const model::BasaltFile pack = model::BasaltFile::open(c.basalt_path);
    export_tokenizer_files(pack, model_dir);
    return true;
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

void write_model_dir(const std::string &basalt_path, const std::string &model_dir) {
  const model::BasaltFile pack = model::BasaltFile::open(basalt_path);
  std::filesystem::create_directories(model_dir);
  std::string path;
  for (const char c : std::filesystem::absolute(basalt_path).string()) {
    if (c == '"' || c == '\\') path += '\\';
    path += c;
  }
  const std::filesystem::path cfg = std::filesystem::path(model_dir) / "config.json";
  std::ofstream o(cfg, std::ios::binary | std::ios::trunc);
  o << "{\n  \"model_type\": \"inkling2_loop\",\n  \"basalt_file\": \"" << path << "\"\n}\n";
  o.close();
  if (!o) throw std::runtime_error("cannot write " + cfg.string());
  export_tokenizer_files(pack, model_dir, true);
}

// The settings the inkling2 runtime reads: the general ones, the MoE cards (XEN_Q38_TP, XEN_Q38_CARD: --tp 1 or 2 and
// --card N) and XEN_MTP (--mtp dspark: the pack's DSpark drafter). Every expert is on the card: serve.cpp refuses the
// flags of the rest.
settings::Profile settings_profile(const ModelConfig *) {
  settings::Profile p;
  p.arch = "inkling2";
  p.has = {settings::Capability::moe_runtime_cards};
  p.reads = {"XEN_MTP"};
  p.setup_key = "XEN_Q38_TP";
  return p;
}

model::ArchEntry entry() {
  return {
      "inkling2",
      "Inkling 2 Mini (inkling2_loop): 24 layers in 48 visits, relative-position attention, 128-expert SiTU MoE (NVFP4 / Q8_0), from a .basalt pack",
      "Inkling 2 Mini MoE",
      "inkling2_loop",
      [](const ModelConfig &mc) { return is_inkling2(mc); },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Inkling2>(Config::parse(mc)); },
      settings_profile,
      "Inkling 2 Mini MoE",
  };
}

}  // namespace xenithium::arch::inkling2
