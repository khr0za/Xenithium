// Changed by khr0za.
// Xenithium · the settings profile of an arch, from the registry, with the checkpoint's limits and the model layer's
// readers for the folders a setting names (a drafter, a trained bank).
#include <fstream>
#include <sstream>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::model {

namespace {

namespace st = settings;

bool is_file(const std::string &p) { return std::ifstream(p).good(); }

std::string read_text(const std::string &path) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A block drafter's config.json names its architecture (DFlash 2 or DSpine): the server's test, on the text.
bool names_block_drafter(const std::string &dir) {
  const std::string text = read_text(dir + "/config.json");
  const auto names = [&](std::string_view n) { return text.find("\"" + std::string(n) + "\"") != std::string::npos; };
  if (names(arch::kDFlash2Arch)) return true;
  for (const auto n : arch::kDSpineArchs)
    if (names(n)) return true;
  return false;
}

// A trained bank: safetensors with the selector's indexer tensors, not a checkpoint.
bool holds_trained_bank(const std::string &dir) {
  if (is_file(dir + "/config.json")) return false;
  try {
    const Checkpoint ck = Checkpoint::open(dir, false);
    for (const auto &t : ck.tensors())
      if (t.name.find("._qsa_indexer.") != std::string::npos) return true;
  } catch (const std::exception &) {
  }
  return false;
}

std::optional<st::PathVerdict> check_model_path(st::PathRole role, const std::string &dir) {
  switch (role) {
    case st::PathRole::mtp:
      if (is_file(dir + "/mtp-dense.safetensors") || is_file(dir + "/mtp-00.safetensors")) return std::nullopt;  // qwen38's, glm53's sidecar
      return st::PathVerdict{.message = "no mtp-dense.safetensors (qwen38) or mtp-00.safetensors (glm53 sidecar): not an MTP drafter?", .warning = true};
    case st::PathRole::block_drafter:
      if (names_block_drafter(dir)) return std::nullopt;
      return st::PathVerdict{.message = "config.json names no block drafter (" + arch::block_drafter_arch_names() + ")", .warning = true};
    case st::PathRole::select_bank:
      if (holds_trained_bank(dir)) return std::nullopt;
      return st::PathVerdict{.message = "no trained indexer tensors (*.safetensors with _qsa_indexer) in this folder"};
    default: return std::nullopt;
  }
}

// The checkpoint's trained positions (max_position_embeddings of the text config, else the root's).
int64_t trained_positions_of(const ModelConfig &cfg) {
  for (const auto *o : {&cfg.text(), &cfg.root()})
    if (const auto *mp = o->get("max_position_embeddings"); mp && mp->is_int()) return static_cast<int64_t>(mp->num);
  return 0;
}

}  // namespace

st::Profile arch_settings(std::string_view arch_id, const ModelConfig *cfg) {
  st::Profile p;
  for (const auto &e : arch_registry())
    if (e.id == arch_id && e.settings) p = e.settings(cfg);
  if (cfg && !p.arch.empty()) p.trained_positions = trained_positions_of(*cfg);
  p.check_path = check_model_path;
  return p;
}

std::vector<st::Profile> arch_profiles() {
  std::vector<st::Profile> out;
  for (const auto &e : arch_registry()) out.push_back(arch_settings(e.id));
  return out;
}

st::Profile arch_settings_of(const std::string &model_dir) {
  try {
    const ModelConfig cfg = ModelConfig::load(model_dir);
    for (const auto &e : arch_registry())
      if (e.matches(cfg)) return arch_settings(e.id, &cfg);
  } catch (const std::exception &) {  // no config.json (yet): the open profile
  }
  return arch_settings("");
}

}  // namespace xenithium::model
