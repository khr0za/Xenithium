// Changed by khr0za.
// The launcher's settings catalog, env files, validation and model scan.
#include "settings.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <fstream>
#include <filesystem>
#include <set>
#include <sstream>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/docs.hpp"
#include "xenithium/settings/resolve.hpp"
#include "xenithium/settings/state_dir.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/model_dir.hpp"
#include "xenithium/util/video.hpp"

namespace {
// a block drafter directory's config.json names its architecture (DFlashConfig::is_dflash's test): DFlash 2 or DSpine
bool is_dflash_dir(const std::string &dir) {
  std::ifstream f(dir + "/config.json");
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  const auto names = [&](std::string_view n) { return s.find("\"" + std::string(n) + "\"") != std::string::npos; };
  if (names(xenithium::arch::kDFlash2Arch)) return true;
  for (const auto n : xenithium::arch::kDSpineArchs)
    if (names(n)) return true;
  return false;
}
}  // namespace

namespace xenithium::launch {

namespace {

bool parse_int(const std::string &v, int64_t &out) {
  if (v.empty()) return false;
  char *end = nullptr;
  errno = 0;
  const long long x = std::strtoll(v.c_str(), &end, 10);
  if (errno || *end) return false;
  out = x;
  return true;
}

bool parse_num(const std::string &v, double &out) {
  if (v.empty()) return false;
  char *end = nullptr;
  out = std::strtod(v.c_str(), &end);
  return !*end && std::isfinite(out);
}

}  // namespace

const Spec *Catalog::find(std::string_view key) const {
  for (const auto &s : specs)
    if (s.key == key) return &s;
  return nullptr;
}

namespace {

Kind launcher_kind(settings::Kind k) {
  switch (k) {
    case settings::Kind::integer: return Kind::Int;
    case settings::Kind::real: return Kind::Float;
    case settings::Kind::toggle: return Kind::Bool;
    case settings::Kind::choice: return Kind::Choice;
    case settings::Kind::path: return Kind::Path;
    case settings::Kind::text:
    case settings::Kind::int_list:
    case settings::Kind::choice_list: return Kind::Text;
  }
  return Kind::Text;
}

// The flag column of a setting no server reads (docs/server-env.md).
constexpr std::string_view kFrontEndFlag = "(launcher)";

bool has_word(const settings::Setting &s, std::string_view w) {
  return std::ranges::find(s.bounds.words, w) != s.bounds.words.end();
}

// The launcher's row of one catalog entry.
Spec spec_of(const settings::Setting &e) {
  Spec s;
  s.key = std::string(e.key);
  s.label = std::string(e.label);
  s.group = std::string(settings::group_name(e.group));
  s.kind = launcher_kind(e.kind);
  for (const settings::Choice &c : e.bounds.choices) {
    s.choices.emplace_back(c.value);
    if (!c.name.empty()) s.names.emplace_back(std::string(c.value), std::string(c.name));
  }
  for (const settings::Choice &c : e.names) s.names.emplace_back(std::string(c.value), std::string(c.name));
  s.unit = std::string(e.unit);
  if (std::isfinite(e.bounds.lo)) s.lo = e.bounds.lo;
  if (std::isfinite(e.bounds.hi)) s.hi = e.bounds.hi;
  s.multiple = e.bounds.multiple_of;
  s.allow_empty = e.bounds.empty_ok;
  s.allow_auto = e.kind == settings::Kind::integer && has_word(e, "auto");
  s.path_file = e.path == settings::PathRole::file || e.path == settings::PathRole::ranking;
  s.path_auto = e.kind == settings::Kind::path && has_word(e, "auto");
  s.diag = e.delivery == settings::Delivery::environment;
  s.hidden = e.hidden;
  s.def = settings::catalog().default_of(e);
  s.flag = e.delivery == settings::Delivery::front_end ? std::string(kFrontEndFlag) : std::string(e.flag);
  s.help = settings::docs_cell(e);
  s.brief = std::string(e.brief);
  return s;
}

}  // namespace

Catalog library_catalog() {
  Catalog cat;
  for (const settings::Setting &e : settings::catalog().all())
    if (!e.key.empty()) cat.specs.push_back(spec_of(e));
  for (const Spec &s : cat.specs)
    if (std::ranges::find(cat.groups, s.group) == cat.groups.end()) cat.groups.push_back(s.group);
  return cat;
}

Values defaults_of(const Catalog &cat) {
  Values v;
  for (const auto &s : cat.specs) v[s.key] = expand_home(s.def);
  return v;
}

// ---- env files ------------------------------------------------------------------------------

std::string home_dir() { return std::string(util::env_text("HOME").value_or("")); }

std::string tilde(std::string_view path) {
  const std::string h = home_dir();
  if (!h.empty() && path.size() >= h.size() && path.substr(0, h.size()) == h && (path.size() == h.size() || path[h.size()] == '/'))
    return "~" + std::string(path.substr(h.size()));
  return std::string(path);
}

void apply_values(EnvFile &f, const Values &vals, const Values &defaults, const Catalog &cat, bool keep_present) {
  const Values cur = f.values();
  for (const auto &s : cat.specs) {
    const auto v = vals.find(s.key);
    if (v == vals.end()) continue;
    const auto c = cur.find(s.key);
    if (c != cur.end() && c->second == v->second) continue;  // unchanged: the line stays as written ($HOME, quotes, comments)
    const auto d = defaults.find(s.key);
    if (d != defaults.end() && d->second == v->second && !(keep_present && c != cur.end())) f.erase(s.key);
    else f.set(s.key, v->second);
  }
}

// ---- validation -----------------------------------------------------------------------------

// The launcher judges through the settings library: one evaluator for the server, the launcher and --check.

namespace {

// The library's values from the launcher's.
settings::Values library_values(const Values &vals) { return settings::Values(vals.begin(), vals.end()); }

}  // namespace

settings::Profile profile_for(std::string_view arch, const Limits &limits) {
  settings::Profile p = model::arch_settings(arch);
  p.max_context = limits.max_context;
  p.max_hot = limits.max_hot;
  p.trained_positions = limits.trained;
  return p;
}

const settings::Setting *catalog_entry(const Spec &s) { return settings::catalog().find(s.key); }

const model::ArchEntry *arch_entry(std::string_view arch) {
  for (const model::ArchEntry &e : model::arch_registry())
    if (e.id == arch) return &e;
  return nullptr;
}

std::string scope_name(const Spec &s) {
  const settings::Setting *e = catalog_entry(s);
  if (!e || e->needs.empty()) return "every model";
  std::string archs;
  for (const settings::Profile &p : model::arch_profiles())
    if (settings::applies(*e, p)) archs += (archs.empty() ? "" : ", ") + std::string(p.arch);
  return archs.empty() ? "no model of this build" : archs + " only";
}

bool applies(const Spec &s, std::string_view arch) {
  const settings::Setting *e = catalog_entry(s);
  return !e || settings::applies(*e, model::arch_settings(arch));
}

std::string unused_reason(const Spec &s, std::string_view arch, const Values &vals) {
  const settings::Setting *e = catalog_entry(s);
  if (!e) return "";
  return settings::unused_reason(*e, library_values(vals), model::arch_settings(arch));
}

namespace {
// The archs this build serves scale their rotary past the trained positions (or attend within windows).
bool scales_rope(std::string_view arch) { return arch_entry(arch) != nullptr; }
constexpr int64_t kMaxContext = 1048576;  // the attention kernels' limit (kernels:kQsaMaxTokens)
}  // namespace

int64_t max_context_of(const ModelInfo &m) { return scales_rope(m.arch) ? kMaxContext : 0; }

int64_t trained_positions_of(const ModelInfo &m) { return scales_rope(m.arch) ? m.max_positions : 0; }

double yarn_factor_for(int64_t context, int64_t trained) {
  if (trained <= 0 || context <= trained) return 1.0;
  return static_cast<double>((context * 100 + trained - 1) / trained) / 100.0;
}

std::string yarn_note(std::string_view arch, int64_t context, int64_t trained) {
  const int64_t cap = (std::max<int64_t>(context, 64) + 63) / 64 * 64;  // the load rounds the context up to 64
  if (trained <= 0 || cap <= trained) return "";
  if (model::arch_settings(arch).windowed_rotary)
    return "past the " + with_commas(trained) + " trained positions: no YaRN needed (its rotary layers attend within a window)";
  char f[32];
  std::snprintf(f, sizeof f, "%.2f", yarn_factor_for(cap, trained));
  return "past the " + with_commas(trained) + " trained positions: YaRN factor " + f + " on every request (numerics change, short requests too)";
}

int64_t max_hot_of(const ModelInfo &m) {
  // XEN_HOT counts the routed experts in VRAM over ALL MoE layers (TP2: every hot expert is split over both cards).
  if (is_moe_arch(m.arch) && m.experts > 0 && m.moe_layers > 0) return m.moe_layers * m.experts;
  return 0;
}

std::vector<uint32_t> detected_card_ids(const std::string &drm_dir) {
  std::vector<std::pair<int, uint32_t>> found;  // (card number, PCI id)
  std::error_code ec;
  for (const auto &e : std::filesystem::directory_iterator(drm_dir, ec)) {
    const std::string n = e.path().filename().string();
    // cardN only (not the connectors cardN-DP-1, which link to the same device)
    if (n.size() < 5 || n.compare(0, 4, "card") != 0 || !std::all_of(n.begin() + 4, n.end(), [](char ch) { return std::isdigit(static_cast<unsigned char>(ch)); }))
      continue;
    std::ifstream f(e.path() / "device" / "device");
    std::string s;
    if (!std::getline(f, s)) continue;
    char *end = nullptr;
    const unsigned long id = std::strtoul(s.c_str(), &end, 16);
    if (!end || end == s.c_str() || !xenithium::util::is_battlemage(static_cast<uint32_t>(id))) continue;
    found.emplace_back(std::atoi(n.c_str() + 4), static_cast<uint32_t>(id));
  }
  std::sort(found.begin(), found.end());
  std::vector<uint32_t> ids;
  for (const auto &[num, id] : found) ids.push_back(id);
  return ids;
}

std::vector<uint32_t> setup_card_ids(const std::vector<uint32_t> &ids, int cards, int tp1_card) {
  if (cards == 1) return tp1_card >= 0 && tp1_card < static_cast<int>(ids.size()) ? std::vector<uint32_t>{ids[static_cast<size_t>(tp1_card)]} : std::vector<uint32_t>{};
  return {ids.begin(), ids.begin() + std::min<ptrdiff_t>(std::max(cards, 0), static_cast<ptrdiff_t>(ids.size()))};
}

CardsSummary cards_summary(const std::vector<uint32_t> &ids, std::string_view emu_card, std::string_view launch_profile, size_t first_card) {
  namespace u = xenithium::util;
  namespace rt = xenithium::rt;
  CardsSummary out;
  std::vector<rt::FabricCard> fabric;
  try {
    for (size_t i = 0; i < ids.size(); ++i) {
      const size_t card = first_card + i;
      const u::CardSpec *spec = u::card_by_pci(ids[i]);
      if (!spec) {  // an unlisted Battlemage id: the server identifies it by its cores and memory at start
        char b[96];
        std::snprintf(b, sizeof b, "card %zu: Battlemage pci id %04x, not in the card table (identified at start)", card, ids[i]);
        out.lines.push_back(b);
        continue;
      }
      const auto vram = static_cast<uint64_t>(spec->l0_gib * 1073741824.0);  // what the device reports (rt::card_view's input)
      const u::CardView v = u::card_view(ids[i], spec->name, spec->xe_cores, vram, u::emu_card_key(emu_card, card));
      out.lines.push_back("card " + std::to_string(card) + ": " + v.describe());
      fabric.push_back({.view = v, .threads_per_xve = rt::kXe2ThreadsPerXve, .clock_mhz = spec->max_mhz});
    }
    if (fabric.empty()) {
      out.lines.push_back("profile: decided at start (no card of the table found)");
      out.ok = false;
      return out;
    }
    const rt::FabricProfile fp = rt::resolve_fabric_profile(fabric, launch_profile);
    out.lines.push_back("profile: " + fp.describe());
    for (const auto &w : fp.warnings) out.lines.push_back("profile: " + w);
  } catch (const std::exception &e) {  // a value the server refuses at start (an emulated or profile card larger than the cards)
    out.lines.push_back(e.what());
    out.ok = false;
  }
  return out;
}

std::string hot_description(const ModelInfo &m, const memory::Plan *plan) {
  if (!is_moe_arch(m.arch)) return "";
  std::string s;
  const int cards = plan ? plan->demand.cards : 2;
  if (m.experts > 0 && m.moe_layers > 0)
    s += with_commas(m.experts * m.moe_layers) + " routed experts in all (" + std::to_string(m.experts) + " per layer x " + std::to_string(m.moe_layers) +
         " MoE layers); " +
         (cards == 1   ? std::string("each hot one is whole on the card")
          : cards == 4 ? std::string("each hot one is split over the four cards (a quarter of its bytes on each)")
                       : std::string("each hot one is split over both cards (half of its bytes on each)"));
  if (plan)
    s += ". With these settings " + std::string(plan->demand.exact ? "" : "~") + with_commas(plan->hot_experts) + " experts fit (" +
         memory::gib_text(plan->hot_gib) + " GiB per card)";
  return s + ". 0 / empty = auto (as many as fit)";
}

bool moves_memory(std::string_view key) {
  static const char *const keys[] = {"XEN_MODEL", "XEN_SLOTS", "XEN_CONTEXT", "XEN_KV", "XEN_KV_SPLIT", "XEN_KV_POOL_TOKENS", "XEN_RESERVE", "XEN_TP", "XEN_Q38_TP", "XEN_EMU_CARD",
                                     "XEN_HOT", "XEN_MTP", "XEN_DRAFTER", "XEN_DRAFTER_MODEL", "XEN_DRAFTER_MTP_FROM", "XEN_DRAFTER_INT4",
                                     "XEN_SEG_ROWS", "XEN_DRAFT_VOCAB", "XEN_PREFILL_CHUNK", "XEN_PREFILL_GEMM", "XEN_PREFILL_W4", "XEN_PREFILL_ATTN", "XEN_ATTN_SELECT", "XEN_PREFILL_SELECT",
                                     "XEN_LM_HEAD", "XEN_VISION", "XEN_VISION_MAX_PIXELS", "XEN_VISION_IMAGES", "XEN_WARMUP", "XEN_PREFILL_COLD_STAGE", "XEN_PREFILL_FETCH",
                                     "XEN_QSA_PREFILL", "XEN_QSA_PREFILL_ROWS",
                                     "XEN_PREFIX_CACHE", "XEN_PREFIX_CACHE_GIB"};
  for (const char *k : keys)
    if (key == k) return true;
  return false;
}

std::vector<std::string> whatif_values(const Spec &s, const std::string &current, const std::vector<std::string> &extra) {
  std::vector<std::string> v;
  auto add = [&](const std::string &x) {
    if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
  };
  if (s.kind == Kind::Bool) v = {"1", "0"};
  else if (s.kind == Kind::Choice) v = s.choices;
  else if (s.kind == Kind::Int || s.kind == Kind::Float) {
    for (const auto &c : s.choices) add(c);
    if (v.empty()) return v;  // a free number: nothing to compare with
    add(current);
    auto numeric = [](const std::string &x) {
      double d;
      return parse_num(x, d);
    };
    std::stable_sort(v.begin(), v.end(), [&](const std::string &a, const std::string &b) {  // words (auto) first, numbers ascending
      const bool na = numeric(a), nb = numeric(b);
      if (na != nb) return !na;
      double x = 0, y = 0;
      return na && parse_num(a, x) && parse_num(b, y) && x < y;
    });
  } else if (s.kind == Kind::Path && !extra.empty()) {
    if (s.allow_empty) add("");
    for (const auto &e : extra) add(e);
    add(current);
  }
  if (v.size() > 8) {  // keep the current value in a cut list
    const bool had = std::find(v.begin(), v.begin() + 8, current) != v.begin() + 8;
    v.resize(8);
    if (!had) v.back() = current;
  }
  return v.size() < 2 ? std::vector<std::string>{} : v;
}

std::string whatif_name(const Spec &s, const std::string &v) {
  if (s.kind == Kind::Bool) return v == "1" ? "on" : "off";
  if (v.empty()) return "(none)";
  if (s.kind == Kind::Path) {
    const size_t sl = v.find_last_of('/');
    return sl == std::string::npos ? v : v.substr(sl + 1);
  }
  double d;
  if (s.kind == Kind::Int && parse_num(v, d) && std::fabs(d) >= 10000) return with_commas(static_cast<int64_t>(d));
  return v;
}

std::vector<Issue> plan_issues(const memory::Plan &p, bool server_running) {
  const std::string_view host_ram = settings::engine_rule(settings::EngineRule::host_memory).id;
  const std::string_view vram = settings::engine_rule(settings::EngineRule::memory).id;
  std::vector<Issue> out;
  for (const settings::Finding &f : p.findings) {
    if (f.severity != settings::Severity::error && f.severity != settings::Severity::warning) continue;
    // a running server's host RAM is counted in what is free now: stopping it frees that
    const bool counted_server = server_running && f.rule == host_ram;
    // the VRAM side is an estimate the load checks again on the cards (it measures them): it warns, the load decides
    const bool estimate = f.rule == vram;
    std::string msg = memory::refusal_text(f);
    if (counted_server) msg += "; a running server's memory is counted, stop it first";
    out.push_back({f.keys.empty() ? std::string() : f.keys.front(), std::move(msg), f.severity == settings::Severity::error && !counted_server && !estimate});
  }
  return out;
}

std::string check_value(const Spec &s, const std::string &v, std::string_view arch, const std::string &root, bool *warn_only, int64_t max_context) {
  if (warn_only) *warn_only = false;
  const settings::Setting *e = catalog_entry(s);
  if (!e) return "";  // a key of the file this build does not know: passed on as written
  const auto f = settings::check_setting(*e, v, profile_for(arch, {.max_context = max_context}), root);
  if (!f) return "";
  if (warn_only) *warn_only = f->severity == settings::Severity::warning;
  return f->message;
}

std::vector<std::string> ffmpeg_candidates() {
  std::vector<std::string> out;
  std::set<std::string> seen;
  auto take = [&](const std::string &p) {
    xenithium::util::VideoTools vt;
    std::string why;
    if (!xenithium::util::find_video_tools(p, vt, why)) return;
    std::error_code ec;
    const std::string real = std::filesystem::canonical(vt.ffmpeg, ec).string();
    if (seen.insert(ec ? vt.ffmpeg : real).second) out.push_back(vt.ffmpeg);
  };
  take(std::string(xenithium::util::kDefaultFfmpeg));  // PATH (else the first install place the server would pick)
  for (const std::string &p : xenithium::util::ffmpeg_install_paths()) take(p);
  return out;
}

std::vector<Issue> validate(const Values &vals, std::string_view arch, const std::string &root, int64_t max_context, int64_t max_hot,
                            int64_t trained) {
  const settings::Values values = library_values(vals);
  const settings::Report r = settings::check(
      {.values = values, .profile = profile_for(arch, {.max_context = max_context, .max_hot = max_hot, .trained = trained}), .root = root});
  std::vector<Issue> out;
  for (const settings::Finding &f : r.findings)
    // an unused setting's value is not judged here: the launch sends it at its default (launch_values)
    if ((f.severity == settings::Severity::error || f.severity == settings::Severity::warning) && !f.rule.starts_with("unused."))
      out.push_back({f.keys.empty() ? std::string() : f.keys.front(), f.message, f.severity == settings::Severity::error});
  return out;
}

std::string with_commas(int64_t v) {
  std::string s = std::to_string(v < 0 ? -v : v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return v < 0 ? "-" + s : s;
}

std::string human_bytes(uint64_t b) {
  char buf[32];
  const double g = static_cast<double>(b) / (1024.0 * 1024 * 1024);
  if (g >= 100) std::snprintf(buf, sizeof buf, "%.0f GiB", g);
  else if (g >= 1) std::snprintf(buf, sizeof buf, "%.1f GiB", g);
  else if (b >= 1024 * 1024) std::snprintf(buf, sizeof buf, "%.0f MiB", static_cast<double>(b) / (1024.0 * 1024));
  else std::snprintf(buf, sizeof buf, "%.0f KiB", static_cast<double>(b) / 1024.0);
  return buf;
}

std::string group_brief(std::string_view group) {
  static const std::pair<const char *, const char *> t[] = {
      {"Model & network", "What is served and where clients reach it: the checkpoint, its name in the API, the chat template, the address and port."},
      {"Capacity & memory", "How much the server holds at once: parallel requests (slots), the longest conversation, the KV cache, and for MoE models how many experts live in GPU memory and which ones."},
      {"Speculative decoding", "A small drafter guesses the next tokens and the model checks several at once: the same output, up to ~2x faster for one or two streams."},
      {"Prompt processing & cache", "How prompts are read (prefill) while others are generating, and the prefix cache that lets a conversation's next turn skip what was already read."},
      {"Numerics & kernels", "Precision and kernel choices. The defaults are measured and safe; change them for A/B tests. Settings marked as changing numerics alter the output slightly."},
      {"Queue & connections", "What happens when every slot is busy: how many requests may wait, in which order, and for how long."},
      {"Sampling defaults", "How requests that do not choose their own sampling get sampled: temperature, top-p / top-k / min-p and the penalties. A request's own values always win; empty = the model's recommended values (generation_config.json)."},
      {"Runtime", "The server process itself: sampler threads, warm-up, status log, and a GPU-less stub engine for API tests."},
      {"Diagnostics", "Extra logging, profiling and reporting for debugging and benchmarks; the logging and profiling slow the server down. Off for normal use."},
      {"Other", "Settings the script or docs know but the launcher has no description for yet; edited as plain text."},
  };
  for (const auto &[g, d] : t)
    if (group == g) return d;
  return "";
}

bool reads_mtp(std::string_view arch) {
  const settings::Setting *mtp = settings::catalog().find("XEN_MTP");
  return mtp && arch_entry(arch) && settings::applies(*mtp, model::arch_settings(arch));
}

bool is_moe_arch(std::string_view arch) { return model::arch_settings(arch).has.has(settings::Capability::expert_tiering); }

std::string default_experts_root(const std::string &root) { return settings::experts_root(settings::process_environment(), root); }

std::string experts_dir_of(const std::string &experts_root, const ModelInfo &m) { return m.name.empty() ? "" : join_path(experts_root, m.name); }

namespace {
// XRC1 header: magic, layers, experts (model/route_counts.hpp).
bool xrc_header(const std::string &path, int &layers, int &experts) {
  std::ifstream f(path, std::ios::binary);
  uint32_t magic = 0;
  int32_t l = 0, e = 0;
  if (!f.read(reinterpret_cast<char *>(&magic), 4) || !f.read(reinterpret_cast<char *>(&l), 4) || !f.read(reinterpret_cast<char *>(&e), 4)) return false;
  if (magic != 0x31435258u || l <= 0 || e <= 0) return false;
  layers = l, experts = e;
  return true;
}
bool xrc_counts(const std::string &path, const ModelInfo &m, std::vector<double> &c) {
  int l = 0, e = 0;
  if (!xrc_header(path, l, e) || l != m.layers || e != m.experts) return false;
  std::ifstream f(path, std::ios::binary);
  f.seekg(12);
  c.resize(static_cast<size_t>(l) * e);
  return static_cast<bool>(f.read(reinterpret_cast<char *>(c.data()), static_cast<std::streamsize>(c.size() * 8)));
}
}  // namespace

ExpertFile expert_file(const std::string &value, const std::string &file, const std::string &root, const std::string &experts_root, const ModelInfo &m) {
  ExpertFile f;
  f.is_auto = value == "auto";
  if (f.is_auto) f.path = m.name.empty() ? "" : join_path(experts_dir_of(experts_root, m), file);
  else if (!value.empty()) f.path = value[0] == '/' ? value : join_path(root, expand_home(value));
  if (f.path.empty()) return f;
  struct stat st{};
  if (stat(f.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return f;
  f.exists = true;
  f.bytes = static_cast<uint64_t>(st.st_size);
  f.mtime = static_cast<int64_t>(st.st_mtime);
  if (!xrc_header(f.path, f.layers, f.experts)) {
    f.error = "not an XRC1 routing-counts file";
    return f;
  }
  if (m.layers > 0 && m.experts > 0 && (f.layers != m.layers || f.experts != m.experts)) {
    f.error = "made for another model (" + std::to_string(f.layers) + " layers x " + std::to_string(f.experts) + " experts, this one has " +
              std::to_string(m.layers) + " x " + std::to_string(m.experts) + ")";
    return f;
  }
  f.shape_ok = static_cast<uint64_t>(12) + static_cast<uint64_t>(f.layers) * f.experts * 8 <= f.bytes;
  if (!f.shape_ok) f.error = "a short file";
  return f;
}

bool rank_coverage(const std::string &path, const ModelInfo &m, int64_t hot, double &ranked, double &fallback) {
  std::vector<double> c;
  if (hot <= 0 || !is_moe_arch(m.arch) || !xrc_counts(path, m, c)) return false;
  const int L = static_cast<int>(m.layers), E = static_cast<int>(m.experts);
  double total = 0;
  for (const double x : c) total += x;
  if (total <= 0) return false;
  double r = 0, d = 0;
  {  // the global top `hot` (layer, expert) pairs vs hot / layers of the lowest ids per layer
    const int64_t h = std::min<int64_t>(hot, static_cast<int64_t>(L) * E);
    std::vector<double> all = c;
    std::partial_sort(all.begin(), all.begin() + h, all.end(), std::greater<double>());
    for (int64_t i = 0; i < h; ++i) r += all[static_cast<size_t>(i)];
    for (int l = 0; l < L; ++l) {
      const int64_t n = std::min<int64_t>(h / L + (l < h % L ? 1 : 0), E);
      for (int64_t e = 0; e < n; ++e) d += c[static_cast<size_t>(l) * E + static_cast<size_t>(e)];
    }
  }
  ranked = r / total, fallback = d / total;
  return true;
}

std::string age_text(int64_t mtime) {
  const int64_t s = std::max<int64_t>(0, static_cast<int64_t>(std::time(nullptr)) - mtime);
  if (s < 90) return "just now";
  if (s < 90 * 60) return std::to_string(s / 60) + " min ago";
  if (s < 36 * 3600) return std::to_string(s / 3600) + " h ago";
  return std::to_string(s / 86400) + " days ago";
}

std::string display_value(const Spec &s, const std::string &v) {
  for (const auto &[val, name] : s.names)
    if (val == v) return name;
  if (s.kind == Kind::Bool) return v == "1" ? "on" : v == "0" || v.empty() ? "off" : v;
  if (s.kind == Kind::Path) return tilde(v);
  int64_t x = 0;
  if (s.kind == Kind::Int && parse_int(v, x)) return with_commas(x) + (s.unit.empty() ? "" : " " + s.unit);
  if (s.kind == Kind::Float && !v.empty() && !s.unit.empty()) return v + " " + s.unit;
  return v;
}

// ---- files and models -----------------------------------------------------------------------

bool read_text(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool is_pointer_env(const std::string &path) {
  if (path.size() >= 10 && path.substr(path.size() - 10) == "server.env" && (path.size() == 10 || path[path.size() - 11] == '/')) return true;
  std::string text;
  return read_text(path, text) && EnvFile::parse(text).has("XEN_MODEL_ENV");
}

namespace {

// The process's umask, read without changing it: umask(2) sets as it reads, a race with the other threads.
mode_t current_umask() {
  constexpr mode_t kUsualUmask = 022;
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.starts_with("Umask:")) return static_cast<mode_t>(std::strtoul(line.c_str() + 6, nullptr, 8));
  return kUsualUmask;
}

}  // namespace

bool write_text_atomic(const std::string &path, const std::string &text, std::string *err, std::optional<mode_t> mode) {
  const auto fail = [&](const std::string &why) {
    if (err) *err = why;
    return false;
  };
  // A temporary of its own (mkostemp: a new random name, created with O_EXCL): two writers of one file never share it,
  // and a symlink planted at a name known in advance is never followed.
  std::string tmp = path + ".XXXXXX";
  const int fd = ::mkostemp(tmp.data(), O_CLOEXEC);
  if (fd < 0) return fail("cannot write next to " + path + ": " + std::strerror(errno));
  constexpr mode_t kNewFileMode = 0666;  // what open(2) gives a new file before the umask
  bool ok = ::fchmod(fd, mode.value_or(kNewFileMode & ~current_umask())) == 0;
  for (size_t off = 0; ok && off < text.size();) {
    const ssize_t w = ::write(fd, text.data() + off, text.size() - off);
    if (w < 0 && errno == EINTR) continue;
    ok = w > 0;
    if (ok) off += static_cast<size_t>(w);
  }
  const int write_errno = errno;
  ok = ::close(fd) == 0 && ok;
  if (!ok) {
    ::unlink(tmp.c_str());
    return fail("cannot write " + tmp + ": " + std::strerror(write_errno));
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    const std::string why = std::strerror(errno);
    ::unlink(tmp.c_str());
    return fail("rename to " + path + ": " + why);
  }
  return true;
}

bool ensure_private_dir(const std::string &path, std::string *err) {
  constexpr mode_t kPrivateDirMode = 0700;
  const auto fail = [&](const std::string &why) {
    if (err) *err = why;
    return false;
  };
  if (::mkdir(path.c_str(), kPrivateDirMode) == 0) return true;
  if (errno != EEXIST) return fail("cannot make the folder " + path + ": " + std::strerror(errno));
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return fail(path + " is not a folder");
  if (st.st_uid != ::geteuid()) return fail(path + " belongs to another account; the launcher keeps its state in a folder of its own");
  if ((st.st_mode & 07777) != kPrivateDirMode && ::chmod(path.c_str(), kPrivateDirMode) != 0)
    return fail("cannot make " + path + " private: " + std::strerror(errno));
  return true;
}

bool is_dir(const std::string &p) {
  struct stat st{};
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_file(const std::string &p) {
  struct stat st{};
  return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string join_path(const std::string &a, const std::string &b) {
  if (a.empty()) return b;
  if (!b.empty() && b[0] == '/') return b;
  return a.back() == '/' ? a + b : a + "/" + b;
}

bool same_path(const std::string &a, const std::string &b) {
  if (a.empty() || b.empty()) return false;
  char ra[PATH_MAX], rb[PATH_MAX];
  const bool ka = realpath(a.c_str(), ra) != nullptr, kb = realpath(b.c_str(), rb) != nullptr;
  if (ka && kb) return std::strcmp(ra, rb) == 0;
  std::string x = a, y = b;  // a path that does not exist (yet): compare the text without trailing slashes
  while (x.size() > 1 && x.back() == '/') x.pop_back();
  while (y.size() > 1 && y.back() == '/') y.pop_back();
  return x == y;
}

std::string model_env_model(const std::string &env_path) {
  std::string text;
  if (!read_text(env_path, text)) return "";
  const Values v = EnvFile::parse(text).values();
  const auto it = v.find("XEN_MODEL");
  return it == v.end() ? "" : it->second;
}

std::string setup_key_of(std::string_view arch) { return arch_entry(arch) ? std::string(model::arch_settings(arch).setup_key) : std::string(); }

bool is_shared_setting(const Spec &s) {
  const settings::Setting *e = catalog_entry(s);
  return e && e->file == settings::FileScope::model;
}

std::string setup_env_path(const std::string &model_env, const std::string &setup_value) {
  if (model_env.size() <= 4 || model_env.substr(model_env.size() - 4) != ".env" || setup_value.empty()) return "";
  return model_env.substr(0, model_env.size() - 4) + ".tp" + setup_value + ".env";
}

bool is_setup_env(const std::string &path) {
  const std::string n = path.substr(path.find_last_of('/') + 1);
  const size_t t = n.rfind(".tp");
  if (t == std::string::npos || n.size() <= 4 || n.substr(n.size() - 4) != ".env" || t + 3 >= n.size() - 4) return false;
  return std::all_of(n.begin() + static_cast<std::ptrdiff_t>(t + 3), n.end() - 4, [](char c) { return c >= '0' && c <= '9'; });
}

std::string preset_env_path(const std::string &path) {
  const size_t sl = path.find_last_of('/');
  return sl == std::string::npos ? join_path("presets", path) : join_path(join_path(path.substr(0, sl), "presets"), path.substr(sl + 1));
}

std::string user_env_path(const std::string &path) {
  const size_t sl = path.find_last_of('/');
  if (sl == std::string::npos) return path;
  const std::string dir = path.substr(0, sl);
  const size_t ps = dir.find_last_of('/');
  if (dir.substr(ps == std::string::npos ? 0 : ps + 1) != "presets") return path;
  return join_path(ps == std::string::npos ? std::string() : dir.substr(0, ps), path.substr(sl + 1));
}

std::string readable_env_path(const std::string &user_path) {
  if (is_file(user_path)) return user_path;
  const std::string preset = preset_env_path(user_path);
  return is_file(preset) ? preset : user_path;
}

namespace {

// The model files (not the setup files) of one folder, sorted.
std::vector<std::string> env_files_in(const std::string &dir) {
  std::vector<std::string> out;
  if (DIR *d = opendir(dir.c_str())) {
    while (const dirent *e = readdir(d)) {
      const std::string n = e->d_name;
      if (is_setup_env(n)) continue;  // a setup's file, not a model's
      if (n.size() > 4 && n[0] != '.' && n.substr(n.size() - 4) == ".env" && is_file(join_path(dir, n))) out.push_back(join_path(dir, n));
    }
    closedir(d);
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

std::vector<std::string> model_env_files(const std::string &dir) {
  std::vector<std::string> out = env_files_in(dir);
  for (const auto &p : env_files_in(join_path(dir, "presets")))
    if (!is_file(user_env_path(p))) out.push_back(p);  // a user file of the same name replaces the preset
  return out;
}

namespace {

// A preset that needs files beyond the checkpoint (XEN_PRESET_EXPLICIT=1, e.g. a separately downloaded bank) is picked only
// by its name, as scripts/start-server.sh does: never as the model's settings file.
bool explicit_preset(const std::string &env_path) {
  std::string text;
  if (!read_text(env_path, text)) return false;
  const Values all = EnvFile::parse(text).values();
  const auto it = all.find("XEN_PRESET_EXPLICIT");
  return it != all.end() && it->second == "1";
}

}  // namespace

std::string find_model_env(const std::string &dir, const std::string &model_path) {
  if (model_path.empty()) return "";
  for (const auto &f : model_env_files(dir))
    if (same_path(model_env_model(f), model_path) && !explicit_preset(f)) return f;
  return "";
}

std::string shipped_env_of(const std::string &model_file) {
  const std::string named = preset_env_path(model_file);
  if (is_file(named)) return named;
  const std::string checkpoint = model_env_model(model_file);
  if (checkpoint.empty()) return "";
  for (const auto &p : env_files_in(named.substr(0, named.find_last_of('/'))))
    if (same_path(model_env_model(p), checkpoint) && !explicit_preset(p)) return p;
  return "";
}

std::string model_env_id(const std::string &env_path) {
  std::string n = env_path.substr(env_path.find_last_of('/') + 1);
  if (n.size() > 4 && n.substr(n.size() - 4) == ".env") n.resize(n.size() - 4);
  return n;
}

std::string model_env_new_path(const std::string &dir, const std::string &model_path) {
  std::string m = model_path;
  while (m.size() > 1 && m.back() == '/') m.pop_back();
  std::string base = m.substr(m.find_last_of('/') + 1);
  if (base.empty()) base = "model";
  std::string p = join_path(dir, base + ".env");
  // a free name: neither a user file nor a preset of another checkpoint
  auto taken = [&](const std::string &q) {
    const std::string r = readable_env_path(q);
    return is_file(r) && !same_path(model_env_model(r), model_path);
  };
  for (int i = 2; taken(p); ++i) p = join_path(dir, base + "-" + std::to_string(i) + ".env");
  return p;
}

std::string resolve_model_env(const std::string &root, const std::string &dir, const std::string &ref) {
  if (ref.empty() || ref == "auto") return "";
  const std::string r = expand_home(ref);
  if (r.find('/') != std::string::npos || (r.size() > 4 && r.substr(r.size() - 4) == ".env")) return readable_env_path(user_env_path(join_path(root, r)));
  return readable_env_path(join_path(dir, r + ".env"));
}

ModelEnvView read_model_env(const Catalog &cat, const std::string &root, const std::string &dir, const std::string &env_path) {
  ModelEnvView v;
  std::string text;
  if (read_text(env_path, text)) {
    const EnvFile f = EnvFile::parse(text);
    const Values all = f.values();
    for (const auto &[k, x] : all)
      if (cat.find(k)) v.env_values[k] = x;
    if (f.has("XEN_MODEL_ENV")) v.pointer_set = true, v.pointer = all.count("XEN_MODEL_ENV") ? all.at("XEN_MODEL_ENV") : "";
  }
  const Values defs = defaults_of(cat);
  const std::string pointed = resolve_model_env(root, dir, v.pointer);
  const auto em = v.env_values.find("XEN_MODEL");
  if (em != v.env_values.end() && !em->second.empty()) v.model = em->second;
  else if (!pointed.empty() && is_file(pointed) && !model_env_model(pointed).empty()) v.model = model_env_model(pointed);
  else v.model = defs.count("XEN_MODEL") ? defs.at("XEN_MODEL") : "";
  if (v.pointer_set && v.pointer.empty()) return v;  // XEN_MODEL_ENV=: no per-model file
  if (!pointed.empty() && is_file(pointed) && same_path(model_env_model(pointed), v.model)) v.file = pointed;
  else v.file = find_model_env(dir, v.model);
  if (v.file.empty()) v.file = model_env_new_path(dir, v.model);
  v.file_exists = is_file(v.file);
  v.file_source = v.file_exists ? v.file : std::string();
  v.file = user_env_path(v.file);  // a preset is read, never written: saves go to the user's file of the same name
  if (v.file_exists && read_text(v.file_source, text))
    for (const auto &[k, x] : EnvFile::parse(text).values())
      if (cat.find(k)) v.file_values[k] = x;
  // the setup's file, picked as start-server.sh picks it (server.env, then the model's file, then 2)
  const std::string key = setup_key_of(probe_model(v.model).arch);
  if (!key.empty()) {
    const Values defs = defaults_of(cat);
    std::string n = v.env_values.count(key) ? v.env_values.at(key) : v.file_values.count(key) ? v.file_values.at(key) : "";
    if (n.empty()) n = defs.count(key) && !defs.at(key).empty() ? defs.at(key) : "2";
    v.setup_file = setup_env_path(v.file, n);
    if (read_text(readable_env_path(v.setup_file), text))
      for (const auto &[k, x] : EnvFile::parse(text).values())
        if (const Spec *sp = cat.find(k); sp && !is_shared_setting(*sp)) v.setup_values[k] = x;
  }
  return v;
}

namespace {

std::vector<std::string> list_dir(const std::string &dir) {
  std::vector<std::string> out;
  DIR *d = opendir(dir.c_str());
  if (!d) return out;
  while (dirent *e = readdir(d)) {
    const std::string n = e->d_name;
    if (n == "." || n == "..") continue;
    out.push_back(n);
  }
  closedir(d);
  std::sort(out.begin(), out.end(), [](const std::string &a, const std::string &b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                        [](char x, char y) { return std::tolower(static_cast<unsigned char>(x)) < std::tolower(static_cast<unsigned char>(y)); });
  });
  return out;
}

uint64_t tree_bytes(const std::string &dir, int depth) {
  uint64_t sum = 0;
  for (const auto &n : list_dir(dir)) {
    const std::string p = join_path(dir, n);
    struct stat st{};
    if (lstat(p.c_str(), &st) != 0) continue;
    if (S_ISREG(st.st_mode)) sum += static_cast<uint64_t>(st.st_size);
    else if (S_ISLNK(st.st_mode)) {
      if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) sum += static_cast<uint64_t>(st.st_size);
    } else if (S_ISDIR(st.st_mode) && depth > 0) {
      sum += tree_bytes(p, depth - 1);
    }
  }
  return sum;
}

}  // namespace

ModelInfo probe_model(const std::string &dir_in) {
  ModelInfo m;
  std::string dir = dir_in;
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  m.path = dir;
  const size_t sl = dir.find_last_of('/');
  m.name = sl == std::string::npos ? dir : dir.substr(sl + 1);
  if (!is_dir(dir)) {
    m.error = "directory not found";
    return m;
  }
  m.has_config = is_file(util::model_config_file(dir));
  m.drafter = is_file(join_path(dir, "mtp-dense.safetensors"));
  m.dflash = is_dflash_dir(dir);
  m.bytes = tree_bytes(dir, 2);
  if (!m.has_config) {
    m.error = "no config.json";
    return m;
  }
  try {
    const auto cfg = model::ModelConfig::load(dir);
    m.model_type = cfg.model_type();
    for (const auto *o : {&cfg.text(), &cfg.root()}) {
      if (const auto *mp = o->get("max_position_embeddings"); mp && mp->is_int() && m.max_positions == 0) m.max_positions = static_cast<int64_t>(mp->num);
      if (m.experts == 0) {
        if (const auto *e = o->get("num_experts"); e && e->is_int()) m.experts = static_cast<int64_t>(e->num);
        if (m.experts == 0)
          if (const auto *e = o->get("n_routed_experts"); e && e->is_int()) m.experts = static_cast<int64_t>(e->num);
      }
      if (m.layers == 0)
        if (const auto *e = o->get("num_hidden_layers"); e && e->is_int()) m.layers = static_cast<int64_t>(e->num);
      if (m.hidden == 0)
        if (const auto *e = o->get("hidden_size"); e && e->is_int()) m.hidden = static_cast<int64_t>(e->num);
      if (m.moe_inter == 0)
        if (const auto *e = o->get("moe_intermediate_size"); e && e->is_int()) m.moe_inter = static_cast<int64_t>(e->num);
    }
    // MoE layers: mlp_layer_types' "sparse" entries, else the layers past
    // first_k_dense_replace, else every layer (qwen38).
    if (m.experts > 0 && m.layers > 0) {
      m.moe_layers = m.layers;
      const auto &t = cfg.text();
      if (const auto *mt = t.get("mlp_layer_types"); mt && mt->is_array()) {
        int64_t n = 0;
        for (const auto &x : mt->arr) n += x.is_string() && x.str == "sparse" ? 1 : 0;
        if (n > 0) m.moe_layers = n;
      } else if (const auto *fk = t.get("first_k_dense_replace"); fk && fk->is_int() && fk->num > 0 && fk->num < m.layers) {
        m.moe_layers = m.layers - static_cast<int64_t>(fk->num);
      }
    }
    // bits: the expert weight precision - config.json's quantization_config.bits, else a separate
    // quantization_config.json.
    if (m.bits <= 0) {
      if (const auto *qc = cfg.root().get("quantization_config"); qc && qc->is_object())
        if (const auto *b = qc->get("bits"); b && b->is_number()) m.bits = b->num;
    }
    if (m.bits <= 0 && is_file(join_path(dir, "quantization_config.json"))) {
      std::string text;
      json::Value v;
      if (read_text(join_path(dir, "quantization_config.json"), text) && json::parse(text, v))
        if (const auto *b = v.get("bits"); b && b->is_number()) m.bits = b->num;
    }
    for (const auto &e : model::arch_registry())
      if (e.matches(cfg)) {
        m.arch = std::string(e.id);
        m.arch_desc = std::string(e.description);
        break;
      }
    if (m.arch.empty()) m.error = "architecture " + (m.model_type.empty() ? std::string("?") : m.model_type) + " is not served";
  } catch (const std::exception &e) {
    m.error = e.what();
  }
  return m;
}

std::vector<ModelInfo> scan_models(const std::string &dir) {
  std::vector<ModelInfo> out;
  for (const auto &n : list_dir(dir)) {
    const std::string p = join_path(dir, n);
    if (!is_dir(p) || !is_file(util::model_config_file(p))) continue;
    out.push_back(probe_model(p));
  }
  return out;
}

std::vector<std::string> drafters_for(const std::string &target_in) {
  std::string target = target_in;
  while (target.size() > 1 && target.back() == '/') target.pop_back();
  std::vector<std::string> out;
  const std::string rt = join_path(target, "runtime/mtp-int4-g32");
  if (is_dir(rt)) out.push_back(rt);
  const size_t sl = target.find_last_of('/');
  if (sl == std::string::npos) return out;
  const std::string parent = target.substr(0, sl), base = target.substr(sl + 1);
  for (const auto &n : list_dir(parent)) {
    if (n.rfind(base + "-mtp", 0) != 0) continue;
    const std::string p = join_path(parent, n);
    if (is_dir(p) && is_file(join_path(p, "mtp-dense.safetensors"))) out.push_back(p);
  }
  return out;
}

std::vector<ModelInfo> dflash_drafters(const std::string &dir) {
  std::vector<ModelInfo> out;
  for (const auto &m : scan_models(dir))
    if (m.dflash) out.push_back(m);
  return out;
}

bool probe_qsa_bank(const std::string &dir_in, QsaBank &out) {
  std::string dir = dir_in;
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  out = QsaBank{};
  out.path = dir;
  if (!is_dir(dir) || is_file(join_path(dir, "config.json"))) return false;  // a checkpoint, not a bank
  std::set<int> layers;
  static const std::string tag = ".self_attn._qsa_indexer.";
  for (const auto &n : list_dir(dir)) {
    if (n.size() < 12 || n.compare(n.size() - 12, 12, ".safetensors") != 0) continue;
    // safetensors: an 8-byte little-endian header length, then the JSON header naming every tensor
    std::ifstream f(join_path(dir, n), std::ios::binary);
    unsigned char len[8] = {};
    if (!f.read(reinterpret_cast<char *>(len), 8)) continue;
    uint64_t hl = 0;
    for (int i = 7; i >= 0; --i) hl = hl << 8 | len[i];
    if (hl == 0 || hl > (64u << 20)) continue;
    std::string header(hl, '\0');
    if (!f.read(header.data(), static_cast<std::streamsize>(hl))) continue;
    json::Value v;
    if (!json::parse(header, v) || !v.is_object()) continue;
    for (const auto &m : v.obj) {
      const size_t t = m.first.find(tag), l = m.first.rfind("layers.", t);
      if (t == std::string::npos || l == std::string::npos) continue;
      const std::string num = m.first.substr(l + 7, t - l - 7);
      if (num.empty() || num.size() > 4 || num.find_first_not_of("0123456789") != std::string::npos) continue;
      layers.insert(std::stoi(num));
    }
    out.bytes += static_cast<uint64_t>(std::filesystem::file_size(join_path(dir, n)));
  }
  out.layers.assign(layers.begin(), layers.end());
  return !out.layers.empty();
}

std::vector<QsaBank> qsa_banks(const std::vector<std::string> &dirs) {
  std::vector<QsaBank> out;
  std::set<std::string> seen;
  for (const auto &d : dirs) {
    if (d.empty() || !seen.insert(d).second) continue;
    for (const auto &n : list_dir(d)) {
      QsaBank b;
      if (n[0] != '.' && probe_qsa_bank(join_path(d, n), b)) out.push_back(std::move(b));
    }
  }
  std::sort(out.begin(), out.end(), [](const QsaBank &a, const QsaBank &b) { return a.path < b.path; });
  out.erase(std::unique(out.begin(), out.end(), [](const QsaBank &a, const QsaBank &b) { return a.path == b.path; }), out.end());
  return out;
}

std::string qsa_bank_detail(const QsaBank &b) {
  std::string l;
  const size_t n = b.layers.size();
  for (size_t i = 0; i < n; ++i) {
    if (n > 4 && i == 2) {  // the first two, then the last
      l += " ... " + std::to_string(b.layers.back());
      break;
    }
    l += (i ? ", " : "") + std::to_string(b.layers[i]);
  }
  return std::to_string(n) + (n == 1 ? " layer (" : " layers (") + l + "), " + human_bytes(b.bytes);
}

std::vector<std::string> complete_path(const std::string &typed, const std::string &root, std::string &common) {
  std::string full = expand_home(typed);
  const bool rel = full.empty() || full[0] != '/';
  const size_t sl = full.find_last_of('/');
  const std::string dir_part = sl == std::string::npos ? "" : full.substr(0, sl + 1);
  const std::string stem = sl == std::string::npos ? full : full.substr(sl + 1);
  const std::string dir = rel ? join_path(root, dir_part.empty() ? "." : dir_part) : (dir_part.empty() ? "/" : dir_part);
  std::vector<std::string> cands;
  for (const auto &n : list_dir(dir)) {
    if (n.rfind(stem, 0) != 0) continue;
    if (n[0] == '.' && (stem.empty() || stem[0] != '.')) continue;
    cands.push_back(n + (is_dir(join_path(dir, n)) ? "/" : ""));
  }
  common.clear();
  if (cands.empty()) return cands;
  std::string pre = cands[0];
  for (const auto &c : cands) {
    size_t i = 0;
    while (i < pre.size() && i < c.size() && pre[i] == c[i]) ++i;
    pre.resize(i);
  }
  // What the typed text becomes: keep the user's ~ prefix.
  std::string head = typed.substr(0, typed.size() - stem.size());
  common = head + pre;
  return cands;
}

}  // namespace xenithium:launch
