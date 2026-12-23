// Changed by khr0za.
// blueshift-server: the OpenAI-compatible HTTP server over the serving engine.
// blueshift-server --model DIR [options] (options: tools/server/options.cpp, docs/server-env.md; --help)
// blueshift-server --stub --model DIR... GPU-less: a scripted engine behind the real server
// Arch-agnostic: the checkpoint's config.json picks the arch (model:open_arch), the arch picks its chat format
// (text:open_chat_format) and its serving backend (serve:open_backend: loads the model, owns it, warms it up). The
// model dir supplies the weights, tokenizer.json, the chat template and generation_config.json (sampling defaults and
// EOS ids).
#include <execinfo.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "options.hpp"
#include "xenithium/arch/inkling2/arch.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/memory/plan.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/weights_id.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/serve/stop.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/render.hpp"
#include "xenithium/settings/setting.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"
#include "xenithium/util/tls.hpp"

namespace core = xenithium::core;
namespace memory = xenithium::memory;
namespace serve = xenithium::serve;
namespace settings = xenithium::settings;
namespace text = xenithium::text;
namespace json = xenithium::json;

extern char **environ;

namespace xenithium {
const char *build_rev();  // `git describe --always --dirty` at build time (cmake/BuildRev.cmake)
}  // namespace xenithium

namespace {

std::atomic<xenithium::server::Server *> g_server{nullptr};
volatile std::sig_atomic_t g_stop_signal = 0;

// The oneAPI compiler this server was built with ("2025.3.0" from __INTEL_LLVM_COMPILER = 20250300), else the
// compiler's own version string.
std::string oneapi_version() {
#ifdef __INTEL_LLVM_COMPILER
  char v[32];
  std::snprintf(v, sizeof v, "%d.%d.%d", __INTEL_LLVM_COMPILER / 10000, __INTEL_LLVM_COMPILER / 100 % 100, __INTEL_LLVM_COMPILER % 100);
  return v;
#else
  return std::string("not oneAPI: ") + __VERSION__;
#endif
}

// The XEN_ variables as the server was started with them, taken first thing in main: the server sets some of its own
// later (XEN_EMU_CARD), which are not part of how it was started.
std::vector<std::string> g_start_env;

// SIGTERM / SIGINT: a clean stop (stop_cleanly). The handler is set before the load, so a stop during the load waits for
// the load to end: the default action killed the process with copies in flight. A second signal exits at once, without
// that wait.
void on_signal(int sig) {
  if (g_stop_signal != 0) {
    const char msg[] = "\nserver: a second stop signal: exiting now, before the cards are idle (the kernel can log a GPU fault)\n";
    (void)!write(STDERR_FILENO, msg, sizeof msg - 1);
    std::_Exit(128 + sig);
  }
  g_stop_signal = sig;
  if (xenithium::server::Server *s = g_server.load()) s->stop();
}

void install_stop_handlers() {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
}

// A crash (segfault, abort, bus error, illegal instruction, FP trap) says so in the log with a backtrace before the
// process dies, instead of only an exit status in the launcher. Async-signal-safe calls only (write, backtrace*), then
// the default action re-raised (core dump / status 128 + N as before). SIGKILL cannot be caught: the host-RAM watchdog
// below warns before the kernel's OOM killer sends it.
void on_fatal(int sig) {
  char msg[160];
  const char *name = sig == SIGSEGV ? "SIGSEGV (segmentation fault)" : sig == SIGABRT ? "SIGABRT (abort)" : sig == SIGBUS ? "SIGBUS (bus error)"
                     : sig == SIGILL ? "SIGILL (illegal instruction)" : sig == SIGFPE ? "SIGFPE (arithmetic trap)" : "fatal signal";
  const int n = std::snprintf(msg, sizeof msg, "\nserver: crashed on %s (signal %d, exit status %d); backtrace:\n", name, sig, 128 + sig);
  if (n > 0) (void)!write(STDERR_FILENO, msg, static_cast<size_t>(n));
  void *frames[64];
  const int depth = backtrace(frames, 64);
  backtrace_symbols_fd(frames, depth, STDERR_FILENO);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

void install_crash_handlers() {
  void *warm[1];
  (void)backtrace(warm, 1);  // loads libgcc now: the first backtrace may allocate, not allowed inside the handler
  for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE}) std::signal(sig, on_fatal);
}

// Host RAM watchdog: every 5 s; when MemAvailable falls under util:host_mem_low's floor it logs this process's RSS and
// what is left, so a server the kernel later OOM-kills (SIGKILL: exit 137 and no message of its own) leaves the reason in
// its log. It warns once, not repeatedly: a recovery is logged once and the next fall below the floor warns again.
class MemWatch {
 public:
  MemWatch() : th_([this] { run(); }) {}
  ~MemWatch() {
    {
      std::lock_guard<std::mutex> g(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
  }

 private:
  void run() {
    bool warned = false;
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(5), [this] { return stop_; })) {
      const xenithium::util::HostMem m = xenithium::util::host_mem();
      if (!m.ok) continue;
      const double gib = 1073741824.0, rss = static_cast<double>(xenithium::util::self_rss()) / gib;
      const double avail = static_cast<double>(m.available) / gib, total = static_cast<double>(m.total) / gib;
      if (xenithium::util::host_mem_low(m)) {
        if (!warned) {
          std::fprintf(stderr,
                       "server: WARNING host RAM low: this server holds %.1f GiB (RSS), %.1f of %.1f GiB left on the host; at 0 the kernel's OOM "
                       "killer ends the server (exit status 137, nothing more in this log)\n",
                       rss, avail, total);
          warned = true;
        }
      } else if (warned) {
        std::fprintf(stderr, "server: host RAM back to %.1f of %.1f GiB free (this server holds %.1f GiB)\n", avail, total, rss);
        warned = false;
      }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread th_;
};

// EOS ids from generation_config.json (an int or a list), else the tokenizer's <|im_end|> / <|endoftext|>.
std::vector<int32_t> eos_ids(const std::string &dir, const text::Tokenizer &tok) {
  std::vector<int32_t> out;
  std::ifstream f(dir + "/generation_config.json");
  if (f) {
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value g;
    if (json::parse(ss.str(), g) && g.is_object())
      if (const json::Value *e = g.get("eos_token_id")) {
        if (e->is_int()) out.push_back(static_cast<int32_t>(e->num));
        else if (e->is_array())
          for (const auto &x : e->arr)
            if (x.is_int()) out.push_back(static_cast<int32_t>(x.num));
      }
  }
  if (out.empty())
    for (const char *t : {"<|im_end|>", "<|endoftext|>", "</s>"})
      if (int32_t id = tok.token_id(t); id >= 0) out.push_back(id);
  return out;
}

// What stands for a model, drafter or adapter folder in the KV store's layout: its weights id with the size and time of
// each safetensors file, else (no config.json or no safetensors: an adapter, a pack) those of all its files. The times are
// in because the weights id reads no tensor: a retrained copy of a checkpoint can have the same headers and sizes. A
// value that names no folder or file ("self") stands for itself.
std::string content_id(const std::string &path, const std::optional<std::string> &weights) {
  namespace fs = std::filesystem;
  std::error_code ec;
  std::vector<fs::path> files, tensors;
  if (fs::is_regular_file(path, ec)) files.push_back(path);
  else
    for (const fs::directory_entry &e : fs::directory_iterator(path, ec)) {
      if (!e.is_regular_file(ec)) continue;
      files.push_back(e.path());
      if (e.path().extension() == ".safetensors") tensors.push_back(e.path());
    }
  if (files.empty()) return path;
  if (weights && !tensors.empty()) files = std::move(tensors);
  if (const fs::path x = fs::path(path) / "native/XIQ.json"; fs::is_regular_file(x, ec)) files.push_back(x);  // the experts of a GGUF pack
  std::sort(files.begin(), files.end());
  std::string text = weights.value_or("") + "\n";
  for (const fs::path &f : files)
    text += f.filename().string() + " " + std::to_string(fs::file_size(f, ec)) + " " + std::to_string(fs::last_write_time(f, ec).time_since_epoch().count()) + "\n";
  return xenithium::util::sha256_hex(text);
}

// The KV store's part of the engine's configuration. `weights`: the model's weights id; without one nothing says which
// model a stored cache belongs to, so there is no store.
void configure_store(core::BatchConfig &bc, const serve::Options &o, const std::optional<std::string> &weights) {
  bc.kv_admit_full_speed = o.kv_admit == "full-speed";
  if (o.kv_store_dir.empty() || o.prefix_cache == 0) return;
  if (!weights) {
    std::fprintf(stderr, "server: KV store off: the model folder has no weights id\n");
    return;
  }
  bc.kv_store_dir = o.kv_store_dir;
  bc.kv_store_disk_gib = o.kv_store_disk_gib;
  bc.kv_store_ram_gib = o.kv_store_ram_gib;
  bc.kv_store_days = o.kv_store_days;
  bc.kv_store_agent_days = o.kv_store_agent_days;
  bc.kv_store_layout = settings::store_layout(settings::values_of(o), [&](const std::string &path) {
    std::string err;
    return content_id(path, path == o.model_dir ? weights : xenithium::model::weights_id(path, err));
  });
}

core::BatchConfig batch_config(const serve::Options &o, const core::ModelInfo &info, const std::vector<int32_t> &eos, const core::AdmissionConfig &adm,
                               double arch_part_ms, const std::optional<std::string> &weights) {
  core::BatchConfig bc;
  bc.model = info;
  bc.eos_ids = eos;
  bc.admission = adm;
  bc.log_interval_s = o.log_interval_s;
  bc.prefill_stall_ms = o.prefill_stall_ms;
  bc.itl_guard = o.prefill_stall_ms > 0;
  // Auto prefill_part_ms (< 0): follow the arch's latency slice when stall budgeting is on, or 0 (whole chunks) when
  // the caller disabled stall budgeting (--prefill-stall-ms 0) for batch throughput.
  bc.prefill_part_ms = o.prefill_part_ms >= 0 ? o.prefill_part_ms : (o.prefill_stall_ms <= 0 ? 0.0 : arch_part_ms);
  bc.prefill_cohort = xenithium::util::env_unless_zero("XEN_PREFILL_COHORT");
  bc.prefill_cohort_rows = xenithium::util::env_int_or("XEN_PREFILL_COHORT_ROWS", 0);
  bc.prefill_share_max = xenithium::util::env_real_or("XEN_PREFILL_SHARE_MAX", 0.0);
  bc.prefill_age_rows_s = xenithium::util::env_int_or("XEN_PREFILL_AGE", 0);
  {
    const std::string coalesce_ms(xenithium::util::env_text("XEN_PF_COALESCE_MS").value_or(""));
    const std::string coalesce_min(xenithium::util::env_text("XEN_PF_COALESCE_MIN").value_or(""));
    core::pf_coalesce_parse(
        [&](const char *n) -> const char * {
          if (std::strcmp(n, "XEN_PF_COALESCE_MS") == 0) return coalesce_ms.empty() ? nullptr : coalesce_ms.c_str();
          if (std::strcmp(n, "XEN_PF_COALESCE_MIN") == 0) return coalesce_min.empty() ? nullptr : coalesce_min.c_str();
          return nullptr;
        },
        bc.pf_coalesce_ms, bc.pf_coalesce_min);
  }
  bc.prefill_merge = o.prefill_merge;  // (a model whose calls take one sequence runs as with 1)
  bc.sample_threads = std::max(1, o.sample_threads);
  bc.prefix_cache = o.prefix_cache != 0;  // (a model without snapshots runs without it)
  bc.prefix_mark_min = o.prefix_mark_min;
  bc.prefix_live = o.prefix_live != 0;
  bc.prefix_mark_last = o.pc_mark_last != 0;  // the snapshot store's policy (on by default; 0 / 0 = the plain LRU store)
  bc.prefix_slot_reserve = o.pc_slot_reserve != 0;
  bc.prefix_fork_unshared = xenithium::util::env_flag("XEN_PC_FORK_UNSHARED");  // a switch the server reads (unset = off)
  bc.lend_park_s = o.kv_lend_park_s;  // KV lending vs the prefix cache (qwen38; other archs report no lent pages)
  bc.lend_pressure = o.kv_lend_pressure;
  bc.lend_grace_s = o.kv_lend_grace_s;
  configure_store(bc, o, weights);
  bc.adaptive_depth = o.adaptive_depth != 0;
  bc.depth_reset_on_new_req = xenithium::util::env_unless_zero("XEN_DEPTH_RESET");
  auto parse_env_int = [](const char *name, const std::optional<std::string_view> &v, int lo, int &out) {
    if (!v || v->empty()) return;
    int parsed = 0;
    if (!settings::parse_value(*v, parsed) || parsed < lo)
      throw std::invalid_argument(std::string(name) + "=" + std::string(*v) + ": integer >= " + std::to_string(lo));
    out = parsed;
  };
  auto parse_env_real = [](const char *name, const std::optional<std::string_view> &v, double lo, double hi, bool hi_open, double &out) {
    if (!v || v->empty()) return;
    double parsed = 0.0;
    if (!settings::parse_value(*v, parsed) || parsed < lo || (hi_open ? parsed >= hi : parsed > hi))
      throw std::invalid_argument(std::string(name) + "=" + std::string(*v) + ": finite number in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                  (hi_open ? ")" : "]"));
    out = parsed;
  };
  parse_env_int("XEN_DEPTH_HOLD", xenithium::util::env_text("XEN_DEPTH_HOLD"), 1, bc.depth_hold);
  parse_env_real("XEN_DEPTH_MARGIN", xenithium::util::env_text("XEN_DEPTH_MARGIN"), 0.0, 1.0, false, bc.depth_margin);
  parse_env_int("XEN_DEPTH_EXPLORE", xenithium::util::env_text("XEN_DEPTH_EXPLORE"), 0, bc.depth_explore);
  if (const auto v = xenithium::util::env_text("XEN_BATCH_DEPTHS"); v && !v->empty())
    bc.batch_depth_cap = core::batch_depths_parse(std::string(*v).c_str());
  {
    double conf_cut = bc.draft_conf_cut;
    parse_env_real("XEN_DRAFT_CONF_CUT", xenithium::util::env_text("XEN_DRAFT_CONF_CUT"), 0.0, 1.0, true, conf_cut);
    bc.draft_conf_cut = static_cast<float>(conf_cut);
  }
  bc.unequal_segments = o.unequal_segments != 0;
  bc.lookup = o.lookup;
  bc.lookup_deep = o.lookup_deep != 0;
  bc.conf_rows = o.conf_rows != 0;
  bc.conf_logit_bins = bc.conf_rows && xenithium::util::env_unless_zero("XEN_CONF_LOGIT_BINS");
  return bc;
}

// --thinking as the server's default for chat requests that choose none: auto = the chat format's own (nullopt), else
// on / off (the catalog's choices, checked at parse).
std::optional<bool> thinking_default(const std::string &setting) {
  if (setting == "auto") return std::nullopt;
  return setting == "on";
}

// The model folder's weights id: none behind --stub, whose engine serves no weights.
std::optional<std::string> model_weights_id(const serve::Options &o) {
  if (o.stub) return std::nullopt;
  std::string err;
  std::optional<std::string> id = xenithium::model::weights_id(o.model_dir, err);
  if (!id) std::fprintf(stderr, "server: warning: no weights id (%s); GET /v1/models reports null\n", err.c_str());
  return id;
}

// What the console's endpoints report and check: the model's identity, how the server was configured, and who may call
// the admin endpoints.
void console_report(xenithium::server::Config &cfg, const serve::Options &o, const xenithium::server_cli::Provenance &provenance, std::string_view arch_id,
                    const std::optional<std::string> &weights) {
  cfg.arch = arch_id;
  cfg.weights_id = weights;
  cfg.settings = xenithium::server_cli::setting_reports(o, provenance);
  cfg.settings_file = provenance.settings_file;
  cfg.preset = o.preset_name;
  cfg.inexact_settings = xenithium::server_cli::inexact_settings(o);
  cfg.admin_token = o.admin_token;
  cfg.loopback_admin = o.loopback_admin;
  cfg.api_keys_file = o.api_keys_file;
}

// The memory plan of this start as --plan computes it (the cards' free VRAM read before the load takes it): nullopt
// for a runtime without a plan or options its plan refuses (the load then says why), or a checkpoint it cannot read.
std::optional<memory::Plan> start_plan(const serve::Options &o, const xenithium::model::ModelConfig &cfg, std::string_view arch_id) {
  try {
    return serve::plan_backend(o, cfg, arch_id, memory::CardFigures::measured);
  } catch (const serve::OptionError &) {  // options the load refuses too (it says why next)
    return std::nullopt;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "server: warning: no memory plan for GET /xenithium/v1/config and no decode floor (%s)\n", e.what());
    return std::nullopt;
  }
}

// What the console's endpoints report of the start's plan: the plan by card, and the decode floor (the lightest step's
// reads over the card table's read bandwidth for the card the plan budgets for).
void plan_report(xenithium::server::Config &cfg, const memory::Plan &plan) {
  namespace srv = xenithium::server;
  cfg.plan = memory::by_card_json(plan);
  if (plan.demand.decode_step_bytes)
    cfg.decode_floor = srv::decode_floor_of(*plan.demand.decode_step_bytes, xenithium::util::plan_card().floor_gbs, srv::BandwidthSource::spec);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The rest of a stop, once the engine stopped (its step ended, its open requests dropped) at t0 or before: every queue
// on every card becomes idle, then the model frees its memory and the cards' contexts close. An exit with work on a card
// made the xe driver log a copy-engine page fault and reset the engine ("Fault response: Unsuccessful", "Engine reset:
// engine_class=bcs"). A wait of more than kStopLimitS (a hung card) exits without the free, as a kill would.
constexpr int kStopLimitS = 30;

void stop_cleanly(std::unique_ptr<core::Engine> &engine, std::unique_ptr<serve::Backend> &backend, std::chrono::steady_clock::time_point t0) {
  const double engine_ms = ms_since(t0);
  std::string why;
  switch (serve::wait_idle([&] { if (backend) backend->drain(); }, std::chrono::seconds(kStopLimitS), &why)) {
    case serve::StopWait::idle:
      break;
    case serve::StopWait::late:
      std::fprintf(stderr, "server: stop: the cards were not idle after %d s: exiting without freeing (the kernel can log a GPU fault)\n", kStopLimitS);
      std::_Exit(1);
    case serve::StopWait::failed:  // work may be left on a card: the free is what a clean stop must not do then
      std::fprintf(stderr, "server: stop: a card's queue wait failed: %s: exiting without freeing (the kernel can log a GPU fault)\n", why.c_str());
      std::_Exit(1);
  }
  const double idle_ms = ms_since(t0);
  serve::set_error_drain({});
  engine.reset();
  backend.reset();
  std::fprintf(stderr, "server: stopped cleanly: engine stopped in %.0f ms, cards idle in %.0f ms, memory freed in %.0f ms\n", engine_ms, idle_ms - engine_ms,
               ms_since(t0) - idle_ms);
}

}  // namespace

int server_main(int argc, char **argv) {
  serve::Options o;
  std::vector<std::string> command_line;
  xenithium::server_cli::Provenance provenance;
  if (const int rc = xenithium::server_cli::parse(argc, argv, o, command_line, provenance); rc >= 0) return rc;
  if (const int rc = xenithium::server_cli::check_settings(o, command_line); rc >= 0) return rc;
  // --emu-card reaches the device layer and the kernels (one in a shared library) through the environment, before any
  // device is opened or plan computed (rt/card.hpp); the flag wins over an inherited XEN_EMU_CARD
  setenv("XEN_EMU_CARD", o.emu_card.c_str(), 1);
  setenv("XEN_LAUNCH_PROFILE", o.launch_profile.c_str(), 1);  // the same way (rt/launch_profile.hpp)
  core::AdmissionConfig adm;
  core::parse_queue_policy(o.queue_policy, adm.policy);  // one of the catalog's choices (checked at parse)
  adm.aging_s = o.queue_aging_s;
  adm.timeout_s = o.queue_timeout_s;
  if (o.plan != serve::Options::Plan::off) {  // the load's memory plan only: no tokenizer, no model load
    try {
      const auto pcfg = xenithium::model::ModelConfig::load(o.model_dir);
      const auto figures = o.plan == serve::Options::Plan::idle ? memory::CardFigures::idle : memory::CardFigures::measured;
      const memory::Plan plan = serve::plan_backend(o, pcfg, xenithium::model::open_arch(pcfg)->id(), figures);
      std::printf("%s\n", memory::to_json(plan).c_str());
      if (const settings::Finding *f = plan.first_error()) {
        std::fprintf(stderr, "%s\n", memory::refusal_text(*f).c_str());
        return 2;
      }
      return 0;
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
  }

  text::Tokenizer tok;
  std::string err;
  // An inkling2 folder names a .basalt pack: its tokenizer and chat template are sections of the pack, written into the
  // folder when they are not there. Any other folder: nothing happens.
  if (!xenithium::arch::inkling2::ensure_tokenizer_files(o.model_dir, err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  if (!tok.load(o.model_dir, err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  const auto mcfg = xenithium::model::ModelConfig::load(o.model_dir);
  const auto arch = xenithium::model::open_arch(mcfg);
  std::string chat_note;
  const auto chat = text::open_chat_format(arch->chat_format(), o.model_dir, o.chat_template, &chat_note);
  if (!chat && o.chat_template != "auto" && o.chat_template != "builtin") {
    std::fprintf(stderr, "--chat-template %s: %s\n", o.chat_template.c_str(), chat_note.c_str());
    return 1;
  }
  std::fprintf(stderr, "server: chat: %s\n", chat_note.c_str());
  core::ModelInfo info;
  info.name = o.served_name;
  if (!core::load_generation_defaults(o.model_dir, info.default_sampling, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  {  // The launch's sampling defaults over generation_config.json (each value in its catalog range, checked at parse)
    auto &sp = info.default_sampling;
    auto take = [](const std::string &v, float &out) {
      if (!v.empty()) out = static_cast<float>(std::strtod(v.c_str(), nullptr));
    };
    take(o.temperature, sp.temperature);
    take(o.top_p, sp.top_p);
    take(o.min_p, sp.min_p);
    take(o.presence_penalty, sp.presence_penalty);
    take(o.repetition_penalty, sp.repetition_penalty);
    if (!o.top_k.empty()) {  // -1 or 0 = off
      const long k = std::strtol(o.top_k.c_str(), nullptr, 10);
      sp.top_k = k <= 0 ? 0 : static_cast<int32_t>(std::min<long>(k, 1L << 30));
    }
    std::fprintf(stderr, "server: sampling defaults (a request's own values win): temperature %g, top_p %g, top_k %d, min_p %g, presence_penalty %g, repetition_penalty %g%s\n",
                 sp.temperature, sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty, sp.repetition_penalty,
                 o.temperature.empty() && o.top_p.empty() && o.top_k.empty() && o.min_p.empty() && o.presence_penalty.empty() && o.repetition_penalty.empty()
                     ? " (generation_config.json)"
                     : " (launch settings over generation_config.json)");
  }
  auto eos = eos_ids(o.model_dir, tok);  // + the backend's stop ids (Backend::stop_ids), after its load

  if (g_stop_signal != 0) {
    std::fprintf(stderr, "server: signal %d before the load: not loading\n", static_cast<int>(g_stop_signal));
    return 0;
  }
  std::unique_ptr<serve::Backend> backend;  // owns the model the engine steps (declared first: destroyed last)
  struct NoDrain {
    ~NoDrain() { serve::set_error_drain({}); }  // before the backend goes
  } no_drain;
  std::unique_ptr<core::Engine> engine;
  std::optional<memory::Plan> plan;  // what --plan prints for this start (none behind --stub: no weights to place)
  int64_t vocab = 0;
  const std::optional<std::string> weights = model_weights_id(o);
  if (o.stub) {
    core::StubConfig sc;
    info.max_model_len = static_cast<int32_t>(o.context);
    sc.model = info;
    sc.script = tok.encode("The quick brown fox jumps over the lazy dog. ");
    sc.eos_ids = eos;
    sc.step_ms = o.stub_step_ms;
    sc.tokens_per_step = o.stub_tokens_per_step;
    sc.slots = o.slots;
    sc.admission = adm;
    engine = std::make_unique<core::StubEngine>(sc);
  } else {
    plan = start_plan(o, mcfg, arch->id());  // before the load: the cards' free VRAM as a start finds it
    try {
      backend = serve::open_backend(o, mcfg, arch->id());
    } catch (const serve::OptionError &e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 2;
    }
    serve::set_error_drain([b = backend.get()] { b->drain(); });
    vocab = backend->vocab();
    for (const int32_t id : backend->stop_ids())
      if (std::find(eos.begin(), eos.end(), id) == eos.end()) eos.push_back(id);
    core::BatchConfig bc = batch_config(o, info, eos, adm, backend->prefill_part_ms(), weights);
    if (xenithium::server::MediaHook *mh = backend->media()) {  // Image ids -> the image token
      bc.media_token = mh->image_token();
      bc.media_token_of = [mh](int32_t id) { return mh->pad_token(id); };
    }
    auto be = std::make_unique<core::BatchEngine>(backend->step_model(), bc);
    backend->start(*be, tok, o.warmup);
    engine = std::move(be);
  }

  xenithium::server::Config scfg;
  scfg.host = o.host;
  scfg.port = o.port;
  scfg.idle_timeout_s = o.idle_timeout_s;
  scfg.sse_keepalive_ms = o.sse_keepalive_ms;
  scfg.cors_origin = o.cors_origin;
  scfg.max_queue = o.max_queue;
  scfg.thinking = thinking_default(o.thinking);
  if (scfg.thinking)
    std::fprintf(stderr, "server: thinking %s for chat requests without enable_thinking / reasoning_effort (--thinking)\n",
                 *scfg.thinking ? "on" : "off");
  scfg.eos_ids = eos;
  scfg.vocab = vocab;  // token masks cover the logits row (structured output); 0 with the stub
  scfg.media = backend ? backend->media() : nullptr;  // Image input (--vision 1)
  if (backend) {  // What the model runs on (GET /v1/models): its cards, their count the TP width
    scfg.devices = backend->devices();
    scfg.tensor_parallel = static_cast<int>(scfg.devices.size());
  }
  scfg.build = xenithium::build_rev();  // what it runs
  scfg.oneapi = oneapi_version();
  scfg.machine = xenithium::util::this_machine();
  if (backend) scfg.drafter = backend->drafter();
  if (o.report_launch) fill_launch(scfg, std::vector<std::string>(argv + 1, argv + argc), g_start_env);  // and how it was started (opt-in: it shows local paths)
  console_report(scfg, o, provenance, arch->id(), weights);
  if (plan) plan_report(scfg, *plan);
  scfg.fetch.enabled = o.media_urls != 0;  // Http(s) media URLs
  scfg.fetch.allowed_domains = xenithium::util::split_domains(o.media_domains);
  scfg.fetch.timeout_s = o.media_timeout_s;
  if (scfg.media) {
    std::string why;
    const bool https = xenithium::util::tls::available(&why);
    if (!scfg.fetch.enabled) std::fprintf(stderr, "server: media URLs: data: only (--media-urls 0)\n");
    else
      std::fprintf(stderr, "server: media URLs: data:, http://%s (timeout %.0f s per request, %s)\n", https ? ", https://" : "", scfg.fetch.timeout_s,
                   o.media_domains.empty() ? "any public host" : ("hosts " + o.media_domains).c_str());
    if (scfg.fetch.enabled && !https) std::fprintf(stderr, "server: %s\n", why.c_str());
  }
  if (g_stop_signal != 0) {
    std::fprintf(stderr, "server: signal %d during the load: stopping\n", static_cast<int>(g_stop_signal));
    stop_cleanly(engine, backend, std::chrono::steady_clock::now());
    return 0;
  }
  std::chrono::steady_clock::time_point stop_t0;
  {
    xenithium::server::Server server(scfg, *engine, tok, chat.get());
    if (!server.listen(err)) {
      std::fprintf(stderr, "server: %s\n", err.c_str());
      return 1;
    }
    g_server = &server;
    if (g_stop_signal != 0) server.stop();  // the signal came before g_server was set
    MemWatch mem_watch;
    std::signal(SIGPIPE, SIG_IGN);
    engine->start(server.sink());
    std::fprintf(stderr, "server: %s on http://%s:%d (model %s, max_model_len %d)%s\n", o.stub ? "stub engine" : "serving", o.host.c_str(), server.port(),
                 o.served_name.c_str(), engine->model().max_model_len, chat ? "" : "; no chat format for this arch");
    server.run();
    stop_t0 = std::chrono::steady_clock::now();
    g_server = nullptr;  // qwen38-27b: a second SIGINT during shutdown hit the destroyed server (segfault after "stopped")
    std::fprintf(stderr, "server: stopping (signal %d): no new requests; the open ones end at this step\n", static_cast<int>(g_stop_signal));
    // Before the server goes: the engine's events go to it. The stop joins the step thread, so it has the same limit as
    // the cards' wait: a card that hangs inside a step must not hold the stop for ever. After the last step it writes the
    // KV store's RAM copies to disk, at most 20 s of the 30: 10 s are left for that step.
    if (std::string why; serve::wait_idle([&] { engine->stop(); }, std::chrono::seconds(kStopLimitS), &why) != serve::StopWait::idle) {
      std::fprintf(stderr, "server: stop: the engine's step did not end in %d s%s%s: exiting without freeing (the kernel can log a GPU fault)\n", kStopLimitS,
                   why.empty() ? "" : ": ", why.c_str());
      std::_Exit(1);
    }
  }
  stop_cleanly(engine, backend, stop_t0);
  return 0;
}

// An exception that escapes (a bad option found while the model loads, e.g. a --prefill-a8-keep item or --lm-head int4
// on a directory without lm_head.qweight, or an engine error in a step) ends the server: serve::install_error_exit.
int main(int argc, char **argv) {
  for (char **e = environ; e && *e; ++e)  // the settings bridge's guard is no setting of the launch
    if (const std::string_view kv = *e; kv.starts_with("XEN_") && !kv.starts_with(std::string(xenithium::server_cli::kSettingsApplied) + "="))
      g_start_env.emplace_back(*e);
  install_crash_handlers();
  install_stop_handlers();
  serve::install_error_exit();
  return server_main(argc, argv);
}
