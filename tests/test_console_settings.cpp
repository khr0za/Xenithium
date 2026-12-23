// Changed by khr0za.
// Host-only gate for the web console's settings and presets modules (tools/launch/web): the catalogue's shape, the
// settings files with versions, undo and change events, refused values, the memory plan with variants (a start script
// that prints fixed plans: no server binary, no card), the presets (shipped ones read only, save, rename, hide, import,
// export, apply, a benchmark run's settings) and what GET /api/server gains from them. Every file lives in a scratch
// folder; the repository's models/ is never read or written.
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "api_error.hpp"
#include "browser_values.hpp"
#include "console.hpp"
#include "http_server.hpp"
#include "json_out.hpp"
#include "launching.hpp"
#include "plan_runner.hpp"
#include "router.hpp"
#include "settings.hpp"
#include "settings_status.hpp"
#include "upstream.hpp"
#include "xenithium/memory/plan.hpp"

using namespace xenithium;
using namespace xenithium::launch;
using namespace xenithium::launch::web;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

fs::path scratch_dir(const std::string &name) {
  const fs::path p = fs::temp_directory_path() / ("xenithium-test-console-settings-" + std::to_string(getpid())) / name;
  fs::create_directories(p);
  return p;
}

void write_file(const fs::path &p, const std::string &text) {
  fs::create_directories(p.parent_path());
  std::ofstream(p) << text;
}

std::string file_text(const fs::path &p) {
  std::ifstream f(p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Reply {
  int status = 0;
  std::string body{};
  [[nodiscard]] json::Value json() const {
    json::Value v;
    return json::parse(body, v) ? v : json::Value{};
  }
  [[nodiscard]] std::string error_code() const {
    const json::Value v = json();
    const json::Value *e = v.is_object() ? v.get_object("error") : nullptr;
    return e ? string_at(*e, "code").value_or("") : "";
  }
  [[nodiscard]] std::string error_message() const {
    const json::Value v = json();
    const json::Value *e = v.is_object() ? v.get_object("error") : nullptr;
    return e ? string_at(*e, "message").value_or("") : "";
  }
};

Reply fetch(int port, const std::string &method, const std::string &target, const std::string &body = {}) {
  std::vector<std::pair<std::string, std::string>> headers;
  if (method != "GET") headers.emplace_back("X-Xenithium-Console", "1");
  if (!body.empty()) headers.emplace_back("Content-Type", "application/json");
  UpstreamCall call;
  Reply r;
  if (!call.open("127.0.0.1", port, {.method = method, .target = target, .headers = headers, .body = body}, std::chrono::seconds(2))) return r;
  if (!call.read_head(std::chrono::seconds(20))) return r;
  r.status = call.status();
  call.read_all(r.body, std::chrono::seconds(20));
  return r;
}

bool has_keys(const json::Value &o, std::initializer_list<std::string_view> keys) {
  if (!o.is_object()) return false;
  return std::ranges::all_of(keys, [&](std::string_view k) { return o.get(k) != nullptr; }) && o.obj.size() == keys.size();
}

const json::Value *setting_in(const json::Value &catalogue, std::string_view key) {
  if (const json::Value *list = catalogue.get_array("settings"))
    for (const json::Value &s : list->arr)
      if (string_at(s, "key") == key) return &s;
  return nullptr;
}

std::string value_in(const json::Value &saved, std::string_view key) {
  const json::Value *values = saved.get_object("values");
  return values ? string_at(*values, key).value_or("") : "";
}

json::Value object_of(std::initializer_list<std::pair<std::string_view, std::string_view>> kv) {
  json::Value o = json::Value::object();
  for (const auto &[k, v] : kv) o.set(k, jstr(v));
  return o;
}

// The saved values with some changed: what Configure sends.
json::Value with_values(const json::Value &saved, std::initializer_list<std::pair<std::string_view, std::string_view>> changes) {
  json::Value values = *saved.get_object("values");
  for (const auto &[k, v] : changes) values.set(k, jstr(v));
  return values;
}

// ---- the scratch machine: one qwen38 checkpoint with shipped presets for two setups, a start script that plans

namespace mem = xenithium::memory;

// A two-card qwen38 plan (test_launch's figures), loading or not by the host RAM free.
std::string plan_text(double host_free_gib) {
  const mem::Demand d{.arch = "qwen38",
                      .exact = true,
                      .cards = 2,
                      .slots = 4,
                      .context = 262144,
                      .card = {.weights_gib = 4.961, .state_gib = 0.2, .runtime_gib = 3.61, .reserve_gib = 0.25},
                      .kv = {.sizing = mem::PoolSizing::after_experts, .bytes_per_token = 6960, .least_tokens = 1048576, .first_check_keep_gib = 0.25},
                      .experts = mem::ExpertDemand{.total = 24576, .moe_layers = 48, .card_bytes_each = {1228800, 1228800}, .host_bytes_each = 2457600},
                      .host = {.embed_gib = 1.182, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
  const mem::Available a{.cards = {{.free_gib = 31.85, .idle_free_gib = 31.85}, {.free_gib = 31.85, .idle_free_gib = 31.85}},
                         .host = {.total_gib = 61.3, .available_gib = host_free_gib, .ok = true}};
  return mem::to_json(mem::fit(d, a));
}

struct Rig {
  fs::path dir = scratch_dir("machine");
  fs::path envs = dir / "envs";
  std::string shipped_model, shipped_tp2, shipped_tp4;

  Rig() {
    write_file(dir / "root/plan-fits.json", plan_text(57.8) + "\n");
    write_file(dir / "root/plan-tight.json", plan_text(4.0) + "\n");
    // Slots 3 is refused as the server refuses a value (a resolver note before, a warning on each side of the error
    // line); slots 5 stops as the script does without a server binary.
    write_file(dir / "root/scripts/start-server.sh", R"SH(# The settings test's start script: the memory plan only, a fixed one chosen by the slots asked.
slots=$(sed -n 's/^XEN_SLOTS=//p' "$SERVE_ENV")
case "$slots" in
  3) echo 'start-server: per-model settings from models/q38.env' >&2
     echo 'server: warning: --vision-ffmpeg: needs image input on (the value is not used)' >&2
     echo '--slots 3: refused by this test' >&2
     echo 'server: warning: --media-urls: needs image input on (the value is not used)' >&2
     exit 2 ;;
  5) echo 'start-server: build/blueshift-server missing; run scripts/build-host.sh blueshift-server' >&2; exit 1 ;;
  1) cat plan-tight.json ;;
  *) cat plan-fits.json ;;
esac
)SH");
    write_file(dir / "models/q38/config.json", R"({"model_type": "qwen4_exp", "num_hidden_layers": 2, "num_experts": 4})");
    write_file(dir / "models/q38-dflash2/config.json", R"({"architectures": ["DFlash2DraftModel"], "model_type": "qwen3"})");
    write_file(dir / "models/q38-dflash2/model.safetensors", std::string(2048, 'x'));
    write_file(dir / "models/q38-mtp-int4/mtp-dense.safetensors", std::string(1024, 'x'));  // an MTP drafter of q38
    shipped_model = "# q38: shipped settings\nXEN_MODEL=" + (dir / "models/q38").string() + "\nXEN_SERVED_NAME=q38\n";
    shipped_tp2 = "# q38 on two cards: the test's setup\nXEN_SLOTS=4\n";
    shipped_tp4 = "# q38 on four cards\nXEN_SLOTS=16\n";
    write_file(envs / "presets/q38.env", shipped_model);
    write_file(envs / "presets/q38.tp2.env", shipped_tp2);
    write_file(envs / "presets/q38.tp4.env", shipped_tp4);
  }

  [[nodiscard]] ConsoleOptions options() const {
    ConsoleOptions o;
    o.paths = {.root = (dir / "root").string(),
               .models_dir = (dir / "models").string(),
               .model_envs_dir = envs.string(),
               .state_dir = (dir / "root/build/launch").string(),
               .console_dir = (envs / "console").string()};
    o.bind = Bind{.host = "127.0.0.1", .port = 0, .loopback = true};
    return o;
  }

  [[nodiscard]] bool shipped_untouched() const {
    return file_text(envs / "presets/q38.env") == shipped_model && file_text(envs / "presets/q38.tp2.env") == shipped_tp2 &&
           file_text(envs / "presets/q38.tp4.env") == shipped_tp4;
  }
};

// ---- the tests

void test_catalogue(const Rig &rig, int port) {
  const Reply r = fetch(port, "GET", "/api/catalogue?model_id=q38");
  const json::Value cat = r.json();
  const json::Value *settings = cat.get_array("settings");
  expect(r.status == status::kOk && has_keys(cat, {"groups", "settings", "aliases", "removed"}) && settings && !settings->arr.empty() &&
             cat.get_array("groups") && !cat.get_array("groups")->arr.empty(),
         "catalogue: groups, settings, aliases, removed");
  const bool shaped = settings && std::ranges::all_of(settings->arr, [](const json::Value &s) {
                        return has_keys(s, {"key", "name", "group", "type", "unit", "values", "custom", "folder_list", "min", "max", "default", "help", "gives", "takes",
                                            "output", "memory", "inexact_values", "labels", "format", "role", "relevant", "irrelevant_reason",
                                            "depends_on_checkpoint", "in_plan", "restart"});
                      });
  expect(shaped, "catalogue: every setting has exactly types.ts's SettingDef fields");
  const json::Value *slots = setting_in(cat, "XEN_SLOTS");
  expect(slots && string_at(*slots, "type") == "int" && int_at(*slots, "min") == 1 && bool_at(*slots, "in_plan") == true && !string_at(*slots, "gives").value_or("").empty() &&
             !string_at(*slots, "takes").value_or("").empty(),
         "catalogue: XEN_SLOTS is an int from 1, in the plan, with its Gives and Takes lines");
  const json::Value *context = setting_in(cat, "XEN_CONTEXT");
  expect(context && int_at(*context, "max") == 1048576, "catalogue: the max context's max is the model's own limit");
  const json::Value *kv = setting_in(cat, "XEN_KV");
  expect(kv && string_at(*kv, "type") == "enum" && kv->get_array("inexact_values") && !kv->get_array("inexact_values")->arr.empty(),
         "catalogue: the KV dtype lists the values that change output");
  bool bool_ok = false;
  for (const json::Value &s : settings ? settings->arr : std::vector<json::Value>{})
    if (string_at(s, "type") == "bool") {
      const json::Value *labels = s.get_object("labels");
      bool_ok = s.get_array("values")->arr.size() == 2 && labels && string_at(*labels, "1") == "on" && string_at(*labels, "0") == "off";
      break;
    }
  expect(bool_ok, "catalogue: a switch offers 1 and 0, read as on and off");
  const json::Value *aliases = cat.get_object("aliases");
  expect(aliases && string_at(*aliases, "XEN_THINKING_DEFAULT") == "XEN_THINKING", "catalogue: a former key is an alias of its key");
  const json::Value *drafter = setting_in(cat, "XEN_DRAFTER_MODEL");
  const std::string found_drafter = (rig.dir / "models/q38-dflash2").string();
  const json::Value *drafter_values = drafter ? drafter->get_array("values") : nullptr;
  const json::Value *drafter_labels = drafter ? drafter->get_object("labels") : nullptr;
  expect(drafter && bool_at(*drafter, "folder_list") == true && drafter_values && drafter_values->arr.size() == 2 &&
             drafter_values->arr[0].str.empty() && drafter_values->arr[1].str == found_drafter && drafter_labels &&
             string_at(*drafter_labels, found_drafter).value_or("").starts_with("q38-dflash2 · "),
         "catalogue: the block drafter setting lists none and each drafter folder found, named with its size");
  const json::Value *mtp = setting_in(cat, "XEN_MTP");
  const std::string found_mtp = (rig.dir / "models/q38-mtp-int4").string();
  const json::Value *mtp_values = mtp ? mtp->get_array("values") : nullptr;
  expect(mtp && bool_at(*mtp, "folder_list") == true && mtp_values && mtp_values->arr.size() == 6 && mtp_values->arr[0].str.empty() &&
             mtp_values->arr[1].str == "self" && mtp_values->arr[2].str == "dspark" && mtp_values->arr[5].str == found_mtp,
         "catalogue: the MTP drafter setting lists none, the model's own layer, inkling2's DSpark words, and each MTP folder found");
  const json::Value *slots_again = setting_in(cat, "XEN_SLOTS");
  expect(slots_again && bool_at(*slots_again, "folder_list") == false, "catalogue: other settings do not list folders");
  expect(fetch(port, "GET", "/api/catalogue").status == status::kOk, "catalogue: without a model, every setting");
  expect(fetch(port, "GET", "/api/catalogue?model_id=nope").status == status::kNotFound, "catalogue: an unknown model -> 404");
}

void test_settings(Console &c, const Rig &rig, int port) {
  const std::shared_ptr<Subscriber> events = c.events.subscribe();
  const auto saw_settings_event = [&events] {
    std::string frames;
    for (const std::string &f : events->take(std::chrono::milliseconds(50))) frames += f;
    return frames.find("event: settings") != std::string::npos;
  };

  const Reply first = fetch(port, "GET", "/api/settings/q38");
  json::Value saved = first.json();
  const json::Value *preset = saved.get_object("preset");
  expect(first.status == status::kOk && has_keys(saved, {"model_id", "file", "version", "saved_at_ms", "values", "preset"}) && int_at(saved, "version") == 1 &&
             value_in(saved, "XEN_SLOTS") == "4" && preset && string_at(*preset, "id") == "builtin:q38:tp2" && string_at(*preset, "name") == "Shipped, 2 cards",
         "settings: the shipped preset's values (its setup's file over the model's), version 1, the shipped preset active");
  expect(string_at(saved, "file").value_or("").ends_with("envs/q38.env"), "settings: the file is the model's own path");

  Reply put = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(1)}, {"values", with_values(saved, {{"XEN_SLOTS", "8"}})}})));
  saved = put.json();
  expect(put.status == status::kOk && int_at(saved, "version") == 2 && value_in(saved, "XEN_SLOTS") == "8", "settings: a write -> version 2 with the value");
  expect(file_text(rig.envs / "q38.tp2.env").find("XEN_SLOTS=8") != std::string::npos && file_text(rig.envs / "q38.env").find("XEN_MODEL=") != std::string::npos &&
             file_text(rig.envs / "q38.env").find("XEN_SLOTS") == std::string::npos,
         "settings: the setup's value goes to models/<id>.tp2.env, the model's file names the checkpoint");
  expect(fs::exists(rig.envs / "console/versions/q38/1.json") && fs::exists(rig.envs / "console/versions/q38/state.json"), "settings: the version before is kept for undo");
  expect(saw_settings_event(), "settings: a write publishes a settings event");
  expect(rig.shipped_untouched(), "settings: the shipped presets are never written");

  const Reply stale = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(1)}, {"values", with_values(saved, {{"XEN_SLOTS", "6"}})}})));
  expect(stale.status == status::kConflict && stale.error_code() == "stale_version", "settings: a write from an old version -> 409 stale_version");
  const Reply bad = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(2)}, {"values", with_values(saved, {{"XEN_SLOTS", "999"}})}})));
  expect(bad.status == status::kBadRequest && bad.error_code() == "invalid" && bad.error_message().find("XEN_SLOTS") != std::string::npos,
         "settings: a value the settings library refuses -> 400 naming the setting");
  const Reply unknown = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(2)}, {"values", object_of({{"XEN_NOT_A_SETTING", "1"}})}})));
  expect(unknown.status == status::kBadRequest && unknown.error_message().find("XEN_NOT_A_SETTING") != std::string::npos, "settings: an unknown key -> 400 naming it");
  // The settings files hold one KEY=value per line: a newline in a value would write a second line, a key the
  // catalogue never checked.
  const Reply smuggled = fetch(port, "PUT", "/api/settings/q38",
                               json::dump(jobj({{"base_version", jint(2)}, {"values", with_values(saved, {{"XEN_CHAT_TEMPLATE", "a.jinja\nXEN_ADMIN_TOKEN=x"}})}})));
  expect(smuggled.status == status::kBadRequest && smuggled.error_message().find("XEN_CHAT_TEMPLATE") != std::string::npos &&
             file_text(rig.envs / "q38.env").find("XEN_ADMIN_TOKEN") == std::string::npos,
         "settings: a value with a newline -> 400 naming the setting, no line added");
  const Reply tab = fetch(port, "PUT", "/api/settings/q38",
                          json::dump(jobj({{"base_version", jint(2)}, {"values", with_values(saved, {{"XEN_CHAT_TEMPLATE", "a\tb.jinja"}})}})));
  expect(tab.status == status::kBadRequest, "settings: any control character in a value -> 400");
  expect(int_at(fetch(port, "GET", "/api/settings/q38").json(), "version") == 2, "settings: a refused write changes nothing");

  const Reply former = fetch(port, "PUT", "/api/settings/q38",
                             json::dump(jobj({{"base_version", jint(2)}, {"values", with_values(saved, {{"XEN_THINKING_DEFAULT", "off"}, {"XEN_SLOTS", "8,"}})}})));
  saved = former.json();
  expect(former.status == status::kOk && value_in(saved, "XEN_THINKING") == "off" && value_in(saved, "XEN_SLOTS") == "8",
         "settings: a former key is written under its key, a number as the engine reads it");

  const Reply undo = fetch(port, "POST", "/api/settings/q38/undo", "{}");
  expect(undo.status == status::kOk && int_at(undo.json(), "version") == 4 && value_in(undo.json(), "XEN_THINKING").empty() && value_in(undo.json(), "XEN_SLOTS") == "8",
         "settings: undo restores the files before the last write, as a new version");
  const Reply undo2 = fetch(port, "POST", "/api/settings/q38/undo", "{}");
  expect(undo2.status == status::kOk && value_in(undo2.json(), "XEN_SLOTS") == "4" && !fs::exists(rig.envs / "q38.env") && !fs::exists(rig.envs / "q38.tp2.env"),
         "settings: undo to before the first write removes the user's files (the shipped preset applies again)");
  const Reply none = fetch(port, "POST", "/api/settings/q38/undo", "{}");
  expect(none.status == status::kConflict && none.error_code() == "nothing_to_undo", "settings: nothing kept -> 409");

  saved = fetch(port, "GET", "/api/settings/q38").json();
  saved = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", *saved.get("version")}, {"values", with_values(saved, {{"XEN_SLOTS", "6"}})}}))).json();
  c.settings_files->note_launch("q38");
  saved = fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", *saved.get("version")}, {"values", with_values(saved, {{"XEN_SLOTS", "7"}})}}))).json();
  const Reply after_launch = fetch(port, "POST", "/api/settings/q38/undo", "{}");
  const Reply past_launch = fetch(port, "POST", "/api/settings/q38/undo", "{}");
  expect(after_launch.status == status::kOk && value_in(after_launch.json(), "XEN_SLOTS") == "6" && past_launch.status == status::kConflict,
         "settings: undo goes back to what a launch used, not past it");

  saved = fetch(port, "GET", "/api/settings/q38").json();
  saved = fetch(port, "PUT", "/api/settings/q38",
                json::dump(jobj({{"base_version", *saved.get("version")}, {"values", with_values(saved, {{"XEN_Q38_TP", "4"}, {"XEN_SLOTS", "12"}})}})))
              .json();
  expect(value_in(saved, "XEN_SLOTS") == "12" && file_text(rig.envs / "q38.tp4.env").find("XEN_SLOTS=12") != std::string::npos &&
             file_text(rig.envs / "q38.env").find("XEN_Q38_TP=4") != std::string::npos,
         "settings: another setup's values go to its own file, the setup key to the model's");

  saw_settings_event();
  const int64_t before = int_at(saved, "version").value_or(0);
  write_file(rig.envs / "q38.tp4.env", file_text(rig.envs / "q38.tp4.env") + "XEN_PREFILL_CHUNK=2048\n");
  const json::Value edited = fetch(port, "GET", "/api/settings/q38").json();
  expect(int_at(edited, "version") == before + 1 && value_in(edited, "XEN_PREFILL_CHUNK") == "2048" && saw_settings_event(),
         "settings: a file changed on disk is a new version, announced");
  c.events.unsubscribe(events);

  // What a browser may not pick, since the console reads files and starts programs as its account: a chat template
  // file outside the model's folder and the models folder, an ffmpeg other than the default name or one found where
  // the server looks. A template in the model's folder is taken.
  write_file(rig.dir / "outside/secret.jinja", "{{ 'not for the browser' }}");
  write_file(rig.dir / "models/q38/chat.jinja", "{{ messages }}");
  saved = fetch(port, "GET", "/api/settings/q38").json();
  const int64_t version = int_at(saved, "version").value_or(0);
  const auto put_value = [&](const std::string &key, const std::string &value) {
    return fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(version)}, {"values", with_values(saved, {{key, value}})}})));
  };
  const Reply outside = put_value("XEN_CHAT_TEMPLATE", (rig.dir / "outside/secret.jinja").string());
  const Reply climbing = put_value("XEN_CHAT_TEMPLATE", (rig.dir / "models/q38/../../outside/secret.jinja").string());
  const Reply program = put_value("XEN_VISION_FFMPEG", "/bin/sh");
  expect(outside.status == status::kBadRequest && outside.error_message().find("XEN_CHAT_TEMPLATE") != std::string::npos &&
             climbing.status == status::kBadRequest && program.status == status::kBadRequest &&
             program.error_message().find("XEN_VISION_FFMPEG") != std::string::npos && int_at(fetch(port, "GET", "/api/settings/q38").json(), "version") == version,
         "settings: a template outside the model folders and a program as ffmpeg are refused from a browser (" + std::to_string(outside.status) + ", " +
             std::to_string(climbing.status) + ", " + std::to_string(program.status) + ")");
  const Reply inside = put_value("XEN_CHAT_TEMPLATE", (rig.dir / "models/q38/chat.jinja").string());
  expect(inside.status == status::kOk, "settings: a template in the model's folder is taken (" + std::to_string(inside.status) + " " + inside.error_message() + ")");
  // The hot-expert ranking the server writes: a file outside the model folders and the project's .cache/ is refused
  // from a browser; `auto` is taken.
  saved = fetch(port, "GET", "/api/settings/q38").json();
  const int64_t ranked_version = int_at(saved, "version").value_or(0);
  const auto put_rank = [&](const std::string &value) {
    return fetch(port, "PUT", "/api/settings/q38", json::dump(jobj({{"base_version", jint(ranked_version)}, {"values", with_values(saved, {{"XEN_HOT_RANK", value}})}})));
  };
  const Reply rank_outside = put_rank((rig.dir / "outside/ranking.xrc").string());
  expect(rank_outside.status == status::kBadRequest && rank_outside.error_message().find("XEN_HOT_RANK") != std::string::npos &&
             rank_outside.error_message().find("reads and writes") != std::string::npos,
         "settings: a hot-expert ranking outside the model folders is refused from a browser (" + std::to_string(rank_outside.status) + " " +
             rank_outside.error_message() + ")");
  const Reply rank_auto = put_rank("auto");
  expect(rank_auto.status == status::kOk, "settings: the ranking's auto is taken (" + std::to_string(rank_auto.status) + " " + rank_auto.error_message() + ")");
  expect(fetch(port, "GET", "/api/settings/nope").status == status::kNotFound, "settings: an unknown model -> 404");
}

// browser_value_refusal over the path settings: empty, the setting's words, the console's keys file and paths in the
// model's folder, the models folder, the experts folder or the project's .cache/ pass; other places, a climb out with
// `..` and the console's own files do not.
void test_browser_paths(const Rig &rig) {
  const ConsoleOptions o = rig.options();
  const std::string keys = (rig.envs / "console/keys.json").string();
  const BrowserScope scope{.root = o.paths.root, .model_dir = (rig.dir / "models/q38").string(), .models_dir = o.paths.models_dir, .keys_file = keys};
  const auto taken = [&](std::string_view key, const std::string &value) { return !browser_value_refusal(key, value, scope); };
  const std::string outside = (rig.dir / "outside/thing").string();
  expect(taken("XEN_DRAFTER_MODEL", "") && taken("XEN_MTP", "self") && taken("XEN_HOT_RANK", "auto") &&
             taken("XEN_DRAFTER_MODEL", (rig.dir / "models/q38-dflash2").string()) && taken("XEN_MODEL", (rig.dir / "models/q38").string()) &&
             taken("XEN_HOT_RANK", (rig.dir / "root/.cache/experts/q38/hot-rank.xrc").string()) && taken("XEN_API_KEYS_FILE", keys) &&
             taken("XEN_HOT_RANK", default_experts_root(o.paths.root) + "/q38/hot-rank.xrc") &&
             taken("XEN_PLE_DIR", (rig.dir / "models/q38/ple").string()),
         "browser paths: empty, a setting's word, the keys file, the model folders, the experts folder and .cache/ are taken");
  expect(!taken("XEN_DRAFTER_MODEL", outside) && !taken("XEN_LORA_ADAPTER", outside) && !taken("XEN_TRAINED_QSA_DELTA_DIR", outside) &&
             !taken("XEN_MTP", (rig.dir / "models/q38/../../outside").string()) && !taken("XEN_HOT_RANK", "/etc/passwd") &&
             !taken("XEN_API_KEYS_FILE", (rig.envs / "console/console.json").string()) && !taken("XEN_API_KEYS_FILE", outside),
         "browser paths: other places, a climb out, a file the server would overwrite and the console's own files are refused");
  expect(taken("XEN_SLOTS", "/etc/passwd"), "browser paths: a setting that is not a path is not judged here");
}

void test_plan(int port) {
  const json::Value saved = fetch(port, "GET", "/api/settings/q38").json();
  json::Value slots = jarr();
  for (const char *v : {"1", "3", "8"}) slots.push(jstr(v));
  const json::Value request = jobj({{"model_id", jstr("q38")}, {"values", *saved.get("values")}, {"variants", jobj({{"key", jstr("XEN_SLOTS")}, {"values", slots}})}});
  const Reply r = fetch(port, "POST", "/api/plan", json::dump(request));
  const json::Value body = r.json();
  const json::Value *plan = body.get_object("plan");
  const json::Value *variants = body.get_array("variants");
  expect(r.status == status::kOk && plan && has_keys(*plan, {"loads", "cards", "kv", "host", "experts", "problems", "command"}) && bool_at(*plan, "loads") == true,
         "plan: the plan of the values, with types.ts's Plan fields");
  const json::Value *cards = plan ? plan->get_array("cards") : nullptr;
  bool parts_ok = cards && cards->arr.size() == 2;
  for (const json::Value &card : cards ? cards->arr : std::vector<json::Value>{}) {
    const json::Value *parts = card.get_array("parts");
    parts_ok = parts_ok && has_keys(card, {"index", "usable_gib", "free_gib", "parts"}) && parts && !parts->arr.empty() && string_at(parts->arr[0], "id") == "weights";
  }
  expect(parts_ok, "plan: two cards, each with its parts");
  const json::Value *kv = plan ? plan->get_object("kv") : nullptr;
  expect(kv && int_at(*kv, "pool_tokens").value_or(0) >= 1048576, "plan: the KV pool from --plan");
  const json::Value *experts = plan ? plan->get_object("experts") : nullptr;
  expect(experts &&
             has_keys(*experts, {"total", "moe_layers", "hot", "hot_most", "hot_asked", "card_mib_each", "host_mib_each", "hot_gib", "cold_gib", "cold_most",
                                 "pool_holds"}) &&
             int_at(*experts, "total") == 24576 && int_at(*experts, "moe_layers") == 48 && int_at(*experts, "hot") == int_at(*experts, "hot_most") &&
             int_at(*experts, "hot").value_or(0) > 0 && experts->get("hot_asked")->is_null() && number_at(*experts, "card_mib_each") == 1.17 &&
             number_at(*experts, "host_mib_each") == 2.34 && int_at(*experts, "cold_most").value_or(0) > 0,
         "plan: a MoE plan's experts (types.ts's PlanExperts): where they sit, one expert's size, the bounds of moving them");
  expect(variants && variants->arr.size() == 3, "plan: one plan per variant, in order");
  if (variants && variants->arr.size() == 3) {
    const json::Value *tight = variants->arr[0].get_object("plan");
    const json::Value *refused = variants->arr[1].get_object("plan");
    const json::Value *fits = variants->arr[2].get_object("plan");
    expect(string_at(variants->arr[0], "value") == "1" && tight && bool_at(*tight, "loads") == false && !tight->get_array("problems")->arr.empty(),
           "plan: a variant the plan refuses does not load, with its problem");
    expect(refused && bool_at(*refused, "loads") == false &&
               string_at(refused->get_array("problems")->arr[0], "text") == "Will not load: --slots 3: refused by this test" &&
               string_at(refused->get_array("problems")->arr[0], "setting") == "XEN_SLOTS",
           "plan: a variant the server refuses says why (its error line, not the warning after it), naming the setting");
    expect(fits && bool_at(*fits, "loads") == true, "plan: a variant that fits loads");
  }
  const Reply refused = fetch(port, "POST", "/api/plan", json::dump(jobj({{"model_id", jstr("q38")}, {"values", object_of({{"XEN_SLOTS", "3"}})}})));
  const json::Value refused_body = refused.json();
  const json::Value *refusal = refused_body.get_object("plan");
  const json::Value *refused_problems = refusal ? refusal->get_array("problems") : nullptr;
  expect(refused.status == status::kOk && refusal && bool_at(*refusal, "loads") == false && refusal->get_array("cards")->arr.empty() &&
             refused_problems && refused_problems->arr.size() == 1 && string_at(refused_problems->arr[0], "level") == "error" &&
             string_at(refused_problems->arr[0], "setting") == "XEN_SLOTS" &&
             string_at(refused_problems->arr[0], "text") == "Will not load: --slots 3: refused by this test",
         "plan: values the server refuses -> 200, a plan that does not load, the reason naming the setting by its flag");
  const Reply failed = fetch(port, "POST", "/api/plan", json::dump(jobj({{"model_id", jstr("q38")}, {"values", object_of({{"XEN_SLOTS", "5"}})}})));
  expect(failed.status == status::kUnavailable && failed.error_code() == "plan_unavailable" && failed.error_message().find("build/blueshift-server missing") != std::string::npos,
         "plan: a plan that cannot run at all -> 503 saying why");
  expect(fetch(port, "POST", "/api/plan", json::dump(jobj({{"model_id", jstr("q38")}, {"values", object_of({{"XEN_NOPE", "1"}})}}))).status == status::kBadRequest,
         "plan: an unknown key -> 400");

  // XEN_ADMIN_TOKEN from console.env reaches the console as an environment variable; the plan's command line, which
  // every browser the console admits reads, must not carry it.
  constexpr const char *kAdminTokenProbe = "admin-token-probe-5f1c9e0b7d2a";
  setenv("XEN_ADMIN_TOKEN", kAdminTokenProbe, 1);
  const Reply with_token = fetch(port, "POST", "/api/plan", json::dump(request));
  unsetenv("XEN_ADMIN_TOKEN");
  expect(with_token.status == status::kOk && with_token.body.find(kAdminTokenProbe) == std::string::npos,
         "plan: the admin token from the environment is not in the answer");
}

// What a failed plan's stderr says, read as the reason: the server's error line among its warnings and notes.
void test_plan_reasons(const Console &c) {
  const RunResult refused{.status = 2,
                          .timed_out = false,
                          .out = {},
                          .err = "start-server: per-model settings from models/swift.env\n"
                                 "--kv int8-v4h: one of int8, bf16, int8-v4\n"
                                 "server: warning: --vision-ffmpeg: needs image input on (the value is not used)\n"};
  expect(plan_error_of(refused) == "--kv int8-v4h: one of int8, bf16, int8-v4", "plan reason: the error line, not the warning after it nor the note before it");
  const RunResult failed{.status = 1, .timed_out = false, .out = {}, .err = "server: model.safetensors: no .safetensors files\n"};
  expect(plan_error_of(failed) == "model.safetensors: no .safetensors files", "plan reason: a server failure without its \"server: \" prefix");
  const RunResult no_binary{.status = 1, .timed_out = false, .out = {}, .err = "start-server: build/blueshift-server missing; run scripts/build-host.sh blueshift-server\n"};
  expect(plan_error_of(no_binary).starts_with("start-server: build/blueshift-server missing"), "plan reason: the script's own refusal when nothing else was printed");
  const RunResult slow{.status = -1, .timed_out = true, .out = {}, .err = "start-server: per-model settings from models/swift.env\n"};
  expect(plan_error_of(slow).starts_with("the memory plan timed out after"), "plan reason: a timeout says so, not the note before it");

  expect(setting_of_reason(c.catalog, "qwen38", {}, "--kv int8-v4h: one of int8, bf16, int8-v4") == "XEN_KV", "plan reason: --kv names XEN_KV through the catalogue's flags");
  expect(!setting_of_reason(c.catalog, "qwen38", {}, "--kv-lend-x: not a flag"), "plan reason: a longer flag is not a shorter one's setting");
  expect(!setting_of_reason(c.catalog, "qwen38", {}, "model.safetensors: no .safetensors files"), "plan reason: a reason without a flag names no setting");
  expect(setting_of_reason(c.catalog, "qwen35", {}, "--drafter-model /m/other: a drafter for another target (its hidden size, vocabulary or layer count differ)") == "XEN_DRAFTER_MODEL",
         "plan reason: a drafter of another model names the drafter setting, whichever arch refuses it");
  expect(setting_of_reason(c.catalog, "qwen38", {}, "--drafter-model /m/other: config.json does not name DFlash2DraftModel") == "XEN_DRAFTER_MODEL",
         "plan reason: a folder that is no drafter names the drafter setting");
}

json::Value preset_in(const json::Value &list, std::string_view id) {
  if (const json::Value *presets = list.get_array("presets"))
    for (const json::Value &p : presets->arr)
      if (string_at(p, "id") == id) return p;
  return {};
}

void test_presets(Console &c, const Rig &rig, int port) {
  json::Value list = fetch(port, "GET", "/api/presets?model_id=q38").json();
  const json::Value tp4 = preset_in(list, "builtin:q38:tp4");
  const json::Value *tp4_settings = tp4.get_object("settings");
  expect(has_keys(tp4, {"id", "source", "name", "description", "tag", "file_name", "saved_at_ms", "run_id", "hidden", "foreign_model", "model", "machine", "engine",
                        "settings", "results"}) &&
             string_at(tp4, "source") == "builtin" && tp4_settings && string_at(*tp4_settings, "XEN_SLOTS") == "16" &&
             string_at(*tp4_settings, "XEN_Q38_TP") == "4" && !tp4_settings->get("XEN_MODEL"),
         "presets: one built-in preset per shipped setup, types.ts's Preset fields, no checkpoint path");
  expect(fetch(port, "DELETE", "/api/presets/builtin:q38:tp4").error_code() == "read_only" &&
             fetch(port, "PATCH", "/api/presets/builtin:q38:tp4", R"({"name":"Mine"})").error_code() == "read_only",
         "presets: a built-in preset cannot be deleted or renamed (409 read_only)");
  expect(bool_at(fetch(port, "PATCH", "/api/presets/builtin:q38:tp4", R"({"hidden":true})").json(), "hidden") == true &&
             bool_at(preset_in(fetch(port, "GET", "/api/presets?model_id=q38").json(), "builtin:q38:tp4"), "hidden") == true &&
             bool_at(fetch(port, "PATCH", "/api/presets/builtin:q38:tp4", R"({"hidden":false})").json(), "hidden") == false,
         "presets: a built-in preset can be hidden and shown again");

  const std::string save = json::dump(jobj({{"format", jstr("xenithium.preset/1")},
                                            {"name", jstr("Agents")},
                                            {"model", jobj({{"id", jstr("q38")}})},
                                            {"settings", object_of({{"XEN_SLOTS", "8"}, {"XEN_MODEL", "/elsewhere/q38"}})},
                                            {"model_id", jstr("q38")},
                                            {"make_active", jbool(true)}}));
  const Reply made = fetch(port, "POST", "/api/presets", save);
  const json::Value agents = made.json();
  const std::string agents_id = string_at(agents, "id").value_or("");
  expect(made.status == status::kCreated && string_at(agents, "source") == "user" && agents_id == "user:q38:agents" && !agents.get_object("settings")->get("XEN_MODEL") &&
             fs::exists(rig.envs / "user-presets/q38/agents.json"),
         "presets: save -> 201, models/user-presets/<model>/<name>.json, without the checkpoint path");
  const json::Value now_saved = fetch(port, "GET", "/api/settings/q38").json();
  const json::Value *active = now_saved.get_object("preset");
  expect(active && string_at(*active, "id") == agents_id, "presets: make_active makes it the active preset");
  expect(fetch(port, "POST", "/api/presets", save).error_code() == "exists", "presets: a taken name -> 409 exists");
  expect(file_text(rig.envs / "user-presets/q38/agents.json").find("\"format\": \"xenithium.preset/1\"") != std::string::npos, "presets: the file is a xenithium.preset/1 file");
  expect(string_at(fetch(port, "PATCH", "/api/presets/" + agents_id, R"({"name":"Agent fleet"})").json(), "name") == "Agent fleet", "presets: a user preset is renamed");

  // Export (the preset without id, source, hidden and save time, with the format) reads back through import.
  json::Value exported = export_json(*c.presets->find(agents_id));
  const Reply imported = fetch(port, "POST", "/api/presets/import",
                               json::dump(jobj({{"file_name", jstr("agent-fleet.preset.json")}, {"content", exported}, {"model_id", jstr("q38")}})));
  const json::Value imported_body = imported.json();
  const json::Value *round = imported_body.get_object("preset");
  expect(imported.status == status::kCreated && string_at(imported_body, "filed_under") == "q38" && round && string_at(*round, "source") == "import" &&
             string_at(*round, "name") == "Agent fleet" && string_at(*round->get_object("settings"), "XEN_SLOTS") == "8" &&
             string_at(*round, "file_name") == "agent-fleet.preset.json",
         "presets: export -> import round trip keeps name and settings, filed under its model");

  json::Value bench_settings = jarr();
  bench_settings.push(jobj({{"key", jstr("XEN_BATCH")}, {"value", jstr("8")}, {"source", jstr("file")}}));
  bench_settings.push(jobj({{"key", jstr("XEN_SLOTS")}, {"value", jstr("4")}, {"source", jstr("default")}}));
  const json::Value bench_file = jobj({{"format", jstr("xenithium.bench/1")}, {"server_config", jobj({{"model", jobj({{"id", jstr("other-model")}})}, {"settings", bench_settings}})}});
  const Reply foreign = fetch(port, "POST", "/api/presets/import", json::dump(jobj({{"file_name", jstr("bench-run-0412.json")}, {"content", bench_file}, {"model_id", jstr("q38")}})));
  const json::Value foreign_body = foreign.json();
  const json::Value *fp = foreign_body.get_object("preset");
  expect(foreign.status == status::kCreated && fp && string_at(*fp, "foreign_model") == "other-model" && string_at(*fp->get_object("settings"), "XEN_BATCH") == "8" &&
             !fp->get_object("settings")->get("XEN_SLOTS") && string_at(*fp, "name") == "bench-run-0412",
         "presets: a benchmark file's server_config imports; another machine's model waits as foreign");
  expect(fetch(port, "POST", "/api/presets/import", R"({"file_name":"old.json","content":{"model":"q38"},"model_id":"q38"})").error_code() == "invalid",
         "presets: a file without settings -> 400");
  expect(fetch(port, "POST", "/api/presets/" + string_at(*fp, "id").value_or("") + "/apply", R"({"model_id":"q38","base_version":1,"changes":{},"total":1})").error_code() ==
             "foreign_model",
         "presets: a foreign preset is not applied");

  // Apply: the ticked changes, checked against the plan again.
  json::Value saved = fetch(port, "GET", "/api/settings/q38").json();
  const auto apply = [&](const std::string &slots, int64_t version) {
    return fetch(port, "POST", "/api/presets/" + agents_id + "/apply",
                 json::dump(jobj({{"model_id", jstr("q38")}, {"base_version", jint(version)}, {"changes", object_of({{"XEN_SLOTS", slots}})}, {"total", jint(2)}})));
  };
  const int64_t version = int_at(saved, "version").value_or(0);
  expect(apply("8", version - 1).error_code() == "stale_version", "apply: from an old version -> 409 stale_version");
  const Reply tight = apply("1", version);
  expect(tight.status == status::kUnprocessable && tight.error_code() == "will_not_load" && int_at(fetch(port, "GET", "/api/settings/q38").json(), "version") == version,
         "apply: changes the plan refuses -> 422 will_not_load, nothing written");
  const Reply refused = apply("3", version);
  expect(refused.status == status::kUnprocessable && refused.error_code() == "will_not_load" && int_at(fetch(port, "GET", "/api/settings/q38").json(), "version") == version,
         "apply: changes the server refuses -> 422 will_not_load, nothing written");
  const Reply applied = apply("9", version);
  const json::Value applied_body = applied.json();
  const json::Value *applied_preset = applied_body.get_object("preset");
  const json::Value *part = applied_preset ? applied_preset->get_object("applied") : nullptr;
  expect(applied.status == status::kOk && value_in(applied.json(), "XEN_SLOTS") == "9" && part && int_at(*part, "ticked") == 1 && int_at(*part, "total") == 2,
         "apply: writes the changes, records 1 of 2 ticked");

  SettingsStatus status_of(c.catalog, c.settings_files, c.presets, c.engine);
  json::Value info = jobj({{"state", jstr("stopped")}, {"model_id", jstr("q38")}, {"pid", jnull()}, {"preset", jnull()}});
  status_of.decorate(info);
  const json::Value *label = info.get_object("preset");
  expect(label && string_at(*label, "label") == "Agent fleet, 1 of 2 changes" && string_at(*label, "id") == agents_id && bool_at(info, "restart_pending") == false,
         "server: the saved preset's label after a partial apply; nothing pending while stopped");
  expect(preset_label(ActivePreset{.id = "x", .name = "Balanced", .applied = std::nullopt}, 1) == "Balanced + 1 change" && preset_label(std::nullopt, 0) == "No preset",
         "server: the preset label's words");

  // A benchmark run's settings, until a preset carries the run.
  write_file(rig.envs / "console/bench/runs/7/results.json",
             R"({"format":"xenithium.bench/1","id":7,"name":"Run 7","server_config":{"model":{"id":"q38"},"settings":{"XEN_SLOTS":"2"}},"results":{"streams":[{"streams":1,"all_tok_s":100}]}})");
  const json::Value run = preset_in(fetch(port, "GET", "/api/presets?model_id=q38").json(), "bench:q38:run_7");
  expect(string_at(run, "source") == "bench" && int_at(run, "run_id") == 7 && run.get_object("results"), "presets: a run's results.json with server_config is a benchmark preset");
  const std::optional<PresetSettings> lookup = c.preset_settings("q38", "bench:q38:run_7");
  expect(lookup && lookup->name == "Run 7" && lookup->values.at("XEN_SLOTS") == "2", "presets: a job finds a preset's settings by id");
  const Reply kept = fetch(port, "POST", "/api/presets",
                           json::dump(jobj({{"format", jstr("xenithium.preset/1")},
                                            {"name", jstr("Run 7")},
                                            {"settings", object_of({{"XEN_SLOTS", "2"}})},
                                            {"results", jobj({{"run_id", jint(7)}})},
                                            {"model_id", jstr("q38")}})));
  list = fetch(port, "GET", "/api/presets?model_id=q38").json();
  expect(kept.status == status::kCreated && string_at(kept.json(), "source") == "bench" && int_at(kept.json(), "run_id") == 7 && preset_in(list, "bench:q38:run_7").is_null(),
         "presets: saving a run's settings files them under From benchmarks, once");

  const json::Value before_delete = fetch(port, "GET", "/api/settings/q38").json();
  const json::Value *active_before = before_delete.get_object("preset");
  expect(active_before && string_at(*active_before, "id") == agents_id, "presets: the applied preset is the active one before it is deleted");
  expect(fetch(port, "DELETE", "/api/presets/" + agents_id).status == status::kNoContent && preset_in(fetch(port, "GET", "/api/presets?model_id=q38").json(), agents_id).is_null(),
         "presets: a user preset is deleted");
  const json::Value after_delete = fetch(port, "GET", "/api/settings/q38").json();
  const json::Value *active_after = after_delete.get("preset");
  expect(active_after && active_after->is_null(), "presets: the model's settings stop naming a deleted preset");
  expect(fetch(port, "GET", "/api/presets?model_id=nope").status == status::kNotFound, "presets: an unknown model -> 404");
  expect(rig.shipped_untouched(), "presets: the shipped files are byte-equal after every test");
}

// A running server's settings (the config endpoint) against the saved ones: restart_pending and the count.
void test_pending(Console &c) {
  HttpServer engine([](const http::Request &req, const Peer &, Response &res) {
    if (req.path != "/xenithium/v1/config") {
      reply_error(res, ApiError(status::kNotFound, "not_found", "no such path"));
      return;
    }
    json::Value list = jarr();
    list.push(jobj({{"key", jstr("XEN_SLOTS")}, {"value", jstr("4")}, {"source", jstr("file")}, {"resolved", jstr("4")}}));
    list.push(jobj({{"key", jstr("XEN_ADMIN_TOKEN")}, {"value", jnull()}, {"source", jstr("env")}, {"resolved", jnull()}}));
    reply_json(res, status::kOk, jobj({{"schema", jstr("xenithium.config/1")}, {"settings", list}}));
  });
  engine.start("127.0.0.1", 0);
  c.engine.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = 42});
  SettingsStatus status_of(c.catalog, c.settings_files, c.presets, c.engine);
  json::Value info = jobj({{"state", jstr("serving")}, {"model_id", jstr("q38")}, {"pid", jint(42)}});
  status_of.decorate(info);
  expect(bool_at(info, "restart_pending") == true && int_at(info, "pending_changes") == 1, "server: the running server's slots differ from the saved ones -> restart pending, 1 change");
  c.engine.set_endpoint(std::nullopt);
  engine.stop();
}

}  // namespace

int main() {
  unsetenv("XEN_CONSOLE_TOKEN");
  unsetenv("XEN_CONSOLE_AUTH");
  const Rig rig;
  test_browser_paths(rig);
  {
    Console c(rig.options());
    HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
    http.start("127.0.0.1", 0);
    const int port = http.port();
    test_catalogue(rig, port);
    test_settings(c, rig, port);
    test_plan(port);
    test_plan_reasons(c);
    test_presets(c, rig, port);
    test_pending(c);
    http.stop();
  }
  std::error_code ec;
  fs::remove_all(fs::temp_directory_path() / ("xenithium-test-console-settings-" + std::to_string(getpid())), ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
