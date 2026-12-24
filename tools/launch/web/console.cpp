// Changed by khr0za.
// Xenithium · the web console's context (console.hpp).
#include "console.hpp"

#include "admin_token.hpp"
#include "api_error.hpp"
#include "assets.hpp"
#include "launching.hpp"
#include "modules.hpp"

namespace xenithium::launch::web {

namespace {

// The one path a browser reaches without a session: signing in.
constexpr std::string_view kSessionPath = "/api/session";
// A request body's limit: the console's own calls are small JSON objects; a benchmark or preset file, and a chat
// through the engine proxy with images in it, may be as large as the engine takes (http::Limits, 256 MiB).
constexpr size_t kRequestBodyBytes = size_t{1} << 20;
constexpr size_t kBulkBodyBytes = http::Limits{}.max_body_bytes;

bool is_api_path(std::string_view p) { return p == "/api" || p.starts_with("/api/") || p.starts_with("/engine/") || p == "/engine"; }

// The paths that may bring a body past kRequestBodyBytes (admit_head allows it only after the session check).
bool takes_bulk_body(std::string_view p) { return p == "/api/bench/import" || p == "/api/presets/import" || p.starts_with("/engine/"); }

// The checks a request passes before its route: the Host, a relaying proxy and, on the API, the write header and the
// session. Throws ApiError.
void check_access(const AccessControl &access, const http::Request &req) {
  access.check_host(req);
  access.check_relayed(req);
  if (!is_api_path(req.path)) return;
  access.check_write_header(req);
  if (req.path != kSessionPath) access.check_session(req);
}

}  // namespace

Console::Console(ConsoleOptions options)
    : paths(std::move(options.paths)),
      catalog(library_catalog()),
      store(join_path(paths.console_dir, "console.json")),
      log(events, join_path(paths.console_dir, "logs")),
      activity(events, log),
      alerts(events),
      models(paths.models_dir),
      engine([this] { return admin_token(store); }),
      server({.root = paths.root,
              .state_dir = paths.state_dir,
              .model_envs_dir = paths.model_envs_dir,
              .api_keys_file = join_path(paths.console_dir, std::string(kConsoleKeysFileName))},
             catalog, models, engine, events, log, activity, alerts, [this] { return admin_token(store); }),
      relay(engine, events, alerts),
      access(std::move(options.bind), std::move(options.environment), store, paths.console_env_file) {
  ensure_admin_token(store);  // before any launch: the server and the console's own calls share it from the start
  add_all_routes(router, *this);
}

Console::~Console() { stop(); }

void Console::start() {
  server.start();
  relay.start();
  for (const Worker &w : workers_)
    if (w.begin) w.begin();
}

void Console::stop() {
  for (const Worker &w : workers_)
    if (w.end) w.end();
  relay.stop();
  events.close_all();
}

void Console::on_stream_open(StreamOpener opener) { openers_.push_back(std::move(opener)); }

void Console::open_stream(Subscriber &s) const {
  for (const StreamOpener &o : openers_) o(s);
}

void Console::add_worker(Worker w) { workers_.push_back(std::move(w)); }

void Console::set_client_usage(ClientUsageSource source) { client_usage_ = std::move(source); }

std::map<std::string, ClientUsage> Console::client_usage(const std::vector<std::string> &names) const {
  if (client_usage_) return client_usage_(names);
  std::map<std::string, ClientUsage> none;
  for (const std::string &n : names) none[n] = ClientUsage{};
  return none;
}

void Console::set_preset_source(PresetSource source) { preset_source_ = std::move(source); }

std::optional<PresetSettings> Console::preset_settings(const std::string &model_id, const std::string &preset_id) const {
  return preset_source_ ? preset_source_(model_id, preset_id) : std::nullopt;
}

void Console::handle(const http::Request &req, const Peer &peer, Response &res) {
  try {
    check_access(access, req);
    if (!is_api_path(req.path)) {
      if ((req.method == "GET" || req.method == "HEAD") && serve_asset(req, res)) return;
      throw ApiError(status::kNotFound, "not_found", req.path + " is not a file of the console. Open / for the app.");
    }
    if (!router.dispatch(req, peer, res)) throw ApiError(status::kNotFound, "not_found", req.path + " is not an endpoint.");
  } catch (const ApiError &e) {
    if (!res.started()) reply_error(res, e);
  }
}

std::optional<size_t> Console::admit_head(const http::Request &head, const Peer &, Response &res) {
  try {
    check_access(access, head);
  } catch (const ApiError &e) {
    reply_error(res, e);
    return std::nullopt;
  }
  return takes_bulk_body(head.path) ? kBulkBodyBytes : kRequestBodyBytes;
}

ServeLimits Console::serve_limits() {
  return {.head_check = [this](const http::Request &head, const Peer &peer, Response &res) { return admit_head(head, peer, res); }};
}

}  // namespace xenithium::launch::web
