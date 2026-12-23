// Host-only gate for the web console's keys module (tools/launch/web): keys.json as the console writes it is the file
// the server parses (xenithium/server/api_keys.hpp) and the server accepts the key; the names, hints, ids and
// generated keys follow the app's rules; the routes add, turn off, delete and require keys with the last-key and
// no-key refusals, keep the file private (0600) and the key out of it; the console makes its own admin token at
// start, regenerates it and never answers with it; a launch names the keys file once it exists.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "access.hpp"
#include "admin_token.hpp"
#include "console.hpp"
#include "http_server.hpp"
#include "json_out.hpp"
#include "keys_file.hpp"
#include "launching.hpp"
#include "upstream.hpp"
#include "xenithium/server/api_keys.hpp"
#include "xenithium/util/sha256.hpp"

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
  const fs::path p = fs::temp_directory_path() / ("xenithium-test-console-keys-" + std::to_string(getpid())) / name;
  fs::create_directories(p);
  return p;
}

std::string read_all(const fs::path &p) {
  std::ifstream f(p);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

constexpr const char *kKeyA = "xen-Agent-Runner-Key-0123456789";

void test_rules() {
  const std::vector<StoredKey> taken = {{.id = "key:3", .name = "agent-runner", .sha256 = "", .hint = "", .enabled = true, .created_at_ms = 0}};
  expect(!key_name_problem("docs-qa", taken), "names: letters, digits, dots, dashes, underscores");
  expect(key_name_problem("  ", taken)->find("name of the client") != std::string::npos, "names: empty refused");
  expect(key_name_problem("my agent", taken)->find("letters, digits") != std::string::npos, "names: a space refused");
  expect(key_name_problem(std::string(41, 'x'), taken)->find("at most 40") != std::string::npos, "names: at most 40 characters");
  expect(key_name_problem("Agent-Runner", taken)->find("Another key") != std::string::npos, "names: taken, whatever the case");
  expect(key_name_problem("bench", taken)->find("console's own name") != std::string::npos && key_name_problem("chat@local", taken),
         "names: the console's own client names refused");
  expect(key_hint("xen-7Qf2abcdefghijkl") == "xen-7Qf2\u2026", "hint: the first 8 characters and an ellipsis");
  const std::string k = new_api_key();
  expect(k.starts_with("xen-") && k.size() == 4 + 43 && !token_problem(k) && k != new_api_key(), "generated: xen- and 32 random bytes, a usable key");
  expect(next_key_id(taken) == "key:4" && next_key_id({}) == "key:1", "ids: one past the highest");
}

void test_file_is_the_servers(const fs::path &dir) {
  KeysFile f;
  f.require = true;
  f.keys.push_back({.id = "key:1", .name = "agent-runner", .sha256 = util::sha256_hex(kKeyA), .hint = key_hint(kKeyA), .enabled = true, .created_at_ms = 5});
  f.keys.push_back({.id = "key:2", .name = "off-one", .sha256 = util::sha256_hex("xen-Another-Key-abcdefghij"), .hint = "xen-Anot\u2026", .enabled = false, .created_at_ms = 6});
  const std::string text = json::dump(f.to_json());
  std::string err;
  const std::optional<server::KeySet> set = server::parse_keys(text, err);
  expect(set && set->require && set->keys.size() == 2 && set->keys[0].name == "agent-runner" && !set->keys[1].enabled, "file: the server's parser reads what the console writes");
  json::Value v;
  json::parse(text, v);
  std::string why;
  const std::optional<KeysFile> back = KeysFile::from_json(v, why);
  expect(back && back->keys.size() == 2 && back->keys[1].hint == "xen-Anot\u2026" && back->keys[0].created_at_ms == 5, "file: the console reads it back");

  const fs::path path = dir / "keys.json";
  fs::create_directories(dir);
  std::ofstream(path) << text;
  server::ApiKeys keys;
  expect(keys.open(path.string(), err), "file: the server opens it" + (err.empty() ? std::string() : " (" + err + ")"));
  expect(keys.mode() == server::KeysMode::required && keys.name_of(kKeyA) == "agent-runner", "file: the server accepts the key and names its client");
  expect(!keys.name_of("xen-Another-Key-abcdefghij") && !keys.name_of("xen-wrong-key-0123456789"), "file: a disabled or unknown key is not accepted");
}

void test_launch_names_the_file(const fs::path &dir) {
  const std::string file = console_keys_file((dir / "models").string());
  Values v;
  use_console_keys_file(v, file);
  expect(v.find("XEN_API_KEYS_FILE") == v.end(), "launch: no keys file, values unchanged (the terminal launcher as before)");
  fs::create_directories(fs::path(file).parent_path());
  std::ofstream(file) << "{}";
  use_console_keys_file(v, file);
  expect(v["XEN_API_KEYS_FILE"] == fs::absolute(file).string() && file.ends_with("models/console/keys.json"), "launch: the console's keys file named once it exists");
  Values own{{"XEN_API_KEYS_FILE", "/etc/my-keys.json"}};
  use_console_keys_file(own, file);
  expect(own["XEN_API_KEYS_FILE"] == "/etc/my-keys.json", "launch: a keys file the settings name wins");
}

// A keys file written by hand: plain "key" entries, read by the server and by the console alike.
void test_hand_written_file(const fs::path &dir) {
  constexpr const char *kWritten = "my-own-key-0123456789";
  const std::string text = std::string(R"({"format":"xenithium.keys/1","require":true,"keys":[)") +
                           R"({"name":"my-app","key":")" + kWritten + R"("},)" +
                           R"({"id":"key:1","name":"agent-runner","sha256":")" + util::sha256_hex(kKeyA) + R"("}]})";
  std::string err;
  const std::optional<server::KeySet> set = server::parse_keys(text, err);
  expect(set && set->keys.size() == 2 && set->keys[0].sha256_hex == util::sha256_hex(kWritten),
         "hand-written: the server hashes a written key" + (err.empty() ? std::string() : " (" + err + ")"));
  expect(!server::parse_keys(R"({"format":"xenithium.keys/1","keys":[{"name":"a","key":"short"}]})", err) && err.find("at least 16") != std::string::npos,
         "hand-written: a key under 16 characters is refused, saying so");
  expect(!server::parse_keys(R"({"format":"xenithium.keys/1","keys":[{"name":"a","key":"0123456789abcdef0","sha256":"00"}]})", err) &&
             err.find("keep one") != std::string::npos,
         "hand-written: \"key\" and \"sha256\" together are refused");

  const fs::path path = dir / "keys.json";
  fs::create_directories(dir);
  std::ofstream(path) << text;
  server::ApiKeys keys;
  expect(keys.open(path.string(), err) && keys.name_of(kWritten) == "my-app" && keys.name_of(kKeyA) == "agent-runner",
         "hand-written: the server accepts the written key and the hashed one");

  KeysStore store(path.string());
  const KeysStore::Read r = store.read();
  expect(!r.error && r.file.keys.size() == 2 && r.file.keys[0].id == "key:2" && r.file.keys[0].hint == key_hint(kWritten),
         "hand-written: the console reads it, with an id and a hint for the written key");
  (void)store.update([](KeysFile &) {});
  std::ifstream back(path);
  const std::string after((std::istreambuf_iterator<char>(back)), std::istreambuf_iterator<char>());
  expect(after.find(kWritten) == std::string::npos && after.find(util::sha256_hex(kWritten)) != std::string::npos,
         "hand-written: the console's next write keeps the key's hash, not the key");
}

void test_empty_file_before_first_key(const fs::path &dir) {
  const std::string file = console_keys_file((dir / "fresh").string());
  ensure_keys_file(file);
  struct stat st {};
  expect(stat(file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "empty file: written private (0600) when there is none");
  server::ApiKeys keys;
  std::string err;
  expect(keys.open(file, err) && keys.mode() != server::KeysMode::required && !keys.name_of(kKeyA),
         "empty file: the server opens it, requires nothing and knows no key" + (err.empty() ? std::string() : " (" + err + ")"));
  std::ofstream(file) << "kept as it is";
  ensure_keys_file(file);
  std::ifstream back(file);
  const std::string text((std::istreambuf_iterator<char>(back)), std::istreambuf_iterator<char>());
  expect(text == "kept as it is", "empty file: an existing file is left alone");
}

// ---- the routes through the console

int free_port() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
  socklen_t n = sizeof a;
  getsockname(fd, reinterpret_cast<sockaddr *>(&a), &n);
  close(fd);
  return ntohs(a.sin_port);
}

struct Reply {
  int status = 0;
  json::Value body{};
  [[nodiscard]] std::string error_code() const {
    const json::Value *e = body.is_object() ? body.get_object("error") : nullptr;
    return e ? string_at(*e, "code").value_or("") : "";
  }
};

Reply fetch(int port, std::string method, std::string target, std::string body = {}, std::vector<std::pair<std::string, std::string>> headers = {}) {
  if (method != "GET") headers.emplace_back("X-Xenithium-Console", "1");
  UpstreamCall call;
  Reply r;
  if (!call.open("127.0.0.1", port, {.method = method, .target = target, .headers = headers, .body = body}, std::chrono::seconds(2))) return r;
  if (!call.read_head(std::chrono::seconds(10))) return r;
  r.status = call.status();
  std::string text;
  call.read_all(text, std::chrono::seconds(10));
  json::parse(text, r.body);
  return r;
}

const json::Value *key_named(const json::Value &body, std::string_view name) {
  if (const json::Value *keys = body.get_array("keys"))
    for (const json::Value &k : keys->arr)
      if (string_at(k, "name") == name) return &k;
  return nullptr;
}

void test_routes(const fs::path &dir) {
  ConsoleOptions o;
  o.paths = {.root = (dir / "root").string(),
             .models_dir = (dir / "models").string(),
             .model_envs_dir = (dir / "envs").string(),
             .state_dir = (dir / "root/build/launch").string(),
             .console_dir = (dir / "envs/console").string()};
  o.bind = Bind{.host = "127.0.0.1", .port = 0, .loopback = true};
  fs::create_directories(o.paths.state_dir);
  fs::create_directories(o.paths.models_dir);
  const fs::path keys_path = dir / "envs/console/keys.json";
  Console c(std::move(o));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  const int port = free_port();
  http.start("127.0.0.1", port);

  const Reply empty = fetch(port, "GET", "/api/keys");
  const json::Value *made_admin = empty.body.get_object("admin");
  const AdminTokenRecord made_token = ConsoleStore((dir / "envs/console/console.json").string()).get<AdminTokenRecord>();
  expect(empty.status == 200 && bool_at(empty.body, "supported") == true && bool_at(empty.body, "require") == false && empty.body.get_array("keys")->arr.empty() &&
             made_admin && string_at(*made_admin, "source") == "console" && !made_admin->get("set"),
         "routes: no keys yet; keys optional; the admin token the console's own");
  expect(made_token.token.size() == 43 && !token_problem(made_token.token) && made_token.changed_at_ms && admin_token(c.store) == made_token.token,
         "routes: the console made its admin token at start (32 random bytes) and uses it");
  expect(json::dump(empty.body).find(made_token.token) == std::string::npos, "routes: the admin token is not in the answer");
  expect(fetch(port, "PUT", "/api/keys/require", R"({"require":true})").error_code() == "no_keys", "routes: requiring keys without one on: 409 no_keys");
  // A reverse proxy on this machine relays every client from loopback: with no sign-in token decided, the console
  // refuses what it relays instead of giving it the operator's rights.
  const Reply relayed = fetch(port, "POST", "/api/keys", R"({"name":"from-proxy"})", {{"X-Forwarded-For", "192.0.2.7"}});
  const Reply relayed_page = fetch(port, "GET", "/", {}, {{"Via", "1.1 proxy"}});
  expect(relayed.status == 403 && relayed.error_code() == "relayed" && relayed_page.status == 403 && !key_named(fetch(port, "GET", "/api/keys").body, "from-proxy"),
         "routes: a relayed request to a console without a sign-in token gets 403 relayed, page and API alike");

  const Reply added = fetch(port, "POST", "/api/keys", std::string(R"({"name":" agent-runner ","key":")") + kKeyA + "\"}");
  const json::Value *a = key_named(added.body, "agent-runner");
  expect(added.status == 200 && a && string_at(*a, "hint") == "xen-Agen\u2026" && !added.body.get("key"), "routes: a key added under its trimmed name; its hint, never the key");
  struct stat st {};
  const std::string text = read_all(keys_path);
  expect(stat(keys_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "routes: keys.json is private (0600)");
  expect(text.find(kKeyA) == std::string::npos && text.find(util::sha256_hex(kKeyA)) != std::string::npos, "routes: the file holds the key's SHA-256, not the key");
  std::string err;
  server::ApiKeys server_keys;
  expect(server_keys.open(keys_path.string(), err) && server_keys.name_of(kKeyA) == "agent-runner", "routes: the server accepts the added key");

  const Reply generated = fetch(port, "POST", "/api/keys", R"({"name":"webui"})");
  const std::optional<std::string> made = string_at(generated.body, "key");
  server::ApiKeys reread;
  expect(generated.status == 200 && made && made->starts_with("xen-") && reread.open(keys_path.string(), err) && reread.name_of(*made) == "webui",
         "routes: without a key one is generated, shown once, and the server accepts it");
  expect(!fetch(port, "GET", "/api/keys").body.get("key"), "routes: the generated key is not shown again");
  expect(fetch(port, "POST", "/api/keys", std::string(R"({"name":"bench","key":")") + "xen-Some-Other-Key-123456" + "\"}").error_code() == "invalid" &&
             fetch(port, "POST", "/api/keys", std::string(R"({"name":"other","key":")") + kKeyA + "\"}").error_code() == "invalid" &&
             fetch(port, "POST", "/api/keys", R"({"name":"weak","key":"aaaaaaaaaaaaaaaaaaaa"})").error_code() == "invalid",
         "routes: the console's own name, a key already used and a weak key are refused");

  const std::string id_a = *string_at(*a, "id");
  const std::string id_web = *string_at(*key_named(generated.body, "webui"), "id");
  expect(fetch(port, "PATCH", "/api/keys/" + id_web, R"({"enabled":false})").status == 200, "routes: a key turned off");
  const Reply required = fetch(port, "PUT", "/api/keys/require", R"({"require":true})");
  expect(required.status == 200 && bool_at(required.body, "require") == true && read_all(keys_path).find("\"require\":true") != std::string::npos,
         "routes: keys required, in the file the server reads");
  expect(fetch(port, "PATCH", "/api/keys/" + id_a, R"({"enabled":false})").error_code() == "last_key" && fetch(port, "DELETE", "/api/keys/" + id_a).error_code() == "last_key",
         "routes: the last key on cannot be turned off or deleted while keys are required");
  expect(fetch(port, "PATCH", "/api/keys/key:99", R"({"enabled":true})").status == 404, "routes: an unknown key 404");
  expect(fetch(port, "DELETE", "/api/keys/" + id_web).status == 200 && !key_named(fetch(port, "GET", "/api/keys").body, "webui"), "routes: a key deleted");

  unsetenv("XEN_ADMIN_TOKEN");
  const Reply regenerated = fetch(port, "POST", "/api/keys/admin/regenerate", "{}");
  const AdminTokenRecord after = c.store.get<AdminTokenRecord>();
  expect(regenerated.status == 200 && after.token.size() == 43 && after.token != made_token.token && after.changed_at_ms >= made_token.changed_at_ms &&
             string_at(*regenerated.body.get_object("admin"), "source") == "console" && json::dump(regenerated.body).find(after.token) == std::string::npos,
         "routes: the admin token regenerated, and the answer holds no token");
  expect(read_all(keys_path).find(after.token) == std::string::npos, "routes: the admin token is not in keys.json");
  ensure_admin_token(c.store);
  expect(c.store.get<AdminTokenRecord>().token == after.token, "routes: a later start keeps the token it finds");
  expect(fetch(port, "PUT", "/api/keys/admin", R"({"token":"Admin-Token-0123456789-xyz"})").status != 200, "routes: the admin token cannot be put in from a browser");
  setenv("XEN_ADMIN_TOKEN", "Env-Admin-Token-0123456789", 1);
  expect(fetch(port, "POST", "/api/keys/admin/regenerate", "{}").status == 403 &&
             string_at(*fetch(port, "GET", "/api/keys").body.get_object("admin"), "source") == "environment" && admin_token(c.store) == "Env-Admin-Token-0123456789",
         "routes: XEN_ADMIN_TOKEN in the environment wins and is not regenerated here");
  expect(!admin_token_refusal(), "routes: a strong XEN_ADMIN_TOKEN starts the console");
  setenv("XEN_ADMIN_TOKEN", "admin", 1);
  const std::optional<std::string> weak = admin_token_refusal();
  expect(weak && weak->find("16") != std::string::npos && weak->find("admin\"") == std::string::npos,
         "routes: a weak XEN_ADMIN_TOKEN stops the console's start, saying why without the token");
  unsetenv("XEN_ADMIN_TOKEN");
  expect(!admin_token_refusal(), "routes: none in the environment: the console makes its own");

  std::ofstream(keys_path) << "{ not json";
  const Reply broken = fetch(port, "GET", "/api/keys");
  expect(broken.status == 200 && bool_at(broken.body, "can_change") == false && string_at(broken.body, "cannot_change_reason"), "routes: a keys file that does not read: changes off, with why");
  expect(fetch(port, "POST", "/api/keys", R"({"name":"x"})").error_code() == "broken_file" && read_all(keys_path) == "{ not json",
         "routes: a broken keys file is not overwritten");
  http.stop();
}

// Keys required on a console that anyone on the network opens without signing in would not hold: its chat and engine
// proxy speak to the server with the admin token. Requiring them there is refused, naming the fix.
void test_require_needs_sign_in(const fs::path &dir) {
  ConsoleOptions o;
  o.paths = {.root = (dir / "root").string(),
             .models_dir = (dir / "models").string(),
             .model_envs_dir = (dir / "envs").string(),
             .state_dir = (dir / "root/build/launch").string(),
             .console_dir = (dir / "envs/console").string()};
  o.bind = Bind{.host = "0.0.0.0", .port = 0, .loopback = false};
  o.environment = AccessEnvironment{.auth = "off"};
  fs::create_directories(o.paths.state_dir);
  fs::create_directories(o.paths.models_dir);
  Console c(std::move(o));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  const int port = free_port();
  http.start("127.0.0.1", port);
  const Reply added = fetch(port, "POST", "/api/keys", std::string(R"({"name":"agent-runner","key":")") + kKeyA + "\"}");
  const Reply required = fetch(port, "PUT", "/api/keys/require", R"({"require":true})");
  expect(added.status == 200 && required.status == 409 && required.error_code() == "sign_in_needed" &&
             json::dump(required.body).find("XEN_CONSOLE_TOKEN") != std::string::npos,
         "routes: keys cannot be required while the console is open to the network without sign-in (" + std::to_string(required.status) + " " +
             required.error_code() + ")");
  http.stop();
}

}  // namespace

int main() {
  unsetenv("XEN_ADMIN_TOKEN");
  unsetenv("XEN_CONSOLE_TOKEN");
  unsetenv("XEN_CONSOLE_AUTH");
  const fs::path dir = scratch_dir("");
  test_rules();
  test_file_is_the_servers(dir / "file");
  test_launch_names_the_file(dir / "launch");
  test_empty_file_before_first_key(dir / "empty");
  test_hand_written_file(dir / "written");
  test_routes(dir / "routes");
  test_require_needs_sign_in(dir / "open");

  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
