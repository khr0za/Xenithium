// Changed by khr0za.
// Xenithium · gate for docker/healthcheck.sh: compose's healthcheck asks /health at the address the
// server was given, read from the settings file through start-server.sh's dry run, not from a
// compose-time variable. Host only: a stub `curl` records the URL it was asked for, and the
// scripts run from a copy of scripts/ and docker/ beside a link to the built server (its dry run
// opens no device), so nothing is started or contacted.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "proc.hpp"

using namespace xenithium::launch;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

bool has(const std::string &hay, const std::string &needle) { return hay.find(needle) != std::string::npos; }

// The stub curl prints the URL it was given (its last argument) and fails when CURL_STUB=fail, as
// curl -f does on an error status.
const char *kStubCurl = R"STUB(#!/usr/bin/env bash
echo "CURL ${*: -1}"
[[ ${CURL_STUB:-} == fail ]] && exit 22
exit 0
)STUB";

struct Run {
  int status = -1;
  std::string out;  // stdout and stderr together
};

// One healthcheck. `settings` empty = no settings file (start-server.sh's defaults). The caller's
// own XEN_HOST / XEN_PORT are dropped, so only the settings file decides.
Run check(const fs::path &root, const fs::path &stubs, const std::string &settings, const std::string &curl = "") {
  const std::string host_path = std::getenv("PATH") ? std::getenv("PATH") : "/usr/bin:/bin";
  std::vector<std::pair<std::string, std::string>> env = {{"PATH", stubs.string() + ":" + host_path},
                                                          {"CURL_STUB", curl}};
  std::vector<std::string> argv = {"env", "-u", "XEN_HOST", "-u", "XEN_PORT", "-u", "SERVE_ENV"};
  if (!settings.empty()) {
    const fs::path f = root.parent_path() / "settings.env";
    std::ofstream(f) << settings;
    argv.push_back("SERVE_ENV=" + f.string());
  }
  argv.insert(argv.end(), {"bash", "docker/healthcheck.sh"});
  const RunResult r = run_capture(argv, env, root.string(), 20000);
  return {r.status, r.out + r.err};
}

}  // namespace

int main() {
  std::string tmpl = "/tmp/xenithium-health-XXXXXX";
  if (!mkdtemp(&tmpl[0])) {
    expect(false, "mkdtemp");
    return 1;
  }
  const fs::path t = tmpl, root = t / "repo", stubs = t / "stubs";
  std::error_code ec;
  fs::create_directories(root / "docker", ec);
  fs::create_directories(stubs, ec);
  fs::copy(fs::path(XEN_SOURCE_DIR) / "scripts", root / "scripts", fs::copy_options::recursive, ec);
  fs::copy_file(fs::path(XEN_SOURCE_DIR) / "docker" / "healthcheck.sh", root / "docker" / "healthcheck.sh", ec);
  fs::create_directories(root / "build", ec);
  fs::create_symlink(XEN_SERVER_BINARY, root / "build" / "blueshift-server", ec);
  std::ofstream(stubs / "curl") << kStubCurl;
  chmod((stubs / "curl").c_str(), 0755);
  if (ec) {
    expect(false, "sandbox ready: " + ec.message());
    std::printf("FAIL: 1 failure(s)\n");
    return 1;
  }

  Run r = check(root, stubs, "XEN_PORT=8137\n");
  expect(r.status == 0 && has(r.out, "CURL http://127.0.0.1:8137/health"),
         "health: a port set only in the settings file is the one asked (got: " + r.out + ")");
  r = check(root, stubs, "");
  expect(r.status == 0 && has(r.out, "CURL http://127.0.0.1:8000/health"),
         "health: without a settings file the server's default port 8000 (got: " + r.out + ")");
  r = check(root, stubs, "XEN_HOST=192.0.2.5\nXEN_PORT=8137\n");
  expect(r.status == 0 && has(r.out, "CURL http://192.0.2.5:8137/health"),
         "health: a server bound to one address is asked there, not on loopback (got: " + r.out + ")");
  r = check(root, stubs, "XEN_HOST=::\nXEN_PORT=8137\n");
  expect(r.status == 0 && has(r.out, "CURL http://127.0.0.1:8137/health"),
         "health: a wildcard bind is asked on loopback (got: " + r.out + ")");
  r = check(root, stubs, "XEN_PORT=8137\n", "fail");
  expect(r.status != 0, "health: a failed /health makes the check fail");

  fs::remove_all(t, ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
