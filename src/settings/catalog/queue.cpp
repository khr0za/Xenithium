// Changed by khr0za.
// Xenithium · the catalog's "Queue & connections" settings: the queue and the connections.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kMaxQueueNames[] = {{"0", "unlimited"}};
constexpr std::string_view kMaxQueueWords[] = {"auto"};
constexpr Choice kQueuePolicyChoices[] = {{"fifo", "fifo (arrival order)"}, {"sjf", "sjf (smallest max_tokens)"}};
constexpr Choice kQueueTimeoutNames[] = {{"0", "forever"}};
constexpr Choice kIdleTimeoutNames[] = {{"0", "never"}};
constexpr Choice kSseKeepaliveNames[] = {{"0", "off"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_MAX_QUEUE", .flag = "--max-queue", .label = "Max queued requests", .group = Group::queue, .kind = Kind::integer,
     .bounds = {.lo = 0, .words = kMaxQueueWords}, .names = kMaxQueueNames, .bind = bind_auto<&serve::Options::max_queue, -1>(), .value_hint = "auto|N",
     .stub_reads = true,
     .brief = "How many requests may wait for a free slot. One more gets HTTP 429 (busy) with Retry-After.\n"
         "\n"
         "`auto`  8 per slot, at least 32 (`XEN_SLOTS` 16: 128 may wait)\n"
         "`0`  no limit: a flood of requests waits, prepared, in host memory"},
    {.key = "XEN_QUEUE_POLICY", .flag = "--queue-policy", .label = "Queue policy", .group = Group::queue, .kind = Kind::choice,
     .bounds = {.choices = kQueuePolicyChoices}, .bind = bind<&serve::Options::queue_policy>(), .value_hint = "fifo|sjf", .stub_reads = true,
     .brief = "Which waiting request gets the next free slot.\n"
         "\n"
         "`fifo`  first come, first served\n"
         "`sjf`  the one asking for the fewest tokens first, so short jobs finish sooner"},
    {.key = "XEN_QUEUE_AGING", .flag = "--queue-aging", .label = "SJF aging", .group = Group::queue, .kind = Kind::real, .bounds = {.lo = 0},
     .bind = bind<&serve::Options::queue_aging_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "With `sjf`: after this many seconds of waiting, the oldest request goes first anyway, so long jobs are never starved."},
    {.key = "XEN_QUEUE_TIMEOUT", .flag = "--queue-timeout", .label = "Queue timeout", .group = Group::queue, .kind = Kind::real, .bounds = {.lo = 0},
     .names = kQueueTimeoutNames, .bind = bind<&serve::Options::queue_timeout_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "Seconds a request may wait for a slot before it is turned away with HTTP 503.\n"
         "\n"
         "`0`  wait forever"},
    {.key = "XEN_IDLE_TIMEOUT", .flag = "--idle-timeout", .label = "Idle keep-alive", .group = Group::queue, .kind = Kind::integer, .bounds = {.lo = 0},
     .names = kIdleTimeoutNames, .bind = bind<&serve::Options::idle_timeout_s>(), .unit = "s", .value_hint = "S", .stub_reads = true,
     .brief = "Seconds before an idle keep-alive connection is closed.\n"
         "\n"
         "`0`  never\n"
         "\n"
         "Note: a request itself must arrive within 30 s plus a second per 16 KiB of it (HTTP 408 otherwise); its body may be "
         "256 MiB, 16 MiB on a server without image or video input (HTTP 413). The server keeps "
         "as many connections as its descriptor limit allows less 64, one address other than this machine at most half of them."},
    {.key = "XEN_SSE_KEEPALIVE_MS", .flag = "--sse-keepalive-ms", .label = "SSE keep-alive", .group = Group::queue, .kind = Kind::integer, .bounds = {.lo = 0},
     .names = kSseKeepaliveNames, .bind = bind<&serve::Options::sse_keepalive_ms>(), .unit = "ms", .value_hint = "MS", .stub_reads = true,
     .brief = "Milliseconds a streaming response (chat, completions, responses) may stay silent before the server sends an SSE "
         "comment line, `: keep-alive`. A long prompt takes tens of seconds to read before the first token; a client with a "
         "read timeout would cancel and resend without it. Clients ignore comment lines; the answer is unchanged.\n"
         "\n"
         "`0`  off\n"
         "\n"
         "Note: only streaming requests get it, and only between whole events."},
    {.key = "XEN_CORS_ORIGIN", .flag = "--cors-origin", .label = "CORS origin", .group = Group::queue, .kind = Kind::text, .bounds = {.empty_ok = true},
     .bind = bind<&serve::Options::cors_origin>(), .value_hint = "O",
     .brief = "The `Access-Control-Allow-Origin` the API answers with, for web pages on other origins that call it.\n"
         "\n"
         "`*`  any origin\n"
         "\n"
         "Note: a browser front end on another host or port needs it; API clients do not read it.\n"
         "Note: with `*`, any web page open in a browser that reaches the server can call `/v1/...` and read the answers "
         "while API keys are off (as any program on the network can); admin rights never follow a page's request. Set "
         "your front end's origin, or empty, to keep pages of other sites out."},
    {.key = "XEN_ADMIN_TOKEN", .flag = "--admin-token", .label = "Admin token", .group = Group::queue, .kind = Kind::text, .bounds = {.empty_ok = true},
     .bind = bind<&serve::Options::admin_token>(), .value_hint = "TOKEN", .stub_reads = true,
     .brief = "The bearer token of the server's admin endpoints: the finished-requests log and drain. A request that sends "
         "`Authorization: Bearer TOKEN` is an admin from any address; it may also name its client (`X-Xenithium-Client`), "
         "and it counts as an API key when keys are required.\n"
         "\n"
         "`empty`  only programs on this machine (loopback) are admins\n"
         "\n"
         "Note: a secret: the launch report (`--report-launch`) and the config endpoint hide it; the launcher passes it in "
         "the environment, not on the command line.\n"
         "Note: 16 to 256 characters, 6 or more different ones, no spaces (the console's token rule); a weaker one is "
         "refused.\n"
         "Note: behind a reverse proxy, set it together with `XEN_LOOPBACK_ADMIN=0`."},
    {.key = "XEN_LOOPBACK_ADMIN", .flag = "--loopback-admin", .label = "Loopback admins", .group = Group::queue, .kind = Kind::toggle,
     .bind = bind<&serve::Options::loopback_admin>(), .value_hint = "0|1", .stub_reads = true,
     .brief = "Whether a program on this machine is an admin without the admin token. A request on a loopback connection "
         "counts only when nothing in it says it was relayed: it is refused when it carries a proxy's forwarding header "
         "(`Forwarded`, `X-Forwarded-For`, `X-Real-IP`, `Via`), a web page's `Origin`, or a `Host` that is a DNS name "
         "other than localhost.\n"
         "\n"
         "`1`  programs on this machine are admins\n"
         "`0`  only `XEN_ADMIN_TOKEN` makes an admin\n"
         "\n"
         "Note: set `0` behind a reverse proxy on this machine: every client it lets in arrives over loopback, and a proxy "
         "that adds no forwarding header (a bare nginx `proxy_pass`) looks like a local program. The console sends the "
         "token, so it keeps working."},
    {.key = "XEN_API_KEYS_FILE", .flag = "--api-keys-file", .label = "API keys file", .group = Group::queue, .kind = Kind::path, .bounds = {.empty_ok = true},
     .bind = bind<&serve::Options::api_keys_file>(), .value_hint = "FILE", .stub_reads = true, .path = PathRole::file,
     .brief = "The API keys the OpenAI endpoints accept (format `xenithium.keys/1`, the console's keys.json: each key's "
         "name, the SHA-256 of the key and whether it is on). The server re-reads it when it changes, at most once a second, "
         "and never writes it. A request's key names its client in the requests log.\n"
         "\n"
         "`empty`  no keys: every request is served, `Authorization` is ignored\n"
         "\n"
         "Note: with `\"require\": true` in the file, a request without a key that is on gets HTTP 401."},
    {.key = "XEN_PRESET_NAME", .flag = "--preset-name", .label = "Preset name", .group = Group::queue, .kind = Kind::text, .bounds = {.empty_ok = true},
     .bind = bind<&serve::Options::preset_name>(), .value_hint = "NAME", .stub_reads = true, .hidden = true,
     .brief = "The name of the preset the server was started from, shown by its status endpoint. The launcher sets it; "
         "it changes nothing else.\n"
         "\n"
         "`empty`  none"},
};

}  // namespace

std::span<const Setting> queue() { return kEntries; }

}  // namespace xenithium::settings::entries
