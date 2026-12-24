// Changed by khr0za.
// OpenAI-compatible HTTP server over the core's Engine interface.
// One thread runs an epoll loop over the listening socket, every connection and an
// eventfd the engine signals once per step; generation requests are parsed, rendered and
// tokenized on prepare threads (Config:prepare_threads) and come back through the same eventfd. Engine events are handed over under a
// short lock and drained in the loop, so the engine thread never touches a socket
// and the server never waits on a step. Every connection that received tokens in a
// step is written once (one HTTP chunk per step), with TCP_NODELAY so a streamed
// step leaves the host as soon as it is decoded.
// Endpoints: POST /v1/completions, POST /v1/chat/completions (both with SSE streaming,
// `n` choices, logprobs/echo), GET /v1/models and /v1/models/{id}, /health, /version,
// /metrics (Prometheus, including the speculative-decoding counters), CORS preflight.
// Request surface: sampling parameters (temperature, top_p,
// top_k, min_p, seed, penalties, logit_bias, stop/stop_token_ids), max_tokens /
// max_completion_tokens, tool_choice (auto / none / required / a named function).
// Structured output (response_format json_object / json_schema, guided_json /
// guided_choice, structured_outputs json / choice) is enforced token by token
// (text/json_constraint.hpp); guided_regex / guided_grammar answer 400. `Authorization` is ignored unless an API keys
// file is set (Config::api_keys_file). A client that
// disconnects mid-generation cancels its request in the engine immediately.
// The console's endpoints (docs/engine-endpoints.md): GET /xenithium/v1/status, /config, /stats, /events (SSE, built
// on this loop from the engine's published snapshot), /requests (admin), POST /xenithium/v1/drain (admin).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/util/machine.hpp"
#include "xenithium/util/secrets.hpp"
#include "xenithium/server/http.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/fetch.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::server {

// Image input. The model side of an image content part (data: URLs only): the server decodes the image
// (util:decode_image) on a prepare thread and hands it here; the model registers it and answers with the token ids
// that name it in the prompt. The chat template prints one placeholder token (image_token) per image; the server
// replaces the k-th one with the k-th image's ids. The lease keeps the image's rows while the request lives.
class MediaHook {
 public:
  virtual ~MediaHook() = default;
  struct Tokens {
    std::shared_ptr<void> lease;
    int64_t base = 0;  // ids base.. base + count - 1
    int count = 0;
  };
  // false + err: status 400 (an image the model cannot take) or 503 (no room now: retry). host: the time the server
  // spent fetching and decoding it (the model adds its own parts for the encode's log line and stats()).
  virtual bool add_image(const util::Image &img, const util::ImageHostMs &host, Tokens &out, int &status, std::string &err) = 0;
  // A client sends its old images again with every turn. remember_image: `image` (from add_image) came from a data: URL
  // of this hash. known_image: the image of such a hash, so the server need not decode and scale it again; false = not
  // held, and the server takes the long way.
  virtual void remember_image(const util::Sha256::Digest &url_hash, const Tokens &image) { (void)url_hash, (void)image; }
  virtual bool known_image(const util::Sha256::Digest &url_hash, Tokens &out) { return (void)url_hash, (void)out, false; }
  virtual int32_t image_token() const = 0;
  // Special tokens the server puts around each image's ids because the template does not print them; empty = none.
  virtual std::pair<std::string_view, std::string_view> image_marks() const { return {}; }
  virtual int64_t max_pixels() const = 0;  // the cap a larger image is scaled down to
  // Video input. A video file's bytes -> one Tokens per temporal patch (two frames) and the text shown before
  // each ("<1.5 seconds>"); the template prints one video placeholder token (video_token) per video, which the server
  // replaces by, per frame, the timestamp's tokens, <|vision_start|>, the frame's ids, <|vision_end|>. `deadline`: the
  // end of the request's media work (Config::media_work); the hook's tools stop there.
  // false + err as add_image; a hook without video support answers 400 with its reason.
  virtual bool add_video(const std::string &bytes, std::chrono::steady_clock::time_point deadline, std::vector<Tokens> &frames,
                         std::vector<std::string> &stamps, int &status, std::string &err) {
    (void)bytes, (void)deadline, (void)frames, (void)stamps;
    status = 400;
    err = "video input is not supported by this server";
    return false;
  }
  virtual int32_t video_token() const { return -1; }
  virtual int32_t vision_start() const { return -1; }
  virtual int32_t vision_end() const { return -1; }
  // The pad token shown at a virtual id (image or video): prompt logprobs, penalties.
  virtual int32_t pad_token(int64_t id) const { (void)id; return image_token(); }
  // The image counters /metrics shows (xenithium:vision_*); nullopt = the hook keeps none (no series).
  struct Stats {
    uint64_t images = 0, hits = 0, encoded = 0, evicted = 0;  // images: every image and video frame added, hits too
    double encode_ms = 0, build_ms = 0;  // the encoder's wall time; of it, building kernels for new image sizes
    util::ImageHostMs host{};  // host time before the encoder, by part, over every image added
  };
  virtual std::optional<Stats> stats() const { return std::nullopt; }
};

// A card the model runs on, as GET /v1/models reports it (benchmarks record what they measured on).
struct Device {
  std::string name;  // the driver's name, e.g. "Intel(R) Arc(TM) Pro B65 Graphics"
  uint64_t memory_bytes = 0;  // device-local memory as the driver reports it (a 32 GB B65: 30.3 GiB)
  int memory_gb = 0;  // the nominal size, the card table's (util:nominal_vram_gb); 0 = not known
  std::string pci = {};  // PCI address "0000:01:00.0"; empty when the driver reports none
  std::string driver = {};  // the GPU driver's version, "1.17.39395+16" (rt:Loader:driver_version_text); empty = not known
};

// Where a setting's value came from (GET /xenithium/v1/config): a settings file, the environment, a flag, the default,
// or the default `auto` (the runtime picks the value).
enum class SettingSource : uint8_t { file, env, flag, default_value, auto_value };
[[nodiscard]] std::string_view setting_source_name(SettingSource s);  // "file", "env", "flag", "default", "auto"

struct SettingReport {
  std::string key;
  std::optional<std::string> value;  // nullopt: a secret
  SettingSource source = SettingSource::default_value;
  // What the server runs with: the value, nullopt for a secret and for an `auto` the runtime resolves inside the load
  std::optional<std::string> resolved;
};

// The decode floor: the bytes the lightest decode step reads on one card (one token, no drafts, an empty context) over
// the card's read bandwidth, the time no decode step can beat. Its bandwidth is the card table's figure for the card
// (util::CardSpec::floor_gbs): the engine takes no reading of its own.
enum class BandwidthSource : uint8_t { spec };
[[nodiscard]] std::string_view bandwidth_source_name(BandwidthSource s);  // "spec"
struct DecodeFloor {
  double ms = 0;
  BandwidthSource source = BandwidthSource::spec;
};
// The floor of `step_bytes` read at `bandwidth_gbs` (GB/s, 1e9 bytes); nullopt unless both are positive.
[[nodiscard]] std::optional<DecodeFloor> decode_floor_of(double step_bytes, double bandwidth_gbs, BandwidthSource source);

// Config::max_queue's auto (XEN_MAX_QUEUE=auto, the shipped default): this many waiting requests per slot, and never
// fewer than kMinQueueAuto (a one- or two-slot server still takes a benchmark's 16 streams). Enough for bursts of
// several clients' requests; a flood past it gets 429 at once instead of holding prepared prompts (their tokens,
// their media leases) in memory without end.
inline constexpr int kMaxQueueAuto = -1;
inline constexpr int kQueuedPerSlot = 8;
inline constexpr int kMinQueueAuto = 32;
// The queue limit for `max_queue` (kMaxQueueAuto, 0 = unlimited, or N) on an engine of `slots` slots.
[[nodiscard]] constexpr int queue_limit_of(int max_queue, int slots) {
  if (max_queue != kMaxQueueAuto) return max_queue;
  return slots > 0 ? std::max(kQueuedPerSlot * slots, kMinQueueAuto) : 0;
}

struct Config {
  std::string host = "0.0.0.0";  // every interface: reachable from the LAN
  int port = 8000;  // 0 = pick a free port (tests)
  int backlog = 1024;
  http::Limits limits;
  size_t max_output_buffer = 64ull * 1024 * 1024;  // per connection; a slower reader is dropped
  int idle_timeout_s = 300;  // close a connection with no traffic and no request; 0 = never
  // Connections at once; 0 = the process's descriptor limit less what the server keeps for its own files. At the cap
  // the listening socket is left unread (new clients wait in the kernel's accept queue) until one closes. One address other
  // than loopback may hold half of them (a reverse proxy on this machine relays everyone from loopback).
  int max_connections = 0;
  // How long a request's head and body may take to arrive: request_receive_s, plus a second for each
  // min_receive_bytes_per_s of it received. A client that trickles bytes gets 408 and the connection closes, so it
  // cannot hold a connection with a request that never ends. 0 = no limit.
  int request_receive_s = 30;
  size_t min_receive_bytes_per_s = 16 * 1024;
  // A streaming response silent this long (a long prefill, a queue wait) gets an SSE comment line
  // (": keep-alive") so a client with a read timeout keeps waiting; 0 = never.
  int sse_keepalive_ms = 5000;
  std::string cors_origin = "*";  // Access-Control-Allow-Origin; empty = no CORS headers
  // Requests allowed to wait for a slot (beyond the ones running); one more gets 429 with
  // Retry-After instead of queueing. 0 = unlimited; kMaxQueueAuto = kQueuedPerSlot per slot the engine reports, set
  // at listen (an engine without slots: unlimited). Needs an engine that reports its slots.
  int max_queue = 0;
  // Whether a chat request that sends neither enable_thinking nor reasoning_effort (absent or null, top level or in
  // chat_template_kwargs) thinks: the launch's default as enable_thinking. nullopt = the chat format's own default. A
  // request's own value always wins, so the default never meets an effort it conflicts with.
  std::optional<bool> thinking;
  // Structured output: the logits row length the token masks cover (0 = the tokenizer's
  // ids) and the ids that may end a constrained document.
  int64_t vocab = 0;
  std::vector<int32_t> eos_ids;
  // Threads that parse, render and tokenize generation requests, so a long prompt or a
  // first grammar compile does not stall the loop's streams. 0 = on the loop thread. Requests with image or video
  // parts run on all of them but one (at least one), so slow media work leaves a thread to text requests.
  int prepare_threads = 2;
  // Image input (nullptr = text only: image parts answer 400).
  MediaHook* media = nullptr;
  // How long one request's media work may take together: every image's decode and the video tools' runs (downloads
  // draw on their own budget, fetch.timeout_s). Each part bounds its own work, but a body may carry many parts; past
  // this the request gets 400 before its next part and the video tools stop, so one request cannot hold a media lane
  // for hours. Five minutes: the deadline one video's probe or frame decode had on its own.
  std::chrono::seconds media_work{std::chrono::minutes(5)};
  // How media URLs are loaded (data: always; http(s) fetched unless fetch.enabled is false).
  util::FetchOptions fetch;
  // The cards the model runs on, in rank order, and its tensor-parallel width (GET /v1/models; empty / 0 = not
  // reported, as with the stub engine).
  std::vector<Device> devices;
  int tensor_parallel = 0;
  // What it runs (GET /v1/models; empty = not reported): the build's `git describe`, the oneAPI compiler it was built
  // with ("2025.3.0") and the drafter ("none", "mtp", "dflash2", "dspine", "+mtp" when both draft: serve::Backend:drafter).
  std::string build, oneapi, drafter;
  // The machine it runs on (OS, kernel, CPU, host memory; util:this_machine); an empty kernel = not reported.
  util::Machine machine;
  // How it was started, only with --report-launch (it shows local paths): the command line's arguments after the
  // program and the XEN_ variables it saw, so a benchmark can show the launch and anyone can start the same. Values of
  // secrets are hidden before they get here (fill_launch below). Empty = not reported.
  std::vector<std::string> launch_args;
  std::vector<std::pair<std::string, std::string>> launch_env;
  // What the model is (GET /v1/models/{id}, /xenithium/v1/status): the checkpoint's arch id (empty = not reported) and
  // model::weights_id of its files (nullopt = not computed, as with the stub engine).
  std::string arch;
  std::optional<std::string> weights_id;
  // How it was configured (/xenithium/v1/status and /config): every setting as read (secrets without their value), the
  // settings file the start read (--settings; empty = none), the preset it came from (XEN_PRESET_NAME; empty = none)
  // and the settings whose value changes the output bits.
  std::vector<SettingReport> settings;
  std::string settings_file;
  std::string preset;
  std::vector<std::string> inexact_settings;
  // Who is an admin (the requests log, drain, naming a client): a request with `Authorization: Bearer TOKEN`, or a
  // program of this machine (a loopback peer whose request no proxy relayed, no web page sent and whose Host is no
  // DNS name: local_caller.hpp) while loopback_admin holds. admin_token empty = loopback callers only. The API keys
  // file (XEN_API_KEYS_FILE; empty = no keys: every request is served as before).
  std::string admin_token;
  bool loopback_admin = true;  // XEN_LOOPBACK_ADMIN: false = only the admin token makes an admin (a proxy on this machine)
  std::string api_keys_file;
  // What the start planned (/xenithium/v1/config): the memory plan by card (memory::by_card_json of the plan computed
  // before the load, as --plan prints it); null = none (the stub engine, a runtime without a plan).
  json::Value plan;
  // The decode floor (/xenithium/v1/stats, the events' ticks, /metrics); nullopt = not known.
  std::optional<DecodeFloor> decode_floor;
};

// What --report-launch hides: util/secrets.hpp (shared with blueshift-bench, which hides the same in a run's notes).
using util::hide_url_credentials;
using util::secret_name;
using util::secret_value;

// How the server was started, as GET /v1/models shows it with --report-launch: `args` (the arguments after the program)
// with the value of a secret-named flag (--x-token V, --x-token=V) or a secret-looking value hidden, every URL's
// password hidden; `env` ("NAME=VALUE", the XEN_ ones kept, sorted) the same way.
void fill_launch(Config &cfg, const std::vector<std::string> &args, const std::vector<std::string> &env);

class Server {
 public:
  // chat: the model's chat format; nullptr = /v1/chat/completions answers 400.
  Server(Config cfg, core::Engine& engine, const text::Tokenizer& tok, const text::ChatFormat* chat);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  bool listen(std::string& err);
  int port() const;
  core::EventSink* sink();  // pass to Engine:start
  void run();  // serves until stop
  void stop();  // any thread; async-signal-safe
  size_t live_generations() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium:server
