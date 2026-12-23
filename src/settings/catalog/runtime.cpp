// Changed by khr0za.
// Xenithium · the catalog's "Runtime" settings: the server process.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kLogIntervalNames[] = {{"0", "off"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_SAMPLE_THREADS", .flag = "--sample-threads", .label = "Sampler threads", .group = Group::runtime, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 256}, .bind = bind<&serve::Options::sample_threads>(), .unit = "threads", .value_hint = "N",
     .brief = "CPU threads that pick the next tokens (temperature, penalties, JSON output rules) for the streams of a step.\n"
         "\n"
         "`1`  one stream at a time"},
    {.key = "XEN_WARMUP", .flag = "--warmup", .label = "Warm-up", .group = Group::runtime, .kind = Kind::toggle, .bind = bind<&serve::Options::warmup>(),
     .value_hint = "0|1", .moves_memory = true,
     .brief = "Runs a few scratch requests after loading, before accepting traffic, so the first real request is not slower.\n"
         "\n"
         "Gives: + time to first token of the first real request.\n"
         "Takes: - the server is ready a moment later. Leaves no trace in the stats.\n"
         "KV context (qwen35 / llama / flint): without it the auto pool keeps 1.5 GiB more per card free for the kernels' first use, so it holds "
         "fewer tokens."},
    {.key = "XEN_LOG_INTERVAL", .flag = "--log-interval", .label = "Status log interval", .group = Group::runtime, .kind = Kind::real,
     .bounds = {.lo = 0}, .names = kLogIntervalNames, .bind = bind<&serve::Options::log_interval_s>(), .unit = "s", .value_hint = "S",
     .brief = "Seconds between the server's status lines in the log while it is busy: step time, prefill speed, KV pool, prefix cache, host RAM.\n"
         "\n"
         "`0`  off\n"
         "\n"
         "Note: the host-RAM warning and the crash report are written either way."},
    {.key = "XEN_STUB", .flag = "--stub", .label = "Stub engine (no GPU)", .group = Group::runtime, .kind = Kind::toggle,
     .bind = bind<&serve::Options::stub>(), .presence_flag = true, .stub_reads = true,
     .brief = "A fake engine without GPU behind the real server, for testing clients and the API.\n"
         "\n"
         "Note: model settings do not apply."},
    {.key = "XEN_THREADS", .flag = "--threads", .label = "Load threads", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 1, .hi = 256},
     .bind = bind<&serve::Options::threads>(), .value_hint = "N",
     .brief = "The threads that read and convert the checkpoint while the model loads.\n"
         "\n"
         "Gives: + load speed, up to the drive's speed."},
    {.key = "XEN_RT_SPIN_US", .label = "Replay spin time", .group = Group::runtime, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 100000, .empty_ok = true}, .unit = "us", .delivery = Delivery::environment,
     .brief = "How long DeepSeek-V4.1 graph workers spin before sleeping, in microseconds (default 50). "
              "Zero disables spinning. Longer waits reduce wake latency and use more CPU time."},
    {.key = "", .flag = "--stub-step-ms", .label = "Stub step time", .group = Group::runtime, .kind = Kind::real, .bounds = {.lo = 0},
     .bind = bind<&serve::Options::stub_step_ms>(), .unit = "ms", .value_hint = "MS", .hidden = true,
     .brief = "The stub engine's time per decode step (with `XEN_STUB` 1): how long each scripted step takes."},
    {.key = "", .flag = "--stub-tokens-per-step", .label = "Stub tokens per step", .group = Group::runtime, .kind = Kind::integer, .bounds = {.lo = 1},
     .bind = bind<&serve::Options::stub_tokens_per_step>(), .value_hint = "N", .hidden = true,
     .brief = "The tokens the stub engine emits per decode step (with `XEN_STUB` 1)."},
};

}  // namespace

std::span<const Setting> runtime() { return kEntries; }

}  // namespace xenithium::settings::entries
