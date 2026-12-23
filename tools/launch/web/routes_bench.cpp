// Changed by khr0za.
// Xenithium · the benchmarks module: the runs this console keeps, benchmark presets and
// their estimate, what a preset may choose from (the corpora, the bench's scenarios with their parameters, its suites),
// a run started against the server (relaunched for a settings preset, put back afterwards) with its
// progress as `bench` events and cancel, import and export of results.json (xenithium.bench/1), the run's HTML report
// (against another run), and GET /api/bands: the usual step-time band per stream count from the newest run.
#include <charconv>
#include <memory>

#include "bench_job.hpp"
#include "bench_presets.hpp"
#include "bench_record.hpp"
#include "bench_runs.hpp"
#include "bench_steps.hpp"
#include "console.hpp"
#include "html_report.hpp"
#include "job_runner.hpp"
#include "job_server.hpp"
#include "json_out.hpp"
#include "modules.hpp"
#include "sse.hpp"

namespace xenithium::launch::web {

namespace {

// The module's state, shared by its routes: when the router goes (the console's end), a running job is asked to stop
// and waited for.
struct BenchModule {
  explicit BenchModule(Console &console)
      : c(console),
        runs(join_path(console.paths.console_dir, "bench/runs")),
        presets(join_path(console.paths.console_dir, "bench/presets")),
        jobs(console.events, console.log, "bench", "run_id") {}
  Console &c;
  BenchRunStore runs;
  BenchPresetStore presets;
  JobRunner jobs;
};

int64_t run_id_of(const Call &call) {
  const std::string text = call.param("id");
  int64_t id = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), id);
  if (ec != std::errc() || end != text.data() + text.size() || id < 1) throw ApiError(status::kNotFound, "not_found", "There is no run " + text + ".");
  return id;
}

std::string required_string(const json::Value &body, std::string_view key, std::string_view what) {
  std::optional<std::string> v = string_at(body, key);
  if (!v || v->empty()) throw ApiError(status::kBadRequest, "invalid", "Name " + std::string(what) + ": {\"" + std::string(key) + "\": \"...\"}.");
  return *v;
}

ModelInfo model_of(const Console &c, const std::string &model_id) {
  std::optional<ModelInfo> m = c.models.find(model_id);
  if (!m) throw ApiError(status::kNotFound, "not_found", model_id + " is not in " + tilde(c.models.dir()) + ". Pick a model from the list.");
  return *m;
}

BenchSpec spec_of_body(const json::Value &body) {
  const json::Value *spec = body.get_object("spec");
  if (!spec)
    throw ApiError(status::kBadRequest, "invalid",
                   "The body needs a spec: {corpus_id, streams, prompt_tokens, output_tokens, depths_tokens, repeats}, or {corpus_id, steps} for chosen scenarios.");
  return spec_from_json(*spec);
}

// The model a request names, when it is one of this console's: its speed and its context limit go into the answer.
std::optional<ModelInfo> named_model(const Console &c, const std::optional<std::string> &model_id) {
  return model_id ? c.models.find(*model_id) : std::nullopt;
}

// A preset or spec's answer beside its estimate: `cannot_run` says why it cannot run on the named model (null when it
// can, or when no model is named), and `peak_streams` how many requests it has in flight at once at most.
json::Value with_limits(json::Value out, const BenchSpec &spec, const std::optional<ModelInfo> &model) {
  const std::optional<std::string> why = model ? spec_refusal(spec, max_context_of(*model)) : std::nullopt;
  out.set("cannot_run", jstr_or_null(why));
  out.set("peak_streams", jint(peak_streams(spec)));
  return out;
}

json::Value presets_body(const BenchModule &m, const std::optional<std::string> &model_id) {
  const ModelSpeed speed = model_id ? m.runs.speed_of(*model_id) : assumed_speed();
  const std::optional<ModelInfo> model = named_model(m.c, model_id);
  json::Value list = jarr();
  for (const BenchPreset &p : m.presets.all()) list.push(with_limits(p.to_json(estimate_of(p.spec, speed)), p.spec, model));
  return jobj({{"presets", list}});
}

json::Value options_body() {
  json::Value corpora = jarr();
  for (const CorpusOption &c : bench_corpora()) corpora.push(jobj({{"id", jstr(c.id)}, {"name", jstr(c.name)}, {"hash", jstr(c.hash)}}));
  return jobj({{"corpora", corpora}, {"scenarios", scenarios_json()}, {"suites", suites_json()}});
}

std::string html_escaped(std::string_view text) {
  std::string out;
  for (const char ch : text) {
    switch (ch) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      default: out += ch;
    }
  }
  return out;
}

bench::Run measured_or_404(const BenchModule &m, int64_t id) {
  const std::optional<json::Value> record = m.runs.record(id);
  if (!record) throw ApiError(status::kNotFound, "not_found", "Run " + std::to_string(id) + " no longer exists.");
  std::optional<bench::Run> run = measured_run(*record);
  if (!run)
    throw ApiError(status::kNotFound, "not_found", "Run " + std::to_string(id) + " was imported without its measurements, so it has no report. Its numbers are in the list.");
  return *run;
}

// The run's page of the bench library, with the comparison against another run (`blueshift-bench compare`) in a
// section of its own.
std::string report_html(const BenchModule &m, int64_t id, std::optional<int64_t> against) {
  const bench::Run run = measured_or_404(m, id);
  std::string page = bench::render_html(run);
  if (!against) return page;
  const bench::Run base = measured_or_404(m, *against);
  const std::string section = "<section id=\"against\"><h2>Run " + std::to_string(id) + " against run " + std::to_string(*against) + "</h2><pre>" +
                              html_escaped(bench::render_compare(base, run)) + "</pre></section>";
  const size_t main_end = page.rfind("</main>");
  page.insert(main_end == std::string::npos ? page.size() : main_end, section);
  return page;
}

std::optional<int64_t> against_of(const Call &call) {
  const std::optional<std::string> text = call.query("against");
  if (!text || text->empty()) return std::nullopt;
  int64_t id = 0;
  const auto [end, ec] = std::from_chars(text->data(), text->data() + text->size(), id);
  if (ec != std::errc() || end != text->data() + text->size()) throw ApiError(status::kBadRequest, "invalid", "against takes a run id, got \"" + *text + "\".");
  return id;
}

std::optional<PresetSettings> preset_of_body(const Console &c, const json::Value &body, const std::string &model_id) {
  const std::optional<std::string> id = string_at(body, "preset_id");
  if (!id || id->empty()) return std::nullopt;
  std::optional<PresetSettings> p = c.preset_settings(model_id, *id);
  if (!p) throw ApiError(status::kNotFound, "not_found", "The settings preset " + *id + " is not known here. Pick one from Presets, or run with the current settings.");
  return p;
}

// POST /api/bench/runs: every check before the server is reserved, then the job.
void start_run(const std::shared_ptr<BenchModule> &m, Call &call) {
  const json::Value body = call.body();
  const std::string model_id = required_string(body, "model_id", "the model to benchmark");
  const ModelInfo model = model_of(m->c, model_id);
  std::optional<BenchPreset> bench = m->presets.find(required_string(body, "bench_preset_id", "the benchmark preset"));
  if (!bench) throw ApiError(status::kNotFound, "not_found", "This benchmark preset no longer exists.");
  if (const std::optional<std::string> refused = spec_refusal(bench->spec, max_context_of(model)))
    throw ApiError(status::kBadRequest, "invalid", "Benchmark preset " + bench->name + " cannot run on " + model_id + ": " + *refused);
  std::optional<PresetSettings> preset = preset_of_body(m->c, body, model_id);
  ServerControl::Lease lease = reserve_for_job(m->c.server, "benchmark");
  const BenchRunRequest request{.run_id = m->runs.reserve_id(), .model_id = model_id, .preset = std::move(preset), .bench = std::move(*bench)};
  // The job holds the module by pointer: the module's JobRunner joins the job before the module goes, and a shared_ptr
  // held by the job thread would end the module on that very thread.
  m->jobs.start(jint(request.run_id), std::move(lease), [self = m.get(), request](Job &job, const ServerControl::Lease &held) {
    try {
      run_benchmark(self->c, self->runs, request, job, held);
    } catch (...) {
      self->runs.release_id(request.run_id);
      throw;
    }
  });
  reply_json(call.res, status::kAccepted, jobj({{"run_id", jint(request.run_id)}}));
}

void add_run_routes(Router &router, const std::shared_ptr<BenchModule> &m) {
  router.add("GET", "/api/bench/runs", [m](Call &call) {
    json::Value list = jarr();
    for (json::Value &r : m->runs.summaries(call.query("model_id"))) list.push(std::move(r));
    reply_json(call.res, status::kOk, jobj({{"runs", list}}));
  });
  router.add("POST", "/api/bench/runs", [m](Call &call) { start_run(m, call); });
  router.add("POST", "/api/bench/runs/{id}/cancel", [m](Call &call) {
    const int64_t id = run_id_of(call);
    if (!m->jobs.cancel(jint(id))) throw ApiError(status::kNotFound, "not_found", "Run " + std::to_string(id) + " is not running.");
    m->c.log.add(LogLevel::info, LogSource::bench, "benchmark run " + std::to_string(id) + ": cancel asked; it stops after the step it is in");
    reply_json(call.res, status::kAccepted, json::Value::object());
  });
  router.add("POST", "/api/bench/import", [m](Call &call) {
    const json::Value body = call.body();
    const std::string file_name = string_at(body, "file_name").value_or("");
    const json::Value *content = body.get("content");
    const json::Value run = m->runs.import(content ? *content : json::Value(), file_name);
    m->c.activity.note(ActivityLevel::info,
                       "Imported benchmark " + (file_name.empty() ? std::string("file") : file_name) + " as run " + std::to_string(int_at(run, "id").value_or(0)));
    reply_json(call.res, status::kCreated, run);
  });
  router.add("GET", "/api/bench/runs/{id}/export.json", [m](Call &call) {
    const int64_t id = run_id_of(call);
    const std::optional<json::Value> record = m->runs.record(id);
    if (!record) throw ApiError(status::kNotFound, "not_found", "Run " + std::to_string(id) + " no longer exists.");
    call.res.send(status::kOk, "application/json", json::dump(*record, json::Style::python),
                  {{"Content-Disposition", "attachment; filename=\"run-" + std::to_string(id) + ".bench.json\""}, {"Cache-Control", "no-store"}});
  });
  router.add("GET", "/api/bench/runs/{id}/report.html", [m](Call &call) {
    const int64_t id = run_id_of(call);
    const std::string page = report_html(*m, id, against_of(call));
    call.res.send(status::kOk, "text/html; charset=utf-8", page,
                  {{"Content-Disposition", "attachment; filename=\"run-" + std::to_string(id) + ".html\""}, {"Cache-Control", "no-store"}});
  });
}

void add_preset_routes(Router &router, const std::shared_ptr<BenchModule> &m) {
  router.add("GET", "/api/bench/options", [](Call &call) { reply_json(call.res, status::kOk, options_body()); });
  router.add("GET", "/api/bench/presets", [m](Call &call) { reply_json(call.res, status::kOk, presets_body(*m, call.query("model_id"))); });
  router.add("POST", "/api/bench/presets", [m](Call &call) {
    const json::Value body = call.body();
    const BenchPreset p = m->presets.create(string_at(body, "name").value_or(""), spec_of_body(body));
    reply_json(call.res, status::kCreated, p.to_json(estimate_of(p.spec, assumed_speed())));
  });
  router.add("PUT", "/api/bench/presets/{id}", [m](Call &call) {
    const json::Value body = call.body();
    const BenchPreset p = m->presets.update(call.param("id"), string_at(body, "name").value_or(""), spec_of_body(body));
    reply_json(call.res, status::kOk, p.to_json(estimate_of(p.spec, assumed_speed())));
  });
  router.add("DELETE", "/api/bench/presets/{id}", [m](Call &call) {
    m->presets.remove(call.param("id"));
    reply_no_content(call.res);
  });
  // {minutes, unestimated, steps, cannot_run, peak_streams}: the editor's live answer while a spec is typed (steps: the phases it
  // runs, which also turn a simple spec into the scenario form).
  router.add("POST", "/api/bench/estimate", [m](Call &call) {
    const json::Value body = call.body();
    const BenchSpec spec = spec_of_body(body);
    const std::optional<std::string> model_id = string_at(body, "model_id");
    json::Value out = estimate_json(estimate_of(spec, model_id ? m->runs.speed_of(*model_id) : assumed_speed()));
    out.set("steps", phases_json(spec));
    reply_json(call.res, status::kOk, with_limits(std::move(out), spec, named_model(m->c, model_id)));
  });
}

}  // namespace

void add_bench_routes(Router &router, Console &c) {
  const auto m = std::make_shared<BenchModule>(c);
  c.on_stream_open([m](Subscriber &s) {
    if (const std::optional<json::Value> now = m->jobs.current()) s.push(sse_frame("bench", json::dump(*now)));
  });
  add_run_routes(router, m);
  add_preset_routes(router, m);
  // Without a model, no bands: the contract's answer without a benchmark.
  router.add("GET", "/api/bands", [m](Call &call) {
    const std::optional<std::string> model_id = call.query("model_id");
    reply_json(call.res, status::kOk,
               model_id && !model_id->empty() ? m->runs.bands(*model_id) : jobj({{"model_id", jnull()}, {"run_id", jnull()}, {"bands", jarr()}}));
  });
}

}  // namespace xenithium::launch::web
