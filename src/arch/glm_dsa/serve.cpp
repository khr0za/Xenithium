// Xenithium · GLM-5.3 (arch glm_dsa) serving backend: TP2, TP4, or TP8, 1..16 slots.
#include "xenithium/arch/glm_dsa/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/glm_dsa/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::glm_dsa {

namespace {

constexpr double kGiB = 1073741824.0;
constexpr int kDefaultPrefillChunk = 512;
static_assert(kServeMaxSlots == kMaxSlots, "serve.hpp slot limit matches model");

double checked_env_number(const char *name, double def, double lo, double hi, const char *what) {
  const std::optional<std::string_view> text = util::env_text(name);
  if (!text || text->empty()) return def;
  const char *v = text->data();
  char *end = nullptr;
  const double x = std::strtod(v, &end);
  if (end == v || *end != '\0' || !(x >= lo && x <= hi))
    throw serve::OptionError(option_rule(), std::string(name) + "=" + v + ": " + what);
  return x;
}

ModelOptions model_options(const serve::Options &o) {
  const ServeSettings s = check_options(o);
  ModelOptions mo;
  mo.context = o.context;
  mo.slots = s.slots;
  mo.step_rows_cap = s.step_rows;
  mo.hot_bytes_per_card = -1;
  if (o.reserve_gib != serve::Options{}.reserve_gib) mo.reserve_gib = o.reserve_gib;
  if (const double gib = checked_env_number("XEN_HOT_GIB", -1, 0, 1e6, "GiB per card"); gib >= 0)
    mo.hot_bytes_per_card = static_cast<int64_t>(gib * kGiB);
  mo.rank_file = o.hot_rank;
  mo.moe_cpu.mode = s.moe_cpu;
  mo.moe_cpu.threads = o.moe_cpu_threads;
  mo.moe_cpu.timeout_ms = o.moe_cpu_timeout_ms;
  mo.threads = o.threads;
  const std::optional<std::string_view> limit_env = util::env_text("XEN_EXCHANGE_LIMIT");
  const int limit = exchange_limit(o.expert_exchange, limit_env ? limit_env->data() : nullptr);
  mo.exchange.on = limit >= 0;
  mo.exchange.limit = std::max(0, limit);
  mo.exchange.cache_gib = checked_env_number("XEN_EXCHANGE_CACHE_GIB", mo.exchange.cache_gib, 0, 1e6, "GiB, 0 = no limit");
  return mo;
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o) {
    (void)cfg;
    const ModelOptions mo = model_options(o_);
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o_.tp, o_.card, "glm_dsa", false, true, true);  // TP2, TP4, or TP8
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    Model &m = *model_;
    const auto &ls = m.load_stats();
    std::string dense_gib, hot_gib;
    for (int c = 0; c < m.cards(); ++c) {
      char b[48];
      std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", static_cast<double>(ls.dense_bytes[static_cast<size_t>(c)]) / kGiB);
      dense_gib += b;
      std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", static_cast<double>(ls.hot_bytes[static_cast<size_t>(c)]) / kGiB);
      hot_gib += b;
    }
    std::fprintf(stderr,
                 "server: glm_dsa loaded in %.1f s (TP%d; dense %.1f s, experts %.1f s); %d slot(s) x %lld tokens; "
                 "dense %s GiB; hot experts %lld (%s GiB), cold %lld (%.2f GiB); free before experts %.2f GiB, --reserve %.2f GiB\n",
                 ls.total_s, m.cards(), ls.dense_s, ls.experts_s, m.slots(), static_cast<long long>(m.capacity()),
                 dense_gib.c_str(), static_cast<long long>(ls.hot_experts), hot_gib.c_str(),
                 static_cast<long long>(ls.cold_experts), static_cast<double>(ls.cold_bytes) / kGiB,
                 ls.free_after_dense_gib, mo.reserve_gib);
    std::fprintf(stderr, "server: glm_dsa MoE CPU path %s; expert exchange %s\n", ls.moe_cpu.c_str(), ls.exchange.c_str());
    const int chunk = o_.prefill_chunk > 0 ? o_.prefill_chunk : kDefaultPrefillChunk;
    auto a = std::make_unique<StepAdapter<Model>>(m, chunk);
    a->on_begin([this] { request_begin(); });
    adapter_ = std::move(a);
    const char *ww = util::env_value("XEN_WAIT_WARM_S");
    const int wait_s = o_.wait_warm_s > 0 ? o_.wait_warm_s : ww != nullptr ? std::atoi(ww) : 0;
    if (wait_s > 0) m.wait_warm(wait_s);
  }

  void drain() override {
    if (model_) model_->drain();
  }

  ~Backend() override {
    if (!model_) return;
    request_end();
    std::fprintf(stderr, "server: all requests: glm_dsa: %s\n", Model::hit_line(model_->hit_stats()).c_str());
    try {
      const auto cs = model_->moe_cpu_stats();
      std::fprintf(stderr,
                   "server: glm_dsa exit: wire errors %u; MoE CPU pool %llu requests, %llu experts, %llu timeouts\n",
                   model_->wire_errors(), static_cast<unsigned long long>(cs.requests),
                   static_cast<unsigned long long>(cs.experts), static_cast<unsigned long long>(cs.timeouts));
    } catch (...) {
      std::fprintf(stderr, "server: glm_dsa exit: wire/pool read failed\n");
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override { return "none"; }
  int64_t vocab() const override { return model_->config().vocab; }
  double prefill_part_ms() const override { return 0; }
  std::vector<int32_t> stop_ids() const override {
    const auto &c = model_->config();
    std::vector<int32_t> ids;
    for (const int64_t id : {c.eos, c.eot, c.eom})
      if (id >= 0 && id < c.vocab) ids.push_back(static_cast<int32_t>(id));
    return ids;
  }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    Model &m = *model_;
    const auto para = tok.encode("The river runs past the old mill, where the miller kept a ledger of every sack of grain. ");
    std::vector<int32_t> text;
    while (!para.empty() && static_cast<int>(text.size()) < m.step_rows_cap())
      text.insert(text.end(), para.begin(), para.end());
    text.resize(static_cast<size_t>(std::min<int64_t>(m.step_rows_cap(), m.capacity() / 2)));
    core::WarmRequest g;
    g.prompt = text;
    g.params.temperature = 0;
    g.params.max_tokens = 4;
    g.params.ignore_eos = true;
    warm_ = true;
    const double ms = warm_up_or_recover(be, m, {{g}});
    request_end();
    warm_ = false;
    m.reset_hit_stats();
    req_n_ = 0;
    std::fprintf(stderr, "server: glm_dsa warm-up took %.0f ms\n", ms);
  }

 private:
  void request_begin() {
    request_end();
    req0_ = model_->hit_stats();
    req_open_ = true;
    ++req_n_;
  }
  void request_end() {
    if (!req_open_) return;
    req_open_ = false;
    const auto d = Model::hit_delta(model_->hit_stats(), req0_);
    if (d.decode_steps + d.prompt_steps == 0) return;
    std::fprintf(stderr, "server: %srequest %d: glm_dsa: %s\n", warm_ ? "warm-up " : "", req_n_,
                 Model::hit_line(d).c_str());
  }

  serve::Options o_;
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<core::StepModel> adapter_;
  Model::HitStats req0_;
  int req_n_ = 0;
  bool req_open_ = false, warm_ = false;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"glm_dsa",
          {"glm_dsa"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> {
            return std::make_unique<Backend>(o, cfg);
          },
          nullptr};
}

}  // namespace xenithium::arch::glm_dsa
