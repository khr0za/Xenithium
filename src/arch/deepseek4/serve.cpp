// Xenithium · DeepSeek-V4-Flash-0731's serving backend (arch deepseek4): TP2, TP4, or TP8.
#include "serve_batch.hpp"
#include "model_internal.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/deepseek4/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek4 {

namespace {

constexpr int kDefaultPrefillChunk = 512;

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

ModelOptions model_options(const serve::Options &o, const BatchSettings &s) {
  ModelOptions mo;
  mo.context = o.context;
  mo.dense_bytes = o.dense_bytes;
  mo.slots = s.slots;
  // Zero disables all replay widths. Eager decode still accepts one row per slot.
  mo.step_rows_cap = o.graphs ? s.step_rows : 0;
  mo.hot_bytes_per_card = -1;
  if (o.reserve_gib != serve::Options{}.reserve_gib) mo.reserve_gib = o.reserve_gib;
  mo.min_mem_avail_gib = checked_env_number("XEN_DS4_MIN_MEM_GIB", mo.min_mem_avail_gib, 0, 1e6, "GiB, 0 = no check");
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
    const std::optional<std::string_view> rank_text = util::env_text("XEN_HOT_RANK_FILE");
    const char *rank_env = rank_text && !rank_text->empty() && *rank_text != "0" ? rank_text->data() : nullptr;
    o_.hot_rank = rank_file(o_.hot_rank, rank_env);
    const auto settings = batch_settings(o_);
    auto mo = model_options(o_, settings);
    const bool host_reference = settings.depth && checked_env_number("XEN_DS4_DSPARK_HOST", 0, 0, 1, "1 selects the host reference") == 1;
    // The expert store sizes itself before the sidecar loads.
    if (settings.depth && !host_reference) mo.reserve_gib += DSpark::reserve_gib;
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o_.tp, o_.card, "deepseek4", false, true, true);
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    Model &m = *model_;
    const auto &ls = m.load_stats();
    std::fprintf(stderr, "server: deepseek4 loaded in %.1f s (TP%d); %d slots x %lld tokens; attention %s\n",
                 ls.total_s, m.cards(), m.slots(), static_cast<long long>(m.capacity()), ls.attention.c_str());
    std::fprintf(stderr, "server: deepseek4 MoE CPU path %s, exchange %s, hot %lld, cold %lld\n",
                 ls.moe_cpu.c_str(), ls.exchange.c_str(), static_cast<long long>(ls.hot_experts), static_cast<long long>(ls.cold_experts));
    const int chunk = o_.prefill_chunk > 0 ? o_.prefill_chunk : kDefaultPrefillChunk;
    Propose propose;
    if (settings.depth) {
      propose = enable_dspark(m, settings.dspark_path, host_reference);
      drafter_ = host_reference ? "dspark-0731-host" : "dspark-0731-tp8";
      std::fprintf(stderr, "server: %s, depth %d, %s\n", drafter_.c_str(), settings.depth, settings.dspark_path.c_str());
    }
    auto a = std::make_unique<BatchAdapter<Model>>(m, chunk, settings.depth, std::move(propose));
    if (m.slots() == 1) a->on_begin([this] { request_begin(); });
    meter_ = std::make_unique<StepMeter>([this] { return model_->background_read_bytes(); });
    if (m.slots() == 1) a->meter(meter_.get());
    adapter_ = std::move(a);
    const char *ww = util::env_value("XEN_WAIT_WARM_S");
    const int wait_s = o_.wait_warm_s > 0 ? o_.wait_warm_s : ww != nullptr ? std::atoi(ww) : 0;
    if (wait_s > 0) m.wait_warm(wait_s);
    mem_thread_ = std::thread([this] { mem_log(); });
  }

  void drain() override {
    if (model_) model_->drain();
  }

  ~Backend() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (mem_thread_.joinable()) mem_thread_.join();
    if (!model_) return;
    request_end();
    std::fprintf(stderr, "server: all requests: deepseek4: %s\n", Model::hit_line(model_->hit_stats()).c_str());
  }

  core::StepModel &step_model() override { return *adapter_; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override { return drafter_; }
  int64_t vocab() const override { return model_->config().vocab; }
  double prefill_part_ms() const override { return 0; }
  std::vector<int32_t> stop_ids() const override {
    const auto &c = model_->config();
    std::vector<int32_t> ids;
    if (c.eos >= 0 && c.eos < c.vocab) ids.push_back(static_cast<int32_t>(c.eos));
    return ids;
  }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup || model_->capacity() < 2) return;
    Model &m = *model_;
    const auto para = tok.encode("The river runs past the old mill, where the miller kept a ledger of every sack of grain. ");
    std::vector<int32_t> text(para.begin(), para.begin() + std::min<size_t>(para.size(), static_cast<size_t>(std::max<int64_t>(1, m.capacity() / 2))));
    core::WarmRequest g;
    g.prompt = text;
    g.params.temperature = 0;
    g.params.max_tokens = static_cast<int>(std::min<int64_t>(4, m.capacity() - static_cast<int64_t>(text.size())));
    g.params.ignore_eos = true;
    warm_ = true;
    const double ms = warm_up_or_recover(be, m, {{g}});
    request_end();
    warm_ = false;
    m.reset_hit_stats();
    req_n_ = 0;
    std::fprintf(stderr, "server: warm-up took %.0f ms\n", ms);
  }

 private:
  void request_begin() {
    request_end();
    req0_ = model_->hit_stats();
    meter_->reset();
    req_open_ = true;
    ++req_n_;
  }
  void request_end() {
    if (!req_open_) return;
    req_open_ = false;
    const auto d = Model::hit_delta(model_->hit_stats(), req0_);
    if (d.decode_steps + d.prompt_steps == 0) return;
    const char *w = warm_ ? "warm-up " : "";
    std::fprintf(stderr, "server: %srequest %d: deepseek4: %s\n", w, req_n_, Model::hit_line(d).c_str());
    std::fprintf(stderr, "server: %srequest %d: %s\n", w, req_n_, meter_->line().c_str());
  }
  void mem_log() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(10), [this] { return stop_; }))
      std::fprintf(stderr, "server: MemAvailable %.1f GiB, anon %.2f GiB\n", static_cast<double>(mem_available_kib()) / 1048576.0,
                   static_cast<double>(anon_kib()) / 1048576.0);
  }

  serve::Options o_;
  std::string drafter_ = "none";
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<StepMeter> meter_;
  std::unique_ptr<core::StepModel> adapter_;
  Model::HitStats req0_;
  int req_n_ = 0;
  bool req_open_ = false, warm_ = false;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread mem_thread_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"deepseek4", {"deepseek4"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> {
            return std::make_unique<Backend>(o, cfg);
          },
          nullptr};
}

}  // namespace xenithium::arch::deepseek4
