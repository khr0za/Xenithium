// Xenithium · qwen38: the expert read counters (XEN_EXPERT_STATS, ModelOptions::expert_stats). Card 0's reads histogram
// (one count per decode step an expert is read in: route() counts an expert's first row only, as the kernels read its
// blob once a step for all its rows) classed every kXsTakeSteps steps by where each blob is then, and the rate a kernel
// reads pinned host memory at, measured at load, to price the host reads.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "xenithium/kernels/comm/read_rate.hpp"
#include "model_internal.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

namespace {

double steady_now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

void Model::xstats_setup(const ModelOptions &opt) {
  xs_on_ = opt.expert_stats && hits_ && experts_ && opt.moe_tp;
  if (!xs_on_) return;
  const int L = cfg_.layers;
  xs_seen_ = hits_now();
  xs_.t0 = steady_now_s();
  // The host-read rate a kernel sees: a sweep over the largest cold region of card 0 (pinned host memory read in place
  // over PCIe, as the decode MoE reads a cold blob).
  size_t bytes = 0;
  const uint8_t *src = nullptr;
  for (int l = 0; l < L; ++l) {
    size_t b = 0;
    const uint8_t *p = experts_->cold_region(0, l, &b);
    if (p && b > bytes) bytes = b, src = p;
  }
  bytes = std::min(bytes, kXsProbeBytes) / k::kReadRateWordBytes * k::kReadRateWordBytes;
  if (!src || bytes < k::kReadRateMinBytes) return;
  auto *sink = static_cast<uint32_t *>(fab_.alloc(0, sizeof(uint32_t)));
  xs_link_gbps_ = k::read_rate_gbps(fab_.compute(0), src, bytes, sink);
  fab_.release(sink);
  std::fprintf(stderr, "qwen38: expert stats on: a kernel reads pinned host memory at %.1f GB/s (%.0f MiB of cold blobs, card 0)\n", xs_link_gbps_,
               static_cast<double>(bytes) / 1048576.0);
}

Model::ExpertPlace Model::xs_where(int layer, int i, const std::vector<uint8_t> &lent) const {
  bool hot = false;
  experts_->blob(layer, i, &hot, 0);
  if (hot) return ExpertPlace::hot;
  const size_t e = static_cast<size_t>(layer) * experts_->per_card() + i;
  if (!lent.empty() && lent[e]) return ExpertPlace::lent;
  if (!xc_in_.empty() && xc_in_[e]) return ExpertPlace::cached;
  return ExpertPlace::host;
}

int64_t Model::xs_host_blobs() const {
  const std::vector<uint8_t> lent = lent_mask();
  int64_t n = 0;
  for (int l = 0; l < cfg_.layers; ++l)
    for (int i = 0; i < experts_->per_card(); ++i) n += xs_where(l, i, lent) == ExpertPlace::host ? 1 : 0;
  return n;
}

void Model::xstats_take() {
  if (!xs_on_) return;
  const std::vector<uint32_t> &now = hits_now();
  const std::vector<uint8_t> lent = lent_mask();
  const int L = cfg_.layers, per = experts_->per_card();
  for (int l = 0; l < L; ++l)
    for (int i = 0; i < per; ++i) {
      const size_t e = static_cast<size_t>(l) * per + i;
      const uint64_t d = now[e] - xs_seen_[e];  // uint32 wrap-safe
      if (!d) continue;
      switch (xs_where(l, i, lent)) {
        case ExpertPlace::hot: xs_.hot += d; break;
        case ExpertPlace::lent: xs_.lent += d; break;
        case ExpertPlace::cached: xs_.cached += d; break;
        case ExpertPlace::host: xs_.host += d; break;
      }
    }
  xs_seen_ = now;
  xs_.steps += xs_pending_steps_;
  xs_.rows += xs_pending_rows_;
  xs_pending_steps_ = xs_pending_rows_ = 0;
}

std::string Model::xs_decode_note(const XStatsAcc &a, double step_ms, uint64_t tokens, double dt_s) const {
  const double S = static_cast<double>(experts_->stride_max());  // a counted read moves a blob on every card: the largest card blob's bytes (the read a step waits for)
  const double reads = static_cast<double>(a.hot + a.lent + a.cached + a.host), st = static_cast<double>(a.steps);
  auto pct = [&](uint64_t x) { return reads > 0 ? 100.0 * static_cast<double>(x) / reads : 0.0; };
  const double host_mb = static_cast<double>(a.host) * S / 1e6 / st;  // per step
  std::string out = std::format(" {} decode steps ({:.2f} rows, {:.2f} tokens each): {:.1f} blob reads a step ({:.1f} a token), hot {:.1f}%, lent {:.1f}%, "
                                "cached {:.1f}%, host {:.1f}%; host reads {:.1f} a step = {:.1f} MB ({:.2f} GB/s over {:.0f} s)",
                                a.steps, static_cast<double>(a.rows) / st, tokens ? static_cast<double>(tokens) / st : 0.0, reads / st,
                                tokens ? reads / static_cast<double>(tokens) : 0.0, pct(a.hot), pct(a.lent), pct(a.cached), pct(a.host),
                                static_cast<double>(a.host) / st, host_mb, static_cast<double>(a.host) * S / dt_s / 1e9, dt_s);
  if (xs_link_gbps_ > 0) {
    const double ms = host_mb / xs_link_gbps_;  // MB / (GB/s) = ms
    out += std::format(", {:.2f} ms a step at the measured {:.1f} GB/s", ms, xs_link_gbps_);
    if (step_ms > 0) out += std::format(" ({:.0f}% of the {:.2f} ms median step)", 100.0 * ms / step_ms, step_ms);
  }
  return out;
}

std::string Model::xs_prompt_note(const XStatsAcc &a) const {
  const double S = static_cast<double>(experts_->stride_max());  // a counted read moves a blob on every card: the largest card blob's bytes (the read a step waits for)
  return std::format("{} prompt calls {} ({} rows): {} blobs fetched ahead, {} left in host memory ({:.0f} MB if each is read once)", a.steps ? ";" : "",
                     a.pf_calls, a.pf_rows, a.pf_fetched, a.pf_cold, static_cast<double>(a.pf_cold) * S / 1e6);
}

std::string Model::expert_stats_note(double step_ms, uint64_t tokens) {
  if (!xs_on_) return {};
  xstats_take();
  const double now_s = steady_now_s();
  const double dt = std::max(1e-9, now_s - xs_.t0);
  const XStatsAcc a = xs_;
  xs_ = {};
  xs_.t0 = now_s;
  if (a.steps == 0 && a.pf_calls == 0) return {};
  std::string out = "experts:";
  if (a.steps > 0) out += xs_decode_note(a, step_ms, tokens, dt);
  if (a.pf_calls > 0) out += xs_prompt_note(a);
  if (xc_) out += std::format("; cache {} / {}, {} moved, {} let go to lending", xc_->used(), xc_->slots(), xc_st_.moves, xc_st_.released);
  if (xpl_) out += std::format("; exchange {} moved", x_st_.swaps);
  return out;
}

}  // namespace xenithium::arch::qwen38
