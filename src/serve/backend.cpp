// Changed by khr0za.
// Xenithium · the helpers every serving backend shares (serve/backend.hpp).
#include "xenithium/serve/backend.hpp"

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <format>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/muse_glimmer/vision_tower.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/card.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/video.hpp"

namespace xenithium::serve {

std::vector<std::vector<core::WarmRequest>> warm_plan(const text::Tokenizer &tok, int chunk, int64_t cap, bool prompt_lps, int slots) {
  const auto para = tok.encode(
      "The river runs past the old mill, where the miller kept a ledger of every sack of grain that came in from "
      "the farms. In the winter of the long frost the wheel froze solid, and the village ground its flour by hand "
      "for six weeks. ");
  auto text = [&](int n) {
    std::vector<int32_t> t;
    while (static_cast<int>(t.size()) < n) t.insert(t.end(), para.begin(), para.end());
    t.resize(static_cast<size_t>(std::max(n, 1)));
    return t;
  };
  auto req = [&](int len, int max_tokens) {
    core::WarmRequest r;
    max_tokens = static_cast<int>(std::min<int64_t>(max_tokens, std::max<int64_t>(cap / 2, 1)));
    r.prompt = text(static_cast<int>(std::min<int64_t>(len, cap - max_tokens - 1)));
    r.params.temperature = 0;
    r.params.max_tokens = max_tokens;
    r.params.ignore_eos = true;
    return r;
  };
  std::vector<std::vector<core::WarmRequest>> w(3);
  w[0].push_back(req(chunk, 16));
  w[1].push_back(req(chunk, 16));
  w[2].push_back(req(24, 28));
  auto s = req(std::min(300, chunk), 20);  // sampled, with logprobs
  s.params.temperature = 0.7f;
  s.params.top_p = 0.9f;
  s.params.has_seed = true;
  s.params.seed = 1;
  s.params.logprobs = 2;
  w[2].push_back(s);
  auto l = req(std::min(100, chunk), 16);  // greedy with logprobs and prompt logprobs
  l.params.logprobs = 1;
  if (prompt_lps) l.params.prompt_logprobs = 1;
  w[2].push_back(l);
  w[2].push_back(req(40, 12));
  for (int i = 4; i < slots; ++i) w[2].push_back(req(32 + 4 * i, 10 + i));
  return w;
}

std::vector<int32_t> calibration_tokens(const text::Tokenizer &tok) {
  // Kinds of text a served model reads, each a few hundred tokens: the means it gives should not lean on one of them.
  static constexpr std::string_view kText =
      "Harbour notes, early spring. The ferry leaves at ten past seven and again at half past five; in fog it waits at the "
      "breakwater until the pilot boat signals. Most mornings the fish market opens before the bakery, so the first smell "
      "on the quay is salt and diesel rather than bread. The council has argued for three years about a second pier. One "
      "side says the town lives from the boats and needs the room; the other says a pier will bring the cruise ships, and "
      "with them the crowds that emptied the old quarter of the next town along the coast. Nobody disputes that the sea "
      "wall needs repairs before the autumn storms.\n\n"
      "## Installing the sensor kit\n\n"
      "1. Switch off the mains supply at the distribution board and confirm with a tester that the circuit is dead.\n"
      "2. Mount the hub at least 30 cm from any metal enclosure; the radio range drops by about half inside a cabinet.\n"
      "3. Pair each sensor by holding its button for five seconds until the LED blinks green twice.\n"
      "4. If a sensor reports a battery below 15 %, replace both cells at once (CR2032, never rechargeable).\n\n"
      "```python\n"
      "from dataclasses import dataclass, field\n\n"
      "@dataclass\n"
      "class Invoice:\n"
      "    number: str\n"
      "    lines: list[tuple[str, int, float]] = field(default_factory=list)\n\n"
      "    def total(self, tax_rate: float = 0.2) -> float:\n"
      "        net = sum(qty * price for _, qty, price in self.lines)\n"
      "        return round(net * (1 + tax_rate), 2)\n\n"
      "def overdue(invoices, today):\n"
      "    return [inv for inv in invoices if inv.due < today and not inv.paid]\n"
      "```\n\n"
      "```cpp\n"
      "template <typename T>\n"
      "std::optional<T> parse_number(std::string_view s) {\n"
      "  T value{};\n"
      "  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);\n"
      "  if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;\n"
      "  return value;\n"
      "}\n"
      "```\n\n"
      "{\"order_id\": 48213, \"customer\": {\"name\": \"M. Okafor\", \"city\": \"Leeds\"}, \"items\": [{\"sku\": \"KB-204\", "
      "\"qty\": 2, \"price\": 34.5}, {\"sku\": \"MS-11\", \"qty\": 1, \"price\": 19.99}], \"status\": \"shipped\", "
      "\"tracking\": \"GB7731099042\"}\n\n"
      "| Year | Revenue (m) | Staff | Sites |\n|------|-------------|-------|-------|\n| 2019 | 12.4 | 87 | 3 |\n"
      "| 2020 | 9.8 | 81 | 3 |\n| 2021 | 14.1 | 95 | 4 |\n| 2022 | 17.6 | 112 | 5 |\n\n"
      "User: Can you explain why my bread came out dense? I used the same recipe as last week.\n"
      "Assistant: A few things change between bakes even with the same recipe. The most common is the dough temperature: a "
      "colder kitchen slows the yeast, so the same rising time gives less volume. Check whether the dough doubled before "
      "shaping, not just whether the timer ran out. Flour also varies from bag to bag in how much water it takes.\n"
      "User: It was colder, yes. Should I add more yeast?\n"
      "Assistant: Better to give it more time or a warmer spot, around 24 to 26 degrees. More yeast speeds it up but the "
      "flavour gets flatter.\n\n"
      "SELECT c.name, COUNT(o.id) AS orders, SUM(o.total) AS spent\nFROM customers c JOIN orders o ON o.customer_id = c.id\n"
      "WHERE o.created_at >= DATE '2024-01-01'\nGROUP BY c.name HAVING COUNT(o.id) > 3\nORDER BY spent DESC LIMIT 20;\n\n"
      "The proof is short. Suppose n is the smallest counterexample. Then n is not prime, so n = ab with 1 < a, b < n, and "
      "both a and b satisfy the claim by minimality. Multiplying their factorisations gives one for n, a contradiction. "
      "Hence every integer greater than one is a product of primes; uniqueness needs Euclid's lemma and is left to the "
      "next section.\n";
  return tok.encode(kText);
}

double vram_free_gib(const l0::Loader &loader, const Fabric &fab) {
  double lo = 1e30;
  for (size_t c = 0; c < fab.size(); ++c) {
    const auto vs = l0::vram_state(loader.info(fab.rank_index(c)));
    if (vs.ok) lo = std::min(lo, static_cast<double>(vs.free));
  }
  return lo < 1e30 ? lo / 1073741824.0 : -1.0;
}

std::vector<size_t> cards_for(const l0::Loader &loader, int tp, int card, std::string_view arch, bool tp1_ok, bool tp4_ok, bool tp8_ok) {
  char b[160];
  // TP2: cards card, card + 1. With exactly two devices visible (ZE_AFFINITY_MASK) they are the pair, whatever `card` says.
  auto pair_from = [&]() -> std::vector<size_t> {
    const size_t first = loader.size() == 2 ? 0 : static_cast<size_t>(card);
    if (first + 1 >= loader.size()) {
      std::snprintf(b, sizeof b, "--card %d with --tp 2: needs devices %d and %d, %zu visible", card, card, card + 1, loader.size());
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    return {first, first + 1};
  };
  if (tp == 8) {  // glm53, deepseek4, deepseek41 at TP8 (devices 0-7)
    if (!tp8_ok) {
      std::snprintf(b, sizeof b, "--tp 8: %.*s does not support TP8 (TP8: glm53, deepseek4 and deepseek41)", static_cast<int>(arch.size()), arch.data());
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    if (loader.size() < 8) {
      std::snprintf(b, sizeof b, "--tp 8: needs eight devices, %zu visible", loader.size());
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    return {0, 1, 2, 3, 4, 5, 6, 7};
  }
  if (tp == 4) {  // qwen38, glm53, deepseek4, deepseek41, nemochonk at TP4 (devices 0-3)
    if (!tp4_ok) {
      std::snprintf(b, sizeof b, "--tp 4: %.*s runs on %s (TP4: qwen38, glm53, deepseek4, deepseek41 and nemochonk)", static_cast<int>(arch.size()), arch.data(),
                    tp1_ok ? "one or two cards" : "two cards only");
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    if (loader.size() < 4) {
      std::snprintf(b, sizeof b, "--tp 4: needs four devices, %zu visible", loader.size());
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    return {0, 1, 2, 3};
  }
  if (!tp1_ok) {
    if (tp != 2) {
      std::snprintf(b, sizeof b, "--tp 1: %.*s runs on %s", static_cast<int>(arch.size()), arch.data(),
                    tp4_ok ? "two or four cards" : "two cards only (TP2)");  // (TP4: above)
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    if (loader.size() < 2) {
      std::snprintf(b, sizeof b, "%.*s: needs two devices (TP2), %zu visible", static_cast<int>(arch.size()), arch.data(), loader.size());
      throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
    }
    return pair_from();
  }
  if (tp == 1 && static_cast<size_t>(card) >= loader.size()) {
    std::snprintf(b, sizeof b, "--card %d: only %zu device(s)", card, loader.size());
    throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
  }
  if (tp == 2 && loader.size() < 2) {
    std::snprintf(b, sizeof b, "--tp 2: needs two devices, %zu visible (one card: --tp 1)", loader.size());
    throw OptionError(settings::engine_rule(settings::EngineRule::cards), b);
  }
  return tp == 1 ? std::vector<size_t>{static_cast<size_t>(card)} : pair_from();
}

std::vector<server::Device> devices_of(const l0::Loader &loader, const Fabric &fab) {
  std::vector<server::Device> out;
  for (size_t c = 0; c < fab.size(); ++c) {
    const l0::DeviceInfo d = loader.info(fab.rank_index(c));
    const util::CardMatch card = util::identify_card(d.device_id, d.name, static_cast<int>(d.eu_total()) / rt::kXvePerCore, d.vram_bytes);
    out.push_back({.name = d.name, .memory_bytes = d.vram_bytes, .memory_gb = util::nominal_vram_gb(card.spec, d.vram_bytes), .pci = d.has_pci ? d.pci_bdf() : std::string(),
                   .driver = loader.driver_version_text(fab.rank_index(c))});
  }
  return out;
}

void log_prefix_cache(int capacity, double bytes_card0, double bytes_card1, const Options &o, bool first_use, int more_cards) {
  const char *live = o.prefix_live ? "on" : "off";
  char policy[64];  // the store's policy (core::BatchConfig::prefix_mark_last / prefix_slot_reserve)
  std::snprintf(policy, sizeof policy, ", resume marks %s, slot reserve %s", o.pc_mark_last ? "on" : "off", o.pc_slot_reserve ? "on" : "off");
  if (capacity > 0 && bytes_card0 == 0)
    std::fprintf(stderr, "server: prefix cache on: KV pages only (no recurrent state to snapshot), mark from %d tokens, live resumes %s%s\n", o.prefix_mark_min, live, policy);
  else if (capacity > 0) {
    // the model cuts the capacity to the host RAM left after its load (util:snap_capacity): say so when it did
    const double one = bytes_card0 + bytes_card1 * (1 + more_cards), gib = capacity * one / 1073741824.0;
    char cut[96] = "";
    if (gib + one / 1073741824.0 < o.prefix_cache_gib) std::snprintf(cut, sizeof cut, " (--prefix-cache-gib %.2f cut to the host RAM left)", o.prefix_cache_gib);
    char per[96];
    if (more_cards > 0) std::snprintf(per, sizeof per, "%.1f per card on %d cards", bytes_card0 / 1048576.0, 2 + more_cards);
    else std::snprintf(per, sizeof per, "%.1f + %.1f per card", bytes_card0 / 1048576.0, bytes_card1 / 1048576.0);
    std::fprintf(stderr, "server: prefix cache on: up to %d snapshots of %.1f MiB (%s) in %.2f GiB of pinned host memory%s%s, mark from %d tokens, live resumes %s%s\n",
                 capacity, one / 1048576.0, per, gib, cut, first_use ? " (allocated on first use)" : "", o.prefix_mark_min, live, policy);
  } else
    std::fprintf(stderr, "server: prefix cache off%s\n", o.prefix_cache ? " (--prefix-cache-gib holds no snapshot)" : "");
}

void log_ranking(const model::RouteRecord *rec, const std::string &file) {
  if (file.empty()) {
    std::fprintf(stderr, "server: hot-expert ranking off (--hot-rank empty): the default placement, nothing recorded\n");
    return;
  }
  if (!rec) return;  // the model said why (another model's file)
  std::fprintf(stderr, "server: hot-expert ranking %s: %s; recorded while serving, saved every 60 s of decoding and at exit\n", file.c_str(),
               rec->loaded() ? "the hot set placed from it" : "none yet (the default placement this run)");
}

void log_warm_up_wire_errors(uint32_t bits) {
  if (bits == 0) return;
  std::fprintf(stderr,
               "server: warning: a cross-card wait timed out in the warm-up (wire error bits 0x%x): a call waited out its limit for another "
               "card's rows or flag, and the sums of that call were wrong. Usual cause: a buffer another card copies into, not readied at load "
               "(Fabric::ready_for_peer_copies); otherwise a card that stalled. Please report it with this log.\n",
               bits);
}

void log_rope(int64_t context, int64_t trained, double yarn_factor, const char *why_none, bool tiers) {
  if (trained <= 0 || context <= trained) return;
  if (yarn_factor > 1.0)
    std::fprintf(stderr, "server: max context %lld tokens past the %lld trained positions: static YaRN factor %.2f (attention factor %.4f) %s\n",
                 static_cast<long long>(context), static_cast<long long>(trained), yarn_factor, 1.0 + 0.1 * std::log(yarn_factor),
                 tiers ? "for the requests of the last tier" : "on every request");
  else
    std::fprintf(stderr, "server: max context %lld tokens past the %lld trained positions: no YaRN%s%s%s\n", static_cast<long long>(context),
                 static_cast<long long>(trained), why_none ? " (" : "", why_none ? why_none : "", why_none ? ")" : "");
}

void log_rope_tiers(const std::vector<std::pair<int64_t, double>> &tiers) {
  if (tiers.size() < 2) return;
  std::string t;
  for (size_t i = 0; i < tiers.size(); ++i) {
    char b[96];
    std::snprintf(b, sizeof b, "%s%lld at %.2f", i ? ", " : "", static_cast<long long>(tiers[i].first), tiers[i].second);
    t += b;
  }
  std::fprintf(stderr, "server: YaRN per request (--yarn-tiers on): a request runs at the factor of the smallest tier holding its prompt and "
                       "room to grow (tokens up to: %s); one growing past its tier re-reads its tokens in the next\n", t.c_str());
}

namespace {

class VisionHook final : public server::MediaHook {
 public:
  VisionHook(arch::VisionStore &st, const Options &o) : st_(st), video_max_pixels_(o.video_max_pixels), video_fps_(o.video_fps) {
    if (o.vision_ffmpeg.empty()) why_ = "video input is off on this server (--vision-ffmpeg is empty)";
    else if (util::find_video_tools(o.vision_ffmpeg, tools_, why_)) video_ = true;
    if (video_ && tools_.unshare.empty())
      std::fprintf(stderr, "server: video tools run in the server's network namespace (unshare --map-root-user --net does not run here); "
                           "their protocol list still keeps them to files\n");
  }
  bool video_on(std::string &why) const {
    why = why_;
    return video_;
  }

  // The video path: frame sampling by fps, the checkpoint's video processor's sizing over all the frames, the uint8
  // resize per frame, one tower input per temporal patch (two frames; an odd count repeats the last). Frames are capped
  // at the server's image size (frames larger than XEN_VISION_MAX_PIXELS would not fit the tower's scratch): the budget
  // is min(XEN_VIDEO_MAX_PIXELS, frames x the image cap), the video processor's own sizing whenever a frame stays under
  // the image cap.
  bool add_video(const std::string &bytes, std::chrono::steady_clock::time_point deadline, std::vector<Tokens> &frames, std::vector<std::string> &stamps,
                 int &status, std::string &err) override {
    status = 400;
    if (!video_) return err = why_, false;
    const model::VisionConfig &vc = st_.config();
    if (vc.video_token < 0) return err = "video input is not supported for this model", false;
    // What is left of the request's media work, for the next tool run; none left: the video is not read.
    const auto seconds_left = [&] { return std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count(); };
    const auto out_of_time = [&] { return err = "not read: the request's media work reached its time limit", false; };
    util::VideoInfo vi;
    if (seconds_left() <= 0) return out_of_time();
    if (!util::probe_video(bytes, tools_, seconds_left(), vi, err)) return false;
    int H = vi.height, W = vi.width;
    if (vi.rotation % 180 == 90) std::swap(H, W);
    std::vector<int64_t> idx = model::video_frame_indices(vi.total_frames, vi.fps, video_fps_, vc.video_min_frames, vc.video_max_frames);
    std::vector<util::Image> rs;
    int rh = 0, rw = 0;
    auto size_for = [&](int n) {
      const int64_t tb = static_cast<int64_t>(std::nearbyint(static_cast<double>(n) / vc.temporal)) * vc.temporal;
      const int64_t budget = std::min<int64_t>(video_max_pixels_, std::min<int64_t>(tb, n) * st_.max_pixels);
      return model::video_smart_resize(n, H, W, vc.temporal, vc.patch * vc.merge, vc.video_min_pixels, budget, rh, rw, err);
    };
    for (int pass = 0; pass < 2; ++pass) {
      if (!size_for(static_cast<int>(idx.size()))) return false;
      rs.clear();
      size_t got = 0;
      bool size_bad = false;
      if (seconds_left() <= 0) return out_of_time();
      if (!util::decode_video_frames(bytes, tools_, idx, seconds_left(),
                                     [&](size_t, util::Image &&im) {
                                       if (im.w != W || im.h != H) return !(size_bad = true);
                                       rs.emplace_back();
                                       model::resize_bicubic_u8(im, rw, rh, rs.back());
                                       return true;
                                     },
                                     got, err))
        return false;
      if (size_bad) return err = "the video's frames change size", false;
      if (got == idx.size()) break;
      // the stream ended before the header's frame count: the frames read are kept, sized again for their count
      idx.resize(got);
      const int ph = rh, pw = rw;
      if (!size_for(static_cast<int>(got))) return false;
      if (rh == ph && rw == pw) break;
    }
    const int n = static_cast<int>(rs.size());
    if (n < vc.temporal) return err = "the video has " + std::to_string(n) + " readable frame(s); at least " + std::to_string(vc.temporal) + " are needed", false;
    const int per = (rh / vc.patch) * (rw / vc.patch) / (vc.merge * vc.merge);
    const int patches = (n + vc.temporal - 1) / vc.temporal;
    if (static_cast<int64_t>(per) * patches > st_.rows())
      return err = "the video needs " + std::to_string(static_cast<int64_t>(per) * patches) + " tokens, more than the server's image rows (" +
                   std::to_string(st_.rows()) + "): raise XEN_VISION_IMAGES or lower XEN_VIDEO_MAX_PIXELS / XEN_VIDEO_FPS", false;
    for (const double t : model::video_timestamps(idx, vi.fps, vc.temporal)) stamps.push_back(model::video_timestamp_text(t));
    for (int t = 0; t < patches; ++t) {
      std::vector<util::Image> pair{rs[static_cast<size_t>(t * vc.temporal)], rs[static_cast<size_t>(std::min(t * vc.temporal + 1, n - 1))]};
      auto lease = st_.add(std::move(pair), err);
      if (!lease) return false;
      Tokens tk;
      tk.base = lease->base, tk.count = lease->tokens;
      tk.lease = std::move(lease);
      frames.push_back(std::move(tk));
    }
    return true;
  }
  int32_t video_token() const override { return st_.config().video_token; }
  int32_t vision_start() const override { return st_.config().vision_start; }
  int32_t vision_end() const override { return st_.config().vision_end; }
  int32_t pad_token(int64_t id) const override { return st_.pad_token(id); }
  void remember_image(const util::Sha256::Digest &url_hash, const Tokens &image) override { st_.remember(url_hash, image.base); }
  bool known_image(const util::Sha256::Digest &url_hash, Tokens &out) override { return hand_out(st_.find(url_hash), out); }
  bool add_image(const util::Image &img, const util::ImageHostMs &host, Tokens &out, int &status, std::string &err) override {
    status = 400;
    util::ImageHostMs spent = host;
    const auto resize_t0 = std::chrono::steady_clock::now();
    std::vector<util::Image> scaled(1);
    if (!st_.tower().resize(img, st_.max_pixels, scaled[0], err)) return false;
    spent.resize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - resize_t0).count();
    return hand_out(st_.add(std::move(scaled), err, spent), out);
  }
  int32_t image_token() const override { return st_.image_token(); }
  std::pair<std::string_view, std::string_view> image_marks() const override { return {st_.config().image_open, st_.config().image_close}; }
  int64_t max_pixels() const override { return st_.max_pixels; }
  std::optional<Stats> stats() const override {
    const arch::VisionStore::Stats s = st_.stats();
    return Stats{.images = s.images, .hits = s.hits, .encoded = s.encoded, .evicted = s.evicted, .encode_ms = s.encode_ms, .build_ms = s.build_ms, .host = s.host};
  }

 private:
  static bool hand_out(std::shared_ptr<arch::VisionStore::Lease> lease, Tokens &out) {
    if (!lease) return false;
    out.base = lease->base, out.count = lease->tokens;
    out.lease = std::move(lease);
    return true;
  }

  arch::VisionStore &st_;
  int64_t video_max_pixels_ = 0;
  double video_fps_ = 2;
  util::VideoTools tools_;
  bool video_ = false;
  std::string why_;
};

}  // namespace

VisionPlan vision_plan(const Options &o, const model::ModelConfig &cfg, int cards) {
  VisionPlan v;
  if (!o.vision) return v;
  v.muse = arch::muse_glimmer::VisionConfig::parse(cfg);
  v.vc = v.muse.present ? v.muse.store_config() : model::VisionConfig::parse(cfg);
  if (!v.vc.present)
    throw OptionError(settings::engine_rule(settings::EngineRule::no_vision_tower), "--vision 1: " + o.model_dir + " has no vision tower (config.json vision_config)");
  v.on = true;
  const int64_t pp = static_cast<int64_t>(v.vc.patch) * v.vc.patch, mm = static_cast<int64_t>(v.vc.merge) * v.vc.merge;
  const int64_t max_tokens = std::min<int64_t>(o.vision_max_pixels / pp / mm, v.muse.present ? arch::muse_glimmer::kMaxImageTokens : INT32_MAX / mm);
  v.max_patches = static_cast<int>(max_tokens * mm);
  // One prompt call reads the rows of every image that it names, the two at its ends included, beside the next token's
  v.rows = std::max<int64_t>(o.vision_images * max_tokens, (o.prefill_chunk > 0 ? o.prefill_chunk : 8192) + 3 * max_tokens);
  for (int c = 0; c < cards; ++c) {  // the tower and the image rows on every card
    v.bytes.push_back((v.muse.present ? arch::muse_glimmer::Tower::bytes_on(v.muse, v.max_patches) : arch::VisionTower::bytes_on(v.vc, v.max_patches, cards, c)) +
                      arch::VisionStore::pool_bytes(v.vc, v.rows));
    v.gib.push_back(static_cast<double>(v.bytes.back()) / 1073741824.0);
  }
  return v;
}

std::unique_ptr<arch::VisionStore> load_vision(Fabric &fab, const Options &o, const VisionPlan &vp, int64_t vocab) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto ck = model::Checkpoint::open(o.model_dir);
  std::unique_ptr<arch::ImageTower> tower;
  if (vp.muse.present) tower = std::make_unique<arch::muse_glimmer::Tower>(fab, ck, vp.muse, vp.max_patches);
  else tower = std::make_unique<arch::VisionTower>(fab, ck, vp.vc, vp.max_patches, arch::VisionTowerOptions{.profile = o.vision_profile != 0});
  auto store = std::make_unique<arch::VisionStore>(fab, std::move(tower), vp.vc, vocab, vp.rows);
  store->max_pixels = o.vision_max_pixels;
  log_vision(*store, vp.gib, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return store;
}

std::unique_ptr<server::MediaHook> make_vision_hook(arch::VisionStore &store, const Options &o) {
  auto hook = std::make_unique<VisionHook>(store, o);
  std::string why;
  if (hook->video_on(why))
    std::fprintf(stderr, "server: video on: video_url parts decoded by %s (%.3g frames per second, up to %lld pixels per video, frames at most %lld pixels)\n",
                 o.vision_ffmpeg.c_str(), o.video_fps, o.video_max_pixels, static_cast<long long>(store.max_pixels));
  else
    std::fprintf(stderr, "server: %s\n", why.c_str());
  return hook;
}

void log_vision(const arch::VisionStore &store, const std::vector<double> &gib_per_card, double load_s) {
  const model::VisionConfig &vc = store.config();
  const int64_t px = store.max_pixels, max_tokens = px / (static_cast<int64_t>(vc.patch) * vc.patch * vc.merge * vc.merge);
  std::string gib;  // "1.489 / 1.467 / 0.112 / 0.112"
  for (const double g : gib_per_card) {
    char b[32];
    std::snprintf(b, sizeof b, "%s%.3f", gib.empty() ? "" : " / ", g);
    gib += b;
  }
  std::fprintf(stderr,
               "server: vision on: tower %d blocks (hidden %d, %d heads) loaded in %.1f s; images up to %lld pixels (~%lld tokens each), "
               "%lld image rows on each of %d cards (%s GiB per card); image_url / input_image parts take PNG / JPEG\n",
               vc.depth, vc.hidden, vc.heads, load_s, static_cast<long long>(px), static_cast<long long>(max_tokens), static_cast<long long>(store.rows()),
               store.cards(), gib.c_str());
}

std::string drafter_name(const std::string &block_dir, bool mtp) {
  if (block_dir.empty()) return mtp ? "mtp" : "none";
  std::string kind = "dflash2";
  try {
    for (const std::string &a : model::ModelConfig::load(block_dir).architectures())
      if (arch::is_dspine_arch(a)) kind = "dspine";
  } catch (const std::exception &e) {  // the load read it already: kept as dflash2 if a second read fails, said so
    std::fprintf(stderr, "server: warning: the drafter's config could not be read again (%s); GET /v1/models says dflash2\n", e.what());
  }
  return mtp ? kind + "+mtp" : kind;
}

}  // namespace xenithium:serve
