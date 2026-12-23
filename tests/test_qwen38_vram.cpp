// Xenithium · gate qwen38-vram: the one-card layer-ahead fetch's sizing (runtime_vram.hpp prefill_fetch_blobs,
// cold_bytes). Written for this engine. Needs no card (built with the arch library's SYCL headers): a count passes
// through; auto is off on two and four cards, with the MoE CPU path, without the expert TP layout and with nothing cold;
// on one card it covers a layer's mean cold experts x kPfFetchAutoMargin beside the cold-expert stage, in multiples of
// 8, off below kPfFetchAutoMin, at most kPfFetchAutoMax; one card fetches into two buffers, more cards into
// kPfFetchBufs, and the set-aside counts them. The reads histogram (model.hpp reads_counted, reads_steer_serving) is
// counted for the ranking or any serving feature, and kept for the serving features when the ranking file fails.
// The routed experts' spans (ModelOptions::expert_spans): a load under expert TP without the table is refused, the
// shapes carry the options' table, a card's blob bytes are its own span's in every size function, and the prepacked
// two-card blobs fit the equal halves only.
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

namespace q = xenithium::arch::qwen38;

// Qwen4-35B-A3B's MoE: 40 layers of 256 experts (hidden 2048, expert width 512).
q::Config qwen4_moe() {
  q::Config c;
  c.family = q::Config::Family::qwen4;
  c.hidden = 2048;
  c.layers = 40;
  c.experts = 256;
  c.topk = 8;
  c.moe_inter = 512;
  return c;
}

q::ModelOptions auto_fetch(int cold_stage) {
  q::ModelOptions o;
  o.moe_tp = true;
  o.moe_cpu.mode = "off";
  o.prefill_cold_stage = cold_stage;
  o.prefill_fetch = -1;  // auto
  return o;
}

// `o` as a backend hands it to a load on `cards` cards: with the arch's table of expert spans (the equal split).
q::ModelOptions on_cards(q::ModelOptions o, const q::Config &c, int cards) {
  o.expert_spans = q::expert_spans(c, cards);
  return o;
}

// `o` for two cards whose first card takes the expert columns [0, first) and the second the rest.
q::ModelOptions split_at(q::ModelOptions o, const q::Config &c, int first) {
  o.expert_spans = {.of = {{{0, first}, {first, c.moe_inter - first}}}, .cards = 2};
  return o;
}

template <class Call>
bool refused(Call &&call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

// One table of expert spans per load, carried in the options: every shape and size reads it, none resolves its own,
// and a card's blob bytes follow its own span.
void test_expert_spans(const q::Config &c, const q::ModelOptions &base) {
  namespace k = xenithium::kernels;
  using xenithium::util::CardSpans;
  const CardSpans halves = q::expert_spans(c, 2);
  const bool halves_ok = halves == CardSpans{.of = {{{0, 256}, {256, 256}}}, .cards = 2};
  CHECK(halves_ok, "the arch's resolver gives two cards the equal halves of 512 columns");
  // no table under expert TP: refused by the shape, the dims' shape and the cold sizes, with nothing resolved for them
  CHECK(refused([&] { (void)q::moe_shape(c, 2, true); }) && refused([&] { (void)q::model_moe_shape(c, base, 2); }) &&
            refused([&] { (void)q::cold_bytes(c, base, 2); }),
        "expert TP without a table of spans is refused");
  CHECK(refused([&] { (void)q::model_moe_shape(c, on_cards(base, c, 2), 4); }), "a table for two cards is refused on four");
  q::ModelOptions ep = base;
  ep.moe_tp = false;
  CHECK(!refused([&] { (void)q::model_moe_shape(c, ep, 2); }), "EP needs no table");
  // the shape carries the options' table as it is, equal or not
  const q::ModelOptions even = on_cards(base, c, 2), uneven = split_at(base, c, 320);
  CHECK(q::model_moe_shape(c, even, 2).spans == halves && q::model_moe_shape(c, uneven, 2).spans == uneven.expert_spans,
        "the load's shape holds the options' spans");
  // a card's blob bytes are its own span's: equal for the halves, the layout's own figure per card otherwise
  const size_t half = k::moe_tp_stride(c.hidden, c.moe_inter, halves[0]);
  const std::vector<size_t> even_blob = q::cold_bytes(c, even, 2).blob, uneven_blob = q::cold_bytes(c, uneven, 2).blob;
  const std::vector<size_t> want_uneven = {k::moe_tp_stride(c.hidden, c.moe_inter, {0, 320}), k::moe_tp_stride(c.hidden, c.moe_inter, {320, 192})};
  CHECK(even_blob == std::vector<size_t>(2, half), "equal halves: one blob size on both cards (%zu, %zu; the half is %zu)", even_blob[0], even_blob[1], half);
  CHECK(uneven_blob == want_uneven && uneven_blob[0] > half && uneven_blob[1] < half, "320 : 192 columns: each card's own blob size (%zu, %zu)", uneven_blob[0],
        uneven_blob[1]);
  CHECK(q::expert_card_strides(c, q::model_moe_shape(c, uneven, 2)) == want_uneven && q::cold_vram(c, uneven, 2, 100).blob_bytes == want_uneven,
        "the strides and the plan's set-aside read the same per-card sizes");
  const std::vector<size_t> whole = q::cold_bytes(c, on_cards(base, c, 1), 1).blob;
  CHECK(whole.size() == 1 && whole[0] == k::moe_tp_stride(c.hidden, c.moe_inter, {0, c.moe_inter}), "one card: the whole expert's blob");
  // the prepacked two-card blobs: taken for the equal halves under expert TP only
  CHECK(q::prepacked_experts_fit(c, true, halves), "the prepacked blobs fit two cards' equal halves");
  CHECK(!q::prepacked_experts_fit(c, true, uneven.expert_spans) && !q::prepacked_experts_fit(c, false, halves) &&
            !q::prepacked_experts_fit(c, true, q::expert_spans(c, 1)) && !q::prepacked_experts_fit(c, true, q::expert_spans(c, 4)),
        "the prepacked blobs fit no other spans, card count or EP");
}

// The pair's tables the arch's resolvers give (--tp-split's A:B and the candidates of auto): the nearest legal table to
// the weights, the legal set in the order auto walks it, the words the load log and the plan print, and the Model's own
// refusal of prompt forms whose block kernels only one of the cards has.
void test_split_tables() {
  using xenithium::util::CardSpans;
  q::Config flash;  // Flash-Next's expert shape: 640 columns, int4
  flash.hidden = 2560, flash.layers = 48, flash.experts = 512, flash.topk = 10, flash.moe_inter = 640;
  const auto first_of = [](const q::Config &c, uint32_t a, uint32_t b) {
    const uint32_t weights[] = {a, b};
    const CardSpans s = q::expert_spans_by_weights(c, weights);
    return s.cards == 2 && s[0].start == 0 && s[1].start == s[0].len && s[1].end() == c.moe_inter ? s[0].len : -1;
  };
  CHECK(first_of(flash, 4, 3) == 384 && first_of(flash, 3, 2) == 384 && first_of(flash, 3, 4) == 256 && first_of(flash, 2, 1) == 448 && first_of(flash, 9, 1) == 512,
        "640 int4 columns: 4:3 and 3:2 give 384:256, 3:4 gives 256:384, 2:1 gives 448:192, 9:1 stops at 512:128");
  const uint32_t ones[] = {1, 1}, sevens[] = {7, 7}, three[] = {3, 2, 1};
  CHECK(q::expert_spans_by_weights(flash, ones) == q::expert_spans(flash, 2) && q::expert_spans_by_weights(flash, sevens) == q::expert_spans(flash, 2) &&
            first_of(flash, 11, 9) == 320,
        "equal weights, and a boundary exactly between two pieces, are the arch's equal split");
  CHECK(refused([&] { (void)q::expert_spans_by_weights(flash, three); }), "weights for another card count than two are refused");
  const q::Config qwen4 = qwen4_moe();
  q::Config fp8 = qwen4;
  fp8.experts_format = q::Config::ExpertFormat::fp8;
  CHECK(q::expert_span_piece(flash) == 64 && q::expert_span_piece(fp8) == 128 && first_of(qwen4, 3, 2) == 320 && first_of(fp8, 3, 2) == 256 &&
            first_of(fp8, 2, 1) == 384,
        "512 columns: int4 experts split in 64-column pieces (3:2 is 320:192), FP8 experts in whole 128-column scale blocks (3:2 stays 256:256, 2:1 is 384:128)");
  std::vector<int> flash_firsts, fp8_firsts;
  for (const CardSpans &table : q::legal_expert_spans(flash)) flash_firsts.push_back(table[0].len);
  for (const CardSpans &table : q::legal_expert_spans(fp8)) fp8_firsts.push_back(table[0].len);
  const std::vector<int> want_flash = {320, 384, 256, 448, 192, 512, 128}, want_fp8 = {256, 384, 128};
  CHECK(flash_firsts == want_flash && fp8_firsts == want_fp8 && q::legal_expert_spans(flash).front() == q::expert_spans(flash, 2),
        "the legal tables: the equal split first, then by distance from it with card 0 the wider first (%zu of 640, %zu of FP8 512)", flash_firsts.size(),
        fp8_firsts.size());
  CHECK(q::expert_spans_text(flash, split_at(q::ModelOptions{}, flash, 384).expert_spans) == "384:256 of 640 expert columns" &&
            q::expert_spans_text(flash, q::expert_spans(flash, 4)) == "160:160:160:160 of 640 expert columns",
        "a table in the load log's and the plan's words");
  // prompt forms with a block kernel per column count: refused where only one card's span has it, with the way out
  q::ModelOptions a8 = split_at(q::ModelOptions{}, flash, 384), offset = a8;
  a8.prefill_moe_a8 = true, offset.prefill_moe_bias = true;
  const std::optional<std::string> a8_why = q::experts_option_conflict(flash, a8), offset_why = q::experts_option_conflict(flash, offset);
  CHECK(a8_why && a8_why->find("--prefill-moe w4a8") != std::string::npos && a8_why->find("384 and 256 of the 640") != std::string::npos &&
            a8_why->find("--tp-split even") != std::string::npos,
        "W4A8 prompt experts at 384:256 are refused by the model: %s", a8_why ? a8_why->c_str() : "not refused");
  CHECK(offset_why && offset_why->find("--prefill-moe w4a16-fast") != std::string::npos, "the offset form at 384:256 is refused by the model: %s",
        offset_why ? offset_why->c_str() : "not refused");
  q::ModelOptions even_a8 = on_cards(q::ModelOptions{}, flash, 2), plain_uneven = split_at(q::ModelOptions{}, flash, 384);
  even_a8.prefill_moe_a8 = true;
  CHECK(!q::experts_option_conflict(flash, even_a8) && !q::experts_option_conflict(flash, plain_uneven) &&
            !q::experts_option_conflict(flash, on_cards(q::ModelOptions{}, flash, 4)),
        "equal spans with W4A8, and uneven spans on the W4A16 prompt path, are not refused");
}

}  // namespace

int main() {
  const q::Config c = qwen4_moe();
  const q::ModelOptions a = auto_fetch(64);
  // 4,000 cold over 40 layers: 100 x 1.1 = 110, minus the stage's 64 = 46, up to 48
  CHECK(q::prefill_fetch_blobs(c, a, 1, 4000) == 48, "one card: the mean cold experts beside the stage (%d)", q::prefill_fetch_blobs(c, a, 1, 4000));
  // 8,356 cold: 208.9 x 1.1 = 229.8 -> 230 - 64 = 166 -> 168, capped at 160
  CHECK(q::prefill_fetch_blobs(c, a, 1, 8356) == q::kPfFetchAutoMax, "one card: at most kPfFetchAutoMax");
  // 2,400 cold: 60 x 1.1 = 66 - 64 = 2 -> 8, under kPfFetchAutoMin
  CHECK(q::prefill_fetch_blobs(c, a, 1, 2400) == 0, "one card: off below kPfFetchAutoMin");
  CHECK(q::prefill_fetch_blobs(c, a, 1, 0) == 0, "nothing cold: off");
  CHECK(q::prefill_fetch_blobs(c, a, 2, 8356) == 0 && q::prefill_fetch_blobs(c, a, 4, 8356) == 0, "two and four cards: off");
  q::ModelOptions cpu = a;
  cpu.moe_cpu.mode = "auto";
  CHECK(q::prefill_fetch_blobs(c, cpu, 1, 8356) == 0, "the MoE CPU path: off");
  q::ModelOptions no_tp = a;
  no_tp.moe_tp = false;
  CHECK(q::prefill_fetch_blobs(c, no_tp, 1, 8356) == 0, "without the expert TP layout: off");
  q::ModelOptions n = a;
  n.prefill_fetch = 24;
  CHECK(q::prefill_fetch_blobs(c, n, 2, 0) == 24 && q::prefill_fetch_blobs(c, n, 1, 8356) == 24, "a count passes through");
  // the buffers: two on one card, kPfFetchBufs on more, every one counted in the set-aside
  q::ModelOptions f = a;
  f.prefill_fetch = 48;
  f.exchange = false;
  const q::ColdBytes one = q::cold_bytes(c, on_cards(f, c, 1), 1), two = q::cold_bytes(c, on_cards(f, c, 2), 2);
  CHECK(one.fetch_bufs == 2 && two.fetch_bufs == q::kPfFetchBufs, "fetch buffers: %d on one card, %d on two", one.fetch_bufs, two.fetch_bufs);
  CHECK(one.blobs() == 64 + 2 * 48 && two.blobs() == 64 + q::kPfFetchBufs * 48, "the set-aside counts every buffer (%lld, %lld blobs)",
        static_cast<long long>(one.blobs()), static_cast<long long>(two.blobs()));
  // the reads histogram: a serving feature keeps it without a ranking file, nothing at all drops it
  q::ModelOptions r;
  r.exchange = false;
  r.expert_cache = 0;
  r.expert_stats = false;
  CHECK(!q::reads_counted(r) && !q::reads_steer_serving(r), "no ranking, no serving feature: no histogram");
  r.rank_file = "rank.bin";
  CHECK(q::reads_counted(r) && !q::reads_steer_serving(r), "the ranking alone: counted, and dropped with a failed file");
  for (int f = 0; f < 3; ++f) {
    q::ModelOptions s = r;
    s.exchange = f == 0;
    s.expert_cache = f == 1 ? -1 : 0;
    s.expert_stats = f == 2;
    CHECK(q::reads_steer_serving(s), "serving feature %d steers by the reads (kept when the ranking file fails)", f);
    s.rank_file.clear();
    CHECK(q::reads_counted(s), "serving feature %d counts the reads without a ranking file", f);
  }
  test_expert_spans(c, a);
  test_split_tables();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
