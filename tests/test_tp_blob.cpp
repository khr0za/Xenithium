// Xenithium · gate tp-blob: a card's span of the routed experts' intermediate columns and the per-card blobs cut for
// it (kernels/moe/tp_blob.hpp for int4 experts, kernels/moe/fp8_experts.hpp for FP8).
// Written for this engine. Host only. For the equal split of one, two and four cards and for uneven two-card spans
// (384 : 256 and 448 : 192 of 640 columns, 128 : 384 of 512): which spans are legal and what the refusal says; the
// down scale rows and the k piece against their definitions (the 128-k groups a span touches, counted column by
// column); the layout's offsets and the shipped blob sizes; and the cut itself, byte for byte against the layout's
// definition written element by element (not as the cut's block copies), with every code and gate|up scale byte of
// the full expert landing in exactly one card's blob and every down scale row in each card whose span touches its
// group. A cut that kept `card x width` for an uneven table reads columns twice and others never: the tiling count
// is what sees it.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"
#include "xenithium/kernels/pack.hpp"

namespace {

namespace k = xenithium::kernels;
using xenithium::util::CardSpan;
using xenithium::util::CardSpans;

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

constexpr int kTile = 16, kGroup = 128;
constexpr size_t kNowhere = ~size_t{0};

CardSpans table(std::initializer_list<CardSpan> spans) {
  CardSpans t;
  for (const CardSpan s : spans) t.of[static_cast<size_t>(t.cards++)] = s;
  return t;
}
std::string text(const CardSpans &t) {
  std::string s;
  for (int c = 0; c < t.cards; ++c) s += (c ? " : " : "") + std::to_string(t[c].len);
  return s;
}
std::vector<uint8_t> random_bytes(size_t n, std::mt19937 &rng) {
  std::vector<uint8_t> v(n);
  for (auto &b : v) b = static_cast<uint8_t>(rng());
  return v;
}

// ---- span legality, the equal split, scale rows and pieces ---------------------------------------------------------

void test_spans() {
  const CardSpans halves = table({{0, 320}, {320, 320}}), quarters = table({{0, 160}, {160, 160}, {320, 160}, {480, 160}});
  CHECK(k::moe_even_spans(640, 1) == table({{0, 640}}) && k::moe_even_spans(640, 2) == halves && k::moe_even_spans(640, 4) == quarters,
        "the equal split of 640 columns: 640, 320 : 320, 160 x 4");
  CHECK(k::moe_even_spans(512, 2) == table({{0, 256}, {256, 256}}) && k::moe_even_spans(512, 4) == table({{0, 128}, {128, 128}, {256, 128}, {384, 128}}),
        "the equal split of 512 columns: 256 : 256, 128 x 4");
  // what each reader's piece admits
  CHECK(!k::moe_spans_fault(halves, 640, k::kMoeSpanHalf) && !k::moe_spans_fault(quarters, 640, k::kMoeSpanQuarter), "halves in 64s, quarters in 32s are legal");
  CHECK(k::moe_spans_fault(quarters, 640, k::kMoeSpanHalf).has_value(), "160-column quarters are not whole 64-column halves");
  CHECK(k::moe_spans_fault(halves, 640, k::kMoeSpanGroup).has_value(), "320 : 320 cuts a 128-column group (no FP8 split of 640)");
  CHECK(!k::moe_spans_fault(table({{0, 384}, {384, 256}}), 640, k::kMoeSpanGroup) && !k::moe_spans_fault(table({{0, 448}, {448, 192}}), 640, k::kMoeSpanHalf),
        "384 : 256 is legal in 128s, 448 : 192 in 64s");
  CHECK(!k::moe_spans_fault(table({{0, 128}, {128, 384}}), 512, k::kMoeSpanGroup), "128 : 384 of 512 is legal for FP8 experts");
  // tables that do not tile the expert
  CHECK(k::moe_spans_fault(table({{0, 384}, {320, 320}}), 640, k::kMoeSpanQuarter).has_value(), "overlapping spans are refused");
  CHECK(k::moe_spans_fault(table({{0, 320}, {384, 256}}), 640, k::kMoeSpanQuarter).has_value(), "a gap between spans is refused");
  CHECK(k::moe_spans_fault(table({{0, 320}, {320, 256}}), 640, k::kMoeSpanQuarter).has_value(), "spans that stop short of the expert are refused");
  CHECK(k::moe_spans_fault(CardSpans{}, 640, k::kMoeSpanQuarter).has_value(), "a shape without spans is refused");
  CHECK(k::moe_span_fault({0, 0}, 640, 32).has_value() && k::moe_span_fault({512, 256}, 640, 32).has_value() && k::moe_span_fault({-64, 128}, 640, 32).has_value(),
        "an empty span, one past the expert and one before it are refused");
  const std::string why = k::moe_span_fault({352, 288}, 640, k::kMoeSpanHalf).value_or("");
  CHECK(why.find("[352, 640) of 640") != std::string::npos && why.find("64-column pieces") != std::string::npos, "the refusal names the span and the piece: %s",
        why.c_str());
  bool threw = false;
  try {
    k::moe_check_span({352, 288}, 640, k::kMoeSpanHalf, "who");
  } catch (const std::invalid_argument &e) {
    threw = std::string(e.what()).rfind("who: ", 0) == 0;
  }
  CHECK(threw, "moe_check_span throws the fault under the caller's name");

  // scale rows and piece against their definitions, column by column
  for (const int inter : {640, 512})
    for (int start = 0; start < inter; start += 32)
      for (int len = 32; start + len <= inter; len += 32) {
        const CardSpan span{start, len};
        std::set<int> groups;
        for (int col = start; col < start + len; ++col) groups.insert(col / kGroup);
        const bool on_halves = start % 64 == 0 && len % 64 == 0;
        if (k::moe_tp_scale_rows(span) != static_cast<int>(groups.size()) || k::moe_tp_piece(span) != (on_halves ? 64 : 32))
          CHECK(false, "span %d + %d of %d: %d scale rows (touches %zu groups), piece %d", start, len, inter, k::moe_tp_scale_rows(span), groups.size(),
                k::moe_tp_piece(span));
      }
  CHECK(k::moe_tp_scale_rows({0, 320}) == 3 && k::moe_tp_scale_rows({320, 320}) == 3 && k::moe_tp_scale_rows({160, 160}) == 2 &&
            k::moe_tp_scale_rows({384, 256}) == 2 && k::moe_tp_scale_rows({448, 192}) == 2 && k::moe_tp_scale_rows({0, 448}) == 4,
        "scale rows: 3 for either half of 640, 2 for a quarter, 2 for the last 256 or 192 columns, 4 for the first 448");
}

// ---- the int4 blob: layout and cut ---------------------------------------------------------------------------------

// A full expert blob of random bytes; the sections sit apart (a full blob's sections are aligned by its packer), so a
// cut that assumed them adjacent would read the gap.
struct FullBlob {
  int hidden = 0, inter = 0;
  k::MoeBlobLayout lay;
  std::vector<uint8_t> bytes;
};
FullBlob make_full(int hidden, int inter, std::mt19937 &rng) {
  constexpr size_t kGap = 4096;
  const size_t H = static_cast<size_t>(hidden), I = static_cast<size_t>(inter);
  FullBlob f;
  f.hidden = hidden, f.inter = inter;
  f.lay.gu_codes = kGap;
  f.lay.dn_codes = f.lay.gu_codes + H * I + kGap;                   // [H / 128][2 I / 16][1024]
  f.lay.gu_scales = f.lay.dn_codes + I * H / 2 + kGap;              // [I / 128][H / 16][1024]
  f.lay.dn_scales = f.lay.gu_scales + (H / kGroup) * 2 * I * 2 + kGap;  // fp16 [H / 128][2 I]
  f.bytes = random_bytes(f.lay.dn_scales + (I / kGroup) * H * 2, rng);  // fp16 [I / 128][H]
  return f;
}

// Where every byte of a card's blob comes from in the full blob, from the layout's definition (kNowhere: padding).
std::vector<size_t> origins(const FullBlob &f, CardSpan span, const k::MoeBlobLayout &tl, size_t stride) {
  std::vector<size_t> from(stride, kNowhere);
  const size_t H = static_cast<size_t>(f.hidden), I = static_cast<size_t>(f.inter), L = static_cast<size_t>(span.len), S = static_cast<size_t>(span.start);
  const size_t G = H / kGroup, tiles = H / kTile, P = static_cast<size_t>(k::moe_tp_piece(span));
  // gate|up codes, a 1024-byte block per (k group, projection, column tile): the card's tile t is the expert's S / 16 + t
  for (size_t g = 0; g < G; ++g)
    for (size_t proj = 0; proj < 2; ++proj)
      for (size_t t = 0; t < L / kTile; ++t)
        for (size_t b = 0; b < 1024; ++b)
          from[tl.gu_codes + (g * 2 * (L / kTile) + proj * (L / kTile) + t) * 1024 + b] =
              f.lay.gu_codes + (g * 2 * (I / kTile) + proj * (I / kTile) + S / kTile + t) * 1024 + b;
  // gate|up scales, fp16 per (k group, projection, column): the card's column n is the expert's S + n
  for (size_t g = 0; g < G; ++g)
    for (size_t proj = 0; proj < 2; ++proj)
      for (size_t n = 0; n < L; ++n)
        for (size_t b = 0; b < 2; ++b) from[tl.gu_scales + (g * 2 * L + proj * L + n) * 2 + b] = f.lay.gu_scales + (g * 2 * I + proj * I + S + n) * 2 + b;
  // down codes, 16 bytes per (k pair, output tile): the card's k is the expert's S + k; the card keeps P-k pieces,
  // the expert 128-k blocks
  for (size_t kl = 0; kl < L; kl += 2)
    for (size_t t = 0; t < tiles; ++t)
      for (size_t lane = 0; lane < kTile; ++lane)
        from[tl.dn_codes + ((kl / P) * tiles + t) * (P * 8) + (kl % P) / 2 * kTile + lane] =
            f.lay.dn_codes + (((S + kl) / kGroup) * tiles + t) * 1024 + ((S + kl) % kGroup) / 2 * kTile + lane;
  // down scales, an fp16 row per 128-k group: the card's row of its k is that group's, counted from its first group
  for (size_t kl = 0; kl < L; ++kl)
    for (size_t b = 0; b < H * 2; ++b) from[tl.dn_scales + ((S + kl) / kGroup - S / kGroup) * H * 2 + b] = f.lay.dn_scales + ((S + kl) / kGroup) * H * 2 + b;
  return from;
}

void test_cut(const FullBlob &f, const CardSpans &spans) {
  const std::string who = std::to_string(f.inter) + " columns as " + text(spans);
  std::vector<int> taken(f.bytes.size(), 0);  // how many card blobs each byte of the full blob landed in
  for (int c = 0; c < spans.cards; ++c) {
    const CardSpan span = spans[c];
    size_t stride = 0;
    const k::MoeBlobLayout tl = k::moe_tp_layout(f.hidden, f.inter, span, &stride);
    const size_t content = k::moe_tp_content_bytes(tl, f.hidden, span);
    const std::vector<size_t> from = origins(f, span, tl, stride);
    size_t defined = 0, wrong = 0, touched_padding = 0;
    for (const uint8_t fill : {uint8_t{0x00}, uint8_t{0xFF}}) {  // two fills: an unwritten byte cannot match both
      std::vector<uint8_t> cut(stride, fill);
      k::moe_split_tp(f.lay, f.hidden, f.inter, span, f.bytes.data(), tl, cut.data());
      for (size_t i = 0; i < stride; ++i) {
        if (from[i] == kNowhere) touched_padding += cut[i] != fill;
        else wrong += cut[i] != f.bytes[from[i]];
      }
    }
    for (size_t i = 0; i < stride; ++i) {
      if (from[i] == kNowhere) continue;
      ++defined;
      ++taken[from[i]];
    }
    CHECK(wrong == 0 && touched_padding == 0, "%s, card %d: %zu bytes differ from the definition, %zu padding bytes written", who.c_str(), c, wrong, touched_padding);
    CHECK(defined == content && stride == (content + 1023) / 1024 * 1024 && stride == k::moe_tp_stride(f.hidden, f.inter, span),
          "%s, card %d: the definition covers %zu bytes, the content is %zu, the stride %zu", who.c_str(), c, defined, content, stride);
  }
  size_t not_once = 0, rows_unheld = 0;
  for (size_t i = f.lay.gu_codes; i < f.lay.gu_codes + static_cast<size_t>(f.hidden) * f.inter; ++i) not_once += taken[i] != 1;
  for (size_t i = f.lay.dn_codes; i < f.lay.dn_codes + static_cast<size_t>(f.hidden) * f.inter / 2; ++i) not_once += taken[i] != 1;
  for (size_t i = f.lay.gu_scales; i < f.lay.gu_scales + static_cast<size_t>(f.hidden / kGroup) * 2 * f.inter * 2; ++i) not_once += taken[i] != 1;
  for (size_t i = f.lay.dn_scales; i < f.bytes.size(); ++i) {  // a scale row is held by every card whose span touches its group
    const int group = static_cast<int>((i - f.lay.dn_scales) / (static_cast<size_t>(f.hidden) * 2));
    int touching = 0;
    for (int c = 0; c < spans.cards; ++c) touching += spans[c].start / kGroup <= group && group <= (spans[c].end() - 1) / kGroup;
    rows_unheld += taken[i] != touching;
  }
  CHECK(not_once == 0 && rows_unheld == 0, "%s: %zu code / gate|up scale bytes not in exactly one card's blob, %zu down scale bytes not in every touching card's",
        who.c_str(), not_once, rows_unheld);
}

void test_int4() {
  // the layout's offsets and the shipped sizes (hidden 2,560 x 640 columns; hidden 2,048 x 512)
  size_t stride = 0;
  const k::MoeBlobLayout lay = k::moe_tp_layout(2560, 640, {320, 320}, &stride);
  CHECK(lay.gu_codes == 0 && lay.dn_codes == 2560u * 320 && lay.gu_scales == lay.dn_codes + 320u * 2560 / 2 && lay.dn_scales == lay.gu_scales + 20u * 2 * 320 * 2,
        "the layout's sections follow each other: codes, codes, scales, scales");
  CHECK(stride == 1269760 && k::moe_tp_stride(2560, 640, {0, 320}) == 1269760 && k::moe_tp_stride(2560, 640, {160, 160}) == 637952,
        "640 columns: 1,269,760 bytes for either half, 637,952 for a quarter (got %zu)", stride);
  CHECK(k::moe_tp_stride(2560, 640, {0, 384}) == 1520640 && k::moe_tp_stride(2560, 640, {384, 256}) == 1013760 && k::moe_tp_stride(2560, 640, {0, 448}) == 1776640 &&
            k::moe_tp_stride(2560, 640, {448, 192}) == 762880,
        "640 columns unevenly: 384 + 256 = 1,520,640 + 1,013,760 bytes, 448 + 192 = 1,776,640 + 762,880");
  CHECK(k::moe_tp_stride(2048, 512, {0, 256}) == 811008 && k::moe_tp_stride(2048, 512, {256, 256}) == 811008, "512 columns: 811,008 bytes for either half");
  bool refused = false;
  try {
    (void)k::moe_tp_layout(2560, 640, {0, 208}, nullptr);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  CHECK(refused, "a 208-column span is not a blob (32-column pieces)");

  std::mt19937 rng(4343);
  const FullBlob f640 = make_full(256, 640, rng), f512 = make_full(256, 512, rng);
  test_cut(f640, k::moe_even_spans(640, 1));
  test_cut(f640, k::moe_even_spans(640, 2));
  test_cut(f640, k::moe_even_spans(640, 4));
  test_cut(f640, table({{0, 384}, {384, 256}}));
  test_cut(f640, table({{0, 448}, {448, 192}}));
  test_cut(f640, table({{0, 256}, {256, 384}}));
  test_cut(f640, table({{0, 352}, {352, 288}}));  // 32-column pieces on both cards
  test_cut(f512, k::moe_even_spans(512, 2));
  test_cut(f512, k::moe_even_spans(512, 4));
  test_cut(f512, table({{0, 128}, {128, 384}}));
}

// ---- the FP8 blob ----------------------------------------------------------------------------------------------------

struct Fp8Tensors {
  int hidden = 0, inter = 0;
  std::vector<uint8_t> gate, up, down;      // [inter][hidden], [inter][hidden], [hidden][inter]
  std::vector<float> gate_s, up_s, down_s;  // [inter / 128][hidden / 128] twice, [hidden / 128][inter / 128]
  k::Fp8ExpertSrc view() const { return {gate.data(), up.data(), down.data(), gate_s.data(), up_s.data(), down_s.data()}; }
};
Fp8Tensors make_fp8(int hidden, int inter, std::mt19937 &rng) {
  Fp8Tensors t;
  t.hidden = hidden, t.inter = inter;
  const size_t cells = static_cast<size_t>(hidden) * inter, blocks = cells / (kGroup * kGroup);
  t.gate = random_bytes(cells, rng), t.up = random_bytes(cells, rng), t.down = random_bytes(cells, rng);
  for (auto *s : {&t.gate_s, &t.up_s, &t.down_s}) {
    s->resize(blocks);
    for (auto &v : *s) v = static_cast<float>(rng() % 100000) + 1.f;  // distinct enough to tell blocks apart
  }
  return t;
}

// A card's blob from fp8_experts.hpp's definition, element by element; `read` counts how often each source element
// was taken (codes: gate, up, down; then the three scale tensors).
struct Fp8Reads {
  std::vector<int> gate, up, down, gate_s, up_s, down_s;
};
std::vector<uint8_t> fp8_blob_by_definition(const Fp8Tensors &t, const k::Fp8ExpertLayout &lay, Fp8Reads &read) {
  const int H = t.hidden, I = t.inter, S = lay.span.start, L = lay.span.len, HB = H / kGroup, IB = I / kGroup, CB = L / kGroup, TI = L / kTile, T = H / kTile;
  auto in_block = [](int kk, int lane) { return static_cast<size_t>(kk / 16) * 256 + static_cast<size_t>(kk % 16 / 2) * 32 + lane * 2 + (kk & 1); };
  std::vector<uint8_t> blob(lay.stride, 0);
  for (int col = 0; col < L; ++col)  // gate and up: the card's column is the expert's S + col; k runs over hidden
    for (int kk = 0; kk < H; ++kk) {
      const size_t src = static_cast<size_t>(S + col) * H + kk, block = static_cast<size_t>(kk / kGroup) * 2 * TI + col / kTile;
      blob[lay.gu_codes + block * k::kFp8TileBytes + in_block(kk % kGroup, col % kTile)] = t.gate[src];
      blob[lay.gu_codes + (block + TI) * k::kFp8TileBytes + in_block(kk % kGroup, col % kTile)] = t.up[src];
      ++read.gate[src], ++read.up[src];
    }
  for (int n = 0; n < H; ++n)  // down: output column n; the card's k is the expert's S + k
    for (int kl = 0; kl < L; ++kl) {
      const size_t src = static_cast<size_t>(n) * I + S + kl;
      blob[lay.dn_codes + (static_cast<size_t>(kl / kGroup) * T + n / kTile) * k::kFp8TileBytes + in_block(kl % kGroup, n % kTile)] = t.down[src];
      ++read.down[src];
    }
  auto *gs = reinterpret_cast<float *>(blob.data() + lay.gu_scales);
  auto *ds = reinterpret_cast<float *>(blob.data() + lay.dn_scales);
  for (int g = 0; g < HB; ++g)
    for (int b = 0; b < CB; ++b) {
      const size_t src = static_cast<size_t>(S / kGroup + b) * HB + g;
      gs[static_cast<size_t>(g) * 2 * CB + b] = t.gate_s[src], gs[static_cast<size_t>(g) * 2 * CB + CB + b] = t.up_s[src];
      ds[static_cast<size_t>(b) * HB + g] = t.down_s[static_cast<size_t>(g) * IB + S / kGroup + b];
      ++read.gate_s[src], ++read.up_s[src], ++read.down_s[static_cast<size_t>(g) * IB + S / kGroup + b];
    }
  return blob;
}

void test_fp8_cut(const Fp8Tensors &t, const CardSpans &spans) {
  const std::string who = "FP8, " + std::to_string(t.inter) + " columns as " + text(spans);
  Fp8Reads read{std::vector<int>(t.gate.size()), std::vector<int>(t.up.size()), std::vector<int>(t.down.size()),
                std::vector<int>(t.gate_s.size()), std::vector<int>(t.up_s.size()), std::vector<int>(t.down_s.size())};
  for (int c = 0; c < spans.cards; ++c) {
    const k::Fp8ExpertLayout lay = k::fp8_expert_layout(t.hidden, t.inter, spans[c]);
    const size_t H = static_cast<size_t>(t.hidden), L = static_cast<size_t>(spans[c].len);
    CHECK(lay.gu_codes == 0 && lay.dn_codes == H * 2 * L && lay.gu_scales == lay.dn_codes + L * H && lay.bytes == lay.dn_scales + (L / kGroup) * (H / kGroup) * 4 &&
              lay.stride == (lay.bytes + 1023) / 1024 * 1024,
          "%s, card %d: the layout's sections", who.c_str(), c);
    const std::vector<uint8_t> want = fp8_blob_by_definition(t, lay, read);
    std::vector<uint8_t> got(lay.stride, 0xA5);
    k::fp8_pack_expert(lay, t.view(), got.data());
    CHECK(got == want, "%s, card %d: the packed blob is the definition's, byte for byte (padding zeroed)", who.c_str(), c);
  }
  size_t not_once = 0;
  for (const auto *counts : {&read.gate, &read.up, &read.down, &read.gate_s, &read.up_s, &read.down_s})
    for (const int n : *counts) not_once += n != 1;
  CHECK(not_once == 0, "%s: %zu source codes or scales not in exactly one card's blob", who.c_str(), not_once);
}

void test_fp8() {
  CHECK(k::fp8_expert_layout(2048, 512, {0, 256}).stride == k::fp8_expert_layout(2048, 512, {256, 256}).stride, "FP8: the two halves of 512 columns are one size");
  bool refused = false;
  try {
    (void)k::fp8_expert_layout(2048, 512, {0, 192});
  } catch (const std::invalid_argument &e) {
    refused = std::string(e.what()).find("128-column pieces") != std::string::npos;
  }
  CHECK(refused, "FP8: a 192-column span cuts a scale block and is refused, naming the piece");
  std::mt19937 rng(8128);
  const Fp8Tensors t = make_fp8(256, 512, rng);
  test_fp8_cut(t, k::moe_even_spans(512, 1));
  test_fp8_cut(t, k::moe_even_spans(512, 2));
  test_fp8_cut(t, k::moe_even_spans(512, 4));
  test_fp8_cut(t, table({{0, 128}, {128, 384}}));
  test_fp8_cut(t, table({{0, 384}, {384, 128}}));
}

}  // namespace

int main() {
  test_spans();
  test_int4();
  test_fp8();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
