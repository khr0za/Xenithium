// Xenithium · gate launch-shapes: the launch-shape choices the kernels make from the launch profile, as pure host
// functions (kernels/gemm/w4_decode_body.hpp, kernels/residual/hc_up_mix_body.hpp,
// kernels/linear_attention/gdn_ab_block.hpp), on the profiles of the four cards.
// Written for this engine. Host only. Pins, per shipped preset and card count, which W4 decode launches a B70 runs in
// the packed body (two tiles a thread): the dense 27B's one-card gate | up in prompt calls of <= 32 rows (2,176
// threads at the auto split) and the int4 draft-vocabulary head at two cards (3,076), nothing else; a new model or
// split that crosses 2,048 threads on a B70 fails here until it is measured and added. Then the 20 / 16-core packing of
// the 27B's and Flash-Next's launches (the shapes the packed forms were measured on), the 9-16-row H16 / C16 rule, the
// HC up-mix's body, the GDN a | b block thresholds and the form of one sequence's 9-16-row GDN core step.
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/qsa_score_form.hpp"
#include "xenithium/kernels/gemm/w4_decode_body.hpp"
#include "xenithium/kernels/linear_attention/gdn_ab_block.hpp"
#include "xenithium/kernels/linear_attention/gdn_core16_form.hpp"
#include "xenithium/kernels/linear_attention/gdn_scan_stage.hpp"
#include "xenithium/kernels/linear_attention/gdn_tree8_save.hpp"
#include "xenithium/kernels/residual/hc_up_mix_body.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/rt/launch_rules.hpp"
#include "xenithium/rt/occupancy.hpp"
#include "xenithium/util/cards.hpp"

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

namespace k = xenithium::kernels;
namespace rt = xenithium::rt;

rt::LaunchProfile profile(const char *key) { return rt::derive(*xenithium::util::card_by_key(key)); }

// A W4 decode launch of a shipped preset: the matrix per card and the k-split target its arch passes.
struct ShippedW4 {
  const char *what;
  int n, k;
  bool swiglu;
  int ksplit_items;  // the target of the auto split
};

constexpr int kAuto = k::kW4MinWorkItems;
constexpr int kGateUpItemsOneCard = 16384;  // qwen35: the one-card decode gate | up target (Model::kGateUpItemsTp1)
constexpr int kDraftVocabRows = 98304 + 128;  // serve::Options::draft_vocab's default + the 128 rows at the first eos

int ksplit_of(const ShippedW4 &m) { return k::w4a16_ksplit_for(m.n, m.k, m.ksplit_items); }

// The rows 1..32 at which the launch takes the packed body on profile p.
std::vector<int> packed_rows(const rt::LaunchProfile &p, const ShippedW4 &m) {
  std::vector<int> out;
  for (int rows = 1; rows <= k::kStepRows32; ++rows)
    if (k::w4_decode_body(p, {.rows = rows, .n = m.n, .k = m.k, .ksplit = ksplit_of(m), .swiglu = m.swiglu}) == k::W4DecodeBody::packed)
      out.push_back(rows);
  return out;
}

std::string rows_text(const std::vector<int> &rows) {
  std::string s;
  for (int r : rows) s += (s.empty() ? "" : ",") + std::to_string(r);
  return s.empty() ? "none" : s;
}

// The dense 27B family (qwen38-27b, qwen38-27b-intel at one and two cards, swift15-27b-int4-baked-qsa at two): hidden
// 5,120, intermediate 17,408, attention q|gate|k|v 14,336 and o 6,144, GDN qkvz 16,384 and out 6,144; decode at the
// arch's splits, prompt calls of <= 32 rows (XEN_PREFILL_SHORT) at the auto split; the int4 draft-vocabulary head where
// the checkpoint has an int4 lm_head (swift15-27b-int4-baked). flint and Nanbeige run affine / zero-point int4: no
// packed body. Flash-Next runs no W4 decode GEMM on its served path.
std::vector<ShippedW4> dense27b(int cards, bool int4_head) {
  const int t = cards;
  std::vector<ShippedW4> m = {
      {"attention q|gate|k|v", 14336 / t, 5120, false, kAuto},
      {"attention o", 5120, 6144 / t, false, kAuto},
      {"GDN qkvz", 16384 / t, 5120, false, kAuto},
      {"GDN out", 5120, 6144 / t, false, kAuto},
      {"MLP gate|up, decode", 2 * 17408 / t, 5120, true, t == 1 ? kGateUpItemsOneCard : kAuto},
      {"MLP gate|up, prompt call", 2 * 17408 / t, 5120, true, kAuto},
      {"MLP down", 5120, 17408 / t, false, kAuto},
  };
  if (int4_head) m.push_back({"draft-vocabulary head (int4)", kDraftVocabRows / t, 5120, false, kAuto});
  return m;
}

void check_shipped_on_b70() {
  const rt::LaunchProfile b70 = profile("b70");
  struct Preset {
    const char *name;
    int cards;
    bool int4_head;
  };
  for (const Preset &p : {Preset{"qwen38-27b / -intel", 1, false}, Preset{"qwen38-27b / -intel", 2, false}, Preset{"swift15-27b-int4-baked-qsa", 2, true}})
    for (const ShippedW4 &m : dense27b(p.cards, p.int4_head)) {
      std::string want = "none";
      if (p.cards == 1 && std::string(m.what) == "MLP gate|up, prompt call") want = "1,2,3,4,9,10,11,12";  // 2,176 threads
      if (std::string(m.what) == "draft-vocabulary head (int4)") want = "1,2,5,6,7,8,9,10,11,12";  // 3,076 threads
      const std::string got = rows_text(packed_rows(b70, m));
      CHECK(got == want, "B70, %s at %d card(s), %s (n %d, k %d, split %d): packed at rows %s, pinned %s", p.name, p.cards, m.what, m.n, m.k, ksplit_of(m),
            got.c_str(), want.c_str());
    }
}

void check_27b_at_fewer_cores() {
  // The 27B at two cards: gate | up 1,088 threads (split 1), down / o / out 1,280 (split 4), q|gate|k|v 1,792 (split 4).
  const std::vector<ShippedW4> m = dense27b(2, false);
  const rt::LaunchProfile b65 = profile("b65"), b50 = profile("b50");
  CHECK(rows_text(packed_rows(b65, m[0])) == "1,2,5,6,7,8,9,10,11,12", "20 cores: q|gate|k|v (1,792 threads) packed, got %s",
        rows_text(packed_rows(b65, m[0])).c_str());
  // 1-8 rows pack only while the one-tile launch's second wave would be at most 60 % full; 9-12 rows up to two waves
  CHECK(rows_text(packed_rows(b50, m[0])) == "9,10,11,12", "16 cores: q|gate|k|v (1,792 threads, 1.75 waves) packed at 9-12 rows only, got %s",
        rows_text(packed_rows(b50, m[0])).c_str());
  const std::vector<ShippedW4> one = dense27b(1, false);
  CHECK(rows_text(packed_rows(b65, one[5])) == "9,10,11,12", "20 cores: the one-card gate | up prompt call (2,176 threads, 1.7 waves) at 9-12 rows only, got %s",
        rows_text(packed_rows(b65, one[5])).c_str());
  CHECK(k::w4_short_rows_pack(profile("b70"), 3076) && !k::w4_short_rows_pack(profile("b70"), 3277) && k::w4_short_rows_pack(b65, 2048) &&
            !k::w4_short_rows_pack(b65, 2049),
        "the 60 %% second-wave bound: 3,276 threads on 2,048 slots, 2,048 on 1,280");
  CHECK(rows_text(packed_rows(b65, m[5])) == "none" && rows_text(packed_rows(b65, m[6])) == "none", "20 cores: gate | up (1,088) and down (1,280) fit");
  CHECK(rows_text(packed_rows(b50, m[5])) == "1,2,3,4,9,10,11,12", "16 cores: gate | up packed at 1-4 and 9-12 rows, got %s",
        rows_text(packed_rows(b50, m[5])).c_str());
  CHECK(rows_text(packed_rows(b50, m[6])) == "1,2,5,6,7,8,9,10,11,12", "16 cores: down packed at 1-2, 5-8, 9-12 rows (not 3-4: no gain), got %s",
        rows_text(packed_rows(b50, m[6])).c_str());
  // 9-16 rows, plain: two 8-row halves where both fit one wave (2 x threads <= slots), else C16 (packed where it pays).
  const rt::LaunchProfile b70 = profile("b70");
  const k::W4DecodeCall qkvz16{.rows = 16, .n = 8192, .k = 5120, .ksplit = 2};  // 512 tiles x 2 = 1,024 threads
  CHECK(k::w4_decode_body(b70, qkvz16) == k::W4DecodeBody::halves16 && k::w4_decode_body(b65, qkvz16) == k::W4DecodeBody::one_tile,
        "16 rows of 1,024 threads: H16 on 2,048 slots, C16 on 1,280");
  CHECK(k::w4_decode_body(b70, {.rows = 16, .n = 8192, .k = 5120, .ksplit = 2, .swiglu = true}) == k::W4DecodeBody::one_tile, "gate | up has no H16 body");
  CHECK(k::w4_launched_ksplit(3, 5120) == 2 && k::w4_launched_ksplit(16, 1024) == 8 && k::w4_launched_ksplit(12, 5120) == 8, "launched splits");
  CHECK(k::w4_decode_body(b50, {.rows = 1, .n = 17408, .k = 5120, .ksplit = 8}) == k::W4DecodeBody::one_tile, "no packed body above split 4");
}

void check_hc_up_mix() {
  // Flash-Next's up-mix: 2,560 hidden / 16 columns x 4 streams x split 2 = 1,280 threads, on every card count.
  const k::HcUpMixCall c{.rows = 1, .hidden = 2560, .ksplit = k::kHcUpMixKSplit};
  CHECK(k::hc_up_mix_threads(c) == 1280, "1,280 threads");
  CHECK(k::hc_up_mix_body(profile("b70"), c) == k::HcUpMixBody::one_tile && k::hc_up_mix_body(profile("b65"), c) == k::HcUpMixBody::one_tile,
        "the B70 and 20 cores run one tile a work-group");
  CHECK(k::hc_up_mix_body(profile("b50"), c) == k::HcUpMixBody::packed &&
            k::hc_up_mix_body(profile("b50"), {.rows = 8, .hidden = 2560, .ksplit = 2}) == k::HcUpMixBody::packed &&
            k::hc_up_mix_body(profile("b50"), {.rows = 9, .hidden = 2560, .ksplit = 2}) == k::HcUpMixBody::one_tile &&
            k::hc_up_mix_body(profile("b50"), {.rows = 1, .hidden = 2560, .ksplit = 4}) == k::HcUpMixBody::one_tile,
        "16 cores: packed at 1-8 rows and the default split only");
  // Qwen4-35B-A3B's up-mix (hidden 2048, lowrank 256): the shared A operand on the 16- and 32-row shapes only, at the
  // default split; Flash-Next's lowrank 320 does not fit the parts' region and keeps one tile a work-group.
  const auto q4 = [](int rows, int ksplit, int lowrank) { return k::HcUpMixCall{.rows = rows, .hidden = 2048, .ksplit = ksplit, .lowrank = lowrank}; };
  CHECK(k::kHcUpMixSharedAMaxLowrank == 256, "the shared A operand: lowrank 256 at most");
  CHECK(k::hc_up_mix_body(profile("b70"), q4(8, 2, 256)) == k::HcUpMixBody::one_tile &&
            k::hc_up_mix_body(profile("b70"), q4(9, 2, 256)) == k::HcUpMixBody::shared_a &&
            k::hc_up_mix_body(profile("b70"), q4(32, 2, 256)) == k::HcUpMixBody::shared_a &&
            k::hc_up_mix_body(profile("b70"), q4(32, 4, 256)) == k::HcUpMixBody::one_tile &&
            k::hc_up_mix_body(profile("b70"), q4(32, 2, 320)) == k::HcUpMixBody::one_tile &&
            k::hc_up_mix_body(profile("b70"), q4(32, 2, 0)) == k::HcUpMixBody::one_tile,
        "the shared A operand from 9 rows, at the default split and lowrank <= 256 only");
}

void check_gdn_ab() {
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b50 = profile("b50");
  using B = k::GdnAbBlock;
  CHECK(k::gdn_ab_threads(B::one_row, 192, 24) == 2304 && k::gdn_ab_threads(B::four_rows, 192, 24) == 576 &&
            k::gdn_ab_threads(B::big, 193, 24) == 150,
        "one thread per block of rows x a | b dots (24 v heads = 48 dots a row)");
  // The smallest block whose launch fits one wave of the slots: the edges at 24 v heads a card (the 27B at two cards,
  // Flash-Next at two) are 170 / 680 rows on a B70, 106 / 424 on 20 cores, 85 / 340 on 16.
  CHECK(k::gdn_ab_block(b70, 170, 24) == B::one_row && k::gdn_ab_block(b70, 171, 24) == B::four_rows &&
            k::gdn_ab_block(b70, 680, 24) == B::four_rows && k::gdn_ab_block(b70, 681, 24) == B::big,
        "B70, 24 heads: 1x4 to 170 rows, 4x4 to 680, then 8x8");
  CHECK(k::gdn_ab_block(b65, 106, 24) == B::one_row && k::gdn_ab_block(b65, 107, 24) == B::four_rows &&
            k::gdn_ab_block(b65, 424, 24) == B::four_rows && k::gdn_ab_block(b65, 425, 24) == B::big,
        "20 cores, 24 heads: 1x4 to 106 rows, 4x4 to 424, then 8x8");
  CHECK(k::gdn_ab_block(b50, 85, 24) == B::one_row && k::gdn_ab_block(b50, 86, 24) == B::four_rows &&
            k::gdn_ab_block(b50, 340, 24) == B::four_rows && k::gdn_ab_block(b50, 341, 24) == B::big,
        "16 cores, 24 heads: 1x4 to 85 rows, 4x4 to 340, then 8x8");
  CHECK(k::gdn_ab_block(b70, 85, 48) == B::one_row && k::gdn_ab_block(b70, 128, 48) == B::four_rows &&
            k::gdn_ab_block(b70, 341, 48) == B::big && k::gdn_ab_block(b50, 192, 48) == B::big,
        "48 heads (one card): 4x4 from 86 rows, 8x8 from 341 on a B70; 8x8 at 192 rows on 16 cores");
  // Flash-Next at four cards: 12 heads never take 8x8; 1x4 while it fits (341 / 213 / 170 rows), then 4x4.
  CHECK(k::gdn_ab_block(b70, 256, 12) == B::one_row && k::gdn_ab_block(b70, 341, 12) == B::one_row &&
            k::gdn_ab_block(b70, 342, 12) == B::four_rows && k::gdn_ab_block(b70, 4096, 12) == B::four_rows &&
            k::gdn_ab_block(b65, 213, 12) == B::one_row && k::gdn_ab_block(b65, 214, 12) == B::four_rows &&
            k::gdn_ab_block(b50, 170, 12) == B::one_row && k::gdn_ab_block(b50, 171, 12) == B::four_rows,
        "12 heads: 1x4 to 341 / 213 / 170 rows, then 4x4");
  // Decode steps (at most 32 rows on the 27B, 128 on Flash-Next at four cards) keep 1x4 on a B70.
  CHECK(k::gdn_ab_block(b70, 32, 24) == B::one_row && k::gdn_ab_block(b70, 128, 12) == B::one_row && k::gdn_ab_block(b70, 100, 6) == B::one_dot,
        "decode steps run 1x4 on a B70; heads not a multiple of 4: 1x1");
  CHECK(k::gdn_ab_block_fits(B::big, 24) && !k::gdn_ab_block_fits(B::big, 12) && !k::gdn_ab_block_fits(B::one_row, 6),
        "a block fits the heads it divides");
}

void check_occupancy() {
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b50 = profile("b50");
  CHECK(b70.slm_bytes_per_core == 128 * 1024 && b65.slm_bytes_per_core == 128 * 1024, "128 KiB of SLM a core on every Xe2 card");
  CHECK(rt::thread_slots_per_core(b70, rt::Grf::k128) == 64 && rt::thread_slots_per_core(b70, rt::Grf::k256) == 32 &&
            rt::thread_slots_per_core(b50, rt::Grf::k128) == 64,
        "64 threads a core at 128 GRF, 32 at 256");
  const rt::GroupFootprint wide{.threads = 16, .slm_bytes = 80 * 1024, .grf = rt::Grf::k256}, narrow{.threads = 16, .slm_bytes = 64 * 1024, .grf = rt::Grf::k256};
  CHECK(rt::groups_per_core(b70, wide) == 1 && rt::groups_per_core(b70, narrow) == 2, "80 KB: one group a core (SLM), 64 KB: two (SLM and threads)");
  CHECK(rt::groups_per_core(b70, {.threads = 1}) == 64 && rt::groups_per_core(b70, {.threads = 64}) == 1 && rt::groups_per_core(b70, {.threads = 65}) == 0 &&
            rt::groups_per_core(b70, {.threads = 1, .slm_bytes = 129 * 1024}) == 0,
        "one-thread groups: 64 a core; a group larger than a core fits none");
  CHECK(rt::waves(b70, {.group = wide, .groups = 32}) == 1 && rt::waves(b70, {.group = wide, .groups = 33}) == 2 &&
            rt::waves(b65, {.group = wide, .groups = 32}) == 2 && rt::waves(b65, {.group = narrow, .groups = 32}) == 1 &&
            rt::waves(b70, {.group = {.threads = 65}, .groups = 1}) == rt::kNoWaveFits,
        "waves: 32 groups of 80 KB in one wave on 32 cores, two on 20; 64 KB groups in one on 20");
}

void check_gdn_scan_stage() {
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b50 = profile("b50");
  using S = k::GdnScanStage;
  // The models' value heads a card: Qwen4-35B-A3B 32, the dense 27B and Flash-Next 48 (one card), 24 at two cards, 12 at four.
  CHECK(k::gdn_scan_stage(b70, 32) == S::slm80 && k::gdn_scan_stage(b70, 24) == S::slm80 && k::gdn_scan_stage(b70, 12) == S::slm80,
        "B70: 32 heads or fewer fit one wave at 80 KB: the form the kernel was tuned with");
  CHECK(k::gdn_scan_stage(b70, 33) == S::slm64 && k::gdn_scan_stage(b70, 48) == S::slm64 && k::gdn_scan_stage(b70, 64) == S::slm64 &&
            k::gdn_scan_stage(b70, 65) == S::slm64,
        "B70: 33-64 heads take one wave at 64 KB instead of two at 80 KB; 65 heads two instead of three");
  CHECK(k::gdn_scan_stage(b65, 20) == S::slm80 && k::gdn_scan_stage(b65, 21) == S::slm64 && k::gdn_scan_stage(b65, 32) == S::slm64 &&
            k::gdn_scan_stage(b65, 12) == S::slm80,
        "20 cores: 64 KB from 21 heads (Qwen4-35B-A3B at one card: one wave instead of two)");
  CHECK(k::gdn_scan_stage(b50, 16) == S::slm80 && k::gdn_scan_stage(b50, 17) == S::slm64 && k::gdn_scan_stage(b50, 48) == S::slm64,
        "16 cores: 64 KB from 17 heads");
  rt::LaunchProfile forced = b70;
  forced.forced = rt::parse_launch_forms("gdn-scan-stage=slm64");
  CHECK(k::gdn_scan_stage(forced, 32) == S::slm64, "XEN_LAUNCH_FORMS forces the 64 KB form where the rule keeps 80 KB");
  forced.forced = rt::parse_launch_forms("gdn-scan-stage=slm80");
  CHECK(k::gdn_scan_stage(forced, 48) == S::slm80, "and the 80 KB form where the rule takes 64 KB");
}

void check_qsa_score_form() {
  using F = k::QsaScoreForm;
  // One 4,096-row chunk's score launches of Qwen4-35B-A3B at one card (a segment, 4-row groups, work-groups along the
  // blocks): 256 rows at 4-8K tokens, and 64 rows at 16-20K, where the score buffer of a 32K load holds 64 rows.
  constexpr k::QsaScoreCall early{.segments = 1, .row_groups = 64, .block_groups = 8}, late{.segments = 1, .row_groups = 16, .block_groups = 5};
  CHECK(k::qsa_score_form(profile("b70"), early) == F::quad && k::qsa_score_form(profile("b70"), late) == F::per_group,
        "B70: quads where per group takes 4 waves (512 groups of 16 threads), per group at 80 groups (under one wave)");
  constexpr k::QsaScoreCall b65_only{.segments = 1, .row_groups = 16, .block_groups = 6};  // 96 groups
  CHECK(k::qsa_score_form(profile("b65"), b65_only) == F::quad && k::qsa_score_form(profile("b70"), b65_only) == F::per_group,
        "96 per-group work-groups: two waves on 20 cores (80 a wave) take the quads, one on 32 cores (128) does not");
  CHECK(k::qsa_score_form(profile("b65"), late) == F::per_group && k::qsa_score_form(profile("b50"), late) == F::quad,
        "80 per-group work-groups: one wave on 20 cores, two on 16 cores (64 a wave)");
  rt::LaunchProfile forced = profile("b65");
  forced.forced = rt::parse_launch_forms("qsa-score=group,gdn-scan-stage=slm80");
  CHECK(k::qsa_score_form(forced, early) == F::per_group && k::gdn_scan_stage(forced, 32) == k::GdnScanStage::slm80,
        "XEN_LAUNCH_FORMS forces per group and, in the same text, the 80 KB staging");
}

void check_gdn_core16_form() {
  using F = k::GdnCore16Form;
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b60 = profile("b60"), b50 = profile("b50");
  // One sequence's 16-row tree after an 8-row replay: the 27B at two cards (24 value heads), at one card (48), Flash-Next
  // at four (12).
  constexpr auto one = [](int v_heads, int seg_rows = 16, int replay = 8, int segments = 1) {
    return k::GdnCore16Call{.v_heads = v_heads, .segments = segments, .seg_rows = seg_rows, .replay_max = replay};
  };
  CHECK(k::gdn_core16_form(b70, one(24)) == F::wide && k::gdn_core16_form(b70, one(48)) == F::wide && k::gdn_core16_form(b70, one(12)) == F::wide,
        "B70: the 16-row core at every head count (the two calls measured slower or mixed there)");
  CHECK(k::gdn_core16_form(b65, one(24)) == F::rows8x2 && k::gdn_core16_form(b60, one(24)) == F::rows8x2 && k::gdn_core16_form(b65, one(21)) == F::rows8x2 &&
            k::gdn_core16_form(b65, one(40)) == F::rows8x2,
        "20 cores: two 8-row calls at 21-40 heads (the 16-row core in two waves, a call in one)");
  CHECK(k::gdn_core16_form(b65, one(20)) == F::wide && k::gdn_core16_form(b65, one(41)) == F::wide && k::gdn_core16_form(b65, one(48)) == F::wide,
        "20 cores: wide at 20 heads (one wave either way) and from 41 (a call takes two waves)");
  CHECK(k::gdn_core16_form(b50, one(24)) == F::rows8x2 && k::gdn_core16_form(b50, one(16)) == F::wide && k::gdn_core16_form(b50, one(12)) == F::wide,
        "16 cores: two calls at 17-32 heads");
  CHECK(k::gdn_core16_form(b65, one(24, 8)) == F::wide && k::gdn_core16_form(b65, one(24, 16, 9)) == F::wide &&
            k::gdn_core16_form(b65, one(24, 16, 8, 2)) == F::wide && k::gdn_core16_form(b65, one(24, 9, 0)) == F::rows8x2,
        "only one sequence's 9-16 rows after at most 8 replayed rows: 8-row steps, 9-row replays and two sequences stay wide");
  rt::LaunchProfile forced = b70;
  forced.forced = rt::parse_launch_forms("gdn-core16=rows8x2");
  CHECK(k::gdn_core16_form(forced, one(24)) == F::rows8x2 && k::gdn_core16_form(forced, one(24, 16, 8, 2)) == F::wide,
        "XEN_LAUNCH_FORMS forces the two calls on a B70, on calls they can take only");
  forced = b65;
  forced.forced = rt::parse_launch_forms("gdn-core16=wide");
  CHECK(k::gdn_core16_form(forced, one(24)) == F::wide, "and the 16-row core where the rule takes the calls");
}

void check_gdn_tree8_save() {
  using F = k::GdnTree8Save;
  const rt::LaunchProfile b70 = profile("b70"), b65 = profile("b65"), b60 = profile("b60"), b50 = profile("b50");
  // 8-row tree steps: Flash-Next at four cards (12 value heads), the 27B at two (24) and one (48), 1-4 sequences a step.
  // The shared-memory form holds one work-group a core, tree_S two (32 threads each, 118 / 54 KiB).
  constexpr auto step = [](int v_heads, int seqs) { return k::GdnTree8Call{.v_heads = v_heads, .segments = seqs}; };
  CHECK(k::gdn_tree8_save(b70, step(12, 1)) == F::slm && k::gdn_tree8_save(b70, step(12, 2)) == F::slm && k::gdn_tree8_save(b70, step(24, 1)) == F::slm,
        "B70: shared memory up to 32 work-groups (one wave either way)");
  CHECK(k::gdn_tree8_save(b70, step(12, 3)) == F::tree_s && k::gdn_tree8_save(b70, step(12, 4)) == F::tree_s &&
            k::gdn_tree8_save(b70, step(24, 2)) == F::tree_s && k::gdn_tree8_save(b70, step(24, 4)) == F::tree_s &&
            k::gdn_tree8_save(b70, step(48, 1)) == F::tree_s && k::gdn_tree8_save(b70, step(48, 4)) == F::tree_s,
        "B70: tree_S from 33 work-groups (the 27B's 24 heads from two sequences, 48 heads always)");
  CHECK(k::gdn_tree8_save(b65, step(12, 1)) == F::slm && k::gdn_tree8_save(b60, step(12, 1)) == F::slm && k::gdn_tree8_save(b65, step(20, 1)) == F::slm,
        "20 cores: shared memory up to 20 work-groups");
  CHECK(k::gdn_tree8_save(b65, step(12, 2)) == F::tree_s && k::gdn_tree8_save(b65, step(24, 1)) == F::tree_s &&
            k::gdn_tree8_save(b60, step(24, 1)) == F::tree_s && k::gdn_tree8_save(b65, step(48, 4)) == F::tree_s,
        "20 cores: tree_S from 21 work-groups (the two-card 27B at one sequence too)");
  CHECK(k::gdn_tree8_save(b50, step(12, 1)) == F::slm && k::gdn_tree8_save(b50, step(16, 1)) == F::slm && k::gdn_tree8_save(b50, step(17, 1)) == F::tree_s &&
            k::gdn_tree8_save(b50, step(24, 1)) == F::tree_s,
        "16 cores: tree_S from 17 work-groups");
  rt::LaunchProfile forced = b70;
  forced.forced = rt::parse_launch_forms("gdn-tree8-save=tree-s");
  CHECK(k::gdn_tree8_save(forced, step(24, 1)) == F::tree_s, "XEN_LAUNCH_FORMS forces tree_S where the rule keeps shared memory");
  forced.forced = rt::parse_launch_forms("gdn-tree8-save=slm");
  CHECK(k::gdn_tree8_save(forced, step(48, 4)) == F::slm, "and shared memory where the rule takes tree_S");
}

}  // namespace

int main() {
  check_shipped_on_b70();
  check_27b_at_fewer_cores();
  check_hc_up_mix();
  check_gdn_ab();
  check_occupancy();
  check_gdn_scan_stage();
  check_qsa_score_form();
  check_gdn_core16_form();
  check_gdn_tree8_save();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
