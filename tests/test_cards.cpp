// Xenithium · gate cards: the Battlemage card table, identification, the XEN_EMU_CARD emulation (util/cards.hpp) and the
// launch profile (rt/launch_profile.hpp).
// Written for this engine. Host only: the PCI ids of the four Arc Pro cards, the name and cores + VRAM fallbacks (a B580
// stays unknown), the emulation's value set (one key for every card, or one per card), its refusals (a bigger card, an
// unknown key), the VRAM it hides (B60 on a B70: 8 GiB; B50: 16 GiB; B65: none), the cores and bandwidth it reports, the
// log line's wording, the plan card it budgets for; the profile each card derives (the B70's = the values the kernels
// were tuned with), a fabric's profile under the emulation, XEN_LAUNCH_PROFILE and unlike or unlisted cards, and the
// override's refusals; the search a refused --plan names its fitting slots and max context with
// (memory/largest_fitting.hpp), on each card's free memory.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/memory/largest_fitting.hpp"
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

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

// the module sizes zeDeviceGetMemoryProperties reports (rt:card_view's input): a B70's (30.30 GiB; sysman says
// 31.89), the others by the same ratio
constexpr uint64_t kB70Vram = 31027ull << 20;  // 30.30 GiB
constexpr uint64_t kB60Vram = 22835ull << 20;  // 22.30 GiB
constexpr uint64_t kB50Vram = 14643ull << 20;  // 14.30 GiB
constexpr uint64_t kB580Vram = 11635ull << 20;

// A device as card `card` of this process: what rt::card_view makes of XEN_EMU_CARD for the server's card `card`.
xenithium::util::CardView view(uint32_t pci_id, const char *name, int xe_cores, uint64_t vram_bytes, size_t card = 0) {
  namespace u = xenithium::util;
  return u::card_view(pci_id, name, xe_cores, vram_bytes, u::emu_card_key(u::emu_card_value(), card));
}

}  // namespace

int main() {
  namespace u = xenithium::util;
  const auto *b70 = u::card_by_key("b70"), *b65 = u::card_by_key("b65"), *b60 = u::card_by_key("b60"), *b50 = u::card_by_key("b50");
  CHECK(b70 && b65 && b60 && b50 && !u::card_by_key("b580") && !u::card_by_key("off"), "the four keys, nothing else");
  CHECK(b70->xe_cores == 32 && b65->xe_cores == 20 && b60->xe_cores == 20 && b50->xe_cores == 16, "Xe cores 32 / 20 / 20 / 16");
  CHECK(b70->vram_gb == 32 && b65->vram_gb == 32 && b60->vram_gb == 24 && b50->vram_gb == 16, "VRAM 32 / 32 / 24 / 16 GB");
  CHECK(b70->bw_gbs == 608 && b65->bw_gbs == 608 && b60->bw_gbs == 456 && b50->bw_gbs == 224, "bandwidth 608 / 608 / 456 / 224 GB/s");
  CHECK(b70->floor_gbs == 604 && b65->floor_gbs == 604 && b60->floor_gbs == 453, "read floors 604 / 604 / 453 (= 456 x 604 / 608)");
  CHECK(std::abs(b50->floor_gbs - 224.0 * 604 / 608) < 0.05, "B50 read floor %.1f = 224 x 604 / 608", b50->floor_gbs);
  CHECK(b70->free_gib == 31.85 && std::abs(b60->free_gib - (31.85 - 8)) < 1e-9, "free memory: the B70's measured 31.85, the B60 8 GiB less");
  CHECK(std::abs(b50->free_gib - (31.85 - 16)) < 1e-9 && std::abs(b50->l0_gib - (b70->l0_gib - 16)) < 1e-9, "B50 memory: the B70's figures, 16 GiB less");
  CHECK(b50->max_mhz == 2600 && b50->bus_bits == 128 && std::string(b50->die) == "BMG-G21" && !b50->measured, "B50: 2,600 MHz, 128-bit, G21, spec row");

  // identification: PCI id first
  CHECK(u::card_by_pci(0xe223) == b70 && u::card_by_pci(0xe222) == b65 && u::card_by_pci(0xe211) == b60 && u::card_by_pci(0xe212) == b50,
        "pci ids e223 / e222 / e211 / e212");
  CHECK(u::identify_card(0xe223, "Intel(R) Graphics [0xe223]", 32, kB70Vram).spec == b70, "a B70 whose driver reports no marketing name");
  CHECK(std::string(u::identify_card(0xe211, "x", 20, kB60Vram).how) == "pci id", "how = pci id");
  // then the driver's name (an id the table does not list)
  const auto byname = u::identify_card(0x1234, "Intel(R) Arc(TM) Pro B65 Graphics", 20, kB70Vram);
  CHECK(byname.spec == b65 && std::string(byname.how) == "name", "by name: Pro B65");
  CHECK(u::nominal_vram_gb(b65, 32530182144ull) == 32 && u::nominal_vram_gb(b60, 1) == 24 && u::nominal_vram_gb(nullptr, 32530182144ull) == 32 &&
            u::nominal_vram_gb(nullptr, 0) == 0,
        "nominal GB: the table's for a known card, else scaled from the driver's figure (a B65's 30.3 GiB = 32 GB)");
  CHECK(u::nominal_vram_gb(b70, 32530182144ull) == 32 && u::nominal_vram_gb(b70, kB70Vram) == 32 && u::nominal_vram_gb(nullptr, kB70Vram) == 32,
        "nominal GB: a B70 (the driver's 32530182144 bytes from a 2x B70 field run, and the module size) is 32 GB, known or scaled");
  CHECK(!u::identify_card(0x1234, "Intel(R) Arc(TM) Pro B605 Graphics", 20, kB70Vram).spec, "a name that only starts with a key is no match");
  // then cores + VRAM for an unlisted Battlemage id
  CHECK(u::identify_card(0xe220, "Intel(R) Graphics", 32, kB70Vram).spec == b70, "G31 id, 32 cores, 32 GB = B70");
  CHECK(u::identify_card(0xe221, "Intel(R) Graphics", 20, kB70Vram).spec == b65, "G31 id, 20 cores, 32 GB = B65");
  CHECK(u::identify_card(0xe210, "Intel(R) Graphics", 20, kB60Vram).spec == b60, "G21 id, 20 cores, 24 GB = B60");
  CHECK(u::identify_card(0xe215, "Intel(R) Graphics", 16, kB50Vram).spec == b50, "G21 id, 16 cores, 16 GB = B50");
  CHECK(!u::identify_card(0xe215, "Intel(R) Graphics", 16, 8ull << 30).spec, "16 cores with 8 GB is no card of the table");
  CHECK(u::identify_card(0x1234, "Intel(R) Arc(TM) Pro B50 Graphics", 16, kB50Vram).spec == b50, "by name: Pro B50");
  CHECK(!u::identify_card(0xe20b, "Intel(R) Arc(TM) B580 Graphics", 20, kB580Vram).spec, "a B580 (20 cores, 12 GB) stays unknown");
  CHECK(!u::identify_card(0x56a0, "Intel(R) Arc(TM) A770 Graphics", 32, 16ull << 30).spec, "not Battlemage: unknown");
  CHECK(std::string(u::battlemage_die(0xe223)) == "BMG-G31" && std::string(u::battlemage_die(0xe211)) == "BMG-G21" &&
            std::string(u::battlemage_die(0xe212)) == "BMG-G21" && !*u::battlemage_die(0x56a0),
        "die by id");

  // no emulation
  unsetenv("XEN_EMU_CARD");
  {
    const auto v = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram);
    CHECK(v.phys == b70 && !v.emu && v.cores == 32 && v.vram == kB70Vram && v.vram_cut == 0 && v.bw_gbs == 608, "B70 as itself");
    const std::string d = v.describe();
    CHECK(has(d, "Arc Pro B70 (BMG-G31, by pci id): 32 Xe cores, 30.3 GiB, 608 GB/s, 2,800 MHz"), "the log line: %s", d.c_str());
    CHECK(has(view(0xe20b, "B580", 20, kB580Vram).describe(), "unknown card"), "an unknown card says so");
    CHECK(&u::plan_card() == b70 || &u::plan_card() == b65 || &u::plan_card() == b60 || &u::plan_card() == b50, "plan card: a card of the table");
  }
  for (const char *off : {"", "off", "0", "none"}) {
    setenv("XEN_EMU_CARD", off, 1);
    CHECK(!u::smallest_emulated_card() && u::emu_card_valid(off) && !view(0xe223, "B70", 32, kB70Vram).emu, "XEN_EMU_CARD='%s' = off", off);
  }

  // B60 on a B70: 20 cores, 8 GiB hidden, 456 GB/s
  setenv("XEN_EMU_CARD", "b60", 1);
  {
    CHECK(u::smallest_emulated_card() == b60 && &u::plan_card() == b60, "b60: the emulated card, also for --plan");
    const auto v = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram);
    CHECK(v.phys == b70 && v.emu == b60 && v.cores == 20 && v.phys_cores == 32, "B60 on B70: 20 of 32 cores");
    CHECK(v.vram_cut == 8ull << 30 && v.vram == kB70Vram - (8ull << 30), "B60 on B70: 8 GiB hidden (%llu)", static_cast<unsigned long long>(v.vram_cut));
    CHECK(v.bw_gbs == 456, "B60 on B70: 456 GB/s");
    const std::string d = v.describe();
    CHECK(has(d, "emulating Arc Pro B60") && has(d, "launch shapes for 20 cores, 8.0 GiB of VRAM hidden") && has(d, "the other 12 cores still run") &&
              has(d, "bandwidth (456 GB/s)") && has(d, "clock (2,400 vs 2,800 MHz)"),
          "the emulation line names what is not emulated: %s", d.c_str());
    // a B60 on a B65: memory and bandwidth only
    const auto w = view(0xe222, "Intel(R) Arc(TM) Pro B65 Graphics", 20, kB70Vram);
    CHECK(w.emu == b60 && w.cores == 20 && w.vram_cut == 8ull << 30, "B60 on B65");
    // an unknown 32 GB card (by its reported 30.30 GiB): the same 8 GiB
    const auto z = view(0x1234, "Some Xe2 card", 32, kB70Vram);
    CHECK(!z.phys && z.emu == b60 && z.vram_cut == 8ull << 30, "B60 on an unknown 32 GB card: 8 GiB hidden");
    // already a B60: nothing to take away
    const auto x = view(0xe211, "Intel(R) Arc(TM) Pro B60 Graphics", 20, kB60Vram);
    CHECK(!x.emu && x.vram_cut == 0 && x.cores == 20, "B60 on a B60: no emulation");
  }

  // B50 on a B70: 16 cores, 16 GiB hidden, 224 GB/s
  setenv("XEN_EMU_CARD", "b50", 1);
  {
    CHECK(u::smallest_emulated_card() == b50 && &u::plan_card() == b50 && u::emu_card_valid("b50"), "b50: the emulated card, also for --plan");
    const auto v = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram);
    CHECK(v.phys == b70 && v.emu == b50 && v.cores == 16 && v.vram_cut == 16ull << 30 && v.vram == kB70Vram - (16ull << 30) && v.bw_gbs == 224,
          "B50 on B70: 16 of 32 cores, 16 GiB hidden, 224 GB/s");
    const std::string d = v.describe();
    CHECK(has(d, "emulating Arc Pro B50 (BMG-G21: 16 Xe cores, 16 GB, 224 GB/s)") && has(d, "launch shapes for 16 cores, 16.0 GiB of VRAM hidden") &&
              has(d, "the other 16 cores still run") && has(d, "bandwidth (224 GB/s)") && has(d, "clock (2,600 vs 2,800 MHz)"),
          "the B50 emulation line: %s", d.c_str());
    // on a B60: 4 cores and 8 GiB taken away
    const auto w = view(0xe211, "Intel(R) Arc(TM) Pro B60 Graphics", 20, kB60Vram);
    CHECK(w.emu == b50 && w.cores == 16 && w.vram_cut == 8ull << 30 && has(w.describe(), "the other 4 cores"), "B50 on B60: 16 cores, 8 GiB hidden");
    // already a B50: nothing to take away, and its own line
    const auto x = view(0xe212, "Intel(R) Arc(TM) Pro B50 Graphics", 16, kB50Vram);
    CHECK(!x.emu && x.vram_cut == 0 && x.cores == 16 && has(x.describe(), "Arc Pro B50 (BMG-G21, by pci id): 16 Xe cores, 14.3 GiB, 224 GB/s, 2,600 MHz"),
          "B50 on a B50: no emulation (%s)", x.describe().c_str());
  }
  // a B60 on a B50: more cores, memory and bandwidth
  setenv("XEN_EMU_CARD", "b60", 1);
  {
    bool threw = false;
    try {
      (void)view(0xe212, "Intel(R) Arc(TM) Pro B50 Graphics", 16, kB50Vram);
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "larger than this Arc Pro B50");
    }
    CHECK(threw, "a B60 on a B50 is refused");
  }

  // B65 on a B70: cores only
  setenv("XEN_EMU_CARD", "b65", 1);
  {
    const auto v = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram);
    CHECK(v.emu == b65 && v.cores == 20 && v.vram_cut == 0 && v.vram == kB70Vram && v.bw_gbs == 608, "B65 on B70: 20 cores, all memory");
    CHECK(!has(v.describe(), "bandwidth ("), "B65: no bandwidth to emulate");
    bool threw = false;
    try {
      (void)view(0xe211, "Intel(R) Arc(TM) Pro B60 Graphics", 20, kB60Vram);  // 32 GB on a 24 GB card
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "larger than this Arc Pro B60");
    }
    CHECK(threw, "a B65 on a B60 is refused (more memory and bandwidth)");
  }
  setenv("XEN_EMU_CARD", "b70", 1);
  {
    bool threw = false;
    try {
      (void)view(0xe222, "B65", 20, kB70Vram);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw, "a B70 on a B65 is refused (more cores)");
  }
  setenv("XEN_EMU_CARD", "b580", 1);
  {
    CHECK(!u::smallest_emulated_card() && !u::emu_card_valid("b580"), "an unknown key: no card, not valid");
    bool threw = false;
    try {
      (void)view(0xe223, "B70", 32, kB70Vram);
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "off|b70|b65|b60|b50");
    }
    CHECK(threw, "an unknown key is refused, naming the choices");
  }

  // one key per card: the server's card number picks its entry, a card past the list's end runs as it is
  static_assert(u::emu_card_entries("b60") == 1 && u::emu_card_entries("off,b60") == 2 && u::emu_card_key("b60", 3) == "b60",
                "one key runs every card as that card");
  static_assert(u::emu_card_key("off,b60", 0) == "off" && u::emu_card_key("off,b60", 1) == "b60" && u::emu_card_key("off,b60", 2) == "off",
                "a list: card 0 and card 1 take their entries, card 2 runs as it is");
  static_assert(u::emu_card_off("off,off") && !u::emu_card_off("off,b60") && u::emu_card_valid("b70,b60") && !u::emu_card_valid("b70,b580"),
                "a list is off when every entry is, and valid when every entry is a key");
  static_assert(!u::smallest_emulated_card("off,off") && u::smallest_emulated_card("b70,b65") == u::card_by_key("b65") &&
                    u::smallest_emulated_card("off,b60") == u::card_by_key("b60") && u::smallest_emulated_card("b50,b60,b65") == u::card_by_key("b50"),
                "the smallest emulated card of a list");
  for (const auto &a : u::kCards)
    for (const auto &b : u::kCards)
      CHECK(!(a.xe_cores < b.xe_cores && a.vram_gb > b.vram_gb), "%s has fewer cores and more memory than %s: no smallest card of the two", a.key, b.key);
  for (const char *pair : {"off,b60", "b70,b60"}) {
    setenv("XEN_EMU_CARD", pair, 1);
    const auto big = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram, 0), small = view(0xe223, "Intel(R) Arc(TM) Pro B70 Graphics", 32, kB70Vram, 1);
    CHECK(big.phys == b70 && !big.emu && big.cores == 32 && big.vram_cut == 0 && small.emu == b60 && small.cores == 20 && small.vram_cut == 8ull << 30,
          "XEN_EMU_CARD=%s on B70s: card 0 a B70 as it is, card 1 a B60 with 8 GiB hidden", pair);
    CHECK(u::smallest_emulated_card() == b60 && &u::plan_card() == b60, "%s: a reader without a card number takes the B60", pair);
    const std::vector<xenithium::rt::FabricCard> fabric{{.view = big, .threads_per_xve = 8, .clock_mhz = 2800}, {.view = small, .threads_per_xve = 8, .clock_mhz = 2800}};
    const xenithium::rt::FabricProfile fp = xenithium::rt::resolve_fabric_profile(fabric, "auto");
    CHECK(fp.per_card[0].key == "b60" && fp.per_card[0].xe_cores == 20 && fp.per_card[1].xe_cores == 20 && fp.warnings.size() == 1 &&
              has(fp.warnings[0], "every card runs the launch profile of its smallest (20 Xe cores)") && has(fp.source, "XEN_EMU_CARD"),
          "%s: both cards run the B60's launch profile, with the unlike-cards warning (%s)", pair, fp.describe().c_str());
  }
  setenv("XEN_EMU_CARD", "off,b580", 1);
  {
    bool threw = false;
    try {
      (void)view(0xe223, "B70", 32, kB70Vram, 1);
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "XEN_EMU_CARD=b580: not a known card");
    }
    CHECK(threw && !view(0xe223, "B70", 32, kB70Vram, 0).emu, "a list with an unknown key: its card is refused naming the key, the others open");
  }
  unsetenv("XEN_EMU_CARD");

  // the launch profile (rt/launch_profile.hpp): derived per card, resolved per fabric, the override and its refusals
  namespace rt = xenithium::rt;
  static_assert(rt::wait_bound_cycles(500) == 1'400'000'000ull && rt::wait_bound_cycles(4000) == 11'200'000'000ull,
                "the wait bounds' 500 ms / 4 s at 2.8 GHz");
  {
    const rt::LaunchProfile p70 = rt::derive(*b70), p65 = rt::derive(*b65), p60 = rt::derive(*b60), p50 = rt::derive(*b50);
    CHECK(p70.xe_cores == 32 && p70.thread_slots == 2048 && p70.timestamp_cycles_per_ms == 2'800'000 && p70.read_floor_gbs == 604 &&
              !p70.w4_ksplit_items,
          "derive(B70): 32 cores, 2,048 thread slots, 2.8 GHz stamps, 604 GB/s (the values the kernels were tuned with)");
    CHECK(p65.xe_cores == 20 && p65.thread_slots == 1280 && p65.timestamp_cycles_per_ms == 2'400'000 && p65.read_floor_gbs == 604,
          "derive(B65): 20 cores, 1,280 slots, 2.4 GHz, 604 GB/s");
    CHECK(p60.xe_cores == 20 && p60.thread_slots == 1280 && p60.timestamp_cycles_per_ms == 2'400'000 && p60.read_floor_gbs == 453,
          "derive(B60): 20 cores, 1,280 slots, 2.4 GHz, 453 GB/s");
    CHECK(p50.xe_cores == 16 && p50.thread_slots == 1024 && p50.timestamp_cycles_per_ms == 2'600'000 && p50.read_floor_gbs == 222.5,
          "derive(B50): 16 cores, 1,024 slots, 2.6 GHz, 222.5 GB/s");
    // The dense 27B's two-card W4 decode launches: gate | up 1,088 threads (k split 1), down / o / out 1,280, q | k | v
    // 1,792 (k split 4): a B70 packs none, 20 cores pack the 1,792, 16 cores all three; 8,192 threads stay unpacked
    // everywhere (two tiles a thread would still not fit one wave).
    auto packs = [](const rt::LaunchProfile &p) {
      return std::vector<bool>{rt::pairs_into_one_wave(p, 1088), rt::pairs_into_one_wave(p, 1280), rt::pairs_into_one_wave(p, 1792),
                               rt::pairs_into_one_wave(p, 8192)};
    };
    const std::vector<bool> none{false, false, false, false}, only_1792{false, false, true, false}, all_three{true, true, true, false};
    CHECK(packs(p70) == none && packs(p65) == only_1792 && packs(p60) == only_1792 && packs(p50) == all_three,
          "pairs_into_one_wave: the 27B's 1,088 / 1,280 / 1,792-thread W4 launches packed on none / 1,792 / all at 32 / 20 / 16 cores");
    CHECK(rt::launch_profile_valid("") && rt::launch_profile_valid("auto") && rt::launch_profile_valid("b70") && rt::launch_profile_valid("b50") &&
              !rt::launch_profile_valid("off") && !rt::launch_profile_valid("b580"),
          "XEN_LAUNCH_PROFILE takes auto and the card keys");
  }
  auto b70_card = [] { return rt::FabricCard{.view = view(0xe223, "B70", 32, kB70Vram), .threads_per_xve = 8, .clock_mhz = 2800}; };
  {
    const std::vector<rt::FabricCard> two{b70_card(), b70_card()};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(two, "");
    CHECK(fp.per_card.size() == 2 && fp.per_card[0] == rt::derive(*b70) && fp.per_card[1] == rt::derive(*b70) && fp.warnings.empty(),
          "two B70s: both cards derive the B70's profile, no warning");
    CHECK(fp.describe() == "b70 derived, from the card: 32 Xe cores, 2,048 thread slots at 128 GRF, GPU timestamps 2,800 MHz, read floor 604 GB/s",
          "the profile line: %s", fp.describe().c_str());
  }
  setenv("XEN_EMU_CARD", "b60", 1);
  {
    const std::vector<rt::FabricCard> two{b70_card(), b70_card()};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(two, "auto");
    const rt::LaunchProfile &p = fp.per_card[0];
    CHECK(p.key == "b60" && p.xe_cores == 20 && p.thread_slots == 1280 && p.timestamp_cycles_per_ms == 2'800'000 && p.read_floor_gbs == 604,
          "XEN_EMU_CARD=b60 on B70s: the B60's 20 cores, the physical B70's clock and floor (%s)", fp.describe().c_str());
  }
  setenv("XEN_EMU_CARD", "b50", 1);
  {
    const std::vector<rt::FabricCard> one{b70_card()};
    bool threw = false;
    try {
      (void)rt::resolve_fabric_profile(one, "b65");
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "20 Xe cores are more than this fabric runs with (16)");
    }
    CHECK(threw, "XEN_LAUNCH_PROFILE=b65 under XEN_EMU_CARD=b50 is refused, naming both core counts");
  }
  unsetenv("XEN_EMU_CARD");
  {
    const std::vector<rt::FabricCard> two{b70_card(), b70_card()};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(two, "b65");
    const rt::LaunchProfile &p = fp.per_card[1];
    CHECK(p.key == "b65" && p.xe_cores == 20 && p.thread_slots == 1280 && p.timestamp_cycles_per_ms == 2'800'000 && p.read_floor_gbs == 604 &&
              has(fp.source, "XEN_LAUNCH_PROFILE"),
          "XEN_LAUNCH_PROFILE=b65 on B70s: 20 cores, the B70's clock and floor (%s)", fp.describe().c_str());
    bool threw = false;
    try {
      (void)rt::resolve_fabric_profile(two, "b580");
    } catch (const std::runtime_error &e) {
      threw = has(e.what(), "auto|b70|b65|b60|b50");
    }
    CHECK(threw, "an unknown XEN_LAUNCH_PROFILE is refused, naming the choices");
  }
  {
    const std::vector<rt::FabricCard> mixed{b70_card(), {.view = view(0xe222, "B65", 20, kB70Vram), .threads_per_xve = 8, .clock_mhz = 2400}};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(mixed, "");
    CHECK(fp.per_card[0].xe_cores == 20 && fp.per_card[1].xe_cores == 20 && fp.per_card[0].key == "b65" &&
              fp.per_card[0].timestamp_cycles_per_ms == 2'800'000 && fp.per_card[1].timestamp_cycles_per_ms == 2'400'000 && fp.warnings.size() == 1,
          "a B70 + B65 fabric: both run the B65's 20 cores, each card its own clock, one warning line");
  }
  {
    const std::vector<rt::FabricCard> odd{{.view = view(0x1234, "Intel(R) Graphics", 24, kB60Vram), .threads_per_xve = 0, .clock_mhz = 2000}};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(odd, "");
    const rt::LaunchProfile &p = fp.per_card[0];
    CHECK(p.key == "device" && p.xe_cores == 24 && p.thread_slots == 24 * 64 && p.timestamp_cycles_per_ms == 2'000'000 && p.read_floor_gbs == 0 &&
              fp.warnings.size() == 1 && has(fp.describe(), "read floor unknown"),
          "an unlisted card: its own cores and clock, Xe2's 8 threads per XVE with a warning, no floor (%s)", fp.describe().c_str());
  }
  {
    // XEN_LAUNCH_FORMS: rule=form entries, every card of the fabric forced alike, named on the profile line
    const rt::LaunchForms none = rt::parse_launch_forms(""), spaced = rt::parse_launch_forms(" gdn-scan-stage = slm64 ,");
    CHECK(!none.any() && none.describe().empty() && spaced.forced(rt::LaunchRule::gdn_scan_stage) == std::optional<uint8_t>{1} &&
              spaced.describe() == "gdn-scan-stage=slm64",
          "XEN_LAUNCH_FORMS: empty forces nothing; spaces and a trailing comma are read (%s)", spaced.describe().c_str());
    auto refusal = [](std::string_view text) {
      try {
        (void)rt::parse_launch_forms(text);
      } catch (const std::invalid_argument &e) {
        return std::string(e.what());
      }
      return std::string();
    };
    CHECK(has(refusal("gdn-scan-stage=slm96"), "has no form 'slm96' (slm80|slm64)") && has(refusal("gdn-scan=slm64"), "rules: gdn-scan-stage") &&
              has(refusal("slm64"), "is not rule=form"),
          "XEN_LAUNCH_FORMS refusals name the bad entry and what it could be");
    const std::vector<rt::FabricCard> two{b70_card(), b70_card()};
    const rt::FabricProfile fp = rt::resolve_fabric_profile(two, "", "gdn-scan-stage=slm64");
    CHECK(fp.per_card[0].forced == spaced && fp.per_card[1].forced == spaced && has(fp.describe(), "read floor 604 GB/s, forced launch forms gdn-scan-stage=slm64"),
          "a fabric with forced forms: every card, and the profile line says so (%s)", fp.describe().c_str());
  }
  {
    // the rows of a two-card call (rt/pair_rows.hpp): the halves for cards that are alike, by compute weight for a pair
    // of unlike cards (an emulated card counts as the card it runs as), a form forced either way
    const std::vector<rt::FabricCard> two{b70_card(), b70_card()};
    const rt::PairRows halves, b70_b60{.weight = {32u * 2800u, 20u * 2400u}};
    CHECK(rt::resolve_fabric_profile(two, "").pair_rows == halves && rt::resolve_fabric_profile(two, "b60").pair_rows == halves &&
              rt::resolve_fabric_profile(two, "", "pair-rows=by-card").pair_rows == halves,
          "two B70s halve a call's rows: as they are, under a launch profile override, and with by-card forced");
    setenv("XEN_EMU_CARD", "off,b60", 1);
    const std::vector<rt::FabricCard> unlike{b70_card(), {.view = view(0xe223, "B70", 32, kB70Vram, 1), .threads_per_xve = 8, .clock_mhz = 2800}};
    const rt::FabricProfile by_card = rt::resolve_fabric_profile(unlike, ""), forced_even = rt::resolve_fabric_profile(unlike, "", "pair-rows=even");
    CHECK(by_card.pair_rows == b70_b60 && by_card.pair_rows.of(0, 4096).len == 2667 && forced_even.pair_rows == halves &&
              has(forced_even.describe(), "forced launch forms pair-rows=even"),
          "XEN_EMU_CARD=off,b60: card 0 owns 2,667 of 4,096 rows (32 x 2,800 against 20 x 2,400); forced even, the halves (%s)",
          by_card.pair_rows.describe().c_str());
    setenv("XEN_EMU_CARD", "b60", 1);
    const std::vector<rt::FabricCard> both_b60{b70_card(), {.view = view(0xe223, "B70", 32, kB70Vram, 1), .threads_per_xve = 8, .clock_mhz = 2800}};
    CHECK(rt::resolve_fabric_profile(both_b60, "").pair_rows == halves, "XEN_EMU_CARD=b60: two cards alike, the halves");
    unsetenv("XEN_EMU_CARD");
    const std::vector<rt::FabricCard> four{b70_card(), b70_card(), b70_card(), b70_card()};
    const std::vector<rt::FabricCard> no_clock{b70_card(), {.view = view(0x1234, "Intel(R) Graphics", 24, kB60Vram), .threads_per_xve = 8, .clock_mhz = 0}};
    const rt::FabricProfile unknown = rt::resolve_fabric_profile(no_clock, "");
    bool warned = false;
    for (const std::string &w : unknown.warnings) warned = warned || has(w, "a two-card call's rows are halved");
    CHECK(rt::resolve_fabric_profile(four, "", "pair-rows=by-card").pair_rows == halves && unknown.pair_rows == halves && warned,
          "four cards keep equal quarters; a card without a clock halves the pair's rows with a warning");
  }
  {
    // memory::largest_fitting, the search a refused --plan names its fitting values with, on each card's free memory:
    // a dense model's fixed part per card (weights and runtime, then state per slot) and one max context of KV per card,
    // each figure of the order of the dense 27B's on two cards. The binary search must find what a linear scan finds.
    constexpr double kFixedGib = 13.0, kSlotGib = 0.36, kContextGibPerKToken = 4.32 / 256;
    constexpr int64_t kAskedSlots = 16, kAskedContext = 262144, kContextStep = 1024;
    for (const u::CardSpec *card : {b70, b65, b60, b50}) {
      const double free_gib = card->free_gib;
      const auto slots_fit = [&](int64_t s) { return kFixedGib + kSlotGib * static_cast<double>(s) + kContextGibPerKToken * 256 <= free_gib; };
      const auto context_fit = [&](int64_t c) {
        return kFixedGib + kSlotGib * kAskedSlots + kContextGibPerKToken * static_cast<double>(c) / kContextStep <= free_gib;
      };
      int64_t scan_slots = 0, scan_context = 0;
      for (int64_t s = 1; s < kAskedSlots; ++s)
        if (slots_fit(s)) scan_slots = s;
      for (int64_t c = kContextStep; c < kAskedContext; c += kContextStep)
        if (context_fit(c)) scan_context = c;
      const auto found_slots = xenithium::memory::largest_fitting(kAskedSlots, 1, slots_fit);
      const auto found_context = xenithium::memory::largest_fitting(kAskedContext, kContextStep, context_fit);
      CHECK(found_slots.value_or(0) == scan_slots && found_context.value_or(0) == scan_context,
            "%s (%.2f GiB free): the most slots %lld (scan %lld), the longest context %lld (scan %lld)", card->key, free_gib,
            static_cast<long long>(found_slots.value_or(0)), static_cast<long long>(scan_slots), static_cast<long long>(found_context.value_or(0)),
            static_cast<long long>(scan_context));
    }
    CHECK(xenithium::memory::largest_fitting(kAskedSlots, 1, [](int64_t s) { return s <= 6; }) == 6, "fits up to 6 of 16 slots: 6");
    CHECK(!xenithium::memory::largest_fitting(kAskedSlots, 1, [](int64_t) { return false; }), "nothing fits: none");
    CHECK(!xenithium::memory::largest_fitting(1, 1, [](int64_t) { return true; }), "one slot asked: nothing below it");
    CHECK(xenithium::memory::largest_fitting(kAskedContext, kContextStep, [](int64_t) { return true; }) == kAskedContext - kContextStep,
          "everything fits: the step below the asked value");
  }

  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
