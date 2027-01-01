// Changed by khr0za.
// Xenithium · the catalog's "Capacity & memory" settings: slots, context, KV cache, cards and the MoE experts' placement.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kSlotsChoices[] = {{"1"}, {"2"}, {"4"}, {"8"}, {"16"}, {"32"}, {"64"}};
constexpr Choice kContextChoices[] = {{"8192"}, {"32768"}, {"65536"}, {"131072"}, {"262144"}, {"524288"}, {"1048576"}};
constexpr Choice kTpChoices[] = {{"2", "TP2 (cards 0 and 1)"}, {"4", "TP4 (cards 0-3)"}, {"1", "TP1 (one card)"}};
constexpr Choice kCardChoices[] = {{"0"}, {"1"}};
constexpr Choice kEmuCardChoices[] = {{"off", "off (the real cards)"}, {"b70", "Arc Pro B70 (32 cores, 32 GB)"}, {"b65", "Arc Pro B65 (20 cores, 32 GB)"},
    {"b60", "Arc Pro B60 (20 cores, 24 GB)"}, {"b50", "Arc Pro B50 (16 cores, 16 GB)"}};
constexpr Choice kLaunchProfileChoices[] = {{"auto", "auto (from the card)"}, {"b70", "Arc Pro B70 (32 cores)"}, {"b65", "Arc Pro B65 (20 cores)"},
    {"b60", "Arc Pro B60 (20 cores)"}, {"b50", "Arc Pro B50 (16 cores)"}};
constexpr Choice kQ38TpChoices[] = {{"2", "TP2 (cards 0 and 1)"}, {"4", "TP4 (cards 0-3)"}, {"8", "TP8 (cards 0-7)"}, {"1", "TP1 (one card)"}};
constexpr Choice kQ38CardChoices[] = {{"0"}, {"1"}};
constexpr Choice kKvPoolTokensChoices[] = {{"auto", "auto (sized for the model)"}};
constexpr std::string_view kKvPoolTokensWords[] = {"auto"};
constexpr RefusedValue kKvPoolTokensRefused[] = {{"0", "auto or a token count (0, a fixed context per slot, was removed: the slots share the pool)"}};
constexpr Choice kKvChoices[] = {{"int8", "int8"}, {"bf16", "bf16"}, {"int8-v4", "int8 K + int4 V (qwen38, 27B)"}};
constexpr Choice kKvSplitChoices[] = {{"heads", "by head (both cards of a head hold all its tokens)"},
    {"tokens", "by token (a quarter of the KV per card)"}};
constexpr Choice kHotNames[] = {{"", "auto (as many as fit)"}, {"0", "auto (as many as fit)"}};
constexpr Choice kReserveChoices[] = {{"0.25"}, {"0.5"}, {"1"}, {"2"}};
constexpr std::string_view kHotRankWords[] = {"auto"};
constexpr Choice kHotRankNames[] = {{"auto", "auto (recorded for this model)"}, {"", "none (default placement, not recorded)"}};
constexpr Choice kMoeCpuChoices[] = {{"off", "off (cold experts on the cards)"}, {"auto", "auto (AVX-512 BF16, else AVX2)"},
    {"avx512", "AVX-512 BF16"}, {"avx2", "AVX2 + FMA"}};
constexpr Choice kMoeCpuThreadsChoices[] = {{"8"}, {"6"}, {"4"}};
constexpr Choice kMoeCpuCoresNames[] = {{"", "auto (0 and threads)"}};
constexpr Choice kMoeCpuPctChoices[] = {{"70"}, {"50"}, {"100"}};
constexpr Choice kMoeCpuMinRowsChoices[] = {{"1"}, {"2"}, {"4"}};
constexpr Choice kMoeCpuMinColdChoices[] = {{"2"}, {"1"}, {"3"}};
constexpr Choice kMoeCpuTimeoutMsChoices[] = {{"500"}, {"100"}, {"2000"}};
constexpr Choice kKvLendChoices[] = {{"on"}, {"off"}};
constexpr Choice kKvLendKeepChoices[] = {{"8192"}, {"32768"}, {"131072"}};
constexpr Choice kKvLendParkSChoices[] = {{"0", "never"}, {"60"}, {"300"}, {"900"}, {"3600"}};
constexpr Choice kKvLendPressureChoices[] = {{"kv"}, {"lru"}, {"idle"}};
constexpr Choice kKvLendGraceSChoices[] = {{"30"}, {"60"}, {"300"}};
constexpr Choice kKvAdmitChoices[] = {{"full-speed", "below the full-speed size"}, {"pool", "up to the whole pool"}};
constexpr Choice kExpertExchangeChoices[] = {{"on"}, {"off"}};
constexpr Choice kDirectLruChoices[] = {{"", "auto (when the cold experts do not fit)"}, {"0", "off (the GGUF map)"}, {"1", "on"}};
constexpr Choice kPreloadColdChoices[] = {{"", "only when all cold experts fit"}, {"0", "never"}, {"1", "up to the bound"}};
constexpr Choice kEngramNumaDupChoices[] = {{"auto", "auto (2-socket host with >= 2.5x table size free on Node 1)"},
    {"1", "force on (2-socket hosts)"}, {"0", "off"}};
constexpr Choice kExpertCacheChoices[] = {{"auto", "auto (while some experts stay cold)"}, {"0", "off"}, {"512"}, {"1024"}};
constexpr std::string_view kExpertCacheWords[] = {"auto"};
constexpr Choice kExpertCacheKeepChoices[] = {{"1"}, {"0.75"}, {"1.5"}, {"2"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_SLOTS", .flag = "--slots", .label = "Slots", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .choices = kSlotsChoices}, .bind = bind<&serve::Options::slots>(), .unit = "seq", .value_hint = "N",
     .moves_memory = true, .stub_reads = true,
     .brief = "How many requests are decoded at the same time. More requests wait in the queue.\n"
         "\n"
         "Gives: + tokens per second in all when several requests run at once.\n"
         "Takes: - speed of each single stream (the streams share every step).\n"
         "KV context: on qwen35 / llama / flint every slot keeps its own state in VRAM, so more slots leave a smaller pool. On qwen38 the pool "
         "grows with the slots, up to 4 contexts.\n"
         "\n"
         "Limits: qwen38 and qwen35 up to 16, llama and flint up to 8. qwen38 on four cards takes up to 64; each slot above 16 takes about 0.05 "
         "GiB of VRAM per card."},
    {.key = "XEN_CONTEXT", .flag = "--context", .label = "Max context", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 256, .choices = kContextChoices}, .bind = bind<&serve::Options::context>(), .unit = "tokens", .value_hint = "N",
     .moves_memory = true, .stub_reads = true,
     .brief = "The longest conversation ONE request may reach, prompt plus answer. It is the API's `max_model_len`.\n"
         "\n"
         "A limit, not a reservation: all slots share the KV pool, and a request takes KV only as it grows.\n"
         "\n"
         "Past the trained length (262,144 on qwen35 / qwen38, 524,288 on Nanbeige) the engine turns on YaRN by itself, with the smallest factor "
         "that reaches the limit: 524,288 on a 262,144 model = factor 2.00.\n"
         "- qwen35, qwen38 and Nanbeige: each request gets its own factor (`XEN_YARN_TIERS`), so short requests keep the trained numerics.\n"
         "- flint needs no YaRN.\n"
         "\n"
         "Limits: up to 1,048,576 tokens. The load refuses a limit whose KV for one request does not fit the cards, and names the largest that "
         "does."},
    {.key = "XEN_TP", .flag = "--tp", .label = "Cards (tensor parallel)", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kTpChoices}, .bind = bind<&serve::Options::tp>(), .value_hint = "1|2|4", .needs = {Capability::dense_runtime_cards},
     .moves_memory = true, .file = FileScope::model,
     .brief = "How many cards the model runs on.\n"
         "\n"
         "`2`  two cards; they exchange sums every layer\n"
         "`4`  cards 0-3 (nemochonk only)\n"
         "`1`  one card (`XEN_CARD`); the other stays free for a second server\n"
         "\n"
         "Gives (2): + decode speed, + prompt reading speed, + KV pool.\n"
         "Takes (2): - both cards.\n"
         "KV context: with one card the whole model sits on it, so far fewer KV tokens fit."},
    {.key = "XEN_CARD", .flag = "--card", .label = "TP1 card", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 7, .choices = kCardChoices}, .bind = bind<&serve::Options::card>(), .value_hint = "N",
     .needs = {Capability::dense_runtime_cards},
     .brief = "With one card (`XEN_TP` 1): which card the server runs on, 0 or 1.\n"
         "\n"
         "Tip: two servers on different cards and ports serve two copies of the model.\n"
         "Note: each card count keeps its own settings in `models/<id>.tp<N>.env`. Changing this loads that file; `s` saves into it."},
    {.key = "XEN_EMU_CARD", .flag = "--emu-card", .label = "Emulate card", .group = Group::capacity, .kind = Kind::choice_list,
     .bounds = {.choices = kEmuCardChoices}, .bind = bind<&serve::Options::emu_card>(), .value_hint = "off|b70|b65|b60|b50[,...]",
     .moves_memory = true,
     .brief = "Runs as another card on these B70s, for testing without it.\n"
         "\n"
         "`off`  the real cards\n"
         "`b70`  Arc Pro B70: 32 Xe cores, 32 GB (a B70 as itself, for a list)\n"
         "`b65`  Arc Pro B65: 20 Xe cores, 32 GB\n"
         "`b60`  Arc Pro B60: 20 Xe cores, 24 GB\n"
         "`b50`  Arc Pro B50: 16 Xe cores, 16 GB\n"
         "`off,b60`  one value per card, in the order of the load log's `card N:` lines: card 0 as it is, card 1 as a B60 (a pair of unlike "
         "cards). A card past the list's end runs as it is.\n"
         "\n"
         "What changes: the kernels plan for its cores, and every budget (KV pool, hot experts, context fit) sees its memory.\n"
         "What does not: the speed stays the B70's. A card cannot hand cores, bandwidth or clock to an emulation.\n"
         "Note: unlike cards all run the launch shapes of the smallest, and each holds what the one with the least memory can."},
    {.key = "XEN_LAUNCH_PROFILE", .flag = "--launch-profile", .label = "Launch profile", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kLaunchProfileChoices}, .bind = bind<&serve::Options::launch_profile>(), .value_hint = "auto|b70|b65|b60|b50",
     .brief = "The kernels' launch shapes for another card's Xe cores, on this card's memory (for testing).\n"
         "\n"
         "`auto`  from the card (or the `XEN_EMU_CARD` card)\n"
         "`b70`  32 Xe cores\n"
         "`b65`  20 Xe cores\n"
         "`b60`  20 Xe cores\n"
         "`b50`  16 Xe cores\n"
         "\n"
         "Unlike `XEN_EMU_CARD` it hides no memory, so a model that needs a B70's memory runs with a smaller card's shapes. A card with more "
         "cores than the card runs with is refused. The load log's `profile:` line names what was chosen."},
    {.key = "XEN_Q38_TP", .flag = "--tp", .label = "Cards (tensor parallel)", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kQ38TpChoices}, .bind = bind<&serve::Options::tp>(), .value_hint = "1|2|4|8", .needs = {Capability::moe_runtime_cards},
     .moves_memory = true, .file = FileScope::model,
     .brief = "qwen38: how many cards it runs on (kept apart from qwen35's setting).\n"
         "\n"
         "`2`  cards 0 and 1\n"
         "`4`  cards 0-3, every matrix and expert in quarters\n"
         "`1`  one card (`XEN_Q38_CARD`), every expert whole on it\n"
         "\n"
         "Gives (4): + decode speed, + prompt reading speed, + KV pool: every expert fits in VRAM.\n"
         "Takes (4): - all four cards. No CPU expert path (nothing is cold).\n"
         "Gives (1): + a free card for a second server.\n"
         "Takes (1): - decode and prompt reading speed (far fewer experts fit in VRAM), - KV pool.\n"
         "Note: each card count keeps its own settings in `models/<id>.tp<N>.env`. Changing this loads that file; `s` saves into it."},
    {.key = "XEN_Q38_CARD", .flag = "--card", .label = "TP1 card", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 7, .choices = kQ38CardChoices}, .bind = bind<&serve::Options::card>(), .value_hint = "N",
     .needs = {Capability::moe_runtime_cards},
     .brief = "qwen38 with one card: which card it runs on, 0 or 1."},
    {.key = "XEN_KV_POOL_TOKENS", .flag = "--kv-pool-tokens", .label = "KV pool", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 64, .choices = kKvPoolTokensChoices, .words = kKvPoolTokensWords, .refused = kKvPoolTokensRefused},
     .bind = bind_auto<&serve::Options::kv_pool_tokens, int64_t{-1}>(), .unit = "tokens", .value_hint = "auto|N", .moves_memory = true,
     .brief = "The size of the KV pool: one block of KV memory shared by all slots, so a long conversation can use the room the others leave free.\n"
         "\n"
         "`auto`  sized for the model (below)\n"
         "`a number`  that many tokens, at least one max context\n"
         "\n"
         "What auto gives:\n"
         "- qwen35 / llama / flint: all the VRAM left after loading, at most slots x max context\n"
         "- qwen38, every expert in VRAM (TP4): all the VRAM left after loading, at most slots x max context\n"
         "- qwen38, every expert in VRAM beside min(slots, 4) contexts: the VRAM left after loading and the step graphs' room, at least one "
         "max context (fewer than min(slots, 4) contexts when that room would not fit beside them)\n"
         "- qwen38, some experts cold (TP1 / TP2): the experts get the VRAM; the pool is min(slots, 4) contexts of at most the trained length, at "
         "least one max context\n"
         "- nemochonk: the VRAM left beside every expert, at least one and at most slots x max context\n"
         "\n"
         "Gives (a larger number): + room for long conversations running side by side.\n"
         "Takes (a larger number): - VRAM. On qwen38 TP1 / TP2 it comes out of the hot experts, so decode and prompt reading slow down.\n"
         "Note: when the pool runs out, the newest stream pauses and recomputes later. Nothing is lost."},
    {.key = "XEN_KV", .flag = "--kv", .label = "KV cache dtype", .group = Group::capacity, .kind = Kind::choice, .bounds = {.choices = kKvChoices},
     .bind = bind<&serve::Options::kv>(), .value_hint = "int8|bf16|int8-v4", .output = Output::numerics, .moves_memory = true,
     .brief = "Precision of the KV cache. It decides how many tokens fit in the pool.\n"
         "\n"
         "`int8`  half the memory of bf16\n"
         "`bf16`  full precision\n"
         "`int8-v4`  keys int8, values int4 (each 32-dim block of a value rotated by a Hadamard transform before its codes): about a quarter less "
         "memory than int8 (qwen38 and the 27B)\n"
         "\n"
         "Gives (int8): + KV pool: twice the tokens of bf16.\n"
         "Takes (int8): - nothing noticeable: the quality change is within run-to-run noise.\n"
         "Gives (int8-v4): + KV pool on the 27B (about 1.3x the tokens of int8) and + decode speed in long conversations. On qwen38 the freed "
         "VRAM goes to hot experts.\n"
         "Takes (int8-v4): - prompt reading speed on the 27B, - a small numerics change, - on the 27B no decode page selection "
         "(`XEN_ATTN_SELECT`); the trained page selection and the long-prompt page selection run on it."},
    {.key = "XEN_KV_V4_CENTRE", .flag = "--kv-v4-centre", .label = "int8-v4: centred values", .group = Group::capacity, .kind = Kind::toggle,
     .bind = bind<&serve::Options::kv_v4_centre>(), .value_hint = "0|1", .needs = {Capability::arch_listed}, .output = Output::numerics,
     .brief = "int8-v4 KV: store each value row minus a fixed mean row of its layer and KV head, and add the mean back after attention. The int4 "
         "codes then cover the rows' spread around the mean instead of the mean itself. The means are taken once at start from a fixed prompt "
         "of the server's own (a few hundred milliseconds), before any request.\n"
         "\n"
         "`0`  values coded as they are\n"
         "`1`  values centred\n"
         "\n"
         "Gives: + accuracy of the int8-v4 KV, at the same memory and the same speed.\n"
         "Takes: - a numerics change; the start reads one short prompt more.\n"
         "Needs: XEN_KV int8-v4 on qwen38; not used with another KV."},
    {.key = "XEN_KV_SPLIT", .flag = "--kv-split", .label = "KV split on four cards", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kKvSplitChoices}, .bind = bind<&serve::Options::kv_split>(), .value_hint = "heads|tokens",
     .needs = {Capability::moe_runtime_cards}, .unsupported = Unsupported::refused, .output = Output::numerics, .moves_memory = true,
     .brief = "qwen38 on four cards: how the two cards that share a KV head store its KV cache.\n"
         "\n"
         "`heads`  both cards hold every token of the head (each card stores half of the model's KV)\n"
         "`tokens`  each card holds every other token (each card stores a quarter)\n"
         "\n"
         "Gives (tokens): + KV pool: about 1.75x the tokens per GiB, so longer or more conversations fit.\n"
         "Takes (tokens): - a little decode speed (one more exchange between the two cards per attention layer), - a small numerics change.\n"
         "Needs: four cards (XEN_Q38_TP 4).",
     .docs = "qwen38 on four cards (`XEN_Q38_TP` 4): how the two cards that share a KV head store its KV cache.<br><br>`heads`  both cards hold every "
        "token of the head (each card stores half of the model's KV)<br>`tokens`  each card holds every other token (each card stores a "
        "quarter)<br><br>Gives (tokens): + KV pool: about 1.75x the tokens per GiB, so longer or more conversations fit.<br>Takes (tokens): - a "
        "little decode speed (one more exchange between the two cards per attention layer), - a small numerics change.<br>Needs: four cards; "
        "other card counts and models refuse `tokens`."},
    {.key = "XEN_HOT", .flag = "--hot", .label = "Hot experts in VRAM", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .names = kHotNames, .bind = bind<&serve::Options::hot>(), .value_hint = "N",
     .needs = {Capability::expert_tiering}, .moves_memory = true, .default_text = "",
     .brief = "MoE models: how many routed experts live in GPU memory (hot), counted over ALL layers.\n"
         "\n"
         "`10000`  10,000 experts in VRAM, each split over the cards\n"
         "`empty`  auto: as many as fit (`0` means the same)\n"
         "\n"
         "The other experts stay in pinned host RAM and are read over PCIe when needed, which is slower. They must fit the host's free RAM.\n"
         "\n"
         "Gives (more hot experts): + decode speed and + prompt reading speed.\n"
         "Takes (more hot experts): - VRAM, so a smaller KV pool.\n"
         "Note: a count past what fits is cut at load. More would make the driver page memory, and every step would run many times slower.\n"
         "Memory: the plan below shows what a value costs."},
    {.key = "XEN_RESERVE", .flag = "--reserve", .label = "VRAM reserve", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 30, .choices = kReserveChoices}, .bind = bind<&serve::Options::reserve_gib>(), .unit = "GiB/card", .value_hint = "GIB",
     .moves_memory = true,
     .brief = "GiB of VRAM kept free on each card after loading (nemochonk: at least 0.5).\n"
         "\n"
         "Gives: + room for other programs that need GPU memory, and for the driver.\n"
         "Takes: - hot experts on qwen38 (slower decode and prompts), - auto KV pool on qwen35 / llama / flint.\n"
         "\n"
         "Tip: raise it if something else needs GPU memory."},
    {.key = "XEN_HOT_RANK", .flag = "--hot-rank", .label = "Hot-expert ranking", .group = Group::capacity, .kind = Kind::path,
     .bounds = {.words = kHotRankWords, .empty_ok = true}, .names = kHotRankNames, .bind = bind<&serve::Options::hot_rank>(), .value_hint = "FILE",
     .needs = {Capability::expert_tiering}, .path = PathRole::ranking, .default_text = "auto",
     .brief = "MoE models: the ranking that decides WHICH experts are hot at startup: the most used ones.\n"
         "\n"
         "The server records it while it serves. It counts the experts your requests use, saves the file every 60 s of decoding and at exit, and "
         "the next start puts the most used experts in GPU memory.\n"
         "\n"
         "`auto`  this model's file in `~/.local/state/xenithium/experts/` (`$XDG_STATE_HOME/xenithium/experts/` when set), outside the "
         "checkout: a new checkout or release keeps it\n"
         "`a path`  that file (also recorded)\n"
         "`empty`  the default placement, nothing recorded\n"
         "\n"
         "Note: nothing is needed before the first start. That run uses the default placement and creates the file.\n"
         "Tip: `scripts/make-hot-rank.sh` (the Experts tab) seeds it from sample chats. Delete the file to start over."},
    {.key = "XEN_MOE_CPU", .flag = "--moe-cpu", .label = "CPU computes cold experts", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kMoeCpuChoices}, .bind = bind<&serve::Options::moe_cpu>(), .value_hint = "off|auto|avx512|avx2",
     .needs = {Capability::expert_tiering}, .output = Output::numerics,
     .brief = "qwen38: the CPU computes part of the experts that did not fit in GPU memory (cold experts), while the cards compute the rest.\n"
         "\n"
         "A cold expert normally crosses PCIe to reach its card. The CPU reads it from RAM itself.\n"
         "\n"
         "`off`  the cards compute every expert\n"
         "`auto`  the best instruction set this CPU has; a CPU with neither stays off\n"
         "`avx512`  AVX-512 BF16: AMD Zen 4 / 5, Intel Xeon 4th gen and later\n"
         "`avx2`  AVX2 + FMA: most x86 CPUs since 2013\n"
         "\n"
         "Gives: + decode speed when part of the experts are cold (big contexts, a fresh ranking).\n"
         "Takes: - CPU: one block of cores per card, fully busy while decoding.\n"
         "Output: changes in the last bits (another summation order)."},
    {.key = "XEN_MOE_CPU_THREADS", .flag = "--moe-cpu-threads", .label = "CPU threads per card", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .choices = kMoeCpuThreadsChoices}, .bind = bind<&serve::Options::moe_cpu_threads>(), .unit = "threads",
     .value_hint = "N", .needs = {Capability::expert_tiering},
     .brief = "Threads per card for the CPU path. Each card has its own pool.\n"
         "\n"
         "Tip: 8 + 8 fills a 16-core CPU. Use fewer on a smaller one: 6 on 12 cores."},
    {.key = "XEN_MOE_CPU_CORES", .flag = "--moe-cpu-cores", .label = "CPU first cores", .group = Group::capacity, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .names = kMoeCpuCoresNames, .bind = bind<&serve::Options::moe_cpu_cores>(), .value_hint = "A,B",
     .needs = {Capability::expert_tiering},
     .brief = "First CPU core of each card's pool, written `A,B`: card 0 from core A, card 1 from core B.\n"
         "\n"
         "`empty`  core 0, then one block of cores per card\n"
         "`-1`  not pinned"},
    {.key = "XEN_MOE_CPU_PCT", .flag = "--moe-cpu-pct", .label = "CPU share of cold experts", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 100, .choices = kMoeCpuPctChoices}, .bind = bind<&serve::Options::moe_cpu_pct>(), .unit = "%", .value_hint = "P",
     .needs = {Capability::expert_tiering},
     .brief = "How many of each layer's cold experts belong to the CPU, as a fixed set chosen at start-up. The cards read the rest over PCIe at the "
         "same time.\n"
         "\n"
         "Gives (higher): + work taken off the PCIe link.\n"
         "Takes (higher): - CPU time per step; at 100 the PCIe link sits idle while the CPU is the bottleneck.\n"
         "Tip: 70 is a good start.\n"
         "Output: a fixed set keeps a prompt's output the same alone and under load."},
    {.key = "XEN_MOE_CPU_MIN_ROWS", .flag = "--moe-cpu-min-rows", .label = "CPU path from rows", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 8, .choices = kMoeCpuMinRowsChoices}, .bind = bind<&serve::Options::moe_cpu_min_rows>(), .unit = "rows", .value_hint = "N",
     .needs = {Capability::expert_tiering}, .output = Output::numerics, .hidden = true,
     .brief = "Decode steps with fewer rows than this keep all cold experts on the cards.\n"
         "\n"
         "Output: above 1, a prompt's output can change with the load."},
    {.key = "XEN_MOE_CPU_MIN_COLD", .flag = "--moe-cpu-min-cold", .label = "CPU path from cold experts", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .choices = kMoeCpuMinColdChoices}, .bind = bind<&serve::Options::moe_cpu_min_cold>(), .unit = "per layer", .value_hint = "N",
     .needs = {Capability::expert_tiering}, .hidden = true,
     .brief = "A sequence hands its CPU experts over only when it uses at least this many of them in a layer.\n"
         "\n"
         "Why: one cold expert per layer is read by the card while it computes the in-memory ones, about as fast as the CPU would be.\n"
         "Output: counted per sequence, so other requests never change a prompt's output."},
    {.key = "XEN_MOE_CPU_TIMEOUT_MS", .flag = "--moe-cpu-timeout-ms", .label = "CPU path wait bound", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .choices = kMoeCpuTimeoutMsChoices}, .bind = bind<&serve::Options::moe_cpu_timeout_ms>(), .unit = "ms", .value_hint = "MS",
     .needs = {Capability::expert_tiering}, .hidden = true,
     .brief = "How long a card waits for the CPU per layer.\n"
         "\n"
         "If the CPU does not answer in time (an overloaded host), the card computes those experts itself and the CPU path switches off until the "
         "next start."},
    {.key = "XEN_KV_LEND", .flag = "--kv-lend", .label = "KV lending (free KV pages put to use)", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kKvLendChoices}, .bind = bind<&serve::Options::kv_lend>(), .value_hint = "on|off", .needs = {Capability::kv_lend},
     .brief = "Puts the KV pool's unused pages to work. They are given back when a conversation grows into them, and refilled while the server is idle.\n"
         "\n"
         "`on`  lend the free pages\n"
         "`off`  the pool's free VRAM stays empty\n"
         "\n"
         "- qwen38: the pages hold extra experts in VRAM.\n"
         "- Dense 27B: the pages hold the prefill's oneDNN weight layouts, so a prompt does not rebuild them per call.\n"
         "\n"
         "Gives: + prompt reading speed; on qwen38 also + decode speed (more hot experts).\n"
         "Takes: - nothing from the KV pool: a conversation that needs the pages gets them back first. The gain shrinks as the pool fills.\n"
         "Output: identical."},
    {.key = "XEN_KV_LEND_KEEP", .flag = "--kv-lend-keep", .label = "KV kept free below lent pages", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kKvLendKeepChoices}, .bind = bind<&serve::Options::kv_lend_keep>(), .unit = "tokens", .value_hint = "N",
     .needs = {Capability::kv_lend},
     .brief = "With KV lending: tokens of KV kept free below the lent pages. Each time a conversation grows past it, more of what the pages hold is "
         "given back."},
    {.key = "XEN_KV_LEND_PARK_S", .flag = "--kv-lend-park-s", .label = "Cached conversation timeout (lending)", .group = Group::capacity,
     .kind = Kind::real, .bounds = {.lo = 0, .choices = kKvLendParkSChoices}, .bind = bind<&serve::Options::kv_lend_park_s>(), .unit = "s",
     .value_hint = "S", .needs = {Capability::expert_tiering},
     .brief = "qwen38 with KV lending: a finished conversation kept by the prefix cache that blocks lent experts is dropped after this many seconds. "
         "The idle server then lends its VRAM to experts again.\n"
         "\n"
         "`0`  keep it until the memory is needed\n"
         "\n"
         "Gives: + hot experts (speed) for the requests that come next.\n"
         "Takes: - that conversation's cache: its next turn reads its whole prompt again. That is a cold re-read, far slower than a cache hit, so "
         "the first turn after a long pause is slow to its first token.\n"
         "\n"
         "Note: the default (3600 s) keeps a cached conversation through a normal pause between prompts. For an interactive server set it higher, "
         "or `0` to keep every cached conversation until the memory is actually needed.",
     .docs = "qwen38 with KV lending: a finished conversation kept by the prefix cache that blocks lent experts is dropped after this many seconds. "
        "The idle server then lends its VRAM to experts again.<br><br>`0`  keep it until the memory is needed<br><br>Gives: + hot experts "
        "(speed) for the requests that come next.<br>Takes: - that conversation's cache: its next turn reads its whole prompt again — a cold "
        "re-read, far slower than a cache hit, so the first turn after a long pause is slow to its first token.<br><br>Note: the default (3600 "
        "s) keeps a cached conversation through a normal pause between prompts. For an interactive server set it higher, or `0` to keep every "
        "cached conversation until the memory is actually needed."},
    {.key = "XEN_KV_LEND_PRESSURE", .flag = "--kv-lend-pressure", .label = "Lending under KV pressure", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kKvLendPressureChoices}, .bind = bind<&serve::Options::kv_lend_pressure>(), .value_hint = "kv|lru|idle",
     .needs = {Capability::expert_tiering},
     .brief = "qwen38 with KV lending: what gives way when a conversation grows into the lent experts.\n"
         "\n"
         "`kv`  the experts give way\n"
         "`lru`  older cached conversations are dropped first\n"
         "`idle`  only cached conversations idle longer than the grace time (`XEN_KV_LEND_GRACE_S`)"},
    {.key = "XEN_KV_LEND_GRACE_S", .flag = "--kv-lend-grace-s", .label = "Cached conversation grace (pressure idle)", .group = Group::capacity,
     .kind = Kind::real, .bounds = {.lo = 0, .choices = kKvLendGraceSChoices}, .bind = bind<&serve::Options::kv_lend_grace_s>(), .unit = "s",
     .value_hint = "S", .needs = {Capability::expert_tiering}, .hidden = true,
     .brief = "qwen38, lending pressure `idle`: how long a cached conversation is safe from being dropped for the experts."},
    {.key = "XEN_KV_ADMIT", .flag = "--kv-admit", .label = "KV a new request may fill", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kKvAdmitChoices}, .bind = bind<&serve::Options::kv_admit>(), .value_hint = "full-speed|pool",
     .brief = "When a new request starts beside running ones. A request that runs alone always starts.\n"
         "\n"
         "`full-speed`  only while its prompt and reply (counted up to 8,192 tokens) fit into the KV size that keeps the model at full speed; else it "
         "waits. With KV lending that is the size at which no expert leaves the VRAM; for other models it is the whole pool\n"
         "`pool`  while it fits into the whole KV pool\n"
         "\n"
         "Gives (full-speed): + speed of the running streams when long chats meet.\n"
         "Takes (full-speed): - time in the queue for the request that waits.\n"
         "Output: identical."},
    {.key = "XEN_EXPERT_EXCHANGE", .flag = "--expert-exchange", .label = "Hot experts follow the traffic", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kExpertExchangeChoices}, .bind = bind<&serve::Options::expert_exchange>(), .value_hint = "on|off",
     .needs = {Capability::expert_tiering},
     .brief = "qwen38 with experts that do not all fit in VRAM (TP1 / TP2): the experts kept in VRAM follow what is being generated now. Every few "
         "decode steps the most-read experts left in host memory change places with the least-read ones in VRAM, copied in the background while "
         "the cards generate.\n"
         "\n"
         "`on`  the VRAM set follows the traffic\n"
         "`off`  the set placed at load (from the recorded ranking) stays\n"
         "\n"
         "Gives: + decode speed when the traffic differs from what the ranking was recorded on, more with more streams.\n"
         "Takes: - 32 experts' worth of VRAM per card (the spare slots the copies land in), - a little PCIe traffic beside the cold reads.\n"
         "Output: identical. Off by itself on four cards (every expert in VRAM) and with the MoE CPU path."},
    {.key = "XEN_EXPERT_CACHE", .flag = "--expert-cache", .label = "Expert cache in spare VRAM", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kExpertCacheChoices, .words = kExpertCacheWords}, .bind = bind_auto<&serve::Options::expert_cache, -1>(),
     .unit = "blobs", .value_hint = "auto|N", .needs = {Capability::expert_tiering},
     .brief = "qwen38 with experts that do not all fit in VRAM (a 16 GB card holds about a third of them): once the warm-up is done, the VRAM still "
         "free on the card holds copies of the experts that live in host memory and were read the most in the last few decode steps. Every "
         "two decode steps the most-read ones take the places of the least-read, copied in the background while the card generates. The host "
         "keeps its copy, so an expert leaves the cache without a copy.\n"
         "\n"
         "`auto`  on while some experts stay cold: the free VRAM down to `XEN_EXPERT_CACHE_KEEP`\n"
         "`0`  off\n"
         "`N`  at most N experts\n"
         "\n"
         "Gives: + decode speed (fewer expert reads over PCIe), more with several streams.\n"
         "Takes: - the VRAM `XEN_RESERVE` and the graphs left free after the warm-up, down to `XEN_EXPERT_CACHE_KEEP` (graphs recorded later "
         "replace older ones instead of growing), - a little PCIe traffic beside the cold reads.\n"
         "Output: identical. Off without the warm-up (`XEN_WARMUP`), on four cards (every expert in VRAM) and with the MoE CPU path."},
    {.key = "XEN_EXPERT_CACHE_KEEP", .flag = "--expert-cache-keep", .label = "VRAM the expert cache leaves free", .group = Group::capacity,
     .kind = Kind::real, .bounds = {.lo = 0, .hi = 30, .choices = kExpertCacheKeepChoices}, .bind = bind<&serve::Options::expert_cache_keep_gib>(),
     .unit = "GiB/card", .value_hint = "GIB", .needs = {Capability::expert_tiering},
     .brief = "qwen38 with the expert cache (`XEN_EXPERT_CACHE`): GiB of VRAM per card it leaves free after the warm-up, for the driver and "
         "for buffers that grow later.\n"
         "\n"
         "Gives (more): + room if something else needs GPU memory.\n"
         "Takes (more): - cached experts, so slower decode."},
    // GLM-5.3-Flash / DeepSeek-V4.1-Flash (IQ experts)
    {.key = "XEN_WAIT_WARM_S", .flag = "--wait-warm", .label = "Wait for the cold-expert warm read", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0}, .bind = bind<&serve::Options::wait_warm_s>(), .unit = "s", .value_hint = "S", .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: before it serves, the server waits up to this many seconds for the background warm read of the "
         "cold experts and the cold pre-warm. 0: no wait (the default)."},
    {.key = "XEN_EXCHANGE_LIMIT", .label = "Expert exchanges per step (GLM-5.3, DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 8, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the live expert exchange. During decode the most-read cold experts move into VRAM in place of "
         "the least-read hot ones, at most this many per step (0 to 8), copied while the cards generate. Empty: 4 on GLM-5.3-Flash, 2 on "
         "DeepSeek-V4.1-Flash. 0: no exchange."},
    {.key = "XEN_EXCHANGE_CACHE_GIB", .label = "Exchange page cache (GLM-5.3, DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1e6, .empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash with the live expert exchange: the page cache kept for the GGUF pages of experts that entered "
         "VRAM. Past it the oldest are dropped from the cache. Empty: 4. 0: no limit."},
    {.key = "XEN_EXCHANGE_READ_MS", .label = "Exchange page read wait (GLM-5.3)", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 60000, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the live expert exchange: how long the exchange waits for the GGUF pages of one batch to come into the page cache. "
         "An exchange whose pages are not there by then is skipped. Empty: 25 ms. 0: only exchanges whose pages are in the cache now."},
    {.key = "XEN_HOT_GIB", .label = "Hot experts VRAM cap (GLM-5.3)", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1e6, .empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: at most this much VRAM per card for the hot experts and the exchange's spares. The free VRAM less --reserve still "
         "applies. Empty: all the free VRAM less --reserve."},
    {.key = "XEN_DS_MIN_MEM_GIB", .label = "Least MemAvailable at load (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1e6, .empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: the MemAvailable below which the server refuses to load (the cold experts are read through the page cache). Empty: "
         "60. 0: no check."},
    {.key = "XEN_HOT_RANK_FILE", .label = "Ranking under test (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "FILE", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: a hot-expert ranking file under test (for example a new capture of the probe's --save-rank-decode), read in "
         "place of --hot-rank. The model's own file stays as it is. Empty or 0: --hot-rank."},
    {.key = "XEN_COLD_LAYER_MIN", .label = "First cold MoE layer", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Keep every expert of model layers below this layer index resident in VRAM, placing cold experts only in this layer and above. "
         "Empty or `0`: off (rank all layers together)."},
    {.key = "XEN_DIRECT_FULL", .label = "Cold experts in a host slab (GLM-5.3)", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: the cold experts live in host memory read with O_DIRECT at load (the full slab when they all fit, else the direct "
         "cache), not in the page cache. On by default; `0`: the page cache, filled at load and by the cold pre-warm."},
    {.key = "XEN_DIRECT_MIRROR", .label = "Full host mirror of MoE experts", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Allocate a direct host slab extent for every expert including hot ones when live exchange is active, so an exchange copies nothing "
         "back from VRAM. Off by default (`0` or empty); `1`: on when every expert fits in the direct cache."},
    {.key = "XEN_DIRECT_LRU", .label = "Direct cache of cold experts", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kDirectLruChoices, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the direct cache, a slab of host memory that holds cold experts read with O_DIRECT in place of "
         "the page cache.\n"
         "\n"
         "`empty`  on when the cold experts' bytes are above the cache's size (the default)\n"
         "`0`  off: the GGUF map, and no full slab\n"
         "`1`  on"},
    {.key = "XEN_DIRECT_CACHE_GIB", .label = "Direct cache size", .group = Group::capacity, .kind = Kind::real, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the size of the direct cache's slab. Empty or 0: the smaller of the cgroup room less 10 GiB "
         "and MemAvailable less 22 GiB."},
    {.key = "XEN_DIRECT_READERS", .label = "Direct cache readers", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .empty_ok = true}, .unit = "threads", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash with the direct cache: the reader threads (1 to 64). Each read is one expert, three O_DIRECT "
         "reads. Empty: 4."},
    {.key = "XEN_PRELOAD_COLD", .label = "Cold pre-warm (GLM-5.3)", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kPreloadColdChoices, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the cold experts in the page cache (not the direct cache): at load, a thread reads the cold experts' GGUF ranges "
         "into the page cache, inside MemAvailable less a margin.\n"
         "\n"
         "`empty`  only when all the cold experts fit (the default)\n"
         "`0`  never\n"
         "`1`  up to the bound, best rank first, also when only a part fits"},
    {.key = "XEN_WARM_ZERO_COUNT", .label = "Warm read past unused experts", .group = Group::capacity, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the background warm read of the cold experts goes on past the first expert that the route "
         "counts never picked. Off by default (the read ends there); `1` turns it on."},
    {.key = "XEN_COLD_PREFETCH_MAX", .label = "Cold read-ahead per request (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .unit = "experts", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_COLD_BATCH_PREFETCH: the most cold experts of one request's list that the read-ahead asks the kernel to "
         "read. Empty: 16."},
    {.key = "XEN_DS_WARM_STOP_DECODE", .label = "Warm read pauses in decode (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: each decode step pauses the store's background warm read for XEN_DS_WARM_HOLD_MS, so the read stops in decode "
         "and goes on when decode stops for that long. Off by default; `1` turns it on."},
    {.key = "XEN_DS_WARM_HOLD_MS", .label = "Warm read pause (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::real,
     .bounds = {.lo = 10, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_WARM_STOP_DECODE: how long each decode step pauses the warm read. Empty: 500 ms. At least 10."},
    {.key = "XEN_DS41_PP2_CONTINUOUS", .label = "DeepSeek V4.1 continuous pipeline", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "Overlap the next decode step with the last PP2 microbatch. Default on with two or more sequences. Set 0 to drain each step."},
    {.key = "XEN_DS41_PP2_TP4", .label = "DeepSeek V4.1 pipeline", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "Split 40 layers across two groups of four cards. Cards 4–7 run DSpark."},
    {.key = "XEN_DS41_PP2_LAYERS", .label = "DeepSeek V4.1 pipeline layout", .group = Group::capacity, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "With XEN_DS41_PP2_TP4=1: give cards 0–3 a block of middle layers, and cards 4–7 the layers before and after it. This divides "
         "the work of a prompt evenly. `auto` takes the block from measured layer times. `first,end` (`10,28` for layers 10 to 27) fixes it. "
         "Turns draft trees and the continuous pipeline off. Empty, `0` or `off`: one split."},
    {.key = "XEN_DS_DSPARK_HOST", .label = "DeepSeek V4.1 host drafter", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "Use the single-slot host drafter on ordinary TP. The two-stage pipeline always drafts on the second socket."},
    {.key = "XEN_ENGRAM_CPU_ASYNC", .label = "DeepSeek V4.1 CPU Engram projection", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .output = Output::numerics, .hidden = true,
     .brief = "Set to 1 to project layer 14 on AVX2 CPU cores during the first GPU layers. Requires a prewarmed table and int8 weights. "
              "CPU sums can round differently. Empty or 0 keeps the GPU projection."},
    {.key = "XEN_ENGRAM_PREWARM", .label = "Engram page-cache pre-warm (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: pre-warm the Engram n-gram table into the Linux page cache at load using parallel posix_fadvise(WILLNEED) and "
         "sequential reads (no mlock), serving decode lookups without NVMe I/O. Empty: on when MemAvailable exceeds table size plus 64 GiB; `0`: off; "
         "`1`: force on."},
    {.key = "XEN_ENGRAM_NUMA_DUP", .label = "Engram 2x NUMA RAM replicas (DeepSeek-V4.1)", .group = Group::capacity, .kind = Kind::choice,
     .bounds = {.choices = kEngramNumaDupChoices, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash on a 2-socket Linux host: duplicate the read-only host Engram n-gram table into two MPOL_BIND RAM replicas "
         "(Socket 0 and Socket 1), so Socket 1 GPUs and CPU threads read local DDR4 RAM without cross-socket traffic. Single-socket hosts keep one copy.\n"
         "\n"
         "`auto`  duplicate when two online NUMA nodes exist and Node 1 has at least 2.5x table size free (the default when empty)\n"
         "`1`  force duplication on 2-socket hosts\n"
         "`0`  off (single copy)"},
    {.key = "XEN_MOE_CPU_PIN0", .label = "CPU pool cores of card 0", .group = Group::capacity, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "A-B,C", .delivery = Delivery::environment, .hidden = true,
     .brief = "The MoE CPU pool (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38): the pool of card 0 runs one thread on each listed core, for example "
         "`0-7,16-19`, in place of --moe-cpu-threads and --moe-cpu-cores. Empty: those flags."},
    {.key = "XEN_MOE_CPU_PIN1", .label = "CPU pool cores of card 1", .group = Group::capacity, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "A-B,C", .delivery = Delivery::environment, .hidden = true,
     .brief = "The MoE CPU pool (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38): the pool of card 1 runs one thread on each listed core, for example "
         "`8-15,24-27`, in place of --moe-cpu-threads and --moe-cpu-cores. Empty: those flags."},
    {.key = "XEN_MOE_CPU_PIN2", .label = "CPU pool cores of card 2", .group = Group::capacity, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "A-B,C", .delivery = Delivery::environment, .hidden = true,
     .brief = "The MoE CPU pool (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38): the pool of card 2 runs one thread on each listed core, in place of "
         "--moe-cpu-threads and --moe-cpu-cores. Empty: those flags."},
    {.key = "XEN_MOE_CPU_PIN3", .label = "CPU pool cores of card 3", .group = Group::capacity, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "A-B,C", .delivery = Delivery::environment, .hidden = true,
     .brief = "The MoE CPU pool (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38): the pool of card 3 runs one thread on each listed core, in place of "
         "--moe-cpu-threads and --moe-cpu-cores. Empty: those flags."},
    {.key = "XEN_MOE_CPU_FAST", .label = "CPU pool fast schedule (IQ)", .group = Group::capacity, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the CPU pool runs its IQ jobs in tiles from one job list per request, and each thread "
         "prefetches its next job. The same sums: the bits do not change. Off by default; `1` turns it on."},
    {.key = "XEN_MOE_CPU_GU_TILES", .label = "CPU pool gate/up tiles per job", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash with XEN_MOE_CPU_FAST: the tiles of one gate/up job (1 to 64). Empty: 1."},
    {.key = "XEN_MOE_CPU_DN_TILES", .label = "CPU pool down tiles per job", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 256, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash with XEN_MOE_CPU_FAST: the tiles of one down job (1 to 256). Empty: 4."},
    {.key = "XEN_MOE_CPU_LEAD", .label = "CPU pool read-ahead per stream", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 65536, .empty_ok = true}, .unit = "B", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash with XEN_MOE_CPU_FAST: the lead-in bytes per stream that a job prefetches. Empty: 2048. 0: "
         "none."},
    {.key = "XEN_MOE_CPU_STEAL", .label = "CPU pool work stealing", .group = Group::capacity, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "The MoE CPU pool (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38), default schedule only: a thread with no job left computes again a job "
         "that another thread took more than XEN_MOE_CPU_STEAL_US ago and has not finished. Off by default; `1` turns it on. Not with "
         "XEN_MOE_CPU_FAST."},
    {.key = "XEN_MOE_CPU_STEAL_US", .label = "CPU pool steal delay", .group = Group::capacity, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 1000000, .empty_ok = true}, .unit = "us", .delivery = Delivery::environment, .hidden = true,
     .brief = "With XEN_MOE_CPU_STEAL (GLM-5.3-Flash, DeepSeek-V4.1-Flash, qwen38): how long a job runs on its thread before another thread may "
         "compute it again, in microseconds. Empty: 30."},
    {.key = "XEN_MOE_CPU_JOIN", .label = "CPU rows joined in the combine (GLM-5.3)", .group = Group::capacity, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the full slab of cold experts: a step's combine reads the CPU pool's rows itself, so the wait launch and its copy do "
         "not run. The same sum. On by default; `0`: the wait launch copies the rows."},
};

}  // namespace

std::span<const Setting> capacity() { return kEntries; }

}  // namespace xenithium::settings::entries
