// Changed by khr0za.
// Xenithium · the catalog's "Prompt processing & cache" settings: prompt reading and the prefix cache.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kPrefillChunkChoices[] = {{"0", "arch default"}, {"512"}, {"1024"}, {"2048"}, {"4096"}};
constexpr Choice kPrefillStallMsChoices[] = {{"0", "whole chunks"}, {"100"}, {"150"}};
constexpr Choice kPrefillPartMsChoices[] = {{"-1", "arch default"}, {"0", "whole calls"}, {"6"}, {"12"}, {"25"}, {"90"}};
constexpr Choice kPrefillMergeChoices[] = {{"1", "off (a call per prompt)"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kPrefillColdStageChoices[] = {{"0", "off"}, {"16"}, {"32"}, {"64"}, {"128"}};
constexpr Choice kPrefillFetchChoices[] = {{"auto", "auto (one card with cold experts)"}, {"0", "off"}, {"96"}, {"160"}};
constexpr std::string_view kPrefillFetchWords[] = {"auto"};
constexpr Choice kPrefixCacheGibChoices[] = {{"2"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kPrefixMarkMinChoices[] = {{"0", "every chat prompt"}, {"1024"}, {"2048"}, {"8192"}};
constexpr Choice kPrefillShareChoices[] = {{"0.33"}, {"0.5"}};
constexpr Choice kKvStoreDirNames[] = {{"", "off (no store)"}};
constexpr Choice kKvStoreDiskGibChoices[] = {{"200"}, {"400"}, {"800"}};
constexpr Choice kKvStoreRamGibChoices[] = {{"0", "off (disk only)"}, {"16"}, {"64"}};
constexpr Choice kKvStoreDaysChoices[] = {{"1"}, {"7"}, {"14"}, {"30"}};
constexpr Choice kKvStoreAgentDaysChoices[] = {{"0.5"}, {"1"}, {"2"}, {"7"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_PREFILL_CHUNK", .flag = "--prefill-chunk", .label = "Prefill chunk", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .multiple_of = 4, .choices = kPrefillChunkChoices}, .bind = bind<&serve::Options::prefill_chunk>(), .unit = "rows",
     .value_hint = "N", .moves_memory = true,
     .brief = "How many prompt tokens are processed in one go.\n"
         "\n"
         "`0`  the model's default: qwen38 and nemochonk 4,096, qwen35 2,048\n"
         "\n"
         "Gives (bigger): + prompt reading speed on long prompts.\n"
         "Takes (bigger): - VRAM for the prompt buffers.\n"
         "KV context (qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 "
         "about a tenth fewer, 16,384 over a quarter fewer.",
     .docs = "How many prompt tokens are processed in one go.<br><br>`0`  the model's default: qwen38 / nemochonk 4,096, qwen35 / llama / "
        "flint 2,048<br><br>Gives (bigger): + prompt reading speed on long prompts.<br>Takes (bigger): - VRAM for the prompt buffers.<br>KV context "
        "(qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 about a "
        "tenth fewer, 16,384 over a quarter fewer."},
    {.key = "XEN_PREFILL_STALL_MS", .flag = "--prefill-stall-ms", .label = "Prefill stall budget", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefillStallMsChoices}, .bind = bind<&serve::Options::prefill_stall_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "While other streams are generating, a new long prompt is read in pieces of about this many ms. The running streams then pause at most "
         "about that long per token.\n"
         "\n"
         "`100`  short pauses\n"
         "`0`  whole chunks: the longest pauses, the fastest first token\n"
         "\n"
         "Gives (lower, above 0): + smoothness of the running streams.\n"
         "Takes (lower, above 0): - time to first token of the new request."},
    {.key = "XEN_PREFILL_PART_MS", .flag = "--prefill-part-ms", .label = "Prefill part length", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = -1, .choices = kPrefillPartMsChoices}, .bind = bind<&serve::Options::prefill_part_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "Splits a long prompt's processing, and the encoding of its images, into parts of about this many ms, with a generation step for the "
         "other streams in between, so running streams stay smooth. When the generation steps take longer than this (many streams, or experts "
         "read from host memory), a part takes about one step instead.\n"
         "\n"
         "`-1`  the model's default (12-90 ms)\n"
         "`0`  no parts\n"
         "\n"
         "Gives (shorter parts): + smoothness and speed of the running streams.\n"
         "Takes (shorter parts): - time to first token of the new request, growing with the number of running streams.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_MERGE", .flag = "--prefill-merge", .label = "Prompts per prefill call", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 16, .choices = kPrefillMergeChoices}, .bind = bind<&serve::Options::prefill_merge>(), .unit = "prompts",
     .value_hint = "1..16", .needs = {Capability::arch_listed},
     .brief = "qwen35, qwen38: short prompts that are waiting together are read in one call instead of one call each. Most of a short call's time does not "
         "depend on its length, so a burst of new requests gets its first tokens sooner.\n"
         "\n"
         "`1`  a call per prompt\n"
         "`4`  up to 4 prompts per call\n"
         "`8`  up to 8\n"
         "`16`  up to 16\n"
         "\n"
         "Gives: + tokens per second in all and + mean time to first token when many short requests arrive at once.\n"
         "Takes: - time to first token of the earliest prompts of a small burst: the prompts of a shared call get their first token together.\n"
         "Output: identical. Each prompt's rows are computed as in its own call.\n"
         "Note: only prompts of 33 to 511 tokens share a call, up to 1,023 rows in all. qwen38 (one or two cards per replica, no MTP layer): 1 to 511 "
         "tokens left to read, up to a prefill chunk in all."},
    {.key = "XEN_PREFILL_FAIR", .flag = "--prefill-fair", .label = "Fair time for prompts", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefill_fair>(), .value_hint = "0|1", .output = Output::numerics, .moves_memory = true,
     .brief = "For several agents or long chats at the same time: a long prompt does not stop the others, and prompts are read faster beside replies.\n"
         "\n"
         "`0`  off (the default)\n"
         "`1`  on\n"
         "\n"
         "What it changes while some requests write and others wait for their prompt:\n"
         "- The prompts' part of the time follows the number of requests that wait: from 70 to 80 percent (`XEN_PREFILL_SHARE` is not read).\n"
         "- The shortest prompt goes first, but each second that a prompt waits counts as 1,000 tokens less.\n"
         "- Prompts that arrive together stop the generation only when they have at most 8,192 tokens in all.\n"
         "- qwen38 on two cards and nemochonk read long prompts in calls of 2,048 tokens instead of 256. Each call runs in parts of whole layers, "
         "with a generation step between the parts.\n"
         "- qwen38 on two cards with `XEN_PREFILL_OWNER_ROWS=1` and no MTP layer saves the state for a chat's next turn inside the last prompt call, "
         "without a call of its own (about 40 MB more memory on each card).\n"
         "\n"
         "Gives: + time to first token, + prompt speed beside replies, + no reply that stops for seconds.\n"
         "Takes: - speed of the replies while many prompts wait.\n"
         "Output: a prompt that is read beside replies is computed in larger calls, so late tokens can differ in the last bits, as between two "
         "loads of the server."},
    {.key = "XEN_PREFILL_COLD_STAGE", .flag = "--prefill-cold-stage", .label = "Cold-expert staging", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefillColdStageChoices}, .bind = bind<&serve::Options::prefill_cold_stage>(), .unit = "blobs", .value_hint = "N",
     .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38: VRAM for this many expert blobs per card, used to copy cold experts once per long prompt instead of reading them over PCIe "
         "again and again. Taken only when some experts stay in host RAM (nothing on four cards, where every expert fits).\n"
         "\n"
         "`0`  off\n"
         "`16` / `32` / `64`  less VRAM; long prompts slower when many experts are cold\n"
         "`128`  enough for 4,096-token chunks\n"
         "\n"
         "Gives: + prompt reading speed when many experts are cold: the more experts live in host RAM, the more `128` gains over `16`-`64`; "
         "nothing when nearly all fit.\n"
         "Takes: - this many experts' worth of VRAM per card (`128`: 0.16 GiB on two cards) out of the experts kept in VRAM: a little decode "
         "speed.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_FETCH", .flag = "--prefill-fetch", .label = "Prompt experts fetched ahead", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 512, .choices = kPrefillFetchChoices, .words = kPrefillFetchWords}, .bind = bind_auto<&serve::Options::prefill_fetch, -1>(),
     .unit = "blobs per layer", .value_hint = "auto|N", .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38 with experts that do not all fit in VRAM: VRAM for this many experts per layer, in three buffers per card (two on one card). "
         "While a long prompt is read in one go (4,096 tokens and more on two cards, 1,792 on one), each layer's experts that live in host memory are "
         "copied to the card in the background while the layers before it compute, so the prompt's experts wait less on PCIe.\n"
         "\n"
         "`auto`  one card: as many as cover a layer's cold experts beside `XEN_PREFILL_COLD_STAGE` (up to 160); two and four cards: off\n"
         "`0`  off: the prompt reads those experts over PCIe in place\n"
         "`96`  enough for 4,096-token chunks on two cards (`XEN_PREFILL_CHUNK` 0 / 4096)\n"
         "`160`  for 8,192-token chunks\n"
         "\n"
         "Worth turning on when many experts are cold and prompts are long (agents, documents): it adds to what `XEN_PREFILL_COLD_STAGE` gives. "
         "One card (a 16 GB card holds about a third of the experts) reads each cold expert once per layer and chunk, beside the compute.\n"
         "\n"
         "Gives: + prompt reading speed on long prompts (two cards: 32K tokens and more, much more with `XEN_PREFILL_CHUNK=8192` and `160`; one "
         "card: every prompt of 1,024 tokens and more).\n"
         "Takes: - 3 x this many experts' worth of VRAM per card (one card: 2 x) out of the experts kept in VRAM (160: 480 experts, 0.6 GiB "
         "per card on two cards): - decode speed (most with several streams), - short prompts; 8,192-token chunks take 2.1 GiB more per card on top.\n"
         "Output: identical. Nothing to do on four cards (every expert in VRAM) or with the MoE CPU path."},
    {.key = "XEN_PREFIX_CACHE", .flag = "--prefix-cache", .label = "Prefix cache", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_cache>(), .value_hint = "0|1", .moves_memory = true,
     .brief = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is new.\n"
         "\n"
         "`on`  remember\n"
         "`off`  every prompt is read from the start\n"
         "\n"
         "Gives: + time to first token on every later turn of a conversation. Several requests at once on one document read it once and share it.\n"
         "Takes: - host RAM for the snapshots (`XEN_PREFIX_CACHE_GIB`). - bit-exactness: a reply continued from the cache can differ from one "
         "that read the same prompt from the start.\n"
         "KV context (27B): its staging buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.\n"
         "Careful: one cache serves every client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client "
         "sent the same start before. Turn it off where clients must not learn of each other's prompts.",
     .docs = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is "
        "new.<br><br>`on`  remember<br>`off`  every prompt is read from the start<br><br>Gives: + time to first token on every later turn of a "
        "conversation. Several requests at once on one document read it once and share it.<br>Takes: - host RAM for the snapshots "
        "(`XEN_PREFIX_CACHE_GIB`). - bit-exactness on Flash-Next: a reply continued from the cache can differ from one that read the same prompt "
        "from the start. Qwen3.8-27B: the same reply, bit for bit (a request alone); the cache continues from a multiple of 64 tokens, or of the "
        "prefill chunk while `XEN_ATTN_TAIL` is 1 or 2 or the library prefill GEMMs run (`XEN_PREFILL_GEMM`).<br>KV context (27B): its staging "
        "buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.<br>Careful: one cache serves every "
        "client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client sent the same start before. Turn "
        "it off where clients must not learn of each other's prompts."},
    {.key = "XEN_PREFIX_CACHE_GIB", .flag = "--prefix-cache-gib", .label = "Prefix cache host memory", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefixCacheGibChoices}, .bind = bind<&serve::Options::prefix_cache_gib>(), .unit = "GiB", .value_hint = "F",
     .moves_memory = true,
     .brief = "Host RAM for the prefix cache's snapshots, shared by all cards.\n"
         "\n"
         "Gives (more): + conversations remembered, so fewer prompts are read again from the start (it matters with many agents at once).\n"
         "Takes (more): - host RAM. One snapshot takes roughly 60-160 MiB, depending on the model and its drafter."},
    {.key = "XEN_PREFIX_MARK_MIN", .flag = "--prefix-mark-min", .label = "Prefix cache mark from", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefixMarkMinChoices}, .bind = bind<&serve::Options::prefix_mark_min>(), .unit = "tokens", .value_hint = "N",
     .brief = "Chat prompts at least this long are split where the reply starts, so the next turn can resume exactly there.\n"
         "\n"
         "`0`  every chat prompt\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - one extra short step per marked prompt."},
    {.key = "XEN_PREFIX_LIVE", .flag = "--prefix-live", .label = "Prefix cache live resumes", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_live>(), .value_hint = "0|1",
     .brief = "The next turn continues right after the previous reply instead of re-reading it.\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - bit-exactness: late tokens may differ slightly from a cache-free run."},
    {.key = "XEN_PC_MARK_LAST", .flag = "--pc-mark-last", .label = "Prefix cache mark the resume point", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::pc_mark_last>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
         "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.\n"
         "\n"
         "`1`  mark it (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when the store is smaller than the conversations need (many agents, or a draft model "
         "whose snapshots are larger).\n"
         "Takes (1): - with a draft model and without XEN_PC_SLOT_RESERVE, fewer cache hits. Use the two together.\n"
         "Needs: the prefix cache. Output: the same as without the cache; no call boundary moves.",
     .docs = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
        "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.<br><br>`1`  "
        "mark it (the default)<br>`0`  off: the plain store<br><br>Gives (1): + time to first token of the next turns when the store is smaller "
        "than the conversations need (many agents, or a draft model whose snapshots are larger).<br>Takes (1): - with a draft model and without "
        "`XEN_PC_SLOT_RESERVE`, fewer cache hits (a host trace: 1,264 against 1,456 continued tokens). Use the two together.<br>Needs: the "
        "prefix cache. Output: the same as without the cache; no call boundary moves."},
    {.key = "XEN_PC_SLOT_RESERVE", .flag = "--pc-slot-reserve", .label = "Prefix cache one snapshot per slot", .group = Group::prompt,
     .kind = Kind::toggle, .bind = bind<&serve::Options::pc_slot_reserve>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. Each slot keeps its newest snapshot that its next turn can continue from against the other slots' snapshots; the "
         "store's least-recently-used rule runs over the rest.\n"
         "\n"
         "`1`  keep one per slot (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when several conversations share a small store.\n"
         "Takes (1): - a slot that finds the store full of other slots' kept snapshots saves none.\n"
         "Needs: the prefix cache. Output: the same as without the cache."},
    {.key = "XEN_PC_FORK_UNSHARED", .label = "Prefix cache reserve after a fork", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
         "reserves only the KV pages past it, after the fork. Without it the whole prompt is reserved first and the shared part given back, a "
         "transient that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.\n"
         "\n"
         "`1`  reserve after the fork\n"
         "`0`  off (the default)\n"
         "\n"
         "Gives (1): + cache hits on a tight KV pool.\n"
         "Needs: the prefix cache. Output: the same as without the cache.",
     .docs = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
        "reserves only the pages past it, after the fork. Today it reserves the whole prompt first and gives the shared part back, a transient "
        "that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.<br><br>`1`  reserve after the "
        "fork<br>`0`  today's policy (the default)<br><br>Gives (1): + cache hits on a tight KV pool.<br>Needs: the prefix cache. Output: the "
        "same as without the cache."},
    {.key = "XEN_KV_STORE_DIR", .flag = "--kv-store-dir", .label = "KV store folder", .group = Group::prompt, .kind = Kind::path,
     .bounds = {.empty_ok = true}, .names = kKvStoreDirNames, .bind = bind<&serve::Options::kv_store_dir>(), .value_hint = "DIR", .file = FileScope::model,
     .brief = "Keeps the cache of finished chats in host RAM and in this folder, behind the prefix cache. A chat then continues without a new read of its "
         "history, also after a restart.\n"
         "\n"
         "`empty`  off (the default)\n"
         "`a folder`  on. The server makes the folder if it is not there. Several servers can share it.\n"
         "\n"
         "Gives: + time to first token on a chat that left the cards.\n"
         "Takes: - disk space (`XEN_KV_STORE_DISK_GIB`) and host RAM (`XEN_KV_STORE_RAM_GIB`). The files come from what the chats said: only "
         "the server's user can read them.\n"
         "Needs: the prefix cache. Output: the same as from the prefix cache."},
    {.key = "XEN_KV_STORE_DISK_GIB", .flag = "--kv-store-disk-gib", .label = "KV store disk limit", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvStoreDiskGibChoices, .lo_open = true}, .bind = bind<&serve::Options::kv_store_disk_gib>(), .unit = "GiB",
     .value_hint = "F", .file = FileScope::model,
     .brief = "The most disk space of the KV store's folder, all models together. Past it, the chats of agents go first (requests with "
         "`\"session_class\": \"agent\"`), then the others, each time the one that was used least recently.\n"
         "\n"
         "Gives (more): + chats that continue without a new read.\n"
         "Takes (more): - disk space.\n"
         "Output: the same."},
    {.key = "XEN_KV_STORE_RAM_GIB", .flag = "--kv-store-ram-gib", .label = "KV store host memory", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvStoreRamGibChoices}, .bind = bind<&serve::Options::kv_store_ram_gib>(), .unit = "GiB", .value_hint = "F",
     .file = FileScope::model,
     .brief = "The most host RAM this server uses for the KV store's copies.\n"
         "\n"
         "`0`  no copies in RAM: chats come back from the disk\n"
         "\n"
         "Gives (more): + time to first token: a chat comes back from RAM faster than from the disk.\n"
         "Takes (more): - host RAM.\n"
         "Output: the same."},
    {.key = "XEN_KV_STORE_DAYS", .flag = "--kv-store-days", .label = "KV store days", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvStoreDaysChoices, .lo_open = true}, .bind = bind<&serve::Options::kv_store_days>(), .unit = "days",
     .value_hint = "F", .file = FileScope::model,
     .brief = "How long the KV store keeps a chat after its last message.\n"
         "\n"
         "Gives (more): + chats that continue without a new read.\n"
         "Takes (more): - disk space.\n"
         "Output: the same."},
    {.key = "XEN_KV_STORE_AGENT_DAYS", .flag = "--kv-store-agent-days", .label = "KV store days of agents", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kKvStoreAgentDaysChoices, .lo_open = true}, .bind = bind<&serve::Options::kv_store_agent_days>(), .unit = "days",
     .value_hint = "F", .file = FileScope::model,
     .brief = "How long the KV store keeps an agent's chat (requests with `\"session_class\": \"agent\"`) after its last message. `XEN_KV_STORE_DAYS` is the "
         "upper limit.\n"
         "\n"
         "Gives (more): + agents that continue without a new read.\n"
         "Takes (more): - disk space.\n"
         "Output: the same."},
    {.key = "XEN_PREFILL_SHARE", .label = "Prompt time share while decoding", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kPrefillShareChoices, .empty_ok = true}, .delivery = Delivery::environment,
     .brief = "How the loop divides its time between reading new prompts and generating for the requests that are already answering. By default every "
         "loop turn runs one prompt call (or one part of a split call) next to the generation step, so a long prompt arriving slows down every "
         "stream that is generating while it is read. With a share `s` between 0 and 1, while any request generates, prompt reading gets about "
         "`s` of the loop's wall time and generation the rest; with nothing generating, prompts run at full speed again.\n"
         "\n"
         "`empty`  off: one prompt call or part every loop turn (the default)\n"
         "`0.33`  about a third of the time for prompts, two thirds for generation\n"
         "\n"
         "Gives: + steadier and faster generation for the users already answering while long prompts arrive (interactive serving with several "
         "users).\n"
         "Takes: - a long prompt can take longer to read while others generate (it gets at most its share).\n"
         "Note: every model. 0 and 1 also mean off.\n"
         "Output: the same."},
    {.key = "XEN_PREFILL_COHORT", .label = "Cohort prefill draining", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "When two or more prompts wait while nothing decodes, finish prefilling that bounded cohort in full chunks before entering decode.\n"
         "\n"
         "`1` or empty  on (the default)\n"
         "`0`  off: interleave decode as soon as the first prompt finishes\n"
         "\n"
         "Gives (1): + cohort prompt speed and + batched decode throughput when several requests arrive together.\n"
         "Takes (1): - time to first token of the shortest prompt in a burst.\n"
         "Output: identical."},
    {.key = "XEN_PF_COALESCE_MS", .label = "Short-prompt coalesce window", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 2000, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment,
     .brief = "With `XEN_PREFILL_MERGE` above 1 while other streams decode, hold a small waiting set of short mergeable prompts up to this many ms so staggered arrivals share one merged prefill call.\n"
         "\n"
         "`0` or empty  off (the default)\n"
         "\n"
         "Gives: + merged prefill batch size on staggered short bursts.\n"
         "Takes: - time to first token up to the coalesce window while other streams decode.\n"
         "Output: identical."},
    {.key = "XEN_PF_COALESCE_MIN", .label = "Short-prompt coalesce target", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 2, .hi = 16, .empty_ok = true}, .unit = "prompts", .delivery = Delivery::environment,
     .brief = "With `XEN_PF_COALESCE_MS` above 0, release the coalesce hold early once at least this many mergeable short prompts are waiting. Empty: 4.\n"
         "\n"
         "Output: identical."},
    // GLM-5.3-Flash / DeepSeek-V4.1-Flash (IQ experts)
    {.key = "XEN_PROMPT_GROUP", .label = "Prompt group rows (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "rows", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: the prompt group pass. A long prompt runs layer by layer for up to this many rows at once, and each MoE layer copies "
         "its cold experts to the cards once (the stream) instead of computing them row by row on the CPU. Empty: 4096 (the server's default). 0: "
         "off, the prompt runs in decode steps.\n"
         "\n"
         "Takes: - a cancel or a new request waits for the running group call."},
    {.key = "XEN_PROMPT_GROUP_MIB", .label = "Prompt group buffers (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: VRAM per card for the group's buffers; the group gets fewer rows when they do not fit. Empty: 400."},
    {.key = "XEN_PROMPT_GROUP_FLOOR_GIB", .label = "Prompt group VRAM floor (GLM-5.3)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: VRAM that each card keeps free after the group's buffers and the stream's ring. Empty: 3.0."},
    {.key = "XEN_PROMPT_GROUP_HOT", .label = "Prompt group with every expert in VRAM (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with every expert in VRAM (no CPU pool): the prompt group runs its hot call only. Empty or 1: on. 0: the prompt runs in "
         "decode steps."},
    {.key = "XEN_PROMPT_STREAM", .label = "Prompt group stream (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the stream, in which each MoE layer copies its cold experts to the cards once per group call. Empty "
         "or 1: on. 0: the group computes the cold experts on the CPU pool."},
    {.key = "XEN_PROMPT_STREAM_EXPERTS", .label = "Prompt stream in expert passes (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the streamed cold experts run in expert passes (each expert decoded about once per call) instead "
         "of row passes. Empty: on (the server's default). 0: row passes."},
    {.key = "XEN_PROMPT_STREAM_OVERLAP", .label = "Prompt stream copies on the copy engine (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: the copies of the streamed experts run on each card's copy engine, so the next copy runs while the "
         "card computes. Empty: on (the server's default). 0: the copies run on the compute queue."},
    {.key = "XEN_PROMPT_STREAM_XCHG", .label = "Prompt stream with the exchange (GLM-5.3)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group and the live expert exchange: the stream stays on, and each group call first rebuilds the hot "
         "tables from the experts in VRAM now. Empty: on (the server's default). 0: with the exchange on, the group computes the cold experts on "
         "the CPU pool."},
    {.key = "XEN_PROMPT_STREAM_PASS", .label = "Prompt stream rows per pass (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 32, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the stream: rows per streamed pass, at least 32. Empty: 512."},
    {.key = "XEN_PROMPT_STREAM_RATIO", .label = "Prompt stream layer ratio (GLM-5.3)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the stream: a layer streams when its cold (row, expert) picks are at least this many times its cold experts; else "
         "its cold experts run on the CPU pool. Empty: 12."},
    {.key = "XEN_PROMPT_STREAM_FEW", .label = "Prompt stream few-pick experts on the CPU (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the prompt group: in a streamed layer, the cold experts with fewer than this many row picks run on the CPU pool "
         "instead of the stream. Empty or 0: off (the server's default)."},
    {.key = "XEN_PROMPT_STREAM_FEW_PAIRS", .label = "Prompt stream CPU pairs cap (GLM-5.3)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with XEN_PROMPT_STREAM_FEW: the most (row, expert) pairs per card and layer that go to the CPU pool; the rest stream as "
         "usual. Empty: 1024."},
    {.key = "XEN_DS_PROMPT_GROUP", .label = "Prompt group (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: the prompt group pass, as GLM-5.3-Flash's XEN_PROMPT_GROUP. Empty or 1: on (the default). 0: the prompt runs in "
         "decode steps."},
    {.key = "XEN_DS_PROMPT_GROUP_ROWS", .label = "Prompt group rows (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash rounds the group down to whole steps. The default is 1024 rows on PP2 and 4096 otherwise. Resident "
         "groups shrink to fit free VRAM."},
    {.key = "XEN_DS_PROMPT_GROUP_MIB", .label = "Prompt group buffers (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: VRAM per card for the group's buffers; the group gets fewer rows when they do not fit. "
         "Empty: 512."},
    {.key = "XEN_DS_PROMPT_GROUP_FLOOR_GIB", .label = "Prompt group VRAM floor (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .unit = "GiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with the prompt group: VRAM that each card keeps free after the group's buffers. Empty: 3.0."},
    {.key = "XEN_DS_ATTN_GATHER_LAYERS", .label = "Prompt attention gather layers (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .unit = "layers", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash on TP8 with the prompt group: the most layers whose attention sums move BF16 rows inside a "
         "socket in place of FP32 partials. The result is the same. Each layer takes 15 MiB per card and needs all its experts in VRAM. "
         "Empty: every layer that fits above the group's VRAM floor. 0: off."},
    {.key = "XEN_DS_GROUP_CHECK", .label = "Prompt group wire checks (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 2, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash checks wire errors at group completion (0), after pass A (1), or after both passes (2). Resident PP2 "
         "and hybrid TP8 default to 0 without profiling. CPU pools default to 1 on TP2 and 2 otherwise."},
    {.key = "XEN_DS_PASSB_DRAIN", .label = "Prompt group wait after pass B (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash can wait after each pass B. This defaults to off for resident PP2 and hybrid TP8 without profiling. "
         "XEN_DS_GROUP_CHECK=2 always waits."},
    {.key = "XEN_DS_PROMPT_STREAM", .label = "Prompt group stream (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash enables grouped XMX on fully resident PP2 and TP8 when free VRAM allows. Unset: on for resident PP2 and TP8, off "
         "for cold-tier loads. 1: also enables cold expert VRAM ring streaming (needs XEN_DS_PROMPT_STREAM_XCHG with live exchange). 0: off."},
    {.key = "XEN_DS_PROMPT_STREAM_MIB", .label = "Prompt stream ring (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 64, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: VRAM per card for the ring and the stream's buffers, taken out of the hot-set budget at "
         "load. Empty: 1536. At least 64."},
    {.key = "XEN_DS_PROMPT_STREAM_EXPERTS", .label = "Prompt stream in expert passes (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: expert passes instead of row passes, as GLM-5.3-Flash's XEN_PROMPT_STREAM_EXPERTS. "
         "Unset: on for resident grouped XMX, off for cold streaming. 0: row passes."},
    {.key = "XEN_DS_PROMPT_STREAM_OVERLAP", .label = "Prompt stream copies on the copy engine (DeepSeek-V4.1)", .group = Group::prompt,
     .kind = Kind::toggle, .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: the ring copies run on the copy engine, else on the compute queue. Off by default."},
    {.key = "XEN_DS_PROMPT_STREAM_XCHG", .label = "Prompt stream with the exchange (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: the stream stays on with the live expert exchange, and each group call rebuilds the hot "
         "tables. Off by default: the exchange turns the stream off."},
    {.key = "XEN_DS_PROMPT_STREAM_PASS", .label = "Prompt stream rows per pass (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 32, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash uses one pass per resident group by default. The cold stream defaults to 512 rows per pass. Minimum "
         "32."},
    {.key = "XEN_DS_PROMPT_STREAM_RATIO", .label = "Prompt stream layer ratio (DeepSeek-V4.1)", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash with XEN_DS_PROMPT_STREAM: a layer streams when its cold pairs are at least this many times its cold experts. "
         "Empty: 12."},
};

}  // namespace

std::span<const Setting> prompt() { return kEntries; }

}  // namespace xenithium::settings::entries
