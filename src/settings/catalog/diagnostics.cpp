// Changed by khr0za.
// Xenithium · the catalog's "Diagnostics" settings: logging, profiling and probe switches.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kPfProfileChoices[] = {{"", "off"}, {"1", "1 (host wall per phase)"}, {"2", "2 (device time, barriers)"}, {"3", "3 (GT stamps)"}};
constexpr Choice kUncompressedChoices[] = {{"", "off (the driver decides)"}, {"peer", "peer (the cards' mailboxes)"}, {"all", "all (every allocation)"}};
constexpr Choice kQsaPfTilesChoices[] = {{"", "8 tiles (default)"}, {"1", "1 (bits of the generation step)"}};
constexpr Choice kIqRowsChoices[] = {{"", "DPAS (default)"}, {"dp4a", "dp4a (the decode kernels' int8 form)"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_REPORT_LAUNCH", .flag = "--report-launch", .label = "Report the launch (benchmarks)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::report_launch>(), .presence_flag = true,
     .brief = "Shows how the server was started in GET /v1/models (its arguments and every XEN_ variable), so a benchmark's page can say \"Run this "
         "yourself\" with the exact command.\n"
         "\n"
         "Note: the values of key-, token- or password-like names are hidden, but local paths (the model folder) are visible to every client that "
         "can reach the server. Its build, the oneAPI version, the drafter and the cards are reported either way.",
     .docs = "Shows how the server was started in `GET /v1/models` (`launch`: its arguments and every `XEN_` variable), so a benchmark's page can say "
        "\"Run this yourself\" with the exact command.<br><br>Note: `GET /v1/models` needs no API key unless the keys file requires one "
        "(`XEN_API_KEYS_FILE`), so everything in it is visible to every "
        "client that can reach the server (bind `127.0.0.1` to keep it local). Hidden: the value of a name with a key, token, password or auth "
        "part (`XEN_API_KEY`, `--x-token`, `XEN_AUTHORIZATION`), a value that looks like a token whatever its name (`hf_...`, `sk-...`, "
        "`ghp_...`, a JWT, `Bearer ...`), and the password of any URL (`http://user:(hidden)@proxy`). Not hidden: local paths (the model "
        "folder), and a secret that neither its name nor its form gives away: keep those out of the launch, or this off. Reported either way, "
        "without this: the build, the oneAPI version, the drafter, the cards (name, memory, PCI address, driver) and the machine (OS, kernel, "
        "CPU, RAM). The launch repeats only on the same host and paths; `build` is the checkout when it was compiled (`-dirty`: uncommitted "
        "changes then), `unknown` without a checkout (a Docker build without `XEN_BUILD_REV`, or git refusing the folder)."},
    {.key = "XEN_PF_LOG", .label = "Prefill call log", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic: one log line per prompt-processing call, part and generation step."},
    {.key = "XEN_VISION_PROFILE", .flag = "--vision-profile", .label = "Image encode profile", .group = Group::diagnostics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::vision_profile>(), .value_hint = "0|1", .needs = {Capability::vision}, .hidden = true,
     .brief = "Diagnostic: the log line of each image encode also splits the vision encoder's time by kind of step (attention, MLP, norms, "
         "copies between cards, ...).\n"
         "\n"
         "`off`  the line gives the cards the image ran on, the time of the copies between them and the host time before the encode only\n"
         "`on`  plus the split\n"
         "\n"
         "Takes (on): - time to first token of image requests: the server waits for every step of the encoder to finish before it queues the next. "
         "Never use it to measure speed.\n"
         "Output: identical."},
    {.key = "XEN_PF_PROFILE", .label = "Prefill profile", .group = Group::diagnostics, .kind = Kind::choice,
     .bounds = {.choices = kPfProfileChoices, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::layer_pipeline},
     .hidden = true,
     .brief = "qwen38 diagnostic: times every prompt-processing phase.\n"
         "\n"
         "`1`  host time\n"
         "`2`  device time with barriers\n"
         "`3`  GPU clock stamps\n"
         "\n"
         "Takes: - prompt reading speed. Never use it to measure speed."},
    {.key = "XEN_QSA_PF_TILES", .label = "Prompt attention tiling", .group = Group::diagnostics, .kind = Kind::choice,
     .bounds = {.choices = kQsaPfTilesChoices, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::qsa_prompt},
     .hidden = true,
     .brief = "qwen38 numerics switch for the prompt's attention.\n"
         "\n"
         "`empty`  the faster 8-tile prompt attention (the default)\n"
         "`1`  the generation step's tiling: bit-equal to it\n"
         "\n"
         "Gives (1): + bit-equality of prompt reading with generation.\n"
         "Takes (1): - a little prompt reading speed."},
    {.key = "XEN_UNCOMPRESSED", .label = "Uncompressed card memory", .group = Group::diagnostics, .kind = Kind::choice,
     .bounds = {.choices = kUncompressedChoices, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic for a driver that corrupts compressed card memory: asks Level Zero for memory that is not compressible "
         "(ZE_extension_memory_compression_hints).\n"
         "\n"
         "`empty`  the driver decides (the default)\n"
         "`peer`  the mailboxes the other cards write\n"
         "`all`  every device allocation\n"
         "\n"
         "Note: a hint. A driver without the extension ignores it. Try it when sums between cards are wrong after a kernel or driver change."},
    {.key = "XEN_DEC_PROFILE", .label = "Decode profile", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 diagnostic: GPU clock stamps around every module of the generation step and around the launches of its MoE and attention. "
         "The log gets the times per module, MoE launch and attention stage on every card every 512 steps, and those of the steps left when the "
         "model is unloaded or the server stops.\n"
         "\n"
         "Takes: - decode speed. Never use it to measure speed."},
    {.key = "XEN_MOE_DEC_KS", .label = "Decode MoE k splits", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 tuning switch: the generation step's MoE k splits as `gate_up,down` (0 = the kernel's own: 8 and 2), each 0, 1, 2, 4, 8 "
         "or 16.\n"
         "\n"
         "`empty`  the kernel's splits (the default)\n"
         "`8,1`  one Arc Pro B65 with Qwen4-35B-A3B: MoE 3.56 -> 3.32 ms per 9-row verify step\n"
         "\n"
         "Output: a down split of 1 sums in another fp32 order; gate_up splits keep the bits."},
    {.key = "XEN_HC_DEC_KS", .label = "Decode HC mixer k splits", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 tuning switch: the generation step's HC mixer k splits as `down,up` (0 = the mixer's own), each 0, 1, 2, 4, 8 or 16.\n"
         "\n"
         "`empty`  the mixer's splits (the default)\n"
         "`0,1`  one Arc Pro B65 with Qwen4-35B-A3B: HC 1.215 -> 1.178 ms per 9-row verify step\n"
         "\n"
         "Output: identical."},
    {.key = "XEN_GDN_DEC_KS", .label = "Decode GDN k splits", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 tuning switch: the generation step's GDN projection k splits as `qkvz,out` (0 = the automatic split), each 0, 1, 2, 4, 8 "
         "or 16.\n"
         "\n"
         "`empty`  the automatic splits (the default)\n"
         "`8,0`  one Arc Pro B65 with Qwen4-35B-A3B, int4 GDN: GDN 1.894 -> 1.786 ms per 9-row verify step\n"
         "\n"
         "Output: another fp32 summation order per split."},
    {.key = "XEN_DEC_PROFILE_LAYER", .label = "Decode profile layer", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = -1, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 diagnostic (XEN_DEC_PROFILE 1): the one layer whose modules get the clock stamps: its two mixers, its attention and its MoE. "
         "The rest of the step keeps only its first and its last stamp, for the step's span.\n"
         "\n"
         "`-1`  every layer (the default)\n"
         "\n"
         "Gives: + times nearer to those of a step without stamps (each stamp is one more launch)."},
    {.key = "XEN_DEC_PROFILE_ROWS", .label = "Decode profile rows", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 128, .empty_ok = true}, .unit = "rows", .delivery = Delivery::environment, .needs = {Capability::layer_pipeline},
     .hidden = true,
     .brief = "qwen38 diagnostic (XEN_DEC_PROFILE 1): a row count. Only the generation steps that run the kernels of its row shape (1-4 rows, 5-8, "
         "9-16, ..) get the clock stamps and count.\n"
         "\n"
         "`0`  every step (the default)\n"
         "\n"
         "Use it where the steps' row counts vary: the times of one row shape stay apart from the others."},
    {.key = "XEN_UNFUSED", .label = "Unfused launches", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 63, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::layer_pipeline}, .hidden = true,
     .brief = "qwen38 diagnostic: runs a fused launch as the launches it replaced. A sum of: 1 the 8-bit experts' shared slot in the routed "
         "launches, 2 the int8 experts' prompt quantiser, 4 the attention's card sum in the MLP mixer, 8 the MoE's combine in the next mixer, 16 "
         "the GDN prompt rows' norm, 32 the drafter pass's waits (set: every queue drains, not only the pass's graphs end).\n"
         "\n"
         "Use it to time a fused launch against the launches it replaced, and to find the fused launch that a GPU gate fails on."},
    {.key = "XEN_EXPERT_STATS", .label = "Expert read counters", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::expert_tiering}, .hidden = true,
     .brief = "qwen38 diagnostic: counts where the decode steps read each routed expert from (hot, lent or cached in VRAM, or host memory over "
         "PCIe) and what the prompt calls fetch. The log gets one `engine: experts:` line with every periodic `engine:` line: blob reads per step "
         "and per token by place, the MB read from host memory per step, and the share of the median step those reads take at the host-read "
         "rate measured at load. `XEN_DEC_PROFILE` turns it on too.\n"
         "\n"
         "Takes: - a little decode speed (a 40 KB copy every four steps)."},
    {.key = "XEN_DRAFT_GRAPHS", .label = "Drafter pass graphs kept", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 4, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Block drafter (DFlash 2 / DSpine): the most recorded drafter-pass graphs kept on the cards (a number, at least 4; default `96`, `160` "
         "for qwen38 on 32 GB cards, `72` with XEN_STEP_GRAPHS). Each holds about 10 MiB per card; once the cap is reached the least recently used "
         "one is dropped, and the log says so once.\n"
         "\n"
         "Lower: + VRAM headroom on tight cards. Takes: - a recording (~20-40 ms) whenever a dropped step shape comes back.\n"
         "Output: the same.",
     .docs = "Block drafter (DFlash 2 / DSpine): the most recorded drafter-pass graphs kept on the cards (a number, at least 4; default `96`, `160` "
        "for qwen38 on 32 GB cards, `72` with `XEN_STEP_GRAPHS`). Each holds about 10 MiB per card; once the cap is reached the least recently used "
        "one is dropped, and the log says so once.<br><br>Lower: + VRAM headroom on tight cards. Takes: - a recording (~20-40 ms) whenever a dropped step shape comes "
        "back.<br>Output: the same."},
    {.key = "XEN_STEP_GRAPHS_MAX", .label = "Decode step graphs kept", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 4, .empty_ok = true}, .unit = "graphs", .delivery = Delivery::environment, .needs = {Capability::dense_step},
     .hidden = true,
     .brief = "The most decode step graphs kept (XEN_STEP_GRAPHS 1); the least recently replayed is dropped at the cap.\n"
         "\n"
         "`empty`  32 (the default)\n"
         "\n"
         "Lower: + VRAM headroom. Takes: - more re-recordings (~42 ms each) when step shapes vary.\n"
         "Limits: at least 4.\n"
         "Output: the same.",
     .docs = "The most qwen35 step graphs kept (default `32`, at least 4); the least recently replayed is dropped at the cap."},
    {.key = "XEN_GRAPH_ROOM_MIB", .label = "Decode step graphs: VRAM room", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .unit = "MiB", .delivery = Delivery::environment, .needs = {Capability::dense_step},
     .hidden = true,
     .brief = "Decode step graphs (XEN_STEP_GRAPHS 1): below this much free VRAM on the tighter card, each new step graph first drops 4 old ones. A "
         "recording that fails drops all of them and runs that step without a graph.\n"
         "\n"
         "`empty`  128 MiB (the default)\n"
         "\n"
         "Higher: + VRAM headroom for everything else. Takes: - fewer step graphs kept on tight cards.\n"
         "Output: the same.",
     .docs = "qwen35 step graphs: below this much free VRAM on the tighter card (default `128`), each new step graph first drops 4 old ones. A "
        "recording that fails drops all of them and runs that step without a graph."},
    {.key = "XEN_REQ_LOG", .label = "Request log", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic: one `REQ_DONE` log line per finished request with its slot, prompt and cached tokens, tokens generated, time to first "
         "token, decode time and speed, verifier steps and tokens per step, the average number of streams beside it, and why it finished.\n"
         "\n"
         "Takes: nothing measurable (one line per request)."},
    {.key = "XEN_TOOL_PARSE_LOG", .label = "Tool call parse log", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic for tool calls: one `TOOL_PARSE_MISS` log line per finished reply of a request with tools that returned no call although its "
         "text looks like one, and one `TOOL_PARSE_RECOVERED` line when a call was read from a malformed form. Each line names the reason and "
         "carries the last 600 bytes of the generated text.\n"
         "\n"
         "Takes: nothing measurable. The log holds part of the replies.",
     .docs = "Diagnostic for tool calls: one `TOOL_PARSE_MISS` log line per finished reply of a request with tools that returned no call although its "
        "text looks like one (`<tool_call>`, `<function=` or `<parameter=` in it, call markup the parser saw, or an answer that ends on `:` at a "
        "stop), and one `TOOL_PARSE_RECOVERED` line when a call was read from a malformed form. Each line names the reason and carries the last "
        "600 bytes of the generated text.<br><br>Takes: nothing measurable. The log holds part of the replies."},
    {.key = "XEN_PC_LCP_LOG", .label = "Prefix cache placement log", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic for the prefix cache: one log line per request placement with every slot's common prefix with the prompt and its snapshots. "
         "Tells an evicted snapshot from a prompt that differs earlier.\n"
         "\n"
         "Takes: nothing measurable (one line per request).",
     .docs = "Diagnostic: one log line per request placement with every slot's common prefix with the prompt and its snapshots (a mark is `m`, one "
        "the trained page selection cannot continue selecting is `u`). Tells an evicted snapshot from a prompt that differs earlier."},
    {.key = "XEN_DEPTH_TRACE", .label = "Adaptive depth log", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Diagnostic for the adaptive draft depth (XEN_ADAPTIVE_DEPTH): a log line each time it changes the depth or the drafter layers used at a "
         "stream count, with the tokens per millisecond before and after. On DeepSeek-4.1 PP2 x TP4 also the mean stage times of the "
         "decode pipeline, a line every 64 cycles.\n"
         "\n"
         "Takes: nothing measurable."},
    {.key = "XEN_QSA_TRIAL_ROUTE_LOG", .label = "Trained selection route log", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::trained_select},
     .hidden = true,
     .brief = "Trained page selection diagnostic: one log line per stream per verifier step with the route its attention took and why: `covered` or "
         "`covered-tree` (selected), `short` (under the threshold), `incomplete` (history missing, e.g. resumed from the cache), `tree` (tree "
         "steps without XEN_TRAINED_QSA_TREE), `mixed`.\n"
         "\n"
         "Takes: - decode speed (very verbose). Never use it to measure speed."},
    {.key = "XEN_QSA_PACK_CHECK", .label = "Gather pack check", .group = Group::diagnostics, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "steps", .delivery = Delivery::environment, .needs = {Capability::trained_select}, .hidden = true,
     .brief = "Trained page selection diagnostic: for the first N steps on card 0, reads back the packed attention entries and checks them against a "
         "host reference; the log reports mismatches.\n"
         "\n"
         "`0`  off (the default)\n"
         "\n"
         "Takes: - decode speed during the checked steps (waits on the card)."},
    {.key = "XEN_QSA_SCORE_CHECK", .label = "XMX score check", .group = Group::diagnostics, .kind = Kind::integer, .bounds = {.lo = 0, .empty_ok = true},
     .unit = "steps", .delivery = Delivery::environment, .needs = {Capability::trained_select}, .hidden = true,
     .brief = "Trained page selection diagnostic: for the first N XMX scoring passes on card 0, also computes the scores with the vector scorer and "
         "logs how far the two differ.\n"
         "\n"
         "`0`  off (the default)\n"
         "\n"
         "Needs: XEN_QSA_XMX_SCORE 1 and XEN_TRAINED_QSA_POOL_FP16 1.\n"
         "Takes: - decode speed during the checked steps."},
    {.key = "XEN_PF_DENSE_ONEDNN_LOG", .label = "oneDNN dense prompt GEMM log", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::moe_numerics},
     .hidden = true,
     .brief = "qwen38 diagnostic for the oneDNN prompt GEMMs of the dense trunk (XEN_PREFILL_GEMM onednn): one line per new matrix shape saying "
         "whether oneDNN or the engine's own kernel runs it (oneDNN is kept only where it gives the engine's bits)."},
    {.key = "XEN_PF_DENSE_ONEDNN_SLOTS", .label = "oneDNN dense repack slots", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 64, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::moe_numerics},
     .hidden = true,
     .brief = "qwen38, oneDNN prompt GEMMs of the dense trunk: how many repacked weight matrices stay cached on each card.\n"
         "\n"
         "`empty`  4 (the default)\n"
         "\n"
         "More: + fewer repacks during long prompts; - VRAM (one largest int8 matrix per slot)."},
    {.key = "XEN_PF_ONEDNN_SLOTS", .label = "oneDNN int4 repack slots", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 512, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "The int4 prompt GEMMs on oneDNN (XEN_PREFILL_GEMM onednn): how many repacked int4 weight matrices stay cached on each card.\n"
         "\n"
         "`empty`  2 (the default)\n"
         "\n"
         "More: + fewer repacks per prompt call; - VRAM (one repacked matrix per slot)."},
    {.key = "XEN_PF_ONEDNN", .label = "oneDNN int4 prefill from columns", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Probe switch: the int4 prefill GEMMs of at least this many output columns run on oneDNN (0 = off). The server sets the route itself "
         "(`XEN_PREFILL_GEMM`); a value here is only its initial state."},
    {.key = "XEN_PF_ONEDNN_MIN_M", .label = "oneDNN int4 prefill from rows", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Probe switch: the rows per call below which the int4 prefill GEMMs keep the engine's body (default `1024`). The server sets it itself "
         "(`XEN_PREFILL_GEMM_ROWS`); a value here is only its initial state."},
    {.key = "XEN_PF_DENSE_ONEDNN", .label = "oneDNN dense prefill from rows", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::moe_numerics}, .hidden = true,
     .brief = "Probe switch: the rows per call from which the int8 dense prefill GEMMs try oneDNN (0 = off). Servers set the route themselves; a value "
         "here is only its initial state."},
    {.key = "XEN_LAUNCH_FORMS", .label = "Forced launch forms", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "Measurement switch: forces a launch rule's form on every card instead of the form the rule picks from the cards (their Xe cores; "
         "for `pair-rows`, whether the two cards differ), as `rule=form` entries separated by commas. The load log's `profile:` line names what is "
         "forced.\n"
         "\n"
         "`empty`  every rule decides (the default)\n"
         "`gdn-scan-stage=slm80`  the prompt GDN scan stages 80 KB of shared memory, one work-group an Xe core\n"
         "`gdn-scan-stage=slm64`  64 KB, two work-groups an Xe core\n"
         "`qsa-score=group`  qwen38's prompt QSA score: a work-group per 4-row group\n"
         "`qsa-score=quad`  a work-group per four 4-row groups from one load of each key block\n"
         "`gdn-core16=wide`  one sequence's 9-16-row verify step on the 16-row GDN core, one work-group an Xe core\n"
         "`gdn-core16=rows8x2`  the same step as two calls of the 8-row GDN core, two work-groups an Xe core\n"
         "`gdn-tree8-save=slm`  an 8-row draft tree's only saved GDN state in shared memory, one work-group an Xe core\n"
         "`gdn-tree8-save=tree-s`  that state in device memory like the others, two work-groups an Xe core\n"
         "`pair-rows=even`  qwen38 on two cards: each card owns half of a prompt call's rows, as cards that are alike do\n"
         "`pair-rows=by-card`  each card owns the share of its compute weight (Xe cores x clock), the pick for two unlike cards\n"
         "\n"
         "Output: identical (every form gives the same bits)."},
    {.key = "XEN_W8_STREAM", .label = "8-bit expert reads past L2", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .needs = {Capability::moe_numerics}, .hidden = true,
     .brief = "How a decode step reads the 8-bit experts (FP8 or int8) that at most 8 of its rows use.\n"
         "\n"
         "`0`  through the L2 cache, 8 rows per call\n"
         "`1`  past the L2 cache with a prefetch, on the rows in use\n"
         "\n"
         "Output: identical."},
    {.key = "XEN_MOE_COMBINE_CI", .label = "MoE prompt combine chunks", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 8, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::moe_numerics}, .hidden = true,
     .brief = "The one-card MoE prompt combine: 64-column chunks per work item (1, 2, 4 or 8).\n"
         "\n"
         "`empty`  the kernel's choice for the hidden size (the default)\n"
         "\n"
         "Output: identical."},
    // GLM-5.3-Flash / DeepSeek-V4.1-Flash (IQ experts)
    {.key = "XEN_STEP_WAIT_MS", .label = "GPU wait bound in a step", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 10000, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "Every model: the bound of each GPU-side wait in a decode, verify or draft step, in ms (1 to 10000), counted in ticks at 1.2 GHz. A wait "
         "that runs into its bound stops the model.\n"
         "\n"
         "`empty`  qwen38, qwen35, flint and llama wait 1000 ms at 2.8 GHz; glm53 and deepseek41 wait 500 ms at 1.2 GHz (deepseek41 TP8 waits 5000 ms)\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_PROMPT_WAIT_MS", .label = "GPU wait bound in a prompt call", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 10000, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "Every model: the bound of each GPU-side wait in a prompt call, in ms (1 to 10000), counted in ticks at 1.2 GHz. The partner card can lag "
         "by a layer of a long call.\n"
         "\n"
         "`empty`  qwen38, qwen35, flint and llama wait 4000 ms at 2.8 GHz; glm53 and deepseek41 wait 500 ms at 1.2 GHz\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_STORE_COPY_WAIT_MS", .label = "IQ expert store copy wait", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 600000, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: how long the IQ expert store waits for one copy to a card before it stops with an error, in ms. "
         "Empty: 10000. At most 600000."},
    {.key = "XEN_PROFILE_STEP", .label = "Decode step profile (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash diagnostic: the GPU time of each part of the generation step, per card. One generation step in 32 (or in the number given, 2 "
         "or more) runs as single kernel launches with a barrier after each part, not as a recorded graph. For each 16 such steps the log gets one "
         "line per card (KDA and MLA attention, experts on the GPU, experts on the CPU, the wait for the CPU results, the sums between the cards) and "
         "one for the host (the slowest card, the expert exchange, and with `XEN_MTP_PROFILE=1` the draft pass and the KDA recovery). Empty or 0: "
         "off.\n"
         "\n"
         "Takes: - decode speed: a profiled step is slower than the others, and every queue collects timestamps. Never use it to measure speed.\n"
         "\n"
         "DeepSeek-V4.1-Flash on PP2 x TP4: every step graph also records GPU cycle stamps between its launches, and the log gets one line per stage "
         "for each N steps of a row count (1: 64) with the mean ms of each part."},
    {.key = "XEN_MTP_PROFILE", .label = "MTP draft profile (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash diagnostic with XEN_PROFILE_STEP: the step profile's host line also times the draft pass and the KDA recovery. On only with "
         "the value `1`."},
    {.key = "XEN_MLA_INT8", .label = "INT8 latent cache (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: how the attention cache stores the 512 latent values of each token. Empty or 1: 8-bit codes with one scale per token. 0: "
         "bf16 values, to compare its output and speed.\n"
         "\n"
         "Gives (empty or 1): + VRAM: 510 bytes less per token for each attention layer on each card, so more experts fit in VRAM.\n"
         "Output: not the bits of 0. Each latent value has a rounding error of at most half a code step (1/254 of the token's largest value)."},
    {.key = "XEN_HEAD_FUSE", .label = "Fused head norm (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: the decode step's last mHC post and the head's mean and norm run as one launch, with the same bits. On by default; `0` "
         "gives the two launches."},
    {.key = "XEN_MHC_CACHE", .label = "mHC norm in registers", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the mHC block-input norm keeps the values of its first pass in registers for its second pass, so "
         "it reads the four streams once. The same operations in the same order. On by default; `0` reads them again (hidden size 4096 only)."},
    {.key = "XEN_KDA_SEG_GRID", .label = "KDA decode grid per segment (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash: a KDA decode call of several segments launches one work-group per segment and head, not one per head. Every row keeps "
         "its bits. On by default; `0`: one work-group per head, the segments one after the other."},
    {.key = "XEN_KDA_INLINE_SAVE", .label = "KDA snapshot in the step (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the MTP drafter: the step's KDA cores write the state snapshot for a draft's rollback, so the separate copies do "
         "not run. The states hold the same bits. On by default; `0`: the copies to the snapshot and back."},
    {.key = "XEN_XCHG_ASYNC_TICK", .label = "Exchange counters without a wait (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the live expert exchange: the copy of the read counters at a step boundary runs without a wait, into one of two "
         "pinned buffers. On by default; `0`: the copy with a wait."},
    {.key = "XEN_COLD_BATCH_PREFETCH", .label = "Cold expert read-ahead (DeepSeek-V4.1)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash: the CPU pool hands each request's cold experts to the expert store, which asks the kernel to read the ones not in "
         "the page cache (POSIX_FADV_WILLNEED, at most XEN_COLD_PREFETCH_MAX of a list). On by default; `0` turns it off, for A/B runs. With the "
         "direct cache it does nothing."},
    {.key = "XEN_DS_CPU_TIMEOUT_MS", .label = "CPU pool wait bound (DeepSeek-V4.1)", .group = Group::diagnostics, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .unit = "ms", .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash debug switch: the CPU pool's wait bound in ms, in place of --moe-cpu-timeout-ms (a cold page cache makes the first "
         "runs read the drive). Unset: --moe-cpu-timeout-ms. A value below 1, or an empty value, gives 1 ms."},
    {.key = "XEN_SPLIT_FLUSH", .label = "Split copy readback", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .hidden = true,
     .brief = "If a split wire uses host mailbox flags, read back each peer copy before sending its flag. On by default; `0` skips the readback."},
    {.key = "XEN_IQ_PREQ", .label = "IQ activations quantised once", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the IQ expert kernels read one pre-quantised copy of the activations per step. On by default; "
         "`0` makes each work-item quantise its own activations (the tests check that both give the same bits)."},
    {.key = "XEN_IQ_ROW2", .label = "IQ two-row pass", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: an IQ decode pass with two live rows left runs the 2-row pass. On by default; `0`: the 4-row pass "
         "against copies of the second row, with the same bits."},
    {.key = "XEN_IQ_GRID6", .label = "IQ grid over the hot list", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the IQ decode kernels' work-group rows run over the route's hot list on a capped grid. On by "
         "default; `0`: one work-group row per route slot, with the same bits."},
    {.key = "XEN_IQ_HPQ", .label = "IQ down input quantised in gate/up", .group = Group::diagnostics, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash and DeepSeek-V4.1-Flash: the IQ gate/up kernel's epilogue writes the quantised input of the down kernel, so that launch "
         "does not run (where the layout allows it). Off by default (GLM B4 with the MTP drafter on four cards ran faster with the separate launch: "
         "+6 % output at draft depth 1, +18 % at depth 2); `1`: on, with the same bits."},
    {.key = "XEN_IQ_GU", .label = "IQ gate/up launch form", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "L,S,R,NB,G", .delivery = Delivery::environment, .hidden = true,
     .brief = "Test switch (GLM-5.3-Flash and DeepSeek-V4.1-Flash): the launch form of the IQ gate/up kernel as five numbers, "
         "`lookup,signs,rows,nb,groups` (IqConfig). Empty: the form the engine picks for the expert type."},
    {.key = "XEN_IQ_DN", .label = "IQ down launch form", .group = Group::diagnostics, .kind = Kind::text, .bounds = {.empty_ok = true},
     .value_hint = "L,S,R,NB,G", .delivery = Delivery::environment, .hidden = true,
     .brief = "Test switch (GLM-5.3-Flash and DeepSeek-V4.1-Flash): the launch form of the IQ down kernel as five numbers, "
         "`lookup,signs,rows,nb,groups` (IqConfig). Empty: the form the engine picks for the expert type."},
    {.key = "XEN_IQ_ROWS", .label = "IQ prompt rows kernel", .group = Group::diagnostics, .kind = Kind::choice,
     .bounds = {.choices = kIqRowsChoices, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Test switch (GLM-5.3-Flash and DeepSeek-V4.1-Flash): the kernel of the IQ prompt rows.\n"
         "\n"
         "`empty`  DPAS (the default)\n"
         "`dp4a`  the decode kernels' int8 form, for the tests; it has no kernel for the DeepSeek down layout"},
    {.key = "XEN_IQ_DN_PACK", .label = "Down rows per card in the slab (GLM-5.3)", .group = Group::diagnostics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the full slab of cold experts (XEN_DIRECT_FULL): each expert's down rows are stored per card, so a card's CPU pool "
         "reads its rows next to each other. The same bytes. On by default; `0` keeps the GGUF order."},
};

}  // namespace

std::span<const Setting> diagnostics() { return kEntries; }

}  // namespace xenithium::settings::entries
