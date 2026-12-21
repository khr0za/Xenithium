// Xenithium · the catalog's "Speculative decoding" settings: the drafters and how they draft.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr std::string_view kMtpWords[] = {"self", "dspark", "dspark-bf16", "dspark-exhaustive"};  // dspark*: inkling2's pack drafter
constexpr Choice kMtpNames[] = {{"", "off"}, {"self", "the model's own MTP layer"}};
constexpr Choice kDrafterModelNames[] = {{"", "MTP layer"}};
constexpr Choice kDrafterFeatureChoices[] = {{"stream-mean"}, {"attention-input"}};
constexpr Choice kDrafterMtpFromChoices[] = {{"0", "DFlash alone"}, {"5"}, {"9"}, {"13"}};
constexpr Choice kDrafterDeferChoices[] = {{"0", "off"}, {"32"}, {"64"}, {"128"}};
constexpr Choice kDrafterCutChoices[] = {{"0", "off"}, {"0.01"}, {"0.02"}, {"0.05"}};
constexpr Choice kDrafterTreeChoices[] = {{"0", "off"}, {"3"}, {"5"}, {"7"}, {"8"}};
constexpr Choice kDrafterTreeSeqsChoices[] = {{"1"}, {"2"}, {"4"}};
constexpr Choice kDrafterTreeNoiseChoices[] = {{"auto"}, {"on"}, {"off"}};
constexpr Choice kStepRowsChoices[] = {{"0", "the model's (qwen35 32; qwen38 16, 64 on four cards)"}, {"32", "32 (8 for llama / flint)"},
    {"16", "16 (8 for llama / flint)"}, {"8", "8 (slots <= 8)"}, {"64", "64 (qwen38: four cards, or two with 8-bit experts)"}, {"128", "128 (qwen38, four cards, many agents)"}};
constexpr Choice kSegRowsChoices[] = {{"16", "16 (16-block drafter; the default)"}, {"8", "8 (8-block drafter)"}};
constexpr Choice kDraftDepthsChoices[] = {{"", "built-in table (7,7,4,3,1,1,1,1)"}, {"15,7,4,3"}, {"15,7"}, {"7,3"}};
constexpr Choice kDrafterWideChoices[] = {{"0", "off"}, {"5"}, {"7"}};
constexpr Choice kDrafterTreeWideChoices[] = {{"11"}, {"15"}};
constexpr Choice kDraftVocabChoices[] = {{"0", "full head"}, {"32768"}, {"65536"}, {"98304"}};
constexpr Choice kDraftHeadChoices[] = {{"auto", "auto (as the lm_head)"}, {"int8", "int8 rows"}, {"int4", "int4 rows (lm_head.qweight)"}};
constexpr Choice kLookupChoices[] = {{"4", "4-token match (default)"}, {"0", "off"}, {"3", "3-token match"}, {"6", "6-token match"}};
constexpr Choice kMtpDepthChoices[] = {{"3", "MTP-3 (default)"}, {"2", "MTP-2"}, {"1", "MTP-1"}, {"4", "MTP-4 (Qwen3.8-27B)"},
    {"5", "MTP-5 (Qwen3.8-27B)"}, {"6", "MTP-6 (Qwen3.8-27B)"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_MTP", .flag = "--mtp", .label = "MTP drafter", .group = Group::speculative, .kind = Kind::path,
     .bounds = {.words = kMtpWords, .empty_ok = true}, .names = kMtpNames, .bind = bind<&serve::Options::mtp>(), .value_hint = "DIR|self",
     .needs = {Capability::arch_listed}, .moves_memory = true, .path = PathRole::mtp,
     .brief = "qwen38: the MTP drafter checkpoint for speculative decoding. It guesses several tokens and the model checks them in one step.\n"
         "\n"
         "`empty`  off\n"
         "`self`  the MTP layer in the model's own checkpoint (Qwen4-35B-A3B ships one); glm53: its block-45 sidecar in the model folder's `mtp`\n"
         "`dspark`  inkling2: the pack's DSpark drafter (also `dspark-bf16`, `dspark-exhaustive`)\n"
         "\n"
         "Gives: + decode speed at 1-2 streams.\n"
         "Takes: - decode speed from about 4 streams (the checks crowd the step), - VRAM: about 0.7 GiB per card, taken from the hot experts.\n"
         "Output: the same.\n"
         "Tip: best for 1-2 streams."},
    {.key = "XEN_DRAFTER", .flag = "--drafter", .label = "Checkpoint drafter", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::drafter>(), .value_hint = "0|1", .needs = {Capability::drafter_switch}, .moves_memory = true,
     .brief = "Speculative decoding: a drafter guesses the next tokens and the model checks them in one step.\n"
         "\n"
         "`on`  the checkpoint's own MTP layer (qwen35), or the drafter named in `XEN_DRAFTER_MODEL`\n"
         "`off`  one token per step\n"
         "\n"
         "Gives: + decode speed, most with few streams and long contexts.\n"
         "Takes: - VRAM for the drafter.\n"
         "KV context (qwen35): the MTP layer keeps its own KV for every token, so the pool holds fewer tokens.\n"
         "Output: the same.\n"
         "Note: flint has no MTP layer and needs `XEN_DRAFTER_MODEL`."},
    {.key = "XEN_DRAFTER_MODEL", .flag = "--drafter-model", .label = "DFlash drafter", .group = Group::speculative, .kind = Kind::path,
     .bounds = {.empty_ok = true}, .names = kDrafterModelNames, .bind = bind<&serve::Options::drafter_model>(), .value_hint = "DIR",
     .needs = {Capability::block_drafter}, .moves_memory = true, .path = PathRole::block_drafter,
     .brief = "A separate block drafter (DFlash 2 or DSpine). On qwen35 it runs alone, or beside the MTP layer (`XEN_DRAFTER_MTP_FROM` above 0). It guesses up to 7 tokens per step, DSpine b16 up to 15.\n"
         "\n"
         "`empty`  the MTP drafter\n"
         "\n"
         "- qwen35 with DFlash 2 (`qwen38-27b-dflash2`): faster than the MTP layer on every kind of text, most on maths.\n"
         "- qwen35 with DSpine (`qwen38-27b-dspine-b16`, 16-token blocks): with `XEN_SEG_ROWS` 16 one stream drafts the whole block. The shipped "
         "27B settings use it. It reads the target's output head: a bf16 head, or an int4-only GPTQ head (`swift15-27b-int4-baked`), dequantised "
         "a chunk at a time at load.\n"
         "- flint (`flint-dflash2`, its only drafter): a clear gain at 1-2 streams, none from about 4.\n"
         "- qwen38 (`qwen38-flash-next-dflash2`, replaces `XEN_MTP`): ahead on reasoning-heavy requests, behind MTP on plain chat.\n"
         "\n"
         "Gives: + decode speed (more tokens accepted per step than the MTP drafter).\n"
         "Takes: - VRAM per card, for the drafter and for its context in every slot: the 27B at 16 slots about 2.0 GiB with DFlash 2 and 3.6 GiB "
         "with DSpine; flint about 1 GiB; qwen38 about 0.5 GiB.\n"
         "KV context (qwen35 / flint): the drafter's VRAM comes out of the auto KV pool.\n"
         "Output: the same.",
     .docs = "A separate block drafter (DFlash 2 or DSpine). On qwen35 it runs alone, or beside the MTP layer (`XEN_DRAFTER_MTP_FROM` above 0). It guesses up to 7 tokens per step, DSpine b16 up to "
        "15.<br><br>`empty`  the MTP drafter<br><br>&bull; qwen35 with DFlash 2 (`qwen38-27b-dflash2`): faster than the MTP layer on every kind "
        "of text, most on maths.<br>&bull; A DFlash 2 drafter with GPTQ int4 Linears (sym, group 128, no act order) loads as it is: its int4 "
        "matrices stay int4, the others are dequantised at load.<br>&bull; qwen35 with DSpine (`qwen38-27b-dspine-b16`, 16-token blocks): with "
        "`XEN_SEG_ROWS` 16 one stream drafts the whole block. The shipped 27B settings use it. It reads the target's output head: a bf16 head, "
        "or an int4-only GPTQ head (`swift15-27b-int4-baked`), dequantised a chunk at a time at load.<br>&bull; flint (`flint-dflash2`, its only "
        "drafter): a clear gain at 1-2 streams, none from about 4.<br>&bull; qwen38 (`qwen38-flash-next-dflash2`, replaces `XEN_MTP`): ahead on "
        "reasoning-heavy requests, behind MTP on plain chat.<br><br>Gives: + decode speed (more tokens accepted per step than the MTP "
        "drafter).<br>Takes: - VRAM per card, for the drafter and for its context in every slot: the 27B at 16 slots about 2.0 GiB with DFlash 2 "
        "and 3.6 GiB with DSpine; flint about 1 GiB; qwen38 about 0.5 GiB.<br>KV context (qwen35 / flint): the drafter's VRAM comes out of the "
        "auto KV pool.<br>Output: the same."},
    {.key = "XEN_DRAFTER_FEATURE", .flag = "--drafter-feature", .label = "DFlash drafter's target feature", .group = Group::speculative,
     .kind = Kind::choice, .bounds = {.choices = kDrafterFeatureChoices}, .bind = bind<&serve::Options::drafter_feature>(),
     .value_hint = "stream-mean|attention-input", .needs = {Capability::arch_listed}, .unsupported = Unsupported::refused,
     .brief = "qwen38 with the DFlash drafter (`XEN_DRAFTER_MODEL`): what the drafter reads from the model at its capture layers.\n"
         "\n"
         "`stream-mean`  the mean of the hyper-connection streams\n"
         "`attention-input`  the attention's input there (the streams as the layer's own mixer combines them)\n"
         "\n"
         "Gives (attention-input): + decode speed with a drafter trained on that input (more tokens accepted per step, most on agent and tool "
         "prompts).\n"
         "Takes: nothing; a drafter trained on the other input accepts fewer tokens.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_MTP_FROM", .flag = "--drafter-mtp-from", .label = "MTP for sequences from", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 64, .choices = kDrafterMtpFromChoices}, .bind = bind<&serve::Options::drafter_mtp_from>(), .unit = "sequences",
     .value_hint = "N", .needs = {Capability::two_drafters}, .moves_memory = true,
     .brief = "With a block drafter: also load the checkpoint's MTP layer, and let it draft once this many streams decode at once. Below that, the "
         "block drafter drafts.\n"
         "\n"
         "`0`  the block drafter only; the MTP layer is not loaded\n"
         "`5`  the MTP layer drafts from 5 streams\n"
         "`9`  the default. With DSpine: DSpine through 8 streams, the MTP layer at 9-16\n"
         "\n"
         "Gives: + decode speed at the stream counts where one MTP pass is cheaper than a block-drafter pass (many streams, wide steps).\n"
         "Takes: - VRAM: the MTP layer takes about 0.5 GiB per card. - a little decode speed on the block drafter's steps, where the MTP layer "
         "still writes its KV.\n"
         "KV context: the MTP layer also keeps its own KV for every token, so the pool holds fewer tokens.\n"
         "Output: the same.\n"
         "Tip: with 8 slots, `0` behaves like `9` without loading the MTP layer.\n"
         "\n"
         "qwen38: both drafters load when `XEN_MTP` and `XEN_DRAFTER_MODEL` are both set and this is above `0`. It pays with more than 16 slots "
         "and `XEN_STEP_ROWS` 64 (for example `13`); with 16 slots DFlash alone is as fast."},
    {.key = "XEN_DRAFTER_DEFER", .flag = "--drafter-defer", .label = "Drafter deferred rows", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 8, .hi = 512, .choices = kDrafterDeferChoices, .zero_is_off = true}, .bind = bind<&serve::Options::drafter_defer>(),
     .unit = "rows/slot", .value_hint = "N", .needs = {Capability::block_drafter},
     .brief = "With a block drafter: on steps where the drafter does not guess (a busy server), its catch-up work is batched per slot instead of done "
         "every step.\n"
         "\n"
         "`0`  catch up every step\n"
         "\n"
         "Gives: + decode speed with many streams (shorter steps).\n"
         "Takes: - nothing.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_CUT", .flag = "--drafter-cut", .label = "DFlash draft cut", .group = Group::speculative, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kDrafterCutChoices, .hi_open = true}, .bind = bind<&serve::Options::drafter_cut>(), .value_hint = "P",
     .needs = {Capability::block_drafter},
     .brief = "With a block drafter, one stream: stop checking guesses once their confidence falls below this, so steps carry fewer rows.\n"
         "\n"
         "`0`  check every guess\n"
         "\n"
         "Gives: + decode speed at one stream.\n"
         "Takes: - nothing.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_TREE", .flag = "--drafter-tree", .label = "DFlash draft tree", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 8, .choices = kDrafterTreeChoices}, .bind = bind<&serve::Options::drafter_tree>(), .unit = "nodes", .value_hint = "N",
     .needs = {Capability::draft_trees},
     .brief = "With a block drafter: guess a small tree of alternatives (up to this many guesses) instead of one line, and keep the longest branch the "
         "model agrees with. Greedy and sampled requests.\n"
         "\n"
         "`0`  one line of guesses (a chain)\n"
         "\n"
         "Gives: + decode speed at few streams (more tokens accepted per step).\n"
         "Takes: - nothing: it runs only at the stream counts of `XEN_DRAFTER_TREE_SEQS`; more streams keep chains.\n"
         "Qwen3.8-27B: any KV cache (int8, bf16 or int8-v4). With `XEN_ATTN_SELECT`, a conversation past the page count drafts chains, and so do "
         "the ones generating beside it.\n"
         "Flash-Next: any KV cache and context, from 2 streams (one stream keeps the line with `XEN_DRAFTER_CUT`, which is as fast there). Chains "
         "when the MTP layer drafts beside DFlash (`XEN_DRAFTER_MTP_FROM`).\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_TREE_SEQS", .flag = "--drafter-tree-seqs", .label = "Draft trees up to", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 8, .choices = kDrafterTreeSeqsChoices}, .bind = bind<&serve::Options::drafter_tree_seqs>(), .unit = "streams",
     .value_hint = "N", .needs = {Capability::draft_trees},
     .brief = "Use the draft trees (`XEN_DRAFTER_TREE`) while up to this many streams decode at once, each stream with its own tree.\n"
         "\n"
         "`1`  trees at one stream only\n"
         "\n"
         "Gives: + decode speed at 2 streams on code and chat.\n"
         "Takes: - nothing at higher stream counts: they keep chains.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_TREE_NOISE", .flag = "--drafter-tree-noise", .label = "Draws in the draft tree", .group = Group::speculative,
     .kind = Kind::choice, .bounds = {.choices = kDrafterTreeNoiseChoices}, .bind = bind<&serve::Options::drafter_tree_noise>(),
     .value_hint = "auto|on|off", .needs = {Capability::segment_rows},
     .brief = "DSpine draft trees (`XEN_DRAFTER_TREE`), sampled requests: rank each candidate of the tree with the request's own random draw at that "
         "position (its score / temperature + the sampler's noise, as the drafted lines do) instead of the tree temperature. Greedy requests are "
         "unchanged.\n"
         "\n"
         "`auto`  the default: requests sampled at temperature 0.9 or higher\n"
         "`on`  every sampled request\n"
         "`off`  the tree temperature's scores only\n"
         "\n"
         "Gives: + tokens per step at 1-2 streams: +1.3 % at temperature 0.9, +3 % at 1.0 (the checkpoint's default; +5 % on maths and code).\n"
         "Takes (`on`): - tokens per step below 0.9: -0.2 % at 0.8, -1.5 % at 0.7 (chat -3 to -5 %).\n"
         "Output: the same distribution (the sampler's draw decides every token). A seeded reply can differ from a run with `off`: other verify "
         "rows can flip a near-tie.\n"
         "Note: DSpine drafters only. A DFlash 2 drafter ignores `auto` and refuses `on`.",
     .docs = "DSpine draft trees (`XEN_DRAFTER_TREE`), sampled requests: rank each candidate of the tree with the request's own random draw at that "
        "position (its score / temperature + the sampler's noise, as the drafted lines do) instead of the tree temperature, so the tree spends "
        "its guesses on the tokens that request is likely to draw. Greedy requests are unchanged.<br><br>`auto`  the default: requests sampled "
        "at temperature 0.9 or higher<br>`on`  every sampled request<br>`off`  the tree temperature's scores only<br><br>Gives: + tokens per "
        "step at 1-2 streams: +1.3 % at temperature 0.9, +3 % at 1.0 (the checkpoint's default; +5 % on maths and code).<br>Takes (`on`): - "
        "tokens per step below 0.9: -0.2 % at 0.8, -1.5 % at 0.7 (chat -3 to -5 %).<br>Output: the same distribution (the sampler's draw decides "
        "every token). A seeded reply can differ from a run with `off`: other verify rows can flip a near-tie.<br>Note: DSpine drafters only. A "
        "DFlash 2 drafter ignores `auto` and refuses `on`."},
    {.key = "XEN_STEP_ROWS", .flag = "--step-rows", .label = "Step rows (all sequences)", .group = Group::speculative, .kind = Kind::choice,
     .bounds = {.choices = kStepRowsChoices}, .bind = bind<&serve::Options::step_rows>(), .value_hint = "0|8|16|32|64|128",
     .default_note = "the model's (qwen35 `32`; qwen38 `16`, on four cards `64`)",
     .brief = "The most rows one decode step runs over all streams. A row is one token being checked.\n"
         "\n"
         "`0`  the default: the model's. 32 on qwen35. qwen38: 64 on four cards, 16 on one or two\n"
         "`128`  qwen38 on four cards only: 48 and more streams guess in one 128-row step\n"
         "`64`  qwen38 on four cards: 9 and more streams guess deeper in one 64-row step. On two cards: FP8 / int8 experts only\n"
         "`32`  6-16 streams guess deeper in one wider step\n"
         "`16`  narrow steps\n"
         "`8`  every step on the 8-row kernels; needs `XEN_SLOTS` 8 or fewer\n"
         "\n"
         "Gives (wider): + tokens per second in all from about 6 streams. Few streams run the narrow steps either way.\n"
         "Takes (wider): - VRAM for the step's buffers (`64`: about 0.4 GiB more per card, so a slightly smaller KV pool; `128`: about 0.06 GiB "
         "per card on top).\n"
         "qwen38 on four cards: 1-5 streams run the 16-row steps, 6-8 streams the 32-row ones, 9 and more the 64-row ones.\n"
         "`128` is for many agents (`XEN_SLOTS` above 48): from 48 streams every stream gets a guess in each step, where the 64-row step has no "
         "row left for one, so each stream decodes faster. A request that arrives meanwhile waits for a longer step, so its first token comes a "
         "little later.\n"
         "Tip: `32` on four cards gives the KV pool that memory back; 9 and more streams then decode slower.\n"
         "Output: the same.\n"
         "Note: llama and flint always run 8."},
    {.key = "XEN_SEG_ROWS", .flag = "--seg-rows", .label = "Rows per sequence", .group = Group::speculative, .kind = Kind::choice,
     .bounds = {.choices = kSegRowsChoices}, .bind = bind<&serve::Options::seg_rows>(), .value_hint = "8|16", .needs = {Capability::segment_rows},
     .moves_memory = true,
     .brief = "The most rows ONE stream's check holds in a step.\n"
         "\n"
         "`8`  up to 7 guesses per stream: a drafter trained on 8-token blocks (DFlash 2)\n"
         "`16`  the default. Up to 15 guesses per stream: a drafter trained on 16-token blocks (DSpine b16)\n"
         "\n"
         "Gives (16): + decode speed at one stream with a 16-token drafter.\n"
         "Takes (16): - VRAM: 24 MiB per slot and card, so the KV pool gets smaller (0.38 GiB at 16 slots). A 1M max context may no longer fit.\n"
         "Note: llama and flint always run 8.\n"
         "Output: the same.\n"
         "Tip: 16 is what lets `XEN_DRAFT_DEPTHS` and `XEN_DRAFTER_WIDE` draft up to 15 tokens."},
    {.key = "XEN_DRAFT_DEPTHS", .flag = "--draft-depths", .label = "Drafts per sequence", .group = Group::speculative, .kind = Kind::int_list,
     .bounds = {.lo = 0, .hi = 15, .choices = kDraftDepthsChoices, .empty_ok = true, .max_items = 16}, .bind = bind<&serve::Options::draft_depths>(),
     .value_hint = "D1,D2,..", .needs = {Capability::drafter_switch},
     .brief = "Guesses per stream when 1, 2, 3, ... streams decode at once, comma-separated.\n"
         "\n"
         "`empty`  the engine's built-in table. 32-row steps: 7, 7, 4, 3, 3, 3, 3, 3, 2, 2 at 1-10 streams, then 1.\n"
         "`15,7,4,3`  one stream always checks 16 rows\n"
         "\n"
         "Gives (deeper): + tokens per step when the guesses land.\n"
         "Takes (deeper): - time per step, wasted when they miss.\n"
         "Limits: up to 7 guesses with `XEN_SEG_ROWS` 8, 15 with 16. Streams x (guesses + 1) must fit `XEN_STEP_ROWS`. The Qwen3.8-27B's MTP "
         "drafter alone (no `XEN_DRAFTER_MODEL`) guesses at most 6; deeper entries run at 6.\n"
         "Note: the adaptive depth picks at or below these. flint runs 8-row steps: `7,3,1,1`.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_WIDE", .flag = "--drafter-wide", .label = "16-row drafts after", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 15, .choices = kDrafterWideChoices}, .bind = bind<&serve::Options::drafter_wide>(), .unit = "accepted", .value_hint = "N",
     .needs = {Capability::segment_rows},
     .brief = "DSpine with `XEN_SEG_ROWS` 16, one stream: after a step that kept this many of its guesses or more, guess the whole 16-token block "
         "instead of 8 rows. Easy runs (maths) then take bigger steps.\n"
         "\n"
         "`0`  the depth table only\n"
         "\n"
         "Gives: + decode speed at one stream on predictable text (most on maths).\n"
         "Takes: - nothing on other text: the wide step runs only after a good one.\n"
         "Output: the same.\n"
         "Note: the block is a tree of `XEN_DRAFTER_TREE_WIDE` guesses, or a chain when trees are off."},
    {.key = "XEN_DRAFTER_INT4", .flag = "--drafter-int4", .label = "Drafter matrices int4", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::drafter_int4>(), .value_hint = "0|1", .needs = {Capability::arch_listed}, .moves_memory = true,
     .brief = "Keeps the block drafter's large matrices as 4-bit instead of 8-bit numbers, rounded when the server loads.\n"
         "\n"
         "`on`  4-bit\n"
         "`off`  8-bit\n"
         "\n"
         "Gives: + decode speed (a cheaper guessing pass), + VRAM: about 0.35 GiB per card more for the auto KV pool.\n"
         "Takes: - nothing noticeable: it guesses as well as with 8 bits.\n"
         "Output: the same."},
    {.key = "XEN_DRAFTER_TREE_WIDE", .flag = "--drafter-tree-wide", .label = "16-row tree nodes", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 15, .choices = kDrafterTreeWideChoices}, .bind = bind<&serve::Options::drafter_tree_wide>(), .unit = "nodes",
     .value_hint = "N", .needs = {Capability::segment_rows},
     .brief = "Guesses in the 16-row tree of `XEN_DRAFTER_WIDE`, up to 15."},
    {.key = "XEN_DRAFT_VOCAB", .flag = "--draft-vocab", .label = "Draft vocabulary", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .multiple_of = 32, .choices = kDraftVocabChoices}, .bind = bind<&serve::Options::draft_vocab>(), .unit = "ids",
     .value_hint = "K", .needs = {Capability::draft_scheduling}, .moves_memory = true,
     .brief = "The drafter only proposes the most common token ids (the first N plus the special tokens), which makes its guesses cheaper. The model "
         "still checks with its full vocabulary.\n"
         "\n"
         "`0`  the full vocabulary\n"
         "\n"
         "Gives: + decode speed (a cheaper guessing pass).\n"
         "Takes: - guesses for rare tokens (98,304 ids cover nearly all text on qwen35), - VRAM on the 27B with the MTP drafter alone: its own "
         "copy of the output rows, 0.23 GiB per card at 98,304.\n"
         "Note: qwen38 needs a multiple of 64.\n"
         "Output: the same."},
    {.key = "XEN_DRAFT_HEAD", .flag = "--draft-head", .label = "Draft head rows", .group = Group::speculative, .kind = Kind::choice,
     .bounds = {.choices = kDraftHeadChoices}, .bind = bind<&serve::Options::draft_head>(), .value_hint = "auto|int8|int4",
     .needs = {Capability::two_stage_head},
     .brief = "qwen35: format of the drafter's output rows.\n"
         "\n"
         "`auto`  like the main output layer (`XEN_LM_HEAD`)\n"
         "`int8`  8-bit rows\n"
         "`int4`  4-bit rows\n"
         "\n"
         "Gives (int4): + decode speed at one stream.\n"
         "Takes (int4): - nothing in the output: it only affects guesses.\n"
         "Output: the same."},
    {.key = "XEN_ADAPTIVE_DEPTH", .flag = "--adaptive-depth", .label = "Adaptive draft depth", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::adaptive_depth>(), .value_hint = "0|1", .needs = {Capability::block_drafter},
     .brief = "Speculative decoding picks how many tokens to guess per step from how well the recent guesses landed and how long steps take.\n"
         "\n"
         "`on`  adapt\n"
         "`off`  a fixed depth\n"
         "\n"
         "Gives: + decode speed at one stream with sampling.\n"
         "Takes: - nothing.\n"
         "Output: the same."},
    {.key = "XEN_UNEQUAL_SEGMENTS", .flag = "--unequal-segments", .label = "Draft depth per stream", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::unequal_segments>(), .value_hint = "0|1", .needs = {Capability::draft_scheduling},
     .brief = "Several streams: each stream gets its own number of guesses per step, instead of one count for all. The streams whose guesses land best "
         "guess; the rest run one token in the same step.\n"
         "\n"
         "`on`  a count per stream\n"
         "`off`  one count for all\n"
         "\n"
         "Gives: + tokens per second with many streams (most at 9-14 of 16 slots): free rows of a step go to the streams that guess best.\n"
         "Takes: - nothing.\n"
         "Applies: qwen38 with DFlash, and the dense 27B with its drafter.\n"
         "Output: the same."},
    {.key = "XEN_LOOKUP", .flag = "--lookup", .label = "Lookup drafting", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 2, .hi = 8, .choices = kLookupChoices, .zero_is_off = true}, .bind = bind<&serve::Options::lookup>(), .value_hint = "0|2..8",
     .needs = {Capability::draft_scheduling},
     .brief = "On steps where it has recently guessed better than the drafter, the guesses come from the request's own text (what followed the last "
         "time its latest N tokens appeared) and the drafter is skipped.\n"
         "\n"
         "`0`  off\n"
         "`4`  N = 4 tokens, the default\n"
         "\n"
         "Gives: + decode speed when the reply copies from the prompt (rewriting a file, quoting).\n"
         "Takes: - nothing on other text.\n"
         "Output: the same."},
    {.key = "XEN_LOOKUP_DEEP", .flag = "--lookup-deep", .label = "Deep lookup", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::lookup_deep>(), .value_hint = "0|1", .needs = {Capability::draft_scheduling},
     .brief = "With lookup drafting: a request that copies from its own text guesses as many tokens as the step's rows can carry for one stream, "
         "not only the drafter's depth for this many streams. A copy is right far more often than a draft, so with 2-4 streams it fills "
         "rows the drafter's depth table keeps short.\n"
         "\n"
         "`on`  the default\n"
         "`off`  lookup guesses the drafter's depth\n"
         "\n"
         "Gives: + decode speed with 2-4 streams that copy from their prompts (rewriting a file, quoting).\n"
         "Takes: - nothing on other text. With 1 stream the step's rows and the drafter's depth cap the guesses either way.\n"
         "Note: one stream that does not copy keeps the whole step on the drafter. Needs `XEN_LOOKUP` above 0.\n"
         "Output: the same."},
    {.key = "XEN_CONF_ROWS", .flag = "--conf-rows", .label = "Rows by draft confidence", .group = Group::speculative, .kind = Kind::toggle,
     .bind = bind<&serve::Options::conf_rows>(), .value_hint = "0|1", .needs = {Capability::arch_listed},
     .brief = "Several streams that each guess 3 tokens per step (13-16 of 16 slots, 7-8): each step checks all guesses only for the streams whose "
         "guesses the drafter is surest of; the rest check their first guess only.\n"
         "\n"
         "`on`  about half the streams 4 rows, the rest 2, the default\n"
         "`off`  every stream checks all its guesses\n"
         "\n"
         "Gives: + 2 % total tokens per second at 16 streams, + 3 % at 8 (four cards, sampled traffic).\n"
         "Gives: + 2.8 % decode a stream, + 1 % total with 16 agents on 32K-token documents.\n"
         "Takes: - ~0.2 GiB of graph memory per card and ~4.5 s of warm-up (the layouts' step graphs, contexts up to 64K tokens).\n"
         "Note: that memory comes from the graphs recorded ahead for the longest contexts (past ~850K tokens they record on first use).\n"
         "Applies: qwen38 with the DFlash drafter alone.\n"
         "Output: the same.",
     .docs = "Several streams that each guess 3 tokens per step (13-16 of 16 slots, 7-8): each step checks all guesses only for the streams whose "
        "guesses the drafter is surest of; the rest check their first guess only. The step picks among a few fixed layouts (about half the "
        "streams 4 rows, the rest 2), and the warm-up records their step graphs for contexts up to 64K tokens, so no step records one while "
        "serving.<br><br>`1`  on, the default<br>`0`  every stream checks all its guesses<br><br>Gives: + 2 % total tokens per second at 16 "
        "streams, + 3 % at 8 (four cards, the bench's sampled traffic): shorter steps for slightly fewer tokens per step.<br>Gives: + 2.8 % "
        "decode tokens per second a stream, + 1 % total, with 16 agents on 32K-token documents (update gap 34.7 -> 32.3 ms).<br>Takes: - ~0.2 "
        "GiB of graph memory per card (114 step graphs at 16 slots) and ~4.5 s of warm-up. The memory comes from the step graphs recorded ahead "
        "for the longest contexts: with it on, steps past ~850K tokens record their graph on first use.<br>Applies: qwen38 with the DFlash "
        "drafter alone, with `XEN_UNEQUAL_SEGMENTS` on; contexts up to 64K tokens (longer ones check all guesses).<br>Output: the same."},
    {.key = "XEN_MTP_DEPTH", .flag = "--mtp-depth", .label = "MTP depth", .group = Group::speculative, .kind = Kind::choice,
     .bounds = {.choices = kMtpDepthChoices}, .bind = bind<&serve::Options::mtp_depth>(), .value_hint = "N",
     .brief = "How many tokens the MTP drafter guesses per step for a single stream (1-3; Qwen3.8-27B: 1-6).\n"
         "\n"
         "Gives (more): + tokens per step when the guesses land.\n"
         "Takes (more): - time per step.\n"
         "Note: with adaptive depth on, this is its upper limit.\n"
         "Output: the same."},
    {.key = "XEN_ACCEPT_BATCH", .label = "Batched accept of a speculative step", .group = Group::speculative, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::dense_step},
     .brief = "qwen35 (Qwen3.8-27B): run the accept of a speculative step as one launch per card instead of one set per sequence: the trained page "
         "selection's accept (XEN_TRAINED_QSA_DELTA_DIR), a draft tree's K / V moves and the closed pages' bounds. On only with the value `1`; "
         "off by default.\n"
         "\n"
         "Gives: + decode speed with several streams: fewer launches and a shorter host gap between steps. A low single-digit gain in steps per "
         "second (2 x Arc B60, 1-4 streams); a step of more than 16 sequences or 16 rows a sequence runs as without.\n"
         "Output: the same as without (the batched accept writes the same bytes; `xenithium-test-tqsa-accept` compares them).",
     .docs = "qwen35 (Qwen3.8-27B): run the accept of a speculative step as one launch per card instead of one set per sequence: the trained page "
        "selection's accept (`XEN_TRAINED_QSA_DELTA_DIR`), a draft tree's K / V moves and the closed pages' bounds. On only with the value `1`; "
        "off by default.<br><br>Gives: + decode speed with several streams: fewer launches and a shorter host gap between steps. A low "
        "single-digit gain in steps per second (2 x Arc B60, 1-4 streams); a step of more than 16 sequences or 16 rows a sequence runs as "
        "without.<br>Output: the same as without (the batched accept writes the same bytes; `xenithium-test-tqsa-accept` compares them)."},
    {.key = "XEN_DEPTH_RESET", .label = "Reset depth on new lone request", .group = Group::speculative, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "With `XEN_ADAPTIVE_DEPTH` on at one stream, reset the adaptive draft depth to full depth when a new single request starts instead of carrying the previous request's lowered depth.\n"
         "\n"
         "`1` or empty  on (the default)\n"
         "`0`  off: keep the previous lone request's depth\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_DEPTH_HOLD", .label = "Adaptive depth hold steps", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .unit = "steps", .delivery = Delivery::environment,
     .brief = "Minimum speculative steps at one stream count between two adaptive draft depth changes. Empty: 32.\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_DEPTH_MARGIN", .label = "Adaptive depth switch margin", .group = Group::speculative, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .empty_ok = true}, .delivery = Delivery::environment,
     .brief = "Relative expected-rate improvement another draft depth must beat the current depth by before adaptive depth switches. Empty: 0.10.\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_DEPTH_EXPLORE", .label = "Adaptive depth explore cadence", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .empty_ok = true}, .unit = "steps", .delivery = Delivery::environment,
     .brief = "Speculative step cadence at which adaptive depth probes full depth so higher positions stay measured. `0` turns exploration off. Empty: 16.\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_BATCH_DEPTHS", .label = "Batch-aware draft depth caps", .group = Group::speculative, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "Optional per-batch upper caps on speculative draft depth, written as `N:D` pairs (`1:8,2:7,4:6,8:5`) or a positional comma list (`7,7,5,4`). Empty: use the model table unchanged.\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_DRAFT_CONF_CUT", .label = "Chain draft confidence cutoff", .group = Group::speculative, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .empty_ok = true, .hi_open = true}, .delivery = Delivery::environment,
     .brief = "When above `0`, trim trailing chain drafts from the first draft whose drafter probability falls below this threshold before verification. Empty or `0`: off.\n"
         "\n"
         "Output: the same."},
    {.key = "XEN_CONF_LOGIT_BINS", .label = "Logit-spaced confidence bins", .group = Group::speculative, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "With `XEN_CONF_ROWS` on, bin drafter probabilities on `logit(q)` (16 bins over [-4, 9]) instead of 10 linear bins for finer resolution above `q = 0.9`.\n"
         "\n"
         "`1` or empty  on (the default)\n"
         "`0`  off: use linear bins\n"
         "\n"
         "Output: the same."},
    // GLM-5.3-Flash / DeepSeek-V4.1-Flash (IQ experts)
    {.key = "XEN_MTP_BATCH_DEPTH", .label = "Batched MTP depth (GLM-5.3)", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 2, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the MTP drafter and 2 or more slots: how many tokens the drafter guesses for each stream while several streams "
         "generate. Empty: the engine picks 0, 1 or 2 for each stream count from its step times. 1 or 2: always that many. 0: no guesses while "
         "several streams generate, and one drafter state for all slots.\n"
         "\n"
         "Takes: - VRAM: with a value other than 0, each slot keeps its own drafter cache and KDA copy, so fewer experts fit in VRAM."},
    {.key = "XEN_MTP_GRAPH", .label = "MTP draft graphs (GLM-5.3)", .group = Group::speculative, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the MTP drafter: the launches of a draft call run as one recorded graph per card. On by default; `0`: eager "
         "launches."},
    {.key = "XEN_MTP_NORM_FUSE", .label = "MTP fused norms (GLM-5.3)", .group = Group::speculative, .kind = Kind::toggle, .bounds = {.empty_ok = true},
     .delivery = Delivery::environment, .hidden = true,
     .brief = "GLM-5.3-Flash with the MTP drafter: in a draft call, the drafting segments' last-row norms run as one launch and a block's two input "
         "norms as one grid. The same sums in the same order. On by default; `0`: the single launches."},
    {.key = "XEN_DSPARK_MARKOV_TOPK", .label = "DSpark Markov top-K prefilter (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 1024, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash DSpark drafter: prefilter Markov scoring to the top candidate tiles per card. `0` or empty: score the full local "
         "vocabulary. `1`: 1,024 tokens per card (64 tiles). Above `1`: token count rounded up to 16-token tiles, up to 1,024."},
    {.key = "XEN_DSPARK_BEAM_TREE", .label = "DSpark Markov beam tree nodes (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 16, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash DSpark drafter at one stream: expand an M=4 prefiltered Markov beam into a compact tree with native ancestor "
         "bitmasks. `0` or empty: off. `1`: 16 nodes. `2`..`16`: maximum tree nodes including the root."},
    {.key = "XEN_DSPARK_VARLEN", .label = "DSpark unpadded B=1 varlen verify (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash DSpark drafter at one stream: verify only active tokens after confidence truncation without padding back to full "
         "chain width and enable online NNLS draft cost sizing in linear mode. `0` or empty: legacy linear padding (always on in tree mode). `1`: on."},
    {.key = "XEN_MOE_SPEC_BUDGET", .label = "MoE-Spec per-layer expert budget (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 512, .empty_ok = true}, .delivery = Delivery::environment, .output = Output::numerics, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash MoE-Spec limits the number of distinct experts per layer during decode and verification with two or more rows. "
         "It keeps the experts from row 0 and uses the remaining budget for experts with the largest total router weights. "
         "It renormalizes the remaining weights in each row before GPU and CPU dispatch. Set `0` or leave empty to disable pruning."},
    {.key = "XEN_MOE_ASET_TOPP", .label = "ASET dynamic top-p tail-expert skipping (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .empty_ok = true}, .delivery = Delivery::environment, .output = Output::numerics, .hidden = true,
     .brief = "DeepSeek-V4.1-Flash ASET keeps the highest-weight experts in each row until their cumulative weight reaches this fraction of the total. "
         "It keeps at least four and renormalizes their weights before GPU and CPU dispatch. Set `0` or `1`, or leave empty, to disable ASET."},
    {.key = "XEN_MOE_HOBBIT", .label = "HOBBIT cold expert proxies (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .output = Output::numerics,
     .moves_memory = true, .hidden = true, .default_text = "0",
     .brief = "Set `1` and a positive `XEN_MOE_HOBBIT_THRESH` to use low-bit proxies in VRAM for cold DeepSeek-V4.1-Flash MXFP4 experts. "
         "After native expert placement and prompt allocation, proxies use up to 512 MiB of spare VRAM per card. "
         "If a proxy is unavailable, the CPU uses the original expert. Proxies can change the output. The default is `0` (off)."},
    {.key = "XEN_MOE_HOBBIT_THRESH", .label = "HOBBIT router weight threshold (DeepSeek-V4.1)", .group = Group::speculative, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::arch_listed}, .output = Output::numerics,
     .moves_memory = true, .hidden = true, .default_text = "0.0",
     .brief = "With `XEN_MOE_HOBBIT=1`, use a VRAM proxy only if the normalized router weight is below this threshold. "
         "The expert with the highest weight in each row always uses the original weights. The range is `0` to `1`. The default is `0` (off)."},
};

}  // namespace

std::span<const Setting> speculative() { return kEntries; }

}  // namespace xenithium::settings::entries
