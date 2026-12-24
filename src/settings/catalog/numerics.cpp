// Changed by khr0za.
// Xenithium · the catalog's "Numerics & kernels" settings: precision and kernel choices.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kPrefillMoeChoices[] = {{"auto"}, {"w4a8"}, {"w4a16"}, {"w4a16-fast"}};
constexpr Choice kW8ExpertActChoices[] = {{"bf16", "bf16 (W8A16, the same numerics as generation)"}, {"int8", "int8 (W8A8, numerics change)"}};
constexpr Choice kDenseBytesChoices[] = {{"1", "int8 per row (default)"}, {"2", "bf16 dense trunk and lm_head"}};
constexpr Choice kDenseScalesChoices[] = {{"row", "one scale per row (default)"}, {"group32", "one scale per 32 weights"}};
constexpr Choice kPrefillDenseChoices[] = {{"w8a16"}, {"w8a8"}, {"w8a8-row"}};
constexpr Choice kDecodeMoeChoices[] = {{"w4a16"}, {"w4a8"}, {"auto"}};
constexpr Choice kGdnW4Choices[] = {{"int8", "int8 rows"}, {"int4", "int4 GPTQ (gdn4-calib dir)"}, {"int4-qkvz", "int4 GPTQ in_proj, int8 out_proj"},
    {"bf16", "bf16 as in the checkpoint (NemoChonk)"}};
constexpr Choice kPleDirNames[] = {{"", "the model's folder"}};
constexpr Choice kWireChoices[] = {{"bf16"}, {"fp32"}, {"int8"}};
constexpr Choice kPrefillWireChoices[] = {{"auto"}, {"bf16"}, {"fp32"}};
constexpr Choice kYarnTiersChoices[] = {{"on"}, {"off"}};
// suggestions: any A:B of whole card weights is a value (serve/tp_split.hpp)
constexpr Choice kTpSplitChoices[] = {{"even", "even (each card half)"}, {"auto", "auto (by the two cards' kinds)"}, {"3:2", "3:2 (card 0 the wider part)"},
    {"2:3", "2:3 (card 1 the wider part)"}};
constexpr Choice kW4ItemsChoices[] = {{"512"}, {"1024"}};
constexpr Choice kAttnSelectChoices[] = {{"0", "off (dense)"}, {"512"}, {"1024"}, {"2048"}};
constexpr Choice kSelectHeadsChoices[] = {{"auto", "auto (each request measures its heads)"}, {"same", "same (the count for every head)"}};
constexpr Choice kPrefillSelectChoices[] = {{"0", "off (dense)"}, {"512"}, {"1024"}, {"2048"}};
constexpr Choice kDecodeW4Choices[] = {{"exact", "exact (bf16 activations)"}, {"a8", "a8 (int8 activations, numerics change)"}};
constexpr Choice kDecodeAttnChoices[] = {{"auto", "auto (int8-fast on int8 KV, else exact)"}, {"exact", "exact (hi + lo P)"},
    {"fast", "fast (bf16 P, numerics change)"}, {"int8", "int8 q.k (int8 KV, numerics change)"},
    {"int8-fast", "int8 q.k + bf16 P (int8 KV, numerics change)"}};
constexpr Choice kPrefillAttnChoices[] = {{"auto", "auto (int8-fast on int8 KV, fast on bf16 KV)"}, {"exact", "exact (hi + lo P)"},
    {"fast", "fast (bf16 P, numerics change)"}, {"int8", "int8 q.k (int8 KV, numerics change)"},
    {"int8-fast", "int8 q.k + bf16 P (int8 KV, numerics change)"}, {"onednn", "oneDNN f16 attention (qwen35, numerics change)"}};
constexpr Choice kPrefillW4Choices[] = {{"exact", "exact (fp32 group sums)"}, {"dequant", "dequant (bf16 w x s, numerics change)"},
    {"a8", "a8 (int8 activations, numerics change)"}};
constexpr Choice kAttnTailChoices[] = {{"2", "long calls' last wave + short calls"}, {"1", "long calls' last wave"}, {"0", "off"}};
constexpr Choice kPrefillShortChoices[] = {{"32", "calls of 1-32 rows"}, {"16", "calls of 1-16 rows"}, {"8", "calls of 1-8 rows"},
    {"4", "calls of 1-4 rows"}, {"1", "1-row calls"}, {"0", "off"}};
constexpr Choice kPrefillGemmChoices[] = {{"onednn", "oneDNN where it wins"}, {"onednn-all", "oneDNN for every int4 matrix (qwen35)"},
    {"esimd", "engine kernels only"}};
constexpr Choice kPrefillGemmRowsChoices[] = {{"1024", "1,024 (prompts of 2,048+ tokens)"}, {"512", "512 (numerics change; with KV lending)"},
    {"256", "256 (numerics change; with KV lending)"}, {"128", "128 (numerics change; with KV lending)"}};
constexpr Choice kPrefillA8BodyChoices[] = {{"auto", "auto (slm on two cards, direct on one)"}, {"slm", "slm (shared-memory staging)"},
    {"direct", "direct (no shared memory)"}};
constexpr Choice kW8PrefillA8Choices[] = {{"group", "group (one scale per 128 columns)"}, {"off", "off (bf16 activations)"}, {"row", "row (one scale per row)"}};
constexpr Choice kPrefillA8KeepChoices[] = {{"", "none (every GEMM W4A8)"}, {"gdn+attn", "gdn+attn (only the MLP on W4A8)"}, {"gdn", "gdn"},
    {"down", "down"}};
constexpr Choice kLmHeadChoices[] = {{"auto", "auto (int4-rescore if the dir has both heads, int4 if int4-only, else int8)"},
    {"int8", "int8 rows (converted at load)"}, {"int4", "int4 g128 GPTQ (lm_head.qweight, numerics change)"},
    {"int4-rescore", "int4 scores + int8 rescore of the top tiles (two-stage)"}};
constexpr Choice kLmHeadTilesChoices[] = {{"8"}, {"16"}, {"32"}};
constexpr Choice kQsaPrefillChoices[] = {{"auto", "auto (xmx where it is built)"}, {"simd", "bf16 (widened KV)"}, {"xmx", "integer XMX on the KV codes"}};
constexpr Choice kQsaPrefillRowsChoices[] = {{"auto", "auto (256 on xmx, 64 on simd)"}, {"64"}, {"256"}, {"1024"}, {"4096"}};
constexpr std::string_view kQsaPrefillRowsWords[] = {"auto"};
constexpr Choice kCsaKvFmtChoices[] = {{"bf16", "bf16 (default, 1024 B per latent row)"},
    {"fp8", "FP8 E4M3 with per-32 bf16 block scales (~1.88x smaller)"},
    {"fp4", "FP4 E2M1 with per-32 bf16 block scales (~3.56x smaller)"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_PREFILL_MOE", .flag = "--prefill-moe", .label = "Prefill experts", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillMoeChoices}, .bind = bind<&serve::Options::prefill_moe>(), .value_hint = "auto|w4a8|w4a16|w4a16-fast",
     .needs = {Capability::moe_numerics},
     .brief = "qwen38: precision of the expert activations while reading the prompt.\n"
         "\n"
         "`auto`  `w4a8` on four cards and on one card where its block kernels serve the experts (Qwen4-35B-A3B), else `w4a16` (the default)\n"
         "`w4a8`  int8 activations\n"
         "`w4a16`  the same numerics as generation\n"
         "`w4a16-fast`  bf16 activations, the 4-bit weights unpacked in fewer steps\n"
         "\n"
         "Gives (`w4a8` on four cards): + prompt reading speed, about 3 % over `w4a16`; on one card with Qwen4-35B-A3B about 9 %.\n"
         "Takes (`w4a8`, `w4a16-fast`): - exactness: the output changes slightly.\n"
         "Note: on two cards `w4a8` reads Flash-Next's prompt as fast as `w4a16` (the cold experts' reads set the pace); on one card (640 expert columns, no W4A8 block kernels) slower."},
    {.key = "XEN_W8_EXPERT_ACT", .flag = "--w8-expert-act", .label = "Prefill int8 expert activations", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kW8ExpertActChoices}, .bind = bind<&serve::Options::w8_expert_act>(), .value_hint = "bf16|int8",
     .needs = {Capability::moe_numerics}, .output = Output::numerics,
     .brief = "qwen38, int8 experts (`blueshift-bake rtn --bits 8`): precision of the expert activations while reading the prompt.\n"
         "\n"
         "`bf16`  W8A16, the same numerics as generation (the default)\n"
         "`int8`  W8A8: each row's input and its gated intermediate become int8 codes with one scale per 128 / 64 values, and the experts "
         "multiply on integer XMX\n"
         "\n"
         "Takes (int8): - exactness: the output changes slightly; VRAM for the codes and scales.\n"
         "Note: the server refuses `int8` on a checkpoint whose experts are not int8 with one scale per row (`w8r1`). Generation always runs W8A16.\n"
         "Output: a numerics change with `int8`."},
    {.key = "XEN_DENSE_BYTES", .flag = "--dense-bytes", .label = "Dense trunk precision", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kDenseBytesChoices}, .bind = bind<&serve::Options::dense_bytes>(), .value_hint = "1|2",
     .needs = {Capability::moe_numerics}, .output = Output::numerics, .moves_memory = true,
     .brief = "qwen38, muse_glimmer and the BF16 Qwen3.8-27B: precision of the dense weights in VRAM.\n"
         "\n"
         "`1`  int8 converted at load (the default): one scale per row, on muse_glimmer and the BF16 Qwen3.8-27B one per 32 weights "
         "(their `lm_head` stays bf16). The matrices that an NVFP4 folder of these two models holds in 4 bits stay NVFP4\n"
         "`2`  bf16 dense trunk and `lm_head` while the shared expert stays int8 and the routed experts keep their checkpoint format; on muse_glimmer every matrix, "
         "its drafter's too; on the BF16 Qwen3.8-27B every matrix of the model\n"
         "\n"
         "Gives (`2`): + quality closer to the BF16 model, especially with 8-bit routed experts.\n"
         "Takes (`2`): - VRAM for the wider weights, leaving less room for hot experts or KV (muse_glimmer: about 11 GiB per card of two).\n"
         "Note: an int4 Qwen3.8-27B checkpoint keeps its int4 weights at both values.\n"
         "Output: a numerics change with `2`."},
    {.key = "XEN_DENSE_SCALES", .flag = "--dense-scales", .label = "Dense trunk scales", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kDenseScalesChoices}, .bind = bind<&serve::Options::dense_scales>(), .value_hint = "row|group32",
     .needs = {Capability::moe_numerics}, .output = Output::numerics, .moves_memory = true,
     .brief = "qwen38: with `--dense-bytes 1`, how many weights of the int8 trunk share one scale.\n"
         "\n"
         "`row`  one scale per matrix row (the default)\n"
         "`group32`  one scale per 32 weights, as on muse_glimmer and the BF16 Qwen3.8-27B; the hyper-connections, and beside 8-bit experts the "
         "shared expert, load in bf16; prompts then read with one activation scale per 128 columns, or bf16 activations with `--prefill-dense w8a16`\n"
         "\n"
         "Gives (`group32`): + quality close to `--dense-bytes 2`, most on pictures, for less VRAM and with more speed.\n"
         "Takes (`group32`): - VRAM: 0.5 GiB per card of two on Qwen4-35B-A3B, where `--dense-bytes 2` takes 1.2. - decode speed against `row`.\n"
         "Output: a numerics change with `group32`."},
    {.key = "XEN_BF16_TENSORS", .flag = "--bf16-tensors", .label = "Trunk matrices in bf16", .group = Group::numerics, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .bind = bind<&serve::Options::bf16_tensors>(), .value_hint = "LIST",
     .needs = {Capability::moe_numerics}, .output = Output::numerics, .moves_memory = true, .file = FileScope::model,
     .brief = "qwen38: with `--dense-bytes 1`, the int8 trunk matrices to keep in bf16: comma-separated parts of their names, for example "
         "`hyper_connection,lm_head`.\n"
         "\n"
         "`empty`  every trunk matrix in int8\n"
         "\n"
         "Gives: + quality closer to the BF16 model for less VRAM than `--dense-bytes 2`.\n"
         "Note: beside int4 experts the shared expert is int8 only.\n"
         "Output: a numerics change."},
    {.key = "XEN_PREFILL_DENSE", .flag = "--prefill-dense", .label = "Prefill dense trunk", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillDenseChoices}, .bind = bind<&serve::Options::prefill_dense>(), .value_hint = "w8a8|w8a8-row|w8a16",
     .needs = {Capability::moe_numerics}, .output = Output::numerics,
     .brief = "qwen38: precision of the dense layers' activations while reading the prompt.\n"
         "\n"
         "`w8a8-row`  int8 per row\n"
         "`w8a16`  bf16: the generation path's numerics\n"
         "`w8a8`  int8 per 128-k group (slower than per row)\n"
         "\n"
         "Gives (w8a8-row): + prompt reading speed.\n"
         "Takes (w8a8-row): - exactness: a small numerics change against `w8a16`."},
    {.key = "XEN_DECODE_MOE", .flag = "--decode-moe", .label = "Decode experts", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kDecodeMoeChoices}, .bind = bind<&serve::Options::decode_moe>(), .value_hint = "auto|w4a8|w4a16",
     .needs = {Capability::moe_numerics},
     .brief = "qwen38: precision of the expert activations while generating.\n"
         "\n"
         "`w4a16`  bf16 activations\n"
         "`w4a8`  int8 activations: for checkpoints calibrated for it\n"
         "`auto`  by the checkpoint: int8 if it was calibrated for it\n"
         "\n"
         "Note: on a W4A16 checkpoint `w4a8` gives no speed and changes the numerics."},
    {.key = "XEN_GDN_W4", .flag = "--gdn-w4", .label = "GDN projections", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kGdnW4Choices}, .bind = bind<&serve::Options::gdn_w4>(), .value_hint = "int8|int4|int4-qkvz|bf16",
     .needs = {Capability::moe_numerics},
     .brief = "qwen38, opt-in: format of the GDN (linear attention) projections.\n"
         "\n"
         "`int8`  converted at load\n"
         "`int4`  the folder's GPTQ int4 tensors (a gdn4-calib checkpoint)\n"
         "`int4-qkvz`  in_proj int4 only\n"
         "`bf16`  the checkpoint's own rows, twice the memory of int8 (nemochonk only: its dense trunk)\n"
         "\n"
         "Gives (int4): + decode speed in long contexts.\n"
         "Takes (int4): - quality: further from the full-precision model than int8. `int4-qkvz` sits between the two on both."},
    {.key = "XEN_WIRE_RS_HOP3_AG", .label = "TP8 reduce-scatter and all-gather", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .output = Output::numerics, .hidden = true,
     .brief = "For supported TP8 widths, each card sends one quarter of each row across sockets by default. "
         "The four cards on each socket gather the results. Set 0 to send full rows."},
    {.key = "XEN_WIRE_HOP1_BF16", .label = "TP4 and TP8 BF16 first hop", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .output = Output::numerics, .hidden = true,
     .brief = "TP4 and TP8 use FP32 inputs for the first hop within each socket by default. Set 1 for BF16 inputs. "
         "Both modes accumulate in FP32."},
    {.key = "XEN_WIRE_HOP3_INT8", .label = "TP8 INT8 DMA", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Use symmetric INT8 for the third hop at or above XEN_WIRE_HOP3_INT8_MIN_ROWS. "
         "Each card uses one scale per token for the shard or full row it sends."},
    {.key = "XEN_WIRE_HOP3_INT8_MIN_ROWS", .label = "TP8 INT8 DMA threshold", .group = Group::numerics, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Minimum row count for INT8 when XEN_WIRE_HOP3_INT8 is on. The default is 3. Smaller batches use XEN_WIRE_HOP3_BF16."},
    {.key = "XEN_WIRE_HOP3_BF16", .label = "TP8 BF16 DMA", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "The third hop uses BF16 by default. Set 0 for FP32."},
    {.key = "XEN_WIRE_XGMI_KEEPALIVE", .label = "TP8 socket link keep-alive", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Set 1 on a TP8 host with two AMD EPYC sockets whose xGMI link width is not fixed. During a prompt, four host threads "
         "read memory of the other socket, so that the link stays wide and the third hop stays fast. They use only the CPUs that "
         "the process may use. The default is off."},
    {.key = "XEN_TP8_DMA_MIN_ROWS", .label = "DeepSeek V4 DMA threshold", .group = Group::numerics, .kind = Kind::integer,
     .bounds = {.lo = 1, .empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Minimum rows for DeepSeek V4 TP8 DMA. DeepSeek V4.1 uses DMA at every row count."},
    {.key = "XEN_TP8_HOP3_HOST", .label = "Legacy TP8 host payloads", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .hidden = true,
     .brief = "Leave unset. The third hop requires device payloads and host flags."},
    {.key = "XEN_CSA_KV_FMT", .label = "DeepSeek V4.1 CSA KV format", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kCsaKvFmtChoices, .empty_ok = true}, .value_hint = "bf16|fp8|fp4",
     .delivery = Delivery::environment, .output = Output::numerics, .hidden = true,
     .brief = "DeepSeek-V4.1 CSA KV cache storage format.\n"
         "\n"
         "`bf16`  bf16 latents, 1024 B per row (the default)\n"
         "`fp8`  FP8 E4M3 latents with per-32 bf16 block scales, 544 B per row\n"
         "`fp4`  FP4 E2M1 latents with per-32 bf16 block scales, 288 B per row"},
    {.key = "XEN_WIRE", .flag = "--wire", .label = "Two-card wire", .group = Group::numerics, .kind = Kind::choice, .bounds = {.choices = kWireChoices},
     .bind = bind<&serve::Options::wire>(), .value_hint = "bf16|fp32|int8", .needs = {Capability::dense_step}, .output = Output::numerics,
     .brief = "Precision of the numbers the cards exchange while generating.\n"
         "\n"
         "`bf16`  half the traffic of fp32\n"
         "`fp32`  exact sums\n"
         "`int8`  8-bit codes per group of 32: about half of bf16's bytes (dense 27B only)\n"
         "\n"
         "Gives (bf16): + decode speed with several streams.\n"
         "Takes (bf16): - exactness: a very small numerics change.\n"
         "Gives (int8): + decode speed, most on wide steps (5-16 streams).\n"
         "Takes (int8): - exactness: a little further from fp32 than bf16.\n"
         "Note: the block drafter's (DFlash 2 / DSpine) sums follow it: `fp32` keeps them fp32, `bf16` and `int8` send them as bf16.\n"
         "Tip: int8 is your choice. It is off by default."},
    {.key = "XEN_PREFILL_WIRE", .flag = "--prefill-wire", .label = "Two-card wire (prompts)", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillWireChoices}, .bind = bind<&serve::Options::prefill_wire>(), .value_hint = "auto|bf16|fp32",
     .output = Output::numerics,
     .brief = "Precision of the numbers the cards exchange while reading a prompt.\n"
         "\n"
         "`auto`  bf16 for qwen35, fp32 for qwen38\n"
         "`bf16`  half the traffic\n"
         "`fp32`  exact sums\n"
         "\n"
         "Gives (bf16): + prompt reading speed.\n"
         "Takes (bf16): - exactness: a small numerics change."},
    {.key = "XEN_TP_SPLIT", .flag = "--tp-split", .label = "Split between two cards", .group = Group::numerics, .kind = Kind::text,
     .bounds = {.choices = kTpSplitChoices}, .bind = bind<&serve::Options::tp_split>(), .value_hint = "even|auto|A:B",
     .needs = {Capability::arch_listed}, .unsupported = Unsupported::refused, .output = Output::numerics, .moves_memory = true,
     .brief = "Two cards: how the cards share the part of a model that can follow unlike cards. qwen38: the columns of every routed expert (a card "
         "with more memory takes the wider part, so more experts stay in VRAM). The dense 27B: the MLP's column groups (the larger card takes more "
         "of them, so the smaller card reads fewer bytes a step and keeps more memory for the KV pool).\n"
         "\n"
         "`even`  each card half (the default)\n"
         "`auto`  qwen38: the split that keeps the most experts in VRAM on these two cards. The dense 27B: the split at which both cards read "
         "their weights in the same time, by the bandwidth of each card's kind. Cards that are alike take `even`\n"
         "`A:B`  card weights, card 0's first, rounded to the nearest split the kernels take (`4:3` gives 384:256 of 640 expert columns, or 78:58 "
         "of the dense 27B's 136 MLP column groups)\n"
         "\n"
         "Gives (uneven): + on a pair of unlike cards, experts in VRAM (qwen38) or KV pool tokens (the dense 27B).\n"
         "Takes (uneven): - exactness: the cards' sums are cut at another column, so the output changes in the last bits. The wider card runs "
         "more of every expert or MLP layer.\n"
         "Needs: two cards. qwen38: Flash-Next's int4 experts (640 columns) on their default numerics; refused with an uneven split: one or four "
         "cards, `XEN_PREFILL_MOE` `w4a8` or `w4a16-fast`, `XEN_DECODE_MOE` other than `w4a16`, `XEN_PREFILL_OWNER_ROWS`, FP8 or rotated "
         "experts, other expert widths, and expert blobs packed ahead for two equal halves when the checkpoint's own expert tensors are gone. "
         "The dense 27B: no card takes under 52 of the 136 groups; refused with an uneven split: one card, a LoRA adapter, `XEN_DECODE_W4` `a8`.\n"
         "Note: the load log's `routed experts split` or `dense MLP split` line names the split asked for and the one in effect. Archs llama and "
         "flint take `even` only."},
    {.key = "XEN_YARN_TIERS", .flag = "--yarn-tiers", .label = "YaRN per request", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kYarnTiersChoices}, .bind = bind<&serve::Options::yarn_tiers>(), .value_hint = "on|off", .needs = {Capability::yarn},
     .brief = "qwen35, qwen38 and Nanbeige, for a max context past the trained length (262,144 tokens; Nanbeige 524,288): YaRN per request. flint "
         "needs no YaRN.\n"
         "\n"
         "`on`  a request gets the factor of the smallest tier that holds its prompt plus room to grow. Tiers: the trained length at 1.00, twice "
         "it at 2.00 (and so on, doubling), then the max context.\n"
         "`off`  one factor for every request: the max context's\n"
         "\n"
         "Gives (on): + quality for chat-sized requests: they keep the trained model's numerics, and long ones still reach the max context.\n"
         "Takes (on): - time once per request that grows past its tier: it re-reads its tokens in the next tier."},
    {.key = "XEN_W4_ITEMS", .flag = "--w4-items", .label = "W4 k-split target", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kW4ItemsChoices}, .bind = bind<&serve::Options::w4_items>(), .unit = "items", .value_hint = "512|1024",
     .needs = {Capability::dense_step}, .output = Output::numerics, .hidden = true,
     .brief = "qwen35: how the int4 matrix work is split across the GPU while generating.\n"
         "\n"
         "`1024`  larger work items\n"
         "`512`  smaller work items\n"
         "\n"
         "Gives (1024): + decode speed (slightly).\n"
         "Output: 512 and 1024 give slightly different bits."},
    {.key = "XEN_ATTN_SELECT", .flag = "--attn-select", .label = "Long-context page selection", .group = Group::numerics, .kind = Kind::integer,
     .bounds = {.lo = 32, .hi = 4096, .choices = kAttnSelectChoices, .zero_is_off = true}, .bind = bind<&serve::Options::attn_select>(), .unit = "pages",
     .value_hint = "0|32..4096", .needs = {Capability::page_select}, .moves_memory = true,
     .brief = "qwen35, opt-in: in very long conversations, attend only to the most relevant 64-token pages (the first, the last 16 and the "
         "best-scoring rest) instead of all of them.\n"
         "\n"
         "`0`  attend to everything\n"
         "`1024`  the mildest: for conversations past 65K tokens\n"
         "`512`  past 32K tokens\n"
         "`128`  the strongest: past 8K tokens\n"
         "\n"
         "Gives: + decode speed in long conversations, more the longer they are and the fewer pages are kept.\n"
         "Takes: - exactness: the output changes once a conversation passes that many pages (fewer pages = further from full attention). - draft "
         "trees: such a conversation drafts chains, and so do the ones generating beside it. - a little KV pool: every KV page also stores its "
         "key bounds.\n"
         "Note: a conversation within 1.25x of the page count gains nothing; a shorter one runs as with `0`. Runs with `XEN_DECODE_ATTN` auto, "
         "exact or int8-fast.\n"
         "Needs: an int8 or bf16 KV cache; it has no int8-v4 kernel and the server refuses it there. On int8-v4 the Qwen3.8-27B's trained page "
         "selection (`XEN_TRAINED_QSA_DELTA_DIR`) reads the 512 best four-token blocks instead."},
    {.key = "XEN_SELECT_HEADS", .flag = "--select-heads", .label = "Page selection: sharing among heads", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kSelectHeadsChoices}, .bind = bind<&serve::Options::select_heads>(), .value_hint = "auto|same",
     .needs = {Capability::page_select},
     .brief = "qwen35: with `XEN_ATTN_SELECT` above 128, how the pages are shared among the attention heads.\n"
         "\n"
         "`auto`  each request measures its own heads on its first 8 selected steps: heads whose attention is spread over the text then keep more "
         "pages, sharp ones fewer (never under 128); the average stays the setting\n"
         "`same`  every head keeps the setting's count\n"
         "\n"
         "Gives (auto): + quality: output closer to full attention at the same step time.\n"
         "Takes (auto): - nothing.\n"
         "Note: nothing to calibrate and no file; it works for any checkpoint. `XEN_PREFILL_SELECT` keeps the same count for every head."},
    {.key = "XEN_PREFILL_SELECT", .flag = "--prefill-select", .label = "Long-prompt page selection", .group = Group::numerics, .kind = Kind::integer,
     .bounds = {.lo = 32, .hi = 4096, .choices = kPrefillSelectChoices, .zero_is_off = true}, .bind = bind<&serve::Options::prefill_select>(),
     .unit = "pages", .value_hint = "0|32..4096", .needs = {Capability::page_select}, .moves_memory = true,
     .brief = "qwen35, opt-in: while a very long prompt is read, its rows attend only to the most relevant 64-token pages (the first, the last 16 and "
         "the best-scoring rest) instead of all of them. The prompt's last rows always read everything.\n"
         "\n"
         "`0`  read everything\n"
         "`1024`  the mildest: for prompts past 65K tokens\n"
         "`512`  past 32K tokens\n"
         "`128`  the strongest: past 8K tokens\n"
         "\n"
         "Gives: + prompt reading speed on long prompts, more the longer they are and the fewer pages are kept.\n"
         "Takes: - exactness: the stored prompt differs from a fully read one once it passes that many pages, and a cached prefix keeps the way "
         "it was read. - a little KV pool: every KV page also stores its key bounds.\n"
         "Note: a prompt within 1.25x of the page count gains nothing; a shorter one is read as with `0`. Runs with `XEN_PREFILL_ATTN` auto or "
         "exact, on every KV cache (int8-v4 included). Beside the trained page selection it is the faster way to read long prompts: `256` there, "
         "and the trained prompt reading (`XEN_TRAINED_QSA_PREFILL_XMX`) stays off."},
    {.key = "XEN_DECODE_W4", .flag = "--decode-w4", .label = "Decode int4 GEMMs", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kDecodeW4Choices}, .bind = bind<&serve::Options::decode_w4>(), .value_hint = "exact|a8",
     .needs = {Capability::decode_numerics}, .output = Output::numerics,
     .brief = "Dense 27B: numerics of the model's int4 matrices while generating.\n"
         "\n"
         "`exact`  bf16 activations: full-precision arithmetic\n"
         "`a8`  int8 activations, as the prompt path's `a8` (`XEN_PREFILL_W4`)\n"
         "\n"
         "Gives (a8): + decode speed on wide steps (16-32 rows: several streams, or one stream drafting deep).\n"
         "Takes (a8): - quality: clearly further from `exact` than the other shortcuts.\n"
         "Output: changes. A request's reply stays the same whatever else the server decodes.\n"
         "Note: the drafters and the output layer keep bf16 activations."},
    {.key = "XEN_DECODE_ATTN", .flag = "--decode-attn", .label = "Decode attention", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kDecodeAttnChoices}, .bind = bind<&serve::Options::decode_attn>(), .value_hint = "auto|exact|fast|int8|int8-fast",
     .needs = {Capability::decode_numerics},
     .brief = "Dense 27B: how attention is computed while generating.\n"
         "\n"
         "`auto`  `int8-fast` where it can run: an int8 KV cache. Otherwise `exact`.\n"
         "`exact`  full-precision arithmetic\n"
         "`fast`  the attention weights as one bf16 number instead of two\n"
         "`int8`  8-bit queries against the 8-bit keys of the KV cache\n"
         "`int8-fast`  both shortcuts\n"
         "\n"
         "Gives (int8-fast): + decode speed in long conversations, more the longer they are. Draft trees gain the same.\n"
         "Takes (int8-fast): - a little decode speed in short conversations, - exactness: the output changes slightly.\n"
         "Needs: `int8` and `int8-fast` need an int8 KV cache. With page selection (`XEN_ATTN_SELECT`) only `auto`, `exact` and `int8-fast` run."},
    {.key = "XEN_PREFILL_ATTN", .flag = "--prefill-attn", .label = "Prefill attention", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillAttnChoices}, .bind = bind<&serve::Options::prefill_attn>(), .value_hint = "auto|exact|fast|int8|int8-fast|onednn",
     .needs = {Capability::gqa_prefill}, .output = Output::numerics, .moves_memory = true, .hidden = true,
     .brief = "qwen35 / flint: how attention is computed while reading the prompt.\n"
         "\n"
         "`auto`  the fastest safe choice for the KV precision: `int8-fast` on an int8 KV, `fast` on bf16 and on flint\n"
         "`exact`  the generation path's arithmetic\n"
         "`fast`  the attention weights as one bf16 number instead of two\n"
         "`int8`  8-bit queries against the 8-bit keys\n"
         "`int8-fast`  both shortcuts\n"
         "`onednn`  oneDNN's f16 attention (qwen35, opt-in)\n"
         "\n"
         "Gives (the shortcuts): + prompt reading speed on long prompts.\n"
         "Takes (the shortcuts): - exactness: a very small numerics change.\n"
         "Gives (onednn): + exact-class numerics at the shortcuts' speed on long prompts.\n"
         "Takes (onednn): - KV pool: its scratch takes about 0.3 GiB of VRAM per card at a 262K context.\n"
         "Needs: `int8` and `int8-fast` need an int8 KV cache."},
    {.key = "XEN_PREFILL_W4", .flag = "--prefill-w4", .label = "Prefill int4 GEMMs", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillW4Choices}, .bind = bind<&serve::Options::prefill_w4>(), .value_hint = "exact|dequant|a8",
     .needs = {Capability::int4_prefill_numerics}, .output = Output::numerics, .moves_memory = true,
     .brief = "qwen35 / flint / qwen38: numerics of the int4 matrices while reading the prompt (qwen38: the int4 GDN projections of "
         "`--gdn-w4`).\n"
         "\n"
         "`a8`  int8 activations: the fastest\n"
         "`dequant`  bf16 activations, a little faster than exact\n"
         "`exact`  the generation path's arithmetic\n"
         "\n"
         "Gives (a8): + prompt reading speed (the largest single gain for prompts).\n"
         "Takes (a8): - exactness: a small numerics change. - KV pool on the 27B: 0.18 GiB of VRAM per card for its buffers, which `exact` leaves "
         "to the auto KV pool.\n"
         "Note: flint takes exact or dequant; a8 runs as dequant there. qwen38: exact and dequant both keep W4A16.\n"
         "Gives (a8, qwen38 on one Arc Pro B65): Qwen4-35B-A3B prompt reading +8 %."},
    {.key = "XEN_ATTN_DEC_FA", .flag = "--attn-dec-fa", .label = "Decode attention: fa body", .group = Group::numerics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::attn_dec_fa>(), .value_hint = "0|1", .needs = {Capability::dense_step}, .output = Output::numerics,
     .brief = "qwen35: a decode step with one long chain of guesses (9 or more rows from 1,024 tokens of context, 5 or more from 4,096) or "
         "a wide guess tree (12 or more rows) attends on the prompt's attention body, which does it in one pass without a merge.\n"
         "\n"
         "`on`  the default\n"
         "`off`  every decode step uses the segment kernels\n"
         "\n"
         "Gives: + decode speed with speculative chains and trees at long context.\n"
         "Note: the body adds up the attention in another order than the segment kernels, so `on` and `off` give slightly different "
         "replies. With `XEN_DECODE_ATTN=fast` on an 8-bit KV cache it multiplies queries and keys in bf16, where the segment kernels use two "
         "8-bit codes per query. Not used with the trained page selection or page-selected attention."},
    {.key = "XEN_ATTN_TAIL", .flag = "--attn-tail", .label = "Prefill attention: context splits", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kAttnTailChoices}, .bind = bind<&serve::Options::attn_tail>(), .value_hint = "0|1|2", .needs = {Capability::gqa_prefill},
     .output = Output::numerics, .hidden = true,
     .brief = "qwen35 / llama: how the prompt's attention splits its work over the context when a call does not fill whole waves of GPU work-groups.\n"
         "\n"
         "`2`  as 1, and a short call (under ~640 rows on two cards: a short resumed turn, a tool result) splits every work-group\n"
         "`1`  only the work-groups past a long call's last full wave are split\n"
         "`0`  no splits\n"
         "\n"
         "Gives (2): + speed of short prompt calls in long conversations (a faster first token on resumed turns).\n"
         "Takes (2): - bit-exactness: a short call's sums depend on the call's size, so the continuation of a cached prefix is not bit-identical "
         "to a cold read.\n"
         "Gives (1): + prompt reading speed on long calls.\n"
         "Takes (1): - nothing: rows keep their bits at every call size below a wave.",
     .docs = "qwen35 / llama: how the prompt's attention splits its work over the context when a call does not fill whole waves of GPU "
        "work-groups.<br><br>`2`  as 1, and a short call (under ~640 rows on two cards: a short resumed turn, a tool result) splits every "
        "work-group<br>`1`  only the work-groups past a long call's last full wave are split<br>`0`  no splits<br><br>Gives (2): + speed of "
        "short prompt calls in long conversations (a faster first token on resumed turns).<br>Takes (2): - nothing: a short call's sums depend "
        "on the call's size, so with 1 or 2 the prefix cache continues a prompt only from a multiple of the prefill chunk (the cold read's own "
        "calls follow; up to `XEN_PREFILL_CHUNK` - 1 tokens more to read than at 0).<br>Gives (1): + prompt reading speed on long "
        "calls.<br>Takes (1): - nothing: rows keep their bits at every call size below a wave (the prefix cache aligns as with 2: a long call's "
        "last wave splits)."},
    {.key = "XEN_PREFILL_SHORT", .flag = "--prefill-short", .label = "Short prompt calls on generation kernels", .group = Group::numerics,
     .kind = Kind::integer, .bounds = {.lo = 0, .hi = 32, .choices = kPrefillShortChoices}, .bind = bind<&serve::Options::prefill_short>(),
     .value_hint = "0..32", .needs = {Capability::int4_prefill_gemm}, .hidden = true,
     .brief = "qwen35: a prompt call of at most N rows (a short resumed turn, a tool result's tail) runs its int4 GEMMs on the generation kernels. The "
         "prompt kernels have a larger fixed cost per call.\n"
         "\n"
         "`32`  calls of 1-32 rows\n"
         "`16`  calls of 1-16 rows\n"
         "`0`  off: every call on the prompt kernels\n"
         "\n"
         "Gives: + speed of short prompt calls (a faster first token on resumed turns).\n"
         "Takes: - sameness of numerics: those rows take the generation path's (int4 x bf16 instead of int8 activations)."},
    {.key = "XEN_PREFILL_GEMM", .flag = "--prefill-gemm", .label = "Prefill GEMM library", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillGemmChoices}, .bind = bind<&serve::Options::prefill_gemm>(), .value_hint = "onednn|onednn-all|esimd",
     .needs = {Capability::onednn_prefill}, .output = Output::numerics, .moves_memory = true,
     .brief = "Which kernels run the prompt's large matrix products.\n"
         "\n"
         "`onednn`  library GEMMs where they win, repacked per call (no extra weight copy)\n"
         "`onednn-all`  qwen35: the library for every int4 matrix of the prompt, the narrow ones too (down, out, o)\n"
         "`esimd`  the engine's own kernels only\n"
         "\n"
         "Gives (onednn): + prompt reading speed.\n"
         "Takes (onednn): - VRAM on qwen38: about 0.12 GiB per card, taken from the hot experts.\n"
         "Gives (onednn-all): + prompt reading speed on the dense 27B: +4.8 % at 2K, +3.1 % at 8K, +2.9 % at 32K over `onednn` (two cards, KV "
         "lending on).\n"
         "Takes (onednn-all): - a small numerics change: the narrow matrices take the library's rounding. - KV lending keeps 128 more layouts "
         "(about 1.8 GiB per card of free KV pages; given back when the pool fills).\n"
         "- qwen35 (with `XEN_PREFILL_W4` a8): the wide int4 matrices run on oneDNN. Calls under `XEN_PREFILL_GEMM_ROWS` rows stay on esimd.\n"
         "- qwen38: its int8 dense matrices run on oneDNN with prefill chunks of 2,048+ (same output). With smaller chunks it stays off."},
    {.key = "XEN_PREFILL_GEMM_ROWS", .flag = "--prefill-gemm-rows", .label = "Prefill GEMM library: from rows per call", .group = Group::numerics,
     .kind = Kind::integer, .bounds = {.lo = 128, .hi = 4096, .choices = kPrefillGemmRowsChoices}, .bind = bind<&serve::Options::prefill_gemm_rows>(),
     .value_hint = "128..4096", .needs = {Capability::int4_prefill_gemm}, .output = Output::numerics,
     .brief = "Dense 27B with the oneDNN prefill library: the rows per call from which the wide matrices use it. A prompt of 512+ tokens runs as two "
         "half calls.\n"
         "\n"
         "`1024`  prompts of 2,048+ tokens (the default)\n"
         "`512`  also 1,024-token prompts\n"
         "`256`  also 512-token prompts\n"
         "`128`  also 128-384-token prompts\n"
         "\n"
         "Gives (lower): + prompt reading speed for those shorter prompts, while KV lending keeps the layouts (`XEN_KV_LEND`).\n"
         "Takes (lower): - the same prompts get slower instead when a full KV pool takes the layouts back. - a small numerics change: shorter "
         "prompts take the library's rounding.\n"
         "Tip: your choice."},
    {.key = "XEN_PREFILL_A8_BODY", .flag = "--prefill-a8-body", .label = "W4A8: GEMM kernel", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kPrefillA8BodyChoices}, .bind = bind<&serve::Options::prefill_a8_body>(), .value_hint = "auto|slm|direct",
     .needs = {Capability::int4_prefill_gemm}, .hidden = true,
     .brief = "qwen35 with a8 prefill: the engine kernel that runs the int4 x int8 GEMMs.\n"
         "\n"
         "`auto`  slm with two cards (direct for calls of up to 128 rows), direct with one\n"
         "`slm`  stages weights in shared memory. Best on two cards, where the GEMMs run while the cards exchange rows.\n"
         "`direct`  no shared memory, weights and activations prefetched. Best on one card.\n"
         "\n"
         "Output: the same bit for bit."},
    {.key = "XEN_PREFILL_A8_KEEP", .flag = "--prefill-a8-keep", .label = "W4A8: GEMMs kept W4A16", .group = Group::numerics, .kind = Kind::text,
     .bounds = {.choices = kPrefillA8KeepChoices, .empty_ok = true}, .bind = bind<&serve::Options::prefill_a8_keep>(), .value_hint = "SPEC",
     .needs = {Capability::int4_prefill_gemm},
     .brief = "qwen35 with a8 prefill: the matrices that stay at full activation precision, joined by `+`.\n"
         "\n"
         "`empty`  all int8\n"
         "`gdn+attn`  int8 only in the MLP\n"
         "\n"
         "Gives (keeping more): + exactness: closer to the `exact` prompt path.\n"
         "Takes (keeping more): - prompt reading speed: part of a8's gain.\n"
         "Names: `qkvz`, `out`, `gdn`, `qkv`, `o`, `attn`, `gu`, `down`, `mlp`, `all`. `FAMILY@L0-L1` picks a range of layers."},
    {.key = "XEN_W8_PF_A8", .label = "Int8 weights: prefill activations", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kW8PrefillA8Choices, .empty_ok = true}, .value_hint = "group|off|row", .delivery = Delivery::environment,
     .needs = {Capability::dense_step}, .output = Output::numerics, .hidden = true,
     .brief = "qwen35 with int8 weights from a BF16 checkpoint (`XEN_DENSE_BYTES` 1): the activations of prompt calls of 33 rows and more.\n"
         "\n"
         "`empty`  the model's default: `group`\n"
         "`group`  int8, one scale per row and 128 columns\n"
         "`off`  bf16\n"
         "`row`  int8, one scale per row: too far from the full-precision model (its KLD check failed)\n"
         "\n"
         "Gives (group): + prompt reading speed.\n"
         "Takes (group): - a small numerics change against `off` (both are measured in docs/muse-glimmer-kld.md). - VRAM for one prompt call's codes."},
    {.key = "XEN_LM_HEAD", .flag = "--lm-head", .label = "lm_head format", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kLmHeadChoices}, .bind = bind<&serve::Options::lm_head>(), .value_hint = "auto|int8|int4|int4-rescore",
     .needs = {Capability::lm_head_formats}, .moves_memory = true,
     .brief = "qwen35 / qwen38: format of the output layer.\n"
         "\n"
         "`auto`  the best the folder offers: int4-rescore with both heads, int4 when int4-only, else int8\n"
         "`int8`  converted at load\n"
         "`int4`  the 4-bit head alone\n"
         "`int4-rescore`  int4 scores, the top candidates rescored in int8: the same picks as int8\n"
         "\n"
         "Gives (int4): + decode speed, + VRAM: 0.5 GiB per card more for the auto KV pool than `int8`.\n"
         "Takes (int4): - quality: the 4-bit scores pick differently.\n"
         "Gives (int4-rescore): + decode speed at int8's quality.\n"
         "Takes (int4-rescore): - VRAM: it keeps both heads, 0.1 GiB per card more than `int8`.\n"
         "Note: qwen38 takes auto (int8), int8 and int4-rescore; its int4 copy is made at load (about 0.27 GiB per card for "
         "Qwen4-35B-A3B's vocabulary) and it rescores 16 tiles per card (in bf16 when `--dense-bytes 2`)."},
    {.key = "XEN_LM_HEAD_TILES", .flag = "--lm-head-tiles", .label = "Two-stage head: tiles per card", .group = Group::numerics, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 32, .choices = kLmHeadTilesChoices}, .bind = bind<&serve::Options::lm_head_tiles>(), .unit = "tiles",
     .value_hint = "1..32", .needs = {Capability::two_stage_head}, .hidden = true,
     .brief = "qwen35 with int4-rescore: how many candidate tiles per card get rescored in int8.\n"
         "\n"
         "Gives (more): + quality: closer to the int8 head, at the same speed.\n"
         "Takes (more): - nothing noticeable."},
    {.key = "XEN_GRAPHS", .flag = "--graphs", .label = "Step graphs", .group = Group::numerics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::graphs>(), .value_hint = "0|1", .needs = {Capability::step_graphs},
     .brief = "qwen38 / flint / nemochonk: replays pre-recorded GPU step graphs instead of launching each kernel separately.\n"
         "\n"
         "`on`  replay the graphs\n"
         "`off`  plain launches (for debugging)\n"
         "\n"
         "Gives: + decode speed (less launch overhead per step).\n"
         "Takes: - load time and a little VRAM for the recorded graphs.\n"
         "Output: identical."},
    {.key = "XEN_STEP_GRAPHS", .label = "Decode step graphs (qwen35 runtime)", .group = Group::numerics, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment, .needs = {Capability::dense_step},
     .brief = "The dense 27B and llama (flint always does): records each decode step shape once as a GPU graph per card and replays it, instead of "
         "launching the step's ~2,000 kernels one by one. Needs XEN_GRAPHS on (the default).\n"
         "\n"
         "`1`  replay recorded step graphs\n"
         "`0`  plain launches (the default)\n"
         "\n"
         "Gives (1): + decode speed when the host CPU or its link is the bottleneck. On a fast host: the same.\n"
         "Takes (1): - ~42 ms the first time each step shape runs, - about 7.5 MiB per step graph per card (XEN_STEP_GRAPHS_MAX); the drafter's "
         "pass graphs (XEN_DRAFT_GRAPHS) drop to 72 so the total stays about the same.\n"
         "Output: the same greedy text, except with a trained bank and the adaptive depth on: the replays time differently, so the depth picks "
         "other step shapes at some steps, and the trained selection follows them (XEN_ADAPTIVE_DEPTH 0: the same).\n"
         "Note: not used with page-selected attention (XEN_ATTN_SELECT) or while XEN_QSA_SCORE_CHECK or XEN_QSA_PACK_CHECK is set.",
     .docs = "qwen35 (Qwen3.8-27B): replay the decode step as a recorded GPU graph (with `XEN_GRAPHS` on; flint always does). Off by "
        "default.<br><br>Gives: + decode speed when the CPU is the bottleneck: a step's ~2,000 kernel launches cost one replay. Measured with "
        "the server held to a quarter of one EPYC 7532 core: 98 / 177 / 251 -> 165 / 283 / 378 tok/s at 1 / 2 / 4 streams. On a fast host: the "
        "same as without.<br>Takes: - ~42 ms the first time each step shape runs (recorded once), - about 7.5 MiB per step graph per card "
        "(`XEN_STEP_GRAPHS_MAX`); the drafter's cap (`XEN_DRAFT_GRAPHS`) drops to 72 so the total stays the same.<br>Output: the same greedy "
        "text as without, measured up to 228K-token prompts (two documents in one request). With a trained bank (XEN_TRAINED_QSA_DELTA_DIR) and "
        "the adaptive depth on, the replays time differently, so the depth picks other step shapes at some steps, and the trained selection "
        "follows the shape: the text then differs from a run without graphs, repeatably (with XEN_ADAPTIVE_DEPTH 0 it is the same).<br>Not used "
        "with page-selected attention (XEN_ATTN_SELECT above 0) or while XEN_QSA_SCORE_CHECK or XEN_QSA_PACK_CHECK is set: those steps run "
        "without graphs."},
    {.key = "XEN_PREFILL_GRAPHS", .flag = "--prefill-graphs", .label = "Short prompts replay recorded graphs", .group = Group::numerics,
     .kind = Kind::toggle, .bind = bind<&serve::Options::prefill_graphs>(), .value_hint = "0|1", .needs = {Capability::layer_pipeline},
     .brief = "qwen38: a short prompt (under 128 tokens in one go, e.g. the next turn of a cached conversation) is read by replaying a recorded copy "
         "of its work on each card instead of starting it piece by piece. A prompt length is recorded the second time it comes (in any "
         "conversation; how long the conversation already is counts only in steps: up to 2K, 64K, then every 64K), and up to 32 are kept.\n"
         "\n"
         "`0`  off\n"
         "`1`  on\n"
         "\n"
         "Gives: + 1-2 ms per short prompt on two or four cards (2-5 %; nothing on one card).\n"
         "Takes: - 10-60 ms once per recorded length (the call that records it); it pays back only when the same lengths come again and again "
         "(benchmarks, fixed-size requests).\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_OWNER_ROWS", .flag = "--prefill-owner-rows", .label = "Two-card prompt rows by owner", .group = Group::numerics,
     .kind = Kind::toggle, .bind = bind<&serve::Options::prefill_owner_rows>(), .value_hint = "0|1", .needs = {Capability::layer_pipeline},
     .unsupported = Unsupported::refused, .default_note = "`1` for Qwen4 on two cards, else `0`",
     .brief = "qwen38 on two cards: a long prompt's rows are split between the two cards as four cards always split them. Each card mixes, routes and "
         "quantises only its own half of the rows (otherwise both cards repeat that work for every row), and the cards swap the results on the "
         "copy engine while the next part computes.\n"
         "\n"
         "Not set: on for Qwen4 on two cards (without `XEN_PREFILL_FETCH`), off for Flash-Next.\n"
         "`0`  off: both cards run every row\n"
         "`1`  on\n"
         "\n"
         "Gives: + prompt reading speed on two cards with Qwen4.\n"
         "Takes: - prompt reading speed on Qwen3.8 Flash-Next, where it is slower; it replaces the layer-ahead expert fetch (`XEN_PREFILL_FETCH` "
         "must be 0).\n"
         "Output: identical. Nothing to do on one card; four cards always run this way."},
    {.key = "XEN_PLE_READ_AHEAD", .flag = "--ple-read-ahead", .label = "N-gram table rows read ahead", .group = Group::numerics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::ple_read_ahead>(), .value_hint = "0|1", .needs = {Capability::layer_pipeline},
     .brief = "qwen38: the rows of the model's n-gram table that a prompt needs are read from the drive on a second reader while the cards compute: "
         "the next part of a long prompt while this one runs, and a part's own rows while its first layers run. Each distinct row is read once.\n"
         "\n"
         "`1`  on\n"
         "`0`  off: each part reads its rows when it reaches the n-gram layer\n"
         "\n"
         "Gives: + prompt reading speed on long prompts (the table reads no longer wait in line with the layers).\n"
         "Takes: - host RAM for two parts' rows and a second set of reader threads.\n"
         "Output: identical."},
    {.key = "XEN_PLE_DIR", .flag = "--ple-dir", .label = "N-gram table folder", .group = Group::numerics, .kind = Kind::path, .bounds = {.empty_ok = true},
     .names = kPleDirNames, .bind = bind<&serve::Options::ple_dir>(), .value_hint = "DIR", .needs = {Capability::layer_pipeline}, .path = PathRole::directory,
     .brief = "qwen38: a folder holding copies of the checkpoint's safetensors files that contain the n-gram (PLE) table. The table is read from "
         "there in place, a few rows per token, and never loaded.\n"
         "\n"
         "`empty`  the model's own folder\n"
         "`a folder`  those files from there (for example on an SSD when the model sits on a slower drive)\n"
         "\n"
         "Gives: + prompt reading and decode speed when the model's drive is slow at random reads.\n"
         "Takes: - disk space for the copies (Qwen4-35B-A3B FP8: 21 GB in 11 files).\n"
         "Output: the same."},
    {.key = "XEN_PLE_RAM", .flag = "--ple-ram", .label = "N-gram table in host RAM", .group = Group::numerics, .kind = Kind::toggle,
     .bind = bind<&serve::Options::ple_ram>(), .value_hint = "0|1", .needs = {Capability::layer_pipeline},
     .brief = "qwen38: the model's whole n-gram table is read into host RAM at load; every prompt and decode step copies its rows from "
         "memory instead of reading them from the drive.\n"
         "\n"
         "`1`  in RAM (the read-ahead is then off: nothing to read ahead)\n"
         "`0`  read from the drive as needed\n"
         "\n"
         "Gives: + prompt reading and decode speed when the table does not stay in the page cache (Qwen4-35B-A3B on one Arc Pro "
         "B65, int8 table in RAM vs BF16 on NVMe: prefill +71 %, decode +7 %).\n"
         "Takes: - host RAM for the whole table (int8: ~20 GiB for Qwen4-35B-A3B), held for the server's life. - load time to "
         "read it.\n"
         "Output: identical."},
    {.key = "XEN_QSA_PREFILL", .flag = "--qsa-prefill", .label = "Prompt attention kernel", .group = Group::numerics, .kind = Kind::choice,
     .bounds = {.choices = kQsaPrefillChoices}, .bind = bind<&serve::Options::qsa_prefill>(), .value_hint = "auto|simd|xmx", .needs = {Capability::qsa_prompt},
     .unsupported = Unsupported::refused, .output = Output::numerics, .moves_memory = true, .hidden = true,
     .brief = "qwen38: the kernel of the prompt's attention.\n"
         "\n"
         "`auto`  `xmx` where it is built for the card's shape, else `simd`\n"
         "`simd`  widens the stored KV to bf16 and multiplies in bf16\n"
         "`xmx`  multiplies the stored int8 / int4 KV codes on integer XMX (needs `XEN_KV` int8 or int8-v4 and 6, 8 or 12 query heads per KV "
         "head on a card, or `XEN_KV_SPLIT` tokens with one KV head and its 12: Qwen4 on one or two cards, Flash-Next on one, two or four; "
         "the server refuses it otherwise)\n"
         "\n"
         "Gives (xmx): + prompt reading speed.\n"
         "Takes (xmx): - VRAM for the queries' codes (allocated before the KV pool); its own rounding: not the same output as `simd`.\n"
         "Output: a numerics change with `xmx` (and `auto` where it takes `xmx`) against `simd`."},
    {.key = "XEN_QSA_PREFILL_ROWS", .flag = "--qsa-prefill-rows", .label = "Prompt attention rows per launch", .group = Group::numerics,
     .kind = Kind::integer, .bounds = {.lo = 64, .multiple_of = 64, .choices = kQsaPrefillRowsChoices, .words = kQsaPrefillRowsWords},
     .bind = bind_auto<&serve::Options::qsa_prefill_rows, serve::kQsaPrefillRowsAuto>(), .unit = "rows", .value_hint = "auto|N",
     .needs = {Capability::qsa_prompt}, .unsupported = Unsupported::refused, .moves_memory = true, .hidden = true,
     .brief = "qwen38: how many prompt rows one launch of the prompt's attention covers, a multiple of 64. More rows per launch start fewer kernels.\n"
         "\n"
         "`auto`  256 on `xmx` (its kernel needs many rows to fill the card), 64 on `simd`\n"
         "`64`  one launch per 64 rows\n"
         "\n"
         "Gives (more): + prompt reading speed.\n"
         "Takes (more): - VRAM for the attention's partial results (`simd`) or the queries' codes (`xmx`) of that many rows (allocated before the KV pool).\n"
         "Output: identical at any value."},
};

}  // namespace

std::span<const Setting> numerics() { return kEntries; }

}  // namespace xenithium::settings::entries
