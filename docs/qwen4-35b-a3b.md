# Qwen4-35B-A3B

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) is the Qwen4-Exp network that arch
`qwen38` serves for Qwen3.8-Flash-Next (`qwen4_exp`), at a smaller size and with its MTP layer in the checkpoint. It is
served by `qwen38` (`Config::Family::qwen4`, matched on `model_type` `qwen4_moe` / `qwen4_moe_text` or a `Qwen4Moe*`
architecture). Every dimension comes from `config.json`; Flash-Next's paths are unchanged.

| | Qwen4-35B-A3B |
|---|---|
| hidden / HC streams / HC low rank | 2048 / 4 / 256 (Flash-Next: 2560 / 4 / 320) |
| layers | 40: 10 QSA + 30 Gated DeltaNet |
| attention heads | 16 q / 2 kv x 256 (8 q heads per kv head; Flash-Next 12) |
| GDN heads | 16 k / 32 v x 128 |
| MoE | 256 experts, top-8, inter 512, a shared expert of 512 |
| n-gram table | 160,003,584 rows x 128, FP8 e4m3 with one scale |
| MTP layer | `mtp.*` in the checkpoint (`--mtp self`) |
| native positions | 1,048,576 (no YaRN) |

What the engine adds for it:

- **Config and checkpoint:** the `qwen4_moe` registry match, the FP8 `quantization_config` (`weight_block_size`
  [128, 128], e4m3), the per-expert FP8 tensors (`weight` + F32 `weight_scale_inv` per 128 x 128 block) and the
  `mtp.*` layer in the validator.
- **FP8 routed experts** (`kernels/moe/moe_fp8.hpp`): the e4m3 codes widened in the DPAS tile with their block scales
  (W8A16), for `moe_decode` and `moe_rows`, one card or expert TP (each card holds half of every expert). The trunk
  and the MTP layer's experts load from the same FP8 checkpoint. FP8 experts run without W4A8, without the rotated
  basis, without the CPU expert path and in steps of at most 64 rows (33-64 rows: on two cards, with `--step-rows 64`):
  the server refuses `--prefill-moe w4a8` / `w4a16-fast`, `--decode-moe w4a8` and wider steps with them, naming the
  setting.
- **Signed int8 routed experts** (`kernels/moe/moe_i8.hpp`, format `w8r1`): int8 codes with one fp32 scale per
  output row (`scale = max|row| / 127`), in the FP8 blob's sections and code order, for `moe_decode` and `moe_rows` on
  one card or expert TP. W8A16 widens the codes in the DPAS tile. The k range of gate / up is cut into 8 fixed parts
  that are added in one order, so a token's expert outputs keep their bits whatever shares its step or its prompt call.
  `--w8-expert-act int8` (`XEN_W8_EXPERT_ACT`) reads prompts on W8A8 instead: x and h as int8 per row and group,
  s8 x s8 DPAS into int32. The default `bf16` is the numerics. The other limits are the FP8 experts'.
- **Row tiers for both 8-bit formats:** a decode block of 1, 2 or 3-4 rows of an expert runs DPAS calls of 1, 2 or
  4 rows instead of 8 with the last row repeated. The same sums per row, so the same bits.
- **The hyper-connection register norm at hidden 2048** (rank 256) beside Flash-Next's 2560 instance.
- **QSA with 8 q heads per kv head** (one 8-row DPAS call per kv head), for decode, trees and the prefill tilings.
- **`--mtp self`**: the MTP layer from the model's own checkpoint.

## Checkpoints

| repo | size | experts | n-gram table |
|---|---:|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | 60.2 GB, 33 shards | FP8 e4m3, 128 x 128 block scales | FP8, 20.48 GB |
| `Qwen/Qwen4-35B-A3B` (BF16) | 113.6 GB, 51 files | fused BF16 `gate_up_proj` / `down_proj` | BF16, 41 GB |

- **The FP8 checkpoint loads as it is.** Its experts take 16.5 GB per card at TP2 (with the MTP layer), so two 24 GB
  cards leave a few GiB for the KV. It is the quality reference.
- **The int4 checkpoint** (sym int4 g128 experts, the format Flash-Next is served in) is baked from the BF16 one with
  `blueshift-bake`: 7.73 GiB of experts per card at TP2, so every expert stays in VRAM next to a large KV pool.
- **The int8 checkpoint** (signed int8 experts with a scale per output row) is baked from the BF16 one, round to
  nearest, no calibration: 15.10 GiB of experts per card at TP2 (1,583,104 bytes per card and expert), 0.09 GiB more
  than FP8's blobs. `SRC` is the BF16 folder, `OUT` the new model folder:

  ```
  blueshift-bake rtn --src SRC --out OUT --bits 8                # experts-LNN.safetensors, experts-mtp.safetensors
  blueshift-bake ple --src SRC --out OUT/ple                     # the n-gram table as int8 rows
  blueshift-bake assemble --src SRC --out OUT --ple OUT/ple --expert-bits 8
  blueshift-bake pack-native --model OUT --out OUT/native        # experts-LNN.w8r1.tp2: the load reads them as they are
  ```
- **A ready-to-run int4 checkpoint** in that layout (AutoRound-tuned W4A16 experts, BF16 trunk, int8 n-gram rows,
  the MTP layer's experts) is published as
  [`Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound`](https://huggingface.co/Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound):
  download it and pass the folder to `--model`.
- Both ship the tokenizer as `tiktoken.model` at the top and as a conventional `tokenizer.json` (with its
  `chat_template.jinja`) under `tokenizer-compat/`, which the tokenizer loader falls back to.
- Neither has a per-layer `input_layernorm` or a final `norm`: the hyper-connections' `hc_norm` takes their place,
  and the final mixer feeds the untied `lm_head` directly.

Totals of the FP8 checkpoint, by tensor category:

| category | GiB |
|---|---:|
| routed experts (FP8 + scales) | 30.01 |
| n-gram table (FP8) | 19.07 |
| GDN (30 layers) | 1.88 |
| lm_head / embed_tokens | 0.95 / 0.95 |
| MTP layer (its experts are 805 MB of it) | 0.85 |
| vision | 0.83 |
| hyper-connections | 0.64 |
| attention q/k/v/o | 0.51 |
| shared experts, routers, indexer, PLE projections | 0.34 |
| **total** | **56.03** |

## The network, as `qwen38` runs it

- **Hyper-connections:** 4 streams of 2048. Each sublayer has its own mixer (`hc_norm` per 2048 group, a 256-rank
  `down` / `up` pair and a 4-row `inj`); 2 x 40 + 1 = 81 mixers per token.
- **n-gram PLE** (`layers.1.ple.*`, before layer 1's attention mixer): 16 heads (8 bigram, 8 trigram) over primes
  after 10,000,000, 16 random 128-byte rows per token from the table, read in place (`model/row_reader.hpp`).
- **Gated DeltaNet** (30 layers): split `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b`, 16 k / 32 v heads,
  the sigmoid output gate (`output_gate_type`). 16 v heads per card at TP2.
- **QSA** (10 layers): 16 q / 2 kv heads x 256 with the per-head gate, partial rope (64 of 256 dims, theta 1e7), the
  built-in indexer (4 + 1 heads x 128, blocks of 4, the top 512 blocks plus the open block). With 2,048 tokens or
  fewer every block is selected. One kv head per card at TP2.
- **MoE:** softmax router over 256 experts, top 8 renormalised, SwiGLU inter 512, plus the sigmoid-gated shared expert.
- **MTP:** `fc_embedding` / `fc_hidden` with their norms, one QSA + MoE decoder layer with its own mixers and final
  mixer, the target's embedding and `lm_head`. It keeps its own KV and indexer cache.
- **Vision:** the Qwen3-VL-style tower (27 x 1152), merger out 2048, no deepstack.

## Tokenizer, chat format and tool calls

- `Tokenizer::load` falls back to `tokenizer-compat/tokenizer.json`. Its vocabulary is `tiktoken.model`'s, and its
  split pattern is the Qwen3.5 one the loader already implements.
- Qwen4's encoder renders a conversation as segments: protocol scaffolding is tokenized with special tokens, message
  data without them (a user who types `<think>` gets its BPE pieces). A checkpoint with `model_type` `qwen4_moe` gets
  the built-in Qwen4 renderer (`template_qwen4.cpp`), and the server tokenizes its prompt segment by segment
  (`Tokenizer::encode_data` for data). `--chat-template jinja` renders `tokenizer-compat/chat_template.jinja`.
- The system turn carries `Reasoning effort is set to {xhigh|high|low}.`; `reasoning_effort: "off"` pre-fills
  `<think></think>` and starts the parser after it. `preserve_thinking` is on by default. `--thinking off`
  (`XEN_THINKING`) gives requests that send neither `enable_thinking` nor `reasoning_effort` the `off` form.
- Tool calls are qwen3_coder XML, parsed by `qwen3_xml` with the arguments read as the checkpoint's `Qwen4Detector`
  reads them (each value typed by the schema's first type).

## Serving

Presets: `models/presets/qwen4-35b-a3b.env` (the int4 checkpoint at `~/models/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound`,
the folder the ready-to-run download makes; for a checkpoint baked elsewhere point `XEN_MODEL` at it),
`qwen4-35b-a3b.tp2.env` (two cards) and `qwen4-35b-a3b.tp1.env` (one card, `XEN_Q38_TP=1`). A settings file of another
name whose `XEN_MODEL` names the same folder (one named after the folder) offers these presets too. The two-card
preset drafts
with the DFlash 2 block drafter at `~/models/Qwen4-35B-A3B-DFlash2`, reading the attention's input
(`XEN_DRAFTER_FEATURE=attention-input`, the input it was trained on); without that folder set `XEN_DRAFTER_MODEL=` and
`XEN_MTP=self` to draft with the checkpoint's own MTP layer.

On one card every expert fits in VRAM (15.5 GiB of int4 blobs); the one-card preset gives the KV pool 1,048,576 tokens
(4 slots of the full context) instead, so about 2,000 experts, the least used by the hot ranking, stay in pinned host
RAM (`XEN_HOT` sets the count by hand). Until the pool fills they are lent back into its free pages. Once the pool is
full a cold expert is read over PCIe in place: decode then pays about 0.12 ms per cold expert a step needs.

```
./build/blueshift-server --model ~/models/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound --tp 2 --mtp self --kv int8-v4 ...
./build/blueshift-server --model ~/models/qwen4-35b-a3b-fp8 --tp 2 --mtp self ...      # FP8 as published
./build/blueshift-server --model ~/models/qwen4-35b-a3b-int8 --tp 2 --w8-expert-act int8 ...   # int8 experts, prompts on W8A8
```

KV per token per card at TP2 (11 QSA layers with the MTP layer, bf16 indexer cache):

| `--kv` | bytes / token / card | tokens in 11 GiB |
|---|---:|---:|
| `bf16` | 11,968 | 0.99 M |
| `int8` | 6,424 | 1.84 M |
| `int8-v4` | 5,148 | 2.29 M |

The GDN state adds about 32 MB per slot per card.

The n-gram table is read in place, 16 random rows per token. On a drive that is slow at random reads, keep a copy of
the safetensors files that hold it (`model-00001` .. `model-00011-of-00033` in the FP8 checkpoint, 21 GB) on an SSD
and pass that folder as `--ple-dir`.

## Gates

| gate | what it checks |
|---|---|
| `xenithium-test-head` | the HC register norm and combine at 2048 / 256 against the host, beside 2560 / 320 |
| `xenithium-test-ple` | the PLE block at Qwen4's dims |
| `xenithium-test-gdn` | 16 / 32 heads, the TP2 card dims, segments, 8-row trees and rows |
| `xenithium-test-moe` | 256 experts, top-8, inter 512: one card, TP, rows, W4A8, rotated |
| `xenithium-test-moe-fp8` | the FP8 and the int8 expert kernels bit-exact against their host references with their rounding points (decode and rows, one card and each TP2 half, every finite FP8 code), the MoE block end to end on synthetic banks and, with `XEN_FP8_CKPT=DIR`, a real layer's and the MTP layer's experts, W8A8 against its reference, and a token's expert outputs bit-identical over steps of 1-64 rows and prompt calls of 1-37 rows |
| `xenithium-test-moe-i8-host` | host: the int8 quantiser, the two-card blob (bytes, 1,583,104 per card and expert, 15.10 GiB per card), the W8A16 reference against the fp32 weights, the W8A8 reference against W8A16 |
| `xenithium-test-qsa` | group 8 against the host references (decode, trees, prefill tilings) over int8, bf16 and int8-v4, Flash-Next's 12 / 6 digests unchanged |
| `xenithium-test-chat`, `xenithium-test-tokenizer` | the renderer, tokenizer and parser against the checkpoint's own encoder and detector (`tests/data/*_qwen4.json`) |

<!-- Changed by khr0za. -->
