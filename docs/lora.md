# LoRA adapters

The server can load one standard **PEFT LoRA adapter** (`adapter_model.safetensors` + `adapter_config.json`) at start
and run it on top of the quantized checkpoint. The adapter is read, cut per card, packed and uploaded by the engine
itself; its low-rank deltas are added inside the model's own projections. Nothing is merged into the weights and the
checkpoint on disk is not touched.

- **Models:** the dense trunks: **qwen35** (Qwen3.8-27B) and **llama**. flint and qwen38 (Flash-Next) refuse the
  setting at start.
- **One adapter per server.** It is loaded at start and runs on every request; serving the base model again takes a
  restart without it.
- **Off by default.** Without the setting nothing is read, no VRAM is booked and no kernel is launched for it: the
  server's replies are byte-equal to a build without the feature.

## Use

```bash
# in the model's settings file, or the environment (scripts/start-server.sh expands ~)
XEN_LORA_ADAPTER=~/models/my-adapter

# or the flag
blueshift-server --lora ~/models/my-adapter ...
```

The launcher has the same setting under **Adapters**. The load prints one line for the adapter:

```
server: LoRA adapter my-adapter (base Qwen/Qwen3.8-27B): rank 32, scale 2, 256 matrices, 0.25 GiB per card; every request runs it
```

The base named there is the adapter's `base_model_name_or_path`: it must be the model your checkpoint was quantized
from. The engine does not check that for you, and an adapter trained on another fine-tune of the same family loads
and gives wrong replies.

A published rank-32 adapter of Qwen3.8-27B that exercises every attention and MLP module is
[`muni501/Qwen3.8-27B-hermes-r32-lora`](https://huggingface.co/muni501/Qwen3.8-27B-hermes-r32-lora) (Apache-2.0, 638 MB,
512 F32 tensors: q / k / v / o on the 16 full-attention layers, gate / up / down on all 64). An adapter trained with
PEFT's `all-linear` on this model also targets the Gated DeltaNet layers' four projections, which load too.

### The Looped-Qwen adapter as a plain LoRA

[`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (`v3.1/ckpt_200`,
MIT) is trained to run the core layers 24..39 again after a first, plain pass, with a gated workspace entry before the
second pass and a cross-pass mixer before each of its layers. In that checkpoint, at a second pass of two, the entry
gate is nearly closed (|tanh(g_state)| 0.015 on average, at most 0.07) and the mixers' weights are as small, so the
second pass starts close to where the first started and the adapter's effect is mostly its LoRA.
`scripts/lora/looped_qwen_to_lora.py` keeps that LoRA (the core LoRA as the second of two passes runs it, the coda LoRA
on layers 40..51) as a plain single-pass PEFT adapter, rank 16, on q / k / v / o, up / down and all four Gated DeltaNet
projections, and drops the rest of the loop. It reads the loop's settings from the checkpoint's `.json` and stops
without it:

```bash
python scripts/lora/looped_qwen_to_lora.py v3.1/ckpt_200.safetensors ~/models/looped-qwen-lora
blueshift-server --lora ~/models/looped-qwen-lora ...
```

The result approximates the looped model at one pass's cost; it is not the same function, and how closely its replies
follow the looped model's has not been measured here. Its cost is in [Cost](#cost).

## What is supported

| | |
|---|---|
| adapter type | plain LoRA (`peft_type` `LORA`), A / B stored as F32 |
| modules | `self_attn.{q,k,v,o}_proj` on the full-attention layers, `linear_attn.{in_proj_qkv,out_proj,in_proj_a,in_proj_b}` on the Gated DeltaNet layers, `mlp.{gate,up,down}_proj` on every dense MLP |
| rank | any; padded to a multiple of 16 on the cards (the pad is zero) |
| scale | `lora_alpha / r` |

Refused at start, before the model loads, naming the config key or the tensor:

- `use_dora`, `use_rslora`, `bias` other than `none`, `lora_bias`, `modules_to_save`, a non-empty `rank_pattern` or
  `alpha_pattern`, `fan_in_fan_out`, `layer_replication`, `trainable_token_indices`;
- a tensor that is not a `lora_A` / `lora_B` weight of a decoder layer, or is not F32;
- a module without an adapter path here (the Gated DeltaNet's `in_proj_z`, an embedding, the output layer), an
  attention module on a Gated DeltaNet layer or a Gated DeltaNet module on a full-attention layer, an A or B whose
  shape does not match the base Linear (`in_proj_qkv`'s B holds all three sections: 2 key widths + the value width);
- `--lora` on an arch without an adapter path.

The drafters (the MTP layer, DFlash 2, DSpine) are not adapted. Speculative decoding stays exact: every reply is the
adapted model's own, token for token; only the share of guesses that land can drop.

## How it works

At each adapted projection the adapter adds a low-rank delta to the base output:

```
out += scale · B·(A·x)          A [r][in], B [out][r]
```

1. `mid = A·x` in fp32, rounded to bf16 **once** (as the engine's activations are).
2. `delta = B·mid`, a bf16 GEMM with an fp32 sum.
3. `out += scale·delta`, into the projection's own fp32 output **before** the stage that consumes it (the q / k norms
   and rotary, the Gated DeltaNet's conv and recurrence, SwiGLU, the two-card sum).

Both GEMMs run on the engine's dense bf16 bodies: the decode body for a step's rows, the many-row body for a prompt
chunk.

With two cards each module follows its base matrix, so no card sends anything it did not send before:

| module | base matrix on a card | A on a card | B on a card | the delta lands in |
|---|---|---|---|---|
| q, k, v | its rows of q\|k\|v | whole `[r][hidden]` | its output rows `[n / C][r]` | the fp32 q\|k\|v row, at the section's offset |
| gate, up | its rows of gate\|up | whole `[r][hidden]` | `[inter / C][r]` | the fp32 gate\|up row |
| GDN `in_proj_qkv` (q, k, v) | its heads' rows of q\|k\|v\|z | whole `[r][hidden]` | its heads' rows of each section `[n / C][r]` | the fp32 q\|k\|v\|z row, at the section's offset |
| o, down, GDN `out_proj` | its input columns | its input columns `[r][in / C]` | whole `[hidden][r]` | the fp32 partial, before the two-card sum |
| GDN `in_proj_a`, `in_proj_b` | its value heads' rows `[vh / C][hidden]` | merged | merged | a copy of the card's rows, at load |

The row-split modules compute their own rows' delta from the whole input. `in_proj_qkv` is one A / B pair applied as its
three sections: the card's row holds the q, k and v of its own heads (then z, which has no adapter path), so each
section's delta takes B's rows of those heads and lands at the section's offset. The column-split ones add each card's
share to its partial; the sum the layer already makes adds the shares up.

`in_proj_a` and `in_proj_b` have no fp32 output: the Gated DeltaNet's core reads the two small matrices raw (two dots
per value head) inside its own kernel. Their delta is merged instead. At load the card's rows of the base matrix are
copied, each weight becomes `bf16(W + scale·B·A)` (the delta summed in fp32 in rank order, a zero delta keeps the
weight's bits) and the layer reads the copy. The result is the merged weight, rounded once to bf16 like the
checkpoint's own; nothing runs for it per step. The copies are booked with the adapter's weights: `[vh / C][hidden]`
bf16 per matrix and layer on each card (the 27B: 48 value heads by 5,120, 480 KiB on one card, 45 MiB for both
matrices on all 48 Gated DeltaNet layers; half of it on two).

That rounding is half a unit of the weight, not of the delta, so a small delta loses part of itself. The converted
Looped-Qwen adapter above changes these weights by 1.4-3 % of their size; merged into the checkpoint's bf16 rows, each
of its 42 deltas is off by 5.5-12 % of its own size (median 8 %; rounding A and B to bf16, as the low-rank path of the
other modules does, costs 0.2 %), and 6-16 % of the weights a delta touches keep their bits. On held-out text (licence
texts, Python source and the Vim manual, 16,668 positions, two cards, KL over each position's top 20) the whole
`in_proj_a` / `in_proj_b` delta moves the served model by KL 0.0026, so the rounding's share is an estimate of 0.0002 or
less (8 % of it), below the 0.0003 that a zero adapter's switched paths alone move it by. There is no unmerged twin in
the engine to measure it against directly.

Two things change on a load with an adapter, and only there:

- The MLP runs gate | up and SwiGLU as two launches instead of one fused kernel: the delta needs the fp32 gate | up.
- On two cards the prompt path sums its partials in one piece instead of sending the peer's rows ahead.

Both are part of the cost below. They also make a load with an adapter not bit-equal to the base model even when the
adapter's delta is zero (the delta kernel itself then adds exactly 0, which its gate checks bit for bit). Measured with an adapter whose B is all zero on every module, against the same server
without it, on 8 greedy requests (the number is the mean absolute difference of a token's log-probability over the
replies whose text is the same):

| | one card | two cards | the base alone, one card against two |
|---|---|---|---|
| Qwen3.8-27B | 7 replies byte-equal, one changes its text at token 10 | 7 replies byte-equal, one moves by 0.02 | 0.22, 3 texts change |
| llama (Nanbeige4.3-33B) | 0.10, one text changes | 0.07, no text changes | 0.09, 2 texts change |

## Cost

Measured on Arc Pro B70 cards with the shipped Qwen3.8-27B W4A16 settings (`qwen38-27b-intel`: 16 slots and the DSpine
drafter on two cards, 4 slots on one), the rank-32 adapter above on all seven projections, against the same server
without it. One greedy workload of short and long requests; the step time is the median over its decode steps.

| | one card | two cards |
|---|---|---|
| decode step | 34.8 → 38.8 ms (+12 %) | 19.8 → 22.4 ms (+13 %) |
| prompt reading, a 25,000-token prompt | 2,950 → 2,310 tok/s (−22 %) | 5,810 → 3,950 tok/s (−32 %) |
| VRAM per card (taken from the auto KV pool) | 0.70 GiB | 0.27 GiB |

Every drafted token the model checks runs through the deltas too, so the decode cost follows the rows of a step, not
the tokens of a reply.

With the Gated DeltaNet modules: the converted Looped-Qwen adapter above (rank 16, 168 matrices on layers 24..51, 84 of
them on Gated DeltaNet projections; 0.12 GiB per card on two cards, 0.22 GiB on one) with the `qwen38-27b` settings on
Arc Pro B70 cards, against the same server without it. Decode: the benchmark's decode and concurrency scenarios with
fixed-length replies, two loads each way (ranges). Prompt reading: the greedy workload's prompts, two loads each way on
two cards, one on one card.

| | one card | two cards |
|---|---|---|
| decode step, one stream | not measured | 20.6-20.8 → 22.4-22.5 ms (+8 %) |
| decode step, 6 streams | not measured | 28.1 → 30.0 ms (+7 %) |
| decode at 6 streams, per request | not measured | 112-115 → 105 tok/s (−7 %) |
| prompt reading, a 4,258-token prompt | 2,148-2,166 → 1,921 tok/s (−11 %) | 4,157-4,222 → 3,231-3,246 tok/s (−23 %) |
| prompt reading, a 16,672-token prompt | 2,022-2,034 → 1,819 tok/s (−10 %) | 3,964-4,023 → 3,133-3,150 tok/s (−21 %) |

Tokens per step stayed within the loads' spread at 6 streams (3.39-3.43 with the adapter, 3.44-3.58 without) and rose
at one stream (4.11-4.13 against 3.81-3.87), which kept one-stream decode level (179 against 177-180 tok/s) despite the
dearer step. That is the adapter's doing on this text, not the engine's: an adapter whose replies the drafter guesses
less well lowers it instead.

llama (Nanbeige4.3-33B, 65,536 context on one card and the shipped 262,144 on two, a synthetic rank-8 adapter on all
seven projections of its 52 layers): decode step 40.2 → 43.6 ms on one card and 21.7 → 24.0 ms on two; prompt reading
1,030 → 920 tok/s and 1,960 → 1,660 tok/s; 0.37 and 0.23 GiB per card.

## What is not established

- The gates prove the delta kernels against a host reference, every card's slice through them, and that one and two
  cards agree as closely with the adapter as without it. They do not prove the served model equals the same adapter
  merged into the unquantized weights: no reference with the adapter on the same quantized base has been run.
- llama is gated with synthetic adapters only (random and zero-delta; one and two cards agree as closely as the base
  does); no trained llama adapter has been served.
- Which of the paths an adapter load switches moves the bits of a zero-delta adapter was not isolated: the base
  model has not been run on those paths without an adapter.
- The Gated DeltaNet modules are gated like the others: every card's slice of `in_proj_qkv` and `out_proj` against
  the host reference, the merged `in_proj_a` / `in_proj_b` against `bf16(W + scale·B·A)`, a zero adapter bit for bit.
  With the converted Looped-Qwen adapter one card and two cards agree as closely as the base model does (KL 0.0029
  against 0.0034 on the held-out text above), so the two-card placement of the sections and the merged rows gives what
  the one-card one does. As for the other modules, no reference with the adapter on the same quantized base has been
  run, and the merged `in_proj_a` / `in_proj_b` have no exact twin in the engine (their error above is an estimate).

## Extending

Adding a module, a model arch or an adapter variant: [skills/lora-adapter-support/SKILL.md](../skills/lora-adapter-support/SKILL.md)
is the step-by-step guide (written for coding agents, readable by people): where each piece goes, what must stay
true, the gates.
- The adapter was trained on the unquantized base and runs here on its int4 quantization: the delta is applied
  exactly, the base's quantization error stays what it is without the adapter.

<!-- Changed by khr0za. -->
