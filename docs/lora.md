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

A published rank-32 adapter of Qwen3.8-27B that exercises every supported module is
[`muni501/Qwen3.8-27B-hermes-r32-lora`](https://huggingface.co/muni501/Qwen3.8-27B-hermes-r32-lora) (Apache-2.0, 638 MB,
512 F32 tensors: q / k / v / o on the 16 full-attention layers, gate / up / down on all 64).

## What is supported

| | |
|---|---|
| adapter type | plain LoRA (`peft_type` `LORA`), A / B stored as F32 |
| modules | `self_attn.{q,k,v,o}_proj` on the full-attention layers, `mlp.{gate,up,down}_proj` on every dense MLP |
| rank | any; padded to a multiple of 16 on the cards (the pad is zero) |
| scale | `lora_alpha / r` |

Refused at start, before the model loads, naming the config key or the tensor:

- `use_dora`, `use_rslora`, `bias` other than `none`, `lora_bias`, `modules_to_save`, a non-empty `rank_pattern` or
  `alpha_pattern`, `fan_in_fan_out`, `layer_replication`, `trainable_token_indices`;
- a tensor that is not a `lora_A` / `lora_B` weight of a decoder layer, or is not F32;
- a module without an adapter path here (a Gated DeltaNet projection, an embedding, the output layer), an attention
  module on a layer that has none, an A or B whose shape does not match the base Linear;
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
   and rotary, SwiGLU, the two-card sum).

Both GEMMs run on the engine's dense bf16 bodies: the decode body for a step's rows, the many-row body for a prompt
chunk.

With two cards each module follows its base matrix, so no card sends anything it did not send before:

| module | base matrix on a card | A on a card | B on a card | the delta lands in |
|---|---|---|---|---|
| q, k, v | its rows of q\|k\|v | whole `[r][hidden]` | its output rows `[n / C][r]` | the fp32 q\|k\|v row, at the section's offset |
| gate, up | its rows of gate\|up | whole `[r][hidden]` | `[inter / C][r]` | the fp32 gate\|up row |
| o, down | its input columns | its input columns `[r][in / C]` | whole `[hidden][r]` | the fp32 partial, before the two-card sum |

The row-split modules compute their own rows' delta from the whole input. The column-split ones add each card's share
to its partial; the sum the layer already makes adds the shares up.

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

## Extending

Adding a module, a model arch or an adapter variant: [skills/lora-adapter-support/SKILL.md](../skills/lora-adapter-support/SKILL.md)
is the step-by-step guide (written for coding agents, readable by people): where each piece goes, what must stay
true, the gates.
- The adapter was trained on the unquantized base and runs here on its int4 quantization: the delta is applied
  exactly, the base's quantization error stays what it is without the adapter.

<!-- Changed by khr0za. -->
