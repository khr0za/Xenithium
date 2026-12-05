# Qwen4-35B-A3B on one Intel Arc Pro B70

This branch (`qwen4-35b-a3b-b70`) runs [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (HF
`qwen4_moe`) on the `qwen38` arch, on one Arc Pro B70 (32 GB). Qwen4-35B-A3B is a smaller copy of the
Qwen3.8-Flash-Next layout: 40 layers (30 Gated DeltaNet, 10 QSA full attention), hidden 2048, hyper-connections
(4 streams), 256 experts per layer (top 8) plus a shared expert, a PLE n-gram table and one MTP layer. All 10,240
int4 experts fit on one card, so the decode needs no CPU expert pool.

## What the branch adds

On top of upstream `ac916e7` (the doc commits not counted):

1. Our integration head (squashed): the B70 work that the port builds on (Qwen3.8 decode and spec-decode changes,
   bounded GPU waits, pinned dependency install, and the upstream commits up to 5b6c031 that we took over).
2. The Qwen4-35B-A3B port:
   - the arch match for `qwen4_moe`, QSA with 8 q heads per KV head, and the bake's expert shapes read from the
     checkpoint (they were fixed to Flash-Next's);
   - decode fast paths for its shapes, on by default for `qwen4_moe` (`=0` turns one off): `XEN_HC_REG2048`
     (hyper-connection norm in registers at hidden 2048), `XEN_MOE_FULL256` (the 256-expert full route),
     `XEN_MOE_GEMV1` (the 1-row MoE step in 3 launches). All three give the same bits as the generic paths;
     together the 1-row decode step goes from 7.17 to 6.90 ms;
   - DFlash 2 drafter support: causal drafting, and the drafter's target tap = the attention-mixer output of layer
     t + 1 (the drafter was trained on it: pooled acceptance 3.13 with the stream mean, 4.25 with the mixer tap);
   - the detokenizer keeps Qwen4's special chat markup (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`),
     so with thinking on the server splits reasoning and content;
   - a model preset: `models/presets/qwen4-35b-a3b.env`.
3. Faster long prefill: `XEN_QSA_PFSEL` (the QSA block score and top-k select of each prompt batch read the keys
   once). The fourth commit turns it on by default for `qwen4_moe`. Same greedy text; decode does not change.
4. Faster prefill at all prompt lengths (four commits; the last one turns both switches on by default for
   `qwen4_moe`, `=0` turns one off). Both give the same bits as the paths that they replace (greedy text identical;
   fed-check logits byte-identical for `XEN_PF_MOE2`):
   - `XEN_PF_MOE2`: the prefill MoE block kernels (gate||up and down) now also run at one card's expert width 512.
     Before, only 16-row segment kernels ran there. gate||up runs as 2 x 16 threads, prefetches the next group's
     int4 tiles to L1 and widens int4 with SWAR. MoE per 4,096-row chunk: 199.5 to 142.4 ms.
   - `XEN_PF_ATTN2=1`: QSA prefill rows at positions up to 2,050 (where the top-k select keeps all keys) run as
     dense flash attention, with K/V staged once per 16 rows, and the merge then joins them with the selected-key
     rows. Attention of the first 4,096-row chunk: 127.7 to 94.4 ms. Modes 2 and 3 (flash attention over the
     selected keys) are faster but change the bits, so they stay off.
   The techniques come from urakozz's
   [intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) (its docs and its profile:
   dense attention for the short rows, a gather-free MoE gate||up kernel). The code is our own; none of its code
   was used.

## Build

As in the README:

```bash
scripts/build-host.sh xenithium-server xenithium-bake
```

## Make the int4 file

Download the original BF16 checkpoint (about 114 GB) to `~/models/Qwen4-35B-A3B`. The bake runs on the CPU (no GPU)
and writes about 42 GB: int4 experts (RTN, group 128, symmetric), a BF16 trunk (int8 plans are made at load), the
int8 PLE table (20.5 GB, kept in host RAM at run time) and the MTP drafter.

```bash
source scripts/oneapi-env.sh
export ONEAPI_DEVICE_SELECTOR=opencl:cpu
S=~/models/Qwen4-35B-A3B; O=~/models/qwen4-35b-a3b-rtn
build/xenithium-bake rtn --src $S --out $O --threads 16
build/xenithium-bake ple --src $S --out $O-ple --threads 16
build/xenithium-bake assemble --src $S --out $O --ple $O-ple --native 0 --bake rtn
cp $S/tokenizer-compat/* $O/          # the chat template and tokenizer files
build/xenithium-bake mtp --src $S --out $O-mtp --rotate 0 --threads 16
```

For MTP with the server's draft vocabulary (faster than the bake's int2 draft head), use a copy of `$O-mtp` without
`draft-head.safetensors` (symlinks are enough).

The host needs about 60 GB of free RAM at run time (the PLE table plus the server).

## Run

```bash
export XEN_MODEL_ENV=models/presets/qwen4-35b-a3b.env
# spec decode off
XEN_DRAFTER=0 scripts/start-server.sh
# MTP (draft vocabulary 98304, the server default)
XEN_DRAFTER=1 XEN_MTP=~/models/qwen4-35b-a3b-rtn-mtp-v scripts/start-server.sh
# DFlash 2 (drafter: RadixArk/Qwen4-35B-A3B-Dflash2): the best single-call speed
XEN_DRAFTER=1 XEN_DRAFTER_MODEL=~/models/Qwen4-35B-A3B-DFlash2 XEN_DRAFTER_TREE=7 XEN_DRAFTER_CUT=0 \
  XEN_DRAFTER_INT4=1 XEN_DRAFT_VOCAB=98304 XEN_LOOKUP=0 scripts/start-server.sh
```

Thinking off: `chat_template_kwargs: {"enable_thinking": false}`. With thinking on, the reasoning is in the reply's
`reasoning` field.

## Speed (one Arc Pro B70, TP1)

4K-token prompt, 512 tokens out, 1 call, greedy, thinking off. Decode tok/s per call; end-to-end tok/s includes the
prompt read; mean W = the card over the row; tok/J = end-to-end tok/s / mean W.

Card power cap 275 W, and the same rows at 200 W (2026-12-04, build 78ba270 of this branch, the int4 file above):

| Spec | Cap | Decode tok/s | End-to-end tok/s | Mean W | tok/J |
|---|---|---|---|---|---|
| off | 275 W | 140.6 | 121.3 | 201 | 0.604 |
| MTP | 275 W | 183.6 | 150.8 | 213 | 0.708 |
| DFlash 2 | 275 W | 202.0 | 164.0 | 219 | 0.748 |
| off | 200 W | 140.4 | 119.7 | 192 | 0.625 |
| MTP | 200 W | 179.3 | 144.7 | 196 | 0.739 |
| DFlash 2 | 200 W | 198.7 | 159.3 | 199 | 0.800 |

For reference, llama.cpp SYCL with the ggml-org Q4_K_M file on the same card: 10.8 tok/s spec off (stock b12973),
90.3 tok/s with our SYCL kernel changes. On a chat corpus (sampled, 1 call) DFlash 2 gives 322.9 tok/s against 143.7
spec off; at 8 calls MTP gives the most (612 tok/s total).

Quality: a fed-token check against the BF16 model (top-1 506 of 512 the same); GSM8K 50 questions, 8-shot: 48/50
with spec off, MTP and DFlash 2, and the full texts of MTP and DFlash 2 are the same as spec off (50/50). Against the
BF16 model on wiki text the int4 file has KL 0.081 and top-1 88.7 %, and on code KL 0.033-0.034 (llama.cpp Q4_K_M:
wiki KL 0.072, top-1 88.8 %). These numbers used the test tool's default int8 KV cache. With the int8-v4 KV cache
that the server uses (`xenithium-probe --kv-v4 1`, build ff37584, prefill rows): wiki KL 0.0841, top-1 88.62 %;
code KL 0.0353, top-1 93.35 %. A quality gate must pass `--kv-v4 1` to test the served KV cache.

Long prompts, 1 call, 512 out, 275 W, default int8 KV; the full 1M context fits on the one card. Before = build
78ba270, after = with `XEN_QSA_PFSEL` (the rows ran back to back):

| Prompt | Decode tok/s, spec off / DFlash 2 | Prompt tok/s, before -> after | Time to first token, before -> after |
|---|---|---|---|
| 4K | 140.5 / 205.1 | 6,430 -> 6,432 | 0.6 s -> 0.6 s |
| 32K | 135.7 / 192.5 | 6,010 -> 6,062 | 5.5 s -> 5.4 s |
| 128K | 131.5 / 188.8 | 5,468 -> 5,689 | 24.0 s -> 23.0 s |
| 512K | 120.3 / 187.2 | 3,826 -> 5,018 | 137 s -> 105 s |
| 1M (1,047,556 tokens) | 111.1 / 166.9 | 2,384 -> 4,465 | 439 s -> 235 s |

Faster prefill at all lengths (the fourth group of commits above: `XEN_PF_MOE2` and `XEN_PF_ATTN2=1`). Before =
0a00c7a, after = this branch's head. 1 call, 512 out, greedy, 275 W, context 1,048,576 for every row. For each size
and spec the before and after rows ran back to back; the whole set ran twice (rep 1, rep 2), 2026-12-05. Gain =
after / before - 1 of the prompt tok/s (calculated). Our prompt tok/s moved by up to 11 % between sessions, so
compare only rows that ran together:

| Prompt | Spec | Rep | Prompt tok/s | Gain (calculated) | TTFT s | Decode tok/s | E2E tok/s | Mean W | tok/J |
|---|---|---|---|---|---|---|---|---|---|
| 4K | off | 1 | 6,430 -> 7,412 | +15.3 % | 0.64 -> 0.55 | 140.4 -> 140.2 | 119.6 -> 121.9 | 201 -> 202 | 0.594 -> 0.603 |
| 4K | off | 2 | 6,329 -> 7,439 | +17.5 % | 0.65 -> 0.55 | 140.0 -> 140.5 | 119.1 -> 122.2 | 202 -> 201 | 0.590 -> 0.609 |
| 4K | DFlash 2 | 1 | 6,292 -> 7,409 | +17.8 % | 0.65 -> 0.55 | 205.0 -> 205.1 | 163.1 -> 167.9 | 218 -> 216 | 0.747 -> 0.776 |
| 4K | DFlash 2 | 2 | 6,324 -> 7,394 | +16.9 % | 0.65 -> 0.55 | 204.8 -> 205.2 | 163.1 -> 167.9 | 218 -> 216 | 0.747 -> 0.777 |
| 32K | off | 1 | 6,053 -> 6,660 | +10.0 % | 5.41 -> 4.92 | 135.6 -> 135.4 | 55.8 -> 58.9 | 235 -> 232 | 0.237 -> 0.254 |
| 32K | off | 2 | 5,991 -> 6,662 | +11.2 % | 5.47 -> 4.92 | 135.0 -> 135.4 | 55.3 -> 58.9 | 237 -> 235 | 0.234 -> 0.251 |
| 32K | DFlash 2 | 1 | 5,979 -> 6,659 | +11.4 % | 5.48 -> 4.92 | 186.2 -> 188.6 | 62.2 -> 67.1 | 247 -> 248 | 0.252 -> 0.270 |
| 32K | DFlash 2 | 2 | 6,010 -> 6,637 | +10.4 % | 5.45 -> 4.94 | 187.9 -> 188.3 | 62.7 -> 66.9 | 247 -> 248 | 0.253 -> 0.270 |
| 128K | off | 1 | 5,668 -> 6,185 | +9.1 % | 23.12 -> 21.19 | 131.5 -> 131.1 | 19.0 -> 20.4 | 255 -> 253 | 0.074 -> 0.081 |
| 128K | off | 2 | 5,633 -> 6,188 | +9.9 % | 23.27 -> 21.18 | 131.0 -> 131.5 | 18.8 -> 20.4 | 255 -> 253 | 0.074 -> 0.081 |
| 128K | DFlash 2 | 1 | 5,648 -> 6,172 | +9.3 % | 23.21 -> 21.24 | 183.5 -> 192.9 | 19.7 -> 21.4 | 261 -> 262 | 0.075 -> 0.082 |
| 128K | DFlash 2 | 2 | 5,659 -> 6,150 | +8.7 % | 23.16 -> 21.31 | 192.7 -> 187.9 | 19.8 -> 21.3 | 264 -> 259 | 0.075 -> 0.082 |
| 512K | off | 1 | 5,004 -> 5,389 | +7.7 % | 104.77 -> 97.29 | 120.1 -> 120.0 | 4.7 -> 5.0 | 263 -> 260 | 0.018 -> 0.019 |
| 512K | off | 2 | 4,975 -> 5,396 | +8.5 % | 105.39 -> 97.16 | 119.9 -> 120.2 | 4.7 -> 5.0 | 262 -> 260 | 0.018 -> 0.019 |
| 1M | off | 1 | 4,447 -> 4,742 | +6.6 % | 235.55 -> 220.91 | 110.8 -> 110.7 | 2.1 -> 2.3 | 263 -> 259 | 0.008 -> 0.009 |
| 1M | off | 2 | 4,451 -> 4,759 | +6.9 % | 235.33 -> 220.13 | 111.0 -> 110.9 | 2.1 -> 2.3 | 263 -> 259 | 0.008 -> 0.009 |
| 1M | DFlash 2 | 1 | 4,449 -> 4,730 | +6.3 % | 235.44 -> 221.46 | 169.6 -> 166.7 | 2.1 -> 2.3 | 265 -> 261 | 0.008 -> 0.009 |
| 1M | DFlash 2 | 2 | 4,450 -> 4,732 | +6.3 % | 235.40 -> 221.37 | 168.1 -> 169.3 | 2.1 -> 2.3 | 265 -> 261 | 0.008 -> 0.009 |

Gate: the greedy text is the same before and after at every size, with spec off and with DFlash 2, in both reps
(and the DFlash 2 text is the same as the spec-off text). GSM8K 50 questions, 8-shot: 48/50 before and after, with
spec off and with DFlash 2. Fed-token check against the BF16 model: top-1 506 of 512 before and after, and the logits
files are byte-identical. That check used the test tool's int8 KV cache, where `XEN_PF_ATTN2` does not run (it needs
int8-v4), so it proves the bits for `XEN_PF_MOE2` only; for `XEN_PF_ATTN2=1` the proof is the server's greedy text.
test_moe and test_qsa: 0 failures (on each part's own branch). Decode does not change.
DFlash 2 at 512K was not measured in this set.
