# Recommended settings: Qwen4-35B-A3B (W4A16 AutoRound, two cards)

These are the fastest settings we measured for the int4 checkpoint `Qwen4-35B-A3B-Abliterated-W4A16-AutoRound` (arch
qwen38) on two Arc Pro B70s (32 GB each), with the commands that start them. The settings we compared and the ones we
rejected are at the end. The model itself is described in [Qwen4-35B-A3B](../qwen4-35b-a3b.md); every switch is
described in [server-env](../server-env.md), and the launcher shows the same switches ([launcher](../launcher.md)).

## Before the first start

Build the server (and the launcher, for the interactive menu and the web console):

```sh
scripts/build-host.sh blueshift-server
scripts/build-host.sh blueshift-launch
```

Download the checkpoint and the DFlash 2 drafter into the models folder (`~/models` unless `MODELS_DIR` is set):

```sh
scripts/download-model.sh Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound Qwen4-35B-A3B-Abliterated-W4A16-AutoRound
scripts/download-model.sh RadixArk/Qwen4-35B-A3B-Dflash2 Qwen4-35B-A3B-DFlash2
```

## Pick a start

| you want | command |
|---|---|
| the shipped preset, two cards | `XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh` |
| the fastest setup measured here | save the block in the next section as this setup's settings file ([per-setup settings files](../server-env.md#per-setup-settings-files)), then `XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh` |
| the interactive launcher (pick a model, edit settings, launch, watch) | `scripts/launch.sh` |
| the web console | `scripts/console.sh start`, then `scripts/console.sh token` for the sign-in token |

Anything you put in front of the command overrides the file for that run, for example
`XEN_SLOTS=8 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh`.

The shipped preset (`models/presets/qwen4-35b-a3b.tp2.env`) is not the measured setup: it uses a 262,144-token context,
the auto-sized KV pool and the default 0.25 GiB reserve. The block below replaces it, so it lists every setting the measured
run used, not only the ones that differ.

## The fastest two-card setup

Save this as the two-card settings file of this model, named after the model and its card count (see
[per-setup settings files](../server-env.md#per-setup-settings-files)). Your file replaces the shipped preset of the same
name. The model's own settings file keeps `XEN_MODEL`, `XEN_SERVED_NAME` and `XEN_Q38_TP=2`, so the served model name
stays `qwen4-35b-a3b` unless you set `XEN_SERVED_NAME` yourself.

```sh
XEN_ADAPTIVE_DEPTH=1
XEN_ATTN_SELECT=0
XEN_ATTN_TAIL=2
XEN_CHAT_TEMPLATE=auto
XEN_CONF_ROWS=1
XEN_CONTEXT=524288
XEN_DECODE_ATTN=auto
XEN_DECODE_MOE=w4a16
XEN_DECODE_W4=exact
XEN_DRAFTER=1
XEN_DRAFTER_CUT=0.02
XEN_DRAFTER_DEFER=64
XEN_DRAFTER_FEATURE=attention-input
XEN_DRAFTER_INT4=1
XEN_DRAFTER_MODEL=~/models/Qwen4-35B-A3B-DFlash2
XEN_DRAFTER_MTP_FROM=9
XEN_DRAFTER_TREE=7
XEN_DRAFTER_TREE_NOISE=auto
XEN_DRAFTER_TREE_SEQS=2
XEN_DRAFTER_TREE_WIDE=15
XEN_DRAFTER_WIDE=7
XEN_DRAFT_HEAD=auto
XEN_DRAFT_VOCAB=98304
XEN_EXPERT_EXCHANGE=on
XEN_GDN_W4=int8
XEN_GRAPHS=1
XEN_HOT_RANK=auto
XEN_KV=int8-v4
XEN_KV_LEND=on
XEN_KV_LEND_GRACE_S=60
XEN_KV_LEND_KEEP=32768
XEN_KV_LEND_PARK_S=3600
XEN_KV_LEND_PRESSURE=kv
XEN_KV_POOL_TOKENS=auto
XEN_KV_SPLIT=heads
XEN_LAUNCH_PROFILE=auto
XEN_LM_HEAD=auto
XEN_LM_HEAD_TILES=32
XEN_LOOKUP=4
XEN_MAX_QUEUE=0
XEN_MOE_CPU=off
XEN_MOE_CPU_MIN_COLD=2
XEN_MOE_CPU_MIN_ROWS=1
XEN_MOE_CPU_PCT=70
XEN_MOE_CPU_THREADS=8
XEN_MOE_CPU_TIMEOUT_MS=500
XEN_MTP_DEPTH=3
XEN_PC_MARK_LAST=1
XEN_PC_SLOT_RESERVE=1
XEN_PLE_READ_AHEAD=1
XEN_PREFILL_A8_BODY=auto
XEN_PREFILL_ATTN=auto
XEN_PREFILL_CHUNK=4096
XEN_PREFILL_COLD_STAGE=128
XEN_PREFILL_DENSE=w8a8-row
XEN_PREFILL_FETCH=0
XEN_PREFILL_GEMM=onednn
XEN_PREFILL_GEMM_ROWS=1024
XEN_PREFILL_GRAPHS=0
XEN_PREFILL_MERGE=16
XEN_PREFILL_MOE=w4a8
XEN_PREFILL_OWNER_ROWS=1
XEN_PREFILL_PART_MS=-1
XEN_PREFILL_SELECT=0
XEN_PREFILL_SHORT=32
XEN_PREFILL_STALL_MS=100
XEN_PREFILL_W4=a8
XEN_PREFILL_WIRE=auto
XEN_PREFIX_CACHE=1
XEN_PREFIX_CACHE_GIB=8
XEN_PREFIX_LIVE=0
XEN_PREFIX_MARK_MIN=1024
XEN_QSA_PREFILL=xmx
XEN_QSA_PREFILL_ROWS=256
XEN_QUEUE_AGING=10
XEN_QUEUE_POLICY=fifo
XEN_QUEUE_TIMEOUT=0
XEN_RESERVE=0.25
XEN_SAMPLE_THREADS=4
XEN_SEG_ROWS=16
XEN_SELECT_HEADS=auto
XEN_SLOTS=16
XEN_STEP_ROWS=32
XEN_THINKING=auto
XEN_THREADS=16
XEN_UNEQUAL_SEGMENTS=1
XEN_VISION=0
XEN_W4_ITEMS=1024
XEN_WARMUP=1
XEN_WIRE=bf16
XEN_YARN_TIERS=on
```

What the choices here do, where they differ from the shipped preset:

| setting | value | why |
|---|---|---|
| `XEN_CONTEXT` | `524288` | One request may grow to 512K tokens. Past the trained 262,144 tokens YaRN turns on per request, so shorter requests keep the trained numerics. |
| `XEN_KV_POOL_TOKENS` | `auto` | The pool takes the VRAM left after weights, drafter, graphs and `XEN_RESERVE`: about 4.17M tokens on two B70s with this setup. |
| `XEN_RESERVE` | `0.25` | GiB per card kept free. The preset uses 3. |
| `XEN_KV` | `int8-v4` | Stores V in 4 bits, rotated; about 1.3x the tokens of `int8`. |
| `XEN_STEP_ROWS` | `32` | A decode step checks up to 32 rows. The run with the highest total throughput at 8 to 16 streams used this value (see the comparison below). |
| `XEN_PREFILL_CHUNK` | `4096` | Prompt tokens per prefill call. For one or two users, `8192` reads long prompts faster (FP8 on two B70s at 150 W: 16K prompt 9,319 tok/s against 8,850), but the KV limit falls from 842,560 to 667,392 tokens and the prefix cache keeps fewer resume points. |
| `XEN_VISION` | `0` | No image encoder: its VRAM would come from the hot experts. Set `1` for images in requests. |
| `XEN_MOE_CPU` | `off` | Every expert fits in VRAM on two cards at this KV pool: no CPU expert path. |
| `XEN_PREFIX_MARK_MIN` | `1024` | Prompts from 1,024 tokens are marked where the reply starts, so the next turn resumes there. |
| `XEN_SAMPLE_THREADS` | `4` | CPU threads that pick the next tokens. |

Checks before you use it:

```sh
SERVE_DRY_RUN=1 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh   # prints the full command, starts nothing
SERVE_PLAN=1 XEN_MODEL_ENV=qwen4-35b-a3b scripts/start-server.sh     # memory plan; exit 2 when it does not fit
```

Once it is up:

```sh
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
```

Stop the server with `pkill -INT -x blueshift-serve`. Stopping the web console (`scripts/console.sh stop`) does not stop a
model server it started.

## What it measures

Two Arc Pro B70s (32 GB each), the server's standard benchmark suite (seed 1, sampling T 0.70 / top-p 0.95 / top-k 20,
thinking default). Measured on engine build 2b82972 with local changes, oneAPI 2026.2.0, with the block above:

| streams | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| decode tok/s per stream | 366 | 331 | 227 | 148 | 86.1 |
| total tok/s (decode + prompts) | 365 | 568 | 801 | 992 | 1,228 |
| tokens per speculative step | 2.78 | 3.99 | 2.86 | 2.79 | 1.83 |

Benchmark mix: 424 tok/s decode (the weighted mean of the categories), agentic mix 405 tok/s. Per category, the
highest is math at 593 tok/s and the lowest prose at 293 tok/s. Answer quality: 33 of 34 (97.1 %); the miss is a
letter-reversal item ("enigne" for "engine").

Prompt processing, one prompt at a time, prefix cache defeated: 2K tokens 11,036 tok/s, 8K 13,578, 32K 13,896, 64K
13,776, 128K 13,513 (a 123,653-token prompt takes 9.15 s to first token). Decode at depth: 304 tok/s after a 31K prompt,
286 tok/s after a 105K prompt. Agent session, the conversation re-sent each turn: turns 2 and later answer in 114-142 ms
to first token from the prefix cache. JSON-schema output: 312 tok/s, valid in 3 of 3.

Power: about 370 W mean for the benchmark mix, the two cards in use at 177-181 W each. The two cards not in the setup
stay near 6 W.

The drafter accepted 3.09 tokens per step over the benchmark mix. The drafter was trained against the NVFP4 build of this
network; acceptance on this int4 checkpoint is the number above.

## Compared, and what we kept

| setting | result | verdict |
|---|---|---|
| `XEN_PREFILL_CHUNK=8192`, `XEN_STEP_ROWS=0` (another build) | benchmark mix 437 tok/s, agentic 408, one stream 378; at 16 streams 1,032 total against 1,228, and 8 streams 929 against 992 | faster for one or two streams, slower with eight or more: keep 4096 and 32 for several users or agents |

That comparison crosses two engine builds (6773684 / c7ac2ff against 2b82972 with local changes), so the gap may
partly come from the build and not only from the two settings.

## Diagnostics: leave them off

`XEN_PF_PROFILE`, `XEN_DEC_PROFILE`, `XEN_PF_LOG` and `XEN_PF_DENSE_ONEDNN_LOG` only add timing or logging, and the
profiles slow the server down: never quote numbers measured with them on. `XEN_REQ_LOG` (one line per finished
request) costs nothing measurable.

<!-- Changed by khr0za. -->
