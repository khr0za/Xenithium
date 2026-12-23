# Benchmarks of the original Xenithium

Niluthon and contributors measured the numbers on this page for Xenithium, the engine that Blueshift is built on. They are not Blueshift results.
The Blueshift results are in the [README](../README.md).

> **Benchmark Environment:** These runs come from the upstream project, before our changes. They use 4-bit weights on a host with **4x Intel® Arc™ Pro B70** at **220 W per card**. Do not compare them directly with the 150 W tables in the README.<br>

Decode and throughput rates are in tokens/s; prefill and long-context values are shown in the order listed in their column headers. TTFT is in seconds.

<details>
<summary><b>Qwen3.8 Flash-Next (MoE + Gated DeltaNet Hybrid)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Cards** | `DFlash 2` | 16 | **332** | 291 / 632 / 774 / **1,062** | 9,832 / 10,707 / 10,692 | 221 / 212 | 0.8 | 100% |
| **2 Cards** | *not recorded* | — | **172** | 149 / 267 / 261 / **262** | 3,572 / 3,530 / — | 138 / 138 | 2.2 | 100% |

The 4-card row ran a 1,048,576-token context with int8-v4 KV split by tokens (KV pool 3,196,992 tokens). The 2-card row ran a 131,072-token context on a 400,000-token pool, so it has no 128K prompt; its run did not record the drafter or the slot count.

Both rows predate the integer-XMX prompt attention, now the default (`XEN_QSA_PREFILL=auto`, 256 rows per launch; a numerics change, `XEN_QSA_PREFILL=simd` turns it off). On the build that made it the default, a 32K agent prompt (`blueshift-probe`, prompt reading alone, median of three, two loads per arm) read at 4,472 / 4,442 -> 4,865 / 4,850 tok/s on 2 cards (int8-v4 KV, +9.0 %) and 9,587 / 9,567 -> 9,806 / 9,766 tok/s on 4 cards (KV split by tokens, +2.1 %). Its KL against the bf16 attention stayed within the null (prompt rows against 4-row decode) on an 8K agent text and a 16K prose text, on both setups.

</details>

<details>
<summary><b>Qwen4-35B-A3B (the Flash-Next network at hidden 2048, 256 Experts Top-8)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 16 | **446** | 373 / 835 / 993 / **1,254** | 13,241 / 14,023 / 13,604 | 316 / 305 | 0.6 | 97% |

The W4A16 AutoRound checkpoint with every expert in VRAM, a 524,288-token context on a 4,161,472-token KV pool, the DFlash 2 drafter reading the attention's input, 32-row steps, prompt rows split between the cards, and the integer-XMX prompt attention (`XEN_QSA_PREFILL=xmx`, now the default; a numerics change). The shipped two-card preset sets the same drafter, step and prompt settings, with 262,144 tokens per request on a 655,360-token pool.

</details>

<details>
<summary><b>Recursive Flint INT4 (MoE, 256 Experts Top-6)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** | 100% |
| **1 Card** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** | 94% |

</details>

<details>
<summary><b>Qwen3.8-27B (Swift-1.5 & AutoRound Checkpoints)</b></summary>
<br>

| Checkpoint & Config | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AutoRound (2 Cards)** | `DSpine b16` | 16 | **235** | 186 / 456 / 600 / **779** | 4,749 / 4,359 / 4,100 | 147 / 127 | 1.6 | 97% |
| **Swift-1.5 (2 Cards)** | `DSpine b16` | 16 | **222** | 186 / 477 / 598 / **685** | 4,805 / 4,286 / 3,632 | 140 / 115 | 1.6 | 94% |
| **AutoRound (1 Card)** | `DSpine b16` | 8 | **155** | 132 / 266 / **389** / — | 2,470 / 2,151 / 1,394 | 97 / 71 | 3.1 | 97% |
| **Swift-1.5 (1 Card)** | *None (Plain)* | 8 | **94** | 88 / 250 / **314** / — | 2,518 / 2,216 / 1,406 | 75 / 61 | 3.1 | 100% |

**Recommended settings: Qwen3.8-27B AutoRound, 2 cards.** The AutoRound (2 Cards) row above ran with the server defaults plus these six settings; everything else is the default. Put them in `models/swift15-w4a16-autoround.env` (or edit them in `scripts/launch.sh`) and start with `XEN_MODEL_ENV=swift15-w4a16-autoround scripts/start-server.sh`:

```bash
XEN_MODEL=~/models/swift15-w4a16-autoround
XEN_TP=2
XEN_SLOTS=16                                    # default 4
XEN_KV=int8-v4                                  # default int8
XEN_PREFILL_CHUNK=2048                          # default 0
XEN_PREFILL_SELECT=256                          # default 0
XEN_PREFILL_GEMM=onednn-all                     # default onednn
XEN_DRAFTER_MODEL=~/models/qwen38-27b-dspine-b16
```

The run used the default 262,144-token context, which gave a KV pool of 1,342,848 tokens on 2x 32 GB cards.

</details>

<details>
<summary><b>Column Explanations & How to Run Your Own Benchmarks</b></summary>
<br>

| Metric / Column | Description |
| :--- | :--- |
| **Single-Stream Decode** | Headline generation rate in tokens/sec for a single active request across standard benchmark categories. |
| **Throughput (1/4/8/16)** | Aggregate token generation rate across concurrent requests (`-` means concurrency exceeds allocated slots). |
| **Prefill Rate** | Prompt ingestion speed (tokens/sec) at 8K, 32K, and 128K context depths with prefix caching bypassed. |
| **Decode @ Depth** | Sustained generation speed when processing context with 32K / 109K prompt tokens already loaded. |
| **TTFT (8K)** | Time to First Token for an 8,192-token prompt. |
| **Drafter** | Speculative decoding engine: `DFlash 2` (block drafter), `DSpine b16` (16-token speculative chunks), or `none`. |
| **Quality** | Greedy accuracy percentage across 34 standardized reasoning/factual probe questions. |

#### Reproduce or Benchmark Your Machine:
```bash
# Run standard test suite:
build/blueshift-bench run

# Benchmark with custom concurrency levels:
build/blueshift-bench run --set concurrency.levels=1,2,4,8
```
Detailed methodology is available in the [Benchmarking Guide](bench-guide.md) and [Benchmark Reference](bench.md).

</details>

<!-- Changed by khr0za: this page was a section of README.md. -->
