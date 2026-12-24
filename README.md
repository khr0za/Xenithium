<div align="center">


<h1>
    <img src="media/logo.svg" alt="Blueshift" width="420" />
</h1>

<p><strong>Large language models on Intel® Arc™ Pro B70 cards, at 150 W per card</strong><br>
Blueshift is a Linux C++20 inference engine and OpenAI-compatible server for 1, 2, 4 or 8 cards.</p>

</div>

### Smaller models on 2 cards

Tokens per second, all streams together. BF16 KV cache, 150 W per card.

| Model | Weights | 1 stream | 4 streams | 8 streams | 16 streams |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | FP8 + int8 | **261** | 529 | 608 | **690** |
| **Qwen3.8-27B** | W8 int8 | **99** | 269 | 340 | **455** |
| **Muse-Glimmer-1.5-30B** | W8 int8 | **56** | 183 | 259 | **399** |

| Model | 16K prompt, tok/s | KLD against BF16 | Tested context, tokens |
| :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | **8,850** | 0.0185 | 479,232 |
| **Qwen3.8-27B** | **2,249** | 0.0044 | 252,928 |
| **Muse-Glimmer-1.5-30B** | **2,295** | 0.0024 | 474,112 |

Qwen4-35B-A3B reads a prompt of 400K tokens in **53.5 s** on 2 cards.

### Smaller models on 8 cards

Tokens per second, all streams together. Four copies on 2 cards each, BF16 KV cache, 150 W per card, short prompts.

| Model | Weights | 16 streams | 32 streams | KLD against BF16 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | FP8 + int8 | **1,956** | **2,502** | 0.0185 |
| **Qwen3.8-27B** | W8 int8 | **1,040** | **1,382** | 0.0044 |
| **Muse-Glimmer-1.5-30B** | W8 int8 | **762** | **1,007** | 0.0024 |

| Model | Four 16K prompts together, tok/s |
| :--- | ---: |
| **Qwen4-35B-A3B** | **31,842** |
| **Qwen3.8-27B** | **8,271** |
| **Muse-Glimmer-1.5-30B** | **8,708** |

### DeepSeek-V4.1-Flash on 8 cards

> **Not tested since the upstream merge of December 23, 2026.** That merge (the original engine up to `9ffd2773`) changed how
> card memory is reserved and how long one part of a prompt can be. Nobody has run DeepSeek-V4.1-Flash or GLM-5.3-Flash on cards with
> it. Until a test passes, serve them with a build from before the merge.

Tokens per second. One model on all 8 cards, BF16 KV cache, 150 W per card.

| Weights | 16 streams | 16K prompt, tok/s |
| :--- | ---: | ---: |
| UD-IQ3_XXS | **686** | **5,313** |
| UD-Q4_K_XL | **548** | – |

<details>
<summary><b>How we measured</b></summary>
<br>

- Measured in December 2026 on Arc Pro B70 cards with a limit of 150 W each. The runs on 2 cards use a drafter: DFlash 2 for Qwen4-35B-A3B and Muse-Glimmer, DSpine b16 for Qwen3.8-27B.
- KLD is the mean difference from the BF16 model. Lower is better, and our limit is 0.02. For Qwen4-35B-A3B, prose alone is 0.039 and code is 0.004.
- On 2 cards, the values of Muse-Glimmer and Qwen3.8-27B at 4 and 8 streams come from an earlier build.
- "–" means that we have no measured value.

</details>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=for-the-badge" alt="License"></a>
  <a href="https://en.wikipedia.org/wiki/C%2B%2B20"><img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg?style=for-the-badge&logo=c%2B%2B" alt="C++20"></a>
  <a href="https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html"><img src="https://img.shields.io/badge/Compute-SYCL%20%2F%20ESIMD-0071C5.svg?style=for-the-badge&logo=intel" alt="Intel SYCL"></a>
  <a href="https://www.intel.com/content/www/us/en/products/details/discrete-gpus/arc.html"><img src="https://img.shields.io/badge/Hardware-Arc%20Pro%20B--Series-0071C5.svg?style=for-the-badge" alt="Hardware"></a>
  <a href="compose.yaml"><img src="https://img.shields.io/badge/Docker-Ready-2496ED.svg?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"></a>
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick Start</b></a> •
  <a href="#-performance-benchmarks"><b>More Benchmarks</b></a> •
  <a href="#-supported-models"><b>Supported Models</b></a> •
  <a href="#-documentation-index"><b>Docs</b></a>
</p>

---

## 🚀 Quick Start

Choose a host install or Docker. The host route requires Intel oneAPI; Docker keeps the toolchain in the container.

<details open>
<summary><b>Ubuntu host, with the web console (recommended)</b></summary>

```bash
scripts/install-deps.sh            # once: oneAPI compiler, GPU runtime, oneDNN
scripts/build-console.sh           # the console and the server (fetches Node.js for the build if you have none)
scripts/console.sh start           # prints the address to open, from this machine and from the network
scripts/console.sh token           # the sign-in token the browser asks for
```

The first start writes `config/console.env` (the console's address and sign-in token; edit it, then
`scripts/console.sh restart`). API keys for your programs: the Keys screen, or `models/console/keys.json` by hand
(`config/keys.example.json` shows the format). The server's admin token is the console's own: it makes it and passes
it to the server, nothing to set. Pick a model on **Configure**, check its memory plan, press **Launch**.
`scripts/console.sh stop` stops the console (the model keeps serving); `status` and `logs` do what they say. The full
guide: [docs/console.md](docs/console.md).

</details>

<details>
<summary><b>Ubuntu host, terminal launcher</b></summary>

```bash
scripts/install-deps.sh
scripts/build-host.sh
scripts/launch.sh
```

</details>

<details>
<summary><b>Docker</b></summary>

```bash
docker compose build
docker compose up -d server
```

Or the web console, which launches the model itself ([docs/console.md](docs/console.md#running-it-with-docker)):

```bash
docker compose up -d console
docker compose logs console        # the address to open and the sign-in token
```

To run a release, check out its tag first (`git checkout v0.1.0`; [Versions & Releases](docs/releasing.md)) and build
with `scripts/docker.sh build`, which hands the image the tag as the version the server reports.

</details>

---

## ⚡ Key Highlights

- **⚡ Native GPU performance:** SYCL + ESIMD kernels compiled ahead of time for `bmg`, direct Level Zero queues, and low-overhead multi-GPU tensor parallelism.
- **🐍 Fully native runtime:** C++20 inference, tokenizer, Jinja template interpreter, reasoning and tool-call parsers, and GPU samplers — no Python runtime dependency.
- **🚀 Fast decoding and scaling:** DFlash 2, DSpine b16, MTP, dynamic prefix caching, step graphs, and 1-, 2-, 4- or 8-GPU execution.
- **🔌 OpenAI-compatible API:** Chat, completions, and responses endpoints with streaming, tool calling, image input, and optional FFmpeg video decoding.

---

## 📊 Performance Benchmarks

> **Benchmark Environment:** These runs come from the upstream project, before our changes. They use 4-bit weights on a host with **4x Intel® Arc™ Pro B70** at **220 W per card**. Do not compare them directly with the 150 W tables at the top.<br>

Decode and throughput rates are in tokens/s; prefill and long-context values are shown in the order listed in their column headers. TTFT is in seconds.

### 🤖 View by Model Architecture & Scaling

<details>
<summary><b>🔹 Qwen3.8 Flash-Next (MoE + Gated DeltaNet Hybrid)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Cards** | `DFlash 2` | 16 | **332** | 291 / 632 / 774 / **1,062** | 9,832 / 10,707 / 10,692 | 221 / 212 | 0.8 | 100% |
| **2 Cards** | *not recorded* | — | **172** | 149 / 267 / 261 / **262** | 3,572 / 3,530 / — | 138 / 138 | 2.2 | 100% |

The 4-card row ran a 1,048,576-token context with int8-v4 KV split by tokens (KV pool 3,196,992 tokens). The 2-card row ran a 131,072-token context on a 400,000-token pool, so it has no 128K prompt; its run did not record the drafter or the slot count.

Both rows predate the integer-XMX prompt attention, now the default (`XEN_QSA_PREFILL=auto`, 256 rows per launch; a numerics change, `XEN_QSA_PREFILL=simd` turns it off). On the build that made it the default, a 32K agent prompt (`blueshift-probe`, prompt reading alone, median of three, two loads per arm) read at 4,472 / 4,442 -> 4,865 / 4,850 tok/s on 2 cards (int8-v4 KV, +9.0 %) and 9,587 / 9,567 -> 9,806 / 9,766 tok/s on 4 cards (KV split by tokens, +2.1 %). Its KL against the bf16 attention stayed within the null (prompt rows against 4-row decode) on an 8K agent text and a 16K prose text, on both setups.

</details>

<details>
<summary><b>🔹 Qwen4-35B-A3B (the Flash-Next network at hidden 2048, 256 Experts Top-8)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 16 | **446** | 373 / 835 / 993 / **1,254** | 13,241 / 14,023 / 13,604 | 316 / 305 | 0.6 | 97% |

The W4A16 AutoRound checkpoint with every expert in VRAM, a 524,288-token context on a 4,161,472-token KV pool, the DFlash 2 drafter reading the attention's input, 32-row steps, prompt rows split between the cards, and the integer-XMX prompt attention (`XEN_QSA_PREFILL=xmx`, now the default; a numerics change). The shipped two-card preset sets the same drafter, step and prompt settings, with 262,144 tokens per request on a 655,360-token pool.

</details>

<details>
<summary><b>🔹 Recursive Flint INT4 (MoE, 256 Experts Top-6)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** | 100% |
| **1 Card** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** | 94% |

</details>

<details>
<summary><b>🔹 Qwen3.8-27B (Swift-1.5 & AutoRound Checkpoints)</b></summary>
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
<summary><b>📖 Column Explanations & How to Run Your Own Benchmarks</b></summary>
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
Detailed methodology is available in the [Benchmarking Guide](docs/bench-guide.md) and [Benchmark Reference](docs/bench.md).

</details>

---

## 🚀 Trained QSA: Fast Long-Context Decode

Dense attention scales quadratically with context length by reading the entire KV cache on every token. **Trained QSA (Query-Aware Sparse Attention)** dynamically scores the cache via a compact trained selector, reading only the top 512 four-token blocks above 8K context tokens.

| Metric | Dense Attention | Trained QSA | Gain / Advantage |
| :--- | :---: | :---: | :---: |
| **KV Cache Reads / Token** | Entire KV Cache | Top-512 blocks (> 8,192 tokens) | **Dramatic memory bandwidth reduction** |
| **4 Concurrent Users @ 200k Context** | 159.76 tok/s | **203.01 tok/s** | **+27.1% higher joint throughput** |
| **5 Concurrent Users @ 176k Context** | 164.98 tok/s | **192.03 tok/s** | **+16.4% higher joint throughput** |
| **Prerequisites** | None | Trained bank + `--kv int8-v4` | Low footprint plug-and-play |

> **Quick Setup:** Download the [Trained QSA Bank v3 on Hugging Face](https://huggingface.co/Wrapzii/xenithium-qsa-v3-qwen3.8-27b) for Qwen3.8-27B / Swift-1.5. Place `qsa-indexers.safetensors` into your models folder and start with:
> ```bash
> XEN_MODEL_ENV=swift15-27b-int4-baked-qsa scripts/start-server.sh
> ```
> Full benchmark details and parameter sets are documented in [docs/trained-k8v4-qsa.md](docs/trained-k8v4-qsa.md), [docs/qwen38-27b/recommended-settings.md](docs/qwen38-27b/recommended-settings.md), and [docs/qwen38-flash-next/recommended-settings.md](docs/qwen38-flash-next/recommended-settings.md).

---

## 📦 Supported Models

| Model Name | Architecture | GPU Cards | Checkpoint (`~/models/...`) | Drafter (`~/models/...`) |
| :--- | :---: | :---: | :--- | :--- |
| **Qwen3.8 Flash-Next** | `qwen38` | 4 / 2 / 1 | [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| **Qwen3.8-27B (Swift-1.5)** | `qwen35` | 2 / 1 | [`ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound/tree/main) | [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)<br>[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)<br>[`Launch80/Qwen3.8-27B-DFlash2-Int4`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter) |
| **Qwen3.8-27B (AutoRound)** | `qwen35` | 2 / 1 | [`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound)<br>*(LoRA adapter: [muni501/hermes-r32](https://huggingface.co/muni501/Qwen3.8-27B-hermes-r32-lora))* | Same drafters as Swift-1.5 |
| **Qwen3.8-27B (Uncensored Baked)** | `qwen35` | 2 / 1 | [`Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked`](https://huggingface.co/Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked) | `qwen38-27b-dflash2-int4-gptq` or `dflash2` *(DSpine requires bf16 head)* |
| **Recursive Flint INT4** | `flint` | 2 / 1 | [`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4) | `flint-dflash2` |
| **Nanbeige4.3-33B** | `llama` | 2 / 1 | [`Nanbeige/Nanbeige4.3-33B-INT4`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4) | *None* |
| **Qwen4-35B-A3B** | `qwen38` | 2 / 1 | [`Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound`](https://huggingface.co/Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound)<br>*(FP8 as published: [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8); [details](docs/qwen4-35b-a3b.md))* | `self` *(the checkpoint's own MTP layer)*<br>[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) *(DFlash 2 block drafter)* |
| **GLM-5.3-Flash** | `glm53` | 4 / 2 | A folder made by `blueshift-bake gguf-pack` from the llama.cpp GGUF (tested: UD-IQ2_XXS). The experts stay in the GGUF ([details](docs/models.md#glm-53-flash-and-deepseek-v41-flash-gguf)) | `--mtp DIR` or `--mtp self` (the model folder's `mtp`) *(the GGUF's MTP block 45, packed by `blueshift-glm53-mtp-pack`)* |
| **DeepSeek-V4.1-Flash** | `deepseek41` | 4 / 2 | A folder made by `blueshift-bake gguf-pack-ds41` from the llama.cpp GGUF (tested: IQ2_XXS with IQ1_M / IQ2_XS layers) | *None* |
| **Mistral 5 NemoChonk Nano 95B-A7B** | `nemochonk` | 4 / 2 | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | *built in (the checkpoint's MTP layer)* |

<details>
<summary><b>🔍 Architectural Capabilities & Recommendations</b></summary>
<br>

- **Qwen3.8 Flash-Next** *(MoE + Gated DeltaNet hybrid)*: MTP or DFlash 2 drafter, dynamic prefix cache, step graphs, KV lending, multimodal vision.
- **Qwen3.8-27B** *(Dense Gated DeltaNet hybrid)*: Dual drafters support (DSpine b16 for 1–8 streams + internal MTP layer kicking in at $\ge 9$ streams via `XEN_DRAFTER_MTP_FROM=9`). W4A8 prefill GEMM and page-selected sparse attention.
- **Recursive Flint INT4** *(MoE, 256 experts top-6, sliding-window + full attention with sinks)*: High-throughput INT4 prefill, DFlash 2, full 262K context on a single card.
- **Nanbeige4.3-33B** *(Dense Llama architecture)*: Multi-row prefill, prefix cache.
- **Qwen4-35B-A3B** *(the Flash-Next network at hidden 2048, 256 experts top-8)*: two drafters. Its own MTP layer (`XEN_MTP=self`), or the DFlash 2 block drafter [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`XEN_DRAFTER_MODEL`, on by default; 8-token blocks, which the engine runs as 8-row segments on its own). The DFlash 2 drafter was trained against the NVFP4 build of this network, so its acceptance on other quantisations is not verified here. Every expert stays in VRAM on two cards; the published FP8 checkpoint loads as it is (W8A16 experts, the quality reference).
- **GLM-5.3-Flash** *(MoE, 288 experts top-8, KDA linear attention + MLA with sparse index selection, mHC)*: GGUF IQ experts, hot ones in VRAM and cold ones on the CPU (AVX-512 or AVX2), live expert exchange, prompt group pass with streamed experts, chat, reasoning and tool calls. Up to 16 slots, the MTP drafter (`--mtp`; it drafts for several slots at once), prefix cache, an INT8 MLA latent cache (`XEN_MLA_INT8`, on by default).
- **DeepSeek-V4.1-Flash** *(MoE, 384 experts top-6, CSA compressed attention, mHC, n-gram table)*: the same GGUF expert path as GLM-5.3-Flash, chat, reasoning and tool calls. Up to 4 slots, an O_DIRECT cache of cold experts (`XEN_DIRECT_LRU`).
- **Mistral 5 NemoChonk Nano 95B-A7B** *(MoE, 512 experts top-10, recurrent GDP layers + sparse attention)*: two or four cards; MTP drafter of depth 3, step graphs, prefix cache, image input, up to 1M tokens of context (fewer slots, or some experts in host RAM). Preset: `models/presets/nemochonk-nano-95b-a7b.env` (four cards: `XEN_TP=4`).

> *Note on Weights & Licenses:* Checkpoints and drafters are licensed separately by their respective upstream creators. Refer to [docs/models.md](docs/models.md) for downloading instructions.

</details>

---

## 💻 System Requirements

| Requirement | Specification | Notes |
| :--- | :--- | :--- |
| **GPU Hardware** | 1, 2, 4 or 8 **Intel® Arc™ Pro B-series** GPUs | Developed and optimized on Arc Pro B70 (Xe2 Battlemage) |
| **VRAM Footprint** | ~6.5 GiB (Qwen 27B), ~8.8 GiB (Nanbeige), ~10.5 GiB (Flint) | Weights per card at TP2. Remaining VRAM allocated to KV cache pool. |
| **Operating System** | Linux with `xe` kernel driver | Ubuntu 26.04 LTS (Kernel 7.0+) |
| **GPU Driver & Runtime**| Level Zero loader `libze1` / `libze-dev` 1.32+ | `libze-intel-gpu1` 26.35+, `libigc2` 2.41+ |
| **Compiler Toolchain** | **Intel oneAPI 2026.2** (`icpx`) | Native DPC++/C++ with SYCL runtime |
| **Compute Libraries** | **oneDNN 3.13.2** | W4A8 prefill GEMMs and opt-in prefill attention |
| **Build Tools** | CMake $\ge$ 3.28, Ninja, C++20 standard library | Zero external runtime dependencies |

<details>
<summary><b>🔧 Deep Dive: Automated Dependency Management (<code>install-deps.sh</code>)</b></summary>
<br>

`scripts/install-deps.sh` configures Intel's official apt repository and the `kobuk-team/intel-graphics` PPA using SHA-256 verified signing keys. It pins exact tested package versions:
- Compiler & SYCL Runtime: `2026.2.0-863`
- oneDNN: `2026.1.0-617`
- Compute Runtime: `26.35.39758.17` with `libigc2` `2.41.15`
- Level Zero: `1.32.0`

Pins are written to `/etc/apt/preferences.d/xenithium-deps.pref` to guarantee reproducible, rock-solid builds across updates.

</details>

---

## 🚀 Deployment & Execution

Choose the web console or the interactive terminal launcher for local use, a `server.env` settings file for repeatable runs, direct CLI execution for scripts, or Docker for containerized deployment.

<details>
<summary><b>Method 0: Web Console (Browser Control Panel)</b></summary>
<br>

A control panel in the browser: launch and stop models, edit settings with the memory plan checked before every
launch, presets, live speed and KV pool, power and cost per client, API keys, benchmarks, A/B experiments and chat.
It runs on the GPU machine and can be opened from other computers (with a token or through an SSH tunnel).

```bash
scripts/build-console.sh                  # once, and after each git pull
scripts/console.sh start                  # on console.env's address (made at the first start: 0.0.0.0:8800 + a token)
scripts/console.sh status                 # stop | restart | token | logs [-f] | run (foreground) | stop-server
```
*See [docs/console.md](docs/console.md) for the full guide: access, keys, every screen, troubleshooting.*

</details>

<details>
<summary><b>Method 1: Interactive TUI Launcher (Recommended for Local Dev)</b></summary>
<br>

The launcher provides an intuitive interface to select models, adjust concurrency/context on the fly, observe real-time GPU metrics, and trigger benchmark runs:

```bash
scripts/build-host.sh blueshift-launch blueshift-server
scripts/launch.sh
```
*See [docs/launcher.md](docs/launcher.md) for full keybindings and navigation guide.*

</details>

<details>
<summary><b>Method 2: Production Script with <code>server.env</code></b></summary>
<br>

Define server configuration in `./server.env`:
```ini
XEN_MODEL=$HOME/models/flint-int4
XEN_SERVED_NAME=flint
XEN_SLOTS=4             # Concurrent request slots
XEN_CONTEXT=32768       # Max context length per request
XEN_TP=2                # 2 = Dual GPU (TP2), 1 = Single GPU
XEN_KV=int8             # INT8 KV cache
```
Launch the service:
```bash
scripts/start-server.sh
```

</details>

<details>
<summary><b>Method 3: Direct Binary Execution</b></summary>
<br>

```bash
./build/blueshift-server \
  --model ~/models/flint-int4 \
  --host 0.0.0.0 \
  --port 8000 \
  --slots 4 \
  --context 32768 \
  --tp 2
```

</details>

<details>
<summary><b>Method 4: Production Docker Containerization</b></summary>
<br>

Containers share the host's `/dev/dri` and networking interfaces, eliminating containerization latency penalties:

```bash
# Start server in detached mode
docker compose up -d server

# View server initialization logs
docker compose logs -f server

# Stop server and release Level Zero handles
docker compose down

# Or the web console instead of the server (it launches the model; docs/console.md, "Running it with Docker")
docker compose up -d console
docker compose stop console
```

The containers get the host's network and home folder, and all but `server` its process table (`compose.yaml` lists
what and why). The `server` service, a network service, reads the checkpoints and the project's settings and writes
only `.cache/`, `build/launch/` and `~/.local/state/xenithium` (the learned hot-expert rankings, shared with native
runs): set `XEN_CHECKPOINTS` to the folder that holds your checkpoints to keep the rest of
your home folder out of it (by default it reads the whole home folder). None gets the host's Docker socket: holding it
is root on the host, and the server and the console are network services.
Without it, the checks
for other containers holding the cards cannot see them: the server starts anyway (as on a host without Docker), and
`scripts/bench.sh` in the `tools` container refuses. Run those on the host, or give the socket to `launch` and `tools`
only (never `server`) after reading `compose.docker-socket.yaml`: `XEN_DOCKER_SOCKET=1 scripts/docker.sh run --rm tools ...`.

</details>

---

## 🌐 OpenAI-Compatible API

Blueshift serves as an immediate drop-in replacement for OpenAI API clients.

| Endpoint | Method | Capabilities |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Multi-turn chat, SSE streaming, reasoning output (`reasoning`), tool calling |
| `/v1/completions` | `POST` | Raw text completions |
| `/v1/responses` | `POST` | Stateless structured responses, instructions, and function execution |
| `/v1/models` | `GET` | List currently loaded active model |
| `/health`, `/version`, `/metrics` | `GET` | Health status probe, the version (`v0.2.0` for a release, `v0.2.0-5-gabc1234` five commits past it), real-time Level Zero metrics |

### Example: Tool Calling & Reasoning

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flint",
    "messages": [
      {"role": "user", "content": "What is the status of node #4?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_node_status",
          "description": "Fetch current status of a cluster node",
          "parameters": {
            "type": "object",
            "properties": {"node_id": {"type": "integer"}},
            "required": ["node_id"]
          }
        }
      }
    ]
  }'
```

*Vision input:* Enable with `XEN_VISION=1`. Accepts base64 `data:` and HTTP URLs for images, or video files parsed directly via FFmpeg (`XEN_VISION_FFMPEG`). Qwen4-35B-A3B, Qwen3.8-27B, Muse-Glimmer-1.5-30B and NemoChonk take images. For agents that click on screenshots, read [docs/images.md](docs/images.md): the form of the coordinates, a call that finds one control, and the settings for each model.

---

## 📚 Documentation Index

| Guide | Description |
| :--- | :--- |
| 📖 [Model Setup Guide](docs/models.md) | Checkpoint layouts, directory structures, and downloading steps |
| ⚙️ [Server Environment & Flags](docs/server-env.md) | Complete reference of environment variables, CLI flags, and tuning parameters |
| 🧭 [Web Console Guide](docs/console.md) | Build, start / stop / restart, access from the network, API keys, every screen |
| 🖥️ [Launcher TUI Guide](docs/launcher.md) | Interface navigation, diagnostics, and real-time monitoring |
| 🔗 [Engine Endpoints](docs/engine-endpoints.md) | The server's status, config, stats, events, requests and drain endpoints |
| 🧩 [LoRA Adapter Support](docs/lora.md) | Loading runtime LoRA adapters on dense architectures |
| 🎯 [Swift-1.5 27B Tuning](docs/qwen38-27b/recommended-settings.md) | Measured high-performance flags per use case |
| ⚡ [Qwen3.8 Flash-Next Tuning](docs/qwen38-flash-next/recommended-settings.md) | Measured 4-card high-throughput configuration |
| 📊 [Benchmarking Manual](docs/bench-guide.md) | Running synthetic and standard benchmark suites |
| 🔬 [Benchmark Reference](docs/bench.md) | Metric computation formulas, concurrency sweeps, and scenarios |
| 🏷️ [Versions & Releases](docs/releasing.md) | Version numbers and how a release is made |

---

## 🗂️ Repository Architecture

```
./
├── include/xenithium/       # Public C++ headers
├── src/
│   ├── arch/                # Architecture definitions (qwen35, qwen38, flint, llama, nemochonk)
│   ├── kernels/             # SYCL & ESIMD kernels (gemm, attention, moe, comm, drafter)
│   ├── model/               # Model weights loaders, safetensors, placement
│   ├── rt/                  # Level Zero hardware runtime & multi-GPU TP fabric
│   ├── core/                # Batching scheduler, prefix cache, speculative engine
│   ├── server/              # High-concurrency HTTP/REST server & SSE streaming
│   └── text/                # Native Tokenizer, Unicode tables, Jinja parser
├── tools/
│   ├── server/              # blueshift-server entry point
│   ├── launch/              # Launcher binary: the TUI and the web console's backend (launch/web/)
│   └── bench/               # blueshift-bench benchmarking suite
├── dashboard/console/       # The web console's browser app (Svelte + TypeScript), built into blueshift-launch
├── docs/                    # Architectural guides, benchmarks, and references
├── docker/                  # Dockerfile and dependency manifests
└── scripts/                 # Automation scripts (install, build, launch, test)
```

---

## 💖 Support the Original Author

These addresses belong to **Niluthon**, who wrote the engine that Blueshift is built on. Donations go to Niluthon, not to the Blueshift project.

- **Monero (XMR · Native):** `44GHMEWtiJ3Fi7JUwGMWwrHY8BuhQ61mf84EoTo6oCzsGUJxZ3y6GHF5NNQ4x29jJni9qwinQnd5o5VBbGzHdLZTD5RHdZW`
- **Ethereum / BNB / USDT (ERC20 / BEP20):** `0xD252aB929903b8059f75cA3162023565787dF647`
- **Bitcoin (BTC · Native SegWit):** `bc1q7l2gr9ltetkelms2tuq4za3rwwzxhey7krj5sx`

---

## 📄 Licence & Attribution

Blueshift is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

Built on Xenithium by Niluthon (Apache License 2.0). Niluthon reserves all rights to the original code that this licence does not expressly grant.

> *Third-Party Models:* Model weights, drafters, and LoRA adapters referenced in this repository are subject to their respective creators' third-party licenses. Blueshift does not distribute weights or modify upstream licensing terms. Verify all model terms prior to deployment.

<!-- Changed by khr0za. -->
