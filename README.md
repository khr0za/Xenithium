<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/logo-dark.svg">
    <img src="media/logo-light.svg" alt="Blueshift" width="480">
  </picture>
</h1>

<p>Blueshift is a Linux inference engine and OpenAI-compatible server that runs large language models on 1, 2, 4 or 8 Intel® Arc™ Pro B70 cards.</p>

<p><b>Qwen4-35B-A3B with 8-bit weights: 282 tokens per second for one chat and 857 for 16, on two cards at 150 W each.</b></p>

</div>

## Results

Measured on Arc Pro B70 cards with a limit of 150 W for each card. The speeds are in tokens per second. A 16-stream value is the total of all 16 streams.

| Model | Cards | Weights | KV cache | 1 stream | 16 streams | Reading a 16K prompt | KLD |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | 2 | FP8 experts, int8 for the rest | BF16 | 282 | 857 | 8,395 | 0.0179 |
| **NemoChonk-Nano-95B** | 2 | MXFP4 (4-bit) experts, int8 for the rest | int8 | 162 | 623&nbsp;³ | 5,187 | 0.0028&nbsp;³ |
| **Qwen3.8-27B** | 2 | int8 | BF16 | 100 | 448 | 2,190 | 0.0044 |
| **Muse-Glimmer-1.5-30B** | 2 | int8 | BF16 | 56 | 394 | 2,234 | 0.0008 |
| **DeepSeek-V4.1-Flash**&nbsp;¹ | 8 | GGUF UD-IQ3_XXS (3-bit) | BF16 | 98 | 686 | 5,313 | 0.0200&nbsp;² |
| **DeepSeek-V4.1-Flash**&nbsp;¹ | 8 | GGUF UD-Q4_K_XL (4-bit) | BF16 | – | 548 | – | 0.0047&nbsp;² |

**KLD** is the distance from the full-precision model. Lower is better, and our limit is 0.02. DeepSeek UD-IQ3_XXS is at that limit, and the other rows are below it.

¹ Measured on December 22, 2026, with older builds and a [different test](#how-we-measured). We did not measure DeepSeek again with the present code, and we do not know yet if it runs on 8 cards ([limits](#limits)). Do not compare these rows with the other rows. "–" means that we have no value.<br>
² Published by Unsloth, not measured in Blueshift. UD-IQ3_XXS is compared with BF16. UD-Q4_K_XL is compared with UD-Q8_K_XL, and Unsloth measured it with a lossless Engram table. The file has a Q8_0 table.<br>
³ Measured before a [correction](#limits) for several requests at the same time. We will measure these values again.

The table shows short tests at temperature 0. A normal chat is slower: with 1 stream, Qwen4-35B-A3B wrote about 235 tokens per second (mean of 3 chats).

<details>
<summary><b>4 and 8 streams, 8 cards, and long prompts</b></summary>
<br>

**2 cards, short prompts, all streams together, tokens per second**

| Model | 4 streams | 8 streams |
| :--- | ---: | ---: |
| Qwen4-35B-A3B | 631 | 739 |
| NemoChonk-Nano-95B&nbsp;³ | 349 | 512 |
| Qwen3.8-27B | 263 | 341 |
| Muse-Glimmer-1.5-30B | 187 | 262 |

**8 cards as four servers of 2 cards, short prompts, all streams together, tokens per second**

| Model | 16 streams | 32 streams | Four 16K prompts at the same time |
| :--- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,956 | 2,502 | 31,842 |
| Qwen3.8-27B | 1,040 | 1,382 | 8,271 |
| Muse-Glimmer-1.5-30B | 762 | 1,007 | 8,708 |

The 8-card values were measured on December 23, 2026, with builds from before the last merge with Xenithium.

**Long prompts on 2 cards**

| Model | KV cache | Prompt, tokens | Time to read it | Then 1 stream, tokens per second |
| :--- | :--- | ---: | ---: | ---: |
| Qwen4-35B-A3B | BF16 | 399,953 | 55.7 s | 240 |
| Qwen4-35B-A3B | int8 keys, int4 values | 399,953 | 48.6 s | 247 |
| NemoChonk-Nano-95B | int8 | 398,045 | 120.4 s | 133 |
| Muse-Glimmer-1.5-30B | BF16 | 399,474 | 381.7 s | 54 |
| Qwen3.8-27B | int8 | 399,383 | 399.9 s | 49 |

The 1-stream speed is the mean of three answers. The cache had the prompt for two of them. The Muse and Qwen3.8 rows come from builds before the last merge.
The normal limit is 262,144 tokens for each request, prompt and answer together. For longer prompts, set for example `XEN_CONTEXT=409600`.

NemoChonk found 10 of 10 facts that we hid in a prompt of 398,055 tokens. Qwen4 also found 10 of 10, in a prompt of 406,306 tokens.
A list of almost equal records is harder. On 411,000 tokens of such records, Qwen4 answered 12 of 24 questions correctly without thinking, and 20 of 24 with it.
The native context of Qwen3.8-27B is 262,144 tokens. Above that length we checked only hidden facts.

</details>

## Hardware

- **Cards:** two Arc Pro B70 (32 GB each) for the four smaller models. One card is enough for some [4-bit models](#supported-models).
- **Where the cards sit:** if your board has two CPU sockets, both cards must be on the same socket. `grep . /sys/bus/pci/drivers/xe/*/numa_node` prints one line for each card, and the number at the end must be the same for both. Read [the warning about PCI errors](#limits) first.
- **RAM:** at least 32 GB free for Qwen4-35B-A3B. The server used 23 GB in our test, most of it for the n-gram table of the model.
- **System:** Ubuntu 26.04 with the `xe` kernel driver. We test with kernel 7.0.
- **Software:** Intel oneAPI 2026.2, Level Zero 1.32 or newer, CMake 3.28 or newer, and Ninja. The first build step installs all of them.
- **Disk:** about 61 GB for Qwen4-35B-A3B and its drafter.

## Build and start

```bash
git clone https://github.com/khr0za/blueshift
cd blueshift
scripts/install-deps.sh                      # once, with sudo: compiler, GPU runtime, oneDNN, build tools
scripts/build-host.sh blueshift-server       # about 25 minutes on 16 CPU cores
sudo usermod -aG render,video "$USER"        # access to the cards; then log out and in again
```

Download a model and its drafter. A drafter is a small model that guesses the next tokens, and the large model checks them.

```bash
sudo apt install pipx && pipx install huggingface_hub && pipx ensurepath    # the hf command; then open a new terminal
scripts/download-model.sh Qwen/Qwen4-35B-A3B-FP8
scripts/download-model.sh RadixArk/Qwen4-35B-A3B-Dflash2 Qwen4-35B-A3B-DFlash2
```

The files go to `~/models`. For both downloads the script warns that `tokenizer.json` is missing. This is normal.
If a download stops, continue it with `hf download <repository> --local-dir ~/models/<folder>`.

Write the settings of our test into `server.env`:

```bash
cat > server.env <<'END'
XEN_MODEL_ENV=
XEN_MODEL=~/models/Qwen4-35B-A3B-FP8
XEN_SERVED_NAME=qwen4
XEN_HOST=127.0.0.1
XEN_MODELS_DIR=~/models
XEN_SLOTS=16
XEN_KV=bf16
XEN_RESERVE=3.0
XEN_PLE_RAM=1
XEN_DRAFTER_MODEL=~/models/Qwen4-35B-A3B-DFlash2
XEN_DRAFTER_FEATURE=attention-input
END
```

Start the server. It is ready when it prints `serving on http://127.0.0.1:8000`. It does not start while a Docker container runs.

```bash
scripts/start-server.sh
```

Then ask it something from a second terminal:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

- For questions about images, add the lines `XEN_VISION=1` and `XEN_DENSE_SCALES=group32` to `server.env` before the start. Without the second line, Qwen4 gives more wrong answers about images ([guide](docs/images.md)).
- `XEN_HOST=0.0.0.0` opens the server to your network. Then everyone there can use it, until you set `XEN_API_KEYS_FILE` to a key file with `"require": true` ([guide](docs/server-env.md#who-may-call-what-the-admin-token-and-api-keys)).
- If the computer has more than two cards, the server takes cards 0 and 1. To use two others: `ZE_AFFINITY_MASK=2,3 scripts/start-server.sh`.
- `scripts/gpu-power.sh 150` sets the power limit of our tests. It needs Intel's `xpu-smi`, which the install script does not install. The limit is lost at a reboot.

<details>
<summary><b>Settings of the other measured models</b></summary>
<br>

Put these lines into `server.env` in place of the ones above. Keep `XEN_HOST` and `XEN_MODELS_DIR`.

**NemoChonk-Nano-95B.** The drafter is part of the checkpoint.

```ini
XEN_MODEL_ENV=
XEN_MODEL=~/models/NemoChonk-Nano-95B-A7B-Preview
XEN_SERVED_NAME=nemochonk
XEN_SLOTS=16
XEN_CONTEXT=409600
XEN_KV=int8
XEN_KV_POOL_TOKENS=720896
XEN_DRAFT_HEAD=int4
XEN_MTP_DEPTH=2
XEN_TEMPERATURE=1.0
XEN_TOP_P=1.0
XEN_MIN_P=0.005
```

**Qwen3.8-27B.** The server converts the BF16 checkpoint to int8 at the start.

```ini
XEN_MODEL_ENV=
XEN_MODEL=~/models/Qwen3.8-27B
XEN_SERVED_NAME=qwen38-27b
XEN_SLOTS=16
XEN_KV=bf16
XEN_DENSE_BYTES=1
XEN_RESERVE=3.0
XEN_DRAFTER_MODEL=~/models/Qwen3.8-27B-DSpine-b16
```

**Muse-Glimmer-1.5-30B.** The server converts the BF16 checkpoint to int8 at the start.

```ini
XEN_MODEL_ENV=
XEN_MODEL=~/models/Muse-Glimmer-1.5-30B
XEN_SERVED_NAME=muse
XEN_SLOTS=16
XEN_KV=bf16
XEN_DENSE_BYTES=1
XEN_RESERVE=3.0
XEN_DRAFTER_MODEL=~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

</details>

<details>
<summary><b>Web console, terminal launcher and Docker</b></summary>
<br>

**Web console.** It starts and stops models, shows the memory plan before a start, and has a chat, live speeds and API keys.

```bash
scripts/build-console.sh           # the console and the server (fetches Node.js for the build if you have none)
scripts/console.sh start           # prints the address to open
scripts/console.sh token           # the sign-in token that the browser asks for
```

**Terminal launcher**

```bash
scripts/build-host.sh blueshift-launch blueshift-server
scripts/launch.sh
```

**Docker.** We did not test the images since the last merge with Xenithium.

```bash
scripts/docker.sh build
scripts/docker.sh up -d server        # or: scripts/docker.sh up -d console
```

The server reads your home folder for the checkpoints. Set `XEN_CHECKPOINTS` to limit it to one folder.

The guides are [console.md](docs/console.md) and [launcher.md](docs/launcher.md).

</details>

<details>
<summary><b>API</b></summary>
<br>

| Endpoint | Method | What it does |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Chat, streamed or not, with reasoning output and tool calls. Image input for Qwen4, Qwen3.8, Muse and NemoChonk (`XEN_VISION=1`, [guide](docs/images.md)) |
| `/v1/completions` | `POST` | Text completions |
| `/v1/responses` | `POST` | Responses, without stored state |
| `/v1/models` | `GET` | The loaded model |
| `/health`, `/version`, `/metrics` | `GET` | State, version and Prometheus metrics |

More endpoints are in [engine-endpoints.md](docs/engine-endpoints.md).

</details>

## Supported models

The models of the table at the top:

| Model | Cards | Checkpoint | Drafter |
| :--- | :---: | :--- | :--- |
| **Qwen4-35B-A3B** | 2 | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) ([guide](docs/qwen4-35b-a3b.md)) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **NemoChonk-Nano-95B** | 2 | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | in the checkpoint |
| **Qwen3.8-27B** | 1 or 2 | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) |
| **Muse-Glimmer-1.5-30B** | 2 | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B). We measured [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored), which has the same format | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) |
| **DeepSeek-V4.1-Flash** | 8 | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), packed with `blueshift-bake` ([packing](docs/models.md#glm-53-flash-and-deepseek-v41-flash-gguf), [notes for 8 cards](src/arch/deepseek41/PP2.md)) | in the checkpoint |

<details>
<summary><b>Models that Xenithium also supports, mostly with 4-bit weights</b></summary>
<br>

We did not measure these with Blueshift. The speeds that Niluthon measured are in [xenithium-benchmarks.md](docs/xenithium-benchmarks.md).

| Model | Cards | Checkpoint | Drafter |
| :--- | :---: | :--- | :--- |
| **Qwen3.8 Flash-Next** | 1, 2 or 4 | [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| **Qwen4-35B-A3B, 4-bit** | 1 or 2 | [`Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound`](https://huggingface.co/Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), or the MTP layer in the checkpoint |
| **Qwen3.8-27B, 4-bit** | 1 or 2 | [`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound) | [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) or [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| **Swift-1.5 (Qwen3.8-27B)** | 1 or 2 | [`ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound) | the same as Qwen3.8-27B |
| **Swift-1.5 Uncensored** | 1 or 2 | [`Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked`](https://huggingface.co/Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked) | [`Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter) |
| **Recursive Flint INT4** | 1 or 2 | [`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4) | DFlash 2, in the folder `flint-dflash2` (we have no link) |
| **Nanbeige4.3-33B** | 1 or 2 | [`Nanbeige/Nanbeige4.3-33B-INT4`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4) | none |

The tree also has code for GLM-5.3-Flash, DeepSeek-V4-Flash, Inkling 2 Mini, and NemoChonk on 4 cards. We have no values for them, and we did not run GLM on cards since the last merge.

</details>

<details>
<summary><b>Guides</b></summary>
<br>

| Guide | What is in it |
| :--- | :--- |
| [Models](docs/models.md) | Folders, downloads and GGUF packing |
| [Settings](docs/server-env.md) | Every setting and flag |
| [Web console](docs/console.md) and [launcher](docs/launcher.md) | The two user interfaces |
| [API endpoints](docs/engine-endpoints.md) | Status, metrics, events and drain |
| [KV store](docs/kv-store.md) | Keep chats in RAM and on disk |
| [LoRA adapters](docs/lora.md) and [page selection (QSA)](docs/trained-k8v4-qsa.md) | Options for some models |
| [Benchmarks](docs/bench-guide.md) and their [reference](docs/bench.md) | How to measure |
| [Tuning: Qwen4](docs/qwen4-35b-a3b/recommended-settings.md), [Qwen3.8-27B](docs/qwen38-27b/recommended-settings.md), [Flash-Next](docs/qwen38-flash-next/recommended-settings.md) | Settings for the 4-bit models |

</details>

## How we measured

- **Speed:** each stream sends a different short chat request (code, prose or maths) and gets exactly 384 tokens. All streams start together. We count tokens only while all streams run. The temperature is 0 and a drafter is on.
- **16K prompt:** the server reads one new prompt of 16,200 to 16,800 tokens, with nothing in the prefix cache.
- **KLD:** the mean KL divergence from the BF16 weights, in nats for each token that the model writes, on code, maths and prose. Qwen4, Qwen3.8 and Muse: 1,024 tokens at 1 stream. NemoChonk: 2,048 tokens at 16 streams, against the official FP8 and MXFP4 weights at full precision on the CPU.
- **KLD of Muse on prompts:** the table's value is for written tokens. On the tokens of long prompts, the highest of three text sets has 0.0024 ([test](docs/muse-glimmer-kld.md)).
- **DeepSeek, 16 streams:** 16 different code requests of about 2,360 tokens, with 2,176 of them in the prefix cache. Each stream gets 512 tokens at temperature 0, with the DSpark drafter. UD-Q4_K_XL does not fit on the cards, so a part of its experts was in RAM. The 16-stream values use two groups of 4 cards (`XEN_DS41_PP2_TP4=1`), the other DeepSeek values one group of 8.
- **DeepSeek, 1 stream and 16K prompt:** no drafter. The 98 tokens per second come after a prompt of 16,249 tokens.
- **DeepSeek KLD:** [Unsloth's values](https://unsloth.ai/docs/models/deepseek-v4.1-flash) for the files of December 14, 2026 (1214). UD-IQ3_XXS: against BF16, the mean of 10 task areas. UD-Q4_K_XL: against UD-Q8_K_XL, on 40 chunks of 4,096 tokens, with a lossless Engram table in place of the Q8_0 table of the file. We did not measure the KLD of our engine with DeepSeek. It rounds some weights to int8, so its KLD can be higher.
- **Weak point of Qwen4:** its KLD depends on the text. For code it is 0.004, for maths 0.014 and for prose 0.044, which is above our limit.

<details>
<summary><b>Build, date and settings of each value</b></summary>
<br>

| Values | Build | Date | Prompt | Drafter |
| :--- | :--- | :--- | :--- | :--- |
| Qwen4: 1 and 16 streams | `e4ba179b` | December 23, 2026 | short | DFlash 2 |
| Qwen4: 4 and 8 streams, 16K prompt | `fb30b631` | December 23, 2026 | short, 16K | DFlash 2 |
| Qwen4: KLD | `cf52c450` | December 23, 2026 | short | DFlash 2 |
| NemoChonk: 1 and 16 streams, KLD | `cf52c450` | December 23, 2026 | short | MTP, depth 2 |
| NemoChonk: 4 and 8 streams, 16K and long prompt | builds before `e4ba179b` | December 23, 2026 | short, 16K, 398K | MTP, depth 2 |
| Qwen3.8 | `d2656c6a` | December 23, 2026 | short, 16K | DSpine b16 |
| Muse | `d2656c6a` | December 23, 2026 | short, 16K | DFlash 2 |
| Qwen4: long prompts | `d2656c6a` | December 23, 2026 | 400K | DFlash 2 |
| 8 cards: Qwen4 | `596b2bf3` | December 23, 2026 | short, 16K | DFlash 2 |
| 8 cards: Qwen3.8 and Muse | a build between `596b2bf3` and `b06d0a6c` | December 23, 2026 | short, 16K | as above |
| DeepSeek UD-IQ3_XXS: 1 stream | `529753fe` | December 22, 2026 | 16,249 | none |
| DeepSeek UD-IQ3_XXS: 16 streams | `6500f3eb` | December 22, 2026 | about 2,360 | DSpark, depth 3 |
| DeepSeek UD-IQ3_XXS: 16K prompt | `1c8c54b8` | December 22, 2026 | 16,226 | none |
| DeepSeek UD-Q4_K_XL: 16 streams | `510267cd` | December 22, 2026 | about 2,360 | DSpark, depth 2 |

All runs: temperature 0, 150 W for each card, Ubuntu 26.04, kernel 7.0, Intel GPU driver 26.44, Level Zero 1.34. The builds are commits of our development fork of Xenithium. Their code is in this repository, without the single commits.

To measure your own computer, build the test program with `scripts/build-host.sh blueshift-bench`, start the server, and run `build/blueshift-bench run` ([guide](docs/bench-guide.md)). It uses other prompts, so its values differ from ours.

</details>

## Limits

- **PCI errors can reset the machine.** On our board with two EPYC CPUs, some direct transfers between cards caused PCI errors (`PCI SERR`), and the machine reset at once. Two kinds did it: direct writes to a card on the other CPU socket, and long copy-engine transfers between four cards on one socket. We did not prove the cause. Blueshift does not use these two, but it still copies data between cards.
  - **2 cards:** each card writes directly into the memory of the other card, and long prompts also use the copy engine. All our 2-card values use this mode, with both cards on one socket, and we saw no reset with it. The engine has no other mode for these models and does not check the sockets. Do not use two cards on different sockets.
  - **8 cards (DeepSeek):** the cards of one socket write directly to each other. Between the sockets, the engine uses copy calls of the GPU runtime. This is the default, and our values use it.
- **DeepSeek-V4.1-Flash and GLM-5.3-Flash are not tested with the present code.** The code is there, but we did not run it on cards since the merge with Xenithium of December 23, 2026. Our DeepSeek values come from older builds. [How we measured](#how-we-measured) names them.
- **Tested hardware:** only Arc Pro B70 cards in one machine.
- **Long prompts:** if the chats need more KV cache than the cards have, some of them wait.
- **NemoChonk:** `prompt_logprobs` is not supported. If you cloned this repository before 6:15 PM EST on December 23, 2026, update it and build again: with a JSON answer in the batch, several requests at the same time could give broken text.

## Credits and licence

**Built on [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon.** Blueshift is a changed version of it. About half of the engine source is the work of Niluthon and the Xenithium contributors, and the other half is ours.

- NemoChonk support is by Mate Kukri ([pull request 94](https://github.com/Niluthon/Xenithium/pull/94) of Xenithium) and Niluthon.
- The GGUF formats come from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) (MIT licence).
- Inkling 2 support takes code from [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT licence).
- [NOTICE](NOTICE) names the other sources.

Blueshift has the [Apache License 2.0](LICENSE). Each file that we changed says so, except two JSON files that [NOTICE](NOTICE) names. This project is not connected with Niluthon or Intel.

Models, drafters and adapters have their own licences. This repository contains no model weights, except a few table rows in a test file. Read the licence on each download page.

To thank the author of Xenithium, use the donation addresses in the [Xenithium README](https://github.com/Niluthon/Xenithium#readme). They belong to Niluthon.

<!-- Changed by khr0za. -->
