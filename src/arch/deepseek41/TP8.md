# DeepSeek V4.1 Flash on eight B70s

The wave 4 build could decode IQ1_S on eight cards. It could never select the grouped XMX expert path on eight cards. That distinction matters for long prompts. Each 32-token step routes at most 192 assignments across 384 experts per layer. A 2,108-token prompt provides 12,648 assignments per layer if grouped, or about 33 per expert on average. Actual reuse depends on routing skew.

## What the archived runs show

All rates below are aggregate tokens per second from uncached 2K runs. These measurements predate the compute changes here.

| Build | MHz | B | Prefill | Decode | Mean time to first token, s |
|---|---:|---:|---:|---:|---:|
| DeepSeek TP8 wave 4 | 1800 | 1 | 103.2 | 30.66 | 20.477 |
| DeepSeek TP8 wave 4 | 2100 | 1 | 190.4 | 30.59 | 11.086 |
| DeepSeek TP8 wave 4 | 2100 | 16 | 212.1 | 46.79 | 159.053 |
| DeepSeek TP8 hybrid | 2100 | 1 | 257.4 | 23.46 | 8.190 |
| DeepSeek TP8 hybrid | 2100 | 16 | 427.4 | 85.60 | 78.953 |
| Qwen Flash Next DP2 DFlash | 2100 | 1 | 4,072.5 | 134.44 | 0.524 |
| Qwen Flash Next DP2 DFlash | 2100 | 16 | 11,854.3 | 753.20 | 2.877 |

The B16 wave 4 prefill figure is 16 × 2,108 tokens divided by 159.053 seconds. Mean TTFT includes scheduling and contention. Per-request decode at B16 was 2.92 tokens/s. Qwen used different weights, data parallel replicas and DFlash. These totals cannot isolate a kernel or assign a percentage of the gap to IQ, attention, storage or routing.

The source files on core4 are under `/srv/data/asrock-llm/results/`.

- `task785-wave4/ds41_tp8_dma/ds41_xen_tp8_2k_b*.json` and `task785-wave4/xenithium-opt-asrock-8gpu-final.patch`. The latter is the base commit `faa98f36` over `fa43d453`.
- `task789-track1/ds41_tp8_hybrid/ds41_tp8h_2k_b*.json` and `task789-track1/xenithium-opt-asrock-8gpu-task789.patch`. The hybrid patch is a separate experiment. Its profile logs cover GLM. No DeepSeek kernel timings or per-run expert placement logs accompanied the JSON.
- `task785-wave2a/suite2b_flash_next/fn_dp2_df_2k_b*.json`.

## Where the work goes

1. **Prompt size.** The server uses the larger of 512 and the group size unless `--prefill-chunk` overrides it. The backend rounds to whole steps. GLM reads `XEN_PROMPT_GROUP`. DeepSeek reads `XEN_DS_PROMPT_GROUP` and `XEN_DS_PROMPT_GROUP_ROWS`. Its default request for 4,096 rows is capped by a 512 MiB group budget and a 3 GiB free VRAM floor. A group still runs attention in steps of up to 32 consecutive positions. A 2,108-token prompt needs 66 such steps. The 160-row CSA ring protects a 128-row window, and route masks hold 32 bits. Raising the step limit alone would break both.
2. **Routing.** In wave 4, `Model::setup_group` returned early without a CPU pool. This sent an all-resident pack through `StepAdapter::run_prompt`, `Model::step` and `submit_step`, including a vocabulary projection and pick per step. With cold experts, `prefill_group` ran attention and `moe_route_group` per chunk in pass A. It waited for the mailboxes, computed a group of cold requests, then reran the router inside each pass B `moe_decode`. The replicated bf16 router scores 384 experts, ranks by sqrt(softplus) plus bias, then normalizes six unbiased weights. A shared expert also contributes. The CPU fallback still needs the pass B protocol.
3. **IQ dispatch.** The old stream check admitted TP2 only. The DPAS checks required a padded five-block down window and a multiple of 128 gate columns. TP8 has 2,304 / 8 = 288 columns, a tail of 32 and two down blocks. Consequently the target used ESIMD integer dot products with prequantized activations. The old padded down kernel processed one routed row per pass. Gate/up already reused weights across rows. Decode still has little reuse when 16 sequences route to many distinct experts.
4. **Shared MLA.** The implementation uses compressed sparse attention. Each chunk runs `csa_prep`, source-only `csa_index` and `csa_decode` across 40 layers. After the first two window-only layers, compression is 2:1. KV sources are 2, 8, 14 and 20. Additional index sources are 24, 28, 32 and 36. The projection, compressor and index work is replicated across cards. Layer 20 supplies up to 2,048 candidate blocks of eight. When at most 512 compressed rows are visible the original code already avoided scoring, but still built identical prefix selections. Above this threshold the scores depend on each indexer's own queries.
5. **Engram and synchronization.** Layers 1 and 14 consume 48 IQ4_NL rows per token in total. Host hashing, cache misses, direct reads, dequantization and staging were on the submission path. With groups, `XEN_DS_GROUP_CHECK=2` waits after both passes on TP8. `XEN_DS_PASSB_DRAIN=1` also keeps the pass B wait when the check level is lower. The previous wire diagnostics waited separately for copies from each card. Turning off the drain risks reusing live mailboxes.
6. **Communication.** A full step has 40 attention and 40 MoE sums before the final pick. Wave 4 OctDma uses three XOR hops, each with a copy, flag, wait, copy and add. With DMA active this is 1,200 queue operations per card for those 80 sums alone. At one row the default `XEN_TP8_DMA_MIN_ROWS=2` already keeps ESIMD. The separate hybrid patch uses four operations per sum and dispatches when DMA is available even at B1. Its B16 gain is evidence of a substantial communication cost. Its B1 latency rose from 32.69 to 42.63 ms/token. The reported 9.5 ms submission estimate is consistent with this delta. The totals alone cannot prove that attribution or predict 50 tokens/s.

## What changed

- The new TP8 stream path accepts the observed 5,120 × 2,304 IQ1_S and IQ2_XXS mix. In the UD-IQ1_S headers, gate/up use IQ1_S in layers 0–29 and 35–38 and down uses it in 0–19. The other routed matrices use IQ2_XXS. Resident layers route the whole group once. Streamed layers reuse pass A picks for hot and cold pieces. The shared expert runs once per row. The original CPU path remains available for low cold reuse or insufficient ring space.
- XMX uses bf16 DPAS and fp32 accumulation. Inactive tail threads still stage activations and reach all barriers. Card c writes 288 live columns at 32 × c and zeros the two sides of its 512-column window. Each IQ1_S block is 50 bytes. A full gate row is 1,000 bytes. Down rows on TP2, TP4 and TP8 are 250, 150 and 100 bytes respectively. Only the first two require the ODD half-dword adjustment. The kernel skips empty 16-row subtiles and stages the 8 KiB LUT in shared local memory on 16/32-row tiles. The 64-row tile already uses 64 KiB for activations.
- DecIq1s forms the delta bias once for each group of 32 weights. The two-block prequantized down kernel processes four columns and up to four routed rows, with smaller passes for sparse masks. The packed weight arithmetic is bit-exact on the host. The bf16 prompt path and the int8 decode path have different rounding points.
- One pinned ID buffer feeds a group gather directly into each residual. The group reads Engram while layer 0 runs. Eager steps start the read before submission and finish before the first consumer. The grouped route reuses one scratch record per card. Short-context CSA reuses layer 20's prefix for later index-only sources of the same ratio. KV stores and scored selections are preserved. Ordinary eager prefill skips intermediate heads unless callers need logits, dumps or profiling.
- TP8 decode records one graph per card for each live row count from 1 through 16. An independent-slot batch and a consecutive verify chain use separate entries. Padding could overwrite a real slot. A change in the CSA bound or either wire parity replaces that entry. All 40 layers together preserve parity. The graph reads the current segment records, tokens, Engram rows and placement tables at stable addresses. Recording failure selects eager execution for that shape. The model never retries a partial launch.
- Token IDs and wire status move to pinned buffers within the graph. The synchronous step API waits at the output boundary for all cards. Engram preparation still runs before replay. The rank-zero token accessor reads the completed copy.
- With resident Hybrid TP8 and profiling off, each rank submits its CSA chunks in parallel with the other ranks. The CPU waits for submission threads at each pass. The GPU queues run in order through both passes with a final wire check. The default no longer drains all queues twice per layer. The expert pass uses as many group rows as its scratch budget allows. A 2,108-token group still needs 66 attention chunks. Its contiguous expert results need only 17 reductions of up to 128 rows. Both passes advance the same wire parity once per actual reduction. The CPU pool and diagnostic modes retain their checks.

## How to compare builds

Use the same pack, prompt tokens, placement, reserve, context, clocks and queue settings. Record the startup group message and hot/cold counts. Run one change at a time when GPU testing is authorized.

| Case | Settings or observation |
|---|---|
| Eager baseline | `XEN_DS_PROMPT_GROUP=0`, `--graphs 0`. Keep default wire checks. |
| Grouped TP8 XMX | `XEN_DS_PROMPT_GROUP=1 XEN_DS_PROMPT_GROUP_ROWS=4096 XEN_DS_PROMPT_STREAM=1 XEN_DS_PROMPT_STREAM_XCHG=1 XEN_DS_PROMPT_STREAM_EXPERTS=1`. Leave `XEN_IQ_ROWS` unset. Confirm the log says stream on. |
| Cold experts | Default stream reserve is 1,536 MiB per card, pass size 512 rows and cold pairs per distinct cold expert threshold 12. Record stream/pool layers, fill time, reads, hit rate and pass A/B times. A reservation can displace hot weights. |
| TP8 replay | Use `XEN_STEP_GRAPHS=1` with `--graphs 1`. Disable queue profiling and dumps. Check the recorded rows and segment mode for B1, B2, B4, B8 and B16. Measure warmed steps separately from recording. |
| Resident prefill comparison | Use `XEN_DS_GROUP_CHECK=2 XEN_DS_PASSB_DRAIN=1 XEN_DS_PROMPT_STREAM_PASS=512` for the old submission order and pass limit. Remove these overrides for parallel submission and automatic sizing. |
| Correctness | Compare greedy tokens, router IDs and logits. Test 31/32/33 rows, positions 127/128 and 1,024–1,026, repeated slots, partial tails, prompt logprobs and a context boundary. Require zero sticky wire errors and pool timeouts. |

## DSpark 1017

Read-only inspection of `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` found GGUF v3, architecture `dflash`, 57 metadata entries and 78 tensors. The file is 7,976,914,240 bytes. Its nine routed expert tensors use MXFP4 (type 39). Dense and shared projections use Q8_0, both rank-256 Markov tables use bf16, and the confidence projection uses fp32. Inkling 2 expects a 2,304-wide Basalt model, four features, eight positions and recurrent weights. The 1017 file needs a different block implementation. This checkout has no `src/spec/` directory. The integration uses the existing StepModel and BatchEngine interface.

Use `--slots 1 --mtp dspark` for a sidecar in the target pack or `--slots 1 --mtp DIR` for its directory. Keep at least two step rows, or six for full depth. The loader validates metadata, tensor shapes, types and extents before using mapped views. The normal serving path leaves the drafter off.

`--mtp dspark` selects `dspark-1017-tp8` on eight cards. Set `XEN_DS_DSPARK_HOST=1` for the original `dspark-1017-host` reference. Two and four cards retain the host reference.

1. Each GPU stores 640 channels from each of the three layer inputs in a 133-row ring. Verification can write up to five rejected rows. Only accepted positions enter the 128-row KV cache. The Q8_0 feature projection uses the corresponding columns of all three taps and one Hybrid TP8 sum.
2. Each card owns eight query heads, one output group and 288 neurons of each routed and shared expert. It runs lagged mHC, noncausal draft attention, three routed MXFP4 experts and one shared Q8_0 expert. The three layers use six more Hybrid TP8 sums. BF16 rounding occurs at the mHC and wire boundaries.
3. Each rank uses its target vocabulary projection and both local BF16 Markov tables. The pick wire carries the winning FP32 key and the next 256-value latent through the three XOR hops. Only proposal IDs and wire diagnostics return to the CPU. The target embedding table remains pinned as in normal decode. Confidence is a host diagnostic and the engine consumes only IDs.
4. With graphs on, the full five-row forward pass and accepted prefixes of one through six rows have separate recordings. Long prompt commits and short final drafts run eagerly on the devices. The target verifies the anchor plus up to five proposals. Rejection rewinds the slot position and n-gram history.

The weight allocation is about 0.963 GiB per rank. Small shared projections, routers and mixers are replicated. Including draft cache and scratch gives about 0.972 GiB before allocator rounding. Startup prints the allocation size. This estimate excludes target buffers, graph storage and driver overhead.

## Host evidence

The packed IQ test covers every grid index, scale and delta sign in 1,024 blocks. The 2,048 scalar grid entries matched llama.cpp's `ggml-common.h`. The in-tree scalar port of `dequantize_row_iq1_s` and the packed arithmetic had `max_abs_diff=0` with zero differing fp32 blocks. Optional external IQ tensors were unavailable.

The sidecar test uses a sparse synthetic payload with the 78 original descriptors. It also ran against the full saved header. It rejects missing payloads, passes a signal through Q8_0 injection and attention, exercises an MXFP4 high nibble and predicts 7 → 11 → 13 with the expected confidence. A separate fake target checks full agreement, rejection at draft indices 0, 1 and 4, greedy correction, a new request and a three-token budget through BatchEngine. The synthetic Engram test checks 32 worker-read tokens and the next cached token. The selected host CTest set covers DeepSeek architecture, serving, DSpark, IQ, CPU experts, Engram, CSA and Inkling DSpark. SYCL/ESIMD object builds cover the changed translation units. No GPU command, real-weight generation, final device link or speed test was run.

The combined patch previously passed all eight selected host tests on core4. DeepSeek serving passed 69 checks, the IQ layout and decoder passed 37, and the CPU IQ synthetic test passed 71. External GGUF and CSA golden comparisons were skipped. IntelLLVM 2026.2.1 compiled `moe_iq.cpp`, `moe_iq_rows.cpp`, `model.cpp`, `model_group.cpp`, `head.cpp` and `serve.cpp` to objects. The IQ implementation is in `d9f05bae` and the model and adapter in `b62a25d8`.

The TP8 extension adds host coverage for fresh positions and reordered slots, independent versus consecutive rows, and parity across unequal pass lengths. A synthetic 65-row IQ1_S projection checks all eight overlapping down windows. The DSpark test compares the three-tap projection and both compact down formats with GGUF, checks the gate and up partitions, and compares five sharded Markov picks with the host draft. The fixture uses zero head logits. These tests cannot establish real-weight GPU parity, wire behavior, memory use or throughput.

Before deployment, compare warmed greedy output and acceptance with the same prompts in both modes. Include a cache wrap, rejection at each depth and a new sequence. Require zero wire errors. Compare the time in grouped expert kernels, CSA and communication before testing EP8 or TP4×EP2. Whole-expert placement can reduce duplicated down windows but adds token transfers and load imbalance.

To repeat the host checks in an existing configured build, set `BUILD` to its path and run from the repository root.

```sh
/srv/data/xen-build-slot.sh ninja -C "$BUILD" -j4 \
  xenithium-test-deepseek41-{arch,serve,dspark} \
  xenithium-test-{moe-iq-ds,moe-cpu-iq-ds,csa,engram,dspark}-host
ctest --test-dir "$BUILD" -L host -j3 --output-on-failure \
  -R '^(deepseek41-(arch|serve|dspark)|moe-iq-ds-host|moe-cpu-iq-ds-host|engram-host|csa-host|dspark-host)$'
"$BUILD"/xenithium-test-moe-iq-ds-host
```
