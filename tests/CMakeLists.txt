# Changed by khr0za.
# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(settings LIBS xenithium_model)  # the settings catalog: entries, bindings, rules, the resolver, the snapshot, the docs tables
# every shipped preset: each key a setting of the catalog, each value one its arch takes
add_test(NAME settings-presets COMMAND blueshift-settings lint-presets WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(settings-presets PROPERTIES LABELS host TIMEOUT 60)
# `check FILE` names a key that is not a setting of this build, as the server's start does
add_test(NAME settings-check-unknown-key COMMAND blueshift-settings check tests/data/settings_unknown_key.env
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(settings-check-unknown-key PROPERTIES LABELS host TIMEOUT 60
                     PASS_REGULAR_EXPRESSION "settings_unknown_key.env:2: XEN_NOT_A_SETTING is not a setting of this build")
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
xenithium_test(adapter LIBS xenithium_model)  # a PEFT LoRA directory: refusals by name, the qwen35 placement on one and two cards
xenithium_test(dense-layout LIBS xenithium_model)  # a dense plan's slices per card on a synthetic checkpoint: the equal split, span tables, the MLP's columns and their guard
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(mla-host LIBS xenithium_pack xenithium_util)
xenithium_test(csa-host TIMEOUT 1800 LIBS xenithium_model)  # DeepSeek-V4.1 CSA reference (+ llama.cpp dumps of a 6-layer test model when present)
xenithium_test(ple-host LIBS xenithium_model xenithium_quant)
xenithium_test(ocast-host LIBS xenithium_model)  # activation steering: the bundle file, routes, profiles, think exit, loops, the state over drafts and trees
xenithium_test(engram-host LIBS xenithium_model)  # DeepSeek-V4.1 n-gram table: ids, IQ4_NL rows vs gguf-py, direct reads (skips without the model)
target_compile_definitions(xenithium-test-engram-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
target_compile_definitions(xenithium-test-tokenizer PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(chat LIBS xenithium_text)
target_compile_definitions(xenithium-test-chat PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(kv-store-host TIMEOUT 300 LIBS xenithium_serve)  # the KV store alone: keys, restart, limits, damaged files, a killed writer, two servers on one folder
xenithium_test(kv-store-engine-host TIMEOUT 300 LIBS xenithium_serve)  # the batch engine with the KV store over a model in host memory: restart, RAM level, preemption, admission, delete, cancels
xenithium_test(server LIBS xenithium_serve)
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(console TIMEOUT 180 LIBS xenithium_console)  # the web console: router, access, embedded app, engine proxy, event relay, server lifecycle (a stub engine)
target_compile_definitions(xenithium-test-console PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # config/console.example.env
xenithium_test(console-power TIMEOUT 120 LIBS xenithium_console)  # the console's power and cost: counters (wraparound), split by loop phase, quarter hours, day rollover, energy log, tariff, budget alert (a fake hwmon / RAPL tree)
xenithium_test(console-keys TIMEOUT 120 LIBS xenithium_console)  # the console's API keys: keys.json the server parses and accepts, names, require / last-key rules, the admin token
xenithium_test(console-settings TIMEOUT 120 LIBS xenithium_console)  # the console's catalogue, settings files with versions and undo, plan, presets (a stub plan)
xenithium_test(console-bench TIMEOUT 600 LIBS xenithium_console)  # the console's benchmarks and Lab: specs, presets, run files with import / export, bands, runs and experiments against a stub engine (relaunch and restore, the busy lease, cancel)
xenithium_test(bench-config TIMEOUT 60 LIBS xenithium_console)  # the server settings a bench run records: GET /xenithium/v1/config with the run's key, skipped without it; format and server_config in the run file (a stub server)
xenithium_test(models-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/download-model.sh: the rejections, the folder it picks, the git-LFS refusal (a stub git, no network)
target_compile_definitions(xenithium-test-models-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(containers-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/containers.sh and its callers: other containers refused, unseen ones never read as none (a stub docker)
target_compile_definitions(xenithium-test-containers-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(docker-health TIMEOUT 120 LIBS xenithium_launch)  # docker/healthcheck.sh: /health at the address the settings file gives the server (a stub curl)
# the dry run is the server's own --print-command: the sandbox links the built server
target_compile_definitions(xenithium-test-docker-health PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}" XEN_SERVER_BINARY="$<TARGET_FILE:blueshift-server>")
add_dependencies(xenithium-test-docker-health blueshift-server)
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant)
xenithium_test(mhc-host LIBS xenithium_model)  # GLM-5.3 mHC reference vs the golden llama.cpp states (skips without them)
xenithium_test(gguf-host LIBS xenithium_model)  # GGUF reader, dense decoders vs gguf-py
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(exchange-score LIBS xenithium_model Threads::Threads)  # its scorer off the step path: sync == thread, placement generations, exact hit counts
xenithium_test(expert-cache LIBS xenithium_model)  # the decode expert cache's policy
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool; the two halves and uneven spans)
xenithium_test(tp-blob LIBS xenithium_pack)  # a card's span of the expert columns: legality, scale rows, the int4 and FP8 per-card blobs tile the expert
xenithium_test(w8g32-host LIBS xenithium_pack)  # int8 with one scale per 32 k: quantiser, packed layout, a cols split == the whole
xenithium_test(nvfp4-host LIBS xenithium_pack)  # NVFP4: the packed layout as the kernels index it, the dropped scales
xenithium_test(moe-i8-host LIBS xenithium_pack)  # the signed int8 experts: quantiser, two-card blob and its size, W8A16 / W8A8 references; the 8-bit decode grid (rows 0-63), the W8A8 gate_up's items
xenithium_test(moe-i8g32-host LIBS xenithium_pack)  # int8 experts with a scale per 32 k: two-card blob and its size, the references vs the dequantised product
xenithium_test(qwen38-dense-bf16-host LIBS xenithium_model xenithium_pack)  # Qwen4-35B-A3B BF16 dense-trunk mode (--dense-bytes 2): plan, VRAM delta, pack parity, settings
xenithium_test(track-b-parity-host LIBS xenithium_pack xenithium_util)  # Track B / B2 kernel optimizations host numerical parity and launch rules
xenithium_test(cards LIBS xenithium_util)  # the Battlemage card table (B70 / B65 / B60 / B50), identification, XEN_EMU_CARD
xenithium_test(rt-b1-latency LIBS Threads::Threads)
xenithium_test(card-spans LIBS xenithium_util)  # one span per card from the cards' weights; the rows of a two-card call
xenithium_test(sha256 LIBS xenithium_util)  # SHA-256: the FIPS example digests, split feeds, the constant-time compare
xenithium_test(backoff LIBS xenithium_util)  # the wrong-token backoff of the console and the server: free tries, growth, cap, memory, client cap
xenithium_test(workers LIBS xenithium_util)  # host worker threads: every item once, shared callers, a throwing range, start / stop
xenithium_test(memory LIBS xenithium_memory)  # the memory calculator: pools, hot experts, host RAM, findings, JSON, words
xenithium_test(launch-shapes LIBS xenithium_util)  # the launch-shape choices by launch profile; which shipped W4 launches a B70 packs
xenithium_test(dec-profile-host LIBS xenithium_util)  # qwen38's decode profile: the stamps' marks, the layer and row-shape selection
xenithium_test(fused-host LIBS xenithium_util)  # a mixer launch that runs a decode sum itself: every message of a row once at the sum's slots, the rule that picks the form
xenithium_test(wire-host LIBS xenithium_util)  # TP4 peers and TP8 Hop 3 payload, staging slots and replay epochs
target_compile_options(xenithium-test-wire-host PRIVATE -fsycl -fsycl-host-only)  # SYCL bfloat16 and mailbox layout, no device code
xenithium_test(kda-host LIBS xenithium_pack xenithium_util)  # the KDA reference on real GLM layers vs numpy and llama.cpp golden data (skips without the files)
xenithium_test(moe-iq-host LIBS xenithium_pack)  # GLM IQ experts: dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-iq-ds-host LIBS xenithium_pack)  # DeepSeek IQ experts (iq1_m, iq2_xxs, iq2_xs, inter 2304): dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-iq-rows-int8-host LIBS xenithium_pack)  # moe_iq_rows INT8 XMX DPAS parity and unpadded TP8/TP4/TP2 Down-K chunk schedule
xenithium_test(moe-cpu-iq-host LIBS xenithium_pack)  # the CPU cold path's IQ kernels: AVX-512 == scalar bits, NMSE vs moe_iq_ref on GGUF experts
xenithium_test(moe-cpu-iq-ds-host LIBS xenithium_pack xenithium_model)  # the same on DeepSeek-V4.1-Flash experts (IQ1_M, IQ2_XS, inner 2,304); Q4_K_M's types on 4 cards vs gguf_dequant_row
xenithium_test(moe-shared-split-host LIBS xenithium_pack)  # glm53's shared expert split over the cards: the kernels' calls and scales == the replicated matrices'
xenithium_test(hobbit-splitmoe-host LIBS Threads::Threads)
target_include_directories(xenithium-test-hobbit-splitmoe-host PRIVATE ${PROJECT_SOURCE_DIR}/src)
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels (one thread and several), every PNG row filter, EXIF offsets, the inflate output cap
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(http LIBS xenithium_serve)  # the HTTP request parser: body framing, the body limit near 2^64, Content-Length with chunked
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference; one thread == several
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(muse-glimmer-arch LIBS xenithium_model)  # Muse Glimmer 1.5 arch module: config, tensor map, dense plan and budget on a sparse checkpoint, the CPU reference vs transformers
target_compile_definitions(xenithium-test-muse-glimmer-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(glm53-arch LIBS xenithium_model)  # GLM-5.3-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
target_compile_definitions(xenithium-test-glm53-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(deepseek4-arch LIBS xenithium_model xenithium_text)
xenithium_test(deepseek4-batch LIBS xenithium_model)
xenithium_test(deepseek4-dspark LIBS xenithium_model)
xenithium_test(deepseek4-launch LIBS xenithium_model)
xenithium_test(deepseek4-serve LIBS xenithium_serve xenithium_model)
xenithium_test(deepseek4-mxfp4 LIBS xenithium_pack)
xenithium_test(deepseek41-arch LIBS xenithium_model)  # DeepSeek-V4.1-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
xenithium_test(deepseek41-dspark LIBS xenithium_model)
xenithium_test(deepseek41-pp2-tp4 LIBS xenithium_model)
xenithium_test(deepseek41-fuse-host LIBS xenithium_pack xenithium_model)
xenithium_test(deepseek41-b1-dense-host LIBS xenithium_pack xenithium_model)
xenithium_test(deepseek41-prefill1024-host LIBS xenithium_pack xenithium_model)
xenithium_test(basalt-csa-wide-host LIBS xenithium_pack xenithium_model)
target_compile_options(xenithium-test-basalt-csa-wide-host PRIVATE -fsycl -fsycl-host-only)  # verifies csa.hpp descriptors & FP8/FP4/tree host parity without GPU
xenithium_test(basalt-moe-shared-numa-host LIBS xenithium_pack xenithium_model)
target_compile_options(xenithium-test-basalt-moe-shared-numa-host PRIVATE -fsycl -fsycl-host-only)
target_include_directories(xenithium-test-basalt-moe-shared-numa-host PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels)
target_compile_definitions(xenithium-test-deepseek41-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(glm53-serve LIBS xenithium_serve xenithium_model)  # the glm53 serving adapter over a fake model, alone and behind the batch engine
xenithium_test(deepseek41-serve LIBS xenithium_serve xenithium_model)  # the deepseek41 serving adapter over a fake model, the option checks, the exchange switches
target_compile_options(xenithium-test-deepseek41-serve PRIVATE -fsycl -fsycl-host-only)
xenithium_test(basalt-sam-prefix-host LIBS xenithium_serve xenithium_model)  # Basalt Brief 4+5: dual-order SAM drafter, DS41 prefix KvPages + prefix_anchor + RAM archive, mixed-load ITL guard
xenithium_test(glm53-mtp-host LIBS xenithium_model)  # GLM-5.3 MTP block 45: the expert repack (Q2_K / Q3_K / Q4_K -> the types of the iq4 / iq3 / iq2 sidecar formats), the reference pass and its rollback
xenithium_test(inkling2-host LIBS xenithium_model xenithium_eval)  # Inkling 2: the .basalt container (a synthetic pack, each refusal), the _logits_ base reader and Basalt's KLD row score
xenithium_test(inkling2-kernels TIMEOUT 600 LIBS xenithium_pack)  # Inkling 2 host reference: NVFP4 / Q8_0 blocks by hand, SiTU, clip, shortconv, relative attention with a sink, the 48-visit walk, T = 1 vs windows vs rollback on a tiny model
xenithium_test(inkling2-tp2 TIMEOUT 600 LIBS xenithium_pack)  # Inkling 2 TP2 shards: attention heads and O columns, NVFP4 / Q8_0 expert channels (row and DPAS packs), LM head rows and the pick merge vs one card
xenithium_test(inkling2-pack LIBS xenithium_pack)
# Inkling 2 DSpark drafter, host reference only: fuse + RoPE, the block mask, the Markov recurrence, exhaustive vs screen head, prefix acceptance, Q8_0 vs BF16 block weights
xenithium_test(dspark-host TIMEOUT 600)
target_sources(xenithium-test-dspark-host PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels/drafter/dspark.cpp ${PROJECT_SOURCE_DIR}/src/arch/inkling2/dspark.cpp)
target_include_directories(xenithium-test-dspark-host PRIVATE ${PROJECT_SOURCE_DIR}/src)  # Inkling 2 device tile layouts: pack then unpack == the native decode, the half split, the host twin of the expert kernels

# ---- gpu ---------------------------------------------------------------------------------------------------------------
xenithium_test(l0 GPU TIMEOUT 120 LIBS xenithium_rt)
xenithium_test(kernels GPU LIBS xenithium_kernels)
xenithium_test(nemochonk-kv-extents-host)  # KvExtents: random reservations, the moves applied to a model of the pool
xenithium_test(nemochonk-kv-pins-host)  # KvPins: copies beside moves of the same pages
xenithium_test(nemochonk-image-host LIBS xenithium_model)  # the image processor vs mistral-common
xenithium_test(nemochonk-topk GPU LIBS xenithium_arch)
xenithium_test(nemochonk-prefill GPU LIBS xenithium_arch)  # the prompt kernels vs the ones decode runs
xenithium_test(w4kn GPU LIBS xenithium_kernels)  # onednn-refactor: the kn-layout decode GEMM vs w4a16_gemm_rows
xenithium_test(head GPU LIBS xenithium_kernels)
xenithium_test(moe GPU LIBS xenithium_kernels)
xenithium_test(moe-fp8 GPU TIMEOUT 1800 LIBS xenithium_kernels xenithium_model)  # FP8 E4M3 expert kernels bit-exact vs fp8_gate_up_ref / fp8_down_ref; the block on synthetic and (XEN_FP8_CKPT) real experts
xenithium_test(moe-iq GPU TIMEOUT 600 LIBS xenithium_kernels)  # GLM IQ experts: the ESIMD gate_up / down vs moe_iq_ref (--bench: card timing)
xenithium_test(moe-iq-ds GPU TIMEOUT 600 LIBS xenithium_kernels)  # DeepSeek IQ experts (5-block down, padded h): ESIMD gate_up / down vs moe_iq_ref (--bench, --bench-decode)
xenithium_test(moe-cpu-iq GPU TIMEOUT 900 LIBS xenithium_kernels)  # GLM cold IQ experts on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-cpu-iq-ds GPU TIMEOUT 1200 LIBS xenithium_kernels)  # DeepSeek cold IQ experts (layers 0, 10) on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-iq-route GPU TIMEOUT 600 LIBS xenithium_kernels xenithium_model)  # GLM-5.3 route (sigmoid_norm), no shared gate, act_clamp; `--host`: host part only
xenithium_test(hc-steer GPU LIBS xenithium_kernels)  # activation steering of the streams against a double reference; unsteered rows bit for bit
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(kda GPU LIBS xenithium_kernels)  # the KDA decode block on real GLM layer 0 weights (skips without the weight dump)
xenithium_test(qsa GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(mla GPU TIMEOUT 900 LIBS xenithium_kernels)  # MLA + DSA decode vs mla_ref (XEN_MLA_CARDS, XEN_MLA_WTS)
xenithium_test(csa GPU TIMEOUT 900 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA decode vs csa_ref on the 6-layer test model (XEN_CSA_CARDS)
xenithium_test(csa-index GPU TIMEOUT 1800 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA compressor, indexer and selection vs csa_ref (XEN_CSA_CARDS, XEN_CSA_GGUF, XEN_CSA_GOLDEN)
# MLA + DSA decode times on one card (TP2 half: 32 q heads, no two-card pair_reduce; XEN_BENCH_CARD). Not a ctest.
add_executable(xenithium-bench-mla bench_mla.cpp)
xenithium_sycl(xenithium-bench-mla)
target_link_libraries(xenithium-bench-mla PRIVATE xenithium_kernels)
# The CSA weight projections (csa_proj.hpp) on one card, the TP2 half: k split sweep and the projection chain. Not a ctest.
add_executable(xenithium-bench-csa-proj bench_csa_proj.cpp)
xenithium_sycl(xenithium-bench-csa-proj)
target_include_directories(xenithium-bench-csa-proj PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels)
target_link_libraries(xenithium-bench-csa-proj PRIVATE xenithium_kernels)
# Real trained weights and both reserved B60s are required; not a default ctest.
add_executable(xenithium-check-trained-qsa-storage check_trained_qsa_storage.cpp)
xenithium_sycl(xenithium-check-trained-qsa-storage)
target_link_libraries(xenithium-check-trained-qsa-storage PRIVATE xenithium_arch)
# XRV replay of the trained QSA decode score stage: the FMA reference vs the XMX scorer (XEN_QSA_XMX_SCORE) on fixed inputs,
# timing + top-512 identity against an fp64 CPU reference (exit 1 on a selection mismatch beyond near ties). Not a default ctest.
add_executable(xenithium-xrv-qsa-trained-score xrv_qsa_trained_score.cpp)
xenithium_sycl(xenithium-xrv-qsa-trained-score)
target_link_libraries(xenithium-xrv-qsa-trained-score PRIVATE xenithium_kernels)
# The CPU cold path's speed on GGUF IQ experts (both pools, experts spread over the GGUF map). Not a ctest.
add_executable(xenithium-bench-moe-cpu-iq bench_moe_cpu_iq.cpp)
xenithium_host(xenithium-bench-moe-cpu-iq)
target_link_libraries(xenithium-bench-moe-cpu-iq PRIVATE xenithium_pack)
# DeepSeek-V4.1 n-gram table: read time of 48 rows (direct reads), idle gaps, a second reader, a 4K prompt. Not a ctest.
add_executable(xenithium-bench-engram bench_engram.cpp)
xenithium_host(xenithium-bench-engram)
target_link_libraries(xenithium-bench-engram PRIVATE xenithium_model)
# The KDA decode block's launch times on one card (TP2 half of a GLM-5.3-Flash layer, synthetic weights). Not a ctest.
add_executable(xenithium-bench-kda bench_kda.cpp)
xenithium_sycl(xenithium-bench-kda)
target_link_libraries(xenithium-bench-kda PRIVATE xenithium_kernels)
xenithium_test(gqa GPU LIBS xenithium_kernels)
xenithium_test(tqsa-accept GPU LIBS xenithium_kernels)  # XEN_ACCEPT_BATCH: batched == per-segment accept, byte for byte
xenithium_test(gqa128 GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-flint GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-muse GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-muse-host)  # Muse Glimmer shape: window splits, KV ring pages, gate columns, one attention row cut and merged (no SYCL, no card)
xenithium_test(moe-aff GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(dflash GPU LIBS xenithium_kernels)
xenithium_test(dflash-muse-host LIBS xenithium_model)  # Muse Glimmer drafter: NVFP4 decode and card slices, logit cap, 16-row block words (no SYCL, no card)
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(lora GPU LIBS xenithium_arch)  # LoRA deltas: lora_apply vs the host reference through the loaded adapter, zero-adapter invariance, the guards
xenithium_test(engram GPU LIBS xenithium_kernels)  # DeepSeek-V4.1 n-gram table block vs the host reference, and its time
xenithium_test(engram-golden GPU LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 n-gram table block on the card with the real weights vs the golden llama.cpp states (skips without them)
xenithium_test(mate-ob GPU LIBS xenithium_arch)  # deepseek41 attn_output_b on a quarter of the rows: every fp32 bit == the full call, and the mates' slice copies (8 cards)
xenithium_test(qwen38-vram GPU LIBS xenithium_arch)  # the one-card fetch's sizing and buffers, the reads histogram's readers (no card needed; the arch library's SYCL headers)
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(mhc GPU LIBS xenithium_kernels)  # GLM-5.3 mHC pre / post vs the host reference
# The mHC pair's launch times on one card (GLM shape, 1 row). Not a ctest.
add_executable(xenithium-bench-mhc bench_mhc.cpp)
xenithium_sycl(xenithium-bench-mhc)
target_link_libraries(xenithium-bench-mhc PRIVATE xenithium_kernels)
xenithium_test(w8g32 GPU LIBS xenithium_kernels)  # its decode and prefill kernels vs the host reference, a row's bits at every row count
xenithium_test(nvfp4 GPU LIBS xenithium_kernels)  # its expansion, decode and prefill kernels vs the bf16 kernels on the expanded weights
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-rows GPU LIBS xenithium_gpu_engine)  # a model's image rows as files for scripts/vision_ref.py; skipped without arguments
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)
# The GGUF IQ expert store in host mode (no card is used; a SYCL target because xenithium_arch is): placement, card blobs
# and resolve() vs the GGUF bytes. Needs the GLM-5.3-Flash GGUF (skips without it).
xenithium_test(iq-store-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-host PROPERTIES LABELS host)
# The same store with DeepSeek-V4.1-Flash's shape (inter 2,304) on a deepseek41 pack. Skips without the pack.
xenithium_test(iq-store-ds-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-ds-host PROPERTIES LABELS host)
# The store's direct cache (XEN_DIRECT_LRU: O_DIRECT readers, the slots' clock) and its full slab (direct_full: extent
# sizes, the read of every cold expert, the exchange's way back from the card blobs) on a pack that the test writes. No card.
xenithium_test(iq-store-direct-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-direct-host PROPERTIES LABELS host)
# The store on the cards: load report, verify(), VRAM read-back. Skips without --model.
xenithium_test(iq-store GPU TIMEOUT 600 LIBS xenithium_arch)
# The live expert exchange on the cards with recorded routes: blob bytes at each table change, check_tables, hit rate
# vs the replay, tick never waits. Skips without --model / --routes.
xenithium_test(exchange GPU TIMEOUT 600 LIBS xenithium_arch)
