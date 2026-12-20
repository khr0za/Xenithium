# DeepSeek-V4-Flash-0731

The `deepseek4` backend reads a packed 43-layer Flash model. Each of eight
ranks owns eight query heads, one output group, 256 expert channels and
16,160 output vocabulary rows. Each rank keeps its own single KV latent,
compressor state and indexer keys. The first two layers use the raw window.
The next 41 alternate between CSA-4 with a top-512 indexer and HCA-128.

## Build and check the host packer

Use the project's oneAPI environment. The optional GGUF-only build skips
the tuning commands and device link for `xenithium-bake`. The default build
also includes the packer.

```sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_BAKE_GGUF_ONLY=ON
cmake --build build --target xenithium-bake xenithium-test-deepseek4-arch
ctest --test-dir build -R '^deepseek4-arch$' --output-on-failure
build/xenithium-bake gguf-pack-ds4 --gguf "$SHARD1" --out "$OUT" --dry-run
```

Set `SHARD1` to the first file in the five-part UD-Q4_K_XL set. It holds the
metadata and tokenizer. The packer accepts an unpadded metadata-only shard.
The dry run checks names, dimensions, types and expert ranges without
reading tensor payloads or creating the output folder.

To build the pack, use the same command without `--dry-run` and an empty
output directory. Allow about 14.63 GB plus space for headers and tokenizer
files. Keep the original shards at the paths used for packing. The
`native/XIQ.json` manifest references the expert bytes in those files.

| Source type | Count | Destination |
| --- | ---: | --- |
| F32 | 554 | F32 vectors and compressor position tables |
| F32 | 87 | BF16 hyper-connection matrices |
| Q8_0 | 512 | BF16 trunk matrices |
| BF16 | 43 | BF16 routers |
| I32 | 3 | I32 token-to-expert lookup tables |
| MXFP4 (39) | 129 | Native XIQ gate, up and down ranges |

The test fixture in `tests/data/deepseek4` records file offsets in bytes
and dimensions in GGUF order. It contains no model weights. Each MXFP4
block stores 32 values in 17 bytes. Eight blocks form one 256-value XIQ
group, exactly one rank's share of a down projection row.

## Serving Flash-0731

For 16 concurrent sequences with a 65,536-token context each, use

```sh
XEN_MODEL_ENV= build/xenithium-server --model "$OUT" --tp 8 --slots 16 --context 65536 \
    --kv bf16 --graphs 1 --prefill-chunk 512 --hot-rank '' --thinking off
```

The empty `XEN_MODEL_ENV` disables automatic preset selection. The empty
ranking path skips the optional ranking file when all experts fit. The server
accepts 1 to 16 slots. Each decode step advances one token
per active slot. The server splits each prompt chunk into batches of up
to 128 consecutive rows. With all experts resident, these batches use
dense prefill GEMMs, causal attention and grouped native MXFP4 XMX
gate, up and down projections. Leave `XEN_IQ_ROWS` unset for this path.
Cold experts use smaller batches with the CPU pool. The host attention
reference still takes one slot and one row.

Hybrid TP8 records decode graphs on demand when all experts are resident,
device attention is active and queue profiling is off. Widths round up
to 1, 2, 4, 8 or 16. Padding never writes to the KV cache. The two wire
parities have separate recordings because 43 layers alternate the starting
parity. A recording grows when a sequence exceeds its position bound.
Use `--graphs 0` or `XEN_STEP_GRAPHS=0` to run eagerly.

Each slot has a BF16 window and FP32 compressor state. Compressed KV and
LID keys default to BF16. To use E4M3FN for these arrays, set
`"compressed_kv_dtype": "fp8"` in the packed model's text configuration
and keep `--kv bf16` for the window. For 16 slots at 65,536 tokens the
estimated cache size per card is 6.985 GiB with BF16 or 3.625 GiB with
FP8. This excludes weights, RoPE, graph storage and scratch buffers. If
the sum of the configured contexts exceeds 1,048,576 tokens, slots share
that many tokens in 128-token pages. Admission reserves the prompt first.
Finishing a sequence releases its pages.

Use the server's batch adapter for multiple sessions. The public
single-sequence adapter and the inline `Model::position()` accessor still
describe slot zero. The pack uses the GGUF chat template. This backend
does not use the separate DSpark drafter.

Run `ctest --test-dir build -L host -R '^deepseek4-' --output-on-failure`
after building the DeepSeek 4 tests. Host tests check indexing, numerical
references and scheduling. Device accuracy, memory fit, graph replay and
throughput require a separate hardware run.
