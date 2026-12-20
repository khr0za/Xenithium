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

## Serving limits

Use `--model "$OUT" --tp 8 --slots 1 --kv bf16 --thinking off` with a
device build of the server. The adapter advances one token at a time,
including during prefill. The pack uses the GGUF chat template. The
separate DSpark drafter is outside this backend. Host checks do not
establish device accuracy, memory fit or throughput.
