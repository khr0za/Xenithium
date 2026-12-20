# DeepSeek V4.1 Flash on two TP4 groups

Set `XEN_DS41_PP2_TP4=1` for the DeepSeek 4.1 server. It selects devices 0–7 in loader order. This assumes that devices 0–3 share socket 0 and devices 4–7 share socket 1. Use `--graphs 1` without queue profiling for replay. Use `--mtp dspark` with 1 to 16 slots and at least six step rows for five proposals. See the [shared draft settings](TP8.md). The normal TP path remains the default.

## State at the boundary

| Layers | Window | Compressed KV source | Index source |
|---|---|---|---|
| 0–1 | Local to each layer | None | None |
| 2–7 | Local | 2 | 2 |
| 8–13 | Local | 8 | 8 |
| 14–19 | Local | 14 | 14 |
| 20–39 | Local | 20 | 20, 24, 28, 32, 36 for successive groups of four |

Layer 20 starts a new KV cache, changes compression from two tokens per row to one and produces the candidate blocks. All candidate consumers are on Stage 1. The open compressor blocks stay on Stage 0. Moving the split later would require sharing layer 20's state. The loader checks the parsed source map.

Stage 0 owns token history, the embedding gather and both Engram additions at layers 1 and 14. Each stage loads its own attention, mixer, router and expert weights with global layer numbers. Expert placement is fixed after loading. Each rank handles 16 query heads, two output groups and 576 routed expert columns.

Stage 0 finishes the FFN post at layer 19. The next attention pre needs all four residual streams and the previous mix's four FP32 pre coefficients. Keeping the whole mix record avoids a pack kernel. Each rank sends one contiguous buffer per microbatch to rank +4. The buffer contains all live BF16 streams followed by the FP32 mix records. This costs 40,960 + 96 bytes per row per rank. No KV, selection, Engram table or expert activation crosses the split.

Both groups borrow the same Level Zero context. Their device lists and peer mailboxes are disjoint. Only the sender queues' `memcpy` calls receive remote device addresses. The host publishes a monotonically increasing completion number after all four events finish. Each stage records four local graphs, one per rank, with the transfer outside the graphs. Each stage performs 20 attention and 20 expert reductions, preserving both parity bits.

Independent batches of 2–16 slots split into two microbatches. The second stage submits before the first stage starts the next chunk. The decoder keeps the first picks and logits until the batch finishes. Consecutive prompt chunks use the same overlap, with at most 32 rows per chunk. Each verification microbatch contains whole chains, including the anchors. The split rounds the first half up to a whole number of slots. The host passes the chosen ID or up to five proposal IDs back through the batch engine. Both stages rewind to the accepted position. Only Stage 0 truncates token history. Only accepted features enter the draft cache.

Stage 1 owns the target head, tap inputs 37–39 and all three DSpark layers. With DSpark, each rank has its own target embedding in VRAM. Feature projection, six block sums and the two-hop Markov picks use only ranks on socket 1.

## Per-card allocation estimate

These are requested bytes for the UD-IQ1_S mix in TP8.md, int8 dense matrices, all experts hot, a 4,096-token context and 32-row step buffers. Driver allocations, allocator rounding and graph storage are additional. The embedding on Stage 0 occupies 1,323,827,200 bytes of pinned host RAM. The Engram table uses the host page cache when available RAM exceeds the table size plus 64 GiB. Set `XEN_ENGRAM_PREWARM=0` to skip prewarming.

| Allocation | Cards 0–3 each | Cards 4–7 each |
|---|---:|---:|
| Dense weights excluding draft embedding | 1,979,482,112 | 1,825,304,576 |
| Routed experts | 14,753,464,320 | 17,490,247,680 |
| Target buffers, wires, RoPE and tables | 246,305,344 | 247,780,288 |
| Window, KV and open blocks per slot | 11,534,336 | 8,519,680 |
| Page table per slot | 128 | 256 |
| Local embedding for DSpark | 0 | 1,323,827,200 |
| **16 slots without DSpark** | **17,163,803,200** | **19,703,788,480** |

The 16-slot total includes 4,136,960 bytes for up to 32 rows of first-microbatch logits per Stage 1 card. The startup log reports the loaded dense, expert, per-slot and DSpark allocations.

The archived TP8 server runs used 65,536 tokens per slot. Their 17.15 GiB of hot experts per card agrees with the UD-IQ1_S calculation of 17.1533 GiB at TP8. For that context, the split adds 129,499,136 and 87,162,880 bytes per slot for CSA state, respectively. The page tables, RoPE tables and index scratch also grow.

| 65,536-token capacity | Cards 0–3 each | Cards 4–7 each |
|---|---:|---:|
| 16 slots without DSpark | 19,086,660,160 | 21,001,462,720 |

The total GGUF size includes the host-side Engram table. It cannot predict VRAM residency by simple division across eight cards. Other expert mixes change the budget.

## Host checks

The `deepseek41-pp2-tp4` test compares every layer's BF16 residuals using the CSA and lagged mHC references, synthetic projections and IQ down rows. It reduces hidden and low-rank widths and retains the 64 heads, 512-wide latents and 2,304 expert columns. It also checks peer pairing, completion order, prompt overlap, slot metadata and rollback. The `deepseek41-arch`, `deepseek41-dspark` and `deepseek41-serve` tests cover dense allocation, sharded draft arithmetic and speculative acceptance. These tests cannot establish GPU timing, physical topology, or bitwise agreement on real weights with different reduction orders.
