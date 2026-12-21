# Native and HOBBIT MoE for DeepSeek V4.1 Flash

These C++20 headers are standalone. They do not change the server. Integrate them into `v6-pass6-unified` after Astra 38, Neon 38 and Neon 39 merge. Use the `xenithium::kernels::splitmoe` namespace.

## Host test

Add these two lines to `tests/CMakeLists.txt` on the integration branch.

```cmake
xenithium_test(hobbit-splitmoe-host LIBS Threads::Threads)
target_include_directories(xenithium-test-hobbit-splitmoe-host PRIVATE ${PROJECT_SOURCE_DIR}/src)
```

For a standalone check on an available AVX2/FMA host, use the following commands.

```sh
g++ -std=c++20 -pthread -O2 -ffp-contract=off -Iinclude -Isrc tests/test_hobbit_splitmoe_host.cpp -o /tmp/test-hobbit
/tmp/test-hobbit
```

## Wiring order

1. **Default native lane.** Include `moe_cpu_mxfp4_avx2.hpp` in `src/kernels/moe/moe_cpu_iq.cpp`. Pass the selected ISA into `rows16` from both gate/up and down. For `MoeCpuIsa::avx2` and `avx2_format(t)`, call `rows16_avx2(t,w0,rs,nsb,xr,n,out)` before the four-row loop. Keep the scalar and AVX-512 paths. Keep `h_of`, the clamp, and the padded down input with zeros outside the card's `h_off` interval.
2. **Overlap.** Use `Model::setup_moe_cpu` and the existing per-card `MoeCpuPool`. First-touch pinned DDR pages on the socket that owns the card. Start with 12 physical cores per card, including the poller. Set `XEN_MOE_CPU_PIN<card>` from the actual topology. For independent matrices, `gemm_avx2` accepts disjoint `numa_tiles` ranges. Never split an output's K reduction across workers. Publish native CPU masks and handles through `MoeCpuMail`. Run GPU experts while workers compute. Join before combine, with `no_fallback`, `min_rows=1` and `min_cold=1`. Fail the step on timeout.
3. **Storage.** Admit MXFP4 and IQ3_XXS in the DeepSeek 4.1 manifest validator and budget. In `IqExpertStore`, retain the original native CPU view. Use `compact_expert` from `hobbit_policy.hpp` on each card view. For MXFP4, pass the result to `pack_mxfp4` from `mxfp4_e8m0_palette.hpp`. Upload its bytes and record the exact length before alignment. Add a device reader for the palette trailer, sparse exceptions and compact down groups. Preserve each original K position, including zero lanes at TP boundaries. Current XIQ kernels cannot consume these buffers directly.
4. **Draft prefetch.** Use one `SpMoeRing` from `sp_moe_ring.hpp` per card. Divide 4–8 GiB across eight cards. Feed `plan_draft` the DSpark IDs, confidences and a lookup of cold target handles by token and layer. Build the lookup from accepted target routes. DSpark's 128 sidecar experts do not identify the 384 target experts. The plan weights candidates by prefix confidence. Limit copies to available DMA bytes divided by slot size. Copy from pinned memory to `base + ticket.slot * slot_bytes`. Call `complete` after the event, including failures. Use `acquire` on all ranks before dispatch. On a partial miss, release unused tickets and use native CPU. Release readers after final GPU use. Serialize events per ring and drain before destruction.
5. **HOBBIT opt-in.** Create one `HobbitPolicy` per card with the same per-layer hit counts on each rank. Supply aligned byte counts and remaining capacities. Reject the plan if any rank fails. Load a matched IQ2_XXS or IQ3_XXS proxy checkpoint and keep every cold native copy in DDR. The packer never creates quantized proxies. Keep the CPU pool active even when every expert has a VRAM representation. Mirror `route` in `moe.cpp` before grouping row masks. Split mixed hits on one expert into disjoint masks. Use a ready proxy only for `0 <= g_i < threshold`. Equality or an unavailable proxy selects native CPU. Use the original gate once at combine. Never select proxies by rank alone.

The CPU contract is bit equality with `rows16_scalar` on finite model inputs under IEEE rounding with gradual underflow. It uses odd then even FMAs, a scale FMA and the same 16-lane reduction. Keep device assignment fixed for strict replay until full CPU/GPU parity passes. DPAS order and SiLU can differ. A ring hit alone does not establish device parity.

## Byte budget

The fixture in `tests/data/deepseek41/config.json` has 40 layers, 384 experts, hidden size 5,120 and inner size 2,304. Three projections give 543,581,798,400 weights. Assuming all use MXFP4, 16,986,931,200 blocks cost 288,777,830,400 bytes (268.9453125 GiB).

For N blocks and M scales outside the four most frequent, the payload costs `16N + 5 + min(N, ceil(N/4) + 5M)` bytes. Each exception stores a 32-bit block index and one scale. The ideal reduction is 12,740,198,400 bytes (11.865234375 GiB). With one 64-byte-aligned allocation per card and expert, up to 11 exceptions fit alongside the trailer in 64 bytes. That case saves **11.857910 GiB at TP8** or **11.861572 GiB at PP2 × TP4** across all experts. More exceptions cost additional space. Measure every payload at load time. The supplied histogram cannot guarantee this saving.

A 35–42 GiB deficit falls to 23.14–30.14 GiB at TP8 before ring space. Reserve the ring separately. With the fixed allocations below, a 4 GiB ring allows 13,815 static native experts and 238 slots per TP8 card. An 8 GiB ring allows 13,576 and 477. These counts exclude device DSpark weights. Use host draft predictions or charge device draft storage first.

### Conditional zero-spill plan for Lane B

Use 315 native and 69 IQ2_XXS experts per layer (82.03125% native). One slot has 4,096 tokens, FP8 KV, no tree, no device drafter and no ring. The host holds embeddings and Engram tables. The 384 MiB allowance per card must cover scratch, descriptors, wires, graph, allocator and driver overhead. Check actual free space before enabling the plan.

| Bytes per card | TP8 | PP2 ranks 0–3 | PP2 ranks 4–7 |
|---|---:|---:|---:|
| Native with palette | 28,305,446,400 | 28,305,043,200 | 28,305,043,200 |
| IQ2_XXS proxies | 3,165,388,800 | 3,158,323,200 | 3,158,323,200 |
| INT8 dense plan including other precisions | 1,619,251,200 | 1,448,394,752 | 1,294,217,216 |
| FP8 KV, window, index, open blocks and pages | 12,763,392 | 7,397,504 | 5,366,016 |
| Other allocations, assumed cap | 402,653,184 | 402,653,184 | 402,653,184 |
| **VRAM total** | **33,505,502,976** | **33,321,811,840** | **33,165,602,816** |
| **GiB per card** | **31.20443** | **31.03336** | **30.88787** |
| Spare below floor(31.30 GiB), bytes | 102,616,115 | 286,307,251 | 442,516,275 |
| Native DDR allocation per rank, outside VRAM | 8,173,486,080 | 7,206,912,000 | 7,206,912,000 |

The totals are 249.63545 and 247.68492 GiB across eight cards. The native cold set is 48.32611 GiB before XIQ padding. Padded DDR allocations total 60.89722 and 53.69568 GiB of 1,024 GiB. A dominant hit still reads DDR.

**Required dense changes.** Shard shared gate/up rows and down columns across each TP group. Also shard both Engram KV projections by output row at TP8. Keep original INT8 scales when slicing. Gather the Engram results before use. The existing replicated dense plan with compact experts needs 32.61511, 31.52797 and 31.38249 GiB respectively. It exceeds capacity. Even with the proposed changes, 85% native (326 per layer) needs 31.65502 GiB at TP8. IQ3_XXS at 315 needs 32.62579 GiB. Recalculate before changing the mix.

To reproduce the integer calculations, use these dimensions and allocations.

- For TP degree T, set `k = 2304/T`, `N = 3*5120*k/32`. One native shard uses `65*N/4 + 64` bytes in this scenario. One proxy uses `5120*(2*k*B/256 + (k/32)*(B-2)/8 + 2*ceil(k/256))`, with B of 66 or 98. CPU down rows keep whole super-blocks and each DDR blob rounds up to 4 KiB.
- Let `I(r,c) = align4096(r*c) + align4096(4*r)`. Let `S(T) = 40*(I(4608/T,5120) + I(5120,2304/T))` and `A(T) = 40*(I(32768/T,1280) + I(8192/T,4096) + I(5120,8192/T)) + I(129280/T,5120)`. Start from the PP2 dense fixtures in `tests/test_deepseek41_arch.cpp`, D0 = 1,979,482,112 and D1 = 1,825,304,576. Each stage adds `(S(4)-S(1))/2`. TP8 uses `D0+D1+A(8)-A(4)+S(8)-S(1)+2*(I(3200,6144)-I(25600,6144))`.
- Each layer has 192 window rows of 544 bytes. Compressed rows cost 544 bytes plus 256 index bytes. Stage 0 has three sources of 2,048 rows and three 131,072-byte open blocks. Stage 1 has one source of 4,096 rows. Add four bytes per 64 rows of the largest local source.

## Bandwidth and quality limits

These are single-read floors for one expert, using the supplied decimal bandwidths. TP4 assumes one active socket. PCIe uses an illustrative 24 GB/s per link. Contention, repeated reads, compute, reductions and queue latency increase time.

| Path | TP8 bytes / GB/s / µs | TP4 stage bytes / GB/s / µs |
|---|---:|---:|
| Native VRAM allocation | 17,971,712 / 4,272 / 4.207 | 17,971,456 / 2,136 / 8.414 |
| IQ2 proxy | 9,175,040 / 4,272 / 2.148 | 9,154,560 / 2,136 / 4.286 |
| Native CPU with overlapping down rows | 23,674,880 / 288.4 / 82.090 | 20,889,600 / 144.2 / 144.865 |
| Ring fill per card | 2,246,464 / 24 / 93.603 | 4,492,864 / 24 / 187.203 |

The fixture uses top six, hence 240 picks per token. One CPU pick also needs up to 10,240 input bytes and 20,480 output bytes per card. Count shared input rows once. Estimate overlap per layer from the slower of CPU and GPU service, then add the join and reduction. Measure sustained DDR bandwidth and cold-hit rates on the target.

**Quality gate.** Compare matched teacher-forced logits with identical dense, KV and routing settings. Compute mean `KL(native || HOBBIT)` in nats on held-out tokens. Require less than 0.020 before deployment. Tune the threshold on a separate set. Report proxy and dominant fractions. The supplied native 0.0090 has a different reference and cannot predict this divergence.

For sensitivity only, let d be the HOBBIT minus native logit vector and p the native probabilities. The KL is `log E_p exp(d) - E_p d`, bounded by `(max(d)-min(d))²/8`. A hypothetical width of 0.38 bounds KL at 0.01805. Two equally likely native outputs perturbed by ±0.19 give 0.0179424. At ±0.25 they give 0.0309298. No real proxy logits were available.
