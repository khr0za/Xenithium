# Cold-map split-sum timeout (split0) in prompt calls

3976cf2b, 2026-11-30. Branch `wire-3976cf2b`, commits c0a7fb0, 701846a, f54fc4f, 54b4a0c (after 68664a4).
Task from the lead, 17:36 UTC. GPU slot 18:48-19:18 UTC (7d1355ca), caps 200 W A/B (read only), RAM guard on.

## Result
- **Cause (supported by a GPU A/B; the exact DPC++ mechanism is not verified):** the cold map puts one SYCL host task
  (`moe_rows` `hs_wait`) into each card's compute queue per MoE layer. It is the only `host_task` in the tree. DPC++
  runs host tasks on SYCL_QUEUE_THREAD_POOL_SIZE threads, and the default is 1. Both cards' host tasks then share one
  thread. In a prompt call where that thread also blocks on a queue (the prompt-logprobs head `pf_head_rows`: a
  pageable copy and a wait), card 0's host task starts late, and card 0's split-sum wait runs past the bound.
- **Fix (701846a):** the qwen38 Model constructor sets SYCL_QUEUE_THREAD_POOL_SIZE = max(4, cards) when XEN_COLD_MAP=1
  and the variable is not set (`setenv(..., 0)`, before the first host task). The user's value stays.
- **The bd390bb let-pass is removed (54b4a0c).** Each split-sum timeout in a prompt call is now a WaitTimeout again
  (a clean request error, never NaN, never a dead server). Two reasons:
  1. The let-pass hid real timeouts. bd390bb's claim "the text stays right" came from calls without a timeout. The
     timeout came only in the warm-up, whose output nobody reads.
  2. It caused a server stop: in a prompt-call part, the let-pass returned after `prefill_advance` had called
     `prefill_abort`, so the next `prefill_advance` threw "prefill_advance without a pending prefill call"
     (seen with XEN_PF_PROFILE=3, 18:52 UTC). `prefill_advance` now calls `check_waits` only, which ends the
     pending call itself before it throws. **integ has bd390bb (from 68664a4), so integ has this bug until it merges
     54b4a0c.**
- **Correction of my earlier claims:** split0 did not come in "every long prompt call". It came only in the warm-up
  (the 100-row prompt-logprobs call). TTFT does not change much (below).

## GPU rows (Flash-Next TP2, cold map, spec off, VM on, fresh server per row)
| row | build | host-task threads | split timeouts | warm-up ms | 4K x1 per call / total / TTFT | greedy, long texts = pinned |
|---|---|---|---|---|---|---|
| fn-diag-cm-base | c0a7fb0 | 1 (default) | **1** (warm-up, 100 rows at 0) | 11564 (6 graphs) | 100.6 / 60.8 / 3.3 | 4/4, 2/2 |
| fn-diag-cm-tp4 | c0a7fb0 | 4 (env) | 0 | 10734 (8 graphs) | 100.2 / 61.0 / 3.3 | 4/4, 2/2 |
| fn-fixa-cm | 701846a | 4 (code) | 0 | 10664 | 98.4 / 60.8 / 3.2 | 4/4, 2/2 |
| fn-fixa-cm-pw200 | 701846a, XEN_PROMPT_WAIT_MS=200 (~86 ms real at 2.8 GHz) | 4 | 0 | 10610 | - | 4/4, 2/2 |
| fn-fixb-cm | 54b4a0c | 4 | 0 | 10616 (8 graphs) | 100.7 / 61.6 / 3.2 | 4/4, 2/2 |
| fn-fixb-cm-prof | 54b4a0c, XEN_PF_PROFILE=3 | 4 | 0 (16 calls, error words 0/0) | 10905 | - | 4/4 |

- "pinned" = 53df6d5d's fn-fin-pin-off (greedy, 4 prompts) and fn-finpin-long-long (5011 and 7836 tokens).
- Greedy request seconds (one sample each): base [2.93, 2.94, 2.97, 3.27], fixb [2.76, 2.85, 2.86, 3.15].
  Long: base [5.88, 7.10], fixb [5.66, 6.94]. So about 0.1-0.2 s less per request with a thread per card.
- fn-diag-cm-prof (one thread, PF_PROFILE=3) did not reach ready: the let-pass bug above.
- Split waits on fixb (PF_PROFILE=3, 4096-row calls): card 0 waits for card 1 in the MoE sums, 28.7 ms per sum,
  longest 47.6 ms. Card 1 waits for card 0 in the gdn/qsa sums, about 29 ms per sum, longest 43 ms. So card 1 (x4
  link, cold-blob copies) lags about 30-48 ms per MoE layer. That is far below the bound (214-500 ms real), and
  pw200 shows the lag stays below about 86 ms.
- No xe line in the kernel log in the slot. No engine reset. Caps stayed 200 W.

## Cold map + DFlash2 (bin/fixb, compared with pinned DFlash2)
| row (bin/fixb, greedy, 4 prompts) | hot experts | texts = fn-fin-pin-dflash2 (53df6d5d, bin/fin) |
|---|---|---|
| fn-fixb-cm-dflash2 (cold map) | 15011 | 1/4 (texts 2-4 differ at chars 411, 854, 129) |
| fn-fixb-pin-dflash2 (pinned) | 15607 | 4/4 |
| fn-fixb-pin15011-dflash2 (pinned, XEN_HOT=15011) | 15011 | 1/4, and **4/4 equal to fn-fixb-cm-dflash2** |

- The cold-map DFlash2 texts on bin/fixb equal 53df6d5d's fn-fin-cm-dflash2 on bin/fin (4/4), so the fix does not
  change them, and they are deterministic.
- **Cause of the difference: the hot-expert count, not the cold map.** Pinned DFlash2 with the cold-map run's hot count
  (15011) gives the cold-map texts exactly. Both modes run the cold experts of decode steps on the MoE CPU path
  (avx512-bf16), so a different hot set changes which experts run on the CPU, and the numbers change a little. Text 3
  flips at a near tie ("trip" / "journey" at char 129).
- The cold map gets fewer hot experts with DFlash2 (15011) than pinned (15607) because of XEN_RESERVE=3.5 and the
  drafter's VRAM. Spec off, the cold-map run had 16078 hot experts, and its texts equal pinned spec off.
- So cold map + DFlash2 is as correct as pinned + DFlash2 at the same hot count. To compare texts across modes, set
  XEN_HOT to the same value.

## GLM port
glm53-integ (/srv/storage4b/coordinator-data/xen-glm-c3bca911/xenithium, be97716) does not share this path:
src/arch/glm53 has no `host_task`, `hs_mail`, `cold_map` or `pair_split`. Its cold experts are read from the GGUF page
cache by the CPU pool. Branches 9b5e9c36, e7f654ad and eb53fe2b have no such code either. If GLM adds SYCL host tasks
later, it needs the same thread setting. The GLM step() reads the wire error words and throws, so after the merge it
uses the WaitTimeout path.

## Open (not verified)
- The exact DPC++ mechanism (which wait blocks the one thread, and for how long).
- Whether the warm-up timeouts under bd390bb gave wrong data in that call (nobody read it).
- 7cebbb26's row c (XEN_COLD_MAP_PEER_WAIT=1) did not run. It is not needed for the fix.
- Commands after a host task go through the DPC++ scheduler path (7cebbb26). Its cost is not measured.

## For 53df6d5d (merge)
Merge `wire-3976cf2b` at its head (the commit that adds docs/cold-map-split-timeout.md) into integ. It brings 701846a (thread per card), 54b4a0c (no let-pass, the
prefill_advance fix), f54fc4f (the test-server cancel-check flake: no failure when the cancel lands after the call),
and c0a7fb0 (diagnostics: PF_PROFILE=3 prints the longest split waits and the error words after each call).
Host tests on f54fc4f: `server: 372 checks, 0 failed`. 54b4a0c changes only qwen38 code, which test-server does not
build.
