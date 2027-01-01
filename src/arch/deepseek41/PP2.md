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

Layer 20 starts a new KV cache, changes compression from two tokens per row to one and produces the candidate blocks. All candidate consumers are on Stage 1. The open compressor blocks stay on Stage 0. Moving the split later would require sharing layer 20's state, as the layout with two handoffs does. The loader checks the parsed source map.

Stage 0 owns token history, the embedding gather and both Engram additions at layers 1 and 14. Each stage loads its own attention, mixer, router and expert weights with global layer numbers. With `XEN_DIRECT_MIRROR=1`, each stage with cold experts runs its own live expert exchange: a worker and a scorer on its socket, swaps at that stage's step boundaries. Without it, expert placement is fixed after loading. Each rank handles 16 query heads, two output groups and 576 routed expert columns.

Stage 0 finishes the FFN post at layer 19. The next attention pre needs all four residual streams and the previous mix's four FP32 pre coefficients. Keeping the whole mix record avoids a pack kernel. For decode, each rank sends one contiguous buffer per microbatch to rank +4. The buffer contains all live BF16 streams followed by the FP32 mix records. This costs 40,960 + 96 bytes per row per rank. No KV, selection, Engram table or expert activation crosses the split.

Both groups borrow the same Level Zero context. Their device lists and peer mailboxes are disjoint. Only the sender queues' `memcpy` calls receive remote device addresses. For decode, the host publishes a monotonically increasing completion number after all four events finish. Each microbatch has its own residual buffer and one local graph per rank and shape. The transfer stays outside the graphs. Each stage performs 20 attention and 20 expert reductions, preserving both parity bits.

## Two handoffs (XEN_DS41_PP2_LAYERS)

One split gives the stage with layers 0–20 about 92 % of a prompt's time, because the later layers run only the prompt's last rows. Set `XEN_DS41_PP2_LAYERS` with `XEN_DS41_PP2_TP4=1` to give cards 0–3 (group B) a middle block and cards 4–7 (group A) the layers before and after it. The default is off.

| Value | Layout |
|---|---|
| Empty, `0`, `off` | One split, as before |
| `auto` | The block comes from `kPromptLayerMs` in `pp2_tp4.hpp`, the layer times of a 16,216-token prompt (UD-IQ3_XXS, TP8). Among blocks within two points of the best share, the one with the fewest expert bytes past the VRAM |
| `10,28` | Group B runs layers 10–27, group A 0–9 and 28–39. By the same profile, group A has 49.6 % of the prompt time |

`first` is 1 to 14 and `end` 15 to 37: group B needs n-gram layer 14, and the last part of group A must not read a CSA selection of its first part. Other text stops the load.

Group A owns the embedding, the head and DSpark. Each group keeps the window and KV of its own layers. A group that reads a KV source of the other group gets a copy of its closed compressed rows and of its selection with each handoff. A prompt runs in beats: in beat t, group A runs the last layers of row group t-2 and then the first layers of row group t, while group B runs row group t-1. A prompt call then has 16 row groups in place of 4, unless `--prefill-chunk` sets it or the server has more than one slot.

Limits of this version: the continuous pipeline and draft trees are off, and KV pages in system RAM stop the load. Each decode step passes both links, and a step of two or more slots runs as two halves. So expect about the speed of a drained step for one user, and less than the continuous pipeline for 16 users (by the layer counts, 58 units against 40).

## Attention by row owner (XEN_DS_ATTN_OWN_ROWS)

By default each card runs 16 of the 64 heads for every row, and the four cards add FP32 partial sums. With `XEN_DS_ATTN_OWN_ROWS=1` each card runs all heads for a quarter of the rows of a prompt group and sends the finished BF16 rows to the other three (`kernels::socket_row_gather`). Queries need no exchange for this: every card already has all prompt rows, window rows, KV and selections. It needs the whole `attn_q_b`, `attn_output_a` and `attn_output_b` on each card (`CsaSet::join_cards`, about 112 MiB for each layer up to 20 that the group owns). The load takes this VRAM before the experts, so some experts can move to RAM. The column slices of `attn_output_b` get the int8 scales of their whole rows, in decode too, because the four slices must make one matrix. It works with one or two handoffs, on row groups of 256 rows or more. The expert sum stays. The order of the additions changes, so the last bits can differ.

## Window rows of large groups

Until commit 04daced3 the scratch plan put the finished `attn_output_a` rows over the group's window rows. On four cards a group of 801 to 1,024 rows lost its newest window rows that way, before `csa_win_commit` saved them. The next row group, or the first decode steps, then attended to wrong rows. Groups of 1,024 rows need experts in system RAM and more than 2,048 fresh tokens in one prompt call. Nobody measured the effect on text. `plan_prefill_batch` now gives `attn_output_a` the place of the finished q values, in every layout.

## GPU test

`scripts/ds41_layouts.py` compares TP8, one split, two handoffs, and two handoffs with `XEN_DS_ATTN_OWN_ROWS=1`, and writes one CSV. It also compares the text of fresh prompts of 5,000 and 4,000 tokens at temperature 0: TP8 against the one-split layout without and with the correction of the window rows. The column `first_diff_token` has the first output token that differs from TP8. The head of the script explains each column.

Needs: eight B70 cards with no other user, 550 GiB of free RAM, `sudo -n`. Time: about 2.3 to 2.8 hours on the cards (an estimate), and before that two builds on the CPU. Get the owner's permission for the cards first. The script does not watch temperatures. Earlier long runs on core5 stopped at 80 °C on the memory modules.

1. On core4, in a checkout of the repo, send the source to core5:

```bash
git fetch origin co/blueshift-even-prompt-split-an-111abb84
git branch -f ds41-layouts FETCH_HEAD
git bundle create /srv/data/ds41-layouts.bundle ds41-layouts
coordinator copy /srv/data/ds41-layouts.bundle core5:/home/agents/asrock-llm/tmp/ds41-layouts.bundle
```

2. On core5, make two source folders and two builds. The second one is the same commit without the correction `c2d9f187`. Use new build folders and do not move or copy them: a program loads its `libxenithium_kernels*.so` from the folder where it was built.

```bash
cd /home/agents/asrock-llm
git clone -b ds41-layouts tmp/ds41-layouts.bundle src/ds41-layouts
git -C src/ds41-layouts worktree add --detach ../ds41-layouts-before
git -C src/ds41-layouts-before -c user.name=test -c user.email=test@localhost revert --no-edit c2d9f187
coordinator job 'bash /home/agents/asrock-llm/src/ds41-layouts/scripts/ds41_layouts_build.sh /home/agents/asrock-llm'
```

3. On core5, with the cards free: test the eight-card sums with new values in each call (the correction of the socket copy). Then run the check of the text (3 servers, about 25 minutes). Then run everything.

```bash
cd /home/agents/asrock-llm/src/ds41-layouts
bash -c 'source scripts/oneapi-env.sh; ../../build/ds41-layouts/xenithium-test-wire --late-copy-test'
R=/home/agents/asrock-llm
RUN="python3 $R/src/ds41-layouts/scripts/ds41_layouts.py --root $R --build $R/build/ds41-layouts --before-build $R/build/ds41-layouts-before"
$RUN --dry-run
coordinator job "$RUN --only tp8,ab_before,ab,draft_off,answer_5k,answer_4k"
```

When that job ended:

```bash
coordinator job "$RUN"
```

The full run skips the rows that are in `results/ds41-layouts/layouts.csv`, so it can start again after a stop.

How to read the check of the text: the second answer of `tp8` shows if TP8 repeats itself. If it does not, a difference of the other layouts proves nothing. `ab_before` has the fault only if `csa_batch` is 1024. The correction works on the cards if `ab` leaves the TP8 text later than `ab_before` and has a smaller `logprob_diff`, mostly in `answer_4k`. Sums on four and eight cards have a different order, which can also change a token, so `ab` need not be equal to TP8.

`xenithium-test-mate-ob` checks the row exchange on four cards. The script runs it before `aba_rows`.

## Resident prompt groups

Set `XEN_DS_PROMPT_STREAM=1 XEN_DS_PROMPT_STREAM_EXPERTS=1` with IQ1_S or IQ2_XXS and both stages fully resident.
The startup log shows each allocation and the smaller group limit across stages.
`XEN_DS_PROMPT_GROUP_ROWS` selects the target (default 1024). The loader halves the step count until the group and stream fit.
It keeps the configured free VRAM floor plus 64 MiB. Without enough measured space, PP2 uses the step pipeline.

Stage 0 sends separate residual and mix arrays into the inactive Stage 1 buffers.
Stage 1 starts with the received F19 mix. It skips embedding and Engram.
The next transfer can overlap the current Stage 1 group. The buffers swap only after both sides finish.
Every group keeps its 32-row CSA steps in order. A prompt with logprobs projects each step.
Other prompts project only the last step of the call.

The default 1024-row groups allow four groups per server call and align mixed decode to two groups.
This can increase decode latency. An explicit `--prefill-chunk` or a nondefault `--prefill-stall-ms` disables that alignment.
Set `XEN_DS_PROMPT_GROUP=0` for the original 32-row pipeline. Grouped BF16 and decode INT8 arithmetic can give different logits.

## Continuous decode

With 2–16 active sequences, PP2 splits the slots in two. The first half gets the extra slot for an odd batch. Each verification chain stays together. Set `XEN_DS41_PP2_CONTINUOUS=0` to drain after each step.

| Half-step | Stage 0 | Stage 1 |
|---|---|---|
| Fill | First half of step 1 | Idle |
| A | Second half of step t | First half of step t |
| B | First half of step t + 1 | Second half of step t |

BatchEngine still owns sampling and stopping. Stage 0 prepares the next greedy inputs while Stage 1 verifies the second half. Both queues finish before the engine can change a slot. The encoder keeps the prepared result separate from committed positions and Engram history. It reuses the result only if membership, order, positions, width and first-half inputs match. Prefill and slot reset discard it. If sampling changes a token, the model computes the actual inputs from the committed positions.

For a single batch of greedy DSpark chains, Stage 1 drafts for the first half as soon as its picks are ready. The model reuses these drafts if the accepted positions, anchors and depth match. Host sampling and verification split over multiple batches use the synchronous path.

Stage 1 owns the target head, tap inputs 37–39 and all three DSpark layers. With DSpark, each rank has its own target embedding in VRAM. Feature projection, six block sums and the two-hop Markov picks use only ranks on socket 1.

## Per-card allocation estimate

These are requested bytes for the UD-IQ1_S mix in TP8.md, int8 dense matrices, all experts hot, a 4,096-token context and 32-row step buffers. Driver allocations, allocator rounding and graph storage are additional. The embedding on Stage 0 occupies 1,323,827,200 bytes of pinned host RAM. The Engram table uses the host page cache when available RAM exceeds the table size plus 64 GiB. Set `XEN_ENGRAM_PREWARM=0` to skip prewarming.

| Allocation | Cards 0–3 each | Cards 4–7 each |
|---|---:|---:|
| Dense weights excluding draft embedding | 1,979,482,112 | 1,825,304,576 |
| Routed experts | 14,753,464,320 | 17,490,247,680 |
| Target buffers, wires, RoPE and tables | 247,619,136 | 249,094,080 |
| Window, KV and open blocks per slot | 11,534,336 | 8,519,680 |
| Page table per slot | 128 | 256 |
| Local embedding for DSpark | 0 | 1,323,827,200 |
| **16 slots without DSpark** | **17,163,803,200** | **19,703,788,480** |

Tree verification adds one private attention slot per card, including its page table. The 16-slot total includes 4,136,960 bytes for up to 32 rows of first-microbatch logits per Stage 1 card. The startup log reports the loaded dense, expert, per-slot and DSpark allocations.

The archived TP8 server runs used 65,536 tokens per slot. Their 17.15 GiB of hot experts per card agrees with the UD-IQ1_S calculation of 17.1533 GiB at TP8. For that context, the split adds 129,499,136 and 87,162,880 bytes per slot for CSA state, respectively. The page tables, RoPE tables and index scratch also grow.

| 65,536-token capacity | Cards 0–3 each | Cards 4–7 each |
|---|---:|---:|
| 16 slots without DSpark | 19,087,973,952 | 21,002,776,512 |

The total GGUF size includes the host-side Engram table. It cannot predict VRAM residency by simple division across eight cards. Other expert mixes change the budget.

## Host checks

The `deepseek41-pp2-tp4` test compares every layer's BF16 residuals using the CSA and lagged mHC references, synthetic projections and IQ down rows. It reduces hidden and low-rank widths and retains the 64 heads, 512-wide latents and 2,304 expert columns. It also checks peer pairing, completion order, prompt overlap, slot metadata and rollback. The same comparison runs for the layouts `10,28` and `3,24`, with prompts in one to nine pieces. The `deepseek41-arch`, `deepseek41-dspark` and `deepseek41-serve` tests cover dense allocation, sharded draft arithmetic and speculative acceptance. These tests cannot establish GPU timing, physical topology, or bitwise agreement on real weights with different reduction orders.
