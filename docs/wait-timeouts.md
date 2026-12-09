# TP2 wait timeouts: no NaN output, no GPU hang, no dead server

3976cf2b, 2026-11-30. Branch `wire-3976cf2b` @ bd390bb, on integ 0aed443 (e840be9 + 108c7f5, merged).
Binary: `bin/wire3` (bd390bb).
Clone: /srv/storage4b/coordinator-data/xen-wire-3976cf2b/xenithium

## Cause

1. A GPU-side wait ends at its bound (WP3: 500 ms of ticks at 1.2 GHz, about 214 ms at 2.8 GHz). These are the waits:
   - between the cards: mailbox takes, split flag lines;
   - between a card and the host: the PLE rows (qwen38), the MoE CPU pool, the cold-map host stage.
2. A host stall that is longer than the bound makes the waiting card give up. These are two causes:
   - direct reclaim under memory pressure between the two cards' submissions (27B probe, case s0b);
   - a sleeping DRAM-less NVMe before the host publishes the PLE rows (gate-R1).
3. After the give-up, the card writes NaN (mailbox) or old rows (PLE), and the step runs to its end. Every sequence in
   that call then holds bad state: GDN S and conv window, KV rows, PLE ring, drafter state.
4. The mailbox also goes out of step. At the give-up, the receiver empties its slot, and then the late message lands in
   it. The next take on that parity can read the old message, or a mix of old and new words. Those are wrong values that
   are not NaN. Only a lucky timing heals it (the s0b probe healed by the next chunk).
5. Before this branch:
   - The server never checked the wire error words during a request, so a timeout gave NaN text.
   - A PLE timeout threw std::runtime_error out of the engine thread. std::terminate then stopped the server.

## Options

**(a) A bound in real time.** This needs a fixed-rate counter that ESIMD code can read in the wait loop. esimd::rdtsc
follows the GT clock. I know of no fixed-rate counter that EU code can read: the global timestamp is readable by the
command streamer only. A clock that the host writes stops during the host stall that it must measure. Also, the bound
must stay below 640 ms, but a host stall under reclaim can last for seconds. So (a) can make timeouts less frequent
(about 2.3x more real time at 2.8 GHz), but it guarantees nothing. Not done.

**(b) Re-run from a saved state.**
- A snapshot before each step is too expensive. A step changes state in place: GDN S of each sequence, the PLE ring,
  the QSA indexer state, the drafter rings. Flash-Next GDN S is 36 layers x 1.5 MiB = 54 MiB per card per sequence. A
  copy adds 108 MiB of traffic per card per sequence to a step that reads about 1.6 GB of weights: +7 % at 1 sequence,
  about +25 % at 4 sequences. Rejected.
- A re-run from the request start: chosen for the server. The batch engine can already preempt a request and re-prefill
  its prompt and its emitted tokens (KV pool preemption). After a timeout, the engine preempts every request of the
  failed call in that way. This adds no cost to a step. The re-prefill of the prompt runs the same calls, so it gives the
  same bits. The emitted tokens go through prefill numerics, so the text after the timeout point can differ from a run
  with no timeout in low bits (as after any preemption). For text that is equal bit for bit, the engine must replay the
  emitted tokens as decode steps. That is possible later, but it is not in this branch.
- The probe (model35 rows 4 / rows pf) re-runs the chunk from reset. Its output is equal bit for bit (the GPU test).

**(c) A clear error.** If one request gets 3 timeouts, the engine ends it with finish "error" and a message. The server
continues.

## Design

1. All wait error words go to pinned host memory (mailbox memory), as the PLE error words are already. After each step
   and each prompt call, the host reads them at the sync that the call already has. This adds no GPU command and no
   wait.
2. If one word is set, the model does the recovery:
   - It waits for every queue of both cards. Each wait is bounded, so the queues finish.
   - It waits 2 ms, so that posted peer writes land.
   - It writes each mailbox region back to its contents at the end of the load. Fabric records each alloc_mailbox
     region. A region that holds one word value keeps only that word. This also clears the error words.
   - It clears the PLE error words.
   - Then it throws `WaitTimeout`.
3. BatchEngine catches `WaitTimeout` (`wait_recover`, src/core/batch_engine.cpp):
   - It preempts every active request, also the requests that were not in the failed call (a merged prompt call and a
     decode step share state). No token of the failed call was emitted.
   - It drops the prefix cache, because a snapshot taken in the failed call can hold bad state.
   - It counts the timeouts of each request. At the 8th, it ends that request with finish "error". (A count of
     timeouts with no progress between them ended a request that waited at position 0 behind the other prompts, in
     the host test: such a request makes no progress, and it is not in the failed calls.) A request
     whose emitted tokens are not kept (no KV pool, no prefix cache, no tiers) and that has output ends at its first
     timeout. The server sends HTTP 500 / an SSE error with the message. The server continues.
   - It writes one log line for each recovery. The model's message names the call and the waits that ran out, for
     example `a two-card wait timed out in a decode step (wire error words layers0=1,dflash=1)`.
4. Test switch `XEN_FAULT_STALL=<step>:<ms>` (include/xenithium/kernels/comm/wait_check.hpp; ms is clamped to
   0..5000; the switch prints one stderr line). The step counter is per process and starts at 1. On that step the host
   sleeps <ms>. This is the real cause, and it adds no GPU-side wait code.
   - qwen35: between card 0's and card 1's submissions (eager: at layer layers/2 of card 1; graphs: between the graph
     submits). Card 1 is then ahead and its peer waits in the middle layer.
   - qwen38: before the host publishes the step's PLE rows (`ple_words_[16]`), the gate-R1 case.

## Implementation (where)

- `include/xenithium/kernels/comm/wait_check.hpp` (new): `wait_error()`, `fault_stall_ms()`. A new header, because
  wait_bound.hpp is in most kernel headers. wire.hpp and wait_bound.hpp are not changed.
- `src/rt/fabric.cpp`: `mail_seal()` keeps an image of each mailbox region at the end of the model constructor (one
  word if the region holds one value); `mail_restore()` writes it back. A region allocated after the seal is left as it
  is (one stderr line); it does not throw.
- qwen35 `check_waits(call)` / `pf_check_waits()`: at the end of verify_batch, of each pf_step part and call, of
  pf_tail_many, run_drafts and draft_after_prefill. A pending split prompt call ends (`prefill_abort`).
- qwen38 `check_waits(call)`: replaces the PLE `runtime_error` after `head_->wait()` in verify_batch; also at the
  prefill_advance part path, at the end of pf_finish, and in the adapter's first_drafts / accept (step_model.hpp).
- `src/core/batch_engine.cpp`: `wait_recover()`, `Req::wait_timeouts`, `kWaitTimeoutsMax = 8`. Stages 3 and 4 catch
  `WaitTimeout`. In stage 1, a cancel that runs a merged prompt call to its end (`pf_group_leave`) catches it and stage 3
  recovers (6130553; built, no host test: the fake model has no timeout in prefill_advance).
- qwen38 split sums (78d86fc): `pf.split` gets its own wait error word (before, it shared the pair word). check_waits
  names each word in the log (head, pair, moe, split, dflash, PLE).
- qwen38 XEN_COLD_MAP (bd390bb): in a prompt call, when only the split word is set, check_waits lets it pass (zeroes
  it, one log line), as before this branch. See "Cold map" in the results.
- `tools/probe/qwen35_model.cpp`: a chunk retry (3 attempts) that rolls back the chunk's sums and dump rows; the ppl
  line prints "wait recoveries N".
- `tests/test_server.cpp` `test_wait_timeouts`: FakeModel timeouts at chosen calls (it writes a wrong token into the
  call's slots first, so that a missed recovery shows in the text).

## Cost per step

The host reads 2 to 6 pinned words per card per step. No GPU work. Measured on Flash-Next TP2 4K x1 spec off: 101.6
tok/s per call before, 102.7 after (one sample each, 200 W): in the noise. See the results.

## Risk

- A mailbox region whose contents change after the load, and must not go back to the load contents. I checked these:
  - The pair, MoE, QSA, owner and drafter mailboxes are empty between calls.
  - The split flag lines hold sequence numbers of 1 or more. A zero line never matches one of them.
  - The host zeroes a prompt-graph flag set before it uses that set again.
  - The MoE CPU link, the cold-map stage and the PLE words are alloc_host, not mailbox memory. The recovery does not
    write them back.
- A host stall during the recovery: the recovery has no GPU-side wait.
- Stalls that continue (reclaim that does not stop): each timeout costs a re-prefill. The 8th timeout ends the
  request (each failed call takes about one bound, 0.2 to 0.5 s).
- A wait that runs out harmlessly (53df6d5d, 10:26: the 27B DFlash2 server set one word in 2 of 2 runs with correct
  text) now costs one re-prefill of the running requests at the next call. The log line names the wait.
- A request can collect timeouts from the calls of other requests (every active request is preempted).
- Known gaps, not fixed:
  - Warm-up runs in the engine loop, so a timeout there recovers as any other. Only a warm-up request that gets 8
    timeouts stops the server at start ("warm-up: request ended with error").
  - A qwen38 PLE read I/O error is rethrown, as before.
  - XEN_COLD_MAP (opt-in): a timeout of the cold map's own host-stage wait stops the model, as before. The split-sum
    timeout of cold-map prompt calls is let pass (bd390bb), as before.
  - MoE CPU pool timeouts: they already fall back to the cards, and the output is correct.
- The text after a recovery is equal bit for bit only in the probe. In the server, the emitted tokens go through the
  re-prefill (prefill numerics), as after any preemption.

## Results

### Host test (core4, no GPU), tree 6130553 (2026-11-30 16:58 UTC; also 9557e7a at 10:39)
`xenithium-test-server`: 372 checks, 0 failed. The `test_wait_timeouts` cases:
- Timeouts at model calls 2, 9, 30, 31 and 47 (a prompt call, decode steps, two in a row), 6 requests on 4 slots, with
  no drafter and with a drafter (depth 3): every request runs to max_tokens, and every output is equal to the run with
  no timeouts. Before each throw, the fake model writes a wrong token into the call's slots, so a missed recovery shows.
- A model call that always times out: every request ends with finish "error" (16 timeouts); then the engine serves the
  next request.
- No KV pool, a timeout in a decode step: the 3 requests with output end with "error"; the other 3 are equal to the run
  with no timeout.

### GPU tests (desktop, slot 17:08-17:50 UTC, caps 200 W on both cards, read only)
No xe line in the kernel log from 17:08 to the end. No hang. The caps were not written.

1. Dry run, 27B TP2 probe, XEN_STEP_WAIT_MS=100, no fault (`scripts/dry-wire.sh`): rows-4 ppl 2.9959, wire errors
   0, wait recoveries 0.
2. **Forced timeout, 27B TP2 probe** (`scripts/det-wire.sh`, `XEN_FAULT_STALL=300:300 XEN_STEP_WAIT_MS=100`, cases a
   and b in one load). The host slept 300 ms before decode step 300. Log: "qwen35 model: a two-card wait timed out in a
   decode step (wire error words layers0=1) ... the chunk again (attempt 2)". Rows-4 ppl 2.9959.
   `cmp` of det.rows4.xlp and det.rowspf.xlp: case a (timeout) = case b = the dry run (another load). **Bit-equal.
   PASS.**
3. **Forced late PLE rows, Flash-Next TP2 server** (row fn-wire-fault, `XEN_FAULT_STALL=500:300
   XEN_STEP_WAIT_MS=100`): "batch engine: qwen38 model: a wait timed out in a decode step (card 0,1 waited too long for
   the step's PLE rows) ... 1 request(s) computed again, 0 ended with an error". The server kept serving; wire errors at
   exit 0. Greedy texts 0, 2, 3 equal the run with no fault. Text 1 differs from char 723 on (coherent C code, no NaN):
   the server re-prefills the emitted tokens (prefill numerics), so it is not bit-equal after a recovery.
4. **27B TP2 DFlash2 server** (q27-wire-dflash2): one recovery at warm-up ("prompt call (wire error words
   layers0=1) ... 1 request(s) computed again"), then normal serving, wire errors at exit 0. streams4k x1 131.7 tok/s
   per call, x5 69.6. This is the word that 53df6d5d saw at exit in 2 of 2 27B DFlash2 runs: one prompt-call timeout
   at warm-up, once per server in the one run seen.
5. **Cost, Flash-Next TP2 4K x1 spec off** (streams4k1, one sample each, 200 W):

   | row | binary | tok/s per call | total tok/s | ttft s |
   |---|---|---|---|---|
   | fn-wire-base | bin/fin (integ) | 101.6 | 69.6 | 2.3 |
   | fn-wire-new | bin/wire (6130553) | 102.7 | 70.7 | 2.3 |
   | fn-wire-fault | bin/wire, 1 forced PLE timeout | 103.4 | | |
   | fn-wire3-cm-off | bin/wire3 (bd390bb), cold map | 101.5 | | |

   The cost is in the noise. Greedy texts: base = new for all 4.
6. **Cold map** (53df6d5d's fn-fin-cm-off settings):
   - bin/wire (6130553) and bin/wire2 (78d86fc): the server did not start. In every warm-up prompt call, card 0's
     split-sum wait ran out ("wire error words split0=1", also at XEN_PROMPT_WAIT_MS=600). After 8 timeouts: "warm-up:
     request ended with error". This is the word that 53df6d5d saw at exit in 4 of 4 cold-map runs.
   - bin/fin with a 5011-token and a 7836-token prompt (workload greedylong): cold-map text = pinned text, bit for bit,
     and equal on a re-run. So on spec off the timeout does no harm to the text.
   - bin/wire3 (bd390bb, the let-pass): the server starts (one let-pass line), serves, wire errors at exit 0. Greedy
     texts = 53df6d5d's fn-fin-pin-off and fn-fin-cm-off (4 of 4); long texts = bin/fin pinned (2 of 2).
   - The cause of the split-sum timeout in cold-map prompt calls is not found. Hypothesis, not verified: in the cold
     map's eager prompt path a flag arrives after the bound while the data is already there. For the cold-map owner.

### Open
- bin/fin fn-fin-cm-dflash2 (53df6d5d's files): greedy texts 1-3 differ from pin-off (common prefixes 411, 854, 129
  chars); fn-fin-pin-dflash2 is equal. Cold map + DFlash2 with the let-pass is not tested on bin/wire3.
- My pinned rows (fn-wire-base on bin/fin, fn-wire-new on bin/wire) give greedy text 3 different from 53df6d5d's
  fn-fin-pin-off from char 129 on ("journey" / "trip"). bin/fin and bin/wire agree, so the branch does not cause it.
- The host test was last run on 6130553. 78d86fc and bd390bb change only qwen38 model code, which test-server does not
  build.
