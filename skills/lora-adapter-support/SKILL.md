---
name: lora-adapter-support
description: "Use when extending LoRA adapter support in Blueshift."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [lora, peft, adapter, kernels, arch, contributor]
---

# Extending LoRA adapter support

Instructions for a coding agent (and its human) adding adapter support to Blueshift: a new module, a new model
arch, a new runtime, or a new adapter variant. The user-facing description of the feature is `docs/lora.md`; read it
first. This file is about where each piece of code goes and what must stay true.

## When to Use

- An adapter is refused at start with `has no adapter path in this runtime` or `arch ... has no LoRA adapter path`
  and the task is to make it load.
- A PEFT option the reader refuses (`use_rslora`, `rank_pattern`, ...) should be supported.
- Any change to `lora_apply`, the adapter reader, a `lora_plan` or a `LoraSet`.

Not for serving an adapter that already fits: that is `XEN_LORA_ADAPTER=<dir>` / `--lora <dir>`, no code.

## The five layers (who knows what)

Each layer knows less than the one above it. A change that makes a lower layer learn what an upper one knows is the
usual way this feature breaks the architecture.

| Layer | Files | Knows | Must not know |
| --- | --- | --- | --- |
| Reader (host) | `include/xenithium/model/adapter.hpp`, `src/model/adapter.cpp` | the PEFT directory: config keys, tensor names, F32 -> bf16 | any model: module names, shapes, cards |
| Placement (host) | `include/xenithium/arch/<runtime>/lora_plan.hpp`, `src/arch/<runtime>/lora_plan.cpp` | the runtime's module names (`kSlots`), each base Linear's shape, how it is split over the cards, the bytes it takes | the device, the file's data |
| Loader (device) | `include/xenithium/arch/<runtime>/lora.hpp`, `src/arch/<runtime>/lora.cpp` (`LoraSet`) | cutting a card's slice, packing, uploading, the per-card scratch | where in a step a delta is applied |
| Owners | `kernels/attention/gqa.hpp` (`GqaLora` on `GqaWeights::lora`), `kernels/linear_attention/gdn.hpp` (`GdnLora` on `GdnWeights::lora`), `arch/qwen35/mlp.hpp` (`MlpLora` on `MlpWeights::lora`) | their own projections' deltas, applied before the stage that consumes the projection | the adapter, the plan, other layers |
| Kernel | `include/xenithium/kernels/gemm/lora.hpp`, `src/kernels/gemm/lora.cpp`, host reference `gemm/lora_ref.hpp` | one delta: `out += scale * B (A x)` (`LoraModule`, `LoraScratch`) | which projection of which model it adapts |

Around them: `serve::Options::lora` (the catalog entry `XEN_LORA_ADAPTER` / `--lora`, `src/settings/catalog/`), the
runtime's `serve.cpp` (the option into `ModelOptions::lora_dir`, the adapter's VRAM in the memory plan, the load line),
the registry capability `BackendEntry::lora_archs` (`include/xenithium/serve/backend.hpp`, checked once in
`src/serve/registry.cpp`) and the `adapters` capability of the arch's settings profile (`src/arch/<id>/settings.cpp`),
which decides where the launcher and `--check` show the setting.

## What must stay true

1. **Off is free.** Without the setting: no file read, no VRAM booked, no kernel launched, and greedy replies
   byte-equal to the build before your change. A layer or module the adapter does not touch carries a null pointer
   and runs the same code as without an adapter.
2. **Refuse by name, before the cards open.** Whatever cannot be placed ends the start with a message naming the
   config key or the tensor. Never skip a tensor, never ignore an option. The check runs on the host (reader +
   `lora_plan`), so `--plan` reports it too.
3. **The delta follows its base matrix.** Split over the cards the way the base Linear is split (by output rows or
   by input columns), added into the projection's own fp32 output **before** the stage that consumes it (norm and
   rotary, SwiGLU, the two-card sum). No card sends anything it did not send before.
4. **The delta reads real bf16 rows.** `lora_apply` throws on an input its producer wrote as int8 codes only. Do
   not remove that guard: make the producer write full rows for the layers whose deltas read it
   (`LoraSet::reads_attn_input` / `reads_mlp_input` show the pattern), and only for those. A producer that always writes
   full rows (the Gated DeltaNet layer's input norm: its a / b dots read them) needs no such predicate.
5. **Memory is booked at load.** Weights and scratch are allocated before the KV pool is fitted and counted in the
   runtime's memory plan (`lora_vram` in `src/arch/qwen35/serve.cpp`). The scratch holds the largest call: a
   prompt chunk's rows and never less than the largest decode row shape; `lora_apply` throws past it. A buffer first
   allocated inside a request is a bug.
6. **A fused path is left only where a delta needs it.** When a fused kernel has no fp32 value to add to (the
   gate | up + SwiGLU epilogue), take the unfused path for layers that carry that module, not for every layer and
   never without an adapter. Its cost is part of the measured cost.
7. **One rounding point.** The mid `A x` is summed in fp32 and rounded to bf16 once; `B mid` is summed in fp32. The
   host reference rounds at the same point. Change both or neither.

## Procedure

Find your case; the steps are in the order to do them. Each step ends with the check that proves it.

### A. A new module in a runtime that already has adapters

Example: a projection the qwen35 runtime refuses today.

1. **Find the base Linear's fp32 output and its consumer.** Read the kernel that owns the projection. Write down:
   the buffer the base GEMM sums into, its row stride, what reads it next, and how the matrix is split over two
   cards (rows or columns). Done when you can fill one row of the table at the top of
   `include/xenithium/arch/qwen35/lora_plan.hpp`. No fp32 output before the consumer (a fused epilogue, a
   quantized-only path) means the unfused path of rule 6, or the module cannot be supported yet: say so, do not
   approximate. A small matrix a kernel reads raw as bf16 (the GDN's `in_proj_a` / `in_proj_b`) can take its delta
   merged into a per-layer copy at load (`LoraPlacement::merged`, `LoraSet::merge_gdn_ab`); its bytes are the copy's.
   The copy's one bf16 rounding is half a unit of the weight, not of the delta, so a small delta loses part of itself
   (8 % of it on a measured adapter, `docs/lora.md`): measure that on a real adapter before choosing a merge.
2. **Give the owner its deltas.** Add a `LoraModule` to the owner's struct beside its weights (`GqaLora`,
   `GdnLora`, `MlpLora`), or a new struct of the same form (modules + `LoraScratch *scratch`) for a new owner, reached through
   a `const ...Lora *lora = nullptr` on the weights struct.
3. **Place it.** In `lora_plan.cpp`: a `LoraSlot` value, its PEFT module name in `kSlots`, its case in `place()`
   (`by_rows`, `in`, `out`, `out_off` = the delta's first column in a card's target row). Keep every refusal:
   wrong layer kind, wrong shape, a slice that is not whole 16-column tiles.
4. **Load it.** In `LoraSet` (`src/arch/qwen35/lora.cpp`): fill the owner's struct from the placement. If the
   delta reads an input the prompt path may write as codes only, extend the `reads_*_input` answer (rule 4).
5. **Apply it.** One `kernels::lora_apply(q, rows, x, module, out, out_ld, *scratch)` on the card's queue, after
   the base GEMM and before the consumer, in the decode path **and** in the prompt (many-row) path. A lambda that
   is stored and called later captures its layer's pointers by value.
6. **Gate it.** Add the module to `all_mods()` in `tests/lora_fixture.hpp`; `tests/test_adapter.cpp` (host) then
   places it on one and two cards and `tests/test_lora.cpp` (GPU) runs every card's slice against
   `lora_apply_ref`. Add a refusal case for each new way the module can be wrong.
7. **Serve it** (section "Gates" below), then update the docs (section "Settings and docs").

### B. A model arch served by a runtime that already has adapters

Example: an arch listed in the qwen35 runtime's `archs` but not in its `lora_archs`.

1. Check which of the runtime's slots the arch has, and which of its blocks have no slot (routed experts, another
   attention kind). `lora_plan` must refuse every target on such a block by name: add the `Config` test beside the
   existing full-attention check.
2. Check every prompt and decode path the arch takes that the listed archs do not (its own prefill mode, step rows,
   weight format): each needs steps A.4 and A.5 verified, not assumed.
3. Add the arch to `lora_archs` in the runtime's `serve_entry()` and the `adapters` capability to its settings profile
   (`src/arch/<id>/settings.cpp`); regenerate the snapshot (`build/blueshift-settings snapshot --write`) and check the
   arch's key list gained `XEN_LORA_ADAPTER`.
4. Gates and docs as in A.6 and A.7, with a geometry of that arch in the fixture when its shapes differ in kind
   (an output gate, a different head layout).

### C. A runtime without adapters

Example: `src/arch/qwen38/`.

1. Reuse the reader and the kernel unchanged. Write the runtime's own `lora_plan.{hpp,cpp}` (HOST in its
   `sources.cmake`) and `lora.{hpp,cpp}` (DEVICE), with the same split as the qwen35 pair: the plan is pure host
   code and testable without a card.
2. Wire the option: `serve::Options::lora` into the runtime's model options; the adapter opened and planned on the
   host at backend construction (a bad adapter ends the start before the cards open) and in the runtime's `plan`
   (its weights and scratch in the memory plan); the load line as in `src/arch/qwen35/serve.cpp`.
3. Then section A for each module, and `lora_archs` last, when the gates pass. Until then the registry refuses
   `--lora` for the arch, which is the correct state of an unfinished branch.

### D. A new adapter variant

1. A variant that only changes numbers every arch already runs (`use_rslora`: scale = `lora_alpha / sqrt(r)`;
   `rank_pattern` / `alpha_pattern`: rank and scale per module) belongs in the reader: remove its refusal in
   `src/model/adapter.cpp`, carry the value on `LoraTarget` if it becomes per module, and turn the refusal case in
   `tests/test_adapter.cpp` into an acceptance case with the value checked. Per-module rank also changes the
   plan's `rank16` and the scratch sizing: follow both.
2. A variant that changes the math (`use_dora`, trained biases, `modules_to_save`) is a new kernel op with its own
   host reference and its own owner fields. Do not fold it into `lora_apply`, and keep the refusal until every
   path is gated.

## Gates

Build with zero warnings (`scripts/build-host.sh`), then:

- `scripts/test.sh -R adapter` (host) and `scripts/test.sh -R lora` (GPU, cards idle).
- `scripts/test.sh` whole: `xenithium-test-settings` fails when the catalog, the snapshot and the generated tables of
  `docs/server-env.md` disagree.
- **Served, on the shipped settings of the model, on one card and on two** (a kernel gate proves the kernel, not
  the feature: the same kernel fed a stale buffer passes it). Greedy requests, short and long prompts, a cached
  second turn:
  - adapter off, your build against the build before it: replies and log-probs byte-equal, decode step time and
    prompt speed unchanged;
  - a zero-delta adapter (A random, B zero, every module): the kernel gate requires the output bit-identical;
    served, every difference from the base must be explained by a path the adapter load switches, and stated in
    `docs/lora.md`;
  - a real adapter: replies differ from the base, one card and two cards agree as closely as they do without the
    adapter, and the load line shows the expected rank, matrices and VRAM;
  - the cost: decode step time, prompt speed on a long prompt, VRAM per card, against the same server without the
    adapter.

## Settings and docs

- `docs/lora.md`: the supported table, the refusal list, the placement table, the measured cost, and
  "What is not established". A number there comes from a run of your branch; name the cards, the model settings and
  the adapter.
- The setting's brief in its catalog entry (`src/settings/catalog/`) is the launcher's help text and the
  `docs/server-env.md` row (generated: `build/blueshift-settings docs --write`): it names the archs and the cost.
- `README.md`: the supported models table when a model gains adapters.

## Pitfalls

- "Adapter on differs from adapter off" proves a delta is added, not that it is the right one. Compare against the
  host reference per module, and say plainly when no merged-weights reference was run.
- One card hides two-card bugs (a pending sum, a slice offset, a send that was skipped) and two cards hide
  one-card memory limits. Run both.
- A prompt chunk can be longer than any decode shape and a decode shape longer than a small chunk: size the scratch
  from both.
- A zero pad (rank to 16) must be zero in A's rows **and** B's columns.
- PEFT names tensors after the base checkpoint's modules; the prefix differs per model family. Pass the arch's own
  prefix to `Adapter::open`, do not strip names by pattern.

## Verification

- [ ] Each changed layer still knows only its column of the table above (no module name in a kernel, no shape in
      the reader).
- [ ] Without the setting: byte-equal replies against the previous build, on one and two cards.
- [ ] Every refusal has a host test that checks the message names the key or tensor.
- [ ] New modules are in the fixture and pass the GPU gate on one and two cards, at decode and prompt row counts.
- [ ] The memory plan (`blueshift-server --plan`) grows by the adapter's weights and scratch.
- [ ] `docs/lora.md` and the catalog entry's brief agree, and every number is from this branch.
- [ ] The pull request holds only this feature's files, and its description lists what was not measured.

<!-- Changed by khr0za. -->
