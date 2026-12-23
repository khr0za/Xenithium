---
name: sizing-memory
description: "Use when a change adds, resizes or removes a VRAM buffer."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [memory, vram, host-ram, plan, kv-pool, experts, launcher, contributor]
---

# Keeping the memory plan true

Instructions for a coding agent (and its human) whose change touches what a load allocates: a new device buffer, a
buffer that grows with a setting, a new drafter or adapter, a new arch. `blueshift-server --plan` (and the launcher,
which runs it) says before the load how large the KV pool is, how many experts stay hot, what the host RAM pins, and
which setting is refused. The plan never promises more than the load gives: its pool is at most the load's.

## When to Use

- A model's constructor or load path allocates a new buffer, or an existing one changes size.
- A setting starts to move memory (`.moves_memory` in its catalog entry).
- A new arch or runtime gets a serving backend (its `demand` function).
- `--plan` and the load's `KV pool sized to the VRAM left: N` line disagree.

## Where the plan lives

| What | File | Holds |
| --- | --- | --- |
| what the machine has | `src/memory/available.cpp` | free VRAM per card (sysman), free host RAM |
| what a load takes | `include/xenithium/memory/demand.hpp` | `memory::Demand`: per card weights / state / runtime, the KV sizing, the experts, the host RAM |
| the fit | `src/memory/fit.cpp` | pool, hot experts, prefix cache; findings `memory.*` with the largest slots and context that fit |
| an arch's demand | `src/arch/<id>/serve.cpp` `demand()` | fills `Demand` from the checkpoint, the options and the size functions below |
| buffer sizes | `runtime_vram.hpp/.cpp`, `model.hpp` of the arch; `DFlash::vram`; `load::dense_card_bytes`; `HeadCands::card_bytes`; the kernels' `*_scratch_bytes` | one function per size, called by the allocation and by `demand()` |
| the refusals | `src/settings/rules.cpp` `engine_rules()` | `memory.does-not-fit`, `memory.host-ram`, and the warnings |

## Procedure: a buffer is added or changes size

1. **Give the size one home.** Write (or extend) the function that returns its bytes from the config and the options,
   next to the code that allocates it (`model_vram()` of the arch sums the per-model buffers; a component has its own
   `bytes_of` / `card_bytes` / `vram`). The allocation calls that function. Never write the arithmetic a second time
   in `serve.cpp`. Done when: `grep` finds the size expression once.
2. **Count it in the demand.** `demand()` adds the function's result to the right part: `weights_gib` (read from the
   checkpoint), `state_gib` (grows with slots or context), `runtime_gib` (everything else). Settings that change it
   reach the function through the same options struct the load builds (`dflash_options_of`, `slot_capacity`, ...),
   not through a copy of their defaults.
3. **Keep the remainder named and small.** What no code can size (graphs, command lists, kernels' first-use
   workspaces, the driver's own) is a named `Unsized` / `GrownGraphs` constant of the arch, split into a part every
   card holds and a part divided over the cards. Do not grow it to absorb a buffer you can size. A new constant needs a
   comment that says what it stands for and that it was fitted.
4. **Check against loads.** For each shipped preset the change touches, start the server and compare its
   `KV pool sized to the VRAM left: N` (MoE: the hot-expert count) with `--plan`'s `kv_tokens` (`hot`), converted to
   GiB per card. The plan must stay under the load, by about 0.05 GiB (the spread between loads), on every card count
   the arch ships. Done when: no case is above, none far below.
5. **Prove the load did not change.** A refactor that moves a size into a function keeps every allocation byte-equal:
   the same pool and hot-expert count in the load line, the same greedy text (the model's gates).

## Pitfalls

- A constant fitted over the whole gap hides the next drift: the next buffer that grows breaks the plan silently.
  Fit only after every sizable buffer is counted, and fit with all of them in.
- A fitted remainder that grows with the slots is usually a counted part one sizing path leaves out (the state a pool
  grows over): compare it with the per-slot parts before keeping it. Graphs a load records after its pool grows take
  what the load keeps free down to the VRAM floor; they need no part of their own.
- Two cards and one card differ in what each card holds whole (the head, the embedding stage) and what is split;
  fit on both.
- A VRAM refusal is a warning in the launcher (the card may free up); a host RAM refusal blocks the start (the process
  would be killed).
- `sysman` reports what other processes hold; the plan subtracts a card that is busy and says so
  (`memory.cards-busy`).

## Verification

- `build/blueshift-server --settings FILE --plan` prints the plan as JSON (`--plan idle` assumes free cards);
  exit 2 names the refusal and the largest slots / context that fit.
- `ctest -L host` passes (`xenithium-test-memory`: pools, experts, host RAM, findings, JSON).
- `build/blueshift-settings docs --check` exits 0 when a rule changed.

<!-- Changed by khr0za. -->
