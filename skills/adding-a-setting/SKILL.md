---
name: adding-a-setting
description: "Use when adding, changing or removing a server setting."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [settings, configuration, catalog, flags, environment, launcher, docs, contributor]
---

# Adding a server setting

Instructions for a coding agent (and its human) who adds, renames, re-defaults or removes a setting of
`blueshift-server`: a `--flag` / `XEN_*` key, an environment switch the server reads itself, or a value only the
launcher keeps. Every setting is **one entry** of the settings catalog; the server's flag and `--help`, the resolver
behind `--settings` and `scripts/start-server.sh`, the launcher's row and help panel, the tables of
`docs/server-env.md`, the JSON snapshot and `--check` are all generated from it. You never write a setting twice.

## When to Use

- A new `--flag` / `XEN_*` key, or a new value of an existing one.
- A default changes, a range narrows, a setting is renamed, hidden or removed.
- A model reads a setting it did not read before (or stops), or refuses a combination.
- Not for: tuning values for a model (that is a preset, `models/presets/<id>.env`; see `docs/server-env.md`,
  "Per-model settings files").

## Where a setting lives

| What | File | Holds |
| --- | --- | --- |
| the value the engine uses | `include/xenithium/serve/options.hpp` | one `serve::Options` field; **its initialiser is the default** |
| the setting | `src/settings/catalog/<group>.cpp` | one `Setting` entry: key, flag, label, group, kind, bounds, binding to the field, what a model needs to read it, description |
| what a model reads, narrows, refuses | `src/arch/<id>/settings.cpp` | the arch's `settings::Profile`: capabilities, `reads`, `narrow`, `refuses_unread`, rules |
| rules for every model | `src/settings/rules.cpp` | `generic_rules()`: needs / refuses / warns as data |
| refusals that need the checkpoint, the plan or the cards | the runtime's `serve.cpp` | a throw of `serve::OptionError(rule, message)` naming a declared rule (`EngineRule`, the runtime's `BackendRule`) |
| generated | `docs/server-env.md` tables, `tests/data/settings_catalog.json` | `build/blueshift-settings docs --write`, `snapshot --write` |

A default that changes, or a new one that does not do what the engine did before, makes the stored chats of the KV store
wrong: raise `kKvStoreVersion` (`docs/kv-store.md`; `snapshot --write` refuses a changed default without it).

Nothing else names a setting: `tools/server/`, `tools/launch/`, `scripts/start-server.sh` and `src/settings/` (outside
the catalog files) need no edit for a new one, and none of them may compare an arch id.

## Procedure: a new setting

1. **Decide how the server gets it** (`Setting::delivery`):
   - `Delivery::flag` (the normal case): a `serve::Options` field, a `--kebab-case` flag, a `XEN_SNAKE_CASE` key.
   - `Delivery::environment`: a switch the server's code reads from its environment (diagnostics, probe switches).
     Read it only through `include/xenithium/util/env.hpp` with exactly the catalog key as a literal name, by the
     helper whose meaning of "set" it needs (`env_flag`: non-empty and not `0`; `env_is_one`; `env_unless_zero`: on by
     default; `env_int_or` / `env_real_or`: empty = the default, which the entry's default or brief states);
     `test_settings` fails on a `std::getenv` anywhere else, an unknown name, a helper that does not fit the kind, or a
     fallback the entry does not state.
   - `Delivery::front_end`: only the launcher reads it (`XEN_MODELS_DIR`).

   Done when: the delivery is chosen and, for a flag setting, the name of the field is fixed.
2. **Add the field** (flag settings) to `serve::Options` with its default as the initialiser and a comment that gives
   the unit and what `0` / empty / a sentinel means. The default is the behaviour before your change: a new feature
   ships off unless measured otherwise. Done when: the struct compiles and nothing else holds the default.
3. **Add the catalog entry** in the group file the launcher should show it under (`model_network`, `capacity`,
   `speculative`, `prompt`, `numerics`, `trained_select`, `sampling`, `queue`, `runtime`, `diagnostics`, `adapters`),
   at the place in the group where it reads best. Use designated initialisers; set only what differs from the
   defaults of `Setting`:
   - `.key`, `.flag`, `.label` (a few words, sentence case), `.group`, `.kind` (`integer`, `real`, `toggle` = 0/1,
     `choice` = a closed list, `path`, `text`, `int_list`).
   - `.bounds`: `lo` / `hi` (the range the engine takes), `multiple_of`, `choices` (a closed list for `choice`,
     suggestions otherwise, each with an optional display name), `words` (accepted beside the type: `"auto"`),
     `refused` (a value of the type refused with its own reason), `empty_ok` (empty = unset, the description says what
     that means), `zero_is_off`, `lo_open` / `hi_open`.
   - `.bind = bind<&serve::Options::field>()` (or `bind_auto<&serve::Options::field, sentinel>()` when the field spells
     `auto` as a sentinel). Unbound only for `environment` / `front_end` entries.
   - `.needs`: the capability a runtime must have to read it (below); none = every model.
   - `.unit`, `.value_hint` (the `--help` value: `N`, `auto|N`, `DIR`), `.output` (`same`, `numerics`, `run_to_run`:
     what a non-default value does to the reply bits), `.moves_memory` (the memory plan reads it), `.stub_reads`,
     `.file = FileScope::model` only for what one model's file shares across card counts, `.path` (the picker and the
     existence check of a path), `.default_text` only when the default is a word the resolver turns into a value,
     `.default_note` when the docs' default cell needs words.
   - `.brief`: the description, in plain words. First paragraph: what it does. Then one line per value,
     `` `value`  meaning ``. Then labelled lines `Gives:` / `Takes:` / `Output:` / `Needs:` / `Note:`, and `- ` bullets
     where models differ. No round numbers, no measurements without their build, no other engines' names. `.docs` only
     when the docs cell must say more than the brief.

   Done when: `scripts/build-host.sh blueshift-settings` builds and `build/blueshift-server --help all` shows the flag
   with its default.
4. **Say which models read it.** Pick an existing `settings::Capability` (`include/xenithium/settings/setting.hpp`)
   that names the feature. Add a new capability only when it gates two settings or more, or two archs or more have
   it; otherwise set `.needs = {Capability::arch_listed}` and add the key to the reading arch's `p.reads`. A capability
   names a feature, never a model. A model that takes a narrower range or fewer values gets a `narrow` line in its
   profile. Done when: `build/blueshift-settings snapshot --write` shows the key under exactly the archs that read it.
5. **Write the conditions as rules, not code.** A setting that is only read when another is set: a `needs` rule. A
   combination the server must refuse: a `refuses` rule (with `.why` and, when useful, `.fix`). A start that works but
   deserves a notice: `warns`. Put a rule in the arch's profile when only that arch has it, in `generic_rules()`
   otherwise; use the `Condition` helpers (`is`, `is_not`, `one_of`, `set`, `empty`, `below`, `at_least`, `all_of`,
   `any_of`, `none_of`) and a `custom` predicate only when data cannot say it. What needs the checkpoint, the memory
   plan or the cards stays in the runtime's `serve.cpp` as `throw serve::OptionError(rule, message)` with the rule
   declared (`backend_checked = true`) so the docs list it. Done when: `check()` gives the finding for the bad
   combination and none for the defaults.
6. **Use it.** The runtime reads `o.field` in its `serve.cpp` (`resolve()` turns `auto` into the arch's value) and
   passes it on in its own options. Never parse the flag or `getenv` the key anywhere else. Done when: the value
   reaches the code that acts on it, and the default path is byte-identical to the build before (the model's gates).
7. **Regenerate and review.** `build/blueshift-settings snapshot --write` and `build/blueshift-settings docs --write`;
   read both diffs: one new snapshot line, one new docs row (plus any refusal rows), nothing else moved. If the
   setting changes what a hand-written paragraph of `docs/server-env.md` says, edit that paragraph too.
8. **Test.** In `tests/test_settings.cpp`: the rule fires on the bad combination, stays quiet at the defaults, and is
   skipped while the setting is unused; a narrowed range on the arch that narrows it. A launcher-visible behaviour
   (a row that appears or greys with another value) gets a check in `tests/test_launch.cpp`. Done when:
   `scripts/test.sh` passes (host gates always; GPU gates with idle cards) and the build prints no warning.

## Changing an existing setting

- **Default:** change the field's initialiser only. The snapshot diff shows the new default; `blueshift-settings
  lint-presets` lists presets that now set the default value (keep or drop each line deliberately). State the measured
  reason in the change.
- **Range or values:** the entry's `bounds` (every model) or the arch's `narrow` (one model). A value that was
  accepted and now is refused breaks someone's settings file: say so in the change.
- **Rename:** the new key in `.key`, the old one in `.former_keys`: files that still hold it keep working, with a
  notice naming the new key. Rename the flag only with the key.
- **Remove:** the entry, the field and every use in one change. A settings file that still sets the key gets the
  "not a setting of this build" notice, a command line with the flag is refused as an unknown option; name the
  replacement in the change.
- **Hide:** `.hidden = true` only for diagnostics and details behind a main switch. A hidden setting keeps its docs row,
  its flag and its checks; the launcher lists it when it is set, when a problem names it, or after `H`.

## Pitfalls

- A docs table edited by hand: `xenithium-test-settings` fails until the catalog says it and `docs --write` ran.
- A default written in a second place (a preset that repeats it, a comment with the number, a launcher constant): the
  field's initialiser is the only default.
- `if (arch == "...")` in `tools/`, `src/settings/` or `src/server/`: express it as a capability, a `reads` line, a
  `narrow` line or a rule of that arch's profile.
- Values are parsed strictly: `abc` for a number and `1.5` for an integer are refused with the value named, not read
  as 0. Do not loosen a kind to accept a sloppy file.
- An empty value in a settings file means the default unless the entry has `empty_ok` and a non-empty default (then
  empty is a value of its own: `XEN_VISION_FFMPEG=` turns video off). Choose `empty_ok` on purpose.
- Two entries may share a flag only when two runtimes read the same flag as different keys (`--tp`: `XEN_TP`,
  `XEN_Q38_TP`); the command line takes the entry the model's arch reads.
- An environment switch set in a settings file reaches the server through one re-start of the process
  (`XEN_SETTINGS_APPLIED`); a switch read before `main` is only correct after that re-start. Prefer a flag setting.

## Verification

- `build/blueshift-server --help all` shows the flag, its default and the first sentence of its brief.
- `SERVE_DRY_RUN=1 scripts/start-server.sh` (or `build/blueshift-server --settings server.env --print-command`) shows
  the flag at its resolved value; `--explain` names where a non-default value came from.
- `build/blueshift-settings check FILE` reports the refusals and warnings you added, on a file that triggers them.
- `build/blueshift-settings docs --check` and `snapshot --check` exit 0; `build/blueshift-settings lint-presets` has
  no error.
- `scripts/test.sh` passes; the launcher (`scripts/launch.sh`) shows the row under its group for the archs that read
  it, greyed with the reason for the others (`a`).

<!-- Changed by khr0za. -->
