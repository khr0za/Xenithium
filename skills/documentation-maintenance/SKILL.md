---
name: documentation-maintenance
description: "Use when adding, editing, moving, or removing Blueshift project documentation."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [documentation, markdown, readme, docs, maintenance]
---

# Maintaining Blueshift documentation

Keep the project's documentation accurate, discoverable, and consistent with the code. Read the relevant existing
page and the implementation or configuration it describes before changing it. Make the smallest documentation
change that fully addresses the request; do not turn a focused correction into an unrelated rewrite.

## When to Use

- Adding a new user or contributor guide, or deciding where it belongs.
- Editing, reorganizing, moving, or removing a page in `README.md` or `docs/`.
- Updating documentation links, navigation, examples, tables, or benchmark results.

## Documentation map

Use the existing structure before creating another page:

| Location | Purpose |
| --- | --- |
| `README.md` | Project overview, quick start, headline performance, supported models, and links to detailed guides. Keep it scannable; put procedural depth in `docs/`. |
| `docs/models.md` | Checkpoint folder layout, model downloads, architecture names, and local preset names. |
| `docs/server-env.md` | Server environment variables, CLI flags, and per-model settings behavior. Its tables are generated from the settings catalog (`build/blueshift-settings docs --write`): edit the catalog entry, never a table row; the prose around the tables is hand-written. |
| `docs/<model-id>/recommended-settings.md` | Recommended settings for one model family, with measured use cases and their prerequisites. Keep each model's settings in its own directory. |
| `docs/bench-guide.md` and `docs/bench.md` | How to run benchmarks and the benchmark metric/reference details. |
| Other focused pages in `docs/` | One coherent topic each; link to them from the README index when they are user-facing guides. |

Before adding a page, check whether the information belongs in an existing guide. Create a separate page when it has
a distinct audience or procedure, is substantial enough to navigate independently, or would make its parent page
hard to scan. Do not duplicate long instructions across the README and a guide; summarize and link instead.

## Editing workflow

1. **Set the scope.** Identify the requested facts and the files that own them. Preserve unrelated work in the
   working tree and do not revert edits that predate the task.
2. **Trace claims to their source.** Verify commands against scripts, options against the server or launcher, model
   support against the model/runtime configuration, and performance figures against the recorded benchmark results.
   Do not infer support, compatibility, defaults, or measurements from a model name or an old README entry.
3. **Choose the right location.** Keep overview material in `README.md`, detailed procedures in the relevant guide,
   and model-specific recommendations under that model's directory.
4. **Edit for readers.** Use concise headings, descriptive link text, short paragraphs, and tables only when readers
   need to compare structured values. Keep terminology and units consistent with nearby documentation.
5. **Update every route to the information.** When a document is added, moved, renamed, or removed, find and update
   its incoming relative links, README index entries, references, and any relevant navigation.
6. **Validate the result.** Follow the checklist below. Documentation-only changes do not need a product build unless
   the request specifically asks for one or the documentation example itself requires execution.

## Links, Markdown, and HTML

- Use repository-relative links for files, with paths resolved from the file containing the link. Re-check the
  target after a move or rename; do not assume a link valid from the repository root is valid from `docs/`.
- Check GitHub heading anchors against the final heading text. Preserve established anchors used by other pages,
  especially `#supported-models` in `docs/models.md`, or update all inbound links if an anchor must change.
- Keep code fences labelled with the language where practical. Commands and file names in prose should be formatted
  as code. Examples must match current flags, defaults, paths, and shell conventions.
- GitHub-compatible HTML such as `<details>` / `<summary>`, `<br>`, and image elements is acceptable where it
  improves navigation or compact presentation. Keep tags balanced, use meaningful image `alt` text, and avoid
  JavaScript, custom CSS, or elaborate HTML layouts that do not render reliably on GitHub.
- Preserve the language of the surrounding page unless the request calls for a translation. The README and current
  guides are primarily in English.

## Performance and model documentation

- Keep README benchmark results in closed `<details>` groups, organized by GPU configuration (4, 2, or 1 card) and
  by model where the overview repeats results. Keep summaries short and make the table headings explain the metric,
  context length, concurrency, and units.
- Only publish measured values that can be traced to a benchmark run or an explicitly maintained result. Do not
  manufacture missing values; mark unavailable or inapplicable entries consistently. Keep test hardware, relevant
  settings, and methodology clear enough to interpret the comparison.
- Do not add or retain generated HTML benchmark reports in the repository, or links to such reports. Keep supported
  benchmark instructions and useful results in the maintained Markdown guides and README.
- Do not reintroduce references to the retired Hard Mode benchmark or engine mode. Confirm that model names,
  checkpoint links, drafter names, GPU counts, and recommended settings agree with the current project.

## Moving or removing a document

Before moving or deleting a page:

1. Search the repository for its path, filename, and distinctive title to find inbound references.
2. Decide whether the content is obsolete, duplicated, or still useful. Move or revise useful material rather than
   silently discarding it; do not delete historical data unless the request explicitly includes it.
3. Update links, indexes, parent-page summaries, and any references affected by changed relative paths or anchors.
4. Check for remaining references to the old path and confirm the replacement or removal is intentional.

Do not delete unrelated or user-owned files as cleanup. Do not add generated artifacts to make documentation look
complete.

## Verification checklist

- [ ] Each statement, command, setting, model capability, and performance figure is supported by a current source.
- [ ] Added or changed links resolve from the file that contains them; heading anchors and README navigation work.
- [ ] No remaining links point to a moved or removed page, and the documentation index reflects the final structure.
- [ ] Markdown tables, code fences, and HTML tags are structurally complete and render as intended on GitHub.
- [ ] Model-specific recommendations are in the correct `docs/<model-id>/` directory; benchmark groups are closed
      by default and use consistent units and missing-value notation.
- [ ] No generated HTML benchmark reports or retired Hard Mode references were introduced.
- [ ] `git diff --check` passes, and the final change contains only the requested documentation work.

<!-- Changed by khr0za. -->
