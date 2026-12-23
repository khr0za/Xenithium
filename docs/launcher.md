# The launcher: `scripts/launch.sh`

A full-screen terminal interface for `blueshift-server`: pick a model, edit its settings (each model keeps its own
file, `models/<id>.env`, started from the shipped preset `models/presets/<id>.env`) with their documentation beside them, see the exact command `scripts/start-server.sh`
will run, launch it, and watch the server load and serve.

    scripts/build-host.sh blueshift-launch    # once (host only, no GPU code; a few seconds)
    scripts/launch.sh                         # opens ./server.env: the model it names, with that model's own settings
    scripts/launch.sh --env profiles/long.env # another settings file
    scripts/launch.sh --check                 # no screen: catalog and the file's invalid settings
    docker compose run --rm launch            # the same launcher in the Docker image (README.md, "Run with Docker Compose")

It needs a terminal of at least 64 x 18 (100 columns or more puts the help beside the list), and
uses truecolor when `COLORTERM` says so, else 256 colours; `NO_COLOR` turns colours off. The theme is royal blue (frames, tabs, the chosen option, panels); orange, green, yellow and red keep their meaning (changed, ok, warning, error). The mouse
works (click a setting, click it again to edit, wheel to scroll, click a tab).

## Screens

Four tabs, `1`-`4` or `Tab`; the Chat tab is hidden for now, so the header shows Settings `1`, Logs `2`, Benchmark `3`. The top bar shows the server state, whether the cards are free and the GPUs' power.

**Settings** (`1`)

- the model card, two lines: the checkpoint (its arch from the engine's own registry: `qwen38` / `qwen35` / `llama` /
  `flint`, size on disk, path), then whether it is ready to launch: slots and the max context (plus a `YaRN F` chip when the max context passes the
  trained positions and the load will scale the rotary), for MoE models the
  hot-expert ranking (`✓ experts ranking saved 2 h ago`, or `✓ experts ranking: recorded from this run on` before the
  server has saved one), the drafter, the prefix cache and
  the address it will listen on; a missing server binary shows there in red. Every served model gets a third
  line, the **memory plan**, from `blueshift-server --plan` run through the script for the current values, off the UI
  thread (~0.4 s; "updating..." meanwhile): on the cards' free VRAM now (`SERVE_PLAN=1`), or on idle cards while a
  server runs (`SERVE_PLAN=idle`: a launch stops it first). The dense models (qwen35, llama, flint) lead with the
  **KV context** the launch will have - the pool's tokens and GiB per card, and what it holds (`2 x max context, or
  16 x 69,440`: full-length requests, or every slot at once) - then VRAM per card; MoE models (qwen38) show
  VRAM per card, the KV tokens, and the hot experts out of the model's total. All end with the pinned host RAM against
  the RAM free now. The help panel of every setting the plan reads (slots, max context, KV dtype, KV pool, reserve,
  cards, the drafters and their settings, rows per sequence, prefill chunk, image input, warm-up, hot experts, prefix
  cache, ...) starts with the same numbers **and the KV pool each value of that setting would give**, the current one
  marked, the others with their change in percent (MoE: the hot experts beside it, since their pool is a formula of
  slots and context); a value the load would refuse reads `will not load: <why>`. The table is one plan per value, in
  parallel, started once the selection has rested a quarter of a second; a setting whose values all give the same pool
  says so under its text instead. The list a setting opens with `⏎` shows each value's KV tokens too. Under the text
  the panel shows the plan by part: weights, KV cache, slot states, hot experts, scratch, and the pinned host RAM
  (cold experts, embedding and the prefix cache, which the load pins at start); the "Capacity & memory" group's panel
  shows it as well. The launcher prints the plan's own findings (the same words as `--plan`): pinned host RAM past the free RAM (less what stays for the server process, the system and the load's
  read-ahead) is an error that blocks the launch (a load past it is killed by the kernel), a warning only while a
  server runs (its RAM is counted in what is free); a max context or pool whose KV does not fit the cards is a warning,
  since the VRAM side is an estimate and the load measures the cards and decides; a prefix cache cut to the RAM left, a
  pinned hot count past what fits (the load cuts it to the fit) and cards other processes hold VRAM on are warnings.
  qwen38's hot experts and the dense models' KV pool are estimates (their loads measure the free VRAM) marked with `~`.
  "Hot experts in VRAM" (`XEN_HOT`) counts experts over all MoE layers, each split over both cards. `m` opens the model list: every directory
  under the models folder (the settings file's `XEN_MODELS_DIR`, empty = the project's `models/`; `--models DIR` for another place) with a
  `config.json`, grouped by arch, MTP and DFlash drafter
  directories left out, checkpoints the engine does not serve greyed; type to filter, or "Other directory" for any path
  (Tab completes). Picking another model opens **that model's own settings file** (your `models/<id>.env`, else the preset
  `models/presets/<id>.env`, found by its `XEN_MODEL` line; the defaults when it has neither, created as
  `models/<checkpoint folder>.env` by the next save), so
  one model's values never carry over to another; with unsaved changes it asks first (save them, discard them, or
  cancel). The Settings frame's title names the file (`models/qwen38-flash-next.env`, `(preset)` while a preset is shown, `(new)` when the model has no file yet).
  The served model name (`XEN_SERVED_NAME`) takes the checkpoint's folder name when it is blank or left
  at its default, and follows it again when the model changes; set it to override.
- the settings, grouped in the order you decide them: model and network, capacity and memory, speculative decoding,
  prompt processing and cache, numerics, queue, runtime, diagnostics. Only the settings the server reads for this model
  are listed (`a` shows the others, marked n/a): the other arch's settings, a setting whose switch is off (draft
  vocabulary with the drafter off, SJF aging unless the queue policy is sjf, ...), and with the stub engine on
  everything the stub does not read. A search (`/`) also finds this model's settings whose switch is off, marked n/a
  (`/ https` shows Images by http(s) link while Image input is off). A launch passes the hidden ones at their default. A value that differs from the
  default is orange, an invalid one red, and `●` marks a setting changed since the file was opened. The expert files
  show this model's state next to `auto` (`auto · ranked 2 h ago`, `auto · none yet`, `auto · server creates`).
- the help panel: a problem with the value first (why it is refused), then what the selected setting does, laid out
  the same way for every setting: one or two plain sentences; a line per value worth knowing, the values in one column
  (`on` / `off`, `auto`, `empty`, ...); then labelled lines - `Gives:` (what it improves), `Takes:` (what it costs),
  `Output:` (does the reply change), `Needs:`, `KV context:` (what it does to the pool), `Tip:`, `Note:` - and bullets where
  models differ. Setting names and values are drawn as code. At the bottom the facts: the value now, the default, the
  options or range, which arch reads it, and its key and flag. On a group header it says what the group is about. The
  full row with its history and measurements stays in `docs/server-env.md` (find searches it). `J` `K` scroll a long
  text.
- the command: what `scripts/start-server.sh` prints with `SERVE_DRY_RUN=1` for the current values (the server's own
  resolver, run in the launcher), refreshed on every change.
- the bottom line: the keys, and on the right what needs attention: unsaved changes, invalid settings or warnings, or
  `✓ ready to launch`. `i` lists every problem; Enter jumps to the setting.

**Logs** (`2`)

- the state: loading (time and the log's last line), READY with the URL (the LAN address when the
  server listens on `0.0.0.0`), stopping, or exited with its status.
- live numbers from `/metrics` once ready, on two lines. Now: requests running / slots, waiting,
  decode tok/s of the whole server (the tokens of all requests together over the last ~6 s, polled
  every second), per stream (that over the requests running), the peak since the server was seen,
  and for `qwen35` the KV pool use. Since the server started: requests done, tokens decoded and
  prefilled over all requests, and for `qwen35` the preemptions.
- the GPUs, one row: each card's board power now (its energy counter over the last second, from
  the xe driver's hwmon files; no root), its power limit and package temperature. The total is
  also in the top bar. Read-only: the launcher does not change power limits.
- the server's log, following its end (`↑` / PgUp scroll back, `End` follows again, `w` wraps).

**Chat** (hidden for now; was `3`)

- a conversation with the running server: type, `Enter` sends, the answer streams in as it is
  generated. The whole conversation is sent every turn (it is a chat, not single-shot prompts),
  so later answers see the earlier ones.
- the model's thinking streams too, shown dimmed above the answer, where the checkpoint thinks by
  default. The box header shows the live elapsed time while it answers, then the answer's time,
  token count and tok/s (from the stream's usage chunk).
- `Esc` stops a running answer (the connection closes and the server aborts it); the partial
  answer is not kept, so the next send continues from the last finished turn. `F4` starts a new
  conversation. `↑` `↓` PgUp PgDn scroll the transcript, `End` follows again.
- the tab refuses to send while no server runs (`r` launches one) or while it is still loading.

**Benchmark** (`3`)

- The tab splits in two: the runs list on top, and below it a log panel that tails the
  benchmark's output (`build/launch/bench.log`) live while a run is in flight. `j` `k` scroll it,
  `g` jumps to the top, `G` follows the end again, `w` toggles line wrapping, and the mouse
  wheel over the panel scrolls it.
- Benchmark runs, grouped by the model each run hit (`env.model`): one header per model (its run count), its runs
  newest first, each with the headline decode (the figure weighted over the output categories), the deepest prefill
  rate (`pp@depth`), the decode rate at the deepest context (`dec@depth`) and the widest concurrency total
  (`conc@streams`), where the run measured them.
- `Enter` opens a run's report: model, endpoint, host, the weighted decode with its per-category breakdown, the
  prefill, decode-at-depth and concurrency tables, tokens per joule and the quality score where measured (each wrong answer on a red line
  of its own: the question's id, the expected answer and the one given), then the run's notes. In the log a
  finished scenario's wrong answers are red lines marked `✗`. Every scenario's charts are in the run's `report.html` (one self-contained file; its path is shown),
  every table in `report.txt` (`blueshift-bench report <run>`; `blueshift-bench compare A B` sets two runs side by
  side). `Esc` goes back. A run started from the launcher samples the cards' power (the server is on this machine).
- `r` runs `blueshift-bench` ([bench.md](bench.md)) against the running server (the served model's name from
  `/v1/models`) after a pick of what to measure. A suite's tag is the run name's suffix:
  - **Standard** (`standard`, ~13 min): decode by category, concurrency 1-16, prefill to 128K tokens, decode at 32K
    and 109K of context, an agent session on the prefix cache, JSON-schema output, answer quality. The numbers to quote
    for a build;
  - **Quick look** (`quick`, ~3 min): every headline number once;
  - **Full** (`full`, ~62 min): every scenario, to the server's max context;
  - **Long contexts** (`long`, ~13 min): prefill to 250K, decode at depth, the needle, a long agent session. The set
    to run after changing a long-context setting (`XEN_ATTN_SELECT`, `XEN_PREFILL_SELECT`, the KV format);
  - **Load** (`load`, ~12 min): concurrency 1-16, requests arriving at a rate, a long prompt arriving beside running
    streams, a burst on one document, mixed depths. The set to run after changing a scheduler setting. A level past the
    server's slot count (`XEN_SLOTS`) queues the excess requests, so its TTFT includes that wait;
  - **Agents** (`agents`, ~25 min): 1, 2 and 4 agents each reading a long document at once and then producing 10K
    tokens of maths, code, edits and the other kinds of output on it; a long prompt read while three agents generate;
    a long session. The documents are sized from the server's KV pool (75 % of it for four agents), so the case
    follows `XEN_KV`, the card count and the pool setting;
  - **Check the output** (`check`, ~7 min): graded answers, the needle, reply repeatability, JSON-schema output,
    image input (skipped unless `XEN_VISION=1`), tool calls. The set to run after a numerics or a lossy setting changed;
  - **Real-world apps** (`apps`, ~7 min): chat users with pauses against a latency target (the most users carried),
    questions over retrieved passages under load, editor autocomplete with abandoned requests, an agent's tool calls,
    one 8K-token reply cut into stretches;
  - **Decode only**, **Prefill only**, **Concurrency sweep**: that scenario alone (`decode`, `prefill`,
    `concurrency`);
  - **Concurrency at stream counts you enter** (`streams`): asks for the counts (e.g. `1, 8, 24, 48`; 1-256, at most
    12, commas or spaces), then runs the concurrency scenario at them (`--set concurrency.levels=`). The prompt names
    the server's slot count when the launcher started it: a count past it queues. The counts are kept for the next
    run of the session and recorded as the `bench_streams` note.

  Depths past the server's max context are skipped and named in the report.

  Every run records the server's launch settings as notes in its `results.json` (`--note KEY=VALUE`):
  `bench_mode`, `engine_rev` (`git describe --always --dirty` of the tree), `settings_file`, and every non-empty
  setting of `build/launch/launch.env` when the launcher started the server. A server started outside the
  launcher records its command line as `server_cmd` instead. The report (`Enter`) lists the notes as
  `KEY=value` pairs.
- Every run measures by the tool's one method ([bench.md](bench.md#the-method)); a run's report (`Enter`) names its
  version, and a run made before it (with a mode: easy, medium or hard) is marked as older: its numbers do not compare
  with newer runs.
- `x` stops a run the tab started — `Esc` deliberately does not, so an accidental press can't
  kill a run. The binary and the runs directory come from `--bench-bin` and `--bench-runs` (defaults
  `build/blueshift-bench` and `$XEN_BENCH_RUNS`, else `~/.xenithium/bench/runs`).

A first start without a settings file opens a short welcome: pick a model, check the settings, launch.

## Keys

| key | does |
| --- | --- |
| `↑` `↓` / `j` `k`, PgUp PgDn, Home End | move |
| `Enter` | change: a popup for choices and suggestions, a line editor for the rest; fold a group |
| `←` `→` / `h` `l` | previous / next choice (or suggestion) in place; fold / unfold a group |
| `Space` | toggle on / off, next choice |
| `e` (F2) | type a custom value; `Tab` completes paths, `Ctrl-U` clears, `Esc` cancels |
| `d` / `D` | this setting / every setting back to its default |
| `u` | undo |
| `i` | the problems of the current values; `Enter` goes to the setting |
| `/` | find a setting by name, key or flag (this model's settings whose switch is off too, marked n/a, and the hidden ones); with no name match it searches the help text |
| `H` | show the hidden settings too (diagnostics and details behind a main switch; one that is set, or that a problem names, is listed anyway, marked `(hidden)`); again hides them |
| `a` | show the settings this model does not use (another arch's, or one whose switch is off), dimmed |
| `m` | the model list (Settings tab) |
| `p` | settings files: `server.env`, the per-model files (`models/*.env` and the presets no file of yours replaces; opening one switches to its model) and the profiles; `n` saves the current values as a new profile, `x` deletes one |
| `s` / `S` | save to the open file (the model's own file, and `server.env` then names it) / save as (the model's file, a profile, a new profile) |
| `r` (F5) | launch, after the checks |
| `x` | stop the server (SIGTERM; after 5 s of stopping, `x` offers SIGKILL) |
| `Tab`, `1`-`4` | switch screens (the only keys besides `?` and `q` that act on every tab; every other key acts on the tab whose bottom line shows it) |
| `?` | keys |
| `q` | quit; with unsaved changes it asks first. A running server or ranking run keeps running |

On the Chat tab the input line owns the keys: `Enter` sends, `Esc` stops a running answer (or
clears the line), `↑` `↓` PgUp PgDn / `End` scroll the transcript, `F4` starts a new conversation.

## Files

- `models/presets/<id>.env` (tracked): the settings shipped for one checkpoint (docs/server-env.md, "Per-model
  settings files"). The launcher reads a preset and never writes it; the title shows `(preset)` while the values come
  from one.
- `models/<id>.env` (yours, git-ignored): the same checkpoint's settings once you saved them. The first save creates it
  from the preset's lines; from then on it replaces the preset (delete it to return to the preset). Saving updates the
  keys in place and keeps comments and other lines; a key the file lists stays listed (also at its default value), a
  new key is written only when it differs from the default, and the file always names its checkpoint (`XEN_MODEL`).
  `--model-envs DIR` points the launcher elsewhere (the script always uses the repo's).
- `models/presets/<id>.tp<N>.env` and your `models/<id>.tp<N>.env`: one setup's settings (N = the card count:
  `XEN_Q38_TP` for qwen38, `XEN_TP` for qwen35 / llama / flint), over the model's file (docs/server-env.md, "Per-setup
  settings files"), with the same preset / your file rule. With setups, the model's file keeps the "Model & network"
  settings and the setup key, and the setup's file keeps the rest. Changing Cards loads the new setup's file (asking
  first about unsaved changes), and `s` saves both files. The setup's file gets only what differs from the model's file
  and the defaults. The title shows both names (`models/<id>.env + <id>.tp4.env`).
- `server.env` (repo root): what `scripts/start-server.sh` reads; the launcher keeps only `XEN_MODEL_ENV=<id>` in it
  (the model to start), comments and other lines stay. Settings an older `server.env` holds win over the model's file
  (as in the script) and move into it on the next save.
- `profiles/NAME.env`: named settings files in the same format, holding every setting themselves (`p` to open, `n` to
  create; a model switch there changes `XEN_MODEL` in place). `scripts/start-server.sh` reads one with
  `SERVE_ENV=profiles/NAME.env` (the model's own file still fills in the keys it does not set).
- `build/launch/`: `launch.env` (the values of the last launch, every setting written out, `XEN_MODEL_ENV=` empty),
  `server.log` (its output; the previous launch's is kept as `server.prev.log`), `server.pid`, `preview.env`,
  `bench.log` (the Benchmark tab's run output, tailed in its log panel), `rank.log` / `rank.pid` (a
  make-hot-rank.sh run).
- `~/.local/state/xenithium/experts/<model folder>/` (`$XDG_STATE_HOME/xenithium/experts/` when set; outside the
  checkout, so a new checkout or release keeps it): `hot-rank.xrc` (the ranking, recorded by the server while it
  serves); `--experts DIR` points the launcher elsewhere (the server's `auto` always uses this folder).

`server.env`, `profiles/` and `.cache/` are local files (`.gitignore`).

## Launching

`r` first checks, and shows each check: the server binary is built, the model is a checkpoint
the engine serves, every setting is valid (the max context at most 1,048,576 on `qwen35` / `llama` / `flint` / `qwen38`; past the
checkpoint's `max_position_embeddings` a warning names the YaRN factor the load will pick, which does not block), the **KV context** the
launch will have (the memory plan's pool and what it holds: `KV context ~1,112,000 tokens - 2 x the 524,288 max context, or 16 x 69,440`; a
plan that fails, e.g. a max context whose KV does not fit, shows its reason as a warning, with the largest slots and max
context that fit on these cards), the port is free, no Docker container holds the cards
(skipped for the stub engine), the cards the launch opens and the launch profile they get, and whether unsaved values are being launched (they are launched
as shown; the file is not changed). It refuses while any `blueshift-server` runs.

The cards line reads the cards' PCI ids from sysfs (no driver call, so it works beside a running server) and prints
what the server will print at start for the cards the setup opens (TP1 its card, else the first two or four), under
the `XEN_EMU_CARD` and `XEN_LAUNCH_PROFILE` values:

```
card 0: Arc Pro B70 (BMG-G31, by pci id): 32 Xe cores, 30.3 GiB, 608 GB/s, 2,800 MHz
card 1: Arc Pro B70 (BMG-G31, by pci id): 32 Xe cores, 30.3 GiB, 608 GB/s, 2,800 MHz
profile: b70 derived, from the card: 32 Xe cores, 2,048 thread slots at 128 GRF, GPU timestamps 2,800 MHz, read floor 604 GB/s
```

A set of unlike cards adds the line `the fabric's cards differ: every card runs the launch profile of its smallest`
(a per-card `XEN_EMU_CARD` such as `off,b60` makes one of two B70s);
an emulated or profile card larger than the cards shows the server's refusal instead ("Cards: detection and
emulation" in `docs/server-env.md`).

The launch writes `build/launch/launch.env` and runs `SERVE_ENV=build/launch/launch.env
scripts/start-server.sh` in its own session, output to `build/launch/server.log`. The script's own
checks and defaults apply as for a launch by hand, and the command is the one shown under Command.
Settings the model's arch ignores are launched at their default (`--hot-rank` is left off for
`qwen35`). The server outlives the launcher: quitting prints its pid and URL, and the next
`scripts/launch.sh` finds it again (`build/launch/server.pid`) with its log. A server started by
hand is shown too (state, metrics, stop), without a log.

## When the server ends

The Logs tab says why, in words, in its status line and as a `launcher: the server (pid N) ...` line at the end of
`build/launch/server.log` (red in the log pane, kept in the file), plus a note at the bottom:

- **killed by the kernel's OOM killer** (exit status 137): the host ran out of RAM. A SIGKILL leaves the server no
  chance to write anything, so the launcher looks the pid up in the kernel log (`journalctl -k`, else `dmesg`) and
  names the time and the RSS it had (`... at 00:33:50: the host ran out of RAM (the server held 47.3 GiB of 61 GiB)`).
  The server's own log shows the growth before it: every engine status line ends with
  `host RSS X GiB, Y / Z GiB free`, and when the free RAM falls under 8 % of the host (at least 3 GiB) it writes
  `server: WARNING host RAM low: ...` once (a recovery is logged once, and the next fall below the floor warns again).
- **killed by SIGKILL** from this launcher (Stop, then Kill now) or from another process (no OOM entry for the pid).
- **crashed** (SIGSEGV / SIGABRT / SIGBUS / SIGILL / SIGFPE): the server writes `server: crashed on SIGSEGV ...` and a
  backtrace to its log before it dies.
- **exited with status 1 / 2**: the server's own error (status 2 = refused settings) is the last line of its log.

A server started outside the launcher (adopted from `server.pid`) has no exit status; an OOM kill is still found in the
kernel log by its pid.

## Where the settings come from

The launcher keeps no settings of its own. Every row comes from the engine's settings catalog
(`src/settings/catalog/`, one entry per setting: key, flag, label, group, type, range, default, which models read it,
and the description the help panel draws; its layout - paragraphs split by line breaks, `` `value` `` lines, labelled
lines, bullets - is drawn by `help_lines` in `term`). Which settings a model reads, which it greys and why, and the
problems of a set of values come from the same library the server judges its options with (`settings::check`,
`settings::unused_reason`, the arch profiles in `src/arch/<id>/settings.cpp`), so the launcher and the server cannot
disagree. The command preview is the server's own resolver (`settings::resolve`, `--print-command`). Adding a setting
is one catalog entry; `skills/adding-a-setting/SKILL.md` walks through it. The memory plan is the server's too
(`blueshift-server --plan`, the `xenithium_memory` library); a change that adds or resizes a buffer keeps it true by
`skills/sizing-memory/SKILL.md`.

## Web console

`blueshift-launch --web [ADDR]` serves the same launcher as a browser app instead of the terminal screens: the app of
`dashboard/console` is built into the binary, and the console's API runs
beside it on one address (default `127.0.0.1:8800`; `--root`, `--models` and `--model-envs` as above). The user's
guide (build, start / stop / restart, access from the network, keys, every screen) is docs/console.md; this section
is how it works.

    scripts/build-console.sh                   # finds or downloads Node.js, builds the launcher with the app + the server
    scripts/console.sh start                   # in the background, on config/console.env's address (the first start makes it)
    scripts/console.sh token                   # the sign-in token from config/console.env
    scripts/console.sh stop                    # also restart, status, logs, run (foreground), stop-server

`config/console.env` (made from `config/console.example.env` at the first start, mode 0600, with a random sign-in
token and `XEN_CONSOLE_ADDR=0.0.0.0:8800`; a `console.env` in the project folder from an earlier build is moved there)
holds the address and the variables below. The script exports them, the environment winning, except the two sign-in
lines: it passes the file as `--console-env FILE` and the launcher reads those itself, so a change on the Keys screen
can be written back into the file.

It launches, restarts (draining running replies first), stops and watches the server as the terminal launcher does,
through `scripts/start-server.sh` with the model's settings file, and the two share `build/launch/` (`launch.env`,
`server.log`, `server.pid`): a server either one started is found and controlled by the other. A server it launched
keeps running when the console stops (Ctrl-C). The engine's own endpoints are reached through `/engine/...` (only the
ones the app uses; the console adds the admin token), and one connection to the engine's event stream feeds every
open tab (`/api/events`).

Access. On `127.0.0.1` it needs no sign-in token until one is set on the Keys screen. Listening beyond this machine, it
refuses to start until sign-in is decided. Where it is decided, first match wins: a variable exported in the
environment (the Keys screen shows it and cannot change it), then `--console-env FILE` (read at start; a change on
the Keys screen rewrites the line in place, every other line kept, mode 0600), then, without a file, what the screen
saved in `models/console/console.json`:

| Variable | Meaning |
|---|---|
| `XEN_CONSOLE_TOKEN` | the console sign-in token (16 to 256 printable characters without spaces, 6 or more different ones); the app asks for it once per browser session |
| `XEN_CONSOLE_AUTH=off` | no sign-in, also on the network (a trusted network only); in the file it wins over a token kept there for later |
| `XEN_CONSOLE_HOSTS` | host names, comma separated, the console answers to besides its address and `localhost` (others get 421: DNS rebinding) |
| `XEN_ADMIN_TOKEN` | the engine's admin token. Empty (the usual case): the console makes its own at first start (32 random bytes in `console.json`), passes it to every server it launches and sends it with its own engine calls; the Keys screen shows its state and can regenerate it, never the token. Set: the console uses this one |

A sign-in token set in the app without a file is kept as a salted SHA-256 in `models/console/console.json` (mode 0600).
After 5 wrong tokens from one address each further try waits a second longer (up to 30 s); requests a proxy on this
machine relays (they carry a forwarding header) wait apart from direct ones over loopback. Every request that changes
something must carry the header `X-Xenithium-Console: 1` (the app sends it; another site's form cannot).

Files under `models/console/` (git-ignored with the rest of `models/`): `console.json` (the console's admin token,
access when set without a file, the tariff, and the sections later parts add), `keys.json` (the server's API keys),
`energy/<date>.jsonl` (the energy log), `logs/<date>.log` (the console's own log lines), `versions/<model>/` (the
settings files before each of the last 20 writes, for undo), `bench/runs/<id>/results.json` and
`bench/presets/<name>.json` (benchmarks), `lab/exp-<n>.json` (Lab experiments).

Power and cost. Once a second the console reads each xe card's board energy counter (hwmon `energy<N>_input`, label
`card`) and, where this user may read it, the host's RAPL counter (`/sys/class/powercap/intel-rapl:<N>`, on AMD too);
RAPL is usually readable by root only, and the host is then the tariff's estimate (`host_estimate_w`, with
`host_source: "estimate"` and `host_reason` saying why). Energy is always a counter difference: a counter that reads
lower started again from zero (hwmon) or wrapped at its range (RAPL); a reading more than 30 s after the last is not
counted. Each second's energy of the cards the server runs on (the `cards` of `GET /xenithium/v1/status`, by PCI
address) is split by the engine's loop phases (`loop_s` of its ticks; all idle while no server runs); the other cards'
energy is idle. Finished requests (the engine's `request` events, and `GET /xenithium/v1/requests` for what finished
while the console was not connected) count tokens per client. Intervals of at most five minutes, never across a
quarter hour or a price change, are appended to the energy log with the price of a kWh then: past days keep their
price, the figures survive restarts, and a crash loses only the interval still open. A figure that cannot be read is
`null` with a reason (`boards_reason`, `host_reason`), never a guess. With a daily budget set, electricity projected
past it (from 08:00: the same weekday of the last four weeks scaled to today, else today's average; before 08:00 what
is already spent) raises the `budget_over` alert, and a card counter that stops for a minute raises
`energy_counter_stopped`. The cards' power cap (`power1_cap`) is shown, never written.

API keys. `keys.json` (format `xenithium.keys/1`, mode 0600, written whole and renamed into place) holds each key's
SHA-256 and a hint, never the key; the server reads it through `XEN_API_KEYS_FILE` and picks up a change within a
second. An entry written by hand may give `"key"` (the key itself, 16+ characters) instead of `"sha256"`: the server
hashes it on reading, and the console's next write stores it as `sha256` + hint (`config/keys.example.json`). A key is
the one the app sends or, when the request has none, 32 random bytes the console generates and
returns once. A launch from the web console writes an empty `keys.json` first when there is none, so the server it
starts watches the file and takes the first key without a restart. Once the file exists, a launch from either
launcher (web or terminal) names it in its settings file (`XEN_API_KEYS_FILE=<absolute path>`) unless the model's
settings name a keys file of their own; without the file a terminal launch is as before.

Settings and presets. The catalogue (`GET /api/catalogue`) is the settings library's catalog: each setting's help is
the first paragraph of its description, and its Gives / Takes / Output lines are the description's labelled lines
(Memory: its `Memory:` or `KV context:` line); the values that change output are the listed ones other than the
default of a setting whose catalog entry says a non-default value changes the output bits. A model's settings
(`GET`/`PUT /api/settings/<model>`) are the keys its files set, read and written as the terminal launcher saves them:
`models/<id>.env` (started from the shipped preset when it does not exist) and, for an arch with setups, the shared
settings there and the rest in `models/<id>.tp<N>.env`. Every write is a numbered version; a write from an older
version is refused (`409 stale_version`), and so is a changed value the settings library refuses (`400`, its reason).
Undo restores the files byte for byte (removing a file the write created) and stops at the version a launch used. A
file changed on disk (an editor, the terminal launcher) is a new version the next time it is read; every change is a
`settings` event. Nothing here restarts the server: `GET /api/server` counts the settings the running server
(`GET /xenithium/v1/config`) runs otherwise (`restart_pending`, `pending_changes`). `POST /api/plan` runs the memory
plan through `scripts/start-server.sh` (`SERVE_PLAN`, idle cards while a server runs) for the values and, in parallel,
for up to 16 values of one setting; the plan is the terminal launcher's (`plan_issues`), so a load it refuses is
`loads: false` here too. Presets: the shipped files are the built-in ones (one per shipped setup file, never written,
hidden but not deleted); saved, imported and benchmark presets are `models/user-presets/<model>/<name>.json`
(`xenithium.preset/1`); a run's `results.json` under `models/console/bench/runs/` with `server_config` is listed
until a preset carries that run. A preset never carries the checkpoint path. Apply writes the ticked changes after the
plan accepts them (`422 will_not_load` otherwise).

Benchmarks. A run (`POST /api/bench/runs`) measures the server through the bench library of `blueshift-bench`
(`docs/bench.md`) with its scenarios: decode at one stream, the concurrency sweep over the preset's stream counts,
prefill and decode at each depth; replies run to their fixed length. It holds the server for its whole time: launch,
restart, stop, another run and a Lab experiment answer `409 busy` until it ends. With the current settings it measures
the server as it runs; with a settings preset it stops the server, launches the model with the preset's values, and
afterwards launches it again with its saved settings (or leaves it stopped when it was). Progress is the `bench` event,
each line of the bench library goes to the log (source `bench`), and a cancel stops it after the step it is in (a
pass, a stream count, a depth); a cancelled or failed run keeps nothing. Bench requests carry the admin token as
their key. The run's file is `xenithium.bench/1`: the bench library's results file (so `blueshift-bench report`,
`html` and `compare` read it) with the engine's settings (`server_config`, from `GET /xenithium/v1/config`), the status
endpoint's cards, version and exactness, the drafts accepted per step from `GET /xenithium/v1/stats`, and the summary the app
lists. Export returns that file; import takes it or a plain `results.json` of `blueshift-bench` (which records
`server_config` too when the server answers `GET /xenithium/v1/config`; without it, its settings list is empty). The
report is the bench library's HTML page, with `?against=<id>` its comparison. Presets: `Quick` and `Full` are built
in; saved ones are `xenithium.bench-preset/1` files. The estimate in minutes uses the model's newest run on this
machine, else cautious speeds. `GET /api/bands?model_id=` returns the
step-time band per stream count (10th to 90th percentile of the engine's `step_ms.p50` over `decode_floor_ms`, from
its ticks during the run) of the model's newest run measured here; empty while the engine reports no decode floor.

Lab. An experiment (`POST /api/lab/experiments`) compares two values of one setting the Lab offers (a setting with a
closed list of values the server reads, in the capacity, speculative, prompt or numerics group, that applies to the
model's arch, other than the two that emulate another card, `XEN_EMU_CARD` and `XEN_LAUNCH_PROFILE`; each value is
checked by the settings library first). It holds the server like a benchmark, launches
the model with each value in turn over its saved settings, sends the same 16 short prompts greedily at 128 tokens,
reads step time, tokens per step and acceptance by draft position from the engine's counters, runs decode at depth
(8K, 32K and 128K tokens, those that fit the context), then puts the server back. The verdict says whether the
replies are identical token for token on every prompt; when they are not it says on how many they differ and lists
the first five.

Build. `-DXENITHIUM_CONSOLE=ON` (the default) runs `npm ci` (when `dashboard/console/node_modules` is missing) and
`npm run build` in `dashboard/console` when its sources change, and embeds every file of `dist/` with a SHA-256 ETag.
Without npm (or with `-DXENITHIUM_CONSOLE=OFF`) a one-page placeholder says how to build the app; the API still runs.
`-DXENITHIUM_NPM=/path/to/npm` picks npm, `-DXENITHIUM_CONSOLE_DIST=DIR` embeds an app built elsewhere (the Docker
image builds it in its own Node stage). The app's licences (`dist/THIRD-PARTY-NOTICES.txt`) are served at
`/THIRD-PARTY-NOTICES.txt` and installed as `console-THIRD-PARTY-NOTICES.txt`.

## Code

`tools/launch/`: `term` (terminal: raw mode, alternate screen, diff rendering, key and mouse
decoding; no curses), `settings` (the settings library's catalog as rows, the model scan, the memory plan view), `proc` (dry run,
spawn, process and port checks, Docker, metrics), `chat` (the conversation and the worker that
streams the answer over `/v1/chat/completions`, cancellable), `bench` (the Benchmark tab: the runs
scan, the `results.json` parse, the per-model grouping and the run/stop of `blueshift-bench`), `app`
(the screens), `job` (a background command with a log: the ranking run), `launching` (what the screens and the web
console share: the launch values, the memory plan run, a model's settings, the server's start and pid file),
`log_tail` (the server log's tail and its tones), `main`. The screens draw to
an off-screen canvas, so `tests/test_launch.cpp` drives whole flows by keys without a terminal, and
`blueshift-launch --render 120x36 --keys "/slots<enter>"` prints a frame as text.

`tools/launch/web/`: the web console (library `xenithium_console`). `http_server` (HTTP/1.1, a thread per
connection, keep-alive, streamed answers), `router` (path patterns, the JSON error), `access`, `assets` (the
embedded app; `embed/` is its generator), `events` (the hub behind `/api/events`), `engine_client` / `upstream` /
`engine_relay` / `proxy` (the engine), `server_control` (the server's lifecycle), `logbook`, `activity`, `alerts`,
`store` (`console.json`), `models`, `machine`, `console` (the context every module gets), `modules.cpp` (the one
list of route modules, `routes_*.cpp`), `run` (`--web`). `tests/test_console.cpp` covers them against a stub engine.
Power and cost: `energy_meter` (hwmon and RAPL counters), `energy_account` (the split by loop phase, the intervals),
`energy_log`, `tariff`, `local_day` (the local calendar), `power_report` (figures, projection, the JSON bodies),
`power_alerts`, `power_monitor` (the sampler thread); keys: `keys_file`; `secrets` (0600 files, random bytes).
`tests/test_console_power.cpp` (a fake hwmon / RAPL tree) and `tests/test_console_keys.cpp` cover them.

<!-- Changed by khr0za. -->
