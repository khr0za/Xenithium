# The API of the local model server

One server on port 8000 of the GPU computer gives an OpenAI-compatible API and the calls that manage the models. This file is the contract for the chat site.
The mock (below) runs the same manager code with stand-in model servers, so both give the same answers.

- Every call except `GET /health` needs `Authorization: Bearer <key>`. The key stays on the site's server side. A browser must never see it.
- The server listens on loopback, the LAN and the tailnet only.
- Bodies are JSON. A value that the server does not know is `null`. Times are Unix milliseconds (`_ms`), durations are seconds (`_s`).
- Ignore fields that you do not know. New fields can come.

## Run the mock

```
python3 tools/slot_manager/mock_manager.py            # http://127.0.0.1:8000, key "mock"
python3 tools/slot_manager/mock_manager.py --port 8100 --load-s 20 --idle-minutes 1 --foreign 3
```

It needs Python 3 only: no GPU, no model files. `--load-s` is the time of each load, `--tok-s` the speed of each answer.
`--foreign 3` shows slot 3 as used by another program. `--all-models` also offers the 8-card model, which is not installed yet.
`--kv-tokens 20000` makes the cache memory small: then a few chats at the same time make a queue. The model list is the real `models.json`.
Holds work in the mock as in the real server. `--script 3` shows slot 3 as held by a script, `--held-program 1` lets a program stay on card 1 after a hold, and `--hold-minutes 1` makes the longest hold short.
In the mock, the text of the answer, the watts and the VRAM are not real. `example_state.json` has one state with every kind of card.

## Words

- **Slot:** two cards. Slot 0 = cards 0 and 1, slot 1 = cards 2 and 3, slot 2 = cards 4 and 5, slot 3 = cards 6 and 7.
- **Model:** for example `qwen4-35b`. **Variant:** its weight format and KV cache format, for example `fp8-int8`.
- **Id:** `<model>:<variant>`, for example `qwen4-35b:fp8-int8`. Use an id as `model` in each call.
- A model name without a variant, or an alias, also works. In a chat it means the variant that is loaded, else the default variant. In a load it means the default variant.

## GET /v1/models

One entry for each variant. The site can group them by `root`.

```json
{"object": "list", "data": [{
  "id": "qwen4-35b:fp8-bf16", "object": "model", "created": 0, "owned_by": "local",
  "root": "qwen4-35b", "name": "Qwen4-35B-A3B", "variant": "fp8-bf16", "default": true, "aliases": ["qwen4"],
  "weight_quant": "FP8", "kv_format": "bf16",
  "context": 479232, "context_max": 479232, "context_note": null, "max_model_len": 479232, "drafter": true,
  "cards_needed": 2, "slots_needed": 1, "images": false, "coordinates": "rel1000", "tools": true, "abliterated": false, "saved_chats": true, "kv_store": true,
  "kld": {"value": 0.0185, "unit": "nats per token", "note": "code 0.004, prose 0.039"},
  "speed": {"unit": "tokens/s", "streams": {"1": 261, "4": 529, "8": 608, "16": 690}, "normal_chat": 235, "prompt": 8850, "note": null},
  "long_chats": {"tokens_each": 400000, "count": 2, "note": null}, "kv_limit_tokens": 819200,
  "available": true, "unavailable_reason": null, "loads_on_request": true,
  "state": "loading", "load_state": "loading",
  "progress": {"stage": "loading", "percent": 42, "elapsed_s": 11, "left_s": 16, "detail": null},
  "slots": [0], "running": 0, "waiting": 1, "last_error": null
}]}
```

**Facts for a program that chooses a model**, all in this list:

| fact | field |
|---|---|
| takes images | `images` |
| takes tools (`tools` in a chat request) | `tools`. `false` also means "not tested" |
| abliterated: its refusals are removed | `abliterated`. True for Muse: its folder is `Muse-Glimmer-1.5-30B-Uncensored`, and its model card has the tag `abliterated` |
| keeps chats after an unload | `saved_chats` (`kv_store` is the same value with its old name). `keep_days` of `GET /manager/sessions` says how long |
| context in tokens | `context_max`, and `context` of the loaded copy |
| formats | `weight_quant`, `kv_format` |
| tokens per second with one stream | `speed.streams["1"]`, and `speed.normal_chat` for an everyday question |
| can answer now | `load_state` |

- `load_state` says what a new agent request gets: `loaded`, `loading`, `free_to_load` (it can load at once: a slot is free, or a model that no person uses makes room), `waits` (no cards at the moment), `unavailable`.
  A chat of a person can get cards more often than this field says (see "Chats and agents").
- **Images are off for all models now.** The engine loads the image encoder only with `XEN_VISION=1`, and the default is 0. The encoder takes about 1.1 GiB of each card: from the KV memory of Qwen3.8, and from the experts of Qwen4 on the cards.
  To turn them on: set `"XEN_VISION": "1"` in `env` and `"images": true` for a variant in `models.json`, then measure its speed, its KLD and its KV limit again, because each of them can change. Qwen3.8 has an encoder in this engine. For Muse, the engine does not load the encoder of the model, so it needs an engine change. For Qwen4, nobody tested it here.
- `coordinates`: how the model names a point in a picture. `rel1000`: x and y go from 0 to 1000, relative to the picture. `pixels`: pixels. `null` or missing: not measured, so take it as pixels. The service does not start if a model has `images: true` and no `coordinates`.
- `state`: `unloaded`, `loading`, `ready` (loaded), `stopping`. With two copies, the best state wins.
- `progress` is `null` except in `loading`. `stage`: `waiting_for_cards` (a load with `wait_for_cards` waits for another program; `detail` has the cause), `waiting` (running requests must end first), `unloading` (another model leaves the cards), `loading`.
  `percent` and `left_s` come from the time that the last load of this variant took, so they are estimates. `percent` stays at 99 or less until the model is ready. In `waiting` and `unloading`, `left_s` is `null` and `detail` says what the load waits for.
- `context` and `drafter` are the values of the loaded copy, else the defaults. `context_note` is `null`, or a warning to show beside the context option.
- `long_chats`: how many chats of `tokens_each` tokens one copy runs at the same time at full speed. The owner chooses the KV format by this number. `tokens_each` differs between models, so show it too. More chats wait in the queue.
- `speed.streams`: tokens per second of all streams together in the speed test (1, 4, 8 and 16 streams, temperature 0, mostly code and technical tasks). `speed.prompt`: how fast it reads a prompt.
  `speed.normal_chat`: about the speed that one user sees with everyday questions and the default settings. It is lower, because the drafter guesses less of such a text. `null` or missing: not measured.
- `kv_limit_tokens`: the cache memory of one copy at full speed.
- `max_streams`: how many requests one copy runs at the same time. More wait in the queue. It is `max_streams` of the entry in `models.json`, and the pool of its KV memory is `kv_pool_tokens` there.
- `kld`, `speed`, `long_chats` and `kv_limit_tokens` are `null` if nobody measured this variant.
- `loads_on_request`: a chat request loads this model by itself. The 8-card model is `false`: it loads only with `POST /manager/load`.
- `last_error`: `{"at_ms", "message"}` of the last failed load, until the next load.

## GET /manager/state

```json
{"slots": [{
   "slot": 0, "cards": [0, 1], "socket": 0, "state": "ready",
   "model": "qwen4-35b:fp8-bf16", "claimed_by": null, "note": null,
   "running": 2, "agents": 1, "idle_s": 0, "unload_in_s": null,
   "tokens_per_s": {"answer": 310.5, "prompt": 0.0},
   "kv": {"used_tokens": 61000, "pool_tokens": 819200, "limit_tokens": 819200, "planned_tokens": 77000}}],
 "cards": [{
   "card": 0, "cpu": 0, "slot": 0, "pci": "0000:03:00.0", "state": "working", "activity": "working", "model": "qwen4-35b:fp8-bf16",
   "used_by": {"kind": "model", "name": "qwen4-35b:fp8-bf16", "purpose": null, "who": null, "hold_id": null, "pids": [8123]}, "ends_at_ms": null,
   "vram_used_gib": 27.9, "vram_total_gib": 32, "vram_at_ms": 1798054800000,
   "watts": 118.0, "watts_at_ms": 1798054800000, "watts_note": null, "temp_c": 61, "vram_temp_c": 72, "temp_at_ms": 1798054800000,
   "asleep": false, "warning": null}],
 "queue": [{"kind": "chat", "model": "qwen4-35b:fp8-bf16", "session_id": "chat-81", "priority": "chat", "place": 1, "of": 2, "waited_s": 4}],
 "active": [{"kind": "chat", "model": "qwen4-35b:fp8-bf16", "slot": 0, "session_id": "chat-80", "priority": "chat", "running_s": 12}],
 "holds": ["(the entries of GET /manager/holds)"],
 "models": ["(the entries of GET /v1/models)"],
 "idle_minutes": 15,
 "kv_store": {"used_gib": 41.3, "limit_gib": 200, "keep_days": 14, "chats": 37, "oldest_used_at": 1798026000000}}
```

- Slot `state`: `free`, `loading`, `ready`, `draining` (it finishes its requests, then it unloads), `stopping`, `reserved` (kept free, `note` says why), `external` (another program holds the cards, `note` says which).
- `kv`: `used_tokens` and `pool_tokens` come from the engine. `planned_tokens` is what the running requests can need, prompt and answer. A new request waits if it brings `planned_tokens` above `limit_tokens`.
- `claimed_by`: a load waits for this slot.
- `running` counts all requests on the slot, and `agents` is the part of agents.
- `kv_store`: the store on disk, or `null`. `oldest_used_at` is the last use of the oldest chat, in ms. If the store is nearly full and this time is less than `keep_days` ago, chats go before their time ends.
- `unload_in_s`: seconds until the automatic unload. It is `null` while a request runs. Each request sets it back to `idle_minutes`.
- `warning` of a card is `null`, or a text to show to the user. Before each load, the manager sets the power limit of the cards to `card_watt_limit` of `models.json`. The text says if that failed. The model works in that case too.
- `state` of a card, one word for the picture:
  - with a model: `loading`, `working` (a request runs), `quiet`, `asleep`
  - `held`: a hold has it. `still_in_use`: the hold is over, but its program still has the card
  - `held_by_script`: a program has the old lock file of this slot. `in_use_without_hold`: a program has memory on the card, but no hold and no lock
  - `reserved`: kept for somebody, see `note` of the slot. `free`: nobody has it (see `asleep`)
  - A card in a reserved slot stays `reserved` when a program works on it. `used_by` and `activity` then show the program.
- `activity` of a card, also for cards of holds and other programs: `working`, `quiet`, `asleep`, or `null` (not known). It comes from the interrupt count of the card, and that wakes nothing.
- `used_by`: who has the card, or `null`. `kind`: `model`, `hold`, `script`, `program`, `reserved`. `ends_at_ms`: the end of the hold.
- **Each measured value has its time** (`vram_at_ms`, `watts_at_ms`, `temp_at_ms`). The service reads a card only while it works, and one time after that. For a quiet card, the values are the last ones: show them with their time, or do not show them.
- `active`: the requests that run now, without text. `queue`: the chats and loads that wait. The holds that wait are in `holds`, with `state: "queued"`, `place` and `of`.
- `watts` is measured only while a request runs on the slot, and one time after its end, because a read can keep a quiet card awake. After that it stays at the last value, and `watts_at_ms` is the time of that value. So do not show an old value as the present one. It is `null` for a card with no model, or before the first longer request.
- `asleep`: `true` if the card is in its low power state, `false` while it works or loads, `null` if nobody can say it. Then show "quiet". It comes from `runtime_status` of the kernel, and from the file of the idle power service (`low_power_state` in `models.json`). That service keeps the cards "active" for the kernel, because these cards use less power so.
- Poll this call every 2 seconds or slower. It does not wake a card.

## POST /manager/load

```json
{"model": "qwen4-35b", "kv_format": "int8", "context": 131072, "drafter": true,
 "slot": "auto", "slots": 1, "confirm": false, "dry_run": false, "wait": false, "wait_for_cards": false}
```

Only `model` is necessary.

| field | meaning |
|---|---|
| `model` | an id, or a model name together with `weight_quant` and `kv_format` |
| `context`, `drafter` | for this load. The defaults are in `GET /manager/options` |
| `slot` | 0 to 3, or `"auto"` (default) |
| `slots` | how many slots the model gets: 1, 2 or 4. Each slot holds one copy. Two slots are on one socket. The 8-card model always takes 4 |
| `confirm` | `true`: unload the models in `must_unload` |
| `dry_run` | `true`: only say what the load would do |
| `wait` | `true` (default): answer when the model is ready. `false`: answer 202 at once, and show the progress in the state |
| `wait_for_cards` | `false` (default): error at once if another program has the cards. `true`: then answer 202 with `"result": "waiting"` at once, also with `wait: true`, and load when cards are free |

Answers:

- **200**, or **202** with `wait: false`: `{"result": "ready" | "loading", "id", "slots", "must_unload"}`. `result` is `dry_run` for a dry run.
- **409 `confirm_needed`**: nothing changed. The body has the models that must unload first:

```json
{"error": {"type": "confirm_needed", "message": "..."},
 "slots": [0], "must_unload": [{"id": "muse-1.5:w8-bf16", "slots": [0], "running": 1, "waiting": 0}]}
```

  Show the list, and send the same call again with `confirm: true`. The load then waits until the running requests of these models end. It never stops a request.
  A loaded copy with another `context` or `drafter` must also reload, so it is in the list too.
- **503 `slots_busy`**: no slot can become free, because another program, a reservation or another load holds the cards. The message says which.

**A load that waits for cards** (`wait_for_cards: true`):

- The answer is 202 `{"result": "waiting", "id", "slots": [], "must_unload": []}`. If cards are free, the call works as without the field.
- The model then has `state` `loading` and `progress` `{"stage": "waiting_for_cards", "percent": 0, "elapsed_s": 35, "left_s": null, "detail": "<the cause>"}`. If another copy of the model is loaded, `state` stays `ready` and `progress` still shows the wait.
- `queue` in `/manager/state` has an entry with `"kind": "load"`. A chat has `"kind": "chat"`.
- When cards are free, `stage` changes to `loading`, and later `state` to `ready`.
- A second call for the same variant joins the load that waits. Its options replace the first ones.
- After 20 minutes the load ends: `state` `unloaded`, and the cause in `last_error`.
- 409 `confirm_needed` still comes at once if the load can start after an unload.
- A restart of the service ends a load that waits.

**POST /manager/cancel** `{"model": "<id or name>"}` cancels it: 200 `{"result": "cancelled", "ids": ["<id>"]}`. `result` is `not_waiting` if no load of this model waits, for example because it started a moment before. Then use `/manager/unload`. An unload of the model without `slot` cancels the wait too.

Two loads cannot claim the same slot. A chat request for a model that is not loaded can also load it:

1. It takes a free slot.
2. No slot is free, for example because other programs hold the other slots: the model that is idle for the longest time makes room. "Idle" means that no request runs or waits for it. Its chats stay in the KV store.
   The slot stays with this server between the two models. The new model shows `loading`, `claimed_by` of the slot has its id, and `api_waits.sh` gives 1, so no test must stop.
3. No slot is free and no model is idle: the chat waits, and `api_waits.sh` gives 0. A test then stops and gives its cards.

A second copy of a loaded model takes only a free slot. `POST /manager/load` never unloads a model without `confirm: true`, and it obeys `slot`.

## POST /manager/unload

`{"model": "<id or name>", "slot": 2, "confirm": false, "wait": true}`. Give `model`, `slot`, or both. A name without a variant means all its variants.
Answer 200, or 202 with `wait: false`: `{"result": "unloaded" | "unloading" | "not_loaded", "slots"}`.
While requests run it answers **409 `confirm_needed`**, and `must_unload` lists them. With `confirm: true` it waits for their end, then it unloads. New requests do not go to this copy.

## GET /manager/options

All options that a request or a load can set. `?model=<id>` gives only the options of that model, with its defaults.

```json
{"options": [
  {"key": "temperature", "label": "Temperature", "scope": "request", "type": "number", "min": 0, "max": 2, "step": 0.05,
   "default": 1.0, "choices": null, "help": "Higher values give more varied answers. 0 always takes the most probable token."},
  {"key": "kv_format", "label": "KV cache format", "scope": "load", "type": "choice", "default": "bf16",
   "choices": ["bf16", "int8", "int8-v4"], "help": "..."}]}
```

- `scope`: `request` goes at the top level of a chat request, `load` in `POST /manager/load`.
- `type`: `number`, `integer`, `boolean`, `choice`, `text`, `text_list`. A key that you do not send takes its default.
- `default: null` means that the server sets nothing, for example no seed.
- Without `?model=`, an option can have `defaults`, one value for each model name, and `models`, the only model names that take it.

## Holds: cards for other work

A program that needs cards for something else than a model of this server (images, rendering, training, tests) asks for a **hold**. The service has one list for models and holds, so nobody gets the same card two times. `HOLDS.md` is the page for a new user, and `hold.py` is the command.

```
POST /manager/holds
{"cards": [0, 1],              // or "count": 2
 "same_cpu": false,            // with "count": all cards at one CPU
 "who": "core4/cbf469be", "purpose": "render of the city", "minutes": 60,
 "yield_to_chats": false,
 "secret": "(optional: 16 to 128 characters of your own)"}
```

The answer is 200 (`active`) or 202 (`queued`):

```json
{"id": "h-7f3a91", "secret": "...", "state": "active", "place": null, "of": null, "detail": null,
 "cards": [0, 1], "count": 2, "same_cpu": false, "who": "core4/cbf469be", "purpose": "render of the city", "yield_to_chats": false,
 "asked_at_ms": 1798062695953, "began_at_ms": 1798062695953, "ends_at_ms": 1798066295953, "left_s": 3600, "renewals": 0,
 "handoff": null, "in_use_by": [], "ended_at_ms": null, "why": null,
 "pci": ["0000:03:00.0", "0000:07:00.0"], "nodes": ["/dev/dri/renderD130", "/dev/dri/renderD131"],
 "env": {"ZE_AFFINITY_MASK": "0,1"},
 "sandbox": ["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/dev/dri", "--dev-bind", "/dev/dri/renderD130", "/dev/dri/renderD130", "..."],
 "sandbox_env": {"ZE_AFFINITY_MASK": "0,1"}}
```

- `secret` comes only in the answer to this call. Renew and release need it. If you send your own and the answer is lost, send the same call again: you get the same hold.
- `state`: `queued`, `active`, `still_in_use` (the hold is over, but a program still has a card open: `in_use_by`), `ended` (`why`: `released`, `expired`, `chat`, `taken_back`, `cancelled`, `not_asked_for`). An ended hold stays in the list for one hour.
- Use `sandbox` before your command, with `sandbox_env`: the program then sees only its cards. `env` alone also selects them, but a program still opens all cards for a moment at its start, and that wakes them. Do not take `slotN.lock` or `gpu.lock` yourself: the service has them for you.
- `detail` says what a queued hold waits for. `ready_at_ms` is the latest time when the cards become free, or `null` if nobody can say it (a script or a chat has them).

| Call | |
|---|---|
| `GET /manager/holds` | `{"holds": [...], "rules": {...}}`, without secrets. `rules.on`: false if the server gives no holds now (an ask gets 404 `holds_off`). `rules.take_back`: false if the button cannot work |
| `GET /manager/holds/<id>` | one hold. With the header `X-Hold-Secret`, it also says that a queued asker is still there |
| `POST /manager/holds/<id>/renew` | `{"secret": "...", "minutes": 60}`: the hold ends that many minutes from now, 60 at most |
| `POST /manager/holds/<id>/release` | `{"secret": "..."}`: at any time, also in the queue |
| `POST /manager/holds/<id>/take_back` | the owner's button on the site. It needs the header `X-Owner-Key`, the second key that only the site has, and not the secret of the hold. The holder gets 60 seconds, and no other hold gets these cards for 15 minutes. 403 `wrong_owner_key`, or 403 `take_back_off` if the server has no such key |

**Rules**
1. A hold has 60 minutes at most. Renew it before its end. A holder that does not renew loses it.
2. If somebody else asks for the same cards, each answer about your hold has `handoff`: `{"release_by_ms": ..., "why": "asked_for" | "chat" | "taken_back", "asked_by": [{"kind": "hold" | "load", "who": ..., "purpose": ...}]}`. From then on, a renewal gets 409 `handoff`. Release the cards as soon as you can, and at the latest at `release_by_ms`.
3. The queue is in the order of the requests. Cards that become free for the first one do not go to a later one. A `POST /manager/load` with `"wait_for_cards": true` for cards of a hold is also such a request.
4. A loaded model gives up its cards for a hold if no request runs and no chat of a person used it in the last 15 minutes. A model that only agents use takes no new agent request when a hold needs just its cards.
5. One pair of cards always stays possible for chats. A hold that takes the last pair needs `"yield_to_chats": true`, else 400 `needs_yield`. When a chat then waits for cards, `handoff` comes with `why: "chat"`, and the holder has 60 seconds.
   If other holds have the other pairs, a request without `yield_to_chats` is a request for one of these pairs, also when it names the free cards: the holder whose hold ends first gets the `handoff`. Its pair is then the one for chats.
6. The service never stops the program of a holder. After the end of a hold, its cards become free when no program of the hold has them open.
7. Cards in `reserved` slots get no hold: 409 `reserved`.
   A script with the old lock file, and a program without a hold, keep their cards until they end. A hold for these cards waits.
8. A queued asker must ask for its hold (`GET` with the secret) at least every 10 minutes. Else the request leaves the queue (`not_asked_for`).
9. The holds survive a restart of the service, with their locks.

## Chats and agents

A chat request has a class: `"priority": "chat"` (the default, a person) or `"priority": "agent"` (a program), in the body or in the header `X-Priority`. If one of the two says `agent`, it is an agent. A program must send `agent`, also with `POST /manager/load` and `/manager/unload`. Chats go first:

1. An agent request loads its model on a free slot, or in place of a model that no person used in the last 15 minutes. A chat and a `POST /manager/load` count as a person.
2. An agent request that waits never makes `api_waits.sh` give 0, so no test stops for it. Agents also start no second copy of a model.
3. In each queue, chats are before agents. Agents get at most three quarters of the streams of one copy (12 of 16, or 6 of 8), and at most 75% of its KV memory. One agent request alone can use more.
4. If a chat needs cards, and a slot has only requests of agents: no new agent request starts there, and the running ones get 60 seconds. Then they end with the error below, and the model of the chat loads.
   The same 60 seconds count for agents when a person unloads or replaces a model.
5. An agent request that waits longer than 10 minutes ends with the same error.
6. A load or unload call of an agent cannot unload a model that a person uses or used in the last 15 minutes: it gets the same error, also with `confirm: true`. Its `wait_for_cards` stops no test.

The error is **503 `try_again`**, with the header `Retry-After`: `{"error": {"message": "...", "type": "try_again", "code": 503, "retry_after": 60}}`. In a stream that already started, it is the last event: `data: {"error": {...}}`, and no `[DONE]` follows.
Send the same request again after that many seconds.

For the client of an agent:
- An agent request can wait up to 10 minutes for cards, and then a load of the model can follow. Without `"stream": true`, nothing comes before the answer or the 503, so the client needs a timeout of 15 minutes or more. With a stream, a comment comes each second of the wait, so a timeout between two parts can be short.
- A stream gets its status 200 after about one second of waiting. Every later error comes as the last event of the stream, also `try_again`: when the 10 minutes are over, or when a chat takes the cards during the answer. So read the last event, not only the HTTP status.
- A stream that ends without `[DONE]` is never a complete answer.

The numbers are in `agents` in `models.json`: `chat_minutes`, `stream_share`, `kv_share`, `end_s`, `wait_minutes`. An entry can have its own number: `agent_streams`.

When the KV store is full, the chats of agents go first. The engine does this, and it needs the release after `fb30b631`. Until then, the oldest chat goes first.

## POST /v1/chat/completions

**Images:** OpenAI's form, `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` as a part of `content`. A model with `images: false` answers 400 `images_not_supported`.
The engine takes a body of at most 64 MiB for a model with images, and 16 MiB for a model without them. So about 40 images of 1 MB fit into one request.

OpenAI's call, streamed or not. `/v1/completions` works too. Send `"stream": true` and `"stream_options": {"include_usage": true}`.
The keys from `/manager/options` are extra fields. One is not OpenAI's: `"thinking": true | false` turns the model's thinking on or off.

**Session:** send `"session_id"`, your own key for the conversation: 1 to 128 of the characters `A-Z a-z 0-9 . _ : @ -`. The header `X-Session-Id` does the same.
Send the whole conversation in `messages` each time, as OpenAI's API wants. The server sends the session to the slot that has its KV cache, so only the new text is computed.
If that slot is full or gone, another slot takes the session.

**Response headers:** `X-Slot` is the slot that answers. `X-Model` is the exact id. `X-Request-Id` is also in the log.
If the request waited (see below), the headers were sent before a slot was known. Read `/manager/sessions/<id>` then.

**Stream:** OpenAI's chunks, `data: [DONE]` at the end. The site reads:

- `choices[0].delta.content` and `choices[0].delta.reasoning`
- `usage.prompt_tokens`, `usage.completion_tokens`, `usage.prompt_tokens_details.cached_tokens`.
  With the KV store, `prompt_tokens_details.cache_source` says where they came from: `cards`, `ram`, `disk` or `none`
- `timings`: `ttft_ms`, `cache_n` (cached tokens), `prompt_n` (computed tokens), `prompt_per_second`, `predicted_n`, `predicted_per_second`. It is in the last chunk before `[DONE]`: the usage chunk if you asked for usage.

**An answer without text:** the thinking counts as answer tokens. If `max_tokens` ends the thinking, `finish_reason` is `length`, only `reasoning` has text, and `content` is empty or missing. Show this case to the user.
Without `max_tokens`, a chat can use the rest of the context, so send the field only if the user sets it.

**While the request waits** for longer than about one second, the stream starts with SSE comments, one each second and each time that something changes. OpenAI's clients ignore them.

```
: status {"state": "loading", "model": "qwen4-35b:fp8-bf16", "stage": "waiting", "percent": 0, "left_s": null, "detail": "no slot is free for ... slot 0: external (a test holds slot0.lock: PID ...)"}

: status {"state": "loading", "model": "qwen4-35b:fp8-bf16", "stage": "loading", "percent": 42, "left_s": 16, "detail": null}

: status {"state": "queued", "model": "qwen4-35b:fp8-bf16", "place": 2, "of": 3}

```

If another program uses the cards, the chat request waits (`stage` `waiting`, the cause in `detail`) and starts when a slot is free. After 20 minutes it gets the error `slots_busy` or `gpus_locked`. `POST /manager/load` gets that error at once.
`place` 1 is next. Then the HTTP status 200 is already sent, so a later error comes as `data: {"error": {"type", "message"}}` and the stream ends without `[DONE]`.
While the engine reads a long prompt, a comment `: keep-alive` comes every 5 seconds. The first token of a very long prompt can take minutes, so use a stream and no short time limit. A request that is not streamed only waits. Its place is in `queue` in `/manager/state`.

A request waits when no copy has cache memory for it. If a slot is free, the manager first starts one more copy of the model there.
The queue is fair between sessions: a session with many requests cannot hold back a session with one. If the client closes the connection, its request leaves the queue or stops.

## Sessions

`GET /manager/sessions` gives the last used first. `GET /manager/sessions/<id>` gives one (404 `not_found`).

```json
{"keep_days": 14, "sessions": [{
  "id": "chat-81", "model": "qwen4-35b:fp8-bf16", "slot": 0, "cache": "ready",
  "tokens": 18230, "last_cached_tokens": 17900, "turns": 6, "last_used_at_ms": 1798020000000, "expires_at_ms": 1799229600000,
  "engine": {}}]}
```

- `cache`: `ready` (a loaded model has it), `stored` (on disk or in RAM, but the model must load first), `none`, or `unknown` (the engine build does not say).
- A session belongs to one variant. The same `session_id` with another variant starts a new cache, and the entry then shows the last variant.
- `engine` is what the engine itself says about the session, unchanged.
- The server keeps no chat text. The site keeps the conversation.

`DELETE /manager/sessions/<id>` answers `{"deleted": true, "engine": "deleted" | "pending" | "unsupported"}`. `pending`: the model is not loaded, and its cache goes away when the model loads next, or after `keep_days`.

## Errors

`{"error": {"type", "message"}}`. The message is for people. Use `type` in code. Errors of the engine itself have its own types, for example `BadRequestError`.

| status | type | meaning |
|---|---|---|
| 400 | `invalid_request_error` | a bad field or body |
| 400 | `unknown_model` | no such model |
| 400 | `images_not_supported` | this model takes only text |
| 401 | `authentication_error` | no key, or a wrong key |
| 404 | `not_found` | no such call or session |
| 409 | `confirm_needed` | see `must_unload` |
| 409 | `model_changed` | the name means other weights now than at the start of this chat. See "Names that move" |
| 400 | `needs_yield` | a hold for the last pair of cards needs `yield_to_chats: true` |
| 403 | `wrong_secret` | the secret of a hold is wrong or missing |
| 409 | `handoff` | no renewal: somebody else asks for these cards. `hold` has the details |
| 409 | `hold_not_active` | no renewal: the hold is over, or still in the queue |
| 409 | `reserved` | these cards are kept for somebody |
| 409 | `model_not_loaded` | the 8-card model loads only with `POST /manager/load` |
| 429 | `queue_full` | too many requests wait for this model |
| 502 | `load_failed` | the model did not start |
| 502 | `no_answer` | the model server does not answer |
| 503 | `slots_busy` | no cards are free for this model |
| 503 | `gpus_locked` | a benchmark holds the cards |
| 503 | `model_not_available` | the model is not installed yet |
| 503 | `stopping` | the server stops |
| 503 | `try_again` | only for agents: no room, or a chat needed the cards. See `retry_after` |
| 504 | `timeout` | a load or an answer took too long |

## Other calls

- `GET /health`: `{"status": "ok"}`, no key.
- **Tests on the same computer and this server** keep out of each other's way with lock files in the folder that holds `serve/`:
  - A test on some cards takes the lock of each slot that it touches, for example `flock --no-fork slot0.lock <command>`. Slot 2 is `slot2.lock`, and also `gpu4.lock`. The other slots stay in service.
  - A test on all cards takes `gpu.lock`. Then no model can load anywhere.
  - A loaded model holds the lock of its slot, and shares `gpu.lock`. So a test waits until the model unloads.
  - The state shows such a slot as `external`, and `note` says which program has it. A program that takes no lock is also seen, when it holds more than 1 GiB on a card.
  - Other programs use slots 2 and 3 too (`shared_slots` in `models.json`). There, 64 MiB of another program is enough to close the slot, and an automatic load takes slots 0 and 1 first.
- `POST /manager/reserve {"slots": [2, 3], "note": "training"}` keeps slots free of models. `POST /manager/release {"slots": [2, 3]}` ends that.
- `GET /manager/status` is the same as `/manager/state`.

## Names that move

A name in `models.json` can get a new meaning, for example when the original version of a model comes beside its abliterated version. A saved chat then does not go on with other weights without a sign:

- The manager remembers for each `session_id` which name the client sent and which weights it got. If the same name now gives other weights, the answer is 409 `model_changed` with `was` (the name that gives the old weights now) and `now`. Send `model: <was>` to go on as before, or `"accept_model_change": true` in the body to go on with the new model. A client that sends another name itself gets no error.
- A name in `moved_names` of `models.json` (`{"<name>": "<the name that has its old weights now>"}`) also works for chats of an older version of the service. Each answer to such a name has the header `X-Model-Moved` with one line of text, also without a session.
- The KV store never gives the cache of one model to another one: its folder name comes from the names, sizes and times of the weight files. The service does not start if two models with `kv_store` have files that are equal in all three.

## Logs

The manager writes one line for each event to the journal of its service: `journalctl -u asrock-llm`. No line has the text of a chat, the API key or the name of a session.

- **Loads and unloads:** `loading <model> on slots ...`, `ready <model> ... after N s`, `stopping <model> on slots ...: <reason>`, `stopped`, `load of <model> waits for cards`, `load of <model>: <why it failed>`.
- **Reasons of `stopping`:** `exchange for <new model>, slots: <state of each slot>`, `unload call`, `no request for 15 minutes`, `reservation`, `it exited`, `failed load`, `the service stops`.
- **Holds:** `hold <step> id=... cards=... count=... who=...`. The steps: `asked`, `began`, `renewed`, `renewal refused`, `asked for by somebody else`, `must be released`, `can stay, no chat waits`, `over, still in use`, `ended` (with `why` and `held_s`). The purpose and the secret are not in the log.
- **Power limit:** `card N: the power limit was 175 W, set to 150 W`.
- **Requests:** `request` and then `key=value` fields. A field without a value is not in the line.

| field | meaning |
|---|---|
| `id` | the `X-Request-Id` of the client, else a new one |
| `model` | the variant. In a refused request, the name that the client sent, with only the characters `A-Z a-z 0-9 . _ : @ / -` and at most 80 of them |
| `priority` | `chat` or `agent` |
| `session` | the first 12 hex characters of the SHA-256 of `session_id` |
| `slot`, `streams` | the slot, and the requests that run on this copy at the start, with this one |
| `status` | the HTTP status. A stream that failed after its start has the status of the error, or 200 if the engine stopped it |
| `wait_ms` | from the arrival to the slot: the queue, the load and the wait for cards together |
| `prompt`, `cached`, `cache_source`, `answer` | tokens of the prompt, those from the cache and from where, and tokens of the answer |
| `store_miss=1` | the session had 2,048 tokens or more in the store, and nothing came from the cache |
| `ttft_ms`, `prompt_tok_s`, `answer_tok_s` | the engine's own times. The first does not include `wait_ms` |
| `end` | `ok`, `client_left`, `cut` (the engine ended without a last chunk), `engine_error` (the engine stopped the stream), or the `type` of the manager's error |
| `err` | the `type` of an error of the engine. Its message can quote the chat, so it is not in the log |
| `total_ms` | from the arrival to the end |

**Engine logs:** `logs/replica_N.log` in the folder of the service is the log of the present or last copy on slot N. At the next load it gets the name `replica_N.<UTC time of its end>.log`, or `.failed.log` if the load failed.
The last 10 files of each slot stay. The engine can write the last 600 characters of an answer to its log if it does not understand a tool call (`TOOL_PARSE_MISS`, `TOOL_PARSE_RECOVERED`). The manager removes that part when it renames the file.

## What the manager asks from the engine

The manager passes `session_id` in the request body to the engine, unchanged, and uses two calls. An engine that answers 404 to them still works: `cache` is then `unknown`.

- `GET /xenithium/v1/sessions`: `{"sessions": [{"id", "tokens", "bytes", "level", "last_used_at_ms", "expires_at_ms", ...}]}`, all sessions of this model that the engine can continue, from any slot.
- `DELETE /xenithium/v1/sessions/<id>`: 200, or 404 if it has no such session. The manager sends it to each loaded copy.
- `session_class` in the request body, `chat` or `agent`, for the KV store. An engine that does not know it ignores it.
- `GET /xenithium/v1/status`: `kv.full_speed_tokens`, the limit for the queue. Without it, the manager uses `kv_limit_tokens` of `models.json`.

The store itself is `docs/kv-store.md` in the engine's branch. The manager turns it on with `kv_store_dir` in `models.json` (the folder) and `kv_store_disk_gib` (its limit; then the chat that was used least recently goes first), for each variant with `"kv_store": true`. The model list shows `kv_store`. It is on for all variants of Qwen4, Muse and Qwen3.8.
