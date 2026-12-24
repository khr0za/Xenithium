# Server endpoints for operators and the console

Beside the OpenAI-compatible API, `blueshift-server` answers a few endpoints under `/xenithium/v1/` that report what
it is doing: its state, settings, counters, a live event stream, the last finished requests, the chats whose cache it
holds, and a drain before a restart. The web console reads them; `curl` and scripts can too. Nothing here changes a
response of the OpenAI API.

Common rules:

- Bodies are JSON with a `schema` field (`xenithium.status/1`, ...); keys are snake_case and carry their unit
  (`_ms`, `_s`, `_tokens`, `_gib`); times are Unix milliseconds. A value the server does not know is `null`.
- Every `GET` also answers `HEAD` (the head alone). A wrong method gets 405, an unknown path under `/xenithium/v1/` 404.
- Errors have the OpenAI API's error body: `{"error": {"message", "type", "param", "code"}}`.
- Who may call what: `status`, `config`, `stats` and `events` answer anyone who reaches the port, like `/metrics`;
  with API keys required (`XEN_API_KEYS_FILE`, `"require": true`) they and `/metrics` take a key, the admin token or
  a program on this machine.
  `requests`, `sessions` and `drain` answer admins only: a program on this machine (a loopback connection whose request carries
  no proxy forwarding header and no `Origin`, with an address or `localhost` as its `Host`; off with
  `XEN_LOOPBACK_ADMIN=0`), or a client that sends `Authorization: Bearer` with the value of `XEN_ADMIN_TOKEN`; any
  other gets 401 (`AuthenticationError`). In `events`, request ids, client names and `request` events also go to
  admins only; a wrong admin token from a client that is not an admin without it gets 401 there too (no token: the
  stream without them). After 5 wrong tokens from one address, its tries wait (429 with `Retry-After`, up to 30 s).
  See `docs/server-env.md` for the admin token, the API keys file and the wait.

The server starts to listen once the model is loaded and warmed up, so it always reports `serving` or `draining`
(never `loading` or `warming`: until it listens, nothing answers).

## GET /xenithium/v1/status

What is running: build, model, cards, slots, KV pool, queue, how it was configured.

```json
{
  "schema": "xenithium.status/1",
  "state": "serving",
  "started_at_ms": 1795436280000,
  "uptime_s": 11520,
  "version": "v0.2.0-5-gabc1234",
  "commit": "abc1234",
  "model": {"id": "qwen38-flash-next", "arch": "qwen38", "weights_id": "<64 hex digits>", "max_context_tokens": 262144},
  "cards": [{"index": 0, "name": "Intel Arc Pro B70", "pci": "0000:03:00.0", "vram_gib": 32.0}],
  "tp": 1,
  "slots": 16,
  "kv": {"pool_tokens": 1048576, "used_tokens": 319812, "full_speed_tokens": 836800, "lent_tokens": null},
  "queue": {"running": 9, "waiting": 0, "limit": 64},
  "settings_file": "/srv/blueshift/flash-next.env",
  "preset": "Balanced",
  "exact": false,
  "inexact_settings": ["XEN_KV"],
  "api_keys": "off"
}
```

- `version` is the build's `git describe`; `commit` the commit in it (`null` when the build has none).
- `kv` is `null` for an engine without a shared KV pool. `full_speed_tokens` is the KV size up to which the model keeps
  its full speed (`null` when not known): with `XEN_KV_ADMIT=full-speed` a new request starts beside others only below
  it. `lent_tokens` is `null`: the engine does not count the KV
  pages lent to experts yet.
- `queue.limit` is `XEN_MAX_QUEUE`, `null` when unlimited. `slots` and `tp` are `null` when the engine has no limit.
- `preset` is `XEN_PRESET_NAME` (`""` when unset), `settings_file` the `--settings` file (`""` without one).
- `inexact_settings` lists the settings set to a value whose output may differ from the default's (a quantised KV, a
  faster but not bit-equal kernel); `exact` is true when it is empty.
- `api_keys`: `off` (no `XEN_API_KEYS_FILE`), `optional` or `required` (the keys file's `require`).

## GET /xenithium/v1/config

Every setting the server read, with where its value came from.

```json
{
  "schema": "xenithium.config/1",
  "model": {"id": "qwen38-flash-next", "arch": "qwen38", "weights_id": "<64 hex digits>"},
  "settings": [
    {"key": "XEN_SLOTS", "value": "16", "source": "file", "resolved": "16"},
    {"key": "XEN_KV_POOL_TOKENS", "value": "auto", "source": "default", "resolved": null},
    {"key": "XEN_ADMIN_TOKEN", "value": null, "source": "env", "resolved": null}
  ],
  "settings_file": "/srv/blueshift/flash-next.env",
  "preset": "Balanced",
  "plan": {
    "cards": [{"index": 0, "pci": "0000:03:00.0", "usable_gib": 31.85,
               "parts_gib": {"weights": 6.94, "slot_state": 0.41, "buffers": 1.62, "hot_experts": 14.2, "kv_pool": 6.1, "reserve": 0.5}}],
    "kv_tokens": 524288,
    "hot_experts": 21094,
    "experts_total": 24576,
    "host": {"pinned_gib": 14.8, "cold_experts_gib": 6.8, "prefix_cache_gib": 6.0}
  }
}
```

- `source`: `file` (the settings file, the model's or the setup's file), `env`, `flag` or `default`.
- `resolved` is the value in effect; `null` for a secret and for `auto`, whose number the load picks and this list
  does not carry yet.
- A secret (`XEN_ADMIN_TOKEN`) is listed with `value` and `resolved` `null`; its value is never printed.
- `plan` is the memory plan the server computed for this start just before the load, the same one
  `blueshift-server --plan` prints, by card: `usable_gib` is the card's free VRAM read then (free VRAM after the
  load is `usable_gib` minus the parts), `parts_gib` what the load takes on each card (the plan sizes every card
  alike, for the tightest one). `weights` includes the drafters and adapters; `hot_experts` is 0 for a dense model.
  `host` is the host RAM pinned for the process's life: the cold experts, the embedding, the prefix cache.
  `kv_tokens` and `hot_experts` are the plan's figures; the load may end a little off them. `plan` is `null` behind
  `--stub`, and when the start had no plan (a line on the server's log says why).

## GET /xenithium/v1/stats

The cumulative counters and histograms; the events stream gives the same per interval.

```json
{
  "schema": "xenithium.stats/1",
  "t_ms": 1795447800000,
  "counters": {"prompt_tokens_total": 56912204, "prompt_tokens_computed_total": 19912204, "prefix_cache_hits_total": 37000000,
               "generation_tokens_total": 12300000, "num_preemptions_total": 2, "requests_finished_total": 1284,
               "requests_ended_total": {"stop": 1200, "length": 80, "abort": 4, "error": 0, "expired": 0}},
  "histograms": {"step_seconds": {"le": [0.001, 0.002], "counts": [0, 812], "sum_s": 7903.1, "count": 693301},
                 "queue_time_seconds": {}, "prefill_time_seconds": {}, "ttft_seconds": {}, "e2e_seconds": {}},
  "loop_seconds": {"prefill": 2214.8, "restore": 41.2, "decode": 7903.1, "idle": 1412.6},
  "decode_floor_ms": 5.36,
  "decode_floor_source": "spec",
  "spec": {"drafter": "mtp", "depth": 3, "positions": [{"position": 1, "drafted": 693301, "accepted": 471444}]},
  "prefix_cache": {"snapshots": 31, "host_gib": 18.4}
}
```

(The example shortens the lists.)

- With the KV store on (`XEN_KV_STORE_DIR`), `counters` has its counters (`kv_store_loads_disk_total`, ...) and the body
  has `kv_store`, the same object as `store` in `sessions` below. Both are left out when it is off.
- `counters` holds every counter of `/metrics` under its metric name without the `vllm:` / `xenithium:` prefix.
  `prompt_tokens_total` = `prompt_tokens_computed_total` (prefilled by the model) + `prefix_cache_hits_total`
  (continued from the prefix cache); a recompute after a preemption counts as computed again.
- Histogram `counts` are per bucket, not cumulative; the overflow bucket is `count` minus their sum.
  `step_seconds` is the wall time of each decode step (a speculative verify with its accept, or a plain step).
- `loop_seconds` splits the step thread's time: prefill calls, copying prefix-cache snapshots back (`restore`), decode
  steps with the loop's bookkeeping (`decode`), and waiting for requests (`idle`). The four add up to its run time.
- `spec` is `null` without a drafter; `positions[i].accepted` counts the steps whose draft at that position was
  accepted.
- `decode_floor_ms` is the time no decode step can beat: the bytes the lightest decode step reads on one card (one
  token, no drafts, an empty context: the dense weights a step reads and the routed experts one token takes, every
  expert counted as hot) over the card's read bandwidth. The bytes come from the arch's byte budget for this start's
  cards and settings, computed with the memory plan before the load. `decode_floor_source` says where the bandwidth
  comes from: `spec`, the card table's read figure for the card (the server takes no reading of its own). A real step
  reads more (its drafts, its other sequences, the KV of its context, a drafter's pass, experts read from host memory)
  and adds the kernels' own time, so `step_seconds` sits above the floor. Both are `null` when the start had no plan
  (and behind `--stub`).
- `prefix_cache.host_gib` is the pinned host RAM the snapshots held now take (snapshots x one snapshot's bytes over
  every card; 0 for a model whose snapshots keep nothing beside the KV pages); `null` without a prefix cache and
  behind `--stub`.

## GET /xenithium/v1/events?interval_ms=500

A server-sent events stream on one connection until the client closes it. `interval_ms` is 250 to 5000 (default 500;
values outside are clamped; a value that is not an integer gets 400). At most 32 streams at once; one more gets 503.
A comment line `: hb` follows 15 s without an event. Events, each `event: NAME` then `data: JSON`:

`state`, once on connect and on every change:

```json
{"schema": "xenithium.state/1", "t_ms": 1795447800000, "state": "draining", "idle": false, "detail": null}
```

`idle` turns true once a draining server has no request left (see drain).

`tick`, once per interval:

```json
{
  "schema": "xenithium.tick/1", "t_ms": 1795447800000, "interval_ms": 500,
  "step_ms": {"p50": 11.4, "p95": 13.0}, "decode_floor_ms": 5.36, "tokens_per_step": 2.31,
  "gen_tok_s": 1690.0, "prompt_tok_s": 2210.0, "prompt_cached_tok_s": 3960.0,
  "loop_s": {"prefill": 0.09, "restore": 0.002, "decode": 0.36, "idle": 0.048},
  "kv": {"pool_tokens": 1048576, "used_tokens": 319812, "full_speed_tokens": 836800, "lent_tokens": null},
  "queue": {"running": 9, "waiting": 0, "limit": 64},
  "slots": [{"slot": 0, "request_id": "chatcmpl-9f2a", "state": "decode", "tokens": 41210, "context_tokens": 262144,
             "tok_s": 212.0, "tokens_per_step": 2.4, "ttft_ms": 310.0, "client": "agent-runner",
             "prefill_tokens": null, "prefill_total_tokens": null}]
}
```

- Rates, `loop_s` and the step percentiles cover the interval since the last tick. `step_ms` and `tokens_per_step`
  are `null` with no decode step in it; the percentiles are read from the `step_seconds` buckets. `decode_floor_ms`
  is the stats' floor (the same in every tick; `null` when not known).
- `slots` lists the occupied slots, `state` `prefill` or `decode`. `tokens` is the positions on the slot,
  `context_tokens` the most the request may use, `prefill_tokens` / `prefill_total_tokens` the prompt prefilled so
  far and its length while prefilling. `request_id` and `client` are `null` for a client that is not an admin.

`alert`, when one is raised or cleared, and each active one on connect:

```json
{"schema": "xenithium.alert/1", "t_ms": 1795447320000, "id": "kv-preempt", "active": true, "level": "warn",
 "code": "kv_preempted", "text": "The KV pool ran out of room ...", "setting": "XEN_KV_POOL_TOKENS"}
```

Codes: `kv_preempted`, `queue_full`, `queue_deadline` (raised when their counter moves, cleared after 60 s without a
new one) and `host_ram_low` (level `error`, while it lasts).

`request`, to admins only, one per finished request: the record of `requests` below.

The step thread publishes its counters and slots under the lock it already takes for its counters each step; the
server's own thread builds the JSON.

## GET /xenithium/v1/requests?since_ms=&limit= (admin)

The last 1,000 finished requests, oldest first.

```json
{
  "schema": "xenithium.requests/1",
  "requests": [{"id": "chatcmpl-9f2a", "finished_at_ms": 1795447799200, "client": "agent-runner",
                "prompt_tokens": 1872, "cached_tokens": 1198, "cache_source": "ram", "completion_tokens": 118,
                "queue_ms": 4, "ttft_ms": 310, "e2e_ms": 906, "steps": 49, "tokens_per_step": 2.4, "finish": "stop"}]
}
```

- `since_ms` (exclusive) keeps the requests finished after it; `limit` (1 to 1000, default 100) the newest of them.
  A bad value gets 400.
- `id` is the response's id; `cached_tokens` and `cache_source` equal those of the response's
  `usage.prompt_tokens_details`. A request's `session_id` is not in the record.
- `client`: the name of the request's API key; else its `X-Xenithium-Client` header when it carries the admin token
  (letters, digits and `. _ @ : -`, at most 64 characters); else the peer address.
- `ttft_ms` includes `queue_ms` (each `null` when the request never got that far); `steps` are the engine steps that
  gave the request tokens (`tokens_per_step` is `null` without one); `finish` is `stop` (tool calls too), `length`,
  `abort` or `error` (a request that waited past the queue timeout too).

## GET /xenithium/v1/sessions (admin)

The chats that the server can continue without a new read of their history (`docs/kv-store.md`), the last used first.

```json
{
  "schema": "xenithium.sessions/1",
  "sessions": [{"id": "chat-81", "tokens": 41210, "bytes": 981467136, "level": "ram", "branches": 1,
                "last_used_at_ms": 1795447799200, "expires_at_ms": 1796657399200}],
  "unnamed": {"chats": 3, "bytes": 412090368},
  "store": {"ram_bytes": 981467136, "ram_limit_bytes": 68719476736, "disk_bytes": 1393557504,
            "disk_limit_bytes": 858993459200, "pending_bytes": 0, "chats": 4, "loads_ram": 12, "loads_disk": 2,
            "loads_failed": 0, "files_written": 96, "bytes_written": 1393557504, "bytes_read": 402653184,
            "chats_expired": 0, "chats_dropped": 0, "agent_chats_dropped": 0, "bad_files": 0, "write_errors": 0}
}
```

- `id` is the `session_id` that the requests gave. `unnamed` sums up the chats without one.
- `tokens` is the length of the chat's longest branch. `level` is the fastest level that holds its newest state:
  `cards`, `ram` or `disk`. `bytes` is its size on disk, files that it shares with other chats included.
  `expires_at_ms` is `null` for a chat that is only on the cards.
- `class` is `chat` or `agent` (the requests' `session_class`).
- `store` is `null` when the KV store is off. `agent_chats_dropped` is a part of `chats_dropped`. `disk_bytes` counts the whole folder, all models. The counters start at 0
  with the server.

## DELETE /xenithium/v1/sessions/<id> (admin)

Forgets a chat on every level: the cards, RAM and disk. The id in the path is percent-encoded (`a/b` is `a%2Fb`).
Answer 200, or 404 (`NotFoundError`) for an id that the server does not hold. A bad escape gets 400.

```json
{"schema": "xenithium.sessions/1", "deleted": true, "id": "chat-81"}
```

## POST /xenithium/v1/drain (admin)

Before a restart: from now on new generation requests (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) get
503 with `Retry-After` (the seconds left until the deadline); running and waiting ones finish. Body (optional):
`{"timeout_s": 120}`, 1 to 3600, default 120; anything else gets 400. Answer 202:

```json
{"schema": "xenithium.drain/1", "state": "draining", "running": 9, "waiting": 0, "deadline_at_ms": 1795447920000}
```

A second call answers the same and keeps the first deadline. The events stream sends `state` `draining`, then a
`state` with `"idle": true` once no request is left. The server does not stop by itself, and the deadline does not
end running requests: whoever drains it stops it (the console's launcher when idle or at the deadline).

## Additions to the OpenAI API

- Cached prompt tokens: `usage.prompt_tokens_details.cached_tokens` on `/v1/chat/completions` and `/v1/completions`
  (the body, and the final chunk of a stream with `stream_options.include_usage`), and
  `usage.input_tokens_details.cached_tokens` on `/v1/responses`: the request's own prompt tokens continued from the
  prefix cache or the KV store. `cache_source` beside it is the slowest level that they came from: `cards`, `ram`,
  `disk`, or `none` without cached tokens. With `n` > 1 both are the first choice's.
- `"session_id"` at the top level of a chat, completion or responses body names the chat that the request belongs to: a
  string of 1 to 128 characters without control characters, else 400 with `param` `session_id`. `null` or absent: none.
  The KV store lists, keeps and deletes by it. The cache itself is found by the prompt, with or without an id. The
  server's logs never hold it.
- `"session_class"` beside it: `"chat"` (the default) or `"agent"`, else 400 with `param` `session_class`. At its limits the
  KV store deletes the chats of agents before the others, and it keeps them for fewer days (`docs/kv-store.md`).
- Request timings: a top-level `timings` object beside `usage` (the shape llama-swap's activity table reads) on
  `/v1/chat/completions` and `/v1/completions` (the body; streamed, the last chunk before `[DONE]`: the usage chunk
  with `stream_options.include_usage`, else the last choice's finishing chunk) and on `/v1/responses` (in the response
  object; streamed, also at the top of the `response.completed` event). Absent when the request produced no token.
  One object per request: with `n` > 1 the counts sum over the choices and the times run from the earliest first
  token to the latest last one.

  - `cache_n`: prompt tokens continued from the prefix cache (the usage's `cached_tokens`); `prompt_n`: the prompt
    tokens computed (`prompt_tokens - cache_n`).
  - `ttft_ms`: from the request's hand-over to the engine (once it is parsed and tokenized, its images fetched and
    decoded) to its first token. `prompt_ms`: the same less the wait for a slot, i.e. from admission to the first
    token; with image input on, the image encoder runs in it. A request preempted and recomputed keeps the recompute
    in `prompt_ms`.
  - `predicted_n`: the usage's `completion_tokens`; `predicted_ms`: from the first token to the last.
    `predicted_per_second` counts the tokens after each choice's first (the first belongs to the prompt).
  - A rate is `0` when its time or its token count is 0 (no prompt token computed, a single token generated).
  - `draft_n` / `draft_n_accepted`, only when speculative steps checked drafts: the draft tokens checked and accepted
    (drafter and lookup together, as `vllm:spec_decode_num_draft_tokens_total` and
    `vllm:spec_decode_num_accepted_tokens_total` count them).
  - Times are milliseconds on the server's clock, taken when the engine's tokens reach the server's thread.
- `GET /v1/models/{id}` carries `arch` and `weights_id`: the SHA-256 over the model folder's `config.json` and each
  `*.safetensors` file's name, size and header, so the same files give the same id whatever their modification time
  (`null` behind `--stub`).
- A streamed chat request with `"xenithium": {"trace": true}` gets, on each chunk with tokens,
  `"xenithium": {"step": 4, "drafted": 3, "accepted": 2, "source": "draft", "logprob": -0.41, "t_ms": 412.6}`: the
  engine step that made the tokens, the drafts it checked and accepted, and whether the chunk's tokens are accepted
  drafts (`draft` or `lookup`) or the model's own (`model`). A step with accepted drafts sends them and the model's
  token as separate chunks; the text is the same as without the trace. `logprob` is the summed logprob of the step's
  tokens of that source (the same on each of their chunks), `null` unless the request asks for `logprobs` (the
  trace makes the engine compute none of its own). `t_ms` is the time since the request's first token, when the
  server got the step's tokens. `xenithium` that is not an object, or a `trace` that is not a boolean, gets 400.
- `/metrics` adds `xenithium:loop_seconds_total{phase="prefill|restore|decode|idle"}`, the `xenithium:step_seconds`
  histogram, `xenithium:prompt_tokens_computed_total` and, when the decode floor is known, the gauge
  `xenithium:decode_floor_seconds` (the stats' `decode_floor_ms` in seconds; absent otherwise). With the KV store on, it
  adds each figure of `store` as `xenithium:kv_store_<name>` (a counter with `_total`).
- With image input on (`XEN_VISION=1`), `/metrics` also has the image counters (absent with it off, and not in the
  stats' `counters`): `xenithium:vision_images_total` (images and video frames sent, repeats included),
  `xenithium:vision_cache_hits_total` (found held already: not encoded again), `xenithium:vision_encoded_total`,
  `xenithium:vision_evicted_total`, `xenithium:vision_encode_seconds_total` (the vision encoder's wall time; it runs
  inside prompt processing, so no other request steps meanwhile), `xenithium:vision_build_seconds_total` (of it, the
  encoder's kernels built for an image size not seen before) and
  `xenithium:vision_host_seconds_total{part="fetch|decode|resize|patchify|hash"}` (host time before the encoder; it
  lengthens only its own request's time to first token). The server log has one line per prompt-processing call
  that encodes images: their size, patches and tokens, the encoder's time per card, and the host time by part.

<!-- Changed by khr0za. -->
