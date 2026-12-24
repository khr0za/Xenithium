# The KV store: a chat's cache in the cards, in RAM and on disk

The prefix cache keeps a finished chat in its slot on the cards. The KV store adds two levels behind it: host RAM and
disk. A chat's cache stays for 14 days after its last message. It also stays after an unload, a restart or a change to
other cards. It is off until `XEN_KV_STORE_DIR` names a folder.

## What is stored

A model continues a prompt at a position `R` from two things:

- **The KV pages below `R`.** The store writes them as blocks of 1,024 tokens, one file per block.
- **The state at `R`.** It is a snapshot of the prefix cache: the linear-attention states, the drafter's rings, the
  sliding windows. It is one file per position. The file also holds the KV pages between the last whole block and `R`,
  and the host's part of the state (which half of a double buffer is the current one). That part must stay in the file:
  it depends on how the prompt was cut into calls, so it is only right for the bytes that were saved with it.

Only rows that a prompt read wrote are stored, never rows of decode steps. So a restored cache holds the bits that the
slot had, and the next turn continues at the same `R` as without a restart.

DeepSeek-V4.1-Flash: all cards of a pipeline stage hold the same bytes, so a file has one part for each stage, and a load
writes it to every card of the stage. The store stays off when its KV pages have a tier in RAM. Not run on the cards yet.

Per token on 2 cards, all cards together:

| model | BF16 KV | int8 KV | int8-v4 KV | one state |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 21.4 KiB (400K tokens: 8.2 GiB) | 11.4 KiB | 9.1 KiB | 74.5 MiB |
| Qwen3.8-27B | 66.0 KiB (240K tokens: 15.1 GiB) | 34.5 KiB | 27.3 KiB | 309.3 MiB |
| Muse-Glimmer-1.5-30B | 13.0 KiB (400K tokens: 5.0 GiB) | 6.7 KiB | not a format of this model | 122.9 MiB (int8: 84.0 MiB) |

## Speed

Measured on 2 cards at 150 W, BF16 KV, from the request to the first token of the next message. Disk: one NVMe, files not
in the page cache. Every answer was bit-identical to a run without the store. The writing speed did not change.

| model, chat | no cache | cards | RAM | disk |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B, 60K | 7.2 s | 0.13 s | 0.2 s | 0.6 to 1.0 s |
| Qwen4-35B-A3B, 400K | 55.0 s | 0.19 s | 0.61 s | 3.2 s |
| Qwen3.8-27B, 60K | 32.4 s | 0.7 s | 0.9 to 1.2 s | 1.8 to 8.2 s |
| Qwen3.8-27B, 240K | 219 s | 1.2 s | 2.0 s | 8.4 s |
| Muse-Glimmer-1.5-30B, 56K | 27.4 s | 0.6 to 0.9 s | 0.9 s | 1.2 to 1.4 s |
| Muse-Glimmer-1.5-30B, 224K | 159 s | 0.6 s | 1.2 s | 1.6 s |

## Qwen3.8 with int8 or int8-v4 KV: two runs can differ

This is a property of the engine, with and without the store. From 4,096 tokens of context, a decode step with 5 or more
rows of one chat (9 or more from 1,024) attends on the prompt's attention body (`XEN_ATTN_DEC_FA`, on by default). That
body adds in another order than the kernels of the shorter steps, so the last digits differ. How many rows a step has
depends on the drafts, and those also depend on earlier answers of the server. So the same question can get a slightly
different answer the second time. With BF16 KV, and with the other models, the second body is not used.

To test the store with these two formats, start all runs with `--attn-dec-fa 0`.

## Keys

Each page of 64 tokens has a SHA-256 over the page before it and its own tokens. A block's key is the hash at its end
with the YaRN tier and, with a drafter, the next token. So equal starts give equal keys: a common system prompt is
stored one time, and a changed or shortened chat finds its longest equal part. Images: the keys
name an image by the SHA-256 of its pixels after scaling, so a chat with images is found after a restart too. A model
whose runtime does not give these names (`StepModel::content_ids`) stores only the part before the first image.

A **layout** is the text of everything that the bytes depend on: weights id, arch, cards, KV format, drafter, YaRN
tiers, buffer sizes, every setting that changes numbers and is not at its default, and `kKvStoreVersion`. Its hash names
the folder, so a cache of another layout is never opened. Image input on or off is one layout, because the bytes of a text
are the same. An engine that adds a setting keeps the stored chats. Raise
`kKvStoreVersion` when the code changes the KV layout, or when a default changes that the bytes depend on.
`blueshift-settings snapshot --write` refuses such a default until the version is raised.

`session_id` in the request (1 to 128 characters) names the chat: for the list, the delete call and the time limit. A
request without it finds its cache by the keys too.

## Files

```
<dir>/<layout hash>/layout.json          the layout's text, the model's name and its days
<dir>/<layout hash>/kv/<key>.kv          a block or a state: header, checksums, the bytes of each card
<dir>/<layout hash>/chats/<id>.json      one chat: session_id, tokens, last use, its keys
```

Folders have mode 700 and files mode 600. A file is written under a temporary name, synced and renamed. A file with a
wrong checksum is deleted and read as absent. The chat record holds no text and no tokens. Logs never hold them either.

## When it moves

- **Cards to RAM and disk:** each prompt call queues its new whole blocks. The state follows when the answer ends. Two
  threads copy on side queues, so the step loop does not wait. Blocks that the store has are not written again.
- **RAM or disk to cards:** a new request takes the longest of: a slot on the cards, the store. The store wins when it
  has at least 1,024 tokens more. The request waits in a loading state while the other streams go on.
- **Eviction:** a parked chat leaves the cards at once, because its copy exists. A preempted stream comes back from RAM.
  It does not read its prompt again.
- **Limits:** 14 days after the last use, then the disk limit (the chat used least recently goes first, and is counted),
  then 50 GiB of free disk. One chat keeps at most 4 states, one `session_id` at most 4 branches.
- **Agents:** a request with `"session_class": "agent"` makes a chat of the class agent. It stays 2 days. At the disk limit
  and at the RAM limit, the agents' chats go first, each time the one used least recently. The other chats go only when no
  agent's chat is left. An agent's new files wait until there is room for them below the disk limit. A chat that was not an
  agent's stays so, whatever its later requests say. A record without a class (all records before this rule) is a chat.

## Admission

A stream starts only when its prompt and `min(max_tokens, 8192)` fit below the KV size that keeps the model at full
speed (`kv.full_speed_tokens`), beside what the running streams hold and reserve. For Qwen4 that is the size at which no
expert leaves the VRAM (836,800 tokens with BF16 on two cards). Parked chats leave first (with the store off, such a chat reads its prompt again). Other requests wait. A request
with nothing beside it always starts. `XEN_KV_ADMIT=pool` gives the old rule: the full pool.

## Settings

| setting | default | meaning |
|---|---|---|
| `XEN_KV_STORE_DIR` | empty (off) | the folder. Several servers can share it. |
| `XEN_KV_STORE_DISK_GIB` | 800 | disk limit for the whole folder, all models |
| `XEN_KV_STORE_RAM_GIB` | 64 | RAM limit of this server |
| `XEN_KV_STORE_DAYS` | 14 | days after the last message, for this model's chats |
| `XEN_KV_STORE_AGENT_DAYS` | 2 | the same for agents' chats, at most `XEN_KV_STORE_DAYS` |
| `XEN_KV_ADMIT` | `full-speed` | `full-speed` or `pool` |

## API

- Request: `"session_id"` and `"session_class"` (`"chat"`, the default, or `"agent"`) at the top level of a chat, completion
  or responses body.
- Usage: `prompt_tokens_details.cached_tokens` counts the tokens of every level. `prompt_tokens_details.cache_source` is
  `cards`, `ram`, `disk` or `none` (the slowest level that was used). `timings.cache_n` counts them too.
- `GET /xenithium/v1/sessions` (admin): `{"schema", "sessions": [{"id", "tokens", "bytes", "level", "branches",
  "class", "last_used_at_ms", "expires_at_ms"}], "unnamed": {"chats", "bytes"}, "store": {...}}`. It lists every session of this
  layout in the folder, also those that another server wrote.
- `DELETE /xenithium/v1/sessions/<id>` (admin): 200 `{"deleted": true}` or 404. Blocks that another chat uses stay.
- `GET /xenithium/v1/status`: `kv.full_speed_tokens`.

## What the slot manager must do

- Bind the folder read-write in the sandbox, at the same path for every model.
- Give the server 30 seconds after SIGTERM: it writes the rest of the RAM copies to disk.
- Send a session to the replica that served it last. Another replica reads it from disk, which is slower.
- Send DELETE to every loaded replica of the model, because each has its own RAM.
