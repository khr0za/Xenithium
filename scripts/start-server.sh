#!/usr/bin/env bash
# Changed by khr0za.
# Starts blueshift-server (build it first: scripts/build-host.sh blueshift-server).
# Settings come from ./server.env when present (KEY=value lines), else the defaults; every setting is documented in
# docs/server-env.md. SERVE_ENV=FILE reads FILE instead of ./server.env (scripts/launch.sh uses it). The server itself
# layers the settings (blueshift-server --settings: the model's and the setup's files under models/, the environment,
# the settings file). Extra arguments are appended to the command line (a later flag wins). SERVE_DRY_RUN=1 prints the
# equivalent command instead of running it; SERVE_PLAN=1 (or idle) prints the load's memory plan.
set -euo pipefail
cd "$(dirname "$0")/.."
env_file=${SERVE_ENV:-server.env}
if [[ -n "${SERVE_ENV:-}" && ! -f "$env_file" ]]; then
  echo "start-server: SERVE_ENV=$env_file not found" >&2
  exit 1
fi
[[ -f "$env_file" ]] || env_file=""
[[ -x build/blueshift-server ]] || { echo "start-server: build/blueshift-server missing; run scripts/build-host.sh blueshift-server" >&2; exit 1; }
# the server resolves the settings, also for a dry run, so it needs its libraries (oneAPI's runtime, oneDNN) from a
# caller without the toolchain environment too (the container's health check, a plain shell)
[[ ":${LD_LIBRARY_PATH:-}:" == *oneapi* ]] || source scripts/oneapi-env.sh
server=(./build/blueshift-server --settings "$env_file")
if [[ "${SERVE_DRY_RUN:-0}" == 1 ]]; then exec "${server[@]}" --print-command "$@"; fi
# SERVE_PLAN=1: the load's memory plan as JSON (VRAM per card, pinned host RAM, KV tokens, hot experts, what will not
# work) on the cards' free VRAM now; SERVE_PLAN=idle: on idle cards. No model load, so it runs beside a live server (the
# launcher's plan); exit 2 when it does not fit (the plan still printed)
if [[ "${SERVE_PLAN:-0}" == 1 ]]; then exec "${server[@]}" "$@" --plan; fi
if [[ "${SERVE_PLAN:-0}" == idle ]]; then exec "${server[@]}" "$@" --plan idle; fi
# the start's own checks read the resolved command: port, cards, stub
read -ra cmd <<<"$("${server[@]}" --print-command "$@" 2>/dev/null)"
flag() { local i v=""; for ((i = 1; i + 1 < ${#cmd[@]}; i++)); do [[ ${cmd[i]} == "$1" ]] && v=${cmd[i+1]}; done; printf '%s' "$v"; }
port=$(flag --port) tp=$(flag --tp) card=$(flag --card)
stub=0
for w in "${cmd[@]}"; do [[ $w == --stub ]] && stub=1; done
# a running server holds both cards, unless both it and this one are TP1 on different cards (one model per card)
while read -r pid args; do
  [[ -z "$pid" ]] && continue
  if [[ "$tp" == 1 && " $args " == *" --tp 1 "* && " $args " != *" --card $card "* ]]; then continue; fi
  echo "start-server: a blueshift-server is already running (pid $pid)$([[ "$tp" == 1 ]] && echo " on card $card or both cards")" >&2
  exit 1
done < <(pgrep -a -x '(blueshift|xenithium)-serve' || true)
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
  echo "start-server: port $port is in use" >&2
  exit 1
fi
# other containers hold the cards (a server in one of this project's was caught by the check above). Unseen, the
# server starts as on a host without Docker: the compose `server` service never gets the host's Docker socket.
source scripts/containers.sh
if [[ "$stub" != 1 ]]; then
  if ! others=$(foreign_containers); then
    echo "start-server: $others; not checking whether one holds the cards" >&2
  elif [[ -n "$others" ]]; then
    echo "start-server: containers hold the cards ($others); stop them first" >&2
    exit 1
  fi
fi
exec "${server[@]}" "$@"
