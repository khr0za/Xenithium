#!/usr/bin/env bash
# DP4 x TP2 launcher: 4 xenithium-server replicas (one card pair each) on ports 8001-8004 and dp4_router.py in front.
set -euo pipefail

ROOT=/home/agents/asrock-llm
SERVE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
M=$ROOT/models
RUN=$SERVE/run
LOGS=$SERVE/logs

usage() {
  echo "usage: $0 --profile 8:<model> | 4+4:<A>+<B> | 4+2+2:<A>+<B>+<C>   (or: $0 <model>, same as 8:<model>)"
  echo "          [--bin PATH] [--kv bf16|int8|int8-v4] [--clock 2800|2100] [--lm-head int4-rescore (qwen4-35b only)]"
  echo "          [--host H] [--port P] [--dry-run]      models: qwen4-35b muse-1.5 qwen38-27b"
  echo "env overrides: QWEN4_MODEL QWEN4_DRAFTER MUSE_MODEL MUSE_DRAFTER QWEN38_MODEL QWEN38_DRAFTER SLOTS=16 CONTEXT=262144 WAIT_S=1200 ALLOW_BUSY=1"
  exit 2
}

BIN=$ROOT/build/xenithium-prod/xenithium-server
PROFILE="" KV="" CLOCK="" LM_HEAD="" HOST=127.0.0.1 PORT=8000 DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --profile) PROFILE=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    --kv) KV=$2; shift 2 ;;
    --clock) CLOCK=$2; shift 2 ;;
    --lm-head) LM_HEAD=$2; shift 2 ;;
    --host) HOST=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -*) usage ;;
    *) [ -z "$PROFILE" ] || usage; PROFILE=8:$1; shift ;;
  esac
done
case $KV in ""|bf16|int8|int8-v4) ;; *) usage ;; esac
case $CLOCK in ""|2800|2100) ;; *) usage ;; esac
case $LM_HEAD in ""|int4-rescore) ;; *) usage ;; esac

canon() {
  case $1 in
    qwen4|qwen4-35b) echo qwen4-35b ;;
    muse|muse-1.5) echo muse-1.5 ;;
    qwen38|qwen38-27b) echo qwen38-27b ;;
    *) echo "unknown model: $1" >&2; return 1 ;;
  esac
}

# ASSIGN[i] is the model of replica i. Replicas 0,1 are on socket 0 and replicas 2,3 on socket 1.
IFS=+ read -r -a NAMES <<<"${PROFILE#*:}"
IDS=()
for n in "${NAMES[@]}"; do id=$(canon "$n") || usage; IDS+=("$id"); done
[ "$(printf '%s\n' "${IDS[@]}" | sort -u | wc -l)" = "${#IDS[@]}" ] || { echo "profile models must be different" >&2; usage; }
case ${PROFILE%%:*}/${#IDS[@]} in
  8/1) ASSIGN=("${IDS[0]}" "${IDS[0]}" "${IDS[0]}" "${IDS[0]}") ;;
  4+4/2) ASSIGN=("${IDS[0]}" "${IDS[0]}" "${IDS[1]}" "${IDS[1]}") ;;
  4+2+2/3) ASSIGN=("${IDS[0]}" "${IDS[0]}" "${IDS[1]}" "${IDS[2]}") ;;
  *) usage ;;
esac

preset() {
  P_ENVS=(XEN_MODEL_ENV=)
  case $1 in
    qwen4-35b)
      # PLACEHOLDER: the final A/B flags for build 596b2bf3 will be confirmed after the live run.
      P_MODEL=${QWEN4_MODEL:-$M/Qwen4-35B-A3B-FP8}
      P_DRAFTER=${QWEN4_DRAFTER:-$M/Qwen4-35B-A3B-DFlash2}
      P_KV=${KV:-bf16}
      P_ENVS+=(XEN_PREFILL_MERGE=16 XEN_PLE_RAM=1 XEN_DRAFTER_FEATURE=attention-input XEN_DRAFT_GRAPHS=160)
      [ "$P_KV" != int8-v4 ] || P_ENVS+=(XEN_KV_V4_CENTRE=1)
      P_ARGS=(--wire bf16 --reserve 3.0 --step-rows 32)
      [ -z "$LM_HEAD" ] || P_ARGS+=(--lm-head "$LM_HEAD")
      ;;
    muse-1.5)
      # The server forces the Muse draft tree and MTP to 0 and rejects those flags.
      P_MODEL=${MUSE_MODEL:-$M/Muse-Glimmer-1.5-30B-Uncensored}
      P_DRAFTER=${MUSE_DRAFTER:-$M/Muse-Glimmer-1.5-30B-NVFP4-assistant}
      P_KV=${KV:-bf16}
      P_ARGS=(--dense-bytes 1 --reserve 3.0)
      ;;
    qwen38-27b)
      # BF16 Qwen3.8-27B takes no --lm-head int4, --draft-head int4 or --lora.
      P_MODEL=${QWEN38_MODEL:-$M/Qwen3.8-27B}
      P_DRAFTER=${QWEN38_DRAFTER:-$M/qwen3.8-27b-dspine-b16}
      P_KV=${KV:-int8}
      P_ARGS=(--dense-bytes 1 --drafter-int4 1 --draft-vocab 98304 --drafter-mtp-from 0)
      ;;
  esac
  P_ENVS+=(XEN_DRAFTER_MODEL="$P_DRAFTER" XEN_SERVED_NAME="$1")
}

# All shards that the index names are present.
complete() {
  python3 -I -c 'import json,os,sys
d=sys.argv[1]; i=d+"/model.safetensors.index.json"
names=set(json.load(open(i))["weight_map"].values()) if os.path.exists(i) else {"model.safetensors"}
sys.exit(not (os.path.isfile(d+"/config.json") and all(os.path.isfile(d+"/"+n) for n in names)))' "$1" 2>/dev/null
}

MASKS=(0,1 2,3 4,5 6,7)
NODES=(0 0 1 1)
CPUS=(0-23,96-119 0-23,96-119 48-71,144-167 48-71,144-167)
PORTS=(8001 8002 8003 8004)
ROUTER_CPUS=0-23,48-71,96-119,144-167

problems=()
# Level Zero numbers the cards in PCI address order. ZE index i is taken as the i-th Intel display device.
CARDS=()
NUMA=""
for d in $(for c in /sys/class/drm/card[0-9]*; do
             case ${c##*/} in *-*) continue ;; esac
             [ "$(cat "$c/device/vendor")" = 0x8086 ] || continue
             echo "$(basename "$(readlink -f "$c/device")")=${c##*/}"
           done | sort); do
  card=${d#*=}
  CARDS+=("$card")
  node=$(cat "/sys/class/drm/$card/device/numa_node")
  NUMA+=$node
  echo "ZE $((${#CARDS[@]} - 1)): ${d%=*} $card numa=$node"
done
[ "$NUMA" = 00001111 ] || problems+=("card-to-NUMA map is '$NUMA', expected 00001111")
[ -x "$BIN" ] || problems+=("server binary not found: $BIN")
for id in "${IDS[@]}"; do
  preset "$id"
  complete "$P_MODEL" || problems+=("$id: model is missing or incomplete: $P_MODEL")
  complete "$P_DRAFTER" || problems+=("$id: drafter is missing or incomplete: $P_DRAFTER")
  [ "$id" != muse-1.5 ] || [ "$P_KV" != int8-v4 ] || problems+=("muse-1.5: --kv is bf16 or int8")
done
busy=$(pgrep -x xenithium-serve | tr '\n' ' ' || true)
if [ -n "$busy" ] && [ "${ALLOW_BUSY:-0}" != 1 ]; then
  problems+=("xenithium-server already runs (PID $busy). Stop it first, or set ALLOW_BUSY=1")
fi
for p in "${PORTS[@]}" "$PORT"; do
  [ -z "$(ss -ltnH "sport = :$p")" ] || problems+=("port $p is in use")
done

replica_cmd() {
  local i=$1
  preset "${ASSIGN[$i]}"
  CMD=(env ZE_AFFINITY_MASK="${MASKS[$i]}" "${P_ENVS[@]}"
       numactl --physcpubind="${CPUS[$i]}" --membind="${NODES[$i]}"
       "$BIN" --settings "" --host 127.0.0.1 --port "${PORTS[$i]}" --model "$P_MODEL" --kv "$P_KV" --tp 2
       --slots "${SLOTS:-16}" --context "${CONTEXT:-262144}" "${P_ARGS[@]}")
}
POOLS=()
for id in "${IDS[@]}"; do
  urls=""
  for i in 0 1 2 3; do [ "${ASSIGN[$i]}" != "$id" ] || urls+=",http://127.0.0.1:${PORTS[$i]}"; done
  POOLS+=(--pool "$id=${urls#,}")
done
ROUTER=(taskset -c "$ROUTER_CPUS" python3 "$SERVE/dp4_router.py" --host "$HOST" --port "$PORT"
        "${POOLS[@]}")

if [ "$DRY" = 1 ]; then
  [ -z "$CLOCK" ] || echo "would set max_freq=$CLOCK MHz on: ${CARDS[*]} (sudo)"
  for i in 0 1 2 3; do replica_cmd $i; printf 'replica %s [%s]:' $i "${ASSIGN[$i]}"; printf ' %q' "${CMD[@]}"; echo; done
  printf 'router:'; printf ' %q' "${ROUTER[@]}"; echo
  for p in "${problems[@]}"; do echo "WARN (a real launch stops here): $p"; done
  exit 0
fi

if compgen -G "$RUN/*.pid" >/dev/null; then echo "PID files exist in $RUN. Run $SERVE/stop_dp4.sh first." >&2; exit 1; fi
if [ ${#problems[@]} -gt 0 ]; then printf 'ERROR: %s\n' "${problems[@]}" >&2; exit 1; fi
mkdir -p "$RUN" "$LOGS"

if [ -f /opt/intel/oneapi/setvars.sh ]; then
  set +eu; source /opt/intel/oneapi/setvars.sh >/dev/null; set -eu
fi
export LD_LIBRARY_PATH="$(dirname "$BIN"):${LD_LIBRARY_PATH:-}"

trap 'echo "launch failed or interrupted, stopping" >&2; "$SERVE/stop_dp4.sh"' EXIT
trap 'exit 1' INT TERM HUP

if [ -n "$CLOCK" ]; then
  for c in "${CARDS[@]}"; do
    f=/sys/class/drm/$c/device/tile0/gt0/freq0/max_freq
    echo "$f $(cat "$f")" >>"$RUN/clock.prev"
    echo "$CLOCK" | sudo -n tee "$f" >/dev/null
  done
fi

# A PID file holds the PID and its start time, so that a reused PID is never signalled.
start() {
  local name=$1; shift
  setsid nohup "$@" >"$LOGS/$name.log" 2>&1 </dev/null &
  echo "$! $(awk '{print $22}' "/proc/$!/stat")" >"$RUN/$name.pid"
}

wait_healthy() {
  local name=$1 url=$2 pid deadline=$((SECONDS + ${WAIT_S:-1200}))
  read -r pid _ <"$RUN/$name.pid"
  until curl -fs -m 3 "$url" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || [ $SECONDS -ge $deadline ]; then
      echo "$name did not become healthy. Last lines of $LOGS/$name.log:" >&2
      tail -20 "$LOGS/$name.log" >&2
      exit 1
    fi
    sleep 2
  done
  echo "$name healthy"
}

# One replica at a time, so that the model loads do not compete for disk and host memory.
for i in 0 1 2 3; do
  replica_cmd $i
  start replica_$i "${CMD[@]}"
  wait_healthy replica_$i "http://127.0.0.1:${PORTS[$i]}/health"
done
start router "${ROUTER[@]}"
CHECK_HOST=$HOST; [ "$HOST" != 0.0.0.0 ] || CHECK_HOST=127.0.0.1
wait_healthy router "http://$CHECK_HOST:$PORT/health"
trap - EXIT
echo "READY: $PROFILE at http://$HOST:$PORT/v1 (stop: $SERVE/stop_dp4.sh)"
