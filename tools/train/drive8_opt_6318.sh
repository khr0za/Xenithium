#!/bin/bash
# 8-card optimized speed block (Dec 24 2:55-3:40 AM EST / 07:55-08:40 UTC).
# Runs at 150 W/card (power caps verified, NEVER modified), hard 30 GiB/card VRAM cap,
# 1 Hz MemAvailable watcher (80 GB clean stop-file, 35 GB SIGTERM) + 1 Hz 85 C thermal stop.
# Locks: gpu.lock EXCLUSIVE, then slot0.lock, slot1.lock, gpu4.lock; all released in trap EXIT.
# Hard gate: all locks guaranteed free by 08:38 UTC (3:38 AM EST) before 08:40 UTC DeepSeek 400K.
set -u
cd /home/agents/asrock-train || exit 1

export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export FT_MAX_VRAM_GB=${MAXVRAM:-30}

M35=/home/agents/asrock-llm/models/Qwen4-35B-A3B-BF16-verified
M27=/home/agents/asrock-llm/models/Qwen3.8-27B-BF16-verified
CARDS=0,1,2,3,4,5,6,7

SPLIT35_A=0,5,10,15,20,25,30,35,40
CORE35_A=0,0,0,0,0,1,2,2
SPLIT35_B=0,4,8,12,16,20,24,28,32
CORE35_B=0,0,0,0,1,2,3,3

SPLIT27=0,6,15,24,33,42,50,58,64
CORE27=0,0,0,0,0,3,4,2

MEMFLOOR=${MEMFLOOR:-80}
RAMLIM=${RAMLIM:-650}
NEED_A_MIN=${NEED_A_MIN:-665}
TEMP_STOP_MC=${TEMP_STOP_MC:-85000}

STOPFILE=/tmp/drive8_opt_6318_stop.$$
WSTAT=/tmp/drive8_opt_6318_wstat.$$
rm -f "$STOPFILE" "$WSTAT"

mkdir -p speed/logs
D=speed/logs/drive8_opt_6318.log

NOW() { date -u +%s; }
mem_avail_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
log() { echo "$@" | tee -a "$D"; }

T_START=${T_START:-$(date -u -d "2026-12-24 07:57:00" +%s)}
DL_ACQ=${DL_ACQ:-$(date -u -d "2026-12-24 08:20:00" +%s)}
DL_PART=${DL_PART:-$(date -u -d "2026-12-24 08:32:00" +%s)}
DL_HARD=${DL_HARD:-$(date -u -d "2026-12-24 08:37:30" +%s)}

L=/home/agents/asrock-llm/gpu.lock
S0=/home/agents/asrock-llm/slot0.lock
S1=/home/agents/asrock-llm/slot1.lock
L4=/home/agents/asrock-llm/gpu4.lock

declare -A BDF=([0]=03 [1]=07 [2]=25 [3]=29 [4]=83 [5]=87 [6]=a3 [7]=a7)
declare -A HWD
for c in 0 1 2 3 4 5 6 7; do
  HWD[$c]=$(ls -d /sys/bus/pci/devices/0000:${BDF[$c]}:00.0/hwmon/hwmon* 2>/dev/null | head -n1)
done

WPID=""
PYPID=""

release() {
  exec 9>&- 7>&- 8>&- 6>&- 2>/dev/null || true
}
cleanup() {
  [ -n "${WPID:-}" ] && kill "$WPID" 2>/dev/null || true
  [ -n "${PYPID:-}" ] && kill -TERM "$PYPID" 2>/dev/null || true
  release
  rm -f "$STOPFILE" "$WSTAT"
}
trap cleanup EXIT INT TERM

acquire() {
  exec 9>"$L";  flock --no-fork -w 15 9 || { release; return 1; }
  exec 7>"$S0"; flock --no-fork -w 15 7 || { release; return 1; }
  exec 8>"$S1"; flock --no-fork -w 15 8 || { release; return 1; }
  exec 6>"$L4"; flock --no-fork -w 15 6 || { release; return 1; }
  return 0
}

vused() {
  timeout 15 xpu-smi stats -d "$1" 2>/dev/null \
    | grep "GPU Memory Used" \
    | grep -oE "current: [0-9]+" \
    | grep -oE "[0-9]+$"
}

idle_watts() {
  python3 - "$1" <<'EOF'
import glob, sys, time
b = {"0":"03","1":"07","2":"25","3":"29","4":"83","5":"87","6":"a3","7":"a7"}[sys.argv[1]]
f = glob.glob(f"/sys/bus/pci/devices/0000:{b}:00.0/hwmon/hwmon*/energy1_input")[0]
a = int(open(f).read())
time.sleep(1.2)
print(round((int(open(f).read()) - a) / 1e6 / 1.2))
EOF
}

verify_power_caps() {
  local bad=0
  for c in 0 1 2 3 4 5 6 7; do
    local d="${HWD[$c]}"
    local cap crit
    cap=$(cat "$d/power1_cap" 2>/dev/null || echo NA)
    crit=$(cat "$d/power1_crit" 2>/dev/null || echo NA)
    log "drive8_opt power card $c (0000:${BDF[$c]}:00.0): cap=$cap crit=$crit"
    if [ "$cap" != "150000000" ] || [ "$crit" != "165000000" ]; then
      bad=1
    fi
  done
  if [ "$bad" -ne 0 ]; then
    log "drive8_opt WARN: one or more cards not at 150000000/165000000; caps NOT modified"
  fi
}

# 1 Hz host-RAM + 85 C GPU thermal watcher + DL_HARD backstop.
watcher() {
  local pid=$1
  local min_ma=999999
  local max_t=0
  local max_lbl="none"
  local ma t lbl f c d
  while kill -0 "$pid" 2>/dev/null; do
    ma=$(mem_avail_gb)
    if [ "${ma:-9999}" -lt "$min_ma" ]; then
      min_ma=$ma
    fi
    if [ "${ma:-9999}" -lt "$MEMFLOOR" ] && [ ! -f "$STOPFILE" ]; then
      log "WATCHER $(date -u +%T) UTC: MemAvailable ${ma} GB < ${MEMFLOOR} -> stop-file (clean stop next step)"
      touch "$STOPFILE"
    fi
    if [ "${ma:-9999}" -lt 35 ]; then
      log "WATCHER $(date -u +%T) UTC: MemAvailable ${ma} GB < 35 -> SIGTERM $pid (hard OOM backstop)"
      kill -TERM "$pid" 2>/dev/null || true
      break
    fi

    for c in 0 1 2 3 4 5 6 7; do
      d="${HWD[$c]}"
      for f in "$d"/temp*_input; do
        [ -r "$f" ] || continue
        t=$(cat "$f" 2>/dev/null || echo 0)
        if [ "${t:-0}" -gt "$max_t" ]; then
          max_t=$t
          lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
          max_lbl="c${c}:${lbl}"
        fi
        if [ "${t:-0}" -ge "$TEMP_STOP_MC" ]; then
          lbl=$(cat "${f%_input}_label" 2>/dev/null || basename "$f")
          log "WATCHER $(date -u +%T) UTC: THERMAL STOP c${c}:${lbl}=${t}mC >= ${TEMP_STOP_MC}mC -> SIGTERM $pid"
          kill -TERM "$pid" 2>/dev/null || true
          echo "min_mem_gb=$min_ma max_temp_mc=$max_t max_temp_lbl=$max_lbl" > "$WSTAT"
          return
        fi
      done
    done

    if [ "$(NOW)" -ge "$DL_HARD" ]; then
      log "WATCHER $(date -u +%T) UTC: reached DL_HARD -> SIGTERM $pid to release locks by 08:38 UTC"
      kill -TERM "$pid" 2>/dev/null || true
      break
    fi
    echo "min_mem_gb=$min_ma max_temp_mc=$max_t max_temp_lbl=$max_lbl" > "$WSTAT"
    sleep 1
  done
  echo "min_mem_gb=$min_ma max_temp_mc=$max_t max_temp_lbl=$max_lbl" > "$WSTAT"
}

summarize_json() {
  local name=$1
  venv/bin/python - "$name" <<'EOF'
import json, sys
p = f"/home/agents/asrock-train/results/{sys.argv[1]}.json"
try:
    d = json.load(open(p))
except Exception as e:
    print(f"SUMMARY {sys.argv[1]}: no json ({e})")
    sys.exit(0)
steps = d.get("steps", [])
timed = steps[1:] if len(steps) > 1 else steps
s_mean = sum(s.get("s", 0) for s in timed) / max(1, len(timed))
o_mean = sum(s.get("opt_s", 0) for s in timed) / max(1, len(timed))
p_mean = s_mean - o_mean
tps = d.get("tokens_per_s", 0)
vram = [round(r.get("vram_peak_reserved_gb", 0), 2) for r in d.get("ranks", [])]
cw = {k: round(v, 1) for k, v in sorted((d.get("card_watts") or {}).items(), key=lambda kv: int(kv[0]))}
losses = [round(s.get("loss", 0), 4) for s in steps]
gnorms = [round(s.get("gnorm", 0), 3) for s in steps]
mem_min = d.get("mem_available_min_gb")
mem_s = f"{mem_min:.1f}GB" if mem_min is not None else "NA"
print(f"SUMMARY {sys.argv[1]}: tok/s={tps:.1f} step={s_mean:.2f}s (pipe={p_mean:.2f}s opt={o_mean:.2f}s) "
      f"vram_res_GB={vram} watts={cw} mem_min={mem_s} losses={losses} gnorms={gnorms}")
EOF
}

log "drive8_opt_6318 armed at $(date -u '+%Y-%m-%d %T') UTC | pid=$$ | T_START=$(date -u -d @$T_START '+%Y-%m-%d %T') UTC | DL_ACQ=$(date -u -d @$DL_ACQ +%T) | DL_PART=$(date -u -d @$DL_PART +%T) | DL_HARD=$(date -u -d @$DL_HARD +%T)"

# ---- wait until T_START (no lock contention before 07:57 UTC) ----
while [ "$(NOW)" -lt "$T_START" ]; do
  rem=$(( T_START - $(NOW) ))
  log "drive8_opt waiting: $(date -u +%T) UTC, ${rem}s to T_START"
  if [ "$rem" -gt 1800 ]; then
    sleep 1800
  elif [ "$rem" -gt 300 ]; then
    sleep 300
  else
    sleep "$rem"
    break
  fi
done
log "drive8_opt block window open; begin acquire at $(date -u +%T) UTC"

# ---- acquire locks + verify all 8 cards empty (retry until DL_ACQ; never kill foreign procs) ----
got=0
while [ "$(NOW)" -lt "$DL_ACQ" ]; do
  if acquire; then
    busy=0
    for c in 0 1 2 3 4 5 6 7; do
      w=$(idle_watts "$c")
      v=$(vused "$c")
      log "drive8_opt card $c = ${w:-?}W vram ${v:-?} MiB"
      [ "${w:-999}" -ge 70 ] && busy=1
      [ -z "${v:-}" ] && busy=1
      [ -n "${v:-}" ] && [ "$v" -ge 2500 ] && busy=1
    done
    if [ "$busy" = 0 ]; then
      got=1
      break
    fi
    log "drive8_opt: cards not all empty -> release + retry at $(date -u +%T) UTC"
    release
  else
    log "drive8_opt: lock busy -> retry at $(date -u +%T) UTC"
  fi
  sleep 60
done

if [ "$got" != 1 ]; then
  log "drive8_opt ABORT $(date -u +%T) UTC: no clean 8-card window by DL_ACQ; foreign processes untouched."
  exit 3
fi
log "drive8_opt GO: 4 locks held + all 8 cards empty at $(date -u +%T) UTC"
verify_power_caps

# ---- select 35B layer count (40L if MemAvailable >= 665 GB else auto-fallback 32L) ----
MA=$(mem_avail_gb)
if [ "${MA:-0}" -ge "$NEED_A_MIN" ]; then
  L35=40
  SP35="$SPLIT35_A"
  CORE35="$CORE35_A"
else
  L35=32
  SP35="$SPLIT35_B"
  CORE35="$CORE35_B"
fi
log "drive8_opt: MemAvailable=${MA} GB (threshold ${NEED_A_MIN} GB) -> 35B uses L35=$L35 split=$SP35 core_layers=$CORE35"

runpart() {
  local name=$1 model=$2 layers=$3 mb=$4 steps=$5 tmax_s=$6 maxsec=$7
  shift 7
  local now_s rem eff_to eff_ms since rc faults nf wst
  now_s=$(NOW)
  if [ "$now_s" -ge "$DL_PART" ]; then
    log "drive8_opt SKIP $name (past DL_PART $(date -u -d @$DL_PART +%T) UTC) at $(date -u +%T) UTC"
    return 0
  fi
  rem=$(( DL_HARD - now_s ))
  if [ "$rem" -le 60 ]; then
    log "drive8_opt SKIP $name (only ${rem}s left before DL_HARD) at $(date -u +%T) UTC"
    return 0
  fi

  eff_to=$(( rem - 20 ))
  [ "$eff_to" -gt "$tmax_s" ] && eff_to=$tmax_s
  eff_ms=$(( rem - 150 ))
  [ "$eff_ms" -lt 60 ] && eff_ms=60
  [ "$eff_ms" -gt "$maxsec" ] && eff_ms=$maxsec

  rm -f "$STOPFILE" "$WSTAT"
  : > "speed/logs/${name}.log"
  since=$(date -u "+%Y-%m-%d %H:%M:%S")
  log "=== PART $name start $(date -u +%T) UTC | layers=$layers mb=$mb steps=$steps maxsec=$eff_ms to=${eff_to}s MemAvail=$(mem_avail_gb) GB ==="

  timeout -s TERM -k 15 "${eff_to}s" taskset -c 0-23,48-71,96-119,144-167 \
    venv/bin/python -u ft_ngram.py --name "$name" --cards "$CARDS" --model "$model" --layers "$layers" \
    --data synthetic --seq-len 4096 --micro-batches "$mb" --steps "$steps" --warmup 1 \
    --ram-limit-gb "$RAMLIM" --mem-floor-gb "$MEMFLOOR" --stop-file "$STOPFILE" \
    --box --max-seconds "$eff_ms" "$@" > "speed/logs/${name}.log" 2>&1 &
  PYPID=$!
  watcher "$PYPID" &
  WPID=$!
  wait "$PYPID"
  rc=$?
  PYPID=""
  kill "$WPID" 2>/dev/null || true
  wait "$WPID" 2>/dev/null || true
  WPID=""

  wst=$(cat "$WSTAT" 2>/dev/null || echo "NA")
  faults=$(journalctl -k --since "$since" 2>/dev/null | grep -iE "0000:(03|07|25|29|83|87|a3|a7):00\.0" | grep -iE "fault|reset|hang|DEVICE_LOST|GPU HANG")
  nf=$(printf "%s" "$faults" | grep -c .)
  log "=== PART $name end $(date -u +%T) UTC | rc=$rc xe_faults=$nf | $wst ==="
  if [ "$nf" -gt 0 ]; then
    printf "%s\n" "$faults" | cut -c1-170 | tee -a "$D"
  fi
  summarize_json "$name" | tee -a "$D"
  grep -h -E "RESULT|OutOfMemory|out of memory|needs .* GB|SystemExit|Error|Traceback|ngram\[|VRAM cap|host RAM|stopped cleanly|WATCHER" "speed/logs/${name}.log" | tail -10 | tee -a "$D"

  if [ $(( DL_HARD - $(NOW) )) -gt 35 ]; then
    sleep 20
  fi
  return 0
}

# Part 1: Full Qwen4-35B-A3B optimized, frozen n-gram table
runpart o8_35b_frozen "$M35" "$L35" 32 4 480 360 \
  --hc-count 4 --ngram frozen --ngram-vocab-base 1000000 \
  --gdn core --core-layers "$CORE35" --experts xmx --fast-other --fast-opt --fast-pipe \
  --split "$SP35"

# Part 2: Full Qwen4-35B-A3B optimized, trained used-rows n-gram table
runpart o8_35b_used "$M35" "$L35" 32 4 480 360 \
  --hc-count 4 --ngram used --ngram-vocab-base 1000000 \
  --gdn core --core-layers "$CORE35" --experts xmx --fast-other --fast-opt --fast-pipe \
  --split "$SP35"

# Part 3: Full Qwen3.8-27B optimized, m=64, accepted uneven split + FastHostAdamW
runpart o8_27b_m64 "$M27" 64 64 4 840 660 \
  --gdn core --core-layers "$CORE27" --fast-opt --fast-pipe \
  --split "$SPLIT27" --check-changed

log "DRIVE8_OPT_6318 DONE at $(date -u +%T) UTC"
verify_power_caps
exit 0
