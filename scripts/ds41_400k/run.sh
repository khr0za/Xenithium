#!/bin/bash
# DeepSeek-V4.1-Flash UD-IQ3_XXS at 400K, 8 cards. Start it only with launch.sh (locks, time limit).
# Phases: gate repeat kld one shared before max. A finished phase leaves DONE.<phase> and is skipped at the next start.
set -uo pipefail
R=$(cd "$(dirname "$0")" && pwd); A=$(cd "$R/../.." && pwd); M=$A/models
taskset -pc 0-23,48-71,96-119,144-167 $$ >/dev/null
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
NEW=$A/build/ds41-merged; OLD=$A/build/xenithium-unified
OAPI=/opt/intel/oneapi/dnnl/latest/lib:/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/mkl/latest/lib:${LD_LIBRARY_PATH:-}
PACK=/dev/shm/ds41_400k_iq3; PORT=8100; SRV=""; PWR=""; T0=$(date '+%F %T'); T1=$(date +%s); BOOT=$(cat /proc/sys/kernel/random/boot_id)
BDF="03 07 25 29 83 87 a3 a7"; HOT=$R/out/too_hot; mkdir -p $R/logs $R/out; rm -f $HOT; exec > >(tee -a $R/run.log) 2>&1
say() { echo "[$(TZ=America/New_York date '+%I:%M:%S %p %Z')] $*"; }
stop_server() {
  [ -n "$SRV" ] || return 0
  local t=$(date +%s); kill -TERM $SRV 2>/dev/null; for _ in $(seq 120); do kill -0 $SRV 2>/dev/null || break; sleep 1; done
  kill -0 $SRV 2>/dev/null && { say "SERVER_KILL after 120 s"; kill -KILL $SRV; }
  wait $SRV 2>/dev/null; SRV=""; say "SERVER_STOPPED in $(( $(date +%s) - t )) s"; sleep 3
}
finish() { trap - EXIT; [ -n "${CL:-}" ] && kill $CL 2>/dev/null; stop_server; [ -n "$PWR" ] && kill $PWR 2>/dev/null; [ -n "${GUARD:-}" ] && kill $GUARD 2>/dev/null; dimm_max $T1; rm -rf $PACK
  if [ -z "$(faults)" ]; then touch $R/out/no_fault; else say "KERNEL_FAULT at the end"; fi; say "CLEAN_STOP rc=$1"; exit $1; }
trap 'finish $?' EXIT; trap 'say "SIGNAL $(cat $HOT 2>/dev/null)"; finish 130' INT TERM HUP
faults() { journalctl -k --since "$T0" --no-pager 2>/dev/null | grep -iE "engine reset|GT reset|timedout job|devcoredump|coredump|wedged|machine check|\bmce\b|hardware error|AER:|SERR|CAT error|fault" | grep -viE "has been deleted|apparmor|general protection|segfault"; }
health() {
  local h n=0 f; [ "$(cat /proc/sys/kernel/random/boot_id)" = "$BOOT" ] || { say "REBOOT"; finish 4; }
  f=$(faults); [ -z "$f" ] || { say "KERNEL_FAULT at $1: stop"; echo "$f" | tail -20; finish 4; }
  for b in $BDF; do h=$(ls -d /sys/bus/pci/devices/0000:$b:00.0/hwmon/hwmon*); [ "$(cat $h/power1_cap)" = 150000000 ] || { say "GPU cap of $b is not 150 W"; finish 3; }; done
  for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = amd_hsmp_hwmon ] && [ "$(cat $h/power1_cap)" = 200000000 ] && n=$((n+1)); done
  [ $n = 2 ] || { say "CPU caps are not 2 x 200 W"; finish 3; }
  say "HEALTH $1: no kernel fault, caps right"
}
vram() { python3 -I $R/vram.py "$@"; }
sampler_max() { awk -F, -v a="$1" 'NR>1 && $1>=a {g=0; for(i=11;i<=18;i++) g+=$i; n++; s+=g; c+=$2; if(g>m)m=g} END {if(n) printf "WATTS cards_mean=%.0f cards_max=%.0f cpu_mean=%.0f samples=%d\n", s/n, m, c/n, n}' $R/out/power_1hz.csv; }
dimm_max() { awk -F, -v a="$1" '$1>=a && $2+0>m {m=$2+0; n++} END {if(n) print "DIMM_MAX " m " C"}' $R/out/dimm.csv 2>/dev/null; }
server() {  # <name> <build> <binary> <env...> -- <args...>
  local name=$1 b=$2 bin=$3 t; shift 3; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  say "SERVER $name: ${e[*]} $*"
  env LD_LIBRARY_PATH=$b:$OAPI ZE_AFFINITY_MASK=0,1,2,3,4,5,6,7 XEN_STEP_WAIT_MS=5000 XEN_STEP_GRAPHS=1 XEN_WIRE_HOP1_BF16=0 XEN_WIRE_RS_HOP3_AG=1 XEN_WIRE_HOP3_INT8=0 \
    XEN_ENGRAM_NUMA_DUP=auto XEN_CSA_KV_FMT=bf16 XEN_MOE_SPEC_BUDGET=0 XEN_MOE_ASET_TOPP=0.0 XEN_MOE_HOBBIT=0 XEN_MOE_HOBBIT_THRESH=0.0 XEN_REQ_LOG=1 \
    XEN_WIRE_XGMI_KEEPALIVE=0 XEN_DS_PROMPT_GROUP_FLOOR_GIB=0.5 "${e[@]}" \
    stdbuf -oL -eL $bin --host 127.0.0.1 --port $PORT --served-model-name default --tp 8 --model $PACK "$@" > $R/logs/$name.log 2>&1 & SRV=$!
  t=$(date +%s)
  until curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null; do
    kill -0 $SRV 2>/dev/null || { say "SERVER_EXITED $name"; tail -8 $R/logs/$name.log | cut -c1-400; SRV=""; health "$name exit"; return 1; }
    [ $(( $(date +%s) - t )) -lt 480 ] || { say "SERVER_TIMEOUT $name"; stop_server; return 1; }; sleep 1; done
  say "SERVER_READY $name in $(( $(date +%s) - t )) s"
  for l in $b/libxenithium*.so; do grep -qF "$l" /proc/$SRV/maps || { say "wrong library: $l is not in use"; finish 8; }; done
  { tr '\0' '\n' < /proc/$SRV/environ | grep ^XEN_ | sort; tr '\0' ' ' < /proc/$SRV/cmdline; echo; } > $R/out/$name.start
  say "RAM $name: $(awk '/VmRSS|RssAnon|RssShmem/{printf "%s %.0f GiB  ", $1, $2/1048576}' /proc/$SRV/status) $(awk '/MemAvailable/{printf "available %.0f GiB", $2/1048576}' /proc/meminfo)"
  grep -hE "split plan|model loaded|stage 1 loaded|prompt group on|tiering|KV pool|cold [0-9]" $R/logs/$name.log | cut -c1-330; vram $SRV
}
client() {  # <seconds> <args...>: the client has the time limit; the server ends its work and stops by TERM
  local s=$1 t=$(date +%s); shift; timeout -k 10 $s python3 -Iu $R/client.py "$@" & CL=$!; wait $CL; local rc=$?; CL=""
  sampler_max $t; dimm_max $t; [ -n "$SRV" ] && vram $SRV
  curl -s -m 5 http://127.0.0.1:$PORT/metrics | grep -E "^(vllm:kv_cache_usage|xenithium:(kv_pool|kv_used|prefix|preempt))" | cut -c1-160 | head; return $rc; }
end() { grep -hE "wire error|tiering|preempt|cold [1-9]|timeout" $R/logs/$1.log | grep -v "0 timeouts" | cut -c1-200 | sort | uniq -c | tail -8; stop_server; health "after $1"; }
TP8=(XEN_DS41_PP2_TP4=0 XEN_DS_PROMPT_GROUP=1 XEN_LOOKUP=0 XEN_DS_ATTN_GATHER_LAYERS=)
PP2=(XEN_DS41_PP2_TP4=1 XEN_DS41_PP2_CONTINUOUS=1 XEN_DSPARK_VARLEN=1 XEN_LOOKUP=4 XEN_LOOKUP_DEEP=0 XEN_STEP_ROWS=64 XEN_DEPTH_TRACE=1 XEN_ADAPTIVE_DEPTH=1
  XEN_DRAFT_DEPTHS=3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3 XEN_PREFIX_CACHE=1 XEN_PREFIX_CACHE_GIB=64 XEN_PC_FORK_UNSHARED=1)
SB=$NEW/xenithium-server; SO=$OLD/xenithium-server.w8-6500f3eb
seltest() { local b=$1 n=$2 o=$R/out/csa_index_$(basename $1)_$2.txt; say "card test of the selector at $n tokens, $(basename $b)"
  LD_LIBRARY_PATH=$b:$OAPI ZE_AFFINITY_MASK=0 XEN_CSA_LONG=$n timeout --foreground 240 $b/xenithium-test-csa-index > $o 2>&1; local rc=$?
  grep -E "FAIL|long|PASSED" $o | cut -c1-240 | tail -8; return $rc; }
# Control first: old kernels and the old test, which left out the first half of the pair at an odd size. Layer 1's
# compressed row must fail there (512 of 1024, 128 of 256), below the old limit.
p_gate() { local c=$A/build/xenithium-ds400k-old n
  if [ -x $c/xenithium-test-csa-index ]; then seltest $c 70001 && say "CONTROL: the old code passes at 70,001" || say "CONTROL: the old code fails at 70,001"; fi
  for n in 262145 524200; do seltest $NEW $n || return 1; done; }
# The new build at a short prompt against the values of the old build first: a wrong correction stops the run here. Then the
# same prompts again: with a fixed order, equal prompts give equal values.
p_repeat() { server repeat $NEW $SB "${TP8[@]}" -- --slots 1 --context 65536 --reserve 2.0 --prefix-cache-gib 0 || return 1
  client 240 repeat $R/source.txt $R/out/repeat.json $R/run3/kld_old.json; local rc=$?
  grep -h REQ_DONE $R/logs/repeat.log | tail -7 | cut -c1-140; end repeat; return $rc; }
p_kld() { local b
  for b in old new; do if [ $b = old ]; then server kld_old $OLD $SO "${TP8[@]}" -- --slots 1 --context 65536 --reserve 2.0 --prefix-cache-gib 0
    else server kld_new $NEW $SB "${TP8[@]}" -- --slots 1 --context 65536 --reserve 2.0 --prefix-cache-gib 0; fi || return 1
    client 240 kld $R/source.txt $R/out/kld_$b.json || return 1; end kld_$b; done
  python3 -I $R/client.py compare $R/out/kld_old.json $R/out/kld_new.json; }
p_one() { server one $NEW $SB "${TP8[@]}" -- --slots 1 --context 409600 --kv-pool-tokens 409600 --reserve 1.5 || return 1
  client 700 one $R/source.txt $R/out/one.json 402500 600; local rc=$?; end one; return $rc; }
# The 16-stream bench of 685.7 tok/s (Wave 8) again, with its prompts, and now with its texts: that build had the page error.
# In the background, so that a stop signal works at once.
short16() {  # <label> [streams]
  BENCH_OMIT_REASONING_EFFORT=1 timeout 330 python3 $A/results/task789-deepseek-v6p20/fasttrack/tools/sync_b16_probe_v2.py --url http://127.0.0.1:$PORT/v1/chat/completions --timeout 300 \
    --prompt-tokens 2048 --max-tokens 512 --concurrency ${2:-16} --workload code --quant iq3_xxs --seed v6p28w8_pp2d3_1797965629 --distinct-prompts --ignore-eos \
    --prewarm-prompts --require-all-cached --temperature 0.0 --label $1 --out-json $R/out/$1.json --dump-texts $R/out/$1.texts > $R/logs/$1.log 2>&1 & CL=$!
  wait $CL; local rc=$?; CL=""; say "SHORT16 $1 rc=$rc $(grep -oE "SYNC_B=.*" $R/logs/$1.log | tail -1 | cut -c1-300)"; }
more() { [ $(( ${DEADLINE:-9999999999} - $(date +%s) )) -gt $1 ]; }  # more than so many seconds are left
p_shared() { server shared $NEW $SB "${PP2[@]}" -- --slots 16 --context 409600 --kv-pool-tokens 507904 --reserve 0.8 --graphs 1 --prefix-cache 1 --prefix-cache-gib 64 --mtp $PACK/dspark_pinned || return 1
  # Another program's card memory during the load can take the room of the fast prompt path: 870 tok/s in place of 2,000.
  grep -q "prompt group off" $R/logs/shared.log && { say "prompt group off: no free card memory"; return 1; }
  # In the order of value: a stop for time or temperature takes the last ones.
  client 1100 shared $R/source.txt $R/out/shared.json 402500 900 16; local rc=$? n
  more 60 && short16 short16
  more 60 && client 300 stop $R/source.txt $R/out/stop.json 402500 280 16
  # For the API entry: the speeds at fewer streams, and one everyday question with the server's own sampling defaults.
  for n in 1 4 8; do more 60 && short16 short$n $n; done
  more 60 && client 50 chat - $R/out/chat.json
  end shared; return $rc; }
# The same bench on the build before the corrections of the order (31550374), for their cost.
p_before() { server before $NEW-before $NEW-before/xenithium-server "${PP2[@]}" -- --slots 16 --context 409600 --kv-pool-tokens 507904 --reserve 0.8 --graphs 1 --prefix-cache 1 --prefix-cache-gib 64 --mtp $PACK/dspark_pinned || return 1
  short16 before16; end before; }
p_max() { server max $NEW $SB "${TP8[@]}" -- --slots 1 --context 524224 --kv-pool-tokens 524224 --reserve 1.0 || return 1
  client 900 one $R/source.txt $R/out/max.json 523000 800; local rc=$?; end max; return $rc; }
say "START load=$(cut -d' ' -f1-3 /proc/loadavg) phases: $*"
ss -ltn | grep -q ":$PORT " && { say "port $PORT is in use"; finish 1; }
vram --free-check || { say "a card is not free: stop"; finish 11; }
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 300 ] || { say "less than 300 GiB of RAM free"; finish 1; }
health start
python3 -I $A/results/task789-deepseek-v6p24/wave8/parts/sampler.py $R/out/power_1hz.csv & PWR=$!
python3 -I $R/vram.py --cool 80 || finish 12
python3 -I $R/vram.py --guard $$ ${DIMM_LIMIT:-80} $R/out/dimm.csv $HOT & GUARD=$!  # 80 C: a clean stop; the board's limit is 84 C
# Files that another program pushed out of RAM: at most 60 s here, the load reads the rest. No time is lost when all are in RAM.
[ -f $R/prefetch.py ] && { timeout -k 5 75 python3 -I $R/prefetch.py 60 78 $(bash $R/files.sh) & CL=$!; wait $CL; CL=""; }
$OLD/xenithium-bake.v6p20-clean gguf-pack-ds41 --gguf $M/DeepSeek-V4.1-Flash-1214-GGUF-UD-IQ3_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf --out $PACK > $R/logs/pack.log 2>&1 || { say PACK_FAIL; finish 1; }
E=$M/DeepSeek-V4.1-Flash-1214-engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file; ln -sf $E $PACK/; mkdir -p $PACK/dspark_pinned
ln -sf $M/DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf $PACK/dspark_pinned/
bad=0
declare -A NEED=([gate]=3 [repeat]=6 [before]=4 [kld]=7 [one]=8 [shared]=8 [max]=8)  # minutes a phase may take; no start when less is left
for p in "$@"; do left=$(( (${DEADLINE:-$(( $(date +%s) + 4200 ))} - $(date +%s)) / 60 ))
  [ $left -ge ${NEED[$p]} ] || { say "phase $p needs ${NEED[$p]} min, $left min are left: not started"; bad=1; continue; }
  [ -e $R/SKIP.$p ] && { say "$p is left out (SKIP.$p)"; continue; }
  [ -e $R/DONE.$p ] && { say "$p is done already"; continue; }
  say "=== phase $p"; if p_$p; then touch $R/DONE.$p; say "PHASE_OK $p"; else say "PHASE_FAILED $p"; bad=1; stop_server; health "failed $p"; [[ $p = gate || $p = repeat ]] && break; fi; done
finish $bad
