#!/bin/bash
# launch.sh <stop time, e.g. "05:52"> <last start time, e.g. "05:35"> [phases]. Eastern time. NOT_BEFORE="05:00" is the first
# start time, RUN_MIN=23 the longest run in minutes. Waits in the queue of all locks (gpu.lock first) and then for free cards and memory modules below 74 C until the last start time, then runs detached. Without phases, the time left at the start sets the order.
# timeout is inside the locks and sends TERM: run.sh then stops the server cleanly (120 s at most).
R=$(cd "$(dirname "$0")" && pwd); cd "$R/../.." || exit 1  # the locks and the models are two folders up
export RUN_MIN R FIRST=$(TZ=America/New_York date -d "${NOT_BEFORE:-00:00}" +%s) LAST=$(TZ=America/New_York date -d "$2" +%s) DEADLINE=$(TZ=America/New_York date -d "$1" +%s); W=$(( $(TZ=America/New_York date -d "$2" +%s) - $(date +%s) )); shift 2
S=$(( DEADLINE - $(date +%s) )); [ $S -gt 600 ] && [ $S -lt 7200 ] && [ $W -gt 0 ] || { echo "times are wrong ($S s, $W s from now)"; exit 1; }
# GO=<file>: written after the end, with all locks free, repeat=ok, or repeat=fail if equal prompts gave different output.
# No file after a fault, a wrong cap, or a repeat test that did not end (the build can be wrong): then the next test must not start.
export T_START=$(date +%s)
setsid nohup bash -c '"$@"; rc=$?; echo "ended rc=$rc at $(date -u +%T) UTC"; [ -n "${GO:-}" ] || exit; case $rc in 3|4|8|137) exit;; esac
  python3 -I $R/client.py verdict - $R/out/repeat.json $T_START > $GO.new && [ -s $GO.new ] && mv $GO.new $GO && echo "signal $(cat $GO)"' signal \
  flock --no-fork -w $W gpu.lock flock --no-fork -w 300 gpu4.lock flock --no-fork -w 300 slot0.lock flock --no-fork -w 300 slot1.lock \
  flock --no-fork -w 300 slot2.lock flock --no-fork -w 300 slot3.lock bash -c '
  echo "locks held at $(date -u +%T) UTC"
  until [ $(date +%s) -ge $FIRST ] && python3 -I $R/vram.py --free-check && python3 -I $R/vram.py --cool 74; do [ $(date +%s) -lt $LAST ] || { echo "cards not free or memory modules too warm at the last start time: no start"; exit 1; }; sleep 3; done
  E=$(( $(date +%s) + ${RUN_MIN:-120} * 60 )); [ $E -ge $DEADLINE ] || DEADLINE=$E
  S=$(( DEADLINE - $(date +%s) )); [ $S -gt 600 ] || { echo "less than 10 minutes left: no start"; exit 1; }
  [ $# -gt 0 ] || { if [ $S -gt 2520 ]; then set -- gate kld one shared max; else set -- gate one shared kld max; fi; }
  exec timeout --foreground -k 200 $S bash $R/run.sh "$@"' ds400k "$@" > $R/launch.out 2>&1 < /dev/null &
echo "in the lock queue for $W s; stops at the latest in $S s; log: $R/run.log"
