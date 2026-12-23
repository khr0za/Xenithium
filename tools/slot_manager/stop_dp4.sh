#!/usr/bin/env bash
# usage: stop_dp4.sh [RUN_DIR]. Stops only the processes with a PID file in RUN_DIR, by PID and process start time.
# launch_dp4.sh writes its PID files to run/ (the default), and the slot manager to run-manager/.
set -uo pipefail
RUN=${1:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/run}
status=0

same_process() { [ "$(awk '{print $22}' "/proc/$1/stat" 2>/dev/null)" = "$2" ]; }

for f in "$RUN"/router.pid "$RUN"/replica_*.pid; do
  [ -f "$f" ] || continue
  read -r pid started <"$f"
  name=$(basename "$f" .pid)
  if same_process "$pid" "$started"; then
    kill -TERM "$pid"
    for _ in $(seq 60); do same_process "$pid" "$started" || break; sleep 1; done
    if same_process "$pid" "$started"; then
      kill -KILL "$pid"
      sleep 2
    fi
    if same_process "$pid" "$started"; then
      echo "$name PID $pid did not exit. Its PID file stays." >&2
      status=1
      continue
    fi
    echo "stopped $name (PID $pid)"
  else
    echo "$name (PID $pid) was not running"
  fi
  rm -f "$f"
done

if [ -f "$RUN/clock.prev" ] && [ "$status" = 0 ]; then
  while read -r file mhz; do echo "$mhz" | sudo -n tee "$file" >/dev/null || status=1; done <"$RUN/clock.prev"
  [ "$status" != 0 ] || rm -f "$RUN/clock.prev"
fi
exit $status
