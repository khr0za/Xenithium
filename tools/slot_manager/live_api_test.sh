#!/usr/bin/env bash
# Runs live_api_test.py on the GPU computer with the GPU locks held until every model server is gone.
# usage: live_api_test.sh UNTIL [live_api_test.py options]     UNTIL: end time in New York, for example 05:55, or +20 for 20 minutes after it gets the locks. env: WAIT_S=300, NO_LOCK=1 for --mock, or if the caller holds the locks
set -uo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
ROOT=$(dirname "$HERE")
if [ -z "${LIVE_LOCKED:-}" ] && [ -z "${NO_LOCK:-}" ]; then
  export LIVE_LOCKED=1
  LOCKS=()
  for l in slot0 slot1 slot2 slot3 gpu4 gpu; do LOCKS+=(flock --no-fork -w "${WAIT_S:-300}" -E 75 $ROOT/$l.lock); done
  exec "${LOCKS[@]}" "$0" "$@"
fi
case $1 in +*) END=$(date -d "$1 minutes" +%s) ;; *) END=$(TZ=America/New_York date -d "$1" +%s) ;; esac; shift
LEFT=$((END - $(date +%s)))
[ $LEFT -gt 90 ] || { echo "only $LEFT s are left"; exit 1; }
# The test stops its servers 60 s before the end. If it hangs, timeout stops it, and stop_dp4.sh stops what is left.
timeout -k 20 $((LEFT - 20)) taskset -c 0-23,48-71,96-119,144-167 python3 -u "$HERE/live_api_test.py" --end $((END - 60)) "$@"
CODE=$?
"$HERE/stop_dp4.sh" "$HERE/run-manager"
echo "$(TZ=America/New_York date '+%I:%M:%S %p %Z') exit $CODE"
exit $CODE
