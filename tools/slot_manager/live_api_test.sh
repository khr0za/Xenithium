#!/usr/bin/env bash
# Runs live_api_test.py on core5 with the GPU locks held until every model server is gone.
# usage: live_api_test.sh UNTIL [live_api_test.py options]     UNTIL: end time in New York, for example 05:55. env: WAIT_S=300, NO_LOCK=1 for --mock
set -uo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
ROOT=/home/agents/asrock-llm
if [ -z "${LIVE_LOCKED:-}" ] && [ -z "${NO_LOCK:-}" ]; then
  export LIVE_LOCKED=1
  exec flock --no-fork -w "${WAIT_S:-300}" -E 75 $ROOT/gpu.lock flock --no-fork -w "${WAIT_S:-300}" -E 75 $ROOT/gpu4.lock "$0" "$@"
fi
END=$(TZ=America/New_York date -d "$1" +%s); shift
LEFT=$((END - $(date +%s)))
[ $LEFT -gt 90 ] || { echo "only $LEFT s are left"; exit 1; }
# The test stops its servers 60 s before the end. If it hangs, timeout stops it, and stop_dp4.sh stops what is left.
timeout -k 20 $((LEFT - 20)) taskset -c 0-23,48-71,96-119,144-167 python3 -u "$HERE/live_api_test.py" --end $((END - 60)) "$@"
CODE=$?
"$HERE/stop_dp4.sh" "$HERE/run-manager"
echo "$(TZ=America/New_York date '+%I:%M:%S %p %Z') exit $CODE"
exit $CODE
