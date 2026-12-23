#!/usr/bin/env bash
# The live test of slot 0 after the KLD queue of eeedc46f. PART2_DONE appears at its end, also after a failure. One use on Dec 23, 2026.
# env for a dry run: NOT_BEFORE, QUEUE_LOCK, DONE, EXTRA
cd "$(dirname "$(readlink -f "$0")")"
DONE=${DONE:-$PWD/PART2_DONE}
rm -f "$DONE"
trap 'echo "$(TZ=America/New_York date "+%I:%M:%S %p %Z") part 2 ended, code $?" | tee "$DONE"' EXIT
T=$(date -d "${NOT_BEFORE:-2026-12-23 11:00:00 UTC}" +%s)
while [ "$(date +%s)" -lt "$T" ]; do sleep 5; done
Q=${QUEUE_LOCK:-/home/agents/asrock-llm/results/kvkld/all.lock}
echo "waits for the queue that holds $Q"
flock -w 7200 "$Q" true || echo "the queue still runs after 2 hours"
echo "$(TZ=America/New_York date '+%I:%M:%S %p %Z') the queue is over"
NO_CARD4=1 WAIT_S=3600 ./live_api_test.sh +20 --only 0 --steps session,queue,confirm,drafter,models,unload $EXTRA
