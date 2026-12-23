#!/bin/bash
# The card run of Dec 24 without a person or a turn: reads the model files from 2:33 to 2:52 AM Eastern time, then starts launch.sh at 3:40.
# launch.sh waits for the locks, for free cards and for cool memory modules until 3:50. Safe to start again: a second one ends at once.
R=$(cd "$(dirname "$0")" && pwd); cd $R; M=$R/../../models; t() { TZ=America/New_York date -d "2026-12-24 $1" +%s; }; now() { date +%s; }
say() { echo "[$(TZ=America/New_York date '+%I:%M:%S %p %Z')] $*"; }
exec 9> night.lock; flock -n 9 || { echo "night.sh runs already"; exit 1; }
say "NIGHT_WAIT pid $$"
while [ $(now) -lt $(t 02:33) ]; do sleep 5; done
S=$(( $(t 02:52) - $(now) ))
if [ $S -gt 30 ]; then taskset -c 0-23 timeout -k 5 $((S + 5)) nice -n 10 python3 -I prefetch.py $S 74 $(bash $R/files.sh) 9>&-; say "NIGHT_READ_END rc=$?"; else say "too late for the read"; fi
while [ $(now) -lt $(t 03:39:50) ]; do sleep 2; done
[ $(now) -lt $(t 03:50) ] || { say "NIGHT_END too late for the start"; exit 1; }
GO=$R/../ds-store/GO_STORE NOT_BEFORE=03:40 ./launch.sh 04:01 03:50 repeat shared 9>&-; say "NIGHT_END launched"
