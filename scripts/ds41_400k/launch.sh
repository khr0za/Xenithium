#!/bin/bash
# launch.sh <stop time, e.g. "05:53"> [phases]. Eastern time. Waits up to 5 minutes for both locks, then runs detached.
# timeout is inside the locks and sends TERM: run.sh then stops the server cleanly (120 s at most).
R=/home/agents/asrock-llm/results/ds400k; cd /home/agents/asrock-llm || exit 1
export DEADLINE=$(TZ=America/New_York date -d "$1" +%s); shift; S=$(( DEADLINE - $(date +%s) ))
[ $S -gt 600 ] && [ $S -lt 7200 ] || { echo "stop time is wrong ($S s from now)"; exit 1; }
[ $# -gt 0 ] || set -- gate kld one shared max
setsid nohup flock --no-fork -w 300 gpu.lock flock --no-fork -w 300 gpu4.lock timeout --foreground -k 200 $S bash $R/run.sh "$@" > $R/launch.out 2>&1 < /dev/null &
echo "started; stops at the latest in $S s; log: $R/run.log"
