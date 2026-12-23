#!/bin/bash
# Puts the DeepSeek 400K run in the lock queue of core5, starts it again if a card is not free, waits for its end.
C="ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 agents@192.168.1.48"; R=/home/agents/asrock-llm/results/ds400k
say() { echo "[$(TZ=America/New_York date '+%I:%M:%S %p')] $*"; }
state() { $C "pgrep -f '^bash $R/run.sh' >/dev/null && echo run || { pgrep -f '^flock .*gpu4?.lock.* ds400k' >/dev/null && echo queue || echo down; }" 2>/dev/null; }  # empty: no answer
last=$(TZ=America/New_York date -d 05:35 +%s); prev=""; beat=$(date +%s)
while :; do
  st=$(state); n=$(date +%s)
  [ -z "$st" ] || [ "$st" = "$prev" ] || { say "state: $st"; [ "$st" != down ] || [ -z "$prev" ] || $C "tail -n 4 $R/run.log; tail -n 2 $R/launch.out" | cut -c1-300; }
  if [ "$st" = down ]; then
    if [ -z "$prev" ] || $C "tail -n 5 $R/run.log | grep -q 'a card is not free'"; then
      [ $n -lt $last ] || { say "no free cards before 5:35 AM EST"; break; }
      [ -z "$prev" ] || sleep 20
      $C "$R/launch.sh 05:52 05:35"; sleep 2; prev=down; st=$(state); [ "$st" != down ] || { say "the start failed"; $C "cat $R/launch.out"; break; }
      say "state: $st"
    else break; fi
  fi
  [ -z "$st" ] || prev=$st
  [ $((n-beat)) -lt 300 ] || { beat=$n; say "$st: $($C "tail -n 1 $R/run.log" | cut -c1-200)"; }
  sleep 10
done
say "end"
coordinator message cbf469be-cc2c-4632-bb91-9149a4711734 "DeepSeek 400K test: my server is stopped and I hold no lock. Another session can hold gpu.lock or gpu4.lock now, so check both."
