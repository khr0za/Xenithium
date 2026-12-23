#!/usr/bin/env bash
# The live test on slot 0 (cards 0 and 1). PART2_DONE appears at its end, also after a failure. One use on Dec 23, 2026.
# It holds slot0.lock alone and shares gpu.lock with finish20.sh, which uses cards 2, 3, 6 and 7.
cd "$(dirname "$(readlink -f "$0")")"
ROOT=${ROOT:-/home/agents/asrock-llm}
DONE=$PWD/${DONE:-PART2_DONE}
now() { TZ=America/New_York date '+%I:%M:%S %p %Z'; }
rm -f "$DONE"
trap 'c=$?; echo "$(now) part 2 ended, code $c" | tee "$DONE"' EXIT
exec 7>>$ROOT/slot0.lock 8<$ROOT/gpu.lock
flock -w 3600 7 || { echo "$(now) no slot0.lock"; exit 75; }
flock -s -w 3600 8 || { echo "$(now) no gpu.lock"; exit 75; }
echo "$(now) has slot0.lock, and shares gpu.lock"
# Prints why slot 0 is not free yet.
busy() {
  pgrep -af 'asrock-llm/serve/dp4_router.py|start_manager.sh' | cut -c1-90
  ss -ltnH 'sport = :8000' | head -1
  python3 -I -B - <<'PY'
import glob, os
cards = [os.path.realpath("/dev/dri/by-path/pci-0000:%s:00.0-render" % b) for b in ("03", "07")]
for link in glob.glob("/proc/[0-9]*/fd/*"):
    try:
        if os.readlink(link) not in cards: continue
        info = dict(l.split(":", 1) for l in open(link.replace("/fd/", "/fdinfo/")) if ":" in l)
        if int(info["drm-resident-vram0"].split()[0]) > 65536: print("card held by PID", link.split("/")[2])
    except (OSError, KeyError): pass
PY
}
CLEAR=0 GIVE_UP=$(($(date +%s) + 5400)) SAID=
while [ $CLEAR -lt "${CLEAR_S:-60}" ]; do
  WHY=$(busy)
  if [ -n "$WHY" ]; then CLEAR=0; else CLEAR=$((CLEAR + 5)); fi
  [ "$WHY" = "$SAID" ] || { echo "$(now) waits for: ${WHY:-60 s without a program}"; SAID=$WHY; }
  [ "$(date +%s)" -lt $GIVE_UP ] || { echo "$(now) cards 0 and 1 did not get free in 90 minutes"; exit 76; }
  sleep 5
done
echo "$(now) cards 0 and 1 are empty"
NO_LOCK=1 ./live_api_test.sh +20 --only 0 --steps ${STEPS:-session,queue,confirm,drafter,models,unload} $EXTRA
