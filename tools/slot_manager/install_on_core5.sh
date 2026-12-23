#!/usr/bin/env bash
# Runs on core5, from serve-next/. Replaces serve/ and its service with this folder's version, and keeps the old one as serve-old-20261223/.
# usage: install_on_core5.sh check | install
set -euo pipefail
ROOT=/home/agents/asrock-llm
NEW=$ROOT/serve-next OLD=$ROOT/serve-old-20261223 LIVE=$ROOT/serve
UNIT=/etc/systemd/system/asrock-llm.service
bad=0
no() { echo "NO: $*"; bad=1; }
[ -e "$OLD" ] && no "$OLD exists"
[ "$(sha256sum <"$UNIT")" = "$(sha256sum <"$LIVE/asrock-llm.service")" ] || no "the unit file is not the one of serve/"
main=$(systemctl show asrock-llm -p MainPID --value)
key=$(cat ~/.config/asrock-llm/api.key)
curl -sf -m 5 -H "Authorization: Bearer $key" http://127.0.0.1:8000/v1/models | python3 -I -c '
import json, sys
bad = [m["id"] for m in json.load(sys.stdin)["data"] if m["state"] != "unloaded" or m["requests"]]
sys.exit(f"in use: {bad}" if bad else 0)' || no "a model is loaded or has requests"
echo "log of the service, without its own start lines:"
sudo journalctl -u asrock-llm --no-pager -o short-iso | grep -v 'systemd\[1\]\|dp4_router: managed' | tail -20 | cut -c1-300 || true
echo "open connections on port 8000:"
ss -tnpH state established '( sport = :8000 )'
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "$main" ] && continue
  if { tr '\0' '\n' <"$p/cmdline"; } 2>/dev/null | grep -q "^$LIVE/" || [[ $(readlink "$p/cwd" 2>/dev/null) = "$LIVE"* && $(readlink "$p/cwd") != "$NEW"* ]]; then
    no "PID $pid runs from serve/: $(tr '\0' ' ' <"$p/cmdline" | cut -c1-160)"
  fi
done
[ $bad = 0 ] && echo "check passed"
[ "${1:-check}" = install ] || exit $bad
[ $bad = 0 ] || exit 1

STAGE=$ROOT/serve-stage
mkdir "$STAGE"
tar c -C "$NEW" --exclude=logs --exclude=run-manager --exclude=__pycache__ --exclude='*_DONE' --exclude='*.jsonl' --exclude='part2.*' --exclude=install_on_core5.sh . | tar x -C "$STAGE"
sudo systemctl stop asrock-llm
mv "$LIVE" "$OLD" && mv "$STAGE" "$LIVE"  # Other scripts call serve/idle_power.sh, so the folder is away for an instant only.
cp "$LIVE/README" "$OLD/README"
sudo install -m 644 "$LIVE/asrock-llm.service" "$UNIT"
sudo systemctl daemon-reload
sudo systemctl enable --now asrock-llm
sleep 3
systemctl is-active asrock-llm; systemctl is-enabled asrock-llm
