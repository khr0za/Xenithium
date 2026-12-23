#!/usr/bin/env bash
# deploy.sh runs this on the GPU computer, from a folder with the new files. usage: install.sh SERVE_FOLDER
# It changes nothing if a model is loaded or a request waits. Then it copies the files, writes the unit file and restarts the service.
set -euo pipefail
NEW=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SERVE=$1
. "$NEW/local.env"
if [ -z "${SERVICE:-}" ]; then
  unit=$(grep -lF -- "$SERVE/" /etc/systemd/system/*.service 2>/dev/null | head -1) || true  # the service that runs from this folder now
  echo "nothing changed: local.env has no SERVICE. Add this line to the local.env beside deploy.sh:" >&2
  echo "SERVICE=\"$(basename "${unit:-llm-slots}" .service)\"" >&2; exit 1
fi
curl -sf -m 5 -H @<(printf 'Authorization: Bearer %s' "$(cat "$KEY_FILE")") http://127.0.0.1:8000/manager/state | python3 -I -c '
import json, sys
s = json.load(sys.stdin)
sys.exit("a model is loaded or a request waits: nothing changed" if s["queue"] or any(x["model"] for x in s["slots"]) else 0)'
cp -a "$NEW/." "$SERVE/"
rm -f "$SERVE/$SERVICE.service"
UNIT=$(<"$SERVE/llm-slots.service.in")
UNIT=${UNIT//@SERVE@/$SERVE}; UNIT=${UNIT//@RUN_USER@/$RUN_USER}; UNIT=${UNIT//@AFTER@/$AFTER}; UNIT=${UNIT//@NOTE@/$NOTE}
sudo tee "/etc/systemd/system/$SERVICE.service" <<<"$UNIT" >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE"
sudo systemctl restart "$SERVICE"
sleep 3
systemctl is-active "$SERVICE"
echo "reserved: $(cat "$SERVE/run-manager/reserved.json" 2>/dev/null)"
