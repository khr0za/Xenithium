#!/usr/bin/env bash
# deploy.sh runs this on the GPU computer, from a folder with the new files. usage: install.sh SERVE_FOLDER
# It changes nothing if a model is loaded or a request waits. Then it copies the files, writes the unit file and restarts the service.
set -euo pipefail
NEW=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SERVE=$1
. "$NEW/local.env"
curl -sf -m 5 -H @<(printf 'Authorization: Bearer %s' "$(cat "$KEY_FILE")") http://127.0.0.1:8000/manager/state | python3 -I -c '
import json, sys
s = json.load(sys.stdin)
sys.exit("a model is loaded or a request waits: nothing changed" if s["queue"] or any(x["model"] for x in s["slots"]) else 0)'
cp -a "$NEW/." "$SERVE/"
rm -f "$SERVE/asrock-llm.service"
UNIT=$(<"$SERVE/asrock-llm.service.in")
UNIT=${UNIT//@SERVE@/$SERVE}; UNIT=${UNIT//@RUN_USER@/$RUN_USER}; UNIT=${UNIT//@AFTER@/$AFTER}; UNIT=${UNIT//@NOTE@/$NOTE}
sudo tee /etc/systemd/system/asrock-llm.service <<<"$UNIT" >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable asrock-llm
sudo systemctl restart asrock-llm
sleep 3
systemctl is-active asrock-llm
echo "reserved: $(cat "$SERVE/run-manager/reserved.json" 2>/dev/null)"
