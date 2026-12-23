#!/usr/bin/env bash
# Puts files of this folder on the live service of core5 and restarts it, only if no model is loaded and no request waits.
# usage: deploy_core5.sh FILE...     Copy serve/ first if you need a way back. A reservation stays.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
tar c "$@" | ssh -o BatchMode=yes "${CORE5:-agents@192.168.1.48}" 'set -e; cd /home/agents/asrock-llm
curl -sf -m 5 -H @<(printf "Authorization: Bearer %s" "$(cat ~/.config/asrock-llm/api.key)") http://127.0.0.1:8000/manager/state | python3 -I -c "
import json, sys
s = json.load(sys.stdin)
sys.exit(\"a model is loaded or a request waits: nothing changed\" if s[\"queue\"] or any(x[\"model\"] for x in s[\"slots\"]) else 0)"
tar x -p -C serve
sudo install -m 644 serve/asrock-llm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl restart asrock-llm
sleep 3; systemctl is-active asrock-llm; cat serve/run-manager/reserved.json'
