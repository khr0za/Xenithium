#!/usr/bin/env bash
# Starts the slot manager in the foreground, on loopback, the LAN and the tailnet only.
# usage: start_manager.sh [MODELS_JSON]     env: PORT=8000 KEY_FILE=~/.config/asrock-llm/api.key
set -euo pipefail
SERVE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
MODELS=${1:-$SERVE/models.json}
KEY_FILE=${KEY_FILE:-$HOME/.config/asrock-llm/api.key}
if [ ! -s "$KEY_FILE" ]; then
  (umask 077; mkdir -p "$(dirname "$KEY_FILE")"; openssl rand -hex 32 >"$KEY_FILE")
  echo "made a new API key in $KEY_FILE"
fi
[ ! -f /opt/intel/oneapi/setvars.sh ] || { set +eu; source /opt/intel/oneapi/setvars.sh >/dev/null; set -eu; }
exec python3 "$SERVE/dp4_router.py" --manage "$MODELS" --api-key-file "$KEY_FILE" --port "${PORT:-8000}"
