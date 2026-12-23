#!/usr/bin/env bash
# Starts the slot manager in the foreground, on loopback, the LAN and the tailnet only.
# usage: start_manager.sh [MODELS_JSON]     env: PORT=8000 KEY_FILE (default: the one of local.env, else api.key in this folder)
set -euo pipefail
SERVE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
MODELS=${1:-$SERVE/models.json}
CALLER=${KEY_FILE:-}
[ ! -f "$SERVE/local.env" ] || . "$SERVE/local.env"
export OWNER_KEY_SHA256=${OWNER_KEY_SHA256:-}  # From local.env: without it, nobody can take cards back from a hold.
KEY_FILE=${CALLER:-${KEY_FILE:-$SERVE/api.key}}
if [ ! -s "$KEY_FILE" ]; then
  (umask 077; mkdir -p "$(dirname "$KEY_FILE")"; openssl rand -hex 32 >"$KEY_FILE")
  echo "made a new API key in $KEY_FILE"
fi
[ ! -f /opt/intel/oneapi/setvars.sh ] || { set +eu; source /opt/intel/oneapi/setvars.sh >/dev/null; set -eu; }
exec python3 "$SERVE/dp4_router.py" --manage "$MODELS" --api-key-file "$KEY_FILE" --port "${PORT:-8000}"
