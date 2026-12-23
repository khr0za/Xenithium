#!/usr/bin/env bash
# Installs or updates the service on this computer. It starts only core5-watch again. usage: install.sh [CONFIG]
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
CONFIG=${1:-$HOME/.config/core5-watch.json}
LOGS=$(python3 -c 'import json, os, sys; print(os.path.expanduser(json.load(open(sys.argv[1]))["dir"]))' "$CONFIG")
mkdir -p "$LOGS"
sed -e "s|@USER@|$USER|; s|@HERE@|$HERE|; s|@CONFIG@|$CONFIG|; s|@LOGS@|$LOGS|" "$HERE/core5-watch.service.in" | sudo tee /etc/systemd/system/core5-watch.service >/dev/null
printf '#!/bin/sh\nexec python3 -I %s --config %s "$@"\n' "$HERE/core5_watch.py" "$CONFIG" | sudo tee /usr/local/bin/core5-watch >/dev/null
sudo chmod 755 /usr/local/bin/core5-watch
sudo systemctl daemon-reload
sudo systemctl enable core5-watch
sudo systemctl restart core5-watch
