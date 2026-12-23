#!/usr/bin/env bash
# Changed by khr0za.
# Starts the interactive launcher (build it first: scripts/build-host.sh blueshift-launch).
# Pick a model, edit the server.env settings, launch blueshift-server and watch it; docs/launcher.md.
# Arguments go to the launcher (--env FILE, --models DIR, --check, --help).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x build/blueshift-launch ]]; then
  echo "launch: build/blueshift-launch missing; run scripts/build-host.sh blueshift-launch" >&2
  exit 1
fi
exec ./build/blueshift-launch "$@"
