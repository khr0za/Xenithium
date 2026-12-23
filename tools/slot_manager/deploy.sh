#!/usr/bin/env bash
# Puts files of this folder on the GPU computer and restarts the service there (see install.sh). It needs local.env.
# usage: deploy.sh FILE...     Copy the folder of the service first if you need a way back. A reservation stays.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./local.env
tar c "$@" local.env asrock-llm.service.in install.sh | ssh -o BatchMode=yes "$HOST" \
  "T=\$(mktemp -d) && tar x -C \$T && \$T/install.sh '$DEPLOY_TO'; R=\$?; rm -rf \$T; exit \$R"
