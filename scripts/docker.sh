#!/usr/bin/env bash
# Changed by khr0za.
# `docker compose` for this project (compose.yaml) with the host's ids and folders filled in:
#   scripts/docker.sh build | up -d server | up -d console | logs -f server | down | run --rm launch | run --rm tools CMD ...
# Sets XEN_UID / XEN_GID (you), XEN_RENDER_GID / XEN_VIDEO_GID (the groups of /dev/dri/renderD*), XEN_BUILD_REV (the
# checkout's `git describe`, the version the image reports), and mounts the folders of XEN_MODELS_DIR, XEN_MODEL and
# XEN_DRAFTER_MODEL (from the settings file and the model's settings file) that a service's home-folder mount leaves
# out: outside $HOME, or for the server outside XEN_CHECKPOINTS (read only there). XEN_DOCKER_SOCKET=1 adds
# compose.docker-socket.yaml (the host's Docker socket for launch and tools, root-equivalent; read its header first)
# and sets XEN_DOCKER_GID (the socket's group). A variable
# already set in the shell wins. Settings file: XEN_SETTINGS (a path inside the container, /work/... = this folder) or
# ./server.env.
set -euo pipefail
cd "$(dirname "$0")/.."
export XEN_UID=${XEN_UID:-$(id -u)} XEN_GID=${XEN_GID:-$(id -g)}
render=$(ls /dev/dri/renderD* 2>/dev/null | head -1 || true)
export XEN_RENDER_GID=${XEN_RENDER_GID:-$( [[ -n "$render" ]] && stat -c %g "$render" || getent group render | cut -d: -f3)}
export XEN_VIDEO_GID=${XEN_VIDEO_GID:-$(getent group video | cut -d: -f3)}
# the version the image's server reports (GET /version): the build context has no .git, so it is read here
export XEN_BUILD_REV=${XEN_BUILD_REV:-$(git describe --always --dirty 2>/dev/null || true)}
compose=(docker compose -f compose.yaml)
case ${XEN_DOCKER_SOCKET:-0} in
  0) ;;
  1)
    export XEN_DOCKER_GID=${XEN_DOCKER_GID:-$(stat -c %g /var/run/docker.sock 2>/dev/null || getent group docker | cut -d: -f3)}
    compose+=(-f compose.docker-socket.yaml) ;;
  *) echo "docker.sh: XEN_DOCKER_SOCKET=$XEN_DOCKER_SOCKET: use 1 (the host's Docker socket for launch and tools) or 0" >&2; exit 1 ;;
esac
# folders the containers write to: created here, so Docker does not create them owned by root
mkdir -p .cache build/launch "${XDG_STATE_HOME:-$HOME/.local/state}/xenithium"
chmod 700 build/launch  # launch settings, plans and logs: this account's alone (the containers run as it)

settings=server.env
[[ -n "${XEN_SETTINGS:-}" ]] && settings=${XEN_SETTINGS/#\/work\//}
# a key's value from settings files (later files win), read and never run
source scripts/env-file.sh
model_env=$(env_file_value XEN_MODEL_ENV "$settings")
files=()
if [[ -n "$model_env" && "$model_env" != auto ]]; then
  [[ "$model_env" == */* || "$model_env" == *.env ]] || model_env=models/$model_env.env
  if [[ -f "$model_env" ]]; then files+=("$model_env"); else files+=("$(dirname "$model_env")/presets/$(basename "$model_env")"); fi
fi
files+=("$settings")
# the checkpoint folders a service does not see through its home-folder mount: outside $HOME for console, launch and
# tools; outside XEN_CHECKPOINTS (default $HOME) for the server, read only
checkpoints=$(readlink -f "${XEN_CHECKPOINTS:-$HOME}" 2>/dev/null || echo "${XEN_CHECKPOINTS:-$HOME}")
dirs=() server_dirs=()
for key in XEN_MODELS_DIR XEN_MODEL XEN_DRAFTER_MODEL; do
  v=${!key:-$(env_file_value "$key" "${files[@]}")}
  [[ -z "$v" ]] && continue
  [[ $key == XEN_MODELS_DIR ]] || v=$(dirname "$v")
  v=$(readlink -f "$v" 2>/dev/null || echo "$v")
  [[ -d "$v" ]] || continue
  [[ "$v/" != "$HOME/"* ]] && dirs+=("$v")
  [[ "$v/" != "${checkpoints%/}/"* ]] && server_dirs+=("$v")
done
# one service's extra mounts: `mounts SERVICE SUFFIX DIR...`
mounts() {
  local service=$1 suffix=$2
  shift 2
  echo "  $service:"
  echo "    volumes:"
  printf '%s\n' "$@" | sort -u | while read -r d; do echo "      - \"$d:$d$suffix\""; done
}
if ((${#dirs[@]} + ${#server_dirs[@]})); then
  over=.cache/compose.mounts.yaml
  {
    echo "# written by scripts/docker.sh: checkpoint folders the home-folder mounts leave out"
    echo "services:"
    ((${#server_dirs[@]})) && mounts server :ro "${server_dirs[@]}"
    if ((${#dirs[@]})); then
      for s in console launch tools; do mounts "$s" "" "${dirs[@]}"; done
    fi
  } > "$over"
  compose+=(-f "$over")
fi
if [[ "${1:-}" == build ]]; then
  "${compose[@]}" "$@"
  docker tag blueshift:beta xenithium:beta  # the image's old name
  exit
fi
exec "${compose[@]}" "$@"
