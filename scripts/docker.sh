#!/usr/bin/env bash
# Changed by khr0za.
# `docker compose` for this project (compose.yaml) with the host's ids and folders filled in:
#   scripts/docker.sh build | up -d server | up -d console | logs -f server | down | run --rm launch | run --rm tools CMD ...
# Sets XEN_UID / XEN_GID (you), XEN_RENDER_GID / XEN_VIDEO_GID (the groups of /dev/dri/renderD*), XEN_BUILD_REV (the
# checkout's `git describe`, the version the image reports), and mounts the folders
# of XEN_MODELS_DIR and XEN_MODEL (from the settings file and the model's settings file) when they lie outside $HOME
# (compose.yaml mounts $HOME itself). XEN_DOCKER_SOCKET=1 adds compose.docker-socket.yaml (the host's Docker socket for
# launch and tools, root-equivalent; read its header first) and sets XEN_DOCKER_GID (the socket's group). A variable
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
mkdir -p .cache build/launch

settings=server.env
[[ -n "${XEN_SETTINGS:-}" ]] && settings=${XEN_SETTINGS/#\/work\//}
# a key's value from env files (later files win), $HOME / ~ expanded
read_key() {
  local key=$1; shift
  env -i HOME="$HOME" bash -c 'k=$1; shift; for f; do [[ -f "$f" ]] && { set -a; source "$f" >/dev/null 2>&1; set +a; }; done
    v=${!k-}; printf "%s" "${v/#\~/$HOME}"' _ "$key" "$@"
}
model_env=$(read_key XEN_MODEL_ENV "$settings")
files=()
if [[ -n "$model_env" && "$model_env" != auto ]]; then
  [[ "$model_env" == */* || "$model_env" == *.env ]] || model_env=models/$model_env.env
  if [[ -f "$model_env" ]]; then files+=("$model_env"); else files+=("$(dirname "$model_env")/presets/$(basename "$model_env")"); fi
fi
files+=("$settings")
dirs=()
for key in XEN_MODELS_DIR XEN_MODEL XEN_DRAFTER_MODEL; do
  v=${!key:-$(read_key "$key" "${files[@]}")}
  [[ -z "$v" ]] && continue
  [[ $key == XEN_MODELS_DIR ]] || v=$(dirname "$v")
  v=$(readlink -f "$v" 2>/dev/null || echo "$v")
  [[ -d "$v" && "$v/" != "$HOME/"* ]] && dirs+=("$v")
done
if ((${#dirs[@]})); then
  over=.cache/compose.mounts.yaml
  {
    echo "# written by scripts/docker.sh: checkpoint folders outside \$HOME"
    echo "services:"
    for s in server console launch tools; do
      echo "  $s:"
      echo "    volumes:"
      printf '%s\n' "${dirs[@]}" | sort -u | while read -r d; do echo "      - \"$d:$d\""; done
    done
  } > "$over"
  compose+=(-f "$over")
fi
if [[ "${1:-}" == build ]]; then
  "${compose[@]}" "$@"
  docker tag blueshift:beta xenithium:beta  # the image's old name
  exit
fi
exec "${compose[@]}" "$@"
