#!/usr/bin/env bash
# Changed by khr0za.
# Builds the web console: blueshift-launch with the browser app built in, and blueshift-server, which the console
# launches. One command, in build/ (the same tree as scripts/build-host.sh). docs/console.md is the guide.
#   scripts/build-console.sh               blueshift-launch + blueshift-server (the server's first build takes minutes)
#   scripts/build-console.sh --no-server   blueshift-launch only (the server is already built)
#   scripts/build-console.sh --yes         download Node.js without asking when none is found
# The app needs Node.js 20.19+ or 22.12+ at build time only (never at run time). The first of these is used:
#   XEN_NODE_DIR=DIR   a Node.js folder (DIR/bin/node and DIR/bin/npm)
#   node on PATH
#   .cache/node/current, the copy an earlier run of this script downloaded
# With none of them it offers to download the current Node.js 24 LTS build for linux-x64 from nodejs.org into
# .cache/node/ (checked against nodejs.org's SHASUMS256.txt), so nothing is installed system-wide.
set -euo pipefail
cd "$(dirname "$0")/.."

build_server=1
assume_yes=0
for a in "$@"; do
  case "$a" in
    --no-server) build_server=0 ;;
    --yes|-y) assume_yes=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "build-console: unknown argument $a (--no-server, --yes, --help)" >&2; exit 1 ;;
  esac
done

# The Node.js line downloaded when none is found, and where it goes (.cache/ is git-ignored).
node_release_url=https://nodejs.org/dist/latest-v24.x
node_cache=.cache/node

# 0 when the node binary $1 is a version vite accepts (^20.19.0 || >=22.12.0, its package.json "engines").
node_ok() {
  local v major minor
  v=$("$1" --version 2>/dev/null) || return 1
  v=${v#v}
  major=${v%%.*}
  minor=${v#*.}; minor=${minor%%.*}
  [[ $major =~ ^[0-9]+$ && $minor =~ ^[0-9]+$ ]] || return 1
  ((major == 20 && minor >= 19)) || ((major == 22 && minor >= 12)) || ((major >= 23))
}

# Prints the bin folder of a usable Node.js, or nothing.
find_node_bin() {
  local d
  for d in "${XEN_NODE_DIR:+$XEN_NODE_DIR/bin}" "$(dirname "$(command -v node 2>/dev/null || echo /nonexistent/node)")" \
           "$node_cache/current/bin"; do
    [[ -n $d && -x $d/node && -x $d/npm ]] && node_ok "$d/node" && { echo "$d"; return 0; }
  done
  return 0
}

download_node() {
  local arch sums file want got
  arch=$(uname -m)
  [[ $arch == x86_64 ]] || { echo "build-console: no Node.js download for $arch here; install Node.js 22.12+ and run again" >&2; exit 1; }
  command -v curl >/dev/null || { echo "build-console: curl is missing (sudo apt install curl), or install Node.js 22.12+ yourself" >&2; exit 1; }
  mkdir -p "$node_cache"
  sums=$(curl -fsSL "$node_release_url/SHASUMS256.txt") || { echo "build-console: cannot reach $node_release_url (offline?); install Node.js 22.12+ and run again" >&2; exit 1; }
  file=$(awk '/ node-v[0-9.]+-linux-x64\.tar\.xz$/ {print $2; exit}' <<<"$sums")
  want=$(awk -v f="$file" '$2 == f {print $1}' <<<"$sums")
  [[ -n $file && -n $want ]] || { echo "build-console: $node_release_url/SHASUMS256.txt names no linux-x64 build" >&2; exit 1; }
  echo "build-console: downloading $file into $node_cache/"
  curl -fL --progress-bar -o "$node_cache/$file.part" "$node_release_url/$file"
  got=$(sha256sum "$node_cache/$file.part" | awk '{print $1}')
  if [[ $got != "$want" ]]; then
    rm -f "$node_cache/$file.part"
    echo "build-console: $file does not match its SHA-256 ($got, expected $want); nothing kept, try again" >&2
    exit 1
  fi
  mv "$node_cache/$file.part" "$node_cache/$file"
  tar -xJf "$node_cache/$file" -C "$node_cache"
  rm -f "$node_cache/$file"
  ln -sfn "${file%.tar.xz}" "$node_cache/current"
}

node_bin=$(find_node_bin)
if [[ -z $node_bin ]]; then
  echo "build-console: no Node.js 20.19+ / 22.12+ found (it builds the console's app; it is not needed to run it)."
  if ((!assume_yes)); then
    if [[ -t 0 ]]; then
      read -r -p "Download Node.js 24 LTS from nodejs.org into $node_cache/ (nothing installed system-wide)? [Y/n] " answer
      [[ -z $answer || $answer =~ ^[Yy] ]] || { echo "build-console: install Node.js 22.12+ (or set XEN_NODE_DIR) and run again" >&2; exit 1; }
    else
      echo "build-console: run with --yes to download it, or install Node.js 22.12+ (or set XEN_NODE_DIR)" >&2
      exit 1
    fi
  fi
  download_node
  node_bin=$(find_node_bin)
  [[ -n $node_bin ]] || { echo "build-console: the downloaded Node.js does not run here" >&2; exit 1; }
fi
echo "build-console: Node.js $("$node_bin/node" --version) from $node_bin"

if ! command -v icpx >/dev/null; then
  # shellcheck disable=SC1091
  source scripts/oneapi-env.sh
fi
# Configure, or point an existing build/ at this Node.js (a build/ configured without one embeds the placeholder page).
cmake_args=(-DXENITHIUM_CONSOLE=ON "-DXENITHIUM_NPM=$node_bin/npm" "-DXENITHIUM_NODE=$node_bin/node")
if [[ -f build/CMakeCache.txt ]]; then
  cmake -S . -B build "${cmake_args[@]}" >/dev/null
else
  cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release "${cmake_args[@]}"
fi

targets=(blueshift-launch)
((build_server)) && targets+=(blueshift-server)
for t in "${targets[@]}"; do
  echo "build-console: building $t"
  cmake --build build -j "$(nproc)" --target "$t"
done

echo
echo "build-console: done. Start the console with:  scripts/console.sh start"
echo "               then open http://127.0.0.1:8800/   (docs/console.md has the rest)"
