#!/usr/bin/env bash
# Installs the engine's system packages on Ubuntu 26.04 (the release it is built and tested on). Needs root (runs apt
# through sudo when not root). docker/Dockerfile runs the same script, so the image and a host install get the same set.
#   scripts/install-deps.sh            build + run: oneAPI 2026.2 DPC++ compiler, oneDNN, Level Zero, GPU driver, cmake, ffmpeg
#   scripts/install-deps.sh --runtime  run only: the SYCL runtime, oneDNN, Level Zero, GPU driver, ffmpeg (no compiler)
# Adds two apt sources when they are not configured yet (keys from docker/keys/, checked by sha256): Intel's oneAPI
# repository (compiler, SYCL runtime, oneDNN 3.13.2) and the kobuk-team intel-graphics PPA (Level Zero loader + GPU
# user-mode driver).
# Versions are locked: docker/deps.lock names the tested version of every package these two sources provide (the
# compiler and what it depends on, the SYCL runtime, oneDNN, the Level Zero loader, the GPU user-mode driver and its
# compiler libraries). They are written as apt pins (/etc/apt/preferences.d/xenithium-deps.pref), so a package apt pulls
# in as a dependency gets its tested version too, and a later `apt upgrade` leaves all of them alone. The PPA's index
# keeps only its newest build of a package; a locked build that has left the index is fetched from the PPA's file store
# as a .deb file and checked against the sha256 in the lock. Packages of Ubuntu's own archive (cmake, ffmpeg, ...) are
# not locked.
#   XEN_DEPS=latest       the two sources' newest versions instead, and no pins (not what the engine is tested with)
#   XEN_DEPS_DEBS=DIR     a folder holding the locked PPA .deb files: taken from there instead of the network
#   XEN_DEPS_MIRROR=URL   a mirror of those files, tried before the PPA's file store
#   XEN_DEPS_STRICT=1     fail when an installed oneAPI / GPU-stack package has no line in the lock (the image build sets it)
set -euo pipefail
cd "$(dirname "$0")/.."
mode=build
case "${1:-}" in
  "") ;;
  --runtime) mode=runtime ;;
  -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
  *) echo "install-deps: unknown argument $1 (--runtime or nothing)" >&2; exit 1 ;;
esac
deps=${XEN_DEPS:-locked}
[[ $deps == locked || $deps == latest ]] || { echo "install-deps: XEN_DEPS=$deps (locked or latest)" >&2; exit 1; }
lock=docker/deps.lock
pins=/etc/apt/preferences.d/xenithium-deps.pref
ppa_files='https://launchpad.net/~kobuk-team/+archive/ubuntu/intel-graphics/+files'
ONEAPI_KEY_SHA256=db932ba032a71f732dc415eef5f4f185fc7ae768487d7a357bc2772746b6c48c
GRAPHICS_KEY_SHA256=42502b2402f28f3ed5a66bef8c29618f16bdb6e8f5a706eeef1ddcae49c56955
sudo=""
[[ $(id -u) == 0 ]] || sudo=sudo
export DEBIAN_FRONTEND=noninteractive

. /etc/os-release
[[ "${VERSION_ID:-}" == 26.04 ]] || echo "install-deps: tested on Ubuntu 26.04, this is ${PRETTY_NAME:-unknown}; continuing" >&2

# The lock: "package version [sha256 of its .deb]" per line. The sha256 marks a PPA package (fetched as a file once its
# build has left the index).
declare -A want=() sum=()
if [[ $deps == locked ]]; then
  [[ -f $lock ]] || { echo "install-deps: $lock not found" >&2; exit 1; }
  while read -r name version sha _; do
    [[ -z $name || $name == \#* ]] && continue
    want[$name]=$version
    sum[$name]=${sha:-}
  done < "$lock"
fi

$sudo apt-get update -q
$sudo apt-get install -y -q --no-install-recommends ca-certificates gnupg curl

# A source already configured (any file under /etc/apt) is left alone: a second entry with another keyring is an apt error.
configured() { grep -rqs -- "$1" /etc/apt/sources.list /etc/apt/sources.list.d/; }
add_source() {  # key file, its sha256, keyring name, list name, deb line ({KEYRING} = the keyring path)
  local key=$1 sum=$2 ring=/usr/share/keyrings/$3.gpg list=/etc/apt/sources.list.d/$4.list line=$5
  echo "$sum  $key" | sha256sum -c --quiet - || { echo "install-deps: $key does not match its sha256" >&2; exit 1; }
  gpg --dearmor < "$key" | $sudo tee "$ring" > /dev/null
  echo "${line//\{KEYRING\}/$ring}" | $sudo tee "$list" > /dev/null
  echo "install-deps: added $list"
}
added=0
if ! configured apt.repos.intel.com/oneapi; then
  add_source docker/keys/oneapi.pub "$ONEAPI_KEY_SHA256" oneapi-archive-keyring oneapi \
    "deb [signed-by={KEYRING}] https://apt.repos.intel.com/oneapi all main"
  added=1
fi
if ! configured kobuk-team/intel-graphics; then
  add_source docker/keys/intel-graphics.asc "$GRAPHICS_KEY_SHA256" intel-graphics intel-graphics \
    "deb [signed-by={KEYRING}] https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu ${VERSION_CODENAME} main"
  added=1
fi
((added)) && $sudo apt-get update -q

# The pins: priority 1001 holds a package at its locked version against newer ones in the index, for the packages
# named below and for everything they depend on.
if [[ $deps == locked ]]; then
  for name in $(printf '%s\n' "${!want[@]}" | sort); do
    printf 'Explanation: scripts/install-deps.sh, from docker/deps.lock: the version the engine is tested with.\n'
    printf 'Explanation: Delete this file to let apt upgrade these packages again.\n'
    printf 'Package: %s\nPin: version %s\nPin-Priority: 1001\n\n' "$name" "${want[$name]}"
  done | $sudo tee "$pins" > /dev/null
else
  $sudo rm -f "$pins"
  echo "install-deps: XEN_DEPS=latest: the sources' newest versions, not the tested ones" >&2
fi

# Level Zero loader + the GPU user-mode driver with the compiler libraries it loads (libigc2, libigdfcl2) and its memory
# library (libigdgmm12): named here, not left to apt as dependencies, so a locked build can come from a file;
# intel-opencl-icd: oneDNN builds its GPU kernels through the card's OpenCL device (without it every oneDNN GPU primitive
# fails: "OpenCL device not found"); hwloc / numa: the SYCL Level Zero adapter loads them; procps: pgrep
# (start-server.sh, the launcher); ffmpeg: video input.
common=(libze1 libze-intel-gpu1 intel-opencl-icd libigc2 libigdfcl2 libigdgmm12 libhwloc15 libnuma1 procps curl ffmpeg)
if [[ $mode == runtime ]]; then
  pkgs=(intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2 intel-oneapi-dnnl-2026.1 "${common[@]}")
else
  pkgs=(intel-oneapi-compiler-dpcpp-cpp-2026.2 intel-oneapi-dnnl-devel-2026.1 intel-ocloc libze-dev
        build-essential cmake ninja-build git pkg-config "${common[@]}")
fi

in_index() {
  local versions
  versions=$(apt-cache madison "$1" 2>/dev/null | awk -F'|' '{gsub(/ /, "", $2); print $2}')
  grep -qxF "$2" <<< "$versions"
}
# empty when the package is not installed
installed_version() { { dpkg-query -W -f='${db:Status-Abbrev}${Version}' "$1" 2>/dev/null || true; } | sed -n 's/^ii //p'; }

# A locked PPA build that is neither installed nor in the index any more comes as a .deb file, checked against the
# lock's sha256. Where from, in order: a folder that holds the files (XEN_DEPS_DEBS=DIR), a mirror of them
# (XEN_DEPS_MIRROR=URL, the file name is appended), the PPA's file store.
debs=$(mktemp -d)
trap 'rm -rf "$debs"' EXIT
chmod 755 "$debs"
fetch_deb() {  # file name
  local file=$1 base
  if [[ -n ${XEN_DEPS_DEBS:-} && -f $XEN_DEPS_DEBS/$file ]]; then
    cp "$XEN_DEPS_DEBS/$file" "$debs/$file"
    return
  fi
  for base in ${XEN_DEPS_MIRROR:-} "$ppa_files"; do
    curl -fsSL --retry 8 --retry-all-errors --retry-delay 5 --max-time 900 -o "$debs/$file" "${base%/}/$file" && return
    rm -f "$debs/$file"
  done
  echo "install-deps: could not fetch $file (XEN_DEPS=latest installs the PPA's newest build instead)" >&2
  return 1
}
args=()
for p in "${pkgs[@]}"; do
  version=${want[$p]:-}
  if [[ -z $version || -z ${sum[$p]:-} || $(installed_version "$p") == "$version" ]] || in_index "$p" "$version"; then
    args+=("$p")
    continue
  fi
  file=${p}_${version}_amd64.deb
  echo "install-deps: $p $version has left the PPA's index: fetching $file"
  fetch_deb "$file" || exit 1
  echo "${sum[$p]}  $debs/$file" | sha256sum -c --quiet - ||
    { echo "install-deps: $file does not match the sha256 in $lock" >&2; exit 1; }
  args+=("$debs/$file")
done
$sudo apt-get install -y -q --no-install-recommends --allow-downgrades "${args[@]}"

# What is installed must be what the lock says.
bad=0
for name in "${!want[@]}"; do
  have=$(installed_version "$name")
  [[ -z $have || $have == "${want[$name]}" ]] && continue
  echo "install-deps: $name is $have, $lock says ${want[$name]}" >&2
  bad=1
done
if [[ $deps == locked && ${XEN_DEPS_STRICT:-0} == 1 ]]; then
  ours=('intel-oneapi-*' libze1 'libze-*' intel-opencl-icd intel-ocloc 'libigc*' 'libigd*')  # what the two sources provide
  while read -r name; do
    [[ -n ${want[$name]:-} ]] && continue
    echo "install-deps: $name $(installed_version "$name") is installed and has no line in $lock" >&2
    bad=1
  done < <(dpkg-query -W -f='${db:Status-Abbrev}${Package}\n' "${ours[@]}" 2>/dev/null | sed -n 's/^ii //p')
fi
((bad)) && exit 1
echo "install-deps: $mode packages installed, versions $deps (oneAPI under /opt/intel/oneapi/2026.2; source scripts/oneapi-env.sh)"
