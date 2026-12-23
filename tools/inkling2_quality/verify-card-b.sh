#!/usr/bin/env bash
# Run on desktop after copying the staged bin directory there.
set -euo pipefail
bin=$(cd -- "$(dirname -- "$0")" && pwd)
set +u  # Intel setvars reads optional environment variables.
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}"
export ZE_AFFINITY_MASK=1
model_dir=/srv/storage14/coordinator-data/models/inkling-2-mini
q=("$bin/blueshift-inkling2-quality" --model "$model_dir/Inkling-2-Mini-NVFP4-q8.basalt"
   --kld-base "$model_dir/inkling2-bf16-20.kld" --card 0)
out=$(mktemp -d "${TMPDIR:-/tmp}/inkling2-card-b.XXXXXX")
echo "Verification logs: $out"
(cd "$bin" && sha256sum -c SHA256SUMS)
# The kernel ring can wrap during a fault storm. Abort if the baseline prefix is lost.
reader=(dmesg --color=never)
if ! "${reader[@]}" > "$out/dmesg.before" 2>/dev/null; then
  reader=(sudo -n dmesg --color=never)
  "${reader[@]}" > "$out/dmesg.before"
fi
baseline_bytes=$(wc -c < "$out/dmesg.before")
check_dmesg() {
  "${reader[@]}" > "$out/dmesg.latest" || return 1
  if ! cmp -s -n "$baseline_bytes" "$out/dmesg.before" "$out/dmesg.latest"; then
    echo "Kernel log baseline lost. Stopping verification." >&2
    return 1
  fi
  tail -c "+$((baseline_bytes + 1))" "$out/dmesg.latest" > "$out/dmesg.delta" || return 1
  local match=0
  grep -Ei '(^|[[:space:]])xe [[:xdigit:]]{4}:|\[drm[^]]*\].*(error|fault|reset|hang|timed?out)|Faulted Address:|Engine memory CAT error' "$out/dmesg.delta" || match=$?
  if ((match != 1)); then
    echo "New GPU kernel messages. Stopping verification." >&2
    return 1
  fi
}
run_gpu() {
  local name=$1 rc=0 kernel_rc=0
  shift
  check_dmesg
  "${q[@]}" "$@" 2>&1 | tee "$out/$name.log" || rc=$?
  check_dmesg || kernel_rc=$?
  if ((rc)); then return "$rc"; fi
  return "$kernel_rc"
}

run_gpu compare-host --compare-host 2 --no-graph --trace-kernels
for width in 1 8; do
  opts=(--chunks 2 --verify-width "$width")
  if ((width == 8)); then opts+=(--parity); fi
  run_gpu "eager-$width" "${opts[@]}" --no-graph --rows-log "$out/eager-$width.tsv"
  run_gpu "graph-$width" "${opts[@]}" --rows-log "$out/graph-$width.tsv"
  grep -F "inkling2: recorded T=$width, outputs=$width," "$out/graph-$width.log"
  cmp "$out/eager-$width.tsv" "$out/graph-$width.tsv"
done
cmp "$out/graph-1.tsv" "$out/graph-8.tsv"
run_gpu kld20 --chunks 20 --max-kld 0.003
energy=(/sys/bus/pci/devices/0000:0f:00.0/hwmon/hwmon*/energy1_input)
bench=(--bench --context 16384)
if [[ -r ${energy[0]} ]]; then bench+=(--energy-file "${energy[0]}"); fi
run_gpu bench "${bench[@]}"
