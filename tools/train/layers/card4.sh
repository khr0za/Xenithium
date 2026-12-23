#!/usr/bin/env bash
# Run a command on core5 with only card 4 visible, below gpu4.lock:  card4.sh python x.py
# With no card, for CPU checks and builds:                           card4.sh --none python x.py
# ZE_AFFINITY_MASK is not sufficient: with it, a torch start still opens the nodes of all 8 cards.
# In the sandbox card 4 is device 0, so the mask must not be set.
unset ZE_AFFINITY_MASK
export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN=(nice -n 10 taskset -c 48-71,144-167)
BOX=(bwrap --dev-bind / / --tmpfs /dev/dri)
if [ "$1" = --none ]; then shift; exec "${RUN[@]}" "${BOX[@]}" "$@"; fi
N=/dev/dri/renderD134  # PCI 0000:83:00.0
exec flock --no-fork -w "${LOCK_WAIT:-240}" /home/agents/asrock-llm/gpu4.lock "${RUN[@]}" "${BOX[@]}" --dev-bind $N $N "$@"
