#!/usr/bin/env bash
# l1_speed_check.sh <cards> <command...>
# Runs "<command...> A1", then B1, A2 and B2: A = old power settings, B = idle_power.sh on. The command starts the model, measures it
# and stops it. Run this below gpu.lock with the cards free. It puts the old values back at the end, also after an error or a signal.
# L1_RUNS="A2 B2" does only these runs. After B1 and B2 it waits 15 s, then measures the idle watts for 45 s.
# Then it calls "on" again, which repairs a card that stayed at about 42 W. L1_READ=1 reads the sensors each second and measures again at the end.
set -u; cd "$(dirname "$0")"; cards=$1; shift; P=./idle_power.sh; BUS=(03 07 25 29 83 87 a3 a7); start=$(date +%s)
errors() {  # PCIe error registers of the root port, the switch and the card. The kernel does not report them on this computer.
  local c d r; for c in ${cards//,/ }; do d=$(readlink -f "/sys/bus/pci/devices/0000:${BUS[$c]}:00.0"); r=$(dirname "$(dirname "$d")")
    for d in "$(dirname "$r")" "$r" "$d"; do echo "${d##*/0000:} correctable=$(sudo -n setpci -s "${d##*/}" ECAP_AER+10.l) uncorrectable=$(sudo -n setpci -s "${d##*/}" ECAP_AER+4.l)"; done; done 2>&1
}
faults() { sudo -n journalctl _TRANSPORT=kernel --since "@$start" -o short-precise --no-pager | grep -iE "mce:|machine check|hardware error|\bAER\b|pcieport|xe 0000:($(for c in ${cards//,/ }; do echo -n "${BUS[$c]}|"; done)x):.*(fault|error|reset|timedout|wedged|hang)"; }
trap '[ -z "${reader:-}" ] || kill $reader 2>/dev/null; $P off "$cards"' EXIT; trap 'exit 130' INT TERM HUP
before=$(errors); echo "PCIe error bits before:"; echo "$before"; $P status "$cards" 5
for run in ${L1_RUNS:-A1 B1 A2 B2}; do
  echo "== $run $(date +%T)"
  [ "${run:0:1}" = B ] && to=on || to=off
  for try in $(seq 12); do $P $to "$cards"; rc=$?; [ $rc = 3 ] || break; sleep 5; done  # 3: another process has a card open. Short ones go away.
  [ $rc = 0 ] || { echo "STOP: the setting did not change"; exit 1; }
  if [ -n "${L1_READ:-}" ]; then  # Reads the energy counters each second, also after the unload, as another program could do.
    files=(); for c in ${cards//,/ }; do files+=(/sys/bus/pci/devices/0000:"${BUS[$c]}":00.0/hwmon/hwmon*/energy1_input); done
    (for i in $(seq 150); do cat "${files[@]}" >/dev/null; sleep 1; done) & reader=$!
  fi
  "$@" $run || { echo "STOP: the model run failed"; exit 1; }
  if [ "${run:0:1}" = B ]; then sleep 15; $P status "$cards" 45; $P on "$cards"; [ -z "${L1_READ:-}" ] || { sleep 5; $P status "$cards" 20; }; fi
  f=$(faults); now=$(errors)
  [ -z "$f" ] || { echo "STOP: kernel messages:"; echo "$f" | head -20; exit 2; }
  [ "$now" = "$before" ] || { echo "STOP: new PCIe error bits:"; diff <(echo "$before") <(echo "$now"); exit 2; }
  [ -z "${reader:-}" ] || kill $reader 2>/dev/null
done
echo "ALL RUNS DONE: no new PCIe error bit, no kernel error, $(( $(date +%s) - start )) s"
