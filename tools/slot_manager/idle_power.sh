#!/usr/bin/env bash
# idle_power.sh on|off <cards>            cards: 0-7, or a list such as 1,2
# idle_power.sh status <cards> [seconds]  settings, and the watts over that time (default 10)
# "on" lets an unused card fall to about 6 W: power/control=on, ASPM L1 on its three links, forcewake_all one time. IDLE_POWER.md has the tests.
# "off" puts the saved values back. A card that a process has open is not changed (exit 3). A wrong read-back restores the card (exit 2).
[ "$EUID" = 0 ] || exec sudo -n "$0" "$@"
set -u
BUS=(03 07 25 29 83 87 a3 a7); SAVED=/run/idle_power; REG=CAP_EXP+10.w; rc=0
usage() { sed -n '2,3s/^# //p' "$0"; exit 64; }
worse() { [ "$1" -le $rc ] || rc=$1; }

find_card() {  # Sets G, CTL and D: root port, switch, GPU port, GPU, audio port, audio. Each pair is one link, upper end first.
  G=$(readlink -f "/sys/bus/pci/devices/0000:${BUS[$1]}:00.0"); CTL=$G/power/control; SAVE=$SAVED/${BUS[$1]}
  local gport sw root a
  gport=$(dirname "$G"); sw=$(dirname "$gport"); root=$(dirname "$sw")
  a=$(printf '%s\n' "$sw"/0000:*/0000:*.? | grep -vF "$G")
  D=("$root" "$sw" "$gport" "$G" "$(dirname "$a")" "$a"); D=("${D[@]##*/0000:}")
  # The three links must serve this card only, and both ends must support L1.
  [ "$(printf '%s\n' "$root"/0000:*.? "$sw"/0000:*.? "$sw"/0000:*/0000:*.? | wc -l)" = 5 ] || { echo "card $1: another device is on its links"; return 1; }
  for d in "${D[@]}"; do (( 0x$(setpci -s "$d" CAP_EXP+c.l) >> 11 & 1 )) || { echo "card $1: $d has no L1"; return 1; }; done
}
bits() { local d; for d in "${D[@]}"; do printf '%d' $(( 0x$(setpci -s "$d" $REG) & 3 )); done; }
users() {
  local n a=(); for n in "$G"/drm/card* "$G"/drm/renderD*; do a+=(-o -lname "/dev/dri/${n##*/}"); done
  find /proc/[0-9]*/fd -maxdepth 1 \( "${a[@]:1}" \) -printf '%h\n' 2>/dev/null | cut -d/ -f3 | sort -un | while read -r p; do echo -n " $p($(cat "/proc/$p/comm" 2>/dev/null))"; done
}
write_links() {  # $1: six digits, the ASPM bits for D. The read of the lower end wakes its port: a port that sleeps loses the write.
  local i u l; for i in 0 2 4; do
    u=${1:i:1} l=${1:i+1:1}; setpci -s "${D[i+1]}" $REG >/dev/null
    if (( u & 2 )); then setpci -s "${D[i]}" "$REG=000$u:0003"; setpci -s "${D[i+1]}" "$REG=000$l:0003"
    else setpci -s "${D[i+1]}" "$REG=000$l:0003"; setpci -s "${D[i]}" "$REG=000$u:0003"; fi
  done
}
set_links() {  # The first bits() wakes the ports. A port that slept during the write then puts its old value back, and the second bits() shows it.
  local i; for i in 1 2 3 4 5 6; do write_links "$1"; sleep .3; bits >/dev/null; [ "$(bits)" = "$1" ] && return; done; return 1
}
restore() {
  local control old; read -r control old < "$SAVE"
  echo on > "$CTL"; set_links "$old"; echo "$control" > "$CTL"; sleep 1
  [ "$(bits) $(cat "$CTL")" = "$old $control" ] || { echo "card $1: RESTORE FAILED: L1 bits $(bits), control $(cat "$CTL"), wanted $old $control"; return 2; }
  rm -f "$SAVE"
}
watts() { local a b; a=$(cat "$G"/hwmon/hwmon*/energy1_input) b=$(date +%s%N); sleep 1.5; awk "BEGIN{printf \"%.1f\", ($(cat "$G"/hwmon/hwmon*/energy1_input)-$a)*1000/($(date +%s%N)-$b)}"; }
unlock_card() {  # A card with the setting can stay at about 42 W after a model stopped. One forcewake_all is the repair that public reports name.
  local w; [ -z "$2" ] && w=$(watts) && [ "${w%.*}" -ge 20 ] || { echo "card $1: on already"; return 0; }
  (exec 8< "/sys/kernel/debug/dri/0000:${BUS[$1]}:00.0/forcewake_all" && sleep .05) || return 2
  sleep 4; echo "card $1: drew $w W without a process, $(watts) W after forcewake_all: on"
}
turn_on() {
  local u; u=$(users)
  if [ "$(bits) $(cat "$CTL")" = "222222 on" ]; then unlock_card "$1" "$u"; return; fi
  [ -z "$u" ] || { echo "card $1: not changed, in use by$u"; return 3; }
  mkdir -p $SAVED; [ -e "$SAVE" ] || echo "$(cat "$CTL") $(bits)" > "$SAVE"
  trap "restore $1; exit 130" INT TERM HUP
  echo on > "$CTL"
  if set_links 222222 && (exec 8< "/sys/kernel/debug/dri/0000:${BUS[$1]}:00.0/forcewake_all" && sleep .05) && [ "$(cat "$CTL")" = on ]; then echo "card $1: on"
  else echo "card $1: a value is wrong (L1 bits $(bits), control $(cat "$CTL")). Restoring."; restore "$1" && echo "card $1: old values are back"; trap - INT TERM HUP; return 2; fi
  trap - INT TERM HUP
}
turn_off() {
  [ -e "$SAVE" ] || { echo "card $1: no saved values, not changed (L1 bits $(bits), control $(cat "$CTL"))"; return 0; }
  local u; u=$(users); [ -z "$u" ] || { echo "card $1: not changed, in use by$u"; return 3; }
  restore "$1" && echo "card $1: off"
}

[ $# -ge 2 ] || usage; act=$1; cards=()
for p in ${2//,/ }; do [[ $p =~ ^[0-7](-[0-7])?$ ]] || usage; for c in $(seq "${p%-*}" "${p#*-}"); do cards+=("$c"); done; done
case $act in
  on|off) for c in "${cards[@]}"; do find_card "$c" && "turn_$act" "$c"; worse $?; done;;
  status) t=${3:-10}; declare -A e s
    read_card() { cat "$G"/hwmon/hwmon*/energy1_input; date +%s%N; }
    for c in "${cards[@]}"; do find_card "$c" || { worse 1; continue; }; mapfile -t r < <(read_card); e[$c]=${r[0]} s[$c]=${r[1]}; done
    sleep "$t"
    for c in "${!e[@]}"; do find_card "$c"; mapfile -t r < <(read_card); u=$(users)
      echo "card $c: $(awk "BEGIN{printf \"%.1f\", (${r[0]}-${e[$c]})*1000/(${r[1]}-${s[$c]})}") W over $t s, L1 bits $(bits), control $(cat "$CTL"), $(cat "$G/power/runtime_status"), in use by${u:- nobody}"; done | sort;;
  *) usage;;
esac
exit $rc
