#!/usr/bin/env bash
# Changed by khr0za.
# Runs the web console (blueshift-launch --web) in the background and controls it. docs/console.md is the guide.
#   scripts/console.sh start [ADDR]    start it (ADDR: console.env's XEN_CONSOLE_ADDR, else 127.0.0.1:8800)
#   scripts/console.sh stop            stop it; a model server it launched keeps serving
#   scripts/console.sh restart [ADDR]  stop, then start (after editing console.env or rebuilding)
#   scripts/console.sh status          the console and the model server: running or not, address, pid
#   scripts/console.sh token           print the sign-in token (from config/console.env)
#   scripts/console.sh logs [-f]       the console's last 50 log lines (-f: follow)
#   scripts/console.sh open            open it in the browser
#   scripts/console.sh run [ADDR]      in the foreground instead (Ctrl-C stops it)
#   scripts/console.sh stop-server     stop the model server (as Stop on the Serve screen; --force: kill it now)
# Settings: config/console.env (the first start makes it from config/console.example.env, with a new random sign-in
# token, mode 0600; a ./console.env from earlier builds is moved there): XEN_CONSOLE_ADDR, XEN_CONSOLE_TOKEN,
# XEN_CONSOLE_AUTH, XEN_CONSOLE_HOSTS, XEN_ADMIN_TOKEN. A variable exported in the shell wins. The two sign-in lines are
# not exported: the console reads them from the file (--console-env) and writes a change made on its Keys screen back.
# API keys: models/console/keys.json (made empty at the first start; config/keys.example.json shows the format).
# Other arguments after ADDR go to blueshift-launch (--models DIR, --model-envs DIR).
# Its pid and log: build/launch/console.pid, build/launch/console.log (the earlier run's log: console.log.1).
# XEN_LAUNCH_BIN=FILE runs another build's blueshift-launch (default build/blueshift-launch).
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD

bin=${XEN_LAUNCH_BIN:-build/blueshift-launch}
state=build/launch
pid_file=$state/console.pid
log_file=$state/console.log
server_pid_file=$state/server.pid
config=config/console.env
config_example=config/console.example.env
# Where builds before config/ kept it; the next run moves it.
legacy_config=console.env
keys_file=models/console/keys.json
fallback_addr=127.0.0.1:8800
# The settings console.env may set: the ones blueshift-launch --web reads, and the address.
config_keys=(XEN_CONSOLE_ADDR XEN_CONSOLE_TOKEN XEN_CONSOLE_AUTH XEN_CONSOLE_HOSTS XEN_ADMIN_TOKEN)
# The ones the console reads from the file itself (and rewrites from its Keys screen): kept out of its environment, or
# they would count as exported in the shell and lock the screen.
file_only_keys=(XEN_CONSOLE_TOKEN XEN_CONSOLE_AUTH)
# A generated sign-in token: 32 random bytes, base64url (43 characters, inside the console's 16..256 rule).
token_bytes=32
# How long a start may take to answer before it counts as failed, and a stop before it is reported stuck.
start_wait_s=20
stop_wait_s=15
# A model server gets as long to finish its replies as the console gives it (its Stop: 60 s, then killed).
server_stop_wait_s=60
# Process names as the kernel keeps them (15 characters), by the new and the old program name: the pid files name only these.
console_comm="blueshift-launc xenithium-launc"
server_comm="blueshift-serve xenithium-serve"

say() { echo "console: $*"; }
die() { echo "console: $*" >&2; exit 1; }

new_token() {
  head -c "$token_bytes" /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n'
}

# A console.env from before config/: moved, so its token and address carry over.
move_legacy_config() {
  [[ -f $legacy_config && ! -f $config ]] || return 0
  mkdir -p "$(dirname "$config")"
  mv "$legacy_config" "$config"
  say "moved $legacy_config to $config"
}

# The first start: config/console.env from the example, with a fresh token, readable by this user only.
make_config() {
  [[ -f $config || ! -f $config_example ]] && return 0
  local token
  token=$(new_token)
  mkdir -p "$(dirname "$config")"
  (umask 077 && sed "s|^XEN_CONSOLE_TOKEN=.*|XEN_CONSOLE_TOKEN=$token|" "$config_example" >"$config")
  say "made $config (your console settings; edit it, then scripts/console.sh restart)"
  say "sign-in token: $token   (also: scripts/console.sh token)"
}

# KEY=VALUE lines of console.env for the known keys, unless the environment has the key already: exported, except the
# sign-in lines, which stay in this shell (explain_access, show_token) and reach the console through the file. Quotes
# around a value are dropped; the file is read, never run.
load_config() {
  [[ -f $config ]] || return 0
  local line key value k known file_only
  while IFS= read -r line || [[ -n $line ]]; do
    line=${line%$'\r'}
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    [[ $line == *=* ]] || { say "warning: $config: ignored a line without '=': $line"; continue; }
    key=${line%%=*}; key=${key//[[:space:]]/}
    value=${line#*=}
    value=${value#"${value%%[![:space:]]*}"}; value=${value%"${value##*[![:space:]]}"}
    [[ $value =~ ^\"(.*)\"$ || $value =~ ^\'(.*)\'$ ]] && value=${BASH_REMATCH[1]}
    known=0
    for k in "${config_keys[@]}"; do [[ $k == "$key" ]] && known=1; done
    ((known)) || { say "warning: $config: unknown setting $key (known: ${config_keys[*]})"; continue; }
    [[ -n ${!key+x} ]] && continue  # the environment wins
    [[ -n $value ]] || continue
    file_only=0
    for k in "${file_only_keys[@]}"; do [[ $k == "$key" ]] && file_only=1; done
    if ((file_only)); then printf -v "$key" '%s' "$value"; else export "$key=$value"; fi
  done <"$config"
  # Sign-in turned off: the token the first start wrote stays in the file for later, unused (the console refuses both).
  [[ ${XEN_CONSOLE_AUTH:-} == off ]] && unset XEN_CONSOLE_TOKEN
  return 0
}

# The API keys file the console and the server share: an empty one at the first start, so it is there to edit.
make_keys_file() {
  [[ -f $keys_file ]] && return 0
  mkdir -p "$(dirname "$keys_file")"
  (umask 077 && echo '{"format": "xenithium.keys/1", "require": false, "keys": []}' >"$keys_file")
}

configured_addr() { echo "${XEN_CONSOLE_ADDR:-$fallback_addr}"; }

# The pid in $1's first field when that process runs and has one of the names in $2; else nothing.
live_pid() {
  local file=$1 comm=$2 pid
  [[ -f $file ]] || return 0
  read -r pid _ <"$file" || true
  [[ $pid =~ ^[0-9]+$ ]] || return 0
  [[ -r /proc/$pid/comm && " $comm " == *" $(cat "/proc/$pid/comm") "* ]] && echo "$pid"
  return 0
}

# The address the running (or last) console was started on.
recorded_addr() {
  local _ addr
  [[ -f $pid_file ]] && read -r _ addr <"$pid_file" && [[ -n ${addr:-} ]] && { echo "$addr"; return; }
  configured_addr
}

# The URL to open on this machine for a bind address: 0.0.0.0 / [::] mean every interface.
url_of() {
  local addr=$1 host port
  host=${addr%:*}; port=${addr##*:}
  case $host in
    0.0.0.0|'[::]'|'::') host=127.0.0.1 ;;
  esac
  echo "http://$host:$port/"
}

# The URLs other computers open, one per network address of this machine, when it listens on every interface.
# Container bridges (docker0, br-*, veth*, virbr*) are left out: no other computer reaches them.
lan_urls_of() {
  local addr=$1 host port dev cidr
  host=${addr%:*}; port=${addr##*:}
  case $host in
    0.0.0.0|'[::]'|'::')
      command -v ip >/dev/null || return 0
      while read -r _ dev _ cidr _; do
        case $dev in docker*|br-*|veth*|virbr*) continue ;; esac
        echo "http://${cidr%/*}:$port/"
      done < <(ip -4 -o addr show scope global 2>/dev/null) ;;
  esac
  return 0
}

need_binary() {
  [[ -x $bin ]] || die "$bin is missing: build it with scripts/build-console.sh"
}

# Tells the app from the placeholder page of a build without Node.js.
check_app() {
  local url=$1 page
  page=$(curl -fsS -m 3 "$url" 2>/dev/null || true)
  if [[ $page == *"console: not built"* ]]; then
    say "warning: this build has no app inside (it was built without Node.js); the page says how to fix it:"
    say "         scripts/build-console.sh --no-server, then scripts/console.sh restart"
  fi
}

# How a browser gets in: said once at every start, so nobody has to look for it.
explain_access() {
  local addr=$1 host=${1%:*}
  if [[ ${XEN_CONSOLE_AUTH:-} == off ]]; then
    say "sign-in: off (XEN_CONSOLE_AUTH=off): anyone who reaches it can use it"
  elif [[ -n ${XEN_CONSOLE_TOKEN:-} ]]; then
    say "sign-in: the token in $config (scripts/console.sh token prints it)"
  elif [[ $host == 127.0.0.1 || $host == localhost ]]; then
    say "sign-in: none on this machine; set XEN_CONSOLE_TOKEN in $config before opening it to the network"
  fi
  return 0
}

start() {
  local addr
  addr=$(configured_addr)
  if [[ $# -gt 0 && $1 != -* ]]; then
    addr=$1
    shift
  fi
  local pid
  pid=$(live_pid "$pid_file" "$console_comm")
  if [[ -n $pid ]]; then
    say "already running (pid $pid) at $(url_of "$(recorded_addr)")"
    say "after editing $config or to move it: scripts/console.sh restart"
    return 0
  fi
  need_binary
  [[ $addr == *:* ]] || die "ADDR is HOST:PORT (e.g. 127.0.0.1:8800 or 0.0.0.0:8800), not '$addr'"
  mkdir -p "$state" && chmod 700 "$state"  # launch settings, plans and logs: this account's alone
  [[ -f $log_file ]] && mv -f "$log_file" "$log_file.1"
  # setsid: the console outlives this shell and the terminal it was started from.
  setsid "$bin" --root "$root" --web "$addr" --console-env "$root/$config" "$@" >>"$log_file" 2>&1 </dev/null &
  pid=$!
  echo "$pid $addr" >"$pid_file"
  local url
  url=$(url_of "$addr")
  local waited=0
  until curl -fsS -m 2 -o /dev/null "$url" 2>/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pid_file"
      echo "console: it did not start. Its log ($log_file):" >&2
      tail -n 15 "$log_file" >&2
      exit 1
    fi
    ((waited >= start_wait_s)) && die "no answer from $url after $start_wait_s s (pid $pid still runs); see scripts/console.sh logs"
    sleep 1
    waited=$((waited + 1))
  done
  say "running (pid $pid). On this machine: $url"
  local lan
  while IFS= read -r lan; do [[ -n $lan ]] && say "from other computers: $lan"; done < <(lan_urls_of "$addr")
  explain_access "$addr"
  check_app "$url"
  say "stop it with: scripts/console.sh stop"
}

stop() {
  local pid
  pid=$(live_pid "$pid_file" "$console_comm")
  if [[ -z $pid ]]; then
    say "not running"
    return 0
  fi
  kill -TERM "$pid"
  local waited=0
  while kill -0 "$pid" 2>/dev/null; do
    if ((waited >= stop_wait_s)); then
      if [[ ${1:-} == --force ]]; then
        kill -KILL "$pid" 2>/dev/null || true
        say "killed (pid $pid): it did not stop within $stop_wait_s s"
        break
      fi
      die "pid $pid did not stop within $stop_wait_s s; scripts/console.sh stop --force kills it"
    fi
    sleep 1
    waited=$((waited + 1))
  done
  local addr
  addr=$(recorded_addr)
  echo "stopped $addr" >"$pid_file"
  say "stopped"
  local server
  server=$(live_pid "$server_pid_file" "$server_comm")
  [[ -n $server ]] && say "the model server keeps serving (pid $server); scripts/console.sh stop-server stops it"
  return 0
}

status() {
  local pid server addr
  pid=$(live_pid "$pid_file" "$console_comm")
  addr=$(recorded_addr)
  if [[ -n $pid ]]; then
    say "running (pid $pid). On this machine: $(url_of "$addr")"
    local lan
    while IFS= read -r lan; do [[ -n $lan ]] && say "from other computers: $lan"; done < <(lan_urls_of "$addr")
  else
    say "not running (start it: scripts/console.sh start)"
  fi
  server=$(live_pid "$server_pid_file" "$server_comm")
  if [[ -n $server ]]; then
    local _ port
    read -r _ port <"$server_pid_file" || true
    say "model server: running (pid $server${port:+, port $port})"
  else
    say "model server: not running"
  fi
}

show_token() {
  if [[ ${XEN_CONSOLE_AUTH:-} == off ]]; then
    say "sign-in is off (XEN_CONSOLE_AUTH=off): no token"
  elif [[ -n ${XEN_CONSOLE_TOKEN:-} ]]; then
    echo "$XEN_CONSOLE_TOKEN"
  else
    die "no sign-in token in $config or the environment"
  fi
}

logs() {
  [[ -f $log_file ]] || die "no log yet ($log_file): the console has not been started with this script"
  if [[ ${1:-} == -f ]]; then exec tail -n 50 -f "$log_file"; fi
  tail -n 50 "$log_file"
}

open_browser() {
  local pid url
  pid=$(live_pid "$pid_file" "$console_comm")
  [[ -n $pid ]] || die "not running (start it: scripts/console.sh start)"
  url=$(url_of "$(recorded_addr)")
  if command -v xdg-open >/dev/null && [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]]; then
    xdg-open "$url" >/dev/null 2>&1 &
    say "opened $url"
  else
    say "no desktop here: open $url in a browser"
  fi
}

run_foreground() {
  local addr
  addr=$(configured_addr)
  if [[ $# -gt 0 && $1 != -* ]]; then
    addr=$1
    shift
  fi
  need_binary
  local pid
  pid=$(live_pid "$pid_file" "$console_comm")
  [[ -z $pid ]] || die "already running in the background (pid $pid); scripts/console.sh stop first"
  say "$(url_of "$addr") (Ctrl-C stops it)"
  explain_access "$addr"
  exec "$bin" --root "$root" --web "$addr" --console-env "$root/$config" "$@"
}

stop_server() {
  local pid
  pid=$(live_pid "$server_pid_file" "$server_comm")
  [[ -n $pid ]] || { say "the model server is not running"; return 0; }
  if [[ ${1:-} == --force ]]; then
    kill -KILL "$pid"
    say "model server killed (pid $pid)"
    return 0
  fi
  say "stopping the model server (pid $pid): running replies get up to $server_stop_wait_s s"
  # Through the console when it runs and lets this machine in without a session, so it records a stop rather than a
  # crash; else the signal its Stop sends.
  local console code=""
  console=$(live_pid "$pid_file" "$console_comm")
  if [[ -n $console ]]; then
    code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X POST -H 'X-Xenithium-Console: 1' -H 'Content-Type: application/json' \
      -d '{}' "$(url_of "$(recorded_addr)")api/server/stop" || true)
  fi
  [[ $code == 202 ]] || kill -TERM "$pid"
  local waited=0
  while kill -0 "$pid" 2>/dev/null; do
    ((waited >= server_stop_wait_s + 5)) && die "it still runs after $server_stop_wait_s s; scripts/console.sh stop-server --force kills it"
    sleep 1
    waited=$((waited + 1))
  done
  say "model server stopped"
}

cmd=${1:-help}
[[ $# -gt 0 ]] && shift
case $cmd in
  start|restart|run)
    move_legacy_config
    make_config
    load_config
    make_keys_file ;;
  token|status|open|stop-server)
    move_legacy_config
    load_config ;;
esac
case $cmd in
  start) start "$@" ;;
  stop) stop "$@" ;;
  restart)
    stop
    start "$@" ;;
  status) status ;;
  token) show_token ;;
  logs) logs "$@" ;;
  open) open_browser ;;
  run) run_foreground "$@" ;;
  stop-server) stop_server "$@" ;;
  help|-h|--help) sed -n '3,20p' "$0" ;;
  *) die "unknown command '$cmd' (start, stop, restart, status, token, logs, open, run, stop-server, help)" ;;
esac
