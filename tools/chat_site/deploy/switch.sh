#!/bin/bash
# As root: `switch.sh new` puts the version in this folder on the site that runs. `switch.sh back` returns to the version before.
# It waits until no answer is in progress, copies the chats, and restarts only the service: the ports stay open, and a request waits some seconds.
set -euo pipefail
way=${1:-}; site=${SITE:-chat-site}   # SITE: another name, for a test on a copy of the site.
code=/opt/$site; config=/etc/$site/config.json; here=$(cd "$(dirname "$0")/.." && pwd)
case $way in new) next=$code.new ;; back) next=$code.before; [ -d "$next" ] || { echo "there is no version before"; exit 1; } ;; *) echo "use: switch.sh new|back"; exit 1 ;; esac

setting() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$config" "$1"; }
name=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["hosts"][0])' "$config"); data=$(setting data)
ask() { curl -skf -m 15 --resolve "${name%%:*}:$([[ $name == *:* ]] && echo "${name##*:}" || echo 443):$(setting address)" "https://$name$1"; }
chats() { python3 -I - "$data/chats.db" <<'PY'
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(*(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("chats", "messages", "images")))
PY
}
idle() { ask /api/chats | python3 -I -c 'import json, sys; sys.exit(any(c["busy"] for c in json.load(sys.stdin)["chats"]))'; }

if [ "$way" = new ]; then
  rm -rf "$next"; mkdir -p "$next"
  cp -r "$here"/{server,api,machine,runs,store,rename_model}.py "$here"/static "$here"/deploy "$next/"
  chown -R root:root "$next"; chmod -R u=rwX,go=rX "$next"
fi
if [ "$way" = new ]; then  # New settings, if the file does not have them. The version before does not read them.
  python3 -I - "$config" "${COMPUTER:-}" "/etc/$site/owner-key" <<'PY'
import json, os, sys
with open(sys.argv[1], "r+") as f:
    c = json.load(f)
    new = {**({"computer": sys.argv[2]} if sys.argv[2] else {}), **({"owner_key_file": sys.argv[3]} if os.path.exists(sys.argv[3]) else {}), **c}
    if new != c:
        f.seek(0); f.truncate(); json.dump(new, f, indent=2); f.write("\n")
PY
fi
for n in $(seq 300); do idle && break; [ "$n" = 1 ] && echo "waits until no answer is in progress"; [ "$n" = 300 ] && { echo "nothing changed: answers were in progress for 10 minutes"; exit 1; }; sleep 2; done
had=$(chats); copy=$data/backups/before-$way-$(date +%Y%m%d-%H%M%S)-$$.db
python3 -I -c 'import sqlite3, sys; sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True).execute("VACUUM INTO ?", (sys.argv[2],))' "$data/chats.db" "$copy"
chown --reference="$data/chats.db" "$copy"; chmod 600 "$copy"

swap() { mv "$code" "$code.old"; mv "$next" "$code"; rm -rf "$code.before"; mv "$code.old" "$code.before"; systemctl restart "$site.service"; }
works() { for _ in $(seq 20); do ask / >/dev/null && ask /api/chats >/dev/null && return 0; sleep .5; done; return 1; }
if [ "$way" = back ]; then mv "$next" "$code.back"; next=$code.back; fi
swap
if ! works; then
  echo "the version does not answer: the one before returns"; next=$code.before; mv "$next" "$code.back"; next=$code.back; swap; works; exit 1
fi
[ "$(chats)" = "$had" ] || echo "ATTENTION: the number of chats changed. The copy is $copy"
echo "$way: the site answers. chats, messages, images: $(chats). copy: $copy"
