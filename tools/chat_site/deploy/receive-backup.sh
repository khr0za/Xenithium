#!/bin/bash
# On the backup computer, the forced command of the key chat-site-backup: store one copy of the chats, and keep the newest 14.
set -eu
umask 077
cd "$(dirname "$0")"
name=${SSH_ORIGINAL_COMMAND:-}
[[ $name =~ ^chats-20[0-9]{2}-[0-9]{2}-[0-9]{2}\.db$ ]] || { echo "refused" >&2; exit 1; }
head -c 20G > "$name.part"
python3 -I - "$name.part" <<'PY'
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
    sys.exit("the copy is damaged")
print("chats in the copy:", db.execute("SELECT count(*) FROM chats").fetchone()[0])
PY
mv "$name.part" "$name"
ls chats-*.db | head -n -14 | xargs -r rm --
