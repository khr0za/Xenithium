#!/bin/sh
# As root: send the newest daily copy to the backup computer. The key can only run receive-backup.sh there.
set -eu
setting() { python3 -I /opt/chat-site/deploy/setting.py "$1"; }
newest=$(ls /var/lib/chat-site/backups/chats-*.db | tail -n 1)
ssh -F none -i "$(setting backup_key)" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 \
  -o UserKnownHostsFile="$(setting backup_known_hosts)" "$(setting backup_user)@$(setting backup_address)" "$(basename "$newest")" < "$newest"
