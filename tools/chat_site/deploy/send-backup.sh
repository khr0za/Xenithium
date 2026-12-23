#!/bin/sh
# On core4, as root: send the newest daily copy. The key can only run receive-backup.sh on core2.
set -eu
newest=$(ls /var/lib/chat-site/backups/chats-*.db | tail -n 1)
ssh -F none -i /etc/chat-site/backup-key -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 \
  -o UserKnownHostsFile=/etc/chat-site/backup-known-hosts agents@100.87.167.123 "$(basename "$newest")" < "$newest"
