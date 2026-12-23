#!/bin/bash
# As root: install or update the site from this folder. It keeps the local settings, the chats, the keys and the certificate.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
id chat-site >/dev/null 2>&1 || useradd --system --user-group --home-dir /var/lib/chat-site --no-create-home --shell /usr/sbin/nologin chat-site
rm -rf /opt/chat-site.new
mkdir -p /opt/chat-site.new
cp -r "$here"/{server,api,machine,runs,store,rename_model}.py "$here"/static "$here"/deploy /opt/chat-site.new/
chown -R root:root /opt/chat-site.new
chmod -R u=rwX,go=rX /opt/chat-site.new
rm -rf /opt/chat-site
mv /opt/chat-site.new /opt/chat-site
install -d -m 755 /etc/chat-site
if [ ! -e /etc/chat-site/config.json ]; then
  install -o root -g chat-site -m 640 "$here/deploy/config.example.json" /etc/chat-site/config.json
  echo "not started: put the real values into /etc/chat-site/config.json, then run this again"
  exit 0
fi
cp "$here"/deploy/chat-site{.socket,.service,-backup.service,-backup.timer} /etc/systemd/system/
setting() { python3 -I /opt/chat-site/deploy/setting.py "$1"; }
setting --units
systemctl daemon-reload
systemctl enable -q chat-site.socket chat-site.service chat-site-backup.timer
for name in api_key_file cert key; do
  [ -s "$(setting $name)" ] || { echo "installed, not started: the file of the setting $name is missing"; exit 0; }
done
systemctl restart chat-site.socket chat-site.service
systemctl start chat-site-backup.timer
systemctl --no-pager --lines 3 status chat-site.service
