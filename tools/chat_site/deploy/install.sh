#!/bin/bash
# On core4, as root: install or update the site from this folder. It keeps the chats, the keys and the certificate.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
id chat-site >/dev/null 2>&1 || useradd --system --user-group --home-dir /var/lib/chat-site --no-create-home --shell /usr/sbin/nologin chat-site
rm -rf /opt/chat-site.new
mkdir -p /opt/chat-site.new
cp -r "$here"/{server,api,runs,store}.py "$here"/static "$here"/deploy /opt/chat-site.new/
chown -R root:root /opt/chat-site.new
chmod -R u=rwX,go=rX /opt/chat-site.new
rm -rf /opt/chat-site
mv /opt/chat-site.new /opt/chat-site
install -d -m 755 /etc/chat-site
install -m 644 "$here/deploy/config.json" /etc/chat-site/config.json
cp "$here"/deploy/chat-site{.socket,.service,-backup.service,-backup.timer} /etc/systemd/system/
mkdir -p /etc/systemd/system/chat-site.socket.d
python3 -I -c 'import json; print("[Socket]\nIPAddressAllow=" + " ".join(json.load(open("/etc/chat-site/config.json"))["allowed"]))' \
  > /etc/systemd/system/chat-site.socket.d/allowed.conf
systemctl daemon-reload
systemctl enable -q chat-site.socket chat-site.service chat-site-backup.timer
for file in api-key cert.pem key.pem; do
  [ -s /etc/chat-site/$file ] || { echo "installed, not started: /etc/chat-site/$file is missing"; exit 0; }
done
systemctl restart chat-site.socket chat-site.service
systemctl start chat-site-backup.timer
systemctl --no-pager --lines 3 status chat-site.service
