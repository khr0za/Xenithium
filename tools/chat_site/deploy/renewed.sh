#!/bin/sh
# Certbot runs this as root after each new certificate, and gives RENEWED_LINEAGE. The site reads the two files again within an hour.
set -eu
setting() { python3 -I /opt/chat-site/deploy/setting.py "$1"; }
install -o chat-site -g chat-site -m 600 "$RENEWED_LINEAGE/privkey.pem" "$(setting key)"
install -o chat-site -g chat-site -m 600 "$RENEWED_LINEAGE/fullchain.pem" "$(setting cert)"
