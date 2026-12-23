#!/bin/sh
# Certbot runs this as root after each new certificate. The site reads the two files again within an hour.
set -eu
live=/etc/letsencrypt/live/local.khromem.com
install -o chat-site -g chat-site -m 600 "$live/privkey.pem" /etc/chat-site/key.pem
install -o chat-site -g chat-site -m 600 "$live/fullchain.pem" /etc/chat-site/cert.pem
