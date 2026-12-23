"""`setting.py <name>` prints one value of the local settings. `setting.py --units` writes the units' parts that depend on them."""
import json
import os
import sys
import urllib.parse

with open("/etc/chat-site/config.json") as f:
    config = json.load(f)
if sys.argv[1] != "--units":
    print(config[sys.argv[1]])
    sys.exit()
api = " ".join(urllib.parse.urlsplit(url).hostname for url in config["api_urls"])
for unit, lines in {
    "chat-site.socket": ["[Socket]", f"ListenStream={config['address']}:443", f"ListenStream={config['address']}:80",
                         "IPAddressAllow=" + " ".join(config["allowed"])],
    "chat-site.service": ["[Service]", "IPAddressAllow=" + api],
    "chat-site-backup.service": ["[Service]", "IPAddressAllow=" + config["backup_address"]],
}.items():
    folder = f"/etc/systemd/system/{unit}.d"
    os.makedirs(folder, exist_ok=True)
    with open(folder + "/local.conf", "w") as f:
        f.write("\n".join(lines) + "\n")
