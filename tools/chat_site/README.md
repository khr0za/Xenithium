# The chat site

A chat page for the models of `tools/slot_manager`, for one person on their own devices. Python's standard library on the server, plain
JavaScript in the page, no build step and no request to another host.

```
browser --https--> server.py --http--> the inference API (tools/slot_manager/API.md)
                      |
                   chats.db
```

| file | what it does |
|---|---|
| `server.py` | the gate, HTTPS, the page's own calls |
| `api.py` | the only file that knows the inference API and its key |
| `machine.py` | the picture of the computer: blocks and cards, from the state of the API, with or without holds |
| `runs.py` | an answer in progress. It goes on when the page closes, and a page can connect to it again |
| `store.py` | the chats in SQLite, and the daily copy |
| `rename_model.py` | gives saved chats a new model name, after a copy. It shows the changes first |
| `static/` | the page. `machine.js` draws the picture, `sans.woff2` is Instrument Sans (SIL Open Font License 1.1, copyright The Instrument Sans Project Authors) |

## Settings

`python3 server.py config.json`. The live file is `/etc/chat-site/config.json`. It is not in git, because it has private
names and addresses. `deploy/config.example.json` shows its form with invented values.

- `allowed`: the networks that get an answer. The check uses the socket's address. All other connections are closed before TLS starts.
- `computer`: the name of the computer with the cards, for the picture.
- `hosts`: the names of the site. The first one is the target of the redirect from `http_port`. A request for another name gets 403.
- `data`: the folder of the chats, mode 700, files 600. `backups/` gets one copy each day, and the newest 14 stay.
- `api_urls`: the addresses of the inference API. The site uses the first one that answers.
- `api_key_file`: the key of the inference API, mode 600.
- `owner_key_file`: a second key, mode 600, that the site sends only with “Take back”. The model server knows only its hash. Without this file the button does not show.
- `listen`, `port` and `http_port`: for a run by hand. The live site gets its open ports from systemd.
- `address` and `backup_...`: only the units use them.
- Without `cert` the site speaks plain HTTP, for a test only. The site reads a renewed certificate again within an hour.

## The live site

The DNS record of the site points to a private address, so only a device in the private network can open it. To install or update it, copy this
folder to the site's computer and run `sudo deploy/install.sh` there. The first run makes the settings file from the example and stops. After a change
of the settings, run it again: it also gives the addresses to the kernel, and it ends the answers in progress.

| part | what it does |
|---|---|
| `chat-site.socket` | ports 443 and 80 of `address`. The kernel drops packets from other networks |
| `chat-site.service` | the site, as the user `chat-site`. It can connect to the hosts of `api_urls` only |
| `chat-site-backup.timer` | each day, the newest copy of the chats goes to `backup_address`. The key can only store a copy (`receive-backup.sh`) |
| `certbot.timer` | renews the certificate with a DNS check. `renewed.sh` gives the new one to the site |

`sudo deploy/switch.sh new` puts a new version on a site that runs, and `sudo deploy/switch.sh back` returns to the version before. Both wait until no answer
is in progress, copy the chats first and restart only `chat-site.service`, so the ports stay open and an open page goes on. They change no units or keys. `COMPUTER=<name>` before `deploy/switch.sh new` adds the setting `computer` if it is missing.

To get the chats back: stop `chat-site.socket` and `chat-site.service`, put a copy at `/var/lib/chat-site/chats.db` with owner `chat-site` and mode 600,
delete `chats.db-wal` and `chats.db-shm`, and start both.

## Test it with the mock

```
python3 -m unittest test_chat_site.py
python3 ../slot_manager/mock_manager.py --port 8100      # key "mock"
echo mock > /some/folder/key
echo '{"listen": "127.0.0.1", "port": 8099, "hosts": ["127.0.0.1:8099"], "allowed": ["127.0.0.0/8"], "data": "/some/folder/data",
       "api_urls": ["http://127.0.0.1:8100"], "api_key_file": "/some/folder/key"}' > /some/folder/config.json
python3 server.py /some/folder/config.json
```

A test that uses a real model server sends the header `X-Priority: agent` with each call to the site. Then the server puts it behind people and benchmarks.

## The picture

Each colour has one meaning. Orange: a card works. Blue-green: a model is ready. Grey: asleep or free. Violet with lines: somebody else has the cards.
The page shows a value with its time if the card is not measured now, and no value if the API gives none. An open page asks for the state every 2 seconds, and the server asks the API every 2 seconds at most, for all pages together.
A hidden page does not ask.
