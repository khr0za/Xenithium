# The chat site

A chat page for the models of `tools/slot_manager`, for one person on their own devices. Python's standard library on the server, plain
JavaScript in the page, no build step and no request to another host.

```
browser --https--> server.py --http--> the inference API on core5 (tools/slot_manager/API.md)
                      |
                   chats.db
```

| file | what it does |
|---|---|
| `server.py` | the gate, HTTPS, the page's own calls |
| `api.py` | the only file that knows the inference API and its key |
| `runs.py` | an answer in progress. It goes on when the page closes, and a page can connect to it again |
| `store.py` | the chats in SQLite, and the daily copy |
| `static/` | the page |

## Settings

`python3 server.py config.json`. See `config.example.json`.

- `allowed`: the networks that get an answer. The check uses the socket's address. All other connections are closed before TLS starts.
- `hosts`: the names of the site. The first one is the target of the redirect from `http_port`. A request for another name gets 403.
- `data`: the folder of the chats, mode 700, files 600. `backups/` gets one copy each day, and the newest 14 stay.
- `api_key_file`: the key of the inference API, mode 600.
- Without `cert` the site speaks plain HTTP, for a test only. The site reads a renewed certificate again within an hour.

## Test it with the mock

```
python3 -m unittest test_chat_site.py
python3 ../slot_manager/mock_manager.py --port 8100      # key "mock"
echo mock > /some/folder/key
echo '{"listen": "127.0.0.1", "port": 8099, "hosts": ["127.0.0.1:8099"], "allowed": ["127.0.0.0/8"], "data": "/some/folder/data",
       "api_url": "http://127.0.0.1:8100", "api_key_file": "/some/folder/key"}' > /some/folder/config.json
python3 server.py /some/folder/config.json
```
