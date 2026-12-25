"""The chat site: the page, the chat store and the only way from a browser to the inference API. Standard library only.

  python3 server.py config.json

A connection from an address that is not in `allowed` is closed before the first byte, also before the TLS handshake. The
address is the socket's own, never a header's. The API key stays in this process. The log holds no chat text.
"""
import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import ssl
import struct
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from api import Api, ApiError
from runs import Runs
from store import Store

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".webmanifest": "application/manifest+json"}
IMAGE = re.compile(r"data:(image/(?:png|jpeg|webp|gif));base64,(.+)", re.S)
MAX_BODY = 32 << 20
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}


class Problem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Gate(ThreadingHTTPServer):
    """Accepts only the allowed networks. `address` is an address, or a listening socket from systemd. Without `tls`, plain HTTP."""
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, handler, allowed, tls=None):
        self.allowed, self.tls = [ipaddress.ip_network(n) for n in allowed], tls
        if isinstance(address, socket.socket):
            super().__init__(address.getsockname(), handler, bind_and_activate=False)
            self.socket.close()
            self.socket = address
        else:
            super().__init__(address, handler)

    def verify_request(self, request, client_address):
        if any(ipaddress.ip_address(client_address[0]) in n for n in self.allowed):
            return True
        request.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # Close with a reset.
        return False

    def finish_request(self, request, client_address):
        request.settimeout(120)
        if not self.tls:
            return super().finish_request(request, client_address)
        with self.tls.wrap_socket(request, server_side=True) as secure:  # In the connection's own thread.
            super().finish_request(secure, client_address)

    def handle_error(self, request, client_address):
        kind = sys.exc_info()[0]
        if not issubclass(kind, OSError):  # A closed connection or a failed handshake is normal.
            print(f"chat_site: {kind.__name__}", flush=True)


class ToHttps(BaseHTTPRequestHandler):
    host = ""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(301)
        self.send_header("Location", f"https://{self.host}{self.path if self.path.startswith('/') else '/'}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_HEAD = do_GET


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    store = api = runs = None
    hosts = ()

    def log_message(self, *args):
        pass

    def answer(self, status, data=b"", kind="application/json", **extra):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        for name, value in {**HEADERS, "Content-Type": kind, "Content-Length": str(len(data)), **extra}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def handle_call(self, call):
        try:
            # Another site that the owner visits must not reach the chats through the owner's browser.
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in self.hosts or (origin and urllib.parse.urlsplit(origin).netloc != host):
                self.close_connection = True
                raise Problem(403, "This address is not the site's own.")
            call()
        except Problem as e:
            self.answer(e.status, {"error": str(e)})
        except ApiError as e:
            self.answer(502, {"error": str(e), "kind": e.kind})
        except Exception as e:
            if isinstance(e, OSError) or self.close_connection:  # The connection is closed, or an answer in parts began.
                raise
            print(f"chat_site: {type(e).__name__} in {traceback.extract_tb(e.__traceback__)[-1].name}", flush=True)
            self.answer(500, {"error": "The site had an error. Try again."})

    def do_GET(self):
        self.handle_call(self.get)

    do_HEAD = do_GET

    def do_POST(self):
        self.handle_call(self.post)

    # ---- GET

    def get(self):
        url = urllib.parse.urlsplit(self.path)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        parts = url.path.strip("/").split("/")
        if parts[0] != "api":
            return self.static(url.path)
        match parts[1:]:
            case ["state"]:
                self.answer(200, {**self.state(), "defaults": self.store.defaults(), "computer": self.computer})
            case ["chats"]:
                chats = self.store.chats(query.get("q", ""))
                caches = self.api.caches([c.pop("session_key") for c in chats])
                self.answer(200, {"chats": [{**c, "cache": cache, "busy": self.runs.busy(c["id"])}
                                            for c, cache in zip(chats, caches)]})
            case ["chats", chat]:
                self.answer(200, self.whole_chat(self.known(chat)))
            case ["chats", chat, "events"]:
                self.events(chat, int(query.get("from", 0)))
            case ["options"]:
                self.answer(200, {"options": self.api.options(query.get("model", ""))})
            case ["images", image]:
                found = self.store.image(image)
                if not found:
                    raise Problem(404, "This image does not exist.")
                self.answer(200, found[1], found[0], **{"Cache-Control": "private, max-age=31536000, immutable"})
            case _:
                raise Problem(404, "This page does not exist.")

    def static(self, path):
        name = "index.html" if path == "/" else path[1:]
        if name not in os.listdir(STATIC):
            raise Problem(404, "This page does not exist.")
        with open(os.path.join(STATIC, name), "rb") as f:
            data = f.read()
        tag = f'"{hashlib.sha256(data).hexdigest()[:16]}"'
        if self.headers.get("If-None-Match") == tag:
            self.send_response(304)
            self.send_header("ETag", tag)
            return self.end_headers()
        self.answer(200, data, TYPES[os.path.splitext(name)[1]], ETag=tag)

    def known(self, chat):
        found = self.store.chat(chat)
        if not found:
            raise Problem(404, "This chat does not exist. It was possibly deleted.")
        return found

    def state(self):
        """The state of the models and the cards. The site's own chats have their names in it."""
        state = self.api.state()
        for request in state["machine"]["active"] + state["machine"]["queue"] if state["machine"] else []:
            chat = self.store.by_session(request.pop("session"))
            if chat:
                request.update(chat=chat["id"], name=chat["title"])
        return state

    def whole_chat(self, chat):
        out = {**chat, "messages": self.store.branch(chat["id"], chat["head"]), "busy": self.runs.busy(chat["id"]),
               "cache": self.api.caches([chat["session_key"]])[0]}
        del out["session_key"]
        return out

    def events(self, chat, start):
        """The events of the running answer, as server-sent events."""
        run = self.runs.get(chat)
        self.close_connection = True
        self.send_response(200)
        for name, value in {**HEADERS, "Content-Type": "text/event-stream", "Connection": "close"}.items():
            self.send_header(name, value)
        self.end_headers()
        if not run:
            return self.wfile.write(b'data: {"kind": "gone"}\n\n')
        self.wfile.write(b'data: {"kind": "message", "id": %d}\n\n' % run.message)
        done = False
        while not done:
            events, done = run.after(start, 15)
            for n, event in enumerate(events, start + 1):
                self.wfile.write(f"id: {n}\ndata: {json.dumps(event)}\n\n".encode())
            if not events:
                self.wfile.write(b": still here\n\n")
            self.wfile.flush()
            start += len(events)

    # ---- POST

    def body(self):
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self.close_connection = True
            raise Problem(413, "The message is too large. The limit is 32 MB.")
        raw = self.rfile.read(length)
        if self.headers.get("Content-Type") != "application/json":
            raise Problem(415, "The site takes JSON only.")
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise Problem(400, "The request is not a JSON object.")
        return data

    def post(self):
        data = self.body()
        match self.path.strip("/").split("/")[1:]:
            case ["chats"]:
                self.answer(200, self.whole_chat(self.known(self.store.create(data.get("model"), data.get("options")))))
            case ["chats", chat]:
                self.known(chat)
                if "version" in data:
                    self.idle(chat)
                    if not self.store.message(chat, data["version"]):
                        raise Problem(404, "This version does not exist.")
                    self.store.show_version(chat, data["version"])
                fields = {k: data[k] for k in ("title", "model", "options") if k in data}
                if "title" in fields and not str(fields["title"]).strip():
                    raise Problem(400, "A chat needs a name.")
                self.store.change(chat, **fields)
                self.answer(200, self.whole_chat(self.known(chat)))
            case ["chats", chat, "delete"]:
                run = self.runs.get(chat)
                if run:
                    run.stop()
                session = self.known(chat)["session_key"]
                self.store.delete(chat)
                threading.Thread(target=self.api.forget, args=(session,), daemon=True).start()
                self.answer(200, {})
            case ["chats", chat, "send"]:
                self.send(self.known(chat), data)
            case ["chats", chat, "again"]:
                found = self.store.message(self.known(chat)["id"], data.get("message"))
                if not found or found["role"] != "assistant":
                    raise Problem(404, "This answer does not exist.")
                self.idle(chat)
                self.reply(self.store.chat(chat), found["parent"], data.get("less") is True, found["thinking"] if data.get("go_on") is True else "")
            case ["chats", chat, "stop"]:
                run = self.runs.get(chat)
                if run:
                    run.stop()
                self.answer(200, {})
            case ["models", "load"]:
                self.answer(200, self.api.load(data, self.priority()))
            case ["models", "unload"]:
                self.answer(200, self.api.unload(data, self.priority()))
            case ["models", "cancel"]:
                self.answer(200, self.api.cancel(data))
            case ["holds", "take-back"]:
                self.answer(200, self.api.take_back(data.get("hold")))
            case ["defaults"]:
                self.store.set_defaults(data.get("options", {}))
                self.answer(200, {})
            case _:
                raise Problem(404, "This page does not exist.")

    def idle(self, chat):
        if self.runs.busy(chat):
            raise Problem(409, "An answer is in progress in this chat. Stop it first.")

    def send(self, chat, data):
        """A new user message after `parent`. An edited message has the parent of the old one."""
        self.idle(chat["id"])
        text, parent = str(data.get("text", "")).strip(), data.get("parent")
        if parent is not None and not self.store.message(chat["id"], parent):
            raise Problem(404, "The message before this one does not exist.")
        images = []
        for item in data.get("images", []):
            if self.store.image(item):  # An image of the message that this one replaces.
                images.append(item)
                continue
            found = IMAGE.fullmatch(item)
            if not found:
                raise Problem(400, "Only PNG, JPEG, WebP and GIF images work.")
            images.append(self.store.add_image(chat["id"], found[1], base64.b64decode(found[2])))
        if not text and not images:
            raise Problem(400, "The message is empty.")
        self.reply(chat, self.store.add(chat["id"], parent, "user", text, images))

    def priority(self):
        """A test of the site sends `X-Priority: agent`, so that it takes no cards from a person or a benchmark. The page never sends it."""
        return "agent" if self.headers.get("X-Priority") == "agent" else "chat"

    def reply(self, chat, parent, less=False, thoughts=""):
        """Start the answer to the user message `parent`: with less thinking, or from the thoughts of an answer without a text."""
        history, priority = self.store.branch(chat["id"], parent), self.priority()
        message = self.store.add(chat["id"], parent, "assistant", "", model=chat["model"])
        self.runs.start(chat["id"], message, lambda: self.api.chat_body(chat, history, self.store.image, less, thoughts, priority), thoughts)
        self.answer(200, self.whole_chat(self.store.chat(chat["id"])))


def tls_context(config):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(config["cert"], config["key"])
    return context


def daily(store, tls, config):
    """Copy the chats once a day, and read a renewed certificate again."""
    while True:
        try:
            store.backup()
            if tls:
                tls.load_cert_chain(config["cert"], config["key"])
        except Exception as e:
            print(f"chat_site: the hourly work failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(3600)


def make(config, listening=()):
    """The site's server, and the one that sends http:// to https:// (None without `http_port`).

    `listening`: the open sockets for the two, if systemd opened them."""
    addresses = listening or [(config.get("listen"), config.get("port")), (config.get("listen"), config.get("http_port"))]
    store = Store(config["data"])
    def key(name):
        with open(config[name]) as f:
            return f.read().strip()
    api = Api(config["api_urls"], key("api_key_file"), key("owner_key_file") if "owner_key_file" in config else None, config.get("computer", "The computer"),
              os.path.join(config["data"], "last-answer"))
    tls = tls_context(config) if "cert" in config else None
    handler = type("SiteHandler", (Handler,), {"store": store, "api": api, "runs": Runs(store, api), "hosts": config["hosts"],
                                           "computer": config.get("computer", "The computer")})
    site = Gate(addresses[0], handler, config["allowed"], tls)
    plain = None
    if len(listening) > 1 or "http_port" in config:
        plain = Gate(addresses[1], type("Plain", (ToHttps,), {"host": config["hosts"][0]}), config["allowed"])
    threading.Thread(target=daily, args=(store, tls, config), daemon=True).start()
    return site, plain


if __name__ == "__main__":
    with open(sys.argv[1]) as config_file:
        servers = make(json.load(config_file), [socket.socket(fileno=3 + n) for n in range(int(os.environ.get("LISTEN_FDS", 0)))])
    if servers[1]:
        threading.Thread(target=servers[1].serve_forever, daemon=True).start()
    print("chat_site: ready", flush=True)
    servers[0].serve_forever()
