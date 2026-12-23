#!/usr/bin/env python3
"""Sticky-session OpenAI-compatible router for local TP2 replicas, one pool per model. Standard library only.

With --manage FILE, slot_manager.py starts and stops the replicas on demand."""
import argparse
import contextlib
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

LLM_CPUS = set(range(0, 24)) | set(range(48, 72)) | set(range(96, 120)) | set(range(144, 168))
CAP = 4
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 3600
MAX_BODY = 256 << 20
EARLY_BODY = 1 << 20
MAX_SESSIONS = 100_000
FORWARD = ("content-type", "accept", "authorization", "x-request-id", "x-session-id")
ALIASES = {
    "qwen4": "qwen4-35b", "qwen4-35b-a3b": "qwen4-35b", "qwen4-35b-a3b-fp8": "qwen4-35b",
    "muse": "muse-1.5", "muse-glimmer-1.5": "muse-1.5", "muse-glimmer-1.5-30b": "muse-1.5",
    "muse-glimmer-1.5-30b-uncensored": "muse-1.5",
    "qwen38": "qwen38-27b", "qwen3.8-27b": "qwen38-27b",
}


def session_key(headers, body):
    sid = headers.get("X-Session-Id")
    if sid:
        return "sid:" + sid
    try:
        req = json.loads(body)
        messages = req.get("messages")
        if messages:
            first = {}
            for m in messages:
                role = "system" if m.get("role") == "developer" else m.get("role")
                if role in ("system", "user"):
                    first.setdefault(role, m.get("content"))
            prefix = [first.get("system"), first.get("user")]
        else:
            prompt = req.get("prompt")
            if isinstance(prompt, list) and prompt and not isinstance(prompt[0], int):
                prompt = prompt[0]
            prefix = prompt[:2048] if prompt else None
    except (ValueError, AttributeError, TypeError):
        prefix = None
    if prefix is None or prefix == [None, None]:
        return None
    return "pfx:" + hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


class Pool:
    def __init__(self, backends, lock=None, cap=CAP):
        self.backends = dict(enumerate(backends))
        self.inflight = dict.fromkeys(self.backends, 0)
        self.healthy = dict.fromkeys(self.backends, True)
        self.last_used = {}
        self.cap = cap
        self.homes = OrderedDict()
        self.routes = Counter({"new": 0, "sticky": 0, "overflow": 0, "rehomed": 0, "unkeyed": 0})
        self.lock = lock or threading.Condition()

    def add(self, i, address):
        with self.lock:
            self.backends[i] = address
            self.inflight[i] = 0
            self.healthy[i] = True
            self.last_used[i] = time.monotonic()
            self.lock.notify_all()

    def remove(self, i):
        with self.lock:
            for d in (self.backends, self.inflight, self.healthy, self.last_used):
                d.pop(i, None)
            self.lock.notify_all()

    def acquire(self, key, tried):
        with self.lock:
            up = [i for i in self.backends if self.healthy[i] and i not in tried]
            if not up:
                up = [i for i in self.backends if i not in tried]
            if not up:
                return None
            home = self.homes.get(key) if key else None
            if home in up and self.inflight[home] < self.cap:
                pick = home
            else:
                # Ties go to the home, then to a per-key hash order.
                pick = min(up, key=lambda i: (self.inflight[i], i != home,
                                              hashlib.sha256(f"{key}/{i}".encode()).digest()))
            if not key:
                self.routes["unkeyed"] += 1
            elif not tried:
                if home is None:
                    self.routes["new"] += 1
                elif pick == home:
                    self.routes["sticky"] += 1
                else:
                    self.routes["overflow" if self.healthy.get(home) else "rehomed"] += 1
            if key:
                # The home moves only when it is unset or down. Overflow does not move it.
                if home is None or not self.healthy.get(home) or home in tried:
                    self.homes[key] = pick
                self.homes.move_to_end(key)
                if len(self.homes) > MAX_SESSIONS:
                    self.homes.popitem(last=False)
            self.inflight[pick] += 1
            return pick, self.backends[pick]

    def release(self, i):
        with self.lock:
            if i in self.inflight:
                self.inflight[i] -= 1
                self.last_used[i] = time.monotonic()
            self.lock.notify_all()

    def status(self):
        with self.lock:
            replicas = [{"url": f"http://{h}:{p}", "port": p, "healthy": self.healthy[i], "inflight": self.inflight[i]}
                        for i, (h, p) in self.backends.items()]
            return {"healthy": sum(self.healthy.values()), "active": sum(self.inflight.values()), "cap_per_replica": self.cap,
                    "cached_sessions": len(self.homes), "routing": dict(self.routes), "replicas": replicas}

    def probe(self):
        for i, (host, port) in list(self.backends.items()):
            conn = http.client.HTTPConnection(host, port, timeout=CONNECT_TIMEOUT)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                ok = resp.status == 200
            except socket.timeout:
                # A busy replica that answers slowly keeps its state.
                continue
            except (OSError, http.client.HTTPException):
                ok = False
            finally:
                conn.close()
            with self.lock:
                if i in self.backends:
                    self.healthy[i] = ok


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    pools = None
    named = False
    manager = None
    api_key = None

    def authorized(self):
        if self.api_key is None:
            return True
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), self.api_key.encode()):
            return True
        self.reply_early(401, {"error": {"message": "missing or wrong API key. Send: Authorization: Bearer <key>",
                                         "type": "authentication_error"}})
        return False

    def find_model(self, name):
        if not isinstance(name, str):
            return None
        if name in self.pools:
            return name
        low = name.lower().rsplit("/", 1)[-1]
        for model in self.pools:
            if model.lower() == low:
                return model
        aliases = self.manager.aliases if self.manager else ALIASES
        return aliases.get(low) if aliases.get(low) in self.pools else None

    def log_message(self, fmt, *args):
        pass

    def reply(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def reply_early(self, status, obj):
        """Answer before the request body is read, and close. Unread data at the close makes the kernel send a reset, and the client
        can then lose the answer. So end only our side first, and drop the body, up to EARLY_BODY bytes and 2 seconds."""
        self.close_connection = True
        self.reply(status, obj)
        if not (self.headers.get("Content-Length") or self.headers.get("Transfer-Encoding")):
            return
        end, left = time.monotonic() + 2, EARLY_BODY
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_WR)
            while left > 0 and (wait := end - time.monotonic()) > 0:
                self.connection.settimeout(wait)
                data = self.rfile.read1(min(left, 65536))
                if not data:
                    break
                left -= len(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health" and self.manager:
            return self.reply(200, {"status": "ok"})
        if not self.authorized():
            return
        if self.manager and path in ("/v1/models", "/manager/status"):
            return self.reply(200, self.manager.models() if path == "/v1/models" else self.manager.status())
        if path in ("/health", "/stats"):
            models = {m: p.status() for m, p in self.pools.items()}
            ok = all(v["healthy"] for v in models.values())
            out = {"status": "ok" if ok else "down", "models": models}
            if not self.named:
                out["replicas"] = models["default"]["replicas"]
            self.reply(200 if ok or path == "/stats" else 503, out)
        elif path == "/v1/models":
            if not self.named:
                return self.proxy(next(iter(self.pools.values())), "GET", b"", None)
            self.reply(200, {"object": "list", "data": [
                {"id": m, "object": "model", "created": 0, "owned_by": "local"} for m in self.pools]})
        else:
            self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.authorized():
            return
        path = self.path.split("?")[0]
        action = path.removeprefix("/manager/") if self.manager and path.startswith("/manager/") else None
        if path not in ("/v1/chat/completions", "/v1/completions") and action not in ("load", "unload", "reserve", "release"):
            return self.reply_early(404, {"error": {"message": "not found"}})
        try:
            length = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            length = -1
        if not 0 <= length <= MAX_BODY:
            return self.reply_early(411 if length < 0 else 413, {"error": {"message": "bad Content-Length"}})
        body = self.rfile.read(length)
        if action:
            return self.manage(action, body)
        pool = next(iter(self.pools.values()))
        if self.named:
            try:
                req = json.loads(body)
                name = req.get("model")
            except (ValueError, AttributeError):
                return self.reply(400, {"error": {"message": "body is not a JSON object", "type": "invalid_request_error"}})
            model = self.find_model(name)
            if model:
                pool = self.pools[model]
                if name != model:
                    # A backend returns 404 for any name but its served name.
                    req["model"] = model
                    body = json.dumps(req).encode()
            elif len(self.pools) > 1:
                return self.reply(400, {"error": {
                    "message": f"unknown model {name!r}. {'Known' if self.manager else 'Loaded'} models: {', '.join(self.pools)}",
                    "type": "invalid_request_error", "param": "model"}})
        key = session_key(self.headers, body)
        if self.manager is None:
            return self.proxy(pool, "POST", body, key)
        try:
            with self.manager.use(model):
                self.proxy(pool, "POST", body, key)
        except self.manager.Refused as e:
            self.refuse(e)

    def refuse(self, e):
        self.reply(e.status, {"error": {"message": str(e), "type": e.kind}})

    def manage(self, action, body):
        try:
            req = json.loads(body or b"{}")
            if not isinstance(req, dict):
                raise ValueError
        except ValueError:
            return self.reply(400, {"error": {"message": "body is not a JSON object", "type": "invalid_request_error"}})
        try:
            if action in ("load", "unload"):
                model = self.find_model(req.get("model"))
                if model is None:
                    raise self.manager.Refused(400, "unknown_model", f"unknown model {req.get('model')!r}. "
                                                                     f"Known models: {', '.join(self.pools)}")
                args = (model, req.get("slots")) if action == "load" else (model,)
            else:
                args = (req.get("slots"), req.get("note", "")) if action == "reserve" else (req.get("slots"),)
            getattr(self.manager, action)(*args)
            self.reply(200, self.manager.status())
        except self.manager.Refused as e:
            self.refuse(e)

    def proxy(self, pool, method, body, key):
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() in FORWARD and not (self.api_key and k.lower() == "authorization")}
        tried = set()
        while True:
            picked = pool.acquire(key, tried)
            if picked is None:
                return self.reply(503, {"error": {"message": "no healthy backend"}})
            i, address = picked
            conn = http.client.HTTPConnection(*address, timeout=CONNECT_TIMEOUT)
            try:
                try:
                    conn.connect()
                    conn.sock.settimeout(READ_TIMEOUT)
                    conn.request(method, self.path, body=body, headers=headers)
                    resp = conn.getresponse()
                except socket.timeout:
                    # Do not send a long request a second time after a timeout.
                    return self.reply(504, {"error": {"message": "backend timeout"}})
                except (OSError, http.client.HTTPException):
                    with pool.lock:
                        if i in pool.healthy:
                            pool.healthy[i] = False
                    tried.add(i)
                    continue
                return self.relay(resp, address, i)
            finally:
                conn.close()
                pool.release(i)

    def relay(self, resp, address, i):
        length = resp.getheader("Content-Length")
        chunked = length is None and self.request_version == "HTTP/1.1"
        self.send_response(resp.status)
        for name in ("Content-Type", "Cache-Control", "Retry-After"):
            if resp.getheader(name):
                self.send_header(name, resp.getheader(name))
        self.send_header("X-DP4-Replica", str(i))
        self.send_header("X-DP4-Backend", str(address[1]))
        if length is not None:
            self.send_header("Content-Length", length)
        elif chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.close_connection = True
        if self.close_connection:
            self.send_header("Connection", "close")
        try:
            self.end_headers()
            while True:
                try:
                    data = resp.read1(65536)
                except (OSError, http.client.HTTPException):
                    # No final chunk, so the client sees a cut stream.
                    self.close_connection = True
                    return
                if not data:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
                self.wfile.flush()
            if resp.length:
                self.close_connection = True
            elif chunked:
                self.wfile.write(b"0\r\n\r\n")
        except OSError:
            # The client left. Closing the backend socket cancels its request.
            self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256
    networks = None  # None: any client

    def verify_request(self, request, client_address):
        ip = ipaddress.ip_address(client_address[0])
        return self.networks is None or any(ip in n for n in self.networks)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_router(host, port, models, health_interval=2.0, named=False):
    pools = {m: Pool(b) for m, b in models.items()}
    handler = type("BoundHandler", (Handler,), {"pools": pools, "named": named})
    server = Server((host, port), handler)

    def watch():
        while True:
            for pool in pools.values():
                pool.probe()
            time.sleep(health_interval)

    threading.Thread(target=watch, daemon=True).start()
    return server, pools


def selftest():
    gate = threading.Event()

    class Mock(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def chunk(self, data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.chunk(b"data: first\n\n")
            gate.wait(10)
            self.chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")

    def start(server):
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        return server

    mocks = [start(Server(("127.0.0.1", 0), Mock)) for _ in range(4)]
    router, pools = make_router("127.0.0.1", 0, {"default": [m.server_address for m in mocks]}, 0.1)
    pool = pools["default"]
    start(router)

    def open_stream(text, sid=None, path="/v1/chat/completions"):
        conn = http.client.HTTPConnection(*router.server_address, timeout=15)
        body = {"stream": True, "messages": [{"role": "system", "content": "s"},
                                             {"role": "user", "content": text}]}
        if path == "/v1/completions":
            body = {"stream": True, "prompt": text}
        conn.request("POST", path, json.dumps(body), {"X-Session-Id": sid} if sid else {})
        resp = conn.getresponse()
        assert resp.status == 200, resp.status
        return conn, resp, int(resp.getheader("X-DP4-Replica"))

    def finish(stream):
        conn, resp, i = stream
        data = resp.read()
        conn.close()
        assert data.endswith(b"data: [DONE]\n\n"), data
        return i

    def idle():
        deadline = time.time() + 5
        while any(pool.inflight.values()) and time.time() < deadline:
            time.sleep(0.01)
        assert not any(pool.inflight.values()), pool.inflight

    # The first event must arrive while the backend still holds the second one.
    s = open_stream("sse")
    assert s[1].read1(100) == b"data: first\n\n" and not gate.is_set()
    gate.set()
    finish(s)
    print("PASS sse streaming (first event arrived before the backend finished)")

    for path in ("/v1/chat/completions", "/v1/completions"):
        picks = {finish(open_stream("same conversation", path=path)) for _ in range(6)}
        assert len(picks) == 1, picks
    picks = {finish(open_stream(f"turn {n}", sid="abc")) for n in range(6)}
    assert len(picks) == 1, picks
    spread = {finish(open_stream(f"conversation {n}")) for n in range(32)}
    assert len(spread) == 4, spread
    print("PASS sticky routing (prefix and X-Session-Id), 32 prefixes reached 4 replicas")

    for label, text in (("one shared prefix", lambda n: "shared"), ("16 distinct prefixes", lambda n: f"b16 {n}")):
        idle()
        gate.clear()
        streams = [open_stream(text(n)) for n in range(16)]
        counts = [sum(1 for s in streams if s[2] == i) for i in range(4)]
        gate.set()
        for s in streams:
            finish(s)
        assert counts == [4, 4, 4, 4], counts
        print(f"PASS B=16 {label}: {counts}")

    idle()
    home = finish(open_stream("failover"))
    address = mocks[home].server_address
    mocks[home].shutdown()
    mocks[home].server_close()
    other = finish(open_stream("failover"))
    assert other != home and not pool.healthy[home], (home, other)
    assert finish(open_stream("failover")) == other
    mocks[home] = start(Server(address, Mock))
    time.sleep(0.5)
    assert all(pool.healthy.values()), pool.healthy
    print(f"PASS failover (replica {home} down, served by {other}, replica {home} healthy again)")
    router.shutdown()
    for m in mocks:
        m.shutdown()
    multi_selftest(Mock, start, gate)
    print("SELFTEST OK")


def multi_selftest(mock_class, start, gate):
    gate.set()
    a, b, c = "qwen4-35b", "qwen38-27b", "muse-1.5"
    for name, layout in (("4+4", {a: 2, b: 2}), ("4+2+2", {a: 2, b: 1, c: 1})):
        mocks = {m: [start(Server(("127.0.0.1", 0), mock_class)) for _ in range(n)] for m, n in layout.items()}
        ports = {m: {x.server_address[1] for x in v} for m, v in mocks.items()}
        router, pools = make_router("127.0.0.1", 0, {m: [x.server_address for x in v] for m, v in mocks.items()},
                                    0.1, named=True)
        start(router)

        def call(method, path, body=None):
            conn = http.client.HTTPConnection(*router.server_address, timeout=15)
            conn.request(method, path, json.dumps(body) if body else None)
            resp = conn.getresponse()
            data, port = resp.read(), resp.getheader("X-DP4-Backend")
            conn.close()
            return resp.status, data, int(port) if port else None

        def chat(model, text, path="/v1/chat/completions"):
            body = {"model": model, "stream": True, "messages": [{"role": "user", "content": text}]}
            status, data, port = call("POST", path, body)
            assert status == 200 and data.endswith(b"[DONE]\n\n"), (status, data)
            return port

        for m in layout:
            assert {chat(m, f"c{n}") for n in range(24)} == ports[m], m
            assert len({chat(m, "same prefix") for _ in range(6)}) == 1, m
            assert chat(m, "p", "/v1/completions") in ports[m], m
        for alias, m in (("Qwen4", a), ("Qwen/Qwen3.8-27B", b), ("QWEN4-35B", a)):
            assert chat(alias, "x") in ports[m], alias
        status, data, _ = call("GET", "/v1/models")
        listed = json.loads(data)
        assert status == 200 and listed["object"] == "list" and [d["id"] for d in listed["data"]] == list(layout)
        for bad in ("gpt-9", None) + (() if c in layout else (c,)):
            status, data, port = call("POST", "/v1/chat/completions", {"model": bad, "messages": []})
            message = json.loads(data)["error"]["message"]
            assert status == 400 and port is None and all(m in message for m in layout), (bad, status, message)
        status, data, _ = call("GET", "/health")
        health = json.loads(data)["models"]
        assert status == 200 and {m: v["healthy"] for m, v in health.items()} == layout, health
        status, data, _ = call("GET", "/stats")
        routing = {m: v["routing"] for m, v in json.loads(data)["models"].items()}
        assert status == 200 and all(r["sticky"] >= 5 and r["new"] >= 25 for r in routing.values()), routing
        assert all(h < layout[m] for m, p in pools.items() for h in p.homes.values())
        for x in mocks[b]:
            x.shutdown()
            x.server_close()
        time.sleep(0.4)
        status, _, _ = call("GET", "/health")
        assert status == 503, status
        status, _, port = call("POST", "/v1/chat/completions", {"model": b, "messages": []})
        assert status == 503 and port is None, (status, port)
        assert chat(a, "still served") in ports[a]
        print(f"PASS {name}: per-model routing, sticky inside each pool, aliases, /v1/models, /health, /stats, "
              f"400 on unknown model, a down pool returns 503 and does not use another pool")
        router.shutdown()
        router.server_close()
        for v in mocks.values():
            for x in v:
                if x not in mocks[b]:
                    x.shutdown()


def managed_handler(manager, api_key):
    if not api_key:
        raise ValueError("the API key is empty")
    return type("ManagedHandler", (Handler,), {"pools": manager.pools, "named": True, "manager": manager,
                                               "api_key": api_key})


def local_addresses():
    """The addresses to listen on: loopback, the network cards' private IPv4 addresses, and the tailnet address.
    Also the networks that may connect. Linux lets a VM on a bridge reach the LAN address, so the listen address alone
    does not keep the VMs out."""
    out, networks = {"127.0.0.1"}, {ipaddress.ip_network("127.0.0.0/8")}
    links = json.loads(subprocess.run(["ip", "-j", "-4", "addr"], capture_output=True, check=True, timeout=10).stdout)
    for link in links:
        tailnet = link["ifname"] == "tailscale0"
        if not tailnet and not os.path.exists(f"/sys/class/net/{link['ifname']}/device"):
            continue
        for a in link["addr_info"]:
            ip = ipaddress.ip_address(a["local"])
            if tailnet or (ip.is_private and not ip.is_link_local):
                out.add(a["local"])
                networks.add(ipaddress.ip_network("100.64.0.0/10" if tailnet else f"{ip}/{a['prefixlen']}", strict=False))
    return out, networks


def follow_addresses(servers, port, handler, find=local_addresses):
    """Open a listener on each new address, and close the listener of an address that is gone."""
    want, networks = find()
    for ip in set(servers) - want:
        old = servers.pop(ip)
        old.shutdown()
        old.server_close()
        print(f"dp4_router: closed {ip}", flush=True)
    for s in servers.values():
        s.networks = networks
    for ip in want - set(servers):
        try:
            servers[ip] = Server((ip, port), handler)
        except OSError as e:
            if ip == "127.0.0.1":
                raise
            print(f"dp4_router: cannot listen on {ip} yet: {e}", flush=True)
            continue
        servers[ip].networks = networks
        threading.Thread(target=servers[ip].serve_forever, daemon=True).start()
        print(f"dp4_router: managed, http://{ip}:{port}", flush=True)


def serve_managed(args):
    from slot_manager import Manager

    with open(args.api_key_file) as f:
        api_key = f.read().strip()
    with open(args.manage) as f:
        config = json.load(f)
    manager = Manager(config, os.path.join(os.path.dirname(os.path.abspath(__file__)), "run-manager"))
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    servers, handler = {}, managed_handler(manager, api_key)
    follow_addresses(servers, args.port, handler)
    while not done.wait(15):
        try:
            follow_addresses(servers, args.port, handler)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            print(f"dp4_router: address check failed: {e}", flush=True)
    manager.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backends", help="single-model mode: local backend ports (default 8001,8002,8003,8004)")
    ap.add_argument("--pool", action="append", default=[], metavar="MODEL=URL1,URL2", help="one model pool; repeatable")
    ap.add_argument("--manage", metavar="FILE", help="slot manager mode: the models file (models.json). It listens on "
                    "loopback, the LAN addresses and the tailnet address, and ignores --host")
    ap.add_argument("--api-key-file", help="slot manager mode: a file that holds the API key")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    cpus = os.sched_getaffinity(0) & LLM_CPUS
    if cpus:
        os.sched_setaffinity(0, cpus)
    if args.selftest:
        return selftest()
    if args.manage:
        if args.pool or args.backends or not args.api_key_file:
            ap.error("--manage needs --api-key-file and takes no --pool or --backends")
        return serve_managed(args)
    if args.pool and args.backends:
        ap.error("give --pool or --backends, not both")
    models = {}
    for spec in args.pool or ["default=" + (args.backends or "8001,8002,8003,8004")]:
        model, _, urls = spec.partition("=")
        if not model or not urls or model in models:
            ap.error(f"bad or duplicate pool: {spec}")
        models[model] = []
        for url in urls.split(","):
            try:
                u = urlsplit(url if "//" in url else "//" + (url if ":" in url else "127.0.0.1:" + url))
                if u.scheme not in ("", "http") or not u.hostname or not u.port:
                    raise ValueError
            except ValueError:
                ap.error(f"bad backend URL: {url}")
            models[model].append((u.hostname, u.port))
    server, _ = make_router(args.host, args.port, models, named=bool(args.pool))
    print(f"dp4_router: http://{args.host}:{args.port} -> {models}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
