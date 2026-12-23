"""The HTTP side of the slot manager. API.md is its contract. Standard library only."""
import hashlib
import hmac
import http.client
import json
import re
import select
import socket
import time
import uuid
from urllib.parse import parse_qs, unquote, urlsplit

from dp4_router import CONNECT_TIMEOUT, READ_TIMEOUT, Handler, session_key
from sessions import VALID
from slot_manager import Refused

ANSWER_TOKENS = 8192  # KV tokens to plan for an answer whose request sets no lower limit. The engine uses the same number.
BYTES_PER_TOKEN = 4
IMAGE_TOKENS = 1024  # The most that one image needs with the engine's default size limit.
HEADERS_AFTER_S = 1.0  # A streamed request that waits longer gets its headers, and then the status comments.
CHATS = ("/v1/chat/completions", "/v1/completions")
STORED_TOKENS = 2048  # The engine stores blocks of 1,024 tokens, so a shorter chat can have nothing in the store.


class ClientLeft(Exception):
    pass


def managed_handler(manager, api_key, owner_key_sha256=None):
    """owner_key_sha256: the hash of the second key, which only the chat site has. Without it, nobody can take cards back."""
    if not api_key:
        raise ValueError("the API key is empty")
    return type("BoundManagedHandler", (ManagedHandler,), {"manager": manager, "api_key": api_key, "owner_key_sha256": owner_key_sha256 or None})


class ManagedHandler(Handler):
    manager = None
    api_key = owner_key_sha256 = None
    retry_after = None
    moved = None  # A note for the client: the name that it sent means another model now.
    note = None  # The numbers of a chat request, for its log line.

    def authorized(self):
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), self.api_key.encode()):
            return True
        self.reply_early(401, {"error": {"message": "missing or wrong API key. Send: Authorization: Bearer <key>",
                                         "type": "authentication_error"}})
        return False

    def not_found(self):
        self.reply_early(404, {"error": {"message": "no such call", "type": "not_found"}})

    def refuse(self, e):
        self.retry_after = e.extra.get("retry_after")
        self.reply(e.status, {**self.error_of(e), **{k: v for k, v in e.extra.items() if k != "retry_after"}})

    @staticmethod
    def error_of(e):
        again = {"code": e.status, "retry_after": e.extra["retry_after"]} if "retry_after" in e.extra else {}
        return {"error": {"message": str(e), "type": e.kind, **again}}

    def end_headers(self):
        if self.retry_after:
            self.send_header("Retry-After", str(self.retry_after))
            self.retry_after = None
        if self.moved:
            self.send_header("X-Model-Moved", self.moved)
            self.moved = None
        super().end_headers()

    def reply(self, status, obj):
        if self.command == "POST" and status >= 400 and self.note is None and not self.path.startswith("/manager/"):
            self.note = {"id": self.request_id, "model": self.word(self.sent_model), "status": status, "end": obj["error"]["type"]}
            self.write_line()
        super().reply(status, obj)

    def word(self, text):
        """A name from outside, for the log: no spaces, no other text and not the API key."""
        return re.sub(r"[^A-Za-z0-9._:@/-]", "", text.replace(self.api_key, ""))[:80] or None if isinstance(text, str) else None

    def write_line(self):
        self.note["total_ms"] = self.ms()
        self.manager.log("request " + " ".join(f"{k}={v}" for k, v in self.note.items() if v is not None).replace(self.api_key, "KEY"))

    def do_GET(self):
        url = urlsplit(self.path)
        m, path = self.manager, url.path
        if path == "/health":
            return self.reply(200, {"status": "ok"})
        if not self.authorized():
            return
        try:
            if path == "/v1/models":
                self.reply(200, m.models())
            elif path in ("/manager/state", "/manager/status"):
                self.reply(200, m.state())
            elif path == "/manager/options":
                name = parse_qs(url.query).get("model", [None])[0]
                self.reply(200, {"options": m.catalog.option_list(self.ids(name)[0] if name else None)})
            elif path == "/manager/sessions":
                self.reply(200, m.session_list())
            elif path == "/manager/holds":
                self.reply(200, {**(out := m.holds.show()), "rules": {**out["rules"], "take_back": bool(self.owner_key_sha256)}})
            elif path.startswith("/manager/holds/"):
                self.reply(200, m.holds.show(path.removeprefix("/manager/holds/"), self.headers.get("X-Hold-Secret")))
            elif path.startswith("/manager/sessions/"):
                self.reply(200, m.session_list(unquote(path.removeprefix("/manager/sessions/"))))
            else:
                self.not_found()
        except Refused as e:
            self.refuse(e)

    def do_DELETE(self):
        if not self.authorized():
            return
        path = urlsplit(self.path).path
        if not path.startswith("/manager/sessions/"):
            return self.not_found()
        try:
            self.reply(200, self.manager.delete_session(unquote(path.removeprefix("/manager/sessions/"))))
        except Refused as e:
            self.refuse(e)

    def do_POST(self):
        self.arrived, self.note, self.sent_model, self.moved = time.monotonic(), None, None, None
        self.request_id = self.headers.get("X-Request-Id") or ""
        if not VALID.fullmatch(self.request_id):
            self.request_id = uuid.uuid4().hex
        if not self.authorized():
            return
        path = urlsplit(self.path).path
        action = path.removeprefix("/manager/")
        hold = re.fullmatch(r"holds(?:/([^/]+)/(renew|release|take_back))?", action)
        if path not in CHATS and not hold and (action == path or action not in ("load", "unload", "cancel", "reserve", "release")):
            return self.not_found()
        body = self.read_body()
        if body is None:
            return
        try:
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                req = None
            if not isinstance(req, dict):
                raise Refused(400, "invalid_request_error", "body is not a JSON object")
            if path in CHATS:
                self.sent_model = req.get("model")
                self.generate(req, body)
            elif hold:
                self.hold(req, *hold.groups())
            else:
                getattr(self, action)(req)
        except Refused as e:
            self.refuse(e)

    def ids(self, name):
        ids = self.manager.catalog.find(name)
        if not ids:
            raise Refused(400, "unknown_model", f"unknown model {name!r}. Known models: {', '.join(self.manager.specs)}")
        return ids

    # ---- the manager's calls

    def flags(self, req, **defaults):
        out = {k: req.get(k, v) for k, v in defaults.items()}
        for k, v in out.items():
            if type(v) is not bool:
                raise Refused(400, "invalid_request_error", f"{k} must be true or false")
        return out

    def slot(self, req):
        s = req.get("slot", "auto")
        if s is not None and s != "auto" and (type(s) is not int or not 0 <= s <= 3):
            raise Refused(400, "invalid_request_error", 'slot must be 0 to 3, or "auto"')
        return None if s == "auto" else s

    def load(self, req):
        flags = self.flags(req, confirm=False, dry_run=False, wait=True, wait_for_cards=False)
        catalog, ids = self.manager.catalog, self.ids(req.get("model"))
        model = catalog.choose(ids, req.get("weight_quant"), req.get("kv_format"))
        if model is None:
            raise Refused(400, "invalid_request_error", f"{catalog.specs[ids[0]]['root']} has no variant with these formats. See GET /v1/models")
        options = {k: req[k] for k in ("context", "drafter") if req.get(k) is not None}
        out = self.manager.load(model, options, self.slot(req), req.get("slots"), **flags, agent=self.is_agent(req))
        self.reply(202 if out["result"] in ("loading", "waiting") else 200, out)

    def unload(self, req):
        flags, slot = self.flags(req, confirm=False, wait=True), self.slot(req)
        if req.get("model") is None and slot is None:
            raise Refused(400, "invalid_request_error", "give a model, a slot, or both")
        out = self.manager.unload(self.ids(req["model"]) if req.get("model") is not None else None, slot, **flags, agent=self.is_agent(req))
        self.reply(202 if out["result"] == "unloading" else 200, out)

    def cancel(self, req):
        self.reply(200, self.manager.cancel(self.ids(req.get("model"))))

    def reserve(self, req):
        self.manager.reserve(req.get("slots"), req.get("note", ""))
        self.reply(200, self.manager.state())

    def release(self, req):
        self.manager.release(req.get("slots"))
        self.reply(200, self.manager.state())

    def hold(self, req, hid, step):
        holds = self.manager.holds
        if hid is None:
            out = holds.ask(req)
        else:
            if step == "take_back":
                self.check_owner()
            out = holds.take_back(hid) if step == "take_back" else getattr(holds, step)(hid, req)
        self.reply(202 if out["state"] == "queued" else 200, out)

    def check_owner(self):
        """Only the hash is on this computer, because the programs of agents can read the files here."""
        if not self.owner_key_sha256:
            raise Refused(403, "take_back_off", "this server has no key of the chat site, so nobody can take cards back")
        if not hmac.compare_digest(hashlib.sha256(self.headers.get("X-Owner-Key", "").encode()).hexdigest(), self.owner_key_sha256):
            raise Refused(403, "wrong_owner_key", "only the owner can take cards back, on the chat site. Ask for a hold: the holder then hands the cards off")

    # ---- a chat request

    def generate(self, req, body):
        m = self.manager
        session = req.get("session_id") or self.headers.get("X-Session-Id")
        if session is not None and not (isinstance(session, str) and VALID.fullmatch(session)):
            raise Refused(400, "invalid_request_error", "session_id must be 1 to 128 of the characters A-Z a-z 0-9 . _ : @ -")
        name = req.get("model")
        model = m.choose_loaded(self.ids(name), session)
        accepted = self.flags(req, accept_model_change=False)["accept_model_change"]
        req.pop("accept_model_change", None)
        self.moved = m.check_same_model(session, name, model, accepted)
        req["model"] = model
        if session:
            req["session_id"] = session
        agent = self.is_agent(req)
        req["session_class"] = "agent" if agent else "chat"  # For the KV store of the engine: when it is full, the chats of agents go first.
        self.check_images(req, m.specs[model])
        self.set_thinking(req, m.specs[model])
        limits = [n for k in ("max_tokens", "max_completion_tokens") if type(n := req.get(k)) is int and n > 0]
        media = self.media(req)
        text = len(body) - sum(len(json.dumps(p)) for p in media)
        tokens = max(0, text) // BYTES_PER_TOKEN + IMAGE_TOKENS * len(media) + min([ANSWER_TOKENS, *limits])
        user = session or session_key(self.headers, body)
        self.stream, self.streaming = req.get("stream") is True, False
        self.note = {"id": self.request_id, "model": model, "priority": req["session_class"], "session": hashlib.sha256(session.encode()).hexdigest()[:12] if session else None,
                     "slot": None, "streams": None, "status": None, "wait_ms": None}
        t = None
        try:
            t = m.join(model, session, user, tokens, agent)
            self.serve_ticket(t, json.dumps(req).encode())
        except Refused as e:
            self.note.update(status=e.status, end=e.kind)
            if not self.streaming:
                raise
            self.send_error_event(self.error_of(e)["error"])
        except (ClientLeft, ConnectionError, socket.timeout):
            self.note["end"] = "client_left"
            self.close_connection = True
        finally:
            if t:
                m.leave(t)
            self.write_line()

    def is_agent(self, req):
        """From the body or the header. If they disagree, it is an agent."""
        values = [req.pop("priority", None) or "chat", self.headers.get("X-Priority") or "chat"]
        if any(v not in ("chat", "agent") for v in values):
            raise Refused(400, "invalid_request_error", 'priority must be "chat" or "agent"')
        return "agent" in values

    @staticmethod
    def media(req):
        """The image and video parts of a request."""
        messages = req.get("messages") if isinstance(req.get("messages"), list) else []
        parts = [p for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list) for p in m["content"] if isinstance(p, dict)]
        return [p for p in parts if p.get("type") in ("image_url", "input_image", "video_url") or "image_url" in p or "video_url" in p]

    def check_images(self, req, spec):
        if not spec.get("images") and self.media(req):
            raise Refused(400, "images_not_supported", f"{spec['root']} takes only text here. Send no image. GET /v1/models has \"images\": true for a model that takes them")

    @staticmethod
    def set_thinking(req, spec):
        """"thinking" is this API's own field. The engine takes enable_thinking in the arguments of the chat template."""
        on = req.pop("thinking", None)
        if on is None:
            return
        if type(on) is not bool:
            raise Refused(400, "invalid_request_error", "thinking must be true or false")
        if spec.get("thinking_switch"):
            req["chat_template_kwargs"] = {**(req.get("chat_template_kwargs") or {}), "enable_thinking": on}
            if not on:  # The engine refuses an effort for a request that does not think.
                req.pop("reasoning_effort", None)
        elif not on:
            raise Refused(400, "invalid_request_error", f"{spec['root']} always thinks. Use reasoning_effort: low for short thinking")

    def ms(self):
        return round(1000 * (time.monotonic() - self.arrived))

    def serve_ticket(self, t, body):
        while True:
            self.wait_for_slot(t)
            r = t.replica
            self.note.update(slot=r.key, streams=r.inflight, wait_ms=self.ms())
            conn = http.client.HTTPConnection("127.0.0.1", r.port, timeout=CONNECT_TIMEOUT)
            try:
                try:
                    conn.connect()
                    conn.sock.settimeout(READ_TIMEOUT)
                    t.sock = conn.sock
                    self.check_cut(t)
                    conn.request("POST", self.path, body=body, headers={"Content-Type": "application/json", "X-Request-Id": self.request_id})
                    resp = conn.getresponse()
                except socket.timeout:  # Do not send a long request a second time after a timeout.
                    raise Refused(504, "timeout", "the model server did not answer in time")
                except (OSError, http.client.HTTPException):
                    self.check_cut(t)
                    r.healthy = False
                    t.tried.add(r.key)
                    self.manager.leave_replica(t)
                    continue
                return self.relay_answer(t, resp)
            finally:
                conn.close()

    def check_cut(self, t):
        if t.cut:
            raise self.manager.try_again(f"A chat needs the cards of {t.model}, so this agent request had to end.", 30)

    def wait_for_slot(self, t):
        said, said_at, began = None, 0, time.monotonic()
        while not self.manager.admit(t):
            if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                raise ClientLeft
            if self.stream and time.monotonic() - began > HEADERS_AFTER_S * 0.9:
                status = self.manager.wait_status(t)
                if status != said or time.monotonic() - said_at >= 1:
                    said, said_at = status, time.monotonic()
                    self.start_stream("text/event-stream")
                    self.send_part(f": status {json.dumps(status)}\n\n".encode())

    def start_stream(self, content_type, extra=()):
        if self.streaming:
            return
        self.streaming = True
        self.send_response(200)
        for k, v in (("Content-Type", content_type), ("Cache-Control", "no-cache"), ("X-Model", self.note["model"]), ("X-Request-Id", self.request_id), *extra):
            self.send_header(k, v)
        self.chunked = self.request_version == "HTTP/1.1"
        if self.chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.close_connection = True
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.note["status"] = 200

    def send_part(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if self.chunked else data)
        self.wfile.flush()

    def end_stream(self):
        if self.chunked:
            self.wfile.write(b"0\r\n\r\n")

    def send_error_event(self, error):
        try:
            self.send_part(f"data: {json.dumps({'error': error})}\n\n".encode())
            self.end_stream()
        except OSError:
            self.close_connection = True

    def relay_answer(self, t, resp):
        kind = resp.getheader("Content-Type") or "application/json"
        if resp.status != 200 or not kind.startswith("text/event-stream"):
            return self.relay_whole(t, resp, kind)
        self.start_stream(kind, [("X-Slot", str(t.replica.key))])
        tail = b""
        while True:
            try:
                data = resp.read1(65536)
            except (OSError, http.client.HTTPException):
                self.check_cut(t)
                self.note["end"] = "cut"  # No final chunk, so the client sees a cut stream.
                self.close_connection = True
                return
            if not data:
                if b"data: [DONE]" not in tail:
                    self.check_cut(t)
                break
            tail = (tail + data)[-65536:]
            self.send_part(data)
        self.end_stream()
        lines = tail.split(b"\n")
        for line in reversed(lines):
            if line.startswith(b"data: {") and (b'"timings"' in line or b'"usage"' in line):
                try:
                    self.count(t, json.loads(line[6:]))
                    break
                except ValueError:
                    continue
        for line in lines:
            if line.startswith(b'data: {"error"'):  # The engine stopped the answer. The usage can still follow.
                self.engine_error(line[6:])
                self.note["end"] = "engine_error"

    def engine_error(self, data):
        """Only the type goes to the log. The message can quote the chat."""
        try:
            self.note["err"] = self.word(json.loads(data)["error"]["type"])
        except (ValueError, KeyError, TypeError):
            self.note["err"] = "unknown"

    def relay_whole(self, t, resp, kind):
        try:
            data = resp.read()
        except (OSError, http.client.HTTPException):
            self.check_cut(t)
            raise Refused(502, "no_answer", "the model server ended the answer too early")
        self.note["status"] = resp.status
        if resp.status >= 400:
            self.engine_error(data)
        try:
            answer = json.loads(data)
        except ValueError:
            answer = {}
        if self.streaming:  # The status comments already went out with status 200.
            return self.send_error_event(answer.get("error") or {"message": "the model server refused the request", "type": "no_answer"})
        self.send_response(resp.status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(data))), ("X-Slot", str(t.replica.key)), ("X-Model", t.model),
                     ("X-Request-Id", self.request_id)):
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        if resp.status == 200:
            self.count(t, answer)

    def count(self, t, answer):
        """The numbers of the answer, for the log line and the session."""
        times, usage = answer.get("timings") or {}, answer.get("usage") or {}
        cached = times.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        prompt = usage.get("prompt_tokens", cached + times.get("prompt_n", 0))
        said = usage.get("completion_tokens", times.get("predicted_n", 0))
        self.note.update(prompt=prompt, cached=cached, cache_source=(usage.get("prompt_tokens_details") or {}).get("cache_source"), answer=said, ttft_ms=round(times["ttft_ms"]) if "ttft_ms" in times else None,
                         prompt_tok_s=round(times.get("prompt_per_second", 0)), answer_tok_s=round(times.get("predicted_per_second", 0), 1), end="ok")
        if t.session:
            with self.manager.lock:
                row = self.manager.sessions.rows.get(t.session) or {}
                if not cached and row.get("stored") and min(row["tokens"] or 0, prompt) >= STORED_TOKENS:
                    self.note["store_miss"] = 1
                self.manager.sessions.answered(t.session, prompt + said, cached, t.replica.keeps_sessions)
