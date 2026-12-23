"""Stands in for xenithium-server in the tests and in mock_manager.py. It answers like the engine, with made-up text and speeds."""
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

arg = dict(zip(sys.argv[1:], sys.argv[2:]))
if os.environ.get("MOCK_FAIL"):
    print("this mock cannot start", flush=True)
    sys.exit(3)
time.sleep(float(os.environ.get("MOCK_LOAD_S", "0.3")))

MODEL = os.environ["XEN_SERVED_NAME"]
CONTEXT = int(arg["--context"])
SPEED = float(os.environ.get("MOCK_TOK_S", "0"))  # 0: no waiting
PROMPT_SPEED = 100 * SPEED
STORE = os.path.join(os.environ["MOCK_STORE"], MODEL.replace(":", "_")) if "MOCK_STORE" in os.environ else None  # All slots of a model share it.
KEEP_MS = 14 * 86_400_000
SENTENCES = ["This answer comes from the mock server, and no model made it.", "The real server streams its answer in the same form.",
             "Each word here counts as one token.", "The speed of this text is a setting of the mock.",
             "Try a second message, and the cached tokens go up.", "Here is some `code`, and here is a **bold** word."]
lock = threading.Lock()
count = {"generation_tokens_total": 0, "prompt_tokens_computed_total": 0}
running = {"requests": 0, "tokens": 0}
if STORE:
    os.makedirs(STORE, exist_ok=True)


class Refused(Exception):
    pass


def sessions():
    out = []
    for name in os.listdir(STORE):
        try:
            with open(os.path.join(STORE, name)) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            continue
    return {"sessions": out}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message, kind="BadRequestError"):
        self.answer({"error": {"message": message, "type": kind, "param": None, "code": status}}, status)

    def do_GET(self):
        if self.path == "/xenithium/v1/status":
            pool = int(os.environ.get("MOCK_KV_TOKENS", CONTEXT))
            with lock:
                self.answer({"slots": int(arg.get("--slots", 16)), "queue": {"running": running["requests"], "waiting": 0},
                             "kv": {"pool_tokens": pool, "used_tokens": min(pool, running["tokens"]), "full_speed_tokens": pool}})
        elif self.path == "/xenithium/v1/stats":
            with lock:
                self.answer({"t_ms": int(time.time() * 1000), "counters": dict(count)})
        elif self.path == "/xenithium/v1/sessions" and STORE:
            self.answer(sessions())
        elif self.path == "/health":
            self.answer({})
        else:
            self.error(404, "Not Found", "NotFoundError")

    def do_DELETE(self):
        sid = unquote(self.path.removeprefix("/xenithium/v1/sessions/"))
        try:
            os.remove(os.path.join(STORE, sid + ".json"))
            self.answer({"deleted": True})
        except (OSError, TypeError):
            self.error(404, "Not Found", "NotFoundError")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(req.get("hold_s", 0))
        try:
            self.generate(req)
        except Refused as e:
            self.error(400, str(e))
        except ConnectionError:
            self.close_connection = True

    def generate(self, req):
        text = str(req.get("messages") or req.get("prompt"))
        prompt, limit = max(1, len(text) // 4), req.get("max_tokens") or 100_000
        if prompt + (req.get("max_tokens") or 1) > CONTEXT:
            raise Refused(f"This model's maximum context length is {CONTEXT} tokens, and the request has {prompt} and {limit} more.")
        if req.get("mock_error") == "refuse":  # The message quotes the chat, as an error of the engine can.
            raise Refused(f"cannot read {text}")
        words = " ".join(random.Random(req.get("seed")).sample(SENTENCES, 5)).split(" ")
        thinks = (req.get("chat_template_kwargs") or {}).get("enable_thinking", True) and SPEED
        plan = [("reasoning", w) for w in "First I read the question, and then I write the text of the mock.".split() if thinks]
        plan += [("content", w) for w in (["marmalade"] if "marmalade" in text else words if SPEED else ["ok"])]
        plan, end = plan[:limit], "length" if len(plan) > limit else "stop"
        out = ""
        for i, (kind, w) in enumerate(plan):
            out += w + " " if kind == "content" else ""
            if any(s in out for s in req.get("stop") or []):
                plan, end = plan[:i], "stop"
                break
        sid, cached = req.get("session_id"), 0
        path = os.path.join(STORE, sid + ".json") if STORE and sid else None
        if path and os.path.exists(path):
            with open(path) as f:
                cached = min(json.load(f)["tokens"], prompt - 1)
        began = time.monotonic()
        with lock:
            running["requests"] += 1
            running["tokens"] += prompt
        try:
            if SPEED:
                time.sleep((prompt - cached) / PROMPT_SPEED + 0.05)
            first = time.monotonic()
            with lock:
                count["prompt_tokens_computed_total"] += prompt - cached
            if req.get("stream"):
                self.stream(req, plan)
            else:
                time.sleep(len(plan) / SPEED if SPEED else 0)
                with lock:
                    count["generation_tokens_total"] += len(plan)
            spent = time.monotonic() - first
        finally:
            with lock:
                running["requests"] -= 1
                running["tokens"] -= prompt
        if path:
            now = int(time.time() * 1000)
            with open(path + ".tmp", "w") as f:
                json.dump({"id": sid, "tokens": prompt + len(plan), "last_used_at_ms": now, "expires_at_ms": now + KEEP_MS, "bytes": 40_000 * prompt, "level": "disk"}, f)
            os.replace(path + ".tmp", path)
        ttft = first - began
        last = {"usage": {"prompt_tokens": prompt, "completion_tokens": len(plan), "total_tokens": prompt + len(plan), "prompt_tokens_details": {"cached_tokens": cached, "cache_source": "disk" if cached else "none"}},
                "timings": {"cache_n": cached, "prompt_n": prompt - cached, "prompt_ms": 1000 * ttft, "prompt_per_second": (prompt - cached) / max(ttft, 1e-3),
                            "predicted_n": len(plan), "predicted_ms": 1000 * spent, "predicted_per_second": len(plan) / max(spent, 1e-3), "ttft_ms": 1000 * ttft}}
        if req.get("stream"):
            usage = (req.get("stream_options") or {}).get("include_usage")
            if req.get("mock_error") == "stop":
                self.part(b"data: " + json.dumps({"error": {"message": f"model error at {text}", "type": "InternalServerError", "param": None, "code": 500}}).encode() + b"\n\n")
            else:
                self.event([{"index": 0, "delta": {}, "finish_reason": end}], {} if usage else {"timings": last["timings"]})
            if usage:
                self.event([], last)
            self.part(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        said = {k: " ".join(w for kind, w in plan if kind == k) or None for k in ("reasoning", "content")}
        self.answer({"id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()), "model": req["model"],
                     "choices": [{"index": 0, "message": {"role": "assistant", **said}, "finish_reason": end}], **last,
                     # For the tests: what this server got from the manager.
                     "mock": {"served": MODEL, "cards": os.environ["ZE_AFFINITY_MASK"], "auth": self.headers.get("Authorization"), "args": sys.argv[1:],
                              "nodes": sorted(os.listdir("/dev/dri")) if os.path.isdir("/dev/dri") else [], "request": {k: v for k, v in req.items() if k != "messages"}}})

    def stream(self, req, plan):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        for kind, w in plan:
            time.sleep(1 / SPEED if SPEED else 0)
            with lock:
                count["generation_tokens_total"] += 1
            self.event([{"index": 0, "delta": {kind: w + " "}, "finish_reason": None}])

    def event(self, choices, more=()):
        self.part(b"data: " + json.dumps({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL,
                                          "choices": choices, **dict(more)}).encode() + b"\n\n")

    def part(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()


class Server(ThreadingHTTPServer):
    request_queue_size = 256


Server(("127.0.0.1", int(arg["--port"])), H).serve_forever()
