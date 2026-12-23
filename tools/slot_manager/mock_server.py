"""Stands in for xenithium-server in test_slot_manager.py."""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

arg = dict(zip(sys.argv[1:], sys.argv[2:]))
if os.environ.get("MOCK_FAIL"):
    sys.exit(3)
time.sleep(float(os.environ.get("MOCK_LOAD_S", "0.3")))


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def answer(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer({})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(req.get("hold_s", 0))
        text = str(req.get("messages"))
        self.answer({"choices": [{"message": {"content": "marmalade" if "marmalade" in text else "ok"}}],
                     "usage": {"prompt_tokens": len(text.split()), "completion_tokens": 9}, "model": req["model"], "served": os.environ["XEN_SERVED_NAME"], "cards": os.environ["ZE_AFFINITY_MASK"], "nodes": sorted(os.listdir("/dev/dri")) if os.path.isdir("/dev/dri") else [],
                     "auth": self.headers.get("Authorization"), "context": arg["--context"]})


ThreadingHTTPServer(("127.0.0.1", int(arg["--port"])), H).serve_forever()
