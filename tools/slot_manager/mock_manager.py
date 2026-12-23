#!/usr/bin/env python3
"""The slot manager with stand-in model servers, to build a client against it: no GPU, no model files. API.md says how to use it."""
import argparse
import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time

from catalog import load_config
from dp4_router import Server
from manager_http import managed_handler
from slot_manager import Manager

HERE = os.path.dirname(os.path.abspath(__file__))


class MockManager(Manager):
    foreign_slots = ()

    def scan_cards(self):
        vram = {}
        for c in range(8):
            r = self.on_slot(c // 2)
            vram[c] = 11.0 if c // 2 in self.foreign_slots else 0.0 if r is None else 27.4 if r.state != "loading" else 27.4 * self.progress(r.model)["percent"] / 100
        return vram, {s: [os.getpid()] for s in self.foreign_slots}

    def read_watts(self):
        self.watts = {c: self.watts.get(c) if self.is_quiet(r) and c in self.watts else (round(random.uniform(120, 150), 1), int(time.time() * 1000))
                      for c in range(8) if (r := self.on_slot(c // 2)) and r.state in ("ready", "draining")}

    def asleep(self, card):
        r = self.on_slot(card // 2)
        return r is None or self.is_quiet(r) and time.monotonic() - r.last_used > 10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--key", default="mock")
    ap.add_argument("--load-s", type=float, default=8, help="seconds for each load")
    ap.add_argument("--tok-s", type=float, default=30, help="answer tokens per second")
    ap.add_argument("--idle-minutes", type=float, default=15)
    ap.add_argument("--foreign", type=int, action="append", default=[], metavar="SLOT", help="show this slot as used by another program")
    ap.add_argument("--kv-tokens", type=int, help="KV limit of each copy. A small number makes a queue easy to see")
    ap.add_argument("--all-models", action="store_true", help="also offer the models that are not installed yet, for example the 8-card one")
    A = ap.parse_args()
    config = load_config(os.path.join(HERE, "models.json"))
    tmp = tempfile.mkdtemp(prefix="mock-manager-")
    config.update(server=[sys.executable, os.path.join(HERE, "mock_server.py")], pin=False, idle_minutes=A.idle_minutes, base_port=A.port + 11, gpu_lock=None, slot_locks=None)
    for spec in config["models"].values():
        spec.pop("server", None)
        if A.all_models:
            spec.pop("unavailable", None)
        env = {"MOCK_LOAD_S": str(A.load_s), "MOCK_TOK_S": str(A.tok_s), "MOCK_STORE": os.path.join(tmp, "store")}
        spec.update(path=HERE, env=env, load_s=A.load_s)
        for v in [*spec.get("variants", {}).values(), spec]:
            limit = A.kv_tokens or v.get("kv_limit_tokens")
            v["env"] = {**v.get("env", {}), **({"MOCK_KV_TOKENS": str(limit)} if limit else {})}
    MockManager.foreign_slots = A.foreign
    manager = MockManager(config, os.path.join(tmp, "run"))
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    server = Server((A.host, A.port), managed_handler(manager, A.key))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"mock: http://{A.host}:{A.port}, key {A.key!r}, model servers on ports {A.port + 11} to {A.port + 14}", flush=True)
    done.wait()
    manager.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
