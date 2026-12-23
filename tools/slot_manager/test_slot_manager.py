"""Mock-server tests of the slot manager: python3 -m unittest -v test_slot_manager"""
import fcntl
import glob
import hashlib
import http.client
import ipaddress
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import catalog
import dp4_router
import slot_manager
from manager_http import managed_handler
from slot_manager import Manager

HERE = os.path.dirname(os.path.abspath(__file__))
KEY, OWNER_KEY = "test-key", "test-owner-key"
SMALL = {"slots": 1, "streams": 4, "context": 1000, "path": HERE}


class SlotManagerTest(unittest.TestCase):
    base_port = int(os.environ.get("TEST_BASE_PORT", "18100"))

    def setUp(self):
        self.boot()

    def boot(self, idle_minutes=15, tmp=None, config_extra=(), **env):
        self.tmp = tmp or tempfile.mkdtemp()
        if not tmp:
            self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        SlotManagerTest.base_port += 10
        env = {"MOCK_KV_TOKENS": "1000000", "MOCK_STORE": os.path.join(self.tmp, "store"), **env}
        spec = lambda **k: {**SMALL, **k, "env": {**env, **k.get("env", {})}}
        two = {"weight_quant": "W8", "drafter_off": {"args": ["--drafter", "0"]}, "context": 9000,
               "variants": {"w8-bf16": {"kv_format": "bf16"}, "w8-int8": {"kv_format": "int8", "args": ["--pool", "7"]}}}
        config = {"server": [sys.executable, os.path.join(HERE, "mock_server.py")], "pin": False,
                  "idle_minutes": idle_minutes, "load_timeout_s": 20, "gpu_lock": os.path.join(self.tmp, "gpu.lock"), "base_port": self.base_port,
                  "models": {"a": spec(aliases=["Alias-A"]), "b": spec(), "c": spec(), "d": spec(), "e": spec(), "two": spec(**two),
                             "bad": spec(env={"MOCK_FAIL": "1"}), "big": spec(slots=4),
                             "gone": spec(path="/missing"), "soon": spec(slots=4, unavailable="no pack")}, **dict(config_extra)}
        self.m = Manager(config, os.path.join(self.tmp, "run"))
        self.server = dp4_router.Server(("127.0.0.1", 0), managed_handler(self.m, KEY, hashlib.sha256(OWNER_KEY.encode()).hexdigest()))
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def tearDown(self):
        self.m.close()
        self.server.shutdown()
        self.server.server_close()

    def call(self, method, path, body=None, key=KEY, **headers):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {**({"Authorization": f"Bearer {key}"} if key else {}), **{k.replace("_", "-"): v for k, v in headers.items()}})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp.status, data

    def chat(self, model, hold_s=0, text="x", **more):
        """The answer. On success, with what the mock server got from the manager."""
        status, data = self.call("POST", "/v1/chat/completions", {"model": model, "hold_s": hold_s, "messages": [{"role": "user", "content": text}], **more})
        return status, {**data, **data.pop("mock", {})}

    def hold(self, model, hold_s=1.5, text="x", **more):
        out = []
        t = threading.Thread(target=lambda: out.append(self.chat(model, hold_s, text, **more)))
        t.start()
        self.addCleanup(t.join)
        return t, out

    def slots(self):
        return [s.get("model") or s["state"] for s in self.call("GET", "/manager/status")[1]["slots"]]

    def model(self, i):
        return next(d for d in self.call("GET", "/v1/models")[1]["data"] if d["id"] == i)

    def until(self, check, limit=8):
        end = time.time() + limit
        while not check() and time.time() < end:
            time.sleep(0.05)
        self.assertTrue(check(), self.slots())

    def test_api_key(self):
        for key in (None, "wrong"):
            self.assertEqual(self.call("GET", "/v1/models", key=key)[0], 401)
            self.assertEqual(self.call("POST", "/manager/load", {"model": "a"}, key=key)[0], 401)
        status, data = self.chat("a")
        self.assertEqual((status, data["auth"]), (200, None))  # The key does not reach the backend.

    def test_early_errors_reach_a_client_that_still_sends(self):
        body = json.dumps({"model": "soon", "messages": [{"role": "user", "content": "x" * 200_000}]}).encode()
        chat = "/v1/chat/completions"
        for want, path, key, length in ((401, chat, None, len(body)), (401, chat, "wrong", len(body)), (404, "/v1/nothing", KEY, len(body)),
                                        (413, chat, KEY, 1 << 40), (503, chat, KEY, len(body))):
            for i in range(50):
                with socket.create_connection(self.server.server_address, timeout=10) as s:
                    head = f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {length}\r\n" + (f"Authorization: Bearer {key}\r\n" if key else "")
                    s.sendall(head.encode() + b"\r\n" + body[:1000])
                    for at in range(1000, len(body), 40_000 if i % 2 else len(body)):
                        time.sleep(0.002)  # The answer comes before the rest of the body. A reset then stops the next send.
                        s.sendall(body[at:at + (40_000 if i % 2 else len(body))])
                    self.assertIn(f" {want} ".encode(), s.recv(65536).split(b"\r\n")[0], (want, i))

    def test_listeners_follow_the_addresses(self):
        port, servers = self.base_port + 9, {}
        loopback = {ipaddress.ip_network("127.0.0.0/8")}
        handler = managed_handler(self.m, KEY)
        for want in ({"127.0.0.1", "127.0.0.2"}, {"127.0.0.1", "127.0.0.3"}):
            dp4_router.follow_addresses(servers, port, handler, lambda: (want, loopback))
            for ip in ("127.0.0.1", "127.0.0.2", "127.0.0.3"):
                conn = http.client.HTTPConnection(ip, port, timeout=5)
                if ip in want:
                    conn.request("GET", "/health")
                    self.assertEqual(conn.getresponse().status, 200)
                else:
                    self.assertRaises(OSError, conn.request, "GET", "/health")
                conn.close()
        # A client outside the allowed networks, for example a VM, gets a closed connection.
        dp4_router.follow_addresses(servers, port, handler, lambda: ({"127.0.0.1"}, {ipaddress.ip_network("10.0.0.0/8")}))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        with self.assertRaises((OSError, http.client.HTTPException)):
            conn.request("GET", "/health")
            conn.getresponse()
        conn.close()
        dp4_router.follow_addresses(servers, port, handler, lambda: (set(), set()))

    def test_loads_on_request_and_spreads_over_sockets(self):
        status, data = self.chat("alias-a")
        self.assertEqual((status, data["served"], data["model"], data["cards"]), (200, "a", "a", "0,1"))
        self.assertEqual(self.chat("b")[1]["cards"], "4,5")
        self.assertEqual(self.slots(), ["a", "free", "b", "free"])
        models = {d["id"]: d["state"] for d in self.call("GET", "/v1/models")[1]["data"]}
        self.assertEqual((models["a"], models["c"]), ("ready", "unloaded"))
        self.assertEqual(self.chat("nope")[0], 400)

    def test_evicts_longest_idle_and_never_a_busy_model(self):
        for m in "abcd":
            self.chat(m)
        self.chat("a")  # b is now idle longest
        self.assertEqual(self.chat("e")[0], 200)
        self.assertEqual(sorted(self.slots()), ["a", "c", "d", "e"])
        held = [self.hold(m) for m in "acde"]
        self.until(lambda: all(self.m.demand(m) for m in "acde"))
        status, data = self.chat("b")
        self.assertEqual((status, data["error"]["type"]), (503, "slots_busy"))
        self.assertEqual(self.call("POST", "/manager/unload", {"model": "a"})[0], 409)
        for t, out in held:
            t.join()
            self.assertEqual(out[0][0], 200)

    def test_second_pair_above_four_streams(self):
        held = [self.hold("a", 1.5, f"s{i}") for i in range(4)]
        self.until(lambda: self.m.demand("a") == 4 and "a" in self.slots())
        time.sleep(0.6)
        self.assertEqual(self.slots().count("a"), 1)
        held.append(self.hold("a", 1.5, "s4"))
        self.until(lambda: self.slots()[:2] == ["a", "a"])  # the same socket
        for t, out in held:
            t.join()
            self.assertEqual(out[0][0], 200)
        # The spare pair is idle, so another model can take it while the first pair works.
        for m in "bc":
            self.chat(m)
        keep = self.hold("a", 1.5)
        for m in "bc":
            self.hold(m)
        self.until(lambda: all(self.m.demand(m) == 1 for m in "abc"))
        self.assertEqual(self.chat("d")[0], 200)
        self.assertEqual(sorted(self.slots()), ["a", "b", "c", "d"])
        keep[0].join()
        self.assertEqual(keep[1][0][0], 200)

    @unittest.skipUnless(os.path.exists("/dev/dri/renderD128") and shutil.which("bwrap"), "needs bwrap and a render node")
    def test_sets_the_power_limit_before_a_load(self):
        self.m.nodes = [("/dev/dri/renderD128", 0)] * 8
        self.m.config["card_watt_limit"] = 150
        files = [os.path.join(self.tmp, f"cap{c}") for c in range(8)]
        for f in files:
            pathlib.Path(f).write_text("175000000\n")
        self.m.limit_file = lambda card: files[card]

        def write(path, microwatts):
            if path == files[1]:
                raise subprocess.CalledProcessError(1, "sudo")
            pathlib.Path(path).write_text(str(microwatts))
        self.m.write_limit = write
        self.assertEqual(self.chat("a")[0], 200)  # The load goes on.
        self.assertEqual([int(pathlib.Path(f).read_text()) // 10**6 for f in files[:3]], [150, 175, 175])
        warnings = [c["warning"] for c in self.call("GET", "/manager/state")[1]["cards"]]
        self.assertEqual((warnings[0], warnings[2]), (None, None))
        self.assertIn("175 W, not 150 W", warnings[1])

    def test_a_quiet_card_is_not_read(self):
        reads, joules = [], iter(range(0, 10**6, 100))
        self.m.read_energy = lambda card: (reads.append(card), next(joules))[1]
        self.m.read_temps = lambda card: (50, 60)
        self.m.config["low_power_state"] = os.path.join(self.tmp, "state.{}")
        self.assertEqual(self.chat("a")[0], 200)
        self.m.nodes = [("/dev/dri/not-there", 0)] * 8
        card = lambda: self.call("GET", "/manager/state")[1]["cards"][0]
        ended = lambda: not self.m.replicas[0].inflight  # A client has its answer a moment earlier.
        self.until(ended)
        self.m.read_sensors()  # The last read, if the loop saw the first request.
        reads.clear()
        self.m.read_sensors()
        self.assertEqual((reads, card()["asleep"]), ([], None))
        t, _ = self.hold("a", 2)
        self.until(lambda: self.m.replicas[0].inflight)
        self.m.read_sensors()
        self.m.read_sensors()
        now = card()
        self.assertEqual((now["asleep"], now["watts_note"], now["watts"] > 0), (False, None, True))
        t.join()
        self.until(ended)
        self.m.read_sensors()  # One time after the end.
        count, last = len(reads), card()
        self.m.read_sensors()
        pathlib.Path(self.tmp, "state.0").write_text("in use but quiet, low power\n")
        self.assertEqual((len(reads), card()), (count, {**last, "asleep": True, "state": "asleep", "activity": "asleep"}))
        self.assertLess(abs(last["watts_at_ms"] / 1000 - time.time()), 10)

    def test_a_saved_chat_keeps_its_weights_when_a_name_moves(self):
        new = os.path.join(self.tmp, "new")
        os.mkdir(new)
        self.assertEqual(self.chat("b", session_id="s1")[0], 200)
        self.assertEqual(self.chat("d", session_id="s1")[0], 200)  # The client chose another name itself.
        self.assertEqual(self.chat("b", session_id="s1")[0], 200)
        old = self.m.sessions.rows["s1"].copy()
        self.m.specs["c"]["path"] = self.m.specs["b"]["path"]  # Now "c" has the old weights, and "b" new ones.
        for k in self.m.specs:
            if k != "c":
                self.m.specs[k]["path"] = new
        status, data = self.chat("b", session_id="s1")
        self.assertEqual((status, data["error"]["type"], data["was"], data["now"]), (409, "model_changed", "c", "b"))
        self.assertEqual(self.chat("c", session_id="s1")[0], 200)
        self.m.sessions.rows["s1"] = old
        self.assertEqual(self.chat("b", session_id="s1", accept_model_change=True)[0], 200)
        self.assertEqual(self.chat("b", session_id="s1")[0], 200)
        # A chat of an older version of the service has no path in its row. Then moved_names helps.
        self.m.config["moved_names"] = {"b": "c"}
        self.m.sessions.rows["s2"] = {"model": "c", "models": ["c"], "slot": 0, "turns": 1, "tokens": 1, "last_cached_tokens": 0, "last_used_at_ms": old["last_used_at_ms"]}
        self.assertEqual(self.chat("b", session_id="s2")[1]["error"]["type"], "model_changed")
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "b", "messages": []}), {"Authorization": f"Bearer {KEY}"})
        resp = conn.getresponse()
        self.assertEqual((resp.status, resp.getheader("X-Model-Moved")), (200, "b means b now, before it was c"))
        conn.close()

    def test_two_weight_folders_that_the_store_cannot_tell_apart(self):
        spec = {}
        for name in ("one", "two"):
            folder = os.path.join(self.tmp, name)
            os.mkdir(folder)
            pathlib.Path(folder, "model.safetensors").write_text("x")
            os.utime(os.path.join(folder, "model.safetensors"), (1000, 1000))
            spec[name] = {"path": folder, "kv_store": True}
        self.m.specs = spec
        self.assertRaises(SystemExit, self.m.check_store)
        os.utime(os.path.join(folder, "model.safetensors"), (1000, 1001))
        self.m.check_store()

    def test_streams_and_pool_come_from_the_entry(self):
        self.m.specs["b"].update(max_streams=8, kv_pool_tokens=7000)
        self.assertEqual(self.chat("b")[0], 200)
        r = self.m.replicas[0]
        args = r.proc.args
        self.assertEqual((args[args.index("--slots") + 1], args[args.index("--kv-pool-tokens") + 1], r.engine_slots), ("8", "7000", 8))
        r.agents, r.inflight = 5, 5
        self.assertTrue(self.m.fits(r, 1, agent=True))
        r.agents, r.inflight = 6, 6
        self.assertEqual((self.m.fits(r, 1, agent=True), self.m.fits(r, 1)), (False, True))
        r.agents = r.inflight = 0

    def test_big_model_loads_only_on_request_and_drains(self):
        self.assertEqual(self.chat("big")[1]["error"]["type"], "model_not_loaded")
        t, out = self.hold("a", 1.5)
        self.until(lambda: "a" in self.slots() and sum(r.inflight for r in self.m.replicas))
        status, data = self.call("POST", "/manager/load", {"model": "big"})
        self.assertEqual((status, data["error"]["type"], data["must_unload"]), (409, "confirm_needed", [{"id": "a", "slots": [0], "running": 1, "waiting": 0}]))
        self.assertEqual(self.slots()[0], "a")
        got = []
        loader = threading.Thread(target=lambda: got.append(self.call("POST", "/manager/load", {"model": "big", "confirm": True})))
        loader.start()
        self.until(lambda: self.m.claims == dict.fromkeys(range(4), "big"))
        self.assertEqual(self.model("big")["progress"]["stage"], "waiting")
        self.assertEqual(self.chat("b")[0], 503)
        t.join()
        loader.join()
        self.assertEqual((out[0][0], got[0][0], self.slots()), (200, 200, ["big"] * 4))
        self.assertEqual(self.chat("big")[1]["cards"], "0,1,2,3,4,5,6,7")
        # big has no request now, and a small model still cannot take its slots.
        status, data = self.chat("b")
        self.assertEqual((status, data["error"]["type"]), (503, "slots_busy"))
        self.assertIn("big uses all slots", data["error"]["message"])
        self.assertEqual(self.call("POST", "/manager/reserve", {"slots": [0]})[0], 409)
        self.assertEqual(self.slots(), ["big"] * 4)
        self.assertEqual(self.call("POST", "/manager/unload", {"model": "big"})[0], 200)
        self.assertEqual(self.slots(), ["free"] * 4)

    def test_load_two_slots_uses_one_socket(self):
        self.chat("a")
        self.assertEqual(self.call("POST", "/manager/load", {"model": "b", "slots": 2})[0], 200)
        self.assertEqual(self.slots(), ["a", "free", "b", "b"])
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "slots": 2})[0], 200)
        self.assertEqual(self.slots(), ["a", "a", "b", "b"])
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "slots": 3})[0], 400)

    def test_reserve_and_external(self):
        self.chat("a")
        self.assertEqual(self.call("POST", "/manager/reserve", {"slots": [0, 1], "note": "training"})[0], 200)
        self.assertEqual(self.slots()[:2], ["reserved", "reserved"])
        self.m.foreign = lambda: {3: [os.getpid(), 2 ** 30]}  # The second PID cannot exist.
        self.assertEqual(self.chat("a")[1]["cards"], "4,5")
        code, answer = self.call("POST", "/manager/load", {"model": "big"})
        self.assertEqual(code, 503)
        with open("/proc/self/comm") as f:
            self.assertIn(f"cards held by PID {os.getpid()} ({f.read().strip()}, {os.getcwd()}), {2 ** 30}", json.dumps(answer))
        self.chat("b")
        self.assertEqual(self.slots(), ["reserved", "reserved", "b", "external"])
        self.assertEqual(Manager(self.m.config, self.m.run + "2").reserved, {})
        with open(self.m.reserved_file) as f:
            self.assertEqual(json.load(f), {"0": "training", "1": "training"})
        self.call("POST", "/manager/release", {"slots": [0, 1]})
        self.assertEqual(self.chat("c")[0], 200)
        self.assertEqual(self.call("POST", "/manager/reserve", {"slots": [7]})[0], 400)

    def test_idle_unload(self):
        self.tearDown()
        self.boot(idle_minutes=1 / 60)
        t, out = self.hold("a", 2.5)
        self.chat("b")
        self.until(lambda: self.slots().count("free") == 3)
        self.assertIn("a", self.slots())  # a request in progress keeps the model
        t.join()
        self.assertEqual(out[0][0], 200)
        self.until(lambda: self.slots() == ["free"] * 4)
        self.assertEqual(self.m.replicas, [])
        self.assertEqual(self.call("POST", "/manager/load", {"model": "big"})[0], 200)
        self.until(lambda: self.slots() == ["free"] * 4)  # the idle time also unloads a 4-slot model

    def test_variants_and_load_options(self):
        load = lambda **k: self.call("POST", "/manager/load", {"model": "two", **k})
        self.assertEqual(load(kv_format="INT8", context=5000, drafter=False)[1]["id"], "two:w8-int8")
        status, data = self.chat("two", session_id="s1")  # The bare name means the variant that is loaded.
        self.assertEqual((status, data["served"]), (200, "two:w8-int8"))
        for part in (["--context", "5000"], ["--kv", "int8"], ["--pool", "7"], ["--drafter", "0"]):
            self.assertIn(part, [data["args"][i:i + 2] for i in range(len(data["args"]))])
        m = self.model("two:w8-int8")
        self.assertEqual((m["state"], m["context"], m["drafter"], m["max_model_len"]), ("ready", 5000, False, 5000))
        # Another context needs a new start of the same variant. The other variant takes a free slot.
        status, data = load(kv_format="int8")
        self.assertEqual((status, data["must_unload"][0]["id"]), (409, "two:w8-int8"))
        self.assertEqual(load(kv_format="int8", confirm=True)[0], 200)
        self.assertEqual(self.model("two:w8-int8")["context"], 9000)
        self.assertEqual(self.chat("two:w8-bf16")[1]["served"], "two:w8-bf16")
        for bad in ({"kv_format": "int3"}, {"context": 9001}, {"context": 10}, {"slot": 4}, {"slots": 3}, {"drafter": 1}, {"confirm": "yes"}):
            self.assertEqual(load(**bad)[1]["error"]["type"], "invalid_request_error", bad)
        self.assertEqual(self.call("POST", "/manager/unload", {"model": "two"})[1]["slots"], [0, 2])  # both variants

    def test_load_on_a_slot_waits_for_the_running_request(self):
        t, out = self.hold("a", 1.5)
        self.until(lambda: any(r.inflight for r in self.m.replicas))
        dry = self.call("POST", "/manager/load", {"model": "b", "slot": 0, "dry_run": True})
        self.assertEqual((dry[0], dry[1]["must_unload"][0]["id"]), (200, "a"))
        self.assertEqual(self.call("POST", "/manager/load", {"model": "b", "slot": 0, "confirm": True, "wait": False})[0], 202)
        self.assertEqual(self.call("GET", "/manager/state")[1]["slots"][0]["state"], "draining")
        self.assertEqual(self.chat("a")[1]["cards"], "2,3")  # A new request does not wait for the old slot.
        t.join()
        self.assertEqual(out[0][0], 200)
        self.until(lambda: self.model("b")["state"] == "ready")
        self.assertEqual(self.slots(), ["b", "a", "free", "free"])

    def test_unload_with_confirm(self):
        t, out = self.hold("a", 1.5)
        self.until(lambda: any(r.inflight for r in self.m.replicas))
        self.assertEqual(self.call("POST", "/manager/unload", {"slot": 0})[1]["error"]["type"], "confirm_needed")
        self.assertEqual(self.call("POST", "/manager/unload", {"slot": 0, "confirm": True})[1], {"result": "unloaded", "slots": [0]})
        t.join()
        self.assertEqual((out[0][0], self.slots()), (200, ["free"] * 4))
        self.assertEqual(self.call("POST", "/manager/unload", {"model": "a"})[1]["result"], "not_loaded")

    def test_failed_load_in_the_background_shows_its_error(self):
        self.assertEqual(self.call("POST", "/manager/load", {"model": "bad", "wait": False})[0], 202)
        self.until(lambda: self.model("bad")["last_error"])
        self.assertIn("exited while it loaded. It said: this mock cannot start", self.model("bad")["last_error"]["message"])

    def stream(self, body):
        """Send a streamed request and return the connection, before its answer."""
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request("POST", "/v1/chat/completions", json.dumps({"stream": True, **body}), {"Authorization": f"Bearer {KEY}"})
        self.addCleanup(conn.close)
        return conn

    def test_queue_is_fair_and_shows_the_place(self):
        self.tearDown()
        self.boot(MOCK_KV_TOKENS="100")  # One request with 60 tokens at a time.
        self.call("POST", "/manager/reserve", {"slots": [1, 2, 3]})
        ask = lambda sid, hold=0.8: {"model": "a", "session_id": sid, "hold_s": hold, "max_tokens": 60, "messages": [{"role": "user", "content": sid}]}
        self.call("POST", "/manager/load", {"model": "a"})
        order, threads = [], []
        def run(sid):
            data = self.stream(ask(sid)).getresponse().read()
            order.append(sid)
            self.assertTrue(data.endswith(b"data: [DONE]\n\n"), data)
            answers.append(data)
        answers = []
        for n, sid in enumerate(["busy", "busy", "busy", "other"]):
            threads.append(threading.Thread(target=run, args=(sid,)))
            threads[-1].start()
            self.until(lambda: self.m.demand("a") == n + 1)
        line = self.call("GET", "/manager/state")[1]["queue"]
        self.assertEqual([(q["session_id"], q["place"], q["of"]) for q in line], [("other", 1, 3), ("busy", 2, 3), ("busy", 3, 3)])
        for t in threads:
            t.join()
        self.assertEqual(order, ["busy", "other", "busy", "busy"])
        self.assertIn(b': status {"state": "queued", "model": "a", "place": 1, "of": 1}', answers[-1])
        # A client that leaves the queue gives up its place.
        first, second = self.stream(ask("x", 2)), None
        self.until(lambda: any(r.inflight for r in self.m.replicas))
        second = self.stream(ask("y"))
        self.until(lambda: len(self.m.waiting("a")) == 1)
        second.close()
        self.until(lambda: not self.m.waiting("a"), 1.8)
        first.getresponse().read()

    def test_full_queue_and_error_after_the_headers(self):
        self.tearDown()
        self.boot(config_extra={"max_waiting": 1}, MOCK_KV_TOKENS="100", MOCK_LOAD_S="1.5")
        conn = self.stream({"model": "a", "messages": []})
        self.until(lambda: self.m.demand("a") == 1)
        self.assertEqual(self.chat("a")[1]["error"]["type"], "queue_full")
        answer = conn.getresponse()
        self.assertEqual(answer.status, 200)
        self.assertIn(b': status {"state": "loading", "model": "a", "stage": "loading"', answer.read1(1000))
        self.m.replicas[0].proc.kill()
        rest = answer.read()
        self.assertIn(b'"type": "load_failed"', rest)
        self.assertNotIn(b"[DONE]", rest)

    def test_no_room_starts_a_copy_on_a_free_slot(self):
        self.tearDown()
        self.boot(MOCK_KV_TOKENS="100")
        self.hold("a", 1.5, max_tokens=60)
        self.until(lambda: any(r.inflight for r in self.m.replicas))
        self.assertEqual(self.chat("a", max_tokens=60)[1]["cards"], "2,3")

    def test_session_follows_its_cache(self):
        text = "a long text " * 20
        first = self.chat("a", session_id="chat-1", text=text)[1]
        self.assertEqual(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(self.chat("a", session_id="chat-1", text=text)[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 50)
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "slots": 2})[0], 200)
        self.assertEqual({self.chat("a", session_id="chat-1", text=text)[1]["cards"] for _ in range(5)}, {"0,1"})
        # Its slot goes away. The other copy finds the cache in the store, and it is the home from now on.
        self.call("POST", "/manager/unload", {"slot": 0})
        self.assertGreater(self.chat("a", session_id="chat-1", text=text)[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 50)
        row = self.call("GET", "/manager/sessions/chat-1")[1]
        self.assertEqual((row["model"], row["slot"], row["cache"], row["turns"]), ("a", 1, "ready", 8))
        self.call("POST", "/manager/unload", {"model": "a"})
        self.assertEqual(self.call("GET", "/manager/sessions")[1]["sessions"][0]["cache"], "stored")
        # The model is not loaded, so its cache goes away at the next load.
        self.assertEqual(self.call("DELETE", "/manager/sessions/chat-1")[1]["engine"], "pending")
        self.assertEqual(self.call("GET", "/manager/sessions/chat-1")[0], 404)
        self.assertEqual(self.chat("a", session_id="chat-1", text=text)[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(self.call("DELETE", "/manager/sessions/chat-1")[1]["engine"], "deleted")
        self.assertEqual(self.chat("a", session_id="no spaces")[0], 400)

    def test_sessions_leave_after_the_days(self):
        self.chat("a", session_id="old")
        with self.m.lock:
            self.m.sessions.rows["old"]["last_used_at_ms"] -= 15 * 86_400_000
            self.m.sessions.save()
        self.assertNotIn("old", self.m.sessions.rows)

    def test_log_line_has_the_numbers_and_no_chat_text(self):
        lines = []
        self.m.log = lines.append
        self.chat("a", session_id="chat-1", text="secret words")
        self.until(lambda: any(x.startswith("request ") for x in lines))
        line = next(x for x in lines if x.startswith("request "))
        for part in ("model=a", "session=" + hashlib.sha256(b"chat-1").hexdigest()[:12], "slot=0", "streams=1", "ttft_ms=", "cached=0", "answer_tok_s=", "end=ok"):
            self.assertIn(part, line)
        self.assertNotIn("secret", "".join(lines))
        self.assertNotIn("chat-1", "".join(lines))

    def last_request(self, lines, n):
        self.until(lambda: len([x for x in lines if x.startswith("request ")]) >= n)
        return [x for x in lines if x.startswith("request ")][n - 1]

    def test_log_line_for_each_refusal_and_engine_error(self):
        lines = []
        self.m.log = lines.append
        text = "secret words"
        chat = lambda body, key=KEY, path="/v1/chat/completions": self.call("POST", path, body, key)[0]
        ask = lambda **more: {"model": "a", "messages": [{"role": "user", "content": text}], **more}
        for i, (status, end, got) in enumerate((
                (400, "unknown_model", lambda: chat(ask(model="no such\nmodel " + KEY + "z" * 99))),
                (400, "invalid_request_error", lambda: chat([text])),
                (400, "invalid_request_error", lambda: chat(ask(session_id="secret words"))),
                (401, "authentication_error", lambda: chat(ask(), key="wrong")),
                (404, "not_found", lambda: chat(ask(), path="/v1/nothing")),
                (409, "model_not_loaded", lambda: chat(ask(model="big"))),
                (503, "model_not_available", lambda: chat(ask(model="soon"))))):
            self.assertEqual(got(), status)
            line = self.last_request(lines, i + 1)
            for part in (f"status={status}", f"end={end}", "total_ms=", "id="):
                self.assertIn(part, line)
        self.assertIn(" model=nosuchmodel" + "z" * 69 + " ", self.last_request(lines, 1))
        # An error of the engine: only its type.
        self.assertEqual(chat(ask(mock_error="refuse")), 400)
        self.assertIn("err=BadRequestError", self.last_request(lines, 8))
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request("POST", "/v1/chat/completions", json.dumps(ask(mock_error="stop", stream=True, stream_options={"include_usage": True})), {"Authorization": f"Bearer {KEY}"})
        self.assertIn(b'"InternalServerError"', conn.getresponse().read())
        conn.close()
        line = self.last_request(lines, 9)
        self.assertIn("err=InternalServerError", line)
        self.assertIn("end=engine_error", line)
        self.assertEqual(len([x for x in lines if x.startswith("request ")]), 9)
        for secret in ("secret", "words", KEY):
            self.assertNotIn(secret, "".join(lines))

    def test_log_shows_a_stored_chat_that_is_not_found(self):
        lines = []
        self.m.log = lines.append
        text = "x" * 12_000
        for _ in range(2):
            self.assertEqual(self.chat("two", session_id="chat-1", text=text)[0], 200)
        self.assertNotIn("store_miss", self.last_request(lines, 1) + self.last_request(lines, 2))
        stored = glob.glob(os.path.join(self.tmp, "store", "**", "chat-1.json"), recursive=True)
        os.remove(stored[0])
        self.chat("two", session_id="chat-1", text=text)
        self.assertIn("store_miss=1", self.last_request(lines, 3))

    def test_keeps_the_last_engine_logs_without_the_quoted_answers(self):
        logs = pathlib.Path(self.m.logs)
        for i in range(12):
            (logs / "replica_0.log").write_text(f"server: load {i}\nTOOL_PARSE_MISS id=1 raw_bytes=9 tail=\"secret words\"\nserver: end\n")
            os.utime(logs / "replica_0.log", (1_800_000_000 + i, 1_800_000_000 + i))
            self.assertTrue(self.m.keep_engine_log(0))
        self.chat("a")
        kept = sorted(logs.glob("replica_0*.log"))
        self.assertEqual(len(kept), 10)
        self.assertIn("load 11", kept[-2].read_text() + kept[-1].read_text())
        self.assertNotIn("secret", "".join(p.read_text() for p in kept))
        self.assertIn("server: end", kept[0].read_text())

    def test_real_models_file(self):
        """Each option has what the site needs, and each variant starts with its own flags."""
        config = {**catalog.load_config(os.path.join(HERE, "models.json")), "pin": False, "gpu_lock": None, "slot_locks": None}
        self.assertNotIn("$ROOT", json.dumps(config))
        m = Manager(config, os.path.join(self.tmp, "real"))
        for i, spec in m.specs.items():
            for o in m.catalog.option_list(i):
                self.assertTrue(o["help"] and o["label"] and o["scope"] in ("request", "load"), o)
                self.assertTrue(o["choices"] is None or o["default"] in o["choices"], (i, o))
            cmd, _ = m.command(slot_manager.Replica(i, (0,), 1, m.default_options(i)))
            self.assertEqual(cmd.count("--kv"), int(spec["variant"] is not None), i)
        _, env = m.command(slot_manager.Replica("qwen4-35b:fp8-bf16", (0,), 1, {"context": 8192, "drafter": False}))
        self.assertFalse({"XEN_DRAFTER_MODEL", "XEN_DRAFTER_FEATURE"} & set(env))
        self.assertIn("muse-1.5", [o for o in m.catalog.option_list() if o["key"] == "top_k"][0]["defaults"])

    def test_a_load_waits_for_cards(self):
        def load(m, **more):
            return self.call("POST", "/manager/load", {"model": m, "wait_for_cards": True, "wait": False, **more})
        with open(self.m.gpu_lock_path, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            self.assertEqual(self.call("POST", "/manager/load", {"model": "a"})[1]["error"]["type"], "gpus_locked")  # as before
            self.assertEqual([load(m)[1]["result"] for m in "aab"], ["waiting"] * 3)
            self.assertEqual(load("soon")[1]["error"]["type"], "model_not_available")
            entry = self.model("a")
            self.assertEqual((entry["state"], entry["progress"]["stage"]), ("loading", "waiting_for_cards"))
            self.assertIn("a benchmark or a test holds", entry["progress"]["detail"])
            self.assertEqual([(q["kind"], q["model"]) for q in self.call("GET", "/manager/state")[1]["queue"]], [("load", "a"), ("load", "b")])
            self.assertEqual(self.call("POST", "/manager/cancel", {"model": "b"}), (200, {"result": "cancelled", "ids": ["b"]}))
            self.assertEqual(self.model("b")["state"], "unloaded")
            fcntl.flock(other, fcntl.LOCK_UN)
            self.until(lambda: self.model("a")["state"] == "ready")
            time.sleep(1.2)
            self.assertEqual(self.slots(), ["a", "free", "free", "free"])  # One copy after two presses, and nothing of b.
            self.assertEqual(self.call("POST", "/manager/cancel", {"model": "a"})[1]["result"], "not_waiting")
            self.assertEqual(load("a")[1]["result"], "loading")  # It is there already.
        self.m.load_timeout = 0.5
        self.call("POST", "/manager/unload", {"model": "a"})
        with open(self.m.gpu_lock_path, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            self.assertEqual(load("a")[1]["result"], "waiting")
            self.until(lambda: self.model("a")["state"] == "unloaded")
            self.assertIn("a benchmark or a test holds", self.model("a")["last_error"]["message"])

    def test_store_use(self):
        self.assertIsNone(self.call("GET", "/manager/state")[1]["kv_store"])
        store = os.path.join(self.tmp, "kv")
        for name, size, at in (("x/kv/a.kv", 3 << 29, 5), ("x/chats/1.json", 9, 2000), ("y/chats/2.json", 9, 1000), ("y/layout.json", 9, 5)):
            path = os.path.join(store, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.truncate(size)
            os.utime(path, (at, at))
        self.m.config.update(kv_store_dir=store, kv_store_disk_gib=200)
        self.assertEqual(self.call("GET", "/manager/state")[1]["kv_store"],
                         {"used_gib": 1.5, "limit_gib": 200, "keep_days": 14, "chats": 2, "oldest_used_at": 1000000})

    def test_not_available_yet(self):
        for status, data in (self.chat("soon"), self.call("POST", "/manager/load", {"model": "soon"})):
            self.assertEqual((status, data["error"]["type"]), (503, "model_not_available"))
            self.assertIn("not available yet", data["error"]["message"])
        self.assertEqual(self.slots(), ["free"] * 4)

    def test_gpu_lock(self):
        with open(self.m.gpu_lock_path, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            status, data = self.call("POST", "/manager/load", {"model": "big"})
            self.assertEqual((status, data["error"]["type"]), (503, "gpus_locked"))
            t, out = self.hold("a", 0)  # A chat waits for the end of the benchmark, and says why.
            self.until(lambda: self.m.waiting("a") and self.m.waiting("a")[0].blocked)
            self.assertIn("a benchmark or a test holds", self.m.wait_status(self.m.waiting("a")[0])["detail"])
            fcntl.flock(other, fcntl.LOCK_UN)
            t.join(8)
            self.assertEqual(out[0][0], 200)
            self.assertEqual(self.chat("b")[0], 200)
            with self.assertRaises(BlockingIOError):  # A benchmark waits while a model is loaded.
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.call("POST", "/manager/unload", {"model": "a"})
            with self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.call("POST", "/manager/unload", {"model": "b"})
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @unittest.skipUnless(os.path.exists("/dev/dri/renderD128") and shutil.which("bwrap"), "needs bwrap and a render node")
    def test_server_sees_only_its_own_cards(self):
        self.m.nodes = [("/dev/dri/renderD128", 0)] * 8
        data = self.chat("a")[1]
        self.assertEqual((data["nodes"], data["cards"]), (["renderD128"], "0,1"))
        proc = self.m.replicas[0].proc
        server = self.m.server_pid(self.m.replicas[0])
        self.assertNotEqual(server, proc.pid)
        with open(self.m.pid_file(self.m.replicas[0])) as f:
            self.assertEqual(int(f.read().split()[0]), server)
        time.sleep(1)
        self.assertEqual(self.chat("a")[0], 200)  # It lives longer than the request that started it.
        self.assertIs(self.m.replicas[0].proc, proc)
        self.call("POST", "/manager/unload", {"model": "a"})
        self.until(lambda: not self.m.replicas)
        self.assertEqual(proc.returncode, 128 + 15)  # bwrap returned the server's own end, so the server ended first.
        self.assertFalse(os.path.exists(f"/proc/{server}"))

    def boot_with_power(self, minutes):
        """A stand-in for idle_power.sh. It records its cards, and it answers "in use" while the file held_<cards> exists."""
        self.tearDown()
        tmp = tempfile.mkdtemp()
        script = os.path.join(tmp, "power.sh")
        with open(script, "w") as f:
            f.write(f'#!/bin/bash\n[ -e {tmp}/held_$2 ] && {{ echo "held $2" >>{tmp}/calls; exit 3; }}\necho "$*" >>{tmp}/calls\n')
        os.chmod(script, 0o755)
        open(os.path.join(tmp, "gpu.lock"), "w").close()
        self.boot(tmp=tmp, config_extra={"idle_power": script, "idle_power_minutes": minutes})

    def power_calls(self):
        try:
            with open(os.path.join(self.tmp, "calls")) as f:
                return f.read().splitlines()
        except FileNotFoundError:
            return []

    def test_idle_power_after_unload(self):
        self.boot_with_power(60)
        self.until(lambda: len(self.power_calls()) == 4)  # The pass at the start.
        self.chat("a")
        self.chat("b")
        slot = self.slots().index("b")
        self.call("POST", "/manager/unload", {"model": "b"})
        self.until(lambda: len(self.power_calls()) == 5)
        self.assertEqual(self.power_calls(), ["on 0,1", "on 2,3", "on 4,5", "on 6,7", f"on {2 * slot},{2 * slot + 1}"])

    def test_idle_power_tries_again_but_not_on_a_loaded_model(self):
        self.boot_with_power(0.5 / 60)
        self.chat("a")
        self.assertEqual(self.slots().index("a"), 0)
        held, calls = os.path.join(self.tmp, "held_6,7"), os.path.join(self.tmp, "calls")
        open(held, "w").close()
        time.sleep(0.3)
        os.truncate(calls, 0)
        self.until(lambda: self.power_calls().count("held 6,7") >= 2)
        self.assertNotIn("on 6,7", self.power_calls())
        os.remove(held)
        self.until(lambda: "on 6,7" in self.power_calls())
        self.assertNotIn("on 0,1", self.power_calls())
        with open(self.m.gpu_lock_path) as other:  # A benchmark holds the cards: no change.
            self.call("POST", "/manager/unload", {"model": "a"})
            self.until(lambda: self.lock_alone(other))
            time.sleep(0.3)
            os.truncate(calls, 0)
            time.sleep(1.2)
            self.assertEqual(self.power_calls(), [])

    @staticmethod
    def lock_alone(f):
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def test_slot_locks(self):
        self.tearDown()
        tmp = tempfile.mkdtemp()
        paths = [os.path.join(tmp, f"slot{s}.lock") for s in range(4)]
        self.boot(tmp=tmp, config_extra={"slot_locks": [[p] for p in paths]})
        def lock(path):
            p = subprocess.Popen(["flock", "--no-fork", "-w", "5", path, "sleep", "60"])
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
            return p
        test = lock(paths[0])
        self.until(lambda: self.slots()[0] == "external")
        self.assertIn(f"slot0.lock: PID {test.pid} (sleep", self.call("GET", "/manager/state")[1]["slots"][0]["note"])
        self.assertEqual([self.chat(m)[1]["cards"] for m in "abc"], ["4,5", "2,3", "6,7"])  # The other slots stay in service.
        self.assertEqual(self.call("POST", "/manager/load", {"model": "big", "confirm": True})[1]["error"]["type"], "slots_busy")
        # A test that wants the slot of a loaded model waits until it unloads.
        self.assertEqual(subprocess.run(["flock", "-n", paths[2], "true"]).returncode, 1)
        # A load that replaces a model keeps the lock between the two, also when a test already waits for it.
        lock(paths[2])
        status, data = self.call("POST", "/manager/load", {"model": "d", "slot": 2, "confirm": True})
        self.assertEqual((status, data["slots"]), (200, [2]))
        self.call("POST", "/manager/unload", {"model": "d"})
        self.until(lambda: self.slots()[2] == "external")
        self.assertEqual(self.m.kept, {})
        lock(self.m.gpu_lock_path)  # It cannot get the lock now, because models are loaded.
        self.call("POST", "/manager/unload", {"model": "b"})
        self.call("POST", "/manager/unload", {"model": "c"})
        self.until(lambda: self.slots() == ["external"] * 4)
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a"})[1]["error"]["type"], "gpus_locked")

    def boot_with_one_slot(self):
        """Another program holds slot 1, and slots 2 and 3 are reserved. Return the lock files, the log and a function that says if api_waits.sh gives 0."""
        self.tearDown()
        tmp = tempfile.mkdtemp()
        paths = [os.path.join(tmp, f"slot{s}.lock") for s in range(4)]
        self.boot(tmp=tmp, config_extra={"slot_locks": [[p] for p in paths]}, MOCK_LOAD_S="1")
        lines = []
        self.m.log = lines.append
        self.other = subprocess.Popen(["flock", "--no-fork", "-w", "5", paths[1], "sleep", "60"])
        self.addCleanup(self.other.wait)
        self.addCleanup(self.other.kill)
        self.until(lambda: self.slots()[1] == "external")
        self.assertEqual(self.call("POST", "/manager/reserve", {"slots": [2, 3], "note": "x"})[0], 200)
        shutil.copy(os.path.join(HERE, "api_waits.sh"), tmp)
        pathlib.Path(tmp, "api.key").write_text(KEY)
        env = {**os.environ, "API": "http://%s:%s" % self.server.server_address}
        return paths, lines, lambda: subprocess.run([tmp + "/api_waits.sh"], env=env, capture_output=True).returncode == 0

    def test_idle_model_makes_room_when_the_other_slots_are_held(self):
        paths, lines, waits = self.boot_with_one_slot()
        self.assertEqual(self.chat("a")[0], 200)
        t, out = self.hold("b", 0)
        said, free = [], []
        while t.is_alive():
            said.append(waits())
            free.append(subprocess.run(["flock", "-n", paths[0], "true"]).returncode)
        self.assertEqual((out[0][0], self.slots()[0]), (200, "b"))
        self.assertGreater(len(said), 5)
        self.assertEqual((set(said), set(free)), ({False}, {1}))  # No other program must stop, and none can take the slot between the two.
        self.assertIn("stopping a on slots [0]: exchange for b, slots: 0 ready, 1 external, 2 reserved, 3 reserved", lines)
        # A client that names a slot gets that slot or an error, and a load call without "confirm" changes nothing.
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "slot": 1})[1]["error"]["type"], "slots_busy")
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a"})[1]["error"]["type"], "confirm_needed")
        self.assertEqual(self.slots()[0], "b")
        # A chat that comes while the last model leaves.
        self.call("POST", "/manager/unload", {"model": "b", "wait": False})
        self.assertEqual(self.chat("c")[0], 200)

    def test_busy_model_stays_and_the_other_program_is_asked(self):
        paths, lines, waits = self.boot_with_one_slot()
        self.chat("a")
        t, out = self.hold("a", 3)
        self.until(lambda: self.m.demand("a"))
        t2, out2 = self.hold("b", 0)
        self.until(waits, 2)
        self.assertEqual(self.slots()[0], "a")
        self.other.kill()  # The other program gives slot 1 back.
        t2.join()
        self.assertEqual((out2[0][0], self.slots()[:2], t.is_alive()), (200, ["a", "b"], True))
        t.join()
        self.assertEqual(out[0][0], 200)
        self.assertFalse([x for x in lines if "exchange" in x])

    def test_requests_during_an_exchange_are_not_lost(self):
        self.boot_with_one_slot()
        self.chat("a", session_id="s1")
        stop = self.m.finish_stop
        self.m.finish_stop = lambda r: (time.sleep(0.5), stop(r))
        held = [self.hold("b", 0.5)]
        while not self.m.claims:
            time.sleep(0.01)
        self.assertEqual((self.m.claims, self.slots()[0]), ({0: "b"}, "a"))
        held += [self.hold("a", 0.2, session_id="s1"), self.hold("b", 0.5), self.hold("a", 0.2)]
        for t, out in held:
            t.join()
            self.assertEqual(out[0][0], 200)
        self.assertEqual((self.slots()[0], self.m.claims, self.m.kept), ("a", {}, {}))

    def test_agent_takes_a_free_slot_but_not_the_slot_of_a_chat(self):
        """Rules 1, 2 and 5: an agent waits, no test must stop for it, and it gets a clear error at its limit."""
        paths, lines, waits = self.boot_with_one_slot()
        self.assertEqual(self.chat("a", priority="agent")[0], 200)  # Slot 0 is free.
        self.assertEqual(self.chat("b", priority="agent")[0], 200)  # Only an agent used a, so b can have the slot.
        self.assertEqual(self.chat("b")[0], 200)
        self.assertEqual((self.model("b")["load_state"], self.model("a")["load_state"], self.model("soon")["load_state"]), ("loaded", "waits", "unavailable"))
        self.m.agent_rules["wait_minutes"] = 1.5 / 60
        t, out = self.hold("a", 0, priority="agent")
        self.until(lambda: self.m.waiting("a"))
        time.sleep(0.3)
        self.assertFalse(waits())
        self.assertEqual([q["priority"] for q in self.call("GET", "/manager/state")[1]["queue"]], ["agent"])
        self.assertEqual(self.chat("b", priority="agent")[0], 200)  # It can use the model that is there.
        t.join()
        error = out[0][1]["error"]
        self.assertEqual((out[0][0], error["type"], error["code"], error["retry_after"], self.slots()[0]), (503, "try_again", 503, 60, "b"))
        self.assertIn("priority=agent", [x for x in lines if "end=try_again" in x][0])  # Rule 6
        self.m.agent_rules["chat_minutes"] = 0
        self.assertEqual((self.model("a")["load_state"], self.chat("a", priority="agent")[0], self.slots()[0]), ("free_to_load", 200, "a"))
        # A model that a person loaded, without a chat until now.
        self.m.agent_rules["chat_minutes"] = 15
        self.assertEqual(self.call("POST", "/manager/load", {"model": "c", "confirm": True})[0], 200)
        self.assertEqual(self.chat("a", priority="agent")[0], 503)

    def test_chats_go_first_and_agents_leave_streams_free(self):
        self.m.specs["a"]["agent_streams"] = 2
        done = []
        def ask(name, **more):
            t = threading.Thread(target=lambda: done.append((name, self.chat("a", 0.6, **more)[0])))
            t.start()
            self.addCleanup(t.join)
        self.chat("a")
        for i in range(4):
            ask(f"agent{i}", priority="agent")
        self.until(lambda: self.m.demand("a") == 4)
        time.sleep(0.2)
        self.assertEqual((self.m.replicas[0].agents, len(self.m.waiting("a"))), (2, 2))
        ask("chat")
        self.until(lambda: self.m.replicas[0].inflight == 3, 1)  # The chat does not wait behind the agents.
        self.until(lambda: len(done) == 5)
        self.assertEqual({s for _, s in done}, {200})
        self.assertEqual(self.slots().count("a"), 1)  # Agents get no second copy.
        with self.m.lock:  # In the queue, a chat is before an agent that came first.
            line = [self.m.join("a", None, u, 1, agent) for u, agent in (("x", True), ("y", False), ("z", True))]
            self.assertEqual([t.user for t in self.m.waiting("a")], ["y", "x", "z"])
        for t in line:
            self.m.leave(t)

    def test_agent_requests_leave_kv_memory_for_chats(self):
        r = slot_manager.Replica("a", (0,), 1, {})
        r.kv, r.inflight, r.agents, r.tokens, r.agent_tokens = {"pool_tokens": 1000}, 1, 1, 500, 500
        self.assertEqual([self.m.fits(r, n, agent) for n, agent in ((250, True), (251, True), (500, False), (501, False))], [True, False, True, False])

    def test_chat_takes_the_cards_of_agents(self):
        """Rule 4, streamed and not: the agents get some time, then a clear error."""
        paths, lines, waits = self.boot_with_one_slot()
        self.m.agent_rules["end_s"] = 1
        self.assertEqual(self.chat("a", priority="agent")[0], 200)
        t, out = self.hold("a", 0.8, priority="agent")  # It ends in time.
        t2, out2 = self.hold("a", 20, priority="agent")
        t3, out3 = self.hold("a", 20, priority="agent", stream=True)
        self.until(lambda: self.m.replicas[0].agents == 3)
        began = time.time()
        t4, out4 = self.hold("b", 0)
        self.until(lambda: self.m.claims)
        said = waits()
        late = self.hold("a", 0, priority="agent")  # No new agent request there.
        t4.join()
        self.assertEqual((out4[0][0], self.slots()[0], said), (200, "b", False))
        self.assertLess(time.time() - began, 6)
        for x in (t, t2, t3):
            x.join()
        self.assertEqual(out[0][0], 200)
        for o in (out2, out3):
            self.assertEqual((o[0][0], o[0][1]["error"]["type"], o[0][1]["error"]["retry_after"]), (503, "try_again", 30))
        self.assertEqual(len([x for x in lines if "end=try_again" in x]), 2)
        self.assertEqual(self.m.waiting("a")[0].agent, True)
        self.m.agent_rules["wait_minutes"] = 0
        late[0].join()
        self.assertEqual(late[1][0][0], 503)

    def test_stream_of_an_agent_ends_with_a_clear_error(self):
        self.boot_with_one_slot()
        self.m.agent_rules["end_s"] = 0
        for r in self.m.specs.values():
            r["env"]["MOCK_TOK_S"] = "3"
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True, "messages": [{"role": "user", "content": "x"}]}),
                     {"Authorization": f"Bearer {KEY}", "X-Priority": "agent"})
        resp = conn.getresponse()
        while b'"content"' not in resp.readline():
            pass
        t, out = self.hold("b", 0, max_tokens=1)
        rest = resp.read().decode()  # The end is a complete HTTP answer.
        error = json.loads(rest.strip().rsplit("data: ", 1)[1])["error"]
        self.assertEqual((resp.status, error["type"], error["code"], error["retry_after"]), (200, "try_again", 503, 30))
        t.join()
        self.assertEqual(out[0][0], 200)

    def test_class_and_images_of_a_request(self):
        for more, want in (({}, "chat"), ({"priority": "chat"}, "chat"), ({"priority": "agent"}, "agent")):
            status, data = self.chat("a", **more)
            self.assertEqual((status, data["request"]["session_class"], "priority" in data["request"]), (200, want, False))
        for bad in ("high", ["agent"], 1):
            self.assertEqual(self.chat("a", priority=bad)[0], 400)
        body = {"model": "a", "priority": "chat", "session_id": "core4:3c7ae27c-2218", "messages": []}
        status, data = self.call("POST", "/v1/chat/completions", body, X_Priority="agent")  # An agent if one of the two says so.
        self.assertEqual((status, data["mock"]["request"]["session_class"], data["mock"]["request"]["session_id"]), (200, "agent", "core4:3c7ae27c-2218"))
        image = [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
        status, data = self.call("POST", "/v1/chat/completions", {"model": "a", "messages": image})
        self.assertEqual((status, data["error"]["type"]), (400, "images_not_supported"))
        self.m.specs["a"]["images"] = True
        image[0]["content"][1]["image_url"]["url"] += "A" * 3_000_000
        self.m.specs["a"]["env"]["MOCK_KV_TOKENS"] = "20000"
        planned, join = [], self.m.join
        self.m.join = lambda model, session, user, tokens, agent: (planned.append(tokens), join(model, session, user, tokens, agent))[1]
        self.call("POST", "/v1/chat/completions", {"model": "a", "messages": image})  # The mock counts the data as text and refuses it.
        self.assertLess(planned[0], 10_000)  # The data of an image is not text.
        self.m.join = join
        self.m.agent_rules["wait_minutes"] = 0
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "b", "priority": "agent", "messages": []}), {"Authorization": f"Bearer {KEY}"})
        resp = conn.getresponse()
        self.assertEqual((resp.status, resp.getheader("Retry-After")), (503, "60"))
        conn.close()

    def test_load_and_unload_calls_of_an_agent(self):
        paths, lines, waits = self.boot_with_one_slot()
        load = lambda m, **more: self.call("POST", "/manager/load", {"model": m, **more}, X_Priority="agent")
        self.assertEqual(load("a")[0], 200)
        self.assertEqual(load("b")[1]["error"]["type"], "confirm_needed")
        self.assertEqual((load("b", confirm=True)[0], self.slots()[0]), (200, "b"))  # No person used a.
        self.assertEqual(self.chat("b")[0], 200)
        for status, data in (load("a", confirm=True), self.call("POST", "/manager/unload", {"model": "b", "confirm": True}, X_Priority="agent")):
            self.assertEqual((status, data["error"]["type"]), (503, "try_again"))
        self.assertEqual(self.slots()[0], "b")
        # A load that waits stops a test only if a person asked for it.
        self.call("POST", "/manager/unload", {"model": "b"})
        with open(self.m.gpu_lock_path, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            self.assertEqual(load("a", wait_for_cards=True)[1]["result"], "waiting")
            self.assertFalse(waits())
            self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "wait_for_cards": True})[1]["result"], "waiting")
            self.assertTrue(waits())
        self.until(lambda: self.model("a")["state"] == "ready")

    def test_names_of_two_models_stay_apart(self):
        spec = lambda **k: {**SMALL, "variants": {"w8": {}}, **k}
        c = catalog.Catalog({"models": {"q": spec(aliases=["q-1"]), "q-abliterated": spec(abliterated=True)}})
        self.assertEqual([c.find(n) for n in ("q", "Q-1", "q:w8", "q-abliterated", "q-ab")], [["q:w8"], ["q:w8"], ["q:w8"], ["q-abliterated:w8"], []])
        self.assertEqual([c.entry(i)["abliterated"] for i in c.specs], [False, True])
        with self.assertRaises(ValueError):
            catalog.Catalog({"models": {"q": spec(), "q-abliterated": spec(aliases=["Q"])}})

    def test_shared_slots_are_the_last_choice(self):
        self.tearDown()
        self.boot(config_extra={"shared_slots": [2, 3]})
        self.assertEqual([self.chat(m)[1]["cards"] for m in "ab"], ["0,1", "2,3"])
        self.assertEqual(self.call("POST", "/manager/load", {"model": "c", "dry_run": True})[1]["slots"], [2])

    def test_port_in_use(self):
        with socket.create_server(("127.0.0.1", self.base_port)):
            status, data = self.chat("a")
            self.assertEqual((status, data["error"]["type"]), (502, "load_failed"))
            self.assertIn("in use", data["error"]["message"])
        self.assertEqual(self.chat("a")[0], 200)

    def test_stop_script_stops_only_recorded_processes(self):
        run = os.path.join(self.tmp, "stop")
        os.mkdir(run)
        mine, reused, other = procs = [subprocess.Popen(["sleep", "60"]) for _ in range(3)]
        for p in procs:
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
        with open(run + "/replica_0.pid", "w") as f:
            f.write(f"{mine.pid} {Manager.start_time(mine.pid)}\n")
        with open(run + "/replica_1.pid", "w") as f:
            f.write(f"{reused.pid} 1\n")  # The PID belongs to a later process now.
        threading.Thread(target=mine.wait, daemon=True).start()
        subprocess.run([os.path.join(HERE, "stop_dp4.sh"), run], check=True, capture_output=True, timeout=30)
        self.assertEqual([p.poll() is None for p in procs], [False, True, True])
        self.assertEqual(os.listdir(run), [])

    def test_failed_load_and_crash(self):
        status, data = self.chat("bad")
        self.assertEqual((status, data["error"]["type"]), (502, "load_failed"))
        self.assertIn("missing", self.chat("gone")[1]["error"]["message"])
        self.until(lambda: self.slots() == ["free"] * 4)
        self.chat("a")
        self.m.replicas[0].proc.kill()
        self.until(lambda: self.slots() == ["free"] * 4)
        self.assertEqual(self.chat("a")[0], 200)


if __name__ == "__main__":
    unittest.main()
