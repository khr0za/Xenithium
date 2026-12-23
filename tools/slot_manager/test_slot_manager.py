"""Mock-server tests of the slot manager: python3 -m unittest -v test_slot_manager"""
import fcntl
import http.client
import ipaddress
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import dp4_router
from slot_manager import Manager

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "test-key"
SMALL = {"slots": 1, "streams": 4, "context": 1000, "path": HERE}


class SlotManagerTest(unittest.TestCase):
    base_port = int(os.environ.get("TEST_BASE_PORT", "18100"))

    def setUp(self):
        self.boot()

    def boot(self, idle_minutes=15, tmp=None, **env):
        self.tmp = tmp or tempfile.mkdtemp()
        SlotManagerTest.base_port += 10
        spec = lambda **k: {**SMALL, "env": env, **k}
        config = {"server": [sys.executable, os.path.join(HERE, "mock_server.py")], "pin": False,
                  "idle_minutes": idle_minutes, "load_timeout_s": 20, "gpu_lock": os.path.join(self.tmp, "gpu.lock"), "base_port": self.base_port,
                  "models": {"a": spec(aliases=["Alias-A"]), "b": spec(), "c": spec(), "d": spec(), "e": spec(),
                             "bad": spec(env={"MOCK_FAIL": "1"}), "big": spec(slots=4),
                             "gone": spec(path="/missing"), "soon": spec(slots=4, unavailable="no pack")}}
        self.m = Manager(config, os.path.join(self.tmp, "run"))
        self.server = dp4_router.Server(("127.0.0.1", 0), dp4_router.managed_handler(self.m, KEY))
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def tearDown(self):
        self.m.close()
        self.server.shutdown()
        self.server.server_close()

    def call(self, method, path, body=None, key=KEY):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=40)
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {"Authorization": f"Bearer {key}"} if key else {})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp.status, data

    def chat(self, model, hold_s=0, text="x"):
        return self.call("POST", "/v1/chat/completions",
                         {"model": model, "hold_s": hold_s, "messages": [{"role": "user", "content": text}]})

    def hold(self, model, hold_s=1.5, text="x"):
        out = []
        t = threading.Thread(target=lambda: out.append(self.chat(model, hold_s, text)))
        t.start()
        self.addCleanup(t.join)
        return t, out

    def slots(self):
        return [s.get("model") or s["state"] for s in self.call("GET", "/manager/status")[1]["slots"]]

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

    def test_listeners_follow_the_addresses(self):
        port, servers = self.base_port + 9, {}
        loopback = {ipaddress.ip_network("127.0.0.0/8")}
        handler = dp4_router.managed_handler(self.m, KEY)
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
        self.until(lambda: all(self.m.demand[m] for m in "acde"))
        status, data = self.chat("b")
        self.assertEqual((status, data["error"]["type"]), (503, "slots_busy"))
        self.assertEqual(self.call("POST", "/manager/unload", {"model": "a"})[0], 409)
        for t, out in held:
            t.join()
            self.assertEqual(out[0][0], 200)

    def test_second_pair_above_four_streams(self):
        held = [self.hold("a", 1.5, f"s{i}") for i in range(4)]
        self.until(lambda: self.m.demand["a"] == 4 and "a" in self.slots())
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
        self.until(lambda: all(self.m.demand[m] == 1 for m in "abc"))
        self.assertEqual(self.chat("d")[0], 200)
        self.assertEqual(sorted(self.slots()), ["a", "b", "c", "d"])
        keep[0].join()
        self.assertEqual(keep[1][0][0], 200)

    def test_big_model_loads_only_on_request_and_drains(self):
        self.assertEqual(self.chat("big")[1]["error"]["type"], "model_not_loaded")
        t, out = self.hold("a", 1.5)
        self.until(lambda: "a" in self.slots() and sum(self.m.pools["a"].inflight.values()))
        got = []
        loader = threading.Thread(target=lambda: got.append(self.call("POST", "/manager/load", {"model": "big"})))
        loader.start()
        self.until(lambda: self.m.draining == "big")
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
        self.assertEqual(code, 409)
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

    def test_not_available_yet(self):
        for status, data in (self.chat("soon"), self.call("POST", "/manager/load", {"model": "soon"})):
            self.assertEqual((status, data["error"]["type"]), (503, "model_not_available"))
            self.assertIn("not available yet", data["error"]["message"])
        self.assertEqual(self.slots(), ["free"] * 4)

    def test_gpu_lock(self):
        with open(self.m.gpu_lock_path, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            for status, data in (self.chat("a"), self.call("POST", "/manager/load", {"model": "big"})):
                self.assertEqual((status, data["error"]["type"]), (503, "gpus_locked"))
            fcntl.flock(other, fcntl.LOCK_UN)
            self.assertEqual(self.chat("a")[0], 200)
            self.assertEqual(self.chat("b")[0], 200)
            with self.assertRaises(BlockingIOError):  # A benchmark waits while a model is loaded.
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.call("POST", "/manager/unload", {"model": "a"})
            with self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.call("POST", "/manager/unload", {"model": "b"})
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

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
