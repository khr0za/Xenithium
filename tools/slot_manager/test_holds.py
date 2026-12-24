"""Tests of the holds on cards, with mock servers and without real cards: python3 -m unittest -v test_holds

A test says with self.programs which programs have a card open. The programs are real processes ("sleep"), but they open no card.
The hour of a hold is 6 seconds here, and the 60 seconds for a chat are 2."""
import contextlib
import fcntl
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
from unittest import mock

os.environ.setdefault("TEST_BASE_PORT", "19100")  # Not the ports of test_slot_manager, so both can run at the same time.
import holds
import slot_manager
import test_slot_manager

RULES = {"minutes": 0.1, "chat_s": 2, "back_minutes": 0.05, "asker_minutes": 0.05, "every_s": 0.2}
SECRET = "my-own-secret-0123456789"
PROBE = """
import fcntl, sys, time
f = open(sys.argv[1])
while True:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
    except BlockingIOError:
        time.sleep(0.0005)
"""
RACER = """
import fcntl, random, sys, time
end = time.time() + 60
print(flush=True)
while time.time() < end:
    with open(sys.argv[1]) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            began = time.time()
            time.sleep(random.random() / 50)
            print(began, time.time(), flush=True)
        except BlockingIOError:
            pass
    time.sleep(random.random() / 50)
"""


class Systemd:
    """The part of systemd that keeps descriptors for a service."""

    def __init__(self, path):
        self.kept, self.sock = {}, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(path)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            data, fds, *_ = socket.recv_fds(self.sock, 4096, 8)
            if not data:
                return self.sock.close()
            said = dict(line.split("=", 1) for line in data.decode().splitlines())
            if "FDSTORE" in said:
                self.kept[said["FDNAME"]] = fds.pop()
            elif "FDSTOREREMOVE" in said and said["FDNAME"] in self.kept:
                os.close(self.kept.pop(said["FDNAME"]))
            for fd in fds:  # The end of a BARRIER is the close of its descriptor.
                os.close(fd)


class HoldsTest(unittest.TestCase):
    # Only the helpers of the other tests. A subclass, or its name in this module, would run its tests again.
    call, chat, slots, model, plain_boot, tearDown = (getattr(test_slot_manager.SlotManagerTest, k) for k in ("call", "chat", "slots", "model", "boot", "tearDown"))
    running_chat = test_slot_manager.SlotManagerTest.hold
    base_port = property(lambda self: test_slot_manager.SlotManagerTest.base_port)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.lines = []
        p = mock.patch.object(slot_manager.Manager, "log", staticmethod(self.lines.append))
        p.start()
        self.addCleanup(p.stop)
        self.paths = [os.path.join(self.tmp, f"slot{s}.lock") for s in range(4)]
        self.boot()

    def boot(self, agents=(), env=(), **rules):
        """Also a second time in one test, on the same folder."""
        self.programs, self.small = {}, set()  # {card: PIDs that have it open}, and the PIDs that use only a little memory
        self.plain_boot(tmp=self.tmp, config_extra={"holds": {**RULES, **rules}, "slot_locks": [[p] for p in self.paths], "agents": dict(agents)}, **dict(env))
        self.m.scan_cards = self.scan

    def reboot(self, **more):
        self.tearDown()
        self.boot(**more)

    def scan(self):
        self.m.card_users = {c: set(p) for c, p in self.programs.items() if p}
        self.m.foreign_cards = {c: big for c, p in self.programs.items() if (big := p - self.small)}
        return {}, {c // 2: sorted(p) for c, p in self.m.foreign_cards.items()}

    def until(self, check, limit=8):
        end = time.time() + limit
        while not check():
            self.assertLess(time.time(), end, "it did not happen in time")
            time.sleep(0.02)

    def process(self, *command):
        p = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def script(self, slot, seconds=60):
        """An old script that holds the lock of a slot."""
        p = self.process("flock", "--no-fork", "-n", self.paths[slot], "sleep", str(seconds))
        self.until(lambda: self.m.lock_holder(self.paths[slot]) == p.pid or p.poll() is not None)
        self.assertIsNone(p.poll())
        return p

    def probe(self, slot):
        """A program that tries to take the lock all the time. It ends when it gets it."""
        return self.process(sys.executable, "-c", PROBE, self.paths[slot])

    def lock_is_free(self, slot):
        return subprocess.run(["flock", "-n", self.paths[slot], "true"]).returncode == 0

    def ask(self, cards=None, want=None, **more):
        """The new hold. want: the state that it must have now."""
        body = {**({"cards": cards} if cards else {}), "who": "me", "purpose": "a test", **more}
        status, h = self.call("POST", "/manager/holds", body)
        self.assertIn(status, (200, 202), h)
        self.assertEqual(status == 202, h["state"] == "queued")
        if want:
            self.assertEqual(h["state"], want, h)
        return h

    def get(self, h, alive=True):
        return self.call("GET", f"/manager/holds/{h['id']}", **({"X_Hold_Secret": h["secret"]} if alive else {}))[1]

    def do(self, h, step, **more):
        return self.call("POST", f"/manager/holds/{h['id']}/{step}", {"secret": h["secret"], **more})

    def take_back(self, h):
        return self.call("POST", f"/manager/holds/{h['id']}/take_back", X_Owner_Key=test_slot_manager.OWNER_KEY)

    def load_quietly_used(self, model):
        """A model that only an agent used, so that a hold can have its cards."""
        self.assertEqual(self.chat(model, priority="agent")[0], 200)
        self.until(lambda: not self.m.replicas[0].inflight)

    def becomes(self, h, state, limit=8):
        self.until(lambda: self.get(h)["state"] == state, limit)
        return self.get(h)

    def error(self, answer):
        return answer[0], answer[1]["error"]["type"]

    def card(self, c):
        return self.call("GET", "/manager/state")[1]["cards"][c]

    def load_unused(self, model, slot):
        """Load a model that no person used."""
        self.assertEqual(self.call("POST", "/manager/load", {"model": model, "slot": slot, "priority": "agent"})[0], 200)

    # ---- the hand-off

    def test_hand_off_at_the_end_of_the_hour(self):
        a, b = self.ask([0, 1], "active", minutes=0.03, who="first one"), self.ask([2, 3], "active")
        self.assertIsNone(self.get(a)["handoff"])
        c = self.ask([0, 1], "queued", who="next one", purpose="render")
        self.assertEqual((c["place"], c["of"], c["ready_at_ms"]), (1, 1, a["ends_at_ms"]))
        self.assertIn(f"hold {a['id']} of first one", c["detail"])
        said = self.get(a)["handoff"]
        self.assertEqual(said, {"release_by_ms": a["ends_at_ms"], "why": "asked_for", "asked_by": [{"kind": "hold", "who": "next one", "purpose": "render"}]})
        status, no = self.do(a, "renew")
        self.assertEqual((status, no["error"]["type"], no["hold"]["handoff"]), (409, "handoff", said))
        status, yes = self.do(b, "renew")
        self.assertEqual((status, yes["renewals"], yes["handoff"]), (200, 1, None))
        self.assertGreater(yes["ends_at_ms"], b["ends_at_ms"])
        self.assertEqual(self.error(self.do(c, "renew")), (409, "hold_not_active"))
        probe, lock = self.probe(0), self.m.holds.locks[self.paths[0]]
        with mock.patch.object(self.m.holds, "drop_lock", wraps=self.m.holds.drop_lock) as drop:
            now = self.becomes(c, "active")
            self.assertEqual(drop.call_args_list, [])  # The same descriptor goes from one hold to the next, so the lock is never free.
        self.assertEqual((self.m.holds.locks[self.paths[0]], probe.poll()), (lock, None))
        old = self.get(a)
        self.assertEqual((old["state"], old["why"], self.error(self.do(a, "renew"))), ("ended", "expired", (409, "hold_not_active")))
        self.assertGreaterEqual(now["began_at_ms"], a["ends_at_ms"])
        self.do(c, "release")
        self.assertEqual(probe.wait(5), 0)  # Now it gets the lock.

    def test_an_early_release_starts_the_next_one_at_once(self):
        a, b = self.ask([0, 1], "active"), self.ask([0, 1], "queued")
        with mock.patch.object(self.m.holds, "drop_lock", wraps=self.m.holds.drop_lock) as drop:
            self.assertEqual(self.do(a, "release")[1]["why"], "released")
            self.assertEqual((self.get(b)["state"], drop.call_count), ("active", 0))

    def test_who_disappears_loses_the_place(self):
        a, gone, last = self.ask([0, 1], "active", minutes=0.08), self.ask([0, 1], "queued"), self.ask([0, 1], "queued")
        self.assertEqual((last["place"], last["of"]), (2, 2))
        self.until(lambda: self.get(last)["place"] == 1 and self.get(gone, alive=False)["state"] == "ended")  # A look without the secret does not count.
        self.assertEqual(self.get(gone, alive=False)["why"], "not_asked_for")
        self.assertEqual(self.get(a)["state"], "active")
        self.becomes(last, "active")
        self.assertEqual(self.get(a)["why"], "expired")

    def test_a_program_that_stays_on_the_card(self):
        browser, program = self.process("sleep", "60"), self.process("sleep", "60")
        self.programs[1], self.small = {browser.pid}, {browser.pid}  # It had the card open before the hold.
        a, b = self.ask([0, 1], "active"), self.ask([0, 1], "queued")
        self.programs[0] = {program.pid}
        there = [{"card": 0, "pid": program.pid, "name": "sleep"}]
        self.assertEqual(self.get(a)["in_use_by"], there)
        old = self.do(a, "release")[1]
        self.assertEqual((old["state"], old["why"], old["in_use_by"], old["handoff"]), ("still_in_use", "released", there, None))
        time.sleep(0.5)
        waits = self.get(b)
        self.assertEqual((waits["state"], waits["ready_at_ms"]), ("queued", None))
        self.assertIn(f"{a['id']} of me is over, but its program still has card 0", waits["detail"])
        card = self.card(0)
        self.assertEqual((card["state"], card["used_by"]["pids"], card["used_by"]["hold_id"]), ("still_in_use", [program.pid], a["id"]))
        self.assertFalse(self.lock_is_free(0))
        self.assertIsNone(program.poll())  # The service stops no program.
        program.kill()
        self.programs[0] = set()
        self.assertEqual(self.becomes(b, "active")["in_use_by"], [])
        self.assertEqual((self.get(a)["state"], self.get(a)["why"], browser.poll()), ("ended", "released", None))

    def test_a_program_without_a_hold(self):
        self.programs[2] = {(p := self.process("sleep", "60")).pid}
        card = self.card(2)
        self.assertEqual((card["state"], card["used_by"]["kind"], card["used_by"]["name"], card["used_by"]["pids"]), ("in_use_without_hold", "program", "sleep", [p.pid]))
        h = self.ask([2, 3], "queued")
        self.assertIn(f"a program without a hold has card 2: PID {p.pid}", h["detail"])
        self.assertEqual(self.ask(count=2)["cards"], [0, 1])
        self.programs.clear()
        self.until(lambda: self.m.holds.find(h["id"], h["secret"])["state"] == "active", 2)  # Also if nobody reads the state.

    # ---- chats

    def test_a_chat_gets_the_cards_of_a_hold_that_yields(self):
        self.assertEqual(self.error(self.call("POST", "/manager/holds", {"count": 8, "who": "me", "purpose": "x"})), (400, "needs_yield"))
        for release in (True, False):
            a = self.ask(count=8, want="active", yield_to_chats=True)
            t, out = self.running_chat("a", 0)
            self.until(lambda: self.get(a)["handoff"])
            now = self.get(a)
            self.assertEqual((now["handoff"]["why"], now["left_s"] <= 2, self.error(self.do(a, "renew"))), ("chat", True, (409, "handoff")))
            self.assertLess(now["handoff"]["release_by_ms"], now["ends_at_ms"])
            next_one = self.ask([0, 1], "queued")  # The chat goes first.
            self.assertEqual(out, [])
            if release:
                self.do(a, "release")
            t.join()
            self.assertEqual(out[0][0], 200)
            old = self.get(a)
            self.assertEqual(old["state"], "ended")
            self.assertEqual(old["ended_at_ms"] < now["handoff"]["release_by_ms"], release)
            self.do(next_one, "release")
            self.call("POST", "/manager/unload", {"model": "a"})
            self.until(lambda: self.slots() == ["free"] * 4)

    def test_one_chat_takes_only_one_hold(self):
        a, b = self.ask([0, 1], "active", yield_to_chats=True), self.ask([2, 3, 4, 5, 6, 7], "active", yield_to_chats=True)
        t, out = self.running_chat("a", 0)
        self.until(lambda: self.get(a)["handoff"])
        self.do(a, "release")
        self.assertIsNone(self.get(b)["handoff"])  # Also before the chat takes the free cards.
        t.join()
        self.assertEqual((out[0][0], out[0][1]["cards"]), (200, "0,1"))
        self.assertFalse([x for x in self.lines if x.startswith("hold must be released") and b["id"] in x])

    def test_a_chat_that_leaves_lets_the_holder_stay(self):
        a = self.ask(count=8, want="active", yield_to_chats=True)
        with contextlib.closing(socket.create_connection(self.server.server_address)) as s:
            body = json.dumps({"model": "a", "messages": []}).encode()
            s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {test_slot_manager.KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            self.until(lambda: self.get(a)["handoff"])
        self.until(lambda: not self.get(a)["handoff"])
        self.assertEqual(self.do(a, "renew")[0], 200)

    def test_one_pair_stays_for_chats(self):
        self.reboot(agents={"wait_minutes": 0.02})
        self.ask([0, 1], "active")
        self.ask([2, 3, 4], "active")
        h = self.ask([5, 6], "queued")
        self.assertIn("one pair of cards must stay for chats", h["detail"])
        self.assertIn("an earlier request gets these cards first", self.ask([6], "queued", yield_to_chats=True)["detail"])
        self.assertEqual(self.chat("a", priority="agent")[1].get("cards"), "6,7")  # That request does not keep the cards that it cannot get.
        self.assertEqual(self.chat("a")[1]["cards"], "6,7")
        self.do(h, "release")
        self.assertEqual(self.ask([5], "active")["cards"], [5])  # The other card of a pair that is not whole any more.

    def asked(self, *holds):
        return [bool(self.get(h)["handoff"]) for h in holds]

    def test_a_request_for_the_last_pair_is_a_request_to_a_holder(self):
        a, b, c = self.ask([0, 1], "active", minutes=0.09), self.ask([2, 3], "active", minutes=0.05), self.ask([4, 5], "active")
        h = self.ask([6, 7], "queued")
        self.assertIn(f"another hold must end first: hold {b['id']} of me", h["detail"])
        self.assertEqual((h["ready_at_ms"], self.asked(a, b, c)), (b["ends_at_ms"], [False, True, False]))  # Its hour ends first.
        self.assertEqual(self.get(b)["handoff"]["asked_by"], [{"kind": "hold", "who": "me", "purpose": "a test"}])
        self.assertEqual((self.error(self.do(b, "renew")), self.do(a, "renew")[0]), ((409, "handoff"), 200))
        self.assertGreaterEqual(self.becomes(h, "active")["began_at_ms"], b["ends_at_ms"])
        self.assertEqual((self.slots(), self.asked(a, c)), (["held", "free", "held", "held"], [False, False]))
        self.assertIn("one pair", self.ask([2, 3], "queued")["detail"])  # The free pair is now the one for chats.

    def test_a_request_by_count_goes_to_the_hold_that_ends_first(self):
        a, b, c = self.ask([0, 1], "active"), self.ask([2, 3], "active", minutes=0.05), self.ask([4, 5], "active")
        h = self.ask(count=2, want="queued")
        self.assertEqual(self.asked(a, b, c), [False, True, False])
        self.do(b, "release")
        self.assertEqual(self.get(h)["cards"], [2, 3])

    def test_a_request_that_a_script_blocks_asks_no_holder(self):
        a, b, c = self.ask([0, 1], "active"), self.ask([2, 3], "active"), self.ask([4, 5], "active")
        self.script(3)
        h = self.ask([6, 7], "queued")
        self.assertIn("a test holds slot3.lock", h["detail"])
        self.assertEqual(self.asked(a, b, c), [False] * 3)

    def test_holds_can_be_off(self):
        self.reboot(on=False)
        self.assertEqual(self.error(self.call("POST", "/manager/holds", {"cards": [0, 1], "who": "me", "purpose": "x"})), (404, "holds_off"))
        self.assertFalse(self.call("GET", "/manager/holds")[1]["rules"]["on"])
        self.assertEqual((self.chat("a")[0], self.m.holds.locks), (200, {}))

    def test_only_the_owner_takes_cards_back(self):
        a = self.ask([0, 1], "active")
        path = f"/manager/holds/{a['id']}/take_back"
        self.assertEqual(self.error(self.call("POST", path)), (403, "wrong_owner_key"))
        self.assertEqual(self.error(self.call("POST", path, X_Owner_Key=test_slot_manager.KEY)), (403, "wrong_owner_key"))
        self.assertTrue(self.call("GET", "/manager/holds")[1]["rules"]["take_back"])
        self.server.RequestHandlerClass.owner_key_sha256 = None
        self.assertEqual(self.error(self.call("POST", path, X_Owner_Key=test_slot_manager.OWNER_KEY)), (403, "take_back_off"))
        self.assertFalse(self.call("GET", "/manager/holds")[1]["rules"]["take_back"])
        self.assertIsNone(self.get(a)["handoff"])

    def test_a_model_gives_its_cards_when_no_person_needs_it(self):
        self.reboot(agents={"chat_minutes": 0.03}, asker_minutes=1)
        t, out = self.running_chat("a", 1)
        self.until(lambda: self.m.on_slot(0) and self.m.on_slot(0).inflight)
        h = self.ask([0, 1], "queued")
        self.assertIn("a chat uses a on card", h["detail"])
        t.join()
        ended = time.time()
        self.assertEqual(out[0][0], 200)
        self.until(lambda: "a person used a on card" in (self.get(h)["detail"] or ""))
        self.assertAlmostEqual(self.get(h)["ready_at_ms"] / 1000, ended + 1.8, delta=0.5)
        probe, now = self.probe(0), self.becomes(h, "active")
        self.assertGreater(now["began_at_ms"] / 1000, ended + 1.7)
        self.assertEqual((self.slots()[0], self.model("a")["state"], probe.poll(), self.m.kept, self.m.claims), ("held", "unloaded", None, {}, {}))
        # A model that no person used goes at once.
        self.load_unused("b", 1)
        self.becomes(self.ask([2, 3]), "active", 2)
        self.assertEqual((self.slots()[1], self.m.gpu_lock), ("held", None))

    def test_agents_start_nothing_new_on_the_cards_of_a_waiting_hold(self):
        self.load_unused("a", 0)
        t, out = self.running_chat("a", 1.2, priority="agent")
        self.until(lambda: self.m.on_slot(0).inflight)
        h = self.ask([0, 1], "queued")
        self.assertIn("agents use a on card", h["detail"])
        self.assertTrue(self.m.on_slot(0).give_up)
        self.assertNotEqual(self.chat("a", priority="agent")[1]["cards"], "0,1")
        self.assertEqual((self.get(h)["state"], t.is_alive()), ("queued", True))
        t.join()
        self.assertEqual((out[0][0], out[0][1]["cards"]), (200, "0,1"))
        self.becomes(h, "active")

    def test_a_hold_that_leaves_the_queue_gives_the_model_back(self):
        self.load_unused("a", 0)
        t, _ = self.running_chat("a", 1, priority="agent")
        self.until(lambda: self.m.on_slot(0).inflight)
        h = self.ask([0, 1], "queued")
        self.assertEqual(self.do(h, "release")[1]["why"], "cancelled")
        self.assertEqual((self.m.on_slot(0).give_up, self.m.holds.promised), (False, set()))
        self.assertEqual(self.chat("a", priority="agent")[1]["cards"], "0,1")

    def slow_stop(self, seconds=1):
        stop = self.m.finish_stop
        self.m.finish_stop = lambda r: (time.sleep(seconds), stop(r))

    def test_a_program_takes_the_card_while_the_model_leaves(self):
        self.load_quietly_used("a")
        self.slow_stop()
        h = self.ask([0, 1], want="queued")
        p = self.process("sleep", "60")
        self.programs = {0: {p.pid}}
        self.until(lambda: self.slots()[0] != "a")
        self.until(lambda: "without a hold" in (self.get(h)["detail"] or ""))
        self.assertEqual(self.get(h)["state"], "queued")
        self.programs = {}
        self.becomes(h, "active")

    def test_a_chat_goes_before_a_hold_whose_model_still_leaves(self):
        self.load_quietly_used("a")
        for s in (1, 2, 3):
            self.script(s)
        self.slow_stop()
        h = self.ask([0, 1], want="queued", yield_to_chats=True)
        status, _ = self.chat("b")
        self.assertEqual((status, self.slots()[0], self.get(h)["state"]), (200, "b", "queued"))

    def test_a_hold_keeps_its_place_on_half_a_slot(self):
        other = self.ask([1], want="active")
        self.assertEqual(self.chat("a", priority="agent")[0], 200)
        there = self.slots().index("a")
        self.slow_stop()
        h = self.ask([0, 2 * there], want="queued")
        self.do(other, "release")
        self.assertIn(0, self.m.claims)  # So no chat loads a model there now.
        self.becomes(h, "active")
        self.assertEqual(self.m.claims, {})

    def test_a_load_for_other_cards_leaves_a_hold_alone(self):
        self.script(0)
        h = self.ask([4, 5], want="active", yield_to_chats=True)
        self.call("POST", "/manager/load", {"model": "a", "slot": 0, "wait_for_cards": True})
        time.sleep(0.6)
        self.assertIsNone(self.get(h)["handoff"])
        self.ask([6, 7], want="active", yield_to_chats=True)  # It also blocks no hold on free cards.
        self.call("POST", "/manager/cancel", {"model": "a"})

    def test_an_error_at_the_start_of_a_hold(self):
        with mock.patch.object(holds.os, "open", side_effect=PermissionError):
            h = self.ask([0, 1], want="queued")
        self.assertIn("PermissionError", h["detail"])
        self.becomes(h, "active")

    def test_a_load_that_waits_is_a_request_for_the_cards(self):
        a = self.ask([0, 1], "active")
        status, data = self.call("POST", "/manager/load", {"model": "b", "slot": 0, "wait_for_cards": True})
        self.assertEqual((status, data["result"]), (202, "waiting"))
        self.until(lambda: self.get(a)["handoff"])
        self.assertEqual(self.get(a)["handoff"]["asked_by"], [{"kind": "load", "who": "a person", "purpose": "load of b"}])
        self.assertEqual(self.error(self.do(a, "renew")), (409, "handoff"))
        later = self.ask([0, 1], "queued")
        self.do(a, "release")
        self.until(lambda: self.model("b")["state"] == "ready")
        self.assertEqual((self.slots()[0], self.get(later)["state"]), ("b", "queued"))

    def test_nothing_stays_promised_after_a_load(self):
        a = self.ask([0, 1], "active")
        self.call("POST", "/manager/load", {"model": "b", "slot": 0, "wait_for_cards": True})
        self.until(lambda: self.get(a)["handoff"])
        self.do(a, "release")
        self.until(lambda: self.model("b")["state"] == "ready")
        self.until(lambda: self.m.holds.promised == set(), 2)  # Else no agent gets these cards again.

    # ---- a restart, and a crash

    def restart(self, systemd=None, between=lambda: None, **more):
        """The end of this process and the start of the next one. systemd gives the locks back that it kept."""
        self.tearDown()
        for fd in self.m.holds.locks.values():
            os.close(fd)
        between()
        kept = {k: os.dup(fd) for k, fd in systemd.kept.items()} if systemd else {}
        with mock.patch.object(holds, "kept_by_systemd", lambda: kept):
            self.boot(**more)

    def with_systemd(self):
        """The service has its lock on each hold also in systemd from now on."""
        path = os.path.join(self.tmp, "notify")
        systemd = Systemd(path)
        p = mock.patch.dict(os.environ, NOTIFY_SOCKET=path)
        p.start()
        self.addCleanup(p.stop)
        def end():
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                s.sendto(b"", path)
        self.addCleanup(end)
        return systemd

    def test_a_restart_keeps_the_holds_and_their_locks(self):
        systemd = self.with_systemd()
        a, b = self.ask([0, 1], "active"), self.ask([0, 1], "queued")
        over, single = self.ask([2, 3], "active", minutes=0.005), self.ask([4], "active")
        self.assertEqual(sorted(systemd.kept), ["gpu.lock", "slot0.lock", "slot1.lock", "slot2.lock"])
        probe = self.probe(0)
        self.restart(systemd, lambda: time.sleep(0.4))
        now = self.get(a)
        self.assertEqual({k: now[k] for k in ("state", "ends_at_ms", "cards", "purpose")}, {k: a[k] for k in ("state", "ends_at_ms", "cards", "purpose")})
        self.assertEqual((self.get(b)["state"], self.get(b)["place"], self.get(single)["state"]), ("queued", 1, "active"))
        self.assertEqual(self.becomes(over, "ended", 1)["why"], "expired")  # Its time ended while no service ran.
        self.assertEqual(self.slots(), ["held", "free", "held", "free"])
        self.assertTrue(self.lock_is_free(1))
        self.assertEqual(self.error(self.do(a, "renew")), (409, "handoff"))
        self.do(a, "release")
        self.assertEqual((self.get(b)["state"], probe.poll()), ("active", None))
        self.do(b, "release")
        self.assertEqual((probe.wait(5), sorted(systemd.kept)), (0, ["gpu.lock", "slot2.lock"]))

    def test_the_descriptors_of_systemd(self):
        pathlib.Path(self.paths[0]).touch()
        code = "import holds, os; k = holds.kept_by_systemd(); print({n: (os.readlink(f'/proc/self/fd/{fd}'), os.get_inheritable(fd)) for n, fd in k.items()})"
        run = lambda pid: subprocess.run(["sh", "-c", f'LISTEN_PID={pid} LISTEN_FDS=1 LISTEN_FDNAMES=slot0.lock exec "$0" -c "$1" 3<"$2"', sys.executable, code, self.paths[0]],
                                         cwd=test_slot_manager.HERE, capture_output=True, text=True).stdout.strip()
        self.assertEqual((run("$$"), run("1")), (str({"slot0.lock": (self.paths[0], False)}), "{}"))

    def test_a_script_takes_the_lock_during_a_restart(self):
        a, scripts = self.ask([0, 1], "active"), []
        b = self.ask([2, 3], "active")
        self.restart(between=lambda: scripts.append(self.script(0)))
        self.assertEqual((self.get(a)["state"], self.get(b)["state"], self.slots()), ("active", "active", ["held", "held", "free", "free"]))
        self.assertFalse(self.lock_is_free(1))  # Nobody took this one, so the service has it again.
        self.ask([4], "active")  # The script matters only for its own slot.
        time.sleep(0.7)
        self.assertEqual(sum("a script has the lock" in x for x in self.lines), 1)
        self.assertEqual(self.do(a, "release")[1]["state"], "ended")
        self.assertEqual((self.card(0)["state"], self.card(0)["used_by"]["pids"]), ("held_by_script", [scripts[0].pid]))
        c = self.ask([0, 1], "queued")
        scripts[0].kill()
        self.becomes(c, "active")
        self.assertFalse(self.lock_is_free(0))
        self.assertFalse([x for x in self.lines if "Error" in x], self.lines)

    def test_a_crash_in_the_middle_of_a_write(self):
        a, b = self.ask([0, 1], "active"), self.ask([0, 1], "queued")
        path = pathlib.Path(self.m.run, "holds.json")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        half = path.read_text()[:100]
        self.restart(between=lambda: pathlib.Path(f"{path}.tmp").write_text(half))
        self.assertEqual((self.get(a)["state"], self.get(b)["state"]), ("active", "queued"))
        self.do(b, "release")
        self.assertEqual([h["state"] for h in json.loads(path.read_text())["holds"]], ["active", "ended"])
        # The file itself is broken: the service starts, with an empty list, and nobody has the lock.
        systemd = self.with_systemd()
        self.do(a, "release")
        self.ask([0, 1], "active")
        for broken in (half, "", "[]"):
            self.restart(systemd, lambda: path.write_text(broken))
            self.assertEqual(self.call("GET", "/manager/holds")[1]["holds"], [])
            self.assertEqual((pathlib.Path(f"{path}.bad").read_text(), "was not readable" in self.lines[-1], systemd.kept), (broken, True, {}))
            self.assertTrue(self.lock_is_free(0))
            self.ask([0, 1], "active")

    # ---- old scripts with their lock files

    def test_never_a_hold_and_a_script_at_the_same_time(self):
        self.reboot(every_s=0.02)
        self.lock_is_free(0)  # This makes the file.
        racer, mine, queued = self.process(sys.executable, "-c", RACER, self.paths[0]), [], 0
        racer.stdout.readline()
        for i in range(60):
            h = self.ask([0, 1])
            queued += h["state"] == "queued"
            h = {**self.becomes(h, "active"), "secret": h["secret"]}
            if i % 4 == 0:
                self.assertFalse(self.lock_is_free(0))
            old = self.do(h, "release")[1]
            mine.append((old["began_at_ms"] / 1000, old["ended_at_ms"] / 1000))
        racer.kill()
        theirs = [tuple(map(float, x.split())) for x in racer.stdout.read().splitlines() if x.count(".") == 2]
        self.assertGreater(min(len(theirs), queued), 5)
        self.assertEqual([(m, t) for m in mine for t in theirs if m[0] + 0.001 < t[1] and t[0] < m[1]], [])  # The API cuts the times to whole milliseconds.

    def test_a_script_is_faster_than_the_hold(self):
        script = self.script(1)
        real, self.m.tested = self.m.tested, lambda slot: None  # The script comes after the look at the lock, and before the hold takes it.
        h = self.ask([0, 1, 2, 3], "queued")
        self.assertIn("a script took the lock", h["detail"])
        self.assertTrue(self.lock_is_free(0))
        self.assertEqual((self.m.holds.locks, self.m.claims, h["cards"]), ({}, {}, [0, 1, 2, 3]))
        self.m.tested = real
        script.kill()
        self.becomes(h, "active")

    def test_a_script_has_the_lock(self):
        script = self.script(0)
        card = self.card(1)
        self.assertEqual((card["state"], card["used_by"]["kind"], card["used_by"]["name"], card["used_by"]["pids"]), ("held_by_script", "script", "sleep", [script.pid]))
        h = self.ask([0, 1], "queued")
        self.assertIn(f"a test holds slot0.lock: PID {script.pid}", h["detail"])
        self.assertIsNone(h["ready_at_ms"])
        script.kill()
        self.becomes(h, "active")
        self.assertFalse(self.lock_is_free(0))

    def test_a_benchmark_has_all_cards(self):
        benchmark = self.process("flock", "--no-fork", "-n", self.m.gpu_lock_path, "sleep", "60")
        self.until(lambda: self.slots() == ["external"] * 4)
        h = self.ask([0, 1], "queued")
        self.assertIn(f"a test holds all cards: PID {benchmark.pid}", h["detail"])
        benchmark.kill()
        self.becomes(h, "active")
        self.assertEqual(subprocess.run(["flock", "-n", self.m.gpu_lock_path, "true"]).returncode, 1)
        self.do(h, "release")
        self.assertEqual(subprocess.run(["flock", "-n", self.m.gpu_lock_path, "true"]).returncode, 0)

    # ---- which cards

    def test_two_holds_on_the_two_cards_of_a_slot(self):
        a, b = self.ask([0], "active", who="one"), self.ask([1], "active", who="two")
        probe = self.probe(0)
        self.assertEqual([self.card(c)["used_by"]["who"] for c in (0, 1)], ["one", "two"])
        self.assertEqual((a["env"], a["sandbox_env"], b["env"], b["sandbox_env"]),
                         ({"ZE_AFFINITY_MASK": "0"}, {"ZE_AFFINITY_MASK": "0"}, {"ZE_AFFINITY_MASK": "1"}, {"ZE_AFFINITY_MASK": "0"}))
        self.do(a, "release")
        self.assertEqual((self.card(0)["state"], self.card(1)["state"], self.slots()[0]), ("free", "held", "held"))
        self.assertNotEqual(self.chat("a")[1]["cards"], "0,1")
        time.sleep(0.3)
        self.assertIsNone(probe.poll())
        self.do(b, "release")
        self.assertEqual(probe.wait(5), 0)

    def test_the_choice_of_a_count(self):
        self.load_unused("a", 0)
        first = self.ask(count=2, want="active")
        self.assertNotIn(0, first["cards"])
        self.assertEqual(first["cards"][0] // 2, first["cards"][1] // 2)  # A whole pair.
        self.assertEqual(self.slots()[0], "a")  # Free cards go before the cards of a model.
        self.do(first, "release")
        self.ask([4], "active")
        self.assertEqual(self.ask(count=1, want="active")["cards"], [5])  # Not a new half pair.
        both = self.ask(count=4, same_cpu=True)
        self.assertEqual(self.becomes(both, "active")["cards"], [0, 1, 2, 3])  # The model had to go.
        self.assertEqual(self.error(self.call("POST", "/manager/holds", {"count": 5, "same_cpu": True, "who": "me", "purpose": "x"})), (400, "invalid_request_error"))

    def test_reserved_cards(self):
        self.call("POST", "/manager/reserve", {"slots": [0], "note": "training"})
        for body in ({"cards": [1, 2]}, {"count": 7}):
            status, no = self.call("POST", "/manager/holds", {**body, "who": "me", "purpose": "x"})
            self.assertEqual((status, no["error"]["type"], "training" in no["error"]["message"]), (409, "reserved", True))
        self.assertEqual(self.ask(count=2, want="active")["cards"], [2, 3])
        self.assertEqual(self.call("POST", "/manager/reserve", {"slots": [1]})[0], 409)  # It has a hold.
        self.assertEqual(self.card(0)["state"], "reserved")

    def test_the_order_of_the_queue(self):
        a, b = self.ask([0, 1], "active"), self.ask([2, 3], "active")
        c, d = self.ask([0, 1, 2, 3], "queued"), self.ask([0, 1], "queued")
        self.assertEqual([(self.get(h)["place"], self.get(h)["of"]) for h in (c, d)], [(1, 2), (2, 2)])
        self.do(a, "release")
        time.sleep(0.5)
        self.assertEqual([self.get(h)["state"] for h in (c, d)], ["queued", "queued"])  # Cards 0 and 1 are free, but they wait for c.
        self.assertIn("an earlier request gets these cards first", self.get(d)["detail"])
        self.do(b, "release")
        self.assertEqual([self.get(h)["state"] for h in (c, d)], ["active", "queued"])
        self.until(lambda: self.get(c)["handoff"], 1)
        self.assertEqual(self.get(c)["handoff"]["why"], "asked_for")

    def test_the_owner_takes_cards_back(self):
        self.reboot(chat_s=0.6)
        a, b = self.ask([0, 1], "active"), self.ask([0, 1], "queued")
        status, now = self.take_back(a)
        at = time.time()
        self.assertEqual((status, now["state"], now["handoff"]["why"]), (200, "active", "taken_back"))
        self.assertEqual(self.becomes(a, "ended")["why"], "taken_back")
        self.assertIn("the owner took card 0 back", self.get(b)["detail"])
        self.assertAlmostEqual(self.get(b)["ready_at_ms"] / 1000, at + 3, delta=0.3)
        self.assertGreater(self.becomes(b, "active")["began_at_ms"] / 1000, at + 2.8)
        self.do(b, "release")
        # In that time, a model of the owner can load there.
        c = self.ask([2, 3], "active")
        self.take_back(c)
        self.becomes(c, "ended")
        self.assertEqual(self.call("POST", "/manager/load", {"model": "a", "slot": 1})[0], 200)

    def test_a_take_back_gives_no_more_time(self):
        a = self.ask(count=8, want="active", yield_to_chats=True)
        t, out = self.running_chat("a", 0)
        self.until(lambda: self.get(a)["handoff"])
        first = self.get(a)["handoff"]["release_by_ms"]
        time.sleep(0.5)
        now = self.take_back(a)[1]
        self.assertEqual((now["handoff"]["why"], now["handoff"]["release_by_ms"]), ("taken_back", first))
        self.do(a, "release")
        t.join()

    # ---- the calls

    def test_bad_calls(self):
        good = {"cards": [0, 1], "who": "me", "purpose": "x"}
        for bad in ({"cards": None}, {"count": 2}, {"cards": []}, {"cards": [8]}, {"cards": [-1]}, {"cards": [0, 0]}, {"cards": "0,1"}, {"cards": [True]}, {"cards": [[0]]}, {"cards": None, "count": 9},
                    {"cards": None, "count": 0}, {"cards": None, "count": 2.0}, {"same_cpu": 1}, {"yield_to_chats": "yes"}, {"who": None}, {"who": ""}, {"who": "a\nb"}, {"who": "x" * 129},
                    {"purpose": None}, {"purpose": " "}, {"purpose": "a\nb"}, {"purpose": "x" * 201}, {"purpose": "\ud800"}, {"minutes": 0}, {"minutes": 1}, {"minutes": True},
                    {"minutes": "5"}, {"minutes": float("nan")}, {"minutes": None}, {"secret": "short"}, {"secret": 5}, {"secret": "x" * 15 + "\n"}, {"secret": "\ud800" * 20}):
            self.assertEqual(self.error(self.call("POST", "/manager/holds", {**good, **bad})), (400, "invalid_request_error"), bad)
        self.assertEqual(self.call("GET", "/manager/holds")[1]["holds"], [])
        self.assertEqual(self.call("POST", "/manager/holds", good, key="wrong")[0], 401)
        h = self.ask([0, 1], "active")
        for step in ("renew", "release"):
            for body in ({"secret": "wrong"}, {}, {"secret": None}, {"secret": 5}, {"secret": "\ud800"}, {"secret": holds.Holds.digest(h["secret"])}):
                self.assertEqual(self.error(self.call("POST", f"/manager/holds/{h['id']}/{step}", body)), (403, "wrong_secret"), (step, body))
            self.assertEqual(self.error(self.call("POST", f"/manager/holds/h-000000/{step}", {"secret": h["secret"]})), (404, "not_found"))
        self.assertEqual(self.error(self.call("GET", f"/manager/holds/{h['id']}", X_Hold_Secret="wrong")), (403, "wrong_secret"))
        self.assertEqual(self.error(self.call("GET", "/manager/holds/h-000000")), (404, "not_found"))
        self.assertEqual(self.error(self.do(h, "renew", minutes=1)), (400, "invalid_request_error"))
        self.assertEqual(self.get(h)["state"], "active")
        self.assertEqual([self.do(h, "release")[1]["why"] for _ in range(2)], ["released"] * 2)

    def test_the_same_ask_again(self):
        first, again = (self.ask([0, 1], "active", secret=SECRET) for _ in range(2))
        self.assertEqual((first["id"], first["secret"]), (again["id"], SECRET))
        self.assertEqual(len(self.call("GET", "/manager/holds")[1]["holds"]), 1)
        self.assertNotEqual(self.ask([2, 3], "active")["secret"], SECRET)

    def test_a_full_queue(self):
        self.reboot(max_queued=1)
        self.ask([0, 1], "active")
        self.ask([0, 1], "queued")
        self.assertEqual(self.error(self.call("POST", "/manager/holds", {"cards": [0, 1], "who": "me", "purpose": "x"})), (429, "queue_full"))

    def test_the_state_and_the_secrets(self):
        self.load_unused("a", 3)
        a, b = self.ask([0, 1], "active", secret=SECRET, who="core4 x", purpose="render"), self.ask([0, 1], "queued", purpose="next")
        state, listed = self.call("GET", "/manager/state")[1], self.call("GET", "/manager/holds")[1]
        self.assertLessEqual({"slots", "cards", "queue", "models", "idle_minutes", "kv_store"}, state.keys())
        for s in state["slots"]:
            self.assertLessEqual({"slot", "cards", "socket", "state", "model", "claimed_by", "note", "running", "agents", "idle_s", "unload_in_s", "tokens_per_s", "kv"}, s.keys())
        for c in state["cards"]:
            self.assertLessEqual({"card", "slot", "model", "vram_used_gib", "vram_total_gib", "watts", "watts_at_ms", "watts_note", "asleep", "warning"}, c.keys())
            self.assertLessEqual({"cpu", "pci", "state", "activity", "used_by", "ends_at_ms", "vram_at_ms", "temp_c", "vram_temp_c", "temp_at_ms"}, c.keys())
        self.assertEqual((state["slots"][0]["state"], state["slots"][0]["model"]), ("held", None))
        self.assertIn("render", state["slots"][0]["note"])
        card = state["cards"][0]
        self.assertEqual((card["state"], card["used_by"], card["ends_at_ms"]),
                         ("held", {"kind": "hold", "name": "render", "purpose": "render", "who": "core4 x", "hold_id": a["id"], "pids": []}, a["ends_at_ms"]))
        self.assertEqual((state["cards"][7]["state"], state["cards"][7]["used_by"]["kind"], state["cards"][2]["state"], state["cards"][2]["used_by"]), ("quiet", "model", "free", None))
        self.assertEqual([h["state"] for h in state["holds"]], ["active", "queued"])
        self.assertEqual(listed["rules"], {**{k: RULES[k] for k in ("minutes", "chat_s", "back_minutes", "asker_minutes")}, "on": True, "take_back": True})
        # A hold that waits is no reason for a test to stop, and it is not in the queue of the chats.
        shutil.copy(os.path.join(test_slot_manager.HERE, "api_waits.sh"), self.tmp)
        pathlib.Path(self.tmp, "api.key").write_text(test_slot_manager.KEY)
        waits = lambda: subprocess.run([self.tmp + "/api_waits.sh"], env={**os.environ, "API": "http://%s:%s" % self.server.server_address}, capture_output=True).returncode == 0
        self.assertEqual((state["queue"], waits()), ([], False))
        self.call("POST", "/manager/load", {"model": "b", "slot": 0, "wait_for_cards": True})
        self.assertEqual(([q["kind"] for q in self.call("GET", "/manager/state")[1]["queue"]], waits()), (["load"], True))
        self.call("POST", "/manager/cancel", {"model": "b"})
        self.do(a, "renew")
        self.call("GET", f"/manager/holds/{a['id']}", X_Hold_Secret="wrong-secret-from-me")
        self.do(b, "release")
        self.do(a, "release")
        public = json.dumps([state, listed, self.call("GET", "/manager/state")[1], self.call("GET", "/manager/holds")[1], self.get(a), self.lines])
        saved = pathlib.Path(self.m.run, "holds.json").read_text()
        self.assertIn(a["id"], public)
        for h in (a, b):
            self.assertNotIn(h["secret"], public + saved)
            self.assertNotIn(holds.Holds.digest(h["secret"]), public)
        self.assertNotIn("wrong-secret-from-me", public)


if __name__ == "__main__":
    unittest.main()
