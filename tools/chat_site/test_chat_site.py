"""python3 -m unittest test_chat_site.py. The fake API speaks tools/slot_manager/API.md."""
import http.client
import json
import os
import socket
import stat
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import server
from api import plain, api_error
from machine import machine
from rename_model import rename
from store import Store

HOST = "chat.test"


class FakeApi(BaseHTTPRequestHandler):
    seen, hold, auth, models, sessions = [], None, "Bearer secret-key", [], []

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.headers.get("Authorization") != self.auth:
            return self.reply({"error": {"type": "authentication_error", "message": "no"}}, 401)
        self.reply({"/manager/options": {"options": [{"key": "temperature", "scope": "request", "type": "number"},
                                                     {"key": "context", "scope": "load", "type": "integer"},
                                                     {"key": "max_tokens", "scope": "request", "type": "integer"},
                                                     {"key": "thinking", "scope": "request", "type": "boolean"}]},
                    "/manager/state": {"models": self.models, "slots": [], "cards": []},
                    "/manager/sessions": {"sessions": self.sessions}}[self.path.split("?")[0]])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(body)
        if body["messages"][-1]["content"] == "refuse":
            return self.reply({"error": {"type": "queue_full", "message": "full"}}, 429)
        if body["messages"][-1]["content"] == "nearly full" and "max_tokens" in body:
            return self.reply({"error": {"type": "BadRequestError", "message": "This model's maximum context length is 9 tokens."}}, 400)
        if body["model"] == "moved":
            return self.reply({"error": {"type": "model_changed", "message": "other weights"}, "was": "old", "now": "new"}, 409)
        self.send_response(200)
        self.end_headers()

        def event(line):
            self.wfile.write(line.encode() + b"\n\n")
            self.wfile.flush()
        event(': status {"state": "queued", "model": "m", "place": 2, "of": 3}')
        event('data: {"choices": [{"delta": {"reasoning": "Hm."}}]}')
        event('data: {"choices": [{"delta": {"content": "Hello"}}]}')
        if body["messages"][-1]["content"] == "wait":
            self.hold.wait(10)
        event('data: {"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]}')
        event('data: {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 7}},'
              ' "timings": {"ttft_ms": 120, "predicted_per_second": 88.5}}')
        event("data: [DONE]")


class SiteTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # The backup thread can still write.
        self.addCleanup(folder.cleanup)
        FakeApi.seen, FakeApi.hold = [], threading.Event()
        self.addCleanup(FakeApi.hold.set)
        fake = self.serve(ThreadingHTTPServer(("127.0.0.1", 0), FakeApi))
        fake.handle_error = lambda *a: None  # The stop test closes its connection.
        key = os.path.join(folder.name, "key")
        with open(key, "w") as f:
            f.write("secret-key\n")
        self.config = {"listen": "127.0.0.1", "port": 0, "hosts": [HOST], "allowed": ["127.0.0.0/8"], "data": folder.name + "/data",
                       "api_key_file": key,
                       "api_urls": ["http://127.0.0.1:1", f"http://127.0.0.1:{fake.server_address[1]}"]}  # The first does not answer.
        self.site = self.serve(server.make(self.config)[0])

    def serve(self, made):
        threading.Thread(target=made.serve_forever, daemon=True).start()
        self.addCleanup(made.server_close)
        self.addCleanup(made.shutdown)
        return made

    def call(self, path, body=None, status=200, **headers):
        conn = http.client.HTTPConnection(*self.site.server_address, timeout=10)
        self.addCleanup(conn.close)
        conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                     {"Host": HOST, "Content-Type": "application/json", **headers})
        answer = conn.getresponse()
        self.assertEqual(answer.status, status)
        return answer.read()

    def json(self, path, body=None, **kw):
        return json.loads(self.call("/api/" + path, body, **kw))

    def events(self, chat, start=0):
        lines = self.call(f"/api/chats/{chat}/events?from={start}").decode().splitlines()
        return [json.loads(line[6:]) for line in lines if line.startswith("data: ")][1:]

    def ask(self, text, chat=None, parent=None, options=None):
        chat = chat or self.json("chats", {"model": "m", "options": options or {}})["id"]
        self.json(f"chats/{chat}/send", {"text": text, "parent": parent})
        return chat

    # ---- the stream

    def test_an_answer_streams_and_is_kept(self):
        chat = self.ask("hi", options={"system": "Be short.", "temperature": 0.5, "context": 1000})
        events = self.events(chat)
        self.assertEqual([e["kind"] for e in events], ["status", "thinking", "text", "text", "done"])
        self.assertEqual(events[0]["text"], "Your place in the queue: 2 of 3.")
        self.assertEqual(self.events(chat, 3), events[3:])  # A page that comes back misses nothing.
        answer = self.json("chats/" + chat)["messages"][1]
        self.assertEqual((answer["text"], answer["thinking"], answer["error"]), ("Hello there", "Hm.", None))
        self.assertEqual({k: answer["stats"][k] for k in ("prompt", "cached", "ttft_ms", "speed")},
                         {"prompt": 9, "cached": 7, "ttft_ms": 120, "speed": 88.5})
        sent = FakeApi.seen[0]
        self.assertEqual(sent["messages"], [{"role": "system", "content": "Be short."}, {"role": "user", "content": "hi"}])
        self.assertEqual(sent["temperature"], 0.5)
        self.assertEqual((sent["max_tokens"], sent["priority"]), (32000, "chat"))
        self.assertNotIn("context", sent)  # An option of the load, not of the request.

    def test_the_session_key_stays_the_same_and_the_api_key_stays_on_the_server(self):
        chat = self.ask("hi")
        self.events(chat)
        head = self.json("chats/" + chat)["head"]
        self.ask("more", chat, head)
        self.events(chat)
        self.assertEqual(FakeApi.seen[0]["session_id"], FakeApi.seen[1]["session_id"])
        for path in ("/api/state", "/api/chats", "/api/chats/" + chat, "/app.js"):
            self.assertNotIn(b"secret-key", self.call(path))

    def test_only_a_test_of_the_site_asks_as_an_agent(self):
        api, got = self.site.RequestHandlerClass.api, []
        api.call = lambda method, path, body=None, timeout=8, **headers: got.append((path, headers.get("X-Priority"))) or {}
        for how in ({}, {"X-Priority": "agent"}):
            for path in ("load", "unload"):
                self.json("models/" + path, {"model": "m"}, **how)
        self.assertEqual(got, [("/manager/load", "chat"), ("/manager/unload", "chat"), ("/manager/load", "agent"), ("/manager/unload", "agent")])
        del api.call
        chat = self.json("chats", {"model": "m"})["id"]
        self.json(f"chats/{chat}/send", {"text": "hi", "parent": None}, **{"X-Priority": "agent"})
        self.events(chat)
        self.assertEqual(FakeApi.seen[0]["priority"], "agent")

    def test_a_computer_that_is_off_does_not_hold_the_page(self):
        api = self.site.RequestHandlerClass.api
        right, api.addresses, tried = api.addresses, [], []
        def no_answer(timeout):
            tried.append(1)
            time.sleep(0.3)
            raise OSError
        api.connect = no_answer
        api.kept.clear()
        self.assertIn("does not answer now", self.json("state")["message"])
        began = time.monotonic()
        for _ in range(20):
            self.assertFalse(self.json("state")["ok"])
            self.json("chats")
        self.assertEqual(len(tried), 1)
        self.assertLess(time.monotonic() - began, 2)
        del api.connect
        api.addresses, api.failed = right, time.monotonic() - 4
        self.json("state")  # It starts the next try.
        for _ in range(50):
            if self.json("state")["ok"]:
                return
            time.sleep(0.05)
        self.fail("the page does not see that the computer is back")

    def test_a_restart_keeps_the_time_of_the_last_answer(self):
        self.assertAlmostEqual(self.json("state")["answered"], time.time(), delta=5)
        os.utime(self.config["data"] + "/last-answer", (1000, 1000))
        self.assertEqual(server.make(self.config)[0].RequestHandlerClass.api.answered, 1000)

    def test_the_owner_key_goes_only_with_take_back(self):
        api = self.site.RequestHandlerClass.api
        self.assertFalse(api.can_take_back({"holds": [{}]}))  # This site has no owner key.
        api.owner_key, sent = "owner", []
        self.addCleanup(setattr, http.client.HTTPConnection, "request", http.client.HTTPConnection.request)
        real = http.client.HTTPConnection.request
        http.client.HTTPConnection.request = lambda conn, method, path, body=None, headers={}, **kw: (sent.append((path, headers.get("X-Owner-Key"))), real(conn, method, path, body, headers, **kw))[1]
        self.events(self.ask("hi"))
        self.assertNotIn(b"owner\"", self.call("/api/state"))
        self.call("/api/holds/take-back", {"hold": "h1"}, 502)
        self.assertEqual([p for p, k in sent if k], ["/manager/holds/h1/take_back"])

    def test_a_session_without_an_end_time_does_not_break_the_chat(self):
        chat = self.ask("hi")
        self.events(chat)
        self.addCleanup(setattr, FakeApi, "sessions", [])
        FakeApi.sessions = [{"id": FakeApi.seen[0]["session_id"], "model": "m", "cache": "none", "expires_at_ms": None}]
        self.site.RequestHandlerClass.api.changed()
        self.assertEqual(self.json("chats/" + chat)["cache"], {"state": "none"})

    def test_a_chat_stays_on_its_model_when_the_name_moves(self):
        chat = self.json("chats", {"model": "moved"})["id"]
        self.assertIsNone(self.events(self.ask("hi", chat))[-1]["error"])
        self.assertEqual([b["model"] for b in FakeApi.seen], ["moved", "old"])

    def test_stop_keeps_the_text_so_far(self):
        chat = self.ask("wait")
        while len(self.json("chats/" + chat)["messages"]) < 2 or not FakeApi.seen:
            time.sleep(0.02)
        run_end = threading.Timer(0.3, lambda: self.json(f"chats/{chat}/stop", {}))
        run_end.start()
        began = time.monotonic()
        self.assertEqual(self.events(chat)[-1]["kind"], "done")
        self.assertLess(time.monotonic() - began, 5)
        answer = self.json("chats/" + chat)["messages"][1]
        self.assertEqual((answer["text"], answer["error"], answer["stats"]["stopped"]), ("Hello", None, True))

    def test_a_limit_above_the_rest_of_the_context_is_left_out(self):
        self.assertIsNone(self.events(self.ask("nearly full"))[-1]["error"])
        self.assertEqual(["max_tokens" in body for body in FakeApi.seen], [True, False])

    def test_an_answer_continues_from_its_thoughts(self):
        chat = self.ask("hi")
        self.events(chat)
        self.json(f"chats/{chat}/again", {"message": self.json("chats/" + chat)["head"], "go_on": True, "less": True})
        self.events(chat)
        sent, answer = FakeApi.seen[1], self.json("chats/" + chat)["messages"][1]
        self.assertIn("<thoughts>\nHm.\n</thoughts>", sent["messages"][-1]["content"])
        self.assertIs(sent["thinking"], False)
        self.assertEqual((answer["text"], answer["thinking"], len(answer["versions"])), ("Hello there", "Hm.\n\nHm.", 2))

    def test_an_image_goes_only_to_a_model_that_can_see(self):
        self.addCleanup(setattr, FakeApi, "models", [])
        url = "data:image/png;base64,aGVsbG8="
        for sees in (True, False):
            FakeApi.models = [{"id": "m", "images": sees}]
            self.site.RequestHandlerClass.api.kept.clear()
            chat = self.json("chats", {"model": "m"})["id"]
            sent = self.json(f"chats/{chat}/send", {"text": "What is this?", "images": [url]})["messages"][0]
            self.events(chat)
            self.assertEqual(self.call("/api/images/" + sent["images"][0]), b"hello")
            content = FakeApi.seen[-1]["messages"][0]["content"]
            self.assertEqual(content, [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}] if sees else "What is this?")

    def test_a_refusal_shows_a_message(self):
        done = self.events(self.ask("refuse"))[-1]
        self.assertEqual(done["error"], "Too many requests wait for this model. Try again in a minute.")

    # ---- the gate

    def test_an_address_outside_the_list_gets_no_answer(self):
        site = self.serve(server.make({**self.config, "allowed": ["192.0.2.0/24", "198.51.100.0/24"]})[0])
        with socket.create_connection(site.server_address, 5) as s:
            try:
                s.sendall(f"GET / HTTP/1.1\r\nHost: {HOST}\r\nX-Forwarded-For: 192.0.2.1\r\n\r\n".encode())
                got = s.recv(100)
            except ConnectionError:
                got = b""
        self.assertEqual(got, b"")

    def test_another_site_in_the_owners_browser_is_refused(self):
        self.call("/api/chats", status=403, Host="evil.example")
        self.call("/api/chats", {}, status=403, Origin="https://evil.example")
        self.call("/api/chats", {}, Origin="https://" + HOST)


class WordsTest(unittest.TestCase):
    def test_a_message_about_slots_becomes_plain(self):
        text = ("no slot is free for q:a, and no loaded model is idle. slot 0: external (cards held by PID 12 (server, /home/x)); slot 1: ready (m:b);"
                " slot 2: reserved (video, until 1 PM)")
        self.assertEqual(plain(text, {"q:a": "Qwen", "m:b": "Muse"}), "Cards 0 and 1: another program uses them\nCards 2 and 3: Muse ready\nCards 4 and 5: reserved: video, until 1 PM")

    def test_a_chosen_pair_in_use_is_not_no_cards(self):
        def text(other):
            return str(api_error({"error": {"type": "slots_busy", "message": f"no slot is free for q:a. slot 0: external (x); slot 1: {other}"}}))
        self.assertTrue(text("free").startswith("The cards that you chose are in use.\nCards 0 and 1"))
        self.assertTrue(text("external (x)").startswith("No cards are free for this model.\nCards 0 and 1"))


class MachineTest(unittest.TestCase):
    MODELS = {m: {"id": m, "title": m.upper(), "quant": "W8", "kv": "bf16", "cards_needed": 8 if m == "big" else 2} for m in ("q", "big")}

    @staticmethod
    def state(slots, cards=(), **more):
        """An API without holds: four slots, and the given changes of the cards."""
        slots = [{"slot": i, "cards": [2 * i, 2 * i + 1], "socket": i // 2, "state": "free", "model": None, "note": None, "running": 0, **s} for i, s in enumerate(slots)]
        return {"slots": slots, "cards": [{"card": n, "slot": n // 2, "model": slots[n // 2]["model"], "vram_used_gib": 1, "vram_total_gib": 32, "watts": 40, "watts_at_ms": 5000,
                                           "asleep": None, **(cards[n] if n < len(cards) else {})} for n in range(8)], **more}

    def test_the_present_api(self):
        note = "cards of art gen (cards 4 to 7), by decision of X"
        got = machine(self.state([{"state": "ready", "model": "q", "running": 1}, {"state": "external", "note": "cards held by PID 7 (render, /x)"}, {"state": "reserved", "note": note}, {"state": "reserved", "note": note}],
                                 [{}, {}, {"asleep": True}]), self.MODELS)
        self.assertEqual([(b["kind"], b["title"], b["cards"]) for b in got["blocks"]], [("model", "Q", [0, 1]), ("program", "render", [2, 3]), ("reserved", "art gen", [4, 5, 6, 7])])
        self.assertEqual([c["does"] for c in got["cards"]], ["working"] * 2 + ["asleep"] + [None] * 5)
        self.assertEqual([c["watts_at"] for c in got["cards"][:3]], [None, None, 5])  # An old value has its time.
        self.assertEqual([c["temp"] for c in got["cards"]], [None] * 8)

    def test_one_model_on_all_cards_is_one_block(self):
        got = machine(self.state([{"state": "ready", "model": "big", "running": 1}] * 4), self.MODELS)
        self.assertEqual([b["cards"] for b in got["blocks"]], [list(range(8))])
        self.assertEqual(got["running"], 1)

    def test_holds(self):
        held_cards = []  # Each card of a hold can have another program.

        def held(state, hold, does="working"):
            held_cards.append(hold)
            return {"state": state, "activity": does, "used_by": {"kind": "hold", "name": "render", "who": "a", "hold_id": hold, "pids": [len(held_cards)]}, "ends_at_ms": 9000}
        free = {"state": "free", "activity": "asleep", "used_by": None}
        holds = [{"id": "h1", "state": "active", "handoff": {"release_by_ms": 8000}}, {"id": "h3", "state": "queued", "purpose": "test", "who": "b", "cards": [0], "count": 1, "ready_at_ms": 9000, "place": 1}]
        got = machine(self.state([{}] * 4, [held("held", "h1"), held("held", "h1"), held("still_in_use", "h2", "quiet")] + [free] * 5, holds=holds), self.MODELS)
        self.assertEqual([(b["kind"], b["state"], b["cards"]) for b in got["blocks"]][:3], [("hold", "held", [0, 1]), ("hold", "still_in_use", [2]), ("free", "free", [3])])
        self.assertEqual((got["blocks"][0]["ends"], got["blocks"][0]["handoff"], got["waiting_holds"][0]["ready"]), (9, 8, 9))


class StoreTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # The backup thread can still write.
        self.addCleanup(folder.cleanup)
        self.store = Store(folder.name + "/data")
        self.addCleanup(self.store.db.close)
        self.chat = self.store.create("m")

    def texts(self):
        return [m["text"] for m in self.store.branch(self.chat, self.store.chat(self.chat)["head"])]

    def test_an_edit_keeps_the_old_branch(self):
        first = self.store.add(self.chat, None, "user", "one")
        self.store.add(self.chat, first, "assistant", "answer one")
        self.store.add(self.chat, None, "user", "two")
        self.assertEqual(self.texts(), ["two"])
        self.store.show_version(self.chat, first)
        self.assertEqual(self.texts(), ["one", "answer one"])

    def test_a_new_model_name_changes_all_its_chats_after_a_copy(self):
        for model in ("muse:w8", "muse-2:w8"):
            self.store.add(self.store.create(model), None, "assistant", "x", model=model)
        with self.assertRaises(SystemExit):
            rename(self.store, "muse", "muse-u", {"muse:w8"}, True)
        offered = {"muse-u:w8"}
        self.assertEqual(rename(self.store, "muse", "muse-u", offered), [("muse:w8", "muse-u:w8", 1, 1)])
        self.assertIn("muse:w8", [c["model"] for c in self.store.chats("")])  # Only shown until now.
        rename(self.store, "muse", "muse-u", offered, True)
        self.assertEqual(sorted(c["model"] for c in self.store.chats("")), ["m", "muse-2:w8", "muse-u:w8"])
        self.assertEqual(len([n for n in os.listdir(self.store.folder + "/backups") if n.startswith("before-rename")]), 1)

    def test_a_restart_ends_an_open_answer(self):
        self.store.add(self.chat, None, "assistant", "")
        again = Store(self.store.folder)
        self.addCleanup(again.db.close)
        self.assertIn("restarted", again.branch(self.chat, again.chat(self.chat)["head"])[0]["error"])

    def test_search_finds_titles_and_messages(self):
        self.store.add(self.chat, None, "user", "How do 100% cotton shirts shrink?")
        other = self.store.create("m")
        self.store.change(other, title="Garden")
        self.assertEqual([c["id"] for c in self.store.chats("cotton")], [self.chat])
        self.assertEqual([c["id"] for c in self.store.chats("gard")], [other])
        self.assertEqual([c["id"] for c in self.store.chats("0% c")], [self.chat])
        self.assertEqual(len(self.store.chats("%")), 1)

    def test_delete_removes_messages_and_images(self):
        self.store.add(self.chat, None, "user", "x", [self.store.add_image(self.chat, "image/png", b"data")])
        self.store.delete(self.chat)
        for table in ("messages", "images"):
            self.assertEqual(self.store.rows(f"SELECT * FROM {table}"), [])

    def test_only_the_owner_can_read_the_files_and_the_copy(self):
        self.store.add(self.chat, None, "user", "private")
        copy = self.store.backup()
        for path in (self.store.path, self.store.path + "-wal", copy):
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600, path)
        self.assertEqual(stat.S_IMODE(os.stat(self.store.folder).st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
