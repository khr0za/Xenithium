"""Holds: cards for programs that are not a model of this server. API.md has the rules, HOLDS.md is for the people who ask.

The manager's lock guards all of this. tick() runs each second and after each call. It looks at the whole list again each time and does the
next step, so nothing depends on a thread for one hold. The list is a file, and systemd keeps the locks while the service restarts.
"""
import contextlib
import fcntl
import hashlib
import hmac
import itertools
import json
import os
import re
import secrets
import select
import socket
import threading
import time

NAME = re.compile(r"[A-Za-z0-9._:@/ -]{1,128}")
SECRET = re.compile(r"[A-Za-z0-9_-]{16,128}")
NEVER = float("inf")  # Nobody can say when.
KEEP_ENDED_S = 3600
LIVE = ("active", "still_in_use")


def notify(text, fds=()):
    """One message to systemd. False: systemd did not start this process with a notify socket."""
    path = os.environ.get("NOTIFY_SOCKET")
    if not path:
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect("\0" + path[1:] if path[0] == "@" else path)
            socket.send_fds(s, [text.encode()], fds) if fds else s.send(text.encode())
    except OSError:
        return False
    return True


def notify_barrier(limit_ms=2000):
    """Wait until systemd did what the messages before said."""
    r, w = os.pipe()
    try:
        if notify("BARRIER=1", [w]):
            os.close(w)
            w = None
            p = select.poll()
            p.register(r, 0)
            p.poll(limit_ms)
    finally:
        os.close(r)
        if w is not None:
            os.close(w)


def kept_by_systemd():
    """{name: descriptor} of the locks that systemd kept from the run before."""
    if os.environ.get("LISTEN_PID") != str(os.getpid()):
        return {}
    names = os.environ.get("LISTEN_FDNAMES", "").split(":")
    out = {}
    for fd, name in enumerate(names[:int(os.environ.get("LISTEN_FDS", 0))], 3):
        os.set_inheritable(fd, False)
        out[name] = fd
    return out


class Holds:
    def __init__(self, manager, path, rules, kept=None):
        self.m, self.path = manager, path
        self.rules = {"on": True, "minutes": 60, "chat_s": 60, "back_minutes": 15, "asker_minutes": 10, "every_s": 1, "max_queued": 32, **rules}
        self.rows = []  # In the order of the requests.
        self.owner = {}  # {slot: until when the owner keeps it free of holds}
        self.locks = {}  # {lock file: descriptor} of the slots of live holds, and the shared GPU lock
        self.plans = {}  # {hold id: (detail, ready_at)} of the queue, from the last tick
        self.asked = {}  # {hold id: [who asks for its cards]}
        self.promised = set()  # Cards that a request in the queue gets next.
        self.kept_back = set()  # Free cards that a request in the queue gets when another pair is free for chats. Models can use them until then.
        self.for_person = set()  # Slots that a load of a person waits for.
        self.has_locks = True  # False: a script has the lock of a live hold.
        self.known = {}  # The answers of when() in this tick.
        self.refused = self.m.Refused
        kept = kept_by_systemd() if kept is None else kept
        if os.path.exists(path):
            try:
                with open(path) as f:
                    saved = json.load(f)
                self.rows, self.owner = saved["holds"], {int(k): v for k, v in saved["owner"].items()}
            except (ValueError, KeyError, TypeError) as e:
                os.replace(path, path + ".bad")
                self.m.log(f"holds: {path} was not readable ({type(e).__name__}). It is in {path}.bad, and the list starts empty")
        for h in self.rows:
            if h["state"] == "queued":
                h["cards"], h["seen_at"] = None, time.time()
        wanted = {os.path.basename(p): p for h in self.live() for s in self.slots(h["cards"]) for p in self.m.slot_locks[s]}
        if wanted and self.m.gpu_lock_path:
            wanted[os.path.basename(self.m.gpu_lock_path)] = self.m.gpu_lock_path
        for name, fd in kept.items():
            if name in wanted:
                self.locks[wanted[name]] = fd
            else:
                self.drop_lock(name, fd)
        self.take_locks(self.live())
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.m.closing:
            time.sleep(self.rules["every_s"])
            with self.m.lock:
                if not self.m.closing and (self.promised or any(h["state"] != "ended" for h in self.rows)):
                    self.tick()

    # ---- the list

    @staticmethod
    def slots(cards):
        return sorted({c // 2 for c in cards or ()})

    def live(self):
        return [h for h in self.rows if h["state"] in LIVE]

    def queued(self):
        return [h for h in self.rows if h["state"] == "queued"]

    def on_card(self, card):
        return next((h for h in self.live() if card in h["cards"]), None)

    def on_slot(self, slot):
        return [h for h in self.live() if slot in self.slots(h["cards"])]

    def save(self):
        """The new file replaces the old one in one step, so a crash leaves one of the two complete."""
        try:
            with open(self.path + ".tmp", "w", opener=lambda p, f: os.open(p, f, 0o600)) as f:
                json.dump({"holds": self.rows, "owner": self.owner}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(self.path + ".tmp", self.path)
        except OSError as e:
            self.m.log(f"holds: the list is not saved: {type(e).__name__}")

    def log(self, what, h, **more):
        more = {"cards": ",".join(map(str, h["cards"] or h["want"] or [])) or None, "count": h["count"], "who": h["who"].replace(" ", "_"), **more}
        self.m.log(f"hold {what} id={h['id']} " + " ".join(f"{k}={v}" for k, v in more.items() if v is not None))

    # ---- locks: the lock files of the old scripts, one or two for each slot

    def take_locks(self, live):
        """Take the locks of these live holds that this process does not have. False: a script has one of them."""
        good = True
        paths = [(p, fcntl.LOCK_EX) for h in live for s in self.slots(h["cards"]) for p in self.m.slot_locks[s]]
        if live and self.m.gpu_lock_path:
            paths.append((self.m.gpu_lock_path, fcntl.LOCK_SH))
        for path, kind in paths:
            if path in self.locks:
                continue
            fd = self.m.kept.pop(path, None)  # From the model that left the slot.
            if fd is None:
                fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o664)
                try:
                    fcntl.flock(fd, kind | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    good = False
                    continue
            self.locks[path] = fd
            notify(f"FDSTORE=1\nFDPOLL=0\nFDNAME={os.path.basename(path)}", [fd])
        return good

    def free_locks(self):
        """Give the locks back that no live hold needs."""
        need = {p for h in self.live() for s in self.slots(h["cards"]) for p in self.m.slot_locks[s]} | ({self.m.gpu_lock_path} if self.live() else set())
        gone = [p for p in self.locks if p not in need]
        for path in gone:
            self.drop_lock(os.path.basename(path), self.locks.pop(path))
        if gone:
            notify_barrier()  # A lock is free only when systemd closed its copy too.

    @staticmethod
    def drop_lock(name, fd):
        notify(f"FDSTOREREMOVE=1\nFDNAME={name}")
        os.close(fd)

    # ---- calls

    def bad(self, text):
        return self.refused(400, "invalid_request_error", text)

    def find(self, hid, secret=None, need_secret=True):
        h = next((h for h in self.rows if h["id"] == hid), None)
        if h is None:
            raise self.refused(404, "not_found", f"no hold {hid!r}")
        if need_secret or secret is not None:
            if not isinstance(secret, str) or not SECRET.fullmatch(secret) or not hmac.compare_digest(self.digest(secret), h["secret"]):
                raise self.refused(403, "wrong_secret", "the secret of this hold is wrong or missing")
            h["seen_at"] = time.time()
        return h

    @staticmethod
    def digest(secret):
        return hashlib.sha256(secret.encode()).hexdigest()

    def minutes(self, req):
        n = req.get("minutes", self.rules["minutes"])
        if type(n) not in (int, float) or not 0 < n <= self.rules["minutes"]:
            raise self.bad(f"minutes must be a number above 0 and at most {self.rules['minutes']:g}")
        return n

    def ask(self, req):
        if not self.rules["on"]:
            raise self.refused(404, "holds_off", "this server gives no holds on cards now")
        cards, count, same_cpu, soft = req.get("cards"), req.get("count"), req.get("same_cpu", False), req.get("yield_to_chats", False)
        who, purpose, secret, minutes = req.get("who"), req.get("purpose"), req.get("secret"), self.minutes(req)
        if (cards is None) == (count is None):
            raise self.bad('give "cards" (a list of card numbers) or "count" (how many cards)')
        if cards is not None and (not isinstance(cards, list) or not cards or any(type(c) is not int or not 0 <= c <= 7 for c in cards) or len(set(cards)) != len(cards)):
            raise self.bad('"cards" must be a list of different card numbers from 0 to 7')
        if count is not None and (type(count) is not int or not 1 <= count <= 8):
            raise self.bad('"count" must be 1 to 8')
        if type(same_cpu) is not bool or type(soft) is not bool:
            raise self.bad("same_cpu and yield_to_chats must be true or false")
        if not isinstance(who, str) or not NAME.fullmatch(who):
            raise self.bad('"who" must be 1 to 128 of the characters A-Z a-z 0-9 . _ : @ / - and space, for example your session id')
        if not isinstance(purpose, str) or not purpose.strip() or len(purpose) > 200 or not purpose.isprintable():
            raise self.bad('"purpose" must be one line of 1 to 200 characters')
        if secret is not None and not (isinstance(secret, str) and SECRET.fullmatch(secret)):
            raise self.bad('"secret" must be 16 to 128 of the characters A-Z a-z 0-9 _ -')
        with self.m.lock:
            if secret and (h := next((h for h in self.rows if h["secret"] == self.digest(secret) and h["state"] != "ended"), None)):
                h["seen_at"] = time.time()
                return {**self.view(h), "secret": secret}  # The same call again, because the client did not get the answer.
            h = {"id": "h-" + secrets.token_hex(3), "secret": self.digest(secret := secret or secrets.token_urlsafe(24)), "state": "queued",
                 "want": sorted(cards) if cards else None, "cards": None, "count": count or len(cards), "same_cpu": same_cpu, "minutes": minutes,
                 "who": who, "purpose": purpose.strip(), "yield": soft, "asked_at": time.time(), "seen_at": time.time(), "began_at": None,
                 "ends_at": None, "renewals": 0, "cut": None, "ended_at": None, "why": None, "before": {}}
            choices = self.choices(h)
            if not choices:
                kept = {s: self.m.reserved[s] for s in (self.slots(cards) if cards else sorted(self.m.reserved)) if s in self.m.reserved}
                if kept:
                    raise self.refused(409, "reserved", "these cards are kept for somebody: " + "; ".join(f"cards {2 * s} and {2 * s + 1}: {n}" for s, n in kept.items()))
                raise self.bad(f"no {h['count']} cards can be free at one CPU")
            if not soft and not any(self.pair_beside(c, ())[0] == 0 for c in choices):
                raise self.refused(400, "needs_yield", "this hold leaves no pair of cards for chats. Ask for fewer cards, or send yield_to_chats: true "
                                                       f"and be ready to release within {self.rules['chat_s']:g} seconds when a chat waits.")
            if len(self.queued()) >= self.rules["max_queued"]:
                raise self.refused(429, "queue_full", f"{self.rules['max_queued']} requests for cards already wait")
            self.rows.append(h)
            self.log("asked", h, minutes=f"{minutes:g}", yield_to_chats=int(soft))
            self.tick()
            self.save()
            return {**self.view(h), "secret": secret}

    def renew(self, hid, req):
        minutes = self.minutes(req)
        with self.m.lock:
            h = self.find(hid, req.get("secret"))
            self.tick()
            if h["state"] != "active":
                raise self.refused(409, "hold_not_active", f"this hold is {h['state']}" + (f" ({h['why']})" if h["why"] else "") + ". Ask for a new one.", hold=self.view(h))
            if h["cut"] or h["id"] in self.asked:
                self.log("renewal refused", h)
                raise self.refused(409, "handoff", "somebody else asks for these cards. Release them as soon as you can, at the latest at release_by_ms.", hold=self.view(h))
            h["ends_at"], h["renewals"] = time.time() + 60 * minutes, h["renewals"] + 1
            h["told"] = False
            self.log("renewed", h, minutes=f"{minutes:g}")
            self.save()
            return self.view(h)

    def release(self, hid, req):
        with self.m.lock:
            h = self.find(hid, req.get("secret"))
            if h["state"] == "queued":
                self.end(h, "cancelled")
            elif h["state"] == "active":
                self.finish(h, "released")
            self.tick()
            self.save()
            return self.view(h)

    def take_back(self, hid):
        """The owner's button. The holder gets some seconds, and other holds do not get these cards for some minutes."""
        with self.m.lock:
            h = self.find(hid, need_secret=False)
            if h["state"] == "queued":
                self.end(h, "taken_back")
            elif h["state"] in LIVE:
                self.owner.update(dict.fromkeys(self.slots(h["cards"]), time.time() + 60 * self.rules["back_minutes"]))
                if h["state"] == "active":
                    self.cut(h, "taken_back")
            self.tick()
            self.save()
            return self.view(h)

    def show(self, hid=None, secret=None):
        with self.m.lock:
            if hid is not None:
                return self.view(self.find(hid, secret, need_secret=False))
            return {"holds": self.views(), "rules": {k: self.rules[k] for k in ("minutes", "chat_s", "back_minutes", "on", "asker_minutes")}}

    # ---- steps of a hold

    def cut(self, h, why):
        if not h["cut"] or (h["cut"]["why"] == "chat" and why != "chat"):
            h["cut"] = {"why": why, "at": min(self.release_by(h), time.time() + self.rules["chat_s"])}
            self.save()
            self.log("must be released", h, why=why, within_s=round(h["cut"]["at"] - time.time()))

    def release_by(self, h):
        return min(h["ends_at"], h["cut"]["at"]) if h["cut"] else h["ends_at"]

    def look(self, fresh):
        if fresh:
            self.m.card_cache = (0.0, {}, {})
        self.m.scan_cards()

    def users(self, h, fresh=False):
        """The programs that have a card of this hold open. Those that already had it open before the hold do not count, for example a browser."""
        self.look(fresh)
        return [{"card": c, "pid": p, "name": self.m.program(p)} for c in h["cards"] or () for p in sorted(self.m.card_users.get(c, ())) if p not in h["before"].get(str(c), ())]

    def begin(self, h, cards):
        """The next step to an active hold on these cards. The caller found them free, or with a model that nobody uses."""
        slots, self.known = self.slots(cards), {}
        there = [r for r in self.m.replicas if set(r.slots) & set(slots)]
        h["cards"] = list(cards)
        if there:
            self.m.claims.update(dict.fromkeys(slots, "hold " + h["id"]))  # So no model takes one of the slots, also when another hold on it ends.
            for r in there:
                self.m.stop(r, f"hold {h['id']}")
            self.plans[h["id"]] = ("a model leaves the cards", time.time() + 10)
            return
        with self.m.power_lock:
            pass  # The idle power script changes no links of these cards now.
        self.look(fresh=True)
        why = None
        if self.m.foreign_cards.keys() & set(cards):
            why = "a program without a hold took these cards"
        else:
            try:
                why = None if self.take_locks([h]) else "a script took the lock of these cards"
            except OSError as e:
                why = f"the lock files do not work: {type(e).__name__}"
        self.unclaim(h)
        if why:
            h["cards"] = None  # The end of the tick gives back what it took.
            self.plans[h["id"]] = (why, None)
            return
        h["state"], h["began_at"] = "active", time.time()
        h["ends_at"] = h["began_at"] + 60 * h["minutes"]
        h["before"] = {str(c): sorted(self.m.card_users.get(c, ())) for c in cards}
        self.log("began", h, waited_s=round(h["began_at"] - h["asked_at"]))
        self.m.check_power_limit(slots)
        self.save()
        self.m.lock.notify_all()

    def unclaim(self, h):
        for s in [s for s, who in self.m.claims.items() if who == "hold " + h["id"]]:
            del self.m.claims[s]
            self.m.free_locks({p: self.m.kept.pop(p) for p in self.m.slot_locks[s] if p in self.m.kept})
        self.m.drop_gpu_lock()

    def finish(self, h, why):
        """The time of the holder is over. The cards become free now, or when its program ends."""
        h["why"] = why
        if left := self.users(h, fresh=True):
            h["state"] = "still_in_use"
            self.log("over, still in use", h, why=why, by=",".join(f"{u['name']}:{u['pid']}" for u in left[:4]))
            self.save()
        else:
            self.end(h, why)

    def end(self, h, why):
        cards, was = h["cards"], h["state"]
        h.update(state="ended", why=why, ended_at=time.time(), cut=None)
        self.unclaim(h)
        self.log("ended", h, why=why, held_s=round(h["ended_at"] - h["began_at"]) if h["began_at"] else None)
        if was != "queued":
            self.m.power_queue.put(self.slots(cards))
        self.save()
        self.m.lock.notify_all()

    # ---- who gets which cards

    def choices(self, h):
        """All groups of cards that fit this request, without the reserved slots."""
        if h["want"]:
            groups = [tuple(h["want"])]
        else:
            groups = itertools.combinations(range(8), h["count"])
        return [g for g in groups if not any(c // 2 in self.m.reserved for c in g) and (not h["same_cpu"] or len({c // 4 for c in g}) == 1)]

    def pair_beside(self, cards, others=None):
        """(when a pair can be free for chats beside a hold on these cards that does not yield: 0 = now, the holds that must end for it)."""
        if others is None:
            others = [h for h in self.rows if h["state"] != "ended" and h["cards"] and not h["yield"] and not set(h["cards"]) & set(cards)]
        best = NEVER, []
        for s in set(range(4)) - set(self.slots(cards)) - set(self.m.reserved):
            there = [h for h in others if s in self.slots(h["cards"])]
            at = max((self.release_by(h) if h["state"] == "active" else NEVER for h in there), default=0)
            best = min(best, (at, there), key=lambda x: x[0])
        return best

    def when(self, card, person=False):
        if (card, person) not in self.known:
            self.known[card, person] = self.find_when(card, person)
        return self.known[card, person]

    def find_when(self, card, person):
        """(when this card can be free: 0 = now, what it waits for)."""
        m, slot, now = self.m, card // 2, time.time()
        if h := self.on_card(card):
            if h["state"] == "still_in_use":
                return NEVER, f"the hold {h['id']} of {h['who']} is over, but its program still has card {card}"
            return self.release_by(h), f"hold {h['id']} of {h['who']} has card {card}"
        if pids := m.foreign_cards.get(card):
            return NEVER, f"a program without a hold has card {card}: PID {m.holder(sorted(pids)[0])}"
        if self.owner.get(slot, 0) > now and not person:
            return self.owner[slot], f"the owner took card {card} back"
        if slot in m.claims:
            return NEVER, f"{m.claims[slot]} takes card {card} now"
        if r := m.on_slot(slot):
            if r.state == "stopping":
                return now + 5, f"{r.model} leaves card {card}"
            if any(not t.agent for t in m.waiting(r.model)) or r.inflight > r.agents:
                return NEVER, f"a chat uses {r.model} on card {card}"
            if m.used_by_chat(r) and not person:
                return now + 60 * m.agent_rules["chat_minutes"] - (time.monotonic() - r.last_chat), f"a person used {r.model} on card {card} a short time ago"
            if r.state != "ready" or r.draining is not None:
                return NEVER, f"{r.model} loads or unloads on card {card}"
            return (now + 1, f"agents use {r.model} on card {card}") if r.inflight else (0, None)
        if m.gpu_lock_path not in self.locks and m.gpu_lock_path and (pid := m.lock_holder(m.gpu_lock_path, ("WRITE",))):
            return NEVER, f"a test holds all cards: PID {m.holder(pid)}"
        if why := m.tested(slot):
            return (now + 60 if person else NEVER), why
        return 0, None

    def chat_waits(self):
        """True if a chat waits for cards."""
        m = self.m
        return any(not t.agent and t.replica is None and t.blocked and not m.live(t.model) and t.model not in m.claims.values() for t in m.tickets)

    def tick(self):
        try:
            try:
                self.step()
            finally:
                self.free_locks()  # Only now: the next hold on the same cards kept the lock of the one that ended.
        except Exception as e:  # The next tick tries again. A fault here must not stop the service.
            self.m.log(f"holds: {type(e).__name__}: {e}")

    def step(self):
        m, now = self.m, time.time()
        for h in [h for h in self.rows if h["state"] == "ended" and now - h["ended_at"] > KEEP_ENDED_S]:
            self.rows.remove(h)
        for h in self.live():
            if h["state"] == "still_in_use":
                if not self.users(h):
                    self.end(h, h["why"])
            elif now >= self.release_by(h):
                self.finish(h, h["cut"]["why"] if h["cut"] and h["cut"]["at"] <= now else "expired")
        for h in self.queued():
            if now - h["seen_at"] > 60 * self.rules["asker_minutes"]:
                self.end(h, "not_asked_for")
        had, self.has_locks = self.has_locks, self.take_locks(self.live())
        if had and not self.has_locks:
            m.log("holds: a script has the lock of a held card")
        self.asked, self.plans, self.promised, self.kept_back, self.known, self.for_person = {}, {}, set(), set(), {}, set()
        for r in m.replicas:
            r.give_up = False
        m.scan_cards()  # find_when() looks at what it finds.
        # Loads of a person first, then all in the order of their time.
        line = [(not w.agent, now - (time.monotonic() - w.joined), "load", name, w) for name, w in m.wanted.items()] + [(False, h["asked_at"], "hold", h["id"], h) for h in self.queued()]
        for person, _, kind, name, x in sorted(line, key=lambda x: (not x[0], x[1])):
            if kind == "load":
                self.plan_load(name, x, person)
            elif x["cards"] and self.chat_waits():  # The chat gets the cards of the model that leaves.
                x["cards"] = None
                self.unclaim(x)
                self.plans[x["id"]] = ("a chat gets cards first", now + 5)
            elif x["cards"]:  # Its model leaves now.
                self.promised |= set(x["cards"])
                if not any(m.on_slot(s) for s in self.slots(x["cards"])):
                    self.begin(x, x["cards"])
                else:
                    self.plans[x["id"]] = ("a model leaves the cards", now + 10)
            else:
                self.plan_hold(x)
        self.yield_to_chats()

    def yield_to_chats(self):
        """A chat waits for cards: one hold that promised to yield must go. A load of a person needs the holds on its slots. If nobody waits any more, the holder can stay."""
        chat, now = self.chat_waits(), time.time()
        soft = [h for h in self.live() if h["state"] == "active" and h["yield"]]
        for h in soft:
            wanted = bool(self.for_person & set(self.slots(h["cards"])))
            if wanted:
                self.cut(h, "chat")
            elif not chat and h["cut"] and h["cut"]["why"] == "chat":
                h["cut"] = None
                self.save()
                self.log("can stay, no chat waits", h)
        if any(h["began_at"] and h["state"] == "ended" and now - h["ended_at"] < 2 for h in self.rows):
            return  # The chat takes these cards in a moment, so no other holder has to go for it.
        if chat and not any(h["cut"] for h in soft):
            pairs = [h for h in soft if any(all(o["yield"] for o in self.on_slot(s)) for s in self.slots(h["cards"]))]
            for h in sorted(pairs, key=lambda h: (len(h["cards"]), -h["began_at"]))[:1]:
                first = next(s for s in self.slots(h["cards"]) if all(o["yield"] for o in self.on_slot(s)))
                for o in self.on_slot(first):
                    self.cut(o, "chat")

    def ask_holders(self, cards, waiter):
        for h in {h["id"]: h for c in cards if (h := self.on_card(c))}.values():
            if h["id"] not in self.asked and not h.get("told"):
                h["told"] = True
                self.log("asked for by somebody else", h, by=waiter["who"].replace(" ", "_"))
            self.asked.setdefault(h["id"], []).append(waiter)
        self.promised |= set(cards)

    def plan_load(self, model, w, person):
        """A load that waits is a request for the cards of holds too."""
        n, slot, groups = w.args[3], w.args[2], {1: ((0,), (1,), (2,), (3,)), 2: ((0, 1), (2, 3)), 4: ((0, 1, 2, 3),)}
        best = min(((max(self.when(c, person)[0] for s in g for c in (2 * s, 2 * s + 1)), g) for g in groups[n]
                    if (slot is None or slot in g) and not set(g) & set(self.m.reserved)), default=None)
        if best:
            if person and best[0]:
                self.for_person |= set(best[1])
            self.ask_holders([c for s in best[1] for c in (2 * s, 2 * s + 1)], {"kind": "load", "who": "a person" if person else "an agent", "purpose": f"load of {model}"})

    def plan_hold(self, h):
        m, options = self.m, []
        for g in self.choices(h):
            waits = [self.when(c) for c in g]
            at, why = max(waits, key=lambda w: w[0])
            pair_at, holders = (0, []) if h["yield"] else self.pair_beside(g)
            if set(g) & (self.promised | self.kept_back):
                at, why = NEVER, "an earlier request gets these cards first"
            elif pair_at > at or pair_at == NEVER:
                at, why = pair_at, "one pair of cards must stay for chats, so another hold must end first" + "".join(f": hold {o['id']} of {o['who']}" for o in holders[:1])
            slots = self.slots(g)
            half = sum(len([c for c in g if c // 2 == s]) == 1 and not self.on_slot(s) for s in slots)  # A new half pair closes the pair for models.
            options.append((at, len(holders), sum(m.on_slot(s) is not None for s in slots), half, len(set(slots) & m.shared), g, why, [c for o in holders for c in o["cards"]]))
        if not options:
            self.plans[h["id"]] = ("these cards are reserved now", None)
            return
        at, _, _, _, _, cards, why, beside = min(options)
        if at == 0 and self.chat_waits():
            at, why = time.time() + 5, "a chat gets cards first"
        elif at == 0:
            self.promised |= set(cards)
            return self.begin(h, cards)
        self.plans[h["id"]] = (why, None if at == NEVER else at)
        if set(cards) & (self.promised | self.kept_back) or beside and at == NEVER or not h["yield"] and self.pair_beside(cards)[0] == NEVER:  # It cannot get these cards, so it does not keep them from others.
            return
        if beside:  # The cards that become the pair for chats. Its own cards stay open for models until then.
            self.kept_back |= set(cards)
        self.ask_holders([c for c in cards if not beside or self.on_card(c)] + beside, {"kind": "hold", "who": h["who"], "purpose": h["purpose"]})
        there = {r for s in self.slots(cards) if (r := m.on_slot(s))}
        if there and at <= time.time() + 1:
            for r in there:
                r.give_up = True  # Only agents keep these cards, so no new agent request starts there.

    # ---- what the API shows

    def view(self, h):
        ms = lambda t: int(1000 * t) if t is not None else None
        line, now = self.queued(), time.time()
        detail, ready_at = self.plans.get(h["id"], (None, None)) if h["state"] == "queued" else (None, None)
        cards = h["cards"] or h["want"]
        out = {"id": h["id"], "state": h["state"], "place": line.index(h) + 1 if h in line else None, "of": len(line) if h in line else None,
               "detail": detail, "ready_at_ms": ms(ready_at), "cards": cards, "count": h["count"], "same_cpu": h["same_cpu"], "who": h["who"], "purpose": h["purpose"],
               "yield_to_chats": h["yield"], "asked_at_ms": ms(h["asked_at"]), "began_at_ms": ms(h["began_at"]), "ends_at_ms": ms(h["ends_at"]),
               "left_s": max(0, round(self.release_by(h) - now)) if h["state"] == "active" else None, "renewals": h["renewals"], "handoff": None,
               "in_use_by": self.users(h) if h["state"] in LIVE else [], "ended_at_ms": ms(h["ended_at"]), "why": h["why"]}
        if h["state"] == "active" and (h["cut"] or h["id"] in self.asked):
            out["handoff"] = {"release_by_ms": ms(self.release_by(h)), "why": h["cut"]["why"] if h["cut"] else "asked_for", "asked_by": self.asked.get(h["id"], [])}
        if h["state"] in LIVE:
            nodes = [self.m.nodes[c][0] for c in cards] if self.m.nodes else [f"/dev/dri/card-{c}" for c in cards]
            out.update(pci=[self.m.pci[c] for c in cards], nodes=nodes, env={"ZE_AFFINITY_MASK": ",".join(map(str, cards))},
                       sandbox=["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/dev/dri", *(a for n in nodes for a in ("--dev-bind", n, n))],
                       sandbox_env={"ZE_AFFINITY_MASK": ",".join(map(str, range(len(cards))))})
        return out

    def views(self):
        return [self.view(h) for h in self.rows]
