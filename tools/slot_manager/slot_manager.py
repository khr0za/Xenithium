"""Starts and stops model servers on four card pairs ("slots"), and gives each request a slot. Standard library only.

One lock guards all state: a copy ("replica") stops taking requests in the same step that finds it idle, so no request can reach
a replica that stops. The manager reads the power of a card only while a model is on it, because a read can wake an idle card.
API.md has the calls, and manager_http.py serves them.
"""
import contextlib
import fcntl
import glob
import hashlib
import http.client
import json
import os
import pathlib
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict

from catalog import MIN_CONTEXT, Catalog
from dp4_router import CONNECT_TIMEOUT, MAX_SESSIONS
from holds import Holds
from sessions import Sessions

SOCKETS = (0, 0, 1, 1)
CPUS = ("0-23,96-119", "48-71,144-167")
ALL = (0, 1, 2, 3)
CARDS = range(8)
GROUPS = {1: ((0,), (1,), (2,), (3,)), 2: ((0, 1), (2, 3)), 4: (ALL,)}
FOREIGN_VRAM_KIB = 1 << 20  # Below 1 GiB, for example a browser, the engine's own VRAM reserve is enough.
SHARED_VRAM_KIB = 64 << 10  # A shared slot must be empty. This much is only an open card.
DRAIN_TIMEOUT = 3600
ENGINE_SLOTS = 16  # Requests that one engine runs at the same time, if neither the engine nor models.json ("max_streams") says another number.
LOAD_GUESS_S = 40
ENGINE_LOGS = 10  # The log files of an engine that stay for each slot, with the present one.
TOGETHER = (1.0, 1.0, 1.7, 1.85, 2.0)  # How much longer a load takes when 1, 2, 3 or 4 servers load. Measured on Dec 23, 2026 (3 is a guess).


class Refused(Exception):
    def __init__(self, status, kind, message, **extra):
        super().__init__(message)
        self.status, self.kind, self.extra = status, kind, extra


class Replica:
    def __init__(self, model, slots, port, options, streams=ENGINE_SLOTS):
        self.model, self.slots, self.port, self.options = model, slots, port, options
        self.state, self.proc = "loading", None
        self.draining = None  # Since when it takes no new requests.
        self.started = self.last_used = time.monotonic()
        self.inflight = self.tokens = 0  # The running requests, and the KV tokens that they can need.
        self.agents = self.agent_tokens = 0  # The part of them that agents have.
        self.last_chat = None  # When a person used it last: a chat, or a load call.
        self.give_up = False  # A hold needs just these cards, and only agents use them: no new agent request.
        self.healthy, self.locks = True, {}  # locks: {lock file: descriptor}
        self.together = 1  # How many servers loaded at the same time as this one.
        self.keeps_sessions = False  # The engine has a KV store with session keys.
        self.kv, self.engine_slots, self.counters, self.rates = {}, streams, None, {"answer": None, "prompt": None}

    @property
    def key(self):
        return self.slots[0]


class Ticket:
    """One request, from its arrival to its end."""

    def __init__(self, model, session, user, tokens, agent=False):
        self.model, self.session, self.user, self.tokens, self.agent = model, session, user, tokens, agent
        self.sock, self.cut = None, False  # The connection to the engine. cut: this agent request must end now.
        self.joined = time.monotonic()
        self.replica, self.tried, self.turn, self.began = None, set(), None, None  # began: when it got its replica
        self.blocked = None  # Why no slot can take it now, if another program has the cards.


class WaitingLoad:
    """A load that waits until another program gives the cards back."""

    def __init__(self):
        self.args, self.joined, self.detail = None, time.monotonic(), None
        self.agent = False


def render_nodes():
    """The render nodes of the Intel cards in PCI order, which is Level Zero's order, with their NUMA nodes."""
    out = []
    for path in glob.glob("/sys/class/drm/renderD*"):
        device = os.path.realpath(path + "/device")
        with open(device + "/vendor") as f:
            if f.read().strip() != "0x8086":
                continue
        with open(device + "/numa_node") as f:
            out.append((os.path.basename(device), "/dev/dri/" + os.path.basename(path), int(f.read())))
    return [(node, numa) for _, node, numa in sorted(out)]


def pci_address(node):
    return os.path.basename(os.path.realpath(f"/sys/class/drm/{os.path.basename(node)}/device"))


class Manager:
    Refused = Refused

    def __init__(self, config, run_dir):
        self.config, self.run = config, run_dir
        self.logs = os.path.join(os.path.dirname(run_dir), "logs")
        os.makedirs(self.run, exist_ok=True)
        os.makedirs(self.logs, exist_ok=True)
        self.catalog = Catalog(config)
        self.specs = self.catalog.specs
        self.check_store()
        self.idle_s = config["idle_minutes"] * 60
        self.load_timeout = config.get("load_timeout_s", 1200)
        self.pin = config.get("pin", True)
        self.nodes = render_nodes() if self.pin else []
        if self.pin and [n for _, n in self.nodes] != [0, 0, 0, 0, 1, 1, 1, 1]:
            raise SystemExit(f"card-to-NUMA map is {self.nodes}, expected 4 cards on node 0, then 4 on node 1")
        self.pci = [pci_address(node) for node, _ in self.nodes] or [None] * 8
        live = [p for p in glob.glob(self.run + "/*.pid") if self.pid_file_alive(p)]
        if live:
            raise SystemExit(f"model servers from an earlier run are alive ({live}). Run stop_dp4.sh {self.run} first.")
        self.lock = threading.Condition()
        self.replicas = []
        self.tickets = []
        self.agent_rules = {"stream_share": 0.75, "kv_share": 0.75, "chat_minutes": 15, "end_s": 60, "wait_minutes": 10, **config.get("agents", {})}
        self.turns = {}  # {(model, agent): the turn of the request that got a slot last}, for the fair queue
        self.last_turns = {}  # {(model, user): the turn after the user's last request}
        self.homes = OrderedDict()  # {(model, hash of the first messages): slot}, for requests without a session
        self.sessions = Sessions(os.path.join(run_dir, "sessions.json"), config.get("session_days", 14))
        self.max_waiting = config.get("max_waiting", 64)
        self.failures = {}
        self.claims = {}  # {slot: the model whose load waits for it}
        self.wanted = {}  # {model: its WaitingLoad}
        self.kept = {}  # The locks of claimed slots, from the stop of the old model to the start of the new one.
        self.load_times_file = os.path.join(run_dir, "load_times.json")
        self.load_times = {}
        if os.path.exists(self.load_times_file):
            with open(self.load_times_file) as f:
                self.load_times = json.load(f)
        store = config.get("kv_store_dir")  # Only for a variant with "kv_store": true. Without it, a KV cache ends with its server.
        self.store_cache = (float("-inf"), None)
        self.store_env = {"XEN_KV_STORE_DIR": store, "XEN_KV_STORE_DAYS": str(self.sessions.keep_days),
                          "XEN_KV_STORE_DISK_GIB": str(config["kv_store_disk_gib"])} if store else {}
        self.watts, self.energy = {}, {}  # {card: (watts, time in ms)}, and {card: (time, energy counter, the card worked)}
        self.temps = {}  # {card: (chip, memory, time in ms)}, in C
        self.irqs, self.busy_at = {}, {}  # {card: its interrupt count}, and {card: when that changed last. None: it did not change since the start}
        self.limit_warnings = {}  # {card: why its power limit is wrong}, from the last load on it
        self.closing = False
        self.card_cache = (0.0, {}, {})
        self.card_files = {}  # {open file of a card: (time of the read, client, KiB)}
        self.card_users, self.foreign_cards, self.vram_at = {}, {}, {}  # {card: PIDs that have it open}, {card: PIDs with memory on it}, {card: time of the memory value}
        self.gpu_lock_path = config.get("gpu_lock")
        self.gpu_lock = None
        self.shared = set(config.get("shared_slots", ()))  # Slots that other programs use too: the last choice, and only when they are empty.
        self.slot_locks = config.get("slot_locks") or [[]] * 4  # The lock files of each slot. A test on some cards takes only theirs.
        self.reserved_file = os.path.join(self.run, "reserved.json")
        self.reserved = {}
        if os.path.exists(self.reserved_file):
            with open(self.reserved_file) as f:
                self.reserved = {int(k): v for k, v in json.load(f).items()}
        self.power_script = config.get("idle_power")  # idle_power.sh. Without this setting, the cards keep their power settings.
        self.power_every = config.get("idle_power_minutes", 5) * 60
        self.power_queue = queue.SimpleQueue()
        self.power_lock = threading.Lock()  # Held while the script runs. Take it only below self.lock.
        self.power_failed = set()
        self.holds = Holds(self, os.path.join(self.run, "holds.json"), config.get("holds", {}))
        threading.Thread(target=self.watch, daemon=True).start()
        if self.power_script:
            threading.Thread(target=self.keep_idle_power, daemon=True).start()

    def check_store(self):
        """The KV store of the engine tells two models apart by the names, sizes and times of their weight files. If these are equal in two
        folders, a saved chat of one model could load in the other one."""
        seen = {}
        for s in self.specs.values():
            files = sorted(glob.glob(s["path"] + "/*.safetensors")) if s.get("kv_store") else []
            sign = tuple((os.path.basename(f), (st := os.stat(f)).st_size, st.st_mtime_ns) for f in files)
            if sign and os.path.realpath(seen.setdefault(sign, s["path"])) != os.path.realpath(s["path"]):
                raise SystemExit(f"the weight files in {seen[sign]} and {s['path']} have the same names, sizes and times, so the KV store cannot tell "
                                 "the two models apart. Touch the files of one of them.")

    def check_same_model(self, session, name, model, accepted):
        """A name can get a new meaning in models.json. Then a saved chat does not go on with other weights before its client agrees.
        Return a note for the client if a name moved, or None."""
        path, moved = self.specs[model]["path"], self.config.get("moved_names", {})
        before = {k.lower(): v for k, v in moved.items()}.get(name.lower().split(":")[0])
        with self.lock:
            row = self.sessions.rows.get(session) or {}
            was, old_ids = row.get("path"), self.catalog.find(before)
            if row and was is None and old_ids:  # From a version that did not write the path. row["model"] is an id of that version.
                root = row["model"].split(":")[0]
                if root.lower() == name.lower().split(":")[0] or self.catalog.find(root) == old_ids:
                    was = self.specs[old_ids[0]]["path"]
            if was and was != path and not accepted and row.get("asked", name) == name:
                old = next((s["root"] for s in self.specs.values() if s["path"] == was), None)
                raise Refused(409, "model_changed", f"the name {name} means {model} now. This chat began with {old or 'a model that is gone'}. "
                                                    f"Send model: {old or model} to go on as before, or accept_model_change: true.", was=old, now=model)
            if session:
                self.sessions.asked[session] = (name, path)
        return f"{name} means {model} now, before it was {before}" if before and self.catalog.find(before) != self.catalog.find(name) else None

    # ---- requests: a ticket waits in the queue of its model until a replica has room for it

    def choose_loaded(self, ids, session):
        """The variant for a chat: the one of the session if it is loaded, else a loaded one, else the default."""
        with self.lock:
            live = [i for i in ids if self.live(i) or i in self.claims.values()]
            return next((i for i in live if self.sessions.home(session, i) is not None), (live or ids)[0])

    def join(self, model, session, user, tokens, agent=False):
        self.check_available(model)
        t = Ticket(model, session, user, min(tokens, self.specs[model]["context_max"]), agent)
        with self.lock:
            if len(self.waiting(model)) >= self.max_waiting:
                raise Refused(429, "queue_full", f"{self.max_waiting} requests already wait for {model}")
            # Start-time fair queueing: each request of a user gets a later turn, so one busy session cannot hold back the others.
            now = self.turns.get((model, agent), 0)
            start = max(now, self.last_turns.get((model, agent, user), 0))
            self.last_turns[model, agent, user] = start + 1
            for k in [k for k, v in self.last_turns.items() if v <= self.turns.get(k[:2], 0)]:
                del self.last_turns[k]
            t.turn = (agent, start, t.joined)  # Chats go first.
            self.tickets.append(t)
        return t

    def admit(self, t, wait=1.0):
        """Give the ticket a replica and return True, or do what brings it nearer, wait up to `wait` seconds and return False."""
        with self.lock:
            if self.closing:
                raise Refused(503, "stopping", "the server is about to stop")
            if t.agent and time.monotonic() - t.joined > 60 * self.agent_rules["wait_minutes"]:
                raise self.try_again(f"{t.model} had no room for an agent in {self.agent_rules['wait_minutes']:g} minutes. {t.blocked or ''}")
            spec = self.specs[t.model]
            mine = [r for r in self.replicas if r.model == t.model and r.state in ("loading", "ready") and self.takes(r, t)]
            ready = [r for r in mine if r.state == "ready" and r.key not in t.tried]
            if mine and not ready and all(r.state == "ready" for r in mine):
                raise Refused(502, "no_answer", f"the model server of {t.model} does not answer")
            if not mine:
                self.check_failure(t.model, t.joined)
                if t.model not in self.claims.values():
                    if self.whole(t.model):
                        raise Refused(409, "model_not_loaded", f"{t.model} uses all cards and loads only on request: "
                                                               f'POST /manager/load {{"model": "{t.model}"}}')
                    try:
                        self.place(t.model, t.agent)
                        t.blocked = None
                    except Refused as e:
                        waits = e.kind in ("gpus_locked", "slots_busy") if t.agent else self.outside(e) and time.monotonic() - t.joined <= self.load_timeout
                        if not waits:
                            raise
                        t.blocked = str(e)
            first = self.waiting(t.model)[0] is t
            pick = self.pick(t, ready) if ready and first else None
            no_room = ready and first and not pick and all(r.state == "ready" for r in mine)
            if mine and not t.agent and not self.whole(t.model) and (no_room or self.chats(t.model) > spec.get("streams", 4) * len(mine)):
                self.start_spare(t.model, mine[0].options)
            if pick:
                t.replica, t.began = pick, time.monotonic()
                pick.inflight += 1
                pick.tokens += t.tokens
                if t.agent:
                    pick.agents += 1
                    pick.agent_tokens += t.tokens
                else:
                    pick.last_chat = time.monotonic()
                self.turns[t.model, t.agent] = max(self.turns.get((t.model, t.agent), 0), t.turn[1])
                self.lock.notify_all()  # The next one is first in the queue now.
                return True
            if not ready and t.model not in self.claims.values() and time.monotonic() - t.joined > self.load_timeout:
                raise Refused(504, "timeout", f"{t.model} did not load in time")
            self.lock.wait(wait)
            return False

    def outside(self, e):
        """Another program or a hold has the cards. It gives them back at some time, so a chat can wait. Other causes are errors at once."""
        return e.kind == "gpus_locked" or (e.kind == "slots_busy" and any(
            self.holds.on_slot(s) or self.claims.get(s, "").startswith("hold ") or s in self.foreign() or self.tested(s) for s in ALL))

    @staticmethod
    def try_again(why, after=60):
        return Refused(503, "try_again", f"{why.strip()} Please try again.", retry_after=after)

    def takes(self, r, t):
        """A draining replica still serves the chats that came before the drain, but no new agent request."""
        if t.agent and r.give_up:
            return False
        return r.draining is None or (not t.agent and t.joined <= r.draining)

    def pick(self, t, ready):
        ready = [r for r in ready if r.healthy] or ready
        ready = [r for r in ready if r.draining is None] or ready
        fits = [r for r in ready if self.fits(r, t.tokens, t.agent)]
        if not fits:
            return None
        if t.session:
            home = self.sessions.home(t.session, t.model)
        else:
            home = self.homes.get((t.model, t.user))
        full = float("inf") if t.session else self.specs[t.model].get("streams", 4)
        r = next((r for r in fits if r.key == home and r.inflight < full), None) or min(fits, key=lambda r: (
            r.inflight, r.key != home, hashlib.sha256(f"{t.user}/{r.key}".encode()).digest()))
        if t.session:
            self.sessions.used(t.session, t.model, r.key)
        elif t.user:
            if home not in [x.key for x in ready]:  # Many requests can share the first messages, so their home stays.
                self.homes[t.model, t.user] = r.key
            self.homes.move_to_end((t.model, t.user))
            if len(self.homes) > MAX_SESSIONS:
                self.homes.popitem(last=False)
        return r

    def kv_limit(self, r):
        """The KV tokens that run at full speed: the engine's own number, else the one of models.json, but never more than its pool."""
        limit = r.kv.get("full_speed_tokens") or self.specs[r.model].get("kv_limit_tokens")
        return min((n for n in (limit, r.kv.get("pool_tokens")) if n), default=float("inf"))

    def fits(self, r, tokens, agent=False):
        """Agents leave some streams and a part of the KV memory for chats."""
        most = self.specs[r.model].get("agent_streams") or max(1, int(self.agent_rules["stream_share"] * r.engine_slots))
        if agent and r.agents and (r.agents >= most or r.agent_tokens + tokens > self.agent_rules["kv_share"] * self.kv_limit(r)):
            return False
        return not r.inflight or (r.inflight < r.engine_slots and r.tokens + tokens <= self.kv_limit(r))

    def start_spare(self, model, options):
        group = self.pick_free(model, 1, spare=True)
        if group:
            try:
                self.start(model, group, options)
            except Refused as e:  # The model still has the replicas that it had.
                self.log(f"no extra replica: {e}")

    def leave_replica(self, t):
        with self.lock:
            r, t.replica = t.replica, None
            r.inflight -= 1
            r.tokens -= t.tokens
            r.last_used = time.monotonic()
            if t.agent:
                r.agents -= 1
                r.agent_tokens -= t.tokens
            else:
                r.last_chat = r.last_used
            self.lock.notify_all()

    def leave(self, t):
        with self.lock:
            if t.replica:
                self.leave_replica(t)
            self.tickets.remove(t)
            self.lock.notify_all()

    def demand(self, model):
        return sum(t.model == model for t in self.tickets)

    def chats(self, model):
        return sum(t.model == model and not t.agent for t in self.tickets)

    def waiting(self, model):
        return sorted((t for t in self.tickets if t.model == model and t.replica is None), key=lambda t: t.turn)

    def wait_status(self, t):
        """What a waiting request waits for."""
        with self.lock:
            line = self.waiting(t.model)
            if any(r.model == t.model and r.state == "ready" for r in self.replicas):
                return {"state": "queued", "model": t.model, "place": line.index(t) + 1, "of": len(line)}
            p = self.progress(t.model) or {"stage": "waiting", "percent": 0, "left_s": None, "detail": t.blocked}
            return {"state": "loading", "model": t.model, **{k: p[k] for k in ("stage", "percent", "left_s", "detail")}}

    def check_available(self, model):
        if "unavailable" in self.specs[model]:
            raise Refused(503, "model_not_available", f"{model} is not available yet: {self.specs[model]['unavailable']}")

    # ---- the GPU lock: a benchmark holds it alone, and the manager shares it while a model is loaded

    def take_gpu_lock(self):
        if self.gpu_lock is not None or not self.gpu_lock_path:
            return
        fd = os.open(self.gpu_lock_path, os.O_RDONLY | os.O_CREAT, 0o664)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise Refused(503, "gpus_locked", f"a benchmark or a test holds {self.gpu_lock_path}. No model can load now.")
        self.gpu_lock = fd

    def drop_gpu_lock(self):
        if self.gpu_lock is not None and not self.replicas:  # A hold has its own descriptor of this lock.
            os.close(self.gpu_lock)
            self.gpu_lock = None

    def take_slot_locks(self, slots):
        """A model holds the locks of its slots alone, from its start until its server is gone."""
        locks = {}
        for path in [p for s in slots for p in self.slot_locks[s]]:
            if path in self.kept:
                locks[path] = self.kept.pop(path)
                continue
            locks[path] = os.open(path, os.O_RDONLY | os.O_CREAT, 0o664)
            try:
                fcntl.flock(locks[path], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.free_locks(locks)
                raise Refused(503, "slots_busy", f"another program holds {path}")
        return locks

    @staticmethod
    def free_locks(locks):
        while locks:
            os.close(locks.popitem()[1])

    @staticmethod
    def lock_holder(path, kinds=("READ", "WRITE")):
        """The PID of another process that holds this lock file, or None. This reads /proc/locks, so it does not take the lock."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        inode = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        with open("/proc/locks") as f:
            for line in f:
                _, kind, _, mode, pid, where, *_ = [*line.split(), *[""] * 7]
                if (kind, where) == ("FLOCK", inode) and mode in kinds and int(pid) != os.getpid():
                    return int(pid)
        return None

    def tested(self, slot):
        """Why a test keeps this slot, or None."""
        for path in self.slot_locks[slot]:
            if path not in self.holds.locks and (pid := self.lock_holder(path)):
                return f"a test holds {os.path.basename(path)}: PID {self.holder(pid)}"
        return None

    # ---- slots

    def live(self, model):
        return [r for r in self.replicas if r.model == model and r.state != "stopping" and r.draining is None]

    def on_slot(self, slot):
        return next((r for r in self.replicas if slot in r.slots), None)

    def scan_cards(self):
        """Who has each card open, and who holds its memory, from /proc.
        Return {card: GiB} and the slots of processes that this manager did not start: {slot: [pid]}.
        The driver wakes a card to answer a read of fdinfo. So an old value stays while the card does not work."""
        at, vram, foreign = self.card_cache
        now = time.monotonic()
        if now - at < 2:
            return vram, foreign
        own = {r.proc.pid: r for r in self.replicas if r.proc}
        card_of = {node: i for i, (node, _) in enumerate(self.nodes)}
        clients, seen, users, wall = {}, {}, {}, int(time.time() * 1000)  # One client can have several open files, and each one shows the same memory.
        ages = {}
        for link in glob.glob("/proc/[0-9]*/fd/*") if card_of else ():
            try:
                card = card_of.get(os.readlink(link))
                if card is None:
                    continue
                pid = int(link.split("/")[2])
                r, limit = own.get(os.getsid(pid)), SHARED_VRAM_KIB if card // 2 in self.shared else FOREIGN_VRAM_KIB
                if not r:
                    users.setdefault(card, set()).add(pid)
                read_at, client, kib, _ = seen[link] = self.card_files.get(link, (0.0, None, 0, 0))
                worked = (self.busy_at.get(card) or 0) >= read_at
                if r:
                    keep = self.is_quiet(r) and read_at > r.last_used
                else:  # A small program can grow, so look at it more often.
                    keep = read_at and (now - read_at < (10 if kib > limit else 0) or (not worked and (kib > limit or now - read_at < 60)))
                if not keep:
                    with open(link.replace("/fd/", "/fdinfo/")) as f:
                        info = dict(line.split(":", 1) for line in f if ":" in line)
                    client, kib = info.get("drm-client-id", link).strip(), int(info.get("drm-resident-vram0", "0").split()[0])
                    seen[link] = (time.monotonic(), client, kib, wall)
                clients[card, client] = (kib, pid, not r and kib > limit)
                ages[card] = min(ages.get(card, wall), seen[link][3])
            except (OSError, ValueError, IndexError):
                continue
        self.card_files, self.card_users = seen, users
        self.vram_at = {c: ages.get(c, wall) for c in card_of.values()}
        vram, there = dict.fromkeys(card_of.values(), 0.0), {}
        for (card, _), (kib, pid, other) in clients.items():
            vram[card] += kib / (1 << 20)
            if other:
                there.setdefault(card, set()).add(pid)
        foreign = {}
        for card, pids in there.items():
            foreign.setdefault(card // 2, set()).update(pids)
        self.foreign_cards = there
        foreign = {s: sorted(p) for s, p in foreign.items()}
        self.card_cache = (time.monotonic(), vram, foreign)
        return vram, foreign

    @staticmethod
    def program(pid):
        try:
            return pathlib.Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            return "?"

    @staticmethod
    def is_quiet(r):
        return r.state == "ready" and not r.inflight

    def foreign(self):
        return self.scan_cards()[1]

    def vram(self):
        return self.scan_cards()[0]

    def count_irqs(self):
        """Which cards work, from their interrupt counts. This does not touch a card."""
        with contextlib.suppress(OSError):
            counts = {}
            for line in pathlib.Path("/proc/interrupts").read_text().splitlines():
                for c, address in enumerate(self.pci):
                    if address and address in line:
                        counts[c] = counts.get(c, 0) + sum(int(x) for x in line.split()[1:] if x.isdigit())
            for c, n in counts.items():
                if n - self.irqs.get(c, n) > 10:  # A read of this service can also wake a card and cause some.
                    self.busy_at[c] = time.monotonic()
                self.busy_at.setdefault(c, None)
            self.irqs = counts

    def works(self, card):
        """True, False, or None if nobody can say it: a request runs there, or another program made the card work in the last seconds."""
        r = self.on_slot(card // 2)
        if r:
            return bool(r.inflight)
        if card not in self.busy_at:
            return None
        return self.busy_at[card] is not None and time.monotonic() - self.busy_at[card] < 5

    def read_sensors(self):
        """The watts and temperatures of the cards that work, and one time after that. A read can keep a quiet card awake."""
        self.count_irqs()
        for card in range(len(self.nodes)):
            r = self.on_slot(card // 2)
            if not r and card not in self.foreign_cards:  # Nobody has something on it. The idle power service wakes it each minute, and a read then could keep it awake.
                self.energy.pop(card, None)
                continue
            busy = bool(self.works(card))
            before, was, worked = self.energy.get(card, (0.0, 0.0, False))
            if (r and r.state == "stopping") or not (busy or worked):
                continue
            with contextlib.suppress(OSError, IndexError, ValueError):
                now, joules, wall = time.monotonic(), self.read_energy(card), int(time.time() * 1000)
                if worked and joules > was:  # Not over a quiet time, and not when the counter started again at 0.
                    self.watts[card] = (round((joules - was) / (now - before), 1), wall)
                self.energy[card] = (now, joules, busy)
                self.temps[card] = (*self.read_temps(card), wall)

    def sensor_folder(self, card):
        return glob.glob(f"/sys/class/drm/{os.path.basename(self.nodes[card][0])}/device/hwmon/hwmon*")[0]

    def read_energy(self, card):
        return int(pathlib.Path(self.sensor_folder(card), "energy1_input").read_text()) / 1e6

    def read_temps(self, card):
        out = {}
        for label in pathlib.Path(self.sensor_folder(card)).glob("temp*_label"):
            if (name := label.read_text().strip()) in ("pkg", "vram"):
                out[name] = int(label.with_name(label.name.replace("_label", "_input")).read_text()) // 1000
        return out.get("pkg"), out.get("vram")

    def asleep(self, card):
        """True, False, or None if nobody can say it. These two files do not wake a card.
        The idle power service keeps a card "active" for the kernel, because this card uses less so. Its own file then has the state."""
        r = self.on_slot(card // 2)
        if (r and not self.is_quiet(r)) or self.works(card):
            return False
        files = [f"/sys/class/drm/{os.path.basename(self.nodes[card][0])}/device/power/runtime_status"] if card < len(self.nodes) else []
        if self.config.get("low_power_state"):
            files.append(self.config["low_power_state"].format(card))
        for path in files:
            with contextlib.suppress(OSError):
                if pathlib.Path(path).read_text().strip().endswith(("suspended", "low power")):
                    return True
        return None

    def limit_file(self, card):
        return glob.glob(f"/sys/class/drm/{os.path.basename(self.nodes[card][0])}/device/hwmon/hwmon*/power1_cap")[0]

    @staticmethod
    def write_limit(path, microwatts):
        """Only root can write the file, so this needs sudo without a password."""
        subprocess.run(["sudo", "-n", "tee", path], input=str(microwatts), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=5, check=True)

    def check_power_limit(self, slots):
        """Another program can leave a card at a different power limit. Called under the lock of the slot, before a load. A failure is a warning only."""
        want = self.config.get("card_watt_limit")
        for card in [2 * s + i for s in slots for i in (0, 1)] if want and self.nodes else []:
            self.limit_warnings.pop(card, None)
            is_now = "unknown"
            try:
                path = self.limit_file(card)
                is_now = f"{int(pathlib.Path(path).read_text()) / 1e6:g} W"
                if is_now == f"{want:g} W":
                    continue
                self.write_limit(path, int(want * 1e6))
                self.log(f"card {card}: the power limit was {is_now}, set to {want:g} W")
            except (OSError, IndexError, ValueError, subprocess.SubprocessError) as e:
                self.limit_warnings[card] = f"the power limit is {is_now}, not {want:g} W, and the service could not set it"
                self.log(f"card {card}: {self.limit_warnings[card]}: {type(e).__name__}")

    @staticmethod
    def holder(pid):
        """A foreign process for a message: PID, command name and working folder. Never its arguments or environment."""
        about = []
        for read in (lambda: pathlib.Path(f"/proc/{pid}/comm").read_text().strip(), lambda: os.readlink(f"/proc/{pid}/cwd")):
            try:
                about.append(read())
            except OSError:
                pass  # The process ended, or it belongs to another user.
        return f"{pid} ({', '.join(about)})" if about else str(pid)

    def closed(self, slot):
        return slot in self.reserved or slot in self.claims or bool(self.holds.on_slot(slot)) or slot in self.foreign() or self.tested(slot) is not None

    def pick_free(self, model, n, spare=False):
        """A group of n slots that are free or already the model's own. None if there is no such group.
        spare: for an agent, or for one more copy. It does not take cards that a request for a hold gets next."""
        def ours(s):
            r = self.on_slot(s)
            return r is not None and r.model == model and r.state != "stopping"

        def free(s):
            return self.on_slot(s) is None and not self.closed(s) and not (spare and self.held_next(s))

        fits = [g for g in GROUPS[n] if all(free(s) or (n > 1 and ours(s)) for s in g)]
        # The most own slots first, then slots that no other program uses, then the model's own socket, then the emptier socket.
        return min(fits, default=None, key=lambda g: (
            -sum(ours(s) for s in g),
            len(self.shared & set(g)),
            not any(ours(s) for s in ALL if SOCKETS[s] == SOCKETS[g[0]]),
            -sum(free(s) for s in ALL if SOCKETS[s] == SOCKETS[g[0]]), g))

    def held_next(self, slot):
        return bool({2 * slot, 2 * slot + 1} & self.holds.promised)

    def can_stop(self, group):
        """True if no request is on these replicas, and each model in use keeps a ready replica."""
        for r in group:
            if r.state != "ready" or r.inflight or r.draining is not None:
                return False
            if self.demand(r.model) and not any(o.state == "ready" and o not in group for o in self.live(r.model)):
                return False
        return True

    def can_evict(self, group):
        """For a load by a chat request and for a reservation. A model with a waiting request stays. A model on all slots stays until
        it is idle for the idle time, or until an unload call."""
        return self.can_stop(group) and not any(self.whole(r.model) or self.waiting(r.model) for r in group)

    def whole(self, model):
        return self.specs[model]["slots"] == 4

    def idle_since(self, r):
        """Sort key for eviction: models with no request first, the longest idle first, then spare replicas."""
        if self.demand(r.model):
            return 1, r.last_used
        return 0, max(o.last_used for o in self.replicas if o.model == r.model)

    def agents_only(self, r):
        """True if a chat can have the cards of this replica: no person runs or waits for something on it."""
        return r.state == "ready" and r.draining is None and not self.whole(r.model) and r.inflight == r.agents and not any(
            t.model == r.model and not t.agent and t.replica is None for t in self.tickets)

    def used_by_chat(self, r):
        return r.last_chat is not None and time.monotonic() - r.last_chat < 60 * self.agent_rules["chat_minutes"]

    def place(self, model, agent=False):
        """Start a small model for a request on a free slot, or in place of an idle model. The caller waits and calls again.
        A chat can also take the slot of a model that only agents use. An agent never takes the slot of a model that a person used a short time ago."""
        group = self.pick_free(model, 1, spare=agent)
        if group:
            return self.start(model, group, self.default_options(model))
        choices = []
        for s in ALL:
            r = self.on_slot(s)
            if r is None or s in self.claims or s in self.reserved or (agent and self.held_next(s)):
                continue
            if r.state == "stopping":  # The slot becomes free soon.
                choices.append(((-1, 0), s, r))
            elif self.can_evict([r]):
                if not (agent and self.used_by_chat(r)):
                    choices.append((self.idle_since(r), s, r))
            elif not agent and self.agents_only(r):
                choices.append(((2, r.inflight), s, r))
        big = next((r.model for r in self.replicas if self.whole(r.model)), None)
        if big and not self.claims:
            raise Refused(503, "slots_busy", f"{big} uses all slots, so {model} cannot load. {big} unloads after "
                                             f"{self.idle_s / 60:g} minutes without a request, or on POST /manager/unload.")
        if not choices:
            raise Refused(503, "slots_busy", f"no slot is free for {model}, and no loaded model is idle. {self.describe()}")
        *_, slot, old = min(choices, key=lambda c: c[:2])
        self.take_gpu_lock()
        self.claims[slot] = model  # So the lock of the slot stays here between the two models, and api_waits.sh sees that no more cards are necessary.
        if old.inflight:
            old.draining = time.monotonic()  # vacate() gives the agents some time, and then it ends their requests.
        else:
            self.stop(old, self.exchange(model))
        work = model, self.default_options(model), (slot,), [old], time.monotonic(), False
        threading.Thread(target=self.load_quietly, args=work, daemon=True).start()

    def exchange(self, model):
        """Why a model makes room, for the log."""
        return f"exchange for {model}, slots: " + ", ".join(f"{s['slot']} {s['state']}" for s in self.slot_status())

    def describe(self):
        parts = []
        for s in self.slot_status():
            who = s["model"] or s["note"] or ""
            parts.append(f"slot {s['slot']}: {s['state']}" + (f" ({who})" if who else "") + (f", {s['claimed_by']} is about to load" if s["claimed_by"] else ""))
        return "; ".join(parts)

    # ---- load, unload, reserve, release

    def default_options(self, model):
        return {"context": self.specs[model]["context"], "drafter": self.specs[model].get("drafter", "drafter_off" in self.specs[model])}

    def plan(self, model, options, slot, n, agent=False):
        """The group of n slots that costs the least: (slots, replicas that must unload first). No group: Refused."""
        live = self.live(model)
        same = [r for r in live if r.options == options]
        other = [r for r in live if r.options != options]  # All copies of a variant have the same options.
        held = {s for r in same for s in r.slots}
        choices = []
        for g in GROUPS[n]:
            if slot is not None and slot not in g:
                continue
            if held.issuperset(g):
                return g, other
            if agent and any(self.held_next(s) for s in g):
                continue
            if any(self.closed(s) and self.on_slot(s) not in same for s in g):
                continue
            victims = list(dict.fromkeys([r for s in g if (r := self.on_slot(s)) and r not in same] + other))
            choices.append((sum(r.inflight + 1 for r in victims), -len(held & set(g)), len(self.shared & set(g)), max((r.last_used for r in victims), default=0),
                            not any(SOCKETS[s] == SOCKETS[g[0]] for s in held), -sum(self.on_slot(s) is None and not self.closed(s)
                                                                                    for s in ALL if SOCKETS[s] == SOCKETS[g[0]]), g, victims))
        if not choices:
            raise Refused(503, "slots_busy", f"no cards can become free for {model}. {self.describe()}")
        return min(choices, key=lambda c: c[:-1])[-2:]

    def load(self, model, options=(), slot=None, n=None, confirm=False, dry_run=False, wait=True, wait_for_cards=False, agent=False):
        spec, options = self.specs[model], {**self.default_options(model), **dict(options)}
        n = spec["slots"] if n is None else n
        if type(n) is not int or n not in GROUPS or n < spec["slots"]:
            raise Refused(400, "invalid_request_error", f"slots for {model} must be " + ("4" if spec["slots"] == 4 else "1, 2 or 4"))
        low, high = min(MIN_CONTEXT, spec["context_max"]), spec["context_max"]
        if type(options["context"]) is not int or not low <= options["context"] <= high:
            raise Refused(400, "invalid_request_error", f"context for {model} must be {low} to {high}")
        if type(options["drafter"]) is not bool or (options["drafter"] != self.default_options(model)["drafter"] and "drafter_off" not in spec):
            raise Refused(400, "invalid_request_error", f"drafter must be true or false, and {model} must have that choice")
        self.check_available(model)
        with self.lock:
            args = model, options, slot, n, confirm, agent
            if wait_for_cards and not dry_run:
                if w := self.wanted.get(model):  # The second press joins the first. Its options are the newest.
                    w.args, w.agent = (*args[:5], agent and w.agent), agent and w.agent
                    return {"result": "waiting", "id": model, "slots": [], "must_unload": []}
                try:
                    answer, *work = self.begin_load(*args)
                except Refused as e:
                    if not self.outside(e):
                        raise
                    w = self.wanted[model] = WaitingLoad()
                    w.args, w.detail, w.agent = args, str(e), agent
                    self.log(f"load of {model} waits for cards")
                    threading.Thread(target=self.load_when_free, args=(model, w), daemon=True).start()
                    return {"result": "waiting", "id": model, "slots": [], "must_unload": []}
            else:
                answer, *work = self.begin_load(*args, dry_run)
        if dry_run:
            return {"result": "dry_run", **answer}
        if wait:
            self.finish_load(model, options, *work, not agent)
            return {"result": "ready", **answer}
        threading.Thread(target=self.load_quietly, args=(model, options, *work, not agent), daemon=True).start()
        return {"result": "loading", **answer}

    def keep_for_person(self, replicas):
        """An agent cannot unload what a person uses or used a short time ago."""
        if mine := [r.model for r in replicas if self.used_by_chat(r) or r.inflight > r.agents or any(not t.agent for t in self.waiting(r.model))]:
            raise self.try_again(f"A person uses {', '.join(dict.fromkeys(mine))}, so an agent cannot unload it now.")

    def begin_load(self, model, options, slot, n, confirm, agent=False, dry_run=False):
        """Choose the slots and claim them. Return the answer for the caller, and the slots, victims and start time for finish_load()."""
        with self.lock:
            if model in self.claims.values():
                raise Refused(503, "slots_busy", f"{model} already waits for its cards. {self.describe()}")
            group, victims = self.plan(model, options, slot, n, agent)
            if agent:
                self.keep_for_person(victims)
            must = self.must_unload([r for r in victims if r.state != "stopping"])
            answer = {"id": model, "slots": list(group), "must_unload": must}
            if dry_run:
                return answer, group, victims, None
            if must and not confirm:
                raise Refused(409, "confirm_needed", f"{model} needs cards that are in use. Send confirm: true to unload "
                              f"{', '.join(m['id'] for m in must)} after their running requests.", slots=list(group), must_unload=must)
            began = time.monotonic()
            held = {s for r in self.live(model) if r.options == options for s in r.slots}
            if victims or not held.issuperset(group):
                self.take_gpu_lock()
                self.claims.update(dict.fromkeys(group, model))
                if not victims:  # Nothing to wait for, so an error comes back at once.
                    self.take_cards(model, options, group, victims, began)
            return answer, group, victims, began

    def load_when_free(self, model, w):
        """Try the load about each second, until it starts, somebody cancels it, or it waited too long."""
        with self.lock:
            while self.wanted.get(model) is w and not self.closing:
                options = w.args[1]
                try:
                    _, *work = self.begin_load(*w.args)
                    del self.wanted[model]
                    break
                except Refused as e:
                    # A model that a chat loaded there in the meantime also ends at some time. So this is no error for a load that waits.
                    waits = e.kind in ("confirm_needed", "try_again") or self.outside(e)
                    limit = 60 * self.agent_rules["wait_minutes"] if w.agent else self.load_timeout
                    if any(self.holds.on_slot(s) for s in ALL):  # The holders have until the end of their hold.
                        limit = max(limit, 60 * self.holds.rules["minutes"] + 60)
                    if not waits or time.monotonic() - w.joined > limit:
                        del self.wanted[model]
                        self.log(f"load of {model}: {e}")
                        self.failed(model, str(e))
                        return
                    w.detail = str(e)
                    self.lock.wait(1)
            else:
                return
        self.load_quietly(model, options, *work, not w.agent)

    def cancel(self, models):
        """Cancel the loads of these models that still wait for cards. A load that started goes on."""
        with self.lock:
            gone = [m for m in models if self.wanted.pop(m, None)]
            self.lock.notify_all()
        return {"result": "cancelled" if gone else "not_waiting", "ids": gone}

    def must_unload(self, replicas):
        return [{"id": m, "slots": sorted(s for r in replicas if r.model == m for s in r.slots),
                 "running": sum(r.inflight for r in replicas if r.model == m), "waiting": len(self.waiting(m))}
                for m in dict.fromkeys(r.model for r in replicas)]

    def take_cards(self, model, options, group, victims, began):
        """Unload what is on the cards, and start the model. The caller holds the lock."""
        try:
            self.vacate(victims, began, self.exchange(model))
            self.start(model, group, options)
        finally:
            for s in group:
                self.claims.pop(s, None)
                self.free_locks({p: self.kept.pop(p) for p in self.slot_locks[s] if p in self.kept})
            self.drop_gpu_lock()
            self.lock.notify_all()

    def finish_load(self, model, options, group, victims, began, person=True):
        with self.lock:
            if model in self.claims.values():
                self.take_cards(model, options, group, victims, began)
            loading = time.monotonic()
            while True:
                there = [r for r in self.live(model) if set(r.slots) & set(group)]
                if not {s for r in there for s in r.slots}.issuperset(group):
                    self.check_failure(model, began)
                    raise Refused(409, "model_not_loaded", f"{model} was unloaded while it loaded")
                if person:
                    for r in there:
                        r.last_chat = time.monotonic()  # Now, so that no hold takes the model in the moment when it is ready.
                if all(r.state == "ready" for r in there):
                    break
                self.wait(loading, self.load_timeout, f"{model} did not load in time")
            for r in there:
                r.last_used = time.monotonic()

    def load_quietly(self, model, options, group, victims, began, person=True):
        try:
            self.finish_load(model, options, group, victims, began, person)
        except Refused as e:
            self.log(f"load of {model}: {e}")
            with self.lock:
                self.failed(model, str(e))

    def failed(self, model, message):
        self.failures[model] = (time.monotonic(), message, int(time.time() * 1000))

    def vacate(self, replicas, began, why="unload call"):
        """Take no new requests on these replicas, let the present ones end, and stop them. Agents get only end_s seconds. The caller holds the lock."""
        for r in replicas:
            r.draining = time.monotonic()
        try:
            while left := [r for r in replicas if r in self.replicas]:
                for r in left:
                    if r.agents and time.monotonic() - r.draining > self.agent_rules["end_s"]:
                        self.cut_agents(r)
                    if r.state != "stopping" and not r.inflight and not self.awaited(r):
                        self.stop(r, why)
                self.wait(began, DRAIN_TIMEOUT, "the running requests did not end in time")
        finally:
            for r in replicas:
                if r.state != "stopping":
                    r.draining = None

    def cut_agents(self, r):
        for t in self.tickets:
            if t.replica is r and t.agent and not t.cut:
                t.cut = True
                with contextlib.suppress(OSError, AttributeError):  # Its thread then sees the end of the answer, and tells the client.
                    t.sock.shutdown(socket.SHUT_RDWR)

    def awaited(self, r):
        """A request from before the drain waits, and only this replica or another one that drains can serve it."""
        return not any(o.state == "ready" for o in self.live(r.model)) and any(self.takes(r, t) for t in self.waiting(r.model))

    def unload(self, models, slot=None, confirm=False, wait=True, agent=False):
        """Unload these models, or what is on this slot, or these models on this slot."""
        with self.lock:
            if models and slot is None:
                self.cancel(models)
            there = [r for r in self.replicas if (models is None or r.model in models) and (slot is None or slot in r.slots)]
            slots = sorted(s for r in there for s in r.slots)
            if not there:
                return {"result": "not_loaded", "slots": []}
            if agent:
                self.keep_for_person(there)
            if any(set(r.slots) & set(self.claims) for r in there):
                raise Refused(503, "slots_busy", f"another load already waits for these cards. {self.describe()}")
            busy = [r for r in there if r.state != "stopping" and (r.inflight or self.waiting(r.model))]
            if busy and not confirm:
                raise Refused(409, "confirm_needed", f"{', '.join(dict.fromkeys(r.model for r in busy))} has requests. "
                              "Send confirm: true to unload after they end.", slots=slots, must_unload=self.must_unload(busy))
            if wait:
                self.vacate(there, time.monotonic())
                return {"result": "unloaded", "slots": slots}
            for r in there:
                r.draining = time.monotonic()
        threading.Thread(target=self.vacate_quietly, args=(there,), daemon=True).start()
        return {"result": "unloading", "slots": slots}

    def vacate_quietly(self, replicas):
        try:
            with self.lock:
                self.vacate(replicas, time.monotonic())
        except Refused as e:
            self.log(f"unload: {e}")

    def check_slots(self, slots):
        if not isinstance(slots, list) or not slots or any(type(s) is not int or s not in ALL for s in slots):
            raise Refused(400, "invalid_request_error", '"slots" must be a list of slot numbers 0 to 3')

    def reserve(self, slots, note):
        """Keep the slots free of models, for example for a training run. An idle model on them unloads."""
        self.check_slots(slots)
        with self.lock:
            there = [r for r in self.replicas if r.state != "stopping" and set(r.slots) & set(slots)]
            if set(slots) & set(self.claims) or any(self.holds.on_slot(s) for s in slots) or not self.can_evict(there):
                raise Refused(409, "slots_busy", f"slots {slots} are in use. {self.describe()}")
            self.reserved.update(dict.fromkeys(slots, str(note)))
            self.save_reserved()
            for r in there:
                self.stop(r, "reservation")
            self.wait_stopped(lambda r: set(r.slots) & set(slots))
            self.drop_gpu_lock()

    def release(self, slots):
        self.check_slots(slots)
        with self.lock:
            for s in slots:
                self.reserved.pop(s, None)
            self.save_reserved()
            self.lock.notify_all()

    def save_reserved(self):
        with open(self.reserved_file + ".tmp", "w") as f:
            json.dump(self.reserved, f)
        os.replace(self.reserved_file + ".tmp", self.reserved_file)

    # ---- waiting (the caller holds the lock)

    def wait(self, began, limit, message):
        if self.closing:
            raise Refused(503, "stopping", "the server is about to stop")
        if time.monotonic() - began > limit:
            raise Refused(504, "timeout", message)
        self.lock.wait(1)

    def wait_stopped(self, match):
        while any(r.state == "stopping" and match(r) for r in self.replicas):
            self.lock.wait(1)

    def check_failure(self, model, began):
        at, message, _ = self.failures.get(model, (0, "", 0))
        if at > began and not self.live(model):
            raise Refused(502, "load_failed", message)

    # ---- processes

    def command(self, r):
        spec = self.specs[r.model]
        server = spec.get("server", self.config["server"])
        cmd = [server] if isinstance(server, str) else list(server)
        cmd_server = cmd[0]  # Its folder holds its kernel library.
        off = {} if r.options["drafter"] else spec.get("drafter_off", {})
        kv = ["--kv", spec["kv_format"]] if spec["variant"] else []
        for key, name in (("max_streams", "--slots"), ("kv_pool_tokens", "--kv-pool-tokens")):
            if spec.get(key):
                kv += [name, str(spec[key])]
        cmd += ["--settings", "", "--host", "127.0.0.1", "--port", str(r.port), "--model", spec["path"],
                "--context", str(r.options["context"]), *kv, *spec["args"], *off.get("args", [])]
        if self.pin:
            sockets = sorted({SOCKETS[s] for s in r.slots})
            bind = ["--physcpubind=" + ",".join(CPUS[k] for k in sockets)]
            if len(sockets) == 1:
                bind.append(f"--membind={sockets[0]}")
            cmd = ["numactl", *bind, *cmd]
        cards = [2 * s + i for s in r.slots for i in (0, 1)]
        if self.nodes and r.slots != ALL:  # A start opens every card that it can see, also with a mask, and that can wake idle cards. So hide them.
            # Not --die-with-parent: it kills the server when the thread that started it ends.
            cmd = ["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/dev/dri",
                   *(a for c in cards for a in ("--dev-bind", self.nodes[c][0], self.nodes[c][0])), *cmd]
            cards = range(len(cards))  # The mask counts the cards that the server can see.
        libs = ":".join(filter(None, [os.path.dirname(cmd_server), os.environ.get("LD_LIBRARY_PATH")]))
        env = {**os.environ, "LD_LIBRARY_PATH": libs, **spec["env"], **off.get("env", {}), **(self.store_env if spec.get("kv_store") else {}), "XEN_SERVED_NAME": r.model,
               "ZE_AFFINITY_MASK": ",".join(map(str, cards))}
        return cmd, {k: v for k, v in env.items() if v is not None}  # null in models.json: this setting must not be there.

    def start(self, model, group, options):
        """Start one replica on each free slot of the group. A 4-slot model is one replica on all slots."""
        self.take_gpu_lock()
        try:
            self.launch(model, group, options)
        finally:
            self.drop_gpu_lock()

    def launch(self, model, group, options):
        self.failures.pop(model, None)
        whole = self.whole(model)
        with self.power_lock:
            pass  # No model starts on a card whose links change now. No new change can start, because self.lock is held.
        if not os.path.isdir(self.specs[model]["path"]):
            raise Refused(502, "load_failed", f"the model folder of {model} is missing: {self.specs[model]['path']}")
        for slots in [group] if whole else [(s,) for s in group if self.on_slot(s) is None]:
            r = Replica(model, slots, self.config.get("base_port", 8001) + slots[0], options, self.specs[model].get("max_streams", ENGINE_SLOTS))
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", r.port)) == 0:
                    raise Refused(502, "load_failed", f"port {r.port} is in use by another process")
            cmd, env = self.command(r)
            r.locks = self.take_slot_locks(slots)
            self.check_power_limit(slots)
            self.keep_engine_log(r.key)
            with open(f"{self.logs}/replica_{r.key}.log", "w") as log:
                try:
                    r.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as e:
                    self.free_locks(r.locks)
                    raise Refused(502, "load_failed", f"{model} did not start: {e}")
            pid = r.proc.pid
            for _ in range(100 if cmd[0] == "bwrap" else 0):  # stop_dp4.sh must stop the server, not only bwrap.
                if (pid := self.server_pid(r)) != r.proc.pid or r.proc.poll() is not None:
                    break
                time.sleep(0.01)
            with open(self.pid_file(r), "w") as f:
                f.write(f"{pid} {self.start_time(pid)}\n")
            self.replicas.append(r)
            loading = [o for o in self.replicas if o.state == "loading"]
            for o in loading:
                o.together = max(o.together, len(loading))
            self.log(f"loading {model} on slots {list(slots)} (PID {r.proc.pid}, port {r.port})")
            threading.Thread(target=self.await_ready, args=(r,), daemon=True).start()

    def keep_engine_log(self, key, mark=""):
        """Give the last log of this slot a name with its time, so that the next load does not overwrite it. The old ones go. Return the new path.
        The engine quotes the end of an answer in its TOOL_PARSE lines, so that part does not stay."""
        log, new = pathlib.Path(self.logs, f"replica_{key}.log"), None
        with contextlib.suppress(OSError):
            when = time.strftime("%Y%m%dT%H%M%S", time.gmtime(ended := log.stat().st_mtime)) + f".{int(ended * 1000) % 1000:03d}"
            new = log.with_name(f"replica_{key}.{when}{mark}.log")
            if " tail=" in (text := log.read_text(errors="replace")):
                new.write_text(re.sub(r" tail=.*", " tail=(removed)", text))
                log.unlink()
            else:
                log.replace(new)
        with contextlib.suppress(OSError):
            for old in sorted(log.parent.glob(f"replica_{key}.2*.log"))[:1 - ENGINE_LOGS]:
                old.unlink()
        return new

    def await_ready(self, r):
        began = time.monotonic()
        while r.state == "loading":
            if self.healthy(r.port) and r.proc.poll() is None:
                self.poll(r)
                with contextlib.suppress(OSError, http.client.HTTPException):
                    r.keeps_sessions = self.ask(r, "sessions")[0] == 200
                self.delete_pending(r)
                with self.lock:
                    if r.state == "loading":
                        r.state, r.last_used = "ready", time.monotonic()
                        self.load_times[r.model] = round((time.monotonic() - began) / TOGETHER[r.together], 1)  # as if it loaded alone
                        with open(self.load_times_file, "w") as f:
                            json.dump(self.load_times, f)
                        self.log(f"ready {r.model} on slots {list(r.slots)} after {time.monotonic() - began:.0f} s")
                        self.lock.notify_all()
                return
            if r.proc.poll() is not None or time.monotonic() - began > self.load_timeout:
                with self.lock:
                    why = "exited" if r.proc.poll() is not None else "did not become ready"
                    log = pathlib.Path(self.logs, f"replica_{r.key}.log")
                    said = [line for line in log.read_text(errors="replace").splitlines() if line.strip()][-1:]
                    log = self.keep_engine_log(r.key, ".failed") or log
                    self.failed(r.model, f"{r.model} {why} while it loaded. It said: {''.join(said)[:300] or 'nothing'}. Log: {log}")
                    self.stop(r, "failed load")
                return
            time.sleep(0.2 if not self.pin else 1)

    @staticmethod
    def healthy(port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=CONNECT_TIMEOUT)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def stop(self, r, why):
        """Take the replica out of its pool now, and stop its process in a thread."""
        if r.state == "stopping":
            return
        r.state = "stopping"
        self.lock.notify_all()
        self.log(f"stopping {r.model} on slots {list(r.slots)}: {why}")
        threading.Thread(target=self.finish_stop, args=(r,), daemon=True).start()

    @staticmethod
    def server_pid(r):
        """The server itself. In the sandbox it is the child of r.proc (bwrap), which exits after it with its code."""
        with contextlib.suppress(OSError, IndexError):
            if r.proc.args[0] == "bwrap":
                with open(f"/proc/{r.proc.pid}/task/{r.proc.pid}/children") as f:
                    return int(f.read().split()[0])
        return r.proc.pid

    def finish_stop(self, r):
        for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
            with contextlib.suppress(ProcessLookupError):
                if sig == signal.SIGTERM:
                    os.kill(self.server_pid(r), sig)
                else:
                    os.killpg(r.proc.pid, sig)
            with contextlib.suppress(subprocess.TimeoutExpired):
                r.proc.wait(wait)
                break
        if r.proc.poll() is None:
            self.log(f"PID {r.proc.pid} did not exit. Slots {list(r.slots)} stay closed.")
            return
        with self.lock:
            self.replicas.remove(r)
            for path in [p for s in r.slots if s in self.claims for p in self.slot_locks[s] if p in r.locks]:
                self.kept[path] = r.locks.pop(path)  # The next model gets it, so no test can take the cards between the two.
            self.free_locks(r.locks)
            with contextlib.suppress(FileNotFoundError):
                os.remove(self.pid_file(r))
            self.log(f"stopped {r.model} on slots {list(r.slots)}")
            if not self.claims:
                self.drop_gpu_lock()
            self.lock.notify_all()
        self.power_queue.put(r.slots)

    def keep_idle_power(self):
        """Low idle power for unused cards: at the start, after each unload, and every few minutes for cards that were in use before."""
        due = 0.0
        while not self.closing:
            try:
                slots = self.power_queue.get(timeout=max(0, due - time.monotonic()))
            except queue.Empty:
                slots, due = ALL, time.monotonic() + self.power_every
            for s in slots:
                self.lower_power(s)

    def lower_power(self, slot):
        """The script skips a card that has the setting, or that a process has open. It finds that in /proc and does not open the card."""
        with self.lock:
            if self.closing or slot in self.power_failed or self.on_slot(slot) or self.holds.on_slot(slot) or self.tested(slot):
                return
            self.power_lock.acquire()
        try:
            with open(self.gpu_lock_path or os.devnull) as f:
                if self.gpu_lock_path:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                p = subprocess.run([self.power_script, "on", f"{2 * slot},{2 * slot + 1}"], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except BlockingIOError:
            return  # A benchmark holds the cards.
        except OSError as e:
            return self.log(f"idle power, slot {slot}: {e}")
        finally:
            self.power_lock.release()
        if p.returncode not in (0, 3):
            self.power_failed.add(slot)
            self.log(f"idle power, slot {slot}: no more tries before a restart, exit {p.returncode}: {p.stdout.strip()}")
        for line in p.stdout.splitlines():
            if line.endswith(": on"):
                self.log("idle power, " + line)

    def watch(self):
        while True:
            time.sleep(min(2, self.idle_s / 4))
            for r in list(self.replicas):
                if r.state == "ready":
                    self.poll(r)
            with self.lock:
                self.read_sensors()
                self.sessions.save()
                now = time.monotonic()
                for r in list(self.replicas):
                    if r.state != "ready":
                        continue
                    if r.proc.poll() is not None:
                        self.log(f"{r.model} on slots {list(r.slots)} exited with code {r.proc.returncode}")
                        self.stop(r, "it exited")
                    elif now - r.last_used > self.idle_s and self.can_stop([r]):
                        self.stop(r, f"no request for {self.idle_s / 60:g} minutes")

    @staticmethod
    def ask(r, path, method="GET"):
        """One call to an engine: (status, JSON or {}). Status 0: it is too busy to answer in time."""
        conn = http.client.HTTPConnection("127.0.0.1", r.port, timeout=CONNECT_TIMEOUT)
        try:
            conn.request(method, "/xenithium/v1/" + path)
            resp = conn.getresponse()
            data = json.loads(resp.read() or b"{}")
            return resp.status, data if isinstance(data, dict) else {}
        except TimeoutError:
            return 0, {}
        except ValueError:
            return resp.status, {}
        finally:
            conn.close()

    def poll(self, r):
        """The engine's KV pool and speeds. It answers from its counters, so this does not touch the cards."""
        try:
            status, now = self.ask(r, "status")
            got, stats = self.ask(r, "stats")
        except (OSError, http.client.HTTPException):
            r.healthy = False
            return
        r.healthy = True
        if status == 200:
            r.kv, r.engine_slots = now.get("kv") or {}, now.get("slots") or r.engine_slots
        if got == 200:
            count = {k: stats["counters"][c] for k, c in (("answer", "generation_tokens_total"), ("prompt", "prompt_tokens_computed_total"))}
            t = stats["t_ms"]
            if r.counters and t > r.counters[0]:
                r.rates = {k: round(1000 * (v - r.counters[1][k]) / (t - r.counters[0]), 1) for k, v in count.items()}
            r.counters = (t, count)

    # ---- sessions

    def session_list(self, only=None):
        with self.lock:
            ready = [r for r in self.replicas if r.state == "ready"]
        said = {}  # {model: {session id: the engine's row}}. An engine without this call is not in it.
        for r in ready:
            with contextlib.suppress(OSError, http.client.HTTPException):
                status, data = self.ask(r, "sessions")
                if status == 200:
                    said.setdefault(r.model, {}).update({row["id"]: row for row in data.get("sessions", [])})
        with self.lock:
            rows = {}
            for sid, row in self.sessions.rows.items():
                rows[sid] = {"id": sid, "model": row["model"], "slot": row["slot"], "cache": "unknown", "tokens": row["tokens"],
                             "last_cached_tokens": row["last_cached_tokens"], "turns": row["turns"], "last_used_at_ms": row["last_used_at_ms"],
                             "expires_at_ms": self.sessions.expires(row), "engine": {}}
                if row["model"] in said:
                    row["stored"] = sid in said[row["model"]]  # So that it is also known after the unload.
                    rows[sid]["cache"] = "ready" if row["stored"] else "none"
                elif "stored" in row and not self.live(row["model"]):
                    rows[sid]["cache"] = "stored" if row["stored"] else "none"
            for model, listed in said.items():
                for sid, row in listed.items():
                    mine = rows.setdefault(sid, {"id": sid, "model": model, "slot": None, "cache": "ready", "tokens": None, "last_cached_tokens": None,
                                                 "turns": None, "last_used_at_ms": row.get("last_used_at_ms"), "expires_at_ms": None, "engine": {}})
                    if mine["model"] == model:
                        mine.update(engine=row, tokens=row.get("tokens", mine["tokens"]), expires_at_ms=row.get("expires_at_ms", mine["expires_at_ms"]))
        out = sorted(rows.values(), key=lambda r: -(r["last_used_at_ms"] or 0))
        if only is not None:
            if only not in rows:
                raise Refused(404, "not_found", f"no session {only!r}")
            return rows[only]
        return {"keep_days": self.sessions.keep_days, "sessions": out}

    def delete_session(self, sid):
        known = self.session_list(sid)
        with self.lock:
            row = self.sessions.rows.pop(sid, None)
            self.sessions.dirty = True
            models = row["models"] if row else [known["model"]]
            ready = [r for r in self.replicas if r.state == "ready" and r.model in models]  # Each copy has its own RAM.
            unloaded = set(models) - {r.model for r in ready}
            for m in unloaded:
                self.sessions.pending.setdefault(m, []).append(sid)
        results = {self.delete_in(r, sid) for r in ready} | ({"pending"} if unloaded else set())
        return {"deleted": True, "engine": next(x for x in ("pending", "unsupported", "deleted") if x in results)}

    def delete_in(self, r, sid):
        with contextlib.suppress(OSError, http.client.HTTPException):
            if not r.keeps_sessions:
                return "unsupported"
            if self.ask(r, "sessions/" + sid, "DELETE")[0] in (200, 404):
                return "deleted"
        with self.lock:
            self.sessions.pending.setdefault(r.model, []).append(sid)
            self.sessions.dirty = True
        return "pending"

    def delete_pending(self, r):
        with self.lock:
            sids = self.sessions.pending.pop(r.model, [])
            self.sessions.dirty |= bool(sids)
        for sid in sids:
            self.delete_in(r, sid)

    def close(self):
        with self.lock:
            self.closing = True
            for r in self.replicas:
                self.stop(r, "the service stops")
            self.wait_stopped(lambda r: True)
            with self.power_lock:
                pass  # Let a power change that runs now finish.

    def pid_file(self, r):
        return f"{self.run}/replica_{r.key}.pid"

    @staticmethod
    def start_time(pid):
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[19]

    def pid_file_alive(self, path):
        with open(path) as f:
            pid, _, started = f.read().strip().partition(" ")
        try:
            return self.start_time(pid) == started
        except (OSError, IndexError):
            return False

    @staticmethod
    def log(message):
        with contextlib.suppress(OSError, ValueError):  # A full disk or a closed journal must not stop a request.
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, file=sys.stderr, flush=True)

    # ---- state

    def slot_status(self):
        foreign, now, out = self.foreign(), time.monotonic(), []
        all_cards = self.lock_holder(self.gpu_lock_path, ("WRITE",)) if self.gpu_lock_path else None
        for s in ALL:
            r = self.on_slot(s)
            row = {"slot": s, "cards": [2 * s, 2 * s + 1], "socket": SOCKETS[s], "state": "free", "model": None, "claimed_by": self.claims.get(s),
                   "note": None, "running": 0, "agents": 0, "idle_s": None, "unload_in_s": None, "tokens_per_s": {"answer": None, "prompt": None}, "kv": None}
            if r:
                drains = r.draining is not None and r.state != "stopping"
                row.update(state="draining" if drains else r.state, model=r.model, port=r.port, pid=r.proc.pid, running=r.inflight, agents=r.agents)
                if r.state == "ready":
                    idle = 0 if r.inflight else round(now - r.last_used)
                    row.update(idle_s=idle, unload_in_s=None if r.inflight or drains else max(0, round(self.idle_s - idle)),
                               tokens_per_s=r.rates, kv={**r.kv, "limit_tokens": None if (k := self.kv_limit(r)) == float("inf") else k, "planned_tokens": r.tokens})
            elif held := self.holds.on_slot(s):
                row.update(state="held", note="; ".join(f"hold {h['id']} of {h['who']}: {h['purpose']}" for h in held))
            elif s in self.reserved:
                row.update(state="reserved", note=self.reserved[s])
            elif s in foreign:
                row.update(state="external", note="cards held by PID " + ", ".join(map(self.holder, foreign[s])))
            elif why := self.tested(s):
                row.update(state="external", note=why)
            elif all_cards:
                row.update(state="external", note=f"a test holds all cards: PID {self.holder(all_cards)}")
            out.append(row)
        return out

    def progress(self, model):
        """How far the load of a model is, or None. The percentage is a guess from the time of the last load."""
        now, loading = time.monotonic(), [r for r in self.replicas if r.model == model and r.state == "loading"]
        if model in self.claims.values():
            there = {r for s, m in self.claims.items() if m == model and (r := self.on_slot(s))}
            busy = sum(r.inflight for r in there)
            names = ", ".join(sorted({r.model for r in there}))
            return {"stage": "waiting" if busy else "unloading", "percent": 0, "elapsed_s": 0, "left_s": None,
                    "detail": f"{busy} running request{'s' if busy != 1 else ''} of {names}" if busy else names or None}
        if not loading:
            if w := self.wanted.get(model):
                return {"stage": "waiting_for_cards", "percent": 0, "elapsed_s": round(now - w.joined), "left_s": None, "detail": w.detail}
            return None
        took = now - max(r.started for r in loading)
        expected = (self.load_times.get(model) or self.specs[model].get("load_s", LOAD_GUESS_S)) * TOGETHER[max(r.together for r in loading)]
        return {"stage": "loading", "percent": min(99, int(100 * took / expected)), "elapsed_s": round(took), "left_s": max(0, round(expected - took)), "detail": None}

    def cards(self, slots):
        vram, out = self.vram(), []
        for c in CARDS:
            slot, r, h = slots[c // 2], self.on_slot(c // 2), self.holds.on_card(c)
            watts, at = self.watts.get(c, (None, None))
            chip, memory, temp_at = self.temps.get(c, (None, None, None))
            asleep, works = self.asleep(c), True if r and r.state == "loading" else self.works(c)
            activity = "working" if works else "asleep" if asleep else "quiet" if works is False else None
            pids = sorted(self.foreign_cards.get(c, ()))
            state, kind, name, who, purpose, ends = "free", None, None, None, None, None
            if r:
                state, kind, name, pids = "loading" if r.state == "loading" else activity, "model", r.model, [r.proc.pid]
            elif h:
                state, kind, name, who, purpose = "held" if h["state"] == "active" else h["state"], "hold", h["purpose"], h["who"], h["purpose"]
                ends, pids = int(1000 * h["ends_at"]), [u["pid"] for u in self.holds.users(h) if u["card"] == c]
            elif slot["state"] == "held":
                state = "free"  # The other card of the pair has the hold.
            elif slot["state"] == "external":
                whole = self.lock_holder(self.gpu_lock_path, ("WRITE",)) if self.gpu_lock_path else None
                if why := next((p for f in self.slot_locks[c // 2] if (p := self.lock_holder(f))), whole):
                    state, kind, name, pids = "held_by_script", "script", self.program(why), pids or [why]
                elif pids:
                    state, kind, name = "in_use_without_hold", "program", self.program(pids[0])
            elif slot["state"] == "reserved":
                state, kind, name = "reserved", "program" if pids else "reserved", self.program(pids[0]) if pids else slot["note"]
            worked_before = watts is not None and not works
            out.append({"card": c, "cpu": SOCKETS[c // 2], "slot": c // 2, "pci": self.pci[c], "state": state, "activity": activity, "model": slot["model"],
                        "used_by": {"kind": kind, "name": name, "purpose": purpose, "who": who, "hold_id": h["id"] if h and not r else None, "pids": pids} if kind else None,
                        "ends_at_ms": ends, "vram_used_gib": round(vram[c], 1) if c in vram else None, "vram_total_gib": self.config.get("card_vram_gib"),
                        "vram_at_ms": self.vram_at.get(c), "watts": watts, "watts_at_ms": at,
                        "watts_note": "the last value: a quiet card is not read" if worked_before else None if works else "not read: the card did not work yet",
                        "temp_c": chip, "vram_temp_c": memory, "temp_at_ms": temp_at, "asleep": asleep,
                        "warning": self.limit_warnings.get(c) if slot["model"] or h else None})
        return out

    def active(self):
        now = time.monotonic()
        return [{"kind": "chat", "model": t.model, "slot": t.replica.slots[0], "session_id": t.session, "priority": "agent" if t.agent else "chat",
                 "running_s": round(now - t.began)} for t in self.tickets if t.replica]

    def store_use(self):
        """How full the KV store is, at most one minute old. The engine writes the file of a chat again at each message, so its time is the last use."""
        folder = self.config.get("kv_store_dir")
        if not folder:
            return None
        if time.monotonic() - self.store_cache[0] > 60:
            used, chats = 0, []
            for path, _, files in os.walk(folder):
                for name in files:
                    with contextlib.suppress(OSError):  # The engine deleted it.
                        st = os.stat(os.path.join(path, name))
                        used += st.st_size
                        if os.path.basename(path) == "chats" and name.endswith(".json"):
                            chats.append(st.st_mtime)
            self.store_cache = (time.monotonic(), {"used_gib": round(used / (1 << 30), 1), "limit_gib": self.config["kv_store_disk_gib"], "keep_days": self.sessions.keep_days,
                                                   "chats": len(chats), "oldest_used_at": int(1000 * min(chats)) if chats else None})
        return self.store_cache[1]

    def state(self):
        store = self.store_use()  # Not below the lock: it reads many files.
        with self.lock:
            now, slots = time.monotonic(), self.slot_status()
            line = [{"kind": "chat", "model": m, "session_id": t.session, "priority": "agent" if t.agent else "chat", "place": i + 1, "of": len(w), "waited_s": round(now - t.joined)}
                    for m in self.specs for w in [self.waiting(m)] for i, t in enumerate(w)]
            line += [{"kind": "load", "model": m, "session_id": None, "priority": "agent" if w.agent else "chat", "place": 1, "of": 1, "waited_s": round(now - w.joined)} for m, w in self.wanted.items()]
            return {"slots": slots, "cards": self.cards(slots), "active": self.active(), "holds": self.holds.views(), "queue": line, "models": self.models()["data"], "idle_minutes": self.idle_s / 60, "kv_store": store}

    def load_state(self, m, state, room):
        """In one word, what a new agent request for this model gets."""
        if "unavailable" in self.specs[m]:
            return "unavailable"
        return {"ready": "loaded", "loading": "loading"}.get(state) or ("free_to_load" if room and not self.whole(m) else "waits")

    def room_for_agent(self):
        return self.pick_free("", 1) is not None or any(
            r.state == "stopping" or (self.can_evict([r]) and not self.used_by_chat(r)) for s in ALL if s not in self.claims and s not in self.reserved and (r := self.on_slot(s)))

    def models(self):
        with self.lock:
            data, room = [], self.room_for_agent()
            for m in self.specs:
                mine = [r for r in self.replicas if r.model == m]
                states, options = {r.state for r in mine}, mine[0].options if mine else self.default_options(m)
                state = next((s for s in ("ready", "loading", "stopping") if s in states), "unloaded")
                if state != "ready" and (m in self.claims.values() or m in self.wanted):
                    state = "loading"
                failure = self.failures.get(m)
                data.append({**self.catalog.entry(m), **options, "max_model_len": options["context"], "state": state, "load_state": self.load_state(m, state, room),
                             "progress": self.progress(m) if state == "loading" or m in self.wanted else None, "slots": sorted(s for r in mine for s in r.slots),
                             "running": sum(r.inflight for r in mine), "waiting": len(self.waiting(m)),
                             "last_error": {"at_ms": failure[2], "message": failure[1]} if failure else None})
            return {"object": "list", "data": data}
