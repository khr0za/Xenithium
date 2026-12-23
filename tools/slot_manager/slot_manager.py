"""Starts and stops model servers on four card pairs ("slots") for dp4_router.py --manage. Standard library only.

One lock guards all state, and the router's pools share it: a replica leaves its pool in the same step that finds it
idle, so no request can reach a replica that stops. The manager never reads a GPU sensor, because a read wakes the card.
"""
import contextlib
import fcntl
import glob
import http.client
import json
import os
import pathlib
import queue
import signal
import socket
import subprocess
import sys
import threading
import time

from dp4_router import CONNECT_TIMEOUT, Pool

SOCKETS = (0, 0, 1, 1)
CPUS = ("0-23,96-119", "48-71,144-167")
ALL = (0, 1, 2, 3)
GROUPS = {1: ((0,), (1,), (2,), (3,)), 2: ((0, 1), (2, 3)), 4: (ALL,)}
FOREIGN_VRAM_KIB = 1 << 20  # Below 1 GiB, for example a browser, the engine's own VRAM reserve is enough.
DRAIN_TIMEOUT = 3600


class Refused(Exception):
    def __init__(self, status, kind, message):
        super().__init__(message)
        self.status, self.kind = status, kind


class Replica:
    def __init__(self, model, slots, port):
        self.model, self.slots, self.port = model, slots, port
        self.state, self.proc = "loading", None

    @property
    def key(self):
        return self.slots[0]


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


class Manager:
    Refused = Refused

    def __init__(self, config, run_dir):
        self.config, self.run = config, run_dir
        self.logs = os.path.join(os.path.dirname(run_dir), "logs")
        os.makedirs(self.run, exist_ok=True)
        os.makedirs(self.logs, exist_ok=True)
        self.specs = config["models"]
        self.idle_s = config["idle_minutes"] * 60
        self.load_timeout = config.get("load_timeout_s", 1200)
        self.pin = config.get("pin", True)
        self.nodes = render_nodes() if self.pin else []
        if self.pin and [n for _, n in self.nodes] != [0, 0, 0, 0, 1, 1, 1, 1]:
            raise SystemExit(f"card-to-NUMA map is {self.nodes}, expected 4 cards on node 0, then 4 on node 1")
        live = [p for p in glob.glob(self.run + "/*.pid") if self.pid_file_alive(p)]
        if live:
            raise SystemExit(f"model servers from an earlier run are alive ({live}). Run stop_dp4.sh {self.run} first.")
        self.lock = threading.Condition()
        self.aliases = {a.lower(): m for m, s in self.specs.items() for a in s.get("aliases", [])}
        self.pools = {m: Pool([], self.lock, s.get("streams", 4)) for m, s in self.specs.items()}
        self.demand = dict.fromkeys(self.specs, 0)
        self.replicas = []
        self.failures = {}
        self.draining = None
        self.closing = False
        self.foreign_cache = (0.0, {})
        self.gpu_lock_path = config.get("gpu_lock")
        self.gpu_lock = None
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
        threading.Thread(target=self.watch, daemon=True).start()
        if self.power_script:
            threading.Thread(target=self.keep_idle_power, daemon=True).start()

    # ---- requests

    @contextlib.contextmanager
    def use(self, model):
        self.check_available(model)
        with self.lock:
            if self.draining and self.draining != model:
                raise Refused(503, "slots_busy", f"{self.draining} is about to load on all cards. No other model can start now.")
            self.demand[model] += 1
        try:
            self.ensure(model)
            yield
        finally:
            with self.lock:
                self.demand[model] -= 1
                self.lock.notify_all()

    def ensure(self, model):
        """Return when a replica of the model is ready. Start the first one, or one more when the streams need it."""
        spec, began = self.specs[model], time.monotonic()
        with self.lock:
            while True:
                mine = self.live(model)
                if not mine:
                    self.check_failure(model, began)
                    if spec["slots"] == 4 and self.draining != model:
                        raise Refused(409, "model_not_loaded", f"{model} uses all cards and loads only on request: "
                                                               f'POST /manager/load {{"model": "{model}"}}')
                    if spec["slots"] == 1:
                        self.place(model, 1)
                elif spec["slots"] == 1 and self.demand[model] > spec.get("streams", 4) * len(mine):
                    group = self.pick_free(model, 1)
                    if group:
                        try:
                            self.start(model, group)
                        except Refused as e:  # The model still has the replicas that it had.
                            self.log(f"no extra replica: {e}")
                if any(r.state == "ready" for r in mine):
                    return
                self.wait(began, self.load_timeout, f"{model} did not load in time")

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
        if self.gpu_lock is not None and not self.replicas:
            os.close(self.gpu_lock)
            self.gpu_lock = None

    # ---- slots

    def live(self, model):
        return [r for r in self.replicas if r.model == model and r.state != "stopping"]

    def on_slot(self, slot):
        return next((r for r in self.replicas if slot in r.slots), None)

    def foreign(self):
        """Slots whose cards hold the memory of a process that this manager did not start: {slot: [pid]}."""
        at, found = self.foreign_cache
        if time.monotonic() - at < 2:
            return found
        own = {r.proc.pid for r in self.replicas if r.proc}
        slot_of = {node: i // 2 for i, (node, _) in enumerate(self.nodes)}
        found = {}
        for link in glob.glob("/proc/[0-9]*/fd/*") if slot_of else ():
            try:
                slot = slot_of.get(os.readlink(link))
                if slot is None:
                    continue
                pid = int(link.split("/")[2])
                if os.getsid(pid) in own:
                    continue
                with open(link.replace("/fd/", "/fdinfo/")) as f:
                    info = dict(line.split(":", 1) for line in f if ":" in line)
                if int(info.get("drm-resident-vram0", "0").split()[0]) > FOREIGN_VRAM_KIB:
                    found.setdefault(slot, set()).add(pid)
            except OSError:
                continue
        found = {s: sorted(p) for s, p in found.items()}
        self.foreign_cache = (time.monotonic(), found)
        return found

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
        return slot in self.reserved or slot in self.foreign()

    def pick_free(self, model, n):
        """A group of n slots that are free or already the model's own. None if there is no such group."""
        def ours(s):
            r = self.on_slot(s)
            return r is not None and r.model == model and r.state != "stopping"

        def free(s):
            return self.on_slot(s) is None and not self.closed(s)

        fits = [g for g in GROUPS[n] if all(free(s) or (n > 1 and ours(s)) for s in g)]
        # The most own slots first, then the model's own socket, then the emptier socket.
        return min(fits, default=None, key=lambda g: (
            -sum(ours(s) for s in g),
            not any(ours(s) for s in ALL if SOCKETS[s] == SOCKETS[g[0]]),
            -sum(free(s) for s in ALL if SOCKETS[s] == SOCKETS[g[0]]), g))

    def can_stop(self, group):
        """True if no request is on these replicas, and each model in use keeps a ready replica."""
        for r in group:
            pool = self.pools[r.model]
            if r.state != "ready" or pool.inflight.get(r.key, 0):
                return False
            if self.demand[r.model] and not any(o.state == "ready" and o not in group for o in self.live(r.model)):
                return False
        return True

    def can_evict(self, group):
        """A model on all slots stays until it is idle for the idle time, or until an unload call."""
        return self.can_stop(group) and not any(self.whole(r.model) for r in group)

    def whole(self, model):
        return self.specs[model]["slots"] == 4

    def idle_since(self, r):
        """Sort key for eviction: models with no request first, the longest idle first, then spare replicas."""
        used = self.pools[r.model].last_used
        if self.demand[r.model]:
            return 1, used[r.key]
        return 0, max(used.values())

    def place(self, model, n):
        """Start the model on n slots, or stop idle models to make room. The caller waits and calls again."""
        group = self.pick_free(model, n)
        if group:
            return self.start(model, group)
        choices = []
        for g in GROUPS[n]:
            there = {self.on_slot(s) for s in g} - {None}
            others = [r for r in there if r.model != model or r.state == "stopping"]
            if any(self.closed(s) and self.on_slot(s) is None for s in g) or any(s in self.reserved for s in g):
                continue
            running = [r for r in others if r.state != "stopping"]
            if not running:
                return None  # The slots become free soon.
            if self.can_evict(running):
                choices.append((max(self.idle_since(r) for r in running), g, running))
        big = next((r.model for r in self.replicas if self.whole(r.model)), None)
        if big:
            raise Refused(503, "slots_busy", f"{big} uses all slots, so {model} cannot load. {big} unloads after "
                                             f"{self.idle_s / 60:g} minutes without a request, or on POST /manager/unload.")
        if not choices:
            raise Refused(503, "slots_busy", f"no slot is free for {model}, and no loaded model is idle. {self.describe()}")
        for r in min(choices, key=lambda c: c[:2])[2]:
            self.stop(r)
        return None

    def describe(self):
        parts = []
        for s in self.slot_status():
            who = s.get("model") or s.get("note") or ""
            parts.append(f"slot {s['slot']}: {s['state']}" + (f" ({who})" if who else ""))
        return "; ".join(parts)

    # ---- load, unload, reserve, release

    def load(self, model, n=None):
        spec = self.specs[model]
        n = spec["slots"] if n is None else n
        if type(n) is not int or n not in GROUPS or n < spec["slots"]:
            raise Refused(400, "invalid_request_error", f"slots for {model} must be " +
                          ("4" if spec["slots"] == 4 else "1, 2 or 4"))
        self.check_available(model)
        began = time.monotonic()
        with self.lock:
            if self.draining:
                raise Refused(409, "slots_busy", f"{self.draining} is about to load on all cards")
            if spec["slots"] == 4 and not self.live(model):
                self.drain(model)
            while len(ready := [r for r in self.live(model) if r.state == "ready"]) < (1 if spec["slots"] == 4 else n):
                self.check_failure(model, began)
                if spec["slots"] == 1 and not self.covered(model, n):
                    self.place(model, n)
                elif not self.live(model):
                    raise Refused(409, "model_not_loaded", f"{model} was unloaded while it loaded")
                self.wait(began, self.load_timeout, f"{model} did not load in time")
            for r in ready:
                self.pools[model].last_used[r.key] = time.monotonic()

    def covered(self, model, n):
        held = {s for r in self.live(model) for s in r.slots}
        return any(held.issuperset(g) for g in GROUPS[n])

    def drain(self, model):
        """Refuse new requests for the other models, let the running ones finish, then take all slots."""
        taken = [s for s in ALL if self.closed(s)]
        if taken:
            raise Refused(409, "slots_busy", f"{model} needs all 4 slots, and slots {taken} are not free. {self.describe()}")
        self.take_gpu_lock()
        self.draining, began = model, time.monotonic()
        try:
            while any(n for m, n in self.demand.items() if m != model) or any(r.state == "loading" for r in self.replicas):
                self.wait(began, DRAIN_TIMEOUT, "the running requests did not finish in time")
            for r in self.replicas:
                if r.state == "ready":
                    self.stop(r)
            while self.replicas:
                self.wait(began, DRAIN_TIMEOUT, "the loaded models did not stop in time")
            self.start(model, ALL)
        finally:
            self.draining = None
            self.drop_gpu_lock()
            self.lock.notify_all()

    def unload(self, model):
        with self.lock:
            if self.demand[model]:
                raise Refused(409, "model_busy", f"{model} has {self.demand[model]} requests in progress")
            for r in self.live(model):
                self.stop(r)
            self.wait_stopped(lambda r: r.model == model)

    def check_slots(self, slots):
        if not isinstance(slots, list) or not slots or any(type(s) is not int or s not in ALL for s in slots):
            raise Refused(400, "invalid_request_error", '"slots" must be a list of slot numbers 0 to 3')

    def reserve(self, slots, note):
        """Keep the slots free of models, for example for a training run. An idle model on them unloads."""
        self.check_slots(slots)
        with self.lock:
            there = [r for r in self.replicas if r.state != "stopping" and set(r.slots) & set(slots)]
            if self.draining or not self.can_evict(there):
                raise Refused(409, "slots_busy", f"slots {slots} are in use. {self.describe()}")
            self.reserved.update(dict.fromkeys(slots, str(note)))
            self.save_reserved()
            for r in there:
                self.stop(r)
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
        at, message = self.failures.get(model, (0, ""))
        if at > began and not self.live(model):
            raise Refused(502, "load_failed", message)

    # ---- processes

    def command(self, r):
        spec = self.specs[r.model]
        server = spec.get("server", self.config["server"])
        cmd = [server] if isinstance(server, str) else list(server)
        cmd_server = cmd[0]  # Its folder holds its kernel library.
        cmd += ["--settings", "", "--host", "127.0.0.1", "--port", str(r.port), "--model", spec["path"],
                "--context", str(spec["context"]), *spec.get("args", [])]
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
        env = {**os.environ, "LD_LIBRARY_PATH": libs, **spec.get("env", {}), "XEN_SERVED_NAME": r.model,
               "ZE_AFFINITY_MASK": ",".join(map(str, cards))}
        return cmd, env

    def start(self, model, group):
        """Start one replica on each free slot of the group. A 4-slot model is one replica on all slots."""
        self.take_gpu_lock()
        try:
            self.launch(model, group)
        finally:
            self.drop_gpu_lock()

    def launch(self, model, group):
        whole = self.whole(model)
        with self.power_lock:
            pass  # No model starts on a card whose links change now. No new change can start, because self.lock is held.
        if not os.path.isdir(self.specs[model]["path"]):
            raise Refused(502, "load_failed", f"the model folder of {model} is missing: {self.specs[model]['path']}")
        for slots in [group] if whole else [(s,) for s in group if self.on_slot(s) is None]:
            r = Replica(model, slots, self.config.get("base_port", 8001) + slots[0])
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", r.port)) == 0:
                    raise Refused(502, "load_failed", f"port {r.port} is in use by another process")
            cmd, env = self.command(r)
            with open(f"{self.logs}/replica_{r.key}.log", "w") as log:
                try:
                    r.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as e:
                    raise Refused(502, "load_failed", f"{model} did not start: {e}")
            pid = r.proc.pid
            for _ in range(100 if cmd[0] == "bwrap" else 0):  # stop_dp4.sh must stop the server, not only bwrap.
                if (pid := self.server_pid(r)) != r.proc.pid or r.proc.poll() is not None:
                    break
                time.sleep(0.01)
            with open(self.pid_file(r), "w") as f:
                f.write(f"{pid} {self.start_time(pid)}\n")
            self.replicas.append(r)
            self.log(f"loading {model} on slots {list(slots)} (PID {r.proc.pid}, port {r.port})")
            threading.Thread(target=self.await_ready, args=(r,), daemon=True).start()

    def await_ready(self, r):
        began = time.monotonic()
        while r.state == "loading":
            if self.healthy(r.port) and r.proc.poll() is None:
                with self.lock:
                    if r.state == "loading":
                        r.state = "ready"
                        self.pools[r.model].add(r.key, ("127.0.0.1", r.port))
                        self.log(f"ready {r.model} on slots {list(r.slots)} after {time.monotonic() - began:.0f} s")
                return
            if r.proc.poll() is not None or time.monotonic() - began > self.load_timeout:
                with self.lock:
                    why = "exited" if r.proc.poll() is not None else "did not become ready"
                    self.failures[r.model] = (time.monotonic(), f"{r.model} {why} while it loaded. "
                                                                f"Log: {self.logs}/replica_{r.key}.log")
                    self.stop(r)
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

    def stop(self, r):
        """Take the replica out of its pool now, and stop its process in a thread."""
        if r.state == "stopping":
            return
        r.state = "stopping"
        self.pools[r.model].remove(r.key)
        self.log(f"stopping {r.model} on slots {list(r.slots)}")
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
            with contextlib.suppress(FileNotFoundError):
                os.remove(self.pid_file(r))
            self.log(f"stopped {r.model} on slots {list(r.slots)}")
            if not self.draining:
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
            if self.closing or slot in self.power_failed or self.on_slot(slot):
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
            for pool in self.pools.values():
                pool.probe()
            with self.lock:
                now = time.monotonic()
                for r in list(self.replicas):
                    if r.state != "ready":
                        continue
                    if r.proc.poll() is not None:
                        self.log(f"{r.model} on slots {list(r.slots)} exited with code {r.proc.returncode}")
                        self.stop(r)
                    elif now - self.pools[r.model].last_used[r.key] > self.idle_s and self.can_stop([r]):
                        self.stop(r)

    def close(self):
        with self.lock:
            self.closing = True
            for r in self.replicas:
                self.stop(r)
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
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, file=sys.stderr, flush=True)

    # ---- status

    def slot_status(self):
        foreign, now, out = self.foreign(), time.monotonic(), []
        for s in ALL:
            r = self.on_slot(s)
            row = {"slot": s, "cards": [2 * s, 2 * s + 1], "socket": SOCKETS[s]}
            if r:
                row.update(state=r.state, model=r.model, port=r.port, pid=r.proc.pid)
                pool = self.pools[r.model]
                if r.state == "ready":
                    busy = pool.inflight[r.key]
                    row.update(inflight=busy, idle_s=0 if busy else round(now - pool.last_used[r.key]))
            elif s in self.reserved:
                row.update(state="reserved", note=self.reserved[s])
            elif s in foreign:
                row.update(state="external", note="cards held by PID " + ", ".join(map(self.holder, foreign[s])))
            else:
                row["state"] = "free"
            out.append(row)
        return out

    def status(self):
        with self.lock:
            return {"slots": self.slot_status(), "models": self.models()["data"], "draining_for": self.draining,
                    "idle_minutes": self.idle_s / 60}

    def models(self):
        with self.lock:
            data = []
            for m, spec in self.specs.items():
                mine = [r for r in self.replicas if r.model == m]
                states = {r.state for r in mine}
                data.append({"id": m, "object": "model", "created": 0, "owned_by": "local",
                             "state": next((s for s in ("ready", "loading", "stopping") if s in states), "unloaded"),
                             "slots": sorted(s for r in mine for s in r.slots), "slots_needed": spec["slots"],
                             "available": "unavailable" not in spec, "loads_on_request": spec["slots"] != 4,
                             "max_model_len": spec["context"],
                             "requests": self.demand[m]})
            return {"object": "list", "data": data}
