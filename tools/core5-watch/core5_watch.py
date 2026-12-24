#!/usr/bin/env python3
"""Log service for a computer that serves models on Intel GPUs, and its report. README.md has the files and the rules.

core5_watch.py [--config FILE] collect
core5_watch.py [--config FILE] report [--hours 24] [--requests 10] [--json]
core5_watch.py [--config FILE] power [--days 7] [--json]
core5_watch.py [--config FILE] watts [--json]        (as root: the average watts of the next full minute)
"""
import argparse, bisect, csv, fcntl, glob, gzip, hashlib, json, os, re, selectors, shutil, subprocess, sys, time, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

CONFIG = {
    "dir": "~/watch",             # the folder of the log files
    "cards": [],                  # the PCI address of each card, in the order of the card numbers
    "unit": "asrock-llm.service",
    "idle_unit": "idle-power.service", "idle_timer": "idle-power.timer",
    "gpu_lock": None,             # the file that a program locks when it needs all cards. The idle-power timer wakes no card then
    "health": "http://127.0.0.1:8000/health",
    "models": None,               # models.json of the server, for the expected speeds
    "engine_logs": None,          # the folder with replica_<slot>.log
    "keep_days": 14, "max_gb": 2, "min_free_gb": 20,
    "read_cards": True,           # False: read no file of a card
    "low_power_state": "/run/idle_power/state.{}",  # the idle-power service writes "unused, low power" there
    "idle_w": 41, "low_idle_w": 6,                  # the watts of an unused card without and with the low power setting, measured before
    "fixed_w": 150, "supply_efficiency": 0.92,      # for the estimate of the watts at the wall. README.md has the source
    "normal_chat": {"qwen4-35b": 235, "qwen38-27b": 92, "muse-1.5": 38},  # tok/s of 1 stream, until models.json has speed.normal_chat
    "cap_w": 150, "hot_c": 85, "slow_share": 0.7, "slow_load_s": 60, "long_wait_s": 60,
}
CARD_S, SYSTEM_S, CAP_S, POWER_S = 5, 60, 600, 300
POWER_AT = 15  # The power line is made 15 s after the full 5 minutes: idle-power.timer wakes each unused card at second 20 of each minute.
EASTERN = ZoneInfo("America/New_York")

# ---- The rules for log lines: (kind, pattern). The first match wins. The named groups become fields of the event.

KERNEL = [(k, re.compile(p, re.I)) for k, p in (
    ("card_timeout", r"^xe (?P<pci>\S+): .*Timedout job.* in (?P<who>.+) \[\d+\]"),
    ("card_reset", r"^xe (?P<pci>\S+): .*(Engine reset: engine_class=(?P<who>\w+)|GT\d+: reset (queued|started|failed)|wedged|device lost)"),
    ("card_memory_fault", r"^xe (?P<pci>\S+): .*(Fault response: Unsuccessful|CAT error)"),
    ("pcie_error", r"(\bAER: |PCIe Bus Error)"),
    ("ram_uncorrected", r"^EDAC MC\d+: (?P<n>\d+) UE on (?P<who>\S+)"),
    ("ram_corrected", r"^EDAC MC\d+: (?P<n>\d+) CE on (?P<who>\S+)"),
    # A corrected RAM error (CE and CECC) also gets an EDAC line, so it does not count two times.
    ("machine_check", r"MC\d+_STATUS\[(?!.*\bCE\b.*\bCECC\b)|Machine Check Exception"),
    ("out_of_memory", r"Out of memory: Killed process \d+ \((?P<who>[^)]*)\)"),
    ("network_down", r"(?P<who>\S+): (NIC )?link (is )?down$"),
    ("network_up", r"(?P<who>\S+): (NIC )?link (is )?up\b"),
    ("engine_crash", r"^(?P<who>xenithium\S*)\[\d+\]: segfault"),
    ("disk_error", r"(I/O error|nvme.*(timeout|reset controller))"),
)]
SERVICE = [(k, re.compile(p)) for k, p in (
    ("service_crash", r"^\S+: Main process exited, code=(?P<code>\w+), status=(?P<status>(?!0/)\S+)"),
    ("service_start", r"^Started "),
    ("service_stop", r"^Stopped "),
    ("engine_crash", r"^(?P<model>\S+) on slots (?P<slots>\[.*?\]) exited with code (?P<code>\S+)"),
    ("engine_stuck", r"^PID \d+ did not exit"),
    ("load_wait", r"^load of (?P<model>\S+) waits for cards"),
    ("load_failed", r"^load of (?P<model>[^\s:]+:[^\s:]+): (?P<cause>.*)"),
    ("load_start", r"^loading (?P<model>\S+) on slots (?P<slots>\[.*?\])"),
    ("load_ready", r"^ready (?P<model>\S+) on slots (?P<slots>\[.*?\]) after (?P<seconds>\d+) s"),
    ("unload", r"^stopped (?P<model>\S+) on slots (?P<slots>\[.*?\])"),
    ("power_limit", r"^card (?P<card>\d): the power limit was "),
    ("server_exception", r"^(?P<cause>[\w.]+(Error|Exception))\b"),
)]
IDLE = [("idle_power_failed", re.compile(r"^card (?P<card>\d): .*FAILED"))]
# Only these fields of a request line are copied, so that a new field cannot bring the text of a chat into the logs.
REQUEST = {"id", "model", "slot", "status", "wait_ms", "prompt", "cached", "cache_source", "answer", "ttft_ms", "prompt_tok_s", "answer_tok_s", "end", "err",
           "streams", "store_miss", "total_ms"}

# ---- The problems of the report: kind -> (rank, cause). The highest rank comes first.

PROBLEMS = {
    "ram_uncorrected": (100, "Uncorrected RAM error"),
    "machine_check": (98, "Machine check of a CPU"),
    "out_of_memory": (95, "The kernel stopped a program because the RAM was full"),
    "service_crash": (94, "The API service crashed"),
    "engine_crash": (93, "An engine server crashed"),
    "card_missing": (92, "The driver does not show a card"),
    "health": (90, "The API did not answer the health check"),
    "http_5xx": (88, "The server answered with an HTTP 5xx error"),
    "server_exception": (86, "The API server had a Python exception"),
    "load_failed": (85, "A model load failed"),
    "card_timeout": (80, "A card did not complete a job in time"),
    "card_reset": (78, "The driver did a reset of a card engine"),
    "stream_stopped": (76, "An answer stopped before its end"),
    "pcie_error": (74, "PCIe error"),
    "disk_error": (73, "Disk error"),
    "hot": (70, "A card was too hot"),
    "cap": (68, "The power cap of a card is wrong"),
    "power_limit": (67, "The API server found a wrong power cap and corrected it"),
    "engine_stuck": (66, "An engine server did not stop"),
    "log_paused": (65, "The log service stopped to write"),
    "ram_warning": (75, "3 or more corrected errors at one place of the RAM in 24 hours. The module can be weak"),
    "ram_corrected": (60, "Corrected RAM error"),
    "card_memory_fault": (58, "A program used a wrong address in card memory"),
    "store_miss": (55, "A saved chat was not found"),
    "slow": (50, "An answer was slower than a normal chat"),
    "slow_load": (45, "A model load was slow"),
    "long_wait": (44, "A long wait for cards"),
    "network_down": (40, "A network link went down"),
    "many_4xx": (38, "Many requests were refused"),
    "idle_power_failed": (35, "The low power setting of an unused card failed"),
    "http_4xx": (30, "A request was refused"),
    "log_gap": (25, "The log service did not run"),
    "client_left": (20, "The client closed the connection before the end"),
    "computer_start": (15, "The computer started"),
    "service_stop": (11, "The API service stopped"),
    "service_start": (10, "The API service started"),
    "network_up": (5, "A network link came up"),
}
LOG_FAULTS = {k for k, _ in KERNEL + SERVICE + IDLE} - {"load_wait", "load_start", "load_ready", "unload"} | {"computer_start", "log_paused", "card_missing"}


def number(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def match(rules, text):
    for kind, pattern in rules:
        if m := pattern.search(text):
            return {"kind": kind, **{k: v for k, v in m.groupdict().items() if v is not None}}


def parse(record, cards, unit, idle_unit):
    """One record of the journal as an event, or None."""
    text = record.get("MESSAGE") or ""
    if isinstance(text, list):  # journalctl gives a message with special bytes as a list of numbers.
        text = bytes(text).decode(errors="replace")
    if record.get("_TRANSPORT") == "kernel":
        event = match(KERNEL, text)
        if event and (pci := event.pop("pci", None)):
            event["card"] = cards.index(pci) if pci in cards else pci
        if event and "n" in event:
            event["n"] = int(event["n"])
    elif record.get("_SYSTEMD_UNIT") == idle_unit:
        event = match(IDLE, text)
    else:
        text = re.sub(r"^\d{4}-\d\d-\d\dT[\d:]+Z ", "", text)
        if text.startswith("request "):
            fields = dict(re.findall(r"(\w+)=(\S+)", text))
            event = {"kind": "request", **{k: v if k in ("id", "model") else number(v) for k, v in fields.items() if k in REQUEST}}
            if "session" in fields:
                name = fields["session"]  # A new server writes the hash itself, an old one the name.
                event["session"] = name if re.fullmatch("[0-9a-f]{12}", name) else hashlib.sha256(name.encode()).hexdigest()[:12]
            text = None
        else:
            event = match(SERVICE, text)
            if event and event["kind"] == "server_exception":
                text = None  # The message of an exception can hold a part of a request.
    if event:
        if isinstance(event.get("card"), str) and event["card"].isdigit():
            event["card"] = int(event["card"])
        event = {"t": round(int(record["__REALTIME_TIMESTAMP"]) / 1e6, 3), **event}
        if text:
            event["text"] = " ".join(text.split())[:300]
    return event


def merge(events):
    """The driver can write 1,000 equal lines in one second. Make one event with a count of them."""
    out, seen, kernel = [], {}, {k for k, _ in KERNEL}
    for e in events:
        key = (e["kind"], e.get("card"), e.get("who")) if e["kind"] in kernel else None
        if key and key in seen and e["t"] - seen[key]["t"] < 10:
            seen[key].update(n=seen[key].get("n", 1) + e.get("n", 1), last=e["t"])
        else:
            out.append(e)
            seen[key] = e
    return out


# ---- The collector

def read(path):
    with open(path) as f:
        return f.read().strip()


class Files:
    """One file for each kind and UTC day: cards-, system- and events-YYYY-MM-DD.jsonl."""

    def __init__(self, cfg):
        self.cfg, self.dir, self.paused = cfg, cfg["dir"], None
        os.makedirs(self.dir, exist_ok=True)
        self.clean()

    def write(self, kind, lines):
        if self.paused or not lines:
            return
        with open(f"{self.dir}/{kind}-{time.strftime('%Y-%m-%d', time.gmtime())}.jsonl", "a") as f:
            f.write("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))

    def logs(self):
        return sorted(glob.glob(f"{self.dir}/*-????-??-??.jsonl*"), key=lambda p: re.search(r"\d{4}-\d\d-\d\d", p)[0])

    def clean(self):
        """Compress and delete old files. Stop to write when the disk or the folder is full, and start again when it is not."""
        now = time.time()
        today, oldest = (time.strftime("%Y-%m-%d", time.gmtime(t)) for t in (now, now - self.cfg["keep_days"] * 86400))
        for p in self.logs():
            day = re.search(r"\d{4}-\d\d-\d\d", p)[0]
            if day < oldest or p.endswith(".tmp"):
                os.remove(p)
            elif day < today and p.endswith(".jsonl"):
                with open(p, "rb") as src, gzip.open(p + ".gz.tmp", "wb", 6) as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(p + ".gz.tmp", p + ".gz")
                os.remove(p)
        files = self.logs()
        size = sum(map(os.path.getsize, files))
        while size > self.cfg["max_gb"] * 1e9 and files and today not in files[0]:
            size -= os.path.getsize(files[0])
            os.remove(files.pop(0))
        free = shutil.disk_usage(self.dir).free
        why = (f"the disk has less than {self.cfg['min_free_gb']} GB free" if free < self.cfg["min_free_gb"] * 1e9 else
               f"the log files need more than {self.cfg['max_gb']} GB" if size > self.cfg["max_gb"] * 1e9 else None)
        note = f"{self.dir}/paused.json"
        if why and not self.paused:
            self.paused = {"t": now, "why": why}
            with open(note, "w") as f:
                json.dump(self.paused, f)
        elif not why and os.path.exists(note):
            old, self.paused = json.loads(read(note)), None
            os.remove(note)
            self.write("events", [{"t": old["t"], "last": now, "kind": "log_paused", "text": old["why"]}])


class Cards:
    """The state of each card that a process has open.

    A sensor read can lock an UNUSED card at 42 W in place of 6 W. "clients" is a list in the DRM core, and a read of it does not touch the card.
    All other files here are read only while a process that was there 5 s ago still has the card open."""

    def __init__(self, addresses, debug="/sys/kernel/debug/dri", pci="/sys/bus/pci/devices", proc="/proc"):
        self.addresses, self.debug, self.pci, self.proc = addresses, debug, pci, proc
        self.holders, self.kept, self.names, self.fds, self.missing = {}, {}, {}, {}, set()
        self.sums = {}  # card in use -> [joules, seconds, highest watts] since the power log took them

    def clients(self, card):
        found = re.findall(r"^\s*\S.*?\s+(\d+)\s+\d+\s+[yn]\s+[yn]\s+\d+\s", read(f"{self.debug}/{self.addresses[card]}/clients"), re.M)
        return set(map(int, found))

    def sample(self, now):
        lines, used, events = [], [], []
        for card in range(len(self.addresses)):
            try:
                pids = self.clients(card)
                self.missing.discard(card)
            except OSError as e:
                pids = set()
                if card not in self.missing:
                    self.missing.add(card)
                    events.append({"t": round(now, 1), "kind": "card_missing", "card": card, "text": str(e.strerror)})
            stay = pids & self.holders.get(card, set())
            self.holders[card] = pids
            if pids:
                used.append(card)
            try:
                if stay and self.clients(card) & stay:
                    lines.append(self.measure(card, stay, now))
                else:
                    self.kept.pop(card, None)
            except (OSError, ValueError):
                self.kept.pop(card, None)
        live = set().union(*self.holders.values()) if self.holders else set()
        self.names = {p: n for p, n in self.names.items() if p in live}
        self.fds = {p: n for p, n in self.fds.items() if p in live}
        return lines, used, events

    def measure(self, card, pids, now):
        dev = f"{self.pci}/{self.addresses[card]}"
        k = self.kept.get(card)
        if k is None:
            hw = glob.glob(f"{dev}/hwmon/hwmon*")[0]
            # For example "energy card" and "temp vram".
            inputs = {re.match("[a-z]+", os.path.basename(p))[0] + " " + read(p): p.replace("_label", "_input") for p in glob.glob(f"{hw}/*_label")}
            k = self.kept[card] = {"hw": hw, "inputs": inputs, "cap_at": -CAP_S}
        line = {"t": round(now, 1), "card": card, "watts": None}
        at, energy = time.monotonic(), int(read(k["inputs"]["energy card"]))
        if "at" in k:
            joules, seconds = (energy - k["energy"]) / 1e6, at - k["at"]
            line["watts"] = round(joules / seconds, 1)
            old = self.sums.get(card, (0, 0, 0))
            self.sums[card] = old[0] + joules, old[1] + seconds, max(old[2], line["watts"])
        k.update(at=at, energy=energy)
        if at - k["cap_at"] >= CAP_S:  # This read goes through the firmware mailbox, so it is rare.
            k.update(cap_at=at, cap=int(read(f"{k['hw']}/power1_cap")) // 1000000)
        line.update(cap=k["cap"], mhz=int(read(f"{dev}/tile0/gt0/freq0/act_freq")), core_c=int(read(k["inputs"]["temp pkg"])) // 1000,
                    mem_c=int(read(k["inputs"]["temp vram"])) // 1000, mem_gib=self.memory(card, pids), who=sorted({self.name(p) for p in pids}))
        return line

    def name(self, pid):
        """The model of an engine server, else the name of the program."""
        if pid not in self.names:
            with open(f"{self.proc}/{pid}/environ", "rb") as f:
                model = re.search(rb"(?:^|\0)XEN_SERVED_NAME=([^\0]+)", f.read())
            self.names[pid] = model[1].decode() if model else read(f"{self.proc}/{pid}/comm")
        return self.names[pid]

    def memory(self, card, pids):
        """GiB on the card that the programs hold. One program can have the card open some times, each with its own client number."""
        clients = {}
        for pid in pids:
            if pid not in self.fds:
                folder = f"{self.proc}/{pid}/fd"
                self.fds[pid] = [n for n in os.listdir(folder) if self.link(f"{folder}/{n}").startswith("/dev/dri/")]
            for n in self.fds[pid]:
                try:
                    info = dict(x.split(":", 1) for x in read(f"{self.proc}/{pid}/fdinfo/{n}").splitlines() if ":" in x)
                except OSError:
                    self.fds.pop(pid)
                    break
                if info.get("drm-pdev", "").strip() == self.addresses[card]:
                    clients[info["drm-client-id"]] = int(info["drm-resident-vram0"].split()[0])
        return round(sum(clients.values()) / (1 << 20), 1)

    @staticmethod
    def link(path):
        try:
            return os.readlink(path)
        except OSError:
            return ""


class CpuEnergy:
    """The average watts of each CPU since the last call of watts(). The counter starts again at 65 kJ, that is after about 4 minutes, so call add() often."""

    def __init__(self, folder="/sys/class/powercap"):
        self.files = sorted(glob.glob(f"{folder}/intel-rapl:?/energy_uj"))
        self.limits = [int(read(p.replace("energy_uj", "max_energy_range_uj"))) for p in self.files]
        self.last, self.sums, self.began = [int(read(p)) for p in self.files], [0] * len(self.files), time.monotonic()

    def add(self):
        new = [int(read(p)) for p in self.files]
        self.sums = [s + (n - o) % limit for s, n, o, limit in zip(self.sums, new, self.last, self.limits)]
        self.last = new

    def watts(self):
        self.add()
        now = time.monotonic()
        out = [round(s / 1e6 / (now - self.began), 1) for s in self.sums]
        self.sums, self.began = [0] * len(self.files), now
        return out


class Power:
    """power-YYYY-MM.csv: the average watts of each 5 minutes. These files are not deleted."""

    def __init__(self, cfg, cards, cpu):
        self.cfg, self.cards, self.cpu, self.began, self.used, self.energy = cfg, cards, cpu, time.monotonic(), set(), {}

    def add(self, used):
        self.cpu.add()
        self.used |= set(used)

    def line(self, now):
        """The values since the last call, or None for less than half of the time."""
        cfg, cards = self.cfg, self.cards
        measured = self.counters(now) if cfg["read_cards"] else {}
        seconds, self.began = time.monotonic() - self.began, time.monotonic()
        cpu, sums, used = self.cpu.watts(), cards.sums, sorted(self.used)
        cards.sums, self.used = {}, set()
        if seconds < POWER_S / 2:
            return None
        full = now // POWER_S * POWER_S
        row = {"time_utc": f"{datetime.fromtimestamp(full, timezone.utc):%Y-%m-%dT%H:%M:%SZ}", "time_eastern": f"{datetime.fromtimestamp(full, EASTERN):%Y-%m-%d %I:%M %p %Z}"}
        watts, assumed = {}, []
        for c in range(len(cfg["cards"])) if cfg["read_cards"] else ():
            if c in measured:
                watts[c] = round(measured[c], 1)
                continue
            joules, in_use, _ = sums.get(c, (0, 0, 0))
            rest = max(0, seconds - in_use)
            watts[c] = round((joules + rest * self.idle(c)) / (in_use + rest), 1)
            if rest > 0.1 * seconds:
                assumed.append(c)
        row.update({f"card{c}_w": watts.get(c, "") for c in range(len(cfg["cards"]))})
        row.update({f"card{c}_max_w": sums[c][2] if c in sums else "" for c in range(len(cfg["cards"]))})
        row.update({f"cpu{i}_w": w for i, w in enumerate(cpu)})
        total = sum(watts.values()) + sum(cpu)
        row.update(sum_w=round(total, 1), wall_w_estimate=round((total + cfg["fixed_w"]) / cfg["supply_efficiency"]) if watts else "",
                   used_cards=" ".join(map(str, used)) if watts else "not read", assumed_cards=" ".join(map(str, assumed)))
        return row

    def counters(self, now):
        """card -> the average watts since the last read of its energy counter. One read for each card."""
        out, wakes = {}, None
        for c, pci in enumerate(self.cfg["cards"]):
            if not self.cards.holders.get(c) and self.state(c) in ("unused, low power", "in use"):
                # This read can lock the card at 42 W. So it is only for the seconds before the timer wakes the card.
                if wakes is None:
                    wakes = POWER_AT <= now % 60 < POWER_AT + 4 and self.timer_wakes_cards()
                if not wakes:
                    continue
            try:
                at, energy = time.monotonic(), int(read(glob.glob(f"{self.cards.pci}/{pci}/hwmon/hwmon*")[0] + "/energy1_input"))
            except (OSError, IndexError):
                continue
            old, self.energy[c] = self.energy.get(c), (at, energy)
            if old and energy >= old[1] and at - old[0] < 1500:  # The counter of the card starts again after 262 kJ, that is 29 minutes at 150 W.
                out[c] = (energy - old[1]) / 1e6 / (at - old[0])
        return out

    def timer_wakes_cards(self):
        if subprocess.run(["systemctl", "is-active", "-q", self.cfg["idle_timer"]]).returncode:
            return False
        if self.cfg["gpu_lock"]:
            with open(self.cfg["gpu_lock"]) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)  # The end of "with" gives it back.
                except OSError:
                    return False
        return True

    def state(self, card):
        """What the idle-power service says about the card, or None if it does not manage the card."""
        try:
            return read(self.cfg["low_power_state"].format(card))
        except OSError:
            return None

    def idle(self, card):
        return self.cfg["low_idle_w" if self.state(card) == "unused, low power" else "idle_w"]

    def write(self, now):
        if row := self.line(now):
            path = f"{self.cfg['dir']}/power-{time.strftime('%Y-%m', time.gmtime(now))}.csv"
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                out = csv.DictWriter(f, row, lineterminator="\n")
                if new:
                    out.writeheader()
                out.writerow(row)


class System:
    def __init__(self, health):
        self.health, self.cpu = health, CpuEnergy()

    def sample(self, now):
        line = {"t": round(now, 1), "health": self.ask(), "cpu_w": self.cpu.watts()}
        temps = [int(read(p)) // 1000 for p in glob.glob("/sys/bus/pci/drivers/k10temp/*/hwmon/hwmon*/temp1_input")]
        line["cpu_c"] = max(temps, default=None)
        line["ram_free_gib"] = round(int(re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo"))[1]) / (1 << 20), 1)
        line["ram_errors"] = {k: sum(int(read(p)) for p in glob.glob(f"/sys/devices/system/edac/mc/mc*/{k}_count")) for k in ("ce", "ue")}
        line["net"] = {}
        for path in glob.glob("/sys/class/net/*/device"):
            path = os.path.dirname(path)
            state = read(f"{path}/operstate")
            try:
                speed = int(read(f"{path}/speed")) if state == "up" else None
            except OSError:  # Wi-Fi has no speed file that can be read.
                speed = None
            line["net"][os.path.basename(path)] = f"{state} {speed}" if speed else state
        return line

    def ask(self):
        began = time.monotonic()
        try:
            with urllib.request.urlopen(self.health, timeout=4) as r:
                ok, why = r.status == 200, r.status
        except OSError as e:
            ok, why = False, str(getattr(e, "reason", e))
        return {"ok": ok, "ms": round(1000 * (time.monotonic() - began)), **({} if ok else {"why": why})}


class Journal:
    """Follows the journal from the last record that is in the files, so a restart loses nothing."""

    def __init__(self, cfg):
        self.cfg, self.state, self.data = cfg, f"{cfg['dir']}/state.json", b""
        self.old = json.loads(read(self.state)) if os.path.exists(self.state) else {}
        self.boot, self.more = self.old.get("boot"), False
        self.ram = self.old.get("ram", {})  # place in the RAM -> Eastern day -> corrected errors, from the first error. It is not deleted.
        start = ["--after-cursor", self.old["cursor"]] if self.old else ["--since", "24 hours ago"]
        self.process = subprocess.Popen(
            ["journalctl", "-q", "-f", "--no-tail", "-o", "json", "--output-fields=MESSAGE,_TRANSPORT,_SYSTEMD_UNIT", *start,
             "_TRANSPORT=kernel", "+", f"_SYSTEMD_UNIT={cfg['unit']}", "+", f"UNIT={cfg['unit']}", "+", f"_SYSTEMD_UNIT={cfg['idle_unit']}"],
            stdout=subprocess.PIPE)
        os.set_blocking(self.process.stdout.fileno(), False)

    def take(self):
        """The new events, and the state to save after they are in the file."""
        size = len(self.data)
        while chunk := self.process.stdout.read(1 << 20):
            self.data += chunk
        self.more = len(self.data) - size >= 1 << 15  # The pipe was nearly full: old records come now.
        if self.process.poll() is not None:
            sys.exit(f"journalctl ended with code {self.process.returncode}")  # systemd starts this program again.
        *lines, self.data = self.data.split(b"\n")
        events, state = [], None
        for line in lines:
            r = json.loads(line)
            if self.boot and r["_BOOT_ID"] != self.boot:
                events.append({"t": int(r["__REALTIME_TIMESTAMP"]) / 1e6, "kind": "computer_start"})
            self.boot = r["_BOOT_ID"]
            if e := parse(r, self.cfg["cards"], self.cfg["unit"], self.cfg["idle_unit"]):
                events.append(e)
                if e["kind"] == "ram_corrected":
                    days = self.ram.setdefault(e["who"], {})
                    day = f"{datetime.fromtimestamp(e['t'], EASTERN):%Y-%m-%d}"
                    days[day] = days.get(day, 0) + e["n"]
            state = {"cursor": r["__CURSOR"], "boot": self.boot, "ram": self.ram}
        return merge(events), state

    def save(self, state):
        with open(self.state + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(self.state + ".tmp", self.state)


def engine_words(folder, slots):
    """The last error lines of the log of an engine that ended. The next load writes over that log."""
    try:
        lines = read(f"{folder}/replica_{'-'.join(re.findall(r'[0-9]+', slots))}.log").splitlines()[-200:]
    except OSError:
        return []
    return [x[:200] for x in lines if re.search(r"^(server|engine|terminate|what\(\)|Assert|Segm|Abort).*(error|lost|terminate|assert|abort|fault|fail|memory|reset)", x, re.I)][-5:]


def collect(cfg):
    files, cards, system, journal = Files(cfg), Cards(cfg["cards"]), System(cfg["health"]), Journal(cfg)
    wait = selectors.DefaultSelector()
    wait.register(journal.process.stdout, selectors.EVENT_READ)
    power, tick = Power(cfg, cards, CpuEnergy()), int(time.time() // CARD_S)
    while True:
        if wait.select(max(0, (tick + 1) * CARD_S - time.time())):
            if not journal.more:
                time.sleep(0.5)  # A fault often brings many lines. Take them together.
            events, state = journal.take()
            for e in events:
                if e["kind"] == "engine_crash" and "slots" in e and cfg["engine_logs"]:
                    e["engine_log"] = engine_words(cfg["engine_logs"], e["slots"])
            files.write("events", events)
            if state:
                journal.save(state)
        now, old, tick = time.time(), tick, int(time.time() // CARD_S)
        if tick == old:
            continue
        lines, used, events = cards.sample(now) if cfg["read_cards"] else ([], None, [])
        files.write("cards", lines)
        files.write("events", events)
        power.add(used or ())

        def full(seconds, after=0):
            return (tick * CARD_S - after) // seconds != (old * CARD_S - after) // seconds
        if full(POWER_S, POWER_AT) and not files.paused:
            power.write(now)
        if full(SYSTEM_S):
            files.clean()
            files.write("system", [{**system.sample(now), "used_cards": used, "disk_free_gb": round(shutil.disk_usage(files.dir).free / 1e9)}])


# ---- The report

def lines_of(folder, kind, start):
    """The saved lines of one kind from `start`, in the order of the files."""
    for path in sorted(glob.glob(f"{folder}/{kind}-????-??-??.jsonl*")):
        day = datetime.strptime(re.search(r"\d{4}-\d\d-\d\d", path)[0], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        if day + 86400 + 60 < start or path.endswith(".tmp"):
            continue
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
            for line in f:
                try:
                    x = json.loads(line)
                except ValueError:  # A line that a stop of the computer cut.
                    continue
                if x["t"] >= start:
                    yield x


def expected_speed(cfg, models, model, streams):
    """Tokens/s that one of `streams` normal chats gets, or None if no value is known.

    The table of models.json comes from test prompts, where the drafter guesses more. So it gives only the ratio between 1 stream and more streams."""
    name, _, variant = model.partition(":")
    speed = (models.get(name, {}).get("variants") or {}).get(variant, {}).get("speed") or {}
    chat, table = speed.get("normal_chat") or cfg["normal_chat"].get(name), speed.get("streams")
    if not chat or not table:
        return chat if streams < 1.5 else None
    points = sorted((int(k), v) for k, v in table.items())
    total = points[-1][1]
    for (n0, v0), (n1, v1) in zip(points, points[1:]):
        if streams <= n1:
            total = v0 + (v1 - v0) * (max(streams, n0) - n0) / (n1 - n0)
            break
    return chat * total / points[0][1] / max(streams, 1)


def streams_of(r, requests):
    """The average number of requests that wrote an answer on the same slot during the answer of r."""
    def span(x):
        return x["t"] - x["answer"] / x["answer_tok_s"], x["t"]
    a, b = span(r)
    return sum(max(0, min(b, d) - max(a, c)) / (b - a) for x in requests if x["model"] == r["model"] and x["slot"] == r["slot"] for c, d in [span(x)])


def report(cfg, hours, last, now=None):
    now = now or time.time()
    start = now - hours * 3600
    events = sorted(lines_of(cfg["dir"], "events", start), key=lambda e: e["t"])
    system = sorted(lines_of(cfg["dir"], "system", start), key=lambda e: e["t"])
    models = json.loads(read(cfg["models"]))["models"] if cfg["models"] else {}
    found = {}

    def add(kind, detail, e, at=None, n=1, last=None, better=False):
        """Count a problem. The example is its newest case, or the case with better=True. `at`: the time for the state of the cards."""
        rank, cause = PROBLEMS[kind]
        p = found.setdefault((kind, detail), {"kind": kind, "rank": rank, "cause": f"{cause}: {detail}" if detail else cause, "count": 0, "first": e["t"], "last": 0, "worst": False})
        p["count"] += n
        p["last"] = max(p["last"], last or e["t"])
        if better or not p["worst"]:
            p.update(example=e, at=at or e["t"], worst=better)

    requests = [e for e in events if e["kind"] == "request"]
    timed = [r for r in requests if (r.get("answer_tok_s") or 0) > 0 and r.get("answer", 0) >= 50 and "slot" in r]
    refused, slowest, waits = {}, {}, {}
    for r in requests:
        status, end = r.get("status") or 0, r.get("end")
        why = r.get("err") or (end if end not in ("ok", None) else "the server did not log the cause")
        if status >= 500:
            add("http_5xx", f"{status} {why}", r)
        elif status >= 400:
            refused.setdefault((status, why), []).append(r)
        elif end == "client_left":
            add("client_left", r["model"], r)
        elif end not in ("ok", None):
            add("stream_stopped", why, r)
        if r.get("wait_ms", 0) > cfg["long_wait_s"] * 1000:
            add("long_wait", f"a request for {r['model']}", r)
        if r.get("store_miss"):
            add("store_miss", r["model"], r)
    for (status, why), rs in refused.items():
        for r in rs:
            add("many_4xx" if len(rs) >= 10 else "http_4xx", f"{status} {why}", r)
    for r in timed:
        if r["answer"] < 200:  # The speed of a short answer says little.
            continue
        n = max(1, r.get("streams") or streams_of(r, timed))
        want = expected_speed(cfg, models, r["model"], n)
        if want and r["answer_tok_s"] < cfg["slow_share"] * want:
            share = r["answer_tok_s"] / want
            worst = share < slowest.get(r["model"], 9)
            slowest[r["model"]] = min(share, slowest.get(r["model"], 9))
            add("slow", r["model"], {**r, "text": f"expected {want:.0f} tok/s for a normal chat with {n:.1f} requests at a time"}, r["t"] - r["answer"] / r["answer_tok_s"] / 2, better=worst)
    for e in events:
        kind = e["kind"]
        if kind in LOG_FAULTS:
            words = {"server_exception": ("cause",), "card_reset": ()}.get(kind, ("model", "who"))
            detail, n = ", ".join(str(e[k]) for k in words if k in e), e.get("n", 1)
            add(kind, detail, e, n=n, last=e.get("last"))
            if "card" in e:
                per_card = found[kind, detail].setdefault("per_card", {})
                per_card[str(e["card"])] = per_card.get(str(e["card"]), 0) + n
        elif kind == "load_ready" and e["seconds"] and int(e["seconds"]) > cfg["slow_load_s"]:
            add("slow_load", e["model"], e)
        elif kind == "load_wait":
            waits[e["model"]] = e
        if kind == "service_start":
            waits.clear()
        if kind in ("load_start", "load_failed") and (w := waits.pop(e["model"], None)) and cfg["long_wait_s"] < e["t"] - w["t"] < 1300:
            # The server ends a wait after 1,200 s, and it does not log a wait that a user cancels.
            add("long_wait", f"a load of {e['model']}", {**w, "text": f"waited {e['t'] - w['t']:.0f} s"})
    state = f"{cfg['dir']}/state.json"
    for place, days in (json.loads(read(state)).get("ram", {}) if os.path.exists(state) else {}).items():
        if p := found.get(("ram_corrected", place)):
            errors = [(e["t"], e["n"]) for e in events if e["kind"] == "ram_corrected" and e["who"] == place]
            p["per_day"], p["total"] = days, sum(days.values())
            if any(sum(n for t, n in errors if a <= t < a + 86400) >= 3 for a, _ in errors):
                p["kind"], (p["rank"], cause) = "ram_warning", PROBLEMS["ram_warning"]
                p["cause"] = f"{cause}: {place}"
    for s in system:
        if not s["health"]["ok"]:
            add("health", str(s["health"].get("why")), s)
    for a, b in zip(system, system[1:] + [{"t": now}]):
        if b["t"] - a["t"] > 3 * SYSTEM_S:
            add("log_gap", "", {"t": a["t"], "text": f"no data for {(b['t'] - a['t']) / 60:.0f} minutes"}, last=b["t"])
    if os.path.exists(f"{cfg['dir']}/paused.json"):
        p = json.loads(read(f"{cfg['dir']}/paused.json"))
        add("log_paused", "it does not write now", {"t": p["t"], "text": p["why"]}, last=now)
    peaks = {}
    for c in lines_of(cfg["dir"], "cards", start):
        for part, key in (("core", "core_c"), ("memory", "mem_c")):
            if c[key] >= cfg["hot_c"]:
                worst = c[key] > peaks.get((c["card"], part), 0)
                peaks[c["card"], part] = max(c[key], peaks.get((c["card"], part), 0))
                add("hot", f"card {c['card']}, {part}", {"t": c["t"], "text": f"{c[key]} C"}, better=worst)
        if c["cap"] != cfg["cap_w"]:
            add("cap", f"card {c['card']}, {c['cap']} W", {"t": c["t"]})
    problems = sorted(found.values(), key=lambda p: (-p["rank"], -p["count"]))
    shown = [{**r, "at": r["t"] - (r["answer"] / r["answer_tok_s"] / 2 if r.get("answer") and r.get("answer_tok_s") else 0)} for r in requests[-last:]] if last else []
    add_cards(cfg, start, system, problems + shown)
    speeds = {}
    for r in timed:
        speeds.setdefault(r["model"], []).append(r["answer_tok_s"])
    faults = [p for p in problems if p["kind"] in LOG_FAULTS and p["kind"] not in ("service_start", "service_stop", "network_up", "computer_start")]
    return {"from": start, "to": now, "requests": len(requests),
            "errors": sum((r.get("status") or 0) >= 400 or r.get("end") not in ("ok", None, "client_left") for r in requests),
            "tok_s": {m: round(sum(v) / len(v), 1) for m, v in sorted(speeds.items())},
            "restarts": sum(e["kind"] == "service_start" for e in events), "computer_starts": sum(e["kind"] == "computer_start" for e in events),
            "faults": sum(p["count"] for p in faults), "refused_logged": cfg.get("refused_logged", True),
            "power": next(iter(power_days(cfg, start, now, whole=True)), None),
            "log_since": system[0]["t"] if system else None, "log_until": system[-1]["t"] if system else None,
            "problems": [{k: v for k, v in p.items() if k not in ("worst", "at")} for p in problems],
            "last_requests": [{k: v for k, v in r.items() if k not in ("kind", "at")} for r in shown]}


def power_days(cfg, start, now, whole=False):
    """The power of each Eastern day from `start`, or with whole=True of the full time as one entry."""
    days = {}
    for path in sorted(glob.glob(f"{cfg['dir']}/power-????-??.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    t = datetime.strptime(row["time_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
                    cpu = sum(float(v) for k, v in row.items() if re.fullmatch(r"cpu\d+_w", k))
                    wall = float(row["wall_w_estimate"]) if row["wall_w_estimate"] else None
                except (ValueError, TypeError):  # A line that a stop of the computer cut.
                    continue
                if start < t <= now:  # The time is the end of the 5 minutes.
                    day = "all" if whole else f"{datetime.fromtimestamp(t - POWER_S / 2, EASTERN):%Y-%m-%d}"
                    days.setdefault(day, []).append((cpu, wall, row["used_cards"]))
    out = []
    for day, rows in sorted(days.items()):
        walls, hour = [w for _, w, _ in rows if w is not None], 3600 / POWER_S
        out.append({"day": day, "hours": round(len(rows) / hour, 1), "cpu_average_w": round(sum(c for c, _, _ in rows) / len(rows)),
                    "average_w": round(sum(walls) / len(walls)) if walls else None, "highest_w": round(max(walls)) if walls else None,
                    "kwh": round(sum(walls) / hour / 1000, 2) if walls else None, "hours_with_card_data": round(len(walls) / hour, 1),
                    "hours_all_cards_unused": round(sum(u == "" for _, _, u in rows) / hour, 1)})
    return out


def power_text(d):
    if d["average_w"] is None:
        return f"CPUs {d['cpu_average_w']} W on average, no card data yet, {d['hours']} h of data"
    return (f"average {d['average_w']} W, highest {d['highest_w']} W, {d['kwh']} kWh in {d['hours_with_card_data']} h of data (at the wall, estimate), "
            f"all cards unused for {d['hours_all_cards_unused']} h")


def add_cards(cfg, start, system, items):
    """Give each item "cards": the state of the cards nearest to its time "at", or None if the service did not read the cards then."""
    items = sorted(items, key=lambda x: x["at"])
    times, near = [x["at"] for x in items], 2 * CARD_S
    for x in items:
        x["cards"] = {}
    for c in lines_of(cfg["dir"], "cards", start - near):
        for i in range(bisect.bisect_left(times, c["t"] - near), bisect.bisect_right(times, c["t"] + near)):
            old = items[i]["cards"].get(c["card"])
            if not old or abs(old["t"] - times[i]) > abs(c["t"] - times[i]):
                items[i]["cards"][c["card"]] = c
    alive = [s["t"] for s in system if s.get("used_cards", []) is not None]
    for x in items:
        i = bisect.bisect_left(alive, x["at"])
        if not x["cards"] and not any(abs(t - x["at"]) <= 1.5 * SYSTEM_S for t in alive[max(0, i - 1):i + 1]):
            x["cards"] = None


def watts_now(cfg):
    """The average watts of 60 s. It starts at second 15 of a minute and takes 60 to 120 s: Power.counters has the reason."""
    cards = Cards(cfg["cards"])
    power = Power(cfg, cards, CpuEnergy())

    def take():
        cards.holders = {c: cards.clients(c) for c in range(len(cfg["cards"]))}
        return power.cpu.watts(), power.counters(time.time())
    time.sleep((POWER_AT + 0.5 - time.time()) % 60)
    take()
    time.sleep(60)
    cpu, watts = take()
    return {"time": round(time.time()), "cpu_w": cpu, "card_w": {c: round(watts[c], 1) if c in watts else None for c in cards.holders}, "used_cards": [c for c, p in cards.holders.items() if p],
            "cpu_sum_w": round(sum(cpu), 1), "card_sum_w": round(sum(watts.values()), 1), "sum_w": round(sum(cpu) + sum(watts.values()), 1)}


def when(t):
    d = datetime.fromtimestamp(t, EASTERN)
    return f"{d:%b} {d.day}, {d.hour % 12 or 12}:{d:%M:%S %p %Z}"


def cards_text(cards, total):
    if cards is None:
        return ["no data, the log service did not read the cards at that time"]
    out = [f"card {c}: {x['watts'] if x['watts'] is not None else '?'} W of {x['cap']} W, {x['mhz']} MHz, core {x['core_c']} C, memory {x['mem_c']} C, "
           f"{x['mem_gib']} GiB, {', '.join(x['who'])}" for c, x in sorted(cards.items())]
    unused = [str(c) for c in range(total) if c not in cards]
    return out + ([f"not read, unused: {', '.join(unused)}"] if unused else [])


def request_text(r):
    parts = [f"{r.get('model', 'no model')}", f"HTTP {r.get('status', '?')}"]
    if r.get("err") or r.get("end") not in ("ok", None):
        parts.append(str(r.get("err") or r["end"]))
    if "prompt" in r:
        parts.append(f"{r['prompt']} prompt tokens ({r.get('cached', 0)} from the cache), {r.get('answer')} written")
    if "ttft_ms" in r:
        parts.append(f"first token after {r['ttft_ms'] / 1000:.2f} s")
    if r.get("answer_tok_s"):
        parts.append(f"{r['answer_tok_s']} tok/s")
    return ", ".join(parts + [f"{r.get('total_ms', 0) / 1000:.1f} s in total"])


def show(x, total):
    speeds = ", ".join(f"{m} {v}" for m, v in x["tok_s"].items()) or "no answers"
    starts = f", and {x['computer_starts']} of the computer" if x["computer_starts"] else ""
    out = [f"Report from {when(x['from'])} to {when(x['to'])}", "",
           f"Requests: {x['requests']}" + ("" if x["refused_logged"] else " (refused requests are not in the log yet)"), f"Errors: {x['errors']}",
           f"Average tok/s of one answer: {speeds}", f"Starts of the API service: {x['restarts']}{starts}", f"Faults: {x['faults']}",
           f"Power: {power_text(x['power']) if x['power'] else 'no data'}", ""]
    if x["log_until"] is None:
        out += ["THE LOG SERVICE WROTE NOTHING IN THIS TIME.", ""]
    elif x["log_since"] > x["from"] + 3 * SYSTEM_S:
        out += [f"The live data starts at {when(x['log_since'])}.", ""]
    out.append(f"PROBLEMS, the worst first ({len(x['problems'])})")
    for i, p in enumerate(x["problems"], 1):
        e = p["example"]
        out += ["", f"{i}. {p['cause']}", f"   {p['count']} time{'s' if p['count'] > 1 else ''}, first {when(p['first'])}, last {when(p['last'])}"]
        if "per_day" in p:
            out.append("   Each day: " + ", ".join(f"{d}: {n}" for d, n in sorted(p["per_day"].items())[-14:]) + f". Total since {min(p['per_day'])}: {p['total']}")
        if "per_card" in p:
            out.append("   " + ", ".join(f"card {c}: {n}" for c, n in sorted(p["per_card"].items())))
        example = [f"request {e['id']}: {request_text(e)}"] if e.get("kind") == "request" else []
        out.append(f"   Example: {when(e['t'])}" + "".join(f", {t}" for t in example + ([e["text"]] if e.get("text") else [])))
        out += [f"     engine: {t}" for t in e.get("engine_log", [])]
        out += [f"   Cards: {t}" if j == 0 else f"          {t}" for j, t in enumerate(cards_text(p["cards"], total))]
    if x["last_requests"]:
        out += ["", f"LAST {len(x['last_requests'])} REQUESTS, the newest first"]
        for r in reversed(x["last_requests"]):
            out += ["", f"{when(r['t'])}, request {r.get('id')}", f"   {request_text(r)}"]
            out += [f"   Cards: {t}" if j == 0 else f"          {t}" for j, t in enumerate(cards_text(r["cards"], total))]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Log service for a computer that serves models, and its report.")
    ap.add_argument("--config", default=os.path.expanduser("~/.config/core5-watch.json"))
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("collect", help="write the logs until it is stopped (the systemd unit does this)")
    r = sub.add_parser("report", help="print the problems")
    r.add_argument("--hours", type=float, default=24)
    r.add_argument("--requests", type=int, default=10, help="how many of the last requests to print")
    r.add_argument("--json", action="store_true")
    p = sub.add_parser("power", help="print the power of each day")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--json", action="store_true")
    n = sub.add_parser("watts", help="print the average watts of the next full minute (as root)")
    n.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cfg = {**CONFIG, **json.loads(read(args.config))}
    cfg["dir"] = os.path.expanduser(cfg["dir"])
    if args.command == "collect":
        return collect(cfg)
    if args.command == "watts":
        x = watts_now(cfg)
        if args.json:
            return print(json.dumps(x))
        print(f"Average of the 60 s before {when(x['time'])}")
        for i, v in enumerate(x["cpu_w"]):
            print(f"CPU {i}: {v} W")
        for c, v in x["card_w"].items():
            print(f"card {c}: " + (f"{v} W" if v is not None else "not read, because idle-power.timer is off or a program holds the lock of all cards") + ("" if c in x["used_cards"] else ", unused"))
        return print(f"CPUs {x['cpu_sum_w']} W + cards {x['card_sum_w']} W = {x['sum_w']} W")
    if args.command == "power":
        midnight = datetime.now(EASTERN).replace(hour=0, minute=0, second=0, microsecond=0)
        days = power_days(cfg, (midnight - timedelta(days=args.days - 1)).timestamp(), time.time())
        return print(json.dumps(days, indent=1) if args.json else "\n".join(f"{d['day']}: {power_text(d)}" for d in days) or "no data")
    x = report(cfg, args.hours, args.requests)
    print(json.dumps(x, indent=1) if args.json else show(x, len(cfg["cards"])))


if __name__ == "__main__":
    main()
