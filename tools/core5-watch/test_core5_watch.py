"""python3 -m unittest test_core5_watch.py   The log lines are recorded lines of the server and of the kernel, without addresses and serial numbers."""
import gzip, json, os, tempfile, time, unittest
import core5_watch as w

CARDS = ["0000:03:00.0", "0000:07:00.0", "0000:a7:00.0"]
T0 = 1798040000  # Dec 23, 10:33:20 AM EST

KERNEL = """\
xe 0000:a7:00.0: [drm] Tile0: GT0: Timedout job: seqno=971, lrc_seqno=971, guc_id=10, flags=0x20 in python [1004130]
xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=rcs, logical_mask: 0x1, guc_id=8, state=0x3
xe 0000:07:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EINVAL
xe 0000:07:00.0: [drm] Tile0: GT0: Using GuC firmware from xe/bmg_guc_70.bin version 70.58.0
ixgbe 0000:22:00.0 enp34s0f0: NIC Link is Down
ixgbe 0000:22:00.0 enp34s0f0: NIC Link is Up 1 Gbps, Flow Control: RX/TX
ata1: SATA link down (SStatus 0 SControl 300)
[Hardware Error]: Corrected error, no action required.
[Hardware Error]: CPU:50 (19:1:1) MC18_STATUS[Over|CE|MiscV|AddrV|-|-|SyndV|CECC|-|-|-]: 0xdc2040000000011b
EDAC MC1: 1 CE on mc#1csrow#0channel#5 (csrow:0 channel:5 page:0x119db1d9 offset:0x480 grain:64 syndrome:0x800)
[Hardware Error]: CPU:3 (19:1:1) MC5_STATUS[-|UE|MiscV|AddrV|PCC|-|SyndV|-|-|-|-]: 0xbea0000000000108
Out of memory: Killed process 4242 (python3) total-vm:1kB, anon-rss:1kB
acpi PNP0A08:00: _OSC: platform does not support [AER LTR DPC]""".splitlines()

SERVER = """\
2026-12-23T17:16:20Z load of qwen4-35b:fp8-bf16 waits for cards
2026-12-23T17:18:38Z loading qwen4-35b:fp8-bf16 on slots [1] (PID 3800384, port 8012)
2026-12-23T17:19:40Z ready qwen4-35b:fp8-bf16 on slots [1] after 62 s
2026-12-23T17:23:15Z request id=a3cb model=muse-1.5:w8-bf16 session=check-speed-0 slot=1 status=200 wait_ms=0 prompt=178 cached=0 cache_source=none answer=1200 ttft_ms=168 prompt_tok_s=1188 answer_tok_s=37.3 end=ok total_ms=32312
2026-12-23T13:45:13Z request id=7fb9 model=muse-1.5:w8-bf16 slot=0 status=400 wait_ms=0 total_ms=1
2026-12-23T12:28:45Z request id=8ec3 model=qwen4-35b:fp8-bf16 session=chat-b6 status=200 end=client_left total_ms=39182
load of muse-1.5:w8-bf16: another program holds slot1.lock
qwen4-35b:fp8-bf16 on slots [0] exited with code -6
KeyError: 'the text of a chat'
asrock-llm.service: Main process exited, code=killed, status=9/KILL
Started asrock-llm.service - Local LLM slot manager (OpenAI API on port 8000).""".splitlines()

# Not recorded: written after the code of the server's next version.
NEW = """\
request id=n1 model=no-such-model status=400 end=unknown_model total_ms=1
request id=n2 model=qwen4-35b:fp8-bf16 session=s slot=1 status=200 wait_ms=0 prompt=9000 cached=0 cache_source=none store_miss=1 streams=4 answer=400 answer_tok_s=150 end=ok total_ms=9000
request id=n3 model=qwen4-35b:fp8-bf16 slot=1 status=500 err=InternalServerError text=secret total_ms=5""".splitlines()


def record(text, t, kernel=False):
    return {"MESSAGE": text, "__REALTIME_TIMESTAMP": str(int(t * 1e6)), **({"_TRANSPORT": "kernel"} if kernel else {"_SYSTEMD_UNIT": "asrock-llm.service"})}


def events(lines, kernel=False, step=1.0):
    out = [w.parse(record(x, T0 + i * step, kernel), CARDS, "asrock-llm.service", "idle-power.service") for i, x in enumerate(lines)]
    return [e for e in out if e]


class Rules(unittest.TestCase):
    def test_kernel_lines(self):
        got = [(e["kind"], e.get("card"), e.get("who")) for e in events(KERNEL, True)]
        self.assertEqual(got, [("card_timeout", 2, "python"), ("card_reset", 0, "rcs"), ("card_memory_fault", 1, None), ("network_down", None, "enp34s0f0"),
                               ("network_up", None, "enp34s0f0"), ("ram_corrected", None, "mc#1csrow#0channel#5"), ("machine_check", None, None),
                               ("out_of_memory", None, "python3")])

    def test_server_lines(self):
        got = events(SERVER)
        self.assertEqual([e["kind"] for e in got], ["load_wait", "load_start", "load_ready", "request", "request", "request", "load_failed", "engine_crash",
                                                    "server_exception", "service_crash", "service_start"])
        self.assertEqual((got[3]["answer"], got[3]["answer_tok_s"], got[3]["slot"]), (1200, 37.3, 1))

    def test_no_session_name_and_no_unknown_text_in_the_logs(self):
        saved = json.dumps(events(SERVER + NEW))
        for word in ("check-speed-0", "chat-b6", "the text of a chat", "secret"):
            self.assertNotIn(word, saved)

    def test_lines_of_the_next_server(self):
        got = events(["request id=r1 status=401 end=authentication_error total_ms=0",
                      "request id=r2 model=muse-1.5:w8-bf16 session=0a1b2c3d4e5f slot=1 streams=2 status=200 wait_ms=0 err=ServerError end=engine_error total_ms=900",
                      "card 3: the power limit was 275 W, set to 150 W"])
        self.assertEqual([got[0].get("model"), got[1]["session"], got[1]["err"], got[1]["streams"]], [None, "0a1b2c3d4e5f", "ServerError", 2])
        self.assertEqual((got[2]["kind"], got[2]["card"]), ("power_limit", 3))

    def test_many_equal_lines_become_one_event(self):
        got = w.merge(events([KERNEL[2]] * 1000 + [KERNEL[0]], True, 0.001) + events([SERVER[10]] * 2))
        self.assertEqual([(e["kind"], e.get("n", 1)) for e in got], [("card_memory_fault", 1000), ("card_timeout", 1), ("service_start", 1), ("service_start", 1)])


class UnusedCards(unittest.TestCase):
    def test_reads_sensors_only_of_a_card_that_stays_open(self):
        head = "             command  tgid dev master a   uid      magic   name   id\n"
        row = "         Web Content {} 134   n    n  1000          0    <unset>   326474\n"
        with tempfile.TemporaryDirectory() as d:
            def put(path, text):
                os.makedirs(os.path.dirname(f"{d}/{path}"), exist_ok=True)
                with open(f"{d}/{path}", "w") as f:
                    f.write(text)
            for pci in CARDS:
                put(f"dri/{pci}/clients", head)
                for name, label, value in (("energy1", "card", 5000000), ("energy2", "pkg", 1), ("temp2", "pkg", 65000), ("temp3", "vram", 70000)):
                    put(f"pci/{pci}/hwmon/hwmon7/{name}_label", label)
                    put(f"pci/{pci}/hwmon/hwmon7/{name}_input", str(value))
                put(f"pci/{pci}/hwmon/hwmon7/power1_cap", "150000000")
                put(f"pci/{pci}/tile0/gt0/freq0/act_freq", "1267")
            put("proc/77/environ", "A=1\0XEN_SERVED_NAME=qwen4-35b:fp8-bf16\0")
            put("proc/77/fdinfo/5", f"drm-client-id:\t9\ndrm-pdev:\t{CARDS[1]}\ndrm-resident-vram0:\t2097152 KiB\n")
            os.makedirs(f"{d}/proc/77/fd")
            os.symlink("/dev/dri/renderD129", f"{d}/proc/77/fd/5")
            cards, seen, real = w.Cards(CARDS, f"{d}/dri", f"{d}/pci", f"{d}/proc"), [], w.read
            w.read = lambda p: (seen.append(p), real(p))[1]
            try:
                def sample():
                    seen.clear()
                    lines, used, _ = cards.sample(T0)
                    return lines, used, {p.split("/pci/")[1][:12] for p in seen if "/pci/" in p}
                self.assertEqual(sample(), ([], [], set()))
                put(f"dri/{CARDS[1]}/clients", head + row.format(77))
                self.assertEqual(sample(), ([], [1], set()))  # A program that opens all cards for a moment causes no read.
                lines, used, touched = sample()
                self.assertEqual((used, touched), ([1], {CARDS[1]}))
                self.assertEqual({k: v for k, v in lines[0].items() if k != "t"}, {"card": 1, "watts": None, "cap": 150, "mhz": 1267, "core_c": 65, "mem_c": 70,
                                                                                 "mem_gib": 2.0, "who": ["qwen4-35b:fp8-bf16"]})
                self.assertEqual(sample()[0][0]["watts"], 0)
                put(f"dri/{CARDS[1]}/clients", head)
                self.assertEqual(sample(), ([], [], set()))  # No last read after the program closed the card.
            finally:
                w.read = real


class Report(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        speed = {"variants": {"fp8-bf16": {"speed": {"normal_chat": 235, "streams": {"1": 282, "4": 1200}}}, "w8-bf16": {"speed": {"streams": {"1": 56, "4": 188}}}}}
        with open(f"{tmp.name}/models.json", "w") as f:
            json.dump({"models": {"qwen4-35b": speed, "muse-1.5": speed}}, f)
        self.cfg = {**w.CONFIG, "dir": tmp.name, "cards": CARDS, "models": f"{tmp.name}/models.json"}

    def save(self, kind, lines, compress=False):
        path = f"{self.cfg['dir']}/{kind}-2026-12-23.jsonl"
        with (gzip.open(path + ".gz", "wt") if compress else open(path, "w")) as f:
            f.write("".join(json.dumps(x) + "\n" for x in lines) + '{"t": 17980')  # The last line was cut.

    def card(self, t, **more):
        return {"t": t, "card": 1, "watts": 120.5, "cap": 150, "mhz": 2400, "core_c": 65, "mem_c": 70, "mem_gib": 27.9, "who": ["qwen4-35b:fp8-bf16"], **more}

    def make(self, compress=False):
        self.save("events", events(KERNEL, True) + events(SERVER, step=100) + [{**e, "t": T0 + 2000 + i} for i, e in enumerate(events(NEW))], compress)
        self.save("system", [{"t": T0 + 60 * i, "health": {"ok": i != 5, "ms": 2, **({"why": "refused"} if i == 5 else {})}} for i in range(40)], compress)
        self.save("cards", [self.card(T0 + 5 * i, mem_c=88 if i == 9 else 70, cap=200 if i > 470 else 150) for i in range(480)], compress)
        return w.report(self.cfg, 1, 10, T0 + 2400)

    def test_problems(self):
        x = self.make()
        got = {p["kind"]: p for p in x["problems"]}
        for kind in ("machine_check", "out_of_memory", "service_crash", "engine_crash", "health", "http_5xx", "server_exception", "load_failed", "card_timeout",
                     "card_reset", "hot", "cap", "ram_corrected", "store_miss", "slow", "slow_load", "long_wait", "network_down", "http_4xx", "client_left"):
            self.assertIn(kind, got)
        self.assertNotIn("log_gap", got)
        ranks = [p["rank"] for p in x["problems"]]
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertEqual((x["requests"], x["errors"], x["restarts"]), (6, 3, 1))
        self.assertIn("expected 250 tok/s for a normal chat with 4.0 requests", next(p for p in x["problems"] if p["cause"].endswith("slower than a normal chat: qwen4-35b:fp8-bf16"))["example"]["text"])

    def test_failed_request_and_card_state(self):
        text = w.show(self.make(), len(CARDS))
        part = text[text.index("400 unknown_model"):].split("\n\n")[0]
        for words in ("request n1", "no-such-model", "11:06:40 AM EST", "card 1: 120.5 W of 150 W, 2400 MHz", "not read, unused: 0, 2"):
            self.assertIn(words, part)

    def test_normal_chat_speed(self):
        table = json.loads(w.read(self.cfg["models"]))["models"]
        self.assertEqual(w.expected_speed(self.cfg, table, "muse-1.5:w8-bf16", 1), 38)  # Not in the table of the test, so from the settings.
        self.assertEqual(w.expected_speed(self.cfg, table, "muse-1.5:w8-int8", 1), 38)
        self.assertIsNone(w.expected_speed(self.cfg, table, "muse-1.5:w8-int8", 4))

    def test_three_ram_errors_in_a_day_are_a_warning(self):
        place = "mc#1csrow#0channel#5"
        with open(f"{self.cfg['dir']}/state.json", "w") as f:
            json.dump({"ram": {place: {"2026-12-01": 2, "2026-12-23": 3}}}, f)
        for lines, kind in ((2, "ram_corrected"), (3, "ram_warning")):
            self.save("events", events([KERNEL[9]] * lines, True, 100))
            x = w.report(self.cfg, 1, 0, T0 + 2400)
            self.assertEqual([p["kind"] for p in x["problems"] if p["kind"].startswith("ram")], [kind])
        self.assertIn(f"{place}\n   3 times", w.show(x, 3))
        self.assertIn("2026-12-01: 2, 2026-12-23: 3. Total since 2026-12-01: 5", w.show(x, 3))

    def test_compressed_files_give_the_same_report(self):
        plain = self.make()
        for kind in ("events", "system", "cards"):
            os.remove(f"{self.cfg['dir']}/{kind}-2026-12-23.jsonl")
        self.assertEqual(self.make(compress=True), plain)

    def test_a_time_without_the_service_is_a_problem(self):
        self.save("system", [{"t": T0 + s, "health": {"ok": True, "ms": 1}} for s in (0, 60, 1200, 1260)])
        gap = w.report(self.cfg, 1, 10, T0 + 1300)["problems"]
        self.assertEqual([(p["kind"], p["count"], p["example"]["text"]) for p in gap], [("log_gap", 1, "no data for 19 minutes")])


class PowerLog(unittest.TestCase):
    def test_average_of_used_and_unused_cards(self):
        with tempfile.TemporaryDirectory() as d:
            for i, energy in enumerate((65_000_000_000, 0)):
                os.makedirs(f"{d}/intel-rapl:{i}")
                for name, value in (("energy_uj", energy), ("max_energy_range_uj", 65_532_610_987)):
                    with open(f"{d}/intel-rapl:{i}/{name}", "w") as f:
                        f.write(str(value))
            with open(f"{d}/state.2", "w") as f:
                f.write("unused, low power\n")
            cfg = {**w.CONFIG, "dir": d, "cards": CARDS, "low_power_state": d + "/state.{}"}
            power = w.Power(cfg, w.Cards(CARDS, pci=d), w.CpuEnergy(d))
            for i, energy in enumerate((29_467_389_013, 15_000_000_000)):  # CPU 0 used 30 kJ and its counter started again. CPU 1 used 15 kJ.
                with open(f"{d}/intel-rapl:{i}/energy_uj", "w") as f:
                    f.write(str(energy))
            power.began -= 300
            power.cpu.began -= 300
            power.cards.sums[1] = (15000, 100, 151.2)  # Card 1: 150 W for 100 s of the 300 s.
            power.add([1])
            t = T0 + 1000
            power.write(t)
            row = w.read(f"{d}/power-2026-12.csv").splitlines()[1].split(",")
            self.assertEqual(row[:2], ["2026-12-23T15:50:00Z", "2026-12-23 10:50 AM EST"])
            self.assertEqual(list(map(float, row[2:5])), [41, 77.3, 6])
            self.assertEqual(row[5:8], ["", "151.2", ""])
            self.assertEqual([round(float(x)) for x in row[8:11]], [100, 50, 274])
            self.assertEqual(row[11:], [str(round((274.3 + 150) / 0.92)), "1", "0 1 2"])
            day = w.power_days(cfg, t - 3600, t)[0]
            self.assertEqual((day["day"], day["average_w"], day["hours_all_cards_unused"]), ("2026-12-23", 461, 0))
            files = w.Files({**cfg, "min_free_gb": 0})
            files.clean()
            self.assertTrue(os.path.exists(f"{d}/power-2026-12.csv"))


    def test_reads_an_unused_card_only_before_the_timer_wakes_it(self):
        with tempfile.TemporaryDirectory() as d:
            for pci in CARDS:
                os.makedirs(f"{d}/{pci}/hwmon/hwmon7")
            for card, state in ((0, "unused, low power"), (1, "off, old values are back")):
                with open(f"{d}/state.{card}", "w") as f:
                    f.write(state)
            cards = w.Cards(CARDS, pci=d)
            power = w.Power({**w.CONFIG, "cards": CARDS, "low_power_state": d + "/state.{}"}, cards, None)

            def counters(second, timer, joules, seconds):
                for pci in CARDS:
                    with open(f"{d}/{pci}/hwmon/hwmon7/energy1_input", "w") as f:
                        f.write(str(joules * 1000000))
                power.timer_wakes_cards = lambda: timer
                power.energy = {c: (at - seconds, e) for c, (at, e) in power.energy.items()}
                return {c: round(x) for c, x in power.counters(T0 // 60 * 60 + second).items()}
            self.assertEqual(counters(15, True, 1000, 0), {})
            self.assertEqual(counters(15, True, 2800, 300), {0: 6, 1: 6, 2: 6})
            self.assertEqual(counters(30, True, 4600, 300), {1: 6, 2: 6})  # Card 0 is asleep, and the timer already came.
            self.assertEqual(counters(15, False, 6400, 300), {1: 6, 2: 6})
            self.assertEqual(counters(15, True, 8200, 300), {0: 6, 1: 6, 2: 6})  # The difference covers the full 15 minutes.
            self.assertEqual(counters(15, True, 9000, 1600), {})  # Too long: the counter of the card can start again.


class Limits(unittest.TestCase):
    def test_old_files_and_a_full_disk(self):
        day = lambda n: time.strftime("%Y-%m-%d", time.gmtime(time.time() - n * 86400))
        with tempfile.TemporaryDirectory() as d:
            for n in (0, 1, 20):
                with open(f"{d}/cards-{day(n)}.jsonl", "w") as f:
                    f.write('{"t":1}\n')
            cfg = {**w.CONFIG, "dir": d, "min_free_gb": 0}
            files = w.Files(cfg)
            self.assertEqual(sorted(os.listdir(d)), [f"cards-{day(1)}.jsonl.gz", f"cards-{day(0)}.jsonl"])
            cfg["min_free_gb"] = 10**9
            files.clean()
            files.write("system", [{"t": 1}])
            self.assertEqual([n for n in os.listdir(d) if n.startswith("system")], [])
            self.assertIn("does not write now", str(w.report(cfg, 1, 0)["problems"]))
            cfg["min_free_gb"] = 0
            files.clean()
            self.assertIn("log_paused", w.read(f"{d}/events-{day(0)}.jsonl"))


if __name__ == "__main__":
    unittest.main()
