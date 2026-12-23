#!/usr/bin/env python3
"""The calls of API.md with real models on core5. Start it with live_api_test.sh, which holds the locks. Each step has a time limit.

four      the four models at the same time (in groups, if fewer slots are free), one chat each, and only its own cards open
busy      all loaded models answer, and a chat for one more model gets a refusal and unloads nothing
session   a second turn with cached tokens on the same slot
queue     20 streams on one copy: the last ones see their place
confirm   a load on a busy slot: refusal, confirm, the running answer ends whole, then progress. Loads Qwen4 fp8-int8-v4
models    Muse and Qwen3.8, one after the other
drafter   Qwen4 with the drafter off
copies    two copies of Qwen4, and each of two sessions stays on its slot
unload    unload with a running answer, then all, and no card is open
"""
import argparse
import glob
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run-manager")
FOUR = ["qwen4-35b:fp8-bf16", "qwen4-35b:fp8-int8", "muse-1.5:w8-bf16", "qwen38-27b:w8-bf16"]
BF16, INT8, MUSE, Q38 = FOUR
V4 = "qwen4-35b:fp8-int8-v4"
LIMITS = {"four": 420, "busy": 60, "session": 90, "queue": 120, "confirm": 240, "models": 300, "drafter": 180, "copies": 240, "unload": 120}
STORY = "Write a story of about 900 words about a lighthouse."

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--end", type=float, required=True, help="Unix time at which the servers must stop")
ap.add_argument("--steps", default=",".join(LIMITS))
ap.add_argument("--only", default="0,1,2,3", help="the slots that the test may use")
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--mock", action="store_true", help="mock engines: no card is opened")
ap.add_argument("--no-pin", action="store_true", help="with --mock: no sandbox, and no look at who holds the cards")
A = ap.parse_args()
ONLY = [int(s) for s in A.only.split(",")]
STEP_END = A.end
RESULTS = []
LOG = open(os.path.join(HERE, "live_api_results.jsonl"), "a")


class TooLate(Exception):
    pass


def left():
    s = min(STEP_END, A.end) - time.time()
    if s <= 0:
        raise TooLate("the time limit of the step is over")
    return s


def say(*a):
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    print(time.strftime("%I:%M:%S %p"), *a, flush=True)


def check(good, what, **facts):
    RESULTS.append((STEP, bool(good), what))
    say("PASS" if good else "FAIL", f"[{STEP}]", what, json.dumps(facts) if facts else "")
    LOG.write(json.dumps({"t": time.time(), "step": STEP, "pass": bool(good), "what": what, **facts}) + "\n")
    LOG.flush()
    return good


def request(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=left())
    c.request(method, path, json.dumps(body) if body is not None else None, {"Authorization": f"Bearer {KEY}"})
    return c, c.getresponse()


def call(method, path, body=None):
    c, r = request(method, path, body)
    data = json.loads(r.read())
    c.close()
    return r.status, data


def models():
    return {d["id"]: d for d in call("GET", "/v1/models")[1]["data"]}


def slots():
    return call("GET", "/manager/state")[1]["slots"]


def slot_of(model):
    return next((s["slot"] for s in slots() if s["model"] == model and s["state"] == "ready"), None)


def chat(model, text, session=None, tokens=600, **more):
    """One streamed answer: what it said, its status comments, its numbers, and whether it ended whole."""
    began = time.time()
    c, r = request("POST", "/v1/chat/completions", {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": tokens,
                                                    "session_id": session, "messages": text if isinstance(text, list) else [{"role": "user", "content": text}], **more})
    out = {"http": r.status, "text": "", "thought": 0, "comments": [], "slot": r.getheader("X-Slot"), "error": None, "whole": False}
    if r.status != 200:
        out["error"] = json.loads(r.read())["error"]
        return out
    try:
        for raw in r:
            line = raw.decode().strip()
            left()
            if line.startswith(": status "):
                out["comments"].append(json.loads(line[9:]))
            elif line == "data: [DONE]":
                out["whole"] = True
            elif line.startswith("data: "):
                d = json.loads(line[6:])
                out["error"] = d.get("error") or out["error"]
                for choice in d.get("choices", []):
                    out["text"] += choice["delta"].get("content") or ""
                    out["thought"] += len(choice["delta"].get("reasoning") or "")
                if d.get("usage"):
                    out["usage"], out["timings"] = d["usage"], d.get("timings") or {}
    finally:
        c.close()
    out["s"] = round(time.time() - began, 1)
    return out


def numbers(r):
    t, u = r.get("timings") or {}, r.get("usage") or {}
    return {"slot": r["slot"], "s": r.get("s"), "prompt": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "answer": u.get("completion_tokens"), "ttft_ms": round(t.get("ttft_ms", 0)), "answer_tok_s": round(t.get("predicted_per_second", 0), 1),
            "prompt_tok_s": round(t.get("prompt_per_second", 0)), **({"error": r["error"]} if r["error"] else {})}


def together(jobs):
    """Run these calls at the same time. A call that fails gives its exception."""
    out = [None] * len(jobs)

    def run(i, job):
        try:
            out[i] = job()
        except Exception as e:
            out[i] = e
    ts = [threading.Thread(target=run, args=x, daemon=True) for x in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join(max(0.1, left())) for t in ts]
    return out


def follow(wanted):
    """Wait until these models are ready, and show their progress. Return {model: the stages and percentages seen}."""
    seen, shown = {m: [] for m in wanted}, 0
    while True:
        now = models()
        for m in wanted:
            if p := now[m]["progress"]:
                seen[m].append((p["stage"], p["percent"]))
        if time.time() - shown > 5:
            shown = time.time()
            say("  ", ", ".join(f"{m} {now[m]['state']} {(now[m]['progress'] or {}).get('percent', '')}" for m in wanted))
        if all(now[m]["state"] not in ("loading", "stopping") for m in wanted):
            return seen, {m: now[m] for m in wanted}
        left()
        time.sleep(0.5 if A.mock else 1)


def load(model, **options):
    """Load with confirm, follow the progress, and check that the model is ready."""
    began = time.time()
    status, d = call("POST", "/manager/load", {"model": model, "confirm": True, "wait": False, **options})
    if status not in (200, 202):
        check(False, f"load {model}", http=status, answer=d)
        return False
    seen, now = follow([model])
    return check(now[model]["state"] == "ready", f"{model} is loaded", seconds=round(time.time() - began, 1), options=options,
                 progress=seen[model][:1] + seen[model][-1:], error=now[model]["last_error"])


def word(model, **more):
    r = chat(model, "Reply with the word marmalade and nothing else.", tokens=8000, **more)
    check(r["http"] == 200 and "marmalade" in r["text"].lower() and r["whole"], f"{model} answers", said=r["text"][-80:], thought_chars=r["thought"], **numbers(r))
    return r


def own_cards():
    """Each server has only the cards of its slot open."""
    nodes = subprocess.run("for d in /sys/bus/pci/drivers/xe/0000:*/drm/renderD*; do basename $d; done", shell=True, capture_output=True, text=True).stdout.split()
    for s in slots():
        if s["state"] != "ready":
            continue
        with open(f"{RUN}/replica_{s['slot']}.pid") as f:
            pid = int(f.read().split()[0])
        opened = set()
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if "renderD" in target:
                opened.add(os.path.basename(target))
        with open(f"/proc/{pid}/comm") as f:
            name = f.read().strip()
        check(opened == set(nodes[2 * s["slot"]:2 * s["slot"] + 2]), f"slot {s['slot']}: the server has only its own cards open", pid=pid, name=name, cards=sorted(opened))


def step_four():
    free = [s["slot"] for s in slots() if s["state"] in ("free", "ready")]
    say("usable slots:", free, "| not usable:", [(s["slot"], s["state"], s["note"]) for s in slots() if s["slot"] not in free])
    if not free:
        return check(False, "a slot is free")
    for i in range(0, 4, len(free)):
        group = FOUR[i:i + len(free)]
        began = time.time()
        for m in group:
            status, d = call("POST", "/manager/load", {"model": m, "wait": False, "confirm": i > 0})
            check(status in (200, 202), f"the load of {m} starts", http=status, answer=d)
        seen, now = follow(group)
        for m in group:
            check(now[m]["state"] == "ready", f"{m} is loaded", slots=now[m]["slots"], progress=seen[m][:1] + seen[m][-1:], error=now[m]["last_error"])
        say(f"{len(group)} loads at the same time took {time.time() - began:.0f} s")
        for m, r in zip(group, together([lambda m=m: chat(m, "Reply with the word marmalade and nothing else.", tokens=8000) for m in group])):
            good = isinstance(r, dict) and "marmalade" in r["text"].lower() and r["whole"]
            check(good, f"{m} answers while the others answer", **(numbers(r) if isinstance(r, dict) else {"error": repr(r)}))
        if not A.mock:
            own_cards()
        state = call("GET", "/manager/state")[1]
        for c in state["cards"]:
            say("   card", c["card"], c["model"], "| VRAM", c["vram_used_gib"], "of", c["vram_total_gib"], "GiB |", c["watts"], "W", c["watts_note"] or "")
        for s in state["slots"]:
            say("   slot", s["slot"], s["state"], s["model"], "kv", s["kv"], "unload in", s["unload_in_s"], "s")


def step_models():
    """The dense models one after the other, on a slot that the test may use."""
    for m in (MUSE, Q38):
        if load(m):
            word(m)
            if not A.mock:
                own_cards()


def step_busy():
    ready = [s["model"] for s in slots() if s["state"] == "ready"]
    if any(s["state"] == "free" for s in slots()):
        return say("NOT RUN: a slot is free, so nothing must unload")
    busy = [threading.Thread(target=lambda m=m: chat(m, STORY, tokens=700), daemon=True) for m in ready]
    [t.start() for t in busy]
    while sum(s["running"] for s in slots()) < len(ready):
        left()
        time.sleep(0.1)
    r = chat("qwen38-27b:w8-int8", "Hi", tokens=8)
    check(r["http"] == 503 and r["error"]["type"] == "slots_busy", "all models work, so a chat for one more model is refused", error=r["error"])
    check([s["model"] for s in slots()] == ready, "and nothing unloaded")
    [t.join(left()) for t in busy]


def step_session():
    model = BF16
    if slot_of(model) is None and not load(model):
        return
    talk = [{"role": "user", "content": "".join(f"Entry {i:05d}: the depot stores {i * 37 % 1009} crates.\n" for i in range(900)) + f"Run {time.time()}. Reply with OK."}]
    one = chat(model, talk, "live-s1", 2000)
    say("   first turn", numbers(one))
    talk += [{"role": "assistant", "content": one["text"]}, {"role": "user", "content": "How many crates does entry 00001 have? Reply with the number."}]
    two = chat(model, talk, "live-s1", 2000)
    n = numbers(two)
    check(two["slot"] == one["slot"] and (n["cached"] or 0) > 0.5 * n["prompt"], "the second turn uses the cache on the same slot", first=numbers(one), second=n)
    check(A.mock or "37" in two["text"], "and its answer is correct", said=two["text"][-80:])
    row = call("GET", "/manager/sessions/live-s1")[1]
    check(row["turns"] == 2 and row["model"] == model and str(row["slot"]) == two["slot"], "the session list knows it", row=row)


def step_queue():
    model = BF16
    if slot_of(model) is None and not load(model):
        return
    began = time.time()
    rs = together([lambda i=i: chat(model, f"{STORY} It is number {i}.", f"live-q{i}", 500) for i in range(20)])
    ok = [r for r in rs if isinstance(r, dict)]
    total = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in ok)
    places = [sorted({c["place"] for c in r["comments"] if c["state"] == "queued"}, reverse=True) for r in ok]
    check(len(ok) == 20 and all(r["whole"] for r in ok), "20 streams on one copy all end whole", tokens=total, tok_s=round(total / (time.time() - began)),
          bad=[repr(r)[:200] for r in rs if not isinstance(r, dict) or not r["whole"]])
    check(any(places), "the streams that waited saw their place", places=[p for p in places if p])


def step_confirm():
    if slot_of(INT8) is None and not load(INT8):
        return
    slot, got = slot_of(INT8), []
    t = threading.Thread(target=lambda: got.append(chat(INT8, STORY, tokens=2500)), daemon=True)
    t.start()
    while not slots()[slot]["running"]:
        left()
        time.sleep(0.1)
    ask = {"model": "qwen4-35b", "kv_format": "int8-v4", "slot": slot}
    status, d = call("POST", "/manager/load", ask)
    check(status == 409 and d["error"]["type"] == "confirm_needed" and d["must_unload"][0]["id"] == INT8 and d["must_unload"][0]["running"] == 1,
          "a load on a busy slot asks for confirm", http=status, must_unload=d.get("must_unload"))
    status, d = call("POST", "/manager/load", {**ask, "confirm": True, "wait": False})
    check(status == 202 and slots()[slot]["state"] in ("draining", "stopping"), "with confirm the slot drains", http=status, slot=slots()[slot]["state"])
    seen, now = follow([V4])
    t.join(left())
    check(got and got[0]["whole"], "the running answer ended whole", **(numbers(got[0]) if got else {}))
    check(now[V4]["state"] == "ready" and {"loading"} <= {s for s, _ in seen[V4]}, "then the new variant loaded, with progress", stages=sorted({s for s, _ in seen[V4]}),
          error=now[V4]["last_error"])
    word(V4)


def step_drafter():
    if load(BF16, drafter=False):
        word(BF16)
        if not A.mock:
            port = next(s["port"] for s in slots() if s["model"] == BF16)
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=left())
            c.request("GET", "/xenithium/v1/stats")
            spec = json.loads(c.getresponse().read())["spec"]
            check(not (spec or {}).get("drafter"), "the engine has no drafter", spec=spec)


def step_copies():
    if not load(BF16, slots=2):
        return
    talks = {s: "".join(f"{s} line {i}: {i * 91 % 977} boxes.\n" for i in range(600)) + "Reply with OK." for s in ("live-a", "live-b")}
    homes = {s: [] for s in talks}
    for _ in range(3):
        for (s, text), r in zip(talks.items(), together([lambda s=s, t=t: chat(BF16, t, s, 1500) for s, t in talks.items()])):
            homes[s].append((r["slot"], numbers(r)["cached"]) if isinstance(r, dict) else repr(r))
    check(all(len({h[0] for h in hs}) == 1 and all(h[1] for h in hs[1:]) for hs in homes.values()), "each session stays on its slot and finds its cache", homes=homes)
    check(len({hs[0][0] for hs in homes.values()}) == 2, "two sessions at the same time use both copies")


def step_unload():
    ready = [s for s in slots() if s["state"] == "ready"]
    if ready:
        model, got = ready[0]["model"], []
        t = threading.Thread(target=lambda: got.append(chat(model, STORY, tokens=1000)), daemon=True)
        t.start()
        while not sum(s["running"] for s in slots()):
            left()
            time.sleep(0.1)
        status, d = call("POST", "/manager/unload", {"model": model})
        check(status == 409 and d["error"]["type"] == "confirm_needed", "an unload while it answers asks for confirm", http=status)
        status, d = call("POST", "/manager/unload", {"model": model, "confirm": True})
        t.join(left())
        check(status == 200 and got and got[0]["whole"], "with confirm the answer ends whole, then the model unloads", answer=d)
    for s in ready:
        call("POST", "/manager/unload", {"slot": s["slot"], "confirm": True})
    check(not any(s["model"] for s in slots()), "all models are unloaded", slots=[s["state"] for s in slots()])


def start():
    """Start the manager from this folder with its own ports. This test already holds the locks, so the manager must not take them."""
    with open(os.path.join(HERE, "models.json")) as f:
        config = json.load(f)
    config.update(gpu_lock="", slot_locks=None, base_port=A.port + 11)
    if A.mock:
        config.update(server=[sys.executable, os.path.join(HERE, "mock_server.py")], pin=not A.no_pin)
        for s in config["models"].values():
            s.pop("server", None)
            s.update(path=HERE, env={"MOCK_LOAD_S": "4", "MOCK_TOK_S": "25", "MOCK_STORE": os.path.join(RUN, "mock-store")}, load_s=4)
    os.makedirs(RUN, exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    path = os.path.join(RUN, "live_models.json")
    with open(path, "w") as f:
        json.dump(config, f)
    log = open(os.path.join(HERE, "logs", "manager.log"), "a")
    return subprocess.Popen([os.path.join(HERE, "start_manager.sh"), path], env={**os.environ, "PORT": str(A.port)}, stdout=log, stderr=log, start_new_session=True)


def wait_up(p):
    global KEY
    while True:
        left()
        time.sleep(1)
        if p.poll() is not None:
            sys.exit("the manager did not start: see logs/manager.log")
        try:
            with open(os.environ.get("KEY_FILE") or os.path.expanduser("~/.config/asrock-llm/api.key")) as f:
                KEY = f.read().strip()
            if call("GET", "/manager/state")[0] == 200:
                break
        except OSError:
            pass
    closed = [s for s in range(4) if s not in ONLY]
    if closed:
        call("POST", "/manager/reserve", {"slots": closed, "note": "not for this test"})
    caps = [int(open(p).read()) // 10**6 for p in glob.glob("/sys/class/drm/renderD*/device/hwmon/hwmon*/power1_cap")]
    if not A.mock and (len(caps) != 8 or max(caps) > 150):
        sys.exit(f"the power limit is not 150 W on all 8 cards: {caps}")
    say("the manager runs, power limits", caps, "W, slots:", [(s["state"], s["note"]) for s in slots()])


def main():
    global STEP, STEP_END
    STEP, STEP_END = "start", time.time() + 60
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by a signal"))
    p = start()
    try:
        wait_up(p)
        for STEP in A.steps.split(","):
            STEP_END = time.time() + LIMITS[STEP]
            if A.end - time.time() < 30:
                say("NOT RUN: no time left for", STEP)
                continue
            say(f"---- {STEP}, {min(LIMITS[STEP], A.end - time.time()):.0f} s at most")
            try:
                globals()["step_" + STEP]()
            except Exception as e:
                check(False, f"the step ended early: {type(e).__name__}: {e}")
    finally:
        # SIGTERM stops the manager, and the manager stops its model servers first.
        p.terminate()
        try:
            p.wait(100)
        except subprocess.TimeoutExpired:
            say("the manager still runs, PID", p.pid)
        say("PID files left:", [f for f in os.listdir(RUN) if f.endswith(".pid")] or "none")
        bad = [r for r in RESULTS if not r[1]]
        say(f"{len(RESULTS) - len(bad)} checks passed, {len(bad)} failed:", [f"{s}: {w}" for s, _, w in bad])
    sys.exit(bool(bad))


main()
