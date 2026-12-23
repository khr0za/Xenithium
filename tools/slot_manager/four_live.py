#!/usr/bin/env python3
"""Runs on the GPU computer, from the folder of the live service. Loads a model on each of the four slots through the live API, sends one chat to each at the same time, and unloads them.
A slot that another program uses gets its model later: first the other models chat, then all four.
usage: four_live.py [LIMIT_S]. It takes the reservation of slots 2 and 3 away, and puts it back at its end, also after a failure."""
import concurrent.futures, datetime, glob, http.client, json, os, pathlib, subprocess, sys, time, zoneinfo

import catalog

KEY = pathlib.Path(catalog.key_file()).read_text().strip()
MODELS = {0: "qwen4-35b:fp8-bf16", 1: "muse-1.5:w8-bf16", 2: "qwen38-27b:w8-bf16", 3: "qwen4-35b:fp8-int8-v4"}
WORDS = {0: "Oslo", 1: "Lisbon", 2: "Madrid", 3: "Vienna"}
LAND = {0: "Norway", 1: "Portugal", 2: "Spain", 3: "Austria"}
NOTE = "cards of other work"  # If they have a note at the start, that one comes back.
BUS = ["03", "07", "25", "29", "83", "87", "a3", "a7"]
NODES = {os.path.realpath(f"/dev/dri/by-path/pci-0000:{b}:00.0-render"): i for i, b in enumerate(BUS)}
END = time.time() + int(sys.argv[1] if len(sys.argv) > 1 else 660)
failed = 0

def say(*a):
    print(datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York")).strftime("%I:%M:%S %p"), *a, flush=True)

def check(ok, *a):
    global failed
    failed += not ok
    say("PASS" if ok else "FAIL", *a)

def call(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read())

def cards_of(slot):
    """The cards that the server of this slot has open."""
    pid = int(pathlib.Path(catalog.HERE, f"run-manager/replica_{slot}.pid").read_text().split()[0])
    return sorted({NODES[t] for link in glob.glob(f"/proc/{pid}/fd/*") if (t := os.readlink(link)) in NODES})

def chat(slot):
    t = time.time()
    status, d = call("POST", "/v1/chat/completions", {
        "model": MODELS[slot], "max_tokens": 12000, **({"reasoning_effort": "low"} if "muse" in MODELS[slot] else {"thinking": False}), "messages": [
            {"role": "user", "content": f"Name the capital of {LAND[slot]} in the first line. Then write about 500 words about its history."}]})
    said = d["choices"][0]["message"] if status == 200 else {}
    text = said.get("content") or f"NO ANSWER. Its thoughts end with: {(said.get('reasoning_content') or str(d))[-200:]}"
    return slot, status, text, d.get("timings") or {}, round(t, 1), round(time.time(), 1)

def slots():
    return call("GET", "/manager/state")[1]["slots"]

def round_of(loaded):
    """One chat to each of these slots at the same time."""
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(chat, s) for s in loaded]
        time.sleep(4)
        say("during the chats:", [(c["card"], c["vram_used_gib"], c["watts"]) for c in call("GET", "/manager/state")[1]["cards"]])
        done = [j.result() for j in jobs]
    say(len(done), "chats ran at the same time for", round(min(d[5] for d in done) - max(d[4] for d in done), 1), "s")
    for s, status, text, tm, *_ in done:
        check(status == 200 and WORDS[s] in text and len(text) > 1000 and "NO ANSWER" not in text, "chat", MODELS[s], "characters:", len(text), {k: round(tm[k], 1) for k in ("ttft_ms", "predicted_n", "predicted_per_second") if k in tm}, repr(text[:50]), repr(text[-60:]))

def wait_ready(wanted, until):
    began = time.time()
    while time.time() < until:
        now = slots()
        if all(now[s]["state"] == "ready" and now[s]["model"] == MODELS[s] for s in wanted):
            say("ready:", wanted, "after", round(time.time() - began), "s")
            return True
        time.sleep(1)
    return False

mine = []
try:
    now = slots()
    busy = [s["slot"] for s in now if s["model"] or s["state"] == "external"]
    NOTE = next((s["note"] for s in now if s["state"] == "reserved"), NOTE)
    say("release", call("POST", "/manager/release", {"slots": [2, 3]})[0], "in use by others:", busy)
    first = [s for s in MODELS if s not in busy]
    for s in MODELS:  # A slot in use gets its model when the other program is done.
        status, d = call("POST", "/manager/load", {"model": MODELS[s], "slot": s, "wait": False, "wait_for_cards": True})
        mine.append(s)
        check(status == 202, "load", MODELS[s], "on slot", s, d.get("result") or d.get("error"))
    check(wait_ready(first, END - 120), len(first), "models ready")
    for s in first:
        check(cards_of(s) == [2 * s, 2 * s + 1], "slot", s, "has open only its cards:", cards_of(s))
    round_of(first)
    if busy:
        if wait_ready(list(MODELS), END - 90):
            for s in busy:
                check(cards_of(s) == [2 * s, 2 * s + 1], "slot", s, "has open only its cards:", cards_of(s))
            round_of(list(MODELS))
        else:
            say("slots", busy, "did not get free in time")
finally:
    for s in mine:
        call("POST", "/manager/cancel", {"model": MODELS[s]})
        with_model = next(x for x in slots() if x["slot"] == s)["model"]
        if with_model == MODELS[s]:
            say("unload", s, call("POST", "/manager/unload", {"slot": s, "confirm": True})[1].get("result"))
    say("reserve", call("POST", "/manager/reserve", {"slots": [2, 3], "note": NOTE})[0])
    left = slots()
    check([s["state"] for s in left[2:]] == ["reserved"] * 2 and not any(s["model"] for s in left), "at the end:", [(s["slot"], s["state"]) for s in left])
    faults = subprocess.run("sudo journalctl -k --since '-12min' --no-pager -o cat | grep -iE 'xe .*(fault|reset|hang|timed out)' | tail -3", shell=True, capture_output=True, text=True).stdout.strip()
    check(not faults, "kernel log without a card fault", faults)
    say("END, failed checks:", failed)
sys.exit(1 if failed else 0)
