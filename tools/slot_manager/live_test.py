#!/usr/bin/env python3
"""Live tests of the slot manager. Run on ANOTHER computer than core5. Each step holds gpu.lock on core5 for 10 minutes at most (--hold).

  live_test.py idle            load on request, two models at the same time, idle unload, watts before and after (the goal)
  live_test.py pair44          Qwen4 on one socket and Muse on the other
  live_test.py four            16 Qwen4 streams, which must start 4 pairs
  live_test.py crash           kill the manager while a model is loaded: stop_dp4.sh, which the service runs first, must stop the server
  live_test.py refuse          200 requests without a correct key, and other early errors. No model loads, so it takes no lock
  live_test.py context MODEL N one request of about N tokens, with the model's context set to N + 8192, then the idle unload
"""
import argparse, http.client, json, math, os, re, shlex, subprocess, sys, threading, time
from collections import Counter

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("step", choices=["idle", "pair44", "four", "context", "refuse", "crash"])
ap.add_argument("rest", nargs="*")
ap.add_argument("--ssh", default="agents@core5", help="core5 for ssh")
ap.add_argument("--host", help="core5's address for the API (default: its LAN address now)")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--serve", default="/home/agents/asrock-llm/serve")
ap.add_argument("--lock", default="/home/agents/asrock-llm/gpu.lock")
ap.add_argument("--lock4", default="/home/agents/asrock-llm/gpu4.lock", help="the lock of card 4, taken after --lock if slot 2 is in --only")
ap.add_argument("--only", help="the slots that the step may use, for example 0,3. The default is 0 for context, and all for the other steps")
ap.add_argument("--models", default="qwen4-35b,muse-1.5")
ap.add_argument("--other", help="idle: a second computer that also asks for an answer, through `coordinator run`")
ap.add_argument("--wait", type=int, default=0, help="seconds to wait for gpu.lock. The 10 minutes start when the step gets it")
ap.add_argument("--hold", type=int, default=600, help="seconds that the step may hold gpu.lock")
ap.add_argument("--reserve", help="context: this memory reserve in GiB in place of the model's --reserve")
ap.add_argument("--shared", action="store_true", help="take gpu.lock as a shared lock, next to another holder of a shared lock on other cards")
A = ap.parse_args()
if A.step == "context" and len(A.rest) != 2:
    ap.error("context needs MODEL and N")
Q, M = A.models.split(",")
ONLY = [] if A.step == "refuse" else [int(x) for x in (A.only or ("0" if A.step in ("context", "crash") else "0,1,2,3")).split(",")]
KEY = None
BEGAN = 0  # when the step got gpu.lock
PID = None  # flock on core5, which becomes `timeout` and passes SIGTERM to the manager


def ssh(cmd, check=True):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", A.ssh, cmd], capture_output=True, text=True, timeout=120)
    if check and r.returncode:
        sys.exit(f"FAIL on core5: {cmd}\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def call(method, path, body=None, timeout=A.hold):
    c = http.client.HTTPConnection(A.host, A.port, timeout=timeout)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Authorization": f"Bearer {KEY}"})
    r = c.getresponse()
    data = json.loads(r.read())
    c.close()
    return r.status, data


def slots():
    return [f"{s['state']}:{s.get('model', s.get('note', ''))}" for s in call("GET", "/manager/status")[1]["slots"]]


def chat(model, text, tokens=400, retry=0):
    t0 = time.time()
    status, d = call("POST", "/v1/chat/completions", {"model": model, "max_tokens": tokens, "temperature": 0,
                                                     "messages": [{"role": "user", "content": text}]})
    t1 = time.time()
    if status == 503 and d["error"]["type"] == "slots_busy" and retry > 0:  # a browser can hold a card for some seconds
        print("try again:", d["error"]["message"], flush=True)
        for p in set(re.findall(r"\d{3,}", d["error"]["message"])):  # start time, command name and working folder only
            print(p, ssh(f"ps -o lstart=,comm= -p {p}; readlink /proc/{p}/cwd", check=False).replace("\n", " | "), flush=True)
        time.sleep(10)
        return chat(model, text, tokens, retry - 10)
    if status != 200:
        sys.exit(f"FAIL {model}: HTTP {status} {d}")
    m = d["choices"][0]["message"]
    return {"model": model, "start": t0, "end": t1, "usage": d.get("usage", {}), "timings": d.get("timings") or {},
            "text": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or ""}


def show(r):
    n, s = r["usage"].get("completion_tokens", 0), r["end"] - r["start"]
    print(f"{r['model']}: {r['usage'].get('prompt_tokens')} prompt + {n} answer tokens in {s:.1f} s; the server's own rates: "
          f"prompt {r['timings'].get('prompt_per_second', 0):.0f} tok/s, answer {r['timings'].get('predicted_per_second', 0):.0f} tok/s"
          f"\nanswer: {r['text']}\nreasoning: {len(r['reasoning'])} characters, end: {r['reasoning'][-150:]!r}\n----", flush=True)


def server_pids():
    """{slot: (model, PID)} from the manager's PID files: the PID in its status can be the sandbox's and not the server's."""
    return {i: (s["model"], int(ssh(f"cut -d' ' -f1 {A.serve}/run-manager/replica_{i}.pid")))
            for i, s in enumerate(call("GET", "/manager/status")[1]["slots"]) if "pid" in s}


VRAM = r"""
import glob, sys
best = {}
for p in glob.glob(f"/proc/{sys.argv[1]}/fdinfo/*"):
    try:
        d = dict(l.split(":", 1) for l in open(p).read().splitlines() if ":" in l)
    except OSError:
        continue
    if "drm-resident-vram0" in d:
        k = d["drm-pdev"].strip(), d["drm-client-id"].strip()
        best[k] = max(best.get(k, 0), int(d["drm-resident-vram0"].split()[0]))
cards = {}
for (pdev, _), kib in best.items():
    cards[pdev] = cards.get(pdev, 0) + kib
print(", ".join(f"{c} {k / 2**20:.2f} GiB" for c, k in sorted(cards.items())))
"""  # the driver's own count, so no sensor read


def servers():
    """Peak resident memory and the open cards of each model server, and the load times from the manager's log."""
    nodes = ssh("for d in /sys/bus/pci/drivers/xe/0000:*/drm/renderD*; do basename $d; done").split()  # in PCI order
    for i, (model, pid) in server_pids().items():
        print("peak RAM", model, ssh(f"grep VmHWM /proc/{pid}/status", check=False), flush=True)
        print("card memory now", model, ssh(f"python3 -I -c {shlex.quote(VRAM)} {pid}", check=False), flush=True)
        name, *cards = ssh(f"cat /proc/{pid}/comm; ls -l /proc/{pid}/fd | grep -o 'renderD.*' | sort -u", check=False).split()
        good = name.startswith("xenithium") and cards == sorted(nodes[2 * i:2 * i + 2])
        print("PASS" if good else "FAIL", f"slot {i}, {name} {pid} has only its own cards open: {cards}", flush=True)
    print(ssh(f"grep -E 'ready|exited|did not' {A.serve}/logs/manager.log", check=False), flush=True)


def refusal():
    for label, headers in (("no key", {}), ("wrong key", {"Authorization": "Bearer wrong"})):
        got = []
        for _ in range(20):
            c = http.client.HTTPConnection(A.host, A.port, timeout=30)
            try:
                c.request("POST", "/v1/chat/completions", json.dumps({"model": Q, "messages": []}), headers)
                got.append(c.getresponse().status)
            except ConnectionError:  # the router refuses before it reads the body, and the close can overtake the 401
                got.append("reset")
            c.close()
        print("PASS" if set(got) == {401} else "FAIL", f"{label}: {got.count(401)} x HTTP 401, {got.count('reset')} x connection reset, of {len(got)}", flush=True)


def step_refuse():
    start()
    bad = Counter()
    for i in range(200):
        size = 1000 + i * 1000  # 1 KB to 200 KB
        headers = {"Authorization": "Bearer wrong"} if i % 2 else {}
        bad[early("/v1/chat/completions", json.dumps({"model": Q, "messages": [{"role": "user", "content": "x" * size}]}), headers)] += 1
    print("PASS" if set(bad) == {401} else "FAIL", "200 requests without a correct key:", dict(bad), flush=True)
    good = {"Authorization": f"Bearer {KEY}"}
    for want, path, headers in ((404, "/v1/nothing", good), (413, "/v1/chat/completions", {**good, "Content-Length": str(1 << 30)}),
                                (411, "/v1/chat/completions", {**good, "Content-Length": "x"})):
        got = Counter(early(path, "x" * 100_000, headers) for _ in range(20))
        print("PASS" if set(got) == {want} else "FAIL", f"20 requests that must get HTTP {want}:", dict(got), flush=True)
    print(slots(), flush=True)


def early(path, body, headers):
    c = http.client.HTTPConnection(A.host, A.port, timeout=30)
    try:
        c.request("POST", path, body, headers)
        return c.getresponse().status
    except OSError as e:
        return type(e).__name__
    finally:
        c.close()


def other():
    """The other computer reads the key from core5 itself, so that the key is in no command line and no log."""
    body = json.dumps({"model": Q, "max_tokens": 300, "messages": [{"role": "user", "content": "What is the capital of France?"}]})
    cmd = (f"ssh -o BatchMode=yes agents@{A.host} 'printf \"Authorization: Bearer \"; cat ~/.config/asrock-llm/api.key' | "
           f"curl -sS -m 120 -H @- -H 'Content-Type: application/json' -d {shlex.quote(body)} http://{A.host}:{A.port}/v1/chat/completions")
    r = subprocess.run(["coordinator", "run", A.other, cmd], capture_output=True, text=True, timeout=180)
    print("PASS" if "Paris" in r.stdout else "FAIL", f"answer to {A.other}: {(r.stdout + r.stderr)[:1500]}", flush=True)


def together(jobs):
    out = [None] * len(jobs)

    def run(i, j):
        try:
            out[i] = chat(*j)
        except (SystemExit, OSError) as e:  # sys.exit in a thread prints nothing
            print(e, flush=True)
    ts = [threading.Thread(target=run, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if None in out:
        sys.exit("FAIL: a request did not finish")
    return out


def watts(label, seconds=20):
    print(f"-- watts {label}\n" + ssh(f"python3 -I {A.serve}/idle_watts.py {seconds}", check=False), flush=True)


def start(**change):
    global KEY, PID, BEGAN
    if ssh(f"ss -ltnH 'sport = :{A.port}'"):  # the tests release all slots at the end, so they must never reach the real service
        sys.exit(f"FAIL: port {A.port} is in use, probably by the asrock-llm service. Nothing was started or changed.")
    # This test holds the GPU lock itself, so the manager must not take it.
    over = json.dumps({**change, "gpu_lock": ""})
    ssh(f"mkdir -p {A.serve}/run-manager {A.serve}/logs && python3 -I -c " + shlex.quote(
        "import json,sys\nc=json.load(open(sys.argv[1])); o=json.loads(sys.argv[2])\n"
        "for m,v in o.pop('context',{}).items(): c['models'][m]['context']=v\n"
        "for m,v in o.pop('reserve',{}).items(): a=c['models'][m]['args']; a[a.index('--reserve')+1]=v\n"
        "c.update(o); json.dump(c,open(sys.argv[3],'w'))") +
        f" {A.serve}/models.json {shlex.quote(over)} {A.serve}/run-manager/live_models.json")
    PID = ssh(f"cd {A.serve}; : >logs/manager.log; PORT={A.port} setsid nohup "
              + (f"flock {'-s ' if A.shared else ''}--no-fork -w {A.wait} -E 75 {A.lock} " if ONLY else "")
              + ("" if 2 not in ONLY else f"flock --no-fork -w 300 -E 75 {A.lock4} ") + f"timeout {A.hold} "
              "./start_manager.sh run-manager/live_models.json >logs/manager.log 2>&1 </dev/null & echo $!")
    print(f"PID {PID} on core5 waits for the lock, {A.wait} s at most", flush=True)
    end = time.time() + A.wait + 330
    while time.time() < end:
        time.sleep(3)
        try:
            KEY = ssh('cat "${KEY_FILE:-$HOME/.config/asrock-llm/api.key}"', check=False)
            if KEY and call("GET", "/manager/status", timeout=5)[0] == 200:
                BEGAN = time.time()
                # A reservation stays in a file, so each step sets its own.
                keep = [x for x in range(4) if x not in ONLY]
                call("POST", "/manager/release", {"slots": [0, 1, 2, 3]})
                if keep and call("POST", "/manager/reserve", {"slots": keep, "note": "not for this test"})[0] != 200:
                    sys.exit("FAIL: cannot reserve the other slots")
                return print(time.strftime("%H:%M:%SZ", time.gmtime()), "manager runs:", slots(), flush=True)
        except (OSError, subprocess.SubprocessError):
            pass
        if ssh(f"kill -0 {PID} 2>/dev/null && echo alive || echo gone", check=False) == "gone":
            break
    sys.exit("FAIL: the manager did not start (an empty log means that gpu.lock is taken):\n" + ssh(f"tail -5 {A.serve}/logs/manager.log"))


def stop():
    if KEY:
        try:
            call("POST", "/manager/release", {"slots": [0, 1, 2, 3]}, timeout=10)
        except OSError:
            pass
    # SIGTERM stops the manager, which stops its model servers first. A step that still waits for the lock leaves the queue.
    if PID:
        ssh(f"kill {PID} 2>/dev/null; for i in $(seq 100); do kill -0 {PID} 2>/dev/null || break; sleep 1; done", check=False)
        print("the manager still runs" if ssh(f"kill -0 {PID} 2>/dev/null && echo y", check=False) else "the manager stopped", flush=True)
    print("PID files:", ssh(f"ls {A.serve}/run-manager | grep pid; true") or "none",
          "| lock:", ssh(f"flock -n {A.lock} true && echo free || echo held; fuser {A.lock} 2>&1; true"),
          "| model servers:", ssh("pgrep -a xenithium-serve | cut -c1-200; true") or "none", flush=True)


def unload():
    """The loaded models unload after the idle time, their processes leave the cards, and the watts go down."""
    watts("models loaded, no request", 15)
    pids = [pid for _, pid in server_pids().values()]
    end = time.time() + 180
    while any("ready" in s or "stopping" in s for s in slots()) and time.time() < end:
        time.sleep(5)
    left = ssh("for p in " + " ".join(map(str, pids)) + "; do ls -l /proc/$p/fd 2>/dev/null | grep renderD; done; true")
    print("PASS" if not left and not any("ready" in s for s in slots()) else "FAIL", "idle unload:", slots(), left, flush=True)
    watts("after the unload")


def full(model):
    """While the model answers and no other slot is free, a request for a second model gets a clear refusal."""
    other = M if model != M else Q
    busy = threading.Thread(target=together, args=([(model, "Write a story of 1500 words.", 3000)],))
    busy.start()
    time.sleep(2)
    now = call("GET", "/manager/status")[1]["slots"]
    if any(x["state"] == "free" for x in now):
        print("NOT RUN refusal without a free slot:", slots(), flush=True)
    else:
        status, d = call("POST", "/v1/chat/completions", {"model": other, "messages": [{"role": "user", "content": "Hi"}]})
        print("PASS" if status == 503 else "FAIL", f"no free slot: HTTP {status} {d.get('error')}", flush=True)
    busy.join()


def step_idle():
    start(idle_minutes=1)
    for _ in range(9):
        if (n := sum(s.startswith("free") for s in slots())) >= 2:
            break
        print("not two free slots yet:", slots(), flush=True)
        time.sleep(10)
    if n < 2:
        sys.exit("NOT RUN: two models together need two free slots")
    watts("before any load")
    r = chat(Q, "Name three primary colours.", 2000, 60)
    print(f"loaded on request and answered in {r['end']-r['start']:.0f} s\n", slots(), flush=True)
    show(r)
    r = chat(M, "Name three primary colours.", 2000, 60)
    print(f"second model in {r['end']-r['start']:.0f} s\n", slots(), flush=True)
    show(r)
    refusal()
    if A.other:
        other()
    a, b = together([(m, "Explain in one short paragraph why rivers matter to cities.", 8000) for m in (Q, M)])
    both = min(a["end"], b["end"]) - max(a["start"], b["start"])
    print(f"{'PASS' if both > 0 and a['text'] and b['text'] else 'FAIL'} two models at the same time: overlap {both:.1f} s", flush=True)
    show(a)
    show(b)
    sums((Q, M), 4)
    servers()
    unload()


def sums(models, each):
    """Each stream gets its own multiplication, all at the same time, so that a mix-up between streams shows."""
    jobs = [(m, f"What is {17 + i} * {23 + i}? End with the number.", 3000) for m in models for i in range(each)]
    rs = together(jobs)
    for m in models:
        right = sum(str((17 + i) * (23 + i)) in r["text"].replace(",", "")
                    for i, r in ((i % each, r) for i, r in enumerate(rs)) if r["model"] == m)
        print("PASS" if right == each else "FAIL", m, f"{right} of {each} answers are correct", flush=True)
    for r in rs[::each]:
        show(r)


def step_pair44():
    start(idle_minutes=2)
    for m in (Q, M):
        t = time.time()
        status, d = call("POST", "/manager/load", {"model": m, "slots": 2})
        print(m, "load", status, f"{time.time()-t:.0f} s", d.get("error", ""), slots(), flush=True)
        if status != 200:
            sys.exit("FAIL")
    rs = together([(m, f"Write a story, number {i}.", 512) for m in (Q, M) for i in range(8)])
    wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
    for m in (Q, M):
        print(m, "tokens", sum(r["usage"].get("completion_tokens", 0) for r in rs if r["model"] == m), f"in {wall:.1f} s")
    print("PASS" if all(r["text"] or r["reasoning"] for r in rs) else "FAIL: an empty answer", "4+4", slots(), flush=True)
    watts("16 streams just ended, 4 pairs loaded", 5)
    sums((Q, M), 8)
    servers()
    unload()


def step_four():
    start(idle_minutes=2)
    together([(Q, f"Write a story, number {i}.", 256) for i in range(16)])
    end = time.time() + 300
    while slots().count(f"ready:{Q}") < 4 and time.time() < end:
        time.sleep(3)
    rs = together([(Q, f"Write a long story, number {i}.", 1024) for i in range(16)])
    wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
    n = sum(r["usage"].get("completion_tokens", 0) for r in rs)
    print("PASS" if slots().count(f"ready:{Q}") == 4 else "FAIL", slots(), f"{n} tokens in {wall:.1f} s = {n/wall:.0f} tok/s", flush=True)
    sums((Q,), 16)
    servers()
    unload()


def step_crash():
    start()
    r = chat(M, "What is the capital of France? Answer in one word.", 2000, 120)
    show(r)
    servers()
    pid = server_pids()[ONLY[0]][1]
    manager = ssh(f"ss -ltnpH 'sport = :{A.port}' | grep -o 'pid=[0-9]*' | sort -u | cut -d= -f2")
    if not manager.isdigit():
        sys.exit(f"FAIL: cannot find the manager's PID: {manager!r}")
    alive = f"kill -0 {pid} 2>/dev/null && echo alive || echo gone"
    print("manager", manager, "gets SIGKILL. 3 s later the server is", ssh(f"kill -9 {manager}; sleep 3; {alive}"), flush=True)
    out = ssh(f"{A.serve}/stop_dp4.sh {A.serve}/run-manager; echo exit $?; {alive}; pgrep -x bwrap -a | grep -- '--port 80' | cut -c1-120; ls {A.serve}/run-manager")
    print("PASS" if "exit 0\ngone" in out and "bwrap" not in out else "FAIL", "stop_dp4.sh after a manager crash:", out, flush=True)


def step_context():
    model, want = A.rest[0], int(A.rest[1])
    start(context={model: want + 8192}, reserve={model: A.reserve} if A.reserve else {}, idle_minutes=1)
    watts("before the load")
    if call("GET", "/manager/status")[1]["models"] and model.startswith("deepseek"):
        print("load", call("POST", "/manager/load", {"model": model})[0], flush=True)
    r = chat(model, "What is the capital of France? Answer in one word.", 2000, 120)
    print("PASS" if "paris" in r["text"].lower() else "FAIL", f"loaded on request and answered in {r['end']-r['start']:.0f} s", flush=True)
    show(r)
    line = lambda i: f"Entry {i:05d}: the depot stores {i * 37 % 1009} crates.\n"
    first = chat(model, "".join(line(i) for i in range(1000)) + "Reply with OK.", 8, 120)
    show(first)
    per_line = first["usage"]["prompt_tokens"] / 1000
    ttft = lambda r: r["timings"]["ttft_ms"] / 1000

    def ask(tokens):
        """A fact near the start and one near the end. The first line differs, so that no cached prefix helps."""
        n = int(tokens / per_line)
        lines = [f"Report of {tokens} tokens.\n"] + [line(i) for i in range(n)]
        lines[20], lines[-20] = "The secret word is marmalade.\n", "The gate code is 7315.\n"
        r = chat(model, "".join(lines) + "What is the secret word, and what is the gate code? Reply with both.", 6000)
        ok = "marmalade" in r["text"].lower() and "7315" in r["text"]
        print("PASS" if ok else "FAIL", model, f"first token after {ttft(r):.1f} s", r["usage"], flush=True)
        show(r)
        return r

    mid = ask(60000)
    sums((model,), 4)
    # Time = a*n + b*n*n through the two points. 220 s stay for the answer, the refusal check, the unload and the stop.
    (n1, t1), (n2, t2) = ((r["usage"]["prompt_tokens"], ttft(r)) for r in (first, mid))
    b = max(0, (t2 / n2 - t1 / n1) / (n2 - n1))
    a = t2 / n2 - b * n2
    left = A.hold - (time.time() - BEGAN) - 220
    fits = left / a if not b else (math.sqrt(a * a + 4 * b * left) - a) / (2 * b)
    size = min(want, int(fits * 0.95))
    print(f"calculated for {want} tokens: {a*want + b*want*want:.0f} s, time left: {left:.0f} s, prompt used: {size} tokens", flush=True)
    ask(size)
    full(model)
    servers()
    unload()


A.host = A.host or ssh("ip -4 route get 1.1.1.1 | grep -o 'src [0-9.]*' | cut -d' ' -f2")
print("API address:", A.host, flush=True)
try:
    globals()["step_" + A.step]()
finally:
    stop()
