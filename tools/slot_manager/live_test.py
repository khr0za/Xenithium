#!/usr/bin/env python3
"""Live tests of the slot manager. Run on ANOTHER computer than core5. Each step holds gpu.lock on core5 for 10 minutes at most.

  live_test.py idle            load on request, two models at the same time, idle unload, watts before and after (the goal)
  live_test.py pair44          Qwen4 on one socket and Muse on the other
  live_test.py four            16 Qwen4 streams, which must start 4 pairs
  live_test.py context MODEL N one request of about N tokens, with the model's context set to N + 8192
"""
import argparse, http.client, json, os, shlex, subprocess, sys, threading, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("step", choices=["idle", "pair44", "four", "context"])
ap.add_argument("rest", nargs="*")
ap.add_argument("--ssh", default="agents@core5", help="core5 for ssh")
ap.add_argument("--host", help="core5's address for the API (default: its LAN address now)")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--serve", default="/home/agents/asrock-llm/serve")
ap.add_argument("--lock", default="/home/agents/asrock-llm/gpu.lock")
ap.add_argument("--models", default="qwen4-35b,muse-1.5")
ap.add_argument("--other", help="idle: a second computer that also asks for an answer, through `coordinator run`")
A = ap.parse_args()
if A.step == "context" and len(A.rest) != 2:
    ap.error("context needs MODEL and N")
Q, M = A.models.split(",")
KEY = None


def ssh(cmd, check=True):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", A.ssh, cmd], capture_output=True, text=True, timeout=120)
    if check and r.returncode:
        sys.exit(f"FAIL on core5: {cmd}\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


def call(method, path, body=None, timeout=590):
    c = http.client.HTTPConnection(A.host, A.port, timeout=timeout)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Authorization": f"Bearer {KEY}"})
    r = c.getresponse()
    data = json.loads(r.read())
    c.close()
    return r.status, data


def slots():
    return [f"{s['state']}:{s.get('model', s.get('note', ''))}" for s in call("GET", "/manager/status")[1]["slots"]]


def chat(model, text, tokens=400):
    t0 = time.time()
    status, d = call("POST", "/v1/chat/completions", {"model": model, "max_tokens": tokens, "temperature": 0,
                                                     "messages": [{"role": "user", "content": text}]})
    t1 = time.time()
    if status != 200:
        sys.exit(f"FAIL {model}: HTTP {status} {d}")
    m = d["choices"][0]["message"]
    return {"model": model, "start": t0, "end": t1, "usage": d.get("usage", {}),
            "text": m.get("content") or m.get("reasoning_content") or m.get("reasoning") or ""}


def show(r):
    n, s = r["usage"].get("completion_tokens", 0), r["end"] - r["start"]
    print(f"{r['model']}: {r['usage'].get('prompt_tokens')} prompt + {n} answer tokens in {s:.1f} s = {n/s:.0f} tok/s"
          f"\n{r['text']}\n----", flush=True)


def servers():
    """Peak resident memory of each model server, and the load times from the manager's log."""
    for s in call("GET", "/manager/status")[1]["slots"]:
        if "pid" in s:
            print("peak RAM", s["model"], ssh(f"grep VmHWM /proc/{s['pid']}/status", check=False), flush=True)
    print(ssh(f"grep -E 'ready|exited|did not' {A.serve}/logs/manager.log", check=False), flush=True)


def refusal():
    for label, headers in (("no key", {}), ("wrong key", {"Authorization": "Bearer wrong"})):
        c = http.client.HTTPConnection(A.host, A.port, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": Q, "messages": []}), headers)
        status = c.getresponse().status
        c.close()
        print("PASS" if status == 401 else "FAIL", f"{label}: HTTP {status}", flush=True)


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
        out[i] = chat(*j)
    ts = [threading.Thread(target=run, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if None in out:
        sys.exit("FAIL: a request did not finish")
    return out


def watts(label, seconds=20):
    print(f"-- watts {label}\n" + ssh(f"python3 -I {A.serve}/idle_watts.py {seconds}", check=False), flush=True)


def start(**change):
    global KEY
    # This test holds the GPU lock itself, so the manager must not take it.
    over = json.dumps({**change, "gpu_lock": ""})
    ssh(f"mkdir -p {A.serve}/run-manager {A.serve}/logs && python3 -I -c " + shlex.quote(
        "import json,sys\nc=json.load(open(sys.argv[1])); o=json.loads(sys.argv[2])\n"
        "for m,v in o.pop('context',{}).items(): c['models'][m]['context']=v\n"
        "c.update(o); json.dump(c,open(sys.argv[3],'w'))") +
        f" {A.serve}/models.json {shlex.quote(over)} {A.serve}/run-manager/live_models.json")
    ssh(f"cd {A.serve}; PORT={A.port} setsid nohup flock -n -E 75 {A.lock} timeout 600 ./start_manager.sh run-manager/live_models.json "
        f">logs/manager.log 2>&1 </dev/null & sleep 2; true")
    KEY = ssh('cat "${KEY_FILE:-$HOME/.config/asrock-llm/api.key}"')
    for _ in range(20):
        try:
            if call("GET", "/manager/status", timeout=5)[0] == 200:
                return print("manager runs:", slots(), flush=True)
        except OSError:
            time.sleep(1)
    sys.exit("FAIL: the manager did not start (an empty log means that gpu.lock is taken):\n" + ssh(f"tail -5 {A.serve}/logs/manager.log"))


def stop():
    # The manager's own PID: the listener on the port. SIGTERM stops its model servers first.
    ssh(f"p=$(ss -ltnpH 'sport = :{A.port}' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); [ -z \"$p\" ] || kill $p; "
        f"for i in $(seq 90); do [ -n \"$p\" ] && kill -0 $p 2>/dev/null || break; sleep 1; done", check=False)
    print("model servers left on core5:", ssh("pgrep -x xenithium-serve | wc -l"), "(other sessions' servers count too)")


def step_idle():
    start(idle_minutes=1)
    watts("before any load")
    r = chat(Q, "Name three primary colours.")
    print(f"loaded on request and answered in {r['end']-r['start']:.0f} s\n", slots(), flush=True)
    show(r)
    r = chat(M, "Name three primary colours.")
    print(f"second model in {r['end']-r['start']:.0f} s\n", slots(), flush=True)
    show(r)
    refusal()
    if A.other:
        other()
    a, b = together([(Q, "Write 400 words about rivers.", 600), (M, "Write 400 words about rivers.", 600)])
    both = min(a["end"], b["end"]) - max(a["start"], b["start"])
    print(f"{'PASS' if both > 0 and a['text'] and b['text'] else 'FAIL'} two models at the same time: overlap {both:.1f} s", flush=True)
    show(a)
    show(b)
    servers()
    watts("models loaded, no request", 15)
    pids = [s["pid"] for s in call("GET", "/manager/status")[1]["slots"] if "pid" in s]
    end = time.time() + 180
    while any("ready" in s or "stopping" in s for s in slots()) and time.time() < end:
        time.sleep(5)
    left = ssh("for p in " + " ".join(map(str, pids)) + "; do ls -l /proc/$p/fd 2>/dev/null | grep renderD; done; true")
    print("PASS" if not left and not any("ready" in s for s in slots()) else "FAIL", "idle unload:", slots(), left, flush=True)
    watts("after the unload")


def step_pair44():
    start()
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
    print("PASS 4+4")


def step_four():
    start()
    together([(Q, f"Write a story, number {i}.", 256) for i in range(16)])
    end = time.time() + 300
    while slots().count(f"ready:{Q}") < 4 and time.time() < end:
        time.sleep(3)
    rs = together([(Q, f"Write a long story, number {i}.", 1024) for i in range(16)])
    wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
    n = sum(r["usage"].get("completion_tokens", 0) for r in rs)
    print("PASS" if slots().count(f"ready:{Q}") == 4 else "FAIL", slots(), f"{n} tokens in {wall:.1f} s = {n/wall:.0f} tok/s")


def step_context():
    model, want = A.rest[0], int(A.rest[1])
    start(context={model: want + 8192})
    if call("GET", "/manager/status")[1]["models"] and model.startswith("deepseek"):
        print("load", call("POST", "/manager/load", {"model": model})[0], flush=True)
    line = lambda i: f"Entry {i}: the depot stores {i * 37 % 1009} crates.\n"
    probe = chat(model, "".join(line(i) for i in range(1000)) + "Reply with OK.", 8)["usage"]["prompt_tokens"]
    n = int(want / (probe / 1000))
    text = "".join(line(i) if i != n // 3 else "The secret word is marmalade.\n" for i in range(n))
    r = chat(model, text + "What is the secret word? Reply with the word.", 512)
    print("PASS" if "marmalade" in r["text"].lower() else "FAIL", model, r["usage"], f"{r['end']-r['start']:.0f} s", r["text"][-80:])
    show(r)
    servers()


A.host = A.host or ssh("ip -4 route get 1.1.1.1 | grep -o 'src [0-9.]*' | cut -d' ' -f2")
print("API address:", A.host, flush=True)
try:
    globals()["step_" + A.step]()
finally:
    stop()
