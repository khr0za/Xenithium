#!/usr/bin/env python3
"""Compare the eight-card layouts of DeepSeek V4.1 Flash (UD-Q4_K_XL) and write one CSV.

    scripts/ds41_layouts.py --root DIR --build DIR --before-build DIR --dry-run   print the servers and the cases, start nothing
    scripts/ds41_layouts.py --root DIR --build DIR --before-build DIR             the full run
    ... --only ab,aba,write_16                                                    only these layouts, variants or tests
    ... --only tp8,ab_before,ab,draft_off,answer_5k,answer_4k                     only the check of the text

src/arch/deepseek41/PP2.md, "GPU test", has the commands for the two builds and the start.

Needs: eight B70 cards with no other user, 550 GiB of free RAM (16 GiB of it in /dev/shm), and `sudo -n`.
Time: about 2.3 to 2.8 hours. This is an estimate. 13 servers start, and one start took 5 to 6.5 minutes with these
weights (December 22, 2026). The requests of one server take 2 to 5 minutes. That part is calculated from earlier speeds.
Nobody measured the prompt speed of these weights. The first start takes longer if the model files are not in RAM.

Layouts
    tp8       All eight cards work on each layer.
    ab        Two groups of four cards, one handoff.
    ab_before ab, with the build of --before-build: the same code without the correction of the window rows (04daced3).
              It runs only the check of the text. Without --before-build, it does not run.
    aba       Two groups, two handoffs. Cards 0-3 run the middle layers. --aba-layers sets them (auto, or 10,28).
    aba_rows  aba, with one exchange less in the prompt attention. Its exchange test runs first. If that fails, no aba_rows.
Variants: draft_off, draft_fixed (the same draft settings for each layout), draft_auto (the engine sets the draft budget).

DIR of --root has models/ and the lock files of the cards. Results go to DIR/results/ds41-layouts (--out changes it):
layouts.csv, answers.jsonl (the texts and the time of each chunk) and one server log for each variant.
The script writes each CSV row at once. A new start skips the rows that are there. To measure a case again, delete its row.

Speeds. Do not mix the first two: one earlier run gave 301.8 and 547.5 tok/s.
    tok_s_submit_to_end   All output tokens / (time of the last token - time of submission). Includes the prompt time.
    tok_s_all_writing     Only the time when ALL users write: from the latest first token to the earliest last token.
    slowest_user_tok_s    The lowest speed of one user, from its first token to its last token.
    prompt_tok_s          Prompt tokens that were not in the cache / (latest first token - submission).
The 16 users share a start of about 2,200 tokens, as in the earlier runs. The server reads it before the clock starts.

The check of the text (answer_5k, answer_4k): the same fresh prompt at temperature 0, two times on each layout. No prompt
comes from the cache, because draft_off has no prefix cache.
    first_diff_token      The first output token that differs from the first answer of tp8. 1 is the first token of the answer.
                          "none": all tokens are equal.
    logprob_diff          The mean difference of the log probability of the equal tokens before that position.
A difference alone is no fault: four cards and eight cards add their sums in a different order. Compare ab_before and ab with
the second answer of tp8, and with each other. 5,000 tokens are two prompt calls (4,096 and the rest), so the fault reaches
the answer only through earlier rows. 4,000 tokens are one call, and there the first output tokens read the wrong rows.
ab_before has the fault only if csa_batch is 1024. With 672 or less, this check shows nothing.

Safety. The script first counts the cards and stops if there are not eight. It does not start if a process has a card open (`sudo -n fuser /dev/dri/renderD*`), if another program
holds a card lock, or if the port is in use. It stops only its own server, by PID.
"""
import argparse
import csv
import fcntl
import glob
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "tools/bench/corpus/generic"
WORK = Path("/dev/shm/ds41_layouts")  # the packed dense weights, 16 GiB. The script deletes it at the end.
LOCKS = ["gpu.lock", "gpu4.lock", "slot0.lock", "slot1.lock", "slot2.lock", "slot3.lock"]
CPUS = {*range(0, 24), *range(48, 72), *range(96, 120), *range(144, 168)}  # the CPUs of the earlier runs
NEED_RAM_GIB = 550
START_LIMIT_S = 1500

# The settings of the earlier UD-Q4_K_XL runs: task789-deepseek-v6p24, wave4 (tp8) and wave6b (ab).
COMMON = {
    "ZE_AFFINITY_MASK": "0,1,2,3,4,5,6,7",
    "XEN_STEP_WAIT_MS": "5000", "XEN_STEP_GRAPHS": "1",
    "XEN_WIRE_HOP1_BF16": "0", "XEN_WIRE_RS_HOP3_AG": "1", "XEN_WIRE_HOP3_INT8": "0", "XEN_WIRE_XGMI_KEEPALIVE": "0",
    "XEN_ENGRAM_NUMA_DUP": "auto", "XEN_CSA_KV_FMT": "bf16", "XEN_MOE_SPEC_BUDGET": "0", "XEN_MOE_ASET_TOPP": "0.0",
    "XEN_DS_PROMPT_GROUP_FLOOR_GIB": "0.5", "XEN_COLD_LAYER_MIN": "0", "XEN_DIRECT_MIRROR": "1", "XEN_PRELOAD_COLD": "1",
    "XEN_COLD_BATCH_PREFETCH": "1", "XEN_WAIT_WARM_S": "120", "XEN_REQ_LOG": "1", "XEN_DEPTH_TRACE": "1",
}
TP8 = {"XEN_DS41_PP2_TP4": "0", "XEN_DS_PROMPT_GROUP_ROWS": "8192", "XEN_DS_PROMPT_STREAM_PASS": "4096"}
AB = {"XEN_DS41_PP2_TP4": "1", "XEN_DS41_PP2_CONTINUOUS": "1"}
LAYOUTS = {  # settings, --reserve in GiB. main() adds XEN_DS41_PP2_LAYERS to the last two.
    "tp8": (TP8, "2.0"),
    "ab_before": (AB, "0.8"),  # with the build of --before-build
    "ab": (AB, "0.8"),
    "aba": (AB, "0.8"),
    "aba_rows": (AB | {"XEN_DS_ATTN_OWN_ROWS": "1"}, "0.8"),
}

# Drafting. XEN_DRAFT_DEPTHS is the number of guesses for 1, 2, ... 16 users. Depth 2 with 48 rows is from the run with
# 301.8 and 547.5 tok/s, and it was the better depth for tp8 (309 against 299 tok/s). Without XEN_DRAFT_DEPTHS the engine
# sets the budget itself. Then a step may have 64 rows, because 48 rows are only 3 for each of 16 users.
# The tree, lookup and confidence settings are the same in both variants.
DRAFT = {"XEN_ADAPTIVE_DEPTH": "1", "XEN_DSPARK_VARLEN": "1", "XEN_DRAFTER_TREE": "7", "XEN_DRAFTER_TREE_SEQS": "2",
         "XEN_LOOKUP": "4", "XEN_LOOKUP_DEEP": "0"}
VARIANTS = {  # settings, --slots, --context (64K prompts need the long one), --prefix-cache
    "draft_off": ({"XEN_LOOKUP": "0"}, "1", "65536", "0"),
    "draft_fixed": (DRAFT | {"XEN_DRAFT_DEPTHS": ",".join(["2"] * 16), "XEN_STEP_ROWS": "48"}, "16", "16384", "1"),
    "draft_auto": (DRAFT | {"XEN_STEP_ROWS": "64"}, "16", "16384", "1"),
}

TESTS = {  # text kinds, users, prompt tokens (without the task), output tokens
    "answer_5k": (["code", "text"], 1, 5000, 256),
    "answer_4k": (["code", "text"], 1, 4000, 256),
    "prompt_16k": (["code"], 1, 16000, 64),
    "prompt_64k": (["code"], 1, 64000, 64),
    "write_1": (["code", "text"], 1, 2200, 512),
    "write_16": (["code", "text"], 16, 2200, 512),
}
TESTS_OF = {"draft_off": ["answer_5k", "answer_4k", "prompt_16k", "prompt_64k", "write_1"],
            "draft_fixed": ["write_1", "write_16"], "draft_auto": ["write_1", "write_16"]}
REPEATS = 2  # each with its own text (answer_*: the same text), after one warm-up
ANSWER_TASK = "Copy the last 100 words of the text above, word for word. Then describe the whole text."

KEY = ["commit", "layout", "layers", "variant", "test", "text_kind", "users", "repeat"]
COLUMNS = KEY + ["prompt_tokens_per_user", "cached_tokens_per_user", "output_tokens_all", "ttft_mean_s", "prompt_tok_s",
                 "tok_s_submit_to_end", "tok_s_all_writing", "slowest_user_tok_s", "draft_accepted", "draft_proposed",
                 "first_diff_token", "logprob_diff", "csa_batch", "status", "build", "server_log"]

CODE_TASKS = [f"Write a complete {what} with comments, error checks and unit tests. Show only code." for what in (
    "LRU cache in C++", "rate limiter in Python", "JSON parser in Go", "thread pool in C++", "matrix library in Rust",
    "text diff tool in Python", "HTTP router in TypeScript", "binary heap in Java", "log file reader in Go",
    "expression evaluator in C", "date library in Rust", "graph search library in Python", "ring buffer in C",
    "command line parser in C++", "spell checker in Java", "state machine library in TypeScript")]
TEXT_TASKS = [f"Write a long article in full paragraphs about {what}. Do not use lists." for what in (
    "the history of bread", "how rivers shape a valley", "life in a small harbour town", "the work of a beekeeper",
    "why people build bridges", "a winter journey by train", "how paper is made", "the first public libraries",
    "the care of old trees", "music in family life", "how markets changed over time", "a year on a mountain farm",
    "the history of clocks", "how children learn to read", "the restoration of a wooden boat", "deserts and their animals")]

T0 = time.monotonic()


def say(text):
    print(f"[{(time.monotonic() - T0) / 60:6.1f} min] {text}", flush=True)


# ---- the computer

def card_users():
    """The processes of all users that have a card open."""
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
        sys.exit("`sudo -n` does not work. Without it, the script cannot see who uses the cards.")
    pids = subprocess.run(["sudo", "-n", "fuser", *glob.glob("/dev/dri/renderD*")], capture_output=True, text=True).stdout.split()
    return subprocess.run(["ps", "-o", "pid=,user=,args=", "-p", ",".join(pids)], capture_output=True, text=True).stdout if pids else ""


def check_cards():
    cards = [d for d in glob.glob("/sys/class/drm/renderD*/device") if Path(d, "vendor").read_text().strip() == "0x8086"]
    if len(cards) != 8:
        sys.exit(f"STOP: this computer shows {len(cards)} Intel cards, and each layout needs 8. Nothing was started. "
                 "Put the missing cards back, or use another computer.")
    if users := card_users():
        sys.exit(f"These processes have a card open:\n{users}")
    watts = {int(Path(p).read_text()) // 1_000_000 for d in cards for p in glob.glob(d + "/hwmon/hwmon*/power1_cap")}
    say(f"8 cards are free. Power limit in W: {sorted(watts)}")


def exchange_works(args):
    """The device test of the row exchange that only aba_rows uses. It takes less than a minute."""
    log = args.out / f"{args.commit}_exchange-test.log"
    with open(log, "w") as out:
        code = subprocess.run(["bash", "-c", 'source "$0"; exec "$@"', str(REPO / "scripts/oneapi-env.sh"), str(args.build / "xenithium-test-mate-ob")],
                              stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=600).returncode
    say(f"exchange test: {'ok' if code == 0 else f'FAILED, so aba_rows does not run. See {log}'}")
    return code == 0


def check_before_build(args):
    """The two builds must differ: the same program in both folders would show no difference."""
    if not (args.before_build / "blueshift-server").exists():
        sys.exit(f"{args.before_build} has no blueshift-server.")
    a, b = ((d / "blueshift-server").read_bytes() for d in (args.build, args.before_build))
    if a == b:
        sys.exit("--build and --before-build have the same blueshift-server.")


def check_port(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError as e:
            sys.exit(f"Port {port} is in use: {e}")


def check_ram():
    gib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 2**20
    if gib < NEED_RAM_GIB:
        sys.exit(f"{gib} GiB of RAM are free. The run needs {NEED_RAM_GIB} GiB.")


def take_locks(root):
    """The card locks, until the end of the script. The API service and other tests do not use the cards in this time."""
    held = []
    for path in (root / name for name in LOCKS):
        if path.exists():
            held.append(open(path))
            try:
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(f"Another program holds {path}.")
    return held


# ---- the server

def pack_model(build, models):
    """The dense weights in RAM, with links to the experts, the n-gram table and the drafter, as in the earlier runs."""
    shutil.rmtree(WORK, ignore_errors=True)
    shards, pack = WORK / "shards", WORK / "pack"
    shards.mkdir(parents=True)
    engram = models / "DeepSeek-V4.1-Flash-1214-engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    drafter = models / "DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    name = "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-0000{}-of-00009.gguf"
    for n in range(1, 10):  # the MXFP8 table takes the place of shard 8
        source = engram if n == 8 else models / "DeepSeek-V4.1-Flash-1214-GGUF-UD-Q4_K_XL" / name.format(n)
        if not source.exists():
            sys.exit(f"{source} does not exist.")
        (shards / name.format(n)).symlink_to(source)
    run = subprocess.run([build / "blueshift-bake", "gguf-pack-ds41", "--gguf", shards / name.format(1), "--out", pack],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode:
        sys.exit(f"blueshift-bake failed:\n{run.stdout[-3000:]}")
    (pack / engram.name).symlink_to(engram)
    (pack / "dspark_pinned").mkdir()
    (pack / "dspark_pinned" / drafter.name).symlink_to(drafter)


def server_plan(args, layout, variant):
    """The command and the settings of one server."""
    settings, reserve = LAYOUTS[layout]
    more, slots, context, cache = VARIANTS[variant]
    build = args.before_build if layout == "ab_before" else args.build
    env = COMMON | settings | more
    if layout.startswith("aba"):
        env["XEN_DS41_PP2_LAYERS"] = args.aba_layers
    command = [str(build / "blueshift-server"), "--host", "127.0.0.1", "--port", str(args.port),
               "--served-model-name", "default", "--tp", "8", "--model", str(WORK / "pack"), "--slots", slots,
               "--context", context, "--reserve", reserve, "--graphs", "1", "--prefix-cache", cache, "--prefix-cache-gib", "64",
               "--hot-rank", str(args.root / "models/ds-dec-P234-frozen.xrc"), "--moe-cpu-threads", "6"]
    if variant != "draft_off":
        command += ["--mtp", str(WORK / "pack/dspark_pinned")]
    return command, env


class StartError(Exception):
    pass


class Server:
    def __init__(self, args, layout, variant, log):
        command, env = server_plan(args, layout, variant)
        # A program that does not know a setting ignores it. Then the row has the name of the wrong layout.
        program = b"".join(p.read_bytes() for p in [Path(command[0]), *Path(command[0]).parent.glob("libxenithium*.so")])
        if unknown := [k for k in env if k.startswith("XEN_") and k.encode() not in program]:
            raise StartError(f"this build does not know {' '.join(unknown)}")
        for _ in range(60):  # the cards need some seconds after the last server
            if not card_users():
                break
            time.sleep(1)
        check_cards()
        check_port(args.port)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("XEN_")}
        with open(log, "a") as out:  # exec: the PID of bash becomes the PID of the server
            self.process = subprocess.Popen(
                ["bash", "-c", 'source "$0"; exec stdbuf -oL -eL "$@"', str(REPO / "scripts/oneapi-env.sh"), *command],
                env=clean | env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            self.wait(args, log, layout == "ab_before")
        except BaseException:
            self.stop()
            raise

    def wait(self, args, log, before):
        start = time.monotonic()
        while True:
            if self.process.poll() is not None:
                lines = [x for x in Path(log).read_text(errors="replace").splitlines() if x.strip()]
                raise StartError(f"the server ended at the start: {lines[-1][:200] if lines else 'no log'}")
            try:
                self.build = json.loads(http_get(args.port, "/version"))["version"]
                break
            except OSError:
                pass
            if time.monotonic() - start > START_LIMIT_S:
                raise StartError(f"the server was not ready after {START_LIMIT_S} s")
            time.sleep(1)
        rev = re.search(r"(?:^|-g)([0-9a-f]{7,40})(?:-dirty)?$", self.build)
        if rev and before == (rev[1].startswith(args.commit) or args.commit.startswith(rev[1])):
            sys.exit(f"The program of --before-build is from commit {self.build}, as the other one." if before else
                     f"The program is from commit {self.build}, not {args.commit}. Use --commit.")
        self.csa_batch = "/".join(sorted(set(re.findall(r"csa batch (\d+)", Path(log).read_text(errors="replace")))))
        say(f"server ready after {time.monotonic() - start:.0f} s, PID {self.process.pid}, build {self.build}, csa batch {self.csa_batch}")

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(400)  # a server that loads its weights stops after the load
        except subprocess.TimeoutExpired:
            say(f"the server did not stop in 400 s: kill PID {self.process.pid}")
            self.process.kill()
            self.process.wait()


# ---- the requests

def http_get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path)
    return c.getresponse().read()


def post(port, prompt, max_tokens, **more):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}, **more}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    return c.getresponse()


def cut(port, kind, start, tokens):
    """About `tokens` tokens of the corpus, from a position between 0 and 1. The server refuses a request for too many output
    tokens and says how long the prompt is. This costs no work on the cards."""
    text = "".join(p.read_text() for p in sorted((CORPUS / {"code": "code", "text": "prose"}[kind]).iterdir()))
    text = text[int(start * len(text)):]
    size = tokens * 4
    for _ in range(3):
        answer = post(port, text[:size], 9_000_000).read().decode()
        count = re.search(r"your prompt contains (\d+) input tokens", answer)
        if not count:
            raise RuntimeError(f"no token count: {answer[:200]}")
        size = int(size * tokens / int(count[1]))
    return text[:size]


def ask(port, prompt, max_tokens, **more):
    """One request. chunks = [time, tokens] of each piece of text, in seconds of time.monotonic().
    tokens = [token, log probability] of each output token, if `more` asks for them."""
    user = {"submit": time.monotonic(), "chunks": [], "text": "", "tokens": []}
    r = post(port, prompt, max_tokens, stream=True, stream_options={"include_usage": True}, xenithium={"trace": True}, **more)
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read(300).decode(errors='replace')}")
    last_part, done = None, False
    for line in r:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            done = True
            break
        event = json.loads(line[5:])
        if event.get("error"):
            raise RuntimeError(str(event["error"])[:300])
        if usage := event.get("usage"):
            drafts = event.get("timings") or {}
            user |= {"prompt": usage["prompt_tokens"], "output": usage["completion_tokens"],
                     "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                     "proposed": drafts.get("draft_n", 0), "accepted": drafts.get("draft_n_accepted", 0)}
        for choice in event.get("choices", []):
            user["tokens"] += [[x["token"], x["logprob"]] for x in (choice.get("logprobs") or {}).get("content") or []]
            text = choice["delta"].get("content") or choice["delta"].get("reasoning_content")
            if not text:
                continue
            # The trace tells the tokens of a chunk: the accepted guesses of a step, or one token of the model itself.
            tokens, trace = 1, event.get("xenithium")
            if trace:
                part = (trace["step"], trace["source"])
                tokens = 0 if part == last_part else 1 if trace["source"] == "model" else trace["accepted"]
                last_part = part
            user["chunks"].append([time.monotonic(), tokens])
            user["text"] += text
    if not done or "output" not in user or not user["chunks"]:
        raise RuntimeError("the answer ended too early")
    # A token without visible text has no chunk. Spread the difference over all chunks.
    scale = user["output"] / sum(n for _, n in user["chunks"])
    user["chunks"] = [[t, n * scale] for t, n in user["chunks"]]
    return user


def ask_together(port, prompts, max_tokens, **more):
    """All requests at the same time. A thread that waits for a dead server does not stop the script."""
    users, errors, gate = [None] * len(prompts), [], threading.Barrier(len(prompts))

    def one(i):
        try:
            gate.wait()
            users[i] = ask(port, prompts[i], max_tokens, **more)
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(prompts)} requests failed: {errors[0]}")
    return users


def measure(users):
    """The CSV values of one case."""
    submit = min(u["submit"] for u in users)
    firsts, lasts = [u["chunks"][0][0] for u in users], [u["chunks"][-1][0] for u in users]
    start, end = max(firsts), min(lasts)  # all users write between these two times

    def written(user, a, b):
        return sum(n for t, n in user["chunks"] if a < t <= b)

    return {
        "prompt_tokens_per_user": round(sum(u["prompt"] for u in users) / len(users)),
        "cached_tokens_per_user": round(sum(u["cached"] for u in users) / len(users)),
        "output_tokens_all": sum(u["output"] for u in users),
        "ttft_mean_s": round(sum(f - u["submit"] for f, u in zip(firsts, users)) / len(users), 3),
        "prompt_tok_s": round(sum(u["prompt"] - u["cached"] for u in users) / (start - submit), 1),
        "tok_s_submit_to_end": round(sum(u["output"] for u in users) / (max(lasts) - submit), 1),
        "tok_s_all_writing": round(sum(written(u, start, end) for u in users) / (end - start), 1) if end > start else "",
        "slowest_user_tok_s": round(min(written(u, a, b) / (b - a) for u, a, b in zip(users, firsts, lasts)), 1),
        "draft_accepted": sum(u["accepted"] for u in users), "draft_proposed": sum(u["proposed"] for u in users),
    }


def problems(test, users, max_tokens, row):
    """Reasons not to trust the values of a case."""
    found = []
    if any(u["output"] != max_tokens for u in users):
        found.append(f"a user did not get {max_tokens} tokens")
    if test.startswith(("prompt", "answer")) and any(u["cached"] for u in users):
        found.append("the prompt was in the cache")
    if test == "write_16" and not all(u["cached"] for u in users):
        found.append("the shared start was not in the cache for each user")
    if row["tok_s_all_writing"] == "":
        found.append("the users did not all write at the same time")
    words = [u["text"].split()[-40:] for u in users]
    if any(len(w) == 40 and len(set(w)) < 8 for w in words):
        found.append("a text repeats itself (see answers.jsonl)")
    return "; ".join(found)


def compare(tokens, reference):
    """Where an answer leaves the reference answer, and how much the probabilities differ before that."""
    same = next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a[0] != b[0]), min(len(tokens), len(reference)))
    diffs = [abs(a[1] - b[1]) for a, b in zip(tokens[:same], reference)]
    return {"first_diff_token": "none" if same == len(tokens) == len(reference) else same + 1,
            "logprob_diff": round(sum(diffs) / len(diffs), 6) if diffs else ""}


def tp8_answer(path, case):
    """The tokens of the first good answer of tp8 to the same prompt."""
    wanted = case | {"layout": "tp8", "layers": "", "repeat": "1"}
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            old = json.loads(line)
            if old["status"] == "ok" and all(old[k] == wanted[k] for k in KEY):
                return old["answers"][0]["tokens"]
    return None


def run_case(port, test, kind, repeat):
    """One case. Repeat 0 is the warm-up. Each repeat has its own part of the corpus, and its first line is different too.
    Only the answer tests send the same prompt each time."""
    _, n_users, prompt_tokens, max_tokens = TESTS[test]
    answer = test.startswith("answer")
    part = 1 if answer else repeat
    shared = f"[{test} {kind} {part}]\n{cut(port, kind, part / (REPEATS + 1), prompt_tokens)}\n\n"
    more = {"logprobs": True, "return_tokens_as_token_ids": True} if answer else {}
    if answer:
        prompts = [shared + ANSWER_TASK]
    elif test.startswith("prompt"):
        prompts = [shared + "Describe the text above."]
    else:
        prompts = [shared + task for task in {"code": CODE_TASKS, "text": TEXT_TASKS}[kind][:n_users]]
    if n_users > 1:
        # Two requests at the same time make the server keep the shared start in its cache.
        ask_together(port, [shared + "Say yes.", shared + "Say no."], 1)
    if repeat == 0:
        max_tokens = 64
    users = ask_together(port, prompts, max_tokens, **more)
    row = measure(users)
    bad = problems(test, users, max_tokens, row)
    return row | {"status": f"failed: {bad}" if bad else "ok"}, users


# ---- the run

def cases_of(args, layout, variant):
    layers = args.aba_layers if layout.startswith("aba") else ""
    for test in TESTS_OF[variant]:
        if layout == "ab_before" and not test.startswith("answer"):
            continue
        kinds, users, *_ = TESTS[test]
        for kind in kinds if test in args.tests else []:
            for repeat in range(1, REPEATS + 1):
                yield dict(zip(KEY, map(str, [args.commit, layout, layers, variant, test, kind, users, repeat])))


def rows_there(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {tuple(row[k] for k in KEY) for row in csv.DictReader(f)}


def write_row(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        if new:
            out.writeheader()
        out.writerow(row)
    say(f"{' '.join(row[k] for k in KEY[1:] if row[k])}: {row['status']}, submit to end {row.get('tok_s_submit_to_end', '-')}, "
        f"all writing {row.get('tok_s_all_writing', '-')}, prompt {row.get('prompt_tok_s', '-')} tok/s"
        + (f", first different token: {row['first_diff_token']}" if row.get("first_diff_token") else ""))


def run_server(args, layout, variant, cases):
    """All open cases of one server. After a failed request, a new server takes the next case. It does this one time only."""
    log = args.out / ("_".join(x for x in (args.commit, layout, cases[0]["layers"].replace(",", "-"), variant) if x) + ".log")
    server, warm, crashes, give_up = None, set(), 0, ""
    try:
        for case in cases:
            row, users = {"status": give_up}, []
            if not give_up:
                test, kind = case["test"], case["text_kind"]
                try:
                    if server is None:
                        say(f"start {layout} {variant}")
                        server, warm = Server(args, layout, variant, log), set()
                    if (test, kind) not in warm:
                        run_case(args.port, test, kind, 0)
                        warm.add((test, kind))
                    row, users = run_case(args.port, test, kind, int(case["repeat"]))
                    if test.startswith("answer"):
                        if len(users[0]["tokens"]) != users[0]["output"]:
                            row["status"] = f"failed: {len(users[0]['tokens'])} log probabilities for {users[0]['output']} tokens"
                        elif (layout, case["repeat"]) != ("tp8", "1"):
                            reference = tp8_answer(args.out / "answers.jsonl", case)
                            row |= compare(users[0]["tokens"], reference) if reference else {"first_diff_token": "no tp8 answer"}
                    row |= {"build": server.build, "csa_batch": server.csa_batch}
                except Exception as e:
                    row["status"] = f"failed: {type(e).__name__}: {e}".replace("\n", " ")
                    crashes += 1
                    if server:
                        server.stop()
                        server = None
                    if isinstance(e, StartError) or crashes == 2:
                        give_up = row["status"].replace("failed: ", "failed: not run, because of ", 1)
            write_row(args.out / "layouts.csv", case | row | {"server_log": log.name})
            for u in users:  # times from the submission of the first user
                u["chunks"] = [[round(t - users[0]["submit"], 4), round(n, 3)] for t, n in u["chunks"]]
                u["submit"] = round(u["submit"] - users[0]["submit"], 4)
            with open(args.out / "answers.jsonl", "a") as f:
                f.write(json.dumps(case | {"status": row["status"], "answers": users}) + "\n")
    finally:
        if server:
            server.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="the folder with models/ and the card locks")
    p.add_argument("--build", type=Path, default=REPO / "build", help="the folder with blueshift-server and blueshift-bake")
    p.add_argument("--before-build", type=Path, help="the same for the build without the correction of the window rows (ab_before)")
    p.add_argument("--out", type=Path, help="default: ROOT/results/ds41-layouts")
    p.add_argument("--commit", help="the commit of the build. Default: HEAD of this checkout")
    p.add_argument("--only", default="", help="layouts, variants or tests, with commas")
    p.add_argument("--aba-layers", default="auto", help="auto, or FIRST,END: cards 0-3 run the layers FIRST to END-1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.root, args.build = args.root.resolve(), args.build.resolve()
    args.out = (args.out or args.root / "results/ds41-layouts").resolve()
    if not args.commit:
        git = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True)
        args.commit = git.stdout.strip() or p.error("this folder is no git checkout: use --commit")
    args.commit = args.commit[:8]
    only = {w for w in args.only.split(",") if w}
    if wrong := only - {*LAYOUTS, *VARIANTS, *TESTS}:
        p.error(f"--only does not know {' '.join(wrong)}. Use: {' '.join([*LAYOUTS, *VARIANTS, *TESTS])}")
    if args.before_build:
        args.before_build = args.before_build.resolve()
    elif "ab_before" in only:
        p.error("ab_before needs --before-build")
    layouts, variants, args.tests = ([x for x in names if x in only or not only & names.keys()] for names in (LAYOUTS, VARIANTS, TESTS))

    if not args.before_build:
        layouts = [x for x in layouts if x != "ab_before"]
        say("no --before-build: the text of the build without the correction is not checked")

    there = rows_there(args.out / "layouts.csv")
    servers = []
    for layout in layouts:
        for variant in variants:
            if cases := [c for c in cases_of(args, layout, variant) if tuple(c.values()) not in there]:
                servers.append((layout, variant, cases))
    say(f"commit {args.commit}: {len(servers)} servers, {sum(len(c) for *_, c in servers)} cases. "
        f"{len(there)} rows are in {args.out / 'layouts.csv'}")
    if args.dry_run:
        for layout, variant, cases in servers:
            command, env = server_plan(args, layout, variant)
            print(f"\n=== {layout} {variant}\n{' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items())} \\\n  {shlex.join(command)}")
            for c in cases:
                _, _, prompt_tokens, output_tokens = TESTS[c["test"]]
                print(f"  case {c['test']} {c['text_kind']}, users {c['users']}, repeat {c['repeat']}: {prompt_tokens} prompt tokens, "
                      f"{output_tokens} output tokens for each user")
        return
    if not servers:
        return

    for stop in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop, lambda *_: sys.exit("stopped by a signal"))
    check_cards()
    check_ram()
    check_port(args.port)
    if any(layout == "ab_before" for layout, *_ in servers):
        check_before_build(args)
    locks = take_locks(args.root)  # the open files hold the locks
    os.sched_setaffinity(0, CPUS & os.sched_getaffinity(0) or os.sched_getaffinity(0))
    args.out.mkdir(parents=True, exist_ok=True)
    if any(layout == "aba_rows" for layout, *_ in servers) and not exchange_works(args):
        servers = [s for s in servers if s[0] != "aba_rows"]
    try:
        pack_model(args.build, args.root / "models")
        say("the model folder is ready")
        for layout, variant, cases in servers:
            run_server(args, layout, variant, cases)
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    say(f"end. {args.out / 'layouts.csv'}")


if __name__ == "__main__":
    main()
